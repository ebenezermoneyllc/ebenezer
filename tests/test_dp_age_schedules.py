"""
Unit and integration tests for per-age cash-flow schedules across:
  - ebenezer.finance.decumulation_step (execute_annual_decumulation_step, simulate_naive_bridge_withdrawal, execute_pre_retirement_working_step)
  - ebenezer.finance.dp_backward_optimizer (map_target_magi_to_planned_conversion, solve_backward_induction, run_tube_solve_withdrawal)
  - ebenezer.finance.decumulation_verifier (verify_trajectory_invariants)
  - ebenezer.finance.stochastic_tax_engine (simulate_single_path_decumulation, simulate_stochastic_decumulation_cone)
"""
from ebenezer.config import DecumulationKeys

from dataclasses import replace
import numpy as np
import pytest

from ebenezer.config import InvalidInputError
from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    RetirementSchedules,
    YearCashFlowInputs,
    normalize_age_schedule,
    resolve_age_nontaxable_inflow,
    resolve_age_spend,
    resolve_age_supplemental_income,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.working_accumulation_step import execute_pre_retirement_working_step
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import (
    map_target_magi_to_planned_conversion,
    run_tube_solve_withdrawal,
)
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    generate_correlated_sleeve_returns,
    simulate_single_path_decumulation,
    simulate_stochastic_decumulation_cone,
)
from ebenezer.finance.tax_engine import (
    calculate_fpl,
    calculate_sepp_schedule,
    evaluate_annual_friction_state,
)


def _run_step(
    *,
    age: int,
    trad_bal: float,
    roth_bal: float,
    taxable_bal: float,
    taxable_basis: float,
    r_trad: float,
    r_roth: float,
    r_taxable: float,
    target_spend: float,
    birth_year: int,
    state: str,
    filing_status: str = "single",
    household_size: int = 1,
    state_tax_rate: float = 0.0,
    ss_income: float = 0.0,
    market_premium: float = 0.0,
    avoid_medicaid: bool = True,
    cash_percent_cash: float = 0.0,
    inflation_rate: float = 0.0,
    nontaxable_inflow: float = 0.0,
    current_year: int = 2026,
    planned_conversion: float = 0.0,
):
    is_mfj = filing_status == "married_filing_jointly"
    acct_state = AccountState(
        trad_primary_bal=trad_bal,
        trad_younger_bal=0.0,
        roth_bal=roth_bal,
        taxable_bal=taxable_bal,
        taxable_basis=taxable_basis,
    )
    profile = TaxPlanningProfile(
        filing_status=filing_status,
        state=state,
        household_size=household_size,
        birth_year=birth_year,
        state_tax_rate=state_tax_rate,
        per_person_aca_premium=market_premium,
        avoid_medicaid=avoid_medicaid,
        cash_percent_cash=cash_percent_cash,
        inflation_rate=inflation_rate,
    )
    year_inputs = YearCashFlowInputs(
        year=current_year,
        age=age,
        spouse_age=age if is_mfj else None,
        target_spend=target_spend,
        ss_income=ss_income,
        nontaxable_inflow=nontaxable_inflow,
        planned_conversion=planned_conversion,
        r_trad=r_trad,
        r_roth=r_roth,
        r_taxable=r_taxable,
    )
    _, row = execute_annual_decumulation_step(acct_state, year_inputs, profile)
    return row


# ---------------------------------------------------------------------------
# 1. Exact Parity: None Schedules vs. Constant Dicts Matching Scalar Inputs
# ---------------------------------------------------------------------------

def test_exact_parity_none_vs_constant_schedules():
    """
    Verifies bit-for-bit / exact numerical parity across Naive, Bellman DP, and
    Stochastic single-path engines when all 3 schedules are None vs. constant
    dictionaries matching the scalar parameters (and empty dicts {}).
    """
    ret_age = 60
    final_age = 88
    target_spend = 72_000.0
    supp_inc = 18_000.0
    supp_start = 62
    supp_end = 70

    const_spend = {age: target_spend for age in range(ret_age, final_age)}
    const_nontax = {age: 0.0 for age in range(ret_age, final_age)}
    const_supp = {
        age: (supp_inc if supp_start <= age < supp_end else 0.0)
        for age in range(ret_age, final_age)
    }

    common_kwargs = dict(
        trad_bal=850_000.0,
        roth_bal=150_000.0,
        cash_bal=200_000.0,
        target_spend=target_spend,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=0.045,
        ss_benefit=36_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        household_size=2,
        state="CA",
        state_tax_rate=6.0,
        filing_status="married_filing_jointly",
        market_premium=16_000.0,
        supplemental_income=supp_inc,
        supplemental_income_start_age=supp_start,
        supplemental_income_end_age=supp_end,
        taxable_basis_pct=55.0,
        current_year=2026,
    )

    # 1a. Naive bridge simulator parity
    naive_none = simulate_naive_bridge_withdrawal(
        **common_kwargs,
        avoid_medicaid=True,
    )
    naive_const = simulate_naive_bridge_withdrawal(
        **common_kwargs,
        avoid_medicaid=True,
        age_spend_schedule=const_spend,
        age_nontaxable_inflow_schedule=const_nontax,
        age_supplemental_income_schedule=const_supp,
    )
    naive_empty = simulate_naive_bridge_withdrawal(
        **common_kwargs,
        avoid_medicaid=True,
        age_spend_schedule={},
        age_nontaxable_inflow_schedule={},
        age_supplemental_income_schedule={},
    )

    assert len(naive_none) == len(naive_const) == len(naive_empty) == (final_age - ret_age)
    numeric_attrs = [
        "actual_spend",
        "nontaxable_inflow",
        "supplemental_income",
        "trad_bal",
        "roth_bal",
        "taxable_bal",
        "total_trad_withdrawal",
        "total_roth_withdrawal",
        "total_taxable_withdrawal",
        "realized_ltcg",
        "magi",
        "agi",
        "fed_tax",
        "state_tax",
        "health_cost",
        "aca_subsidy",
        "shortfall",
    ]
    for r0, rc, re in zip(naive_none, naive_const, naive_empty):
        assert r0.age == rc.age == re.age
        for attr in numeric_attrs:
            assert getattr(rc, attr) == pytest.approx(getattr(r0, attr), abs=1e-9), (
                f"Naive const mismatch at age {r0.age} attr {attr}"
            )
            assert getattr(re, attr) == pytest.approx(getattr(r0, attr), abs=1e-9), (
                f"Naive empty mismatch at age {r0.age} attr {attr}"
            )

    # 1b. Two-Stage Bellman DP optimizer parity
    dp_none = run_tube_solve_withdrawal(
        **common_kwargs,
        avoid_medicaid_for_non_seniors=True,
    )
    dp_const = run_tube_solve_withdrawal(
        **common_kwargs,
        avoid_medicaid_for_non_seniors=True,
        age_spend_schedule=const_spend,
        age_nontaxable_inflow_schedule=const_nontax,
        age_supplemental_income_schedule=const_supp,
    )
    dp_empty = run_tube_solve_withdrawal(
        **common_kwargs,
        avoid_medicaid_for_non_seniors=True,
        age_spend_schedule={},
        age_nontaxable_inflow_schedule={},
        age_supplemental_income_schedule={},
    )

    assert len(dp_none) == len(dp_const) == len(dp_empty) == (final_age - ret_age)
    dp_attrs = numeric_attrs + ["actual_conversion", "forced_rmd"]
    for r0, rc, re in zip(dp_none, dp_const, dp_empty):
        assert r0.age == rc.age == re.age
        for attr in dp_attrs:
            assert getattr(rc, attr) == pytest.approx(getattr(r0, attr), abs=1e-9), (
                f"DP const mismatch at age {r0.age} attr {attr}"
            )
            assert getattr(re, attr) == pytest.approx(getattr(r0, attr), abs=1e-9), (
                f"DP empty mismatch at age {r0.age} attr {attr}"
            )

    # 1c. Stochastic single-path decumulation parity
    n_years = final_age - ret_age
    returns = generate_correlated_sleeve_returns(
        n_runs=1,
        n_years=n_years,
        stocks_cagr=0.065,
        stocks_vol=0.15,
        bonds_cagr=0.02,
        bonds_vol=0.05,
        cash_cagr=0.005,
        cash_vol=0.01,
        seed=123,
    )[0]
    alloc = AccountAllocation(0.60, 0.30, 0.10)
    planned_conv = {int(r.age): float(r.actual_conversion) for r in dp_none}

    mc_base_kwargs = dict(
        trad_bal_0=850_000.0,
        roth_bal_0=150_000.0,
        taxable_bal_0=200_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=returns,
        planned_conversions=planned_conv,
        target_spend=target_spend,
        retirement_age=ret_age,
        final_age=final_age,
        ss_benefit=36_000.0,
        ss_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        pension_income=12_000.0,
        pension_start_age=65,
        pension_end_age=78,
        supplemental_income=supp_inc,
        supplemental_income_start_age=supp_start,
        supplemental_income_end_age=supp_end,
        filing_status="married_filing_jointly",
        state="CA",
        state_tax_rate=6.0,
        market_premium=16_000.0,
        avoid_medicaid=True,
        bond_yield_rate=0.02,
        cash_yield_rate=0.005,
        initial_taxable_basis_pct=0.55,
        household_size=2,
    )
    for swr_adj in (0.0, 50.0):
        mc_none = simulate_single_path_decumulation(**mc_base_kwargs, swr_adjustment=swr_adj)
        mc_const = simulate_single_path_decumulation(
            **mc_base_kwargs,
            swr_adjustment=swr_adj,
            age_spend_schedule=const_spend,
            age_nontaxable_inflow_schedule=const_nontax,
            age_supplemental_income_schedule=const_supp,
        )
        mc_empty = simulate_single_path_decumulation(
            **mc_base_kwargs,
            swr_adjustment=swr_adj,
            age_spend_schedule={},
            age_nontaxable_inflow_schedule={},
            age_supplemental_income_schedule={},
        )
        for mc_alt in (mc_const, mc_empty):
            np.testing.assert_allclose(mc_alt.total_bals, mc_none.total_bals, rtol=0.0, atol=1e-9)
            np.testing.assert_allclose(mc_alt.taxes_paid, mc_none.taxes_paid, rtol=0.0, atol=1e-9)
            np.testing.assert_allclose(mc_alt.annual_spendings, mc_none.annual_spendings, rtol=0.0, atol=1e-9)
            assert mc_alt.total_lifetime_income == pytest.approx(mc_none.total_lifetime_income, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. Large Lumpy Spending Spike (+$85,000 at Age 63) & Pre-Staging Liquidity
# ---------------------------------------------------------------------------

def test_lumpy_spending_spike_age_63_verification_and_pre_staging():
    """
    Verifies a +$85,000 lumpy durable expenditure spike at Age 63 (during ACA window):
      - Passes verify_trajectory_invariants and verify_alpha_domination.
      - Records exact per-age actual_spend ($150,000 at Age 63, $65,000 elsewhere) and satisfies
        year-by-year cash-flow conservation.
      - Backward induction anticipates the Age 63 spike before Age 63 (Ages 60-62), shifting
        pre-63 policy / preserving liquid Roth+Cash entering Age 63 relative to flat spending.
    """
    base_spend = 65_000.0
    spike_delta = 85_000.0
    spend_sched = {63: base_spend + spike_delta}

    params = dict(
        trad_bal=1_100_000.0,
        roth_bal=50_000.0,
        cash_bal=90_000.0,
        target_spend=base_spend,
        retirement_age=60,
        final_age=90,
        real_return=0.045,
        ss_benefit=38_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        household_size=2,
        state="TX",
        state_tax_rate=0.0,
        filing_status="married_filing_jointly",
        market_premium=18_000.0,
        avoid_medicaid_for_non_seniors=True,
        taxable_basis_pct=70.0,
        current_year=2026,
        verify_alpha_domination=True,
    )

    res_flat = run_tube_solve_withdrawal(**params)
    res_spike = run_tube_solve_withdrawal(**params, age_spend_schedule=spend_sched)

    assert not any(r.depleted for r in res_spike)

    by_age_flat = {r.age: r for r in res_flat}
    by_age_spike = {r.age: r for r in res_spike}

    for age, row in by_age_spike.items():
        expected_spend = base_spend + spike_delta if age == 63 else base_spend
        assert row.actual_spend == pytest.approx(expected_spend, abs=1e-6)
        inflows = (
            row.total_trad_withdrawal
            + row.actual_conversion
            + row.total_roth_withdrawal
            + row.total_taxable_withdrawal
            + row.ss_income
            + row.pension_income
            + row.supplemental_income
        )
        outflows = (
            row.actual_spend
            + row.fed_tax
            + row.penalty
            + row.state_tax
            + row.health_cost
            + row.actual_conversion
        )
        assert inflows + 1e-3 >= outflows

    naive_spike = simulate_naive_bridge_withdrawal(
        trad_bal=params[DecumulationKeys.TRAD_BAL],
        roth_bal=params[DecumulationKeys.ROTH_BAL],
        cash_bal=params[DecumulationKeys.CASH_BAL],
        target_spend=base_spend,
        retirement_age=60,
        final_age=90,
        real_return=0.045,
        filing_status="married_filing_jointly",
        state="TX",
        household_size=2,
        market_premium=18_000.0,
        avoid_medicaid=True,
        ss_benefit=38_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        taxable_basis_pct=70.0,
        current_year=2026,
        age_spend_schedule=spend_sched,
    )
    opt_net = res_spike[-1].trad_bal * 0.80 + res_spike[-1].roth_bal + res_spike[-1].taxable_bal
    naive_net = naive_spike[-1].trad_bal * 0.80 + naive_spike[-1].roth_bal + naive_spike[-1].taxable_bal
    assert opt_net >= naive_net - 50.0

    liq_at_63_flat = by_age_flat[63].start_taxable_bal + by_age_flat[63].start_roth_bal
    liq_at_63_spike = by_age_spike[63].start_taxable_bal + by_age_spike[63].start_roth_bal
    pre63_trad_draws_flat = sum(
        by_age_flat[a].total_trad_withdrawal + by_age_flat[a].actual_conversion for a in (60, 61, 62)
    )
    pre63_trad_draws_spike = sum(
        by_age_spike[a].total_trad_withdrawal + by_age_spike[a].actual_conversion for a in (60, 61, 62)
    )

    assert (liq_at_63_spike > liq_at_63_flat + 1_000.0) or (
        abs(pre63_trad_draws_spike - pre63_trad_draws_flat) > 1_000.0
    ), (
        f"Expected pre-Age-63 backward induction policy response before spike: "
        f"liq_at_63_spike={liq_at_63_spike:.2f} vs flat={liq_at_63_flat:.2f}, "
        f"pre63_trad_spike={pre63_trad_draws_spike:.2f} vs flat={pre63_trad_draws_flat:.2f}"
    )

    # Negative check: corrupting Age 63 actual_spend must fail verify_trajectory_invariants
    corrupted = [
        replace(r, actual_spend=base_spend) if r.age == 63 else r
        for r in res_spike
    ]
    profile = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        state="TX",
        household_size=2,
        birth_year=1966,
        per_person_aca_premium=18_000.0,
        avoid_medicaid=True,
    )
    schedules = RetirementSchedules(
        base_spend=base_spend,
        ss_benefit=38_000.0,
        ss_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        age_spend_schedule=spend_sched,
    )
    with pytest.raises(ValueError):
        verify_trajectory_invariants(corrupted, profile, schedules=schedules)


# ---------------------------------------------------------------------------
# 3. Non-Taxable Downsizing Inflow (+$250,000 at Age 70): Tax, Basis & Solvency
# ---------------------------------------------------------------------------

def test_nontaxable_downsizing_inflow_age_70_tax_basis_and_solvency():
    """
    Verifies a +$250,000 non-taxable downsizing inflow at Age 70:
      3a. Direct step physics: credits both grown cash and cost basis at 100% principal
          without increasing MAGI, AGI, ordinary income, or Federal_Tax, and dilutes
          unrealized gain ratio on appreciated brokerage holdings.
      3b. Prevents post-70 depletion on a trajectory that otherwise depletes around Age 80.
      3c. Still detects pre-70 insolvency when pre-70 balances cannot bridge to Age 70.
    """
    step_no_windfall = _run_step(
        age=70,
        trad_bal=400_000.0,
        roth_bal=100_000.0,
        taxable_bal=100_000.0,
        taxable_basis=20_000.0,
        r_trad=0.04,
        r_roth=0.04,
        r_taxable=0.04,
        target_spend=90_000.0,
        birth_year=1956,
        state="FL",
        ss_income=40_000.0,
        filing_status="single",
        household_size=1,
        inflation_rate=0.0,
        nontaxable_inflow=0.0,
    )
    step_with_windfall = _run_step(
        age=70,
        trad_bal=400_000.0,
        roth_bal=100_000.0,
        taxable_bal=100_000.0,
        taxable_basis=20_000.0,
        r_trad=0.04,
        r_roth=0.04,
        r_taxable=0.04,
        target_spend=90_000.0,
        birth_year=1956,
        state="FL",
        ss_income=40_000.0,
        filing_status="single",
        household_size=1,
        inflation_rate=0.0,
        nontaxable_inflow=250_000.0,
    )

    total_taxable_draw_windfall = step_with_windfall.w_taxable + step_with_windfall.paid_taxable
    expected_windfall_ltcg = total_taxable_draw_windfall * (1.0 - (270_000.0 / 354_000.0))
    assert step_with_windfall.nontaxable_inflow == pytest.approx(250_000.0)
    assert step_with_windfall.realized_ltcg == pytest.approx(expected_windfall_ltcg, rel=1e-4)
    assert step_with_windfall.realized_ltcg < step_no_windfall.realized_ltcg
    assert 0.0 <= step_with_windfall.taxable_basis <= step_with_windfall.taxable_bal

    # When zero taxable withdrawal is needed (SS covers spending + tax), +$250k windfall has ZERO effect on MAGI or tax!
    sim_step_zero_draw_base = _run_step(
        age=70,
        trad_bal=300_000.0,
        roth_bal=100_000.0,
        taxable_bal=50_000.0,
        taxable_basis=20_000.0,
        r_trad=0.04,
        r_roth=0.04,
        r_taxable=0.04,
        target_spend=35_000.0,
        birth_year=1956,
        ss_income=45_000.0,
        filing_status="single",
        household_size=1,
        state="FL",
        market_premium=0.0,
        avoid_medicaid=False,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
        nontaxable_inflow=0.0,
    )
    sim_step_zero_draw_windfall = _run_step(
        age=70,
        trad_bal=300_000.0,
        roth_bal=100_000.0,
        taxable_bal=50_000.0,
        taxable_basis=20_000.0,
        r_trad=0.04,
        r_roth=0.04,
        r_taxable=0.04,
        target_spend=35_000.0,
        birth_year=1956,
        ss_income=45_000.0,
        filing_status="single",
        household_size=1,
        state="FL",
        market_premium=0.0,
        avoid_medicaid=False,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
        nontaxable_inflow=250_000.0,
    )
    assert sim_step_zero_draw_windfall.magi == pytest.approx(sim_step_zero_draw_base.magi, abs=1e-6)
    assert sim_step_zero_draw_windfall.fed_tax == pytest.approx(sim_step_zero_draw_base.fed_tax, abs=1e-6)
    assert sim_step_zero_draw_windfall.realized_ltcg == pytest.approx(0.0, abs=1e-6)
    assert sim_step_zero_draw_windfall.taxable_bal == pytest.approx(
        sim_step_zero_draw_base.taxable_bal + 250_000.0, abs=1e-6
    )
    assert sim_step_zero_draw_windfall.taxable_basis == pytest.approx(
        sim_step_zero_draw_base.taxable_basis + 250_000.0, abs=1e-6
    )

    tax_neutral_kwargs = dict(
        trad_bal=500_000.0,
        roth_bal=200_000.0,
        cash_bal=150_000.0,
        target_spend=42_000.0,
        retirement_age=65,
        final_age=85,
        real_return=0.04,
        ss_benefit=48_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="FL",
        filing_status="single",
        market_premium=10_000.0,
        do_conversions=False,
        cash_percent_cash=0.0,
        taxable_basis_pct=30.0,
        current_year=2026,
    )
    dp_no_downsize = run_tube_solve_withdrawal(**tax_neutral_kwargs)
    dp_with_downsize = run_tube_solve_withdrawal(
        **tax_neutral_kwargs,
        age_nontaxable_inflow_schedule={70: 250_000.0},
    )
    r70_base = next(r for r in dp_no_downsize if r.age == 70)
    r70_down = next(r for r in dp_with_downsize if r.age == 70)
    assert r70_down.nontaxable_inflow == pytest.approx(250_000.0)
    assert r70_down.magi == pytest.approx(r70_base.magi, abs=1.0)
    assert r70_down.fed_tax == pytest.approx(r70_base.fed_tax, abs=1.0)
    assert r70_down.taxable_bal == pytest.approx(r70_base.taxable_bal + 250_000.0, abs=5.0)

    borderline_kwargs = dict(
        trad_bal=500_000.0,
        roth_bal=80_000.0,
        cash_bal=120_000.0,
        target_spend=56_000.0,
        retirement_age=62,
        final_age=90,
        real_return=0.03,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=11_000.0,
        taxable_basis_pct=50.0,
        current_year=2026,
    )
    dp_depletes_post70 = run_tube_solve_withdrawal(**borderline_kwargs)
    dep_ages_without = [r.age for r in dp_depletes_post70 if r.depleted]
    assert len(dep_ages_without) > 0 and dep_ages_without[0] > 70, (
        f"Baseline scenario should survive past 70 then deplete; got dep_ages={dep_ages_without}"
    )

    dp_rescued_post70 = run_tube_solve_withdrawal(
        **borderline_kwargs,
        age_nontaxable_inflow_schedule={70: 250_000.0},
    )
    assert not any(r.depleted for r in dp_rescued_post70)
    assert dp_rescued_post70[-1].total_bal > 0.0

    pre70_insolvent_kwargs = dict(
        trad_bal=80_000.0,
        roth_bal=20_000.0,
        cash_bal=30_000.0,
        target_spend=75_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.03,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=10_000.0,
        current_year=2026,
        age_nontaxable_inflow_schedule={70: 250_000.0},
    )
    dp_pre70_fail = run_tube_solve_withdrawal(**pre70_insolvent_kwargs)
    pre70_dep_ages = [r.age for r in dp_pre70_fail if r.depleted]
    assert len(pre70_dep_ages) > 0 and pre70_dep_ages[0] < 70

    naive_pre70_fail = simulate_naive_bridge_withdrawal(
        trad_bal=80_000.0,
        roth_bal=20_000.0,
        cash_bal=30_000.0,
        target_spend=75_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.03,
        filing_status="single",
        state="TX",
        household_size=1,
        market_premium=10_000.0,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        current_year=2026,
        age_nontaxable_inflow_schedule={70: 250_000.0},
    )
    naive_pre70_dep_ages = [r.age for r in naive_pre70_fail if r.shortfall > 0.0]
    assert len(naive_pre70_dep_ages) > 0 and naive_pre70_dep_ages[0] < 70


# ---------------------------------------------------------------------------
# 4. Two-Person Staggered Pensions via age_supplemental_income_schedule
# ---------------------------------------------------------------------------

def test_staggered_two_person_pensions_schedule():
    """
    Verifies staggered two-person pension schedule:
      - Ages 60-64: $30,000/yr
      - Ages 65-79: $55,000/yr
      - Ages 80-94: $25,000/yr
    """
    staggered_pensions = {}
    for age in range(60, 95):
        if 60 <= age < 65:
            staggered_pensions[age] = 30_000.0
        elif 65 <= age < 80:
            staggered_pensions[age] = 55_000.0
        else:
            staggered_pensions[age] = 25_000.0

    naive_res = simulate_naive_bridge_withdrawal(
        trad_bal=900_000.0,
        roth_bal=200_000.0,
        cash_bal=150_000.0,
        target_spend=85_000.0,
        retirement_age=60,
        final_age=95,
        real_return=0.04,
        filing_status="married_filing_jointly",
        state="PA",
        state_tax_rate=3.07,
        household_size=2,
        market_premium=16_000.0,
        avoid_medicaid=True,
        ss_benefit=32_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=20_000.0,
        spouse_ss_start_age=67,
        taxable_basis_pct=65.0,
        current_year=2026,
        age_supplemental_income_schedule=staggered_pensions,
    )
    pa_profile = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        state="PA",
        household_size=2,
        birth_year=1966,
        state_tax_rate=3.07,
        per_person_aca_premium=16_000.0,
        avoid_medicaid=True,
    )
    pa_schedules = RetirementSchedules(
        base_spend=85_000.0,
        ss_benefit=32_000.0,
        ss_start_age=67,
        spouse_ss_benefit=20_000.0,
        spouse_ss_start_age=67,
        age_supplemental_income_schedule=staggered_pensions,
    )
    verify_trajectory_invariants(naive_res, pa_profile, schedules=pa_schedules)

    dp_res = run_tube_solve_withdrawal(
        trad_bal=900_000.0,
        roth_bal=200_000.0,
        cash_bal=150_000.0,
        target_spend=85_000.0,
        retirement_age=60,
        final_age=95,
        real_return=0.04,
        ss_benefit=32_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=20_000.0,
        spouse_ss_start_age=67,
        household_size=2,
        state="PA",
        state_tax_rate=3.07,
        filing_status="married_filing_jointly",
        market_premium=16_000.0,
        avoid_medicaid_for_non_seniors=True,
        taxable_basis_pct=65.0,
        current_year=2026,
        age_supplemental_income_schedule=staggered_pensions,
    )

    assert len(dp_res) == 35
    assert not any(r.depleted for r in dp_res)

    dp_by_age = {r.age: r for r in dp_res}
    for age in range(60, 95):
        expected_p = staggered_pensions[age]
        assert naive_res[age - 60].supplemental_income == pytest.approx(expected_p, abs=1e-6)
        assert dp_by_age[age].supplemental_income == pytest.approx(expected_p, abs=1e-6)
        assert dp_by_age[age].magi >= expected_p - 1e-3

    agi_hist = {58: 85_000.0, 59: 85_000.0}
    for r in dp_res:
        agi_hist[r.age] = r.agi

    for sample_age, expected_p in [(62, 30_000.0), (70, 55_000.0), (85, 25_000.0)]:
        row = dp_by_age[sample_age]
        cash_start = row.start_taxable_bal
        eff_growth = cash_start * (0.04 + 0.025) if cash_start > 0.0 else 0.0
        taxable_int = max(0.0, eff_growth * 0.5)
        n_sen = 2 if sample_age >= 65 else 0
        gross_trad_out = row.total_trad_withdrawal + row.actual_conversion
        fric_gt = evaluate_annual_friction_state(
            age=sample_age,
            gross_ordinary_income=gross_trad_out + expected_p + taxable_int,
            realized_ltcg=row.realized_ltcg,
            total_trad_withdrawal=row.w_trad + row.paid_trad + row.actual_conversion,
            taxable_interest=taxable_int,
            ss_income=row.ss_income,
            filing_status="married_filing_jointly",
            household_size=2,
            state="PA",
            state_tax_rate=3.07,
            market_premium=16_000.0,
            lookback_magi=agi_hist[sample_age - 2],
            avoid_medicaid=True,
            num_seniors=n_sen,
            tax_year=row.year,
            inflation_rate=0.025,
        )
        assert row.fed_tax == pytest.approx(fric_gt.fed_tax, abs=5.0)
        assert row.health_cost == pytest.approx(fric_gt.health_cost, abs=5.0)


# ---------------------------------------------------------------------------
# 5. Comprehensive Stochastic Simulation End-to-End (All 3 Schedules + Guardrails)
# ---------------------------------------------------------------------------

def test_stochastic_cone_simulation_end_to_end_all_schedules():
    spend_sched = {63: 155_000.0, 72: 115_000.0}
    nontax_sched = {70: 250_000.0}
    supp_sched = {
        age: (30_000.0 if 60 <= age < 65 else (55_000.0 if 65 <= age < 80 else 25_000.0))
        for age in range(60, 90)
    }

    cone_fixed = simulate_stochastic_decumulation_cone(
        trad_bal=1_100_000.0,
        roth_bal=200_000.0,
        cash_bal=200_000.0,
        taxable_basis_pct=80.0,
        base_spend=80_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.05,
        volatility=0.12,
        ss_benefit=36_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        per_person_market_premium=8_000.0,
        spending_policy="fixed",
        runs=40,
        seed=42,
        age_spend_schedule=spend_sched,
        age_nontaxable_inflow_schedule=nontax_sched,
        age_supplemental_income_schedule=supp_sched,
    )

    assert cone_fixed.spending_policy == "fixed"
    assert cone_fixed.spending_p50[3] == pytest.approx(155_000.0)
    assert cone_fixed.spending_p50[12] == pytest.approx(115_000.0)
    assert 0.0 <= cone_fixed.survival_rate_pct <= 100.0
    assert cone_fixed.after_tax_p50[-1] >= 0.0

    n_years = 30
    returns = generate_correlated_sleeve_returns(
        n_runs=1,
        n_years=n_years,
        stocks_cagr=0.07,
        stocks_vol=0.16,
        bonds_cagr=0.02,
        bonds_vol=0.05,
        cash_cagr=0.005,
        cash_vol=0.01,
        seed=7,
    )[0]
    alloc = AccountAllocation(0.60, 0.30, 0.10)

    guardrail_base = simulate_single_path_decumulation(
        trad_bal_0=1_200_000.0,
        roth_bal_0=300_000.0,
        taxable_bal_0=300_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=returns,
        planned_conversions={},
        target_spend=80_000.0,
        retirement_age=60,
        final_age=90,
        ss_benefit=36_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=0,
        pension_end_age=95,
        filing_status="married_filing_jointly",
        state="TX",
        state_tax_rate=0.0,
        market_premium=16_000.0,
        avoid_medicaid=True,
        bond_yield_rate=0.02,
        cash_yield_rate=0.005,
        swr_adjustment=50.0,
    )
    guardrail_spike = simulate_single_path_decumulation(
        trad_bal_0=1_200_000.0,
        roth_bal_0=300_000.0,
        taxable_bal_0=300_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=returns,
        planned_conversions={},
        target_spend=80_000.0,
        retirement_age=60,
        final_age=90,
        ss_benefit=36_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=0,
        pension_end_age=95,
        filing_status="married_filing_jointly",
        state="TX",
        state_tax_rate=0.0,
        market_premium=16_000.0,
        avoid_medicaid=True,
        bond_yield_rate=0.02,
        cash_yield_rate=0.005,
        swr_adjustment=50.0,
        age_spend_schedule={63: 165_000.0},
    )

    idx_63 = 63 - 60
    assert guardrail_spike.annual_spendings[:idx_63] == pytest.approx(
        guardrail_base.annual_spendings[:idx_63], abs=1e-9
    )
    assert guardrail_spike.annual_spendings[idx_63] == pytest.approx(
        guardrail_base.annual_spendings[idx_63] + 85_000.0, abs=1e-6
    )

    cone_gr = simulate_stochastic_decumulation_cone(
        trad_bal=1_100_000.0,
        roth_bal=200_000.0,
        cash_bal=200_000.0,
        taxable_basis_pct=80.0,
        base_spend=80_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.05,
        volatility=0.12,
        ss_benefit=36_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        per_person_market_premium=8_000.0,
        spending_policy="dynamic",
        swr_adjustment=50.0,
        runs=40,
        seed=42,
        age_spend_schedule=spend_sched,
        age_nontaxable_inflow_schedule=nontax_sched,
        age_supplemental_income_schedule=supp_sched,
    )
    assert cone_gr.spending_policy == "dynamic"
    assert cone_gr.spending_floor_series is not None
    assert cone_gr.spending_floor_series[3] == pytest.approx(80_000.0 * 0.90 + 75_000.0)

    with pytest.raises((ValueError, InvalidInputError)):
        simulate_stochastic_decumulation_cone(
            trad_bal=800_000.0,
            roth_bal=100_000.0,
            cash_bal=100_000.0,
            taxable_basis_pct=80.0,
            base_spend=60_000.0,
            retirement_age=60,
            final_age=85,
            real_return=0.05,
            volatility=0.12,
            state="TX",
            runs=5,
            age_nontaxable_inflow_schedule={70: -10_000.0},
        )


def test_dp_tube_solve_zero_inflation_with_taxable_gains():
    res = run_tube_solve_withdrawal(
        trad_bal=800_000.0,
        roth_bal=150_000.0,
        cash_bal=250_000.0,
        target_spend=65_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.045,
        inflation_rate=0.0,
        ss_benefit=34_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        household_size=2,
        state="CA",
        state_tax_rate=6.0,
        filing_status="married_filing_jointly",
        market_premium=16_000.0,
        avoid_medicaid_for_non_seniors=True,
        taxable_basis_pct=70.0,
        current_year=2026,
        age_spend_schedule={63: 115_000.0},
        age_supplemental_income_schedule={60: 15_000.0, 61: 15_000.0},
    )
    assert len(res) == 30
    assert not any(r.depleted for r in res)


def test_mixed_age_aca_medicaid_floor_and_taxable_ltcg_overshoot_conservation():
    for trad_bal in (631_541.47, 1_000.0, 0.0):
        rows = simulate_naive_bridge_withdrawal(
            trad_bal=trad_bal,
            roth_bal=206_777.25,
            cash_bal=1_920_418.0,
            target_spend=145.0,
            retirement_age=58,
            final_age=96,
            real_return=0.037,
            filing_status="married_filing_jointly",
            state="CO",
            household_size=2,
            market_premium=8_400.0,
            cash_percent_cash=0.30,
            avoid_medicaid=True,
            spouse_age_diff=-2,
            younger_spouse_trad_share=0.420358,
            ss_benefit=42_000.0,
            ss_benefit_start_age=67,
            spouse_ss_benefit=32_000.0,
            spouse_ss_start_age=67,
            state_tax_rate=4.4,
            current_year=2038,
            enable_sepp=False,
            taxable_basis_pct=81.299,
            inflation_rate=0.0,
        )
        assert len(rows) == 38
        assert not any(r.depleted for r in rows)


# ---------------------------------------------------------------------------
# 6. Central Schedule Helpers Identity & Fail-Fast Input Validation
# ---------------------------------------------------------------------------

def test_central_schedule_helpers_and_fail_fast_validation():
    assert normalize_age_schedule(None) is None
    assert normalize_age_schedule({}) == {}
    norm = normalize_age_schedule({60: 75_000, 65: 0.0})
    assert norm == {60: 75_000.0, 65: 0.0}

    assert resolve_age_spend(60, 50_000.0, norm) == pytest.approx(75_000.0)
    assert resolve_age_spend(61, 50_000.0, norm) == pytest.approx(50_000.0)
    assert resolve_age_nontaxable_inflow(60, None) == pytest.approx(0.0)
    assert resolve_age_nontaxable_inflow(60, {60: 120_000.0}) == pytest.approx(120_000.0)

    assert resolve_age_supplemental_income(61, 15_000.0, 62, 65, None) == pytest.approx(0.0)
    assert resolve_age_supplemental_income(62, 15_000.0, 62, 65, None) == pytest.approx(15_000.0)
    assert resolve_age_supplemental_income(64, 15_000.0, 62, 65, None) == pytest.approx(15_000.0)
    assert resolve_age_supplemental_income(65, 15_000.0, 62, 65, None) == pytest.approx(0.0)
    assert resolve_age_supplemental_income(63, 15_000.0, 62, 65, {63: 40_000.0}) == pytest.approx(40_000.0)
    assert resolve_age_supplemental_income(63, 15_000.0, 62, 65, {63: 0.0}) == pytest.approx(0.0)

    bad_schedules = [
        [70_000.0],
        {True: 70_000.0},
        {False: 70_000.0},
        {65.5: 70_000.0},
        {"65": 70_000.0},
        {-1: 70_000.0},
        {65: True},
        {65: -0.01},
        {65: float("nan")},
        {65: float("inf")},
    ]
    for bad in bad_schedules:
        with pytest.raises(InvalidInputError):
            normalize_age_schedule(bad, "Test schedule")

    with pytest.raises(InvalidInputError):
        YearCashFlowInputs(
            year=2026,
            age=65,
            target_spend=50_000.0,
            nontaxable_inflow=-100.0,
        )


# ---------------------------------------------------------------------------
# 7. Stochastic Engine Orthogonality: pension_income + supplemental_income
# ---------------------------------------------------------------------------

def test_stochastic_pension_and_supplemental_schedule_orthogonality(tmp_path):
    ret_age = 60
    final_age = 76
    n_years = final_age - ret_age
    returns = generate_correlated_sleeve_returns(
        n_runs=1,
        n_years=n_years,
        stocks_cagr=0.06,
        stocks_vol=0.14,
        bonds_cagr=0.02,
        bonds_vol=0.04,
        cash_cagr=0.005,
        cash_vol=0.01,
        seed=99,
    )[0]
    alloc = AccountAllocation(0.60, 0.30, 0.10)

    pension_amt = 24_000.0
    pension_start, pension_end = 62, 72
    supp_amt = 10_000.0
    supp_start, supp_end = 60, 68
    supp_sched = {64: 30_000.0, 66: 0.0}

    expected_combined = {}
    for age in range(ret_age, final_age):
        p_a = pension_amt if (pension_start <= age < pension_end) else 0.0
        if age in supp_sched:
            s_a = supp_sched[age]
        else:
            s_a = supp_amt if (supp_start <= age < supp_end) else 0.0
        expected_combined[age] = p_a + s_a

    assert expected_combined[60] == 10_000.0
    assert expected_combined[63] == 34_000.0
    assert expected_combined[64] == 54_000.0
    assert expected_combined[66] == 24_000.0
    assert expected_combined[70] == 24_000.0
    assert expected_combined[73] == 0.0

    common_mc = dict(
        trad_bal_0=750_000.0,
        roth_bal_0=100_000.0,
        taxable_bal_0=150_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=returns,
        planned_conversions={60: 15_000.0, 61: 15_000.0},
        target_spend=82_000.0,
        retirement_age=ret_age,
        final_age=final_age,
        ss_benefit=30_000.0,
        ss_start_age=67,
        filing_status="married_filing_jointly",
        state="CA",
        state_tax_rate=6.0,
        market_premium=14_000.0,
        avoid_medicaid=True,
        bond_yield_rate=0.02,
        cash_yield_rate=0.005,
        initial_taxable_basis_pct=0.60,
        household_size=2,
    )

    mc_split = simulate_single_path_decumulation(
        **common_mc,
        pension_income=pension_amt,
        pension_start_age=pension_start,
        pension_end_age=pension_end,
        pension_1_has_cola=True,
        supplemental_income=supp_amt,
        supplemental_income_start_age=supp_start,
        supplemental_income_end_age=supp_end,
        age_supplemental_income_schedule=supp_sched,
    )
    mc_combined = simulate_single_path_decumulation(
        **common_mc,
        pension_income=0.0,
        pension_start_age=0,
        pension_end_age=95,
        supplemental_income=0.0,
        age_supplemental_income_schedule=expected_combined,
    )

    for attr in ("total_bals", "trad_bals", "roth_bals", "taxable_bals", "taxes_paid", "health_costs"):
        np.testing.assert_allclose(
            getattr(mc_split, attr), getattr(mc_combined, attr), rtol=0.0, atol=1e-9, err_msg=f"Mismatch in {attr}"
        )
    assert mc_split.total_lifetime_income == pytest.approx(mc_combined.total_lifetime_income, abs=1e-9)

    expected_decayed_combined = {
        age: (
            (pension_amt * (1.025 ** -(age - pension_start)) if (pension_start <= age < pension_end) else 0.0)
            + (supp_sched[age] if age in supp_sched else (supp_amt if (supp_start <= age < supp_end) else 0.0))
        )
        for age in range(ret_age, final_age)
    }
    mc_split_unindexed = simulate_single_path_decumulation(
        **common_mc,
        pension_income=pension_amt,
        pension_start_age=pension_start,
        pension_end_age=pension_end,
        pension_1_has_cola=False,
        supplemental_income=supp_amt,
        supplemental_income_start_age=supp_start,
        supplemental_income_end_age=supp_end,
        age_supplemental_income_schedule=supp_sched,
    )
    mc_combined_unindexed = simulate_single_path_decumulation(
        **common_mc,
        pension_income=0.0,
        pension_start_age=0,
        pension_end_age=95,
        supplemental_income=0.0,
        age_supplemental_income_schedule=expected_decayed_combined,
    )
    np.testing.assert_allclose(
        mc_split_unindexed.total_bals, mc_combined_unindexed.total_bals, rtol=0.0, atol=1e-9
    )

    supp_only_sched = {
        age: (supp_sched[age] if age in supp_sched else (supp_amt if (supp_start <= age < supp_end) else 0.0))
        for age in range(ret_age, final_age)
    }
    cone_split = simulate_stochastic_decumulation_cone(
        trad_bal=800_000.0,
        roth_bal=150_000.0,
        cash_bal=150_000.0,
        taxable_basis_pct=80.0,
        base_spend=78_000.0,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=0.05,
        volatility=0.12,
        state="TX",
        ss_benefit=32_000.0,
        ss_benefit_start_age=67,
        pension_income=pension_amt,
        pension_start_age=pension_start,
        pension_end_age=pension_end,
        pension_1_has_cola=True,
        age_supplemental_income_schedule=supp_only_sched,
        runs=15,
        seed=17,
    )
    cone_combined = simulate_stochastic_decumulation_cone(
        trad_bal=800_000.0,
        roth_bal=150_000.0,
        cash_bal=150_000.0,
        taxable_basis_pct=80.0,
        base_spend=78_000.0,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=0.05,
        volatility=0.12,
        state="TX",
        ss_benefit=32_000.0,
        ss_benefit_start_age=67,
        pension_income=0.0,
        age_supplemental_income_schedule=expected_combined,
        runs=15,
        seed=17,
    )
    assert cone_split == cone_combined


# ---------------------------------------------------------------------------
# 8. Stochastic Spend Schedule: Fixed vs Guardrails, Step-Downs & Continuity
# ---------------------------------------------------------------------------

def test_stochastic_spend_schedule_fixed_vs_guardrails_and_stepdown_floor():
    ret_age = 60
    final_age = 70
    n_years = final_age - ret_age
    alloc = AccountAllocation(1.0, 0.0, 0.0)
    target_spend = 80_000.0
    spend_sched = {62: 135_000.0, 65: 50_000.0}

    bull_returns = np.tile(np.array([[0.10, 0.02, 0.01]]), (n_years, 1))
    crash_returns = np.tile(np.array([[-0.18, -0.04, 0.0]]), (n_years, 1))

    common = dict(
        trad_bal_0=1_200_000.0,
        roth_bal_0=300_000.0,
        taxable_bal_0=300_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        planned_conversions={},
        target_spend=target_spend,
        retirement_age=ret_age,
        final_age=final_age,
        ss_benefit=30_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=0,
        pension_end_age=95,
        filing_status="married_filing_jointly",
        state="TX",
        state_tax_rate=0.0,
        market_premium=12_000.0,
        avoid_medicaid=True,
        bond_yield_rate=0.02,
        cash_yield_rate=0.005,
        withdrawal_floor=90.0,
    )

    fixed_res = simulate_single_path_decumulation(
        **common,
        sleeve_returns=bull_returns,
        swr_adjustment=0.0,
        age_spend_schedule=spend_sched,
    )
    for idx, age in enumerate(range(ret_age, final_age)):
        expected = spend_sched.get(age, target_spend)
        assert fixed_res.annual_spendings[idx] == pytest.approx(expected, abs=1e-9)

    for y0_override in (135_000.0, 50_000.0, 0.0):
        y0_fixed = simulate_single_path_decumulation(
            **common,
            sleeve_returns=bull_returns,
            swr_adjustment=0.0,
            age_spend_schedule={60: y0_override},
        )
        y0_guardrail = simulate_single_path_decumulation(
            **common,
            sleeve_returns=bull_returns,
            swr_adjustment=50.0,
            age_spend_schedule={60: y0_override},
        )
        assert y0_fixed.annual_spendings[0] == pytest.approx(y0_override, abs=1e-9)
        assert y0_guardrail.annual_spendings[0] == pytest.approx(y0_override, abs=1e-9)

    gr_bull_no_sched = simulate_single_path_decumulation(
        **common,
        sleeve_returns=bull_returns,
        swr_adjustment=50.0,
    )
    gr_bull_sched = simulate_single_path_decumulation(
        **common,
        sleeve_returns=bull_returns,
        swr_adjustment=50.0,
        age_spend_schedule=spend_sched,
    )
    assert gr_bull_sched.annual_spendings[2] == pytest.approx(
        gr_bull_no_sched.annual_spendings[2] + (135_000.0 - 80_000.0), abs=1e-6
    )

    gr_bull_stepdown = simulate_single_path_decumulation(
        **common,
        sleeve_returns=bull_returns,
        swr_adjustment=50.0,
        age_spend_schedule={65: 50_000.0},
    )
    assert gr_bull_stepdown.annual_spendings[5] == pytest.approx(
        gr_bull_no_sched.annual_spendings[5] * (50_000.0 / 80_000.0), abs=1e-6
    )

    gr_crash_stepdown = simulate_single_path_decumulation(
        **common,
        sleeve_returns=crash_returns,
        swr_adjustment=50.0,
        age_spend_schedule={65: 50_000.0},
    )
    assert gr_crash_stepdown.annual_spendings[5] == pytest.approx(50_000.0 * 0.90, abs=1e-6)


# ---------------------------------------------------------------------------
# 9. Mixed-Age MFJ ACA/Medicaid Floor, Single-Parent n_medicare & Dual-Senior
# ---------------------------------------------------------------------------

def test_mixed_age_aca_medicaid_floor_dp_naive_single_parent_and_dual_senior():
    mixed_kwargs = dict(
        trad_bal=500_000.0,
        roth_bal=100_000.0,
        cash_bal=250_000.0,
        target_spend=18_000.0,
        retirement_age=65,
        final_age=72,
        real_return=0.03,
        inflation_rate=0.0,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=70,
        household_size=2,
        state="TX",
        state_tax_rate=0.0,
        filing_status="married_filing_jointly",
        market_premium=12_000.0,
        spouse_age_diff=-3,
        cash_percent_cash=0.0,
        taxable_basis_pct=100.0,
        current_year=2026,
    )
    naive_mixed = simulate_naive_bridge_withdrawal(**mixed_kwargs, avoid_medicaid=True)
    dp_mixed = run_tube_solve_withdrawal(
        **mixed_kwargs,
        avoid_medicaid_for_non_seniors=True,
        do_conversions=False,
    )
    naive_no_topup = simulate_naive_bridge_withdrawal(**mixed_kwargs, avoid_medicaid=False)

    tx_aca_floor = calculate_fpl(2, "TX") * 1.00
    for age in (65, 66, 67):
        idx = age - 65
        assert naive_no_topup[idx].magi < 5_000.0
        assert naive_no_topup[idx].aca_subsidy == pytest.approx(0.0, abs=1.0)
        assert naive_mixed[idx].magi >= tx_aca_floor
        assert naive_mixed[idx].aca_subsidy > 10_000.0
        assert dp_mixed[idx].magi >= tx_aca_floor
        assert dp_mixed[idx].aca_subsidy > 10_000.0
        assert dp_mixed[idx].health_cost < naive_no_topup[idx].health_cost - 10_000.0

    idx_68 = 68 - 65
    assert naive_mixed[idx_68].aca_subsidy == pytest.approx(0.0, abs=1e-6)
    assert naive_mixed[idx_68].total_trad_withdrawal == pytest.approx(0.0, abs=1e-6)
    assert dp_mixed[idx_68].aca_subsidy == pytest.approx(0.0, abs=1e-6)

    # Case B: Single filer age 65 with dependent (household_size=2): n_medicare == 1 (NOT 2!)
    sp_state = AccountState(
        trad_primary_bal=400_000.0,
        trad_younger_bal=0.0,
        roth_bal=50_000.0,
        taxable_bal=200_000.0,
        taxable_basis=200_000.0,
    )
    sp_profile = TaxPlanningProfile(
        filing_status="single",
        state="TX",
        household_size=2,
        birth_year=1961,
        per_person_aca_premium=10_000.0,
        avoid_medicaid=True,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
    )
    sp_base_inputs = YearCashFlowInputs(
        year=2026,
        age=65,
        target_spend=20_000.0,
        r_trad=0.03,
        r_roth=0.03,
        r_taxable=0.03,
        lookback_magi=35_000.0,
    )
    sp_conv = map_target_magi_to_planned_conversion(
        state=sp_state,
        base_inputs=sp_base_inputs,
        profile=sp_profile,
        target_magi=35_000.0,
    )
    assert sp_conv is not None
    _, single_parent_step = execute_annual_decumulation_step(
        sp_state,
        replace(sp_base_inputs, planned_conversion=sp_conv),
        sp_profile,
    )
    gross_trad_sp = single_parent_step.total_trad_withdrawal + single_parent_step.actual_conversion
    fric_expected_1_senior = evaluate_annual_friction_state(
        age=65,
        gross_ordinary_income=gross_trad_sp,
        realized_ltcg=single_parent_step.realized_ltcg,
        total_trad_withdrawal=gross_trad_sp,
        taxable_interest=0.0,
        ss_income=0.0,
        filing_status="single",
        household_size=2,
        state="TX",
        market_premium=10_000.0,
        lookback_magi=35_000.0,
        avoid_medicaid=True,
        num_seniors=1,
    )
    assert single_parent_step.health_cost == pytest.approx(fric_expected_1_senior.health_cost, abs=1.0)
    assert single_parent_step.aca_subsidy > 8_000.0

    dp_single_parent = run_tube_solve_withdrawal(
        trad_bal=400_000.0,
        roth_bal=50_000.0,
        cash_bal=200_000.0,
        target_spend=20_000.0,
        retirement_age=65,
        final_age=72,
        real_return=0.03,
        inflation_rate=0.0,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="TX",
        filing_status="single",
        market_premium=10_000.0,
        avoid_medicaid_for_non_seniors=True,
        do_conversions=False,
        taxable_basis_pct=100.0,
        current_year=2026,
    )
    assert dp_single_parent[0].aca_subsidy > 8_000.0

    # Case C: Dual-senior MFJ
    dual_senior_dp = run_tube_solve_withdrawal(
        trad_bal=400_000.0,
        roth_bal=50_000.0,
        cash_bal=200_000.0,
        target_spend=18_000.0,
        retirement_age=66,
        final_age=72,
        real_return=0.03,
        inflation_rate=0.0,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        market_premium=12_000.0,
        spouse_age_diff=-1,
        avoid_medicaid_for_non_seniors=True,
        do_conversions=False,
        legacy_tax_rate=0.0,
        cash_percent_cash=0.0,
        taxable_basis_pct=100.0,
        current_year=2026,
    )
    assert dual_senior_dp[0].aca_subsidy == pytest.approx(0.0, abs=1e-6)
    assert dual_senior_dp[0].magi < tx_aca_floor
    dual_senior_naive = simulate_naive_bridge_withdrawal(
        trad_bal=400_000.0,
        roth_bal=50_000.0,
        cash_bal=200_000.0,
        target_spend=18_000.0,
        retirement_age=66,
        final_age=72,
        real_return=0.03,
        inflation_rate=0.0,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        market_premium=12_000.0,
        spouse_age_diff=-1,
        avoid_medicaid=True,
        cash_percent_cash=0.0,
        taxable_basis_pct=100.0,
        current_year=2026,
    )
    assert dual_senior_naive[0].aca_subsidy == pytest.approx(0.0, abs=1e-6)
    assert dual_senior_naive[0].total_trad_withdrawal == pytest.approx(0.0, abs=1e-6)

    # Case D: Married Filing Separately -> statutorily ineligible for ACA PTC
    mfs_step = _run_step(
        age=62,
        trad_bal=400_000.0,
        roth_bal=50_000.0,
        taxable_bal=200_000.0,
        taxable_basis=200_000.0,
        r_trad=0.03,
        r_roth=0.03,
        r_taxable=0.03,
        target_spend=15_000.0,
        birth_year=1964,
        state="TX",
        filing_status="married_filing_separately",
        household_size=1,
        market_premium=12_000.0,
        avoid_medicaid=True,
        inflation_rate=0.0,
    )
    assert mfs_step.aca_subsidy == pytest.approx(0.0, abs=1e-6)
    assert mfs_step.w_primary_trad == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 10. Step 7a LTCG-Overshoot Bisection & Net paid_taxable Conservation
# ---------------------------------------------------------------------------

def test_step_7a_ltcg_overshoot_bisection_and_net_paid_taxable_accounting():
    init_taxable = 500_000.0
    init_basis = 100_000.0
    init_unrealized_gain = init_taxable - init_basis

    step = _run_step(
        age=61,
        trad_bal=0.0,
        roth_bal=50_000.0,
        taxable_bal=init_taxable,
        taxable_basis=init_basis,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        target_spend=26_000.0,
        birth_year=1965,
        state="TX",
        state_tax_rate=0.0,
        ss_income=0.0,
        filing_status="single",
        household_size=1,
        market_premium=12_000.0,
        avoid_medicaid=True,
        inflation_rate=0.0,
    )

    gross_step7a_liquidated = step.paid_taxable + step.taxable_overshoot_redeposit
    assert gross_step7a_liquidated < 2_500.0
    assert step.aca_subsidy > 10_000.0
    assert step.paid_taxable + step.paid_roth + step.paid_trad == pytest.approx(step.total_friction, abs=0.01)
    assert init_taxable - step.taxable_bal == pytest.approx(step.w_taxable + step.paid_taxable, abs=0.01)

    ending_unrealized_gain = step.taxable_bal - step.taxable_basis
    assert ending_unrealized_gain + step.realized_ltcg == pytest.approx(init_unrealized_gain, abs=0.01)
    assert 0.0 <= step.taxable_basis <= step.taxable_bal


# ---------------------------------------------------------------------------
# 11. Non-Circular Verifier Tamper Detection When All Schedules Are None
# ---------------------------------------------------------------------------

def test_non_circular_verifiers_detect_tampered_rows_when_schedules_are_none():
    common = dict(
        trad_bal=700_000.0,
        roth_bal=150_000.0,
        cash_bal=150_000.0,
        target_spend=62_000.0,
        retirement_age=60,
        final_age=75,
        real_return=0.04,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        state_tax_rate=0.0,
        filing_status="single",
        market_premium=10_000.0,
        supplemental_income=12_000.0,
        supplemental_income_start_age=62,
        supplemental_income_end_age=66,
        taxable_basis_pct=70.0,
        current_year=2026,
    )

    naive_rows = simulate_naive_bridge_withdrawal(**common, avoid_medicaid=True)
    dp_rows = run_tube_solve_withdrawal(**common, avoid_medicaid_for_non_seniors=True)

    profile = TaxPlanningProfile(
        filing_status="single",
        state="TX",
        household_size=1,
        birth_year=1966,
        per_person_aca_premium=10_000.0,
        avoid_medicaid=True,
    )
    schedules = RetirementSchedules(
        base_spend=62_000.0,
        ss_benefit=28_000.0,
        ss_start_age=67,
        supplemental_income=12_000.0,
        supplemental_start_age=62,
        supplemental_end_age=66,
    )
    verify_trajectory_invariants(naive_rows, profile, schedules=schedules)
    verify_trajectory_invariants(dp_rows, profile, schedules=schedules)

    for tamper_attr, bad_val in [
        ("nontaxable_inflow", 50_000.0),
        ("supplemental_income", 99_000.0),
        ("actual_spend", 75_000.0),
    ]:
        bad_naive = list(naive_rows)
        bad_naive[3] = replace(bad_naive[3], **{tamper_attr: bad_val})
        with pytest.raises(ValueError):
            verify_trajectory_invariants(bad_naive, profile, schedules=schedules)

        bad_dp = list(dp_rows)
        bad_dp[3] = replace(bad_dp[3], **{tamper_attr: bad_val})
        with pytest.raises(ValueError):
            verify_trajectory_invariants(bad_dp, profile, schedules=schedules)


# ---------------------------------------------------------------------------
# 12. Inflation Rate Propagation Through Stage 1, Stage 2 & Alpha Domination
# ---------------------------------------------------------------------------

def test_dp_tube_solve_inflation_rate_propagation_zero_vs_four_pct():
    base_kwargs = dict(
        trad_bal=750_000.0,
        roth_bal=150_000.0,
        cash_bal=300_000.0,
        target_spend=60_000.0,
        retirement_age=62,
        final_age=86,
        real_return=0.04,
        ss_benefit=32_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CA",
        state_tax_rate=6.0,
        filing_status="single",
        market_premium=11_000.0,
        avoid_medicaid_for_non_seniors=True,
        cash_percent_cash=0.50,
        taxable_basis_pct=60.0,
        current_year=2026,
        verify_alpha_domination=True,
    )
    res_inf_0 = run_tube_solve_withdrawal(**base_kwargs, inflation_rate=0.0)
    res_inf_4 = run_tube_solve_withdrawal(**base_kwargs, inflation_rate=0.04)

    assert len(res_inf_0) == len(res_inf_4) == 24
    tot_tax_0 = sum(r.fed_tax + r.state_tax for r in res_inf_0)
    tot_tax_4 = sum(r.fed_tax + r.state_tax for r in res_inf_4)
    assert tot_tax_4 > tot_tax_0 + 500.0


# ---------------------------------------------------------------------------
# 13. Step 7a LTCG Overshoot Conservation, Working-Year Bridge & Headless Cone
# ---------------------------------------------------------------------------

def test_execute_annual_decumulation_step_windfall_and_step7a_ltcg_overshoot_conservation():
    # Set `ss_income == target_spend` so Step 4 `w_taxable == 0` and 100% of Medicare (`$2,434.80`)
    # is settled by Step 7a from Taxable brokerage (whereas when `ss_income >= target_spend + medicare`,
    # unspent SS cash settles Medicare directly with zero stock sale, as verified in Section 3).
    base_step = _run_step(
        age=70,
        trad_bal=350_000.0,
        roth_bal=100_000.0,
        taxable_bal=100_000.0,
        taxable_basis=30_000.0,
        r_trad=0.04,
        r_roth=0.04,
        r_taxable=0.04,
        target_spend=32_000.0,
        birth_year=1956,
        state="FL",
        ss_income=32_000.0,
        filing_status="single",
        household_size=1,
        current_year=2026,
        nontaxable_inflow=0.0,
    )
    windfall_step = _run_step(
        age=70,
        trad_bal=350_000.0,
        roth_bal=100_000.0,
        taxable_bal=100_000.0,
        taxable_basis=30_000.0,
        r_trad=0.04,
        r_roth=0.04,
        r_taxable=0.04,
        target_spend=32_000.0,
        birth_year=1956,
        state="FL",
        ss_income=32_000.0,
        filing_status="single",
        household_size=1,
        current_year=2026,
        nontaxable_inflow=200_000.0,
    )
    assert windfall_step.nontaxable_inflow == pytest.approx(200_000.0)
    assert windfall_step.realized_ltcg < base_step.realized_ltcg
    assert windfall_step.magi < base_step.magi
    assert windfall_step.fed_tax == pytest.approx(0.0, abs=0.05)
    assert windfall_step.taxable_bal == pytest.approx(base_step.taxable_bal + 200_000.0, abs=0.05)
    assert 0.0 <= windfall_step.taxable_basis <= windfall_step.taxable_bal

    init_taxable = 500_000.0
    init_basis = 100_000.0
    cliff_step = _run_step(
        age=61,
        trad_bal=0.0,
        roth_bal=50_000.0,
        taxable_bal=init_taxable,
        taxable_basis=init_basis,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        target_spend=26_000.0,
        birth_year=1965,
        state="TX",
        ss_income=0.0,
        filing_status="single",
        household_size=1,
        market_premium=12_000.0,
        avoid_medicaid=True,
        current_year=2026,
    )
    net_taxable_w = cliff_step.w_taxable + cliff_step.paid_taxable
    assert cliff_step.aca_subsidy > 10_000.0
    assert init_taxable - cliff_step.taxable_bal == pytest.approx(net_taxable_w, abs=0.05)
    assert net_taxable_w == pytest.approx(26_000.0 + cliff_step.total_friction, abs=0.05)
    assert 0.0 <= cliff_step.taxable_basis <= cliff_step.taxable_bal


def test_execute_pre_retirement_working_step_surplus_and_shortfall_sepp():
    surplus_state, surplus_row = execute_pre_retirement_working_step(
        AccountState(
            trad_primary_bal=400_000.0,
            trad_younger_bal=200_000.0,
            roth_bal=150_000.0,
            taxable_bal=100_000.0,
            taxable_basis=75_000.0,
        ),
        year=2026,
        age_1=54,
        age_2=52,
        has_partner=True,
        p1_retired=False,
        p2_retired=False,
        inc_1=160_000.0,
        inc_2=90_000.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=90_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=TaxPlanningProfile(
            filing_status="married_filing_jointly",
            state="CO",
            household_size=2,
            birth_year=1972,
            state_tax_rate=4.4,
            per_person_aca_premium=8_400.0,
            spouse_age_diff=-2,
            enable_sepp=False,
            cash_percent_cash=0.0,
            inflation_rate=0.0,
        ),
        lookback_magi=200_000.0,
        auto_trad_contrib=23_500.0,
        auto_roth_hsa_contrib=14_000.0,
    )
    assert surplus_row.depleted is False
    assert surplus_state.trad_bal == pytest.approx(600_000.0 * 1.05 + 23_500.0, abs=0.05)
    assert surplus_state.roth_bal == pytest.approx(150_000.0 * 1.05 + 14_000.0, abs=0.05)
    assert surplus_state.taxable_bal == pytest.approx(100_000.0 * 1.05 + (250_000.0 - 90_000.0), abs=0.05)
    assert 0.0 <= surplus_state.taxable_basis <= surplus_state.taxable_bal

    shortfall_state, shortfall_row = execute_pre_retirement_working_step(
        AccountState(
            trad_primary_bal=500_000.0,
            trad_younger_bal=0.0,
            roth_bal=10_000.0,
            taxable_bal=15_000.0,
            taxable_basis=12_000.0,
        ),
        year=2026,
        age_1=54,
        age_2=None,
        has_partner=False,
        p1_retired=False,
        p2_retired=True,
        inc_1=25_000.0,
        inc_2=0.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=75_000.0,
        capex_outflow=40_000.0,
        windfall_inflow=0.0,
        real_return=0.04,
        profile=TaxPlanningProfile(
            filing_status="single",
            state="CO",
            household_size=1,
            birth_year=1972,
            state_tax_rate=4.4,
            per_person_aca_premium=8_400.0,
            enable_sepp=True,
            cash_percent_cash=0.0,
            inflation_rate=0.0,
        ),
        lookback_magi=80_000.0,
    )
    assert shortfall_row.depleted is False
    assert shortfall_row.target_spend == pytest.approx(115_000.0, abs=0.01)
    assert shortfall_row.total_trad_withdrawal > 0.0
    assert 0.0 <= shortfall_state.taxable_basis <= shortfall_state.taxable_bal

    mixed_state, mixed_row = execute_pre_retirement_working_step(
        AccountState(
            trad_primary_bal=200_000.0,
            trad_younger_bal=200_000.0,
            roth_bal=0.0,
            taxable_bal=0.0,
            taxable_basis=0.0,
        ),
        year=2026,
        age_1=55,
        age_2=62,
        has_partner=True,
        p1_retired=False,
        p2_retired=True,
        inc_1=20_000.0,
        inc_2=0.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=70_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.0,
        profile=TaxPlanningProfile(
            filing_status="married_filing_jointly",
            state="FL",
            household_size=2,
            birth_year=1971,
            state_tax_rate=0.0,
            per_person_aca_premium=0.0,
            spouse_age_diff=7,
            enable_sepp=False,
            cash_percent_cash=0.0,
            inflation_rate=0.0,
        ),
        lookback_magi=50_000.0,
    )
    assert mixed_row.penalty == pytest.approx(0.0, abs=0.01)
    assert mixed_state.trad_primary_bal == pytest.approx(200_000.0, abs=0.01)
    assert mixed_state.trad_younger_bal < 200_000.0

    _, mixed_sepp_row = execute_pre_retirement_working_step(
        AccountState(
            trad_primary_bal=400_000.0,
            trad_younger_bal=100_000.0,
            roth_bal=0.0,
            taxable_bal=0.0,
            taxable_basis=0.0,
        ),
        year=2026,
        age_1=52,
        age_2=62,
        has_partner=True,
        p1_retired=True,
        p2_retired=False,
        inc_1=0.0,
        inc_2=10_000.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=160_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.0,
        profile=TaxPlanningProfile(
            filing_status="married_filing_jointly",
            state="FL",
            household_size=2,
            birth_year=1974,
            state_tax_rate=0.0,
            per_person_aca_premium=0.0,
            spouse_age_diff=10,
            enable_sepp=True,
            cash_percent_cash=0.0,
            inflation_rate=0.0,
        ),
        lookback_magi=50_000.0,
    )
    # Under IRC §72(t)(4) mandatory fixed SEPP per owner, Person 2 (age 62) withdraws $100k penalty-free
    # while Person 1 (age 52) exceeds their $25,811.11 fixed SEPP schedule, busting Person 1's SEPP and
    # triggering the 10% early withdrawal penalty on all of Person 1's Traditional draw.
    expected_p1_sepp = float(calculate_sepp_schedule(400_000.0, 52)["max_annual_payout"])
    assert mixed_sepp_row.total_trad_withdrawal - 100_000.0 > expected_p1_sepp
    expected_penalized = max(0.0, mixed_sepp_row.total_trad_withdrawal - 100_000.0)
    assert mixed_sepp_row.penalty == pytest.approx(expected_penalized * 0.10, abs=0.05)

    sr_state, sr_row = execute_pre_retirement_working_step(
        AccountState(
            trad_primary_bal=300_000.0,
            trad_younger_bal=200_000.0,
            roth_bal=100_000.0,
            taxable_bal=100_000.0,
            taxable_basis=60_000.0,
        ),
        year=2026,
        age_1=66,
        age_2=61,
        has_partner=True,
        p1_retired=True,
        p2_retired=False,
        inc_1=0.0,
        inc_2=140_000.0,
        ss_income=36_000.0,
        pension_income=0.0,
        working_spend=60_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=-0.20,
        profile=TaxPlanningProfile(
            filing_status="married_filing_jointly",
            state="FL",
            household_size=2,
            birth_year=1960,
            state_tax_rate=0.0,
            per_person_aca_premium=0.0,
            spouse_age_diff=-5,
            enable_sepp=False,
            cash_percent_cash=0.0,
            inflation_rate=0.0,
        ),
        lookback_magi=280_000.0,
    )
    assert sr_row.irmaa_tier == 2
    assert sr_row.irmaa_cost == pytest.approx(2_884.80, abs=0.01)
    assert sr_row.health_cost == pytest.approx(2_434.80 + 2_884.80, abs=0.01)
    assert sr_row.agi == pytest.approx((140_000.0 / 0.75) + 30_600.0, abs=0.01)
    grown_total = (300_000.0 + 200_000.0 + 100_000.0 + 100_000.0) * 0.80
    expected_end_total = (
        grown_total
        + 140_000.0
        + 36_000.0
        - sr_row.total_friction
        - 60_000.0
    )
    assert sr_row.total_bal == pytest.approx(expected_end_total, abs=0.05)
    assert 0.0 <= sr_state.taxable_basis <= sr_state.taxable_bal


def test_simulate_stochastic_decumulation_cone_fixed_vs_dynamic_and_lumpy_capex():
    spend_sched = {65: 153_000.0, 68: 60_000.0}
    nontax_sched = {68: 220_000.0}
    supp_sched = {63: 24_000.0, 64: 24_000.0, 65: 42_000.0}

    common = dict(
        trad_bal=950_000.0,
        roth_bal=220_000.0,
        cash_bal=300_000.0,
        taxable_basis_pct=73.3333,
        base_spend=78_000.0,
        retirement_age=63,
        final_age=85,
        real_return=0.045,
        volatility=0.12,
        ss_benefit=36_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=24_000.0,
        spouse_ss_start_age=67,
        household_size=2,
        state="CO",
        filing_status="married_filing_jointly",
        per_person_market_premium=9_600.0,
        spouse_age_diff=-3,
        younger_spouse_trad_share=350_000.0 / 950_000.0,
        enable_sepp=False,
        state_tax_rate=4.4,
        stocks_share=0.60,
        bonds_share=0.30,
        cash_share=0.10,
        planned_conversions={63: 20_000.0, 64: 20_000.0},
        age_spend_schedule=spend_sched,
        age_nontaxable_inflow_schedule=nontax_sched,
        age_supplemental_income_schedule=supp_sched,
        runs=30,
        start_year=2026,
        seed=42,
    )

    cone_fixed = simulate_stochastic_decumulation_cone(**common, spending_policy="fixed")
    cone_dyn = simulate_stochastic_decumulation_cone(**common, spending_policy="dynamic")

    for cone, expected_pol in [(cone_fixed, "fixed"), (cone_dyn, "dynamic")]:
        assert cone.spending_policy == expected_pol
        assert len(cone.years) == 23
        assert 0.0 <= cone.survival_rate_pct <= 100.0
        assert cone.survival_rate_pct + cone.depletion_probability_pct == pytest.approx(100.0, abs=0.1)
        for p10, p25, p50, p75, p90 in zip(cone.p10, cone.p25, cone.p50, cone.p75, cone.p90):
            assert p10 <= p25 <= p50 <= p75 <= p90 + 1e-6

    assert cone_dyn.spending_p50[2] > cone_dyn.spending_p50[1] + 60_000.0

    zero_spend_cone = simulate_stochastic_decumulation_cone(
        trad_bal=200_000.0,
        roth_bal=100_000.0,
        cash_bal=50_000.0,
        taxable_basis_pct=80.0,
        base_spend=0.0,
        retirement_age=65,
        final_age=72,
        real_return=0.04,
        volatility=0.10,
        runs=12,
        start_year=2026,
        seed=42,
    )
    assert all(v == 0.0 for v in zero_spend_cone.spending_p50)


def test_p1_18_capex_raw_cost_sign_convention() -> None:
    """
    Verifies P1-18: raw `"cost"` fallback in `_extract_capex_outflow_and_windfall`
    and `_format_capex_fields_for_row` follows SQLite `capex_items.cost` sign
    semantics (`cost < 0` purchase outlay, `cost > 0` windfall inflow).
    """
    from ebenezer.finance.decumulation import _format_capex_fields_for_row
    from ebenezer.finance.working_accumulation_step import extract_capex_outflow_and_windfall

    assert extract_capex_outflow_and_windfall({"year": 2026, "cost": -28_000.0}) == pytest.approx(
        (28_000.0, 0.0, 0.0)
    )
    assert extract_capex_outflow_and_windfall({"year": 2026, "cost": 15_000.0}) == pytest.approx(
        (0.0, 15_000.0, 0.0)
    )
    assert _format_capex_fields_for_row({"cost": -28_000.0}) == (
        28_000.0,
        0.0,
        0.0,
        ["Scheduled purchase ($28,000)"],
    )
    assert _format_capex_fields_for_row({"cost": 15_000.0}) == (
        0.0,
        15_000.0,
        0.0,
        ["Scheduled inflow (+$15,000 inflow)"],
    )

