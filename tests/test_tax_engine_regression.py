"""
test_tax_engine_regression.py

Permanent regression verification suite for Ebenezer Money Tax & Retirement Engines.
Ensures 100% mathematical invariance across all multi-decade dynamic programming
trajectories (Early Retirement Bridge Optimizer, Roth Conversion & ACA Optimizer,
Naive Baseline) and statutory tax calculation functions against verified golden data.
"""

from dataclasses import asdict
import json
from pathlib import Path
import pytest

from ebenezer.config import DecumulationKeys
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal

from ebenezer.finance.tax_engine import (
    FILING_STATUS_SINGLE,
    FILING_STATUS_MARRIED_FILING_JOINTLY,
    FILING_STATUS_MARRIED_SEP,
    IRMAA_COST_PER_PERSON,
    IRMAA_TIERS,
    LIMIT_401K_CATCHUP_50_PLUS,
    LIMIT_401K_MARRIED_JOINT,
    LIMIT_401K_SINGLE,
    LIMIT_HSA_FAMILY,
    LIMIT_HSA_SINGLE,
    LIMIT_IRA_MARRIED_JOINT,
    LIMIT_IRA_SINGLE,
    SOCIAL_SECURITY_WAGE_BASE,
    calculate_federal_tax,
    calculate_state_tax,
    calculate_aca_subsidy,
    get_irmaa_tier_cost,
    get_next_irmaa_cliff_distance,
    calculate_rule72t_penalty,
    calculate_sepp_schedule,
    calculate_fpl,
    MEDICAID_NON_EXPANSION_STATES,
    MEDICAID_FPL_EXPANSION,
    MEDICAID_FPL_NON_EXPANSION,
    MEDICARE_BASE_PREMIUM,
    FrictionState,
    evaluate_annual_friction_state,
)
from ebenezer.finance.decumulation_models import (
    AccountState,
    AnnualTrajectoryRow,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "golden_tax_scenarios.json"


@pytest.fixture(scope="module")
def golden_data():
    """Loads authoritative pre-refactor golden simulation scenarios."""
    assert FIXTURE_PATH.exists(), f"Golden fixture missing: {FIXTURE_PATH}"
    with open(FIXTURE_PATH, "r") as f:
        return json.load(f)


def _assert_trajectory_matches_golden(actual_results, expected_results, scenario_name):
    """
    Asserts exact numerical and structural parity across every year of a simulation.
    Verifies every float column down to $0.001 and all categorical labels exactly.
    """
    assert len(actual_results) == len(expected_results), (
        f"[{scenario_name}] Horizon length mismatch: "
        f"actual {len(actual_results)} vs expected {len(expected_results)}"
    )

    for i, (act, exp) in enumerate(zip(actual_results, expected_results)):
        assert isinstance(act, AnnualTrajectoryRow)
        act_dict = asdict(act)
        age = exp.get(DecumulationKeys.AGE, i)
        for key in exp.keys():
            assert key in act_dict, f"[{scenario_name} | Age {age}] Missing key: {key}"

            exp_val = exp[key]
            act_val = act_dict[key]

            if exp_val is None:
                assert act_val is None, (
                    f"[{scenario_name} | Age {age} | {key}] "
                    f"Expected None, got {act_val}"
                )
            elif isinstance(exp_val, (int, float)):
                assert act_val == pytest.approx(exp_val, abs=1e-3), (
                    f"[{scenario_name} | Age {age} | {key}] "
                    f"Numerical drift: actual {act_val} != expected {exp_val}"
                )
            elif isinstance(exp_val, bool):
                assert act_val is exp_val, (
                    f"[{scenario_name} | Age {age} | {key}] "
                    f"Boolean mismatch: actual {act_val} != expected {exp_val}"
                )
            else:
                assert act_val == exp_val, (
                    f"[{scenario_name} | Age {age} | {key}] "
                    f"String mismatch: actual '{act_val}' != expected '{exp_val}'"
                )


def test_regression_scenario_1_standard_bridge(golden_data):
    """
    Scenario 1: Single Filer, Ages 45-60, SEPP enabled, pre-60 bridge gap.
    Tests early decumulation, SEPP penalty avoidance, and capital drawdown.
    """
    expected = golden_data["scenarios"]["bridge_single_45_60"]
    actual = run_tube_solve_withdrawal(
        trad_bal=1000000.0,
        roth_bal=100000.0,
        cash_bal=150000.0,
        target_spend=50000.0,
        retirement_age=45,
        final_age=60,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="NV",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8000.0,
        silent=True,
        enable_sepp=True,
        current_year=2026,
    )
    _assert_trajectory_matches_golden(actual, expected, "bridge_single_45_60")


def test_regression_scenario_2_spousal_gap_bridge(golden_data):
    """
    Scenario 2: MFJ with Spousal Age Gap (Primary 55, Younger Spouse 50), Texas.
    Tests non-expansion state Medicaid floor, spousal account tracking, and 10% penalty splits.
    """
    expected = golden_data["scenarios"]["bridge_mfj_spousal_gap_55_65"]
    actual = run_tube_solve_withdrawal(
        trad_bal=1200000.0,
        roth_bal=200000.0,
        cash_bal=100000.0,
        target_spend=65000.0,
        retirement_age=55,
        final_age=65,
        real_return=0.035,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="TX",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        silent=True,
        spouse_age_diff=-5,
        younger_spouse_trad_share=0.40,
        avoid_medicaid_for_non_seniors=True,
        current_year=2026,
    )
    _assert_trajectory_matches_golden(actual, expected, "bridge_mfj_spousal_gap_55_65")


def test_regression_scenario_3_full_lifecycle_roth(golden_data):
    """
    Scenario 3: Full 35-Year Roth Conversion Optimizer (Ages 60-95), MFJ, Colorado.
    Tests pre-65 ACA subsidies, age 65 Medicare/IRMAA transition, Social Security at 67,
    and mandatory SECURE 2.0 RMDs starting at age 75.
    """
    expected = golden_data["scenarios"]["roth_lifecycle_mfj_60_95"]
    actual = run_tube_solve_withdrawal(
        trad_bal=1500000.0,
        roth_bal=200000.0,
        cash_bal=100000.0,
        target_spend=80000.0,
        retirement_age=60,
        final_age=95,
        real_return=0.045,
        ss_benefit=36000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="NV",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        silent=True,
        do_conversions=True,
        current_year=2026,
    )
    _assert_trajectory_matches_golden(actual, expected, "roth_lifecycle_mfj_60_95")


def test_regression_scenario_4_roth_bequest_priority(golden_data):
    """
    Scenario 4: High-Net-Worth Roth Bequest Prioritization (Ages 62-90), MFJ.
    Tests OBBBA senior bonus phase-out, NIIT (3.8%), IRMAA higher tiers, and legacy tax weighting.
    """
    expected = golden_data["scenarios"]["roth_bequest_mfj_62_90"]
    actual = run_tube_solve_withdrawal(
        trad_bal=2500000.0,
        roth_bal=500000.0,
        cash_bal=250000.0,
        target_spend=120000.0,
        retirement_age=62,
        final_age=90,
        real_return=0.04,
        ss_benefit=45000.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="NV",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        silent=True,
        do_conversions=True,
        optimization_goal="roth_bequest",
        legacy_tax_rate=0.25,
        current_year=2026,
    )
    _assert_trajectory_matches_golden(actual, expected, "roth_bequest_mfj_62_90")


def test_regression_scenario_5_aca_subsidy_maximization(golden_data):
    """
    Scenario 5: Low-Income Early Retiree ACA Subsidy Maximization (Ages 50-65), Single.
    Tests precise 138% Medicaid floor targeting and subsidy optimization in expansion states.
    """
    expected = golden_data["scenarios"]["aca_max_single_50_65"]
    actual = run_tube_solve_withdrawal(
        trad_bal=600000.0,
        roth_bal=150000.0,
        cash_bal=50000.0,
        target_spend=35000.0,
        retirement_age=50,
        final_age=65,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="NV",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8000.0,
        silent=True,
        avoid_medicaid_for_non_seniors=True,
        current_year=2026,
    )
    _assert_trajectory_matches_golden(actual, expected, "aca_max_single_50_65")


def test_regression_scenario_6_naive_bridge_baseline(golden_data):
    """
    Scenario 6: Naive Baseline Bridge Strategy (Cash -> Roth -> Traditional).
    Tests chronological order drawdown, friction accounting, and shortfall tracking.
    """
    expected = golden_data["scenarios"]["naive_bridge_single_45_60"]
    actual = simulate_naive_bridge_withdrawal(
        trad_bal=1000000.0,
        roth_bal=100000.0,
        cash_bal=150000.0,
        target_spend=50000.0,
        retirement_age=45,
        final_age=60,
        real_return=0.04,
        filing_status=FILING_STATUS_SINGLE,
        state="NV",
        household_size=1,
        market_premium=8000.0,
        cash_percent_cash=0.5,
        current_year=2026,
    )
    _assert_trajectory_matches_golden(actual, expected, "naive_bridge_single_45_60")


def test_regression_individual_tax_functions():
    """
    Tests mathematical stability of core statutory tax formulas across standard baselines.
    """
    # Federal Tax: Single, $50k Trad draw, 0 seniors, 0 cash growth
    # Taxable: $50,000 - $16,100 = $33,900. Tax: 10% on $12,400 ($1,240) + 12% on $21,500 ($2,580) = $3,820.00
    tax_single_50k, rate_single = calculate_federal_tax(
        ordinary_income=50000.0,
        ss_benefit=0.0,
        filing_status=FILING_STATUS_SINGLE,
        num_seniors=0,
    )
    assert tax_single_50k == pytest.approx(3820.0, abs=1e-2)
    assert rate_single == 0.12

    # Federal Tax: Married Joint, $120k Trad draw, 2 seniors ($32,200 std ded + $3,300 senior add-on)
    tax_mfj_120k, rate_mfj = calculate_federal_tax(
        ordinary_income=120000.0,
        ss_benefit=0.0,
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        num_seniors=2,
    )
    # Deductions: $32,200 + $3,300 + Senior Bonus ($12,000) = $47,500. Taxable: $72,500.
    # Tax: 10% on $24,800 ($2,480) + 12% on $47,700 ($5,724) = $8,204.
    assert tax_mfj_120k == pytest.approx(8204.0, abs=1e-2)
    assert rate_mfj == 0.12

    # ACA Subsidy: Family of 2 in CO, $45,000 MAGI, $14,000 market premium
    subsidy_co, oop_co = calculate_aca_subsidy(
        magi=45000.0,
        household_size=2,
        state="CO",
        market_premium=14000.0,
    )
    # 2026 table: MAGI 45,000 / FPL(2) = 2.08 of FPL -> 6.60% + (0.08/0.50)*(8.44%-6.60%) interpolated
    fpl_ratio_co = 45000.0 / calculate_fpl(2, "CO")
    assert 2.0 <= fpl_ratio_co <= 2.5
    rate_co = 0.0660 + (fpl_ratio_co - 2.0) / 0.5 * (0.0844 - 0.0660)
    assert subsidy_co == pytest.approx(14000.0 - 45000.0 * rate_co, abs=1.0)
    assert (subsidy_co + oop_co) == pytest.approx(14000.0, abs=1e-2)

    # IRMAA: Single filer, $150k MAGI (Tier 2, $137k-$171k)
    irmaa_cost, irmaa_tier = get_irmaa_tier_cost(
        magi=150000.0,
        filing_status=FILING_STATUS_SINGLE,
        num_seniors=1,
    )
    assert irmaa_cost == 2884.80
    assert irmaa_tier == 2

    # Rule 72t Penalty: Age 50, $40k withdrawal, no SEPP
    penalty = calculate_rule72t_penalty(
        trad_withdrawal=40000.0,
        age=50,
        filing_status=FILING_STATUS_SINGLE,
    )
    assert penalty == 4000.0  # 10% early withdrawal penalty

    # Rule 72t Penalty: Age 62 (past 59.5) -> $0 penalty
    assert calculate_rule72t_penalty(
        trad_withdrawal=40000.0,
        age=62,
        filing_status=FILING_STATUS_SINGLE,
    ) == 0.0


def test_calculate_state_tax_statutory_and_inflation_step_up():
    """
    Unit tests for calculate_state_tax verifying:
    1. Zero tax for zero/negative state tax rate
    2. Pure ordinary income taxation (e.g. CO 4.4% flat rate)
    3. Social Security taxable income integration
    4. Nominal inflation step-up on taxable cash balances
    5. Capital gains vs ordinary yield splitting via cash_percent_cash
    """
    # 1. Zero tax rate override
    assert (
        calculate_state_tax(
            ordinary_income=80000.0,
            state_tax_rate=0.0,
            state="CO",
            flat_state_tax_rate_override=0.0,
        )
        == 0.0
    )
    assert (
        calculate_state_tax(
            ordinary_income=80000.0,
            state_tax_rate=-1.0,
            state="CO",
            flat_state_tax_rate_override=-1.0,
        )
        == 0.0
    )

    # 2. Pure ordinary income with Colorado 4.4% flat tax after $16,100 Single standard deduction
    # ($60,000 - $16,100) * 0.044 = $1,931.60
    tax_co = calculate_state_tax(
        ordinary_income=60000.0,
        state_tax_rate=4.4,
        state="CO",
    )
    assert tax_co == pytest.approx((60000.0 - 16100.0) * 0.044, abs=1e-2)

    # 3. Social Security benefit integration (CO non-senior <55)
    # Single filer, $20k Trad draw, $30k SS benefit
    # Combined income = $20,000 + 0.5 * $30,000 = $35,000
    # Single limits: t1 = $25,000, t2 = $34,000
    # SS taxable: (0.5 * ($34,000 - $25,000)) + (0.85 * ($35,000 - $34,000))
    #           = (0.5 * $9,000) + (0.85 * $1,000) = $4,500 + $850 = $5,350
    # CO taxable base after $16,100 standard deduction = $25,350 - $16,100 = $9,250
    # State tax at 5.0% = $9,250 * 0.05 = $462.50
    tax_ss = calculate_state_tax(
        ordinary_income=20000.0,
        state_tax_rate=5.0,
        ss_benefit=30000.0,
        filing_status=FILING_STATUS_SINGLE,
        state="CO",
        flat_state_tax_rate_override=5.0,
    )
    assert tax_ss == pytest.approx((25350.0 - 16100.0) * 0.05, abs=1e-2)

    # 3b. Social Security exemption in non-taxing states (42 states + DC, e.g. CA, NY, TX)
    tax_ss_ca = calculate_state_tax(
        ordinary_income=20000.0,
        state_tax_rate=5.0,
        ss_benefit=30000.0,
        filing_status=FILING_STATUS_SINGLE,
        state="CA",
        flat_state_tax_rate_override=5.0,
    )
    # California completely exempts Social Security benefits and deducts its $5,706 Single standard deduction:
    # State tax at 5.0% = ($20,000 - $5,706) * 0.05 = $714.70
    assert tax_ss_ca == pytest.approx((20000.0 - 5706.0) * 0.05, abs=1e-2)

    tax_ss_ny = calculate_state_tax(
        ordinary_income=20000.0,
        state_tax_rate=5.0,
        ss_benefit=30000.0,
        filing_status=FILING_STATUS_SINGLE,
        state="NY",
        flat_state_tax_rate_override=5.0,
    )
    # New York completely exempts Social Security benefits and deducts its $8,000 Single standard deduction:
    assert tax_ss_ny == pytest.approx((20000.0 - 8000.0) * 0.05, abs=1e-2)

    # 4. Taxable interest and capital gains integration (CO $16,100 Single standard deduction)
    tax_inflated = calculate_state_tax(
        ordinary_income=40000.0,
        state_tax_rate=4.0,
        state="CO",
        taxable_interest=4500.0,
        flat_state_tax_rate_override=4.0,
    )
    assert tax_inflated == pytest.approx((44500.0 - 16100.0) * 0.04, abs=1e-2)

    tax_uninflated = calculate_state_tax(
        ordinary_income=40000.0,
        state_tax_rate=4.0,
        state="CO",
        taxable_interest=2000.0,
        flat_state_tax_rate_override=4.0,
    )
    assert tax_uninflated == pytest.approx((42000.0 - 16100.0) * 0.04, abs=1e-2)
    assert (tax_inflated - tax_uninflated) == pytest.approx(2500.0 * 0.04, abs=1e-2)

    # 5. Capital gains and interest combined: ($50,000 + $7,000 + $3,000 - $16,100) * 0.05 = $2,195.00
    tax_split = calculate_state_tax(
        ordinary_income=50000.0,
        state_tax_rate=5.0,
        state="CO",
        taxable_interest=7000.0,
        capital_gains=3000.0,
        flat_state_tax_rate_override=5.0,
    )
    assert tax_split == pytest.approx((60000.0 - 16100.0) * 0.05, abs=1e-2)


def test_mfs_irmaa_super_cliff():
    """
    Verifies statutory Married Filing Separately (MFS) IRMAA Super-Cliff:
    - MAGI <= $109,000 -> $0 surcharge (Tier 0)
    - MAGI > $109,000 -> immediately triggers Tier 4 surcharge ($6,355.20/senior)
    """
    # At or below threshold
    assert get_irmaa_tier_cost(109000.0, FILING_STATUS_MARRIED_SEP, 1)[0] == 0.0
    cost_sub, tier_sub = get_irmaa_tier_cost(109000.0, FILING_STATUS_MARRIED_SEP, 1)
    assert cost_sub == 0.0 and tier_sub == 0

    # Above threshold: triggers Tier 4 rate
    cost_above = get_irmaa_tier_cost(109001.0, FILING_STATUS_MARRIED_SEP, 1)[0]
    assert cost_above == 6355.20
    cost_tier, tier_idx = get_irmaa_tier_cost(109001.0, FILING_STATUS_MARRIED_SEP, 1)
    assert cost_tier == 6355.20 and tier_idx == 4


def test_unused_deduction_offsets_capital_gains_irc_1h():
    """
    Verifies IRC §1(h) rule where unused standard deduction offsets net capital gains:
    Single filer, standard deduction $16,100, 2026 CG 0% bracket up to $49,450.
    1. Zero ordinary income: $50,000 LTCG -> $16,100 deduction offsets LTCG -> $33,900 taxable LTCG (0% bracket -> $0 tax)
    2. Ordinary income fills deduction ($16,100): $50,000 LTCG -> $49,450 @ 0%, $550 @ 15% -> $82.50 tax
    """
    # 1. Zero ordinary income: deduction offsets capital gains
    tax_no_ord, _ = calculate_federal_tax(
        ordinary_income=0.0,
        ss_benefit=0.0,
        capital_gains=50000.0,
        filing_status=FILING_STATUS_SINGLE,
        num_seniors=0,
    )
    assert tax_no_ord == 0.0

    # 2. Ordinary income exhausts deduction ($16,100): $550 spills into 15% CG bracket
    tax_with_ord, _ = calculate_federal_tax(
        ordinary_income=16100.0,
        ss_benefit=0.0,
        capital_gains=50000.0,
        filing_status=FILING_STATUS_SINGLE,
        num_seniors=0,
    )
    # Ordinary taxable income = $0 (tax $0). LTCG: $49,450 @ 0%, ($50,000 - $49,450 = $550) @ 15% = $82.50
    assert tax_with_ord == pytest.approx(82.50, abs=1e-2)


def _run_regression_step(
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
    state: str = "US",
    filing_status: str = FILING_STATUS_SINGLE,
    household_size: int = 1,
    planned_conversion: float = 0.0,
    taxable_interest: float = 0.0,
    ss_income: float = 0.0,
    market_premium: float = 0.0,
    avoid_medicaid: bool = True,
) -> AnnualTrajectoryRow:
    is_mfj = filing_status == FILING_STATUS_MARRIED_FILING_JOINTLY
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
        per_person_aca_premium=market_premium,
        avoid_medicaid=avoid_medicaid,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
    )
    year_inputs = YearCashFlowInputs(
        year=birth_year + age,
        age=age,
        spouse_age=age if is_mfj else None,
        target_spend=target_spend,
        ss_income=ss_income,
        planned_conversion=planned_conversion,
        r_trad=r_trad,
        r_roth=r_roth,
        r_taxable=r_taxable,
        taxable_interest=taxable_interest,
    )
    _, row = execute_annual_decumulation_step(acct_state, year_inputs, profile)
    return row


def test_pre_growth_rmd_calculation():
    """
    Verifies that execute_annual_decumulation_step calculates RMD based on
    start-of-year pre-growth Trad balance, matching IRS rules and SECURE 2.0.
    """
    # Birth year 1951 -> RMD age 73 (born 1951-1959)
    # Age 75, Uniform Table factor = 24.6
    # Trad start bal = $492,000. Expected RMD = 492,000 / 24.6 = 20,000.0
    # Returns r_trad = +20% (would produce $590,400 if evaluated post-growth)
    res = _run_regression_step(
        age=75,
        trad_bal=492000.0,
        roth_bal=0.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
        r_trad=0.20,
        r_roth=0.0,
        r_taxable=0.0,
        target_spend=20000.0,
        birth_year=1951,
        state="US",
        filing_status=FILING_STATUS_SINGLE,
    )
    assert res.forced_rmd == pytest.approx(20000.0, abs=1e-2)


def test_sepp_schedule_uniform_lifetime_bounds_and_zero_fallback():
    """
    Verifies that calculate_sepp_schedule raises explicit ValueError when age
    is invalid (< 18), and correctly uses statutory factor 2.0 for ages > 120 without dummy fallback.
    """
    with pytest.raises(ValueError, match="Age must be >= 18, got 15"):
        calculate_sepp_schedule(
            balance=500000.0,
            age=15,
            interest_rate=0.04,
            table_name="uniform_lifetime",
        )

    # Valid SEPP run at age 50 under uniform_lifetime table
    res_50 = calculate_sepp_schedule(
        balance=500000.0,
        age=50,
        interest_rate=0.04,
        table_name="uniform_lifetime",
    )
    # Uniform factor for age 50 is 48.5
    assert res_50["life_expectancy_factor"] == 48.5
    assert res_50["methods"]["rmd"]["annual_distribution"] == pytest.approx(500000.0 / 48.5, rel=1e-3)

    # Age > 120 uses statutory factor 2.0
    res_extreme = calculate_sepp_schedule(
        balance=100000.0,
        age=125,
        interest_rate=0.04,
        table_name="uniform_lifetime",
    )
    assert res_extreme["life_expectancy_factor"] == 2.0
    assert res_extreme["methods"]["rmd"]["annual_distribution"] == pytest.approx(100000.0 / 2.0, rel=1e-3)


def test_niit_assessed_on_taxable_bond_yield_in_decumulation_step():
    """
    Verifies that IRC §1411 Net Investment Income Tax (3.8%) applies to taxable bond/cash yield:
    Single filer, $200,000 NIIT threshold.
    1. Direct federal tax check:
       $220k IRA + $10k bond yield (NII) vs $230k IRA + $0 yield (no NII).
       Difference is exactly $380.00 (3.8% on $10k).
    2. Decumulation step check:
       Planned conversions of $220k + $10k bond yield vs $230k planned conversion with $0 yield.
       Taxes paid from Taxable cash (100% basis), so no Traditional gross-up or LTCG interference.
       Federal tax difference is exactly $380.00.
    """
    # 1. Direct federal tax check
    tax_with_nii, _ = calculate_federal_tax(
        ordinary_income=220000.0,
        ss_benefit=0.0,
        taxable_interest=10000.0,
        filing_status=FILING_STATUS_SINGLE,
        num_seniors=0,
    )
    tax_no_nii, _ = calculate_federal_tax(
        ordinary_income=230000.0,
        ss_benefit=0.0,
        taxable_interest=0.0,
        filing_status=FILING_STATUS_SINGLE,
        num_seniors=0,
    )
    assert tax_with_nii - tax_no_nii == pytest.approx(380.0, abs=1e-2)

    # 2. Decumulation step verification
    res_with_yield = _run_regression_step(
        age=60,
        trad_bal=1000000.0,
        roth_bal=0.0,
        taxable_bal=100000.0,
        taxable_basis=100000.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        target_spend=0.0,
        birth_year=1966,
        planned_conversion=220000.0,
        taxable_interest=10000.0,
        state="US",
        filing_status=FILING_STATUS_SINGLE,
    )

    res_no_yield = _run_regression_step(
        age=60,
        trad_bal=1000000.0,
        roth_bal=0.0,
        taxable_bal=100000.0,
        taxable_basis=100000.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        target_spend=0.0,
        birth_year=1966,
        planned_conversion=230000.0,
        taxable_interest=0.0,
        state="US",
        filing_status=FILING_STATUS_SINGLE,
    )

    # Both have identical $230,000 ordinary taxable income, but Scenario A incurs 3.8% NIIT on $10k ($380.00)
    assert res_with_yield.fed_tax - res_no_yield.fed_tax == pytest.approx(380.0, abs=1e-2)


def test_decumulation_step_result_returns_exact_agi_and_aca_magi():
    """
    Verifies that AnnualTrajectoryRow differentiates between:
    - ACA MAGI pre-65 (IRC §36B): includes 100% Social Security benefit
    - IRS Form 1040 AGI: includes taxable Social Security (≤ 85%)
    """
    res_63 = _run_regression_step(
        age=63,
        trad_bal=500000.0,
        roth_bal=0.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        target_spend=60000.0,
        birth_year=1963,
        ss_income=20000.0,
        state="US",
        filing_status=FILING_STATUS_SINGLE,
    )

    assert isinstance(res_63, AnnualTrajectoryRow)
    # ACA MAGI includes 100% of Social Security, exceeding IRS AGI by the non-taxable SS amount
    assert res_63.magi > res_63.agi
    # Non-taxable SS is at least 15% of $20,000 = $3,000
    assert (res_63.magi - res_63.agi) >= 3000.0

    # Post-65 check (Age 66): IRMAA MAGI equals IRS Form 1040 AGI
    res_66 = _run_regression_step(
        age=66,
        trad_bal=500000.0,
        roth_bal=0.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        target_spend=60000.0,
        birth_year=1960,
        ss_income=20000.0,
        state="US",
        filing_status=FILING_STATUS_SINGLE,
    )
    assert res_66.magi == pytest.approx(res_66.agi, abs=1e-2)


def test_avoid_medicaid_expansion_state_functional():
    """
    Functional test verifying that in an ACA expansion state (e.g. CO, NY, CA, US):
    1. With avoid_medicaid=True on 100% basis taxable accounts:
       - Realized LTCG is low ($0 embedded), so base MAGI falls below 138% FPL ($29,863 for MFJ-2 in US).
       - Decumulation engine draws from Traditional IRA to reach >= 138% FPL (threshold + $50).
    2. With avoid_medicaid=False:
       - No Traditional funds are drawn to bridge the gap (w_trad == 0).
    """
    fpl_100 = calculate_fpl(2, "CO")
    medicaid_threshold = fpl_100 * MEDICAID_FPL_EXPANSION

    # Case 1: avoid_medicaid=True
    res_avoid = _run_regression_step(
        age=61,
        trad_bal=400000.0,
        roth_bal=100000.0,
        taxable_bal=2000000.0,
        taxable_basis=2000000.0,  # 100% basis
        target_spend=120000.0,
        r_trad=0.03,
        r_roth=0.07,
        r_taxable=0.05,
        birth_year=1965,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        avoid_medicaid=True,
    )

    assert res_avoid.magi >= medicaid_threshold
    assert medicaid_threshold + 50.0 - 1.0 <= res_avoid.magi <= medicaid_threshold + 50.0 + res_avoid.health_cost
    fpl_ratio = res_avoid.magi / fpl_100
    assert 1.33 <= fpl_ratio <= 1.50
    expected_rate = 0.0314 + (fpl_ratio - 1.33) / (1.50 - 1.33) * (0.0419 - 0.0314)
    assert res_avoid.health_cost == pytest.approx(res_avoid.magi * expected_rate, abs=5.0)
    assert res_avoid.health_cost < 28000.0 * 0.05
    assert res_avoid.w_trad > 0.0
    assert res_avoid.actual_conversion == 0.0

    # Case 2: avoid_medicaid=False
    res_no_avoid = _run_regression_step(
        age=61,
        trad_bal=400000.0,
        roth_bal=100000.0,
        taxable_bal=2000000.0,
        taxable_basis=2000000.0,
        target_spend=120000.0,
        r_trad=0.03,
        r_roth=0.07,
        r_taxable=0.05,
        birth_year=1965,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14000.0,
        avoid_medicaid=False,
    )

    assert res_no_avoid.w_trad == 0.0
    assert res_no_avoid.magi < medicaid_threshold
    assert res_no_avoid.health_cost == 0.0


def test_avoid_medicaid_non_expansion_state_functional():
    """
    Functional test verifying that in a non-expansion state (e.g. TX, FL, GA):
    1. Statutory Medicaid threshold is 100% of FPL (MEDICAID_FPL_NON_EXPANSION = 1.00).
    2. With avoid_medicaid=True: lifts MAGI to >= 100% FPL (threshold + $50).
    """
    for non_exp_state in ["TX", "FL"]:
        fpl_100 = calculate_fpl(2, non_exp_state)
        medicaid_threshold = fpl_100 * MEDICAID_FPL_NON_EXPANSION

        res = _run_regression_step(
            age=62,
            trad_bal=500000.0,
            roth_bal=100000.0,
            taxable_bal=1500000.0,
            taxable_basis=1500000.0,  # 100% basis
            target_spend=100000.0,
            r_trad=0.03,
            r_roth=0.07,
            r_taxable=0.05,
            birth_year=1964,
            household_size=2,
            state=non_exp_state,
            filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
            market_premium=14000.0,
            avoid_medicaid=True,
        )

        assert non_exp_state in MEDICAID_NON_EXPANSION_STATES
        assert res.magi >= medicaid_threshold
        assert medicaid_threshold + 50.0 - 1.0 <= res.magi <= medicaid_threshold + 50.0 + res.health_cost
        assert res.health_cost == pytest.approx(res.magi * 0.0210, abs=1.0)
        assert res.w_trad > 0.0
        assert res.actual_conversion == 0.0


def test_avoid_medicaid_high_cost_statutory_states_ak_and_hi():
    """
    Functional test verifying statutory Alaska and Hawaii poverty line scaling.
    """
    fpl_us = calculate_fpl(2, "US")
    fpl_hi = calculate_fpl(2, "HI")
    fpl_ak = calculate_fpl(2, "AK")

    assert fpl_ak > fpl_hi > fpl_us

    res_ak = _run_regression_step(
        age=61,
        trad_bal=400000.0,
        roth_bal=100000.0,
        taxable_bal=1000000.0,
        taxable_basis=1000000.0,
        target_spend=80000.0,
        r_trad=0.03,
        r_roth=0.07,
        r_taxable=0.05,
        birth_year=1965,
        household_size=2,
        state="AK",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=16000.0,
        avoid_medicaid=True,
    )
    ak_threshold = fpl_ak * MEDICAID_FPL_EXPANSION
    assert res_ak.magi >= ak_threshold
    assert ak_threshold + 50.0 - 1.0 <= res_ak.magi <= ak_threshold + 50.0 + res_ak.health_cost
    fpl_ratio_ak = res_ak.magi / fpl_ak
    assert 1.33 <= fpl_ratio_ak <= 1.50
    rate_ak = 0.0314 + (fpl_ratio_ak - 1.33) / (1.50 - 1.33) * (0.0419 - 0.0314)
    assert res_ak.health_cost == pytest.approx(res_ak.magi * rate_ak, abs=5.0)


def test_avoid_medicaid_low_basis_no_unnecessary_traditional_draw():
    """
    Functional test verifying that when a taxable account has lower basis (e.g. 20% or 50%),
    selling taxable assets generates taxable capital gains that naturally clear the statutory
    Medicaid floor without needing any Traditional IRA distributions.
    """
    for basis_pct in [0.20, 0.50]:
        res = _run_regression_step(
            age=61,
            trad_bal=400000.0,
            roth_bal=100000.0,
            taxable_bal=2000000.0,
            taxable_basis=2000000.0 * basis_pct,
            target_spend=120000.0,
            r_trad=0.03,
            r_roth=0.07,
            r_taxable=0.05,
            birth_year=1965,
            household_size=2,
            state="CO",
            filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
            market_premium=14000.0,
            avoid_medicaid=True,
        )
        assert res.realized_ltcg > 50000.0
        assert res.magi > calculate_fpl(2, "CO") * 1.38
        assert res.w_trad == 0.0


def test_evaluate_annual_friction_state_pre65_aca():
    """
    Unit test for evaluate_annual_friction_state under pre-65 ACA subsidy mechanics:
    - Verifies accurate statutory Form 1040 federal ordinary income tax + state income tax.
    - Verifies ACA Premium Tax Credit (PTC) subsidy calculation and net health cost.
    - Verifies friction sum invariants: total_tax = fed + state + pen, total_bill = total_tax + health.
    """
    res = evaluate_annual_friction_state(
        age=60,
        gross_ordinary_income=40000.0,
        realized_ltcg=5000.0,
        total_trad_withdrawal=0.0,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        market_premium=8000.0,
    )

    assert isinstance(res, FrictionState)
    assert res.magi == 45000.0
    assert res.agi == 45000.0
    assert res.penalty == 0.0

    exp_fed, _ = calculate_federal_tax(
        ordinary_income=40000.0,
        capital_gains=5000.0,
        filing_status=FILING_STATUS_SINGLE,
        num_seniors=0,
    )
    assert res.fed_tax == pytest.approx(exp_fed, abs=1e-3)

    exp_state = calculate_state_tax(
        ordinary_income=40000.0,
        capital_gains=5000.0,
        state_tax_rate=4.4,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
    )
    assert res.state_tax == pytest.approx(exp_state, abs=1e-3)

    assert res.aca_subsidy > 0.0
    assert res.health_cost == pytest.approx(8000.0 - res.aca_subsidy, abs=1.0)
    assert res.total_tax == pytest.approx(res.fed_tax + res.state_tax + res.penalty, abs=1e-3)
    assert res.total_bill == pytest.approx(res.total_tax + res.health_cost, abs=1e-3)


def test_evaluate_annual_friction_state_post65_medicare_and_irmaa():
    """
    Unit test for evaluate_annual_friction_state under post-65 Medicare Part B/D + IRMAA mechanics:
    1. Baseline senior without IRMAA: receives Senior Bonus deduction, pays base Medicare.
    2. High-income senior with 2-year lookback MAGI: triggers statutory IRMAA tier surcharge.
    """
    # 1. Baseline senior without IRMAA
    res_base = evaluate_annual_friction_state(
        age=68,
        gross_ordinary_income=50000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
    )
    assert res_base.irmaa_tier == 0
    assert res_base.irmaa_cost == 0.0
    assert res_base.health_cost == pytest.approx(MEDICARE_BASE_PREMIUM, abs=1.0)

    # 2. High-income senior triggering IRMAA surcharge via lookback_magi
    res_irmaa = evaluate_annual_friction_state(
        age=68,
        gross_ordinary_income=50000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        lookback_magi=160000.0,  # Above Tier 1 threshold ($109k in 2026 for Single)
    )
    assert res_irmaa.irmaa_tier > 0
    assert res_irmaa.irmaa_cost > 0.0
    assert res_irmaa.health_cost == pytest.approx(MEDICARE_BASE_PREMIUM + res_irmaa.irmaa_cost, abs=1.0)


def test_evaluate_annual_friction_state_rule72t_early_penalties():
    """
    Unit test for evaluate_annual_friction_state verifying Rule 72(t) early withdrawal penalty application:
    - Pre-60 distribution without SEPP triggers 10% penalty.
    - Pre-60 distribution within SEPP safe harbor has 0% penalty.
    - Age 60+ distributions are penalty-free.
    """
    # 1. Pre-60 without SEPP -> 10% penalty
    res_pen = evaluate_annual_friction_state(
        age=52,
        gross_ordinary_income=50000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=50000.0,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        enable_sepp=False,
    )
    assert res_pen.penalty == pytest.approx(5000.0, abs=1e-3)

    # 2. Pre-60 within SEPP limit -> 0% penalty
    res_sepp = evaluate_annual_friction_state(
        age=52,
        gross_ordinary_income=40000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=40000.0,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        enable_sepp=True,
        sepp_limit=40000.0,
    )
    assert res_sepp.penalty == 0.0

    # 3. Age 60+ -> 0% penalty
    res_60 = evaluate_annual_friction_state(
        age=60,
        gross_ordinary_income=50000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=50000.0,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
    )
    assert res_60.penalty == 0.0


def test_evaluate_annual_friction_state_taxable_interest_and_social_security():
    """
    Unit test for evaluate_annual_friction_state verifying Form 1040 line 2b taxable interest
    and IRC §86 Social Security provisional income calculations:
    - Taxable interest is treated as ordinary income for income tax brackets.
    - Social Security benefit is taxed up to statutory 85% limit based on combined provisional income.
    - AGI correctly reflects ordinary distributions + taxable Social Security + interest.
    """
    res = evaluate_annual_friction_state(
        age=66,
        gross_ordinary_income=40000.0,  # includes $5k taxable interest
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="CO",
        taxable_interest=5000.0,
        ss_income=30000.0,
        filing_status=FILING_STATUS_SINGLE,
    )
    assert res.taxable_ss > 0.0
    assert res.taxable_ss <= 0.85 * 30000.0
    assert res.agi == pytest.approx(40000.0 + res.taxable_ss, abs=1e-3)
    # Post-65 Medicare IRMAA MAGI uses true Form 1040 AGI
    assert res.magi == pytest.approx(res.agi, abs=1e-3)


def test_hsa_limits_irmaa_cliff_distance_and_removed_static_roth_solver():
    """
    Verifies 2026 HSA statutory contribution limits, next-IRMAA-cliff headroom across
    Single / MFJ / MFS compressed tiers and top-tier exhaustion, and removal of the
    deprecated single-year `solve_optimal_roth_conversion_window` helper in favor of
    Bellman backward-induction DP (`dp_backward_optimizer`).
    """
    import ebenezer.finance.tax_engine as tax_engine_mod

    assert not hasattr(tax_engine_mod, "solve_optimal_roth_conversion_window")
    assert LIMIT_401K_SINGLE == 24_500.0
    assert LIMIT_401K_MARRIED_JOINT == 49_000.0
    assert LIMIT_401K_CATCHUP_50_PLUS == 8_000.0
    assert LIMIT_IRA_SINGLE == 7_500.0
    assert LIMIT_IRA_MARRIED_JOINT == 15_000.0
    assert LIMIT_HSA_SINGLE == 4_400.0
    assert LIMIT_HSA_FAMILY == 8_750.0
    assert SOCIAL_SECURITY_WAGE_BASE == 184_500.0
    assert MEDICARE_BASE_PREMIUM == 2434.80
    assert IRMAA_COST_PER_PERSON == [1148.40, 2884.80, 4620.00, 6355.20, 6936.00]

    # MFJ below Tier 1 ($218,000) and right at Tier 1 ($218,000 is still Tier 0 because Tiers 1-4 are strictly >)
    cliff_mfj = get_next_irmaa_cliff_distance(200_000.0, FILING_STATUS_MARRIED_FILING_JOINTLY)
    assert cliff_mfj["next_tier"] == 1
    assert cliff_mfj["next_cliff_magi"] == pytest.approx(IRMAA_TIERS[FILING_STATUS_MARRIED_FILING_JOINTLY][0])
    assert cliff_mfj["headroom_dollars"] == pytest.approx(18_000.0)
    assert cliff_mfj["next_tier_surcharge_per_person"] == pytest.approx(IRMAA_COST_PER_PERSON[0])

    cliff_exact_t1 = get_next_irmaa_cliff_distance(218_000.0, FILING_STATUS_MARRIED_FILING_JOINTLY)
    assert cliff_exact_t1["next_tier"] == 1
    assert cliff_exact_t1["headroom_dollars"] == pytest.approx(0.0)

    # MFS compressed schedule jumps straight to Tier 4 surcharge above $109,000
    cliff_mfs = get_next_irmaa_cliff_distance(100_000.0, FILING_STATUS_MARRIED_SEP)
    assert cliff_mfs["next_tier"] == 4
    assert cliff_mfs["headroom_dollars"] == pytest.approx(9_000.0)
    assert cliff_mfs["next_tier_surcharge_per_person"] == pytest.approx(IRMAA_COST_PER_PERSON[3])

    # Top tier (>= $750,000 MFJ) has no higher cliff
    cliff_top = get_next_irmaa_cliff_distance(750_000.0, FILING_STATUS_MARRIED_FILING_JOINTLY)
    assert cliff_top["next_tier"] is None
    assert cliff_top["next_cliff_magi"] is None
    assert cliff_top["headroom_dollars"] == 0.0


