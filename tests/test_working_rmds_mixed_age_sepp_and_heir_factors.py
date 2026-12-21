"""
Phase 2 statutory & terminal-consistency regression suite:
  M-4 / D5 : Shared Roth heir valuation factor across DP, lifecycle, and summary terminal wealth.
  H-C / D4 : Per-owner SECURE 2.0 RMDs while working, with optional current-employer-plan exemption.
  H-B / D3 : Shared per-owner mandatory Rule 72(t) fixed SEPP schedule + §72(t)(4) recapture.
  H-E / D2 : OBBBA $6,000 senior bonus sunset after tax year 2028 (2025 <= tax_year <= 2028).
  M-6      : State standard deductions / exemptions, state Social Security, and state LTCG exclusions.
  M-7      : Two-person max-horizon, Single survivor transition, and SSA working-year claiming / earnings test.
"""
from ebenezer.finance.date_utils import eastern_today


import pytest

from ebenezer.config import CALC_DEFAULT_INFLATION_RATE
from ebenezer.finance.decumulation_models import (
    AccountState,
    DecumulationKeys as K,
    TaxPlanningProfile,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    simulate_single_path_decumulation,
)
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE,
    FILING_STATUS_MARRIED_JOINT as MFJ,
    FILING_STATUS_SINGLE as SINGLE,
    adjust_ss_benefit_for_claim_age,
    calculate_federal_tax,
    calculate_senior_bonus,
    calculate_sepp_safe_harbor_limit,
    calculate_state_tax,
    evaluate_annual_friction_state,
    get_rmd_factor,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)
import numpy as np

CURRENT_YEAR = eastern_today().year


def _base_profile(**overrides):
    prof = {
        K.AGE: 60,
        K.SPOUSE_AGE: 60,
        K.BIRTH_YEAR: CURRENT_YEAR - 60,
        K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 60,
        K.HAS_PARTNER: True,
        K.FILING_STATUS: MFJ,
        K.HOUSEHOLD_SIZE: 2,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 4.4,
        K.RETIREMENT_AGE: 60,
        K.SPOUSE_RETIREMENT_AGE: 60,
        K.IS_RETIRED: True,
        K.SPOUSE_IS_RETIRED: True,
        K.PLAN_END_AGE: 90,
        K.SS_ANNUAL_FRA: 36_000.0,
        K.SPOUSE_SS_ANNUAL_FRA: 24_000.0,
        K.SS_CLAIM_AGE: 67,
        K.SPOUSE_SS_CLAIM_AGE: 67,
        K.ACA_BENCHMARK_PREMIUM: 16_800.0,
        K.PRIOR_2YR_MAGI: 80_000.0,
        K.PRIOR_1YR_MAGI: 80_000.0,
        K.SPENDING_POLICY: K.SPENDING_POLICY_FIXED,
        K.LEGACY_TAX_RATE: DEFAULT_LEGACY_TAX_RATE,
    }
    prof.update(overrides)
    return prof


def _base_buckets(p1_trad: float, p2_trad: float, roth: float = 0.0, taxable: float = 200_000.0):
    return {
        K.TRAD_BAL: p1_trad + p2_trad,
        K.PERSON_1_TRAD_BAL: p1_trad,
        K.PERSON_2_TRAD_BAL: p2_trad,
        K.ROTH_BAL: roth,
        K.TAXABLE_BAL: taxable,
        K.CASH_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: taxable,
    }


# ============================================================================
# M-4 / D5: Shared Roth heir factor & summary terminal wealth consistency
# ============================================================================
def test_m4_d5_dp_and_lifecycle_share_roth_heir_factor_and_consistent_summary():
    rr = 0.06
    legacy_rate = 0.24
    hvf = float(roth_inheritance_value_factor(rr, legacy_rate, years=10))
    assert hvf > 1.10

    prof = _base_profile(
        **{
            K.AGE: 62,
            K.SPOUSE_AGE: 62,
            K.BIRTH_YEAR: CURRENT_YEAR - 62,
            K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 62,
            K.RETIREMENT_AGE: 62,
            K.SPOUSE_RETIREMENT_AGE: 62,
            K.PLAN_END_AGE: 82,
            K.LEGACY_TAX_RATE: legacy_rate,
        }
    )
    res = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=_base_buckets(600_000.0, 400_000.0, roth=100_000.0, taxable=250_000.0),
        base_annual_spend=65_000.0,
        capex_schedule=[],
        real_return=rr,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=15,
        current_year=CURRENT_YEAR,
    )
    opt_last = res.trajectory_rows[-1]
    naive_last = res.naive_trajectory_rows[-1]

    expected_opt_at = float(
        terminal_after_tax_value(
            opt_last.trad_bal, opt_last.roth_bal, opt_last.taxable_bal, legacy_rate, hvf
        )
    )
    expected_naive_at = float(
        terminal_after_tax_value(
            naive_last.trad_bal, naive_last.roth_bal, naive_last.taxable_bal, legacy_rate, hvf
        )
    )
    assert res.summary.terminal_wealth_optimal == pytest.approx(expected_opt_at, abs=0.05)
    assert res.summary.terminal_wealth_naive == pytest.approx(expected_naive_at, abs=0.05)
    assert res.summary.optimization_alpha == pytest.approx(
        res.summary.terminal_wealth_optimal - res.summary.terminal_wealth_naive, abs=0.05
    )


# ============================================================================
# H-C / D4: RMDs for working owners + per-owner employer-plan exemption
# ============================================================================
def test_hc_working_owner_past_rmd_age_takes_rmd_by_default():
    # Age 74 (born 1952 -> SECURE 2.0 RMD start age 73), still working until 76, $500k IRA.
    prof = _base_profile(
        **{
            K.HAS_PARTNER: False,
            K.FILING_STATUS: SINGLE,
            K.HOUSEHOLD_SIZE: 1,
            K.AGE: 74,
            K.BIRTH_YEAR: 1952,
            K.RETIREMENT_AGE: 76,
            K.IS_RETIRED: False,
            K.STARTING_NET_PAY_ANNUAL: 110_000.0,
            K.PLAN_END_AGE: 82,
        }
    )
    res = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=_base_buckets(500_000.0, 0.0, roth=50_000.0, taxable=100_000.0),
        base_annual_spend=60_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    yr0 = res.trajectory_rows[0]
    expected_rmd = 500_000.0 / get_rmd_factor(74)
    assert yr0.forced_rmd == pytest.approx(expected_rmd, abs=0.05)


def test_hc_employer_plan_bal_exempt_only_while_that_owner_is_working():
    # Person 1 (74, born 1952, WORKING until 76): $500k total Trad, $200k in current employer 401(k) -> RMD on $300k IRA.
    # Person 2 (74, born 1952, RETIRED): $400k total Trad, $150k derived_p2_employer_plan_bal -> NOT exempt since retired -> RMD on full $400k.
    prof = _base_profile(
        **{
            K.AGE: 74,
            K.SPOUSE_AGE: 74,
            K.BIRTH_YEAR: 1952,
            K.SPOUSE_BIRTH_YEAR: 1952,
            K.RETIREMENT_AGE: 76,
            K.SPOUSE_RETIREMENT_AGE: 70,
            K.IS_RETIRED: False,
            K.SPOUSE_IS_RETIRED: True,
            K.STARTING_NET_PAY_ANNUAL: 120_000.0,
            K.PLAN_END_AGE: 80,
        }
    )
    buckets_split = {
        **_base_buckets(500_000.0, 400_000.0, roth=0.0, taxable=100_000.0),
        "derived_p1_employer_plan_bal": 200_000.0,
        "derived_p2_employer_plan_bal": 150_000.0,
    }
    res = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=buckets_split,
        base_annual_spend=70_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    f74 = get_rmd_factor(74)
    assert res.trajectory_rows[0].w_primary_trad == pytest.approx(300_000.0 / f74, abs=0.05)
    assert res.trajectory_rows[0].w_younger_trad == pytest.approx(400_000.0 / f74, abs=0.05)

    # If 100% of Person 1's $500k is in current employer 401(k), Person 1's RMD is $0 in BOTH working years (74 & 75),
    # and activates immediately upon retirement at age 76.
    buckets_full_401k = {
        **_base_buckets(500_000.0, 0.0, roth=0.0, taxable=100_000.0),
        "derived_p1_employer_plan_bal": 500_000.0,
    }
    res_full = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=buckets_full_401k,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    assert res_full.trajectory_rows[0].forced_rmd == pytest.approx(0.0, abs=0.01)
    assert res_full.trajectory_rows[1].forced_rmd == pytest.approx(0.0, abs=0.01)
    assert res_full.trajectory_rows[2].forced_rmd > 20_000.0  # retired at age 76


# ============================================================================
# H-B / D3: Per-owner mandatory fixed SEPP schedule + §72(t)(4) recapture
# ============================================================================
def test_hb_mixed_age_62_55_younger_spouse_gets_own_mandatory_sepp_across_all_engines():
    # Primary is 62 (>= 60, penalty-free), Spouse is 55 (< 59.5, owns 37.5% = $300k of $800k Trad).
    # Taxable has $400k (ample to cover $40k spend without touching Trad), yet Spouse's SEPP is mandatory!
    expected_spouse_sepp = calculate_sepp_safe_harbor_limit(300_000.0, 55)
    assert expected_spouse_sepp > 18_000.0

    naive_rows = simulate_naive_bridge_withdrawal(
        trad_bal=800_000.0,
        roth_bal=100_000.0,
        cash_bal=400_000.0,
        target_spend=40_000.0,
        retirement_age=62,
        final_age=70,
        real_return=0.04,
        filing_status=MFJ,
        state="CO",
        household_size=2,
        market_premium=14_000.0,
        spouse_age_diff=-7,
        younger_spouse_trad_share=0.375,
        enable_sepp=True,
        current_year=CURRENT_YEAR,
    )
    dp_rows = run_tube_solve_withdrawal(
        trad_bal=800_000.0,
        roth_bal=100_000.0,
        cash_bal=400_000.0,
        target_spend=40_000.0,
        retirement_age=62,
        final_age=70,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="CO",
        filing_status=MFJ,
        market_premium=14_000.0,
        spouse_age_diff=-7,
        younger_spouse_trad_share=0.375,
        enable_sepp=True,
        do_conversions=False,
        current_year=CURRENT_YEAR,
    )
    alloc = AccountAllocation(stocks=1.0, bonds=0.0, cash=0.0)
    stoch_res = simulate_single_path_decumulation(
        trad_bal_0=800_000.0,
        roth_bal_0=100_000.0,
        taxable_bal_0=400_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=np.full((8, 3), 0.04, dtype=float),
        planned_conversions={},
        target_spend=40_000.0,
        retirement_age=62,
        final_age=70,
        ss_benefit=0.0,
        ss_start_age=70,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=95,
        filing_status=MFJ,
        state="CO",
        state_tax_rate=0.0,
        market_premium=14_000.0,
        avoid_medicaid=True,
        bond_yield_rate=0.0,
        cash_yield_rate=0.0,
        household_size=2,
        inflation_rate=0.0,
        enable_sepp=True,
        spouse_age_diff=-7,
        younger_spouse_trad_share=0.375,
        current_year=CURRENT_YEAR,
    )

    # Spouse ages 55..59 (indices 0..4): mandatory SEPP from younger spouse's IRA, $0 penalty.
    for rows_src in (naive_rows, dp_rows, stoch_res.trajectory):
        for k in range(5):
            assert rows_src[k].w_younger_trad == pytest.approx(expected_spouse_sepp, abs=0.05)
            assert rows_src[k].penalty == pytest.approx(0.0, abs=0.01)


def test_hb_sepp_5yr_rule_extends_past_age_60_when_started_at_57():
    # Starting SEPP at age 57 requires continuing until max(57 + 5, 59.5) = 62 (ages 57, 58, 59, 60, 61).
    expected_sepp = calculate_sepp_safe_harbor_limit(600_000.0, 57)
    rows = simulate_naive_bridge_withdrawal(
        trad_bal=600_000.0,
        roth_bal=0.0,
        cash_bal=500_000.0,
        target_spend=25_000.0,
        retirement_age=57,
        final_age=64,
        real_return=0.04,
        filing_status=SINGLE,
        state="FL",
        household_size=1,
        market_premium=0.0,
        enable_sepp=True,
        current_year=CURRENT_YEAR,
    )
    for k in range(5):  # ages 57, 58, 59, 60, 61
        assert rows[k].age == 57 + k
        assert rows[k].total_trad_withdrawal == pytest.approx(expected_sepp, abs=0.05)
        assert rows[k].penalty == pytest.approx(0.0, abs=0.01)
    # At age 62 (index 5), the 5-year lock-in is complete so Taxable covers the $25k spend with $0 Trad draw.
    assert rows[5].age == 62
    assert rows[5].total_trad_withdrawal == pytest.approx(0.0, abs=0.01)


def test_hb_sepp_recapture_when_busted_and_zero_recapture_on_account_depletion():
    # Retiree at age 50 with $300k Trad (SEPP ~$18,099/yr), $50k Taxable, $0 Roth, spend $42k/yr.
    # Years 0 & 1 (ages 50, 51): Taxable covers the ~$24k gap above SEPP -> SEPP compliant, penalty == 0.
    # Year 2 (age 52): Taxable runs out, forcing Trad withdrawal > SEPP -> §72(t)(4) busts, recapturing 10%
    # of Years 0 & 1 exempted SEPP distributions PLUS 10% on all of Year 2's Traditional draw!
    sepp_50 = calculate_sepp_safe_harbor_limit(300_000.0, 50)
    rows = simulate_naive_bridge_withdrawal(
        trad_bal=300_000.0,
        roth_bal=0.0,
        cash_bal=55_000.0,
        target_spend=42_000.0,
        retirement_age=50,
        final_age=56,
        real_return=0.0,
        filing_status=SINGLE,
        state="FL",
        household_size=1,
        market_premium=0.0,
        cash_percent_cash=0.0,
        enable_sepp=True,
        current_year=CURRENT_YEAR,
    )
    assert rows[0].penalty == pytest.approx(0.0, abs=0.01)
    assert rows[1].penalty == pytest.approx(0.0, abs=0.01)
    # Year 2 busts SEPP: recaptures 2 * sepp_50 * 0.10 PLUS 0.10 * rows[2].total_trad_withdrawal
    expected_recapture = 0.10 * (rows[0].total_trad_withdrawal + rows[1].total_trad_withdrawal)
    assert rows[2].total_trad_withdrawal > sepp_50 + 1_000.0
    assert rows[2].penalty == pytest.approx(
        expected_recapture + 0.10 * rows[2].total_trad_withdrawal, abs=0.10
    )
    # Year 3 (already busted): pays standard 10% penalty without double-recapturing prior years
    assert rows[3].penalty == pytest.approx(0.10 * rows[3].total_trad_withdrawal, abs=0.10)


# ============================================================================
# H-E / D2: OBBBA $6,000 senior bonus sunset after 2028
# ============================================================================
def test_he_obbba_senior_bonus_sunset_after_2028_and_override():
    assert calculate_senior_bonus(100_000.0, MFJ, 2, tax_year=2024) == 0.0
    assert calculate_senior_bonus(100_000.0, MFJ, 2, tax_year=2025) == 12_000.0
    assert calculate_senior_bonus(100_000.0, MFJ, 2, tax_year=2028) == 12_000.0
    assert calculate_senior_bonus(100_000.0, MFJ, 2, tax_year=2029) == 0.0
    assert calculate_senior_bonus(100_000.0, MFJ, 2, tax_year=2029, extend_senior_bonus=True) == 12_000.0

    tax_2028, _ = calculate_federal_tax(
        ordinary_income=100_000.0, filing_status=MFJ, num_seniors=2, tax_year=2028
    )
    tax_2029, _ = calculate_federal_tax(
        ordinary_income=100_000.0, filing_status=MFJ, num_seniors=2, tax_year=2029
    )
    # Losing $12,000 deduction inside the 12% MFJ bracket ($24,800..$100,800) adds $1,440 of federal tax
    assert tax_2029 - tax_2028 == pytest.approx(12_000.0 * 0.12, abs=0.05)

    fric_2028 = evaluate_annual_friction_state(
        age=68, gross_ordinary_income=100_000.0, realized_ltcg=0.0, total_trad_withdrawal=0.0,
        state="FL", filing_status=MFJ, household_size=2, tax_year=2028,
    )
    fric_2029 = evaluate_annual_friction_state(
        age=68, gross_ordinary_income=100_000.0, realized_ltcg=0.0, total_trad_withdrawal=0.0,
        state="FL", filing_status=MFJ, household_size=2, tax_year=2029,
    )
    assert fric_2029.fed_tax - fric_2028.fed_tax == pytest.approx(1_440.0, abs=0.05)


# ============================================================================
# M-6: State standard deduction, Social Security, and LTCG exclusions
# ============================================================================
def test_m6_state_standard_deduction_ss_and_ltcg():
    # Colorado conforms to federal standard deduction ($16,100 Single, $32,200 MFJ + senior add-ons)
    assert calculate_state_tax(16_100.0, 4.4, "CO", filing_status=SINGLE) == pytest.approx(0.0, abs=0.01)
    assert calculate_state_tax(60_000.0, 4.4, "CO", filing_status=SINGLE) == pytest.approx(
        (60_000.0 - 16_100.0) * 0.044, abs=0.01
    )
    # Colorado age 65+ (C.R.S. § 39-22-104(4)(f)): 100% of federally taxable SS is deductible
    co_sr = calculate_state_tax(
        ordinary_income=40_000.0,
        state_tax_rate=4.4,
        state="CO",
        ss_benefit=30_000.0,
        filing_status=SINGLE,
        num_seniors=1,
        age=68,
    )
    assert co_sr == pytest.approx((40_000.0 - (16_100.0 + 2_050.0)) * 0.044, abs=0.01)

    # No-income-tax states always owe $0 regardless of rate slider
    assert calculate_state_tax(100_000.0, 5.0, "TX", filing_status=SINGLE) == 0.0
    assert calculate_state_tax(100_000.0, 5.0, "FL", filing_status=MFJ) == 0.0

    # South Carolina 44% net LTCG deduction (56% of LTCG included after standard deduction)
    sc_cg = calculate_state_tax(
        ordinary_income=20_000.0,
        state_tax_rate=6.0,
        state="SC",
        capital_gains=50_000.0,
        filing_status=SINGLE,
        flat_state_tax_rate_override=6.0,
    )
    assert sc_cg == pytest.approx((20_000.0 + 50_000.0 * 0.56 - 16_100.0) * 0.06, abs=0.05)


# ============================================================================
# M-7: Two-person max-horizon, Single survivor switch, and working-age SS
# ============================================================================
def test_m7_two_person_horizon_extends_for_younger_spouse_and_switches_to_single_survivor():
    # Person 1 age 70 (plan_end_age=80, SS $36k, pension $20k); Person 2 age 60 (plan_end_age=80, SS $18k at 67, pension $10k at 60).
    prof = _base_profile(
        **{
            K.AGE: 70,
            K.SPOUSE_AGE: 60,
            K.BIRTH_YEAR: CURRENT_YEAR - 70,
            K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 60,
            K.RETIREMENT_AGE: 65,
            K.SPOUSE_RETIREMENT_AGE: 60,
            K.IS_RETIRED: True,
            K.SPOUSE_IS_RETIRED: True,
            K.PLAN_END_AGE: 80,
            K.SPOUSE_PLAN_END_AGE: 80,
            K.SS_ANNUAL_FRA: 36_000.0,
            K.SS_CLAIM_AGE: 67,
            K.SPOUSE_SS_ANNUAL_FRA: 18_000.0,
            K.SPOUSE_SS_CLAIM_AGE: 67,
            K.PENSION_ANNUAL: 20_000.0,
            K.PENSION_START_AGE: 65,
            K.PENSION_END_AGE: 120,
            K.PENSION_HAS_COLA: True,
            K.SPOUSE_PENSION_ANNUAL: 10_000.0,
            K.SPOUSE_PENSION_START_AGE: 60,
            K.SPOUSE_PENSION_END_AGE: 120,
            K.SPOUSE_PENSION_HAS_COLA: True,
            K.STATE: "FL",
            K.STATE_TAX_RATE: 0.0,
        }
    )
    res = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=_base_buckets(400_000.0, 200_000.0, roth=100_000.0, taxable=300_000.0),
        base_annual_spend=60_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    # Must span 21 years (CURRENT_YEAR..CURRENT_YEAR+20, until younger spouse reaches 80), NOT truncate at 11 years!
    assert len(res.trajectory_rows) == 21

    # Joint year k=8 (Person 1 age 78, Person 2 age 68): both SS ($36k + $18k = $54k) and both pensions ($30k)
    joint_row = res.trajectory_rows[8]
    assert joint_row.ss_income == pytest.approx(54_000.0, abs=0.05)
    assert joint_row.pension_income + joint_row.supplemental_income == pytest.approx(30_000.0, abs=0.05)

    # Survivor year k=12 (Person 1 deceased past 80, Person 2 age 72):
    # Survivor SS steps up to higher of the two ($36k), deceased Person 1's $20k pension stops (only $10k remains),
    # and federal tax is evaluated on Single brackets/deductions!
    surv_row = res.trajectory_rows[12]
    assert surv_row.ss_income == pytest.approx(36_000.0, abs=0.05)
    assert surv_row.pension_income + surv_row.supplemental_income == pytest.approx(10_000.0, abs=0.05)
    exp_single_fed, _ = calculate_federal_tax(
        ordinary_income=surv_row.forced_rmd + surv_row.w_trad + surv_row.paid_trad + 10_000.0,
        ss_benefit=36_000.0,
        capital_gains=surv_row.realized_ltcg,
        taxable_interest=surv_row.taxable_interest,
        filing_status=SINGLE,
        num_seniors=1,
        tax_year=surv_row.year,
        inflation_rate=CALC_DEFAULT_INFLATION_RATE,
    )
    assert surv_row.fed_tax == pytest.approx(exp_single_fed, abs=1.0)


def test_m7_working_partner_ss_at_claim_age_and_ssa_earnings_test():
    # 1. Working at age 67 (>= FRA): zero earnings test, 100% of SS paid while still working!
    prof_fra = _base_profile(
        **{
            K.HAS_PARTNER: False,
            K.FILING_STATUS: SINGLE,
            K.HOUSEHOLD_SIZE: 1,
            K.AGE: 67,
            K.BIRTH_YEAR: CURRENT_YEAR - 67,
            K.RETIREMENT_AGE: 70,
            K.IS_RETIRED: False,
            K.STARTING_NET_PAY_ANNUAL: 150_000.0,
            K.SS_ANNUAL_FRA: 36_000.0,
            K.SS_CLAIM_AGE: 67,
            K.PLAN_END_AGE: 75,
        }
    )
    res_fra = simulate_lifecycle_trajectories(
        profile=prof_fra,
        buckets=_base_buckets(200_000.0, 0.0, taxable=100_000.0),
        base_annual_spend=60_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    assert res_fra.trajectory_rows[0].ss_income == pytest.approx(36_000.0, abs=0.05)

    # 2. Working at age 63 (< FRA 67) claiming at 62 with $33,360 net pay ($44,480 gross wages via net / 0.75):
    # Gross SS at 62 = 70% * $36,000 = $25,200; SSA earnings test withholds ($44,480 - $24,480) / 2 = $10,000 -> $15,200 paid.
    prof_early = dict(
        prof_fra,
        **{
            K.AGE: 63,
            K.BIRTH_YEAR: CURRENT_YEAR - 63,
            K.RETIREMENT_AGE: 67,
            K.STARTING_NET_PAY_ANNUAL: 33_360.0,
            K.SS_CLAIM_AGE: 62,
        }
    )
    res_early = simulate_lifecycle_trajectories(
        profile=prof_early,
        buckets=_base_buckets(200_000.0, 0.0, taxable=100_000.0),
        base_annual_spend=40_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    gross_62 = adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, claim_age=62) * 12.0
    assert res_early.trajectory_rows[0].ss_income == pytest.approx(gross_62 - 10_000.0, abs=0.05)


def test_step_7d_medicaid_step_down_preserves_non_negative_paid_trad():
    """
    When `avoid_medicaid=False` in a non-expansion state (FL), a small Step 7d Traditional
    settlement draw can push MAGI across 100% FPL and drop `total_bill` below prior Step 7c
    settlements; `paid_trad`, `paid_roth`, and `paid_taxable` must stay non-negative and pass
    `verify_trajectory_invariants`.
    """
    from ebenezer.finance.decumulation_models import YearCashFlowInputs
    from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
    from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants

    profile = TaxPlanningProfile(
        filing_status=MFJ,
        household_size=3,
        state="FL",
        state_tax_rate=0.0,
        per_person_aca_premium=12_000.0,
        avoid_medicaid=False,
        birth_year=CURRENT_YEAR - 50,
    )
    # 100% FPL for 3 in FL = $15,960 + 2 * $5,680 = $27,320.
    # Start just $200 below 100% FPL ($27,120 supplemental), $57,120 spend, $30,000 Roth (used for
    # spend) + $20,000 Roth left for Step 7c (< $36,000 unsubsidized ACA bill), forcing Step 7d to
    # draw from Traditional and cross 100% FPL so ACA subsidy jumps from $0 to ~$36,000!
    acct = AccountState(
        trad_primary_bal=200_000.0,
        trad_younger_bal=0.0,
        roth_bal=50_000.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
    )
    yr_in = YearCashFlowInputs(
        year=CURRENT_YEAR,
        age=50,
        spouse_age=50,
        target_spend=57_120.0,
        supplemental_income=27_120.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        lookback_magi=30_000.0,
    )
    next_acct, row = execute_annual_decumulation_step(acct, yr_in, profile)
    assert row.paid_trad >= 0.0
    assert row.paid_roth >= 0.0
    assert row.paid_taxable >= 0.0
    verify_trajectory_invariants([row], profile)
    assert next_acct.total_bal == pytest.approx(row.total_bal, abs=1e-6)


# ============================================================================
# Round 2 Adversarial Audit Regressions
# ============================================================================
def test_m7_partner_within_5_years_of_end_age_transitions_on_exact_end_age_and_locks_survivor_ss():
    # Person 1 is 78 with plan_end_age=80 (3 joint years: 78, 79, 80); Person 2 is 61 with spouse_plan_end_age=85.
    prof = _base_profile(
        **{
            K.AGE: 78,
            K.SPOUSE_AGE: 61,
            K.BIRTH_YEAR: 1948,
            K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 61,
            K.RETIREMENT_AGE: 65,
            K.SPOUSE_RETIREMENT_AGE: 60,
            K.IS_RETIRED: True,
            K.SPOUSE_IS_RETIRED: True,
            K.PLAN_END_AGE: 80,
            K.SPOUSE_PLAN_END_AGE: 85,
            K.SS_ANNUAL_FRA: 40_000.0,
            K.SS_CLAIM_AGE: 67,
            K.SPOUSE_SS_ANNUAL_FRA: 10_000.0,
            K.SPOUSE_SS_CLAIM_AGE: 67,
            K.STATE: "FL",
            K.STATE_TAX_RATE: 0.0,
        }
    )
    res = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=_base_buckets(500_000.0, 100_000.0, roth=0.0, taxable=200_000.0),
        base_annual_spend=45_000.0,
        capex_schedule=[],
        real_return=0.0,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    assert len(res.trajectory_rows) == 25  # Person 2 ages 61..85 inclusive
    # Joint years k=0,1,2 (Person 1 ages 78, 79, 80): $40,000 SS
    for k in (0, 1, 2):
        assert res.trajectory_rows[k].ss_income == pytest.approx(40_000.0, abs=0.05)

    # First survivor year is k=3 (Person 1 deceased past 80, Person 2 age 64):
    # Early survivor reduction at claim age 64 is permanently locked and must NOT ratchet up at 65, 66, 67!
    expected_locked_surv = 40_000.0 * (1.0 - 0.285 * (67.0 - 64.0) / 7.0)
    for k in (3, 4, 5, 6, 7):  # Person 2 ages 64, 65, 66, 67, 68
        assert res.trajectory_rows[k].ss_income == pytest.approx(expected_locked_surv, abs=0.05)


def test_m7_hb_deceased_partner_inherited_ira_exempt_from_10pct_penalty_under_irc_72t2aii():
    # Person 1 age 78 (end_age=80, $220k Trad); Person 2 age 52 (end_age=70, $200k Trad, $0 Taxable, $0 Roth).
    # At k=3..4 (Person 1 deceased past 80, surviving Person 2 age 55..56 < 59.5), death distributions from
    # deceased Person 1's IRA are statutorily exempt from the 10% early withdrawal tax under IRC §72(t)(2)(A)(ii),
    # and drawn BEFORE Person 2's own pre-59.5 IRA; once Person 1's IRA is exhausted, draws from Person 2's
    # own pre-59.5 IRA incur 10% ONLY on `w_younger_trad`.
    prof = _base_profile(
        **{
            K.AGE: 78,
            K.SPOUSE_AGE: 52,
            K.BIRTH_YEAR: 1948,
            K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 52,
            K.RETIREMENT_AGE: 65,
            K.SPOUSE_RETIREMENT_AGE: 52,
            K.IS_RETIRED: True,
            K.SPOUSE_IS_RETIRED: True,
            K.PLAN_END_AGE: 80,
            K.SPOUSE_PLAN_END_AGE: 70,
            K.SS_ANNUAL_FRA: 30_000.0,
            K.SS_CLAIM_AGE: 67,
            K.SPOUSE_SS_ANNUAL_FRA: 0.0,
            K.SPOUSE_SS_CLAIM_AGE: 67,
            K.ACA_BENCHMARK_PREMIUM: 0.0,
            K.STATE: "FL",
            K.STATE_TAX_RATE: 0.0,
            K.ENABLE_SEPP: False,
        }
    )
    res = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=_base_buckets(220_000.0, 200_000.0, roth=0.0, taxable=0.0),
        base_annual_spend=60_000.0,
        capex_schedule=[],
        real_return=0.0,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    r3 = res.trajectory_rows[3]  # Surviving spouse age 55: funded 100% from deceased Person 1's IRA
    assert r3.w_primary_trad > 60_000.0
    assert r3.w_younger_trad == pytest.approx(0.0, abs=0.01)
    assert r3.penalty == pytest.approx(0.0, abs=0.01)

    # Across all pre-60 survivor years (k=3..7, spouse ages 55..59), penalty is strictly 10% of `w_younger_trad`
    saw_spillover = False
    for k in (3, 4, 5, 6, 7):
        rk = res.trajectory_rows[k]
        assert rk.penalty == pytest.approx(0.10 * rk.w_younger_trad, abs=0.05)
        if rk.w_younger_trad > 1_000.0:
            saw_spillover = True
    assert saw_spillover


def test_m7_hb_younger_primary_55_older_spouse_62_sepp_orientation_and_survivor_switch():
    prof = _base_profile(
        **{
            K.AGE: 55,
            K.SPOUSE_AGE: 62,
            K.BIRTH_YEAR: CURRENT_YEAR - 55,
            K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 62,
            K.RETIREMENT_AGE: 55,
            K.SPOUSE_RETIREMENT_AGE: 62,
            K.IS_RETIRED: True,
            K.SPOUSE_IS_RETIRED: True,
            K.PLAN_END_AGE: 95,
            K.SPOUSE_PLAN_END_AGE: 85,
            K.SS_ANNUAL_FRA: 30_000.0,
            K.SPOUSE_SS_ANNUAL_FRA: 36_000.0,
            K.SS_CLAIM_AGE: 67,
            K.SPOUSE_SS_CLAIM_AGE: 67,
            K.ENABLE_SEPP: True,
        }
    )
    res = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=_base_buckets(300_000.0, 500_000.0, roth=100_000.0, taxable=400_000.0),
        base_annual_spend=55_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    assert len(res.trajectory_rows) == 41  # Person 1 ages 55..95
    exp_p1_sepp = calculate_sepp_safe_harbor_limit(300_000.0, 55)
    for k in range(5):  # Person 1 ages 55..59
        assert res.trajectory_rows[k].w_primary_trad == pytest.approx(exp_p1_sepp, abs=0.05)
        assert res.trajectory_rows[k].penalty == pytest.approx(0.0, abs=0.01)
    # At k=24 (Person 2 age 86 > 85 deceased, Person 1 age 79 survivor): SS steps to $36,000 Single
    assert res.trajectory_rows[23].ss_income == pytest.approx(66_000.0, abs=0.05)
    assert res.trajectory_rows[24].ss_income == pytest.approx(36_000.0, abs=0.05)


def test_hc_year0_rmd_uses_prior_year_end_trad_bal_when_supplied_in_buckets():
    prof_work = _base_profile(
        **{
            K.HAS_PARTNER: False,
            K.FILING_STATUS: SINGLE,
            K.HOUSEHOLD_SIZE: 1,
            K.AGE: 74,
            K.BIRTH_YEAR: 1952,
            K.RETIREMENT_AGE: 76,
            K.IS_RETIRED: False,
            K.STARTING_NET_PAY_ANNUAL: 110_000.0,
            K.PLAN_END_AGE: 80,
        }
    )
    buckets = {
        **_base_buckets(260_000.0, 0.0, roth=0.0, taxable=100_000.0),
        K.PRIOR_YEAR_END_TRAD_BAL: 265_000.0,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 265_000.0,
        K.PRIOR_YEAR_END_PERSON_2_TRAD_BAL: 0.0,
        "derived_p1_employer_plan_bal": 65_000.0,
        "prior_year_end_p1_employer_plan_bal": 65_000.0,
    }
    res_w = simulate_lifecycle_trajectories(
        profile=prof_work,
        buckets=buckets,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    assert res_w.trajectory_rows[0].forced_rmd == pytest.approx(
        (265_000.0 - 65_000.0) / get_rmd_factor(74), abs=0.05
    )

    prof_ret = dict(prof_work, **{K.IS_RETIRED: True, K.RETIREMENT_AGE: 74, K.STARTING_NET_PAY_ANNUAL: 0.0})
    res_r = simulate_lifecycle_trajectories(
        profile=prof_ret,
        buckets=buckets,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
        current_year=CURRENT_YEAR,
    )
    assert res_r.trajectory_rows[0].forced_rmd == pytest.approx(
        265_000.0 / get_rmd_factor(74), abs=0.05
    )




def test_m6_hb_stage1_no_income_tax_state_ltcg_drag_and_sepp_floor():
    from ebenezer.finance.dp_stage1_tensor import solve_backward_induction

    common_kw = dict(
        retirement_age=62,
        final_age=65,
        target_spend=40_000.0,
        real_return=0.04,
        ss_benefit=0.0,
        ss_start_age=67,
        household_size=2,
        filing_status=MFJ,
        market_premium=0.0,
        spouse_age_diff=-7,
        cash_percent_cash=0.0,
        avoid_medicaid=False,
        do_conversions=True,
        enable_sepp=True,
        initial_trad_for_sepp=500_000.0,
        younger_spouse_trad_share=0.50,
        taxable_basis_pct=0.20,
        grid_max_trad=500_000.0,
        grid_max_roth=200_000.0,
        grid_max_cash=300_000.0,
        grid_step_trad=100_000.0,
        grid_step_roth=100_000.0,
        grid_step_cash=100_000.0,
        current_year=CURRENT_YEAR,
        birth_year=CURRENT_YEAR - 62,
        spouse_birth_year=CURRENT_YEAR - 55,
    )
    sol_fl_0 = solve_backward_induction(state="FL", state_tax_rate=0.0, **common_kw)
    sol_fl_5 = solve_backward_induction(state="FL", state_tax_rate=5.0, **common_kw)
    np.testing.assert_allclose(
        sol_fl_0["value_tables"][62], sol_fl_5["value_tables"][62], rtol=1e-9, atol=1e-6
    )




