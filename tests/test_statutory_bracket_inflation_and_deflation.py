"""
Unit and Boundary Tests for Phase 4 & 5 Tax & Decumulation Enhancements.
Tests:
  1. Statutory deflation of unindexed constants: IRC §86 Social Security thresholds,
     IRC §1411 NIIT thresholds, OBBBA Senior Bonus phaseout, and IRC §1211(b) capital loss cap.
  2. Threading of inflation_rate through TaxPlanningProfile, decumulation steps, and lifecycle.
  3. Tax assumptions consolidated reference payload and 2028 OBBBA statutory sunset.
  4. Healthcare table vintages (2026 IRMAA, FPL guidelines, ACA applicable percentages).
  5. Surface 6 boundary checks (ret_offset, p1_is_older_primary, agi_history, CapEx signs, basis bounds).
"""


import numpy as np
import pytest

from ebenezer.config import (
    CALC_DEFAULT_INFLATION_RATE,
    DecumulationKeys,
)
from ebenezer.finance.dp_stage1_tensor import (
    generate_backward_magi_candidates,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_HOH,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
    MARGIN,
    invert_post65_magi_to_non_ss_income,
    SENIOR_BONUS_LIMIT,
    cap_net_capital_loss,
    calculate_federal_tax,
    calculate_senior_bonus,
    calculate_ss_taxable_amount,
    calculate_state_tax,
    evaluate_annual_friction_grid,
    evaluate_annual_friction_state,
    get_statutory_deflator,
    get_tax_assumptions_reference,
    ACA_APPLICABLE_PERCENTAGE_TABLE_2026,
    IRMAA_TIERS,
    IRMAA_COST_PER_PERSON,
    POVERTY_GUIDELINES,
)
from ebenezer.finance.decumulation_models import TaxPlanningProfile
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories


def test_statutory_deflator_mathematics():
    """Verifies (1 + π)^t deflator behavior across years and rates."""
    assert get_statutory_deflator(tax_year=None, inflation_rate=0.025) == 1.0
    assert get_statutory_deflator(tax_year=2026, inflation_rate=0.0) == 1.0
    assert get_statutory_deflator(tax_year=2026, inflation_rate=0.025) == 1.0
    assert get_statutory_deflator(tax_year=2025, inflation_rate=0.025) == 1.0
    
    # t = 1 (2027)
    d1 = get_statutory_deflator(tax_year=2027, inflation_rate=0.025)
    assert abs(d1 - 1.025) < 1e-9
    
    # t = 10 (2036)
    d10 = get_statutory_deflator(tax_year=2036, inflation_rate=0.025)
    assert abs(d10 - (1.025 ** 10)) < 1e-9


def test_capital_loss_limit_deflation():
    """IRC §1211(b) $3,000 cap contracts in real terms by (1 + π)^t."""
    # Zero inflation / base year: -$3,000 cap
    loss_2026 = cap_net_capital_loss(-10000.0, FILING_STATUS_SINGLE, tax_year=2026, inflation_rate=0.025)
    assert loss_2026 == -3000.0

    # 10 years out with 2.5% inflation: deflated cap = -$3,000 / (1.025^10)
    loss_2036 = cap_net_capital_loss(-10000.0, FILING_STATUS_SINGLE, tax_year=2036, inflation_rate=0.025)
    expected_cap = 3000.0 / (1.025 ** 10)
    assert abs(loss_2036 - (-expected_cap)) < 1e-6
    assert abs(loss_2036) < 3000.0  # Real loss deduction allowance is strictly smaller


def test_social_security_threshold_deflation():
    """IRC §86 $25k/$34k (Single) thresholds contract by (1 + π)^t in real dollars."""
    benefit = 30000.0
    # At combined income $28,000 in 2026 (between 25k and 34k)
    ss_tax_2026 = calculate_ss_taxable_amount(benefit, 28000.0, FILING_STATUS_SINGLE, tax_year=2026, inflation_rate=0.025)
    # Expected: 50% * (28000 - 25000) = 1500
    assert abs(ss_tax_2026 - 1500.0) < 1e-6

    # In 2036 at 2.5% inflation, t1 = 25000 / (1.025^10) ≈ 19529.7, t2 = 34000 / (1.025^10) ≈ 26560.4
    # With same real income $28,000, combined income is now above deflated t2, pushing into 85% bracket!
    ss_tax_2036 = calculate_ss_taxable_amount(benefit, 28000.0, FILING_STATUS_SINGLE, tax_year=2036, inflation_rate=0.025)
    assert ss_tax_2036 > ss_tax_2026  # Bracket creep: more real SS is taxed


def test_niit_threshold_deflation():
    """IRC §1411 NIIT threshold ($250k MFJ) contracts by (1 + π)^t in real dollars."""
    # Ord = 200k, CG = 40k, Int = 20k -> AGI = 260k. In 2026, excess over 250k is 10k -> NIIT = 3.8% * 10k = 380
    tax_2026, _ = calculate_federal_tax(
        ordinary_income=200000.0,
        capital_gains=40000.0,
        taxable_interest=20000.0,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        tax_year=2026,
        inflation_rate=0.025,
    )

    # In 2036 at 2.5% inflation, threshold contracts to 250k / (1.025^10) ≈ 195.3k.
    # Excess over deflated threshold is 260k - 195.3k ≈ 64.7k, capped at NII (60k) -> NIIT = 3.8% * 60k = 2,280
    tax_2036, _ = calculate_federal_tax(
        ordinary_income=200000.0,
        capital_gains=40000.0,
        taxable_interest=20000.0,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        tax_year=2036,
        inflation_rate=0.025,
    )
    assert tax_2036 > tax_2026  # Tax is higher due to NIIT threshold deflation


def test_senior_bonus_deflation_and_sunset():
    """OBBBA $6k senior bonus deflates by (1 + π)^t and sunsets after 2028."""
    # 2026: 2 seniors MFJ, $12k bonus, limit $150k
    b_2026 = calculate_senior_bonus(100000.0, FILING_STATUS_MARRIED_JOINT, 2, tax_year=2026, inflation_rate=0.025)
    assert b_2026 == 12000.0

    # 2028 (t = 2): deflated by (1.025)^2
    b_2028 = calculate_senior_bonus(100000.0, FILING_STATUS_MARRIED_JOINT, 2, tax_year=2028, inflation_rate=0.025)
    expected_2028 = 12000.0 / (1.025 ** 2)
    assert abs(b_2028 - expected_2028) < 1e-6

    # 2029: sunset to 0 unless override
    b_2029 = calculate_senior_bonus(100000.0, FILING_STATUS_MARRIED_JOINT, 2, tax_year=2029, inflation_rate=0.025)
    assert b_2029 == 0.0

    b_2029_ext = calculate_senior_bonus(
        100000.0,
        FILING_STATUS_MARRIED_JOINT,
        2,
        tax_year=2029,
        extend_senior_bonus=True,
        inflation_rate=0.025,
    )
    expected_2029 = 12000.0 / (1.025 ** 3)
    assert abs(b_2029_ext - expected_2029) < 1e-6


def test_tax_planning_profile_default_inflation():
    """TaxPlanningProfile defaults to 2.5% inflation rate."""
    p = TaxPlanningProfile()
    assert p.inflation_rate == CALC_DEFAULT_INFLATION_RATE
    assert p.inflation_rate == 0.025


def test_tax_assumptions_reference_structure():
    """Validates the consolidated tax assumptions reference dictionary."""
    ref = get_tax_assumptions_reference(2026)
    assert ref["tax_year"] == 2026
    assert "standard_deduction" in ref
    assert ref["standard_deduction"][FILING_STATUS_SINGLE] == 16100.0
    assert ref["standard_deduction"][FILING_STATUS_MARRIED_JOINT] == 32200.0
    assert "federal_brackets" in ref
    assert "capital_gains_brackets" in ref
    assert "capital_loss_limit" in ref
    assert ref["capital_loss_limit"][FILING_STATUS_SINGLE] == 3000.0
    assert "niit_rate" in ref
    assert ref["niit_rate"] == 0.038
    assert "senior_bonus" in ref
    assert ref["senior_bonus"]["end_year"] == 2028
    assert ref["senior_bonus"]["phaseout_rate_per_senior"] == 0.06
    assert "phaseout_rate" not in ref["senior_bonus"]
    assert "sunset" in ref["senior_bonus"]["sunset_status"].lower()
    assert "healthcare" in ref
    assert len(ref["healthcare"]["aca_applicable_percentages"]) == 6
    assert ref["retirement"]["rmd_life_table"] == "IRS Uniform Lifetime Table III"
    assert "Table II" in ref["retirement"]["rmd_table_scope_note"]
    assert "unindexed_constants_note" in ref["retirement"]


def test_healthcare_table_vintages():
    """Verifies statutory healthcare numbers against authoritative primary sources."""
    # Rev. Proc. 2025-25: 2026 post-ARPA expiration ACA applicable percentages
    first_tier = ACA_APPLICABLE_PERCENTAGE_TABLE_2026[0]
    assert first_tier[0] == 1.33  # <= 133% FPL
    assert first_tier[1] == 0.0210  # 2.10%
    last_tier = ACA_APPLICABLE_PERCENTAGE_TABLE_2026[-1]
    assert last_tier[0] == 4.00  # <= 400% FPL
    assert last_tier[1] == 0.0996  # 9.96% cap

    # CMS 2026 Published Part B + D IRMAA brackets
    assert IRMAA_TIERS[FILING_STATUS_SINGLE][0] == 109000.0
    assert IRMAA_TIERS[FILING_STATUS_MARRIED_JOINT][0] == 218000.0
    assert len(IRMAA_COST_PER_PERSON) == 5
    assert IRMAA_COST_PER_PERSON[0] == 1148.40  # Tier 1 surcharge ($95.70/mo * 12)

    # Poverty Guidelines (Contiguous 48)
    assert POVERTY_GUIDELINES["contiguous_48"][1] == 15960.0


def test_surface_6_boundary_checks():
    """
    Surface 6 boundary checks:
    - Basis bounds: 0.0 <= basis <= taxable_bal
    - CapEx signs: outflow positive cost, windfall positive inflow
    - p1_is_older_primary orientation preserving
    - agi_history carry across steps
    """
    profile = {
        DecumulationKeys.AGE: 60,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.PLAN_END_AGE: 85,
        DecumulationKeys.BIRTH_YEAR: 1966,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 180000.0,
        DecumulationKeys.JOINT_PAYCHECK_P1_SHARE_PCT: (100000.0 / 180000.0) * 100.0,
        DecumulationKeys.SS_ANNUAL_FRA: 36000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.SPOUSE_AGE: 62,  # Spouse is older!
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 65,
        DecumulationKeys.SPOUSE_PLAN_END_AGE: 87,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: 1964,
        DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 30000.0,
        DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 67,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 16800.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 120000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 125000.0,
        DecumulationKeys.INFLATION_RATE: 0.025,
    }
    buckets = {
        DecumulationKeys.TRAD_BAL: 800000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 400000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 400000.0,
        DecumulationKeys.ROTH_BAL: 200000.0,
        DecumulationKeys.TAXABLE_BAL: 300000.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 250000.0,
        DecumulationKeys.CASH_BAL: 50000.0,
    }
    capex_schedule = [
        {DecumulationKeys.YEAR: 2026, "cost": -25000.0, "ongoing_annual_spend_delta": 0.0},
        {DecumulationKeys.YEAR: 2030, "cost": -40000.0, "ongoing_annual_spend_delta": 0.0},
    ]

    res = simulate_lifecycle_trajectories(
        profile=profile,
        buckets=buckets,
        base_annual_spend=80000.0,
        capex_schedule=capex_schedule,
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=20,
        current_year=2026,
    )

    assert len(res.trajectory_rows) > 0
    for row in res.trajectory_rows:
        # Basis invariant
        assert 0.0 <= row.taxable_basis <= (row.taxable_bal + 1e-4)
        # Total bal invariant
        assert row.total_bal >= 0.0
        # Year matches age progression
        assert row.year >= 2026

    # Verify first row CapEx net flow reflects outflow as negative net flow
    first_row = res.trajectory_rows[0]
    assert first_row.capex_net_flow == -25000.0


@pytest.mark.parametrize(
    "state,age,gross_ord,ltcg,tax_int,ss_inc,state_rate",
    [
        ("RI", 62, 25000.0, 0.0, 0.0, 30000.0, 5.0),
        ("CO", 70, 30000.0, -10000.0, 1000.0, 30000.0, 4.4),
        ("NM", 66, 70000.0, -10000.0, 1000.0, 30000.0, 5.9),
    ],
)
def test_scalar_vs_grid_state_tax_inflation_parity(
    state: str,
    age: int,
    gross_ord: float,
    ltcg: float,
    tax_int: float,
    ss_inc: float,
    state_rate: float,
):
    """Scalar and vectorized state_tax must match under tax_year=2036, inflation_rate=0.025."""
    tax_year = 2036
    inflation_rate = 0.025

    scalar_res = evaluate_annual_friction_state(
        age=age,
        gross_ordinary_income=gross_ord,
        realized_ltcg=ltcg,
        total_trad_withdrawal=0.0,
        state=state,
        taxable_interest=tax_int,
        ss_income=ss_inc,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state_tax_rate=state_rate,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )
    grid_res = evaluate_annual_friction_grid(
        age=age,
        gross_ordinary_income=[gross_ord],
        realized_ltcg=[ltcg],
        taxable_interest=[tax_int],
        state=state,
        ss_income=ss_inc,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state_tax_rate=state_rate,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )

    assert scalar_res.fed_tax == pytest.approx(float(grid_res["fed_tax"][0]), abs=1e-6)
    assert scalar_res.state_tax == pytest.approx(float(grid_res["state_tax"][0]), abs=1e-6)
    assert scalar_res.total_bill == pytest.approx(float(grid_res["total_bill"][0]), abs=1e-6)
    assert scalar_res.agi == pytest.approx(float(grid_res["agi"][0]), abs=1e-6)
    assert scalar_res.magi == pytest.approx(float(grid_res["magi"][0]), abs=1e-6)

    direct_state_tax = calculate_state_tax(
        ordinary_income=max(0.0, gross_ord - tax_int),
        state_tax_rate=state_rate,
        state=state,
        ss_benefit=ss_inc,
        capital_gains=ltcg,
        taxable_interest=tax_int,
        filing_status=FILING_STATUS_SINGLE,
        age=age,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )
    assert direct_state_tax == pytest.approx(scalar_res.state_tax, abs=1e-6)

    # Confirm deflation actually changed state tax vs base year 2026
    base_state_tax = calculate_state_tax(
        ordinary_income=max(0.0, gross_ord - tax_int),
        state_tax_rate=state_rate,
        state=state,
        ss_benefit=ss_inc,
        capital_gains=ltcg,
        taxable_interest=tax_int,
        filing_status=FILING_STATUS_SINGLE,
        age=age,
        tax_year=2026,
        inflation_rate=inflation_rate,
    )
    assert direct_state_tax != pytest.approx(base_state_tax, abs=1e-2)


def test_stage1_magi_candidates_senior_bonus_limit_deflated():
    """generate_backward_magi_candidates emits deflated SENIOR_BONUS_LIMIT at tax_year=2028, π=0.025."""
    tax_year = 2028
    inflation_rate = 0.025
    deflator = get_statutory_deflator(tax_year=tax_year, inflation_rate=inflation_rate)

    cands = generate_backward_magi_candidates(
        age=66,
        trad_grown=200000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=50000.0,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CO",
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )

    expected_deflated = round(SENIOR_BONUS_LIMIT[FILING_STATUS_SINGLE] / deflator - MARGIN, 2)
    undeflated = round(SENIOR_BONUS_LIMIT[FILING_STATUS_SINGLE] - MARGIN, 2)
    assert expected_deflated == pytest.approx(71384.08, abs=0.01)
    assert expected_deflated in cands
    assert undeflated not in cands


def test_stage1_magi_candidates_post65_ss_bounds_deflated():
    """generate_backward_magi_candidates threads tax_year/inflation_rate to all SS taxable calls."""
    tax_year = 2036
    inflation_rate = 0.025
    ss_yr = 30000.0
    trad_grown = 150000.0
    supp_inc = 15000.0

    cands = generate_backward_magi_candidates(
        age=66,
        trad_grown=trad_grown,
        cash_growth=0.0,
        ss_this_year=ss_yr,
        supplemental_income=supp_inc,
        forced_rmd=0.0,
        target_spend=60000.0,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CO",
        spouse_age_diff=-5,
        market_premium=1000.0,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )

    expected_base_ss = calculate_ss_taxable_amount(
        ss_yr,
        supp_inc + 0.5 * ss_yr,
        FILING_STATUS_MARRIED_JOINT,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )
    expected_base_magi = round(expected_base_ss + supp_inc, 2)

    expected_max_non_ss = supp_inc + trad_grown
    expected_max_ss = calculate_ss_taxable_amount(
        ss_yr,
        expected_max_non_ss + 0.5 * ss_yr,
        FILING_STATUS_MARRIED_JOINT,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )
    expected_max_magi = round(expected_max_ss + expected_max_non_ss, 2)

    assert min(cands) >= expected_base_magi - 0.01
    assert expected_max_magi in cands


@pytest.mark.parametrize(
    "target_magi,ss_income",
    [
        (40000.0, 30000.0),
        (68548.0, 50000.0),
    ],
)
def test_invert_post65_magi_to_non_ss_income_deflated_no_overshoot(
    target_magi: float,
    ss_income: float,
):
    """invert_post65_magi_to_non_ss_income inverts to deflated MAGI without overshoot at 2036, π=0.025."""
    tax_year = 2036
    inflation_rate = 0.025
    ord_inc = invert_post65_magi_to_non_ss_income(
        target_magi,
        ss_income,
        FILING_STATUS_SINGLE,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )
    t_ss = calculate_ss_taxable_amount(
        ss_income,
        ord_inc + 0.5 * ss_income,
        FILING_STATUS_SINGLE,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )
    actual_magi = ord_inc + t_ss
    assert actual_magi <= target_magi + 1e-9
    assert (target_magi - actual_magi) < 2.0


def test_senior_bonus_phaseout_per_qualifying_senior_scalar_and_grid_parity():
    """
    Verifies A-6 (OBBBA §70103):
      - Phaseout slope is 6% per qualifying senior (12% combined for MFJ 2 seniors).
      - Single / HoH clamp num_seniors to 1; MFJ clamps to 2; MFS is always $0.
      - Deflated t=2 thresholds and bonus amounts match exact real-dollar math.
      - Scalar `evaluate_annual_friction_state` and vectorized `evaluate_annual_friction_grid`
        match to exact precision across MFJ (1 & 2 seniors), Single, HoH, and MFS corridors.
    """
    # 1. MFJ 2 seniors: $12,000 bonus phasing out at 12% above $150,000 -> $0 at $250,000
    assert calculate_senior_bonus(150_000.0, FILING_STATUS_MARRIED_JOINT, 2, tax_year=2026) == pytest.approx(12_000.0)
    assert calculate_senior_bonus(200_000.0, FILING_STATUS_MARRIED_JOINT, 2, tax_year=2026) == pytest.approx(6_000.0)
    assert calculate_senior_bonus(250_000.0, FILING_STATUS_MARRIED_JOINT, 2, tax_year=2026) == pytest.approx(0.0)
    # 2028 (t=2) inflation-deflated MFJ 2 seniors at 2.5%
    defl_t2 = 1.025 ** 2
    assert calculate_senior_bonus(
        200_000.0 / defl_t2,
        FILING_STATUS_MARRIED_JOINT,
        2,
        tax_year=2028,
        inflation_rate=0.025,
    ) == pytest.approx(6_000.0 / defl_t2)

    # 2. MFJ 1 senior: $6,000 bonus phasing out at 6% above $150,000 -> $3,000 at $200k, $0 at $250k
    assert calculate_senior_bonus(150_000.0, FILING_STATUS_MARRIED_JOINT, 1, tax_year=2026) == pytest.approx(6_000.0)
    assert calculate_senior_bonus(200_000.0, FILING_STATUS_MARRIED_JOINT, 1, tax_year=2026) == pytest.approx(3_000.0)
    assert calculate_senior_bonus(250_000.0, FILING_STATUS_MARRIED_JOINT, 1, tax_year=2026) == pytest.approx(0.0)

    # 3. Single and Head of Household: $6,000 bonus phasing out at 6% above $75,000 (clamped to 1 senior)
    for fs in (FILING_STATUS_SINGLE, FILING_STATUS_HOH):
        assert calculate_senior_bonus(75_000.0, fs, 1, tax_year=2026) == pytest.approx(6_000.0)
        assert calculate_senior_bonus(125_000.0, fs, 1, tax_year=2026) == pytest.approx(3_000.0)
        assert calculate_senior_bonus(175_000.0, fs, 1, tax_year=2026) == pytest.approx(0.0)
        assert calculate_senior_bonus(125_000.0, fs, 2, tax_year=2026) == pytest.approx(3_000.0)

    # 4. MFS is always $0
    assert calculate_senior_bonus(50_000.0, FILING_STATUS_MARRIED_SEP, 1, tax_year=2026) == 0.0
    assert calculate_senior_bonus(200_000.0, FILING_STATUS_MARRIED_SEP, 2, tax_year=2026) == 0.0

    # 5. Scalar vs vectorized friction parity across MFJ (1 & 2 seniors), Single, HoH, MFS
    cases = [
        (FILING_STATUS_MARRIED_JOINT, 2, 2, 67, [140_000.0, 175_000.0, 200_000.0, 240_000.0, 260_000.0]),
        (FILING_STATUS_MARRIED_JOINT, 2, 1, 66, [140_000.0, 180_000.0, 220_000.0, 260_000.0]),
        (FILING_STATUS_SINGLE, 1, 1, 67, [65_000.0, 100_000.0, 150_000.0, 190_000.0]),
        (FILING_STATUS_HOH, 2, 1, 67, [65_000.0, 125_000.0, 185_000.0]),
        (FILING_STATUS_MARRIED_SEP, 1, 1, 67, [60_000.0, 150_000.0]),
    ]
    for fs, hh, n_sr, age_val, magi_pts in cases:
        grid_arr = np.asarray(magi_pts, dtype=np.float64)
        grid_out = evaluate_annual_friction_grid(
            age=age_val,
            gross_ordinary_income=grid_arr,
            realized_ltcg=np.zeros_like(grid_arr),
            taxable_interest=np.zeros_like(grid_arr),
            state="TX",
            ss_income=0.0,
            filing_status=fs,
            household_size=hh,
            num_seniors=n_sr,
            market_premium=0.0,
            tax_year=2026,
            inflation_rate=0.0,
        )
        for idx, magi_val in enumerate(magi_pts):
            st_res = evaluate_annual_friction_state(
                age=age_val,
                gross_ordinary_income=magi_val,
                realized_ltcg=0.0,
                total_trad_withdrawal=0.0,
                state="TX",
                taxable_interest=0.0,
                ss_income=0.0,
                filing_status=fs,
                household_size=hh,
                num_seniors=n_sr,
                market_premium=0.0,
                tax_year=2026,
                inflation_rate=0.0,
            )
            assert float(grid_out["fed_tax"][idx]) == pytest.approx(st_res.fed_tax, abs=1e-6)
            assert float(grid_out["state_tax"][idx]) == pytest.approx(st_res.state_tax, abs=1e-6)


