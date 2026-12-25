"""
Feed-Forward Schedule A Itemization, OBBBA $40,000 SALT Cap (`P.L. 119-21 §70120`),
IRS Joint and Last Survivor Table II (`Treas. Reg. §1.401(a)(9)-9(d)`), and
40% IRC §2001 + §691(c) IRD Federal Estate Tax Oracles (`Step 1`).
"""
from __future__ import annotations

import numpy as np
import pytest

from ebenezer.config import (
    BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
    DEFAULT_USER_PROFILE,
    FILING_STATUS_HOH,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
)
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_models import (
    BeneficiaryAccountSpec,
    TaxPlanningProfile,
)
from ebenezer.finance.dp_beneficiary_window import (
    WindowYearSpec,
    solve_beneficiary_window_4d,
)
from ebenezer.finance.dp_stage1_tensor import (
    generate_backward_magi_candidates,
    solve_backward_induction,
)
from ebenezer.finance.tax_engine import (
    AGE_65_ADD_ON,
    FEDERAL_ESTATE_EXEMPTION_MFJ_2026,
    FEDERAL_ESTATE_EXEMPTION_SINGLE_2026,
    FEDERAL_ESTATE_TAX_RATE,
    JOINT_LIFE_TABLE_II,
    MARGIN,
    RMD_FACTORS,
    STANDARD_DEDUCTION,
    ScheduleADeductionInputs,
    calculate_federal_tax,
    calculate_progressive_heir_trad_tax,
    calculate_senior_bonus,
    calculate_state_tax,
    compute_schedule_a_itemized_deduction,
    compute_statutory_salt_cap,
    evaluate_annual_friction_grid,
    evaluate_annual_friction_state,
    get_joint_life_rmd_factor,
    get_rmd_factor,
    get_statutory_deflator,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)

ALL_FILING_STATUSES = (
    FILING_STATUS_SINGLE,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_HOH,
)


def test_obbba_statutory_salt_cap_indexing_torpedo_sunset_and_deflation() -> None:
    """
    Verifies P.L. 119-21 §70120 (`compute_statutory_salt_cap`):
      1. 2025 base `$40,000` (`$20,000` MFS) and `$500,000` (`$250,000` MFS) threshold.
      2. 2026-2029 `1%/yr` nominal indexing (`$40,400` / `$505,000` in `2026`).
      3. Exact `30%` phase-down slope ("SALT torpedo") down to `$10,000` (`$5,000` MFS) floor.
      4. Pre-2025 (`2024`) and 2030 sunset reversion to `$10,000`/`$5,000` vs `extend_salt_cap=True`.
      5. `(1 + π)ᵗ` real-dollar deflation across scalar and vectorized arrays.
    """
    # 1. 2025 baseline
    assert compute_statutory_salt_cap(200_000.0, FILING_STATUS_MARRIED_JOINT, tax_year=2025) == pytest.approx(40_000.0)
    assert compute_statutory_salt_cap(200_000.0, FILING_STATUS_MARRIED_SEP, tax_year=2025) == pytest.approx(20_000.0)
    assert compute_statutory_salt_cap(550_000.0, FILING_STATUS_SINGLE, tax_year=2025) == pytest.approx(
        40_000.0 - 0.30 * 50_000.0
    )
    assert compute_statutory_salt_cap(600_000.0, FILING_STATUS_SINGLE, tax_year=2025) == pytest.approx(10_000.0)
    assert compute_statutory_salt_cap(900_000.0, FILING_STATUS_SINGLE, tax_year=2025) == pytest.approx(10_000.0)

    # 2. 2026 1% indexed ($40,400 cap, $505,000 onset, $606,333.3333... completion)
    assert compute_statutory_salt_cap(505_000.0, FILING_STATUS_MARRIED_JOINT, tax_year=2026) == pytest.approx(40_400.0)
    assert compute_statutory_salt_cap(555_000.0, FILING_STATUS_MARRIED_JOINT, tax_year=2026) == pytest.approx(
        40_400.0 - 0.30 * 50_000.0
    )
    end_2026 = 505_000.0 + (40_400.0 - 10_000.0) / 0.30
    assert compute_statutory_salt_cap(end_2026, FILING_STATUS_HOH, tax_year=2026) == pytest.approx(
        10_000.0, abs=1e-6
    )
    assert compute_statutory_salt_cap(252_500.0, FILING_STATUS_MARRIED_SEP, tax_year=2026) == pytest.approx(20_200.0)
    assert compute_statutory_salt_cap(end_2026 * 0.5, FILING_STATUS_MARRIED_SEP, tax_year=2026) == pytest.approx(
        5_000.0, abs=1e-6
    )

    # 3. 2029 1.01^4 indexing vs 2030 sunset & pre-2025
    assert compute_statutory_salt_cap(100_000.0, FILING_STATUS_SINGLE, tax_year=2024) == pytest.approx(10_000.0)
    assert compute_statutory_salt_cap(100_000.0, FILING_STATUS_SINGLE, tax_year=2029) == pytest.approx(
        40_000.0 * (1.01 ** 4)
    )
    assert compute_statutory_salt_cap(100_000.0, FILING_STATUS_SINGLE, tax_year=2030, extend_salt_cap=False) == pytest.approx(
        10_000.0
    )
    assert compute_statutory_salt_cap(100_000.0, FILING_STATUS_MARRIED_SEP, tax_year=2030, extend_salt_cap=False) == pytest.approx(
        5_000.0
    )
    assert compute_statutory_salt_cap(100_000.0, FILING_STATUS_SINGLE, tax_year=2030, extend_salt_cap=True) == pytest.approx(
        40_000.0 * (1.01 ** 5)
    )

    # 4. Real-dollar (1 + π)^t deflation & scalar-vs-vectorized parity
    defl_2028 = get_statutory_deflator(tax_year=2028, inflation_rate=0.03)
    idx_2028 = 1.01 ** 3
    magi_vec = np.array([0.0, 250_000.0, 495_000.0, 540_000.0, 750_000.0], dtype=np.float64)
    vec_caps = compute_statutory_salt_cap(
        magi_vec,
        FILING_STATUS_MARRIED_JOINT,
        tax_year=2028,
        extend_salt_cap=False,
        inflation_rate=0.03,
    )
    assert isinstance(vec_caps, np.ndarray)
    assert float(vec_caps[0]) == pytest.approx((40_000.0 * idx_2028) / defl_2028, abs=1e-6)
    assert float(vec_caps[-1]) == pytest.approx(10_000.0 / defl_2028, abs=1e-6)
    for k, m_val in enumerate(magi_vec):
        sc_cap = compute_statutory_salt_cap(
            float(m_val),
            FILING_STATUS_MARRIED_JOINT,
            tax_year=2028,
            extend_salt_cap=False,
            inflation_rate=0.03,
        )
        assert float(vec_caps[k]) == pytest.approx(sc_cap, abs=1e-9)

    # Sunset year 2032 with inflation deflates the $10,000 floor in real dollars
    defl_2032 = get_statutory_deflator(tax_year=2032, inflation_rate=0.025)
    vec_2032 = compute_statutory_salt_cap(
        magi_vec, FILING_STATUS_SINGLE, tax_year=2032, extend_salt_cap=False, inflation_rate=0.025
    )
    assert np.allclose(vec_2032, 10_000.0 / defl_2032)

    # Input validation
    for bad in (True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            compute_statutory_salt_cap(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_statutory_salt_cap(100_000.0, tax_year=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_statutory_salt_cap(100_000.0, extend_salt_cap="yes")  # type: ignore[arg-type]


def test_acyclic_schedule_a_itemization_senior_bonus_stacking_and_grid_parity() -> None:
    """
    Verifies feed-forward Schedule A itemization across `calculate_federal_tax`,
    `evaluate_annual_friction_state`, and `evaluate_annual_friction_grid`:
      1. High-tax `CA`/`NY` conversion auto-triggers SALT itemization even at `$0` property tax.
      2. Property tax + mortgage interest + `7.5%` AGI medical floor + `60%` AGI charitable cap.
      3. Additive `$6,000`/`$12,000` OBBBA Senior Bonus on top of itemized deductions (`§70103`).
      4. MFS `$0` Senior Bonus + halved `$20,200` SALT cap.
      5. Exact scalar-vs-vectorized parity across all 4 filing statuses.
    """
    # 1. High-tax CA Single conversion ($350,000 ordinary income, $0 property tax, schedule_a=None):
    # CA state tax (~$29,779) exceeds Single $16,100 standard deduction and auto-itemizes up to $40,400 cap!
    ca_st = calculate_state_tax(350_000.0, state="CA", filing_status=FILING_STATUS_SINGLE, age=61, tax_year=2026)
    assert ca_st > STANDARD_DEDUCTION[FILING_STATUS_SINGLE] + 10_000.0

    fric_ca = evaluate_annual_friction_state(
        age=61,
        gross_ordinary_income=350_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="CA",
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        tax_year=2026,
    )
    fed_std_only, _ = calculate_federal_tax(
        ordinary_income=350_000.0,
        filing_status=FILING_STATUS_SINGLE,
        tax_year=2026,
    )
    assert fric_ca.itemized_deduction == pytest.approx(ca_st, abs=1e-6)
    assert fric_ca.effective_deduction == pytest.approx(ca_st, abs=1e-6)
    assert fric_ca.fed_tax < fed_std_only - 3_000.0

    # 2. Full Schedule A components: property tax + mortgage interest + 7.5% medical floor + 60% charitable cap
    sched_full = ScheduleADeductionInputs(
        property_tax=18_000.0,
        mortgage_interest=22_000.0,
        charitable=90_000.0,
        medical=15_000.0,
    )
    # At AGI = $100,000, state_tax_paid = $30,000 (2026 Single):
    # - SALT: min($40,400, $30,000 + $18,000) = $40,400
    # - Medical: max(0, $15,000 - 0.075 * $100,000) = $7,500
    # - Charitable: min($90,000, 0.60 * $100,000) = $60,000
    # - Mortgage interest: $22,000 -> Total = $129,900
    item_100k = compute_schedule_a_itemized_deduction(
        100_000.0,
        30_000.0,
        filing_status=FILING_STATUS_SINGLE,
        schedule_a=sched_full,
        tax_year=2026,
    )
    assert item_100k == pytest.approx(40_400.0 + 22_000.0 + 60_000.0 + 7_500.0, abs=1e-6)

    # 3. Additive OBBBA $6,000 / $12,000 Senior Bonus on top of itemized deductions (MFJ 2 seniors @ $140k)
    sched_home = ScheduleADeductionInputs(
        property_tax=16_000.0,
        mortgage_interest=18_000.0,
        charitable=10_000.0,
        medical=12_000.0,
    )
    fric_sr_mfj = evaluate_annual_friction_state(
        age=68,
        gross_ordinary_income=140_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="NY",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        tax_year=2026,
        schedule_a=sched_home,
    )
    sr_bonus_expected = calculate_senior_bonus(140_000.0, FILING_STATUS_MARRIED_JOINT, 2, tax_year=2026)
    assert sr_bonus_expected == pytest.approx(12_000.0)
    assert fric_sr_mfj.itemized_deduction > STANDARD_DEDUCTION[FILING_STATUS_MARRIED_JOINT] + 2 * AGE_65_ADD_ON[FILING_STATUS_MARRIED_JOINT]
    assert fric_sr_mfj.effective_deduction == pytest.approx(
        fric_sr_mfj.itemized_deduction + 12_000.0, abs=1e-6
    )

    # 4. MFS: $0 Senior Bonus + halved $20,200 SALT cap
    fric_sr_mfs = evaluate_annual_friction_state(
        age=68,
        gross_ordinary_income=140_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="NY",
        filing_status=FILING_STATUS_MARRIED_SEP,
        household_size=1,
        tax_year=2026,
        schedule_a=ScheduleADeductionInputs(property_tax=25_000.0, mortgage_interest=5_000.0),
    )
    assert fric_sr_mfs.itemized_deduction == pytest.approx(20_200.0 + 5_000.0, abs=1e-6)
    assert fric_sr_mfs.effective_deduction == pytest.approx(fric_sr_mfs.itemized_deduction, abs=1e-6)

    # 5. Scalar vs Vectorized parity across all 4 filing statuses and SALT torpedo bands
    ord_arr = np.array([45_000.0, 140_000.0, 510_000.0, 560_000.0, 680_000.0], dtype=np.float64)
    cg_arr = np.array([0.0, 20_000.0, 30_000.0, -20_000.0, 100_000.0], dtype=np.float64)
    int_arr = np.array([1_000.0, 5_000.0, 10_000.0, 8_000.0, 15_000.0], dtype=np.float64)
    for fs in ALL_FILING_STATUSES:
        is_mfj = fs == FILING_STATUS_MARRIED_JOINT
        vec = evaluate_annual_friction_grid(
            age=67,
            gross_ordinary_income=ord_arr + int_arr,
            realized_ltcg=cg_arr,
            taxable_interest=int_arr,
            state="CA",
            ss_income=28_000.0,
            filing_status=fs,
            household_size=2 if is_mfj else 1,
            lookback_magi=150_000.0,
            tax_year=2027,
            inflation_rate=0.025,
            local_tax_rate=1.0,
            schedule_a=sched_home,
            extend_salt_cap=True,
        )
        for k in range(len(ord_arr)):
            sc = evaluate_annual_friction_state(
                age=67,
                gross_ordinary_income=float(ord_arr[k] + int_arr[k]),
                realized_ltcg=float(cg_arr[k]),
                total_trad_withdrawal=0.0,
                state="CA",
                taxable_interest=float(int_arr[k]),
                ss_income=28_000.0,
                filing_status=fs,
                household_size=2 if is_mfj else 1,
                lookback_magi=150_000.0,
                tax_year=2027,
                inflation_rate=0.025,
                local_tax_rate=1.0,
                schedule_a=sched_home,
                extend_salt_cap=True,
            )
            assert float(vec["itemized_deduction"][k]) == pytest.approx(sc.itemized_deduction, abs=1e-5)
            assert float(vec["effective_deduction"][k]) == pytest.approx(sc.effective_deduction, abs=1e-5)
            assert float(vec["fed_tax"][k]) == pytest.approx(sc.fed_tax, abs=1e-5)
            assert float(vec["state_tax"][k]) == pytest.approx(sc.state_tax, abs=1e-5)
            assert float(vec["total_bill"][k]) == pytest.approx(sc.total_bill, abs=1e-5)

    # Validation guards on ScheduleADeductionInputs
    for field_kw in ("property_tax", "mortgage_interest", "charitable", "medical"):
        for bad_v in (-1.0, True, False, float("nan"), float("inf"), None):
            with pytest.raises(ValueError):
                ScheduleADeductionInputs(**{field_kw: bad_v})  # type: ignore[arg-type]


def test_stage1_candidates_inject_salt_phaseout_medical_saturation_and_itemized_brackets() -> None:
    """
    Verifies `generate_backward_magi_candidates` injects:
      - OBBBA SALT phaseout onset (`$505,000 - $2`) and completion (`$606,333.33 - $2`) in 2026
        (`$252,500 - $2` and `$303,166.67 - $2` MFS), omitted post-2029 sunset unless `extend_salt_cap=True`.
      - `7.5%` medical floor disappearance knee (`medical / 0.075 - $2`) and `60%` charitable knee.
      - SALT cap saturation knee (`s_tax(agi) + prop_tax == salt_cap(agi)`).
      - Itemized-shifted federal bracket knees (`limit + itemized_ded - $2`).
    """
    sched = ScheduleADeductionInputs(
        property_tax=15_000.0,
        mortgage_interest=24_000.0,
        charitable=12_000.0,
        medical=9_000.0,
    )
    cands_2026 = generate_backward_magi_candidates(
        age=62,
        trad_grown=1_000_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=80_000.0,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CA",
        market_premium=0.0,
        tax_year=2026,
        schedule_a=sched,
    )
    assert round(505_000.0 - MARGIN, 2) in cands_2026
    assert round(505_000.0 + (40_400.0 - 10_000.0) / 0.30 - MARGIN, 2) in cands_2026
    # Medical floor disappearance: $9,000 / 0.075 = $120,000 -> $119,998.00
    assert round(9_000.0 / 0.075 - MARGIN, 2) in cands_2026
    # Charitable 60% cap: $12,000 / 0.60 = $20,000 -> $20,002.00
    assert round(12_000.0 / 0.60 + MARGIN, 2) in cands_2026

    # On the 24% MFJ bracket ceiling ($403,550), CA state tax + $15k property tax exceeds $40,400,
    # so itemized deduction saturates at $40,400 + $24,000 + $12,000 = $76,400 -> $479,948.00!
    assert round(403_550.0 + 76_400.0 - MARGIN, 2) in cands_2026
    # On the 22% MFJ bracket ceiling ($211,400), SALT is not yet saturated ($15k + CA tax < $40,400),
    # and the fixed-point itemized knee satisfies `agi - itemized_ded(agi) == $211,400`!
    assert any(
        abs(
            (
                (c + MARGIN)
                - compute_schedule_a_itemized_deduction(
                    c + MARGIN,
                    calculate_state_tax(
                        c + MARGIN, state="CA", filing_status=FILING_STATUS_MARRIED_JOINT
                    ),
                    filing_status=FILING_STATUS_MARRIED_JOINT,
                    schedule_a=sched,
                    tax_year=2026,
                )
            )
            - 211_400.0
        )
        < 1.0
        for c in cands_2026
    )

    # SALT saturation knee in CA: s_tax(agi) + $15,000 == $40,400 -> s_tax(agi) == $25,400
    sat_candidates = [
        c
        for c in cands_2026
        if abs(
            (calculate_state_tax(c + MARGIN, state="CA", filing_status=FILING_STATUS_MARRIED_JOINT) + 15_000.0)
            - 40_400.0
        )
        < 5.0
    ]
    assert len(sat_candidates) >= 1

        # MFS halved SALT phaseout knees ($252,500 - $2 and $303,166.67 - $2) when itemizing
    sched_mfs = ScheduleADeductionInputs(property_tax=8_000.0, mortgage_interest=14_000.0)
    cands_mfs = generate_backward_magi_candidates(
        age=62,
        trad_grown=800_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=60_000.0,
        filing_status=FILING_STATUS_MARRIED_SEP,
        household_size=1,
        state="NY",
        market_premium=0.0,
        tax_year=2026,
        schedule_a=sched_mfs,
    )
    assert round(252_500.0 - MARGIN, 2) in cands_mfs
    assert round(252_500.0 + (20_200.0 - 5_000.0) / 0.30 - MARGIN, 2) in cands_mfs

    # Non-itemizing flat/zero-tax household (CO MFJ without Schedule A) does NOT get spurious
    # $505k / $606.3k SALT candidates when state tax at $505k ($20,803) is below $32,200 std ded!
    cands_co_no_sched = generate_backward_magi_candidates(
        age=60,
        trad_grown=900_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=80_000.0,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CO",
        market_premium=0.0,
        tax_year=2026,
    )
    assert round(505_000.0 - MARGIN, 2) not in cands_co_no_sched

    # 2030 sunset suppresses OBBBA SALT phaseout knees unless extend_salt_cap=True
    cands_2030_sunset = generate_backward_magi_candidates(
        age=62,
        trad_grown=1_000_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=70_000.0,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CA",
        market_premium=0.0,
        tax_year=2030,
        extend_salt_cap=False,
    )
    cands_2030_ext = generate_backward_magi_candidates(
        age=62,
        trad_grown=1_000_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=70_000.0,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CA",
        market_premium=0.0,
        tax_year=2030,
        extend_salt_cap=True,
    )
    thresh_2030 = round(500_000.0 * (1.01 ** 5) - MARGIN, 2)
    assert thresh_2030 not in cands_2030_sunset
    assert thresh_2030 in cands_2030_ext


def test_irs_joint_life_table_ii_exact_statutory_factors_and_table_iii_fallback() -> None:
    """
    Verifies `JOINT_LIFE_TABLE_II` and `get_joint_life_rmd_factor`:
      1. Exact `0.0` match with `RMD_FACTORS` (`Table III`) across all 49 ages `72..120` when
         `owner_age - spouse_age == 10`.
      2. Exact statutory Table II values when `is_mfj=True` and `owner_age - spouse_age > 10`
         (`(72, 60) == 28.8`, `(75, 60) == 28.3`, `(73, 55) == 32.6`, `(80, 65) == 23.8`),
         symmetry, and monotonicity in both ages.
      3. Strict Table III fallback when `is_mfj=False`, `spouse_age is None`, or `owner_age - spouse_age <= 10`.
    """
    assert JOINT_LIFE_TABLE_II.shape == (121, 121)
    assert np.allclose(JOINT_LIFE_TABLE_II, JOINT_LIFE_TABLE_II.T)
    assert np.all(np.diff(JOINT_LIFE_TABLE_II, axis=0) <= 1e-12)
    assert np.all(np.diff(JOINT_LIFE_TABLE_II, axis=1) <= 1e-12)

    for age_a in range(72, 121):
        assert float(JOINT_LIFE_TABLE_II[age_a, age_a - 10]) == RMD_FACTORS[age_a]
        # Exact 10-year gap uses Table III (which equals Table II at a - 10!)
        assert get_joint_life_rmd_factor(age_a, age_a - 10, is_mfj=True) == RMD_FACTORS[age_a]
        # 11+ year gap exceeds Table III for ages where longevity difference moves tenth-year rounding
        assert get_joint_life_rmd_factor(age_a, max(0, age_a - 15), is_mfj=True) >= RMD_FACTORS[age_a]

    assert get_joint_life_rmd_factor(72, 60, is_mfj=True) == pytest.approx(28.8)
    assert get_joint_life_rmd_factor(75, 60, is_mfj=True) == pytest.approx(28.3)
    assert get_joint_life_rmd_factor(73, 55, is_mfj=True) == pytest.approx(32.6)
    assert get_joint_life_rmd_factor(80, 65, is_mfj=True) == pytest.approx(23.8)
    assert get_joint_life_rmd_factor(85, 70, is_mfj=True) == pytest.approx(19.5)
    assert get_joint_life_rmd_factor(90, 75, is_mfj=True) == pytest.approx(15.4)

    # Fallback to Table III when not MFJ, spouse_age is None, or gap <= 10
    assert get_joint_life_rmd_factor(75, 60, is_mfj=False) == get_rmd_factor(75)
    assert get_joint_life_rmd_factor(75, None, is_mfj=True) == get_rmd_factor(75)
    assert get_joint_life_rmd_factor(75, 65, is_mfj=True) == get_rmd_factor(75)
    assert get_joint_life_rmd_factor(75, 78, is_mfj=True) == get_rmd_factor(75)
    assert get_joint_life_rmd_factor(125, 125, is_mfj=True) == pytest.approx(2.0)

    # Validation guards
    for bad_owner in (71, 0, -5, True, False, None):
        with pytest.raises(ValueError):
            get_joint_life_rmd_factor(bad_owner, 55, is_mfj=True)  # type: ignore[arg-type]
    for bad_sp in (-1, True, False, 55.5):
        with pytest.raises(ValueError):
            get_joint_life_rmd_factor(75, bad_sp, is_mfj=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        get_joint_life_rmd_factor(75, 55, is_mfj=1)  # type: ignore[arg-type]


def test_federal_estate_tax_irc2001_and_irc691c_ird_deduction_in_terminal_value() -> None:
    """
    Verifies `40%` IRC §2001 + §691(c) IRD federal estate tax inside `terminal_after_tax_value`:
      1. Exact `$0` estate tax at/below `$15,000,000` Single/MFS/HOH and `$30,000,000` MFJ.
      2. Exact `40%` estate tax on Taxable / Roth excess above exemption when `trad_bal == 0`.
      3. Exact `0.60 * (1 - legacy_tax_rate)` marginal retention on estate-taxed Traditional IRA
         dollars via IRC §691(c) IRD deduction across both `0 < E < trad_bal` and `E >= trad_bal`.
      4. Omission when `legacy_tax_rate == 0.0` (`optimization_goal == "self"`).
      5. Pre-death Roth conversion estate-tax reduction benefit above `$30,000,000` MFJ.
      6. Scalar-vs-3D-NumPy tensor parity and Stage-1 `solve_backward_induction` MFJ `$30M` parity.
    """
    assert FEDERAL_ESTATE_TAX_RATE == pytest.approx(0.40)
    assert FEDERAL_ESTATE_EXEMPTION_SINGLE_2026 == pytest.approx(15_000_000.0)
    assert FEDERAL_ESTATE_EXEMPTION_MFJ_2026 == pytest.approx(30_000_000.0)

    leg = 0.24
    hvf = float(roth_inheritance_value_factor(0.05, leg, years=10))

    # 1. At or below $15M Single / $30M MFJ: $0 estate tax (progressive 10-year SECURE 2.0 heir tax)
    exp_trad_tax_5m = float(calculate_progressive_heir_trad_tax(5_000_000.0, leg))
    for non_mfj in (FILING_STATUS_SINGLE, FILING_STATUS_MARRIED_SEP, FILING_STATUS_HOH):
        val_at_15m = terminal_after_tax_value(
            5_000_000.0, 5_000_000.0, 5_000_000.0, leg, hvf, filing_status=non_mfj
        )
        assert isinstance(val_at_15m, float)
        assert val_at_15m == pytest.approx(
            (5_000_000.0 - exp_trad_tax_5m) + 5_000_000.0 * hvf + 5_000_000.0, abs=1e-6
        )

    # $25M MFJ <= $30M MFJ exemption -> $0 estate tax; $25M Single -> $10M excess taxed!
    val_25m_mfj = terminal_after_tax_value(
        0.0, 5_000_000.0, 20_000_000.0, leg, 1.0, filing_status=FILING_STATUS_MARRIED_JOINT
    )
    val_25m_single = terminal_after_tax_value(
        0.0, 5_000_000.0, 20_000_000.0, leg, 1.0, filing_status=FILING_STATUS_SINGLE
    )
    assert val_25m_mfj == pytest.approx(25_000_000.0, abs=1e-6)
    assert val_25m_single == pytest.approx(25_000_000.0 - 0.40 * 10_000_000.0, abs=1e-6)

    # 2. IRC §691(c) IRD boundary A: E >= trad_bal ($5M Trad + $20M Taxable = $25M Single, E = $10M >= $5M)
    # D_ird = 0.40 * $5M = $2M -> T_taxable_ird = $3M (in 35% SECURE 2.0 10-year marginal band at 24% base!)
    val_ird_full = terminal_after_tax_value(
        5_000_000.0, 0.0, 20_000_000.0, leg, 1.0, is_mfj=False
    )
    # Adding $1M more Traditional -> T=$6M, E=$11M, D_ird=$2.4M, T_taxable_ird=$3.6M (still in 35% band: 0.60 * 0.65 = 0.39)
    val_ird_plus_1m = terminal_after_tax_value(
        6_000_000.0, 0.0, 20_000_000.0, leg, 1.0, is_mfj=False
    )
    assert (val_ird_plus_1m - val_ird_full) == pytest.approx(1_000_000.0 * 0.60 * (1.0 - 0.35), abs=1e-4)

    # 3. IRC §691(c) IRD boundary B: 0 < E < trad_bal ($12M Trad + $6M Taxable = $18M Single, E = $3M < $12M)
    # Only the $3M estate-taxed slice receives the §691(c) IRD deduction (D_ird = 0.40 * $3M = $1.2M -> T_taxable_ird = $10.8M)
    val_ird_partial = terminal_after_tax_value(
        12_000_000.0, 0.0, 6_000_000.0, leg, 1.0, is_mfj=False
    )
    expected_partial = (
        12_000_000.0
        - float(calculate_progressive_heir_trad_tax(10_800_000.0, leg))
        + 6_000_000.0
        - (0.40 * 3_000_000.0)
    )
    assert val_ird_partial == pytest.approx(expected_partial, abs=1e-4)

    # 4. Omitted when legacy_tax_rate == 0.0, or flat discount when progressive_heir_tax=False ("self" goal)
    assert terminal_after_tax_value(20_000_000.0, 10_000_000.0, 10_000_000.0, 0.0, 1.0, is_mfj=False) == pytest.approx(
        40_000_000.0
    )
    assert terminal_after_tax_value(
        20_000_000.0, 10_000_000.0, 10_000_000.0, 0.0, 1.0, is_mfj=False, include_estate_tax=True
    ) == pytest.approx(40_000_000.0 - 0.40 * 25_000_000.0)
    assert terminal_after_tax_value(
        20_000_000.0, 10_000_000.0, 10_000_000.0, leg, 1.0,
        is_mfj=False, include_estate_tax=False, progressive_heir_tax=False,
    ) == pytest.approx(20_000_000.0 * (1.0 - leg) + 20_000_000.0)
    assert terminal_after_tax_value(
        20_000_000.0, 10_000_000.0, 10_000_000.0, leg, 1.0, is_mfj=False, include_estate_tax=False
    ) == pytest.approx(
        20_000_000.0 - float(calculate_progressive_heir_trad_tax(20_000_000.0, leg)) + 20_000_000.0
    )

    # 5. Pre-death Roth conversion estate-tax reduction proof above $30,000,000 MFJ:
    # Household at $32M Trad + $4M Taxable = $36M MFJ (`E = $6M`), heir rate 37%, retiree converts $2M
    # at 35% ($700k tax paid from Taxable -> gross estate shrinks to $35.3M, saving $280k of 40% estate tax!).
    heir_t = 0.37
    hvf_37 = float(roth_inheritance_value_factor(0.05, heir_t, years=10))
    pre_conv = terminal_after_tax_value(32_000_000.0, 0.0, 4_000_000.0, heir_t, hvf_37, is_mfj=True)
    post_conv = terminal_after_tax_value(
        30_000_000.0, 2_000_000.0, 3_300_000.0, heir_t, hvf_37, is_mfj=True
    )
    assert post_conv > pre_conv + 300_000.0

    # 6. 3D NumPy tensor parity + mixed 0.0/positive array legacy_tax_rate + Stage-1 final_age check
    t_3d, r_3d, c_3d = np.meshgrid(
        np.array([0.0, 8_000_000.0, 25_000_000.0]),
        np.array([0.0, 10_000_000.0]),
        np.array([5_000_000.0, 18_000_000.0]),
        indexing="ij",
    )
    arr_res = terminal_after_tax_value(t_3d, r_3d, c_3d, leg, hvf, is_mfj=True)
    assert isinstance(arr_res, np.ndarray) and arr_res.shape == t_3d.shape
    for idx in np.ndindex(t_3d.shape):
        sc_res = terminal_after_tax_value(
            float(t_3d[idx]), float(r_3d[idx]), float(c_3d[idx]), leg, hvf, is_mfj=True
        )
        assert float(arr_res[idx]) == pytest.approx(sc_res, abs=1e-5)

    leg_vec = np.array([0.0, 0.24, 0.37], dtype=np.float64)
    mix_arr = terminal_after_tax_value(
        np.array([20_000_000.0, 20_000_000.0, 20_000_000.0]),
        np.zeros(3),
        np.array([5_000_000.0, 5_000_000.0, 5_000_000.0]),
        leg_vec,
        1.0,
        is_mfj=False,
    )
    assert float(mix_arr[0]) == pytest.approx(25_000_000.0)
    assert float(mix_arr[1]) == pytest.approx(
        terminal_after_tax_value(20_000_000.0, 0.0, 5_000_000.0, 0.24, 1.0, is_mfj=False)
    )

    s1_mfj = solve_backward_induction(
        retirement_age=89,
        final_age=90,
        target_spend=100_000.0,
        real_return=0.04,
        ss_benefit=0.0,
        ss_start_age=70,
        household_size=2,
        state="TX",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.24,
        grid_max_trad=25_000_000.0,
        grid_max_roth=10_000_000.0,
        grid_max_cash=10_000_000.0,
        grid_step_trad=12_500_000.0,
        grid_step_roth=10_000_000.0,
        grid_step_cash=10_000_000.0,
        do_conversions=False,
        current_year=2026,
    )
    # At T=$12.5M, R=$10M, C=$0 -> Gross $22.5M (<= $30M MFJ exemption, so $0 estate tax!)
    hvf_04 = float(roth_inheritance_value_factor(0.04, 0.24, years=10))
    assert float(s1_mfj["value_tables"][90][1, 1, 0]) == pytest.approx(
        (12_500_000.0 - float(calculate_progressive_heir_trad_tax(12_500_000.0, 0.24))) + 10_000_000.0 * hvf_04,
        abs=1e-3,
    )

    # Validation guards
    for bad_leg in (-0.01, 1.01, True, float("nan")):
        with pytest.raises(ValueError):
            terminal_after_tax_value(100.0, 100.0, 100.0, bad_leg, 1.0)
    with pytest.raises(ValueError):
        terminal_after_tax_value(100.0, 100.0, 100.0, 0.24, 1.0, estate_exemption=-1.0)
    with pytest.raises(ValueError):
        terminal_after_tax_value(100.0, 100.0, 100.0, 0.24, 1.0, is_mfj=1)  # type: ignore[arg-type]


def test_estate_tax_cross_view_ui_cone_summary_and_ben4d_unexpired_parity() -> None:
    """
    Verifies cross-caller IRC §2001 + §691(c) estate tax parity:
      1. `simulate_retirement_decumulation` agrees to `$0.01` across `trajectory[-1]["after_tax_bal"]`,
         `summary["terminal_wealth_optimal"]`, and `retirement_wealth_cone["after_tax_p50"][-1]`
         (plus nominal `(1 + π)ᵗ` counterparts) above `$15M` Single and across MFJ widow DSUE (`$30M`).
      2. `solve_beneficiary_window_4d` (`v_3d_post=None`, `plan_end_age < inherited_final_year`)
         evaluates `40%` estate tax + §691(c) IRD deduction on unexpired `next_b > 0`.
    """
    cur_yr = user_today("America/New_York").year
    # 1a. Single retiree above $15M exemption ($5M Trad + $20M Taxable = $25M initial)
    prof_single = dict(DEFAULT_USER_PROFILE)
    prof_single.update(
        {
            "birth_year": cur_yr - 85,
            "age": 85,
            "retirement_age": 65,
            "plan_end_age": 88,
            "is_retired": 1,
            "has_partner": 0,
            "filing_status": FILING_STATUS_SINGLE,
            "household_size": 1,
            "state": "TX",
            "state_tax_rate": 0.0,
            "retirement_planning_mode": "fixed_both",
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 120_000.0,
            "inflation_rate": 0.025,
            "mc_runs": 50,
            "spending_policy": "fixed",
            "do_conversions": 0,
            "legacy_tax_rate": 0.24,
            "optimization_goal": "heirs",
            "user_timezone": "America/New_York",
        }
    )
    buckets_single = {
        "cash_bal": 0.0,
        "taxable_bal": 20_000_000.0,
        "taxable_basis_total": 20_000_000.0,
        "taxable_basis_pct": 100.0,
        "trad_bal": 5_000_000.0,
        "roth_bal": 0.0,
        "hsa_bal": 0.0,
        "illiquid_bal": 0.0,
        "liability_bal": 0.0,
        "total_net_worth": 25_000_000.0,
        "liquid_net_worth": 25_000_000.0,
        "person_1_trad_bal": 5_000_000.0,
        "person_2_trad_bal": 0.0,
        "joint_trad_bal": 0.0,
        "person_1_roth_bal": 0.0,
        "person_2_roth_bal": 0.0,
        "joint_roth_bal": 0.0,
        "beneficiary_accounts": [],
        "overall_allocation": {"stock_pct": 60.0, "bond_pct": 40.0, "cash_pct": 0.0},
    }
    res_single = simulate_retirement_decumulation(
        profile=prof_single,
        buckets=buckets_single,
        base_annual_spend=120_000.0,
        capex_schedule=[],
        real_return=0.02,
        volatility=0.0,
        mc_runs=50,
    )
    end_gross_single = float(res_single["summary"]["optimal_ending_gross_wealth"])
    assert end_gross_single > 20_000_000.0
    assert res_single["trajectory"][-1]["after_tax_bal"] == pytest.approx(
        res_single["summary"]["terminal_wealth_optimal"], abs=0.02
    )
    assert res_single["retirement_wealth_cone"]["after_tax_p50"][-1] == pytest.approx(
        res_single["summary"]["terminal_wealth_optimal"], abs=0.02
    )
    assert res_single["nominal_trajectory"][-1]["after_tax_bal"] == pytest.approx(
        res_single["nominal_summary"]["terminal_wealth_optimal"], abs=0.05
    )
    # Cone x-axis ends at start-of-(last_year + 1) (`(1 + π)^3`), one year past `last_year` (`(1 + π)^2`)
    assert res_single["nominal_retirement_wealth_cone"]["after_tax_p50"][-1] == pytest.approx(
        res_single["nominal_summary"]["terminal_wealth_optimal"] * 1.025, abs=0.05
    )

    # 1b. MFJ survivor transition (primary dies at 86, spouse survives to 88) with $24M (< $30M DSUE)
    prof_mfj_dsue = dict(prof_single)
    prof_mfj_dsue.update(
        {
            "has_partner": 1,
            "filing_status": FILING_STATUS_MARRIED_JOINT,
            "household_size": 2,
            "plan_end_age": 86,
            "spouse_birth_year": cur_yr - 85,
            "spouse_age": 85,
            "spouse_retirement_age": 65,
            "spouse_plan_end_age": 88,
            "spouse_is_retired": 1,
        }
    )
    res_mfj_dsue = simulate_retirement_decumulation(
        profile=prof_mfj_dsue,
        buckets=buckets_single,
        base_annual_spend=120_000.0,
        capex_schedule=[],
        real_return=0.02,
        volatility=0.0,
        mc_runs=50,
    )
    assert res_mfj_dsue["trajectory"][-1]["after_tax_bal"] == pytest.approx(
        res_mfj_dsue["summary"]["terminal_wealth_optimal"], abs=0.02
    )
    assert res_mfj_dsue["summary"]["terminal_wealth_optimal"] > (
        res_single["summary"]["terminal_wealth_optimal"] + 3_000_000.0
    )

    # 2. 4D Beneficiary window with `v_3d_post=None` and unexpired `next_b > 0` above $15M Single
    ben_spec = BeneficiaryAccountSpec(
        account_id=701,
        name="Inherited Trad IRA",
        owner="person_1",
        tax_type="traditional",
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        final_year=2034,
        death_year=2024,
    )
    prof_4d = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        state="TX",
        state_tax_rate=0.0,
        birth_year=1956,
        inflation_rate=0.0,
        cash_percent_cash=0.0,
    )
    ys_terminal = WindowYearSpec(
        cal_year=2026,
        age=70,
        spouse_age=None,
        is_working=False,
        earned_income=0.0,
        pension_income=0.0,
        ss_income=0.0,
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        target_spend=0.0,
        r_ret=0.0,
        market_premium=0.0,
        allow_roth_conversion=False,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        num_seniors=1,
        lookback_seniors_t2=0,
        lookback_fs_t2=FILING_STATUS_SINGLE,
        irmaa_disc_2=1.0,
    )
    win_single = solve_beneficiary_window_4d(
        year_specs=[ys_terminal],
        profile=prof_4d,
        expiring_trad_specs=[ben_spec],
        init_trad_bal=10_000_000.0,
        init_roth_bal=0.0,
        init_cash_bal=10_000_000.0,
        init_ben_balances={701: 5_000_000.0},
        init_rmd_bases={701: 5_000_000.0},
        v_3d_post=None,
        grid_t_3d=None,
        grid_r_3d=None,
        grid_c_3d=None,
        legacy_tax_rate=0.24,
        roth_heir_factor=1.0,
        optimization_goal="heirs",
        taxable_basis_pct=100.0,
        n_t=5,
        n_r=3,
        n_c=5,
        n_b=5,
        max_t_override=10_000_000.0,
        max_r_override=1_000_000.0,
        max_c_override=10_000_000.0,
        max_b_override=5_000_000.0,
    )
    # At T=$10M, R=$0, C=$10M, B=$5M (0 spend, 0 return, 0 mandatory pre-RBD RMD, 0 voluntary draw),
    # keeping B=$5M untouched yields terminal_after_tax_value($15M, $0, $10M, 0.24, 1.0)
    # where E = $10M, D_ird = $4M -> T_taxable_ird = $11M -> $17,158,997.50
    expected_no_draw = float(
        terminal_after_tax_value(15_000_000.0, 0.0, 10_000_000.0, 0.24, 1.0, is_mfj=False)
    )
    assert expected_no_draw == pytest.approx(
        15_000_000.0 - float(calculate_progressive_heir_trad_tax(11_000_000.0, 0.24)) + 10_000_000.0 - 4_000_000.0
    )
    val_corner = float(win_single.v_4d_tables[2026][-1, 0, -1, -1])
    assert val_corner >= expected_no_draw - 1.0
    assert val_corner < 19_100_000.0
