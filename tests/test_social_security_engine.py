"""
Unit tests for Social Security retirement benefit calculation engine in ebenezer.finance.tax_engine.
"""
import pytest
from ebenezer.finance.tax_engine import (
    SOCIAL_SECURITY_WAGE_BASE,
    calculate_aime,
    calculate_pia_from_aime,
    adjust_ss_benefit_for_claim_age,
    adjust_spousal_benefit_for_claim_age,
)


def test_calculate_aime_35_years():
    # Exactly 35 years of constant $120k salary
    earnings = [120000.0] * 35
    expected_aime = 120000.0 / 12.0  # $10,000 / month
    assert pytest.approx(calculate_aime(earnings), 0.01) == expected_aime


def test_calculate_aime_fewer_than_35_years():
    # 10 years at $120k, 25 years at $0
    earnings = [120000.0] * 10
    total_earnings = 120000.0 * 10
    expected_aime = total_earnings / (35.0 * 12.0)
    assert pytest.approx(calculate_aime(earnings), 0.01) == expected_aime


def test_calculate_aime_wage_cap():
    # Earnings above OASDI cap of $181,800
    earnings = [300000.0] * 35
    expected_aime = (SOCIAL_SECURITY_WAGE_BASE * 35.0) / (35.0 * 12.0)
    assert pytest.approx(calculate_aime(earnings), 0.01) == expected_aime


def test_calculate_pia_from_aime():
    # Zero AIME
    assert calculate_pia_from_aime(0.0) == 0.0

    # Tier 1 only ($1,000 AIME <= $1,286)
    assert pytest.approx(calculate_pia_from_aime(1000.0), 0.01) == 900.0

    # Tier 2 ($5,000 AIME)
    # 0.90 * 1286 + 0.32 * (5000 - 1286) = 1157.40 + 1188.48 = 2345.88
    assert pytest.approx(calculate_pia_from_aime(5000.0), 0.01) == 2345.88

    # Tier 3 ($10,000 AIME > $7,749)
    # 0.90 * 1286 + 0.32 * (7749 - 1286) + 0.15 * (10000 - 7749)
    # = 1157.40 + 2068.16 + 337.65 = 3563.21
    assert pytest.approx(calculate_pia_from_aime(10000.0), 0.01) == 3563.21


def test_adjust_ss_benefit_for_claim_age():
    pia = 3000.0

    # Under age 62 -> 0.0
    assert adjust_ss_benefit_for_claim_age(pia, claim_age=60) == 0.0
    assert adjust_ss_benefit_for_claim_age(pia, claim_age=61) == 0.0

    # Age 62 (60 months early): 30% reduction -> 70% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=62), 0.01) == 2100.0

    # Age 63 (48 months early): 25% reduction -> 75% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=63), 0.01) == 2250.0

    # Age 64 (36 months early): 20% reduction -> 80% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=64), 0.01) == 2400.0

    # Age 65 (24 months early): 13.33% reduction -> 86.67% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=65), 0.01) == 2600.0

    # Age 66 (12 months early): 6.67% reduction -> 93.33% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=66), 0.01) == 2800.0

    # Age 67 (FRA): 100% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=67), 0.01) == 3000.0

    # Age 68 (1 year delayed): +8% -> 108% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=68), 0.01) == 3240.0

    # Age 70 (3 years delayed): +24% -> 124% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=70), 0.01) == 3720.0

    # Age 72 (Capped at age 70): 124% of PIA
    assert pytest.approx(adjust_ss_benefit_for_claim_age(pia, claim_age=72), 0.01) == 3720.0


def test_adjust_spousal_benefit_for_claim_age():
    worker_pia = 3000.0
    spousal_pia = 0.5 * worker_pia  # $1,500 monthly spousal PIA at FRA
    # Under age 62 -> 0.0
    assert adjust_spousal_benefit_for_claim_age(spousal_pia, claim_age=60) == 0.0
    assert adjust_spousal_benefit_for_claim_age(spousal_pia, claim_age=61) == 0.0

    # Age 62 (60 months early): 35% reduction -> 65% of max spousal (32.5% of worker PIA = $975)
    assert pytest.approx(adjust_spousal_benefit_for_claim_age(spousal_pia, claim_age=62), 0.01) == 975.0

    # Age 64 (36 months early): 25% reduction -> 75% of max spousal (37.5% of worker PIA = $1,125)
    assert pytest.approx(adjust_spousal_benefit_for_claim_age(spousal_pia, claim_age=64), 0.01) == 1125.0

    # Age 67 (FRA): 0% reduction -> 100% of max spousal (50.0% of worker PIA = $1,500)
    assert pytest.approx(adjust_spousal_benefit_for_claim_age(spousal_pia, claim_age=67), 0.01) == 1500.0

    # Age 70 (delayed): Under 20 CFR § 404.313, spousal benefits do NOT earn DRCs -> capped at 50% of worker PIA ($1,500)
    assert pytest.approx(adjust_spousal_benefit_for_claim_age(spousal_pia, claim_age=70), 0.01) == 1500.0

