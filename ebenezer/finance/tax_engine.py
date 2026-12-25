"""
Tax & ACA Subsidy Engine for Ebenezer Money.

This module is the SINGLE AUTHORITATIVE SOURCE OF TRUTH for all tax logic, statutory
thresholds, contribution limits, ACA health subsidies, and Medicare IRMAA costs across
Ebenezer Money calculators, optimizers, and analysis scripts.

Constants are based on 2026/2027 projections including TCJA sunset and OBBBA adjustments.

Author: Paul Dunn
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from typing import Any, Dict, List, Optional, Tuple
import logging
import numpy as np

from ebenezer.config import (
    BENEFICIARY_RULE_NONE, BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD, BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
    DEFAULT_ACA_BENCHMARK_PREMIUM, DEFAULT_ACA_BENCHMARK_SINGLE, DecumulationKeys,
    FILING_STATUS_HEAD_OF_HOUSEHOLD, FILING_STATUS_HOH, FILING_STATUS_MARRIED_FILING_JOINTLY,
    FILING_STATUS_MARRIED_FILING_SEPARATELY, FILING_STATUS_MARRIED_JOINT, FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE, LIMIT_QCD_PER_PERSON_2026, QCD_ELIGIBLE_AGE, VALID_BENEFICIARY_RULES, require_int,
)
from ebenezer.finance.state_tax_tables import (
    IA_RETIREMENT_EXEMPT_AGE, MA_MILLIONAIRE_SURTAX_THRESHOLD, NO_INCOME_TAX_STATES,
    STATES_TAXING_SOCIAL_SECURITY, STATE_TAX_RULES, StateTaxRule, VALID_STATE_AND_DC_CODES,
    WA_LTCG_STANDARD_DEDUCTION, WA_LTCG_SURTAX_THRESHOLD, compute_state_taxable_ordinary_income,
    compute_state_taxable_social_security, evaluate_progressive_state_tax_scalar,
    evaluate_progressive_state_tax_vectorized, get_state_top_marginal_rate,
    is_state_retirement_income_exempt, resolve_active_state_for_year,
)

logger = logging.getLogger(__name__)

VALID_FILING_STATUSES: Tuple[str, ...] = (
    FILING_STATUS_SINGLE,
    FILING_STATUS_MARRIED_FILING_JOINTLY,
    FILING_STATUS_MARRIED_FILING_SEPARATELY,
    FILING_STATUS_HEAD_OF_HOUSEHOLD,
)


def normalize_filing_status(filing_status: str) -> str:
    """Normalizes filing status strings to canonical constants."""
    if not filing_status:
        return FILING_STATUS_SINGLE
    fs = str(filing_status).strip().lower()
    if fs in VALID_FILING_STATUSES:
        return fs
    raise ValueError(
        f"Unrecognized filing status: '{filing_status}'. "
        f"Expected one of: {FILING_STATUS_SINGLE}, {FILING_STATUS_MARRIED_JOINT}, "
        f"{FILING_STATUS_MARRIED_SEP}, {FILING_STATUS_HOH}"
    )


def resolve_effective_has_partner(filing_status: Any, raw_has_partner: Any) -> bool:
    """
    Canonical single-vs-joint household partner resolver (`DRY-4`):
    Returns `True` strictly when `raw_has_partner` is truthy AND `filing_status` normalizes
    to `'married_filing_jointly'`. Single, Head of Household, and Married Filing Separately
    all model a 1-person tax return (`has_partner = False`).
    """
    if not bool(raw_has_partner):
        return False
    return normalize_filing_status(str(filing_status or FILING_STATUS_SINGLE)) == FILING_STATUS_MARRIED_JOINT


def resolve_effective_individual_owner(raw_owner: Any, has_partner: bool) -> str:
    """
    Folds residual `'person_2'` or `'joint'` account ownership onto `'person_1'` whenever
    `not has_partner` (`Single`, `Head of Household`, or `Married Filing Separately`).
    """
    owner_s = str(raw_owner or "person_1").strip().lower()
    if not has_partner:
        return "person_1"
    return "person_2" if owner_s == "person_2" else "person_1"


def fold_single_filer_owner_amounts(
    has_partner: bool,
    p1_amount: float,
    p2_amount: float,
    joint_amount: float = 0.0,
) -> Tuple[float, float]:
    """
    Returns `(eff_p1, eff_p2)` folding `100%` of residual `p2_amount` and
    `joint_amount` into `eff_p1` whenever `not has_partner`.
    """
    if not isinstance(has_partner, bool):
        raise TypeError("has_partner must be a bool")
    if not has_partner:
        return float(p1_amount) + float(p2_amount) + float(joint_amount), 0.0
    return float(p1_amount), float(p2_amount)

# Margin in $ to remove floating point uncertainty around exact statutory cliffs
MARGIN: float = 2.0


# ---------------------------------------------------------------------------
# Annual IRS Contribution Limits (2026 — IRS Notice 2025-67 & Rev. Proc. 2025-19)
# ---------------------------------------------------------------------------
LIMIT_401K_SINGLE: float = 24_500.0
LIMIT_401K_MARRIED_JOINT: float = 2.0 * LIMIT_401K_SINGLE  # Combined baseline for married couple
LIMIT_401K_CATCHUP_50_PLUS: float = 8_000.0
LIMIT_IRA_SINGLE: float = 7_500.0
LIMIT_IRA_MARRIED_JOINT: float = 2.0 * LIMIT_IRA_SINGLE
# 2026 IRS HSA contribution limits (Rev. Proc. 2025-19 §2.01)
LIMIT_HSA_SINGLE: float = 4_400.0
LIMIT_HSA_FAMILY: float = 8_750.0


# ---------------------------------------------------------------------------
# Federal Income Tax Brackets & Standard Deductions (2026+ TCJA Sunset)
# ---------------------------------------------------------------------------
FEDERAL_INCOME_BRACKETS: Dict[str, List[Tuple[float, float]]] = {
    FILING_STATUS_SINGLE: [
        (0.10, 12400.0), (0.12, 50400.0), (0.22, 105700.0),
        (0.24, 201775.0), (0.32, 256225.0), (0.35, 640600.0), (0.37, float('inf'))
    ],
    FILING_STATUS_MARRIED_JOINT: [
        (0.10, 24800.0), (0.12, 100800.0), (0.22, 211400.0),
        (0.24, 403550.0), (0.32, 512450.0), (0.35, 768700.0), (0.37, float('inf'))
    ],
    FILING_STATUS_MARRIED_SEP: [
        (0.10, 12400.0), (0.12, 50400.0), (0.22, 105700.0),
        (0.24, 201775.0), (0.32, 256225.0), (0.35, 384350.0), (0.37, float('inf'))
    ],
    FILING_STATUS_HOH: [
        (0.10, 17700.0), (0.12, 67450.0), (0.22, 105700.0),
        (0.24, 201750.0), (0.32, 256200.0), (0.35, 640600.0), (0.37, float('inf'))
    ]
}

STANDARD_DEDUCTION: Dict[str, float] = {
    FILING_STATUS_SINGLE: 16100.0,
    FILING_STATUS_MARRIED_JOINT: 32200.0,
    FILING_STATUS_HOH: 24150.0,
    FILING_STATUS_MARRIED_SEP: 16100.0
}

AGE_65_ADD_ON: Dict[str, float] = {
    FILING_STATUS_SINGLE: 2050.0,
    FILING_STATUS_MARRIED_JOINT: 1650.0,
    FILING_STATUS_MARRIED_SEP: 1650.0,
    FILING_STATUS_HOH: 2050.0
}

# 2026 long-term capital gains / qualified dividend breakpoints (Rev. Proc. 2025-32).
# MFS breakpoints are exactly half of the MFJ breakpoints.
CAPITAL_GAINS_TAX_BRACKETS: Dict[str, List[Tuple[float, float]]] = {
    FILING_STATUS_SINGLE: [(0.0, 49450.0), (0.15, 545500.0), (0.20, float('inf'))],
    FILING_STATUS_MARRIED_JOINT: [(0.0, 98900.0), (0.15, 613700.0), (0.20, float('inf'))],
    FILING_STATUS_MARRIED_SEP: [(0.0, 49450.0), (0.15, 306850.0), (0.20, float('inf'))],
    FILING_STATUS_HOH: [(0.0, 66200.0), (0.15, 579600.0), (0.20, float('inf'))]
}

# IRC §1211(b): net capital losses offset ordinary income up to $3,000 per year ($1,500 MFS).
CAPITAL_LOSS_DEDUCTION_LIMIT: Dict[str, float] = {
    FILING_STATUS_SINGLE: 3000.0,
    FILING_STATUS_MARRIED_JOINT: 3000.0,
    FILING_STATUS_MARRIED_SEP: 1500.0,
    FILING_STATUS_HOH: 3000.0
}


# ---------------------------------------------------------------------------
# Senior & Retirement Constants (OBBBA Projections)
# ---------------------------------------------------------------------------
DEFAULT_TAX_YEAR: int = 2026
SENIOR_AGE: int = 65
ROTH_PENALTY_FREE_AGE: int = 60
SENIOR_BONUS_AMOUNT: float = 6000.0
# P.L. 119-21 (OBBBA §70103): temporary $6,000 senior deduction applies strictly to tax years 2025-2028.
SENIOR_BONUS_START_YEAR: int = 2025
SENIOR_BONUS_END_YEAR: int = 2028
SENIOR_BONUS_LIMIT: Dict[str, float] = {
    FILING_STATUS_SINGLE: 75000.0,
    FILING_STATUS_MARRIED_JOINT: 150000.0,
    FILING_STATUS_MARRIED_SEP: 0.0,
    FILING_STATUS_HOH: 75000.0
}

SOCIAL_SECURITY_COMBINED_INCOME_LIMITS: Dict[str, Tuple[float, float]] = {
    FILING_STATUS_SINGLE: (25000.0, 34000.0),
    FILING_STATUS_MARRIED_JOINT: (32000.0, 44000.0),
    FILING_STATUS_MARRIED_SEP: (0.0, 0.0),
    FILING_STATUS_HOH: (25000.0, 34000.0)
}

# Social Security Retirement Benefit Constants (2026 OASDI Statutory Baseline: 40 credits, FRA=67, 62–70 claiming)
SOCIAL_SECURITY_WAGE_BASE: float = 184_500.0  # 2026 OASDI Max Taxable Earnings Cap
SOCIAL_SECURITY_CAREER_YEARS_AIME: int = 35
SOCIAL_SECURITY_BEND_POINTS: Tuple[float, float] = (1286.0, 7749.0)  # 2026 monthly PIA bend points
SOCIAL_SECURITY_FULL_RETIREMENT_AGE: int = 67
SOCIAL_SECURITY_EARLIEST_CLAIM_AGE: int = 62
SOCIAL_SECURITY_SURVIVOR_EARLIEST_AGE: int = 60
SOCIAL_SECURITY_MAX_DELAY_AGE: int = 70
# 2026 SSA Retirement Earnings Test annual exempt threshold under FRA (42 U.S.C. §403(f)): $1-for-$2 above $24,480.
SOCIAL_SECURITY_EARNINGS_TEST_EXEMPT_UNDER_FRA: float = 24_480.0

# Net Investment Income Tax (NIIT - 3.8% Section 1411 Surcharge)
NIIT_RATE: float = 0.038
NIIT_THRESHOLDS: Dict[str, float] = {
    FILING_STATUS_SINGLE: 200000.0,
    FILING_STATUS_MARRIED_JOINT: 250000.0,
    FILING_STATUS_MARRIED_SEP: 125000.0,
    FILING_STATUS_HOH: 200000.0
}


# ---------------------------------------------------------------------------
# Poverty Guidelines & ACA / Medicaid Constants (2026 Projections)
# ---------------------------------------------------------------------------
POVERTY_GUIDELINES_CONTIGUOUS_48 = "contiguous_48"
POVERTY_GUIDELINES_ALASKA = "alaska"
POVERTY_GUIDELINES_HAWAII = "hawaii"
POVERTY_GUIDELINES_ADDITIONAL_PERSON = "additional_person"

POVERTY_GUIDELINES = {
    POVERTY_GUIDELINES_CONTIGUOUS_48: {1: 15960.0, POVERTY_GUIDELINES_ADDITIONAL_PERSON: 5680.0},
    POVERTY_GUIDELINES_ALASKA: {1: 19950.0, POVERTY_GUIDELINES_ADDITIONAL_PERSON: 7100.0},
    POVERTY_GUIDELINES_HAWAII: {1: 18360.0, POVERTY_GUIDELINES_ADDITIONAL_PERSON: 6530.0}
}

MEDICAID_NON_EXPANSION_STATES: List[str] = ["AL", "FL", "GA", "KS", "MS", "SC", "TN", "TX", "WI", "WY"]
MEDICAID_FPL_EXPANSION: float = 1.38       # 138%
MEDICAID_FPL_NON_EXPANSION: float = 1.00   # 100%


# ---------------------------------------------------------------------------
# Medicare & IRMAA (2026 CMS Published Brackets & Premiums)
# ---------------------------------------------------------------------------
MEDICARE_BASE_PREMIUM: float = 2434.80  # 2026 CMS Standard Medicare Part B ($202.90/mo * 12) Per Person
IRMAA_TIERS: Dict[str, List[float]] = {
    FILING_STATUS_SINGLE: [109000.0, 137000.0, 171000.0, 205000.0, 500000.0],
    FILING_STATUS_HOH: [109000.0, 137000.0, 171000.0, 205000.0, 500000.0],
    FILING_STATUS_MARRIED_JOINT: [218000.0, 274000.0, 342000.0, 410000.0, 750000.0],
    FILING_STATUS_MARRIED_SEP: [109000.0, 391000.0]
}
# MFS (lived with spouse) maps its two thresholds onto the 4th and 5th surcharge tiers.
IRMAA_MFS_COST_TIER_INDICES: List[int] = [3, 4]
# Statutory Part B + Part D annual IRMAA surcharges per person by tier under 42 U.S.C. §1395r(i) & §1395w-113(a)(7):
# Tier 1: ($81.20/mo Part B + $14.50/mo Part D) * 12 = $1,148.40/yr
# Tier 2: ($202.90/mo Part B + $37.50/mo Part D) * 12 = $2,884.80/yr
# Tier 3: ($324.60/mo Part B + $60.40/mo Part D) * 12 = $4,620.00/yr
# Tier 4: ($446.30/mo Part B + $83.30/mo Part D) * 12 = $6,355.20/yr
# Tier 5: ($487.00/mo Part B + $91.00/mo Part D) * 12 = $6,936.00/yr
IRMAA_COST_PER_PERSON: List[float] = [1148.40, 2884.80, 4620.00, 6355.20, 6936.00]

# ---------------------------------------------------------------------------
# State Social Security Taxation & State Tax Rule Helper (2026 Statutory Rules)
# ---------------------------------------------------------------------------
def _resolve_state_tax_rule(norm_state: str, raw_state: str) -> StateTaxRule:
    """Resolves the statutory `StateTaxRule` for `norm_state`, failing fast on unknown codes."""
    rule = STATE_TAX_RULES.get(norm_state)
    if rule is not None:
        return rule
    if norm_state in NO_INCOME_TAX_STATES:
        return STATE_TAX_RULES["US"]
    raise ValueError(f"Unrecognized state code: '{raw_state}'.")


# ---------------------------------------------------------------------------
# Schedule A Itemization & OBBBA $40,000 SALT Cap Constants (P.L. 119-21 §70120)
# ---------------------------------------------------------------------------
OBBBA_SALT_CAP_BASE_2025: float = 40_000.0
OBBBA_SALT_PHASEOUT_THRESHOLD_2025: float = 500_000.0
OBBBA_SALT_PHASEOUT_RATE: float = 0.30
OBBBA_SALT_FLOOR: float = 10_000.0
OBBBA_SALT_ANNUAL_INDEX_RATE: float = 0.01
OBBBA_SALT_START_YEAR: int = 2025
OBBBA_SALT_END_YEAR: int = 2029
SCHEDULE_A_MEDICAL_AGI_FLOOR_RATE: float = 0.075
SCHEDULE_A_CHARITABLE_AGI_CAP_RATE: float = 0.60


@dataclass(frozen=True)
class ScheduleADeductionInputs:
    """Annual non-income-tax Schedule A itemized deduction inputs ($/yr in simulation dollars)."""

    property_tax: float = 0.0
    mortgage_interest: float = 0.0
    charitable: float = 0.0
    medical: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("property_tax", "mortgage_interest", "charitable", "medical"):
            raw = getattr(self, field_name)
            if raw is None or isinstance(raw, bool) or not isinstance(raw, numbers.Real):
                raise ValueError(
                    f"ScheduleADeductionInputs.{field_name} must be a finite real number >= 0.0; got {raw!r}."
                )
            fval = float(raw)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(
                    f"ScheduleADeductionInputs.{field_name} must be finite and >= 0.0; got {fval}."
                )
            object.__setattr__(self, field_name, fval)


# ---------------------------------------------------------------------------
# Calculation Functions
# ---------------------------------------------------------------------------

def calculate_fpl(household_size: int, state: str) -> float:
    """Returns the federal poverty guideline amount for the given state and household size."""
    if not state or not isinstance(state, str) or not state.strip():
        raise ValueError("state parameter is required and cannot be empty or None.")
    key = POVERTY_GUIDELINES_CONTIGUOUS_48
    norm_state = state.strip().upper()
    if norm_state == "AK":
        key = POVERTY_GUIDELINES_ALASKA
    elif norm_state == "HI":
        key = POVERTY_GUIDELINES_HAWAII

    guideline = POVERTY_GUIDELINES[key]
    return guideline[1] + (guideline[POVERTY_GUIDELINES_ADDITIONAL_PERSON] * max(0, household_size - 1))


def calculate_medicaid_magi_threshold(household_size: int, state: str) -> float:
    """Returns the statutory Medicaid MAGI ceiling (`138%` FPL in expansion states, `100%` FPL in non-expansion states)."""
    fpl_100 = calculate_fpl(household_size, state)
    norm_state = state.strip().upper()
    fpl_ratio = (
        MEDICAID_FPL_NON_EXPANSION
        if norm_state in MEDICAID_NON_EXPANSION_STATES
        else MEDICAID_FPL_EXPANSION
    )
    return fpl_100 * fpl_ratio


def get_statutory_deflator(
    tax_year: Optional[int] = None,
    inflation_rate: float = 0.0,
    base_year: int = DEFAULT_TAX_YEAR,
) -> float:
    """
    Computes statutory deflation factor (1 + inflation_rate)^t for unindexed nominal tax constants
    (IRC §86 SS thresholds, IRC §1411 NIIT thresholds, OBBBA senior-bonus phaseout, and IRC §1211(b)
    $3,000 capital loss cap).

    In a real-dollar simulation, amounts are expressed in base-year purchasing power. Because unindexed
    statutory constants remain nominally fixed by statute, their purchasing power in real dollars
    contracts by (1 + π)^t over elapsed horizon years t = max(0, tax_year - base_year).
    """
    if tax_year is None or inflation_rate <= 0.0:
        return 1.0
    t = max(0, int(tax_year) - int(base_year))
    if t <= 0:
        return 1.0
    return float((1.0 + float(inflation_rate)) ** t)


def cap_net_capital_loss(
    capital_gains: float,
    filing_status: str,
    tax_year: Optional[int] = None,
    inflation_rate: float = 0.0,
) -> float:
    """
    Applies the IRC §1211(b) net capital loss limitation to a net long-term capital result.
    Gains pass through unchanged; losses are floored at -$3,000 (-$1,500 MFS) deflated by (1 + π)^t
    since unindexed statutory constants contract in purchasing power in real-dollar simulations.
    """
    norm_fs = normalize_filing_status(filing_status)
    base_limit = CAPITAL_LOSS_DEDUCTION_LIMIT[norm_fs]
    deflator = get_statutory_deflator(tax_year=tax_year, inflation_rate=inflation_rate)
    eff_limit = base_limit / deflator
    return max(capital_gains, -eff_limit)


def get_marginal_tax_rate(gross_income: float, filing_status: str = FILING_STATUS_SINGLE) -> float:
    """
    Computes marginal federal tax rate on gross income factoring the standard deduction.
    Used during accumulation modeling and decumulation tax hurdle sweeps.
    """
    norm_fs = normalize_filing_status(filing_status)
    std_ded = STANDARD_DEDUCTION[norm_fs]
    taxable = max(0.0, gross_income - std_ded)
    brackets = FEDERAL_INCOME_BRACKETS[norm_fs]
    for rate, ceiling in brackets:
        if taxable <= ceiling:
            return rate
    return 0.37


def calculate_senior_bonus(
    magi: float,
    filing_status: str,
    num_seniors: int,
    tax_year: Optional[int] = None,
    extend_senior_bonus: bool = False,
    inflation_rate: float = 0.0,
) -> float:
    """
    OBBBA §70103 $6,000 Senior Bonus. Phases out above $75k (Single) / $150k (MFJ) at 6% per qualifying senior.
    Applies strictly to tax years 2025 through 2028 unless `extend_senior_bonus=True`.
    Married Filing Separately taxpayers are statutorily ineligible (a joint return is required).
    Unindexed statutory constants are deflated by (1 + π)^t in real-dollar simulations.
    """
    if num_seniors <= 0:
        return 0.0
    eff_year = DEFAULT_TAX_YEAR if tax_year is None else int(tax_year)
    if eff_year < SENIOR_BONUS_START_YEAR:
        return 0.0
    if eff_year > SENIOR_BONUS_END_YEAR and not extend_senior_bonus:
        return 0.0
    norm_fs = normalize_filing_status(filing_status)
    if norm_fs == FILING_STATUS_MARRIED_SEP:
        return 0.0
    eff_seniors = min(int(num_seniors), 2 if norm_fs == FILING_STATUS_MARRIED_JOINT else 1)
    deflator = get_statutory_deflator(tax_year=eff_year, inflation_rate=inflation_rate)
    bonus = (SENIOR_BONUS_AMOUNT * eff_seniors) / deflator
    limit = SENIOR_BONUS_LIMIT[norm_fs] / deflator

    if magi <= limit:
        return bonus
    return max(0.0, bonus - ((magi - limit) * 0.06 * eff_seniors))


def calculate_ss_taxable_amount(
    ss_benefit: float,
    combined_income: float,
    filing_status: str,
    tax_year: Optional[int] = None,
    inflation_rate: float = 0.0,
) -> float:
    """Portion of Social Security benefit subject to income tax with (1 + π)^t threshold deflation."""
    if ss_benefit <= 0.0:
        return 0.0
    norm_fs = normalize_filing_status(filing_status)
    t1_base, t2_base = SOCIAL_SECURITY_COMBINED_INCOME_LIMITS[norm_fs]
    deflator = get_statutory_deflator(tax_year=tax_year, inflation_rate=inflation_rate)
    t1 = t1_base / deflator
    t2 = t2_base / deflator
    if combined_income <= t1:
        return 0.0
    if combined_income <= t2:
        return min(0.5 * ss_benefit, 0.5 * (combined_income - t1))
    return min(0.85 * ss_benefit, (0.5 * min(ss_benefit, t2 - t1)) + (0.85 * (combined_income - t2)))

def calculate_taxable_ss(
    other_income: float,
    ss_benefit: float,
    filing_status: str,
    tax_year: Optional[int] = None,
    inflation_rate: float = 0.0,
) -> float:
    """Taxable Social Security from income excluding SS (provisional income = other + 50% of benefit)."""
    return calculate_ss_taxable_amount(
        ss_benefit,
        other_income + 0.5 * ss_benefit,
        filing_status,
        tax_year=tax_year,
        inflation_rate=inflation_rate,
    )


def build_post65_ss_inversion_knots(
    ss_income: float,
    norm_fs: str,
    tax_year: Optional[int] = None,
    inflation_rate: float = 0.0,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Precomputes exact 5-knot IRC §86 piecewise-linear `(Y_pts, MAGI_pts)` breakpoints."""
    if ss_income <= 0.0:
        return (), ()
    t1_b, t2_b = SOCIAL_SECURITY_COMBINED_INCOME_LIMITS[norm_fs]
    defl = get_statutory_deflator(tax_year=tax_year, inflation_rate=inflation_rate)
    t1, t2, half_ss = t1_b / defl, t2_b / defl, 0.5 * ss_income
    b50 = 0.5 * min(ss_income, max(0.0, t2 - t1))
    rem_85 = max(0.0, 0.85 * ss_income - b50)
    pts = tuple(
        sorted(
            set(
                (
                    0.0,
                    max(0.0, t1 - half_ss),
                    max(0.0, min(t2 - half_ss, t1 + half_ss)),
                    max(0.0, t2 - half_ss),
                    max(0.0, (t2 - half_ss) + rem_85 / 0.85),
                )
            )
        )
    )
    ms = tuple(
        p
        + calculate_ss_taxable_amount(
            ss_income, p + half_ss, norm_fs, tax_year=tax_year, inflation_rate=inflation_rate
        )
        for p in pts
    )
    return pts, ms


def invert_post65_magi_to_non_ss_income(
    target_magi: float,
    ss_income: float,
    filing_status: str,
    tax_year: Optional[int] = None,
    inflation_rate: float = 0.0,
) -> float:
    """Analytical O(1) IRC §86 piecewise-linear inversion finding non-SS income `Y >= 0`."""
    if target_magi <= 0.0:
        return 0.0
    if ss_income <= 0.0:
        return target_magi
    norm_fs = normalize_filing_status(filing_status)
    pts, ms = build_post65_ss_inversion_knots(ss_income, norm_fs, tax_year, inflation_rate)
    if target_magi <= ms[0]:
        return 0.0
    for i in range(len(pts) - 1):
        if target_magi <= ms[i + 1]:
            dm = ms[i + 1] - ms[i]
            return (
                pts[i]
                if dm <= 1e-12
                else (pts[i] + (target_magi - ms[i]) * (pts[i + 1] - pts[i]) / dm)
            )
    return target_magi - 0.85 * ss_income


# 2026 ACA applicable percentage table (Rev. Proc. 2025-25), post-ARPA enhanced credit expiration.
# Each row: (upper FPL ratio bound, applicable % at the band's lower bound, applicable % at the upper bound).
# Lower bound of each band is the previous row's upper bound (0.0 for the first). Linear within a band.
ACA_APPLICABLE_PERCENTAGE_TABLE_2026: List[Tuple[float, float, float]] = [
    (1.33, 0.0210, 0.0210),
    (1.50, 0.0314, 0.0419),
    (2.00, 0.0419, 0.0660),
    (2.50, 0.0660, 0.0844),
    (3.00, 0.0844, 0.0996),
    (4.00, 0.0996, 0.0996),
]


def calculate_aca_expected_contribution_rate(fpl_ratio: float) -> float:
    """
    Calculates the ACA expected household contribution percentage of income per the
    IRC §36B(b)(3)(A) applicable percentage table indexed for 2026 (Rev. Proc. 2025-25):
      - FPL < 133%: 2.10%
      - 133%-150%: 3.14% to 4.19%
      - 150%-200%: 4.19% to 6.60%
      - 200%-250%: 6.60% to 8.44%
      - 250%-300%: 8.44% to 9.96%
      - 300%-400%: 9.96%
    Above 400% FPL the credit is $0 (handled by the caller); the 9.96% cap is returned here.
    """
    lower = 0.0
    for upper, pct_at_lower, pct_at_upper in ACA_APPLICABLE_PERCENTAGE_TABLE_2026:
        if fpl_ratio <= upper:
            if pct_at_upper == pct_at_lower:
                return pct_at_lower
            fraction = (fpl_ratio - lower) / (upper - lower)
            return pct_at_lower + fraction * (pct_at_upper - pct_at_lower)
        lower = upper
    return ACA_APPLICABLE_PERCENTAGE_TABLE_2026[-1][2]


def resolve_default_aca_benchmark(household_size: int) -> float:
    """
    Returns the unedited default ACA §36B Silver benchmark premium:
    `$8,400/yr` (`DEFAULT_ACA_BENCHMARK_SINGLE`) for 1-person households vs.
    `$16,800/yr` (`DEFAULT_ACA_BENCHMARK_PREMIUM`) for `2+`-person households.
    """
    hh = require_int(household_size, "household_size", min_value=1, max_value=20)
    return DEFAULT_ACA_BENCHMARK_SINGLE if hh <= 1 else DEFAULT_ACA_BENCHMARK_PREMIUM


def calculate_aca_subsidy(magi: float, household_size: int, state: str, market_premium: float) -> Tuple[float, float]:
    """Calculates ACA subsidy with State-Specific Medicaid floors. Returns (subsidy, out_of_pocket_premium)."""
    if not state or not isinstance(state, str) or not state.strip():
        raise ValueError("state parameter is required and cannot be empty or None.")
    norm_state = state.strip().upper()
    fpl_100 = calculate_fpl(household_size, norm_state)
    fpl_ratio = magi / fpl_100

    # Medicaid Floor Logic
    if magi < calculate_medicaid_magi_threshold(household_size, norm_state):
        return 0.0, market_premium  # Medicaid eligible = No PTC

    # Cliff (Statutory 400% FPL Subsidy Cliff)
    if fpl_ratio > 4.0:
        return 0.0, market_premium

    expected_rate = calculate_aca_expected_contribution_rate(fpl_ratio)
    contribution = magi * expected_rate
    subsidy = max(0.0, market_premium - contribution)
    return subsidy, market_premium - subsidy


def get_irmaa_tier_cost(magi: Optional[float], filing_status: str, num_seniors: int) -> Tuple[float, int]:
    """Returns (annual_irmaa_surcharge, tier_index_1_based).

    Married Filing Separately taxpayers who lived with their spouse face a compressed schedule:
    MAGI > $109,000 pays the 4th surcharge tier, MAGI >= $391,000 pays the 5th (top) tier.
    """
    if num_seniors <= 0 or magi is None:
        return 0.0, 0
    norm_fs = normalize_filing_status(filing_status)
    eff_seniors = min(num_seniors, 2 if norm_fs == FILING_STATUS_MARRIED_JOINT else 1)
    tiers = IRMAA_TIERS[norm_fs]
    cost_indices = IRMAA_MFS_COST_TIER_INDICES if norm_fs == FILING_STATUS_MARRIED_SEP else range(len(tiers))
    cost = 0.0
    tier_idx = 0
    last = len(tiers) - 1
    for i, (limit, cost_idx) in enumerate(zip(tiers, cost_indices)):
        # CMS: tiers 1-4 start strictly above their threshold; the top tier is "threshold and above".
        in_tier = magi >= limit if i == last else magi > limit
        if in_tier:
            cost = IRMAA_COST_PER_PERSON[cost_idx] * eff_seniors
            tier_idx = cost_idx + 1
        else:
            break
    return cost, tier_idx


def get_irmaa_tier_cost_vectorized(
    magi_arr: np.ndarray,
    filing_status: str,
    num_seniors: int,
) -> np.ndarray:
    """Vectorized NumPy counterpart to `get_irmaa_tier_cost`, returning annual IRMAA surcharges."""
    arr = np.asarray(magi_arr, dtype=np.float64)
    if num_seniors <= 0:
        return np.zeros_like(arr, dtype=np.float64)
    norm_fs = normalize_filing_status(filing_status)
    eff_seniors = min(num_seniors, 2 if norm_fs == FILING_STATUS_MARRIED_JOINT else 1)
    tiers = IRMAA_TIERS[norm_fs]
    cost_indices = (
        IRMAA_MFS_COST_TIER_INDICES if norm_fs == FILING_STATUS_MARRIED_SEP else range(len(tiers))
    )
    cost = np.zeros_like(arr, dtype=np.float64)
    last = len(tiers) - 1
    for i, (limit, cost_idx) in enumerate(zip(tiers, cost_indices)):
        in_tier = (arr >= limit) if i == last else (arr > limit)
        cost = np.where(in_tier, IRMAA_COST_PER_PERSON[cost_idx] * eff_seniors, cost)
    return cost


def get_next_irmaa_cliff_distance(magi: float, filing_status: str) -> Dict[str, Any]:
    """Returns the next IRMAA bracket threshold and dollar headroom before triggering the next surcharge tier."""
    norm_fs = normalize_filing_status(filing_status)
    tiers = IRMAA_TIERS[norm_fs]
    cost_indices = (
        IRMAA_MFS_COST_TIER_INDICES if norm_fs == FILING_STATUS_MARRIED_SEP else list(range(len(tiers)))
    )
    for i, (threshold, cost_idx) in enumerate(zip(tiers, cost_indices)):
        # CMS: tiers 1-4 start strictly above their threshold; the top tier is "threshold and above".
        is_below = magi < threshold if i == len(tiers) - 1 else magi <= threshold
        if is_below:
            headroom = max(0.0, threshold - magi)
            return {
                "next_tier": cost_idx + 1,
                "next_cliff_magi": threshold,
                "headroom_dollars": headroom,
                "next_tier_surcharge_per_person": IRMAA_COST_PER_PERSON[cost_idx],
            }
    return {
        "next_tier": None,
        "next_cliff_magi": None,
        "headroom_dollars": 0.0,
        "next_tier_surcharge_per_person": IRMAA_COST_PER_PERSON[-1],
    }


def calculate_rule72t_penalty(
    trad_withdrawal: float,
    age: Optional[int],
    filing_status: str,
    spouse_age_diff: int = 0,
    primary_trad_available: Optional[float] = None,
    younger_spouse_trad_share: float = 0.0,
    sepp_limit: float = 0.0,
    spouse_trad_available: Optional[float] = None,
) -> float:
    """Calculates IRS Rule 72(t) early withdrawal penalty (10%) considering individual account owner age."""
    if age is None or trad_withdrawal <= 0.0:
        return 0.0

    norm_fs = normalize_filing_status(filing_status)
    is_mfj = (norm_fs == FILING_STATUS_MARRIED_JOINT)

    penalized_amount = 0.0
    if is_mfj:
        spouse_age = age + spouse_age_diff
        if age >= 60 and spouse_age >= 60:
            penalized_amount = 0.0
        elif age < 60 and spouse_age < 60:
            penalized_amount = trad_withdrawal
        elif age >= 60 and spouse_age < 60:
            # Primary is 60+ (penalty-free), Spouse is under 60 (penalized)
            younger_sp_share = max(0.0, min(1.0, younger_spouse_trad_share))
            if primary_trad_available is not None:
                spillover = max(0.0, trad_withdrawal - max(0.0, float(primary_trad_available)))
                penalized_amount = spillover
            elif spouse_trad_available is not None:
                if younger_sp_share <= 0.0:
                    penalized_amount = 0.0
                elif younger_sp_share >= 1.0 - 1e-12:
                    penalized_amount = trad_withdrawal
                else:
                    older_primary_avail = (
                        max(0.0, float(spouse_trad_available))
                        * (1.0 - younger_sp_share)
                        / younger_sp_share
                    )
                    penalized_amount = max(0.0, trad_withdrawal - older_primary_avail)
            elif younger_sp_share > 0.0:
                penalized_amount = trad_withdrawal * younger_sp_share
            else:
                penalized_amount = 0.0
        else:
            # age < 60 and spouse_age >= 60:
            # Primary is under 60 (penalized), Spouse is 60+ (penalty-free).
            # `younger_spouse_trad_share` stores the spouse's share of Traditional balance
            # while the under-60 primary owns `(1.0 - younger_spouse_trad_share)`.
            older_spouse_share = max(0.0, min(1.0, younger_spouse_trad_share))
            younger_primary_share = max(0.0, 1.0 - older_spouse_share)
            if spouse_trad_available is not None:
                penalized_amount = max(0.0, trad_withdrawal - max(0.0, float(spouse_trad_available)))
            elif primary_trad_available is not None:
                if older_spouse_share >= 1.0 - 1e-12:
                    penalized_amount = 0.0
                elif older_spouse_share <= 0.0:
                    penalized_amount = trad_withdrawal
                else:
                    older_spouse_avail = (
                        max(0.0, float(primary_trad_available))
                        * older_spouse_share
                        / (1.0 - older_spouse_share)
                    )
                    penalized_amount = max(0.0, trad_withdrawal - older_spouse_avail)
            elif younger_primary_share > 0.0:
                penalized_amount = trad_withdrawal * younger_primary_share
            else:
                penalized_amount = 0.0
    else:
        if age < 60:
            penalized_amount = trad_withdrawal

    if sepp_limit > 0.0:
        penalized_amount = max(0.0, penalized_amount - sepp_limit)

    return penalized_amount * 0.10


def compute_statutory_salt_cap(
    magi: Any,
    filing_status: str = FILING_STATUS_SINGLE,
    tax_year: Optional[int] = None,
    extend_salt_cap: bool = False,
    inflation_rate: float = 0.0,
) -> Any:
    """
    Computes the statutory federal Schedule A State and Local Tax (SALT) deduction cap under
    P.L. 119-21 §70120 (OBBBA):
      - Tax years 2025-2029 (or `> 2029` when `extend_salt_cap=True`): $40,000 base ($20,000 MFS)
        and $500,000 MAGI phaseout threshold ($250,000 MFS) in 2025, indexed 1%/yr nominally,
        phasing down by 30% of excess MAGI to a $10,000 ($5,000 MFS) floor, deflated by
        `get_statutory_deflator` in real-dollar simulations.
      - Tax years < 2025 or >= 2030 (when `not extend_salt_cap`): $10,000 ($5,000 MFS) deflated
        by `get_statutory_deflator`.
    Polymorphic over Python scalars and NumPy arrays.
    """
    if tax_year is not None and (isinstance(tax_year, bool) or not isinstance(tax_year, numbers.Integral)):
        raise ValueError(f"tax_year must be an integer or None; got {tax_year!r}.")
    if not isinstance(extend_salt_cap, bool):
        raise ValueError(f"extend_salt_cap must be a bool; got {extend_salt_cap!r}.")
    if inflation_rate is None or isinstance(inflation_rate, bool) or not isinstance(inflation_rate, numbers.Real):
        raise ValueError(f"inflation_rate must be a finite real number; got {inflation_rate!r}.")
    inf_f = float(inflation_rate)
    if not math.isfinite(inf_f):
        raise ValueError(f"inflation_rate must be finite; got {inf_f}.")

    norm_fs = normalize_filing_status(filing_status)
    eff_year = DEFAULT_TAX_YEAR if tax_year is None else int(tax_year)
    mfs_scale = 0.5 if norm_fs == FILING_STATUS_MARRIED_SEP else 1.0
    deflator = get_statutory_deflator(tax_year=eff_year, inflation_rate=inf_f)
    floor_real = (OBBBA_SALT_FLOOR * mfs_scale) / deflator

    obbba_active = (OBBBA_SALT_START_YEAR <= eff_year <= OBBBA_SALT_END_YEAR) or (
        eff_year > OBBBA_SALT_END_YEAR and extend_salt_cap
    )

    if isinstance(magi, np.ndarray):
        arr = np.asarray(magi, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("magi contains non-finite values.")
        if not obbba_active:
            return np.full_like(arr, floor_real, dtype=np.float64)
        idx = (1.0 + OBBBA_SALT_ANNUAL_INDEX_RATE) ** max(0, eff_year - OBBBA_SALT_START_YEAR)
        cap_real = (OBBBA_SALT_CAP_BASE_2025 * mfs_scale * idx) / deflator
        thresh_real = (OBBBA_SALT_PHASEOUT_THRESHOLD_2025 * mfs_scale * idx) / deflator
        return np.maximum(
            floor_real,
            cap_real - OBBBA_SALT_PHASEOUT_RATE * np.maximum(0.0, arr - thresh_real),
        )

    if magi is None or isinstance(magi, bool) or not isinstance(magi, numbers.Real):
        raise ValueError(f"magi must be a finite real number or ndarray; got {magi!r}.")
    magi_f = float(magi)
    if not math.isfinite(magi_f):
        raise ValueError(f"magi must be finite; got {magi_f}.")
    if not obbba_active:
        return float(floor_real)
    idx = (1.0 + OBBBA_SALT_ANNUAL_INDEX_RATE) ** max(0, eff_year - OBBBA_SALT_START_YEAR)
    cap_real = (OBBBA_SALT_CAP_BASE_2025 * mfs_scale * idx) / deflator
    thresh_real = (OBBBA_SALT_PHASEOUT_THRESHOLD_2025 * mfs_scale * idx) / deflator
    return float(
        max(floor_real, cap_real - OBBBA_SALT_PHASEOUT_RATE * max(0.0, magi_f - thresh_real))
    )


def compute_schedule_a_itemized_deduction(
    agi: Any,
    state_tax_paid: Any,
    filing_status: str = FILING_STATUS_SINGLE,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    tax_year: Optional[int] = None,
    extend_salt_cap: bool = False,
    inflation_rate: float = 0.0,
) -> Any:
    """
    Evaluates total federal Form 1040 Schedule A itemized deductions from feed-forward
    `state_tax_paid` plus `ScheduleADeductionInputs` (`property_tax`, `mortgage_interest`,
    `charitable` capped at 60% of AGI, and `medical` exceeding 7.5% of AGI).
    """
    if schedule_a is not None and not isinstance(schedule_a, ScheduleADeductionInputs):
        raise ValueError(
            f"schedule_a must be a ScheduleADeductionInputs instance or None; got {schedule_a!r}."
        )
    prop_tax = schedule_a.property_tax if schedule_a is not None else 0.0
    mort_int = schedule_a.mortgage_interest if schedule_a is not None else 0.0
    char_amt = schedule_a.charitable if schedule_a is not None else 0.0
    med_amt = schedule_a.medical if schedule_a is not None else 0.0

    is_arr = isinstance(agi, np.ndarray) or isinstance(state_tax_paid, np.ndarray)
    if is_arr:
        if isinstance(agi, bool) or isinstance(state_tax_paid, bool):
            raise ValueError("agi and state_tax_paid must be numeric.")
        agi_arr, st_arr = np.broadcast_arrays(
            np.asarray(agi, dtype=np.float64),
            np.asarray(state_tax_paid, dtype=np.float64),
        )
        if not np.all(np.isfinite(agi_arr)) or not np.all(np.isfinite(st_arr)):
            raise ValueError("agi and state_tax_paid must be finite.")
        eff_salt_cap = compute_statutory_salt_cap(
            agi_arr,
            filing_status=filing_status,
            tax_year=tax_year,
            extend_salt_cap=extend_salt_cap,
            inflation_rate=inflation_rate,
        )
        pos_agi = np.maximum(0.0, agi_arr)
        deductible_salt = np.minimum(eff_salt_cap, np.maximum(0.0, st_arr) + prop_tax)
        deductible_med = np.maximum(0.0, med_amt - SCHEDULE_A_MEDICAL_AGI_FLOOR_RATE * pos_agi)
        deductible_char = np.minimum(char_amt, SCHEDULE_A_CHARITABLE_AGI_CAP_RATE * pos_agi)
        return np.asarray(
            deductible_salt + mort_int + deductible_char + deductible_med,
            dtype=np.float64,
        )

    if agi is None or isinstance(agi, bool) or not isinstance(agi, numbers.Real):
        raise ValueError(f"agi must be a finite real number; got {agi!r}.")
    if (
        state_tax_paid is None
        or isinstance(state_tax_paid, bool)
        or not isinstance(state_tax_paid, numbers.Real)
    ):
        raise ValueError(f"state_tax_paid must be a finite real number; got {state_tax_paid!r}.")
    agi_f = float(agi)
    st_f = float(state_tax_paid)
    if not math.isfinite(agi_f) or not math.isfinite(st_f):
        raise ValueError("agi and state_tax_paid must be finite.")

    eff_salt_cap_f = float(
        compute_statutory_salt_cap(
            agi_f,
            filing_status=filing_status,
            tax_year=tax_year,
            extend_salt_cap=extend_salt_cap,
            inflation_rate=inflation_rate,
        )
    )
    pos_agi_f = max(0.0, agi_f)
    deductible_salt_f = min(eff_salt_cap_f, max(0.0, st_f) + prop_tax)
    deductible_med_f = max(0.0, med_amt - SCHEDULE_A_MEDICAL_AGI_FLOOR_RATE * pos_agi_f)
    deductible_char_f = min(char_amt, SCHEDULE_A_CHARITABLE_AGI_CAP_RATE * pos_agi_f)
    return float(deductible_salt_f + mort_int + deductible_char_f + deductible_med_f)


def calculate_federal_tax(
    ordinary_income: float = 0.0,
    ss_benefit: float = 0.0,
    capital_gains: float = 0.0,
    taxable_interest: float = 0.0,
    filing_status: str = FILING_STATUS_SINGLE,
    num_seniors: int = 0,
    additional_deductions: float = 0.0,
    tax_year: Optional[int] = None,
    extend_senior_bonus: bool = False,
    inflation_rate: float = 0.0,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    state_tax_paid: float = 0.0,
    extend_salt_cap: bool = False,
) -> Tuple[float, float]:
    """Calculates comprehensive federal tax (Ordinary + Capital Gains + NIIT). Returns (total_tax, marginal_rate).

    Evaluates canonical statutory Form 1040 income categories strictly from first principles:
      - ordinary_income: Distributions from Traditional tax-deferred accounts (IRA/401k), pensions, annuities, wages (exempt from NIIT).
      - ss_benefit: Gross Social Security benefit (evaluated via IRC §86 combined income formula).
      - capital_gains: Realized long-term capital gains and qualified dividends (preferential rates + NIIT).
      - taxable_interest: Taxable bond and cash yield (ordinary rates + NIIT).
    Deflates unindexed statutory constants (IRC §86, NIIT, Senior Bonus, §1211(b) capital loss cap) by (1 + π)^t,
    and evaluates `max(standard_deduction + age_65_add_on, schedule_a_itemized) + senior_bonus`.
    """
    norm_fs = normalize_filing_status(filing_status)
    eff_ordinary = max(0.0, ordinary_income)
    eff_interest = max(0.0, taxable_interest)
    eff_ss = max(0.0, ss_benefit)
    eff_cg = capital_gains
    # IRC §1211(b): a net capital loss offsets other income only up to $3,000 ($1,500 MFS) per year, deflated by (1 + π)^t.
    agi_cg = cap_net_capital_loss(eff_cg, norm_fs, tax_year=tax_year, inflation_rate=inflation_rate)

    # 1. Net Investment Income (IRC §1411: taxable interest + capital gains, losses limited per §1211(b))
    net_investment_income = max(0.0, eff_interest + agi_cg)

    # 2. Determine Taxable Social Security (IRC §86)
    # Combined provisional income = AGI before SS + 50% SS
    provisional_income = eff_ordinary + eff_interest + agi_cg
    taxable_ss = calculate_taxable_ss(
        provisional_income, eff_ss, norm_fs, tax_year=tax_year, inflation_rate=inflation_rate
    )

    # 3. Net Investment Income Tax (NIIT - 3.8%)
    agi_val = eff_ordinary + eff_interest + taxable_ss + agi_cg
    deflator = get_statutory_deflator(tax_year=tax_year, inflation_rate=inflation_rate)
    niit_threshold = NIIT_THRESHOLDS[norm_fs] / deflator
    niit_excess = max(0.0, agi_val - niit_threshold)
    niit_tax = NIIT_RATE * min(net_investment_income, niit_excess)

    # 4. Standard vs. Schedule A Itemized Deductions & Additive OBBBA Senior Bonus
    eff_seniors = min(num_seniors, 2 if norm_fs == FILING_STATUS_MARRIED_JOINT else 1) if num_seniors > 0 else 0
    std_plus_65 = STANDARD_DEDUCTION[norm_fs] + (
        AGE_65_ADD_ON[norm_fs] * eff_seniors if eff_seniors > 0 else 0.0
    )
    if schedule_a is not None or state_tax_paid != 0.0 or not isinstance(extend_salt_cap, bool):
        itemized_ded = float(
            compute_schedule_a_itemized_deduction(
                agi_val,
                state_tax_paid,
                filing_status=norm_fs,
                schedule_a=schedule_a,
                tax_year=tax_year,
                extend_salt_cap=extend_salt_cap,
                inflation_rate=inflation_rate,
            )
        )
    else:
        itemized_ded = 0.0
    senior_bonus = (
        calculate_senior_bonus(
            agi_val,
            norm_fs,
            eff_seniors,
            tax_year=tax_year,
            extend_senior_bonus=extend_senior_bonus,
            inflation_rate=inflation_rate,
        )
        if eff_seniors > 0
        else 0.0
    )
    deduction = max(std_plus_65, itemized_ded) + additional_deductions + senior_bonus

    # 5. Ordinary Taxable Income & Progressive Tax (a limited net capital loss reduces ordinary income)
    total_ordinary = eff_ordinary + eff_interest + taxable_ss + min(agi_cg, 0.0)
    taxable_income = max(0.0, total_ordinary - deduction)

    brackets = FEDERAL_INCOME_BRACKETS[norm_fs]
    tax, prev = 0.0, 0.0
    marginal_rate = 0.0
    for rate, limit in brackets:
        marginal_rate = rate
        if taxable_income > limit:
            tax += (limit - prev) * rate
            prev = limit
        else:
            tax += (taxable_income - prev) * rate
            break

    # 6. Capital Gains Tax Application (IRC §1(h) unused deduction offset)
    unused_deduction = max(0.0, deduction - total_ordinary)
    taxable_cg = max(0.0, agi_cg - unused_deduction)

    tax_cg = 0.0
    if taxable_cg > 0:
        prev_limit = 0.0
        for rate, limit in CAPITAL_GAINS_TAX_BRACKETS[norm_fs]:
            lower = max(taxable_income, prev_limit)
            upper = min(taxable_income + taxable_cg, limit)
            if upper > lower:
                tax_cg += (upper - lower) * rate
            prev_limit = limit

    return tax + tax_cg + niit_tax, marginal_rate


def calculate_state_tax(
    ordinary_income: float,
    state_tax_rate: float = 0.0,
    state: str = "",
    ss_benefit: float = 0.0,
    capital_gains: float = 0.0,
    taxable_interest: float = 0.0,
    filing_status: str = FILING_STATUS_SINGLE,
    num_seniors: int = 0,
    age: Optional[int] = None,
    tax_year: Optional[int] = None,
    inflation_rate: float = 0.0,
    exempt_retirement_ordinary_income: Optional[float] = None,
    max_owner_age: Optional[int] = None,
    non_retirement_ordinary_income: float = 0.0,
    penalized_early_draw: float = 0.0,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
) -> float:
    """Calculates state and local income tax using 2026 statutory progressive marginal brackets
    (plus additive `local_tax_rate`), statutory state standard deductions / personal exemptions,
    state retirement-income exemptions (`IA` age >= 55, `IL`, `MS`, `PA`), state Social Security
    exemptions, state long-term capital gains exclusions, and planned state relocation.

    `state_tax_rate` is retained in the signature for legacy callers; production evaluation
    (`flat_state_tax_rate_override is None`) always executes statutory progressive state brackets
    plus `eff_local_tax_rate` (reset to `0.0` upon moving to a different state).
    """
    _ = state_tax_rate
    active_state, relocated = resolve_active_state_for_year(
        base_state=state,
        future_state=future_state,
        future_state_year=future_state_year,
        tax_year=tax_year,
    )
    norm_fs = normalize_filing_status(filing_status)
    # Validate local_tax_rate and flat_state_tax_rate_override upfront even on zero-tax states / post-move.
    evaluate_progressive_state_tax_scalar(
        0.0,
        active_state,
        norm_fs,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
    )
    norm_base_state = state.strip().upper()
    eff_local_rate = 0.0 if (relocated and active_state != norm_base_state) else float(local_tax_rate)

    if active_state in NO_INCOME_TAX_STATES:
        if flat_state_tax_rate_override is not None or eff_local_rate <= 0.0:
            return 0.0
    if flat_state_tax_rate_override is not None and float(flat_state_tax_rate_override) <= 0.0:
        return 0.0

    agi_cg = cap_net_capital_loss(
        capital_gains, norm_fs, tax_year=tax_year, inflation_rate=inflation_rate
    )

    if active_state == "WA":
        wa_ded = WA_LTCG_STANDARD_DEDUCTION * (0.5 if norm_fs == FILING_STATUS_MARRIED_SEP else 1.0)
        wa_taxable_cg = max(0.0, max(0.0, agi_cg) - wa_ded)
        return evaluate_progressive_state_tax_scalar(
            wa_taxable_cg,
            "WA",
            norm_fs,
            local_tax_rate=eff_local_rate,
            flat_state_tax_rate_override=flat_state_tax_rate_override,
        )

    rule = _resolve_state_tax_rule(active_state, active_state)

    eff_ord = max(0.0, ordinary_income)
    eff_int = max(0.0, taxable_interest)
    eff_ss = max(0.0, ss_benefit)

    max_seniors = 2 if norm_fs == FILING_STATUS_MARRIED_JOINT else 1
    inferred_seniors = num_seniors if num_seniors > 0 else (1 if (age is not None and age >= 65) else 0)
    eff_seniors = min(max(0, inferred_seniors), max_seniors)
    eff_max_age = (
        int(max_owner_age)
        if max_owner_age is not None
        else (
            max(int(age), SENIOR_AGE if eff_seniors > 0 else int(age))
            if age is not None
            else (SENIOR_AGE if eff_seniors > 0 else None)
        )
    )

    fed_taxable_ss = (
        calculate_taxable_ss(
            eff_ord + eff_int + agi_cg,
            eff_ss,
            norm_fs,
            tax_year=tax_year,
            inflation_rate=inflation_rate,
        )
        if eff_ss > 0.0
        else 0.0
    )
    fed_agi = eff_ord + eff_int + fed_taxable_ss + agi_cg

    eff_ut_rate = (
        min(1.0, max(0.0, float(flat_state_tax_rate_override) / 100.0))
        if flat_state_tax_rate_override is not None
        else get_state_top_marginal_rate("UT", norm_fs)
    )
    state_ss = float(
        compute_state_taxable_social_security(
            norm_state=active_state,
            eff_ss=eff_ss,
            fed_taxable_ss=fed_taxable_ss,
            fed_agi=fed_agi,
            norm_fs=norm_fs,
            eff_seniors=eff_seniors,
            age=age,
            eff_ut_rate=eff_ut_rate,
            social_security_fra=SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
        )
    )
    state_ord = float(
        compute_state_taxable_ordinary_income(
            eff_ord,
            state=active_state,
            max_owner_age=eff_max_age,
            exempt_retirement_ordinary_income=exempt_retirement_ordinary_income,
            non_retirement_ordinary_income=non_retirement_ordinary_income,
            penalized_early_draw=penalized_early_draw,
        )
    )
    state_cg = agi_cg * (1.0 - rule.ltcg_exclusion_pct) if agi_cg > 0.0 else agi_cg
    deduction = rule.deduction_for(norm_fs, eff_seniors)
    taxable_base = max(0.0, state_ord + eff_int + state_ss + state_cg - deduction)
    return evaluate_progressive_state_tax_scalar(
        taxable_base,
        active_state,
        norm_fs,
        local_tax_rate=eff_local_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
    )


def calculate_health_costs(
    magi: float,
    household_size: int,
    state: str,
    market_premium: float,
    num_seniors: int,
    lookback_magi: float,
    filing_status: str,
    avoid_medicaid: bool = True,
) -> Tuple[float, float, float, int]:
    """
    Returns (total_health_cost, subsidy, irmaa_cost, irmaa_tier).
    """
    if not state or not isinstance(state, str) or not state.strip():
        raise ValueError("state parameter is required and cannot be empty or None.")

    norm_fs = normalize_filing_status(filing_status)
    norm_state = state.strip().upper()
    num_aca = max(0, household_size - num_seniors)

    if num_aca > 0 and market_premium > 0:
        if norm_fs == FILING_STATUS_MARRIED_SEP:
            # Under IRC § 36B(c)(1)(C), Married Filing Separately taxpayers are statutorily
            # ineligible for the ACA Premium Tax Credit (subsidy). Full retail premium applies.
            subsidy = 0.0
            aca_health_cost = market_premium
        else:
            subsidy, aca_health_cost = calculate_aca_subsidy(magi, household_size, norm_state, market_premium)

            if not avoid_medicaid and magi < calculate_medicaid_magi_threshold(
                household_size, norm_state
            ):
                # Non-expansion states leave adults < 100% FPL in the coverage gap (full retail);
                # expansion states cover adults < 138% FPL via Medicaid at $0 out-of-pocket.
                aca_health_cost = (
                    market_premium
                    if norm_state in MEDICAID_NON_EXPANSION_STATES
                    else 0.0
                )
    else:
        subsidy = 0.0
        aca_health_cost = 0.0

    irmaa_cost, irmaa_tier = 0.0, 0
    medicare_health_cost = 0.0
    if num_seniors > 0:
        irmaa_cost, irmaa_tier = get_irmaa_tier_cost(lookback_magi, norm_fs, num_seniors)
        medicare_health_cost = (MEDICARE_BASE_PREMIUM * num_seniors) + irmaa_cost

    return aca_health_cost + medicare_health_cost, subsidy, irmaa_cost, irmaa_tier


@dataclass
class FrictionState:
    """Encapsulates the statutory tax, penalty, and healthcare friction for candidate annual flows."""
    fed_tax: float
    state_tax: float
    penalty: float
    health_cost: float
    total_tax: float
    total_bill: float
    magi: float
    agi: float
    aca_subsidy: float
    irmaa_cost: float
    irmaa_tier: int
    marginal_rate: float
    taxable_ss: float
    aca_magi: float  # IRC §36B MAGI (100% of Social Security), always the ACA cliff coordinate
    itemized_deduction: float = 0.0
    effective_deduction: float = 0.0

    @property
    def total_friction(self) -> float:
        """Total federal and healthcare friction (excluding state tax)."""
        return self.fed_tax + self.penalty + self.health_cost


def evaluate_annual_friction_state(
    age: int,
    gross_ordinary_income: float,
    realized_ltcg: float,
    total_trad_withdrawal: float,
    state: str,
    taxable_interest: float = 0.0,
    ss_income: float = 0.0,
    filing_status: str = FILING_STATUS_SINGLE,
    household_size: int = 1,
    state_tax_rate: float = 0.0,
    market_premium: float = 0.0,
    lookback_magi: Optional[float] = None,
    avoid_medicaid: bool = True,
    num_seniors: Optional[int] = None,
    enable_sepp: bool = False,
    sepp_limit: float = 0.0,
    spouse_age_diff: int = 0,
    younger_spouse_trad_share: float = 0.0,
    trad_bal: float = 0.0,
    r_trad: float = 0.0,
    primary_trad_available: Optional[float] = None,
    tax_year: Optional[int] = None,
    extend_senior_bonus: bool = False,
    primary_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    spouse_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    w_primary_voluntary: Optional[float] = None,
    w_younger_voluntary: Optional[float] = None,
    c_primary: float = 0.0,
    c_younger: float = 0.0,
    primary_avail_after_rmd: Optional[float] = None,
    younger_avail_after_rmd: Optional[float] = None,
    younger_owner_age: Optional[int] = None,
    primary_owner_age: Optional[int] = None,
    inflation_rate: float = 0.0,
    primary_sepp_ytd: float = 0.0,
    younger_sepp_ytd: float = 0.0,
    primary_qcd_outflow: float = 0.0,
    younger_qcd_outflow: float = 0.0,
    non_retirement_ordinary_income: float = 0.0,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    extend_salt_cap: bool = False,
) -> FrictionState:
    """
    Evaluates statutory Form 1040 federal tax (with feed-forward Schedule A + OBBBA $40,000 SALT cap),
    progressive state + local tax (with planned relocation), Rule 72(t) penalties, and healthcare costs
    (ACA premium subsidies pre-65 vs Medicare Part B/D + IRMAA tiers post-65) for a candidate withdrawal state.
    """
    if age is None or isinstance(age, bool) or not isinstance(age, numbers.Integral) or int(age) < 0:
        raise ValueError(f"age must be a non-negative integer; got {age!r}.")

    active_state, _relocated = resolve_active_state_for_year(
        base_state=state,
        future_state=future_state,
        future_state_year=future_state_year,
        tax_year=tax_year,
    )

    norm_fs = normalize_filing_status(filing_status)
    is_mfj = (norm_fs == FILING_STATUS_MARRIED_JOINT)
    eff_spouse_diff = spouse_age_diff if is_mfj else 0
    eff_younger_share = max(0.0, min(1.0, younger_spouse_trad_share)) if is_mfj else 0.0
    if num_seniors is None:
        spouse_age = age + eff_spouse_diff
        num_seniors = (1 if age >= 65 else 0) + (1 if is_mfj and spouse_age >= 65 else 0)

    num_aca = max(0, household_size - num_seniors)
    household_market_premium = market_premium * num_aca

    # IRC §1211(b): net capital losses reduce AGI by at most $3,000 ($1,500 MFS); AGI-based metrics use agi_cg.
    agi_cg = cap_net_capital_loss(realized_ltcg, norm_fs, tax_year=tax_year, inflation_rate=inflation_rate)
    t_ss = (
        calculate_ss_taxable_amount(
            ss_income,
            gross_ordinary_income + agi_cg + 0.5 * ss_income,
            norm_fs,
            tax_year=tax_year,
            inflation_rate=inflation_rate,
        )
        if ss_income > 0
        else 0.0
    )

    # Statutory distinction between ACA MAGI vs Medicare IRMAA MAGI:
    # 1. ACA MAGI under IRC §36B(d)(2)(B): includes 100% of gross Social Security (taxable + non-taxable).
    #    Used for pre-65 health insurance premium tax credits across all pre-65 household members.
    aca_magi = gross_ordinary_income + ss_income + agi_cg

    # 2. Form 1040 AGI & Medicare IRMAA MAGI under 42 U.S.C. §1395r(i)(4)(C): includes only taxable Social Security (<= 85%).
    #    Used for federal income tax, state income tax, and Medicare Part B/D IRMAA surcharges across seniors (65+).
    irmaa_magi = gross_ordinary_income + t_ss + agi_cg

    # Reporting MAGI reflects primary retiree status, while lookback_magi defaults strictly to Form 1040 AGI (irmaa_magi)
    m_val = irmaa_magi if age >= 65 else aca_magi
    agi_val = irmaa_magi
    lb_m = lookback_magi if lookback_magi is not None else irmaa_magi

    eff_interest = max(0.0, taxable_interest)
    non_nii_ord = max(0.0, gross_ordinary_income - eff_interest)
    ord_plus_int = non_nii_ord + eff_interest
    fed_t_ss = (
        (
            t_ss
            if gross_ordinary_income >= eff_interest
            else calculate_taxable_ss(
                ord_plus_int + agi_cg,
                max(0.0, ss_income),
                norm_fs,
                tax_year=tax_year,
                inflation_rate=inflation_rate,
            )
        )
        if ss_income > 0
        else 0.0
    )
    f_agi = ord_plus_int + fed_t_ss + agi_cg

    # 1. Evaluate Rule 72(t) penalties & penalized early draw BEFORE state tax
    pen = 0.0
    pen_draw = 0.0
    spouse_age = age + eff_spouse_diff
    use_per_owner_sepp = (
        primary_sepp_schedule is not None
        or spouse_sepp_schedule is not None
        or w_primary_voluntary is not None
        or w_younger_voluntary is not None
    )
    if use_per_owner_sepp:
        eff_w_prim = max(0.0, w_primary_voluntary if w_primary_voluntary is not None else total_trad_withdrawal)
        eff_w_yng = max(0.0, w_younger_voluntary if w_younger_voluntary is not None else 0.0)
        eff_prim_age = int(primary_owner_age) if primary_owner_age is not None else int(age)
        eff_p_sc = primary_sepp_schedule if enable_sepp else None
        pen_prim, next_p_sc = evaluate_owner_sepp_step(
            schedule=eff_p_sc,
            owner_age=eff_prim_age,
            owner_voluntary_trad_draw=eff_w_prim,
            owner_conversion=max(0.0, c_primary),
            owner_avail_after_rmd=primary_avail_after_rmd,
            owner_sepp_ytd=primary_sepp_ytd,
            owner_qcd_outflow=primary_qcd_outflow,
        )
        p_recap = (
            0.10 * eff_p_sc.prior_exempt_total
            if (eff_p_sc is not None and not eff_p_sc.busted and next_p_sc is not None and next_p_sc.busted)
            else 0.0
        )
        pen_draw_prim = max(0.0, pen_prim - p_recap) * 10.0
        pen_yng = 0.0
        pen_draw_yng = 0.0
        if is_mfj or spouse_sepp_schedule is not None or (w_younger_voluntary is not None and eff_w_yng > 0.0):
            eff_yng_age = int(younger_owner_age) if younger_owner_age is not None else int(spouse_age)
            eff_y_sc = spouse_sepp_schedule if enable_sepp else None
            pen_yng, next_y_sc = evaluate_owner_sepp_step(
                schedule=eff_y_sc,
                owner_age=eff_yng_age,
                owner_voluntary_trad_draw=eff_w_yng,
                owner_conversion=max(0.0, c_younger),
                owner_avail_after_rmd=younger_avail_after_rmd,
                owner_sepp_ytd=younger_sepp_ytd,
                owner_qcd_outflow=younger_qcd_outflow,
            )
            y_recap = (
                0.10 * eff_y_sc.prior_exempt_total
                if (eff_y_sc is not None and not eff_y_sc.busted and next_y_sc is not None and next_y_sc.busted)
                else 0.0
            )
            pen_draw_yng = max(0.0, pen_yng - y_recap) * 10.0
        pen = pen_prim + pen_yng
        pen_draw = pen_draw_prim + pen_draw_yng
    else:
        primary_under_60 = (age < 60)
        spouse_under_60 = (is_mfj and spouse_age < 60)
        if (primary_under_60 or spouse_under_60) and total_trad_withdrawal > 0:
            # Resolve available balance for the older partner (exempt from Rule 72(t) 10% penalty)
            if primary_trad_available is not None:
                older_avail = primary_trad_available
            elif is_mfj and trad_bal > 0.0:
                older_share = eff_younger_share if spouse_age > age else (1.0 - eff_younger_share)
                older_avail = max(0.0, trad_bal * (1.0 + r_trad) * older_share)
            else:
                older_avail = None

            if is_mfj and primary_under_60 and not spouse_under_60:
                p_avail_arg = None
                s_avail_arg = older_avail
            else:
                p_avail_arg = older_avail
                s_avail_arg = None

            pen = calculate_rule72t_penalty(
                trad_withdrawal=total_trad_withdrawal,
                age=age,
                filing_status=norm_fs,
                spouse_age_diff=eff_spouse_diff,
                primary_trad_available=p_avail_arg,
                younger_spouse_trad_share=eff_younger_share,
                sepp_limit=sepp_limit if enable_sepp else 0.0,
                spouse_trad_available=s_avail_arg,
            )
            pen_draw = pen * 10.0

    # 2. Evaluate state + local income tax BEFORE federal Schedule A SALT itemization
    eff_max_owner_age = max(
        int(age),
        int(spouse_age) if is_mfj else int(age),
        SENIOR_AGE if (num_seniors and num_seniors > 0) else 0,
    )
    s_tax = calculate_state_tax(
        ordinary_income=non_nii_ord,
        state_tax_rate=state_tax_rate,
        ss_benefit=ss_income,
        capital_gains=realized_ltcg,
        taxable_interest=taxable_interest,
        filing_status=norm_fs,
        state=state,
        num_seniors=num_seniors,
        age=int(age),
        tax_year=tax_year,
        inflation_rate=inflation_rate,
        max_owner_age=eff_max_owner_age,
        non_retirement_ordinary_income=non_retirement_ordinary_income,
        penalized_early_draw=pen_draw,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
    )

    # 3. Acyclic feed-forward Schedule A itemization + federal tax
    itemized_ded = float(
        compute_schedule_a_itemized_deduction(
            f_agi,
            s_tax,
            filing_status=norm_fs,
            schedule_a=schedule_a,
            tax_year=tax_year,
            extend_salt_cap=extend_salt_cap,
            inflation_rate=inflation_rate,
        )
    )
    eff_seniors_fed = min(num_seniors, 2 if is_mfj else 1) if num_seniors > 0 else 0
    std_plus_65 = STANDARD_DEDUCTION[norm_fs] + (
        AGE_65_ADD_ON[norm_fs] * eff_seniors_fed if eff_seniors_fed > 0 else 0.0
    )
    sr_bonus_val = (
        calculate_senior_bonus(
            f_agi,
            norm_fs,
            eff_seniors_fed,
            tax_year=tax_year,
            extend_senior_bonus=extend_senior_bonus,
            inflation_rate=inflation_rate,
        )
        if eff_seniors_fed > 0
        else 0.0
    )
    eff_deduction = max(std_plus_65, itemized_ded) + sr_bonus_val

    f_tax, marg_rate = calculate_federal_tax(
        ordinary_income=non_nii_ord,
        ss_benefit=ss_income,
        capital_gains=realized_ltcg,
        taxable_interest=taxable_interest,
        filing_status=norm_fs,
        num_seniors=num_seniors,
        tax_year=tax_year,
        extend_senior_bonus=extend_senior_bonus,
        inflation_rate=inflation_rate,
        schedule_a=schedule_a,
        state_tax_paid=s_tax,
        extend_salt_cap=extend_salt_cap,
    )

    # 4. Health costs evaluate ACA subsidies on active_state (handling AK/HI FPL & Medicaid expansion post-move)
    h_c, subsidy, irmaa_c, irmaa_t = calculate_health_costs(
        magi=aca_magi,
        household_size=household_size,
        state=active_state,
        market_premium=household_market_premium,
        num_seniors=num_seniors,
        lookback_magi=lb_m,
        filing_status=norm_fs,
        avoid_medicaid=avoid_medicaid,
    )

    tot_tax = f_tax + s_tax + pen
    tot_bill = tot_tax + h_c

    return FrictionState(
        fed_tax=f_tax,
        state_tax=s_tax,
        penalty=pen,
        health_cost=h_c,
        total_tax=tot_tax,
        total_bill=tot_bill,
        magi=m_val,
        agi=agi_val,
        aca_subsidy=subsidy,
        irmaa_cost=irmaa_c,
        irmaa_tier=irmaa_t,
        marginal_rate=marg_rate,
        taxable_ss=t_ss,
        aca_magi=aca_magi,
        itemized_deduction=itemized_ded,
        effective_deduction=eff_deduction,
    )


def _build_fed_bracket_luts() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for fs_key, br_list in FEDERAL_INCOME_BRACKETS.items():
        lims = np.array([b[1] for b in br_list if b[1] != float("inf")], dtype=np.float64)
        rates = np.array([b[0] for b in br_list], dtype=np.float64)
        lows = np.concatenate([np.zeros(1, dtype=np.float64), lims])
        bases = np.zeros(len(rates), dtype=np.float64)
        for idx_b in range(1, len(rates)):
            bases[idx_b] = bases[idx_b - 1] + (lims[idx_b - 1] - lows[idx_b - 1]) * rates[idx_b - 1]
        out[fs_key] = (lims, lows, rates, bases)
    return out


_FED_BRACKET_LUTS: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = (
    _build_fed_bracket_luts()
)
_CG_BRACKET_LUTS: Dict[str, Tuple[float, float, float, float]] = {
    fs_key: (float(br[0][1]), float(br[1][0]), float(br[1][1]), float(br[2][0]))
    for fs_key, br in CAPITAL_GAINS_TAX_BRACKETS.items()
}


def _build_aca_lut() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    aca_hi = np.array(
        [b[0] for b in ACA_APPLICABLE_PERCENTAGE_TABLE_2026 if b[0] != float("inf")],
        dtype=np.float64,
    )
    n_slots = len(aca_hi) + 1
    aca_lo = np.zeros(n_slots, dtype=np.float64)
    aca_p_lo = np.zeros(n_slots, dtype=np.float64)
    aca_slope = np.zeros(n_slots, dtype=np.float64)
    lo_cur = 0.0
    for i, (hi_b, p_lo, p_hi) in enumerate(ACA_APPLICABLE_PERCENTAGE_TABLE_2026):
        aca_lo[i] = lo_cur
        aca_p_lo[i] = p_lo
        aca_slope[i] = 0.0 if p_hi == p_lo else ((p_hi - p_lo) / (hi_b - lo_cur))
        lo_cur = hi_b
    aca_p_lo[-1] = ACA_APPLICABLE_PERCENTAGE_TABLE_2026[-1][2]
    return aca_hi, aca_lo, aca_p_lo, aca_slope


_ACA_LUT: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = _build_aca_lut()


def evaluate_annual_friction_grid(
    *,
    age: int,
    gross_ordinary_income: Any,
    realized_ltcg: Any,
    taxable_interest: Any,
    state: str,
    ss_income: float = 0.0,
    filing_status: str = FILING_STATUS_SINGLE,
    household_size: int = 1,
    state_tax_rate: float = 0.0,
    market_premium: float = 0.0,
    lookback_magi: Optional[float] = None,
    avoid_medicaid: bool = True,
    num_seniors: Optional[int] = None,
    enable_sepp: bool = False,
    spouse_age_diff: int = 0,
    tax_year: Optional[int] = None,
    extend_senior_bonus: bool = False,
    primary_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    spouse_sepp_schedule: Optional[OwnerSeppSchedule] = None,
    w_primary_voluntary: Any = 0.0,
    w_younger_voluntary: Any = 0.0,
    c_primary: Any = 0.0,
    c_younger: Any = 0.0,
    primary_avail_after_rmd: Optional[Any] = None,
    younger_avail_after_rmd: Optional[Any] = None,
    primary_owner_age: Optional[int] = None,
    younger_owner_age: Optional[int] = None,
    inflation_rate: float = 0.0,
    primary_sepp_ytd: float = 0.0,
    younger_sepp_ytd: float = 0.0,
    primary_qcd_outflow: Any = 0.0,
    younger_qcd_outflow: Any = 0.0,
    non_retirement_ordinary_income: Any = 0.0,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    extend_salt_cap: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Vectorized NumPy counterpart to `evaluate_annual_friction_state` across discretized
    Stage-1 tensor grids, preserving exact statutory parity with scalar step evaluation.
    """
    _ = state_tax_rate
    if age is None or isinstance(age, bool) or not isinstance(age, numbers.Integral) or int(age) < 0:
        raise ValueError(f"age must be a non-negative integer; got {age!r}.")

    active_state, relocated = resolve_active_state_for_year(
        base_state=state,
        future_state=future_state,
        future_state_year=future_state_year,
        tax_year=tax_year,
    )
    norm_fs = normalize_filing_status(filing_status)
    evaluate_progressive_state_tax_scalar(
        0.0,
        active_state,
        norm_fs,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
    )
    norm_base_state = state.strip().upper()
    eff_local_rate = 0.0 if (relocated and active_state != norm_base_state) else float(local_tax_rate)
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    is_mfs = norm_fs == FILING_STATUS_MARRIED_SEP
    eff_spouse_diff = spouse_age_diff if is_mfj else 0
    if num_seniors is None:
        sp_age_calc = int(age) + eff_spouse_diff
        num_seniors = (1 if int(age) >= 65 else 0) + (1 if is_mfj and sp_age_calc >= 65 else 0)

    num_aca = max(0, household_size - num_seniors)
    household_market_premium = market_premium * num_aca

    eff_p_age_chk = int(primary_owner_age) if primary_owner_age is not None else int(age)
    eff_y_age_chk = (
        int(younger_owner_age)
        if younger_owner_age is not None
        else (int(age) + eff_spouse_diff)
    )
    p_sc_active = bool(
        enable_sepp
        and primary_sepp_schedule is not None
        and not primary_sepp_schedule.busted
        and primary_sepp_schedule.is_in_lock_in(eff_p_age_chk)
    )
    y_sc_active = bool(
        enable_sepp
        and spouse_sepp_schedule is not None
        and not spouse_sepp_schedule.busted
        and spouse_sepp_schedule.is_in_lock_in(eff_y_age_chk)
    )
    pen_possible = bool(
        p_sc_active
        or y_sc_active
        or eff_p_age_chk < ROTH_PENALTY_FREE_AGE
        or eff_y_age_chk < ROTH_PENALTY_FREE_AGE
    )
    has_pen_arrays = (
        isinstance(w_primary_voluntary, np.ndarray)
        or isinstance(w_younger_voluntary, np.ndarray)
        or isinstance(c_primary, np.ndarray)
        or isinstance(c_younger, np.ndarray)
    )
    if pen_possible or has_pen_arrays:
        g_ord, r_ltcg, t_int, w_p, w_y, c_p, c_y = np.broadcast_arrays(
            np.asarray(gross_ordinary_income, dtype=np.float64),
            np.asarray(realized_ltcg, dtype=np.float64),
            np.asarray(taxable_interest, dtype=np.float64),
            np.asarray(w_primary_voluntary, dtype=np.float64),
            np.asarray(w_younger_voluntary, dtype=np.float64),
            np.asarray(c_primary, dtype=np.float64),
            np.asarray(c_younger, dtype=np.float64),
        )
    else:
        g_ord, r_ltcg, t_int = np.broadcast_arrays(
            np.asarray(gross_ordinary_income, dtype=np.float64),
            np.asarray(realized_ltcg, dtype=np.float64),
            np.asarray(taxable_interest, dtype=np.float64),
        )
        w_p = w_y = c_p = c_y = g_ord

    deflator = get_statutory_deflator(tax_year=tax_year, inflation_rate=inflation_rate)
    loss_cap = CAPITAL_LOSS_DEDUCTION_LIMIT[norm_fs] / deflator
    agi_cg = np.maximum(-loss_cap, r_ltcg)
    eff_ss = max(0.0, float(ss_income))

    eff_int = np.maximum(0.0, t_int)
    eff_ord = np.maximum(0.0, g_ord - eff_int)
    ord_plus_int = eff_ord + eff_int

    if eff_ss <= 0.0:
        t_ss: Any = 0.0
        fed_t_ss: Any = 0.0
    else:
        t1_base, t2_base = SOCIAL_SECURITY_COMBINED_INCOME_LIMITS[norm_fs]
        t1 = t1_base / deflator
        t2 = t2_base / deflator
        half_ss = 0.5 * eff_ss
        max_ss_tax = 0.85 * eff_ss
        tier1_cap = 0.5 * min(eff_ss, t2 - t1)

        def _vec_ss_taxable(comb_inc: np.ndarray) -> np.ndarray:
            s_t1 = np.minimum(half_ss, 0.5 * np.maximum(0.0, comb_inc - t1))
            s_t2 = np.minimum(max_ss_tax, tier1_cap + 0.85 * np.maximum(0.0, comb_inc - t2))
            return np.where(comb_inc <= t1, 0.0, np.where(comb_inc <= t2, s_t1, s_t2))

        t_ss = _vec_ss_taxable(g_ord + agi_cg + half_ss)
        if np.all(g_ord >= eff_int):
            fed_t_ss = t_ss
        else:
            fed_t_ss = _vec_ss_taxable(ord_plus_int + agi_cg + half_ss)

    aca_magi = g_ord + eff_ss + agi_cg
    irmaa_magi = g_ord + t_ss + agi_cg
    m_val = irmaa_magi if int(age) >= 65 else aca_magi
    agi_val = irmaa_magi
    f_agi = ord_plus_int + fed_t_ss + agi_cg

    net_inv_inc = np.maximum(0.0, eff_int + agi_cg)
    niit_thresh = NIIT_THRESHOLDS[norm_fs] / deflator
    niit_tax = NIIT_RATE * np.minimum(net_inv_inc, np.maximum(0.0, f_agi - niit_thresh))

    # 1. Per-owner IRC §72(t) early withdrawal penalty & §72(t)(4) SEPP recapture (evaluated before
    # state income tax so non-qualified penalized early draws remain state-taxable in IA/IL/MS/PA)
    def _vec_owner_pen(
        sched: Optional[OwnerSeppSchedule],
        owner_age_i: int,
        draw_arr: np.ndarray,
        conv_arr: np.ndarray,
        avail_opt: Optional[Any],
        sepp_ytd_val: float = 0.0,
        qcd_out_opt: Any = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        d_pos = np.maximum(0.0, draw_arr)
        eff_sc = sched if enable_sepp else None
        if eff_sc is None or eff_sc.busted or not eff_sc.is_in_lock_in(owner_age_i):
            if owner_age_i < ROTH_PENALTY_FREE_AGE:
                return 0.10 * d_pos, d_pos
            z = np.zeros_like(d_pos, dtype=np.float64)
            return z, z
        ytd_s = max(0.0, float(sepp_ytd_val))
        qcd_arr = np.maximum(0.0, np.broadcast_to(np.asarray(qcd_out_opt, dtype=np.float64), d_pos.shape))
        avail_arr = (
            np.full_like(d_pos, eff_sc.annual_amount, dtype=np.float64)
            if avail_opt is None
            else (np.maximum(0.0, np.broadcast_to(np.asarray(avail_opt, dtype=np.float64), d_pos.shape)) + ytd_s)
        )
        req_arr = np.minimum(avail_arr, eff_sc.annual_amount)
        acct_out_arr = d_pos + ytd_s + qcd_arr
        busted_mask = (
            ((acct_out_arr + 1e-4) < req_arr)
            | (acct_out_arr > (eff_sc.annual_amount + 1e-4))
            | (np.maximum(0.0, conv_arr) > 1e-4)
        )
        recap = 0.10 * eff_sc.prior_exempt_total
        curr_draw_pen = (d_pos + ytd_s) if owner_age_i < ROTH_PENALTY_FREE_AGE else 0.0
        curr_p = 0.10 * curr_draw_pen
        return (
            np.where(busted_mask, recap + curr_p, 0.0),
            np.where(busted_mask, curr_draw_pen, 0.0),
        )

    if pen_possible:
        pen_prim, pen_draw_prim = _vec_owner_pen(
            primary_sepp_schedule,
            eff_p_age_chk,
            w_p,
            c_p,
            primary_avail_after_rmd,
            sepp_ytd_val=primary_sepp_ytd,
            qcd_out_opt=primary_qcd_outflow,
        )
        if is_mfj or spouse_sepp_schedule is not None or np.any(w_y > 0.0):
            pen_yng, pen_draw_yng = _vec_owner_pen(
                spouse_sepp_schedule,
                eff_y_age_chk,
                w_y,
                c_y,
                younger_avail_after_rmd,
                sepp_ytd_val=younger_sepp_ytd,
                qcd_out_opt=younger_qcd_outflow,
            )
            pen: Any = pen_prim + pen_yng
            pen_draw_vec: Any = pen_draw_prim + pen_draw_yng
        else:
            pen = pen_prim
            pen_draw_vec = pen_draw_prim
    else:
        pen = np.zeros_like(g_ord, dtype=np.float64)
        pen_draw_vec = 0.0

    # 2. Progressive state + local income tax (evaluated BEFORE federal Schedule A SALT itemization)
    if (
        active_state in NO_INCOME_TAX_STATES
        and (flat_state_tax_rate_override is not None or eff_local_rate <= 0.0)
    ) or (flat_state_tax_rate_override is not None and float(flat_state_tax_rate_override) <= 0.0):
        s_tax = np.zeros_like(g_ord, dtype=np.float64)
    elif active_state == "WA":
        wa_ded = WA_LTCG_STANDARD_DEDUCTION * (0.5 if is_mfs else 1.0)
        wa_taxable_cg = np.maximum(0.0, np.maximum(0.0, agi_cg) - wa_ded)
        s_tax = evaluate_progressive_state_tax_vectorized(
            wa_taxable_cg,
            "WA",
            norm_fs,
            local_tax_rate=eff_local_rate,
            flat_state_tax_rate_override=flat_state_tax_rate_override,
        )
    else:
        rule = _resolve_state_tax_rule(active_state, active_state)
        max_sr_st = 2 if is_mfj else 1
        inf_sr_st = num_seniors if num_seniors > 0 else (1 if int(age) >= 65 else 0)
        eff_sr_st = min(max(0, inf_sr_st), max_sr_st)
        eff_max_owner_age = max(
            int(age),
            (int(age) + eff_spouse_diff) if is_mfj else int(age),
            SENIOR_AGE if eff_sr_st > 0 else 0,
        )

        eff_ut_rate = (
            min(1.0, max(0.0, float(flat_state_tax_rate_override) / 100.0))
            if flat_state_tax_rate_override is not None
            else get_state_top_marginal_rate("UT", norm_fs)
        )
        state_ss = compute_state_taxable_social_security(
            norm_state=active_state,
            eff_ss=eff_ss,
            fed_taxable_ss=fed_t_ss,
            fed_agi=f_agi,
            norm_fs=norm_fs,
            eff_seniors=eff_sr_st,
            age=int(age),
            eff_ut_rate=eff_ut_rate,
            social_security_fra=SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
        )

        state_ord = compute_state_taxable_ordinary_income(
            eff_ord,
            state=active_state,
            max_owner_age=eff_max_owner_age,
            non_retirement_ordinary_income=non_retirement_ordinary_income,
            penalized_early_draw=pen_draw_vec,
        )
        state_cg = np.where(agi_cg > 0.0, agi_cg * (1.0 - rule.ltcg_exclusion_pct), agi_cg)
        st_ded = rule.deduction_for(norm_fs, eff_sr_st)
        st_taxable_base = np.maximum(0.0, state_ord + eff_int + state_ss + state_cg - st_ded)
        s_tax = evaluate_progressive_state_tax_vectorized(
            st_taxable_base,
            active_state,
            norm_fs,
            local_tax_rate=eff_local_rate,
            flat_state_tax_rate_override=flat_state_tax_rate_override,
        )

    # 3. Acyclic feed-forward Schedule A itemization + federal tax
    itemized_ded = np.broadcast_to(
        np.asarray(
            compute_schedule_a_itemized_deduction(
                f_agi,
                s_tax,
                filing_status=norm_fs,
                schedule_a=schedule_a,
                tax_year=tax_year,
                extend_salt_cap=extend_salt_cap,
                inflation_rate=inflation_rate,
            ),
            dtype=np.float64,
        ),
        g_ord.shape,
    )
    eff_seniors_fed = min(num_seniors, 2 if is_mfj else 1) if num_seniors > 0 else 0
    std_plus_65 = float(STANDARD_DEDUCTION[norm_fs]) + (
        AGE_65_ADD_ON[norm_fs] * eff_seniors_fed if eff_seniors_fed > 0 else 0.0
    )
    sr_bonus_vec: Any = 0.0
    if eff_seniors_fed > 0:
        sr_max = calculate_senior_bonus(
            0.0,
            norm_fs,
            eff_seniors_fed,
            tax_year=tax_year,
            extend_senior_bonus=extend_senior_bonus,
            inflation_rate=inflation_rate,
        )
        if sr_max > 0.0:
            b_lim = SENIOR_BONUS_LIMIT[norm_fs] / deflator
            sr_bonus_vec = np.maximum(
                0.0, sr_max - (0.06 * eff_seniors_fed) * np.maximum(0.0, f_agi - b_lim)
            )
    deduction = np.maximum(std_plus_65, itemized_ded) + sr_bonus_vec

    total_ord = ord_plus_int + fed_t_ss + np.minimum(agi_cg, 0.0)
    taxable_inc = np.maximum(0.0, total_ord - deduction)

    fed_lims, fed_lows, fed_rates, fed_bases = _FED_BRACKET_LUTS[norm_fs]
    br_idx = np.searchsorted(fed_lims, taxable_inc, side="right")
    ord_tax = fed_bases[br_idx] + (taxable_inc - fed_lows[br_idx]) * fed_rates[br_idx]

    unused_ded = np.maximum(0.0, deduction - total_ord)
    taxable_cg = np.maximum(0.0, agi_cg - unused_ded)
    cg_t1, cg_r1, cg_t2, cg_r2 = _CG_BRACKET_LUTS[norm_fs]
    top_inc = taxable_inc + taxable_cg
    cg_tax = (
        cg_r1 * np.maximum(0.0, np.minimum(top_inc, cg_t2) - np.maximum(taxable_inc, cg_t1))
        + cg_r2 * np.maximum(0.0, top_inc - np.maximum(taxable_inc, cg_t2))
    )

    f_tax = ord_tax + cg_tax + niit_tax

    # 4. ACA §36B subsidies / Medicaid floor (using active_state) + Medicare Part B/D & IRMAA
    if num_aca > 0 and household_market_premium > 0.0:
        if is_mfs:
            aca_cost: Any = float(household_market_premium)
        else:
            fpl_100 = calculate_fpl(household_size, active_state)
            fpl_ratio = aca_magi / fpl_100
            medicaid_threshold = calculate_medicaid_magi_threshold(household_size, active_state)
            aca_hi, aca_lo, aca_p_lo, aca_slope = _ACA_LUT
            aca_idx = np.searchsorted(aca_hi, fpl_ratio, side="left")
            exp_rate = aca_p_lo[aca_idx] + (fpl_ratio - aca_lo[aca_idx]) * aca_slope[aca_idx]

            subsidy = np.where(
                (aca_magi < medicaid_threshold) | (fpl_ratio > 4.0),
                0.0,
                np.maximum(0.0, household_market_premium - aca_magi * exp_rate),
            )
            aca_cost = household_market_premium - subsidy
            if not avoid_medicaid:
                if active_state in MEDICAID_NON_EXPANSION_STATES:
                    aca_cost = np.where(
                        aca_magi < medicaid_threshold, household_market_premium, aca_cost
                    )
                else:
                    aca_cost = np.where(aca_magi < medicaid_threshold, 0.0, aca_cost)
    else:
        aca_cost = 0.0

    if num_seniors > 0:
        if lookback_magi is not None:
            irmaa_sc, _ = get_irmaa_tier_cost(float(lookback_magi), norm_fs, num_seniors)
            medicare_cost: Any = (MEDICARE_BASE_PREMIUM * num_seniors) + irmaa_sc
        else:
            medicare_cost = (MEDICARE_BASE_PREMIUM * num_seniors) + get_irmaa_tier_cost_vectorized(
                irmaa_magi, norm_fs, num_seniors
            )
    else:
        medicare_cost = 0.0

    h_c = aca_cost + medicare_cost
    tot_bill = f_tax + s_tax + pen + h_c
    return {
        "total_bill": tot_bill,
        "magi": m_val,
        "agi": agi_val,
        "aca_magi": aca_magi,
        "fed_tax": f_tax,
        "state_tax": s_tax,
        "penalty": pen,
        "health_cost": np.broadcast_to(np.asarray(h_c, dtype=np.float64), g_ord.shape),
        "itemized_deduction": itemized_ded,
        "effective_deduction": np.broadcast_to(np.asarray(deduction, dtype=np.float64), g_ord.shape),
    }


# ---------------------------------------------------------------------------
# Social Security Retirement Benefit Estimation Engine
# ---------------------------------------------------------------------------
# Methodology & Statutory Social Security Administration (SSA) Mechanics:
#
#   1. Insured Status & Work Credits (Quarters of Coverage):
#      - To qualify for retirement benefits, a worker must accumulate at least
#        40 lifetime work credits (fully insured status under Section 214(a)).
#      - In 2026, 1 credit is earned for each $1,890 of covered annual wages,
#        capped at a statutory maximum of 4 credits per calendar year ($7,560/yr).
#      - Therefore, a minimum of 10 qualifying years in the workforce is required.
#      - If a worker has fewer than 10 years worked or fewer than 40 lifetime
#        credits, their retirement benefit is exactly $0.00.
#
#   2. Annual Earnings Trajectory & OASDI Maximum Taxable Wage Base:
#      - Each year's salary is projected from Year 1 starting salary and compound
#        annual growth rate g: S_t = starting_salary * (1 + g)^t.
#      - Social Security Old-Age, Survivors, and Disability Insurance (OASDI)
#        taxes and credited earnings are capped at the statutory annual wage base
#        ($184,500 for 2026 / $176,100 for 2025). Any income above this cap is
#        neither taxed for OASDI nor counted toward retirement benefits.
#
#   3. Average Indexed Monthly Earnings (AIME):
#      - The SSA calculates retirement benefits based on the worker's highest
#        35 years of covered earnings.
#      - If a worker was in the workforce for fewer than 35 years (e.g. 10 to 34
#        years), the missing years (35 - years_worked) enter the 35-year earnings
#        sum as $0.00.
#      - If a worker worked 35 or more years, only the 35 highest earning years
#        are retained (lower-earning early years are dropped).
#      - AIME is calculated by summing the top 35 years of capped earnings and
#        dividing by 420 months (35 years * 12 months/year):
#          AIME = (Sum of top 35 years of capped earnings) / 420
#
#   4. Primary Insurance Amount (PIA) & Bend Point Brackets:
#      - The Primary Insurance Amount (PIA) is the baseline monthly benefit
#        payable to a worker who claims at their Full Retirement Age (FRA = 67).
#      - PIA is determined by passing monthly AIME through a progressive 3-tier
#        piecewise formula with statutory bend points ($1,286 and $7,749 in 2026):
#          * Tier 1 (90% replacement): 90% of monthly AIME up to $1,286
#          * Tier 2 (32% replacement): 32% of monthly AIME between $1,286 and $7,749
#          * Tier 3 (15% replacement): 15% of monthly AIME in excess of $7,749
#          * Monthly PIA = Tier 1 + Tier 2 + Tier 3
#
#   5. Claiming Age Actuarial Adjustments (Ages 62 through 70):
#      - Full Retirement Age (FRA) is 67 for all workers born in 1960 or later.
#      - Earliest Claiming Age: 62. Benefits claimed before age 62 return $0.00.
#      - Early Retirement Reduction (Ages 62 through 66):
#          * For the first 36 months before FRA (ages 64 to 67): benefit is reduced
#            by 5/9 of 1% per month (5/900 ≈ 0.005556/mo, or 6.67%/yr).
#          * For months in excess of 36 before FRA (months 37 to 60, ages 62 to 64):
#            benefit is reduced by an additional 5/12 of 1% per month (5/1200 ≈
#            0.004167/mo, or 5.00%/yr).
#          * Resulting Multipliers:
#              - Age 62 (60 mos early): 70.00% of PIA (30.0% reduction)
#              - Age 63 (48 mos early): 75.00% of PIA (25.0% reduction)
#              - Age 64 (36 mos early): 80.00% of PIA (20.0% reduction)
#              - Age 65 (24 mos early): 86.67% of PIA (13.33% reduction)
#              - Age 66 (12 mos early): 93.33% of PIA (6.67% reduction)
#              - Age 67 (FRA):         100.00% of PIA (0.0% reduction)
#      - Delayed Retirement Credits (DRCs) (Ages 68 through 70):
#          * For every year claiming is delayed beyond FRA (up to age 70), the
#            benefit increases by 8.0% per year (2/3 of 1% per month):
#              - Age 68 (1 yr delay):  108.00% of PIA (+8.0%)
#              - Age 69 (2 yrs delay): 116.00% of PIA (+16.0%)
#              - Age 70 (3 yrs delay): 124.00% of PIA (+24.0% maximum credit)
#          * Delaying past age 70 yields no additional benefit increase.
#
#   6. Spousal Benefits:
#      - If enabled (include_spousal=True), a qualifying spouse can receive up to
#        50% of the primary worker's PIA at FRA, adjusted for the spouse's
#        claiming age using the same actuarial early/delayed schedules.
# ---------------------------------------------------------------------------

def calculate_aime(
    annual_earnings: List[float],
    wage_cap: float = SOCIAL_SECURITY_WAGE_BASE,
) -> float:
    """
    Calculates the Average Indexed Monthly Earnings (AIME) from an earnings history.
    Uses the highest 35 years of capped earnings divided by 420 months (35 years * 12 months).
    If fewer than 35 years were worked, zero-earning years are factored in.
    """
    if not annual_earnings:
        return 0.0
    capped_earnings = [min(max(0.0, e), wage_cap) for e in annual_earnings]
    if len(capped_earnings) < SOCIAL_SECURITY_CAREER_YEARS_AIME:
        top_35 = capped_earnings + [0.0] * (SOCIAL_SECURITY_CAREER_YEARS_AIME - len(capped_earnings))
    else:
        top_35 = sorted(capped_earnings, reverse=True)[:SOCIAL_SECURITY_CAREER_YEARS_AIME]
    return sum(top_35) / (SOCIAL_SECURITY_CAREER_YEARS_AIME * 12.0)


def calculate_pia_from_aime(
    aime: float,
    bend_points: Tuple[float, float] = SOCIAL_SECURITY_BEND_POINTS,
) -> float:
    """
    Calculates the Primary Insurance Amount (PIA, monthly benefit at FRA) from AIME
    using the statutory 3-tier formula:
      - 90% of first bend point
      - 32% between bend point 1 and 2
      - 15% above bend point 2
    """
    if aime <= 0.0:
        return 0.0
    b1, b2 = bend_points
    if aime <= b1:
        return 0.90 * aime
    elif aime <= b2:
        return (0.90 * b1) + (0.32 * (aime - b1))
    else:
        return (0.90 * b1) + (0.32 * (b2 - b1)) + (0.15 * (aime - b2))


def adjust_ss_benefit_for_claim_age(
    monthly_pia: float,
    claim_age: int = SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
    fra: int = SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
) -> float:
    """
    Adjusts monthly Primary Insurance Amount (PIA) for early claiming (age 62-66)
    or delayed claiming credits (age 68-70).
      - Age < 62: Ineligible (0.0 benefit)
      - Age 62-67: Reduced by 5/9 of 1% per month for first 36 months early +
                   5/12 of 1% per month for months beyond 36 early.
      - Age 67: 100% of PIA.
      - Age 68-70: 8% per year delayed retirement credits (capped at age 70).
    """
    if monthly_pia <= 0.0 or claim_age < SOCIAL_SECURITY_EARLIEST_CLAIM_AGE:
        return 0.0
    if claim_age < fra:
        months_early = (fra - claim_age) * 12
        if months_early <= 36:
            reduction = months_early * (5.0 / 900.0)
        else:
            reduction = (36 * (5.0 / 900.0)) + ((months_early - 36) * (5.0 / 1200.0))
        return monthly_pia * max(0.0, 1.0 - reduction)
    elif claim_age == fra:
        return monthly_pia
    else:
        years_delayed = min(claim_age, SOCIAL_SECURITY_MAX_DELAY_AGE) - fra
        return monthly_pia * (1.0 + (0.08 * years_delayed))


def adjust_spousal_benefit_for_claim_age(
    monthly_spousal_pia: float,
    claim_age: int = SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
    fra: int = SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
) -> float:
    """
    Adjusts monthly spousal benefit (up to 50% of primary worker PIA at FRA) for early claiming (ages 62-66).
    Under Section 202 of the Social Security Act and 20 CFR § 404.313:
      - Age < 62: Ineligible (0.0 benefit).
      - Age 62-67: Reduced by 25/36 of 1% per month for first 36 months early (8.33%/yr) +
                   5/12 of 1% per month for months beyond 36 early (up to 35% reduction at 62).
      - Age 67 (FRA): 100% of spousal PIA (50% of worker PIA).
      - Age 68-70+: Spousal benefits DO NOT earn Delayed Retirement Credits (DRCs). Capped strictly at FRA benefit.
    """
    if monthly_spousal_pia <= 0.0 or claim_age < SOCIAL_SECURITY_EARLIEST_CLAIM_AGE:
        return 0.0
    if claim_age < fra:
        months_early = (fra - claim_age) * 12
        if months_early <= 36:
            reduction = months_early * (25.0 / 3600.0)
        else:
            reduction = (36 * (25.0 / 3600.0)) + ((months_early - 36) * (5.0 / 1200.0))
        return monthly_spousal_pia * max(0.0, 1.0 - reduction)
    else:
        # Statutory cap under SSA §202: spousal benefits do NOT earn Delayed Retirement Credits (DRCs)
        return monthly_spousal_pia


def calculate_spousal_ss_top_up(
    age_1: int,
    claim_age_1: int,
    own_benefit_1: float,
    pia_1: float,
    age_2: int,
    claim_age_2: int,
    own_benefit_2: float,
    pia_2: float,
    fra: int = SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
) -> Tuple[float, float]:
    """
    Computes annual SSA §202 (42 U.S.C. §402(b)/(c) & 20 CFR §404.313, §404.407) spousal top-up
    benefits `(top_up_1, top_up_2)` for two living married partners:
      - Returns `(0.0, 0.0)` when both `pia_1 <= 0` and `pia_2 <= 0` (preserving legacy callers
        that supply pre-adjusted `ss_benefit` without PIAs), or before BOTH partners have
        reached their respective claiming ages (`>= 62`).
      - Once both partners have claimed, any positive spousal excess PIA `max(0, 0.5 * worker_pia - own_pia)`
        is adjusted at `entitlement_age = max(own_claim_age, worker_claim_age + age_offset)`
        via `adjust_spousal_benefit_for_claim_age` (capped at FRA = 67 with 0% DRCs) and reduced
        by any positive own-record DRCs (`max(0, own_benefit - own_pia)`).
    """
    eff_pia_1 = max(0.0, float(pia_1))
    eff_pia_2 = max(0.0, float(pia_2))
    if eff_pia_1 <= 0.0 and eff_pia_2 <= 0.0:
        return 0.0, 0.0

    eff_c1 = max(int(claim_age_1), SOCIAL_SECURITY_EARLIEST_CLAIM_AGE)
    eff_c2 = max(int(claim_age_2), SOCIAL_SECURITY_EARLIEST_CLAIM_AGE)
    if int(age_1) < eff_c1 or int(age_2) < eff_c2:
        return 0.0, 0.0

    age_diff_2_minus_1 = int(age_2) - int(age_1)
    top_1 = 0.0
    excess_1 = max(0.0, 0.5 * eff_pia_2 - eff_pia_1)
    if excess_1 > 0.0:
        ent_age_1 = max(eff_c1, eff_c2 - age_diff_2_minus_1)
        adj_ex_1 = adjust_spousal_benefit_for_claim_age(excess_1 / 12.0, claim_age=ent_age_1, fra=fra) * 12.0
        drc_offset_1 = max(0.0, float(own_benefit_1) - eff_pia_1)
        top_1 = max(0.0, adj_ex_1 - drc_offset_1)

    top_2 = 0.0
    excess_2 = max(0.0, 0.5 * eff_pia_1 - eff_pia_2)
    if excess_2 > 0.0:
        ent_age_2 = max(eff_c2, eff_c1 + age_diff_2_minus_1)
        adj_ex_2 = adjust_spousal_benefit_for_claim_age(excess_2 / 12.0, claim_age=ent_age_2, fra=fra) * 12.0
        drc_offset_2 = max(0.0, float(own_benefit_2) - eff_pia_2)
        top_2 = max(0.0, adj_ex_2 - drc_offset_2)

    return top_1, top_2


def compute_real_pension_at_age(
    pension_annual: float,
    age: int,
    start_age: int,
    end_age: int,
    has_cola: bool = False,
    inflation_rate: float = 0.0,
    anchor_age: Optional[int] = None,
) -> float:
    """
    Evaluates real-dollar annual pension income at `age` inside `[start_age, end_age)`:
      - When `has_cola=True` (or `eff_anchor <= 0` / `inflation_rate <= 0`), returns constant real `pension_annual`.
      - When `has_cola=False` and `eff_anchor > 0` with `inflation_rate > 0`, applies
        `(1 + π)^(-max(0, age - eff_anchor))` purchasing-power decay anchored at
        `eff_anchor = max(start_age, anchor_age)` so already-in-pay retirees start at full entered `$ / yr` today.
    """
    amt = max(0.0, float(pension_annual))
    if amt <= 0.0 or not (int(start_age) <= int(age) < int(end_age)):
        return 0.0
    eff_inf = max(0.0, float(inflation_rate))
    eff_anchor = max(int(start_age), int(anchor_age)) if anchor_age is not None else int(start_age)
    if bool(has_cola) or eff_anchor <= 0 or eff_inf <= 0.0:
        return amt
    yrs_elapsed = max(0, int(age) - eff_anchor)
    return amt * ((1.0 + eff_inf) ** (-yrs_elapsed))


def calculate_payable_ss_with_earnings_test(
    annual_ss_benefit: float,
    age: int,
    claim_age: int,
    earned_income: float = 0.0,
    fra: int = SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
) -> float:
    """
    Computes payable annual Social Security under 42 U.S.C. §403(b) & (f):
      - Returns $0 before `max(claim_age, 62)`.
      - At or above FRA (`age >= 67`), zero earnings test applies (100% paid regardless of wages).
      - Below FRA (`62 <= age < 67`), $1 of benefits is withheld per $2 of earned wages above
        `SOCIAL_SECURITY_EARNINGS_TEST_EXEMPT_UNDER_FRA` ($24,480 in 2026).
    """
    if annual_ss_benefit <= 0.0 or age < max(int(claim_age), SOCIAL_SECURITY_EARLIEST_CLAIM_AGE):
        return 0.0
    if age >= fra or earned_income <= SOCIAL_SECURITY_EARNINGS_TEST_EXEMPT_UNDER_FRA:
        return float(annual_ss_benefit)
    withheld = 0.5 * (float(earned_income) - SOCIAL_SECURITY_EARNINGS_TEST_EXEMPT_UNDER_FRA)
    return max(0.0, float(annual_ss_benefit) - withheld)


def calculate_survivor_ss_benefit(
    survivor_own_benefit: float,
    survivor_age: int,
    survivor_claim_age: int,
    deceased_benefit: float,
    fra: int = SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
    widow_start_age: Optional[int] = None,
) -> float:
    """
    Computes surviving spouse's annual Social Security benefit under 42 U.S.C. §402(e)-(f) & §402(q)(1):
      - Survivor benefits begin no earlier than age 60 (`SOCIAL_SECURITY_SURVIVOR_EARLIEST_AGE`).
      - When `widow_start_age` is supplied on a multi-year trajectory, early survivor reduction at
        `eff_surv_claim_age = max(60, widow_start_age)` is permanently locked on the survivor record
        unless the survivor's own payable retirement benefit already meets/exceeds it pre-FRA (allowing
        an unreduced survivor switch at `survivor_age >= fra`).
    """
    eff_own_claim = max(int(survivor_claim_age), SOCIAL_SECURITY_EARLIEST_CLAIM_AGE)
    own_payable = float(survivor_own_benefit) if survivor_age >= eff_own_claim else 0.0
    if deceased_benefit <= 0.0 or survivor_age < SOCIAL_SECURITY_SURVIVOR_EARLIEST_AGE:
        return own_payable

    eff_surv_claim_age = (
        max(SOCIAL_SECURITY_SURVIVOR_EARLIEST_AGE, int(widow_start_age))
        if widow_start_age is not None
        else int(survivor_age)
    )
    if eff_surv_claim_age >= fra:
        surv_payable = float(deceased_benefit)
    else:
        span = max(1, fra - SOCIAL_SECURITY_SURVIVOR_EARLIEST_AGE)
        reduction = 0.285 * float(fra - eff_surv_claim_age) / float(span)
        surv_at_claim = float(deceased_benefit) * max(0.0, 1.0 - reduction)
        own_at_surv_claim = float(survivor_own_benefit) if eff_surv_claim_age >= eff_own_claim else 0.0
        if own_at_surv_claim >= surv_at_claim and survivor_age >= fra:
            surv_payable = float(deceased_benefit)
        else:
            surv_payable = surv_at_claim
    return max(own_payable, surv_payable)


# ---------------------------------------------------------------------------
# IRS Life Expectancy & Required Minimum Distribution (RMD) Tables
#
# CANONICAL REPOSITORY SOURCE OF TRUTH:
# This module is the sole authoritative home for all IRS statutory distribution tables
# (Uniform Lifetime Table III, Single Life Expectancy Table I, Notice 2022-6 Table 4 Mortality Rates)
# and SECURE 2.0 RMD start age and distribution period calculations across Ebenezer Money.
# All optimizers (dp_backward_optimizer), simulation engines (stochastic_tax_engine),
# calculators (SEPP, Roth, SWR), and analysis scripts import directly from here.
# ---------------------------------------------------------------------------

# IRS Uniform Lifetime Table III (Updated Table under SECURE 2.0 / Treas. Reg. § 1.401(a)(9)-9)
# Used for standard lifetime RMD calculations and allowable under IRS Notice 2022-6 for SEPP
RMD_FACTORS: Dict[int, float] = {
    72: 27.4, 73: 26.5, 74: 25.5, 75: 24.6, 76: 23.7, 77: 22.9,
    78: 22.0, 79: 21.1, 80: 20.2, 81: 19.4, 82: 18.5,
    83: 17.7, 84: 16.8, 85: 16.0, 86: 15.2, 87: 14.4,
    88: 13.7, 89: 12.9, 90: 12.2, 91: 11.5, 92: 10.8,
    93: 10.1, 94: 9.5, 95: 8.9, 96: 8.4, 97: 7.8,
    98: 7.3, 99: 6.8, 100: 6.4, 101: 6.0, 102: 5.6,
    103: 5.2, 104: 4.9, 105: 4.6, 106: 4.3, 107: 4.1,
    108: 3.9, 109: 3.7, 110: 3.5, 111: 3.4, 112: 3.3,
    113: 3.1, 114: 3.0, 115: 2.9, 116: 2.8, 117: 2.7,
    118: 2.5, 119: 2.3, 120: 2.0
}

# IRS Single Life Expectancy Table I (Treas. Reg. § 1.401(a)(9)-9(b), IRS Pub 590-B, 2022–2026)
# Primary actuarial table for Beneficiary (Inherited) IRA RMDs and Rule 72(t) SEPP
SINGLE_LIFE_EXPECTANCY: Dict[int, float] = {
    0: 84.6, 1: 83.7, 2: 82.8, 3: 81.8, 4: 80.8, 5: 79.8,
    6: 78.8, 7: 77.9, 8: 76.9, 9: 75.9, 10: 74.9, 11: 73.9,
    12: 72.9, 13: 71.9, 14: 70.9, 15: 69.9, 16: 69.0, 17: 68.0,
    18: 67.0, 19: 66.0, 20: 65.0, 21: 64.1, 22: 63.1,
    23: 62.1, 24: 61.1, 25: 60.2, 26: 59.2, 27: 58.2,
    28: 57.3, 29: 56.3, 30: 55.3, 31: 54.4, 32: 53.4,
    33: 52.5, 34: 51.5, 35: 50.5, 36: 49.6, 37: 48.6,
    38: 47.7, 39: 46.7, 40: 45.7, 41: 44.8, 42: 43.8,
    43: 42.9, 44: 41.9, 45: 41.0, 46: 40.0, 47: 39.0,
    48: 38.1, 49: 37.1, 50: 36.2, 51: 35.3, 52: 34.3,
    53: 33.4, 54: 32.5, 55: 31.6, 56: 30.6, 57: 29.7,
    58: 28.8, 59: 27.9, 60: 27.1, 61: 26.2, 62: 25.4,
    63: 24.5, 64: 23.7, 65: 22.9, 66: 22.1, 67: 21.2,
    68: 20.4, 69: 19.6, 70: 18.8, 71: 18.0, 72: 17.2,
    73: 16.4, 74: 15.6, 75: 14.8, 76: 14.1, 77: 13.3,
    78: 12.6, 79: 11.9, 80: 11.2, 81: 10.5, 82: 9.9,
    83: 9.3, 84: 8.7, 85: 8.1, 86: 7.6, 87: 7.1,
    88: 6.6, 89: 6.1, 90: 5.7, 91: 5.3, 92: 4.9,
    93: 4.6, 94: 4.3, 95: 4.0, 96: 3.7, 97: 3.4,
    98: 3.2, 99: 3.0, 100: 2.8, 101: 2.6, 102: 2.5,
    103: 2.3, 104: 2.2, 105: 2.1, 106: 2.1, 107: 2.1,
    108: 2.0, 109: 2.0, 110: 2.0, 111: 2.0, 112: 2.0,
    113: 1.9, 114: 1.9, 115: 1.8, 116: 1.8, 117: 1.6,
    118: 1.4, 119: 1.1, 120: 1.0
}

# IRS Uniform Lifetime Table (Ages 18-71 extensions for SEPP Notice 2022-6)
UNIFORM_LIFETIME_SEPP: Dict[int, float] = {
    18: 79.2, 19: 78.2, 20: 77.2, 21: 76.3, 22: 75.3,
    23: 74.3, 24: 73.3, 25: 72.4, 26: 71.4, 27: 70.4,
    28: 69.5, 29: 68.5, 30: 67.7, 31: 66.7, 32: 65.7,
    33: 64.8, 34: 63.8, 35: 62.9, 36: 61.9, 37: 61.0,
    38: 60.0, 39: 59.1, 40: 58.1, 41: 57.2, 42: 56.2,
    43: 55.3, 44: 54.3, 45: 53.3, 46: 52.4, 47: 51.4,
    48: 50.4, 49: 49.5, 50: 48.5, 51: 47.5, 52: 46.6,
    53: 45.6, 54: 44.6, 55: 43.6, 56: 42.6, 57: 41.7,
    58: 40.7, 59: 39.7, 60: 38.8, 61: 37.8, 62: 36.9,
    63: 35.9, 64: 35.0, 65: 34.2, 66: 33.2, 67: 32.3,
    68: 31.3, 69: 30.3, 70: 29.4, 71: 28.4
}
UNIFORM_LIFETIME_TABLE: Dict[int, float] = {**UNIFORM_LIFETIME_SEPP, **RMD_FACTORS}

# IRS Table 4 Mortality Rates (Treas. Reg. § 1.401(a)(9)-9(e) / Notice 2022-6)
# Probability of death (qx) for ages 0 through 120 used for the Fixed Annuitization Method.
IRS_TABLE_4_MORTALITY_RATES: Dict[int, float] = {
    0: 0.001762, 1: 0.000441, 2: 0.000292, 3: 0.000232, 4: 0.000177,
    5: 0.000161, 6: 0.000153, 7: 0.000145, 8: 0.000132, 9: 0.000127,
    10: 0.000128, 11: 0.000135, 12: 0.000146, 13: 0.000164, 14: 0.000192,
    15: 0.000223, 16: 0.000253, 17: 0.000276, 18: 0.000293, 19: 0.000304,
    20: 0.000313, 21: 0.000343, 22: 0.000377, 23: 0.000421, 24: 0.000466,
    25: 0.000520, 26: 0.000581, 27: 0.000630, 28: 0.000677, 29: 0.000720,
    30: 0.000763, 31: 0.000799, 32: 0.000824, 33: 0.000833, 34: 0.000830,
    35: 0.000823, 36: 0.000819, 37: 0.000824, 38: 0.000836, 39: 0.000853,
    40: 0.000879, 41: 0.000909, 42: 0.000945, 43: 0.000980, 44: 0.001019,
    45: 0.001065, 46: 0.001132, 47: 0.001225, 48: 0.001345, 49: 0.001485,
    50: 0.001656, 51: 0.001874, 52: 0.002121, 53: 0.002397, 54: 0.002701,
    55: 0.003032, 56: 0.003390, 57: 0.003774, 58: 0.004181, 59: 0.004613,
    60: 0.005071, 61: 0.005554, 62: 0.006071, 63: 0.006624, 64: 0.007225,
    65: 0.007884, 66: 0.008238, 67: 0.008659, 68: 0.009163, 69: 0.009767,
    70: 0.010491, 71: 0.011358, 72: 0.012385, 73: 0.013598, 74: 0.015014,
    75: 0.016670, 76: 0.018587, 77: 0.020815, 78: 0.023391, 79: 0.026387,
    80: 0.029850, 81: 0.033883, 82: 0.038544, 83: 0.043880, 84: 0.049956,
    85: 0.056799, 86: 0.064436, 87: 0.072882, 88: 0.082137, 89: 0.092172,
    90: 0.102919, 91: 0.114344, 92: 0.126605, 93: 0.139936, 94: 0.154844,
    95: 0.171902, 96: 0.187210, 97: 0.204659, 98: 0.222921, 99: 0.241884,
    100: 0.261476, 101: 0.281536, 102: 0.301847, 103: 0.322371, 104: 0.342940,
    105: 0.361261, 106: 0.372886, 107: 0.381098, 108: 0.383358, 109: 0.385709,
    110: 0.388092, 111: 0.390353, 112: 0.392822, 113: 0.395188, 114: 0.397567,
    115: 0.400000, 116: 0.400000, 117: 0.400000, 118: 0.400000, 119: 0.400000,
    120: 0.400000,
}


def calculate_annuitization_factor(age: int, interest_rate: float) -> float:
    """
    Computes the statutory annuity factor under IRS Notice 2022-6 / Treas. Reg. § 1.401(a)(9)-9(e) Table 4.
    Represents the present value factor of an annuity of $1.00 per year payable at the end of each year
    the taxpayer is still alive.

    Verified against IRS official guidance (e.g. Age 50 at 4.0% yields factor 18.1568).
    """
    if age < 0:
        raise ValueError(f"Age must be non-negative, got {age}.")
    if interest_rate <= 0.0:
        raise ValueError(f"Interest rate must be positive, got {interest_rate}.")
    eff_age = min(120, age)
    max_age = max(IRS_TABLE_4_MORTALITY_RATES.keys())
    pv = 0.0
    prob_surviving = 1.0
    for t in range(1, max_age - eff_age + 2):
        curr_age = eff_age + t - 1
        q = IRS_TABLE_4_MORTALITY_RATES.get(curr_age, 1.0)
        prob_surviving *= (1.0 - q)
        if prob_surviving <= 0.0:
            break
        pv += prob_surviving / ((1.0 + interest_rate) ** t)
    return pv


def get_single_life_expectancy(age: int) -> float:
    """Returns the IRS Single Life Expectancy factor (Pub 590-B Table I, ages 0..120)."""
    if isinstance(age, bool) or not isinstance(age, numbers.Integral) or int(age) < 0:
        raise ValueError(f"Age must be a non-negative integer, got {age!r}.")
    age_int = int(age)
    if age_int in SINGLE_LIFE_EXPECTANCY:
        return SINGLE_LIFE_EXPECTANCY[age_int]
    return 1.0


def calculate_beneficiary_rmd_divisor(
    rule: str,
    tax_year: int,
    beneficiary_birth_year: int,
    death_year: Optional[int],
    final_year: Optional[int],
    *,
    recalc_spouse: bool = False,
    initial_divisor_override: Optional[float] = None,
) -> Optional[float]:
    """
    Returns the IRS Pub 590-B Table I Single Life divisor for a Beneficiary (Inherited) IRA
    in `tax_year`, `1.0` in or after `final_year` (100% mandatory liquidation), or `None` when
    no mandatory RMD applies in `tax_year` (e.g., year of death or years 1-9 of `ten_year_no_annual`).
    """
    if isinstance(tax_year, bool) or not isinstance(tax_year, numbers.Integral):
        raise ValueError(f"tax_year must be an integer; got {tax_year!r}.")
    if isinstance(beneficiary_birth_year, bool) or not isinstance(
        beneficiary_birth_year, numbers.Integral
    ):
        raise ValueError(f"beneficiary_birth_year must be an integer; got {beneficiary_birth_year!r}.")
    yr = int(tax_year)
    by = int(beneficiary_birth_year)

    norm_rule = str(rule or "").strip().lower()
    if norm_rule not in VALID_BENEFICIARY_RULES:
        raise ValueError(f"Invalid beneficiary distribution rule: {rule!r}.")
    if norm_rule == BENEFICIARY_RULE_NONE:
        return None

    if initial_divisor_override is not None:
        if isinstance(initial_divisor_override, bool) or not isinstance(
            initial_divisor_override, numbers.Real
        ):
            raise ValueError(
                f"initial_divisor_override must be a finite number >= 1.0; got {initial_divisor_override!r}."
            )
        init_ov = float(initial_divisor_override)
        if not math.isfinite(init_ov) or init_ov < 1.0:
            raise ValueError(
                f"initial_divisor_override must be finite and >= 1.0; got {init_ov}."
            )
    else:
        init_ov = None

    if death_year is not None:
        if isinstance(death_year, bool) or not isinstance(death_year, numbers.Integral):
            raise ValueError(f"death_year must be an integer or None; got {death_year!r}.")
        dy = int(death_year)
        if yr <= dy:
            return None
    else:
        dy = None

    if final_year is not None:
        if isinstance(final_year, bool) or not isinstance(final_year, numbers.Integral):
            raise ValueError(f"final_year must be an integer or None; got {final_year!r}.")
        fy = int(final_year)
        if yr >= fy:
            return 1.0
    else:
        fy = None

    if norm_rule == BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL:
        return None

    if norm_rule != BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD and recalc_spouse:
        return get_single_life_expectancy(max(0, yr - by))
    if dy is None:
        req_label = (
            "ten_year_annual_rmd"
            if norm_rule == BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD
            else "non-recalculating lifetime_stretch"
        )
        raise ValueError(f"death_year is required for {req_label}.")
    first_dist_yr = dy + 1
    init_div = (
        init_ov
        if init_ov is not None
        else get_single_life_expectancy(max(0, first_dist_yr - by))
    )
    elapsed = max(0, yr - first_dist_yr)
    return round(max(1.0, init_div - float(elapsed)), 4)


def _build_joint_life_table_ii() -> np.ndarray:
    """
    Precompiles the 121 × 121 IRS Joint and Last Survivor Table II (Treas. Reg. §1.401(a)(9)-9(d),
    85 FR 72472) from `IRS_TABLE_4_MORTALITY_RATES` using the 12-month Woolhouse formula
    `round(11/24 + Σ_{t=1..121} (1 - (1 - _t p_x)(1 - _t p_y)), 1)` with the statutory age-120
    terminal boundary (`q_120 = 1.0`) and `2.0` distribution floor for ages `>= 72`.
    """
    t_px = np.zeros((121, 122), dtype=np.float64)
    for age_x in range(121):
        p_surv = 1.0
        for step_t in range(1, 122):
            curr_age = age_x + step_t - 1
            q_val = 1.0 if curr_age >= 120 else IRS_TABLE_4_MORTALITY_RATES[curr_age]
            p_surv *= 1.0 - q_val
            t_px[age_x, step_t] = p_surv
    death_cum = 1.0 - t_px[:, 1:]
    raw_expectancy = (11.0 / 24.0) + (121.0 - (death_cum @ death_cum.T))
    ages = np.arange(121, dtype=np.int32)
    floors = np.where(np.maximum(ages[:, None], ages[None, :]) >= 72, 2.0, 1.0)
    table = np.maximum(floors, np.round(raw_expectancy, 1))
    for age_chk in range(72, 121):
        if abs(float(table[age_chk, age_chk - 10]) - RMD_FACTORS[age_chk]) > 1e-9:
            raise RuntimeError(
                f"IRS Table II / Table III mismatch at age {age_chk}: "
                f"{table[age_chk, age_chk - 10]} != {RMD_FACTORS[age_chk]}."
            )
    return table


JOINT_LIFE_TABLE_II: np.ndarray = _build_joint_life_table_ii()


def get_rmd_factor(age: int) -> float:
    """Returns the IRS Uniform Lifetime Table III distribution period for RMD calculations."""
    factor = RMD_FACTORS.get(age)
    if factor is not None:
        return factor
    if age > 120:
        return 2.0
    raise ValueError(f"RMD factor not found for age {age}")


def get_joint_life_rmd_factor(
    owner_age: int,
    spouse_age: Optional[int] = None,
    is_mfj: bool = True,
) -> float:
    """
    Returns the statutory RMD distribution period under Treas. Reg. §1.401(a)(9)-9:
      - Uses IRS Joint and Last Survivor Table II when `is_mfj=True`, `spouse_age is not None`,
        and `owner_age - spouse_age > 10` (sole-beneficiary spouse more than 10 years younger).
      - Falls back to IRS Uniform Lifetime Table III (`get_rmd_factor`) otherwise.
    """
    if owner_age is None or isinstance(owner_age, bool) or not isinstance(owner_age, numbers.Integral):
        raise ValueError(f"owner_age must be an integer >= 72; got {owner_age!r}.")
    o_age = int(owner_age)
    if o_age < 72:
        raise ValueError(f"owner_age must be >= 72 for RMD distribution period lookup; got {o_age}.")
    if spouse_age is not None:
        if isinstance(spouse_age, bool) or not isinstance(spouse_age, numbers.Integral):
            raise ValueError(f"spouse_age must be a non-negative integer or None; got {spouse_age!r}.")
        s_age = int(spouse_age)
        if s_age < 0:
            raise ValueError(f"spouse_age must be >= 0; got {s_age}.")
    else:
        s_age = None
    if not isinstance(is_mfj, bool):
        raise ValueError(f"is_mfj must be a bool; got {is_mfj!r}.")

    if is_mfj and s_age is not None and (o_age - s_age) > 10:
        return max(2.0, float(JOINT_LIFE_TABLE_II[min(120, o_age), min(120, s_age)]))
    return get_rmd_factor(o_age)


def get_rmd_start_age(birth_year: int) -> int:
    """
    Returns statutory Required Minimum Distribution (RMD) start age (SECURE Act / SECURE 2.0):
    age 72 for births through 1950, age 73 for births 1951-1959, age 75 for births 1960+.
    (Births before mid-1949 began at 70½, but IRS Uniform Lifetime Table III factors start at 72.)
    """
    if birth_year >= 1960:
        return 75
    if birth_year >= 1951:
        return 73
    return 72


# ---------------------------------------------------------------------------
# Roth Valuation & Purchasing Power Functions
# ---------------------------------------------------------------------------

# Single shared heir tax rate on Traditional balances left at the end of the plan.
# Every terminal-value comparison (DP, naive baseline, Monte Carlo, Ebenezer Money) uses this
# default unless the user supplies `legacy_tax_rate`.
DEFAULT_LEGACY_TAX_RATE: float = 0.24
FEDERAL_ESTATE_TAX_RATE: float = 0.40
FEDERAL_ESTATE_EXEMPTION_SINGLE_2026: float = 15_000_000.0
FEDERAL_ESTATE_EXEMPTION_MFJ_2026: float = 30_000_000.0

_SINGLE_HEIR_RATES_NP: np.ndarray = np.array([r for r, _ in FEDERAL_INCOME_BRACKETS[FILING_STATUS_SINGLE]], dtype=np.float64)
_SINGLE_HEIR_LOWS_NP: np.ndarray = np.array([0.0] + [lim for _, lim in FEDERAL_INCOME_BRACKETS[FILING_STATUS_SINGLE][:-1]], dtype=np.float64)
_SINGLE_HEIR_HIGHS_NP: np.ndarray = np.array([lim for _, lim in FEDERAL_INCOME_BRACKETS[FILING_STATUS_SINGLE]], dtype=np.float64)


def _validate_heir_tax_inputs(trad_bal: Any, legacy_tax_rate: Any) -> Tuple[np.ndarray, np.ndarray, bool]:
    if isinstance(trad_bal, bool):
        raise ValueError(f"trad_bal must be numeric; got {trad_bal!r}.")
    if isinstance(legacy_tax_rate, bool):
        raise ValueError(f"legacy_tax_rate must be numeric in [0.0, 1.0]; got {legacy_tax_rate!r}.")
    t_chk = np.asarray(trad_bal, dtype=np.float64)
    if not np.all(np.isfinite(t_chk)):
        raise ValueError(f"trad_bal must be finite; got {trad_bal!r}.")
    leg_chk = np.asarray(legacy_tax_rate, dtype=np.float64)
    if not np.all(np.isfinite(leg_chk)) or not np.all(leg_chk >= 0.0) or not np.all(leg_chk <= 1.0):
        raise ValueError(f"legacy_tax_rate must be in [0.0, 1.0]; got {legacy_tax_rate!r}.")
    is_arr = isinstance(trad_bal, np.ndarray) or isinstance(legacy_tax_rate, np.ndarray)
    return t_chk, leg_chk, is_arr


def calculate_progressive_heir_trad_tax(trad_bal: Any, legacy_tax_rate: Any) -> Any:
    """
    Evaluates the 10-year SECURE 2.0 progressive heir ordinary-income tax on `trad_bal`
    starting at first-dollar marginal rate `legacy_tax_rate` (`t_0 in [0.0, 1.0]`):
      - `t_0 <= 0.0`: `$0.0` everywhere.
      - `t_0 >= 0.37`: flat `t_0 * max(0.0, trad_bal)` (including `0.99` Roth-bequest penalty).
      - `0.0 < t_0 < 0.37`: maps `t_0` continuously onto 2026 Single taxable income `y_anchor(t_0)`,
        integrates `d_yr = max(0.0, trad_bal) / 10.0` above `y_anchor(t_0)` at `max(t_0, r_slice)`,
        and multiplies by `10.0`. Polymorphic over scalar `float` and `np.ndarray`.
    """
    t_chk, leg_chk, is_arr = _validate_heir_tax_inputs(trad_bal, legacy_tax_rate)
    if not is_arr:
        t_pos, t0 = max(0.0, float(t_chk)), float(leg_chk)
        if t0 <= 0.0 or t_pos <= 0.0:
            return 0.0
        if t0 >= 0.37:
            return float(t0 * t_pos)
        y_anc = float(np.interp(t0, _SINGLE_HEIR_RATES_NP, _SINGLE_HEIR_LOWS_NP))
        y_top = y_anc + t_pos * 0.1
        yr_tax = 0.0
        for r_s, lo_s, hi_s in zip(_SINGLE_HEIR_RATES_NP, _SINGLE_HEIR_LOWS_NP, _SINGLE_HEIR_HIGHS_NP):
            if y_top <= float(lo_s):
                break
            if float(hi_s) <= y_anc:
                continue
            yr_tax += (min(y_top, float(hi_s)) - max(y_anc, float(lo_s))) * max(t0, float(r_s))
        return float(yr_tax * 10.0)

    t_b, leg_b = np.broadcast_arrays(np.maximum(0.0, t_chk), leg_chk)
    out = np.zeros(t_b.shape, dtype=np.float64)
    flat_hi = (leg_b >= 0.37) & (t_b > 0.0)
    if np.any(flat_hi):
        out[flat_hi] = leg_b[flat_hi] * t_b[flat_hi]
    mid = (leg_b > 0.0) & (leg_b < 0.37) & (t_b > 0.0)
    if np.any(mid):
        t0_m = leg_b[mid]
        y_anc_m = np.interp(t0_m, _SINGLE_HEIR_RATES_NP, _SINGLE_HEIR_LOWS_NP)
        y_top_m = y_anc_m + t_b[mid] * 0.1
        yr_tax_m = np.zeros_like(t0_m)
        for r_s, lo_s, hi_s in zip(_SINGLE_HEIR_RATES_NP, _SINGLE_HEIR_LOWS_NP, _SINGLE_HEIR_HIGHS_NP):
            span = np.maximum(0.0, np.minimum(y_top_m, float(hi_s)) - np.maximum(y_anc_m, float(lo_s)))
            yr_tax_m += span * np.maximum(t0_m, float(r_s))
        out[mid] = yr_tax_m * 10.0
    return out


def progressive_heir_marginal_tax_rate(trad_bal: Any, legacy_tax_rate: Any) -> Any:
    """Right-hand marginal tax rate `d(Tax_10yr)/d(trad_bal)` of `calculate_progressive_heir_trad_tax`."""
    t_chk, leg_chk, is_arr = _validate_heir_tax_inputs(trad_bal, legacy_tax_rate)
    if not is_arr:
        t0 = float(leg_chk)
        if t0 <= 0.0:
            return 0.0
        if t0 >= 0.37:
            return t0
        y_top = float(np.interp(t0, _SINGLE_HEIR_RATES_NP, _SINGLE_HEIR_LOWS_NP)) + max(0.0, float(t_chk)) * 0.1
        idx = int(np.searchsorted(_SINGLE_HEIR_HIGHS_NP[:-1], y_top, side="right"))
        return float(max(t0, float(_SINGLE_HEIR_RATES_NP[idx])))

    t_b, leg_b = np.broadcast_arrays(np.maximum(0.0, t_chk), leg_chk)
    out = np.where(leg_b <= 0.0, 0.0, leg_b).astype(np.float64)
    mid = (leg_b > 0.0) & (leg_b < 0.37)
    if np.any(mid):
        t0_m = leg_b[mid]
        y_top_m = np.interp(t0_m, _SINGLE_HEIR_RATES_NP, _SINGLE_HEIR_LOWS_NP) + t_b[mid] * 0.1
        idx_m = np.searchsorted(_SINGLE_HEIR_HIGHS_NP[:-1], y_top_m, side="right")
        out[mid] = np.maximum(t0_m, _SINGLE_HEIR_RATES_NP[idx_m])
    return out


def _resolve_estate_exemption(
    filing_status: str, is_mfj: Optional[bool], estate_exemption: Optional[float], include_estate_tax: Optional[bool],
) -> float:
    if is_mfj is not None and not isinstance(is_mfj, bool):
        raise ValueError(f"is_mfj must be a bool or None; got {is_mfj!r}.")
    if include_estate_tax is not None and not isinstance(include_estate_tax, bool):
        raise ValueError(f"include_estate_tax must be a bool or None; got {include_estate_tax!r}.")
    if estate_exemption is not None:
        if isinstance(estate_exemption, bool) or not isinstance(estate_exemption, numbers.Real):
            raise ValueError(f"estate_exemption must be a finite real number >= 0.0; got {estate_exemption!r}.")
        ex_f = float(estate_exemption)
        if not math.isfinite(ex_f) or ex_f < 0.0:
            raise ValueError(f"estate_exemption must be finite and >= 0.0; got {ex_f}.")
        return ex_f
    eff_is_mfj = is_mfj if is_mfj is not None else (normalize_filing_status(filing_status) == FILING_STATUS_MARRIED_JOINT)
    return FEDERAL_ESTATE_EXEMPTION_MFJ_2026 if eff_is_mfj else FEDERAL_ESTATE_EXEMPTION_SINGLE_2026


def calculate_terminal_deferred_trad_tax(
    trad_bal: float, gross_estate: float, legacy_tax_rate: float, filing_status: str = FILING_STATUS_SINGLE,
    *, is_mfj: Optional[bool] = None, estate_exemption: Optional[float] = None,
    include_estate_tax: Optional[bool] = None, progressive_heir_tax: bool = True,
) -> float:
    """Deferred heir ordinary-income tax on ending Traditional principal net of IRC §691(c) IRD relief."""
    if not isinstance(progressive_heir_tax, bool):
        raise ValueError(f"progressive_heir_tax must be a bool; got {progressive_heir_tax!r}.")
    if isinstance(gross_estate, bool) or not isinstance(gross_estate, numbers.Real) or not math.isfinite(float(gross_estate)):
        raise ValueError(f"gross_estate must be a finite real number; got {gross_estate!r}.")
    t_chk, leg_chk, _ = _validate_heir_tax_inputs(trad_bal, legacy_tax_rate)
    ex_f = _resolve_estate_exemption(filing_status, is_mfj, estate_exemption, include_estate_tax)
    t_f, leg_f = float(t_chk), float(leg_chk)
    excess = max(0.0, float(gross_estate) - ex_f) if ((include_estate_tax is True) or (include_estate_tax is None and leg_f > 0.0)) else 0.0
    d_ird = FEDERAL_ESTATE_TAX_RATE * min(excess, max(0.0, t_f)) if excess > 0.0 else 0.0
    t_ird = max(0.0, max(0.0, t_f) - d_ird)
    return float(calculate_progressive_heir_trad_tax(t_ird, leg_f)) if progressive_heir_tax else float((t_f - d_ird) * leg_f if t_f < 0.0 else t_ird * leg_f)


def terminal_after_tax_value(
    trad_bal: Any, roth_bal: Any, taxable_bal: Any, legacy_tax_rate: Any, roth_heir_factor: Any,
    filing_status: str = FILING_STATUS_SINGLE, *, is_mfj: Optional[bool] = None,
    estate_exemption: Optional[float] = None, include_estate_tax: Optional[bool] = None,
    progressive_heir_tax: bool = True,
) -> Any:
    """
    Canonical after-tax terminal value shared by the Bellman DP, naive baseline, Monte Carlo cone,
    and Ebenezer Money: deducts IRC §691(c) estate-tax IRD relief `D_ird = 0.40 * min(E, max(0, T))`
    from taxable Traditional principal `T_taxable_ird` before evaluating 10-year progressive heir tax
    (or flat `T_taxable_ird * legacy_tax_rate` when `progressive_heir_tax=False`), returning
    `(trad_bal - trad_tax) + roth_bal * roth_heir_factor + taxable_bal - 0.40 * E`.
    """
    if not isinstance(progressive_heir_tax, bool):
        raise ValueError(f"progressive_heir_tax must be a bool; got {progressive_heir_tax!r}.")
    t_chk, leg_chk, _ = _validate_heir_tax_inputs(trad_bal, legacy_tax_rate)
    ex_f = _resolve_estate_exemption(filing_status, is_mfj, estate_exemption, include_estate_tax)

    is_arr = any(isinstance(x, np.ndarray) for x in (trad_bal, roth_bal, taxable_bal, legacy_tax_rate, roth_heir_factor))
    if not is_arr:
        t_f, r_f, c_f, leg_f, rhf_f = float(t_chk), float(roth_bal), float(taxable_bal), float(leg_chk), float(roth_heir_factor)
        gross_f = t_f + r_f + c_f
        apply_est = (include_estate_tax is True) or (include_estate_tax is None and leg_f > 0.0)
        estate_tax = FEDERAL_ESTATE_TAX_RATE * max(0.0, gross_f - ex_f) if apply_est else 0.0
        trad_tax = calculate_terminal_deferred_trad_tax(
            t_f, gross_f, leg_f, is_mfj=is_mfj, estate_exemption=ex_f,
            include_estate_tax=include_estate_tax, progressive_heir_tax=progressive_heir_tax,
        )
        return float((t_f - trad_tax) + r_f * rhf_f + c_f - estate_tax)

    t_b, r_b, c_b, leg_b, rhf_b = np.broadcast_arrays(
        np.asarray(trad_bal, dtype=np.float64), np.asarray(roth_bal, dtype=np.float64),
        np.asarray(taxable_bal, dtype=np.float64), leg_chk, np.asarray(roth_heir_factor, dtype=np.float64),
    )
    if include_estate_tax is False or (include_estate_tax is None and not np.any(leg_b > 0.0)):
        estate_tax_arr = np.zeros_like(t_b)
        d_ird_arr = np.zeros_like(t_b)
    else:
        raw_ex = np.maximum(0.0, (t_b + r_b + c_b) - ex_f)
        if include_estate_tax is None:
            raw_ex = np.where(leg_b > 0.0, raw_ex, 0.0)
        estate_tax_arr = FEDERAL_ESTATE_TAX_RATE * raw_ex
        d_ird_arr = FEDERAL_ESTATE_TAX_RATE * np.minimum(raw_ex, np.maximum(0.0, t_b))
    t_ird_arr = np.maximum(0.0, np.maximum(0.0, t_b) - d_ird_arr)
    trad_tax_arr = (
        calculate_progressive_heir_trad_tax(t_ird_arr, leg_b)
        if progressive_heir_tax
        else np.where(t_b < 0.0, (t_b - d_ird_arr) * leg_b, t_ird_arr * leg_b)
    )
    return np.asarray((t_b - trad_tax_arr) + r_b * rhf_b + c_b - estate_tax_arr, dtype=np.float64)


def roth_inheritance_value_factor(real_return, tax_rate, years: int = 10):
    """
    Value multiplier of a Roth balance versus the same balance held in a taxable account
    after the SECURE 2.0 10-year post-death distribution window:
        (1 + r)^N / (1 + r · (1 - t))^N
    Accepts scalars or numpy arrays (per-path effective tax rates). Real returns are floored
    at -90% and the denominator at 0.01 so degenerate inputs stay finite.
    """
    if not isinstance(years, np.ndarray) and years <= 0:
        if isinstance(real_return, np.ndarray) or isinstance(tax_rate, np.ndarray):
            b_ret, _ = np.broadcast_arrays(
                np.asarray(real_return, dtype=np.float64),
                np.asarray(tax_rate, dtype=np.float64),
            )
            return np.ones_like(b_ret, dtype=np.float64)
        return 1.0
    safe_return = np.maximum(-0.90, real_return)
    denom = np.maximum(0.01, 1.0 + safe_return * (1.0 - tax_rate))
    return ((1.0 + safe_return) ** years) / (denom ** years)


# ---------------------------------------------------------------------------
# Rule 72(t) / Substantially Equal Periodic Payments (SEPP) Engine
# ---------------------------------------------------------------------------

# Statutory cap safe harbor under IRS Notice 2022-6
# Taxpayers may select any rate not more than the greater of 5.0% or 120% of the mid-term AFR.
# Notice 2022-6 ensures the allowable cap is at least 5.0%, but does not require a minimum rate.
SEPP_STATUTORY_SAFE_HARBOR_CAP_RATE: float = 0.05  # 5.0% guaranteed statutory cap floor


def calculate_sepp_safe_harbor_limit(balance: float, age: int) -> float:
    """
    Annual Rule 72(t) fixed-amortization distribution at the statutory 5.0% safe-harbor cap rate
    over the IRS Single Life Expectancy factor (Table I). Returns 0.0 for non-positive balances.
    """
    if balance <= 0.0:
        return 0.0
    life_exp = get_single_life_expectancy(age)
    rate = SEPP_STATUTORY_SAFE_HARBOR_CAP_RATE
    return balance * (rate / (1.0 - (1.0 + rate) ** (-life_exp)))


@dataclass(frozen=True)
class OwnerSeppSchedule:
    """Immutable per-owner Rule 72(t) fixed-amortization SEPP schedule and IRC §72(t)(4) state."""
    start_age: int
    annual_amount: float
    prior_exempt_total: float = 0.0
    busted: bool = False

    @property
    def lock_in_end_age(self) -> float:
        """IRC §72(t)(4) requires continuing for the longer of 5 full years or until age 59½."""
        return max(float(self.start_age) + 5.0, 59.5)

    def is_in_lock_in(self, owner_age: int) -> bool:
        """True while un-busted, positive, and owner has not yet satisfied `max(start_age + 5, 59.5)`."""
        return (not self.busted) and self.annual_amount > 0.0 and float(owner_age) < self.lock_in_end_age

    def required_distribution(
        self,
        owner_age: int,
        avail_after_rmd: float,
        ytd_withdrawn: float = 0.0,
    ) -> float:
        """Mandatory remaining annual distribution from this owner's Traditional IRA (capped at available balance)."""
        if not self.is_in_lock_in(owner_age) or avail_after_rmd <= 0.0:
            return 0.0
        rem_target = max(0.0, self.annual_amount - max(0.0, float(ytd_withdrawn)))
        return min(max(0.0, avail_after_rmd), rem_target)


def build_owner_sepp_schedule(
    owner_trad_bal: float,
    owner_age: int,
    enable_sepp: bool,
) -> Optional[OwnerSeppSchedule]:
    """
    Builds a fixed-amortization Rule 72(t) SEPP schedule for one IRA owner when `enable_sepp`
    is True, `owner_age < 60` (< 59½ on the integer-age grid), and `owner_trad_bal > 0`.
    """
    if not enable_sepp or int(owner_age) >= ROTH_PENALTY_FREE_AGE or owner_trad_bal <= 0.0:
        return None
    amt = calculate_sepp_safe_harbor_limit(owner_trad_bal, int(owner_age))
    if amt <= 0.0:
        return None
    return OwnerSeppSchedule(start_age=int(owner_age), annual_amount=float(amt))


def build_owner_sepp_schedules(
    trad_primary_bal: float,
    primary_age: int,
    trad_younger_bal: float,
    spouse_age: Optional[int],
    enable_sepp: bool,
    primary_is_retired: bool = True,
    spouse_is_retired: bool = True,
) -> Tuple[Optional[OwnerSeppSchedule], Optional[OwnerSeppSchedule]]:
    """
    Constructs independent per-owner Rule 72(t) SEPP schedules for Person 1 and Person 2.
    Never pools balances across spouses and never gates Person 2's schedule on Person 1's age.
    """
    prim_sched = (
        build_owner_sepp_schedule(trad_primary_bal, int(primary_age), enable_sepp)
        if primary_is_retired
        else None
    )
    sp_sched = (
        build_owner_sepp_schedule(trad_younger_bal, int(spouse_age), enable_sepp)
        if (spouse_age is not None and spouse_is_retired)
        else None
    )
    return prim_sched, sp_sched


def evaluate_owner_sepp_step(
    schedule: Optional[OwnerSeppSchedule],
    owner_age: int,
    owner_voluntary_trad_draw: float,
    owner_conversion: float = 0.0,
    owner_avail_after_rmd: Optional[float] = None,
    owner_sepp_ytd: float = 0.0,
    owner_qcd_outflow: float = 0.0,
) -> Tuple[float, Optional[OwnerSeppSchedule]]:
    """
    Evaluates one owner's IRC §72(t) 10% early-withdrawal tax and §72(t)(4) modification recapture,
    returning `(owner_penalty, next_year_schedule)`.
    """
    draw = max(0.0, float(owner_voluntary_trad_draw))
    conv = max(0.0, float(owner_conversion))
    ytd_sepp = max(0.0, float(owner_sepp_ytd))
    qcd_out = max(0.0, float(owner_qcd_outflow))
    age_i = int(owner_age)
    tol = 1e-4

    if schedule is None or schedule.busted:
        pen = (0.10 * draw) if age_i < ROTH_PENALTY_FREE_AGE else 0.0
        return pen, schedule

    if not schedule.is_in_lock_in(age_i):
        # Lock-in satisfied (necessarily age >= 60 because lock_in_end_age >= 59.5).
        pen = (0.10 * draw) if age_i < ROTH_PENALTY_FREE_AGE else 0.0
        return pen, schedule

    avail = (
        schedule.annual_amount
        if owner_avail_after_rmd is None
        else (max(0.0, float(owner_avail_after_rmd)) + ytd_sepp)
    )
    req = min(avail, schedule.annual_amount)
    acct_outflow = draw + ytd_sepp + qcd_out

    under_drawn = (acct_outflow + tol) < req
    over_drawn = acct_outflow > (schedule.annual_amount + tol)
    converted_during_sepp = conv > tol

    if under_drawn or over_drawn or converted_during_sepp:
        # IRC §72(t)(4)(A): modification recaptures 10% on all prior exempted pre-59½ SEPP draws
        # plus 10% on the current year's pre-60 Traditional withdrawal.
        recapture = 0.10 * schedule.prior_exempt_total
        curr_pen = (0.10 * (draw + ytd_sepp)) if age_i < ROTH_PENALTY_FREE_AGE else 0.0
        busted_sched = OwnerSeppSchedule(
            start_age=schedule.start_age,
            annual_amount=schedule.annual_amount,
            prior_exempt_total=schedule.prior_exempt_total,
            busted=True,
        )
        return recapture + curr_pen, busted_sched

    added_exempt = (draw + ytd_sepp) if age_i < ROTH_PENALTY_FREE_AGE else 0.0
    next_sched = OwnerSeppSchedule(
        start_age=schedule.start_age,
        annual_amount=schedule.annual_amount,
        prior_exempt_total=schedule.prior_exempt_total + added_exempt,
        busted=False,
    )
    return 0.0, next_sched


def calculate_sepp_schedule(
    balance: float,
    age: int,
    interest_rate: float = 0.05,
    table_name: str = "single_life",
    target_annual_distribution: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Calculates IRS Rule 72(t) / SEPP penalty-free early distributions under IRS Notice 2022-6.

    Parameters:
        balance: Total Traditional IRA / pre-tax balance ($).
        age: Current age of account owner (e.g. 45).
        interest_rate: Annual interest rate (decimal, e.g. 0.05 for 5.0%).
                       Under Notice 2022-6, permitted rate is up to the greater
                       of 5.0% or 120% of the federal mid-term rate. Taxpayers
                       may select any lower positive rate to reduce distributions.
        table_name: 'single_life' (IRS Table I, standard) or 'uniform_lifetime' (IRS Table III).
        target_annual_distribution: Optional target annual dollar distribution ($).
                                    When provided, computes the exact IRA balance required
                                    to split off into a separate account to produce this target.

    Returns:
        Dictionary containing annual/monthly payouts across all 3 statutory IRS methods
        (RMD, Fixed Amortization, Fixed Annuitization), lock-in timeline milestones,
        and reverse IRA split calculations.
    """
    if balance <= 0.0:
        raise ValueError(f"Balance must be positive, got {balance}.")
    if age < 18:
        raise ValueError(f"Age must be >= 18, got {age}.")
    if target_annual_distribution is not None and target_annual_distribution < 0.0:
        raise ValueError(f"Target annual distribution must be non-negative, got {target_annual_distribution}.")
    if interest_rate <= 0.0:
        raise ValueError(f"Interest rate must be positive, got {interest_rate}.")
    if interest_rate > 1.0:
        raise ValueError(
            f"Invalid interest_rate {interest_rate}: expected a decimal fraction (e.g. 0.05 for 5.0%), "
            f"not a whole percentage."
        )
    if interest_rate > 0.20:
        raise ValueError(
            f"Interest rate {interest_rate:.4f} exceeds realistic statutory bounds (maximum 0.20 / 20.0%)."
        )

    rate = interest_rate

    # 1. Resolve Life Expectancy Factor
    if table_name == "uniform_lifetime":
        factor = UNIFORM_LIFETIME_TABLE.get(age)
        if factor is not None:
            life_expectancy = factor
        elif age > 120:
            life_expectancy = 2.0
        else:
            raise ValueError(
                f"IRS Uniform Lifetime Table factor not found for age {age}. Must be between 18 and 120."
            )
        table_label = "IRS Uniform Lifetime Table (Table III)"
    else:
        life_expectancy = get_single_life_expectancy(age)
        table_label = "IRS Single Life Expectancy Table (Table I)"

    # 2. Method 1: Required Minimum Distribution (RMD) Method
    # Annual payment = Prior Year Dec 31 Balance / Life Expectancy factor
    rmd_annual = balance / life_expectancy
    rmd_monthly = rmd_annual / 12.0

    # 3. Method 2: Fixed Amortization Method
    # Amortization Annuity Factor: a_angle_n = (1 - (1 + r)^(-n)) / r
    # Annual Payment = Balance / a_angle_n = Balance * [r / (1 - (1 + r)^(-n))]
    annuity_factor_amort = (1.0 - ((1.0 + rate) ** (-life_expectancy))) / rate
    amort_annual = balance / annuity_factor_amort if annuity_factor_amort > 0 else rmd_annual
    amort_monthly = amort_annual / 12.0

    # 4. Method 3: Fixed Annuitization Method
    # Uses the actuarial annuity factor derived from Notice 2022-6 / Treas. Reg. § 1.401(a)(9)-9(e) Table 4.
    # Represents the present value of $1.00 per year payable at the end of each year the taxpayer is alive.
    # Incorporates mortality discounting, resulting in an annuity factor lower than amortization
    # (e.g. 18.1568 vs 18.9559 at age 50, 4%), yielding the highest statutory distribution.
    annuitization_factor = calculate_annuitization_factor(age, rate)
    annuit_annual = balance / annuitization_factor if annuitization_factor > 0 else rmd_annual
    annuit_monthly = annuit_annual / 12.0

    # 5. Lock-in Timeline & Duration Rules
    # Under IRC §72(t)(4), payments must continue without modification for the LONGER of:
    #   a) 5 full years from date of first distribution
    #   b) Until the date the taxpayer reaches age 59½
    years_to_59_half = max(0.0, 59.5 - float(age))
    lock_in_years = max(5.0, years_to_59_half)
    lock_in_end_age = float(age) + lock_in_years
    lock_in_reason = (
        f"Must continue until age 59½ ({years_to_59_half:.1f} yrs)"
        if years_to_59_half >= 5.0
        else f"Must continue for at least 5 full years (until age {lock_in_end_age:.1f})"
    )

    # 6. Reverse IRA Split Sizer
    # Calculates the exact account balance required to isolate into a separate IRA
    # to yield target_annual_distribution across each statutory method without over-withdrawing.
    split_info = None
    if target_annual_distribution is not None and target_annual_distribution > 0.0:
        target_amt = float(target_annual_distribution)
        required_balance_amort = target_amt * annuity_factor_amort
        required_balance_annuit = target_amt * annuitization_factor
        required_balance_rmd = target_amt * life_expectancy

        method_reqs = {
            "fixed_amortization": (required_balance_amort, amort_annual, annuity_factor_amort, "Method 1: Fixed Amortization"),
            "fixed_annuitization": (required_balance_annuit, annuit_annual, annuitization_factor, "Method 2: Fixed Annuitization"),
            "rmd": (required_balance_rmd, rmd_annual, life_expectancy, "Method 3: Required Minimum Distribution (RMD)"),
        }

        # Dynamically determine the lowest required split balance among feasible methods
        # (or overall lowest if none are feasible)
        feasible_reqs = [bal for bal, _, _, _ in method_reqs.values() if bal <= balance]
        min_split_balance = min(feasible_reqs) if feasible_reqs else min(bal for bal, _, _, _ in method_reqs.values())

        by_method = {}
        for m_key, (req_bal, payout, factor, base_label) in method_reqs.items():
            is_feasible = req_bal <= balance
            is_optimal = abs(req_bal - min_split_balance) < 1e-2
            label = f"{base_label} (Optimal / Lowest Split)" if is_optimal else base_label
            by_method[m_key] = {
                "method_label": label,
                "base_label": base_label,
                "required_split_balance": req_bal,
                "remaining_unrestricted_balance": max(0.0, balance - req_bal),
                "is_feasible": is_feasible,
                "is_optimal_split": is_optimal,
                "annuity_factor": factor,
                "annual_payout": payout,
            }

        split_info = {
            "target_annual_distribution": target_amt,
            "target_monthly_distribution": target_amt / 12.0,
            "required_split_balance_amortization": required_balance_amort,
            "required_split_balance_annuitization": required_balance_annuit,
            "required_split_balance_rmd": required_balance_rmd,
            "remaining_unrestricted_balance": max(0.0, balance - required_balance_amort),
            "is_feasible": required_balance_amort <= balance,
            "by_method": by_method,
        }

    # Determine the actual highest annual payout dynamically across all 3 methods
    max_annual_payout = max(amort_annual, annuit_annual, rmd_annual)

    return {
        "account_balance": balance,
        DecumulationKeys.AGE: age,
        "interest_rate_pct": rate * 100.0,
        "table_name": table_name,
        "table_label": table_label,
        "life_expectancy_factor": life_expectancy,
        "max_annual_payout": max_annual_payout,
        "methods": {
            "fixed_amortization": {
                "name": "Fixed Amortization Method",
                "annual_distribution": amort_annual,
                "monthly_distribution": amort_monthly,
                "annuity_factor": annuity_factor_amort,
                "life_expectancy_factor": life_expectancy,
                "description": (
                    "Produces a fixed annual payment level-amortized over single life expectancy."
                ),
                "is_highest": abs(amort_annual - max_annual_payout) < 1e-5,
            },
            "fixed_annuitization": {
                "name": "Fixed Annuitization Method",
                "annual_distribution": annuit_annual,
                "monthly_distribution": annuit_monthly,
                "annuity_factor": annuitization_factor,
                "life_expectancy_factor": life_expectancy,
                "description": (
                    "Produces the maximum allowed fixed annual payment using IRS Table 4 mortality rates. "
                    "Incorporates actuarial mortality discounting."
                ),
                "is_highest": abs(annuit_annual - max_annual_payout) < 1e-5,
            },
            "rmd": {
                "name": "Required Minimum Distribution (RMD) Method",
                "annual_distribution": rmd_annual,
                "monthly_distribution": rmd_monthly,
                "life_expectancy_factor": life_expectancy,
                "description": (
                    "Produces a recalculating annual distribution. "
                    "Must be recalculated annually using current balance and updated age."
                ),
                "is_highest": abs(rmd_annual - max_annual_payout) < 1e-5,
            },
        },
        "lock_in_requirements": {
            "required_duration_years": lock_in_years,
            "lock_in_end_age": lock_in_end_age,
            "rule_description": lock_in_reason,
            "statutory_penalty_risk": (
                "Busting a SEPP schedule triggers a retroactive 10% penalty plus compound "
                "statutory interest back to the date of the first distribution."
            ),
        },
        "ira_split_sizing": split_info,
    }


def _sanitize_tax_reference_value(val: Any) -> Any:
    if isinstance(val, float):
        if math.isinf(val) or math.isnan(val):
            return None
        return float(val)
    if isinstance(val, (tuple, list)):
        return [_sanitize_tax_reference_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _sanitize_tax_reference_value(v) for k, v in val.items()}
    return val


def get_tax_assumptions_reference(tax_year: int = DEFAULT_TAX_YEAR) -> Dict[str, Any]:
    """
    Returns the single Python source of truth for all statutory tax, deduction, and healthcare
    assumptions across Ebenezer Money decumulation models.
    """
    raw_ref = {
        "tax_year": int(tax_year),
        "standard_deduction": dict(STANDARD_DEDUCTION),
        "age_65_add_on": dict(AGE_65_ADD_ON),
        "federal_brackets": {fs: list(brks) for fs, brks in FEDERAL_INCOME_BRACKETS.items()},
        "capital_gains_brackets": {fs: list(brks) for fs, brks in CAPITAL_GAINS_TAX_BRACKETS.items()},
        "capital_loss_limit": dict(CAPITAL_LOSS_DEDUCTION_LIMIT),
        "niit_rate": NIIT_RATE,
        "niit_thresholds": dict(NIIT_THRESHOLDS),
        "social_security_combined_income_limits": dict(SOCIAL_SECURITY_COMBINED_INCOME_LIMITS),
        "senior_bonus": {
            "amount_per_senior": SENIOR_BONUS_AMOUNT,
            "start_year": SENIOR_BONUS_START_YEAR,
            "end_year": SENIOR_BONUS_END_YEAR,
            "sunset_status": "Scheduled sunset after tax year 2028 (P.L. 119-21 §70103)",
            "limits": dict(SENIOR_BONUS_LIMIT),
            "phaseout_rate_per_senior": 0.06,
        },
        "healthcare": {
            "medicare_base_premium_annual": MEDICARE_BASE_PREMIUM,
            "irmaa_tiers": dict(IRMAA_TIERS),
            "irmaa_costs_per_person": list(IRMAA_COST_PER_PERSON),
            "poverty_guidelines": dict(POVERTY_GUIDELINES),
            "aca_applicable_percentages": list(ACA_APPLICABLE_PERCENTAGE_TABLE_2026),
        },
        "retirement": {
            "contribution_limits": {
                "401k_single": LIMIT_401K_SINGLE,
                "401k_married_joint": LIMIT_401K_MARRIED_JOINT,
                "401k_catchup_50_plus": LIMIT_401K_CATCHUP_50_PLUS,
                "ira_single": LIMIT_IRA_SINGLE,
                "ira_married_joint": LIMIT_IRA_MARRIED_JOINT,
                "hsa_single": LIMIT_HSA_SINGLE,
                "hsa_family": LIMIT_HSA_FAMILY,
            },
            "rmd_start_ages": {
                "born_1950_or_earlier": 72,
                "born_1951_to_1959": 73,
                "born_1960_or_later": 75,
            },
            "qcd_per_person_limit_2026": LIMIT_QCD_PER_PERSON_2026,
            "qcd_eligible_age": QCD_ELIGIBLE_AGE,
            "rmd_life_table": "IRS Uniform Lifetime Table III",
            "rmd_table_scope_note": (
                "Personal IRAs and 401(k)s use IRS Uniform Lifetime Table III unless a "
                "married-filing-jointly owner's living sole-beneficiary spouse is more than "
                "10 years younger, in which case IRS Joint and Last Survivor Table II applies."
            ),
            "state_jurisdictions_covered": len(VALID_STATE_AND_DC_CODES),
            "states_taxing_social_security": sorted(STATES_TAXING_SOCIAL_SECURITY),
            "ia_retirement_exempt_age": IA_RETIREMENT_EXEMPT_AGE,
            "il_retirement_exempt": is_state_retirement_income_exempt("IL", SENIOR_AGE),
            "wa_ltcg_surtax_threshold": WA_LTCG_SURTAX_THRESHOLD,
            "ma_millionaire_surtax_threshold": MA_MILLIONAIRE_SURTAX_THRESHOLD,
            "federal_estate_tax": {
                "rate": FEDERAL_ESTATE_TAX_RATE,
                "exemption_single_2026": FEDERAL_ESTATE_EXEMPTION_SINGLE_2026,
                "exemption_mfj_2026": FEDERAL_ESTATE_EXEMPTION_MFJ_2026,
            },
            "unindexed_constants_note": (
                "IRC §86 SS base amounts ($25k/$32k), IRC §1411 NIIT thresholds ($200k/$250k), "
                "OBBBA senior bonus phaseout ($75k/$150k), and IRC §1211(b) $3,000 capital loss cap "
                "are unindexed under tax law and deflated by (1 + π)ᵗ in real-dollar simulations."
            ),
        },
    }
    return _sanitize_tax_reference_value(raw_ref)


