"""
2026 Statutory State Income Tax Deductions, Progressive Marginal Bracket Lookup Tables,
Local Add-On Evaluation, Bracket Knee Extraction, and Planned Relocation Resolution.

Keeps the internal import DAG strictly acyclic: imports only Python stdlib, `numpy`, and
`ebenezer.config` (never `ebenezer.finance.tax_engine`).

Author: Paul Dunn
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple
import numpy as np

from ebenezer.config import (
    DEFAULT_STATE_RATES_BY_CODE,
    FILING_STATUS_HOH,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
    RETIREMENT_EXEMPT_INCOME_TAX_STATES,
)

__all__ = [
    "FLAT_TAX_STATES",
    "IA_RETIREMENT_EXEMPT_AGE",
    "MA_MILLIONAIRE_SURTAX_THRESHOLD",
    "NON_EXEMPT_FLAT_TAX_STATES",
    "NO_INCOME_TAX_STATES",
    "STATES_TAXING_SOCIAL_SECURITY",
    "STATE_BRACKET_LUTS",
    "STATE_INCOME_BRACKETS",
    "STATE_TAX_RULES",
    "StateTaxRule",
    "VALID_STATE_AND_DC_CODES",
    "WA_LTCG_STANDARD_DEDUCTION",
    "WA_LTCG_SURTAX_THRESHOLD",
    "compute_state_taxable_ordinary_income",
    "compute_state_taxable_social_security",
    "evaluate_progressive_state_tax_scalar",
    "evaluate_progressive_state_tax_vectorized",
    "get_state_bracket_knees",
    "get_state_top_marginal_rate",
    "is_state_retirement_income_exempt",
    "resolve_active_state_for_year",
]

_CANONICAL_FILING_STATUSES: Tuple[str, ...] = (
    FILING_STATUS_SINGLE,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_HOH,
)

VALID_STATE_AND_DC_CODES: FrozenSet[str] = frozenset(DEFAULT_STATE_RATES_BY_CODE.keys())
IA_RETIREMENT_EXEMPT_AGE: int = 55

# 42 states + Washington D.C. completely exempt Social Security benefits from state income tax.
# Only 8 states tax Social Security benefits in any form for tax year 2026:
# CO, CT, MN, MT, NM, RI, UT, VT.
STATES_TAXING_SOCIAL_SECURITY: Set[str] = {
    "CO", "CT", "MN", "MT", "NM", "RI", "UT", "VT"
}

# 8 states with zero personal income or capital gains tax (NH repealed its I&D tax effective 2025).
NO_INCOME_TAX_STATES: Set[str] = {
    "AK", "FL", "NH", "NV", "SD", "TN", "TX", "WY"
}

# Washington taxes net long-term capital gains only above its statutory deduction (RCW 82.87.060),
# applying 7.0% up to $1,000,000 of taxable WA LTCG and 9.9% (7.0% + 2.9% tier) above $1,000,000 (SB 5813).
WA_LTCG_STANDARD_DEDUCTION: float = 278_000.0
WA_LTCG_SURTAX_THRESHOLD: float = 1_000_000.0

# Massachusetts Article XLIV 4.0% millionaire surtax threshold (2026 CPI-indexed, 5.0% + 4.0% = 9.0%).
MA_MILLIONAIRE_SURTAX_THRESHOLD: float = 1_083_150.0

# 14 single-bracket flat-tax states (11 non-retirement-exempt + 3 retirement-exempt IA, IL, PA;
# OH's $0-$26,050 zero-tax band is already captured as the $26,050 floor in `STATE_TAX_RULES["OH"]`).
FLAT_TAX_STATES: FrozenSet[str] = frozenset(
    {"AZ", "CO", "GA", "IA", "ID", "IL", "IN", "KY", "LA", "MI", "NC", "OH", "PA", "UT"}
)
NON_EXEMPT_FLAT_TAX_STATES: FrozenSet[str] = frozenset(
    FLAT_TAX_STATES - set(RETIREMENT_EXEMPT_INCOME_TAX_STATES)
)


@dataclass(frozen=True)
class StateTaxRule:
    """Statutory 2025/2026 state standard deduction + personal exemption floor and LTCG exclusion."""

    std_single: float
    std_mfj: float
    std_hoh: float
    std_mfs: float
    senior_addon_single: float = 0.0
    senior_addon_married: float = 0.0
    ltcg_exclusion_pct: float = 0.0

    def deduction_for(self, norm_fs: str, eff_seniors: int) -> float:
        if norm_fs == FILING_STATUS_MARRIED_JOINT:
            base = self.std_mfj
            addon = self.senior_addon_married * eff_seniors
        elif norm_fs == FILING_STATUS_MARRIED_SEP:
            base = self.std_mfs
            addon = self.senior_addon_married * eff_seniors
        elif norm_fs == FILING_STATUS_HOH:
            base = self.std_hoh
            addon = self.senior_addon_single * eff_seniors
        else:
            base = self.std_single
            addon = self.senior_addon_single * eff_seniors
        return base + addon


# 2025/2026 statutory baseline standard deduction + personal exemption floors across all taxing jurisdictions.
# States conforming to federal taxable income or federal standard deductions (CO, ID, ME, MO, MT, ND, NM, SC, US)
# match `STANDARD_DEDUCTION` ($16,100 Single / $32,200 MFJ) + federal age-65 add-ons where applicable.
STATE_TAX_RULES: Dict[str, StateTaxRule] = {
    "AL": StateTaxRule(4_500.0, 11_500.0, 7_700.0, 5_750.0),
    "AR": StateTaxRule(2_470.0, 4_940.0, 2_470.0, 2_470.0, ltcg_exclusion_pct=0.50),
    "AZ": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, ltcg_exclusion_pct=0.25),
    "CA": StateTaxRule(5_706.0, 11_412.0, 11_412.0, 5_706.0, 149.0, 149.0),
    "CO": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0),
    "CT": StateTaxRule(15_000.0, 24_000.0, 19_000.0, 12_000.0),
    "DC": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 1_650.0, 1_650.0),
    "DE": StateTaxRule(3_250.0, 6_500.0, 3_250.0, 3_250.0, 2_500.0, 2_500.0),
    "GA": StateTaxRule(12_000.0, 24_000.0, 12_000.0, 12_000.0, 1_300.0, 1_300.0),
    "HI": StateTaxRule(4_400.0, 8_800.0, 6_424.0, 4_400.0, 1_144.0, 1_144.0),
    "IA": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0),
    "ID": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0),
    "IL": StateTaxRule(2_850.0, 5_700.0, 2_850.0, 2_850.0, 1_000.0, 1_000.0),
    "IN": StateTaxRule(1_000.0, 2_000.0, 1_000.0, 1_000.0, 1_000.0, 1_000.0),
    "KS": StateTaxRule(3_605.0, 8_240.0, 6_180.0, 4_120.0, 850.0, 700.0),
    "KY": StateTaxRule(3_270.0, 6_540.0, 3_270.0, 3_270.0),
    "LA": StateTaxRule(12_500.0, 25_000.0, 12_500.0, 12_500.0, 6_000.0, 6_000.0),
    "MA": StateTaxRule(4_400.0, 8_800.0, 6_800.0, 4_400.0, 700.0, 700.0),
    "MD": StateTaxRule(6_050.0, 12_100.0, 9_250.0, 6_050.0, 1_000.0, 1_000.0),
    "ME": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0),
    "MI": StateTaxRule(5_800.0, 11_600.0, 5_800.0, 5_800.0),
    "MN": StateTaxRule(14_950.0, 29_900.0, 22_500.0, 14_950.0, 1_900.0, 1_550.0),
    "MO": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0),
    "MS": StateTaxRule(8_300.0, 16_600.0, 11_400.0, 8_300.0, 1_500.0, 1_500.0),
    "MT": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0, ltcg_exclusion_pct=0.30),
    "NC": StateTaxRule(12_750.0, 25_500.0, 19_125.0, 12_750.0),
    "ND": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0, ltcg_exclusion_pct=0.40),
    "NE": StateTaxRule(8_600.0, 17_200.0, 12_600.0, 8_600.0, 1_900.0, 1_550.0),
    "NJ": StateTaxRule(1_000.0, 2_000.0, 1_000.0, 1_000.0, 1_000.0, 1_000.0),
    "NM": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0, ltcg_exclusion_pct=0.40),
    "NY": StateTaxRule(8_000.0, 16_050.0, 11_200.0, 8_000.0),
    "OH": StateTaxRule(26_050.0, 26_050.0, 26_050.0, 26_050.0),
    "OK": StateTaxRule(7_350.0, 14_700.0, 10_350.0, 7_350.0, 1_000.0, 1_000.0),
    "OR": StateTaxRule(2_835.0, 5_670.0, 4_560.0, 2_835.0, 1_200.0, 1_000.0),
    "PA": StateTaxRule(0.0, 0.0, 0.0, 0.0),
    "RI": StateTaxRule(10_900.0, 21_800.0, 16_350.0, 10_900.0),
    "SC": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0, ltcg_exclusion_pct=0.44),
    "UT": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0),
    "VA": StateTaxRule(9_430.0, 18_860.0, 9_430.0, 9_430.0, 800.0, 800.0),
    "VT": StateTaxRule(12_400.0, 24_800.0, 17_850.0, 12_400.0, 1_200.0, 1_200.0),
    "WI": StateTaxRule(13_930.0, 25_790.0, 17_880.0, 12_250.0, 250.0, 250.0, ltcg_exclusion_pct=0.30),
    "WV": StateTaxRule(2_000.0, 4_000.0, 2_000.0, 2_000.0),
    "US": StateTaxRule(16_100.0, 32_200.0, 24_150.0, 16_100.0, 2_050.0, 1_650.0),
}


def _uniform_status_brackets(
    brackets: List[Tuple[float, float]],
) -> Dict[str, List[Tuple[float, float]]]:
    return {fs: list(brackets) for fs in _CANONICAL_FILING_STATUSES}


def _by_status(
    *,
    single: List[Tuple[float, float]],
    mfj: List[Tuple[float, float]],
    mfs: Optional[List[Tuple[float, float]]] = None,
    hoh: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, List[Tuple[float, float]]]:
    return {
        FILING_STATUS_SINGLE: list(single),
        FILING_STATUS_MARRIED_JOINT: list(mfj),
        FILING_STATUS_MARRIED_SEP: list(mfs if mfs is not None else single),
        FILING_STATUS_HOH: list(hoh if hoh is not None else single),
    }


_INF: float = float("inf")

_HI_RATES: Tuple[float, ...] = (
    0.014, 0.032, 0.055, 0.064, 0.068, 0.072, 0.076, 0.079, 0.0825, 0.09, 0.10, 0.11
)
_HI_SINGLE_LIMITS: Tuple[float, ...] = (
    9_600.0, 14_400.0, 19_200.0, 24_000.0, 36_000.0, 48_000.0,
    125_000.0, 175_000.0, 225_000.0, 275_000.0, 325_000.0, _INF,
)
_HI_MFJ_LIMITS: Tuple[float, ...] = (
    19_200.0, 28_800.0, 38_400.0, 48_000.0, 72_000.0, 96_000.0,
    250_000.0, 350_000.0, 450_000.0, 550_000.0, 650_000.0, _INF,
)
_HI_HOH_LIMITS: Tuple[float, ...] = (
    14_400.0, 21_600.0, 28_800.0, 36_000.0, 54_000.0, 72_000.0,
    187_500.0, 262_500.0, 337_500.0, 412_500.0, 487_500.0, _INF,
)

# 2026 statutory marginal state income tax schedules `(rate_decimal, upper_taxable_limit)`
# across all 50 US states + DC (plus `"US"` zero-state-tax synthetic federal baseline).
STATE_INCOME_BRACKETS: Dict[str, Dict[str, List[Tuple[float, float]]]] = {
    # 8 Zero-Income-Tax States + US baseline
    **{st_code: _uniform_status_brackets([(0.0, _INF)]) for st_code in sorted(NO_INCOME_TAX_STATES)},
    "US": _uniform_status_brackets([(0.0, _INF)]),
    # Washington: $0 on ordinary income/interest; 7.0% / 9.9% on taxable WA LTCG above $278k ($139k MFS)
    "WA": _uniform_status_brackets([(0.07, WA_LTCG_SURTAX_THRESHOLD), (0.099, _INF)]),
    # Massachusetts: 5.0% baseline + 4.0% Article XLIV millionaire surtax above $1,083,150
    "MA": _uniform_status_brackets([(0.05, MA_MILLIONAIRE_SURTAX_THRESHOLD), (0.09, _INF)]),
    # 14 Flat-Tax States
    "AZ": _uniform_status_brackets([(0.025, _INF)]),
    "CO": _uniform_status_brackets([(0.044, _INF)]),
    "GA": _uniform_status_brackets([(0.0519, _INF)]),
    "IA": _uniform_status_brackets([(0.038, _INF)]),
    "ID": _uniform_status_brackets([(0.053, _INF)]),
    "IL": _uniform_status_brackets([(0.0495, _INF)]),
    "IN": _uniform_status_brackets([(0.0295, _INF)]),
    "KY": _uniform_status_brackets([(0.035, _INF)]),
    "LA": _uniform_status_brackets([(0.03, _INF)]),
    "MI": _uniform_status_brackets([(0.0425, _INF)]),
    "NC": _uniform_status_brackets([(0.0399, _INF)]),
    "OH": _uniform_status_brackets([(0.0275, _INF)]),
    "PA": _uniform_status_brackets([(0.0307, _INF)]),
    "UT": _uniform_status_brackets([(0.045, _INF)]),
    # 27 Graduated Progressive Jurisdictions
    "AL": _by_status(
        single=[(0.02, 500.0), (0.04, 3_000.0), (0.05, _INF)],
        mfj=[(0.02, 1_000.0), (0.04, 6_000.0), (0.05, _INF)],
    ),
    "AR": _uniform_status_brackets(
        [(0.02, 5_500.0), (0.03, 11_000.0), (0.034, 15_700.0), (0.039, _INF)]
    ),
    "CA": _by_status(
        single=[
            (0.01, 11_456.0),
            (0.02, 27_157.0),
            (0.04, 42_861.0),
            (0.06, 59_498.0),
            (0.08, 75_197.0),
            (0.093, 384_109.0),
            (0.103, 460_927.0),
            (0.113, 768_213.0),
            (0.123, 1_000_000.0),
            (0.133, _INF),
        ],
        mfj=[
            (0.01, 22_912.0),
            (0.02, 54_314.0),
            (0.04, 85_722.0),
            (0.06, 118_996.0),
            (0.08, 150_394.0),
            (0.093, 768_218.0),
            (0.103, 921_854.0),
            (0.113, 1_000_000.0),
            (0.123, 1_536_426.0),
            (0.133, _INF),
        ],
        hoh=[
            (0.01, 22_927.0),
            (0.02, 54_316.0),
            (0.04, 70_018.0),
            (0.06, 86_654.0),
            (0.08, 102_356.0),
            (0.093, 522_385.0),
            (0.103, 626_864.0),
            (0.113, 1_000_000.0),
            (0.123, 1_044_771.0),
            (0.133, _INF),
        ],
    ),
    "CT": _by_status(
        single=[
            (0.02, 10_000.0),
            (0.045, 50_000.0),
            (0.055, 100_000.0),
            (0.06, 200_000.0),
            (0.065, 250_000.0),
            (0.069, 500_000.0),
            (0.0699, _INF),
        ],
        mfj=[
            (0.02, 20_000.0),
            (0.045, 100_000.0),
            (0.055, 200_000.0),
            (0.06, 400_000.0),
            (0.065, 500_000.0),
            (0.069, 1_000_000.0),
            (0.0699, _INF),
        ],
        hoh=[
            (0.02, 16_000.0),
            (0.045, 80_000.0),
            (0.055, 160_000.0),
            (0.06, 320_000.0),
            (0.065, 400_000.0),
            (0.069, 800_000.0),
            (0.0699, _INF),
        ],
    ),
    "DC": _uniform_status_brackets(
        [
            (0.04, 10_000.0),
            (0.06, 40_000.0),
            (0.065, 60_000.0),
            (0.085, 250_000.0),
            (0.0925, 500_000.0),
            (0.0975, 1_000_000.0),
            (0.1075, _INF),
        ]
    ),
    "DE": _uniform_status_brackets(
        [
            (0.0, 2_000.0),
            (0.022, 5_000.0),
            (0.039, 10_000.0),
            (0.048, 20_000.0),
            (0.052, 25_000.0),
            (0.0555, 60_000.0),
            (0.066, _INF),
        ]
    ),
    "HI": _by_status(
        single=list(zip(_HI_RATES, _HI_SINGLE_LIMITS)),
        mfj=list(zip(_HI_RATES, _HI_MFJ_LIMITS)),
        hoh=list(zip(_HI_RATES, _HI_HOH_LIMITS)),
    ),
    "KS": _by_status(
        single=[(0.052, 23_000.0), (0.0558, _INF)],
        mfj=[(0.052, 46_000.0), (0.0558, _INF)],
    ),
    "MD": _by_status(
        single=[
            (0.02, 1_000.0),
            (0.03, 2_000.0),
            (0.04, 3_000.0),
            (0.0475, 100_000.0),
            (0.05, 125_000.0),
            (0.0525, 150_000.0),
            (0.055, 250_000.0),
            (0.0575, 500_000.0),
            (0.0625, 1_000_000.0),
            (0.065, _INF),
        ],
        mfj=[
            (0.02, 1_000.0),
            (0.03, 2_000.0),
            (0.04, 3_000.0),
            (0.0475, 150_000.0),
            (0.05, 175_000.0),
            (0.0525, 225_000.0),
            (0.055, 300_000.0),
            (0.0575, 600_000.0),
            (0.0625, 1_200_000.0),
            (0.065, _INF),
        ],
        hoh=[
            (0.02, 1_000.0),
            (0.03, 2_000.0),
            (0.04, 3_000.0),
            (0.0475, 150_000.0),
            (0.05, 175_000.0),
            (0.0525, 225_000.0),
            (0.055, 300_000.0),
            (0.0575, 600_000.0),
            (0.0625, 1_200_000.0),
            (0.065, _INF),
        ],
    ),
    "ME": _by_status(
        single=[(0.058, 26_800.0), (0.0675, 63_450.0), (0.0715, _INF)],
        mfj=[(0.058, 53_600.0), (0.0675, 126_900.0), (0.0715, _INF)],
        hoh=[(0.058, 40_200.0), (0.0675, 95_150.0), (0.0715, _INF)],
    ),
    "MN": _by_status(
        single=[(0.0535, 33_310.0), (0.068, 109_430.0), (0.0785, 203_150.0), (0.0985, _INF)],
        mfj=[(0.0535, 48_700.0), (0.068, 193_480.0), (0.0785, 337_930.0), (0.0985, _INF)],
        mfs=[(0.0535, 24_350.0), (0.068, 96_740.0), (0.0785, 168_965.0), (0.0985, _INF)],
        hoh=[(0.0535, 41_010.0), (0.068, 164_740.0), (0.0785, 269_670.0), (0.0985, _INF)],
    ),
    "MO": _uniform_status_brackets(
        [
            (0.0, 1_313.0),
            (0.02, 2_626.0),
            (0.025, 3_939.0),
            (0.03, 5_252.0),
            (0.035, 6_565.0),
            (0.04, 7_878.0),
            (0.045, 9_191.0),
            (0.047, _INF),
        ]
    ),
    "MS": _uniform_status_brackets([(0.0, 10_000.0), (0.04, _INF)]),
    "MT": _by_status(
        single=[(0.047, 21_100.0), (0.0565, _INF)],
        mfj=[(0.047, 42_200.0), (0.0565, _INF)],
        hoh=[(0.047, 31_700.0), (0.0565, _INF)],
    ),
    "ND": _by_status(
        single=[(0.0, 48_475.0), (0.0195, 244_825.0), (0.025, _INF)],
        mfj=[(0.0, 80_975.0), (0.0195, 298_075.0), (0.025, _INF)],
        mfs=[(0.0, 40_488.0), (0.0195, 149_038.0), (0.025, _INF)],
        hoh=[(0.0, 64_950.0), (0.0195, 266_700.0), (0.025, _INF)],
    ),
    "NE": _by_status(
        single=[(0.0246, 4_030.0), (0.0351, 24_120.0), (0.0455, _INF)],
        mfj=[(0.0246, 8_040.0), (0.0351, 48_250.0), (0.0455, _INF)],
        hoh=[(0.0246, 7_530.0), (0.0351, 38_780.0), (0.0455, _INF)],
    ),
    "NJ": _by_status(
        single=[
            (0.014, 20_000.0),
            (0.0175, 35_000.0),
            (0.035, 40_000.0),
            (0.05525, 75_000.0),
            (0.0637, 500_000.0),
            (0.0897, 1_000_000.0),
            (0.1075, _INF),
        ],
        mfj=[
            (0.014, 20_000.0),
            (0.0175, 50_000.0),
            (0.0245, 70_000.0),
            (0.035, 80_000.0),
            (0.05525, 150_000.0),
            (0.0637, 500_000.0),
            (0.0897, 1_000_000.0),
            (0.1075, _INF),
        ],
        hoh=[
            (0.014, 20_000.0),
            (0.0175, 50_000.0),
            (0.0245, 70_000.0),
            (0.035, 80_000.0),
            (0.05525, 150_000.0),
            (0.0637, 500_000.0),
            (0.0897, 1_000_000.0),
            (0.1075, _INF),
        ],
    ),
    "NM": _by_status(
        single=[
            (0.015, 5_500.0),
            (0.032, 16_500.0),
            (0.043, 33_500.0),
            (0.047, 66_500.0),
            (0.049, 210_000.0),
            (0.059, _INF),
        ],
        mfj=[
            (0.015, 8_000.0),
            (0.032, 25_000.0),
            (0.043, 50_000.0),
            (0.047, 100_000.0),
            (0.049, 315_000.0),
            (0.059, _INF),
        ],
        mfs=[
            (0.015, 4_000.0),
            (0.032, 12_500.0),
            (0.043, 25_000.0),
            (0.047, 50_000.0),
            (0.049, 157_500.0),
            (0.059, _INF),
        ],
        hoh=[
            (0.015, 8_000.0),
            (0.032, 25_000.0),
            (0.043, 50_000.0),
            (0.047, 100_000.0),
            (0.049, 315_000.0),
            (0.059, _INF),
        ],
    ),
    "NY": _by_status(
        single=[
            (0.039, 8_500.0),
            (0.044, 11_700.0),
            (0.0515, 13_900.0),
            (0.054, 80_650.0),
            (0.059, 215_400.0),
            (0.0685, 1_077_550.0),
            (0.0965, 5_000_000.0),
            (0.103, 25_000_000.0),
            (0.109, _INF),
        ],
        mfj=[
            (0.039, 17_150.0),
            (0.044, 23_600.0),
            (0.0515, 27_900.0),
            (0.054, 161_550.0),
            (0.059, 323_200.0),
            (0.0685, 2_155_350.0),
            (0.0965, 5_000_000.0),
            (0.103, 25_000_000.0),
            (0.109, _INF),
        ],
        hoh=[
            (0.039, 12_800.0),
            (0.044, 17_650.0),
            (0.0515, 20_900.0),
            (0.054, 107_650.0),
            (0.059, 269_300.0),
            (0.0685, 1_616_450.0),
            (0.0965, 5_000_000.0),
            (0.103, 25_000_000.0),
            (0.109, _INF),
        ],
    ),
    "OK": _by_status(
        single=[
            (0.0, 1_000.0),
            (0.0075, 2_500.0),
            (0.0175, 3_750.0),
            (0.0275, 4_900.0),
            (0.0375, 7_200.0),
            (0.045, _INF),
        ],
        mfj=[
            (0.0, 2_000.0),
            (0.0075, 5_000.0),
            (0.0175, 7_500.0),
            (0.0275, 9_800.0),
            (0.0375, 12_200.0),
            (0.045, _INF),
        ],
        hoh=[
            (0.0, 2_000.0),
            (0.0075, 5_000.0),
            (0.0175, 7_500.0),
            (0.0275, 9_800.0),
            (0.0375, 12_200.0),
            (0.045, _INF),
        ],
    ),
    "OR": _by_status(
        single=[(0.0475, 4_550.0), (0.0675, 11_400.0), (0.0875, 125_000.0), (0.099, _INF)],
        mfj=[(0.0475, 9_100.0), (0.0675, 22_800.0), (0.0875, 250_000.0), (0.099, _INF)],
        hoh=[(0.0475, 9_100.0), (0.0675, 22_800.0), (0.0875, 250_000.0), (0.099, _INF)],
    ),
    "RI": _uniform_status_brackets([(0.0375, 79_900.0), (0.0475, 181_650.0), (0.0599, _INF)]),
    "SC": _uniform_status_brackets([(0.0, 3_560.0), (0.03, 17_830.0), (0.06, _INF)]),
    "VA": _uniform_status_brackets(
        [(0.02, 3_000.0), (0.03, 5_000.0), (0.05, 17_000.0), (0.0575, _INF)]
    ),
    "VT": _by_status(
        single=[(0.0335, 49_400.0), (0.066, 119_700.0), (0.076, 249_700.0), (0.0875, _INF)],
        mfj=[(0.0335, 82_450.0), (0.066, 199_450.0), (0.076, 303_900.0), (0.0875, _INF)],
        mfs=[(0.0335, 41_225.0), (0.066, 99_725.0), (0.076, 151_950.0), (0.0875, _INF)],
        hoh=[(0.0335, 66_200.0), (0.066, 170_850.0), (0.076, 276_850.0), (0.0875, _INF)],
    ),
    "WI": _by_status(
        single=[(0.035, 15_110.0), (0.044, 51_950.0), (0.053, 332_720.0), (0.0765, _INF)],
        mfj=[(0.035, 20_150.0), (0.044, 69_260.0), (0.053, 443_630.0), (0.0765, _INF)],
        mfs=[(0.035, 10_080.0), (0.044, 34_630.0), (0.053, 221_820.0), (0.0765, _INF)],
        hoh=[(0.035, 15_110.0), (0.044, 51_950.0), (0.053, 332_720.0), (0.0765, _INF)],
    ),
    "WV": _by_status(
        single=[
            (0.0222, 10_000.0),
            (0.0296, 25_000.0),
            (0.0333, 40_000.0),
            (0.0444, 60_000.0),
            (0.0482, _INF),
        ],
        mfj=[
            (0.0222, 10_000.0),
            (0.0296, 25_000.0),
            (0.0333, 40_000.0),
            (0.0444, 60_000.0),
            (0.0482, _INF),
        ],
        mfs=[
            (0.0222, 5_000.0),
            (0.0296, 12_500.0),
            (0.0333, 20_000.0),
            (0.0444, 30_000.0),
            (0.0482, _INF),
        ],
        hoh=[
            (0.0222, 10_000.0),
            (0.0296, 25_000.0),
            (0.0333, 40_000.0),
            (0.0444, 60_000.0),
            (0.0482, _INF),
        ],
    ),
}

StateBracketLut = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _build_state_bracket_luts() -> Dict[str, Dict[str, StateBracketLut]]:
    if len(VALID_STATE_AND_DC_CODES) != 51:
        raise RuntimeError(
            f"Expected 51 US jurisdictions (50 states + DC), found {len(VALID_STATE_AND_DC_CODES)}."
        )
    if len(NO_INCOME_TAX_STATES) != 8:
        raise RuntimeError(
            f"Expected 8 zero-income-tax states, found {len(NO_INCOME_TAX_STATES)}."
        )
    if len(FLAT_TAX_STATES) < 11 or len(NON_EXEMPT_FLAT_TAX_STATES) != 11:
        raise RuntimeError(
            f"Expected 11 non-exempt flat-tax states (14 total), found "
            f"{len(NON_EXEMPT_FLAT_TAX_STATES)} ({len(FLAT_TAX_STATES)} total)."
        )
    expected_codes = set(VALID_STATE_AND_DC_CODES) | {"US"}
    if set(STATE_INCOME_BRACKETS.keys()) != expected_codes:
        missing = sorted(expected_codes - set(STATE_INCOME_BRACKETS.keys()))
        extra = sorted(set(STATE_INCOME_BRACKETS.keys()) - expected_codes)
        raise RuntimeError(
            f"STATE_INCOME_BRACKETS jurisdiction mismatch: missing={missing}, extra={extra}."
        )

    out: Dict[str, Dict[str, StateBracketLut]] = {}
    for st_code, fs_map in STATE_INCOME_BRACKETS.items():
        if set(fs_map.keys()) != set(_CANONICAL_FILING_STATUSES):
            raise RuntimeError(
                f"State '{st_code}' filing status keys mismatch: {sorted(fs_map.keys())}."
            )
        st_luts: Dict[str, StateBracketLut] = {}
        for fs_key in _CANONICAL_FILING_STATUSES:
            br_list = fs_map[fs_key]
            if not br_list or br_list[-1][1] != _INF:
                raise RuntimeError(
                    f"State '{st_code}' ({fs_key}) bracket schedule must be non-empty and end in inf."
                )
            finite_limits: List[float] = []
            rate_vals: List[float] = []
            prev_lim = 0.0
            for idx_b, (rate, limit) in enumerate(br_list):
                if not math.isfinite(rate) or rate < 0.0 or rate >= 1.0:
                    raise RuntimeError(
                        f"State '{st_code}' ({fs_key}) bracket {idx_b} rate {rate} outside [0.0, 1.0)."
                    )
                rate_vals.append(float(rate))
                if idx_b < len(br_list) - 1:
                    if not math.isfinite(limit) or limit <= prev_lim:
                        raise RuntimeError(
                            f"State '{st_code}' ({fs_key}) bracket {idx_b} limit {limit} "
                            f"must strictly exceed {prev_lim}."
                        )
                    finite_limits.append(float(limit))
                    prev_lim = float(limit)
                elif limit != _INF:
                    raise RuntimeError(
                        f"State '{st_code}' ({fs_key}) final bracket limit must be inf, got {limit}."
                    )

            lims = np.array(finite_limits, dtype=np.float64)
            rates = np.array(rate_vals, dtype=np.float64)
            lows = np.concatenate([np.zeros(1, dtype=np.float64), lims])
            bases = np.zeros(len(rates), dtype=np.float64)
            for idx_b in range(1, len(rates)):
                bases[idx_b] = bases[idx_b - 1] + (lims[idx_b - 1] - lows[idx_b - 1]) * rates[idx_b - 1]
            st_luts[fs_key] = (lims, lows, rates, bases)
        out[st_code] = st_luts
    return out


_STATE_BRACKET_LUTS: Dict[str, Dict[str, StateBracketLut]] = _build_state_bracket_luts()
STATE_BRACKET_LUTS: Dict[str, Dict[str, StateBracketLut]] = _STATE_BRACKET_LUTS


def _normalize_filing_status_key(filing_status: str) -> str:
    if not filing_status:
        return FILING_STATUS_SINGLE
    if not isinstance(filing_status, str):
        raise ValueError(f"Unrecognized filing status: {filing_status!r}.")
    fs = filing_status.strip().lower()
    if fs in _CANONICAL_FILING_STATUSES:
        return fs
    raise ValueError(
        f"Unrecognized filing status: '{filing_status}'. "
        f"Expected one of: {', '.join(_CANONICAL_FILING_STATUSES)}"
    )


def _normalize_state_code(state: str, *, allow_us_baseline: bool = True) -> str:
    if not state or not isinstance(state, str) or not state.strip():
        raise ValueError("state parameter is required and cannot be empty or None.")
    norm_state = state.strip().upper()
    if norm_state in VALID_STATE_AND_DC_CODES or (allow_us_baseline and norm_state == "US"):
        return norm_state
    raise ValueError(f"Unrecognized state code: '{state}'.")


def _validate_pct_rate(
    value: float,
    label: str,
    *,
    allow_nonpositive_zero: bool = False,
) -> float:
    if value is None or isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{label} must be a finite real percentage; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval > 100.0:
        raise ValueError(f"{label} must be finite and <= 100.0%; got {fval}.")
    if fval < 0.0:
        if allow_nonpositive_zero:
            return 0.0
        raise ValueError(f"{label} cannot be negative (must be >= 0.0%); got {fval}.")
    return fval


def resolve_active_state_for_year(
    base_state: str,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    tax_year: Optional[int] = None,
) -> Tuple[str, bool]:
    """
    Resolves `(active_state_code, relocated)` for a given simulation `tax_year`.

    Switches from `base_state` to `future_state` strictly when `future_state` is a valid
    50-state or DC code, `future_state_year` and `tax_year` are both provided, and
    `int(tax_year) >= int(future_state_year)`.
    """
    norm_base = _normalize_state_code(base_state, allow_us_baseline=True)
    if future_state_year is not None and (
        isinstance(future_state_year, bool) or not isinstance(future_state_year, numbers.Integral)
    ):
        raise ValueError(f"future_state_year must be an integer or None; got {future_state_year!r}.")
    if tax_year is not None and (
        isinstance(tax_year, bool) or not isinstance(tax_year, numbers.Integral)
    ):
        raise ValueError(f"tax_year must be an integer or None; got {tax_year!r}.")

    if future_state is None:
        return norm_base, False
    if not isinstance(future_state, str):
        raise ValueError(f"future_state must be a 2-letter state/DC string; got {future_state!r}.")
    stripped_future = future_state.strip()
    if not stripped_future:
        return norm_base, False
    norm_future = stripped_future.upper()
    if norm_future not in VALID_STATE_AND_DC_CODES:
        raise ValueError(f"Unrecognized future_state code: '{future_state}'.")

    if future_state_year is not None and tax_year is not None and int(tax_year) >= int(future_state_year):
        return norm_future, True
    return norm_base, False


def get_state_top_marginal_rate(
    state: str,
    filing_status: str = FILING_STATUS_SINGLE,
) -> float:
    """Returns the statutory top marginal state tax rate as a decimal fraction in `[0.0, 1.0)`."""
    norm_state = _normalize_state_code(state, allow_us_baseline=True)
    norm_fs = _normalize_filing_status_key(filing_status)
    if norm_state in NO_INCOME_TAX_STATES or norm_state == "US":
        return 0.0
    _lims, _lows, rates, _bases = _STATE_BRACKET_LUTS[norm_state][norm_fs]
    return float(rates[-1])


def get_state_bracket_knees(
    state: str,
    filing_status: str = FILING_STATUS_SINGLE,
    *,
    min_rate_jump: float = 0.01,
) -> List[float]:
    """
    Returns finite state taxable-income bracket upper limits where the marginal rate jumps
    by at least `min_rate_jump` (default `1.0%` = `0.01`).
    """
    norm_state = _normalize_state_code(state, allow_us_baseline=True)
    norm_fs = _normalize_filing_status_key(filing_status)
    if isinstance(min_rate_jump, bool) or not isinstance(min_rate_jump, numbers.Real):
        raise ValueError(f"min_rate_jump must be a finite real number; got {min_rate_jump!r}.")
    jump_f = float(min_rate_jump)
    if not math.isfinite(jump_f) or jump_f < 0.0:
        raise ValueError(f"min_rate_jump must be finite and >= 0.0; got {jump_f}.")

    if norm_state in NO_INCOME_TAX_STATES or norm_state == "US":
        return []
    lims, _lows, rates, _bases = _STATE_BRACKET_LUTS[norm_state][norm_fs]
    return [
        float(lims[idx_b])
        for idx_b in range(len(lims))
        if (float(rates[idx_b + 1]) - float(rates[idx_b])) >= (jump_f - 1e-9)
    ]


def evaluate_progressive_state_tax_scalar(
    taxable_base: float,
    state: str,
    filing_status: str = FILING_STATUS_SINGLE,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
) -> float:
    """
    Evaluates statutory progressive state income tax plus additive `local_tax_rate` (%)
    on `taxable_base`, or applies `flat_state_tax_rate_override` (%) when explicitly provided
    by isolated synthetic-rate tests.
    """
    if taxable_base is None or isinstance(taxable_base, bool) or not isinstance(taxable_base, numbers.Real):
        raise ValueError(f"taxable_base must be a finite real number; got {taxable_base!r}.")
    raw_base = float(taxable_base)
    if not math.isfinite(raw_base):
        raise ValueError(f"taxable_base must be finite; got {raw_base}.")

    norm_state = _normalize_state_code(state, allow_us_baseline=True)
    norm_fs = _normalize_filing_status_key(filing_status)
    eff_local_pct = _validate_pct_rate(local_tax_rate, "local_tax_rate", allow_nonpositive_zero=False)
    base = max(0.0, raw_base)

    if flat_state_tax_rate_override is not None:
        eff_override_pct = _validate_pct_rate(
            flat_state_tax_rate_override,
            "flat_state_tax_rate_override",
            allow_nonpositive_zero=True,
        )
        if norm_state in NO_INCOME_TAX_STATES or eff_override_pct <= 0.0 or base <= 0.0:
            return 0.0
        return base * (eff_override_pct / 100.0)

    if base <= 0.0:
        return 0.0
    if norm_state in NO_INCOME_TAX_STATES:
        return base * (eff_local_pct / 100.0) if eff_local_pct > 0.0 else 0.0

    lims, lows, rates, bases = _STATE_BRACKET_LUTS[norm_state][norm_fs]
    idx = int(np.searchsorted(lims, base, side="right"))
    state_tax = float(bases[idx] + (base - lows[idx]) * rates[idx])
    if eff_local_pct > 0.0:
        state_tax += base * (eff_local_pct / 100.0)
    return state_tax


def evaluate_progressive_state_tax_vectorized(
    taxable_base: np.ndarray,
    state: str,
    filing_status: str = FILING_STATUS_SINGLE,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
) -> np.ndarray:
    """Vectorized NumPy counterpart to `evaluate_progressive_state_tax_scalar`."""
    if isinstance(taxable_base, bool):
        raise ValueError(f"taxable_base must be numeric; got {taxable_base!r}.")
    arr = np.asarray(taxable_base, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("taxable_base contains non-finite values.")

    norm_state = _normalize_state_code(state, allow_us_baseline=True)
    norm_fs = _normalize_filing_status_key(filing_status)
    eff_local_pct = _validate_pct_rate(local_tax_rate, "local_tax_rate", allow_nonpositive_zero=False)
    base = np.maximum(0.0, arr)

    if flat_state_tax_rate_override is not None:
        eff_override_pct = _validate_pct_rate(
            flat_state_tax_rate_override,
            "flat_state_tax_rate_override",
            allow_nonpositive_zero=True,
        )
        if norm_state in NO_INCOME_TAX_STATES or eff_override_pct <= 0.0:
            return np.zeros_like(base, dtype=np.float64)
        return base * (eff_override_pct / 100.0)

    if norm_state in NO_INCOME_TAX_STATES:
        if eff_local_pct <= 0.0:
            return np.zeros_like(base, dtype=np.float64)
        return base * (eff_local_pct / 100.0)

    lims, lows, rates, bases = _STATE_BRACKET_LUTS[norm_state][norm_fs]
    idx = np.searchsorted(lims, base, side="right")
    state_tax = bases[idx] + (base - lows[idx]) * rates[idx]
    if eff_local_pct > 0.0:
        state_tax = state_tax + base * (eff_local_pct / 100.0)
    return np.asarray(state_tax, dtype=np.float64)


def is_state_retirement_income_exempt(
    state: str,
    max_owner_age: Optional[int] = None,
) -> bool:
    """Returns True when `state` statutorily exempts qualified retirement ordinary income."""
    norm_state = state.strip().upper() if state else ""
    if norm_state not in RETIREMENT_EXEMPT_INCOME_TAX_STATES:
        return False
    if norm_state == "IA":
        return max_owner_age is not None and int(max_owner_age) >= IA_RETIREMENT_EXEMPT_AGE
    return True


def compute_state_taxable_ordinary_income(
    ordinary_income: Any,
    *,
    state: str,
    max_owner_age: Optional[int] = None,
    exempt_retirement_ordinary_income: Optional[Any] = None,
    non_retirement_ordinary_income: Any = 0.0,
    penalized_early_draw: Any = 0.0,
) -> Any:
    """
    Canonical scalar/NumPy-polymorphic state ordinary-income base after statutory retirement-income
    exemptions (`IA` at `max_owner_age >= 55`, `IL`, `MS`, `PA`).

    Wages (`non_retirement_ordinary_income`) and non-qualified penalized early distributions
    (`penalized_early_draw`) remain state-taxable; qualified IRA/401(k)/Beneficiary-IRA/pension/
    Roth-conversion ordinary income is excluded when `is_state_retirement_income_exempt` holds.
    """
    is_arr = (
        isinstance(ordinary_income, np.ndarray)
        or isinstance(exempt_retirement_ordinary_income, np.ndarray)
        or isinstance(non_retirement_ordinary_income, np.ndarray)
        or isinstance(penalized_early_draw, np.ndarray)
    )
    st_norm = str(state or "").strip().upper()
    if is_arr:
        eff_ord = np.maximum(0.0, np.asarray(ordinary_income, dtype=np.float64))
        if not is_state_retirement_income_exempt(st_norm, max_owner_age):
            return eff_ord
        if exempt_retirement_ordinary_income is not None:
            ex_ret = np.clip(
                np.asarray(exempt_retirement_ordinary_income, dtype=np.float64),
                0.0,
                eff_ord,
            )
        else:
            non_ret = np.maximum(0.0, np.asarray(non_retirement_ordinary_income, dtype=np.float64))
            pen_dr = (
                0.0
                if st_norm == "IL"
                else np.maximum(0.0, np.asarray(penalized_early_draw, dtype=np.float64))
            )
            ex_ret = np.clip(eff_ord - non_ret - pen_dr, 0.0, eff_ord)
        return np.maximum(0.0, eff_ord - ex_ret)

    eff_ord_f = max(0.0, float(ordinary_income))
    if not is_state_retirement_income_exempt(st_norm, max_owner_age):
        return eff_ord_f
    if exempt_retirement_ordinary_income is not None:
        ex_ret_f = max(0.0, min(eff_ord_f, float(exempt_retirement_ordinary_income)))
    else:
        non_ret_f = max(0.0, float(non_retirement_ordinary_income))
        pen_dr_f = 0.0 if st_norm == "IL" else max(0.0, float(penalized_early_draw))
        ex_ret_f = max(0.0, min(eff_ord_f, eff_ord_f - non_ret_f - pen_dr_f))
    return max(0.0, eff_ord_f - ex_ret_f)


def compute_state_taxable_social_security(
    *,
    norm_state: str,
    eff_ss: float,
    fed_taxable_ss: Any,
    fed_agi: Any,
    norm_fs: str,
    eff_seniors: int,
    age: Optional[int],
    eff_ut_rate: float = 0.045,
    social_security_fra: int = 67,
) -> Any:
    """
    Canonical scalar/NumPy-polymorphic state-taxable Social Security across all 8 taxing states
    (`CO`, `CT`, `MN`, `MT`, `NM`, `RI`, `UT`, `VT`), returning `0.0` for all 42 exempt states + DC.
    """
    is_arr = isinstance(fed_taxable_ss, np.ndarray) or isinstance(fed_agi, np.ndarray)
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    is_mfs = norm_fs == FILING_STATUS_MARRIED_SEP

    if is_arr:
        if eff_ss <= 0.0 or norm_state not in STATES_TAXING_SOCIAL_SECURITY:
            return 0.0
        fed_t_arr, f_agi_arr = np.broadcast_arrays(
            np.asarray(fed_taxable_ss, dtype=np.float64),
            np.asarray(fed_agi, dtype=np.float64),
        )
        if norm_state == "CO":
            if (not is_mfj and (eff_seniors >= 1 or (age is not None and int(age) >= 65))) or (
                is_mfj and eff_seniors >= 2
            ):
                return 0.0
            if is_mfj and eff_seniors == 1:
                return np.maximum(0.0, fed_t_arr - np.maximum(20_000.0, 0.5 * fed_t_arr))
            if age is not None and 55 <= int(age) < 65:
                co_cap = 95_000.0 if is_mfj else 75_000.0
                return np.where(f_agi_arr <= co_cap, 0.0, np.maximum(0.0, fed_t_arr - 20_000.0))
            return fed_t_arr
        if norm_state == "CT":
            ct_lim = 100_000.0 if norm_fs in (FILING_STATUS_MARRIED_JOINT, FILING_STATUS_HOH) else 75_000.0
            return np.where(f_agi_arr < ct_lim, 0.0, np.minimum(fed_t_arr, 0.25 * eff_ss))
        if norm_state == "MN":
            mn_thresh = 108_320.0 if is_mfj else (54_160.0 if is_mfs else 84_490.0)
            mn_step = 2_000.0 if is_mfs else 4_000.0
            mn_pct = np.minimum(1.0, 0.10 * ((f_agi_arr - mn_thresh) / mn_step))
            return np.where(f_agi_arr <= mn_thresh, 0.0, fed_t_arr * mn_pct)
        if norm_state == "NM":
            nm_lim = (
                150_000.0
                if norm_fs in (FILING_STATUS_MARRIED_JOINT, FILING_STATUS_HOH)
                else (75_000.0 if is_mfs else 100_000.0)
            )
            return np.where(f_agi_arr <= nm_lim, 0.0, fed_t_arr)
        if norm_state == "RI":
            ri_lim = 133_750.0 if is_mfj else 107_000.0
            if eff_seniors > 0 or (age is not None and int(age) >= social_security_fra):
                return np.where(f_agi_arr <= ri_lim, 0.0, fed_t_arr)
            return fed_t_arr
        if norm_state == "VT":
            vt_low = 65_000.0 if is_mfj else 50_000.0
            return np.where(
                f_agi_arr <= vt_low,
                0.0,
                np.where(
                    f_agi_arr >= vt_low + 10_000.0,
                    fed_t_arr,
                    fed_t_arr * ((f_agi_arr - vt_low) / 10_000.0),
                ),
            )
        if norm_state == "UT":
            ut_thresh = 75_000.0 if is_mfj else (37_500.0 if is_mfs else 45_000.0)
            if eff_ut_rate <= 0.0:
                return np.zeros_like(fed_t_arr, dtype=np.float64)
            ut_credit_red = np.maximum(0.0, f_agi_arr - ut_thresh) * 0.025
            return np.where(
                f_agi_arr <= ut_thresh,
                0.0,
                np.minimum(fed_t_arr, ut_credit_red / eff_ut_rate),
            )
        return fed_t_arr

    fed_t_f = float(fed_taxable_ss)
    f_agi_f = float(fed_agi)
    if eff_ss <= 0.0 or fed_t_f <= 0.0 or norm_state not in STATES_TAXING_SOCIAL_SECURITY:
        return 0.0
    if norm_state == "CO":
        if (not is_mfj and (eff_seniors >= 1 or (age is not None and int(age) >= 65))) or (
            is_mfj and eff_seniors >= 2
        ):
            return 0.0
        if is_mfj and eff_seniors == 1:
            return max(0.0, fed_t_f - max(20_000.0, 0.5 * fed_t_f))
        if age is not None and 55 <= int(age) < 65:
            co_cap = 95_000.0 if is_mfj else 75_000.0
            return 0.0 if f_agi_f <= co_cap else max(0.0, fed_t_f - 20_000.0)
        return fed_t_f
    if norm_state == "CT":
        ct_limit = 100_000.0 if norm_fs in (FILING_STATUS_MARRIED_JOINT, FILING_STATUS_HOH) else 75_000.0
        return 0.0 if f_agi_f < ct_limit else min(fed_t_f, 0.25 * eff_ss)
    if norm_state == "MN":
        mn_thresh = 108_320.0 if is_mfj else (54_160.0 if is_mfs else 84_490.0)
        if f_agi_f <= mn_thresh:
            return 0.0
        step = 2_000.0 if is_mfs else 4_000.0
        return fed_t_f * min(1.0, 0.10 * ((f_agi_f - mn_thresh) / step))
    if norm_state == "NM":
        nm_limit = (
            150_000.0
            if norm_fs in (FILING_STATUS_MARRIED_JOINT, FILING_STATUS_HOH)
            else (75_000.0 if is_mfs else 100_000.0)
        )
        return 0.0 if f_agi_f <= nm_limit else fed_t_f
    if norm_state == "RI":
        ri_limit = 133_750.0 if is_mfj else 107_000.0
        if (eff_seniors > 0 or (age is not None and int(age) >= social_security_fra)) and f_agi_f <= ri_limit:
            return 0.0
        return fed_t_f
    if norm_state == "VT":
        vt_low = 65_000.0 if is_mfj else 50_000.0
        if f_agi_f <= vt_low:
            return 0.0
        if f_agi_f >= vt_low + 10_000.0:
            return fed_t_f
        return fed_t_f * ((f_agi_f - vt_low) / 10_000.0)
    if norm_state == "UT":
        ut_thresh = 75_000.0 if is_mfj else (37_500.0 if is_mfs else 45_000.0)
        if f_agi_f <= ut_thresh or eff_ut_rate <= 0.0:
            return 0.0
        return min(fed_t_f, max(0.0, ((f_agi_f - ut_thresh) * 0.025) / eff_ut_rate))
    return fed_t_f
