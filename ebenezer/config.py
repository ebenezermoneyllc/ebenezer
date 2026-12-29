"""
Central configuration, canonical schema constants, strategy identifiers, and validation limits for Ebenezer Money.
"""

import copy
from enum import Enum
import math
import numbers
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from ebenezer import __version__

APP_NAME = "Ebenezer Money"
APP_DOMAIN = "ebenezermoney.com"
APP_VERSION = __version__
APP_LICENSE = "Functional Source License, Version 1.1, Apache 2.0 Future License (FSL-1.1-ALv2) — Copyright © 2026 Ebenezer Money LLC"
STATUTORY_TAX_MODEL_YEAR: int = 2026

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def parse_semver(version_str: Any) -> Tuple[int, int, int]:
    """
    Parses a strict `MAJOR.MINOR.PATCH` semantic version string into a 3-integer tuple.
    Raises `InvalidInputError` on non-strings, booleans, empty strings, or non-integer segments.
    """
    if not isinstance(version_str, str):
        raise InvalidInputError(
            f"Invalid semantic version {version_str!r}: expected 'MAJOR.MINOR.PATCH' string."
        )
    match = _SEMVER_RE.match(version_str.strip())
    if not match:
        raise InvalidInputError(
            f"Invalid semantic version {version_str!r}: expected strict 'MAJOR.MINOR.PATCH' non-negative integers."
        )
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def get_bundle_package_dir() -> Path:
    """
    Resolves the read-only `ebenezer` package asset root, honoring PyInstaller's
    `sys._MEIPASS` extraction directory when running inside a frozen bundle (including
    macOS `.app` bundles where `sys._MEIPASS` is `Contents/Frameworks` and `DATA` assets
    live in non-symlinked `Contents/Resources/ebenezer`).
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, (str, bytes, os.PathLike)):
        meipass_str = os.fsdecode(os.fspath(meipass)).strip()
        if meipass_str:
            meipass_path = Path(meipass_str)
            if meipass_path.name == "Frameworks":
                resources_pkg = meipass_path.parent / "Resources" / "ebenezer"
                if resources_pkg.is_dir() and not resources_pkg.is_symlink():
                    return resources_pkg
            return meipass_path / "ebenezer"
    return Path(__file__).resolve().parent


STRATEGY_CONFIG_PATH: Path = get_bundle_package_dir() / "data" / "strategies.json"


class InvalidInputError(ValueError):
    """Raised when user-supplied calculator or simulation inputs violate physical or statutory bounds."""


def require_finite_float(
    value: Any,
    label: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    gt: Optional[float] = None,
    unit: str = "",
) -> float:
    """
    Validates that `value` is a finite real number (`int`, `float`, or `numpy` real scalar,
    strictly rejecting `None` and `bool`) within optional `gt`, `min_value`, and `max_value` bounds.
    """
    has_range = min_value is not None and max_value is not None
    if type(value) is not float and type(value) is not int:
        if value is None or isinstance(value, bool) or not isinstance(value, numbers.Real):
            if has_range:
                raise InvalidInputError(
                    f"{label} ({value!r}) must be between {min_value}{unit} and {max_value}{unit}."
                )
            raise InvalidInputError(
                f"{label} must be a finite real number; got {value!r} ({type(value).__name__})."
            )
    val = float(value)
    if not math.isfinite(val):
        if has_range:
            raise InvalidInputError(
                f"{label} ({val}{unit}) must be between {min_value}{unit} and {max_value}{unit}."
            )
        raise InvalidInputError(f"{label} must be finite; got {val}.")
    if gt is not None and val <= gt:
        raise InvalidInputError(f"{label} must be > {gt}{unit}; got {val}{unit}.")
    if has_range and not (min_value <= val <= max_value):
        raise InvalidInputError(
            f"{label} ({val}{unit}) must be between {min_value}{unit} and {max_value}{unit}."
        )
    if min_value is not None and val < min_value:
        if min_value == 0.0:
            raise InvalidInputError(
                f"{label} cannot be negative (must be >= 0.0{unit}); got {val}{unit}."
            )
        raise InvalidInputError(f"{label} must be >= {min_value}{unit}; got {val}{unit}.")
    if max_value is not None and val > max_value:
        raise InvalidInputError(f"{label} must be <= {max_value}{unit}; got {val}{unit}.")
    return val


def require_int(
    value: Any,
    label: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
    allow_integral_float: bool = False,
) -> int:
    """
    Validates that `value` is an integer (`numbers.Integral`, or a finite whole-number `numbers.Real`
    when `allow_integral_float=True`, strictly rejecting `None` and `bool`) within optional bounds.
    """
    has_range = min_value is not None and max_value is not None

    def _type_err() -> InvalidInputError:
        if has_range:
            return InvalidInputError(
                f"{label} ({value!r}) must be an integer between {min_value} and {max_value}."
            )
        return InvalidInputError(
            f"{label} must be an integer; got {value!r} ({type(value).__name__})."
        )

    if type(value) is int:
        ival = value
    else:
        if value is None or isinstance(value, bool):
            raise _type_err()
        if isinstance(value, numbers.Integral):
            ival = int(value)
        elif allow_integral_float and isinstance(value, numbers.Real):
            fval = float(value)
            if not math.isfinite(fval) or not fval.is_integer():
                raise _type_err()
            ival = int(fval)
        else:
            raise _type_err()

    if has_range and not (min_value <= ival <= max_value):
        raise InvalidInputError(
            f"{label} ({ival}) must be an integer between {min_value} and {max_value}."
        )
    if min_value is not None and ival < min_value:
        raise InvalidInputError(f"{label} must be >= {min_value}; got {ival}.")
    if max_value is not None and ival > max_value:
        raise InvalidInputError(f"{label} must be <= {max_value}; got {ival}.")
    return ival


FILING_STATUS_SINGLE = "single"
FILING_STATUS_MARRIED_JOINT = "married_filing_jointly"
FILING_STATUS_MARRIED_FILING_JOINTLY = "married_filing_jointly"
FILING_STATUS_MARRIED_SEP = "married_filing_separately"
FILING_STATUS_MARRIED_FILING_SEPARATELY = "married_filing_separately"
FILING_STATUS_HOH = "head_of_household"
FILING_STATUS_HEAD_OF_HOUSEHOLD = "head_of_household"


class ColumnNames:
    """Canonical lowercase column names for price, yield, and backtest DataFrames."""

    ADJ_CLOSE = "adj_close"
    ADJ_OPEN = "adj_open"
    ADJ_LOW = "adj_low"
    ADJ_HIGH = "adj_high"
    OPEN = "open"
    HIGH = "high"
    LOW = "low"
    CLOSE = "close"
    VOLUME = "volume"
    RISK_FREE_INTEREST_RATE = "risk_free_interest_rate"
    DATE = "date"

    OPEN_DATE = "open_date"
    CLOSE_DATE = "close_date"

    SIGNAL = "signal"
    QUICK_SIGNAL = "quick_signal"
    EQUITY = "equity"
    BENCHMARK = "benchmark"
    NORM_ADJ_CLOSE = "norm_adj_close"
    DAILY_RETURN = "daily_return"
    MOMENTUM = "momentum"

    TICKER = "ticker"
    INDICATOR_V1 = "indicator_v1"
    INDICATOR_V2 = "indicator_v2"


class StrategyID:
    """Canonical strategy identifiers."""

    MA = "STRATEGY_MA"
    EXCESS_RETURN_SMA = "STRATEGY_EXCESS_RETURN_SMA"
    EXCESS_RETURN_MMA = "STRATEGY_EXCESS_RETURN_MMA"
    EXCESS_RETURN_MMA_CA = "STRATEGY_EXCESS_RETURN_MMA_CA"
    BUY_AND_HOLD = "STRATEGY_BUY_AND_HOLD"


class LookbackPeriod(Enum):
    """Canonical multi-period performance evaluation windows."""

    P1Y = ("1Y", 1)
    P3Y = ("3Y", 3)
    P5Y = ("5Y", 5)
    P10Y = ("10Y", 10)
    P20Y = ("20Y", 20)
    FULL = ("Full", 0)

    def __init__(self, label: str, years: int) -> None:
        self._value_ = label
        self.years = years


class DecumulationKeys:
    """
    Canonical field and JSON payload keys for retirement decumulation trajectories,
    multi-account buckets, stochastic wealth cones, and lifecycle summaries.
    """

    # Timeline & Ownership
    YEAR = "year"
    AGE = "age"
    AGES = "ages"
    SPOUSE_AGE = "spouse_age"
    BIRTH_YEAR = "birth_year"
    SPOUSE_BIRTH_YEAR = "spouse_birth_year"
    RETIREMENT_AGE = "retirement_age"
    SPOUSE_RETIREMENT_AGE = "spouse_retirement_age"
    FINAL_AGE = "final_age"
    PLAN_END_AGE = "plan_end_age"
    SPOUSE_PLAN_END_AGE = "spouse_plan_end_age"
    FILING_STATUS = "filing_status"
    HAS_PARTNER = "has_partner"
    HOUSEHOLD_SIZE = "household_size"
    STATE = "state"
    STATE_TAX_RATE = "state_tax_rate"
    LOCAL_TAX_RATE = "local_tax_rate"
    FUTURE_STATE = "future_state"
    FUTURE_STATE_YEAR = "future_state_year"
    EXTEND_SALT_CAP = "extend_salt_cap"
    ASSET_LOCATION_MODE = "asset_location_mode"
    ITEMIZED_DEDUCTION_MODE = "itemized_deduction_mode"
    STARTING_PROPERTY_TAX_ANNUAL = "starting_property_tax_annual"
    STARTING_MORTGAGE_INTEREST_ANNUAL = "starting_mortgage_interest_annual"
    STARTING_CHARITABLE_ANNUAL = "starting_charitable_annual"
    STARTING_MEDICAL_ANNUAL = "starting_medical_annual"
    OVERRIDE_PROPERTY_TAX_ANNUAL = "override_property_tax_annual"
    OVERRIDE_MORTGAGE_INTEREST_ANNUAL = "override_mortgage_interest_annual"
    OVERRIDE_CHARITABLE_ANNUAL = "override_charitable_annual"
    OVERRIDE_MEDICAL_ANNUAL = "override_medical_annual"
    USER_TIMEZONE = "user_timezone"
    ACA_BENCHMARK_PREMIUM = "aca_benchmark_premium"
    MARKET_PREMIUM = "market_premium"
    AVOID_MEDICAID = "avoid_medicaid"
    AVOID_MEDICAID_FOR_NON_SENIORS = "avoid_medicaid_for_non_seniors"
    PRIOR_2YR_MAGI = "prior_2yr_magi"
    PRIOR_1YR_MAGI = "prior_1yr_magi"
    ENABLE_SEPP = "enable_sepp"
    EXTEND_SENIOR_BONUS = "extend_senior_bonus"
    DO_CONVERSIONS = "do_conversions"
    OPTIMIZATION_GOAL = "optimization_goal"
    LEGACY_TAX_RATE = "legacy_tax_rate"
    INFLATION_RATE = "inflation_rate"
    REAL_RETURN = "real_return"
    PORTFOLIO_VOLATILITY = "portfolio_volatility"
    RETIREMENT_RETURN_BASIS = "retirement_return_basis"
    RETURN_HAIRCUT = "return_haircut"
    PROJECTION_DOLLARS_MODE = "projection_dollars_mode"
    R_EFFECTIVE = "r_effective"
    CASH_PERCENT_CASH = "cash_percent_cash"
    IS_RETIRED = "is_retired"
    SPOUSE_IS_RETIRED = "spouse_is_retired"
    PERSON_1_NAME = "person_1_name"
    PERSON_2_NAME = "person_2_name"
    PERSON_1_AGE = "person_1_age"
    PERSON_2_AGE = "person_2_age"
    SPOUSE_AGE_DIFF = "spouse_age_diff"

    # Income, Benefit & Bootstrap Cash-Flow Profile Keys
    RETIREMENT_SPEND_MODE = "retirement_spend_mode"
    PLANNED_RETIREMENT_SPEND = "planned_retirement_spend"
    BOOTSTRAP_THRESHOLD_MONTHS = "bootstrap_threshold_months"
    STARTING_NET_PAY_ANNUAL = "starting_net_pay_annual"
    STARTING_TRAD_CONTRIB_ANNUAL = "starting_trad_contrib_annual"
    STARTING_ROTH_HSA_CONTRIB_ANNUAL = "starting_roth_hsa_contrib_annual"
    STARTING_SPENDING_ANNUAL = "starting_spending_annual"
    JOINT_PAYCHECK_P1_SHARE_PCT = "joint_paycheck_p1_share_pct"
    SS_BENEFIT = "ss_benefit"
    SS_START_AGE = "ss_start_age"
    SS_BENEFIT_START_AGE = "ss_benefit_start_age"
    SPOUSE_SS_BENEFIT = "spouse_ss_benefit"
    SPOUSE_SS_START_AGE = "spouse_ss_start_age"
    SS_ANNUAL_FRA = "ss_annual_fra"
    SS_CLAIM_AGE = "ss_claim_age"
    SPOUSE_SS_ANNUAL_FRA = "spouse_ss_annual_fra"
    SPOUSE_SS_CLAIM_AGE = "spouse_ss_claim_age"
    SS_PIA_1 = "ss_pia_1"
    SS_PIA_2 = "ss_pia_2"
    PENSION_ANNUAL = "pension_annual"
    PENSION_START_AGE = "pension_start_age"
    PENSION_END_AGE = "pension_end_age"
    PENSION_HAS_COLA = "pension_has_cola"
    SPOUSE_PENSION_ANNUAL = "spouse_pension_annual"
    SPOUSE_PENSION_START_AGE = "spouse_pension_start_age"
    SPOUSE_PENSION_END_AGE = "spouse_pension_end_age"
    SPOUSE_PENSION_HAS_COLA = "spouse_pension_has_cola"
    PROFILE_CONFIGURED = "profile_configured"
    ONBOARDING_COMPLETED = "onboarding_completed"
    SUPPLEMENTAL_START_AGE = "supplemental_income_start_age"
    SUPPLEMENTAL_END_AGE = "supplemental_income_end_age"

    # Account Balances, Basis & Allocation Keys
    TRAD_BAL = "trad_bal"
    TRAD_PRIMARY_BAL = "trad_primary_bal"
    TRAD_YOUNGER_BAL = "trad_younger_bal"
    START_TRAD_BAL = "start_trad_bal"
    START_ROTH_BAL = "start_roth_bal"
    START_TAXABLE_BAL = "start_taxable_bal"
    PERSON_1_TRAD_BAL = "person_1_trad_bal"
    PERSON_2_TRAD_BAL = "person_2_trad_bal"
    PRIOR_YEAR_END_TRAD_BAL = "prior_year_end_trad_bal"
    PRIOR_YEAR_END_PERSON_1_TRAD_BAL = "prior_year_end_person_1_trad_bal"
    PRIOR_YEAR_END_PERSON_2_TRAD_BAL = "prior_year_end_person_2_trad_bal"
    YOUNGER_SPOUSE_TRAD_SHARE = "younger_spouse_trad_share"
    ROTH_BAL = "roth_bal"
    TAXABLE_BAL = "taxable_bal"
    CASH_BAL = "cash_bal"
    HSA_BAL = "hsa_bal"
    TAXABLE_BASIS = "taxable_basis"
    TAXABLE_BASIS_TOTAL = "taxable_basis_total"
    TAXABLE_BASIS_PCT = "taxable_basis_pct"
    BENEFICIARY_TRAD_BAL = "beneficiary_trad_bal"
    BENEFICIARY_ROTH_BAL = "beneficiary_roth_bal"
    BENEFICIARY_ACCOUNTS = "beneficiary_accounts"
    TOTAL_BAL = "total_bal"
    OVERALL_ALLOCATION = "overall_allocation"
    BUCKET_ALLOCATIONS = "bucket_allocations"
    TRADITIONAL = "traditional"
    ROTH = "roth"
    TAXABLE = "taxable"
    CASH = "cash"
    STOCK_PCT = "stock_pct"
    BOND_PCT = "bond_pct"
    CASH_PCT = "cash_pct"

    # Annual Cash Flow, Withdrawals & Statutory Tax Keys
    DEPLETED = "depleted"
    TARGET_SPEND = "target_spend"
    ACTUAL_SPEND = "actual_spend"
    PORTFOLIO_SPENDING_FUNDED = "portfolio_spending_funded"
    SHORTFALL = "shortfall"
    CAPEX_NET_FLOW = "capex_net_flow"
    CAPEX_OUTFLOW = "capex_outflow"
    WINDFALL_INFLOW = "windfall_inflow"
    NET_CASH_FLOW = "net_cash_flow"
    ONGOING_SPEND_DELTA = "ongoing_spend_delta"
    NONTAXABLE_INFLOW = "nontaxable_inflow"
    SS_INCOME = "ss_income"
    PENSION_INCOME = "pension_income"
    SUPPLEMENTAL_INCOME = "supplemental_income"
    TAXABLE_INTEREST = "taxable_interest"
    FORCED_RMD = "forced_rmd"
    PERSONAL_FORCED_RMD = "personal_forced_rmd"
    BENEFICIARY_MANDATORY_RMD = "ben_mandatory_rmd"
    BENEFICIARY_VOLUNTARY_DRAW = "ben_voluntary_draw"
    BENEFICIARY_TOTAL_DRAW = "ben_total_draw"
    BENEFICIARY_ROTH_DRAW = "ben_roth_draw"
    BENEFICIARY_ACCOUNT_SCHEDULES = "beneficiary_account_schedules"
    FUNDING_SOURCE = "funding_source"
    QCD_DISTRIBUTION = "qcd_distribution"
    QCD_OUTFLOW = "qcd_outflow"
    QCD_OUTFLOW_P1 = "qcd_outflow_p1"
    QCD_OUTFLOW_P2 = "qcd_outflow_p2"
    QCD_EVENTS = "qcd_events"
    PERSON_1_QCD_YTD = "person_1_qcd_ytd"
    PERSON_2_QCD_YTD = "person_2_qcd_ytd"
    BENEFICIARY_QCD_YTD = "beneficiary_qcd_ytd"
    QCD_YTD = "qcd_ytd"
    PERSON_1_RMD_WITHDRAWN_YTD = "person_1_rmd_withdrawn_ytd"
    PERSON_2_RMD_WITHDRAWN_YTD = "person_2_rmd_withdrawn_ytd"
    BENEFICIARY_RMD_WITHDRAWN_YTD = "beneficiary_rmd_withdrawn_ytd"
    RMD_WITHDRAWN_YTD = "rmd_withdrawn_ytd"
    PERSON_1_ROTH_CONVERTED_YTD = "person_1_roth_converted_ytd"
    PERSON_2_ROTH_CONVERTED_YTD = "person_2_roth_converted_ytd"
    ROTH_CONVERTED_YTD = "roth_converted_ytd"
    PERSON_1_SEPP_WITHDRAWN_YTD = "person_1_sepp_withdrawn_ytd"
    PERSON_2_SEPP_WITHDRAWN_YTD = "person_2_sepp_withdrawn_ytd"
    SEPP_WITHDRAWN_YTD = "sepp_withdrawn_ytd"
    YTD_TAX_ACTION_TRACKER = "ytd_tax_action_tracker"
    PLANNED_CONVERSION = "planned_conversion"
    ACTUAL_CONVERSION = "actual_conversion"
    W_TAXABLE = "w_taxable"
    W_TRAD = "w_trad"
    W_ROTH = "w_roth"
    TOTAL_TRAD_WITHDRAWAL = "total_trad_withdrawal"
    TOTAL_ROTH_WITHDRAWAL = "total_roth_withdrawal"
    TOTAL_TAXABLE_WITHDRAWAL = "total_taxable_withdrawal"
    REALIZED_LTCG = "realized_ltcg"
    MAGI = "magi"
    ACA_MAGI = "aca_magi"
    AGI = "agi"
    FED_TAX = "fed_tax"
    STATE_TAX = "state_tax"
    PENALTY = "penalty"
    HEALTH_COST = "health_cost"
    ACA_SUBSIDY = "aca_subsidy"
    IRMAA_COST = "irmaa_cost"
    IRMAA_TIER = "irmaa_tier"
    TOTAL_TAX = "total_tax"
    TOTAL_FRICTION = "total_friction"
    MARGINAL_RATE = "marginal_rate"

    # Stochastic Cone & Spending Policy Keys
    RETIREMENT_PLANNING_MODE = "retirement_planning_mode"
    SWR_TARGET_PCT = "swr_target_pct"
    SPENDING_POLICY = "spending_policy"
    SPENDING_POLICY_FIXED = "fixed"
    SPENDING_POLICY_DYNAMIC = "dynamic"
    SWR_ADJUSTMENT = "swr_adjustment"
    CHANGE_CAP_UPPER = "change_cap_upper"
    CHANGE_CAP_LOWER = "change_cap_lower"
    WITHDRAWAL_FLOOR = "withdrawal_floor"
    BOND_REAL_RETURN_PCT = "bond_real_return_pct"
    BOND_VOLATILITY_PCT = "bond_volatility_pct"
    BOND_NOMINAL_YIELD_PCT = "bond_nominal_yield_pct"
    CASH_REAL_RETURN_PCT = "cash_real_return_pct"
    CASH_VOLATILITY_PCT = "cash_volatility_pct"
    CASH_NOMINAL_YIELD_PCT = "cash_nominal_yield_pct"
    MC_RUNS = "mc_runs"
    SLIPPAGE_RATE_PCT = "slippage_rate_pct"
    TREND_STRATEGY_OVERRIDES = "trend_strategy_overrides"
    YEARS = "years"
    P5 = "p5"
    P10 = "p10"
    P25 = "p25"
    P50 = "p50"
    P75 = "p75"
    P90 = "p90"
    P95 = "p95"
    AFTER_TAX_P50 = "after_tax_p50"
    SPENDING_YEARS = "spending_years"
    SPENDING_MIN = "spending_min"
    SPENDING_P10 = "spending_p10"
    SPENDING_P25 = "spending_p25"
    SPENDING_P50 = "spending_p50"
    SPENDING_P75 = "spending_p75"
    SPENDING_P90 = "spending_p90"
    SPENDING_MAX = "spending_max"
    PORTFOLIO_INCOME_MIN = "portfolio_income_min"
    PORTFOLIO_INCOME_P10 = "portfolio_income_p10"
    PORTFOLIO_INCOME_P25 = "portfolio_income_p25"
    PORTFOLIO_INCOME_P50 = "portfolio_income_p50"
    PORTFOLIO_INCOME_P75 = "portfolio_income_p75"
    PORTFOLIO_INCOME_P90 = "portfolio_income_p90"
    PORTFOLIO_INCOME_MAX = "portfolio_income_max"
    SPENDING_FLOOR_SERIES = "spending_floor_series"
    FLOOR_DOLLARS = "floor_dollars"
    FLOOR_PCT = "floor_pct"
    MEDIAN_FLOOR_STREAK = "median_floor_streak"
    P90_FLOOR_STREAK = "p90_floor_streak"
    MAX_FLOOR_STREAK = "max_floor_streak"
    FLOOR_EXPOSURE_PCT = "floor_exposure_pct"
    SURVIVAL_RATE_PCT = "survival_rate_pct"
    DEPLETION_PROBABILITY_PCT = "depletion_probability_pct"
    MEDIAN_TERMINAL_WEALTH = "median_terminal_wealth"
    FAILURE_COUNT = "failure_count"
    TOTAL_RUNS = "total_runs"
    FAILURE_MIN = "failure_min"
    FAILURE_MAX = "failure_max"
    FAILURE_PATHS = "failure_paths"

    # Lifecycle Adapter Payload Keys
    TRAJECTORY = "trajectory"
    NAIVE_TRAJECTORY = "naive_trajectory"
    RETIREMENT_YEAR_1 = "retirement_year_1"
    RETIREMENT_WEALTH_CONE = "retirement_wealth_cone"
    NAIVE_RETIREMENT_WEALTH_CONE = "naive_retirement_wealth_cone"
    TWO_PERSON_CONTEXT = "two_person_context"
    SUMMARY = "summary"
    TERMINAL_WEALTH_OPTIMAL = "terminal_wealth_optimal"
    TERMINAL_WEALTH_NAIVE = "terminal_wealth_naive"
    OPTIMIZATION_ALPHA = "optimization_alpha"
    RETIREE_SPENDABLE_OPTIMAL = "retiree_spendable_optimal"
    RETIREE_SPENDABLE_NAIVE = "retiree_spendable_naive"
    RETIREE_SPENDABLE_DELTA = "retiree_spendable_delta"
    RETIREE_EFF_TAX_RATE_PCT = "retiree_eff_tax_rate_pct"
    LIFETIME_SPEND_OPTIMAL = "lifetime_spend_optimal"
    LIFETIME_SPEND_NAIVE = "lifetime_spend_naive"
    LIFETIME_SPEND_DELTA = "lifetime_spend_delta"
    TOTAL_ROTH_CONVERSIONS = "total_roth_conversions"
    LIFETIME_TAX_OPTIMAL = "lifetime_tax_optimal"
    LIFETIME_TAX_NAIVE = "lifetime_tax_naive"
    LIFETIME_TAX_SAVINGS = "lifetime_tax_savings"
    LIFETIME_IRMAA_SURCHARGES = "lifetime_irmaa_surcharges"
    LIFETIME_ACA_SUBSIDIES = "lifetime_aca_subsidies"
    SOLVENCY_PASSED = "solvency_passed"
    MONTE_CARLO_SURVIVAL_RATE_PCT = "monte_carlo_survival_rate_pct"
    OPT_ANNUAL_SPEND_MIN = "opt_annual_spend_min"
    OPT_ANNUAL_SPEND_MEDIAN = "opt_annual_spend_median"
    OPT_ANNUAL_SPEND_MAX = "opt_annual_spend_max"
    NAIVE_ANNUAL_SPEND_MIN = "naive_annual_spend_min"
    NAIVE_ANNUAL_SPEND_MEDIAN = "naive_annual_spend_median"
    NAIVE_ANNUAL_SPEND_MAX = "naive_annual_spend_max"
    OPT_PORTFOLIO_INCOME_MIN = "opt_portfolio_income_min"
    OPT_PORTFOLIO_INCOME_MEDIAN = "opt_portfolio_income_median"
    OPT_PORTFOLIO_INCOME_MAX = "opt_portfolio_income_max"
    NAIVE_PORTFOLIO_INCOME_MIN = "naive_portfolio_income_min"
    NAIVE_PORTFOLIO_INCOME_MEDIAN = "naive_portfolio_income_median"
    NAIVE_PORTFOLIO_INCOME_MAX = "naive_portfolio_income_max"
    LIABILITY_BAL = "liability_bal"
    DEBT_PAYMENTS = "debt_payments"
    DP_PRECISION = "dp_precision"
    DP_CAN_REFINE = "dp_can_refine"


class DataAliases:
    """Mapping of external data source column aliases to canonical ColumnNames."""

    MAPPINGS: Dict[str, List[str]] = {
        ColumnNames.DATE: ["Date", "date", "DateTime", "Timestamp", "Year-Month", "datetime"],
        ColumnNames.ADJ_CLOSE: ["Adj Close", "AdjClose", "adj_close"],
        ColumnNames.ADJ_OPEN: ["Adj Open", "AdjOpen", "adj_open"],
        ColumnNames.ADJ_LOW: ["Adj Low", "AdjLow", "adj_low"],
        ColumnNames.ADJ_HIGH: ["Adj High", "AdjHigh", "adj_high"],
        ColumnNames.OPEN: ["Open", "open"],
        ColumnNames.HIGH: ["High", "high"],
        ColumnNames.LOW: ["Low", "low"],
        ColumnNames.CLOSE: ["Close", "close"],
        ColumnNames.VOLUME: ["Volume", "volume", "Vol", "vol"],
        ColumnNames.RISK_FREE_INTEREST_RATE: [
            "us3m",
            "risk_free_interest_rate",
            "DGS3MO",
            "US3M",
            "US10YR",
            "us10yr",
        ],
        ColumnNames.NORM_ADJ_CLOSE: ["norm_adj_close", "NominalTotalReturn"],
    }


# Strategy, Style & Macro Constants
MAX_CPI_FORWARD_STALENESS_DAYS: int = 90

STRATEGY_MA: str = StrategyID.MA
STRATEGY_EXCESS_RETURN_SMA: str = StrategyID.EXCESS_RETURN_SMA
STRATEGY_EXCESS_RETURN_MMA: str = StrategyID.EXCESS_RETURN_MMA
STRATEGY_EXCESS_RETURN_MMA_CA: str = StrategyID.EXCESS_RETURN_MMA_CA
STRATEGY_BUY_AND_HOLD: str = StrategyID.BUY_AND_HOLD

CASH_ALTERNATIVE_TICKERS: List[str] = ["FLOT", "SHV", "BIL"]
DEFAULT_CASH_TICKER: str = "BIL"
CASH_SENTINEL: str = "CASH"
CASH_ALT_SLIPPAGE_RATE: float = 0.0001

SURVIVAL_FLOOR_DOLLARS: int = 1000
MAX_FAILURE_PATH_LINES: int = 60

# Calculator & Stochastic Decumulation Validation Bounds
CALC_DEFAULT_CASH_PERCENT_CASH: float = 50.0
CALC_DEFAULT_INFLATION_RATE: float = 0.025
CALC_DEFAULT_TAXABLE_BASIS_PCT: float = 80.0
CALC_DEFAULT_CHANGE_CAP_LOWER: float = 2.5
CALC_DEFAULT_CHANGE_CAP_UPPER: float = 5.0
CALC_DEFAULT_SWR_ADJUSTMENT: float = 50.0
CALC_DEFAULT_WITHDRAWAL_FLOOR: float = 90.0

CALC_MAX_CHANGE_CAP: float = 50.0
CALC_MAX_INFLATION_RATE: float = 0.20
CALC_MAX_REAL_RETURN: float = 100.0
CALC_MAX_SWR_ADJUSTMENT: float = 200.0
CALC_MAX_VOLATILITY: float = 100.0
CALC_MAX_WITHDRAWAL_FLOOR: float = 100.0

CALC_MIN_CHANGE_CAP: float = 0.0
CALC_MIN_INFLATION_RATE: float = 0.0
CALC_MIN_REAL_RETURN: float = -50.0
CALC_MIN_SWR_ADJUSTMENT: float = 0.0
CALC_MIN_VOLATILITY: float = 0.0
CALC_MIN_WITHDRAWAL_FLOOR: float = 0.0

PROFILE_MIN_RETIREMENT_AGE: int = 18
PROFILE_MAX_RETIREMENT_AGE: int = 110
PROFILE_MIN_PLAN_END_AGE: int = 50
PROFILE_MAX_PLAN_END_AGE: int = 120
PROFILE_MIN_SS_CLAIM_AGE: int = 62
PROFILE_MAX_SS_CLAIM_AGE: int = 70
PROFILE_MIN_PENSION_START_AGE: int = 18
PROFILE_MAX_PENSION_START_AGE: int = 110
PROFILE_MIN_PENSION_END_AGE: int = 18
PROFILE_MAX_PENSION_END_AGE: int = 120
PROFILE_MIN_HOUSEHOLD_SIZE: int = 1
PROFILE_MAX_HOUSEHOLD_SIZE: int = 12
PROFILE_MIN_STATE_TAX_RATE_PCT: float = 0.0
PROFILE_MAX_STATE_TAX_RATE_PCT: float = 20.0
PROFILE_MIN_LOCAL_TAX_RATE_PCT: float = 0.0
PROFILE_MAX_LOCAL_TAX_RATE_PCT: float = 20.0
PROFILE_MIN_FUTURE_STATE_YEAR: int = 2020
PROFILE_MAX_FUTURE_STATE_YEAR: int = 2150
PROFILE_MIN_SWR_TARGET_PCT: float = 0.5
PROFILE_MAX_SWR_TARGET_PCT: float = 15.0
PROFILE_MIN_MMA_BAND_WEIGHT_PCT: float = 0.0
PROFILE_MAX_MMA_BAND_WEIGHT_PCT: float = 100.0
PROFILE_MAX_MONETARY_ANNUAL: float = 100_000_000.0
PROFILE_MAX_CONTRIB_ANNUAL: float = 10_000_000.0
PROFILE_MAX_ACA_BENCHMARK_PREMIUM: float = 10_000_000.0
PROFILE_MAX_PRIOR_MAGI: float = 1_000_000_000.0
PROFILE_MAX_JOINT_PAYCHECK_SHARE_PCT: float = 100.0
PROFILE_MAX_NAME_LENGTH: int = 64
PROFILE_MAX_TRACKED_TICKERS_LENGTH: int = 256
ACCOUNT_MAX_NAME_LENGTH: int = 200
CAPEX_MIN_YEAR: int = 1900
CAPEX_MAX_YEAR: int = 2200
CAPEX_MAX_RECURRENCE_YEARS: int = 100
TRANSACTIONS_MAX_UPLOAD_BYTES: int = 64 * 1024 * 1024
BACKUP_DEFAULT_MAX_UPLOAD_MB: int = 256

ERROR_VERIFICATION_FAILURE: str = (
    "Trajectory verification failed double-entry cash conservation or physical balance invariants."
)


def get_default_data_dir() -> Path:
    """
    Resolves `EBENEZER_DATA_DIR` dynamically (respecting runtime monkeypatches),
    defaulting to the platform user-data directory when unset:
      - macOS (`darwin`): `~/Library/Application Support/Ebenezer Money`
      - Windows (`win32`): `%LOCALAPPDATA%\\Ebenezer Money` (fallback `~/AppData/Local/Ebenezer Money`)
      - Linux / POSIX: `~/.ebenezer`
    """
    env_dir = os.environ.get("EBENEZER_DATA_DIR", "").strip()
    if env_dir:
        return Path(os.path.expanduser(env_dir))
    if sys.platform == "darwin":
        return Path(os.path.expanduser("~")) / "Library" / "Application Support" / APP_NAME
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / APP_NAME
        user_profile = os.environ.get("USERPROFILE", "").strip()
        win_home = Path(user_profile) if user_profile else Path(os.path.expanduser("~"))
        return win_home / "AppData" / "Local" / APP_NAME
    return Path(os.path.expanduser("~")) / ".ebenezer"


def get_default_db_path() -> Path:
    """Resolves `EBENEZER_DB_PATH` dynamically (respecting runtime monkeypatches)."""
    return Path(os.environ.get("EBENEZER_DB_PATH", str(get_default_data_dir() / "ebenezer.db")))


def get_default_snapshot_path() -> Path:
    """Resolves `EBENEZER_SNAPSHOT_PATH` dynamically (respecting runtime monkeypatches)."""
    return Path(
        os.environ.get("EBENEZER_SNAPSHOT_PATH", str(get_default_data_dir() / "dashboard_snapshot.json"))
    )


POSIX_PRIVATE_DIR_MODE: int = 0o700
POSIX_PRIVATE_FILE_MODE: int = 0o600

TRADING_DAYS_PER_YEAR: int = 252
DEFAULT_INFLATION_RATE: float = 0.025
DEFAULT_SLIPPAGE_RATE: float = 0.0005
DEFAULT_SLIPPAGE_RATE_PCT: float = 0.05
CALC_MIN_SLIPPAGE_RATE_PCT: float = 0.0
CALC_MAX_SLIPPAGE_RATE_PCT: float = 5.0

DEFAULT_MC_SEED: int = 42
DEFAULT_MC_RUNS: int = 250
CALC_MIN_MC_RUNS: int = 50
CALC_MAX_MC_RUNS: int = 2000

DEFAULT_BOND_REAL_RETURN_PCT: float = 1.8
DEFAULT_BOND_VOLATILITY_PCT: float = 5.5
DEFAULT_CASH_REAL_RETURN_PCT: float = 0.5
DEFAULT_CASH_VOLATILITY_PCT: float = 1.0

DEFAULT_DO_CONVERSIONS: bool = True
DEFAULT_EXTEND_SENIOR_BONUS: bool = False
DEFAULT_EXTEND_SALT_CAP: bool = False
DEFAULT_LEGACY_TAX_RATE_DEC: float = 0.24
DEFAULT_STATE_CODE: str = "CO"
DEFAULT_STATE_TAX_RATE_PCT: float = 4.4
DEFAULT_LOCAL_TAX_RATE_PCT: float = 0.0
DEFAULT_FUTURE_STATE: str = ""
ASSET_LOCATION_MODE_TAX_EFFICIENT: str = "tax_efficient"
ASSET_LOCATION_MODE_UNIFORM: str = "uniform"
VALID_ASSET_LOCATION_MODES: Tuple[str, ...] = (
    ASSET_LOCATION_MODE_TAX_EFFICIENT,
    ASSET_LOCATION_MODE_UNIFORM,
)
DEFAULT_ASSET_LOCATION_MODE: str = ASSET_LOCATION_MODE_TAX_EFFICIENT
ITEMIZED_DEDUCTION_MODE_FROM_REGISTER: str = "from_register"
ITEMIZED_DEDUCTION_MODE_CUSTOM_OVERRIDE: str = "custom_override"
VALID_ITEMIZED_DEDUCTION_MODES: Tuple[str, ...] = (
    ITEMIZED_DEDUCTION_MODE_FROM_REGISTER,
    ITEMIZED_DEDUCTION_MODE_CUSTOM_OVERRIDE,
)
DEFAULT_ITEMIZED_DEDUCTION_MODE: str = ITEMIZED_DEDUCTION_MODE_FROM_REGISTER
IRC_163H3_MORTGAGE_CAP_DEFAULT: float = 750_000.0
IRC_163H3_MORTGAGE_CAP_MFS: float = 375_000.0
DEFAULT_SWR_TARGET_PCT: float = 4.0
DEFAULT_ACA_BENCHMARK_SINGLE: float = 8_400.0
DEFAULT_ACA_BENCHMARK_PREMIUM: float = 16_800.0
DEFAULT_PERSON_1_AGE: int = 48
DEFAULT_PERSON_2_AGE: int = 46
DEFAULT_RETIREMENT_AGE_USER: int = 54
DEFAULT_PLAN_END_AGE: int = 95
DEFAULT_SS_CLAIM_AGE: int = 67
DEFAULT_SS_ANNUAL_FRA_P1: float = 0.0
DEFAULT_SS_ANNUAL_FRA_P2: float = 0.0
DEFAULT_PENSION_START_AGE: int = 65

RETIREMENT_SPEND_MODE_MATCH_CURRENT: str = "match_current"
RETIREMENT_SPEND_MODE_PLANNED_BUDGET: str = "planned_budget"
VALID_RETIREMENT_SPEND_MODES: FrozenSet[str] = frozenset(
    {RETIREMENT_SPEND_MODE_MATCH_CURRENT, RETIREMENT_SPEND_MODE_PLANNED_BUDGET}
)
DEFAULT_RETIREMENT_SPEND_MODE: str = RETIREMENT_SPEND_MODE_MATCH_CURRENT

RETIREMENT_PLANNING_MODE_FIXED_BOTH: str = "fixed_both"
RETIREMENT_PLANNING_MODE_SOLVE_AGE: str = "solve_age"
RETIREMENT_PLANNING_MODE_SOLVE_SPEND: str = "solve_spend"
VALID_RETIREMENT_PLANNING_MODES: Tuple[str, ...] = (
    RETIREMENT_PLANNING_MODE_FIXED_BOTH,
    RETIREMENT_PLANNING_MODE_SOLVE_AGE,
    RETIREMENT_PLANNING_MODE_SOLVE_SPEND,
)
DEFAULT_RETIREMENT_PLANNING_MODE: str = RETIREMENT_PLANNING_MODE_FIXED_BOTH

VALID_BOOTSTRAP_THRESHOLD_MONTHS: Tuple[int, ...] = (0, 3, 6, 12)
DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS: int = 12
DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT: float = 50.0

VALID_CAPEX_ORIGINS: FrozenSet[str] = frozenset(
    {"planned_future", "pre_existing_asset", "register_linked"}
)
CAPEX_FUNDING_STANDARD: str = "standard"
CAPEX_FUNDING_QCD: str = "qcd"
VALID_CAPEX_FUNDING_SOURCES: FrozenSet[str] = frozenset(
    {CAPEX_FUNDING_STANDARD, CAPEX_FUNDING_QCD}
)
VALID_CAPEX_OWNERS: FrozenSet[str] = frozenset({"person_1", "person_2"})
ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES: Tuple[str, ...] = (
    "checking",
    "savings",
    "cash",
    "taxable",
)
LIMIT_QCD_PER_PERSON_2026: float = 111_000.0
QCD_ELIGIBLE_AGE: int = 70

DEFAULT_DAILY_UPDATE_TIME: str = "16:30"
DEFAULT_USER_TIMEZONE: str = "America/New_York"
USER_TIMEZONE_MAX_LEN: int = 64
COMMON_USER_TIMEZONES: Tuple[Tuple[str, str], ...] = (
    ("America/New_York", "Eastern — America/New_York"),
    ("America/Chicago", "Central — America/Chicago"),
    ("America/Denver", "Mountain — America/Denver"),
    ("America/Phoenix", "Arizona — America/Phoenix"),
    ("America/Los_Angeles", "Pacific — America/Los_Angeles"),
    ("America/Anchorage", "Alaska — America/Anchorage"),
    ("Pacific/Honolulu", "Hawaii — Pacific/Honolulu"),
    ("Europe/London", "UK — Europe/London"),
    ("Europe/Paris", "Central Europe — Europe/Paris"),
    ("Asia/Tokyo", "Japan — Asia/Tokyo"),
    ("Australia/Sydney", "Sydney — Australia/Sydney"),
    ("UTC", "UTC"),
)
DEFAULT_MARKET_POLL_INTERVAL: str = "Daily"
DEFAULT_INTRADAY_POLL_INTERVAL: str = "1h"
DEFAULT_PROJECTION_POLL_INTERVAL: str = "Daily"
DEFAULT_ENABLE_SIMPLEFIN: bool = False

GUIDE_CORE_ETF_UNIVERSE: Tuple[str, ...] = (
    "AGG",
    "AVUV",
    "BIL",
    "BND",
    "BNDX",
    "DBC",
    "DIA",
    "GLD",
    "IAU",
    "IEF",
    "IWM",
    "IWN",
    "PDBC",
    "QQQ",
    "RSP",
    "SCHD",
    "SHV",
    "SHY",
    "SLYV",
    "SPY",
    "TFLO",
    "TLT",
    "UUP",
    "VBR",
    "VEA",
    "VIG",
    "VNQ",
    "VOO",
    "VT",
    "VTI",
    "VTIP",
    "VWO",
    "VXUS",
    "VYM",
    "XLI",
    "XLK",
    "XLV",
)

BACKTEST_INDEX_BASE_DOLLARS: float = 10_000.0
FALLBACK_RISK_FREE_RATE: float = 0.04

TREND_ASSET_CATEGORIES: Tuple[str, ...] = (
    "stock-etfs",
    "bond-etfs",
    "stocks-large-cap",
    "alternative-assets",
)
TREND_ASSET_CATEGORY_LABELS: Dict[str, str] = {
    "stock-etfs": "Stock ETFs",
    "bond-etfs": "Bond ETFs",
    "stocks-large-cap": "Large-Cap Stocks",
    "alternative-assets": "Alternative Assets",
}
CALC_MIN_TREND_WINDOW: int = 2
CALC_MAX_TREND_WINDOW: int = 1000
CALC_MIN_STOP_LOSS: float = 0.50
CALC_MAX_STOP_LOSS: float = 1.00

# Canonical Account Types
ACCOUNT_TYPE_CHECKING = "checking"
ACCOUNT_TYPE_SAVINGS = "savings"
ACCOUNT_TYPE_CASH = "cash"
ACCOUNT_TYPE_TAXABLE = "taxable"
ACCOUNT_TYPE_TRADITIONAL = "traditional"
ACCOUNT_TYPE_ROTH = "roth"
ACCOUNT_TYPE_HSA = "hsa"
ACCOUNT_TYPE_CREDIT_CARD = "credit_card"
ACCOUNT_TYPE_LOAN = "loan"
ACCOUNT_TYPE_OTHER_ASSET = "other_asset"

VALID_ACCOUNT_TYPES: Set[str] = {
    ACCOUNT_TYPE_CHECKING,
    ACCOUNT_TYPE_SAVINGS,
    ACCOUNT_TYPE_CASH,
    ACCOUNT_TYPE_TAXABLE,
    ACCOUNT_TYPE_TRADITIONAL,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_HSA,
    ACCOUNT_TYPE_CREDIT_CARD,
    ACCOUNT_TYPE_LOAN,
    ACCOUNT_TYPE_OTHER_ASSET,
}

CASH_ACCOUNT_TYPES: Set[str] = {
    ACCOUNT_TYPE_CHECKING,
    ACCOUNT_TYPE_SAVINGS,
    ACCOUNT_TYPE_CASH,
}

INVESTMENT_ACCOUNT_TYPES: Set[str] = {
    ACCOUNT_TYPE_TAXABLE,
    ACCOUNT_TYPE_TRADITIONAL,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_HSA,
}

TAX_SHELTERED_ACCOUNT_TYPES: Set[str] = {
    ACCOUNT_TYPE_TRADITIONAL,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_HSA,
}

INDIVIDUAL_ONLY_ACCOUNT_TYPES: Set[str] = {
    ACCOUNT_TYPE_TRADITIONAL,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_HSA,
}

LIABILITY_ACCOUNT_TYPES: Set[str] = {
    ACCOUNT_TYPE_CREDIT_CARD,
    ACCOUNT_TYPE_LOAN,
}

# Canonical Beneficiary (Inherited) IRA Distribution Rules (SECURE 2.0 / T.D. 10001)
BENEFICIARY_RULE_NONE = ""
BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL = "ten_year_no_annual"
BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD = "ten_year_annual_rmd"
BENEFICIARY_RULE_LIFETIME_STRETCH = "lifetime_stretch"
VALID_BENEFICIARY_RULES: FrozenSet[str] = frozenset({
    BENEFICIARY_RULE_NONE,
    BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
    BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
    BENEFICIARY_RULE_LIFETIME_STRETCH,
})
INHERITABLE_ACCOUNT_TYPES: FrozenSet[str] = frozenset({
    ACCOUNT_TYPE_TRADITIONAL,
    ACCOUNT_TYPE_ROTH,
})

# Account Ownership (Person 1, Person 2, Joint)
ACCOUNT_OWNER_PERSON_1 = "person_1"
ACCOUNT_OWNER_PERSON_2 = "person_2"
ACCOUNT_OWNER_JOINT = "joint"
VALID_ACCOUNT_OWNERS: Set[str] = {
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_OWNER_JOINT,
}

# Asset Classes
ASSET_CLASS_STOCK = "stock"
ASSET_CLASS_BOND = "bond"
ASSET_CLASS_CASH = "cash"
VALID_ASSET_CLASSES: Set[str] = {ASSET_CLASS_STOCK, ASSET_CLASS_BOND, ASSET_CLASS_CASH}

BOND_TICKERS: Set[str] = {
    "BND",
    "AGG",
    "TLT",
    "IEF",
    "SHY",
    "TIP",
    "VTIP",
    "VGIT",
    "LQD",
    "HYG",
    "BNDX",
    "MUB",
}

CASH_TICKERS: Set[str] = {
    "CASH",
    "BIL",
    "SGOV",
    "SHV",
    "USFR",
    "TFLO",
    "FLOT",
}


# Canonical Unified Register Entry Types (Quicken-Style Single Ledger)
TX_TYPE_CASH_OUT = "cash_out"
TX_TYPE_CASH_IN = "cash_in"
TX_TYPE_TRANSFER = "transfer"
TX_TYPE_OPENING_CASH = "opening_cash"
TX_TYPE_BALANCE_ADJUSTMENT = "balance_adjustment"
TX_TYPE_BUY = "buy"
TX_TYPE_SELL = "sell"
TX_TYPE_REINVEST_DIV = "reinvest_div"
TX_TYPE_SHARES_IN = "shares_in"
TX_TYPE_SHARES_OUT = "shares_out"
TX_TYPE_STOCK_SPLIT = "stock_split"

VALID_TX_TYPES: Set[str] = {
    TX_TYPE_CASH_OUT,
    TX_TYPE_CASH_IN,
    TX_TYPE_TRANSFER,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_BALANCE_ADJUSTMENT,
    TX_TYPE_BUY,
    TX_TYPE_SELL,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
}

SECURITY_TX_TYPES: Set[str] = {
    TX_TYPE_BUY,
    TX_TYPE_SELL,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
}

# Statement-as-Truth Reconciliation Provenance & Status Constants
ENTRY_SOURCE_USER_ENTERED = "user_entered"
ENTRY_SOURCE_DOWNLOADED = "downloaded"
ENTRY_SOURCE_SYSTEM_ADJUSTMENT = "system_adjustment"

VALID_ENTRY_SOURCES: Set[str] = {
    ENTRY_SOURCE_USER_ENTERED,
    ENTRY_SOURCE_DOWNLOADED,
    ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
}

RECONCILE_STATUS_ACTIVE = "active"
RECONCILE_STATUS_SUPERSEDED = "superseded"

VALID_RECONCILE_STATUSES: Set[str] = {
    RECONCILE_STATUS_ACTIVE,
    RECONCILE_STATUS_SUPERSEDED,
}

MARKET_PRICE_SOURCE_ARCHIVE_SPOT = "archive_spot"

# Unified SQLite `category_rules` Flow Groups, Tax Schedule / Form Groups, Seed Rows & Import Boundary Aliases
FLOW_GROUP_ESSENTIAL: str = "essential"
FLOW_GROUP_DISCRETIONARY: str = "discretionary"
FLOW_GROUP_NON_RECURRING: str = "non_recurring"
FLOW_GROUP_EARNED_INCOME: str = "earned_income"
FLOW_GROUP_SOCIAL_SECURITY: str = "social_security"
FLOW_GROUP_PENSION_ANNUITY: str = "pension_annuity"
FLOW_GROUP_YIELD_INCOME: str = "yield_income"
FLOW_GROUP_OTHER_INFLOW: str = "other_inflow"
FLOW_GROUP_RETIREMENT_CONTRIBUTION: str = "retirement_contribution"
FLOW_GROUP_RETIREMENT_DISTRIBUTION: str = "retirement_distribution"
FLOW_GROUP_LEDGER_SYSTEM: str = "ledger_system"

SPENDING_CATEGORY_FLOW_GROUPS: FrozenSet[str] = frozenset(
    {
        FLOW_GROUP_ESSENTIAL,
        FLOW_GROUP_DISCRETIONARY,
        FLOW_GROUP_NON_RECURRING,
    }
)
INCOME_CATEGORY_FLOW_GROUPS: FrozenSet[str] = frozenset(
    {
        FLOW_GROUP_EARNED_INCOME,
        FLOW_GROUP_SOCIAL_SECURITY,
        FLOW_GROUP_PENSION_ANNUITY,
        FLOW_GROUP_YIELD_INCOME,
        FLOW_GROUP_OTHER_INFLOW,
    }
)
USER_EDITABLE_CATEGORY_FLOW_GROUPS: FrozenSet[str] = (
    SPENDING_CATEGORY_FLOW_GROUPS | INCOME_CATEGORY_FLOW_GROUPS
)
SYSTEM_ONLY_CATEGORY_FLOW_GROUPS: FrozenSet[str] = frozenset(
    {
        FLOW_GROUP_RETIREMENT_CONTRIBUTION,
        FLOW_GROUP_RETIREMENT_DISTRIBUTION,
        FLOW_GROUP_LEDGER_SYSTEM,
    }
)
VALID_CATEGORY_FLOW_GROUPS: FrozenSet[str] = (
    USER_EDITABLE_CATEGORY_FLOW_GROUPS | SYSTEM_ONLY_CATEGORY_FLOW_GROUPS
)

TAX_GROUP_NONE: str = "none"
TAX_GROUP_CHARITABLE: str = "charitable"
TAX_GROUP_MEDICAL: str = "medical"
TAX_GROUP_PROPERTY_TAX: str = "property_tax"
TAX_GROUP_STATE_LOCAL_TAX: str = "state_local_tax"
TAX_GROUP_MORTGAGE_INTEREST: str = "mortgage_interest"
TAX_GROUP_FEDERAL_INCOME_TAX: str = "federal_income_tax"
TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA: str = "form_8606_nondeductible_ira"
TAX_GROUP_SCHED_C_BUSINESS: str = "sched_c_business"
TAX_GROUP_SCHED_E_RENTAL: str = "sched_e_rental"
TAX_GROUP_CHILDCARE_2441: str = "childcare_2441"
TAX_GROUP_EDUCATION_8863_529: str = "education_8863_529"
TAX_GROUP_ADJUSTMENTS_AND_CREDITS: str = "adjustments_and_credits"

VALID_CATEGORY_TAX_GROUPS: FrozenSet[str] = frozenset(
    {
        TAX_GROUP_NONE,
        TAX_GROUP_CHARITABLE,
        TAX_GROUP_MEDICAL,
        TAX_GROUP_PROPERTY_TAX,
        TAX_GROUP_STATE_LOCAL_TAX,
        TAX_GROUP_MORTGAGE_INTEREST,
        TAX_GROUP_FEDERAL_INCOME_TAX,
        TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA,
        TAX_GROUP_SCHED_C_BUSINESS,
        TAX_GROUP_SCHED_E_RENTAL,
        TAX_GROUP_CHILDCARE_2441,
        TAX_GROUP_EDUCATION_8863_529,
        TAX_GROUP_ADJUSTMENTS_AND_CREDITS,
    }
)

CATEGORY_FLOW_GROUP_OPTIONS: Tuple[Dict[str, Any], ...] = (
    {"value": FLOW_GROUP_ESSENTIAL, "label": "Essential expense", "optgroup": "Spending", "system_only": False},
    {"value": FLOW_GROUP_DISCRETIONARY, "label": "Discretionary expense", "optgroup": "Spending", "system_only": False},
    {"value": FLOW_GROUP_NON_RECURRING, "label": "Non-recurring / excluded expense", "optgroup": "Spending", "system_only": False},
    {"value": FLOW_GROUP_EARNED_INCOME, "label": "Earned salary, wages & business income", "optgroup": "Income", "system_only": False},
    {"value": FLOW_GROUP_SOCIAL_SECURITY, "label": "Social Security benefits", "optgroup": "Income", "system_only": False},
    {"value": FLOW_GROUP_PENSION_ANNUITY, "label": "Pension & annuity income", "optgroup": "Income", "system_only": False},
    {"value": FLOW_GROUP_YIELD_INCOME, "label": "Dividends & interest income", "optgroup": "Income", "system_only": False},
    {"value": FLOW_GROUP_OTHER_INFLOW, "label": "Rental, refund & other inflows", "optgroup": "Income", "system_only": False},
    {"value": FLOW_GROUP_RETIREMENT_CONTRIBUTION, "label": "Retirement & HSA contribution", "optgroup": "Protected System", "system_only": True},
    {"value": FLOW_GROUP_RETIREMENT_DISTRIBUTION, "label": "Retirement distribution / conversion", "optgroup": "Protected System", "system_only": True},
    {"value": FLOW_GROUP_LEDGER_SYSTEM, "label": "Double-entry & account mechanics", "optgroup": "Protected System", "system_only": True},
)

CATEGORY_TAX_GROUP_OPTIONS: Tuple[Dict[str, Any], ...] = (
    {"value": TAX_GROUP_NONE, "label": "Not tax-related", "optgroup": "Not Tax-Related", "system_only": False},
    {"value": TAX_GROUP_CHARITABLE, "label": "Schedule A — Charitable Giving", "optgroup": "Schedule A — Itemized Deductions", "system_only": False},
    {"value": TAX_GROUP_MEDICAL, "label": "Schedule A / Form 8889 — Medical & Healthcare", "optgroup": "Schedule A — Itemized Deductions", "system_only": False},
    {"value": TAX_GROUP_PROPERTY_TAX, "label": "Schedule A — Property & Real Estate Taxes", "optgroup": "Schedule A — Itemized Deductions", "system_only": False},
    {"value": TAX_GROUP_STATE_LOCAL_TAX, "label": "Schedule A — State & Local Taxes (SALT)", "optgroup": "Schedule A — Itemized Deductions", "system_only": False},
    {"value": TAX_GROUP_MORTGAGE_INTEREST, "label": "Schedule A — Home Mortgage Interest", "optgroup": "Schedule A — Itemized Deductions", "system_only": False},
    {"value": TAX_GROUP_FEDERAL_INCOME_TAX, "label": "Form 1040 / 1040-ES — Federal Income Taxes", "optgroup": "Tax Payments & IRA Basis", "system_only": False},
    {"value": TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA, "label": "Form 8606 — Non-Deductible IRA Basis", "optgroup": "Tax Payments & IRA Basis", "system_only": True},
    {"value": TAX_GROUP_SCHED_C_BUSINESS, "label": "Schedule C — Self-Employment & Business", "optgroup": "Business & Rental Schedules", "system_only": False},
    {"value": TAX_GROUP_SCHED_E_RENTAL, "label": "Schedule E — Rental Property & Royalties", "optgroup": "Business & Rental Schedules", "system_only": False},
    {"value": TAX_GROUP_CHILDCARE_2441, "label": "Form 2441 — Child & Dependent Care", "optgroup": "Tax Credits, Education & Adjustments", "system_only": False},
    {"value": TAX_GROUP_EDUCATION_8863_529, "label": "Form 8863 / 529 — Education & Tuition", "optgroup": "Tax Credits, Education & Adjustments", "system_only": False},
    {"value": TAX_GROUP_ADJUSTMENTS_AND_CREDITS, "label": "Schedule 1 / Credits — Adjustments & Energy", "optgroup": "Tax Credits, Education & Adjustments", "system_only": False},
)

# Canonical SQLite starter seed rows: (category_key, display_name, flow_group, tax_group, is_system)
CANONICAL_SEED_CATEGORIES: Tuple[Tuple[str, str, str, str, bool], ...] = (
    # User-editable Essential Spending
    ("housing", "Housing & Home", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    ("mortgage", "Mortgage", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    ("rent", "Rent", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    ("property_tax", "Property Tax", FLOW_GROUP_ESSENTIAL, TAX_GROUP_PROPERTY_TAX, False),
    ("utilities", "Utilities & Internet", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    ("groceries", "Groceries", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    ("healthcare", "Healthcare & Medical", FLOW_GROUP_ESSENTIAL, TAX_GROUP_MEDICAL, False),
    ("insurance", "Insurance", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    ("transportation", "Auto & Transportation", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    ("childcare", "Childcare & Education", FLOW_GROUP_ESSENTIAL, TAX_GROUP_CHILDCARE_2441, False),
    ("taxes", "Taxes", FLOW_GROUP_ESSENTIAL, TAX_GROUP_STATE_LOCAL_TAX, False),
    ("essential", "General Essential", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    ("uncategorized", "Uncategorized", FLOW_GROUP_ESSENTIAL, TAX_GROUP_NONE, False),
    # User-editable Discretionary Spending
    ("dining", "Dining & Restaurants", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    ("travel", "Travel & Lodging", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    ("vacation", "Vacation", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    ("entertainment", "Entertainment & Recreation", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    ("shopping", "Shopping & Retail", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    ("hobbies", "Hobbies", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    ("subscriptions", "Subscriptions & Software", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    ("gifts", "Gifts", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    ("charity", "Charitable Giving", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_CHARITABLE, False),
    ("discretionary", "General Discretionary", FLOW_GROUP_DISCRETIONARY, TAX_GROUP_NONE, False),
    # Income Categories (dividend & interest are system-protected yield rows)
    ("salary", "Salary & Wages", FLOW_GROUP_EARNED_INCOME, TAX_GROUP_NONE, False),
    ("bonus", "Bonus", FLOW_GROUP_EARNED_INCOME, TAX_GROUP_NONE, False),
    ("social_security", "Social Security", FLOW_GROUP_SOCIAL_SECURITY, TAX_GROUP_NONE, False),
    ("pension", "Pension", FLOW_GROUP_PENSION_ANNUITY, TAX_GROUP_NONE, False),
    ("annuity", "Annuity", FLOW_GROUP_PENSION_ANNUITY, TAX_GROUP_NONE, False),
    ("dividend", "Dividend", FLOW_GROUP_YIELD_INCOME, TAX_GROUP_NONE, True),
    ("interest", "Interest", FLOW_GROUP_YIELD_INCOME, TAX_GROUP_NONE, True),
    ("other_inflow", "Refund / Credit", FLOW_GROUP_OTHER_INFLOW, TAX_GROUP_NONE, False),
    # Protected Retirement Contributions (`is_system = True`)
    ("contribution", "Retirement Contribution", FLOW_GROUP_RETIREMENT_CONTRIBUTION, TAX_GROUP_NONE, True),
    (
        "nondeductible_ira_contribution",
        "Non-Deductible IRA Contribution (Form 8606)",
        FLOW_GROUP_RETIREMENT_CONTRIBUTION,
        TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA,
        True,
    ),
    ("employer_match", "Employer Match", FLOW_GROUP_RETIREMENT_CONTRIBUTION, TAX_GROUP_NONE, True),
    # Protected Retirement Distributions (`is_system = True`)
    ("rmd", "Required Withdrawal (RMD)", FLOW_GROUP_RETIREMENT_DISTRIBUTION, TAX_GROUP_NONE, True),
    ("qcd", "Qualified Charitable Distribution (QCD)", FLOW_GROUP_RETIREMENT_DISTRIBUTION, TAX_GROUP_NONE, True),
    ("roth_conversion", "Roth Conversion", FLOW_GROUP_RETIREMENT_DISTRIBUTION, TAX_GROUP_NONE, True),
    ("sepp_distribution", "72(t) Early Withdrawal", FLOW_GROUP_RETIREMENT_DISTRIBUTION, TAX_GROUP_NONE, True),
    ("taxable_withdrawal", "Withdrawal", FLOW_GROUP_RETIREMENT_DISTRIBUTION, TAX_GROUP_NONE, True),
    # Protected Double-Entry & Ledger Mechanics (`is_system = True`)
    ("transfer", "Transfer", FLOW_GROUP_LEDGER_SYSTEM, TAX_GROUP_NONE, True),
    ("split", "Split", FLOW_GROUP_LEDGER_SYSTEM, TAX_GROUP_NONE, True),
    ("opening", "Opening Balance", FLOW_GROUP_LEDGER_SYSTEM, TAX_GROUP_NONE, True),
    ("adjustment", "Adjustment", FLOW_GROUP_LEDGER_SYSTEM, TAX_GROUP_NONE, True),
    ("reconcile_adjustment", "Reconcile Adjustment", FLOW_GROUP_LEDGER_SYSTEM, TAX_GROUP_NONE, True),
    ("investment", "Investment", FLOW_GROUP_LEDGER_SYSTEM, TAX_GROUP_NONE, True),
    ("capex", "Big Purchases", FLOW_GROUP_LEDGER_SYSTEM, TAX_GROUP_NONE, True),
)

CANONICAL_SEED_CATEGORY_MAP: Dict[str, Tuple[str, str, str, bool]] = {
    k: (disp, fg, tg, is_sys) for k, disp, fg, tg, is_sys in CANONICAL_SEED_CATEGORIES
}

# Strictly boundary-only alias normalization for external statement/archive imports & pre-launch DB upgrade
LEGACY_IMPORT_CATEGORY_ALIASES: Dict[str, str] = {
    "401k_contribution": "contribution",
    "401_k_contribution": "contribution",
    "ira_contribution": "contribution",
    "roth_contribution": "contribution",
    "hsa_contribution": "contribution",
    "contributions": "contribution",
    "401k": "contribution",
    "403b": "contribution",
    "457b": "contribution",
    "medical": "healthcare",
    "opening_balance": "opening",
    "wages": "salary",
    "paycheck": "salary",
    "income": "salary",
    "payroll": "salary",
}

LEGACY_SPEND_TIER_TO_FLOW_GROUP: Dict[str, str] = {
    "essential": FLOW_GROUP_ESSENTIAL,
    "discretionary": FLOW_GROUP_DISCRETIONARY,
    "ignore": FLOW_GROUP_NON_RECURRING,
    "non_recurring": FLOW_GROUP_NON_RECURRING,
}

ZERO_PII_AI_CONVERTER_PROMPT: str = """Convert my bank/brokerage CSV or TSV export into Ebenezer Money's strict CSV format.
PRIVACY RULE: Below I am ONLY pasting the header row and ONE synthetic fake row (no real balances, names, or account numbers). Write a standalone Python 3 script (`convert_to_ebenezer.py input.csv output.csv`) using only the Python standard library (`csv`, `sys`, `datetime`) that converts a local file with these columns into exact UTF-8 CSV columns:
Date,Action,Payee,Ticker,Shares,Price,Fee,Amount,Category,Memo,External_ID

Target rules:
1. Date must be ISO `YYYY-MM-DD`.
2. Action is one of: `cash_out`, `cash_in`, `transfer`, `opening_cash`, `buy`, `sell`, `reinvest_div`, `shares_in`, `shares_out`, `stock_split` (leave Ticker/Shares/Price/Fee empty for pure cash rows; for single-sided or external transfers, use `cash_in`/`cash_out` with `Category=transfer`).
3. Payee must be non-empty text.
4. Amount must be a signed decimal number (`-125.40` for outflows/debits, `2500.00` for inflows/credits; no `$` or commas).
5. Skip blank trailing lines and fail loudly with the line number if a row cannot be parsed.
6. If my export covers multiple accounts, append optional columns `Account,Account_Type` (where `Account_Type` is one of `checking`, `savings`, `cash`, `taxable`, `traditional`, `roth`, `hsa`, `credit_card`, `loan`, `other_asset`).
7. Include a `--verify` self-check (or local verification instructions) that tests the script against a synthetic multi-row CSV fixture to confirm exact 11/13-column headers, ISO dates, signed decimal amounts, and error-line reporting before converting real files locally.

My header + 1 fake sample row:
<PASTE ONLY YOUR HEADER ROW AND 1 FAKE DUMMY ROW HERE>"""

ZERO_PII_EXIT_CONVERTER_PROMPT: str = """ACTION BEFORE SENDING: Replace `<SELECT TARGET APP>` below with the app or format you want (for example: `Monarch Money CSV`, `YNAB Register CSV`, `Actual Budget CSV`, `Quicken Classic CSV / QIF`, or `Beancount .beancount`).
Target format: <SELECT TARGET APP — IF UNCHANGED, ASK ME WHICH TARGET APP I WANT BEFORE WRITING CODE>

PRIVACY RULE: DO NOT paste your Ebenezer Money JSON backup or CSV files into this chat.
The complete open schemas are already provided below so zero personal financial rows, balances, or account names ever leave my computer.

Write a standalone Python 3 script (`convert_from_ebenezer.py <input.json_or_csv> <output_dir>`) using ONLY the Python standard library (`json`, `csv`, `sys`, `pathlib`, `datetime`, `decimal`) that converts a local Ebenezer Money export into my `Target format` selected above.

Source Schema A — Full Household JSON Backup (`ebenezer_backup_v1`):
- Top-level keys: `"schema": "ebenezer_backup_v1"`, `"backup_schema_revision": 1`, `"tables": {...}`.
- `tables.accounts`: `id` (int), `name` (str), `account_type` (`checking | savings | cash | taxable | traditional | roth | hsa | credit_card | loan | other_asset`), `owner` (`person_1 | person_2 | joint`), `portfolio_id` (str or null), `institution` (str), `is_closed` (0 or 1).
- `tables.transactions`: `id` (int), `account_id` (int -> `accounts.id`), `posted_date` (`YYYY-MM-DD`), `tx_type` (`cash_in | cash_out | transfer | opening_cash | balance_adjustment | buy | sell | reinvest_div | shares_in | shares_out | stock_split`), `payee` (str), `amount` (signed float: negative for outflows/buys, positive for inflows/sells), `is_split` (0 or 1), `category` (str), `ticker` (str), `shares_delta` (float), `price_per_share` (float), `fee` (float), `cost_basis_delta` (float), `transfer_account_id` (int or null), `transfer_tx_id` (int or null), `reconciled` (0 or 1), `reconcile_status` (`active | superseded`), `memo` (str), `external_id` (str or null).
  IMPORTANT: Rows where `reconcile_status == "superseded"` have $0.00 balance impact and MUST be skipped when exporting active ledger rows.
- `tables.transaction_splits`: `transaction_id` (int -> `transactions.id`), `split_order` (int), `amount` (signed float; split legs sum cent-exact to parent `transactions.amount`), `category` (str), `memo` (str), `transfer_account_id` (int or null), `transfer_tx_id` (int or null).
- Additional household tables in `tables`: `portfolios`, `portfolio_sleeves`, `saved_strategies`, `capex_items`, `category_rules`, `payee_rules`, `user_profile`, `system_state`.

Source Schema B — Itemized Transactions CSV (`ebenezer_transactions.csv`, 18 columns):
`Date,Account,Account_Type,Type,Payee,Category,Transfer_Account,Split,Ticker,Shares,Price,Fee,Amount,Running_Cash,Reconciled,Status,Memo,External_ID`
- Multi-leg split entries emit `K` consecutive rows (`Split` = `1/K` .. `K/K`) with zero parent summary row so `SUM(Amount)` never double-counts.
- `Running_Cash` is populated strictly on non-split rows and final split leg `K/K` (blank on legs `1/K` .. `(K-1)/K`).
- Skip rows where `Status == "superseded"` when exporting active ledger rows.
- Text cells starting with `=`, `+`, `-`, `@`, tab, or CR carry a leading `'` spreadsheet formula-injection guard prefix (strip one leading `'` on text columns if followed by one of those characters; numeric columns `Shares`, `Price`, `Fee`, `Amount`, `Running_Cash` are unprefixed numbers).

Source Schema C — Open Investment Holdings CSV (`ebenezer_positions.csv`, 15 columns):
`Account,Account_Type,Owner,Portfolio_ID,Ticker,Asset_Class,Shares,Avg_Cost,Cost_Basis,Last_Price,Market_Value,Day_Change,Day_Change_Pct,Unrealized_Gain,Unrealized_Gain_Pct`

Conversion requirements:
1. Auto-detect whether `<input.json_or_csv>` is a `ebenezer_backup_v1` `.json` file, `ebenezer_transactions.csv`, or `ebenezer_positions.csv` by file content/header.
2. Preserve exact `decimal.Decimal` cent totals (`0.01`), itemized split legs, signed inflows/outflows, and internal transfer counterparts (formatting counterpart transfers as `[Counterpart Account]` where the target app uses bracketed transfer syntax, and avoiding duplicate double-entry postings when the target importer auto-creates mirror transfer legs).
3. Write UTF-8 output files into `<output_dir>`, print per-account row counts and ending cash totals for verification, and fail loudly with line/record context on malformed input."""

# Polling Cadences
MARKET_POLL_INTERVALS: Dict[str, int] = {
    "Daily": 86400,
    "Manual": 0,
}

INTRADAY_POLL_INTERVALS: Dict[str, Optional[int]] = {
    "15m": 900,
    "1h": 3600,
    "Manual": None,
}

PROJECTION_POLL_INTERVALS: Dict[str, int] = {
    "Daily": 86400,
    "1h": 3600,
    "With Market Poll": -1,
    "Manual": 0,
}

# Return Haircut Options (Absolute & Relative to CAGR) & Trend Rules
VALID_RETURN_HAIRCUTS: Dict[str, float] = {
    "0%": 0.00,
    "-1%": -0.01,
    "-2%": -0.02,
    "-10% rel": -0.10,
    "-20% rel": -0.20,
    "-30% rel": -0.30,
}
RELATIVE_RETURN_HAIRCUTS: Set[str] = {"-10% rel", "-20% rel", "-30% rel"}
RETURN_HAIRCUT_LABELS: Dict[str, str] = {
    "0%": "0% (no return stress)",
    "-1%": "-1% per year (return stress)",
    "-2%": "-2% per year (return stress)",
    "-10% rel": "-10% of CAGR (return stress)",
    "-20% rel": "-20% of CAGR (return stress)",
    "-30% rel": "-30% of CAGR (return stress)",
}

DEFAULT_TREND_RULE: str = "none"
DEFAULT_DEFENSIVE_SWEEP_TICKER: str = "BIL"
BUILTIN_DEFENSIVE_SWEEP_TICKERS: Tuple[str, ...] = ("BIL", "SHV", "TFLO", "SHY", "CASH")
PRIMARY_PORTFOLIO_ID: str = "primary"
PRIMARY_PORTFOLIO_NAME: str = "Primary Portfolio"
DEFAULT_TRACKED_MARKET_TICKERS: str = "DIA, SPY, QQQ, ^IRX, ^TNX"
VALID_SPENDING_POLICIES: Set[str] = {"fixed", "dynamic"}
DEFAULT_PROJECTION_DOLLARS_MODE: str = "real"
VALID_PROJECTION_DOLLARS_MODES: FrozenSet[str] = frozenset({"real", "nominal"})

# Single canonical registry for reference benchmark portfolios, built-in templates,
# and retirement return bases. Users create custom portfolios separately rather than mutating benchmarks.
MODEL_PORTFOLIOS: Dict[str, Dict[str, Any]] = {
    "sp500_buy_hold": {
        "id": "sp500_buy_hold",
        "name": "S&P 500",
        "basis_label": "S&P 500",
        "option_label": "S&P 500 (100% SPY)",
        "short_option_label": "S&P 500",
        "preset_variants": (
            ("sp500_bh", "none", "S&P 500 (Buy & Hold)"),
        ),
        "sleeves": (
            {"ticker": "SPY", "target_weight_pct": 100.0},
        ),
    },
    "classic_60_40": {
        "id": "classic_60_40",
        "name": "Classic 60/40",
        "basis_label": "Classic 60/40",
        "option_label": "Classic 60/40 (60% SPY / 40% AGG)",
        "short_option_label": "Classic 60/40",
        "preset_variants": (
            ("classic_60_40_bh", "none", "Classic 60/40 (Buy & Hold)"),
            ("ma_50_200_60_40", "MA", "Classic 60/40 (50/200-Day MA)"),
            ("trend_60_40_mma", "MMA", "Classic 60/40 (Multi-Moving Average)"),
        ),
        "sleeves": (
            {"ticker": "SPY", "target_weight_pct": 60.0},
            {"ticker": "AGG", "target_weight_pct": 40.0},
        ),
    },
    "boglehead_3_fund": {
        "id": "boglehead_3_fund",
        "name": "Boglehead 3-Fund",
        "basis_label": "Boglehead 3-Fund",
        "option_label": "Boglehead 3-Fund (60% VTI / 20% VXUS / 20% BND)",
        "short_option_label": "Boglehead 3-Fund",
        "preset_variants": (
            ("boglehead_3fund_bh", "none", "Boglehead 3-Fund (Buy & Hold)"),
            ("boglehead_3fund_mma", "MMA", "Boglehead 3-Fund (Multi-Moving Average)"),
        ),
        "sleeves": (
            {"ticker": "VTI", "target_weight_pct": 60.0},
            {"ticker": "VXUS", "target_weight_pct": 20.0},
            {"ticker": "BND", "target_weight_pct": 20.0},
        ),
    },
    "permanent_portfolio": {
        "id": "permanent_portfolio",
        "name": "Permanent Portfolio",
        "basis_label": "Permanent Portfolio",
        "option_label": "Permanent Portfolio (25% SPY / 25% TLT / 25% IAU / 25% BIL)",
        "short_option_label": "Permanent Portfolio",
        "preset_variants": (
            ("permanent_portfolio_bh", "none", "Permanent Portfolio (Buy & Hold)"),
            ("permanent_portfolio_mma", "MMA", "Permanent Portfolio (Multi-Moving Average)"),
        ),
        "sleeves": (
            {"ticker": "SPY", "target_weight_pct": 25.0},
            {"ticker": "TLT", "target_weight_pct": 25.0},
            {"ticker": "IAU", "target_weight_pct": 25.0, "always_buy_and_hold": True},
            {"ticker": "BIL", "target_weight_pct": 25.0, "always_buy_and_hold": True},
        ),
    },
}

DEFAULT_RETIREMENT_RETURN_BASIS: str = "auto"
VALID_RETIREMENT_RETURN_BASES: Set[str] = {
    "auto",
    "target_strategy",
    *MODEL_PORTFOLIOS.keys(),
}

OPTIMIZATION_GOAL_SELF: str = "self"
OPTIMIZATION_GOAL_HEIRS: str = "heirs"
OPTIMIZATION_GOAL_ROTH_BEQUEST: str = "roth_bequest"
VALID_OPTIMIZATION_GOALS: Tuple[str, ...] = (
    OPTIMIZATION_GOAL_SELF,
    OPTIMIZATION_GOAL_HEIRS,
    OPTIMIZATION_GOAL_ROTH_BEQUEST,
)
DEFAULT_OPTIMIZATION_GOAL: str = OPTIMIZATION_GOAL_HEIRS

SPOUSE_PLAN_END_AGE: str = DecumulationKeys.SPOUSE_PLAN_END_AGE
PENSION_HAS_COLA: str = DecumulationKeys.PENSION_HAS_COLA
SPOUSE_PENSION_HAS_COLA: str = DecumulationKeys.SPOUSE_PENSION_HAS_COLA

# 51 US jurisdictions (50 states + DC) mapped to (Display Name, Default State Income Tax Rate %).
# Zero-income-tax states (AK, FL, NH, NV, SD, TN, TX, WY) plus WA (0% personal income tax) default to 0.0%.
DEFAULT_STATE_RATES_BY_CODE: Dict[str, Tuple[str, float]] = {
    "AL": ("Alabama", 5.0),
    "AK": ("Alaska", 0.0),
    "AZ": ("Arizona", 2.5),
    "AR": ("Arkansas", 3.9),
    "CA": ("California", 9.3),
    "CO": ("Colorado", 4.4),
    "CT": ("Connecticut", 5.5),
    "DE": ("Delaware", 6.6),
    "DC": ("District of Columbia", 8.5),
    "FL": ("Florida", 0.0),
    "GA": ("Georgia", 5.39),
    "HI": ("Hawaii", 8.25),
    "ID": ("Idaho", 5.695),
    "IL": ("Illinois", 4.95),
    "IN": ("Indiana", 3.0),
    "IA": ("Iowa", 3.8),
    "KS": ("Kansas", 5.58),
    "KY": ("Kentucky", 4.0),
    "LA": ("Louisiana", 3.0),
    "ME": ("Maine", 7.15),
    "MD": ("Maryland", 5.75),
    "MA": ("Massachusetts", 5.0),
    "MI": ("Michigan", 4.25),
    "MN": ("Minnesota", 7.85),
    "MS": ("Mississippi", 4.4),
    "MO": ("Missouri", 4.7),
    "MT": ("Montana", 5.9),
    "NE": ("Nebraska", 5.2),
    "NV": ("Nevada", 0.0),
    "NH": ("New Hampshire", 0.0),
    "NJ": ("New Jersey", 6.37),
    "NM": ("New Mexico", 4.9),
    "NY": ("New York", 6.85),
    "NC": ("North Carolina", 4.25),
    "ND": ("North Dakota", 2.5),
    "OH": ("Ohio", 3.5),
    "OK": ("Oklahoma", 4.75),
    "OR": ("Oregon", 8.75),
    "PA": ("Pennsylvania", 3.07),
    "RI": ("Rhode Island", 5.99),
    "SC": ("South Carolina", 6.2),
    "SD": ("South Dakota", 0.0),
    "TN": ("Tennessee", 0.0),
    "TX": ("Texas", 0.0),
    "UT": ("Utah", 4.55),
    "VT": ("Vermont", 6.6),
    "VA": ("Virginia", 5.75),
    "WA": ("Washington", 0.0),
    "WV": ("West Virginia", 4.82),
    "WI": ("Wisconsin", 5.3),
    "WY": ("Wyoming", 0.0),
}

# States with personal income taxes that fully exempt qualified retirement distributions
# (IRA, 401(k), pension, and Social Security) under state statute.
RETIREMENT_EXEMPT_INCOME_TAX_STATES: Tuple[str, ...] = ("IA", "IL", "MS", "PA")

DEFAULT_USER_PROFILE: Dict[str, Any] = {
    "person_1_name": "Person 1",
    "age": DEFAULT_PERSON_1_AGE,
    "retirement_age": DEFAULT_RETIREMENT_AGE_USER,
    "plan_end_age": DEFAULT_PLAN_END_AGE,
    "is_retired": False,
    "stage_override": None,
    "filing_status": "married_filing_jointly",
    "household_size": 2,
    "state": DEFAULT_STATE_CODE,
    "state_tax_rate": DEFAULT_STATE_TAX_RATE_PCT,
    "local_tax_rate": DEFAULT_LOCAL_TAX_RATE_PCT,
    "future_state": DEFAULT_FUTURE_STATE,
    "future_state_year": None,
    "extend_salt_cap": DEFAULT_EXTEND_SALT_CAP,
    "asset_location_mode": DEFAULT_ASSET_LOCATION_MODE,
    "itemized_deduction_mode": DEFAULT_ITEMIZED_DEDUCTION_MODE,
    "starting_property_tax_annual": 0.0,
    "starting_mortgage_interest_annual": 0.0,
    "starting_charitable_annual": 0.0,
    "starting_medical_annual": 0.0,
    "override_property_tax_annual": 0.0,
    "override_mortgage_interest_annual": 0.0,
    "override_charitable_annual": 0.0,
    "override_medical_annual": 0.0,
    "retirement_planning_mode": DEFAULT_RETIREMENT_PLANNING_MODE,
    "retirement_spend_mode": DEFAULT_RETIREMENT_SPEND_MODE,
    "planned_retirement_spend": 0.0,
    "bootstrap_threshold_months": DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS,
    "starting_net_pay_annual": 0.0,
    "starting_trad_contrib_annual": 0.0,
    "starting_roth_hsa_contrib_annual": 0.0,
    "starting_spending_annual": 0.0,
    "joint_paycheck_p1_share_pct": DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT,
    "swr_target_pct": DEFAULT_SWR_TARGET_PCT,
    "ss_annual_fra": DEFAULT_SS_ANNUAL_FRA_P1,
    "ss_claim_age": DEFAULT_SS_CLAIM_AGE,
    "pension_annual": 0.0,
    "pension_start_age": DEFAULT_PENSION_START_AGE,
    "pension_end_age": DEFAULT_PLAN_END_AGE,
    "pension_has_cola": False,
    "has_partner": True,
    "person_2_name": "Person 2",
    "spouse_age": DEFAULT_PERSON_2_AGE,
    "spouse_retirement_age": DEFAULT_RETIREMENT_AGE_USER,
    "spouse_plan_end_age": DEFAULT_PLAN_END_AGE,
    "spouse_is_retired": False,
    "spouse_ss_annual_fra": DEFAULT_SS_ANNUAL_FRA_P2,
    "spouse_ss_claim_age": DEFAULT_SS_CLAIM_AGE,
    "spouse_pension_annual": 0.0,
    "spouse_pension_start_age": DEFAULT_PENSION_START_AGE,
    "spouse_pension_end_age": DEFAULT_PLAN_END_AGE,
    "spouse_pension_has_cola": False,
    "profile_configured": False,
    "onboarding_completed": False,
    "aca_benchmark_premium": DEFAULT_ACA_BENCHMARK_PREMIUM,
    "prior_2yr_magi": 0.0,
    "prior_1yr_magi": 0.0,
    "legacy_tax_rate": DEFAULT_LEGACY_TAX_RATE_DEC,
    "optimization_goal": DEFAULT_OPTIMIZATION_GOAL,
    "enable_sepp": False,
    "do_conversions": DEFAULT_DO_CONVERSIONS,
    "extend_senior_bonus": DEFAULT_EXTEND_SENIOR_BONUS,
    "inflation_rate": DEFAULT_INFLATION_RATE,
    "projection_dollars_mode": DEFAULT_PROJECTION_DOLLARS_MODE,
    "spending_policy": "fixed",
    DecumulationKeys.SWR_ADJUSTMENT: CALC_DEFAULT_SWR_ADJUSTMENT,
    DecumulationKeys.CHANGE_CAP_UPPER: CALC_DEFAULT_CHANGE_CAP_UPPER,
    DecumulationKeys.CHANGE_CAP_LOWER: CALC_DEFAULT_CHANGE_CAP_LOWER,
    DecumulationKeys.WITHDRAWAL_FLOOR: CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DecumulationKeys.MC_RUNS: DEFAULT_MC_RUNS,
    DecumulationKeys.SLIPPAGE_RATE_PCT: DEFAULT_SLIPPAGE_RATE_PCT,
    DecumulationKeys.TREND_STRATEGY_OVERRIDES: {},
    "return_haircut": "0%",
    "retirement_return_basis": DEFAULT_RETIREMENT_RETURN_BASIS,
    "trend_rule": DEFAULT_TREND_RULE,
    "defensive_sweep_ticker": DEFAULT_DEFENSIVE_SWEEP_TICKER,
    "market_poll_interval": DEFAULT_MARKET_POLL_INTERVAL,
    "intraday_poll_interval": DEFAULT_INTRADAY_POLL_INTERVAL,
    "projection_poll_interval": DEFAULT_PROJECTION_POLL_INTERVAL,
    "daily_update_time": DEFAULT_DAILY_UPDATE_TIME,
    "user_timezone": DEFAULT_USER_TIMEZONE,
    "enable_simplefin": DEFAULT_ENABLE_SIMPLEFIN,
    "tracked_market_tickers": DEFAULT_TRACKED_MARKET_TICKERS,
    "gdrive_sync_path": "",
}


def build_frontend_defaults_payload() -> Dict[str, Any]:
    """Serializes canonical defaults, bounds, model portfolios, and strategy defaults for client JS."""
    from ebenezer.finance.date_utils import VALID_IANA_TIMEZONES
    from ebenezer.finance.strategy_config import load_default_investing_strategies
    from ebenezer.models import build_user_input_bounds_payload

    return {
        "default_user_profile": copy.deepcopy(DEFAULT_USER_PROFILE),
        "default_user_timezone": DEFAULT_USER_TIMEZONE,
        "common_timezones": [
            {"id": tz_id, "label": label} for tz_id, label in COMMON_USER_TIMEZONES
        ],
        "iana_timezones": sorted(VALID_IANA_TIMEZONES),
        "default_defensive_sweep_ticker": DEFAULT_DEFENSIVE_SWEEP_TICKER,
        "builtin_defensive_sweep_tickers": list(BUILTIN_DEFENSIVE_SWEEP_TICKERS),
        "default_intraday_poll_interval": DEFAULT_INTRADAY_POLL_INTERVAL,
        "intraday_poll_intervals": dict(INTRADAY_POLL_INTERVALS),
        "market_poll_intervals": dict(MARKET_POLL_INTERVALS),
        "default_aca_benchmark_single": DEFAULT_ACA_BENCHMARK_SINGLE,
        "default_aca_benchmark_couple": DEFAULT_ACA_BENCHMARK_PREMIUM,
        "valid_retirement_planning_modes": list(VALID_RETIREMENT_PLANNING_MODES),
        "valid_retirement_spend_modes": sorted(VALID_RETIREMENT_SPEND_MODES),
        "valid_asset_location_modes": list(VALID_ASSET_LOCATION_MODES),
        "valid_itemized_deduction_modes": list(VALID_ITEMIZED_DEDUCTION_MODES),
        "valid_bootstrap_threshold_months": list(VALID_BOOTSTRAP_THRESHOLD_MONTHS),
        "survival_floor_dollars": SURVIVAL_FLOOR_DOLLARS,
        "backtest_index_base_dollars": BACKTEST_INDEX_BASE_DOLLARS,
        "bounds": build_user_input_bounds_payload(),
        "model_portfolios": [
            {
                "id": mp["id"],
                "name": mp["name"],
                "basis_label": mp["basis_label"],
                "option_label": mp["option_label"],
                "short_option_label": mp.get("short_option_label", mp["name"]),
                "sleeves": [dict(s) for s in mp["sleeves"]],
            }
            for mp in MODEL_PORTFOLIOS.values()
        ],
        "trend_asset_categories": [
            {"id": cat, "label": TREND_ASSET_CATEGORY_LABELS[cat]}
            for cat in TREND_ASSET_CATEGORIES
        ],
        "valid_optimization_goals": list(VALID_OPTIMIZATION_GOALS),
        "eligible_capex_funding_account_types": list(ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES),
        "default_investing_strategies": load_default_investing_strategies(),
        "default_state_rates_by_code": {
            code: [name, rate] for code, (name, rate) in DEFAULT_STATE_RATES_BY_CODE.items()
        },
        "retirement_exempt_income_tax_states": list(RETIREMENT_EXEMPT_INCOME_TAX_STATES),
        "category_flow_group_options": [dict(opt) for opt in CATEGORY_FLOW_GROUP_OPTIONS],
        "category_tax_group_options": [dict(opt) for opt in CATEGORY_TAX_GROUP_OPTIONS],
        "canonical_seed_categories": [
            {
                "category_key": ck,
                "label": disp,
                "flow_group": fg,
                "tax_group": tg,
                "is_system": is_sys,
            }
            for ck, disp, fg, tg, is_sys in CANONICAL_SEED_CATEGORIES
        ],
        "spending_category_flow_groups": sorted(SPENDING_CATEGORY_FLOW_GROUPS),
        "income_category_flow_groups": sorted(INCOME_CATEGORY_FLOW_GROUPS),
        "user_editable_category_flow_groups": sorted(USER_EDITABLE_CATEGORY_FLOW_GROUPS),
        "zero_pii_ai_prompt": ZERO_PII_AI_CONVERTER_PROMPT,
        "zero_pii_exit_prompt": ZERO_PII_EXIT_CONVERTER_PROMPT,
    }


# Application tabs (id, label). Each widget below is shown on one tab.
APP_TABS: List[Dict[str, str]] = [
    {"tab_id": "overview", "label": "Overview"},
    {"tab_id": "accounts", "label": "Accounts"},
    {"tab_id": "portfolios", "label": "Portfolios"},
    {"tab_id": "projections", "label": "Projections"},
    {"tab_id": "reports", "label": "Reports"},
    {"tab_id": "guides", "label": "Guides"},
    {"tab_id": "settings", "label": "Settings"},
]

# Canonical widget roster: plain-language titles, one tab per widget, in display order.
CANONICAL_WIDGET_ROSTER: List[Dict[str, str]] = [
    {"widget_id": "net_worth_buckets", "title": "Net Worth", "tab": "overview"},
    {"widget_id": "cash_flow_run_rate", "title": "Income & Spending", "tab": "overview"},
    {"widget_id": "account_registers", "title": "Your Accounts", "tab": "accounts"},
    {"widget_id": "portfolio_vs_alternatives", "title": "Target Strategy, Signals & Positions", "tab": "portfolios"},
    {"widget_id": "lifecycle_telemetry", "title": "Life-Stage Plan & Calculators", "tab": "projections"},
    {"widget_id": "decumulation_tax_projection", "title": "Projections & Tax Plan", "tab": "projections"},
    {"widget_id": "monte_carlo_cones", "title": "Projected Wealth Range", "tab": "projections"},
    {"widget_id": "capex_register", "title": "Big Purchases & Replacements", "tab": "projections"},
    {"widget_id": "sync_and_polling_status", "title": "Data & Updates", "tab": "settings"},
]
