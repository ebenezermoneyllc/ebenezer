"""
Immutable Typed Domain Models & Schedule Helpers for Multi-Account Decumulation.

Consolidates static tax planning profiles, age-indexed cash-flow schedules,
annual step inputs, account balances, and annual trajectory rows so every
retirement simulation path (Naive, Bellman DP, Pre-Retirement Working, and
Stochastic Monte Carlo) shares a single strongly typed contract.

Author: Paul Dunn
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import numbers
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ebenezer.finance.asset_location import (
    ASSET_LOCATION_MODE_TAX_EFFICIENT,
    ASSET_LOCATION_MODE_UNIFORM,
    normalize_asset_location_mode,
)
from ebenezer.finance.date_utils import user_today

from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TRADITIONAL,
    BENEFICIARY_RULE_NONE,
    CALC_DEFAULT_CASH_PERCENT_CASH,
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_INFLATION_RATE,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_TAXABLE_BASIS_PCT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    CALC_MAX_CHANGE_CAP,
    CALC_MAX_MC_RUNS,
    CALC_MAX_SLIPPAGE_RATE_PCT,
    CALC_MAX_SWR_ADJUSTMENT,
    CALC_MAX_WITHDRAWAL_FLOOR,
    CALC_MIN_CHANGE_CAP,
    CALC_MIN_MC_RUNS,
    CALC_MIN_SLIPPAGE_RATE_PCT,
    CALC_MIN_SWR_ADJUSTMENT,
    CALC_MIN_WITHDRAWAL_FLOOR,
    DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS,
    DEFAULT_MC_RUNS,
    DEFAULT_OPTIMIZATION_GOAL,
    DEFAULT_PROJECTION_DOLLARS_MODE,
    DEFAULT_RETIREMENT_PLANNING_MODE,
    DEFAULT_RETIREMENT_SPEND_MODE,
    DEFAULT_SLIPPAGE_RATE_PCT,
    DecumulationKeys,
    INHERITABLE_ACCOUNT_TYPES,
    InvalidInputError,
    VALID_BENEFICIARY_RULES,
    VALID_BOOTSTRAP_THRESHOLD_MONTHS,
    VALID_OPTIMIZATION_GOALS,
    VALID_PROJECTION_DOLLARS_MODES,
    VALID_RETIREMENT_PLANNING_MODES,
    VALID_RETIREMENT_SPEND_MODES,
    require_finite_float,
    require_int,
)
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_SINGLE,
    ROTH_PENALTY_FREE_AGE,
    SENIOR_AGE,
    SOCIAL_SECURITY_FULL_RETIREMENT_AGE,
    OwnerSeppSchedule,
    ScheduleADeductionInputs,
    calculate_payable_ss_with_earnings_test,
    calculate_spousal_ss_top_up,
    calculate_survivor_ss_benefit,
    compute_real_pension_at_age,
    get_rmd_start_age,
    normalize_filing_status,
)

__all__ = [
    "AccountState",
    "AnnualTrajectoryRow",
    "BeneficiaryAccountSpec",
    "BeneficiaryAccountYearFlow",
    "Form8606RothStepResult",
    "LifecycleTrajectoryResult",
    "LifecycleTrajectorySummary",
    "STAGE_METADATA",
    "TaxPlanningProfile",
    "RetirementSchedules",
    "SinglePathDecumulationResult",
    "StochasticDecumulationConeResult",
    "TwoPersonPlanningContext",
    "YearCashFlowInputs",
    "compute_pre60_5yr_spending_runway",
    "evaluate_form_8606_roth_step",
    "build_beneficiary_specs_from_buckets",
    "filter_active_expiring_beneficiary_trad",
    "has_active_expiring_beneficiary_trad",
    "strip_beneficiary_ytd_offsets",
    "detect_life_stage",
    "evaluate_household_ss_and_pension_at_age",
    "normalize_age_qcd_schedule",
    "normalize_age_schedule",
    "normalize_optimization_goal",
    "normalize_projection_dollars_mode",
    "normalize_retirement_spend_mode",
    "resolve_advanced_simulation_params",
    "resolve_age_nontaxable_inflow",
    "resolve_age_spend",
    "resolve_age_supplemental_income",
    "resolve_guardrail_params",
    "resolve_nominal_fixed_income_sleeve_yields",
    "resolve_partner_work_horizon",
    "resolve_taxable_interest_yield_rate",
    "sum_retirement_spending_rows",
    "summarize_retirement_spending_rows",
    "validate_advanced_simulation_params",
    "validate_bootstrap_threshold_months",
    "validate_guardrail_params",
]


def _validate_finite_real(value: Any, label: str) -> float:
    """Validates that `value` is a finite real number (rejecting booleans)."""
    return require_finite_float(value, label)


def _validate_non_negative_amount(value: Any, label: str) -> float:
    """Validates that a scalar cash-flow amount is a finite non-negative real number (rejecting booleans)."""
    return require_finite_float(value, label, min_value=0.0)


def _validate_guardrail_bound(
    raw: Any,
    label: str,
    min_val: float,
    max_val: float,
) -> float:
    return require_finite_float(raw, label, min_value=min_val, max_value=max_val, unit="%")


def validate_guardrail_params(
    swr_adjustment: Any,
    change_cap_upper: Any,
    change_cap_lower: Any,
    withdrawal_floor: Any,
) -> Tuple[float, float, float, float]:
    """
    Validates all four Flexible Spending Guardrails percentage parameters against canonical
    `CALC_MIN_*`..`CALC_MAX_*` bounds, rejecting `None`, `bool`, non-real types, and `NaN`/`inf`.
    """
    return (
        _validate_guardrail_bound(
            swr_adjustment,
            "Adjustment factor",
            CALC_MIN_SWR_ADJUSTMENT,
            CALC_MAX_SWR_ADJUSTMENT,
        ),
        _validate_guardrail_bound(
            change_cap_upper,
            "Max annual rate increase",
            CALC_MIN_CHANGE_CAP,
            CALC_MAX_CHANGE_CAP,
        ),
        _validate_guardrail_bound(
            change_cap_lower,
            "Max annual rate decrease",
            CALC_MIN_CHANGE_CAP,
            CALC_MAX_CHANGE_CAP,
        ),
        _validate_guardrail_bound(
            withdrawal_floor,
            "Withdrawal floor",
            CALC_MIN_WITHDRAWAL_FLOOR,
            CALC_MAX_WITHDRAWAL_FLOOR,
        ),
    )


def resolve_guardrail_params(profile: Mapping[str, Any]) -> Tuple[float, float, float, float]:
    """
    Extracts `swr_adjustment`, `change_cap_upper`, `change_cap_lower`, and `withdrawal_floor`
    from `profile` using explicit `is None` fallbacks (preserving `0.0`) and validates bounds.
    """
    raw_swr_adj = profile.get(DecumulationKeys.SWR_ADJUSTMENT)
    raw_cap_up = profile.get(DecumulationKeys.CHANGE_CAP_UPPER)
    raw_cap_down = profile.get(DecumulationKeys.CHANGE_CAP_LOWER)
    raw_floor = profile.get(DecumulationKeys.WITHDRAWAL_FLOOR)
    return validate_guardrail_params(
        CALC_DEFAULT_SWR_ADJUSTMENT if raw_swr_adj is None else raw_swr_adj,
        CALC_DEFAULT_CHANGE_CAP_UPPER if raw_cap_up is None else raw_cap_up,
        CALC_DEFAULT_CHANGE_CAP_LOWER if raw_cap_down is None else raw_cap_down,
        CALC_DEFAULT_WITHDRAWAL_FLOOR if raw_floor is None else raw_floor,
    )


def validate_advanced_simulation_params(
    mc_runs: Any = DEFAULT_MC_RUNS,
    slippage_rate_pct: Any = DEFAULT_SLIPPAGE_RATE_PCT,
) -> Dict[str, Any]:
    """
    Validates advanced simulation inputs (`mc_runs`, `slippage_rate_pct`) against
    canonical bounds, rejecting `None`, `bool`, non-real values, and `NaN`/`inf`.
    """
    slip = _validate_guardrail_bound(
        slippage_rate_pct,
        "Trade slippage",
        CALC_MIN_SLIPPAGE_RATE_PCT,
        CALC_MAX_SLIPPAGE_RATE_PCT,
    )
    mc_int = require_int(
        mc_runs,
        "Monte Carlo simulation runs",
        min_value=CALC_MIN_MC_RUNS,
        max_value=CALC_MAX_MC_RUNS,
        allow_integral_float=True,
    )
    return {
        DecumulationKeys.MC_RUNS: mc_int,
        DecumulationKeys.SLIPPAGE_RATE_PCT: slip,
    }


def resolve_advanced_simulation_params(profile: Mapping[str, Any]) -> Dict[str, Any]:
    """Extracts and validates advanced simulation inputs from `profile`, applying canonical defaults when omitted."""
    return validate_advanced_simulation_params(
        mc_runs=(
            DEFAULT_MC_RUNS
            if profile.get(DecumulationKeys.MC_RUNS) is None
            else profile.get(DecumulationKeys.MC_RUNS)
        ),
        slippage_rate_pct=(
            DEFAULT_SLIPPAGE_RATE_PCT
            if profile.get(DecumulationKeys.SLIPPAGE_RATE_PCT) is None
            else profile.get(DecumulationKeys.SLIPPAGE_RATE_PCT)
        ),
    )


def normalize_optimization_goal(raw_goal: Any, *, strict: bool = False) -> str:
    """
    Normalizes a `user_profile.optimization_goal` identifier to `'self'`, `'heirs'`, or `'roth_bequest'`.
    - When `strict=True`, raises `InvalidInputError` on `None`, non-string, blank, or unrecognized values.
    - When `strict=False`, defaults `None` or blank strings to `'heirs'`, while raising `InvalidInputError`
      on non-string or non-empty unrecognized values.
    """
    if raw_goal is None:
        if strict:
            raise InvalidInputError(
                f"Invalid optimization_goal {raw_goal!r}. Expected one of {VALID_OPTIMIZATION_GOALS}."
            )
        return DEFAULT_OPTIMIZATION_GOAL
    if not isinstance(raw_goal, str):
        raise InvalidInputError(
            f"Invalid optimization_goal {raw_goal!r} ({type(raw_goal).__name__}). "
            f"Expected string in {VALID_OPTIMIZATION_GOALS}."
        )
    clean = raw_goal.strip().lower()
    if not clean:
        if strict:
            raise InvalidInputError(
                f"Invalid optimization_goal {raw_goal!r}. Expected one of {VALID_OPTIMIZATION_GOALS}."
            )
        return DEFAULT_OPTIMIZATION_GOAL
    if clean not in VALID_OPTIMIZATION_GOALS:
        raise InvalidInputError(
            f"Invalid optimization_goal '{raw_goal}'. Expected one of {VALID_OPTIMIZATION_GOALS}."
        )
    return clean


def normalize_projection_dollars_mode(raw_mode: Any, *, strict: bool = False) -> str:
    """
    Normalizes `user_profile.projection_dollars_mode` to `'real'` or `'nominal'`.
    When `strict=True`, raises `ValueError` on `None`, non-string types (including `bool`/`int`),
    blank strings, or unrecognized values; otherwise returns `DEFAULT_PROJECTION_DOLLARS_MODE`.
    """
    if not isinstance(raw_mode, str):
        if strict:
            raise ValueError(
                f"Invalid projection_dollars_mode {raw_mode!r}. Expected 'real' or 'nominal'."
            )
        return DEFAULT_PROJECTION_DOLLARS_MODE
    clean = raw_mode.strip().lower()
    if clean in VALID_PROJECTION_DOLLARS_MODES:
        return clean
    if strict:
        raise ValueError(
            f"Invalid projection_dollars_mode {raw_mode!r}. Expected 'real' or 'nominal'."
        )
    return DEFAULT_PROJECTION_DOLLARS_MODE


def normalize_retirement_planning_mode(raw_val: Any, *, strict: bool = True) -> str:
    """
    Normalizes `user_profile.retirement_planning_mode` to `'fixed_both'`, `'solve_age'`, or `'solve_spend'`.
    Defaults `None` or empty/blank strings to `'fixed_both'`; raises `InvalidInputError` (`ValueError`) on
    unknown values or non-string types when `strict=True`, or falls back to `'fixed_both'` when `strict=False`.
    """
    if raw_val is None:
        return DEFAULT_RETIREMENT_PLANNING_MODE
    if not isinstance(raw_val, str):
        if strict:
            raise InvalidInputError(
                f"Invalid retirement_planning_mode {raw_val!r} ({type(raw_val).__name__}). "
                f"Expected one of {VALID_RETIREMENT_PLANNING_MODES}."
            )
        return DEFAULT_RETIREMENT_PLANNING_MODE
    clean = raw_val.strip().lower()
    if not clean:
        return DEFAULT_RETIREMENT_PLANNING_MODE
    if clean in VALID_RETIREMENT_PLANNING_MODES:
        return clean
    if strict:
        raise InvalidInputError(
            f"Invalid retirement_planning_mode '{raw_val}'. Expected one of {VALID_RETIREMENT_PLANNING_MODES}."
        )
    return DEFAULT_RETIREMENT_PLANNING_MODE


def resolve_partner_work_horizon(
    current_age: int,
    retirement_age: int,
    is_retired: bool,
) -> Dict[str, Any]:
    """
    Resolves canonical working vs. retired status for a household member:
      - `is_retired == True`: retired today (`0` working years remaining).
      - `is_retired == False`: working today (`effective_retirement_age = max(current_age + 1, retirement_age)`).

    Validates `current_age` and `retirement_age` via `require_int` (`18..120`) and requires
    `is_retired` to be a strict `bool`, raising `InvalidInputError` on malformed inputs.
    """
    cur_a = require_int(current_age, "current_age", min_value=18, max_value=120)
    ret_a = require_int(retirement_age, "retirement_age", min_value=18, max_value=120)
    if not isinstance(is_retired, bool):
        raise InvalidInputError(f"is_retired must be a boolean; got {is_retired!r}.")
    if is_retired:
        return {
            "effectively_retired": True,
            "working_years_remaining": 0,
            "effective_retirement_age": cur_a,
            "needs_retirement_age_update": False,
        }
    eff_ret = max(cur_a + 1, ret_a)
    return {
        "effectively_retired": False,
        "working_years_remaining": eff_ret - cur_a,
        "effective_retirement_age": eff_ret,
        "needs_retirement_age_update": ret_a <= cur_a,
    }


def normalize_retirement_spend_mode(raw_mode: Any, *, strict: bool = False) -> str:
    """
    Normalizes `user_profile.retirement_spend_mode` to `'match_current'` or `'planned_budget'`.
    Raises `InvalidInputError` on invalid inputs when `strict=True`.
    """
    if not isinstance(raw_mode, str):
        if strict:
            raise InvalidInputError(
                f"Invalid retirement_spend_mode {raw_mode!r}. Expected 'match_current' or 'planned_budget'."
            )
        return DEFAULT_RETIREMENT_SPEND_MODE
    clean = raw_mode.strip().lower()
    if clean in VALID_RETIREMENT_SPEND_MODES:
        return clean
    if strict:
        raise InvalidInputError(
            f"Invalid retirement_spend_mode {raw_mode!r}. Expected 'match_current' or 'planned_budget'."
        )
    return DEFAULT_RETIREMENT_SPEND_MODE


def validate_bootstrap_threshold_months(raw_months: Any, *, strict: bool = True) -> int:
    """
    Validates `user_profile.bootstrap_threshold_months` in `(0, 3, 6, 12)`, rejecting `bool`/`None`/non-integers.
    Raises `InvalidInputError` on invalid inputs when `strict=True`.
    """
    if raw_months is None or isinstance(raw_months, bool) or not isinstance(raw_months, numbers.Real):
        if strict:
            raise InvalidInputError(
                f"Invalid bootstrap_threshold_months {raw_months!r}. Expected one of {VALID_BOOTSTRAP_THRESHOLD_MONTHS}."
            )
        return DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS
    fval = float(raw_months)
    if not math.isfinite(fval) or not fval.is_integer():
        if strict:
            raise InvalidInputError(
                f"Invalid bootstrap_threshold_months {raw_months!r}. Expected one of {VALID_BOOTSTRAP_THRESHOLD_MONTHS}."
            )
        return DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS
    ival = int(fval)
    if ival not in VALID_BOOTSTRAP_THRESHOLD_MONTHS:
        if strict:
            raise InvalidInputError(
                f"Invalid bootstrap_threshold_months {ival}. Expected one of {VALID_BOOTSTRAP_THRESHOLD_MONTHS}."
            )
        return DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS
    return ival


def normalize_age_schedule(
    schedule: Optional[Dict[int, float]],
    label: str = "age_schedule",
) -> Optional[Dict[int, float]]:
    """
    Validates and normalizes a per-age real-dollar cash-flow schedule.

    Enforces:
      - `None` returns `None` (zero behavioral change when unscheduled).
      - Must be a `Mapping` with integer age keys `>= 0` (rejecting `bool`, `float`, `str`, and negative ages).
      - Every value must be a finite real number `>= 0.0` (rejecting `bool`, `NaN`, `inf`, and negative amounts).
    """
    if schedule is None:
        return None
    if not isinstance(schedule, Mapping):
        raise InvalidInputError(f"{label} must be a mapping of integer ages to non-negative amounts.")
    normalized: Dict[int, float] = {}
    for raw_age, raw_val in schedule.items():
        age_key = require_int(raw_age, f"{label} age key", min_value=0)
        normalized[age_key] = _validate_non_negative_amount(raw_val, f"{label}[{age_key}]")
    return normalized


def normalize_age_qcd_schedule(
    schedule: Optional[Mapping[int, Any]],
    label: str = "age_qcd_schedule",
) -> Optional[Dict[int, Tuple[float, float]]]:
    """
    Validates and normalizes a per-age Qualified Charitable Distribution (QCD) schedule
    mapping `primary_age -> (qcd_primary, qcd_younger)` in 2026 real dollars.
    """
    if schedule is None:
        return None
    if not isinstance(schedule, Mapping):
        raise InvalidInputError(
            f"{label} must be a mapping of integer ages to (qcd_primary, qcd_younger) pairs."
        )
    normalized: Dict[int, Tuple[float, float]] = {}
    for raw_age, raw_val in schedule.items():
        age_key = require_int(raw_age, f"{label} age key", min_value=0)
        if isinstance(raw_val, (tuple, list)):
            if len(raw_val) != 2:
                raise InvalidInputError(
                    f"{label}[{age_key}] must be a 2-tuple (qcd_primary, qcd_younger); got length {len(raw_val)}."
                )
            q1 = _validate_non_negative_amount(raw_val[0], f"{label}[{age_key}][0]")
            q2 = _validate_non_negative_amount(raw_val[1], f"{label}[{age_key}][1]")
        else:
            q1 = _validate_non_negative_amount(raw_val, f"{label}[{age_key}]")
            q2 = 0.0
        if q1 > 0.0 or q2 > 0.0:
            normalized[age_key] = (q1, q2)
    return normalized or None


def resolve_age_spend(
    age: int,
    target_spend: float,
    age_spend_schedule: Optional[Dict[int, float]],
) -> float:
    """Resolves annual real spending at `age`, overriding `target_spend` when `age` is scheduled."""
    if age_spend_schedule is not None and age in age_spend_schedule:
        return _validate_non_negative_amount(age_spend_schedule[age], f"age_spend_schedule[{age}]")
    return _validate_non_negative_amount(target_spend, "target_spend")


def resolve_age_nontaxable_inflow(
    age: int,
    age_nontaxable_inflow_schedule: Optional[Dict[int, float]],
) -> float:
    """Resolves non-taxable principal inflow (100% cost basis) at `age`, defaulting to `0.0`."""
    if age_nontaxable_inflow_schedule is not None and age in age_nontaxable_inflow_schedule:
        return _validate_non_negative_amount(
            age_nontaxable_inflow_schedule[age], f"age_nontaxable_inflow_schedule[{age}]"
        )
    return 0.0


def resolve_age_supplemental_income(
    age: int,
    supplemental_income: float,
    supplemental_income_start_age: int,
    supplemental_income_end_age: int,
    age_supplemental_income_schedule: Optional[Dict[int, float]],
) -> float:
    """
    Resolves annual ordinary supplemental income at `age`, overriding the scalar
    `[supplemental_income_start_age, supplemental_income_end_age)` window when `age` is scheduled.
    """
    if age_supplemental_income_schedule is not None and age in age_supplemental_income_schedule:
        return _validate_non_negative_amount(
            age_supplemental_income_schedule[age], f"age_supplemental_income_schedule[{age}]"
        )
    if supplemental_income_start_age <= age < supplemental_income_end_age:
        return _validate_non_negative_amount(supplemental_income, "supplemental_income")
    return 0.0


@dataclass(frozen=True)
class BeneficiaryAccountSpec:
    """Immutable per-account specification for a Beneficiary (Inherited) Traditional or Roth IRA."""

    account_id: int
    name: str
    owner: str
    tax_type: str
    rule: str
    final_year: Optional[int] = None
    death_year: Optional[int] = None
    recalc_spouse: bool = False
    initial_divisor_override: Optional[float] = None
    prior_year_end_bal: float = 0.0
    beneficiary_birth_year: Optional[int] = None
    ytd_rmd_withdrawn: float = 0.0
    eligible_ytd_qcd_distributed: float = 0.0

    def __post_init__(self) -> None:
        aid = require_int(self.account_id, "beneficiary.account_id", min_value=0)
        object.__setattr__(self, "account_id", aid)
        object.__setattr__(self, "name", str(self.name or f"Beneficiary IRA #{aid}").strip())
        norm_owner = str(self.owner or ACCOUNT_OWNER_PERSON_1).strip().lower()
        object.__setattr__(self, "owner", norm_owner)
        norm_tt = str(self.tax_type or "").strip().lower()
        if norm_tt not in INHERITABLE_ACCOUNT_TYPES:
            raise InvalidInputError(
                f"beneficiary.tax_type must be one of {sorted(INHERITABLE_ACCOUNT_TYPES)}; got {self.tax_type!r}."
            )
        object.__setattr__(self, "tax_type", norm_tt)
        norm_rule = str(self.rule or BENEFICIARY_RULE_NONE).strip().lower()
        if norm_rule not in VALID_BENEFICIARY_RULES:
            raise InvalidInputError(f"Invalid beneficiary.rule: {self.rule!r}.")
        object.__setattr__(self, "rule", norm_rule)
        if self.final_year is not None:
            object.__setattr__(
                self, "final_year", require_int(self.final_year, "beneficiary.final_year", min_value=1950, max_value=2150)
            )
        if self.death_year is not None:
            object.__setattr__(
                self, "death_year", require_int(self.death_year, "beneficiary.death_year", min_value=1950, max_value=2150)
            )
        object.__setattr__(self, "recalc_spouse", bool(self.recalc_spouse))
        if self.initial_divisor_override is not None:
            ov = require_finite_float(
                self.initial_divisor_override,
                "beneficiary.initial_divisor_override",
                min_value=1.0,
                max_value=120.0,
            )
            object.__setattr__(self, "initial_divisor_override", ov)
        object.__setattr__(
            self,
            "prior_year_end_bal",
            _validate_non_negative_amount(self.prior_year_end_bal, "beneficiary.prior_year_end_bal"),
        )
        if self.beneficiary_birth_year is not None:
            object.__setattr__(
                self,
                "beneficiary_birth_year",
                require_int(self.beneficiary_birth_year, "beneficiary.beneficiary_birth_year", min_value=1900, max_value=2150),
            )
        object.__setattr__(
            self,
            "ytd_rmd_withdrawn",
            _validate_non_negative_amount(self.ytd_rmd_withdrawn, "beneficiary.ytd_rmd_withdrawn"),
        )
        object.__setattr__(
            self,
            "eligible_ytd_qcd_distributed",
            _validate_non_negative_amount(
                self.eligible_ytd_qcd_distributed, "beneficiary.eligible_ytd_qcd_distributed"
            ),
        )


@dataclass(frozen=True)
class BeneficiaryAccountYearFlow:
    """Per-account annual distribution and balance roll-forward record for a Beneficiary IRA."""

    account_id: int
    name: str
    owner: str
    tax_type: str
    rule: str
    divisor: Optional[float]
    start_bal: float
    mandatory_rmd: float
    voluntary_draw: float
    total_draw: float
    end_bal: float
    is_final_year: bool


def build_beneficiary_specs_from_buckets(
    buckets: Mapping[str, Any],
    birth_year_1: int,
    birth_year_2: Optional[int] = None,
) -> Tuple[
    Tuple[BeneficiaryAccountSpec, ...],
    Tuple[Tuple[int, float], ...],
    Tuple[Tuple[int, float], ...],
]:
    """
    Converts `buckets['beneficiary_accounts']` into immutable `(specs, init_balances, init_rmd_bases)`
    tuples ordered Earliest-Deadline-First (`final_year ASC`, lifetime stretch last, then `account_id`).
    """
    raw_accts = buckets.get(DecumulationKeys.BENEFICIARY_ACCOUNTS) or []
    if not raw_accts:
        return (), (), ()

    entries: List[Tuple[BeneficiaryAccountSpec, float, float]] = []
    for raw in raw_accts:
        if not isinstance(raw, Mapping):
            continue
        aid = int(raw["account_id"])
        owner = str(raw.get("owner") or ACCOUNT_OWNER_PERSON_1).strip().lower()
        ben_by = (
            int(birth_year_2)
            if (owner == ACCOUNT_OWNER_PERSON_2 and birth_year_2 is not None)
            else int(birth_year_1)
        )
        bal = max(0.0, float(raw.get("balance", 0.0) or 0.0))
        prior_bal = max(0.0, float(raw.get("prior_year_end_bal", bal) or 0.0))
        spec = BeneficiaryAccountSpec(
            account_id=aid,
            name=str(raw.get("name") or f"Beneficiary IRA #{aid}"),
            owner=owner,
            tax_type=str(raw.get("tax_type") or ACCOUNT_TYPE_TRADITIONAL),
            rule=str(raw.get("inherited_rule") or BENEFICIARY_RULE_NONE),
            final_year=raw.get("inherited_final_year"),
            death_year=raw.get("inherited_death_year"),
            recalc_spouse=bool(raw.get("inherited_recalc_spouse", False)),
            initial_divisor_override=raw.get("inherited_initial_divisor"),
            prior_year_end_bal=prior_bal,
            beneficiary_birth_year=ben_by,
            ytd_rmd_withdrawn=max(0.0, float(raw.get("ytd_rmd_withdrawn", 0.0) or 0.0)),
            eligible_ytd_qcd_distributed=max(
                0.0, float(raw.get("eligible_ytd_qcd_distributed", 0.0) or 0.0)
            ),
        )
        entries.append((spec, bal, prior_bal))

    entries.sort(
        key=lambda item: (
            0 if item[0].final_year is not None else 1,
            item[0].final_year if item[0].final_year is not None else 999999,
            item[0].account_id,
        )
    )
    specs = tuple(e[0] for e in entries)
    init_bals = tuple((e[0].account_id, e[1]) for e in entries)
    init_bases = tuple((e[0].account_id, e[2]) for e in entries)
    return specs, init_bals, init_bases


def strip_beneficiary_ytd_offsets(
    specs: Tuple[BeneficiaryAccountSpec, ...],
) -> Tuple[BeneficiaryAccountSpec, ...]:
    """Returns a copy of `specs` with Year-0 YTD RMD/QCD offsets cleared for post-Year-0 horizons."""
    if not specs or not any(
        s.ytd_rmd_withdrawn > 0.0 or s.eligible_ytd_qcd_distributed > 0.0 for s in specs
    ):
        return specs
    return tuple(
        replace(s, ytd_rmd_withdrawn=0.0, eligible_ytd_qcd_distributed=0.0) for s in specs
    )


def filter_active_expiring_beneficiary_trad(
    beneficiary_specs: Sequence[BeneficiaryAccountSpec],
    beneficiary_balances: Optional[Union[Mapping[int, float], Sequence[Tuple[int, float]]]] = None,
    *,
    min_balance: float = 1e-2,
) -> Tuple[BeneficiaryAccountSpec, ...]:
    """
    Returns Traditional Beneficiary IRA specs with a finite `final_year` liquidation deadline
    and an active starting balance (`> min_balance`, falling back to `prior_year_end_bal` when
    `beneficiary_balances` is `None`).
    """
    if not beneficiary_specs:
        return ()
    bal_map: Optional[Mapping[int, float]] = (
        beneficiary_balances
        if isinstance(beneficiary_balances, Mapping)
        else (dict(beneficiary_balances) if beneficiary_balances is not None else None)
    )
    return tuple(
        s
        for s in beneficiary_specs
        if s.tax_type == ACCOUNT_TYPE_TRADITIONAL
        and s.final_year is not None
        and (
            float(bal_map.get(s.account_id, 0.0))
            if bal_map is not None
            else float(s.prior_year_end_bal)
        )
        > min_balance
    )


def has_active_expiring_beneficiary_trad(
    beneficiary_specs: Sequence[BeneficiaryAccountSpec],
    beneficiary_balances: Optional[Union[Mapping[int, float], Sequence[Tuple[int, float]]]] = None,
    *,
    min_balance: float = 1e-2,
) -> bool:
    """True when at least one expiring Traditional Beneficiary IRA has a positive balance (`> min_balance`)."""
    return (
        len(
            filter_active_expiring_beneficiary_trad(
                beneficiary_specs, beneficiary_balances, min_balance=min_balance
            )
        )
        > 0
    )


def resolve_nominal_fixed_income_sleeve_yields(
    bond_real_return: float,
    cash_real_return: float,
    inflation_rate: float = 0.0,
    *,
    bond_nominal_yield_rate: Optional[float] = None,
    cash_nominal_yield_rate: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Resolves `(eff_y_bond, eff_y_cash)` non-negative nominal interest yield rates,
    preferring explicit `*_nominal_yield_rate` overrides and otherwise adding
    `max(0.0, inflation_rate)` to each sleeve's real return.
    """
    eff_inf = max(0.0, float(inflation_rate))
    y_b = (
        max(0.0, float(bond_nominal_yield_rate))
        if bond_nominal_yield_rate is not None
        else max(0.0, float(bond_real_return) + eff_inf)
    )
    y_c = (
        max(0.0, float(cash_nominal_yield_rate))
        if cash_nominal_yield_rate is not None
        else max(0.0, float(cash_real_return) + eff_inf)
    )
    return y_b, y_c


def resolve_taxable_interest_yield_rate(
    real_return: float = 0.0,
    inflation_rate: float = 0.0,
    cash_percent_cash: float = 0.0,
    taxable_interest_yield_rate: Optional[float] = None,
    *,
    bonds_share: Optional[float] = None,
    cash_share: Optional[float] = None,
    bond_real_return: Optional[float] = None,
    cash_real_return: Optional[float] = None,
    bond_nominal_yield_rate: Optional[float] = None,
    cash_nominal_yield_rate: Optional[float] = None,
) -> float:
    """
    Canonical scalar Form 1040 Line 2b taxable bond/cash interest yield rate normalizer (`>= 0.0`).
    Prefers explicit `taxable_interest_yield_rate`, then sleeve-weighted nominal bond/cash yields
    when `bonds_share` or `cash_share` is supplied, and otherwise
    `max(0.0, real_return + max(0.0, inflation_rate)) * clip(cash_percent_cash, 0.0, 1.0)`.
    """
    if taxable_interest_yield_rate is not None:
        return max(0.0, float(taxable_interest_yield_rate))
    if bonds_share is not None or cash_share is not None:
        y_b, y_c = resolve_nominal_fixed_income_sleeve_yields(
            bond_real_return=real_return if bond_real_return is None else bond_real_return,
            cash_real_return=real_return if cash_real_return is None else cash_real_return,
            inflation_rate=inflation_rate,
            bond_nominal_yield_rate=bond_nominal_yield_rate,
            cash_nominal_yield_rate=cash_nominal_yield_rate,
        )
        b_sh = max(0.0, float(bonds_share or 0.0))
        c_sh = max(0.0, float(cash_share or 0.0))
        return max(0.0, b_sh * y_b + c_sh * y_c)
    eff_cash_pct = max(0.0, min(1.0, float(cash_percent_cash)))
    if eff_cash_pct <= 0.0:
        return 0.0
    eff_inf = max(0.0, float(inflation_rate))
    return max(0.0, float(real_return) + eff_inf) * eff_cash_pct


@dataclass(frozen=True)
class TaxPlanningProfile:
    """Static tax, healthcare, and terminal valuation parameters."""

    filing_status: str = FILING_STATUS_SINGLE
    household_size: int = 1
    state: str = "CO"
    state_tax_rate: float = 0.0
    per_person_aca_premium: float = 0.0
    avoid_medicaid: bool = True
    spouse_age_diff: int = 0
    younger_spouse_trad_share: float = 0.0
    birth_year: int = 1966
    spouse_birth_year: Optional[int] = None
    cash_percent_cash: float = CALC_DEFAULT_CASH_PERCENT_CASH / 100.0
    enable_sepp: bool = False
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE
    medicaid_margin: float = 50.0
    employer_plan_bal: float = 0.0
    spouse_employer_plan_bal: float = 0.0
    extend_senior_bonus: bool = False
    primary_end_age: Optional[int] = None
    spouse_end_age: Optional[int] = None
    taxable_interest_yield_rate: Optional[float] = None
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = ()
    primary_qcd_ineligible_share: float = 0.0
    younger_qcd_ineligible_share: float = 0.0
    primary_is_person_2: bool = False
    local_tax_rate: float = 0.0
    flat_state_tax_rate_override: Optional[float] = None
    future_state: str = ""
    future_state_year: Optional[int] = None
    schedule_a: Optional[ScheduleADeductionInputs] = None
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = None
    extend_salt_cap: bool = False
    asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM
    w_stock: float = 1.0
    w_bond: float = 0.0
    w_cash: float = 0.0
    r_bond: float = 0.0
    r_cash: float = 0.0
    y_bond: Optional[float] = None
    y_cash: Optional[float] = None
    y_stock_div: float = 0.0

    def __post_init__(self) -> None:
        if not self.state or not isinstance(self.state, str) or not self.state.strip():
            raise ValueError("state parameter is required and cannot be empty or None.")
        object.__setattr__(self, "state", self.state.strip().upper())

        norm_fs = normalize_filing_status(self.filing_status)
        object.__setattr__(self, "filing_status", norm_fs)

        if isinstance(self.household_size, bool) or not isinstance(self.household_size, numbers.Integral):
            raise InvalidInputError(
                f"household_size must be a positive integer; got {self.household_size!r}."
            )
        hh_size = int(self.household_size)
        if hh_size < 1:
            raise InvalidInputError(f"household_size must be >= 1; got {hh_size}.")
        object.__setattr__(self, "household_size", hh_size)

        if isinstance(self.spouse_age_diff, bool) or not isinstance(self.spouse_age_diff, numbers.Integral):
            raise InvalidInputError(
                f"spouse_age_diff must be an integer; got {self.spouse_age_diff!r}."
            )
        object.__setattr__(self, "spouse_age_diff", int(self.spouse_age_diff))

        if isinstance(self.birth_year, bool) or not isinstance(self.birth_year, numbers.Integral):
            raise InvalidInputError(f"birth_year must be an integer; got {self.birth_year!r}.")
        object.__setattr__(self, "birth_year", int(self.birth_year))

        if self.spouse_birth_year is not None:
            if isinstance(self.spouse_birth_year, bool) or not isinstance(
                self.spouse_birth_year, numbers.Integral
            ):
                raise InvalidInputError(
                    f"spouse_birth_year must be an integer or None; got {self.spouse_birth_year!r}."
                )
            object.__setattr__(self, "spouse_birth_year", int(self.spouse_birth_year))

        st_rate = _validate_non_negative_amount(self.state_tax_rate, "state_tax_rate")
        if st_rate > 100.0:
            raise InvalidInputError(f"state_tax_rate must be between 0.0 and 100.0; got {st_rate}.")
        object.__setattr__(self, "state_tax_rate", st_rate)

        aca_prem = _validate_non_negative_amount(self.per_person_aca_premium, "per_person_aca_premium")
        object.__setattr__(self, "per_person_aca_premium", aca_prem)

        if self.taxable_interest_yield_rate is not None:
            ty_rate = _validate_non_negative_amount(
                self.taxable_interest_yield_rate, "taxable_interest_yield_rate"
            )
            if ty_rate > 1.0:
                raise InvalidInputError(
                    f"taxable_interest_yield_rate must be in [0.0, 1.0]; got {ty_rate}."
                )
            object.__setattr__(self, "taxable_interest_yield_rate", ty_rate)

        cash_pct = _validate_non_negative_amount(self.cash_percent_cash, "cash_percent_cash")
        if cash_pct > 1.0:
            raise InvalidInputError(f"cash_percent_cash must be in [0.0, 1.0]; got {cash_pct}.")
        object.__setattr__(self, "cash_percent_cash", cash_pct)

        yng_share = _validate_non_negative_amount(
            self.younger_spouse_trad_share, "younger_spouse_trad_share"
        )
        if yng_share > 1.0:
            raise InvalidInputError(
                f"younger_spouse_trad_share must be in [0.0, 1.0]; got {yng_share}."
            )
        object.__setattr__(self, "younger_spouse_trad_share", yng_share)

        inf_rate = _validate_finite_real(self.inflation_rate, "inflation_rate")
        if inf_rate <= -1.0:
            raise InvalidInputError(f"inflation_rate must be > -1.0; got {inf_rate}.")
        object.__setattr__(self, "inflation_rate", inf_rate)

        leg_rate = _validate_non_negative_amount(self.legacy_tax_rate, "legacy_tax_rate")
        if leg_rate > 1.0:
            raise InvalidInputError(f"legacy_tax_rate must be in [0.0, 1.0]; got {leg_rate}.")
        object.__setattr__(self, "legacy_tax_rate", leg_rate)

        eff_goal = normalize_optimization_goal(self.optimization_goal, strict=True)
        object.__setattr__(self, "optimization_goal", eff_goal)

        med_margin = _validate_non_negative_amount(self.medicaid_margin, "medicaid_margin")
        object.__setattr__(self, "medicaid_margin", med_margin)

        emp_bal = _validate_non_negative_amount(self.employer_plan_bal, "employer_plan_bal")
        object.__setattr__(self, "employer_plan_bal", emp_bal)
        sp_emp_bal = _validate_non_negative_amount(
            self.spouse_employer_plan_bal, "spouse_employer_plan_bal"
        )
        object.__setattr__(self, "spouse_employer_plan_bal", sp_emp_bal)
        p_qcd_inelig = _validate_non_negative_amount(
            self.primary_qcd_ineligible_share, "primary_qcd_ineligible_share"
        )
        if p_qcd_inelig > 1.0:
            raise InvalidInputError(
                f"primary_qcd_ineligible_share must be in [0.0, 1.0]; got {p_qcd_inelig}."
            )
        object.__setattr__(self, "primary_qcd_ineligible_share", p_qcd_inelig)
        y_qcd_inelig = _validate_non_negative_amount(
            self.younger_qcd_ineligible_share, "younger_qcd_ineligible_share"
        )
        if y_qcd_inelig > 1.0:
            raise InvalidInputError(
                f"younger_qcd_ineligible_share must be in [0.0, 1.0]; got {y_qcd_inelig}."
            )
        object.__setattr__(self, "younger_qcd_ineligible_share", y_qcd_inelig)
        object.__setattr__(self, "primary_is_person_2", bool(self.primary_is_person_2))
        object.__setattr__(self, "extend_senior_bonus", bool(self.extend_senior_bonus))

        if self.primary_end_age is not None:
            if isinstance(self.primary_end_age, bool) or not isinstance(
                self.primary_end_age, numbers.Integral
            ):
                raise InvalidInputError(
                    f"primary_end_age must be an integer or None; got {self.primary_end_age!r}."
                )
            object.__setattr__(self, "primary_end_age", int(self.primary_end_age))

        if self.spouse_end_age is not None:
            if isinstance(self.spouse_end_age, bool) or not isinstance(
                self.spouse_end_age, numbers.Integral
            ):
                raise InvalidInputError(
                    f"spouse_end_age must be an integer or None; got {self.spouse_end_age!r}."
                )
            object.__setattr__(self, "spouse_end_age", int(self.spouse_end_age))

        loc_rate = _validate_non_negative_amount(self.local_tax_rate, "local_tax_rate")
        if loc_rate > 100.0:
            raise InvalidInputError(f"local_tax_rate must be between 0.0 and 100.0; got {loc_rate}.")
        object.__setattr__(self, "local_tax_rate", loc_rate)

        if self.flat_state_tax_rate_override is not None:
            ov_rate = _validate_finite_real(
                self.flat_state_tax_rate_override, "flat_state_tax_rate_override"
            )
            if ov_rate > 100.0:
                raise InvalidInputError(
                    f"flat_state_tax_rate_override must be <= 100.0; got {ov_rate}."
                )
            object.__setattr__(self, "flat_state_tax_rate_override", ov_rate)

        fut_st = str(self.future_state or "").strip().upper()
        object.__setattr__(self, "future_state", fut_st)
        if self.future_state_year is not None:
            if isinstance(self.future_state_year, bool) or not isinstance(
                self.future_state_year, numbers.Integral
            ):
                raise InvalidInputError(
                    f"future_state_year must be an integer or None; got {self.future_state_year!r}."
                )
            object.__setattr__(self, "future_state_year", int(self.future_state_year))

        if self.schedule_a is not None and not isinstance(self.schedule_a, ScheduleADeductionInputs):
            raise InvalidInputError(
                f"schedule_a must be a ScheduleADeductionInputs instance or None; got {self.schedule_a!r}."
            )
        if self.schedule_a_by_year is not None:
            clean_sched_a_yr: List[Tuple[int, ScheduleADeductionInputs]] = []
            for yr_k, sa_v in self.schedule_a_by_year:
                yr_i = require_int(yr_k, "schedule_a_by_year.year")
                if not isinstance(sa_v, ScheduleADeductionInputs):
                    raise InvalidInputError(
                        f"schedule_a_by_year[{yr_i}] must be ScheduleADeductionInputs; got {sa_v!r}."
                    )
                clean_sched_a_yr.append((yr_i, sa_v))
            object.__setattr__(self, "schedule_a_by_year", tuple(sorted(clean_sched_a_yr, key=lambda x: x[0])))

        object.__setattr__(self, "extend_salt_cap", bool(self.extend_salt_cap))
        object.__setattr__(
            self,
            "asset_location_mode",
            normalize_asset_location_mode(self.asset_location_mode, strict=True),
        )
        ws_v = _validate_non_negative_amount(self.w_stock, "w_stock")
        wb_v = _validate_non_negative_amount(self.w_bond, "w_bond")
        wk_v = _validate_non_negative_amount(self.w_cash, "w_cash")
        w_tot_v = ws_v + wb_v + wk_v
        if w_tot_v <= 1e-12:
            ws_v, wb_v, wk_v = 1.0, 0.0, 0.0
        else:
            ws_v, wb_v, wk_v = ws_v / w_tot_v, wb_v / w_tot_v, wk_v / w_tot_v
        object.__setattr__(self, "w_stock", ws_v)
        object.__setattr__(self, "w_bond", wb_v)
        object.__setattr__(self, "w_cash", wk_v)
        object.__setattr__(self, "r_bond", _validate_finite_real(self.r_bond, "r_bond"))
        object.__setattr__(self, "r_cash", _validate_finite_real(self.r_cash, "r_cash"))
        if self.y_bond is not None:
            object.__setattr__(self, "y_bond", _validate_non_negative_amount(self.y_bond, "y_bond"))
        if self.y_cash is not None:
            object.__setattr__(self, "y_cash", _validate_non_negative_amount(self.y_cash, "y_cash"))
        object.__setattr__(
            self, "y_stock_div", _validate_non_negative_amount(self.y_stock_div, "y_stock_div")
        )

    @property
    def is_mfj(self) -> bool:
        return self.filing_status == FILING_STATUS_MARRIED_JOINT

    @property
    def has_partner(self) -> bool:
        return self.is_mfj

    @property
    def eff_spouse_age_diff(self) -> int:
        return self.spouse_age_diff if self.is_mfj else 0

    @property
    def eff_younger_trad_share(self) -> float:
        return self.younger_spouse_trad_share if self.is_mfj else 0.0

    def spouse_age_at(self, age: int) -> Optional[int]:
        if not self.is_mfj:
            return None
        return int(age) + self.spouse_age_diff

    def spouse_birth_year_at(self, age: int, spouse_age: Optional[int] = None) -> int:
        if self.spouse_birth_year is not None:
            return self.spouse_birth_year
        eff_diff = (int(spouse_age) - int(age)) if spouse_age is not None else self.eff_spouse_age_diff
        return self.birth_year - eff_diff

    def beneficiary_birth_year_for(
        self, owner: str, spec_birth_year: Optional[int] = None
    ) -> int:
        if spec_birth_year is not None:
            return int(spec_birth_year)
        is_p2 = str(owner or "").strip().lower() == ACCOUNT_OWNER_PERSON_2
        if self.primary_is_person_2:
            if is_p2:
                return int(self.birth_year)
            if self.spouse_birth_year is not None:
                return int(self.spouse_birth_year)
            return int(self.birth_year - self.spouse_age_diff)
        if is_p2:
            if self.spouse_birth_year is not None:
                return int(self.spouse_birth_year)
            return int(self.birth_year - self.spouse_age_diff)
        return int(self.birth_year)

    def primary_alive_at(self, age: int) -> bool:
        return self.primary_end_age is None or int(age) <= self.primary_end_age

    def spouse_alive_at(self, age: int) -> bool:
        if not self.is_mfj:
            return False
        if self.spouse_end_age is None:
            return True
        return (int(age) + self.spouse_age_diff) <= self.spouse_end_age

    def survivor_status_at(self, age: int) -> Tuple[str, int, int, int, bool, bool]:
        """
        Resolves `(filing_status, household_size, stat_age, stat_birth_year, prim_alive, sp_alive)`
        at trajectory index `age`. When one partner in an MFJ couple has passed their `end_age`,
        transitions to Single filing status (`household_size - 1`) anchored to the surviving partner.
        """
        prim_alive = self.primary_alive_at(age)
        if not self.is_mfj:
            return self.filing_status, self.household_size, int(age), self.birth_year, prim_alive, False
        sp_alive = self.spouse_alive_at(age)
        if (prim_alive and sp_alive) or (not prim_alive and not sp_alive):
            return self.filing_status, self.household_size, int(age), self.birth_year, prim_alive, sp_alive
        if prim_alive:
            return (
                FILING_STATUS_SINGLE,
                max(1, self.household_size - 1),
                int(age),
                self.birth_year,
                True,
                False,
            )
        sp_age = int(age) + self.spouse_age_diff
        return (
            FILING_STATUS_SINGLE,
            max(1, self.household_size - 1),
            sp_age,
            self.spouse_birth_year_at(age, sp_age),
            False,
            True,
        )

    def num_seniors_at_age(self, age: int) -> int:
        _fs, _hh, stat_age, _by, prim_alive, sp_alive = self.survivor_status_at(age)
        if not self.is_mfj:
            return 1 if age >= SENIOR_AGE else 0
        if prim_alive != sp_alive:
            return 1 if stat_age >= SENIOR_AGE else 0
        sp_age = age + self.spouse_age_diff
        return (1 if age >= SENIOR_AGE else 0) + (1 if sp_age >= SENIOR_AGE else 0)

    def effective_taxable_interest_yield_rate(self, r_taxable: float) -> float:
        """Resolves the canonical scalar Form 1040 Line 2b taxable bond/cash interest yield rate (`>= 0.0`)."""
        return resolve_taxable_interest_yield_rate(
            real_return=r_taxable,
            inflation_rate=self.inflation_rate,
            cash_percent_cash=self.cash_percent_cash,
            taxable_interest_yield_rate=self.taxable_interest_yield_rate,
        )

    def compute_taxable_interest(self, start_taxable_bal: float, r_taxable: float) -> float:
        """
        Computes annual Form 1040 Line 2b taxable bond/cash interest in real dollars via
        `resolve_taxable_interest_yield_rate`.
        """
        if start_taxable_bal <= 0.0:
            return 0.0
        return max(0.0, start_taxable_bal * self.effective_taxable_interest_yield_rate(r_taxable))

    @property
    def uses_sleeve_asset_location(self) -> bool:
        """True when bucket-level sleeve location or explicit sleeve yields/dividends are active."""
        return bool(
            (
                self.asset_location_mode == ASSET_LOCATION_MODE_TAX_EFFICIENT
                and (self.w_bond > 1e-9 or self.w_cash > 1e-9)
            )
            or self.y_bond is not None
            or self.y_cash is not None
            or self.y_stock_div > 1e-9
        )

    def schedule_a_for_year(
        self,
        cal_year: int,
        override: Optional[ScheduleADeductionInputs] = None,
    ) -> Optional[ScheduleADeductionInputs]:
        """Resolves year-specific Schedule A inputs (`override` -> `schedule_a_by_year` -> `schedule_a`)."""
        if override is not None:
            return override
        if self.schedule_a_by_year:
            yr_i = int(cal_year)
            for k_yr, sa_val in self.schedule_a_by_year:
                if k_yr == yr_i:
                    return sa_val
        return self.schedule_a


@dataclass(frozen=True)
class YearCashFlowInputs:
    """Resolved cash-flow and market return inputs for a single simulation year."""

    year: int
    age: int
    spouse_age: Optional[int] = None
    target_spend: float = 0.0
    ss_income: float = 0.0
    pension_income: float = 0.0
    supplemental_income: float = 0.0
    nontaxable_inflow: float = 0.0
    capex_net_flow: float = 0.0
    planned_conversion: float = 0.0
    planned_trad_withdrawal: float = 0.0
    r_trad: float = 0.0
    r_roth: float = 0.0
    r_taxable: float = 0.0
    lookback_magi: Optional[float] = None
    sepp_limit: float = 0.0
    corridor_label: str = ""
    taxable_interest: Optional[float] = None
    num_seniors_override: Optional[int] = None
    primary_sepp_schedule: Optional[OwnerSeppSchedule] = None
    spouse_sepp_schedule: Optional[OwnerSeppSchedule] = None
    primary_rmd_exempt_bal: float = 0.0
    younger_rmd_exempt_bal: float = 0.0
    primary_rmd_base_override: Optional[float] = None
    younger_rmd_base_override: Optional[float] = None
    primary_emp_rmd_base_override: Optional[float] = None
    younger_emp_rmd_base_override: Optional[float] = None
    planned_ben_trad_withdrawal: float = 0.0
    ben_rmd_base_overrides: Optional[Tuple[Tuple[int, float], ...]] = None
    planned_qcd_primary: float = 0.0
    planned_qcd_younger: float = 0.0
    primary_qcd_ytd: float = 0.0
    younger_qcd_ytd: float = 0.0
    primary_rmd_ytd: float = 0.0
    younger_rmd_ytd: float = 0.0
    primary_emp_rmd_ytd: Optional[float] = None
    younger_emp_rmd_ytd: Optional[float] = None
    primary_roth_converted_ytd: float = 0.0
    younger_roth_converted_ytd: float = 0.0
    primary_sepp_ytd: float = 0.0
    younger_sepp_ytd: float = 0.0
    realized_ordinary_income_ytd: float = 0.0
    non_retirement_ordinary_income: float = 0.0
    apply_ytd_offsets: bool = False
    taxable_qualified_dividends: Optional[float] = None
    medical_outflow: float = 0.0
    schedule_a_override: Optional[ScheduleADeductionInputs] = None
    max_primary_conversion: Optional[float] = None
    max_younger_conversion: Optional[float] = None
    preserve_taxable_for_stepup: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.year, bool) or not isinstance(self.year, numbers.Integral):
            raise InvalidInputError(f"year must be an integer; got {self.year!r}.")
        object.__setattr__(self, "year", int(self.year))

        if isinstance(self.age, bool) or not isinstance(self.age, numbers.Integral):
            raise InvalidInputError(f"age must be an integer; got {self.age!r}.")
        age_int = int(self.age)
        if age_int < 0:
            raise InvalidInputError(f"age cannot be negative ({age_int}).")
        object.__setattr__(self, "age", age_int)

        if self.spouse_age is not None:
            if isinstance(self.spouse_age, bool) or not isinstance(self.spouse_age, numbers.Integral):
                raise InvalidInputError(f"spouse_age must be an integer or None; got {self.spouse_age!r}.")
            object.__setattr__(self, "spouse_age", int(self.spouse_age))

        spend_val = _validate_finite_real(self.target_spend, "target_spend")
        if spend_val < 0.0:
            raise InvalidInputError(f"target_spend cannot be negative ({spend_val}).")
        object.__setattr__(self, "target_spend", spend_val)

        object.__setattr__(self, "ss_income", _validate_non_negative_amount(self.ss_income, "ss_income"))
        object.__setattr__(
            self, "pension_income", _validate_non_negative_amount(self.pension_income, "pension_income")
        )
        object.__setattr__(
            self,
            "supplemental_income",
            _validate_non_negative_amount(self.supplemental_income, "supplemental_income"),
        )
        object.__setattr__(
            self,
            "nontaxable_inflow",
            _validate_non_negative_amount(self.nontaxable_inflow, "nontaxable_inflow"),
        )
        object.__setattr__(
            self, "capex_net_flow", _validate_finite_real(self.capex_net_flow, "capex_net_flow")
        )
        object.__setattr__(
            self,
            "planned_conversion",
            _validate_non_negative_amount(self.planned_conversion, "planned_conversion"),
        )
        object.__setattr__(
            self,
            "planned_trad_withdrawal",
            _validate_non_negative_amount(self.planned_trad_withdrawal, "planned_trad_withdrawal"),
        )
        object.__setattr__(self, "r_trad", _validate_finite_real(self.r_trad, "r_trad"))
        object.__setattr__(self, "r_roth", _validate_finite_real(self.r_roth, "r_roth"))
        object.__setattr__(self, "r_taxable", _validate_finite_real(self.r_taxable, "r_taxable"))
        object.__setattr__(self, "sepp_limit", _validate_non_negative_amount(self.sepp_limit, "sepp_limit"))

        if self.lookback_magi is not None:
            object.__setattr__(
                self, "lookback_magi", _validate_finite_real(self.lookback_magi, "lookback_magi")
            )
        if self.taxable_interest is not None:
            object.__setattr__(
                self,
                "taxable_interest",
                _validate_non_negative_amount(self.taxable_interest, "taxable_interest"),
            )
        object.__setattr__(
            self,
            "primary_rmd_exempt_bal",
            _validate_non_negative_amount(self.primary_rmd_exempt_bal, "primary_rmd_exempt_bal"),
        )
        object.__setattr__(
            self,
            "younger_rmd_exempt_bal",
            _validate_non_negative_amount(self.younger_rmd_exempt_bal, "younger_rmd_exempt_bal"),
        )
        if self.primary_rmd_base_override is not None:
            object.__setattr__(
                self,
                "primary_rmd_base_override",
                _validate_non_negative_amount(self.primary_rmd_base_override, "primary_rmd_base_override"),
            )
        if self.younger_rmd_base_override is not None:
            object.__setattr__(
                self,
                "younger_rmd_base_override",
                _validate_non_negative_amount(self.younger_rmd_base_override, "younger_rmd_base_override"),
            )
        if self.primary_emp_rmd_base_override is not None:
            object.__setattr__(
                self,
                "primary_emp_rmd_base_override",
                _validate_non_negative_amount(
                    self.primary_emp_rmd_base_override, "primary_emp_rmd_base_override"
                ),
            )
        if self.younger_emp_rmd_base_override is not None:
            object.__setattr__(
                self,
                "younger_emp_rmd_base_override",
                _validate_non_negative_amount(
                    self.younger_emp_rmd_base_override, "younger_emp_rmd_base_override"
                ),
            )
        if self.primary_emp_rmd_ytd is not None:
            object.__setattr__(
                self,
                "primary_emp_rmd_ytd",
                _validate_non_negative_amount(self.primary_emp_rmd_ytd, "primary_emp_rmd_ytd"),
            )
        if self.younger_emp_rmd_ytd is not None:
            object.__setattr__(
                self,
                "younger_emp_rmd_ytd",
                _validate_non_negative_amount(self.younger_emp_rmd_ytd, "younger_emp_rmd_ytd"),
            )
        object.__setattr__(
            self,
            "planned_ben_trad_withdrawal",
            _validate_non_negative_amount(
                self.planned_ben_trad_withdrawal, "planned_ben_trad_withdrawal"
            ),
        )
        if self.ben_rmd_base_overrides is not None:
            norm_bases = tuple(
                (
                    require_int(aid, "ben_rmd_base_overrides.account_id", min_value=0),
                    _validate_non_negative_amount(bval, f"ben_rmd_base_overrides[{aid}]"),
                )
                for aid, bval in self.ben_rmd_base_overrides
            )
            object.__setattr__(self, "ben_rmd_base_overrides", norm_bases)
        object.__setattr__(
            self,
            "planned_qcd_primary",
            _validate_non_negative_amount(self.planned_qcd_primary, "planned_qcd_primary"),
        )
        object.__setattr__(
            self,
            "planned_qcd_younger",
            _validate_non_negative_amount(self.planned_qcd_younger, "planned_qcd_younger"),
        )
        if self.max_primary_conversion is not None:
            object.__setattr__(
                self,
                "max_primary_conversion",
                _validate_non_negative_amount(self.max_primary_conversion, "max_primary_conversion"),
            )
        if self.max_younger_conversion is not None:
            object.__setattr__(
                self,
                "max_younger_conversion",
                _validate_non_negative_amount(self.max_younger_conversion, "max_younger_conversion"),
            )
        object.__setattr__(
            self,
            "primary_qcd_ytd",
            _validate_non_negative_amount(self.primary_qcd_ytd, "primary_qcd_ytd"),
        )
        object.__setattr__(
            self,
            "younger_qcd_ytd",
            _validate_non_negative_amount(self.younger_qcd_ytd, "younger_qcd_ytd"),
        )
        object.__setattr__(
            self,
            "primary_rmd_ytd",
            _validate_non_negative_amount(self.primary_rmd_ytd, "primary_rmd_ytd"),
        )
        object.__setattr__(
            self,
            "younger_rmd_ytd",
            _validate_non_negative_amount(self.younger_rmd_ytd, "younger_rmd_ytd"),
        )
        object.__setattr__(
            self,
            "primary_roth_converted_ytd",
            _validate_non_negative_amount(
                self.primary_roth_converted_ytd, "primary_roth_converted_ytd"
            ),
        )
        object.__setattr__(
            self,
            "younger_roth_converted_ytd",
            _validate_non_negative_amount(
                self.younger_roth_converted_ytd, "younger_roth_converted_ytd"
            ),
        )
        object.__setattr__(
            self,
            "primary_sepp_ytd",
            _validate_non_negative_amount(self.primary_sepp_ytd, "primary_sepp_ytd"),
        )
        object.__setattr__(
            self,
            "younger_sepp_ytd",
            _validate_non_negative_amount(self.younger_sepp_ytd, "younger_sepp_ytd"),
        )
        object.__setattr__(
            self,
            "realized_ordinary_income_ytd",
            _validate_non_negative_amount(
                self.realized_ordinary_income_ytd, "realized_ordinary_income_ytd"
            ),
        )
        object.__setattr__(
            self,
            "non_retirement_ordinary_income",
            _validate_non_negative_amount(
                self.non_retirement_ordinary_income, "non_retirement_ordinary_income"
            ),
        )
        object.__setattr__(self, "apply_ytd_offsets", bool(self.apply_ytd_offsets))
        if self.taxable_qualified_dividends is not None:
            object.__setattr__(
                self,
                "taxable_qualified_dividends",
                _validate_non_negative_amount(
                    self.taxable_qualified_dividends, "taxable_qualified_dividends"
                ),
            )
        object.__setattr__(
            self,
            "medical_outflow",
            _validate_non_negative_amount(self.medical_outflow, "medical_outflow"),
        )
        if self.schedule_a_override is not None and not isinstance(
            self.schedule_a_override, ScheduleADeductionInputs
        ):
            raise InvalidInputError(
                f"schedule_a_override must be ScheduleADeductionInputs or None; got {self.schedule_a_override!r}."
            )
        if not isinstance(self.preserve_taxable_for_stepup, bool):
            raise InvalidInputError(
                f"preserve_taxable_for_stepup must be a bool; got {self.preserve_taxable_for_stepup!r}."
            )


def evaluate_household_ss_and_pension_at_age(
    age: int,
    *,
    has_partner: bool = False,
    spouse_age_diff: int = 0,
    primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    ss_benefit: float = 0.0,
    ss_start_age: int = 67,
    spouse_ss_benefit: float = 0.0,
    spouse_ss_start_age: int = 67,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    pension_income: float = 0.0,
    pension_start_age: int = 0,
    pension_end_age: int = 120,
    pension_1_has_cola: bool = False,
    pension_anchor_age: Optional[int] = None,
    spouse_pension_income: float = 0.0,
    spouse_pension_start_age: int = 0,
    spouse_pension_end_age: int = 120,
    pension_2_has_cola: bool = False,
    spouse_pension_anchor_age: Optional[int] = None,
    inflation_rate: float = 0.0,
    primary_pension_active: bool = True,
    spouse_pension_active: bool = True,
    earned_income_1: float = 0.0,
    earned_income_2: float = 0.0,
    apply_earnings_test: bool = False,
    return_withheld_months: bool = False,
) -> Any:
    """
    Canonical two-person Social Security (own benefit, SSA §202 spousal top-up, §202(e)/(f)
    survivor benefit, and optional pre-FRA §203 earnings test) and real-dollar pension evaluator.
    """
    age_i = int(age)
    eff_partner = bool(has_partner)
    eff_diff = int(spouse_age_diff) if eff_partner else 0
    sp_age = age_i + eff_diff
    p1_alive = primary_end_age is None or age_i <= int(primary_end_age)
    p2_alive = bool(eff_partner and (spouse_end_age is None or sp_age <= int(spouse_end_age)))

    own_b1 = max(0.0, float(ss_benefit))
    own_b2 = max(0.0, float(spouse_ss_benefit)) if eff_partner else 0.0
    claim_1 = int(ss_start_age)
    claim_2 = int(spouse_ss_start_age)
    pia_1 = max(0.0, float(ss_pia_1))
    pia_2 = max(0.0, float(ss_pia_2)) if eff_partner else 0.0
    withheld_m1 = 0.0
    withheld_m2 = 0.0

    if not eff_partner:
        if not p1_alive:
            ss_total = 0.0
        elif apply_earnings_test:
            pay_1 = calculate_payable_ss_with_earnings_test(
                own_b1, age_i, claim_1, earned_income=float(earned_income_1)
            )
            if age_i >= claim_1 and age_i < SOCIAL_SECURITY_FULL_RETIREMENT_AGE and own_b1 > 0.0:
                withheld_m1 = 12.0 * max(0.0, own_b1 - pay_1) / own_b1
            ss_total = max(0.0, pay_1)
        else:
            ss_total = own_b1 if age_i >= claim_1 else 0.0
    elif p1_alive and p2_alive:
        top_1, top_2 = calculate_spousal_ss_top_up(
            age_1=age_i,
            claim_age_1=claim_1,
            own_benefit_1=own_b1,
            pia_1=pia_1,
            age_2=sp_age,
            claim_age_2=claim_2,
            own_benefit_2=own_b2,
            pia_2=pia_2,
        )
        if apply_earnings_test:
            pay_1 = calculate_payable_ss_with_earnings_test(
                own_b1, age_i, claim_1, earned_income=float(earned_income_1)
            )
            if age_i >= claim_1 and age_i < SOCIAL_SECURITY_FULL_RETIREMENT_AGE and own_b1 > 0.0:
                withheld_m1 = 12.0 * max(0.0, own_b1 - pay_1) / own_b1
            pay_2 = calculate_payable_ss_with_earnings_test(
                own_b2, sp_age, claim_2, earned_income=float(earned_income_2)
            )
            if sp_age >= claim_2 and sp_age < SOCIAL_SECURITY_FULL_RETIREMENT_AGE and own_b2 > 0.0:
                withheld_m2 = 12.0 * max(0.0, own_b2 - pay_2) / own_b2
            pay_t1 = (
                calculate_payable_ss_with_earnings_test(
                    top_1, age_i, claim_1, earned_income=float(earned_income_1)
                )
                if top_1 > 0.0
                else 0.0
            )
            pay_t2 = (
                calculate_payable_ss_with_earnings_test(
                    top_2, sp_age, claim_2, earned_income=float(earned_income_2)
                )
                if top_2 > 0.0
                else 0.0
            )
            ss_total = max(0.0, pay_1 + pay_2 + pay_t1 + pay_t2)
        else:
            o1 = own_b1 if age_i >= claim_1 else 0.0
            o2 = own_b2 if sp_age >= claim_2 else 0.0
            ss_total = max(0.0, o1 + o2 + top_1 + top_2)
    elif p1_alive and not p2_alive:
        widow_start_1 = (
            (int(spouse_end_age) + 1 - eff_diff) if spouse_end_age is not None else age_i
        )
        gross_surv_1 = calculate_survivor_ss_benefit(
            survivor_own_benefit=own_b1,
            survivor_age=age_i,
            survivor_claim_age=claim_1,
            deceased_benefit=own_b2,
            widow_start_age=widow_start_1,
        )
        ss_total = max(
            0.0,
            calculate_payable_ss_with_earnings_test(
                gross_surv_1, age_i, min(claim_1, 60), earned_income=float(earned_income_1)
            )
            if apply_earnings_test
            else gross_surv_1,
        )
    elif p2_alive and not p1_alive:
        widow_start_2 = (
            (int(primary_end_age) + 1 + eff_diff) if primary_end_age is not None else sp_age
        )
        gross_surv_2 = calculate_survivor_ss_benefit(
            survivor_own_benefit=own_b2,
            survivor_age=sp_age,
            survivor_claim_age=claim_2,
            deceased_benefit=own_b1,
            widow_start_age=widow_start_2,
        )
        ss_total = max(
            0.0,
            calculate_payable_ss_with_earnings_test(
                gross_surv_2, sp_age, min(claim_2, 60), earned_income=float(earned_income_2)
            )
            if apply_earnings_test
            else gross_surv_2,
        )
    else:
        ss_total = 0.0

    eff_inf = float(inflation_rate)
    prim_pen = (
        compute_real_pension_at_age(
            pension_annual=float(pension_income),
            age=age_i,
            start_age=int(pension_start_age),
            end_age=int(pension_end_age),
            has_cola=bool(pension_1_has_cola),
            inflation_rate=eff_inf,
            anchor_age=pension_anchor_age,
        )
        if (p1_alive and primary_pension_active and float(pension_income) > 0.0)
        else 0.0
    )
    sp_pen = (
        compute_real_pension_at_age(
            pension_annual=float(spouse_pension_income),
            age=sp_age,
            start_age=int(spouse_pension_start_age),
            end_age=int(spouse_pension_end_age),
            has_cola=bool(pension_2_has_cola),
            inflation_rate=eff_inf,
            anchor_age=spouse_pension_anchor_age,
        )
        if (p2_alive and spouse_pension_active and float(spouse_pension_income) > 0.0)
        else 0.0
    )
    pension_total = max(0.0, prim_pen + sp_pen)
    if return_withheld_months:
        return ss_total, pension_total, withheld_m1, withheld_m2
    return ss_total, pension_total


@dataclass(frozen=True)
class RetirementSchedules:
    """Normalized age-indexed cash-flow schedules across a retirement horizon."""

    base_spend: float
    ss_benefit: float = 0.0
    ss_start_age: int = 67
    spouse_ss_benefit: float = 0.0
    spouse_ss_start_age: int = 67
    ss_pia_1: float = 0.0
    ss_pia_2: float = 0.0
    pension_income: float = 0.0
    pension_start_age: int = 0
    pension_end_age: int = 120
    pension_1_has_cola: bool = False
    pension_anchor_age: Optional[int] = None
    spouse_pension_income: float = 0.0
    spouse_pension_start_age: int = 0
    spouse_pension_end_age: int = 120
    pension_2_has_cola: bool = False
    spouse_pension_anchor_age: Optional[int] = None
    supplemental_income: float = 0.0
    supplemental_start_age: int = 0
    supplemental_end_age: int = 95
    age_spend_schedule: Optional[Dict[int, float]] = None
    age_nontaxable_inflow_schedule: Optional[Dict[int, float]] = None
    age_supplemental_income_schedule: Optional[Dict[int, float]] = None
    planned_conversions: Optional[Dict[int, float]] = None
    planned_trad_withdrawals: Optional[Dict[int, float]] = None
    planned_ben_trad_withdrawals: Optional[Dict[int, float]] = None
    age_qcd_schedule: Optional[Dict[int, Tuple[float, float]]] = None
    age_medical_spend_schedule: Optional[Dict[int, float]] = None

    def __post_init__(self) -> None:
        spend_val = _validate_finite_real(self.base_spend, "target_spend")
        if spend_val < 0.0:
            raise InvalidInputError(f"target_spend cannot be negative ({spend_val}).")
        object.__setattr__(self, "base_spend", spend_val)

        object.__setattr__(self, "ss_benefit", _validate_non_negative_amount(self.ss_benefit, "ss_benefit"))
        object.__setattr__(
            self,
            "spouse_ss_benefit",
            _validate_non_negative_amount(self.spouse_ss_benefit, "spouse_ss_benefit"),
        )
        object.__setattr__(self, "ss_pia_1", _validate_non_negative_amount(self.ss_pia_1, "ss_pia_1"))
        object.__setattr__(self, "ss_pia_2", _validate_non_negative_amount(self.ss_pia_2, "ss_pia_2"))
        object.__setattr__(
            self, "pension_income", _validate_non_negative_amount(self.pension_income, "pension_income")
        )
        object.__setattr__(
            self,
            "spouse_pension_income",
            _validate_non_negative_amount(self.spouse_pension_income, "spouse_pension_income"),
        )
        object.__setattr__(self, "pension_1_has_cola", bool(self.pension_1_has_cola))
        object.__setattr__(self, "pension_2_has_cola", bool(self.pension_2_has_cola))
        object.__setattr__(
            self,
            "supplemental_income",
            _validate_non_negative_amount(self.supplemental_income, "supplemental_income"),
        )
        object.__setattr__(
            self,
            "age_spend_schedule",
            normalize_age_schedule(self.age_spend_schedule, "age_spend_schedule"),
        )
        object.__setattr__(
            self,
            "age_nontaxable_inflow_schedule",
            normalize_age_schedule(
                self.age_nontaxable_inflow_schedule, "age_nontaxable_inflow_schedule"
            ),
        )
        object.__setattr__(
            self,
            "age_supplemental_income_schedule",
            normalize_age_schedule(
                self.age_supplemental_income_schedule, "age_supplemental_income_schedule"
            ),
        )
        object.__setattr__(
            self,
            "planned_conversions",
            normalize_age_schedule(self.planned_conversions, "planned_conversions"),
        )
        object.__setattr__(
            self,
            "planned_trad_withdrawals",
            normalize_age_schedule(self.planned_trad_withdrawals, "planned_trad_withdrawals"),
        )
        object.__setattr__(
            self,
            "planned_ben_trad_withdrawals",
            normalize_age_schedule(
                self.planned_ben_trad_withdrawals, "planned_ben_trad_withdrawals"
            ),
        )
        object.__setattr__(
            self,
            "age_qcd_schedule",
            normalize_age_qcd_schedule(self.age_qcd_schedule, "age_qcd_schedule"),
        )
        object.__setattr__(
            self,
            "age_medical_spend_schedule",
            normalize_age_schedule(self.age_medical_spend_schedule, "age_medical_spend_schedule"),
        )

    def ss_at_age(self, age: int, profile: TaxPlanningProfile) -> float:
        ss_val, _ = evaluate_household_ss_and_pension_at_age(
            age=age,
            has_partner=profile.is_mfj,
            spouse_age_diff=profile.eff_spouse_age_diff,
            primary_end_age=profile.primary_end_age,
            spouse_end_age=profile.spouse_end_age,
            ss_benefit=self.ss_benefit,
            ss_start_age=self.ss_start_age,
            spouse_ss_benefit=self.spouse_ss_benefit,
            spouse_ss_start_age=self.spouse_ss_start_age,
            ss_pia_1=self.ss_pia_1,
            ss_pia_2=self.ss_pia_2,
        )
        return float(ss_val)

    def pension_at_age(
        self,
        age: int,
        profile: Optional[TaxPlanningProfile] = None,
        inflation_rate: Optional[float] = None,
    ) -> float:
        eff_inf = (
            float(inflation_rate)
            if inflation_rate is not None
            else (profile.inflation_rate if profile is not None else 0.0)
        )
        _, pen_val = evaluate_household_ss_and_pension_at_age(
            age=age,
            has_partner=bool(profile is not None and profile.is_mfj),
            spouse_age_diff=profile.eff_spouse_age_diff if profile is not None else 0,
            primary_end_age=profile.primary_end_age if profile is not None else None,
            spouse_end_age=profile.spouse_end_age if profile is not None else None,
            pension_income=self.pension_income,
            pension_start_age=self.pension_start_age,
            pension_end_age=self.pension_end_age,
            pension_1_has_cola=self.pension_1_has_cola,
            pension_anchor_age=self.pension_anchor_age,
            spouse_pension_income=self.spouse_pension_income if profile is not None else 0.0,
            spouse_pension_start_age=self.spouse_pension_start_age,
            spouse_pension_end_age=self.spouse_pension_end_age,
            pension_2_has_cola=self.pension_2_has_cola,
            spouse_pension_anchor_age=self.spouse_pension_anchor_age,
            inflation_rate=eff_inf,
        )
        return float(pen_val)

    def supplemental_at_age(self, age: int) -> float:
        return resolve_age_supplemental_income(
            age=age,
            supplemental_income=self.supplemental_income,
            supplemental_income_start_age=self.supplemental_start_age,
            supplemental_income_end_age=self.supplemental_end_age,
            age_supplemental_income_schedule=self.age_supplemental_income_schedule,
        )

    def spend_at_age(self, age: int) -> float:
        return resolve_age_spend(age, self.base_spend, self.age_spend_schedule)

    def nontaxable_at_age(self, age: int) -> float:
        return resolve_age_nontaxable_inflow(age, self.age_nontaxable_inflow_schedule)

    def conversion_at_age(self, age: int) -> float:
        if self.planned_conversions is not None and age in self.planned_conversions:
            return self.planned_conversions[age]
        return 0.0

    def trad_withdrawal_at_age(self, age: int) -> float:
        if self.planned_trad_withdrawals is not None and age in self.planned_trad_withdrawals:
            return self.planned_trad_withdrawals[age]
        return 0.0

    def ben_trad_withdrawal_at_age(self, age: int) -> float:
        if (
            self.planned_ben_trad_withdrawals is not None
            and age in self.planned_ben_trad_withdrawals
        ):
            return self.planned_ben_trad_withdrawals[age]
        return 0.0

    def qcd_at_age(self, age: int) -> Tuple[float, float]:
        if self.age_qcd_schedule is not None and age in self.age_qcd_schedule:
            return self.age_qcd_schedule[age]
        return 0.0, 0.0

    def total_qcd_at_age(self, age: int) -> float:
        q1, q2 = self.qcd_at_age(age)
        return q1 + q2

    def medical_at_age(self, age: int) -> float:
        if self.age_medical_spend_schedule is not None and age in self.age_medical_spend_schedule:
            return self.age_medical_spend_schedule[age]
        return 0.0

    def build_year_inputs(
        self,
        *,
        year: int,
        age: int,
        profile: TaxPlanningProfile,
        r_trad: float,
        r_roth: float,
        r_taxable: float,
        lookback_magi: Optional[float] = None,
        sepp_limit: float = 0.0,
        planned_conversion: Optional[float] = None,
        planned_trad_withdrawal: Optional[float] = None,
        planned_ben_trad_withdrawal: Optional[float] = None,
        target_spend_override: Optional[float] = None,
        corridor_label: str = "",
        capex_net_flow: float = 0.0,
        taxable_interest: Optional[float] = None,
        primary_sepp_schedule: Optional[OwnerSeppSchedule] = None,
        spouse_sepp_schedule: Optional[OwnerSeppSchedule] = None,
        primary_rmd_exempt_bal: float = 0.0,
        younger_rmd_exempt_bal: float = 0.0,
        primary_rmd_base_override: Optional[float] = None,
        younger_rmd_base_override: Optional[float] = None,
        primary_emp_rmd_base_override: Optional[float] = None,
        younger_emp_rmd_base_override: Optional[float] = None,
        ben_rmd_base_overrides: Optional[Tuple[Tuple[int, float], ...]] = None,
        planned_qcd_primary: Optional[float] = None,
        planned_qcd_younger: Optional[float] = None,
        primary_qcd_ytd: float = 0.0,
        younger_qcd_ytd: float = 0.0,
        primary_rmd_ytd: float = 0.0,
        younger_rmd_ytd: float = 0.0,
        primary_emp_rmd_ytd: Optional[float] = None,
        younger_emp_rmd_ytd: Optional[float] = None,
        primary_roth_converted_ytd: float = 0.0,
        younger_roth_converted_ytd: float = 0.0,
        primary_sepp_ytd: float = 0.0,
        younger_sepp_ytd: float = 0.0,
        realized_ordinary_income_ytd: float = 0.0,
        apply_ytd_offsets: bool = False,
        taxable_qualified_dividends: Optional[float] = None,
        medical_outflow: Optional[float] = None,
        schedule_a_override: Optional[ScheduleADeductionInputs] = None,
        preserve_taxable_for_stepup: bool = False,
    ) -> YearCashFlowInputs:
        conv = self.conversion_at_age(age) if planned_conversion is None else planned_conversion
        trad_w = (
            self.trad_withdrawal_at_age(age)
            if planned_trad_withdrawal is None
            else planned_trad_withdrawal
        )
        ben_w = (
            self.ben_trad_withdrawal_at_age(age)
            if planned_ben_trad_withdrawal is None
            else planned_ben_trad_withdrawal
        )
        sched_q1, sched_q2 = self.qcd_at_age(age)
        qcd_p = sched_q1 if planned_qcd_primary is None else planned_qcd_primary
        qcd_y = sched_q2 if planned_qcd_younger is None else planned_qcd_younger
        spend = self.spend_at_age(age) if target_spend_override is None else target_spend_override
        return YearCashFlowInputs(
            year=year,
            age=age,
            spouse_age=profile.spouse_age_at(age),
            target_spend=spend,
            ss_income=self.ss_at_age(age, profile),
            pension_income=self.pension_at_age(age, profile),
            supplemental_income=self.supplemental_at_age(age),
            nontaxable_inflow=self.nontaxable_at_age(age),
            capex_net_flow=capex_net_flow,
            planned_conversion=conv,
            planned_trad_withdrawal=trad_w,
            planned_ben_trad_withdrawal=ben_w,
            r_trad=r_trad,
            r_roth=r_roth,
            r_taxable=r_taxable,
            lookback_magi=lookback_magi,
            sepp_limit=sepp_limit,
            corridor_label=corridor_label,
            taxable_interest=taxable_interest,
            primary_sepp_schedule=primary_sepp_schedule,
            spouse_sepp_schedule=spouse_sepp_schedule,
            primary_rmd_exempt_bal=primary_rmd_exempt_bal,
            younger_rmd_exempt_bal=younger_rmd_exempt_bal,
            primary_rmd_base_override=primary_rmd_base_override,
            younger_rmd_base_override=younger_rmd_base_override,
            primary_emp_rmd_base_override=primary_emp_rmd_base_override,
            younger_emp_rmd_base_override=younger_emp_rmd_base_override,
            ben_rmd_base_overrides=ben_rmd_base_overrides,
            planned_qcd_primary=qcd_p,
            planned_qcd_younger=qcd_y,
            primary_qcd_ytd=primary_qcd_ytd,
            younger_qcd_ytd=younger_qcd_ytd,
            primary_rmd_ytd=primary_rmd_ytd,
            younger_rmd_ytd=younger_rmd_ytd,
            primary_emp_rmd_ytd=primary_emp_rmd_ytd,
            younger_emp_rmd_ytd=younger_emp_rmd_ytd,
            primary_roth_converted_ytd=primary_roth_converted_ytd,
            younger_roth_converted_ytd=younger_roth_converted_ytd,
            primary_sepp_ytd=primary_sepp_ytd,
            younger_sepp_ytd=younger_sepp_ytd,
            realized_ordinary_income_ytd=realized_ordinary_income_ytd,
            apply_ytd_offsets=apply_ytd_offsets,
            taxable_qualified_dividends=taxable_qualified_dividends,
            medical_outflow=(
                self.medical_at_age(age) if medical_outflow is None else medical_outflow
            ),
            schedule_a_override=schedule_a_override,
            preserve_taxable_for_stepup=preserve_taxable_for_stepup,
        )


@dataclass(frozen=True, slots=True)
class AccountState:
    """Immutable snapshot of multi-account balances, Beneficiary IRA balances, and taxable cost basis."""

    trad_primary_bal: float
    trad_younger_bal: float
    roth_bal: float
    taxable_bal: float
    taxable_basis: float
    beneficiary_balances: Tuple[Tuple[int, float], ...] = ()
    beneficiary_roth_ids: Tuple[int, ...] = ()
    trad_primary_emp_bal: Optional[float] = None
    trad_younger_emp_bal: Optional[float] = None
    hsa_bal: float = 0.0
    roth_contrib_basis: Optional[float] = None
    unseasoned_conversions: Tuple[Tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        vals = (
            ("trad_primary_bal", self.trad_primary_bal),
            ("trad_younger_bal", self.trad_younger_bal),
            ("roth_bal", self.roth_bal),
            ("hsa_bal", self.hsa_bal),
            ("taxable_bal", self.taxable_bal),
            ("taxable_basis", self.taxable_basis),
        )
        for label, raw in vals:
            v = _validate_finite_real(raw, label)
            if v < 0.0:
                raise InvalidInputError(
                    f"Account balances cannot be negative ({label}={v})."
                )
            object.__setattr__(self, label, v)

        # IRC §1012: historical cost basis is preserved across unrealized mark-to-market
        # declines (`taxable_basis > taxable_bal` when `taxable_bal > 1e-9`), zeroing only on depletion.
        if self.taxable_bal <= 1e-9:
            object.__setattr__(self, "taxable_basis", 0.0)

        if self.trad_primary_emp_bal is not None:
            ep_val = _validate_finite_real(self.trad_primary_emp_bal, "trad_primary_emp_bal")
            if ep_val < 0.0:
                raise InvalidInputError(
                    f"Account balances cannot be negative (trad_primary_emp_bal={ep_val})."
                )
            object.__setattr__(
                self, "trad_primary_emp_bal", min(self.trad_primary_bal, ep_val)
            )
        if self.trad_younger_emp_bal is not None:
            ey_val = _validate_finite_real(self.trad_younger_emp_bal, "trad_younger_emp_bal")
            if ey_val < 0.0:
                raise InvalidInputError(
                    f"Account balances cannot be negative (trad_younger_emp_bal={ey_val})."
                )
            object.__setattr__(
                self, "trad_younger_emp_bal", min(self.trad_younger_bal, ey_val)
            )

        if self.beneficiary_balances:
            clean_ben: List[Tuple[int, float]] = []
            for raw_aid, raw_b in self.beneficiary_balances:
                aid = require_int(raw_aid, "beneficiary_balances.account_id", min_value=0)
                b_val = _validate_finite_real(raw_b, f"beneficiary_balances[{aid}]")
                if b_val < 0.0:
                    raise InvalidInputError(
                        f"Beneficiary account balance cannot be negative (account_id={aid}, bal={b_val})."
                    )
                clean_ben.append((aid, b_val))
            object.__setattr__(self, "beneficiary_balances", tuple(clean_ben))

        if self.beneficiary_roth_ids:
            clean_rids = tuple(
                require_int(rid, "beneficiary_roth_ids", min_value=0)
                for rid in self.beneficiary_roth_ids
            )
            object.__setattr__(self, "beneficiary_roth_ids", clean_rids)

        if self.unseasoned_conversions:
            merged_unseasoned: Dict[int, float] = {}
            for raw_yr, raw_amt in self.unseasoned_conversions:
                c_yr = require_int(raw_yr, "unseasoned_conversions.year")
                c_amt = _validate_finite_real(raw_amt, f"unseasoned_conversions[{c_yr}]")
                if c_amt < 0.0:
                    raise InvalidInputError(
                        f"unseasoned_conversions amount cannot be negative (year={c_yr}, amt={c_amt})."
                    )
                if c_amt > 1e-9:
                    merged_unseasoned[c_yr] = merged_unseasoned.get(c_yr, 0.0) + c_amt
            clean_unseasoned = (
                tuple(sorted(merged_unseasoned.items(), key=lambda x: x[0]))
                if self.roth_bal > 1e-9
                else ()
            )
            object.__setattr__(self, "unseasoned_conversions", clean_unseasoned)
        else:
            object.__setattr__(self, "unseasoned_conversions", ())

        if self.roth_contrib_basis is not None:
            rb_val = _validate_finite_real(self.roth_contrib_basis, "roth_contrib_basis")
            if rb_val < 0.0:
                raise InvalidInputError(
                    f"Account balances cannot be negative (roth_contrib_basis={rb_val})."
                )
            object.__setattr__(
                self, "roth_contrib_basis", 0.0 if self.roth_bal <= 1e-9 else rb_val
            )
        elif self.unseasoned_conversions:
            object.__setattr__(self, "roth_contrib_basis", 0.0)

    @property
    def trad_bal(self) -> float:
        return self.trad_primary_bal + self.trad_younger_bal

    @property
    def ben_trad_bal(self) -> float:
        if not self.beneficiary_balances:
            return 0.0
        roth_set = set(self.beneficiary_roth_ids)
        return sum(bal for aid, bal in self.beneficiary_balances if aid not in roth_set)

    @property
    def ben_roth_bal(self) -> float:
        if not self.beneficiary_balances or not self.beneficiary_roth_ids:
            return 0.0
        roth_set = set(self.beneficiary_roth_ids)
        return sum(bal for aid, bal in self.beneficiary_balances if aid in roth_set)

    @property
    def total_bal(self) -> float:
        ben_tot = sum(bal for _, bal in self.beneficiary_balances) if self.beneficiary_balances else 0.0
        return (
            self.trad_primary_bal
            + self.trad_younger_bal
            + self.roth_bal
            + self.hsa_bal
            + self.taxable_bal
            + ben_tot
        )

    @classmethod
    def zero(
        cls,
        beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    ) -> "AccountState":
        ben_bals = tuple((s.account_id, 0.0) for s in beneficiary_specs)
        ben_rids = tuple(s.account_id for s in beneficiary_specs if s.tax_type == ACCOUNT_TYPE_ROTH)
        return cls(
            trad_primary_bal=0.0,
            trad_younger_bal=0.0,
            roth_bal=0.0,
            taxable_bal=0.0,
            taxable_basis=0.0,
            beneficiary_balances=ben_bals,
            beneficiary_roth_ids=ben_rids,
            trad_primary_emp_bal=0.0,
            trad_younger_emp_bal=0.0,
            hsa_bal=0.0,
            roth_contrib_basis=0.0,
            unseasoned_conversions=(),
        )

    @classmethod
    def from_balances(
        cls,
        *,
        trad_bal: float,
        roth_bal: float,
        taxable_bal: float,
        taxable_basis: Optional[float] = None,
        taxable_basis_pct: float = CALC_DEFAULT_TAXABLE_BASIS_PCT,
        is_mfj: bool = False,
        younger_spouse_trad_share: float = 0.0,
        beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
        beneficiary_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
        trad_primary_emp_bal: Optional[float] = None,
        trad_younger_emp_bal: Optional[float] = None,
        primary_qcd_ineligible_share: Optional[float] = None,
        younger_qcd_ineligible_share: Optional[float] = None,
        hsa_bal: float = 0.0,
        roth_contrib_basis: Optional[float] = None,
        unseasoned_conversions: Sequence[Tuple[int, float]] = (),
    ) -> "AccountState":
        t_val = _validate_finite_real(trad_bal, "trad_bal")
        r_val = _validate_finite_real(roth_bal, "roth_bal")
        h_val = _validate_finite_real(hsa_bal, "hsa_bal")
        x_val = _validate_finite_real(taxable_bal, "taxable_bal")
        if t_val < 0.0 or r_val < 0.0 or h_val < 0.0 or x_val < 0.0:
            raise InvalidInputError(
                f"Account balances cannot be negative (trad={t_val}, roth={r_val}, hsa={h_val}, taxable={x_val})."
            )

        if taxable_basis is not None:
            b_raw = _validate_finite_real(taxable_basis, "taxable_basis")
            if b_raw < 0.0:
                raise InvalidInputError(f"Account balances cannot be negative (taxable_basis={b_raw}).")
            b_val = 0.0 if x_val <= 1e-9 else b_raw
        else:
            pct = _validate_finite_real(taxable_basis_pct, "taxable_basis_pct")
            if pct < 0.0:
                raise InvalidInputError(f"taxable_basis_pct cannot be negative; got {pct}.")
            b_val = 0.0 if x_val <= 1e-9 else x_val * (pct / 100.0)

        eff_share = max(0.0, min(1.0, float(younger_spouse_trad_share))) if is_mfj else 0.0
        t_yng = t_val * eff_share
        t_prim = max(0.0, t_val - t_yng)

        resolved_emp_p = trad_primary_emp_bal
        if resolved_emp_p is None and primary_qcd_ineligible_share is not None:
            resolved_emp_p = t_prim * max(0.0, min(1.0, float(primary_qcd_ineligible_share)))
        resolved_emp_y = trad_younger_emp_bal
        if resolved_emp_y is None and younger_qcd_ineligible_share is not None:
            resolved_emp_y = (
                t_yng * max(0.0, min(1.0, float(younger_qcd_ineligible_share)))
                if is_mfj
                else 0.0
            )

        ben_rids = tuple(s.account_id for s in beneficiary_specs if s.tax_type == ACCOUNT_TYPE_ROTH)
        if beneficiary_balances is not None:
            eff_ben_bals = tuple(beneficiary_balances)
        elif beneficiary_specs:
            eff_ben_bals = tuple((s.account_id, s.prior_year_end_bal) for s in beneficiary_specs)
        else:
            eff_ben_bals = ()

        return cls(
            trad_primary_bal=t_prim,
            trad_younger_bal=t_yng,
            roth_bal=r_val,
            taxable_bal=x_val,
            taxable_basis=b_val,
            beneficiary_balances=eff_ben_bals,
            beneficiary_roth_ids=ben_rids,
            trad_primary_emp_bal=resolved_emp_p,
            trad_younger_emp_bal=resolved_emp_y,
            hsa_bal=h_val,
            roth_contrib_basis=roth_contrib_basis,
            unseasoned_conversions=tuple((int(y), float(a)) for y, a in unseasoned_conversions),
        )


@dataclass(frozen=True)
class Form8606RothStepResult:
    """Statutory Form 8606 Part III Roth IRA distribution ordering and 5-year conversion FIFO outcome."""

    seasoned_drawn: float
    unseasoned_drawn: float
    earnings_drawn: float
    recapture_penalty: float
    earnings_penalty: float
    taxable_roth_earnings: float
    next_roth_contrib_basis: Optional[float]
    next_unseasoned_conversions: Tuple[Tuple[int, float], ...]


def evaluate_form_8606_roth_step(
    *,
    cal_year: int,
    start_roth_contrib_basis: Optional[float],
    start_unseasoned_conversions: Sequence[Tuple[int, float]],
    grown_roth_bal: float,
    total_roth_draw: float,
    owner_under_60: bool,
    start_roth_bal: Optional[float] = None,
    unseasoned_under_60: Optional[bool] = None,
    older_owner_age: Optional[int] = None,
    new_under60_conversion: float = 0.0,
    new_60plus_conversion: float = 0.0,
    roth_contribution_added: float = 0.0,
) -> Form8606RothStepResult:
    """
    Evaluates statutory Form 8606 Part III Roth distribution ordering for calendar year `cal_year`:
      1. Seasoned contribution basis + matured (`cal_year - conv_year >= 5` or converting owner
         attaining age `>= 60`) conversions (`$0` tax, `$0` penalty).
      2. Unseasoned (`cal_year - conv_year < 5`) pre-59.5 conversions FIFO (`$0` income tax, `10%` IRC §408A(d)(3)(F)
         recapture penalty when `unseasoned_under_60`).
      3. Investment earnings (`ordinary income + 10%` IRC §72(t) penalty when `owner_under_60`; `$0` when `>= 60`).
    """
    yr_i = int(cal_year)
    draw = max(0.0, float(total_roth_draw))
    grown = max(0.0, float(grown_roth_bal))
    add_u60 = max(0.0, float(new_under60_conversion))
    add_60p = max(0.0, float(new_60plus_conversion))
    add_contrib = max(0.0, float(roth_contribution_added))
    eff_unseasoned_u60 = owner_under_60 if unseasoned_under_60 is None else bool(unseasoned_under_60)

    if start_roth_contrib_basis is None and not start_unseasoned_conversions:
        rem_roth = max(0.0, grown - draw)
        if add_u60 > 1e-9:
            end_tot = rem_roth + add_u60 + add_60p + add_contrib
            if end_tot <= 1e-9:
                return Form8606RothStepResult(draw, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ())
            init_principal_rem = max(
                0.0,
                (grown if start_roth_bal is None else max(0.0, float(start_roth_bal))) - draw,
            )
            return Form8606RothStepResult(
                seasoned_drawn=draw,
                unseasoned_drawn=0.0,
                earnings_drawn=0.0,
                recapture_penalty=0.0,
                earnings_penalty=0.0,
                taxable_roth_earnings=0.0,
                next_roth_contrib_basis=min(rem_roth, init_principal_rem) + add_60p + add_contrib,
                next_unseasoned_conversions=((yr_i, add_u60),),
            )
        return Form8606RothStepResult(draw, 0.0, 0.0, 0.0, 0.0, 0.0, None, ())

    matured = 0.0
    active_q: List[Tuple[int, float]] = []
    for c_yr, c_amt in sorted(start_unseasoned_conversions, key=lambda x: int(x[0])):
        amt_f = max(0.0, float(c_amt))
        if amt_f <= 1e-9:
            continue
        yrs_elapsed = yr_i - int(c_yr)
        older_turned_60_since_conv = bool(
            older_owner_age is not None
            and older_owner_age >= ROTH_PENALTY_FREE_AGE
            and (older_owner_age - yrs_elapsed) < ROTH_PENALTY_FREE_AGE
        )
        if yrs_elapsed >= 5 or (not eff_unseasoned_u60) or older_turned_60_since_conv:
            matured += amt_f
        else:
            active_q.append((int(c_yr), amt_f))

    avail_seasoned = max(0.0, float(start_roth_contrib_basis or 0.0)) + matured
    rem = draw

    d_seasoned = min(avail_seasoned, rem)
    rem -= d_seasoned
    rem_seasoned = max(0.0, avail_seasoned - d_seasoned)

    d_unseasoned = 0.0
    rem_q: List[Tuple[int, float]] = []
    for c_yr, c_amt in active_q:
        if rem > 1e-9:
            take = min(c_amt, rem)
            d_unseasoned += take
            rem -= take
            left = c_amt - take
            if left > 1e-9:
                rem_q.append((c_yr, left))
        else:
            rem_q.append((c_yr, c_amt))

    d_earnings = max(0.0, rem)

    recap_pen = (0.10 * d_unseasoned) if eff_unseasoned_u60 else 0.0
    if owner_under_60:
        earn_pen = 0.10 * d_earnings
        tax_earn = d_earnings
    else:
        earn_pen = 0.0
        tax_earn = 0.0

    end_roth = max(0.0, grown - draw) + add_u60 + add_60p + add_contrib
    if end_roth <= 1e-9:
        next_basis: Optional[float] = 0.0
        next_q: Tuple[Tuple[int, float], ...] = ()
    else:
        next_basis = rem_seasoned + add_60p + add_contrib
        if add_u60 > 1e-9:
            if rem_q and rem_q[-1][0] == yr_i:
                rem_q[-1] = (yr_i, rem_q[-1][1] + add_u60)
            else:
                rem_q.append((yr_i, add_u60))
        next_q = tuple(rem_q)

    return Form8606RothStepResult(
        seasoned_drawn=d_seasoned,
        unseasoned_drawn=d_unseasoned,
        earnings_drawn=d_earnings,
        recapture_penalty=recap_pen,
        earnings_penalty=earn_pen,
        taxable_roth_earnings=tax_earn,
        next_roth_contrib_basis=next_basis,
        next_unseasoned_conversions=next_q,
    )


def compute_pre60_5yr_spending_runway(
    age: int,
    final_age: int,
    converter_age: int,
    net_portfolio_spend_by_age: Mapping[int, float],
) -> float:
    """
    Computes `B_5yr(age) = Σ_{k=1}^{min(5, 60 - converter_age) - 1} max(0, spend_{age+k} - guar_{age+k})`,
    the cumulative net portfolio spending demand over the future years in which a conversion performed
    at `age` (when the converting owner is `converter_age < 60`) remains unseasoned and `< 60`.
    """
    conv_a = int(converter_age)
    if conv_a >= ROTH_PENALTY_FREE_AGE:
        return 0.0
    window_yrs = min(5, ROTH_PENALTY_FREE_AGE - conv_a) - 1
    if window_yrs <= 0:
        return 0.0
    age_i = int(age)
    fin_i = int(final_age)
    return float(
        sum(
            max(0.0, float(net_portfolio_spend_by_age.get(age_i + k, 0.0)))
            for k in range(1, window_yrs + 1)
            if (age_i + k) < fin_i
        )
    )


@dataclass(frozen=True)
class AnnualTrajectoryRow:
    """Canonical typed output record for a single simulation year across all engines."""

    # Timeline
    year: int
    age: int
    spouse_age: Optional[int]

    # Starting State
    start_trad_bal: float
    start_trad_primary_bal: float
    start_trad_younger_bal: float
    start_roth_bal: float
    start_taxable_bal: float
    start_taxable_basis: float
    r_trad: float
    r_roth: float
    r_taxable: float

    # Ending State
    trad_bal: float
    trad_primary_bal: float
    trad_younger_bal: float
    roth_bal: float
    taxable_bal: float
    taxable_basis: float
    total_bal: float
    depleted: bool

    # Cash Inflows & Spending
    target_spend: float
    actual_spend: float
    shortfall: float
    ss_income: float
    pension_income: float
    supplemental_income: float
    nontaxable_inflow: float
    taxable_interest: float

    # Explicit Account Flows (enabling exact double-entry conservation audits)
    forced_rmd: float
    actual_conversion: float
    w_trad: float
    w_primary_trad: float
    w_younger_trad: float
    w_roth: float
    w_taxable: float
    paid_trad: float
    paid_roth: float
    paid_taxable: float
    surplus_deposited_taxable: float
    pre_tax_contrib: float
    roth_contrib: float
    realized_ltcg: float

    # Statutory Tax & Healthcare
    magi: float
    aca_magi: float
    agi: float
    taxable_ss: float
    fed_tax: float
    state_tax: float
    penalty: float
    total_tax: float
    health_cost: float
    aca_subsidy: float
    irmaa_cost: float
    irmaa_tier: int
    total_friction: float
    marginal_rate: float
    corridor_label: str = ""
    taxable_overshoot_redeposit: float = 0.0
    capex_net_flow: float = 0.0
    start_ben_trad_bal: float = 0.0
    start_ben_roth_bal: float = 0.0
    ben_trad_bal: float = 0.0
    ben_roth_bal: float = 0.0
    ben_mandatory_rmd: float = 0.0
    ben_voluntary_draw: float = 0.0
    ben_roth_draw: float = 0.0
    beneficiary_flows: Tuple[BeneficiaryAccountYearFlow, ...] = ()
    liability_bal: float = 0.0
    debt_payments: float = 0.0
    qcd_distribution: float = 0.0
    qcd_primary: float = 0.0
    qcd_younger: float = 0.0
    start_hsa_bal: float = 0.0
    hsa_bal: float = 0.0
    r_hsa: float = 0.0
    w_hsa: float = 0.0
    paid_hsa: float = 0.0
    hsa_nonmedical_draw: float = 0.0
    hsa_contrib: float = 0.0
    taxable_qualified_dividends: float = 0.0
    roth_contrib_basis: float = 0.0
    roth_recapture_penalty: float = 0.0
    preserve_taxable_for_stepup: bool = False

    @classmethod
    def depleted_from_inflows(
        cls,
        *,
        year: int,
        age: int,
        spouse_age: Optional[int],
        r_trad: float,
        r_roth: float,
        r_taxable: float,
        target_spend: float,
        actual_spend: float,
        shortfall: float,
        ss_income: float,
        pension_income: float,
        supplemental_income: float,
        nontaxable_inflow: float,
        magi: float,
        aca_magi: float,
        agi: float,
        taxable_ss: float,
        fed_tax: float,
        state_tax: float,
        penalty: float,
        total_tax: float,
        health_cost: float,
        aca_subsidy: float,
        irmaa_cost: float,
        irmaa_tier: int,
        total_friction: float,
        marginal_rate: float,
        corridor_label: str,
        capex_net_flow: float,
        beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    ) -> "AnnualTrajectoryRow":
        zero_ben_flows = tuple(
            BeneficiaryAccountYearFlow(
                account_id=s.account_id,
                name=s.name,
                owner=s.owner,
                tax_type=s.tax_type,
                rule=s.rule,
                divisor=None,
                start_bal=0.0,
                mandatory_rmd=0.0,
                voluntary_draw=0.0,
                total_draw=0.0,
                end_bal=0.0,
                is_final_year=bool(s.final_year is not None and year >= s.final_year),
            )
            for s in beneficiary_specs
        )
        return cls(
            year=year,
            age=age,
            spouse_age=spouse_age,
            start_trad_bal=0.0,
            start_trad_primary_bal=0.0,
            start_trad_younger_bal=0.0,
            start_roth_bal=0.0,
            start_taxable_bal=0.0,
            start_taxable_basis=0.0,
            r_trad=r_trad,
            r_roth=r_roth,
            r_taxable=r_taxable,
            trad_bal=0.0,
            trad_primary_bal=0.0,
            trad_younger_bal=0.0,
            roth_bal=0.0,
            taxable_bal=0.0,
            taxable_basis=0.0,
            total_bal=0.0,
            depleted=True,
            target_spend=target_spend,
            actual_spend=actual_spend,
            shortfall=shortfall,
            ss_income=ss_income,
            pension_income=pension_income,
            supplemental_income=supplemental_income,
            nontaxable_inflow=nontaxable_inflow,
            taxable_interest=0.0,
            forced_rmd=0.0,
            actual_conversion=0.0,
            w_trad=0.0,
            w_primary_trad=0.0,
            w_younger_trad=0.0,
            w_roth=0.0,
            w_taxable=0.0,
            paid_trad=0.0,
            paid_roth=0.0,
            paid_taxable=0.0,
            taxable_overshoot_redeposit=0.0,
            surplus_deposited_taxable=0.0,
            pre_tax_contrib=0.0,
            roth_contrib=0.0,
            realized_ltcg=0.0,
            magi=magi,
            aca_magi=aca_magi,
            agi=agi,
            taxable_ss=taxable_ss,
            fed_tax=fed_tax,
            state_tax=state_tax,
            penalty=penalty,
            total_tax=total_tax,
            health_cost=health_cost,
            aca_subsidy=aca_subsidy,
            irmaa_cost=irmaa_cost,
            irmaa_tier=irmaa_tier,
            total_friction=total_friction,
            marginal_rate=marginal_rate,
            corridor_label=corridor_label,
            capex_net_flow=capex_net_flow,
            beneficiary_flows=zero_ben_flows,
        )

    @property
    def personal_forced_rmd(self) -> float:
        """Personal SECURE 2.0 Uniform Lifetime Table III RMD (excluding Beneficiary IRAs)."""
        return max(0.0, self.forced_rmd - self.ben_mandatory_rmd)

    @property
    def ben_total_draw(self) -> float:
        """Total Beneficiary Traditional IRA distributions (mandatory RMD + voluntary draw)."""
        return self.ben_mandatory_rmd + self.ben_voluntary_draw

    @property
    def total_hsa_withdrawal(self) -> float:
        """Total HSA distributions (medical/spending + tax/healthcare friction settlement)."""
        return self.w_hsa + self.paid_hsa

    @property
    def total_trad_withdrawal(self) -> float:
        """Total non-conversion personal Traditional IRA distributions (personal RMD + spending + tax settlement)."""
        return self.personal_forced_rmd + self.w_trad + self.paid_trad

    @property
    def total_roth_withdrawal(self) -> float:
        """Total Roth IRA distributions (spending + tax settlement)."""
        return self.w_roth + self.paid_roth

    @property
    def total_taxable_withdrawal(self) -> float:
        """Net Taxable brokerage withdrawals (spending + net tax settlement)."""
        return self.w_taxable + self.paid_taxable

    @property
    def portfolio_spending_funded(self) -> float:
        """
        After-tax annual spending funded by investment accounts (including direct IRA QCD outlays
        while excluding internal Roth conversions and reinvested RMD surpluses), bounded cleanly
        in `[0.0, actual_spend]`.
        """
        spend = max(0.0, float(self.actual_spend))
        qcd_val = min(spend, max(0.0, float(self.qcd_distribution)))
        living_spend = max(0.0, spend - qcd_val)
        non_portfolio_inflow = min(
            living_spend,
            max(
                0.0,
                float(self.ss_income)
                + float(self.pension_income)
                + float(self.supplemental_income)
                + float(self.nontaxable_inflow),
            ),
        )
        val = max(0.0, living_spend - non_portfolio_inflow) + qcd_val
        return 0.0 if val == 0.0 else min(spend, val)


def summarize_retirement_spending_rows(
    rows: Sequence[Any],
) -> Tuple[float, float, float, float, float, float]:
    """
    Computes `(spend_min, spend_median, spend_max, port_inc_min, port_inc_median, port_inc_max)`
    across retirement-phase `AnnualTrajectoryRow` records or serialized UI trajectory dicts
    (`0.0` when `rows` is empty, `DRY-05`).
    """
    if not rows:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    spend_vals: List[float] = []
    port_vals: List[float] = []
    for r in rows:
        if isinstance(r, AnnualTrajectoryRow):
            spend_vals.append(max(0.0, float(r.actual_spend)))
            port_vals.append(float(r.portfolio_spending_funded))
            continue
        sp_val = max(0.0, float(r[DecumulationKeys.ACTUAL_SPEND]))
        spend_vals.append(sp_val)
        port_vals.append(min(sp_val, max(0.0, float(r[DecumulationKeys.PORTFOLIO_SPENDING_FUNDED]))))

    spend_arr = np.asarray(spend_vals, dtype=float)
    port_arr = np.asarray(port_vals, dtype=float)
    return (
        round(float(np.min(spend_arr)), 2),
        round(float(np.median(spend_arr)), 2),
        round(float(np.max(spend_arr)), 2),
        round(float(np.min(port_arr)), 2),
        round(float(np.median(port_arr)), 2),
        round(float(np.max(port_arr)), 2),
    )


def sum_retirement_spending_rows(rows: Sequence[Any]) -> float:
    """Sums non-negative retirement-phase `actual_spend` across `AnnualTrajectoryRow` or UI dicts."""
    if not rows:
        return 0.0
    total = 0.0
    for r in rows:
        sp = r.actual_spend if isinstance(r, AnnualTrajectoryRow) else r[DecumulationKeys.ACTUAL_SPEND]
        total += max(0.0, float(sp))
    return round(total, 2)


@dataclass(frozen=True)
class SinglePathDecumulationResult:
    """Strongly typed result record for a single multi-year decumulation trajectory."""

    success: bool
    depletion_age: Optional[int]
    ages: List[int]
    trajectory: List[AnnualTrajectoryRow]
    trad_bals: np.ndarray
    roth_bals: np.ndarray
    taxable_bals: np.ndarray
    total_bals: np.ndarray
    actual_conversions: np.ndarray
    forced_rmds: np.ndarray
    taxes_paid: np.ndarray
    health_costs: np.ndarray
    annual_spendings: np.ndarray
    total_lifetime_taxes: float
    total_lifetime_health: float
    total_lifetime_rmd: float
    total_lifetime_income: float
    terminal_wealth: float
    portfolio_incomes: Optional[np.ndarray] = None


@dataclass(frozen=True)
class StochasticDecumulationConeResult:
    """Strongly typed percentile wealth and spending cone returned by `simulate_stochastic_decumulation_cone`."""

    spending_policy: str
    years: List[int]
    p10: List[float]
    p25: List[float]
    p50: List[float]
    p75: List[float]
    p90: List[float]
    survival_rate_pct: float
    depletion_probability_pct: float
    median_terminal_wealth: float
    after_tax_p50: Optional[List[float]] = None
    spending_years: Optional[List[int]] = None
    spending_min: Optional[List[float]] = None
    spending_p10: Optional[List[float]] = None
    spending_p25: Optional[List[float]] = None
    spending_p50: Optional[List[float]] = None
    spending_p75: Optional[List[float]] = None
    spending_p90: Optional[List[float]] = None
    spending_max: Optional[List[float]] = None
    portfolio_income_min: Optional[List[float]] = None
    portfolio_income_p10: Optional[List[float]] = None
    portfolio_income_p25: Optional[List[float]] = None
    portfolio_income_p50: Optional[List[float]] = None
    portfolio_income_p75: Optional[List[float]] = None
    portfolio_income_p90: Optional[List[float]] = None
    portfolio_income_max: Optional[List[float]] = None
    spending_floor_series: Optional[List[float]] = None
    failure_count: int = 0
    total_runs: int = 0
    failure_min: Optional[List[float]] = None
    failure_max: Optional[List[float]] = None
    failure_paths: Optional[List[List[float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the cone into canonical JSON/API dictionary keys defined in `DecumulationKeys`."""
        payload: Dict[str, Any] = {
            DecumulationKeys.SPENDING_POLICY: self.spending_policy,
            DecumulationKeys.YEARS: list(self.years),
            DecumulationKeys.P10: list(self.p10),
            DecumulationKeys.P25: list(self.p25),
            DecumulationKeys.P50: list(self.p50),
            DecumulationKeys.P75: list(self.p75),
            DecumulationKeys.P90: list(self.p90),
            DecumulationKeys.SURVIVAL_RATE_PCT: self.survival_rate_pct,
            DecumulationKeys.DEPLETION_PROBABILITY_PCT: self.depletion_probability_pct,
            DecumulationKeys.MEDIAN_TERMINAL_WEALTH: self.median_terminal_wealth,
            DecumulationKeys.FAILURE_COUNT: int(self.failure_count),
            DecumulationKeys.TOTAL_RUNS: int(self.total_runs),
        }
        optional_series = (
            (DecumulationKeys.AFTER_TAX_P50, self.after_tax_p50),
            (DecumulationKeys.SPENDING_YEARS, self.spending_years),
            (DecumulationKeys.SPENDING_MIN, self.spending_min),
            (DecumulationKeys.SPENDING_P10, self.spending_p10),
            (DecumulationKeys.SPENDING_P25, self.spending_p25),
            (DecumulationKeys.SPENDING_P50, self.spending_p50),
            (DecumulationKeys.SPENDING_P75, self.spending_p75),
            (DecumulationKeys.SPENDING_P90, self.spending_p90),
            (DecumulationKeys.SPENDING_MAX, self.spending_max),
            (DecumulationKeys.PORTFOLIO_INCOME_MIN, self.portfolio_income_min),
            (DecumulationKeys.PORTFOLIO_INCOME_P10, self.portfolio_income_p10),
            (DecumulationKeys.PORTFOLIO_INCOME_P25, self.portfolio_income_p25),
            (DecumulationKeys.PORTFOLIO_INCOME_P50, self.portfolio_income_p50),
            (DecumulationKeys.PORTFOLIO_INCOME_P75, self.portfolio_income_p75),
            (DecumulationKeys.PORTFOLIO_INCOME_P90, self.portfolio_income_p90),
            (DecumulationKeys.PORTFOLIO_INCOME_MAX, self.portfolio_income_max),
            (DecumulationKeys.SPENDING_FLOOR_SERIES, self.spending_floor_series),
            (DecumulationKeys.FAILURE_MIN, self.failure_min),
            (DecumulationKeys.FAILURE_MAX, self.failure_max),
        )
        for key, series in optional_series:
            if series is not None:
                payload[key] = list(series)
        if self.failure_paths is not None:
            payload[DecumulationKeys.FAILURE_PATHS] = [list(row) for row in self.failure_paths]
        return payload


@dataclass(frozen=True)
class TwoPersonPlanningContext:
    """Strongly typed ownership and age context for two-person decumulation."""

    has_partner: bool
    person_1_name: str
    person_2_name: Optional[str]
    person_1_age: int
    person_2_age: Optional[int]
    spouse_age_diff: int
    person_1_trad_bal: float
    person_2_trad_bal: float
    younger_spouse_trad_share: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            DecumulationKeys.HAS_PARTNER: self.has_partner,
            DecumulationKeys.PERSON_1_NAME: self.person_1_name,
            DecumulationKeys.PERSON_2_NAME: self.person_2_name,
            DecumulationKeys.PERSON_1_AGE: self.person_1_age,
            DecumulationKeys.PERSON_2_AGE: self.person_2_age,
            DecumulationKeys.SPOUSE_AGE_DIFF: self.spouse_age_diff,
            DecumulationKeys.PERSON_1_TRAD_BAL: self.person_1_trad_bal,
            DecumulationKeys.PERSON_2_TRAD_BAL: self.person_2_trad_bal,
            DecumulationKeys.YOUNGER_SPOUSE_TRAD_SHARE: self.younger_spouse_trad_share,
        }


@dataclass(frozen=True)
class LifecycleTrajectorySummary:
    """Strongly typed lifetime tax, subsidy, conversion, spending, and survival summary."""

    terminal_wealth_optimal: float
    terminal_wealth_naive: float
    optimization_alpha: float
    total_roth_conversions: float
    lifetime_tax_optimal: float
    lifetime_tax_naive: float
    lifetime_tax_savings: float
    lifetime_irmaa_surcharges: float
    lifetime_aca_subsidies: float
    solvency_passed: bool
    monte_carlo_survival_rate_pct: float
    opt_annual_spend_min: float = 0.0
    opt_annual_spend_median: float = 0.0
    opt_annual_spend_max: float = 0.0
    naive_annual_spend_min: float = 0.0
    naive_annual_spend_median: float = 0.0
    naive_annual_spend_max: float = 0.0
    opt_portfolio_income_min: float = 0.0
    opt_portfolio_income_median: float = 0.0
    opt_portfolio_income_max: float = 0.0
    naive_portfolio_income_min: float = 0.0
    naive_portfolio_income_median: float = 0.0
    naive_portfolio_income_max: float = 0.0
    retiree_spendable_optimal: float = 0.0
    retiree_spendable_naive: float = 0.0
    retiree_spendable_delta: float = 0.0
    retiree_eff_tax_rate_pct: float = 0.0
    lifetime_spend_optimal: float = 0.0
    lifetime_spend_naive: float = 0.0
    lifetime_spend_delta: float = 0.0
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL

    def to_dict(self) -> Dict[str, Any]:
        return {
            DecumulationKeys.TERMINAL_WEALTH_OPTIMAL: self.terminal_wealth_optimal,
            DecumulationKeys.TERMINAL_WEALTH_NAIVE: self.terminal_wealth_naive,
            DecumulationKeys.OPTIMIZATION_ALPHA: self.optimization_alpha,
            DecumulationKeys.RETIREE_SPENDABLE_OPTIMAL: self.retiree_spendable_optimal,
            DecumulationKeys.RETIREE_SPENDABLE_NAIVE: self.retiree_spendable_naive,
            DecumulationKeys.RETIREE_SPENDABLE_DELTA: self.retiree_spendable_delta,
            DecumulationKeys.RETIREE_EFF_TAX_RATE_PCT: self.retiree_eff_tax_rate_pct,
            DecumulationKeys.LIFETIME_SPEND_OPTIMAL: self.lifetime_spend_optimal,
            DecumulationKeys.LIFETIME_SPEND_NAIVE: self.lifetime_spend_naive,
            DecumulationKeys.LIFETIME_SPEND_DELTA: self.lifetime_spend_delta,
            DecumulationKeys.OPTIMIZATION_GOAL: self.optimization_goal,
            DecumulationKeys.TOTAL_ROTH_CONVERSIONS: self.total_roth_conversions,
            DecumulationKeys.LIFETIME_TAX_OPTIMAL: self.lifetime_tax_optimal,
            DecumulationKeys.LIFETIME_TAX_NAIVE: self.lifetime_tax_naive,
            DecumulationKeys.LIFETIME_TAX_SAVINGS: self.lifetime_tax_savings,
            DecumulationKeys.LIFETIME_IRMAA_SURCHARGES: self.lifetime_irmaa_surcharges,
            DecumulationKeys.LIFETIME_ACA_SUBSIDIES: self.lifetime_aca_subsidies,
            DecumulationKeys.SOLVENCY_PASSED: self.solvency_passed,
            DecumulationKeys.MONTE_CARLO_SURVIVAL_RATE_PCT: self.monte_carlo_survival_rate_pct,
            DecumulationKeys.OPT_ANNUAL_SPEND_MIN: self.opt_annual_spend_min,
            DecumulationKeys.OPT_ANNUAL_SPEND_MEDIAN: self.opt_annual_spend_median,
            DecumulationKeys.OPT_ANNUAL_SPEND_MAX: self.opt_annual_spend_max,
            DecumulationKeys.NAIVE_ANNUAL_SPEND_MIN: self.naive_annual_spend_min,
            DecumulationKeys.NAIVE_ANNUAL_SPEND_MEDIAN: self.naive_annual_spend_median,
            DecumulationKeys.NAIVE_ANNUAL_SPEND_MAX: self.naive_annual_spend_max,
            DecumulationKeys.OPT_PORTFOLIO_INCOME_MIN: self.opt_portfolio_income_min,
            DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN: self.opt_portfolio_income_median,
            DecumulationKeys.OPT_PORTFOLIO_INCOME_MAX: self.opt_portfolio_income_max,
            DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MIN: self.naive_portfolio_income_min,
            DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MEDIAN: self.naive_portfolio_income_median,
            DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MAX: self.naive_portfolio_income_max,
        }


@dataclass(frozen=True)
class LifecycleTrajectoryResult:
    """Strongly typed output of `simulate_lifecycle_trajectories`."""

    trajectory_rows: List[AnnualTrajectoryRow]
    naive_trajectory_rows: List[AnnualTrajectoryRow]
    retirement_year_1_row: Optional[AnnualTrajectoryRow]
    retirement_wealth_cone: StochasticDecumulationConeResult
    two_person_context: TwoPersonPlanningContext
    summary: LifecycleTrajectorySummary
    retirement_start_year: Optional[int] = None
    naive_retirement_wealth_cone: Optional[StochasticDecumulationConeResult] = None
    liability_summary: Optional[Dict[str, Any]] = None
    dp_precision: str = "not_applicable"
    dp_can_refine: bool = False


STAGE_METADATA: Dict[int, Dict[str, str]] = {
    1: {
        "stage": "1",
        "name": "Accumulation",
        "condition_label": "Building savings toward financial independence",
        "subtitle": "Time-to-FI, Coast-FI progress, savings rate, and Projected Accumulation Wealth Cone",
    },
    2: {
        "stage": "2",
        "name": "Pre-Retirement Transition",
        "condition_label": "Final working years before retirement",
        "subtitle": "Retirement date stress tests, cash & bond cushion, Projected Wealth, and Withdrawal Matrix",
    },
    3: {
        "stage": "3",
        "name": "Early Retirement",
        "condition_label": "Retired and funding pre-Medicare healthcare",
        "subtitle": "ACA health credit headroom, penalty-free IRA access, Roth conversion optimizer, and withdrawal plan",
    },
    4: {
        "stage": "4",
        "name": "Medicare & Conversion Window",
        "condition_label": "Enrolled in Medicare before required withdrawals",
        "subtitle": "Medicare income lookback monitor, Roth conversion runway, and Social Security claiming timing",
    },
    5: {
        "stage": "5",
        "name": "Required Distribution Phase",
        "condition_label": "Managing required withdrawals and legacy goals",
        "subtitle": "Required IRA/401k withdrawals, Medicare bracket headroom, and tax-free Roth heir growth",
    },
}


def detect_life_stage(
    age: int,
    retirement_age: int,
    is_retired: bool,
    stage_override: Optional[int] = None,
    *,
    has_partner: bool = False,
    spouse_age: Optional[int] = None,
    spouse_retirement_age: Optional[int] = None,
    spouse_is_retired: bool = False,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    last_seen_auto_stage: Optional[int] = None,
    user_timezone: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Auto-detects the plan's life stage (`1..5`) across one or two people.
    If `stage_override` in `{1..5}` is supplied, uses it as `active_stage` while reporting
    `auto_detected_stage`. `stage_override` of `None` or `0` leaves auto-detection active.
    When `stage_override` is 0/None and `last_seen_auto_stage > 0` differs from `auto_detected_stage`,
    generates a friendly transition notice.
    """
    cur_yr = user_today(user_timezone).year
    age_i = max(18, min(120, int(age)))
    ret_i = max(18, min(120, int(retirement_age)))
    by_1 = int(birth_year) if birth_year is not None else (cur_yr - age_i)
    rmd_start_1 = get_rmd_start_age(by_1)

    p1_horizon = resolve_partner_work_horizon(age_i, ret_i, bool(is_retired))
    p1_retired = bool(p1_horizon["effectively_retired"])
    p1_yrs_to_ret = int(p1_horizon["working_years_remaining"])

    if has_partner and spouse_age is not None:
        s_age = max(18, min(120, int(spouse_age)))
        s_ret = max(
            18,
            min(120, int(spouse_retirement_age) if spouse_retirement_age is not None else ret_i),
        )
        by_2 = int(spouse_birth_year) if spouse_birth_year is not None else (cur_yr - s_age)
        rmd_start_2 = get_rmd_start_age(by_2)
        p2_horizon: Optional[Dict[str, Any]] = resolve_partner_work_horizon(
            s_age, s_ret, bool(spouse_is_retired)
        )
        p2_retired = bool(p2_horizon["effectively_retired"])
        p2_yrs_to_ret = int(p2_horizon["working_years_remaining"])
    else:
        s_age = None
        rmd_start_2 = 999
        p2_horizon = None
        p2_retired = True
        p2_yrs_to_ret = 0

    any_rmd_active = (int(age) >= rmd_start_1) or (s_age is not None and s_age >= rmd_start_2)
    is_retired_plan = p1_retired and p2_retired
    years_to_ret = max(p1_yrs_to_ret, p2_yrs_to_ret)
    any_pre_medicare = (int(age) < 63) or (s_age is not None and s_age < 63)

    if any_rmd_active:
        auto_stage = 5
    elif not is_retired_plan and years_to_ret > 5:
        auto_stage = 1
    elif not is_retired_plan and years_to_ret <= 5:
        auto_stage = 2
    elif is_retired_plan and any_pre_medicare:
        auto_stage = 3
    else:
        auto_stage = 4

    ov_int = int(stage_override) if stage_override is not None else 0
    active_stage = ov_int if ov_int in STAGE_METADATA else auto_stage
    meta = STAGE_METADATA[active_stage]
    is_accumulation_phase = active_stage in (1, 2)
    is_overridden = active_stage != auto_stage

    transition_notice = None
    if not is_overridden and last_seen_auto_stage is not None:
        try:
            ls_int = int(last_seen_auto_stage)
            if ls_int > 0 and ls_int != auto_stage:
                prior_name = STAGE_METADATA.get(ls_int, {}).get("name", f"Stage {ls_int}")
                new_name = STAGE_METADATA.get(auto_stage, {}).get("name", f"Stage {auto_stage}")
                transition_reasons = {
                    1: "more than 5 years to planned retirement",
                    2: "entered the 5-year pre-retirement window",
                    3: "retired before Medicare eligibility",
                    4: "enrolled in Medicare",
                    5: "reached required minimum distribution age",
                }
                reason = transition_reasons.get(auto_stage, "plan milestones reached")
                transition_notice = {
                    "prior_stage": ls_int,
                    "prior_stage_name": prior_name,
                    "new_stage": auto_stage,
                    "new_stage_name": new_name,
                    "reason": reason,
                    "message": (
                        f"Your plan transitioned from {prior_name} to {new_name} ({reason}). "
                        f"You can switch back to {prior_name} or preview any other stage anytime using the stage bar above."
                    ),
                }
        except (ValueError, TypeError):
            transition_notice = None

    return {
        "active_stage": active_stage,
        "auto_detected_stage": auto_stage,
        "is_overridden": is_overridden,
        "is_accumulation_phase": is_accumulation_phase,
        "is_retirement_phase": not is_accumulation_phase,
        "is_retired_plan": is_retired_plan,
        "years_to_retirement": years_to_ret if not is_retired_plan else 0,
        "effective_retirement_age": int(p1_horizon["effective_retirement_age"]),
        "effective_spouse_retirement_age": (
            int(p2_horizon["effective_retirement_age"]) if p2_horizon is not None else None
        ),
        "needs_retirement_age_update": bool(
            p1_horizon["needs_retirement_age_update"]
            or (p2_horizon is not None and p2_horizon["needs_retirement_age_update"])
        ),
        "transition_notice": transition_notice,
        **meta,
    }
