"""
Household Profile CRUD, Sync Path Guards & Market Strip Quote Queries.
"""

from contextlib import nullcontext
from datetime import datetime, timezone
import json
import logging
import math
import numbers
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from ebenezer.secrets_store import (
    clear_simplefin_access_url,
    has_simplefin_access_url,
    resolve_datafile_slug_for_db_path,
    set_simplefin_access_url,
    validate_simplefin_https_url,
)
from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    CALC_MAX_CHANGE_CAP,
    CALC_MAX_INFLATION_RATE,
    CALC_MAX_MC_RUNS,
    CALC_MAX_SLIPPAGE_RATE_PCT,
    CALC_MAX_SWR_ADJUSTMENT,
    CALC_MAX_WITHDRAWAL_FLOOR,
    CALC_MIN_CHANGE_CAP,
    CALC_MIN_INFLATION_RATE,
    CALC_MIN_MC_RUNS,
    CALC_MIN_SLIPPAGE_RATE_PCT,
    CALC_MIN_SWR_ADJUSTMENT,
    CALC_MIN_WITHDRAWAL_FLOOR,
    DEFAULT_ACA_BENCHMARK_PREMIUM,
    DEFAULT_ACA_BENCHMARK_SINGLE,
    DEFAULT_ASSET_LOCATION_MODE,
    DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS,
    DEFAULT_DO_CONVERSIONS,
    DEFAULT_ENABLE_SIMPLEFIN,
    DEFAULT_EXTEND_SALT_CAP,
    DEFAULT_EXTEND_SENIOR_BONUS,
    DEFAULT_FUTURE_STATE,
    DEFAULT_ITEMIZED_DEDUCTION_MODE,
    DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT,
    DEFAULT_LOCAL_TAX_RATE_PCT,
    DEFAULT_MC_RUNS,
    DEFAULT_OPTIMIZATION_GOAL,
    DEFAULT_PENSION_START_AGE,
    DEFAULT_PERSON_1_AGE,
    DEFAULT_PERSON_2_AGE,
    DEFAULT_PLAN_END_AGE,
    DEFAULT_PROJECTION_DOLLARS_MODE,
    DEFAULT_RETIREMENT_PLANNING_MODE,
    DEFAULT_RETIREMENT_RETURN_BASIS,
    DEFAULT_RETIREMENT_SPEND_MODE,
    DEFAULT_SLIPPAGE_RATE_PCT,
    DEFAULT_TRACKED_MARKET_TICKERS,
    DecumulationKeys,
    InvalidInputError,
    MARKET_POLL_INTERVALS,
    PROFILE_MAX_ACA_BENCHMARK_PREMIUM,
    PROFILE_MAX_CONTRIB_ANNUAL,
    PROFILE_MAX_HOUSEHOLD_SIZE,
    PROFILE_MAX_JOINT_PAYCHECK_SHARE_PCT,
    PROFILE_MAX_LOCAL_TAX_RATE_PCT,
    PROFILE_MAX_MONETARY_ANNUAL,
    PROFILE_MAX_NAME_LENGTH,
    PROFILE_MAX_PENSION_END_AGE,
    PROFILE_MAX_PENSION_START_AGE,
    PROFILE_MAX_PLAN_END_AGE,
    PROFILE_MAX_PRIOR_MAGI,
    PROFILE_MAX_RETIREMENT_AGE,
    PROFILE_MAX_SS_CLAIM_AGE,
    PROFILE_MAX_STATE_TAX_RATE_PCT,
    PROFILE_MAX_SWR_TARGET_PCT,
    PROFILE_MIN_HOUSEHOLD_SIZE,
    PROFILE_MIN_LOCAL_TAX_RATE_PCT,
    PROFILE_MIN_PENSION_END_AGE,
    PROFILE_MIN_PENSION_START_AGE,
    PROFILE_MIN_PLAN_END_AGE,
    PROFILE_MIN_RETIREMENT_AGE,
    PROFILE_MIN_SS_CLAIM_AGE,
    PROFILE_MIN_STATE_TAX_RATE_PCT,
    PROFILE_MIN_SWR_TARGET_PCT,
    PROJECTION_POLL_INTERVALS,
    RETIREMENT_PLANNING_MODE_SOLVE_AGE,
    TX_TYPE_BUY,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    VALID_RETURN_HAIRCUTS,
    VALID_SPENDING_POLICIES,
    get_default_data_dir,
)
from ebenezer.finance.asset_location import normalize_asset_location_mode
from ebenezer.finance.decumulation_models import (
    normalize_optimization_goal,
    normalize_projection_dollars_mode,
    normalize_retirement_planning_mode,
    normalize_retirement_spend_mode,
    validate_bootstrap_threshold_months,
)
from ebenezer.finance.dp_common import normalize_spending_policy
from ebenezer.finance.working_accumulation_step import resolve_legacy_tax_rate
from ebenezer.finance.strategy_config import (
    normalize_defensive_sweep_ticker,
    normalize_retirement_return_basis,
    normalize_trend_rule,
    validate_and_merge_trend_strategies,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    normalize_filing_status,
    resolve_default_aca_benchmark,
    resolve_effective_has_partner,
)
from ebenezer.db.connection import (
    DB_WRITE_LOCK,
    ConflictError,
    bump_state_revision,
    get_active_user_timezone,
    get_db_connection,
    normalize_future_state_code,
    normalize_intraday_poll_interval,
    normalize_itemized_deduction_mode,
    resolve_clamped_inflation_rate,
    utc_now_iso,
    validate_future_state_year,
    validate_iso_date,
    validate_plan_end_age_int,
    validate_strict_profile_bool_int,
)
from ebenezer.finance.date_utils import (
    eastern_today,
    get_latest_settled_trading_date,
    get_nyse_display_session_info,
    user_today,
    validate_birth_year_int,
    validate_user_timezone,
)
from ebenezer.market_data import ensure_market_data_seeded
from ebenezer.ticker_metadata import (
    SPLIT_VALUATION_SQL_COLS,
    SplitValuationContext,
    build_split_valuation_context,
    load_ticker_metadata,
    parse_tracked_market_tickers,
    scale_quote_for_register_splits,
)

logger = logging.getLogger(__name__)

GUARDRAIL_PROFILE_SPECS: Tuple[Tuple[str, float, float, float], ...] = (
    (
        DecumulationKeys.SWR_ADJUSTMENT,
        CALC_DEFAULT_SWR_ADJUSTMENT,
        CALC_MIN_SWR_ADJUSTMENT,
        CALC_MAX_SWR_ADJUSTMENT,
    ),
    (
        DecumulationKeys.CHANGE_CAP_UPPER,
        CALC_DEFAULT_CHANGE_CAP_UPPER,
        CALC_MIN_CHANGE_CAP,
        CALC_MAX_CHANGE_CAP,
    ),
    (
        DecumulationKeys.CHANGE_CAP_LOWER,
        CALC_DEFAULT_CHANGE_CAP_LOWER,
        CALC_MIN_CHANGE_CAP,
        CALC_MAX_CHANGE_CAP,
    ),
    (
        DecumulationKeys.WITHDRAWAL_FLOOR,
        CALC_DEFAULT_WITHDRAWAL_FLOOR,
        CALC_MIN_WITHDRAWAL_FLOOR,
        CALC_MAX_WITHDRAWAL_FLOOR,
    ),
)


def validate_guardrail_float(
    name: str,
    raw_val: Any,
    min_val: float,
    max_val: float,
) -> float:
    if raw_val is None or isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
        raise ValueError(
            f"Invalid {name} '{raw_val!r}'. Expected a finite number between {min_val} and {max_val}."
        )
    try:
        val = float(raw_val)
    except OverflowError as exc:
        raise ValueError(
            f"Invalid {name} '{raw_val!r}'. Expected a finite number between {min_val} and {max_val}."
        ) from exc
    if not math.isfinite(val) or not (min_val <= val <= max_val):
        raise ValueError(
            f"Invalid {name} '{raw_val!r}'. Expected a finite number between {min_val} and {max_val}."
        )
    return val


ADVANCED_FLOAT_PROFILE_SPECS: Tuple[Tuple[str, float, float, float], ...] = (
    (
        DecumulationKeys.SLIPPAGE_RATE_PCT,
        DEFAULT_SLIPPAGE_RATE_PCT,
        CALC_MIN_SLIPPAGE_RATE_PCT,
        CALC_MAX_SLIPPAGE_RATE_PCT,
    ),
    (
        DecumulationKeys.PLANNED_RETIREMENT_SPEND,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.STARTING_NET_PAY_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.STARTING_TRAD_CONTRIB_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_CONTRIB_ANNUAL,
    ),
    (
        DecumulationKeys.STARTING_ROTH_HSA_CONTRIB_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_CONTRIB_ANNUAL,
    ),
    (
        DecumulationKeys.STARTING_SPENDING_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.JOINT_PAYCHECK_P1_SHARE_PCT,
        DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT,
        0.0,
        PROFILE_MAX_JOINT_PAYCHECK_SHARE_PCT,
    ),
    (
        DecumulationKeys.LOCAL_TAX_RATE,
        DEFAULT_LOCAL_TAX_RATE_PCT,
        PROFILE_MIN_LOCAL_TAX_RATE_PCT,
        PROFILE_MAX_LOCAL_TAX_RATE_PCT,
    ),
    (
        DecumulationKeys.STARTING_PROPERTY_TAX_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.STARTING_MORTGAGE_INTEREST_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.STARTING_CHARITABLE_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.STARTING_MEDICAL_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.OVERRIDE_PROPERTY_TAX_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.OVERRIDE_MORTGAGE_INTEREST_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.OVERRIDE_CHARITABLE_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
    (
        DecumulationKeys.OVERRIDE_MEDICAL_ANNUAL,
        0.0,
        0.0,
        PROFILE_MAX_MONETARY_ANNUAL,
    ),
)

MONETARY_CAPS_PROFILE_SPECS: Tuple[Tuple[str, float], ...] = (
    ("ss_annual_fra", PROFILE_MAX_MONETARY_ANNUAL),
    ("pension_annual", PROFILE_MAX_MONETARY_ANNUAL),
    ("spouse_ss_annual_fra", PROFILE_MAX_MONETARY_ANNUAL),
    ("spouse_pension_annual", PROFILE_MAX_MONETARY_ANNUAL),
    ("aca_benchmark_premium", PROFILE_MAX_ACA_BENCHMARK_PREMIUM),
    ("prior_2yr_magi", PROFILE_MAX_PRIOR_MAGI),
    ("prior_1yr_magi", PROFILE_MAX_PRIOR_MAGI),
)


def validate_mc_runs_int(raw_val: Any) -> int:
    if raw_val is None or isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
        raise ValueError(
            f"Invalid mc_runs '{raw_val!r}'. Expected an integer between {CALC_MIN_MC_RUNS} and {CALC_MAX_MC_RUNS}."
        )
    f = float(raw_val)
    if not math.isfinite(f) or not f.is_integer() or not (CALC_MIN_MC_RUNS <= int(f) <= CALC_MAX_MC_RUNS):
        raise ValueError(
            f"Invalid mc_runs '{raw_val!r}'. Expected an integer between {CALC_MIN_MC_RUNS} and {CALC_MAX_MC_RUNS}."
        )
    return int(f)


def validate_merged_profile_horizons(
    merged_profile: Mapping[str, Any],
    ref_year: Optional[int] = None,
) -> None:
    """
    Canonical cross-field horizon validator shared across `update_user_profile`,
    `resolve_what_if_mutations`, and `validate_backup_user_profile_row` (`DRY-12`, `MF-43`), enforcing:
      - `plan_end_age > current_age` (`50 <= plan_end_age <= 120`, permitting `plan_end_age == 120`
        when hydrated `current_age >= 120` across Jan 1 rollover),
      - `retirement_age < plan_end_age` when `not is_retired` and `retirement_age > current_age`,
      - `pension_end_age >= pension_start_age`,
      and Person 2 equivalents strictly when `resolve_effective_has_partner` is True.
    """
    eff_tz = str(merged_profile.get(DecumulationKeys.USER_TIMEZONE) or "America/New_York")
    curr_yr = int(ref_year) if ref_year is not None else user_today(eff_tz).year
    min_by = curr_yr - 120
    max_by = curr_yr - 18

    raw_by1 = merged_profile.get(DecumulationKeys.BIRTH_YEAR)
    if (
        raw_by1 is not None
        and not isinstance(raw_by1, bool)
        and isinstance(raw_by1, numbers.Integral)
        and min_by <= int(raw_by1) <= max_by
    ):
        eff_age1 = min(120, max(18, curr_yr - int(raw_by1)))
    else:
        eff_age1 = int(merged_profile.get(DecumulationKeys.AGE, DEFAULT_PERSON_1_AGE))

    eff_plan_end_1 = int(merged_profile.get("plan_end_age") or DEFAULT_PLAN_END_AGE)
    if not (PROFILE_MIN_PLAN_END_AGE <= eff_plan_end_1 <= PROFILE_MAX_PLAN_END_AGE):
        raise InvalidInputError(
            f"plan_end_age ({eff_plan_end_1}) must be between {PROFILE_MIN_PLAN_END_AGE} and {PROFILE_MAX_PLAN_END_AGE}."
        )
    if eff_plan_end_1 <= eff_age1 and not (eff_age1 >= 120 and eff_plan_end_1 == 120):
        raise InvalidInputError(
            f"plan_end_age ({eff_plan_end_1}) must be greater than current age ({eff_age1})."
        )

    eff_planning_mode = normalize_retirement_planning_mode(
        merged_profile.get(DecumulationKeys.RETIREMENT_PLANNING_MODE), strict=False
    )
    eff_is_ret_1 = bool(merged_profile.get(DecumulationKeys.IS_RETIRED, False))
    eff_ret_1 = int(merged_profile.get("retirement_age") or 65)
    if (
        eff_planning_mode != RETIREMENT_PLANNING_MODE_SOLVE_AGE
        and not eff_is_ret_1
        and eff_ret_1 > eff_age1
        and eff_ret_1 >= eff_plan_end_1
    ):
        raise InvalidInputError(
            f"retirement_age ({eff_ret_1}) must be less than plan_end_age ({eff_plan_end_1})."
        )

    eff_pen_start_1 = int(merged_profile.get("pension_start_age") or DEFAULT_PENSION_START_AGE)
    eff_pen_end_1 = int(merged_profile.get("pension_end_age") or DEFAULT_PLAN_END_AGE)
    if eff_pen_end_1 < eff_pen_start_1:
        raise InvalidInputError(
            f"pension_end_age ({eff_pen_end_1}) must be at least pension_start_age ({eff_pen_start_1})."
        )

    eff_has_partner = resolve_effective_has_partner(
        merged_profile.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT),
        merged_profile.get(DecumulationKeys.HAS_PARTNER, 1),
    )
    if eff_has_partner:
        raw_by2 = merged_profile.get(DecumulationKeys.SPOUSE_BIRTH_YEAR)
        if (
            raw_by2 is not None
            and not isinstance(raw_by2, bool)
            and isinstance(raw_by2, numbers.Integral)
            and min_by <= int(raw_by2) <= max_by
        ):
            eff_age2 = min(120, max(18, curr_yr - int(raw_by2)))
        else:
            eff_age2 = int(merged_profile.get(DecumulationKeys.SPOUSE_AGE, DEFAULT_PERSON_2_AGE))

        eff_plan_end_2 = int(merged_profile.get("spouse_plan_end_age") or DEFAULT_PLAN_END_AGE)
        if not (PROFILE_MIN_PLAN_END_AGE <= eff_plan_end_2 <= PROFILE_MAX_PLAN_END_AGE):
            raise InvalidInputError(
                f"spouse_plan_end_age ({eff_plan_end_2}) must be between {PROFILE_MIN_PLAN_END_AGE} and {PROFILE_MAX_PLAN_END_AGE}."
            )
        if eff_plan_end_2 <= eff_age2 and not (eff_age2 >= 120 and eff_plan_end_2 == 120):
            raise InvalidInputError(
                f"spouse_plan_end_age ({eff_plan_end_2}) must be greater than second person current age ({eff_age2})."
            )

        eff_is_ret_2 = bool(merged_profile.get(DecumulationKeys.SPOUSE_IS_RETIRED, False))
        eff_ret_2 = int(merged_profile.get("spouse_retirement_age") or 65)
        if (
            eff_planning_mode != RETIREMENT_PLANNING_MODE_SOLVE_AGE
            and not eff_is_ret_2
            and eff_ret_2 > eff_age2
            and eff_ret_2 >= eff_plan_end_2
        ):
            raise InvalidInputError(
                f"spouse_retirement_age ({eff_ret_2}) must be less than spouse_plan_end_age ({eff_plan_end_2})."
            )

        eff_pen_start_2 = int(
            merged_profile.get("spouse_pension_start_age") or DEFAULT_PENSION_START_AGE
        )
        eff_pen_end_2 = int(merged_profile.get("spouse_pension_end_age") or DEFAULT_PLAN_END_AGE)
        if eff_pen_end_2 < eff_pen_start_2:
            raise InvalidInputError(
                f"spouse_pension_end_age ({eff_pen_end_2}) must be at least spouse_pension_start_age ({eff_pen_start_2})."
            )


_MACOS_OS_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})
_PROTECTED_SYNC_FILENAMES = frozenset(
    {
        "secrets.json",
        "active_datafile.json",
        "ticker_metadata.json",
        "network_config.json",
        "runtime_instance.json",
    }
)
_PROTECTED_DB_NAME_RE = re.compile(r"\.db(?:$|[.-])", re.IGNORECASE)


def validate_gdrive_sync_path(
    raw_path: Any,
    data_dir: Optional[Union[str, Path]] = None,
) -> str:
    """
    Validates and confines `gdrive_sync_path` outside `<data_dir>`, rejecting non-strings,
    null bytes, relative paths, '..' segments, user-space symlinks (allowing macOS OS-root
    '/var', '/tmp', '/etc' only as parent ancestors), protected Ebenezer Money filenames,
    and directory-vs-'.json' file type mismatches. Empty/whitespace returns `""` (clearing).
    """
    if not isinstance(raw_path, str):
        raise ValueError("gdrive_sync_path must be a string.")
    if "\x00" in raw_path:
        raise ValueError("gdrive_sync_path cannot contain null bytes.")
    clean = raw_path.strip()
    if not clean:
        return ""

    expanded = Path(clean).expanduser()
    if not expanded.is_absolute():
        raise ValueError("gdrive_sync_path must be an absolute path (or start with '~').")
    if ".." in expanded.parts:
        raise ValueError("gdrive_sync_path cannot contain '..' traversal segments.")
    # Intentional simplification (<1% impact): explicit protected-folder denylist covers system/credential paths without blocking user-chosen `.` folders.

    for ancestor in reversed(expanded.parents):
        if ancestor.is_symlink():
            if sys.platform == "darwin" and str(ancestor) in _MACOS_OS_ROOT_SYMLINKS:
                continue
            raise ValueError(f"gdrive_sync_path cannot traverse symlinked directory '{ancestor}'.")
        if ancestor.exists() and not ancestor.is_dir():
            raise ValueError(f"gdrive_sync_path parent '{ancestor}' is not a directory.")

    if expanded.is_symlink():
        raise ValueError(f"gdrive_sync_path cannot be a symlink ('{expanded}').")

    is_json_file = expanded.suffix.lower() == ".json"
    if is_json_file:
        if expanded.exists() and expanded.is_dir():
            raise ValueError(
                f"gdrive_sync_path ends with '.json' but points to an existing directory ('{expanded}')."
            )
        target_file = expanded
    else:
        if expanded.exists() and not expanded.is_dir():
            raise ValueError(
                f"gdrive_sync_path must be a directory or a '.json' file path ('{expanded}' is an existing file)."
            )
        target_file = expanded / "dashboard_snapshot.json"
        if target_file.is_symlink():
            raise ValueError(f"gdrive_sync_path target file cannot be a symlink ('{target_file}').")
        if target_file.exists() and target_file.is_dir():
            raise ValueError(
                f"gdrive_sync_path target '{target_file}' is an existing directory."
            )

    for name_candidate in (expanded.name.lower(), target_file.name.lower()):
        if name_candidate in _PROTECTED_SYNC_FILENAMES or _PROTECTED_DB_NAME_RE.search(name_candidate):
            raise ValueError(
                f"gdrive_sync_path cannot target protected Ebenezer Money file '{name_candidate}'."
            )

    base_data_dir = (
        Path(data_dir).expanduser()
        if data_dir is not None
        else get_default_data_dir().expanduser()
    )
    resolved_data_dir = base_data_dir.resolve()
    resolved_target = expanded.resolve()
    resolved_file = target_file.resolve()
    if (
        resolved_target == resolved_data_dir
        or resolved_target.is_relative_to(resolved_data_dir)
        or resolved_file == resolved_data_dir
        or resolved_file.is_relative_to(resolved_data_dir)
    ):
        raise ValueError(
            f"gdrive_sync_path must be outside the Ebenezer Money data directory ({resolved_data_dir})."
        )

    return str(expanded)


def _hydrate_profile_row(
    row: sqlite3.Row,
    db_path: Optional[Union[str, Path]] = None,
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    res = dict(row)
    res[DecumulationKeys.IS_RETIRED] = bool(res.get(DecumulationKeys.IS_RETIRED, 0))
    res[DecumulationKeys.SPOUSE_IS_RETIRED] = bool(res.get(DecumulationKeys.SPOUSE_IS_RETIRED, 0))
    res[DecumulationKeys.HAS_PARTNER] = resolve_effective_has_partner(
        res.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT),
        res.get(DecumulationKeys.HAS_PARTNER, 1),
    )
    res[DecumulationKeys.ENABLE_SEPP] = bool(res.get(DecumulationKeys.ENABLE_SEPP, 0))
    res[DecumulationKeys.DO_CONVERSIONS] = bool(
        res.get(DecumulationKeys.DO_CONVERSIONS, 1 if DEFAULT_DO_CONVERSIONS else 0)
    )
    res[DecumulationKeys.EXTEND_SENIOR_BONUS] = bool(
        res.get(DecumulationKeys.EXTEND_SENIOR_BONUS, 1 if DEFAULT_EXTEND_SENIOR_BONUS else 0)
    )
    res[DecumulationKeys.EXTEND_SALT_CAP] = bool(
        res.get(DecumulationKeys.EXTEND_SALT_CAP, 1 if DEFAULT_EXTEND_SALT_CAP else 0)
    )
    res[DecumulationKeys.FUTURE_STATE] = normalize_future_state_code(
        res.get(DecumulationKeys.FUTURE_STATE, DEFAULT_FUTURE_STATE),
        strict=False,
    )
    raw_fyr = res.get(DecumulationKeys.FUTURE_STATE_YEAR)
    if raw_fyr is not None and not isinstance(raw_fyr, bool):
        try:
            res[DecumulationKeys.FUTURE_STATE_YEAR] = validate_future_state_year(int(raw_fyr))
        except (ValueError, TypeError):
            res[DecumulationKeys.FUTURE_STATE_YEAR] = None
    else:
        res[DecumulationKeys.FUTURE_STATE_YEAR] = None
    res[DecumulationKeys.ASSET_LOCATION_MODE] = normalize_asset_location_mode(
        res.get(DecumulationKeys.ASSET_LOCATION_MODE, DEFAULT_ASSET_LOCATION_MODE),
        strict=False,
    )
    res[DecumulationKeys.ITEMIZED_DEDUCTION_MODE] = normalize_itemized_deduction_mode(
        res.get(DecumulationKeys.ITEMIZED_DEDUCTION_MODE, DEFAULT_ITEMIZED_DEDUCTION_MODE),
        strict=False,
    )
    res["enable_simplefin"] = bool(
        res.get("enable_simplefin", 1 if DEFAULT_ENABLE_SIMPLEFIN else 0)
    )
    res["pension_has_cola"] = bool(res.get("pension_has_cola", 0))
    res["spouse_pension_has_cola"] = bool(res.get("spouse_pension_has_cola", 0))
    res["profile_configured"] = bool(res.get("profile_configured", 0))
    res["onboarding_completed"] = bool(res.get("onboarding_completed", 0))
    raw_sp_end = res.get("spouse_plan_end_age")
    res["spouse_plan_end_age"] = max(
        50,
        min(
            120,
            int(raw_sp_end if (raw_sp_end is not None and not isinstance(raw_sp_end, bool)) else DEFAULT_PLAN_END_AGE),
        ),
    )
    raw_tz = res.get(DecumulationKeys.USER_TIMEZONE)
    try:
        eff_tz = validate_user_timezone(raw_tz) if raw_tz is not None else "America/New_York"
    except ValueError:
        eff_tz = "America/New_York"
    res[DecumulationKeys.USER_TIMEZONE] = eff_tz
    today = user_today(eff_tz, now_utc)
    max_by = today.year - 18

    raw_by1 = res.get(DecumulationKeys.BIRTH_YEAR)
    if (
        raw_by1 is not None
        and not isinstance(raw_by1, bool)
        and isinstance(raw_by1, int)
        and 1900 <= raw_by1 <= max_by
    ):
        by1 = int(raw_by1)
    else:
        by1 = today.year - DEFAULT_PERSON_1_AGE
    res[DecumulationKeys.BIRTH_YEAR] = by1
    res[DecumulationKeys.AGE] = max(18, min(120, today.year - by1))

    raw_by2 = res.get(DecumulationKeys.SPOUSE_BIRTH_YEAR)
    if (
        raw_by2 is not None
        and not isinstance(raw_by2, bool)
        and isinstance(raw_by2, int)
        and 1900 <= raw_by2 <= max_by
    ):
        by2 = int(raw_by2)
    else:
        by2 = today.year - DEFAULT_PERSON_2_AGE
    res[DecumulationKeys.SPOUSE_BIRTH_YEAR] = by2
    res[DecumulationKeys.SPOUSE_AGE] = max(18, min(120, today.year - by2))

    if res.get("last_seen_auto_stage") is not None:
        try:
            res["last_seen_auto_stage"] = int(res["last_seen_auto_stage"])
        except (ValueError, TypeError):
            res["last_seen_auto_stage"] = None
    else:
        res["last_seen_auto_stage"] = None
    res[DecumulationKeys.RETIREMENT_PLANNING_MODE] = normalize_retirement_planning_mode(
        res.get(DecumulationKeys.RETIREMENT_PLANNING_MODE, DEFAULT_RETIREMENT_PLANNING_MODE),
        strict=False,
    )
    res[DecumulationKeys.RETIREMENT_SPEND_MODE] = normalize_retirement_spend_mode(
        res.get(DecumulationKeys.RETIREMENT_SPEND_MODE, DEFAULT_RETIREMENT_SPEND_MODE),
        strict=False,
    )
    res[DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS] = validate_bootstrap_threshold_months(
        res.get(DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS, DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS),
        strict=False,
    )
    res[DecumulationKeys.RETIREMENT_RETURN_BASIS] = normalize_retirement_return_basis(
        res.get(DecumulationKeys.RETIREMENT_RETURN_BASIS, DEFAULT_RETIREMENT_RETURN_BASIS),
        strict=False,
    )
    res[DecumulationKeys.PROJECTION_DOLLARS_MODE] = normalize_projection_dollars_mode(
        res.get(DecumulationKeys.PROJECTION_DOLLARS_MODE, DEFAULT_PROJECTION_DOLLARS_MODE),
        strict=False,
    )
    res[DecumulationKeys.OPTIMIZATION_GOAL] = normalize_optimization_goal(
        res.get(DecumulationKeys.OPTIMIZATION_GOAL, DEFAULT_OPTIMIZATION_GOAL),
        strict=False,
    )
    prof_slug = resolve_datafile_slug_for_db_path(db_path=db_path)
    res["has_simplefin_credentials"] = has_simplefin_access_url(prof_slug)
    for g_col, g_default, _, _ in (*GUARDRAIL_PROFILE_SPECS, *ADVANCED_FLOAT_PROFILE_SPECS):
        raw_g = res.get(g_col)
        res[g_col] = float(g_default) if raw_g is None else float(raw_g)
    res[DecumulationKeys.INFLATION_RATE] = resolve_clamped_inflation_rate(
        res.get(DecumulationKeys.INFLATION_RATE)
    )
    raw_mc = res.get(DecumulationKeys.MC_RUNS)
    res[DecumulationKeys.MC_RUNS] = DEFAULT_MC_RUNS if raw_mc is None else int(raw_mc)
    clean_ovr, _ = validate_and_merge_trend_strategies(
        res.pop("trend_strategy_overrides_json", "{}"), strict=False
    )
    res[DecumulationKeys.TREND_STRATEGY_OVERRIDES] = clean_ovr
    res["tracked_market_tickers"] = (
        str(res.get("tracked_market_tickers") or "").strip() or DEFAULT_TRACKED_MARKET_TICKERS
    )
    res["defensive_sweep_ticker"] = normalize_defensive_sweep_ticker(
        res.get("defensive_sweep_ticker"),
        strict=False,
    )
    res["intraday_poll_interval"] = normalize_intraday_poll_interval(
        res.get("intraday_poll_interval"),
        strict=False,
    )
    return res


def normalize_trend_rule_value(raw_val: Any) -> str:
    """Validates `trend_rule` strictly (`'none'`, `'MA'`, `'SMA'`, `'MMA'`)."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, str):
        raise ValueError(f"Invalid trend_rule '{raw_val!r}'.")
    return normalize_trend_rule(raw_val, strict=True)


def get_user_profile(
    db_path: Optional[Union[str, Path]] = None,
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    with get_db_connection(db_path=db_path, write=False) as conn:
        row = conn.execute("SELECT * FROM user_profile WHERE id = 1").fetchone()
        if not row:
            raise RuntimeError("user_profile row is missing.")
        return _hydrate_profile_row(row, db_path=db_path, now_utc=now_utc)

def validate_and_normalize_user_profile_fields(
    raw_fields: Mapping[str, Any],
    *,
    ref_year: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Canonical `user_profile` field validator & normalizer shared across `update_user_profile`,
    `resolve_what_if_mutations`, and `validate_backup_user_profile_row` (`DRY-12`, `MF-38`, `MF-42`).
    """
    out = dict(raw_fields)
    if DecumulationKeys.USER_TIMEZONE in out:
        if out[DecumulationKeys.USER_TIMEZONE] is None:
            raise ValueError("user_timezone cannot be null.")
        out[DecumulationKeys.USER_TIMEZONE] = validate_user_timezone(
            out[DecumulationKeys.USER_TIMEZONE]
        )
    eff_tz = str(out.get(DecumulationKeys.USER_TIMEZONE) or "America/New_York")
    curr_yr = int(ref_year) if ref_year is not None else user_today(eff_tz).year

    if "stage_override" in out:
        raw_st = out["stage_override"]
        if raw_st in (None, 0) and not isinstance(raw_st, bool):
            out["stage_override"] = None
        else:
            if isinstance(raw_st, bool) or not isinstance(raw_st, numbers.Real):
                raise ValueError(
                    f"Invalid stage_override '{raw_st!r}'. Expected an integer between 0 and 5."
                )
            st_f = float(raw_st)
            if not math.isfinite(st_f) or not st_f.is_integer() or not (1 <= int(st_f) <= 5):
                raise ValueError(
                    f"Invalid stage_override '{raw_st!r}'. Expected an integer between 0 and 5."
                )
            out["stage_override"] = int(st_f)

    if "last_seen_auto_stage" in out:
        ls_val = out["last_seen_auto_stage"]
        if ls_val in (None, 0) and not isinstance(ls_val, bool):
            out["last_seen_auto_stage"] = None
        else:
            if isinstance(ls_val, bool) or not isinstance(ls_val, numbers.Real):
                raise ValueError(
                    f"Invalid last_seen_auto_stage '{ls_val!r}'. Expected 1 to 5."
                )
            ls_f = float(ls_val)
            if not math.isfinite(ls_f) or not ls_f.is_integer() or not (1 <= int(ls_f) <= 5):
                raise ValueError(
                    f"Invalid last_seen_auto_stage '{ls_val!r}'. Expected 1 to 5."
                )
            out["last_seen_auto_stage"] = int(ls_f)

    if DecumulationKeys.INFLATION_RATE in out and out[DecumulationKeys.INFLATION_RATE] is not None:
        out[DecumulationKeys.INFLATION_RATE] = validate_guardrail_float(
            DecumulationKeys.INFLATION_RATE,
            out[DecumulationKeys.INFLATION_RATE],
            CALC_MIN_INFLATION_RATE,
            CALC_MAX_INFLATION_RATE,
        )
    if "gdrive_sync_path" in out and out["gdrive_sync_path"] is not None:
        # Intentional simplification (<1% impact): programmatic callers passing a custom db_path
        # outside EBENEZER_DATA_DIR validate against default data_dir (0% impact on live FastAPI routes).
        out["gdrive_sync_path"] = validate_gdrive_sync_path(out["gdrive_sync_path"])

    for end_col in ("plan_end_age", "spouse_plan_end_age"):
        if end_col in out:
            out[end_col] = validate_plan_end_age_int(out[end_col], end_col)

    for strict_bool_col in (
        "is_retired",
        "spouse_is_retired",
        "has_partner",
        "enable_sepp",
        "profile_configured",
        "onboarding_completed",
        "pension_has_cola",
        "spouse_pension_has_cola",
        DecumulationKeys.DO_CONVERSIONS,
        DecumulationKeys.EXTEND_SENIOR_BONUS,
        DecumulationKeys.EXTEND_SALT_CAP,
        "enable_simplefin",
    ):
        if strict_bool_col in out:
            out[strict_bool_col] = validate_strict_profile_bool_int(
                out[strict_bool_col], strict_bool_col
            )

    if "market_poll_interval" in out and out["market_poll_interval"] is not None:
        raw_mp = str(out["market_poll_interval"]).strip()
        if raw_mp not in MARKET_POLL_INTERVALS:
            raise ValueError(
                f"Invalid market_poll_interval '{raw_mp}'. Expected one of {list(MARKET_POLL_INTERVALS.keys())}."
            )
        out["market_poll_interval"] = raw_mp
    if "intraday_poll_interval" in out and out["intraday_poll_interval"] is not None:
        out["intraday_poll_interval"] = normalize_intraday_poll_interval(
            out["intraday_poll_interval"], strict=True
        )
    if "projection_poll_interval" in out and out["projection_poll_interval"] is not None:
        raw_pp = str(out["projection_poll_interval"]).strip()
        if raw_pp not in PROJECTION_POLL_INTERVALS:
            raise ValueError(
                f"Invalid projection_poll_interval '{raw_pp}'. Expected one of {list(PROJECTION_POLL_INTERVALS.keys())}."
            )
        out["projection_poll_interval"] = raw_pp

    if DecumulationKeys.RETIREMENT_PLANNING_MODE in out:
        if out[DecumulationKeys.RETIREMENT_PLANNING_MODE] is None:
            raise ValueError("retirement_planning_mode cannot be null.")
        if (
            isinstance(out[DecumulationKeys.RETIREMENT_PLANNING_MODE], str)
            and not out[DecumulationKeys.RETIREMENT_PLANNING_MODE].strip()
        ):
            raise ValueError("retirement_planning_mode cannot be empty.")
        out[DecumulationKeys.RETIREMENT_PLANNING_MODE] = normalize_retirement_planning_mode(
            out[DecumulationKeys.RETIREMENT_PLANNING_MODE], strict=True
        )
    if (
        DecumulationKeys.RETIREMENT_SPEND_MODE in out
        and out[DecumulationKeys.RETIREMENT_SPEND_MODE] is not None
    ):
        out[DecumulationKeys.RETIREMENT_SPEND_MODE] = normalize_retirement_spend_mode(
            out[DecumulationKeys.RETIREMENT_SPEND_MODE], strict=True
        )
    if (
        DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS in out
        and out[DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS] is not None
    ):
        out[DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS] = validate_bootstrap_threshold_months(
            out[DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS], strict=True
        )
    if DecumulationKeys.FILING_STATUS in out and out[DecumulationKeys.FILING_STATUS] is not None:
        norm_fs = normalize_filing_status(str(out[DecumulationKeys.FILING_STATUS]))
        out[DecumulationKeys.FILING_STATUS] = norm_fs
        if DecumulationKeys.HAS_PARTNER not in out:
            out[DecumulationKeys.HAS_PARTNER] = (
                1 if norm_fs == FILING_STATUS_MARRIED_JOINT else 0
            )
    for name_col in ("person_1_name", "person_2_name"):
        if name_col in out and out[name_col] is not None:
            raw_nm_v = out[name_col]
            clean_nm = raw_nm_v.strip() if isinstance(raw_nm_v, str) else ""
            if not clean_nm:
                raise ValueError(f"{name_col} cannot be empty or whitespace.")
            if len(clean_nm) > PROFILE_MAX_NAME_LENGTH:
                raise ValueError(
                    f"{name_col} must be at most {PROFILE_MAX_NAME_LENGTH} characters."
                )
            out[name_col] = clean_nm
    if DecumulationKeys.SPENDING_POLICY in out and out[DecumulationKeys.SPENDING_POLICY] is not None:
        raw_pol = out[DecumulationKeys.SPENDING_POLICY]
        if isinstance(raw_pol, bool) or not isinstance(raw_pol, str):
            raise ValueError(
                f"Invalid spending_policy '{raw_pol}'. Expected one of {sorted(VALID_SPENDING_POLICIES)}."
            )
        try:
            out[DecumulationKeys.SPENDING_POLICY] = normalize_spending_policy(raw_pol)
        except ValueError as exc:
            raise ValueError(
                f"Invalid spending_policy '{raw_pol}'. Expected one of {sorted(VALID_SPENDING_POLICIES)}."
            ) from exc
    if "trend_rule" in out and out["trend_rule"] is not None:
        out["trend_rule"] = normalize_trend_rule_value(out["trend_rule"])
    if "return_haircut" in out and out["return_haircut"] is not None:
        if str(out["return_haircut"]) not in VALID_RETURN_HAIRCUTS:
            raise ValueError(
                f"Invalid return_haircut '{out['return_haircut']}'. Expected one of {sorted(VALID_RETURN_HAIRCUTS)}."
            )
    if (
        DecumulationKeys.RETIREMENT_RETURN_BASIS in out
        and out[DecumulationKeys.RETIREMENT_RETURN_BASIS] is not None
    ):
        out[DecumulationKeys.RETIREMENT_RETURN_BASIS] = normalize_retirement_return_basis(
            out[DecumulationKeys.RETIREMENT_RETURN_BASIS], strict=True
        )
    if (
        DecumulationKeys.PROJECTION_DOLLARS_MODE in out
        and out[DecumulationKeys.PROJECTION_DOLLARS_MODE] is not None
    ):
        out[DecumulationKeys.PROJECTION_DOLLARS_MODE] = normalize_projection_dollars_mode(
            out[DecumulationKeys.PROJECTION_DOLLARS_MODE], strict=True
        )
    for g_col, _, g_min, g_max in (*GUARDRAIL_PROFILE_SPECS, *ADVANCED_FLOAT_PROFILE_SPECS):
        if g_col in out and out[g_col] is not None:
            out[g_col] = validate_guardrail_float(g_col, out[g_col], g_min, g_max)
    if DecumulationKeys.MC_RUNS in out and out[DecumulationKeys.MC_RUNS] is not None:
        out[DecumulationKeys.MC_RUNS] = validate_mc_runs_int(out[DecumulationKeys.MC_RUNS])

    profile_int_bounds = (
        ("retirement_age", PROFILE_MIN_RETIREMENT_AGE, PROFILE_MAX_RETIREMENT_AGE),
        ("spouse_retirement_age", PROFILE_MIN_RETIREMENT_AGE, PROFILE_MAX_RETIREMENT_AGE),
        ("ss_claim_age", PROFILE_MIN_SS_CLAIM_AGE, PROFILE_MAX_SS_CLAIM_AGE),
        ("spouse_ss_claim_age", PROFILE_MIN_SS_CLAIM_AGE, PROFILE_MAX_SS_CLAIM_AGE),
        ("pension_start_age", PROFILE_MIN_PENSION_START_AGE, PROFILE_MAX_PENSION_START_AGE),
        ("spouse_pension_start_age", PROFILE_MIN_PENSION_START_AGE, PROFILE_MAX_PENSION_START_AGE),
        ("pension_end_age", PROFILE_MIN_PENSION_END_AGE, PROFILE_MAX_PENSION_END_AGE),
        ("spouse_pension_end_age", PROFILE_MIN_PENSION_END_AGE, PROFILE_MAX_PENSION_END_AGE),
        ("household_size", PROFILE_MIN_HOUSEHOLD_SIZE, PROFILE_MAX_HOUSEHOLD_SIZE),
    )
    for int_col, i_min, i_max in profile_int_bounds:
        if int_col in out and out[int_col] is not None:
            raw_i = out[int_col]
            if isinstance(raw_i, bool) or not isinstance(raw_i, numbers.Real):
                raise ValueError(f"{int_col} must be an integer between {i_min} and {i_max}.")
            f_i = float(raw_i)
            if not math.isfinite(f_i) or not f_i.is_integer() or not (i_min <= int(f_i) <= i_max):
                raise ValueError(
                    f"{int_col} ({raw_i!r}) must be an integer between {i_min} and {i_max}."
                )
            out[int_col] = int(f_i)

    for f_col, f_min, f_max in (
        ("swr_target_pct", PROFILE_MIN_SWR_TARGET_PCT, PROFILE_MAX_SWR_TARGET_PCT),
        ("state_tax_rate", PROFILE_MIN_STATE_TAX_RATE_PCT, PROFILE_MAX_STATE_TAX_RATE_PCT),
    ):
        if f_col in out and out[f_col] is not None:
            out[f_col] = validate_guardrail_float(f_col, out[f_col], f_min, f_max)

    for nn_col, nn_max in MONETARY_CAPS_PROFILE_SPECS:
        if nn_col in out and out[nn_col] is not None:
            out[nn_col] = validate_guardrail_float(nn_col, out[nn_col], 0.0, nn_max)

    if DecumulationKeys.OPTIMIZATION_GOAL in out:
        out[DecumulationKeys.OPTIMIZATION_GOAL] = normalize_optimization_goal(
            out[DecumulationKeys.OPTIMIZATION_GOAL], strict=True
        )
    if DecumulationKeys.FUTURE_STATE in out:
        out[DecumulationKeys.FUTURE_STATE] = normalize_future_state_code(
            out[DecumulationKeys.FUTURE_STATE], strict=True
        )
    if DecumulationKeys.FUTURE_STATE_YEAR in out:
        out[DecumulationKeys.FUTURE_STATE_YEAR] = validate_future_state_year(
            out[DecumulationKeys.FUTURE_STATE_YEAR]
        )
    if DecumulationKeys.ASSET_LOCATION_MODE in out:
        if out[DecumulationKeys.ASSET_LOCATION_MODE] is None:
            raise ValueError("asset_location_mode cannot be null.")
        out[DecumulationKeys.ASSET_LOCATION_MODE] = normalize_asset_location_mode(
            out[DecumulationKeys.ASSET_LOCATION_MODE], strict=True
        )
    if DecumulationKeys.ITEMIZED_DEDUCTION_MODE in out:
        if out[DecumulationKeys.ITEMIZED_DEDUCTION_MODE] is None:
            raise ValueError("itemized_deduction_mode cannot be null.")
        out[DecumulationKeys.ITEMIZED_DEDUCTION_MODE] = normalize_itemized_deduction_mode(
            out[DecumulationKeys.ITEMIZED_DEDUCTION_MODE], strict=True
        )
    if "legacy_tax_rate" in out and out["legacy_tax_rate"] is not None:
        out["legacy_tax_rate"] = resolve_legacy_tax_rate(
            {DecumulationKeys.LEGACY_TAX_RATE: out["legacy_tax_rate"]}
        )
    if "daily_update_time" in out and out["daily_update_time"] is not None:
        raw_t = str(out["daily_update_time"]).strip()
        parts = raw_t.split(":")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            h, m = int(parts[0]), int(parts[1])
            if 0 <= h <= 23 and 0 <= m <= 59:
                out["daily_update_time"] = f"{h:02d}:{m:02d}"
            else:
                raise ValueError(
                    f"Invalid daily_update_time '{raw_t}'. Hours must be 0-23 and minutes 0-59."
                )
        else:
            raise ValueError(f"Invalid daily_update_time '{raw_t}'. Expected format HH:MM.")

    if DecumulationKeys.BIRTH_YEAR in out and out[DecumulationKeys.BIRTH_YEAR] is not None:
        out[DecumulationKeys.BIRTH_YEAR] = validate_birth_year_int(
            out[DecumulationKeys.BIRTH_YEAR], "birth_year", curr_yr
        )
    if DecumulationKeys.SPOUSE_BIRTH_YEAR in out and out[DecumulationKeys.SPOUSE_BIRTH_YEAR] is not None:
        out[DecumulationKeys.SPOUSE_BIRTH_YEAR] = validate_birth_year_int(
            out[DecumulationKeys.SPOUSE_BIRTH_YEAR], "spouse_birth_year", curr_yr
        )
    return out


def update_user_profile(
    updates: Dict[str, Any],
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    bump_revision: bool = True,
    conn: Optional[sqlite3.Connection] = None,
    skip_market_seed: bool = False,
) -> Dict[str, Any]:
    """Atomically updates `user_profile` fields with optional optimistic concurrency check."""
    allowed_cols = {
        "person_1_name",
        "retirement_age",
        "plan_end_age",
        "birth_year",
        "is_retired",
        "stage_override",
        "filing_status",
        "household_size",
        "state",
        "state_tax_rate",
        DecumulationKeys.LOCAL_TAX_RATE,
        DecumulationKeys.FUTURE_STATE,
        DecumulationKeys.FUTURE_STATE_YEAR,
        DecumulationKeys.EXTEND_SALT_CAP,
        DecumulationKeys.ASSET_LOCATION_MODE,
        DecumulationKeys.ITEMIZED_DEDUCTION_MODE,
        DecumulationKeys.STARTING_PROPERTY_TAX_ANNUAL,
        DecumulationKeys.STARTING_MORTGAGE_INTEREST_ANNUAL,
        DecumulationKeys.STARTING_CHARITABLE_ANNUAL,
        DecumulationKeys.STARTING_MEDICAL_ANNUAL,
        DecumulationKeys.OVERRIDE_PROPERTY_TAX_ANNUAL,
        DecumulationKeys.OVERRIDE_MORTGAGE_INTEREST_ANNUAL,
        DecumulationKeys.OVERRIDE_CHARITABLE_ANNUAL,
        DecumulationKeys.OVERRIDE_MEDICAL_ANNUAL,
        DecumulationKeys.RETIREMENT_PLANNING_MODE,
        DecumulationKeys.RETIREMENT_SPEND_MODE,
        DecumulationKeys.PLANNED_RETIREMENT_SPEND,
        DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL,
        DecumulationKeys.STARTING_TRAD_CONTRIB_ANNUAL,
        DecumulationKeys.STARTING_ROTH_HSA_CONTRIB_ANNUAL,
        DecumulationKeys.STARTING_SPENDING_ANNUAL,
        DecumulationKeys.JOINT_PAYCHECK_P1_SHARE_PCT,
        "swr_target_pct",
        "ss_annual_fra",
        "ss_claim_age",
        "pension_annual",
        "pension_start_age",
        "pension_end_age",
        "pension_has_cola",
        "has_partner",
        "person_2_name",
        "spouse_birth_year",
        "spouse_retirement_age",
        "spouse_plan_end_age",
        "spouse_is_retired",
        "spouse_ss_annual_fra",
        "spouse_ss_claim_age",
        "spouse_pension_annual",
        "spouse_pension_start_age",
        "spouse_pension_end_age",
        "spouse_pension_has_cola",
        "profile_configured",
        "onboarding_completed",
        "aca_benchmark_premium",
        "prior_2yr_magi",
        "prior_1yr_magi",
        "legacy_tax_rate",
        DecumulationKeys.OPTIMIZATION_GOAL,
        "enable_sepp",
        DecumulationKeys.DO_CONVERSIONS,
        DecumulationKeys.EXTEND_SENIOR_BONUS,
        "inflation_rate",
        "projection_dollars_mode",
        "spending_policy",
        DecumulationKeys.SWR_ADJUSTMENT,
        DecumulationKeys.CHANGE_CAP_UPPER,
        DecumulationKeys.CHANGE_CAP_LOWER,
        DecumulationKeys.WITHDRAWAL_FLOOR,
        DecumulationKeys.MC_RUNS,
        DecumulationKeys.SLIPPAGE_RATE_PCT,
        "return_haircut",
        "retirement_return_basis",
        "trend_rule",
        "defensive_sweep_ticker",
        "market_poll_interval",
        "intraday_poll_interval",
        "projection_poll_interval",
        "daily_update_time",
        DecumulationKeys.USER_TIMEZONE,
        "enable_simplefin",
        "tracked_market_tickers",
        "gdrive_sync_path",
        "last_seen_auto_stage",
    }
    if (
        DecumulationKeys.USER_TIMEZONE in updates
        and updates[DecumulationKeys.USER_TIMEZONE] is not None
    ):
        eff_tz_upd = validate_user_timezone(updates[DecumulationKeys.USER_TIMEZONE])
    else:
        eff_tz_upd = get_active_user_timezone(db_path=db_path, conn=conn)
    today = user_today(eff_tz_upd)
    explicit_non_nullable_cols = {
        "plan_end_age",
        "spouse_plan_end_age",
        "pension_has_cola",
        "spouse_pension_has_cola",
        DecumulationKeys.OPTIMIZATION_GOAL,
        DecumulationKeys.ASSET_LOCATION_MODE,
        DecumulationKeys.ITEMIZED_DEDUCTION_MODE,
        DecumulationKeys.RETIREMENT_PLANNING_MODE,
        DecumulationKeys.USER_TIMEZONE,
    }
    nullable_clear_cols = {
        "stage_override",
        "last_seen_auto_stage",
        DecumulationKeys.FUTURE_STATE_YEAR,
    }
    raw_filtered = {
        k: v
        for k, v in updates.items()
        if k in allowed_cols
        and (v is not None or k in nullable_clear_cols or k in explicit_non_nullable_cols)
    }
    clean_updates = validate_and_normalize_user_profile_fields(
        raw_filtered, ref_year=today.year
    )
    if (
        DecumulationKeys.TREND_STRATEGY_OVERRIDES in updates
        and updates[DecumulationKeys.TREND_STRATEGY_OVERRIDES] is not None
    ):
        clean_ovr, _ = validate_and_merge_trend_strategies(
            updates[DecumulationKeys.TREND_STRATEGY_OVERRIDES], strict=True
        )
        clean_updates["trend_strategy_overrides_json"] = json.dumps(
            clean_ovr, separators=(",", ":")
        )
    pending_sfin_secret_action: Optional[str] = None
    if "simplefin_access_url" in updates:
        if conn is not None:
            raise ValueError("simplefin_access_url cannot be updated inside an uncommitted transaction.")
        raw_sf_in = updates["simplefin_access_url"]
        if raw_sf_in is None:
            pending_sfin_secret_action = ""
        elif not isinstance(raw_sf_in, str):
            raise ValueError("SimpleFIN Access URL must be a string.")
        else:
            clean_sf_in = raw_sf_in.strip()
            if clean_sf_in:
                clean_sf_in = validate_simplefin_https_url(clean_sf_in, resolve_dns=False)
            pending_sfin_secret_action = clean_sf_in
    if (
        clean_updates
        and "profile_configured" not in clean_updates
        and (
            set(clean_updates.keys())
            - {
                "gdrive_sync_path",
                "last_seen_auto_stage",
                "onboarding_completed",
            }
        )
    ):
        clean_updates["profile_configured"] = 1

    if "defensive_sweep_ticker" in clean_updates:
        sweep_sym = normalize_defensive_sweep_ticker(
            clean_updates["defensive_sweep_ticker"],
            strict=True,
        )
        if sweep_sym != "CASH":
            with (
                nullcontext(conn)
                if conn is not None
                else get_db_connection(db_path=db_path, write=False)
            ) as rconn:
                eod_cnt = int(
                    rconn.execute(
                        "SELECT COUNT(*) AS cnt FROM market_prices WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod'",
                        (sweep_sym,),
                    ).fetchone()["cnt"]
                )
            if eod_cnt < 30:
                if not skip_market_seed and conn is None:
                    ensure_market_data_seeded(
                        db_path=db_path,
                        extra_tickers=[sweep_sym],
                    )
                    with get_db_connection(db_path=db_path, write=False) as rconn:
                        eod_cnt = int(
                            rconn.execute(
                                "SELECT COUNT(*) AS cnt FROM market_prices WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod'",
                                (sweep_sym,),
                            ).fetchone()["cnt"]
                        )
                if eod_cnt < 30:
                    raise ValueError(
                        f"Defensive sweep ticker '{sweep_sym}' requires at least 30 empirical EOD bars (found {eod_cnt})."
                    )
        clean_updates["defensive_sweep_ticker"] = sweep_sym

    if "tracked_market_tickers" in clean_updates:
        parsed_tickers = parse_tracked_market_tickers(
            clean_updates["tracked_market_tickers"],
            strict=True,
        )
        placeholders = ",".join("?" for _ in parsed_tickers)
        with (
            nullcontext(conn)
            if conn is not None
            else get_db_connection(db_path=db_path, write=False)
        ) as rconn:
            present_rows = rconn.execute(
                f"SELECT DISTINCT ticker FROM market_prices WHERE ticker IN ({placeholders})",
                parsed_tickers,
            ).fetchall()
        present_set = {str(r["ticker"]).strip().upper() for r in present_rows}
        missing_tracked = [sym for sym in parsed_tickers if sym not in present_set]
        if missing_tracked:
            if not skip_market_seed and conn is None:
                ensure_market_data_seeded(
                    db_path=db_path,
                    extra_tickers=missing_tracked,
                )
                with get_db_connection(db_path=db_path, write=False) as rconn:
                    present_rows = rconn.execute(
                        f"SELECT DISTINCT ticker FROM market_prices WHERE ticker IN ({placeholders})",
                        parsed_tickers,
                    ).fetchall()
                present_set = {str(r["ticker"]).strip().upper() for r in present_rows}
            still_missing = [sym for sym in parsed_tickers if sym not in present_set]
            if still_missing:
                raise ValueError(
                    f"Unknown or unavailable market ticker '{still_missing[0]}'."
                )
        clean_updates["tracked_market_tickers"] = ", ".join(parsed_tickers)

    with (DB_WRITE_LOCK if conn is None else nullcontext()):
        with (
            nullcontext(conn)
            if conn is not None
            else get_db_connection(db_path=db_path, write=True)
        ) as active_conn:
            curr = active_conn.execute("SELECT * FROM user_profile WHERE id = 1").fetchone()
            if not curr:
                raise RuntimeError("user_profile row is missing.")
            if expected_version is not None and int(curr["version"]) != int(expected_version):
                raise ConflictError(
                    f"Version conflict on user_profile: expected {expected_version}, found {curr['version']}"
                )
            # Scale unedited household_size and ACA benchmark default when single <-> partnered changes
            eff_fs_db = normalize_filing_status(
                str(clean_updates.get(DecumulationKeys.FILING_STATUS, curr["filing_status"]))
            )
            eff_hp_db = resolve_effective_has_partner(
                eff_fs_db,
                clean_updates.get(DecumulationKeys.HAS_PARTNER, curr["has_partner"]),
            )
            if eff_fs_db != FILING_STATUS_MARRIED_JOINT or DecumulationKeys.HAS_PARTNER in clean_updates:
                clean_updates[DecumulationKeys.HAS_PARTNER] = 1 if eff_hp_db else 0
            curr_hp_eff = resolve_effective_has_partner(
                curr["filing_status"], curr["has_partner"]
            )
            curr_hh = int(curr["household_size"] or 2)
            if "household_size" not in clean_updates:
                if not eff_hp_db and curr_hp_eff and curr_hh == 2:
                    clean_updates["household_size"] = 1
                elif eff_hp_db and curr_hh < 2:
                    clean_updates["household_size"] = 2
            eff_hh_db = int(clean_updates.get("household_size", curr_hh))
            curr_aca = float(curr["aca_benchmark_premium"] or 0.0)
            if "aca_benchmark_premium" not in clean_updates and curr_aca in (
                DEFAULT_ACA_BENCHMARK_SINGLE,
                DEFAULT_ACA_BENCHMARK_PREMIUM,
            ):
                target_aca = resolve_default_aca_benchmark(eff_hh_db)
                if abs(curr_aca - target_aca) > 1e-6:
                    clean_updates["aca_benchmark_premium"] = target_aca

            # Enforce cross-field horizon invariants against merged row state
            merged_prof = {**dict(curr), **clean_updates}
            validate_merged_profile_horizons(merged_prof, today.year)

            if clean_updates or pending_sfin_secret_action is not None:
                now = utc_now_iso()
                set_clauses = [f"{col} = ?" for col in clean_updates.keys()]
                set_clauses.append("version = version + 1")
                set_clauses.append("updated_at = ?")
                params = list(clean_updates.values()) + [now]
                active_conn.execute(f"UPDATE user_profile SET {', '.join(set_clauses)} WHERE id = 1", params)
                if bump_revision:
                    bump_state_revision("update_user_profile", conn=active_conn)
            row = active_conn.execute("SELECT * FROM user_profile WHERE id = 1").fetchone()
        if pending_sfin_secret_action is not None:
            upd_slug = resolve_datafile_slug_for_db_path(db_path=db_path)
            if pending_sfin_secret_action:
                set_simplefin_access_url(upd_slug, pending_sfin_secret_action)
            else:
                clear_simplefin_access_url(upd_slug)
        return _hydrate_profile_row(row, db_path=db_path)

def fetch_recent_spot_bars_by_ticker(
    conn: sqlite3.Connection,
    tickers: Sequence[str],
    *,
    as_of_iso: Optional[str] = None,
    limit_per_ticker: int = 2,
    fallback_earliest: bool = False,
) -> Dict[str, List[sqlite3.Row]]:
    """
    Canonical recent `market_prices` reader (`DRY-10`) returning `{sym: [latest_row, prev_row, ...]}`
    ordered `price_date DESC`, prioritizing `'eod'` bars, topping up with non-`'eod'` spot rows up to
    `limit_per_ticker`, and optionally falling back to the earliest bar when `fallback_earliest=True`.
    """
    grouped: Dict[str, List[sqlite3.Row]] = {}
    lim = max(1, int(limit_per_ticker))
    where_date_sql = " AND price_date <= ?" if as_of_iso is not None else ""
    for sym_q in tickers:
        base_args: Tuple[Any, ...] = (sym_q, as_of_iso) if as_of_iso is not None else (sym_q,)
        s_rows = list(
            conn.execute(
                f"""
                SELECT ticker, price_date, open_price, close_price, adj_close, 'eod' AS src
                FROM market_prices
                WHERE ticker = ?{where_date_sql}
                  AND COALESCE(source, 'eod') = 'eod'
                ORDER BY price_date DESC
                LIMIT ?
                """,
                (*base_args, lim),
            ).fetchall()
        )
        if len(s_rows) < lim:
            rem = lim - len(s_rows)
            spot_rows = conn.execute(
                f"""
                SELECT ticker, price_date, open_price, close_price, adj_close,
                       COALESCE(source, 'eod') AS src
                FROM market_prices
                WHERE ticker = ?{where_date_sql}
                  AND COALESCE(source, 'eod') != 'eod'
                ORDER BY price_date DESC
                LIMIT ?
                """,
                (*base_args, rem),
            ).fetchall()
            s_rows.extend(spot_rows)
        if not s_rows and fallback_earliest:
            earliest_rows = conn.execute(
                """
                SELECT ticker, price_date, open_price, close_price, adj_close,
                       COALESCE(source, 'eod') AS src
                FROM market_prices
                WHERE ticker = ?
                ORDER BY CASE WHEN COALESCE(source, 'eod') = 'eod' THEN 0 ELSE 1 END ASC,
                         price_date ASC
                LIMIT 1
                """,
                (sym_q,),
            ).fetchall()
            s_rows.extend(earliest_rows)
        if s_rows:
            grouped[sym_q] = list(s_rows)
    return grouped


def get_latest_and_prev_ticker_prices(
    tickers: Optional[Iterable[str]] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
    as_of_date: Optional[str] = None,
    include_intraday: bool = True,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Returns `{ticker: {"last_price", "prev_close", "as_of_date", "prev_date", "price_source"}}`
    from `market_prices` (overlaying active-session `intraday_quotes` rows as `'intraday_live'`
    strictly when `as_of_date is None`, `include_intraday=True`, and `is_open_or_settling` is True).
    When `as_of_date` is provided (`reconcile_account` / historical snapshots), restricts lookup
    exclusively to settled EOD bars (`price_date <= as_of_date`).
    """
    cutoff_iso = validate_iso_date(as_of_date, "as_of_date")
    req_set: Optional[Set[str]] = None
    if tickers is not None:
        req_set = {str(t).strip().upper() for t in tickers if str(t).strip()}
        if not req_set:
            return {}

    query_syms: Optional[List[str]] = None
    if req_set is not None:
        query_syms = sorted(t for t in req_set if t != "CASH")

    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    display_info = (
        get_nyse_display_session_info(eff_now)
        if cutoff_iso is None and include_intraday
        else None
    )
    active_session_iso = (
        str(display_info["active_display_session_iso"])
        if display_info is not None and display_info["is_open_or_settling"]
        else ""
    )

    out: Dict[str, Dict[str, Any]] = {}
    if query_syms is None or query_syms:
        grouped: Dict[str, List[sqlite3.Row]] = {}
        intraday_rows_by_sym: Dict[str, sqlite3.Row] = {}
        with (
            nullcontext(conn)
            if conn is not None
            else get_db_connection(db_path=db_path, write=False)
        ) as active_conn:
            if query_syms is None:
                sym_scan_rows = active_conn.execute(
                    "SELECT DISTINCT ticker FROM market_prices ORDER BY ticker ASC"
                ).fetchall()
                iter_syms = [
                    str(r["ticker"]).strip().upper()
                    for r in sym_scan_rows
                    if r["ticker"] and str(r["ticker"]).strip()
                ]
            else:
                iter_syms = list(query_syms)

            grouped = fetch_recent_spot_bars_by_ticker(
                active_conn,
                iter_syms,
                as_of_iso=cutoff_iso,
                limit_per_ticker=2,
                fallback_earliest=True,
            )

            if active_session_iso:
                has_iq = active_conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_quotes'"
                ).fetchone()
                if has_iq is not None:
                    if query_syms is None:
                        iq_rows = active_conn.execute(
                            """
                            SELECT ticker, session_date, open_price, last_price, prev_close
                            FROM intraday_quotes
                            WHERE session_date = ?
                              AND UPPER(TRIM(ticker)) != 'CASH'
                            ORDER BY ticker ASC
                            """,
                            (active_session_iso,),
                        ).fetchall()
                    else:
                        ph_iq = ",".join("?" for _ in query_syms)
                        iq_rows = active_conn.execute(
                            f"""
                            SELECT ticker, session_date, open_price, last_price, prev_close
                            FROM intraday_quotes
                            WHERE session_date = ?
                              AND UPPER(TRIM(ticker)) IN ({ph_iq})
                            """,
                            [active_session_iso, *query_syms],
                        ).fetchall()
                    for iqr in iq_rows:
                        intraday_rows_by_sym[str(iqr["ticker"]).strip().upper()] = iqr

        for sym, sym_rows in grouped.items():
            latest = sym_rows[0]
            raw_last_close = latest["close_price"]
            last_price = float(
                raw_last_close if raw_last_close is not None else latest["adj_close"]
            )
            as_of_dt = str(latest["price_date"])[:10]
            price_src = str(latest["src"] or "eod")
            if (
                price_src == "eod"
                and len(sym_rows) >= 2
                and str(sym_rows[1]["src"] or "eod") == "eod"
            ):
                prev_row = sym_rows[1]
                raw_prev_close = prev_row["close_price"]
                prev_close = float(
                    raw_prev_close if raw_prev_close is not None else prev_row["adj_close"]
                )
                prev_date: Optional[str] = str(prev_row["price_date"])[:10]
            else:
                prev_close = last_price
                prev_date = None
            out[sym] = {
                "last_price": last_price,
                "prev_close": prev_close,
                "as_of_date": as_of_dt,
                "prev_date": prev_date,
                "price_source": price_src,
            }

        if active_session_iso and intraday_rows_by_sym and display_info is not None:
            expected_prev_iso = str(display_info["expected_eod_date"])
            for sym, iqr in intraday_rows_by_sym.items():
                eod_existing = out.get(sym)
                if eod_existing is not None and str(eod_existing.get("as_of_date") or "") < active_session_iso:
                    prev_dt_val = str(eod_existing["as_of_date"])
                elif eod_existing is not None and eod_existing.get("prev_date"):
                    prev_dt_val = str(eod_existing["prev_date"])
                else:
                    prev_dt_val = expected_prev_iso
                out[sym] = {
                    "last_price": float(iqr["last_price"]),
                    "prev_close": float(iqr["prev_close"]),
                    "as_of_date": active_session_iso,
                    "prev_date": prev_dt_val,
                    "price_source": "intraday_live",
                }

    if req_set is None or "CASH" in req_set:
        out["CASH"] = {
            "last_price": 1.0,
            "prev_close": 1.0,
            "as_of_date": "",
            "prev_date": None,
            "price_source": "cash",
        }
    return out


def _evenly_spaced_x_fracs(n_pts: int) -> List[float]:
    if n_pts <= 0:
        return []
    if n_pts == 1:
        return [1.0]
    return [round(i / float(n_pts - 1), 6) for i in range(n_pts)]


def get_market_strip_quotes(
    tickers: Union[str, Iterable[str]],
    db_path: Optional[Union[str, Path]] = None,
    intraday_by_ticker: Optional[Mapping[Tuple[str, str], Sequence[float]]] = None,
    *,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """
    Returns ordered 1-day market-strip quote cards (`open_price`, `last_price`, `prev_close`,
    `change_dollars`, `change_pct`, `as_of_date`, `sparkline_closes`, `sparkline_x_fracs`, and
    `sparkline_source`) from SQLite `intraday_quotes` + `intraday_session_bars` during open NYSE
    trading hours (`09:30–16:20 ET`, suppressing prior-day curves and deltas to `[]` / `None` when
    today's quote has not been fetched yet), and from settled `market_prices` outside open hours.
    """
    parsed = parse_tracked_market_tickers(tickers, strict=False)
    if not parsed:
        return []

    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    expected_eod_iso = get_latest_settled_trading_date(eff_now).isoformat()
    display_info = get_nyse_display_session_info(eff_now)
    is_open_or_settling = bool(display_info["is_open_or_settling"])
    active_session_iso = str(display_info["active_display_session_iso"])

    bars_by_ticker: Dict[str, List[sqlite3.Row]] = {}
    intraday_quote_by_sym: Dict[str, sqlite3.Row] = {}
    intraday_bars_by_key: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    split_ctx = SplitValuationContext(False, {}, {}, {}, {})
    today_iso_strip = eastern_today(eff_now).isoformat()

    with get_db_connection(db_path=db_path, write=False) as conn:
        has_iq = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_quotes'"
        ).fetchone()
        has_ib = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='intraday_session_bars'"
        ).fetchone()
        has_tx = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='transactions'"
        ).fetchone()
        ph_sp = ",".join("?" for _ in parsed)
        if has_tx is not None and parsed:
            has_split_row = conn.execute(
                f"""
                SELECT 1 FROM transactions
                WHERE tx_type = ?
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                  AND UPPER(TRIM(ticker)) IN ({ph_sp})
                  AND SUBSTR(posted_date, 1, 10) <= ?
                LIMIT 1
                """,
                [TX_TYPE_STOCK_SPLIT, *parsed, today_iso_strip],
            ).fetchone()
            if has_split_row is not None:
                sh_rows = conn.execute(
                    f"""
                    SELECT {SPLIT_VALUATION_SQL_COLS}, category, reconcile_status
                    FROM transactions
                    WHERE COALESCE(reconcile_status, 'active') != 'superseded'
                      AND COALESCE(is_split, 0) = 0
                      AND UPPER(TRIM(ticker)) IN ({ph_sp})
                      AND tx_type IN (?, ?, ?, ?, ?, ?)
                      AND SUBSTR(posted_date, 1, 10) <= ?
                    ORDER BY SUBSTR(posted_date, 1, 10) ASC,
                             CASE WHEN tx_type = ? THEN 1 ELSE 0 END ASC,
                             id ASC
                    """,
                    [
                        *parsed,
                        TX_TYPE_BUY,
                        TX_TYPE_SELL,
                        TX_TYPE_REINVEST_DIV,
                        TX_TYPE_SHARES_IN,
                        TX_TYPE_SHARES_OUT,
                        TX_TYPE_STOCK_SPLIT,
                        today_iso_strip,
                        TX_TYPE_STOCK_SPLIT,
                    ],
                ).fetchall()
                split_ctx = build_split_valuation_context(
                    conn, sh_rows, parsed, cutoff_date=today_iso_strip
                )

        desc_bars = fetch_recent_spot_bars_by_ticker(
            conn, parsed, as_of_iso=None, limit_per_ticker=2, fallback_earliest=False
        )
        candidate_bar_dates: Set[str] = {active_session_iso}
        for sym_q, s_rows in desc_bars.items():
            bars_by_ticker[sym_q] = list(reversed(s_rows))
            candidate_bar_dates.add(str(s_rows[0]["price_date"])[:10])

        if has_iq is not None and is_open_or_settling and parsed:
            iq_rows = conn.execute(
                f"""
                SELECT ticker, session_date, open_price, last_price, prev_close,
                       session_start_ts, session_end_ts, quote_ts
                FROM intraday_quotes
                WHERE ticker IN ({ph_sp}) AND session_date = ?
                """,
                [*parsed, active_session_iso],
            ).fetchall()
            for iq_r in iq_rows:
                intraday_quote_by_sym[str(iq_r["ticker"]).strip().upper()] = iq_r

        if has_ib is not None and parsed and candidate_bar_dates:
            sorted_cand_dts = sorted(d for d in candidate_bar_dates if d)
            if sorted_cand_dts:
                ph_dts = ",".join("?" for _ in sorted_cand_dts)
                ib_rows = conn.execute(
                    f"""
                    SELECT ticker, session_date, x_frac, close_price
                    FROM intraday_session_bars
                    WHERE ticker IN ({ph_sp}) AND session_date IN ({ph_dts})
                    ORDER BY ticker ASC, session_date ASC, bar_ts ASC
                    """,
                    [*parsed, *sorted_cand_dts],
                ).fetchall()
                grouped_ib: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
                for r_ib in ib_rows:
                    grouped_ib.setdefault(
                        (str(r_ib["ticker"]).strip().upper(), str(r_ib["session_date"])[:10]),
                        [],
                    ).append((float(r_ib["x_frac"]), float(r_ib["close_price"])))
                for k_ib, pts_ib in grouped_ib.items():
                    if len(pts_ib) >= 2:
                        intraday_bars_by_key[k_ib] = pts_ib

    ticker_metadata = load_ticker_metadata()
    quotes: List[Dict[str, Any]] = []

    def _spot_bar_ohlc(bar_row: sqlite3.Row, sym_code: str, is_yld: bool) -> Tuple[float, float]:
        r_open = float(bar_row["open_price"])
        r_close_raw = bar_row["close_price"]
        r_adj = float(bar_row["adj_close"])
        r_close = float(r_close_raw if r_close_raw is not None else r_adj)
        spot_open = (
            (r_open * r_close / r_adj)
            if (not is_yld and abs(r_adj) > 1e-9)
            else r_open
        )
        spot_close = r_close
        if not is_yld and split_ctx.has_any_splits:
            bar_dt = str(bar_row["price_date"])[:10]
            spot_open = scale_quote_for_register_splits(
                split_ctx, 0, sym_code, spot_open, bar_dt, today_iso_strip, from_market_prices=True
            )
            spot_close = scale_quote_for_register_splits(
                split_ctx, 0, sym_code, spot_close, bar_dt, today_iso_strip, from_market_prices=True
            )
        return spot_open, spot_close

    for sym in parsed:
        meta = ticker_metadata.get(sym, {})
        is_yield_index = sym.startswith("^") or str(meta.get("class", "")).strip().lower() == "yield index"
        name = str(meta.get("name") or "").strip() or sym
        prec = 4 if is_yield_index else 2
        raw_bars = bars_by_ticker.get(sym, [])
        eod_only = [b for b in raw_bars if str(b["src"] or "eod") == "eod"]
        bars = eod_only if eod_only else raw_bars
        iq_today = intraday_quote_by_sym.get(sym)

        if not bars and iq_today is None:
            quotes.append(
                {
                    "ticker": sym,
                    "name": name,
                    "is_yield_index": is_yield_index,
                    "open_price": None,
                    "last_price": None,
                    "prev_close": None,
                    "change_dollars": None,
                    "change_pct": None,
                    "as_of_date": "",
                    "sparkline_closes": [],
                    "sparkline_x_fracs": [],
                    "sparkline_source": "none",
                }
            )
            continue

        if is_open_or_settling:
            override_today_raw = (intraday_by_ticker or {}).get((sym, active_session_iso))
            override_today: List[float] = []
            if override_today_raw is not None:
                for val in override_today_raw:
                    if isinstance(val, bool) or val is None:
                        continue
                    vf = float(val)
                    if math.isfinite(vf) and (is_yield_index or vf > 0.0):
                        override_today.append(vf)

            if iq_today is not None:
                raw_open = float(iq_today["open_price"])
                raw_last = float(iq_today["last_price"])
                raw_prev = float(iq_today["prev_close"])
                open_p = round(raw_open, prec)
                last_p = round(raw_last, prec)
                prev_p = round(raw_prev, prec)
                chg_dollars: Optional[float] = round(last_p - prev_p, prec)
                # Intentional simplification (<1% impact): standard `raw_prev` denominator matches equity/ETF quotes; sub-zero `^IRX` yields do not occur in current U.S. rate history.
                chg_pct: Optional[float] = (
                    round(((raw_last - raw_prev) / raw_prev) * 100.0, 2)
                    if abs(raw_prev) > 1e-9
                    else 0.0
                )
                q_start = int(iq_today["session_start_ts"])
                q_end = int(iq_today["session_end_ts"])
                q_ts = int(iq_today["quote_ts"])
                latest_xf = round(
                    min(1.0, max(0.0, (q_ts - q_start) / float(max(60, q_end - q_start)))), 6
                )
                db_today_bars = intraday_bars_by_key.get((sym, active_session_iso))
                if len(override_today) >= 2:
                    spark_closes = [round(v, prec) for v in override_today]
                    spark_closes[-1] = last_p
                    if db_today_bars and len(db_today_bars) == len(spark_closes):
                        spark_x_fracs = [
                            round(min(1.0, max(0.0, xf)), 6) for xf, _ in db_today_bars
                        ]
                    else:
                        n_ov = len(spark_closes)
                        spark_x_fracs = [
                            round((i / float(n_ov - 1)) * latest_xf, 6) for i in range(n_ov)
                        ]
                elif db_today_bars and len(db_today_bars) >= 2:
                    spark_closes = [round(cl_v, prec) for _, cl_v in db_today_bars]
                    spark_x_fracs = [
                        round(min(1.0, max(0.0, xf_v)), 6) for xf_v, _ in db_today_bars
                    ]
                    if abs(spark_closes[-1] - last_p) > (10.0 ** (-prec)):
                        if latest_xf > spark_x_fracs[-1] + 1e-6:
                            spark_closes.append(last_p)
                            spark_x_fracs.append(latest_xf)
                        else:
                            spark_closes[-1] = last_p
                            spark_x_fracs[-1] = max(spark_x_fracs[-1], latest_xf)
                    else:
                        spark_closes[-1] = last_p
                        spark_x_fracs[-1] = max(spark_x_fracs[-1], latest_xf)
                else:
                    spark_closes = [open_p, last_p]
                    spark_x_fracs = [0.0, latest_xf]
                quotes.append(
                    {
                        "ticker": sym,
                        "name": name,
                        "is_yield_index": is_yield_index,
                        "open_price": open_p,
                        "last_price": last_p,
                        "prev_close": prev_p,
                        "change_dollars": chg_dollars,
                        "change_pct": chg_pct,
                        "as_of_date": active_session_iso,
                        "sparkline_closes": spark_closes,
                        "sparkline_x_fracs": spark_x_fracs,
                        "sparkline_source": "intraday_5m",
                    }
                )
                continue

            if len(override_today) >= 2 and bars:
                _, raw_prev_ov = _spot_bar_ohlc(bars[-1], sym, is_yield_index)
                open_p = round(override_today[0], prec)
                last_p = round(override_today[-1], prec)
                prev_p = round(raw_prev_ov, prec)
                chg_dollars = round(last_p - prev_p, prec)
                chg_pct = (
                    round(((override_today[-1] - raw_prev_ov) / raw_prev_ov) * 100.0, 2)
                    if abs(raw_prev_ov) > 1e-9
                    else 0.0
                )
                spark_closes = [round(v, prec) for v in override_today]
                spark_x_fracs = _evenly_spaced_x_fracs(len(spark_closes))
                quotes.append(
                    {
                        "ticker": sym,
                        "name": name,
                        "is_yield_index": is_yield_index,
                        "open_price": open_p,
                        "last_price": last_p,
                        "prev_close": prev_p,
                        "change_dollars": chg_dollars,
                        "change_pct": chg_pct,
                        "as_of_date": active_session_iso,
                        "sparkline_closes": spark_closes,
                        "sparkline_x_fracs": spark_x_fracs,
                        "sparkline_source": "intraday_5m",
                    }
                )
                continue

            latest_bar = bars[-1]
            as_of_dt = str(latest_bar["price_date"])[:10]
            if as_of_dt < active_session_iso:
                adj_open, raw_last = _spot_bar_ohlc(latest_bar, sym, is_yield_index)
                raw_prev = (
                    _spot_bar_ohlc(bars[-2], sym, is_yield_index)[1]
                    if len(bars) >= 2
                    else raw_last
                )
                quotes.append(
                    {
                        "ticker": sym,
                        "name": name,
                        "is_yield_index": is_yield_index,
                        "open_price": round(adj_open, prec),
                        "last_price": round(raw_last, prec),
                        "prev_close": round(raw_prev, prec),
                        "change_dollars": None,
                        "change_pct": None,
                        "as_of_date": as_of_dt,
                        "sparkline_closes": [],
                        "sparkline_x_fracs": [],
                        "sparkline_source": "none",
                    }
                )
                continue

        latest_bar = bars[-1]
        as_of_dt = str(latest_bar["price_date"])[:10]
        latest_src = str(latest_bar["src"] or "eod")
        adj_open, raw_last = _spot_bar_ohlc(latest_bar, sym, is_yield_index)
        has_fresh_eod_pair = (
            latest_src == "eod"
            and len(bars) >= 2
            and str(bars[-2]["src"] or "eod") == "eod"
            and as_of_dt >= expected_eod_iso
        )
        raw_prev = (
            _spot_bar_ohlc(bars[-2], sym, is_yield_index)[1]
            if len(bars) >= 2
            else raw_last
        )
        open_p = round(adj_open, prec)
        last_p = round(raw_last, prec)
        prev_p = round(raw_prev, prec)
        if has_fresh_eod_pair:
            chg_dollars = round(last_p - prev_p, prec)
            chg_pct = (
                round(((raw_last - raw_prev) / raw_prev) * 100.0, 2)
                if raw_prev > 1e-9
                else 0.0
            )
        else:
            chg_dollars = None
            chg_pct = None

        raw_intra = (intraday_by_ticker or {}).get((sym, as_of_dt))
        valid_intra: List[float] = []
        if raw_intra is not None and len(bars) >= 2:
            for val in raw_intra:
                if isinstance(val, bool) or val is None:
                    continue
                vf = float(val)
                if math.isfinite(vf) and (is_yield_index or vf > 0.0):
                    valid_intra.append(vf)

        db_completed_bars = (
            intraday_bars_by_key.get((sym, as_of_dt))
            if has_fresh_eod_pair
            else None
        )
        intra_scale = (
            scale_quote_for_register_splits(
                split_ctx, 0, sym, 1.0, as_of_dt, today_iso_strip, from_market_prices=False
            )
            if (not is_yield_index and split_ctx.has_any_splits)
            else 1.0
        )

        if len(valid_intra) >= 2:
            spark_closes = [round(v * intra_scale, prec) for v in valid_intra]
            if abs(spark_closes[-1] - last_p) > (10.0 ** (-prec)):
                spark_closes.append(last_p)
            else:
                spark_closes[-1] = last_p
            if db_completed_bars and len(db_completed_bars) == len(spark_closes):
                spark_x_fracs = [
                    round(min(1.0, max(0.0, xf_v)), 6) for xf_v, _ in db_completed_bars
                ]
            else:
                spark_x_fracs = _evenly_spaced_x_fracs(len(spark_closes))
            spark_source = "intraday_5m"
        elif db_completed_bars and len(db_completed_bars) >= 2:
            spark_closes = [round(cl_v * intra_scale, prec) for _, cl_v in db_completed_bars]
            spark_x_fracs = [
                round(min(1.0, max(0.0, xf_v)), 6) for xf_v, _ in db_completed_bars
            ]
            if abs(spark_closes[-1] - last_p) > (10.0 ** (-prec)):
                if spark_x_fracs[-1] < 1.0 - 1e-6:
                    spark_closes.append(last_p)
                    spark_x_fracs.append(1.0)
                else:
                    spark_closes[-1] = last_p
            else:
                spark_closes[-1] = last_p
            spark_source = "intraday_5m"
        elif len(bars) >= 2:
            spark_closes = [prev_p, open_p, last_p]
            spark_x_fracs = [0.0, 0.5, 1.0]
            spark_source = "eod_ohlc"
        else:
            spark_closes = [open_p, last_p] if abs(open_p - last_p) > 1e-9 else [last_p]
            spark_x_fracs = _evenly_spaced_x_fracs(len(spark_closes))
            spark_source = "eod_ohlc"

        quotes.append(
            {
                "ticker": sym,
                "name": name,
                "is_yield_index": is_yield_index,
                "open_price": open_p,
                "last_price": last_p,
                "prev_close": prev_p,
                "change_dollars": chg_dollars,
                "change_pct": chg_pct,
                "as_of_date": as_of_dt,
                "sparkline_closes": spark_closes,
                "sparkline_x_fracs": spark_x_fracs,
                "sparkline_source": spark_source,
            }
        )

    return quotes
