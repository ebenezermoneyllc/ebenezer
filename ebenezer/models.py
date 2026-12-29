"""
Pydantic request, response, and trade simulation schemas for Ebenezer Money.
Supports optimistic concurrency (`expected_version`) across all mutable entities.
"""

import base64
from datetime import date
from decimal import Decimal
import math
import numbers
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Type, Union
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    field_validator,
    model_validator,
)

from ebenezer.db.connection import (
    get_active_user_timezone,
    normalize_future_state_code,
    normalize_intraday_poll_interval,
    normalize_itemized_deduction_mode,
    validate_apy_yield_decimal,
    validate_future_state_year,
    validate_optional_inherited_divisor,
    validate_optional_inherited_year,
    validate_plan_end_age_int,
    validate_strict_profile_bool_int,
)
from ebenezer.finance.date_utils import (
    user_today,
    validate_birth_year_int,
    validate_user_timezone,
)

from ebenezer.config import (
    ACCOUNT_MAX_NAME_LENGTH, CALC_DEFAULT_CHANGE_CAP_LOWER, CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT, CALC_DEFAULT_WITHDRAWAL_FLOOR, CALC_MAX_CHANGE_CAP,
    CALC_MAX_INFLATION_RATE, CALC_MAX_MC_RUNS, CALC_MAX_SLIPPAGE_RATE_PCT, CALC_MAX_STOP_LOSS,
    CALC_MAX_SWR_ADJUSTMENT, CALC_MAX_TREND_WINDOW, CALC_MAX_WITHDRAWAL_FLOOR, CALC_MIN_CHANGE_CAP,
    CALC_MIN_INFLATION_RATE, CALC_MIN_MC_RUNS, CALC_MIN_SLIPPAGE_RATE_PCT, CALC_MIN_STOP_LOSS,
    CALC_MIN_SWR_ADJUSTMENT, CALC_MIN_TREND_WINDOW, CALC_MIN_WITHDRAWAL_FLOOR,
    CAPEX_MAX_RECURRENCE_YEARS, CAPEX_MAX_YEAR, CAPEX_MIN_YEAR, DEFAULT_ASSET_LOCATION_MODE,
    DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS, DEFAULT_DEFENSIVE_SWEEP_TICKER, DEFAULT_DO_CONVERSIONS,
    DEFAULT_ENABLE_SIMPLEFIN, DEFAULT_EXTEND_SALT_CAP, DEFAULT_EXTEND_SENIOR_BONUS,
    DEFAULT_FUTURE_STATE, DEFAULT_INFLATION_RATE, DEFAULT_INTRADAY_POLL_INTERVAL,
    DEFAULT_ITEMIZED_DEDUCTION_MODE, DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT,
    DEFAULT_LOCAL_TAX_RATE_PCT, DEFAULT_MC_RUNS, DEFAULT_OPTIMIZATION_GOAL, DEFAULT_PERSON_1_AGE,
    DEFAULT_PERSON_2_AGE, DEFAULT_PLAN_END_AGE, DEFAULT_PROJECTION_DOLLARS_MODE,
    DEFAULT_RETIREMENT_PLANNING_MODE, DEFAULT_RETIREMENT_SPEND_MODE, DEFAULT_SLIPPAGE_RATE_PCT,
    DEFAULT_USER_TIMEZONE, FILING_STATUS_MARRIED_JOINT, PROFILE_MAX_ACA_BENCHMARK_PREMIUM,
    PROFILE_MAX_CONTRIB_ANNUAL, PROFILE_MAX_FUTURE_STATE_YEAR, PROFILE_MAX_HOUSEHOLD_SIZE,
    PROFILE_MAX_JOINT_PAYCHECK_SHARE_PCT, PROFILE_MAX_LOCAL_TAX_RATE_PCT,
    PROFILE_MAX_MMA_BAND_WEIGHT_PCT, PROFILE_MAX_MONETARY_ANNUAL, PROFILE_MAX_NAME_LENGTH,
    PROFILE_MAX_PENSION_END_AGE, PROFILE_MAX_PENSION_START_AGE, PROFILE_MAX_PLAN_END_AGE,
    PROFILE_MAX_PRIOR_MAGI, PROFILE_MAX_RETIREMENT_AGE, PROFILE_MAX_SS_CLAIM_AGE,
    PROFILE_MAX_STATE_TAX_RATE_PCT, PROFILE_MAX_SWR_TARGET_PCT,
    PROFILE_MAX_TRACKED_TICKERS_LENGTH, PROFILE_MIN_FUTURE_STATE_YEAR, PROFILE_MIN_HOUSEHOLD_SIZE,
    PROFILE_MIN_LOCAL_TAX_RATE_PCT, PROFILE_MIN_MMA_BAND_WEIGHT_PCT, PROFILE_MIN_PENSION_END_AGE,
    PROFILE_MIN_PENSION_START_AGE, PROFILE_MIN_PLAN_END_AGE, PROFILE_MIN_RETIREMENT_AGE,
    PROFILE_MIN_SS_CLAIM_AGE, PROFILE_MIN_STATE_TAX_RATE_PCT, PROFILE_MIN_SWR_TARGET_PCT,
    TRANSACTIONS_MAX_UPLOAD_BYTES, USER_TIMEZONE_MAX_LEN, VALID_RETURN_HAIRCUTS,
)
from ebenezer.finance.asset_location import normalize_asset_location_mode
from ebenezer.finance.decumulation_models import (
    normalize_optimization_goal,
    normalize_projection_dollars_mode,
    normalize_retirement_planning_mode,
    normalize_retirement_spend_mode,
    validate_bootstrap_threshold_months,
)
from ebenezer.finance.dp_common import (
    DP_PRECISION_HIGH,
    DP_PRECISION_STANDARD,
    normalize_dp_precision,
)
from ebenezer.finance.strategy_config import (
    normalize_defensive_sweep_ticker,
    normalize_portfolio_strategy_source,
    normalize_retirement_return_basis,
    validate_and_merge_trend_strategies,
)
from ebenezer.finance.tax_engine import resolve_effective_has_partner

# --- Trade Engine Signal & State Constants ---
SIGNAL_NONE: int = 0
SIGNAL_BUY: int = 1
SIGNAL_QUICK_BUY: int = 2

INVESTED_FULL: float = 1.0
INVESTED_NONE: float = 0.0

DEFAULT_QUICK_BUY_CONSECUTIVE_DAYS: int = 7
DEFAULT_QUICK_BUY_STOP_LOSS: float = 0.95
DEFAULT_STOP_LOSS_COOLDOWN: int = 15
DEFAULT_TREND_MA_SHORT: Optional[int] = None
DEFAULT_TREND_MA_LONG: Optional[int] = None
MODEL_MAX_MONETARY_AMOUNT: float = 100_000_000_000.0
REPORT_FILTER_TEXT_MAX_LENGTH: int = 200


class ExitReason:
    """Canonical reasons for a trade closure."""

    SIGNAL = "Signal"
    STOP = "Stop"
    MARK_TO_MARKET = "Mark-to-Market"
    INTEREST = "Interest Income"
    OPEN = "Open Trade"
    PENDING = "Pending Next-Day Open"


class TradeType:
    """Canonical trade state classifications."""

    BUY = "BUY"
    SELL = "SELL"
    COMPLETED = "COMPLETED"
    INTEREST = "INTEREST"
    OPEN = "OPEN"
    PENDING_BUY = "PENDING_BUY"
    PENDING_SELL = "PENDING_SELL"


def _reject_bool_numeric(v: Any) -> Any:
    if isinstance(v, bool) or (hasattr(v, "dtype") and getattr(v.dtype, "kind", None) == "b"):
        raise ValueError("Boolean values are not allowed for numeric fields.")
    return v


def _assert_no_non_finite_floats(value: Any, path: str = "extra") -> None:
    if isinstance(value, bool) or (hasattr(value, "dtype") and getattr(value.dtype, "kind", None) == "b"):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not allowed at {path}.")
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal is not allowed at {path}.")
    elif isinstance(value, numbers.Integral):
        return
    elif isinstance(value, numbers.Real):
        try:
            fv = float(value)
        except OverflowError as exc:
            raise ValueError(f"Non-finite number is not allowed at {path}.") from exc
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite number is not allowed at {path}.")
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_no_non_finite_floats(k, f"{path}.<key>")
            _assert_no_non_finite_floats(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple, set, frozenset)):
        for idx, item in enumerate(value):
            _assert_no_non_finite_floats(item, f"{path}[{idx}]")


FiniteFloat = Annotated[float, BeforeValidator(_reject_bool_numeric)]
StrictIntNoBool = Annotated[int, BeforeValidator(_reject_bool_numeric)]
StrictDateOrInt = Annotated[Union[date, StrictIntNoBool], BeforeValidator(_reject_bool_numeric)]


class _FiniteModel(BaseModel):
    """Base schema rejecting NaN, Inf, -Inf, and boolean coercion on numeric fields."""

    # Intentional simplification (<1% impact): default `extra="ignore"` ignores undeclared client fields while `allow_inf_nan=False` guards all declared model fields.
    model_config = ConfigDict(allow_inf_nan=False)


class StrategyParams(_FiniteModel):
    """Configuration for a single-ticker trend-following or buy-and-hold strategy."""

    strategy_id: str = "STRATEGY_EXCESS_RETURN_MMA"
    ma_short: StrictIntNoBool = 50
    ma_long: StrictIntNoBool = 200
    stop_loss: FiniteFloat = 0.90
    quick_buy_consecutive_days: StrictIntNoBool = DEFAULT_QUICK_BUY_CONSECUTIVE_DAYS
    quick_buy_stop_loss: FiniteFloat = DEFAULT_QUICK_BUY_STOP_LOSS
    stop_loss_cooldown: StrictIntNoBool = DEFAULT_STOP_LOSS_COOLDOWN
    interest_rate_ticker: str = "DGS3MO"
    short_term_tax_rate: FiniteFloat = 0.0
    long_term_tax_rate: FiniteFloat = 0.0
    slippage_rate: FiniteFloat = 0.0
    trend_ma_short: Optional[StrictIntNoBool] = DEFAULT_TREND_MA_SHORT
    trend_ma_long: Optional[StrictIntNoBool] = DEFAULT_TREND_MA_LONG


class EnsembleParams(_FiniteModel):
    """Configuration for an ensemble sub-sleeve strategy."""

    strategy_id: str
    weight: FiniteFloat = 1.0
    params: StrategyParams


class TradeLogEntry(_FiniteModel):
    """Represents a single trade or cash interest accrual period in a backtest."""

    ticker: str
    open_date: Optional[StrictDateOrInt] = None
    open_price: Optional[FiniteFloat] = None
    close_date: Optional[StrictDateOrInt] = None
    close_price: Optional[FiniteFloat] = None
    trade_type: str
    raw_gain: FiniteFloat = 1.0
    net_gain: FiniteFloat = 1.0
    tax_paid: FiniteFloat = 0.0
    duration_days: StrictIntNoBool = 0
    exit_reason: str = ExitReason.OPEN
    ensemble_weight: Optional[FiniteFloat] = None
    strategy_id: Optional[str] = None
    style: Optional[str] = None
    exit_trigger_price: Optional[FiniteFloat] = None
    exit_trigger_type: Optional[str] = None
    exit_trigger_pct: Optional[FiniteFloat] = None
    core_ticker: Optional[str] = None
    core_close_price: Optional[FiniteFloat] = None
    target_cash_sleeve: Optional[str] = None


class BacktestMetrics(_FiniteModel):
    """Aggregate performance statistics for a backtest."""

    cagr: FiniteFloat = 0.0
    max_drawdown: FiniteFloat = 0.0
    sharpe_ratio: Optional[FiniteFloat] = 0.0
    sortino_ratio: Optional[FiniteFloat] = 0.0
    volatility: Optional[FiniteFloat] = 0.0
    win_rate: FiniteFloat = 0.0
    profit_factor: Optional[FiniteFloat] = 0.0
    time_in_market: FiniteFloat = 0.0
    total_trades: StrictIntNoBool = 0
    trades_per_year: FiniteFloat = 0.0
    final_equity: FiniteFloat = 1.0


class BacktestResult(_FiniteModel):
    """Complete results of a strategy or ensemble backtest."""

    ticker: str
    category: Optional[str] = None
    style: Optional[str] = None
    strategy_id: str
    params: Union[StrategyParams, List[EnsembleParams]]
    latest_signal: FiniteFloat

    dates: List[StrictDateOrInt]
    equity_curve: List[FiniteFloat]
    signals: List[Union[StrictIntNoBool, FiniteFloat]]
    first_valid_index: StrictIntNoBool = 0
    indicators: Optional[Dict[str, List[List[FiniteFloat]]]] = None

    trades: List[TradeLogEntry]
    metrics: BacktestMetrics
    benchmark_metrics: Optional[BacktestMetrics] = None
    period_metrics: Optional[Dict[str, BacktestMetrics]] = None
    benchmark_period_metrics: Optional[Dict[str, BacktestMetrics]] = None


# --- API Request & Response Schemas ---


def _validate_non_blank_name(v: Any, field_label: str, max_len: int = 200) -> str:
    if not isinstance(v, str):
        raise ValueError(f"{field_label} must be a string.")
    clean = v.strip()
    if not clean:
        raise ValueError(f"{field_label} cannot be empty or whitespace.")
    if len(clean) > max_len:
        raise ValueError(f"{field_label} must be at most {max_len} characters.")
    return clean


class AccountCreateRequest(_FiniteModel):
    name: str = Field(..., min_length=1, max_length=ACCOUNT_MAX_NAME_LENGTH)
    account_type: str
    owner: str = "person_1"
    is_closed: bool = False
    institution: str = Field(default="", max_length=120)
    apy_yield: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=1.0)
    notes: str = Field(default="", max_length=512)
    portfolio_id: Optional[str] = Field(default=None, max_length=64)
    csv_column_mapping: Optional[Dict[str, Union[str, bool]]] = None
    is_employer_plan: bool = False
    is_deductible_mortgage: bool = False
    simplefin_account_id: Optional[str] = Field(default=None, max_length=128)
    is_inherited: bool = False
    inherited_rule: str = ""
    inherited_final_year: Optional[StrictIntNoBool] = Field(default=None, ge=1950, le=2150)
    inherited_death_year: Optional[StrictIntNoBool] = Field(default=None, ge=1950, le=2150)
    inherited_recalc_spouse: bool = False
    inherited_initial_divisor: Optional[FiniteFloat] = Field(
        default=None,
        ge=1.0,
        le=120.0,
        json_schema_extra={"x_ui_step": "0.1", "x_ui_min_decimals": 1, "x_ui_max_decimals": 1},
    )

    @field_validator("name", mode="before")
    @classmethod
    def _val_create_acct_name(cls, v: Any) -> str:
        return _validate_non_blank_name(v, "Account name", ACCOUNT_MAX_NAME_LENGTH)

    @field_validator("is_employer_plan", mode="before")
    @classmethod
    def _val_create_employer_plan(cls, v: Any) -> bool:
        if v is None:
            return False
        if not isinstance(v, bool):
            raise ValueError("is_employer_plan must be a boolean.")
        return v

    @field_validator("is_deductible_mortgage", mode="before")
    @classmethod
    def _val_create_deductible_mortgage(cls, v: Any) -> bool:
        if v is None:
            return False
        if not isinstance(v, bool):
            raise ValueError("is_deductible_mortgage must be a boolean.")
        return v

    @field_validator("simplefin_account_id", mode="before")
    @classmethod
    def _val_create_simplefin_id(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("simplefin_account_id must be a string or null.")
        clean = v.strip()
        return clean if clean else None

    @field_validator("apy_yield", mode="before")
    @classmethod
    def _val_create_apy_yield(cls, v: Any) -> float:
        return validate_apy_yield_decimal(v, "apy_yield")

    @field_validator("inherited_final_year", mode="before")
    @classmethod
    def _val_create_final_year(cls, v: Any) -> Optional[int]:
        return validate_optional_inherited_year(v, "inherited_final_year")

    @field_validator("inherited_death_year", mode="before")
    @classmethod
    def _val_create_death_year(cls, v: Any) -> Optional[int]:
        return validate_optional_inherited_year(v, "inherited_death_year")

    @field_validator("inherited_initial_divisor", mode="before")
    @classmethod
    def _val_create_initial_divisor(cls, v: Any) -> Optional[float]:
        return validate_optional_inherited_divisor(v)


class AccountUpdateRequest(_FiniteModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=ACCOUNT_MAX_NAME_LENGTH)
    account_type: Optional[str] = None
    owner: Optional[str] = None
    is_closed: Optional[bool] = None
    institution: Optional[str] = Field(default=None, max_length=120)
    apy_yield: Optional[FiniteFloat] = Field(default=None, allow_inf_nan=False, ge=0.0, le=1.0)
    notes: Optional[str] = Field(default=None, max_length=512)
    portfolio_id: Optional[str] = Field(default=None, max_length=64)
    csv_column_mapping: Optional[Dict[str, Union[str, bool]]] = None
    is_employer_plan: Optional[bool] = None
    is_deductible_mortgage: Optional[bool] = None
    simplefin_account_id: Optional[str] = Field(default=None, max_length=128)
    is_inherited: Optional[bool] = None
    inherited_rule: Optional[str] = None
    inherited_final_year: Optional[StrictIntNoBool] = Field(default=None, ge=1950, le=2150)
    inherited_death_year: Optional[StrictIntNoBool] = Field(default=None, ge=1950, le=2150)
    inherited_recalc_spouse: Optional[bool] = None
    inherited_initial_divisor: Optional[FiniteFloat] = Field(default=None, ge=1.0, le=120.0)
    expected_version: Optional[StrictIntNoBool] = None

    @field_validator("name", mode="before")
    @classmethod
    def _val_update_acct_name(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        return _validate_non_blank_name(v, "Account name", ACCOUNT_MAX_NAME_LENGTH)

    @field_validator("is_employer_plan", mode="before")
    @classmethod
    def _val_update_employer_plan(cls, v: Any) -> Optional[bool]:
        if v is None:
            return None
        if not isinstance(v, bool):
            raise ValueError("is_employer_plan must be a boolean or null.")
        return v

    @field_validator("is_deductible_mortgage", mode="before")
    @classmethod
    def _val_update_deductible_mortgage(cls, v: Any) -> Optional[bool]:
        if v is None:
            return None
        if not isinstance(v, bool):
            raise ValueError("is_deductible_mortgage must be a boolean or null.")
        return v

    @field_validator("simplefin_account_id", mode="before")
    @classmethod
    def _val_update_simplefin_id(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("simplefin_account_id must be a string or null.")
        clean = v.strip()
        return clean if clean else ""

    @field_validator("apy_yield", mode="before")
    @classmethod
    def _val_update_apy_yield(cls, v: Any) -> Optional[float]:
        return None if v is None else validate_apy_yield_decimal(v, "apy_yield")

    @field_validator("inherited_final_year", mode="before")
    @classmethod
    def _val_update_final_year(cls, v: Any) -> Optional[int]:
        return validate_optional_inherited_year(v, "inherited_final_year")

    @field_validator("inherited_death_year", mode="before")
    @classmethod
    def _val_update_death_year(cls, v: Any) -> Optional[int]:
        return validate_optional_inherited_year(v, "inherited_death_year")

    @field_validator("inherited_initial_divisor", mode="before")
    @classmethod
    def _val_update_initial_divisor(cls, v: Any) -> Optional[float]:
        return validate_optional_inherited_divisor(v)


class PortfolioCreateRequest(_FiniteModel):
    name: str = Field(..., min_length=1, max_length=80)
    clone_from_portfolio_id: Optional[str] = Field(default=None, max_length=64)
    sort_order: Optional[StrictIntNoBool] = Field(default=None, ge=0)
    account_ids: Optional[List[StrictIntNoBool]] = Field(default=None, max_length=1000)


class PortfolioUpdateRequest(_FiniteModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    sort_order: Optional[StrictIntNoBool] = Field(default=None, ge=0)
    account_ids: Optional[List[StrictIntNoBool]] = Field(default=None, max_length=1000)
    expected_version: Optional[StrictIntNoBool] = None


class ReconcilePositionTarget(_FiniteModel):
    ticker: str = Field(..., min_length=1, max_length=64)
    target_shares: FiniteFloat = Field(..., ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT)
    cost_basis_total: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT
    )
    asset_class: Optional[str] = None
    is_stock_split: bool = False


class OpeningPositionTarget(_FiniteModel):
    ticker: str = Field(..., min_length=1, max_length=64)
    shares: FiniteFloat = Field(..., ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT)
    cost_basis_total: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT
    )
    price_per_share: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT
    )
    asset_class: Optional[str] = None


class AccountOpeningSetupRequest(_FiniteModel):
    as_of_date: str = Field(..., min_length=8, max_length=32)
    opening_cash_balance: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    opening_positions: Optional[List[OpeningPositionTarget]] = None
    expected_version: Optional[StrictIntNoBool] = None


class ReconcilePairOverride(_FiniteModel):
    user_tx_id: StrictIntNoBool
    downloaded_tx_id: StrictIntNoBool


class ReconcileCategoryOverride(_FiniteModel):
    downloaded_tx_id: StrictIntNoBool
    category: str = Field(..., min_length=1, max_length=120)


class AccountReconcilePreviewRequest(_FiniteModel):
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    as_of_date: Optional[str] = None
    statement_opening_balance: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    target_cash_balance: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    target_positions: Optional[List[ReconcilePositionTarget]] = None
    insert_balance_adjustment: Optional[bool] = None
    pair_overrides: Optional[List[ReconcilePairOverride]] = None
    category_overrides: Optional[List[ReconcileCategoryOverride]] = None
    unpair_tx_ids: Optional[List[StrictIntNoBool]] = None
    keep_pending_tx_ids: Optional[List[StrictIntNoBool]] = None
    supersede_tx_ids: Optional[List[StrictIntNoBool]] = None


class AccountReconcileRequest(_FiniteModel):
    target_cash_balance: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    target_positions: Optional[List[ReconcilePositionTarget]] = None
    as_of_date: Optional[str] = None
    use_opening_date: bool = True
    mark_existing_reconciled: bool = True
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    statement_opening_balance: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    insert_balance_adjustment: Optional[bool] = None
    pair_overrides: Optional[List[ReconcilePairOverride]] = None
    category_overrides: Optional[List[ReconcileCategoryOverride]] = None
    unpair_tx_ids: Optional[List[StrictIntNoBool]] = None
    keep_pending_tx_ids: Optional[List[StrictIntNoBool]] = None
    supersede_tx_ids: Optional[List[StrictIntNoBool]] = None
    expected_version: Optional[StrictIntNoBool] = None


class TransactionRestoreRequest(_FiniteModel):
    expected_version: Optional[StrictIntNoBool] = None


class TransactionSplitItem(_FiniteModel):
    amount: FiniteFloat = Field(..., ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT)
    category: str = "essential"
    memo: str = Field(default="", max_length=512)
    transfer_account_id: Optional[StrictIntNoBool] = None


class TransactionCapexLinkSpec(_FiniteModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    enabled: bool = True
    name: Optional[str] = Field(default=None, max_length=120)
    recurrence_years: StrictIntNoBool = Field(default=0, ge=0, le=CAPEX_MAX_RECURRENCE_YEARS)
    ongoing_annual_spend_delta: FiniteFloat = Field(
        default=0.0, ge=-PROFILE_MAX_PRIOR_MAGI, le=PROFILE_MAX_PRIOR_MAGI
    )
    end_year: Optional[StrictIntNoBool] = Field(
        default=None, ge=CAPEX_MIN_YEAR, le=CAPEX_MAX_YEAR
    )
    max_cycles: Optional[StrictIntNoBool] = Field(
        default=None, ge=1, le=CAPEX_MAX_RECURRENCE_YEARS
    )
    funding_account_id: Optional[StrictIntNoBool] = Field(default=None, ge=1)
    notes: Optional[str] = Field(default=None, max_length=512)


class TransactionCreateRequest(_FiniteModel):
    account_id: StrictIntNoBool
    posted_date: str
    tx_type: Optional[str] = None
    payee: str = Field(default="", max_length=200)
    amount: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    category: str = "essential"
    ticker: str = Field(default="", max_length=64)
    asset_class: Optional[str] = None
    shares_delta: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    price_per_share: FiniteFloat = Field(default=0.0, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT)
    fee: FiniteFloat = Field(default=0.0, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT)
    cost_basis_delta: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT
    )
    transfer_account_id: Optional[StrictIntNoBool] = None
    reconciled: bool = False
    memo: str = Field(default="", max_length=512)
    external_id: Optional[str] = None
    recurrence_years: StrictIntNoBool = Field(default=0, ge=0, le=CAPEX_MAX_RECURRENCE_YEARS)
    capex_link: Optional[TransactionCapexLinkSpec] = None
    splits: Optional[List[TransactionSplitItem]] = None


class TransactionUpdateRequest(_FiniteModel):
    account_id: Optional[StrictIntNoBool] = None
    posted_date: Optional[str] = None
    tx_type: Optional[str] = None
    payee: Optional[str] = Field(default=None, max_length=200)
    amount: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    category: Optional[str] = None
    ticker: Optional[str] = Field(default=None, max_length=64)
    asset_class: Optional[str] = None
    shares_delta: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    price_per_share: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT
    )
    fee: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT)
    cost_basis_delta: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=MODEL_MAX_MONETARY_AMOUNT
    )
    transfer_account_id: Optional[StrictIntNoBool] = None
    reconciled: Optional[bool] = None
    memo: Optional[str] = Field(default=None, max_length=TRANSACTIONS_MAX_UPLOAD_BYTES)
    capex_link: Optional[TransactionCapexLinkSpec] = None
    splits: Optional[List[TransactionSplitItem]] = None
    expected_version: Optional[StrictIntNoBool] = None


def _validate_positive_int_id_list(v: Any, field_label: str) -> List[int]:
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        raise ValueError(f"{field_label} must be a non-empty list of positive integer IDs.")
    if len(v) > 5000:
        raise ValueError(f"{field_label} cannot exceed 5,000 IDs per request.")
    out: List[int] = []
    for raw in v:
        if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
            raise ValueError(f"{field_label} items must be positive integers.")
        iv = int(raw)
        if iv <= 0:
            raise ValueError(f"{field_label} items must be >= 1.")
        out.append(iv)
    return out


class TransactionBulkUpdateRequest(_FiniteModel):
    transaction_ids: List[StrictIntNoBool] = Field(..., min_length=1, max_length=5000)
    category: str = Field(..., min_length=1, max_length=80)
    expected_versions: Optional[Dict[int, StrictIntNoBool]] = None

    @field_validator("transaction_ids", mode="before")
    @classmethod
    def _check_tx_ids(cls, v: Any) -> List[int]:
        return _validate_positive_int_id_list(v, "transaction_ids")


class TransactionBulkDeleteRequest(_FiniteModel):
    transaction_ids: List[StrictIntNoBool] = Field(..., min_length=1, max_length=5000)
    expected_versions: Optional[Dict[int, StrictIntNoBool]] = None

    @field_validator("transaction_ids", mode="before")
    @classmethod
    def _check_tx_ids(cls, v: Any) -> List[int]:
        return _validate_positive_int_id_list(v, "transaction_ids")


class PayeeRuleUpsertRequest(_FiniteModel):
    match_pattern: str = Field(..., min_length=1, max_length=160)
    category: str = Field(..., min_length=1, max_length=80)
    normalized_payee: str = Field(default="", max_length=160)
    match_mode: Literal["exact", "contains"] = "contains"
    source: Literal["learned", "manual"] = "manual"
    expected_version: Optional[StrictIntNoBool] = None


class PayeeRuleUpdateRequest(_FiniteModel):
    match_pattern: Optional[str] = Field(default=None, min_length=1, max_length=160)
    category: Optional[str] = Field(default=None, min_length=1, max_length=80)
    normalized_payee: Optional[str] = Field(default=None, max_length=160)
    match_mode: Optional[Literal["exact", "contains"]] = None
    source: Optional[Literal["learned", "manual"]] = None
    expected_version: Optional[StrictIntNoBool] = None

    @field_validator("expected_version", mode="before")
    @classmethod
    def _check_expected_version(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, numbers.Integral):
            raise ValueError("expected_version must be an integer.")
        return int(v)


class PayeeRuleApplyRequest(_FiniteModel):
    rule_id: Optional[StrictIntNoBool] = Field(default=None, ge=1)
    only_uncategorized: bool = False

    @field_validator("rule_id", mode="before")
    @classmethod
    def _check_rule_id(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, numbers.Integral):
            raise ValueError("rule_id must be a positive integer.")
        iv = int(v)
        if iv < 1:
            raise ValueError("rule_id must be >= 1.")
        return iv


class CapExItemCreateRequest(_FiniteModel):
    name: str = Field(..., min_length=1, max_length=120)
    origin_type: str = "planned_future"
    funding_source: Literal["standard", "qcd"] = "standard"
    owner: Literal["person_1", "person_2"] = "person_1"
    funding_account_id: Optional[StrictIntNoBool] = Field(default=None, ge=1)
    cost: FiniteFloat = Field(..., ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT)
    start_year: Optional[StrictIntNoBool] = Field(
        default=None, ge=CAPEX_MIN_YEAR, le=CAPEX_MAX_YEAR
    )
    target_date: Optional[str] = None
    created_date: Optional[str] = None
    recurrence_years: StrictIntNoBool = Field(default=0, ge=0, le=CAPEX_MAX_RECURRENCE_YEARS)
    ongoing_annual_spend_delta: FiniteFloat = Field(
        default=0.0, ge=-PROFILE_MAX_PRIOR_MAGI, le=PROFILE_MAX_PRIOR_MAGI
    )
    end_year: Optional[StrictIntNoBool] = Field(
        default=None, ge=CAPEX_MIN_YEAR, le=CAPEX_MAX_YEAR
    )
    max_cycles: Optional[StrictIntNoBool] = Field(
        default=None, ge=1, le=CAPEX_MAX_RECURRENCE_YEARS
    )
    linked_transaction_id: Optional[StrictIntNoBool] = None
    is_retired: bool = False
    notes: str = Field(default="", max_length=512)

    @field_validator("name", mode="before")
    @classmethod
    def _val_create_capex_name(cls, v: Any) -> str:
        return _validate_non_blank_name(v, "Big Purchase name", 120)

    @model_validator(mode="after")
    def _val_create_capex_years(self) -> "CapExItemCreateRequest":
        if self.start_year is not None and self.end_year is not None and self.end_year < self.start_year:
            raise ValueError(
                f"end_year ({self.end_year}) must be at least start_year ({self.start_year})."
            )
        return self


class CapExItemUpdateRequest(_FiniteModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    origin_type: Optional[str] = None
    funding_source: Optional[Literal["standard", "qcd"]] = None
    owner: Optional[Literal["person_1", "person_2"]] = None
    funding_account_id: Optional[StrictIntNoBool] = Field(default=None, ge=1)
    cost: Optional[FiniteFloat] = Field(
        default=None, ge=-MODEL_MAX_MONETARY_AMOUNT, le=MODEL_MAX_MONETARY_AMOUNT
    )
    start_year: Optional[StrictIntNoBool] = Field(
        default=None, ge=CAPEX_MIN_YEAR, le=CAPEX_MAX_YEAR
    )
    target_date: Optional[str] = None
    created_date: Optional[str] = None
    recurrence_years: Optional[StrictIntNoBool] = Field(
        default=None, ge=0, le=CAPEX_MAX_RECURRENCE_YEARS
    )
    ongoing_annual_spend_delta: Optional[FiniteFloat] = Field(
        default=None, ge=-PROFILE_MAX_PRIOR_MAGI, le=PROFILE_MAX_PRIOR_MAGI
    )
    end_year: Optional[StrictIntNoBool] = Field(
        default=None, ge=CAPEX_MIN_YEAR, le=CAPEX_MAX_YEAR
    )
    max_cycles: Optional[StrictIntNoBool] = Field(
        default=None, ge=1, le=CAPEX_MAX_RECURRENCE_YEARS
    )
    is_retired: Optional[bool] = None
    notes: Optional[str] = Field(default=None, max_length=512)
    expected_version: Optional[StrictIntNoBool] = None

    @field_validator("name", mode="before")
    @classmethod
    def _val_update_capex_name(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        return _validate_non_blank_name(v, "Big Purchase name", 120)

    @model_validator(mode="after")
    def _val_update_capex_years(self) -> "CapExItemUpdateRequest":
        if self.start_year is not None and self.end_year is not None and self.end_year < self.start_year:
            raise ValueError(
                f"end_year ({self.end_year}) must be at least start_year ({self.start_year})."
            )
        return self


class CapExItemCompleteRequest(_FiniteModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    linked_transaction_id: Optional[StrictIntNoBool] = Field(default=None, ge=1)
    completed_date: Optional[str] = None
    expected_version: Optional[StrictIntNoBool] = None


def _reject_non_real_guardrail_input(v: Any) -> float:
    if v is None or isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError("Must be a finite number (booleans, strings, and null are not allowed).")
    val = float(v)
    if not math.isfinite(val):
        raise ValueError("Must be a finite number.")
    return val


def _validate_optional_plan_end_age(v: Any) -> Optional[int]:
    return None if v is None else validate_plan_end_age_int(v, "Plan end age")


def _validate_optional_profile_bool(v: Any, col_label: str) -> Optional[bool]:
    return None if v is None else bool(validate_strict_profile_bool_int(v, col_label))


def _validate_optional_birth_year_int(v: Any, *, enforce_range: bool = False) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError(
            "Birth year must be an integer (booleans, strings, and null are not allowed)."
        )
    val_f = float(v)
    if not math.isfinite(val_f) or not val_f.is_integer():
        raise ValueError(f"Birth year ({v!r}) must be an integer.")
    yr = int(val_f)
    if enforce_range and not (1900 <= yr <= 2100):
        raise ValueError(f"Birth year ({yr}) must be between 1900 and 2100.")
    return yr


class _UserProfileValidatorsMixin:
    """Shared Pydantic field validators across `UserProfileUpdateRequest` and `UserProfileResponse`."""

    @field_validator("plan_end_age", "spouse_plan_end_age", mode="before")
    @classmethod
    def _validate_plan_end_age_fields(cls, v: Any) -> Optional[int]:
        return _validate_optional_plan_end_age(v)

    @field_validator("pension_has_cola", "spouse_pension_has_cola", mode="before")
    @classmethod
    def _validate_pension_cola_bool_fields(cls, v: Any) -> Optional[bool]:
        return _validate_optional_profile_bool(v, "Pension COLA flag")

    @field_validator("user_timezone", mode="before")
    @classmethod
    def _validate_user_timezone_field(cls, v: Any) -> Optional[str]:
        return None if v is None else validate_user_timezone(v)

    @field_validator("projection_dollars_mode", mode="before")
    @classmethod
    def _validate_projection_dollars_mode(cls, v: Any) -> Optional[str]:
        return None if v is None else normalize_projection_dollars_mode(v, strict=True)

    @field_validator("retirement_planning_mode", mode="before")
    @classmethod
    def _validate_retirement_planning_mode_field(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            raise ValueError("retirement_planning_mode cannot be empty.")
        return normalize_retirement_planning_mode(v, strict=True)

    @field_validator("retirement_spend_mode", mode="before")
    @classmethod
    def _validate_retirement_spend_mode_field(cls, v: Any) -> Optional[str]:
        return None if v is None else normalize_retirement_spend_mode(v, strict=True)

    @field_validator("defensive_sweep_ticker", mode="before")
    @classmethod
    def _validate_defensive_sweep_ticker_field(cls, v: Any) -> Optional[str]:
        return None if v is None else normalize_defensive_sweep_ticker(v, strict=True)


class UserProfileUpdateRequest(_UserProfileValidatorsMixin, _FiniteModel):
    # Person 1
    person_1_name: Optional[str] = Field(default=None, min_length=1, max_length=PROFILE_MAX_NAME_LENGTH)
    retirement_age: Optional[StrictIntNoBool] = Field(
        default=None, ge=PROFILE_MIN_RETIREMENT_AGE, le=PROFILE_MAX_RETIREMENT_AGE
    )
    plan_end_age: Optional[StrictIntNoBool] = Field(
        default=None, ge=PROFILE_MIN_PLAN_END_AGE, le=PROFILE_MAX_PLAN_END_AGE
    )
    birth_year: Optional[StrictIntNoBool] = Field(default=None, ge=CAPEX_MIN_YEAR, le=2100)
    is_retired: Optional[bool] = None
    onboarding_completed: Optional[bool] = None
    ss_annual_fra: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL)
    ss_claim_age: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_SS_CLAIM_AGE, le=PROFILE_MAX_SS_CLAIM_AGE)
    pension_annual: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL)
    pension_start_age: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_PENSION_START_AGE, le=PROFILE_MAX_PENSION_START_AGE)
    pension_end_age: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_PENSION_END_AGE, le=PROFILE_MAX_PENSION_END_AGE)
    pension_has_cola: Optional[bool] = None
    # Person 2 (Spouse / Partner)
    has_partner: Optional[bool] = None
    person_2_name: Optional[str] = Field(default=None, min_length=1, max_length=PROFILE_MAX_NAME_LENGTH)
    spouse_birth_year: Optional[StrictIntNoBool] = Field(default=None, ge=CAPEX_MIN_YEAR, le=2100)
    spouse_retirement_age: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_RETIREMENT_AGE, le=PROFILE_MAX_RETIREMENT_AGE)
    spouse_plan_end_age: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_PLAN_END_AGE, le=PROFILE_MAX_PLAN_END_AGE)
    spouse_is_retired: Optional[bool] = None
    spouse_ss_annual_fra: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL)
    spouse_ss_claim_age: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_SS_CLAIM_AGE, le=PROFILE_MAX_SS_CLAIM_AGE)
    spouse_pension_annual: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL)
    spouse_pension_start_age: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_PENSION_START_AGE, le=PROFILE_MAX_PENSION_START_AGE)
    spouse_pension_end_age: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_PENSION_END_AGE, le=PROFILE_MAX_PENSION_END_AGE)
    spouse_pension_has_cola: Optional[bool] = None
    joint_paycheck_p1_share_pct: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_JOINT_PAYCHECK_SHARE_PCT
    )
    # In Retirement Spending & Pre-History Starting Estimates
    retirement_planning_mode: Optional[Literal["fixed_both", "solve_age", "solve_spend"]] = None
    retirement_spend_mode: Optional[Literal["match_current", "planned_budget"]] = None
    planned_retirement_spend: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    bootstrap_threshold_months: Optional[Literal[0, 3, 6, 12]] = None
    starting_net_pay_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    starting_trad_contrib_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_CONTRIB_ANNUAL
    )
    starting_roth_hsa_contrib_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_CONTRIB_ANNUAL
    )
    starting_spending_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    starting_property_tax_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    starting_mortgage_interest_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    starting_charitable_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    starting_medical_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    override_property_tax_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    override_mortgage_interest_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    override_charitable_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    override_medical_annual: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    # Shared Tax, Healthcare, Policy & Stage Controls
    stage_override: Optional[StrictIntNoBool] = Field(default=None, ge=0, le=5)
    last_seen_auto_stage: Optional[StrictIntNoBool] = Field(default=None, ge=0, le=5)
    filing_status: Optional[str] = None
    household_size: Optional[StrictIntNoBool] = Field(default=None, ge=PROFILE_MIN_HOUSEHOLD_SIZE, le=PROFILE_MAX_HOUSEHOLD_SIZE)
    state: Optional[str] = None
    state_tax_rate: Optional[FiniteFloat] = Field(default=None, ge=PROFILE_MIN_STATE_TAX_RATE_PCT, le=PROFILE_MAX_STATE_TAX_RATE_PCT)
    local_tax_rate: Optional[FiniteFloat] = Field(
        default=None,
        allow_inf_nan=False,
        ge=PROFILE_MIN_LOCAL_TAX_RATE_PCT,
        le=PROFILE_MAX_LOCAL_TAX_RATE_PCT,
    )
    future_state: Optional[str] = Field(default=None, max_length=2)
    future_state_year: Optional[StrictIntNoBool] = Field(
        default=None,
        ge=PROFILE_MIN_FUTURE_STATE_YEAR,
        le=PROFILE_MAX_FUTURE_STATE_YEAR,
    )
    extend_salt_cap: Optional[bool] = None
    asset_location_mode: Optional[Literal["tax_efficient", "uniform"]] = None
    itemized_deduction_mode: Optional[Literal["from_register", "custom_override"]] = None
    swr_target_pct: Optional[FiniteFloat] = Field(
        default=None,
        ge=PROFILE_MIN_SWR_TARGET_PCT,
        le=PROFILE_MAX_SWR_TARGET_PCT,
        json_schema_extra={"x_ui_step": "any", "x_ui_max_decimals": 1},
    )
    aca_benchmark_premium: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=PROFILE_MAX_ACA_BENCHMARK_PREMIUM)
    prior_2yr_magi: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=PROFILE_MAX_PRIOR_MAGI)
    prior_1yr_magi: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=PROFILE_MAX_PRIOR_MAGI)
    legacy_tax_rate: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=1.0)
    optimization_goal: Optional[str] = Field(default=None, max_length=32)
    enable_sepp: Optional[bool] = None
    do_conversions: Optional[bool] = None
    extend_senior_bonus: Optional[bool] = None
    inflation_rate: Optional[FiniteFloat] = Field(
        default=None,
        allow_inf_nan=False,
        ge=CALC_MIN_INFLATION_RATE,
        le=CALC_MAX_INFLATION_RATE,
        json_schema_extra={"x_ui_step": "0.1", "x_ui_min_decimals": 1, "x_ui_max_decimals": 1},
    )
    projection_dollars_mode: Optional[Literal["real", "nominal"]] = None
    spending_policy: Optional[str] = None
    swr_adjustment: Optional[FiniteFloat] = Field(
        default=None,
        allow_inf_nan=False,
        ge=CALC_MIN_SWR_ADJUSTMENT,
        le=CALC_MAX_SWR_ADJUSTMENT,
    )
    change_cap_upper: Optional[FiniteFloat] = Field(
        default=None,
        allow_inf_nan=False,
        ge=CALC_MIN_CHANGE_CAP,
        le=CALC_MAX_CHANGE_CAP,
    )
    change_cap_lower: Optional[FiniteFloat] = Field(
        default=None,
        allow_inf_nan=False,
        ge=CALC_MIN_CHANGE_CAP,
        le=CALC_MAX_CHANGE_CAP,
    )
    withdrawal_floor: Optional[FiniteFloat] = Field(
        default=None,
        allow_inf_nan=False,
        ge=CALC_MIN_WITHDRAWAL_FLOOR,
        le=CALC_MAX_WITHDRAWAL_FLOOR,
    )
    mc_runs: Optional[StrictIntNoBool] = Field(
        default=None,
        ge=CALC_MIN_MC_RUNS,
        le=CALC_MAX_MC_RUNS,
    )
    slippage_rate_pct: Optional[FiniteFloat] = Field(
        default=None,
        allow_inf_nan=False,
        ge=CALC_MIN_SLIPPAGE_RATE_PCT,
        le=CALC_MAX_SLIPPAGE_RATE_PCT,
        json_schema_extra={"x_ui_step": "0.01", "x_ui_max_decimals": 1},
    )
    trend_strategy_overrides: Optional[Dict[str, Any]] = None
    return_haircut: Optional[str] = None
    retirement_return_basis: Optional[str] = Field(default=None, max_length=96)
    trend_rule: Optional[str] = None
    defensive_sweep_ticker: Optional[str] = Field(default=None, max_length=16)
    market_poll_interval: Optional[str] = None
    intraday_poll_interval: Optional[Literal["15m", "1h", "Manual"]] = None
    projection_poll_interval: Optional[str] = None
    daily_update_time: Optional[str] = Field(default=None, max_length=8)
    user_timezone: Optional[str] = Field(default=None, max_length=USER_TIMEZONE_MAX_LEN)
    enable_simplefin: Optional[bool] = None
    tracked_market_tickers: Optional[str] = Field(
        default=None, max_length=PROFILE_MAX_TRACKED_TICKERS_LENGTH
    )
    gdrive_sync_path: Optional[str] = None
    simplefin_access_url: Optional[str] = None
    expected_version: Optional[StrictIntNoBool] = None

    @field_validator("person_1_name", "person_2_name", mode="before")
    @classmethod
    def _validate_person_name_fields(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        return _validate_non_blank_name(v, "Person name", PROFILE_MAX_NAME_LENGTH)

    @field_validator("birth_year", "spouse_birth_year", mode="before")
    @classmethod
    def _validate_birth_year_fields(cls, v: Any) -> Optional[int]:
        return _validate_optional_birth_year_int(v, enforce_range=False)

    @field_validator("optimization_goal", mode="before")
    @classmethod
    def _validate_optimization_goal(cls, v: Any) -> str:
        return normalize_optimization_goal(v, strict=True)

    @field_validator(
        "swr_adjustment",
        "change_cap_upper",
        "change_cap_lower",
        "withdrawal_floor",
        "slippage_rate_pct",
        mode="before",
    )
    @classmethod
    def _validate_guardrail_fields(cls, v: Any) -> float:
        return _reject_non_real_guardrail_input(v)

    @field_validator("mc_runs", mode="before")
    @classmethod
    def _validate_mc_runs_field(cls, v: Any) -> int:
        val = _reject_non_real_guardrail_input(v)
        if not val.is_integer():
            raise ValueError("mc_runs must be an integer.")
        return int(val)

    @field_validator("trend_strategy_overrides", mode="before")
    @classmethod
    def _validate_trend_overrides_field(cls, v: Any) -> Dict[str, Any]:
        if v is None:
            raise ValueError("trend_strategy_overrides cannot be null.")
        clean_ovr, _ = validate_and_merge_trend_strategies(v, strict=True)
        _assert_no_non_finite_floats(clean_ovr, "trend_strategy_overrides")
        return clean_ovr

    @field_validator("bootstrap_threshold_months", mode="before")
    @classmethod
    def _validate_bootstrap_threshold_field(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        return validate_bootstrap_threshold_months(v, strict=True)

    @field_validator(
        "planned_retirement_spend",
        "starting_net_pay_annual",
        "starting_trad_contrib_annual",
        "starting_roth_hsa_contrib_annual",
        "starting_spending_annual",
        "starting_property_tax_annual",
        "starting_mortgage_interest_annual",
        "starting_charitable_annual",
        "starting_medical_annual",
        "override_property_tax_annual",
        "override_mortgage_interest_annual",
        "override_charitable_annual",
        "override_medical_annual",
        "joint_paycheck_p1_share_pct",
        "local_tax_rate",
        mode="before",
    )
    @classmethod
    def _validate_cashflow_float_fields(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        return _reject_non_real_guardrail_input(v)

    @field_validator("future_state", mode="before")
    @classmethod
    def _validate_future_state_field(cls, v: Any) -> Optional[str]:
        return None if v is None else normalize_future_state_code(v, strict=True)

    @field_validator("future_state_year", mode="before")
    @classmethod
    def _validate_future_state_year_field(cls, v: Any) -> Optional[int]:
        return validate_future_state_year(v)

    @field_validator("extend_salt_cap", mode="before")
    @classmethod
    def _validate_extend_salt_cap_field(cls, v: Any) -> Optional[bool]:
        return _validate_optional_profile_bool(v, "extend_salt_cap")

    @field_validator("asset_location_mode", mode="before")
    @classmethod
    def _validate_asset_location_mode_field(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        return normalize_asset_location_mode(v, strict=True)

    @field_validator("itemized_deduction_mode", mode="before")
    @classmethod
    def _validate_itemized_deduction_mode_field(cls, v: Any) -> Optional[str]:
        return None if v is None else normalize_itemized_deduction_mode(v, strict=True)

    @field_validator("onboarding_completed", mode="before")
    @classmethod
    def _validate_onboarding_completed_field(cls, v: Any) -> Optional[bool]:
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        raise ValueError("onboarding_completed must be a boolean.")

    @field_validator("intraday_poll_interval", mode="before")
    @classmethod
    def _validate_intraday_poll_interval_field(cls, v: Any) -> Optional[str]:
        return None if v is None else normalize_intraday_poll_interval(v, strict=True)

    @model_validator(mode="after")
    def _validate_explicit_cross_field_bounds(self) -> "UserProfileUpdateRequest":
        if "user_timezone" in self.model_fields_set and self.user_timezone is None:
            raise ValueError("user_timezone cannot be null.")
        if (
            "retirement_planning_mode" in self.model_fields_set
            and self.retirement_planning_mode is None
        ):
            raise ValueError("retirement_planning_mode cannot be null.")
        if (
            "asset_location_mode" in self.model_fields_set
            and self.asset_location_mode is None
        ):
            raise ValueError("asset_location_mode cannot be null.")
        if (
            "itemized_deduction_mode" in self.model_fields_set
            and self.itemized_deduction_mode is None
        ):
            raise ValueError("itemized_deduction_mode cannot be null.")
        eff_tz = self.user_timezone or get_active_user_timezone()
        curr_yr = user_today(eff_tz).year
        if self.birth_year is not None:
            validate_birth_year_int(self.birth_year, "Birth year", curr_yr)
        if self.spouse_birth_year is not None:
            validate_birth_year_int(self.spouse_birth_year, "Birth year", curr_yr)
        if self.birth_year is not None and self.plan_end_age is not None:
            curr_age = curr_yr - int(self.birth_year)
            if curr_age < PROFILE_MAX_PLAN_END_AGE and int(self.plan_end_age) <= curr_age:
                raise ValueError(
                    f"plan_end_age ({self.plan_end_age}) must be strictly greater than current age ({curr_age})."
                )
        if self.pension_start_age is not None and self.pension_end_age is not None:
            if int(self.pension_end_age) < int(self.pension_start_age):
                raise ValueError(
                    f"pension_end_age ({self.pension_end_age}) must be >= pension_start_age ({self.pension_start_age})."
                )
        eff_has_partner = resolve_effective_has_partner(
            self.filing_status or FILING_STATUS_MARRIED_JOINT,
            True if self.has_partner is None else self.has_partner,
        )
        if eff_has_partner:
            if self.spouse_birth_year is not None and self.spouse_plan_end_age is not None:
                sp_age = curr_yr - int(self.spouse_birth_year)
                if sp_age < PROFILE_MAX_PLAN_END_AGE and int(self.spouse_plan_end_age) <= sp_age:
                    raise ValueError(
                        f"spouse_plan_end_age ({self.spouse_plan_end_age}) must be strictly greater than spouse age ({sp_age})."
                    )
            if self.spouse_pension_start_age is not None and self.spouse_pension_end_age is not None:
                if int(self.spouse_pension_end_age) < int(self.spouse_pension_start_age):
                    raise ValueError(
                        f"spouse_pension_end_age ({self.spouse_pension_end_age}) must be >= spouse_pension_start_age ({self.spouse_pension_start_age})."
                    )
        return self


class UserProfileResponse(_UserProfileValidatorsMixin, _FiniteModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    age: StrictIntNoBool = Field(default=DEFAULT_PERSON_1_AGE, ge=18, le=120)
    spouse_age: StrictIntNoBool = Field(default=DEFAULT_PERSON_2_AGE, ge=18, le=120)
    plan_end_age: StrictIntNoBool = Field(default=DEFAULT_PLAN_END_AGE, ge=50, le=120)
    spouse_plan_end_age: StrictIntNoBool = Field(default=DEFAULT_PLAN_END_AGE, ge=50, le=120)
    pension_has_cola: bool = False
    spouse_pension_has_cola: bool = False
    profile_configured: bool = False
    onboarding_completed: bool = False
    retirement_planning_mode: Literal["fixed_both", "solve_age", "solve_spend"] = (
        DEFAULT_RETIREMENT_PLANNING_MODE  # type: ignore[assignment]
    )
    retirement_spend_mode: Literal["match_current", "planned_budget"] = DEFAULT_RETIREMENT_SPEND_MODE
    planned_retirement_spend: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    bootstrap_threshold_months: Literal[0, 3, 6, 12] = DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS  # type: ignore[assignment]
    starting_net_pay_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    starting_trad_contrib_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=10_000_000.0)
    starting_roth_hsa_contrib_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=10_000_000.0)
    starting_spending_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    starting_property_tax_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    starting_mortgage_interest_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    starting_charitable_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    starting_medical_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    override_property_tax_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    override_mortgage_interest_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    override_charitable_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    override_medical_annual: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=100_000_000.0)
    local_tax_rate: FiniteFloat = Field(
        default=DEFAULT_LOCAL_TAX_RATE_PCT,
        allow_inf_nan=False,
        ge=PROFILE_MIN_LOCAL_TAX_RATE_PCT,
        le=PROFILE_MAX_LOCAL_TAX_RATE_PCT,
    )
    future_state: str = DEFAULT_FUTURE_STATE
    future_state_year: Optional[StrictIntNoBool] = Field(
        default=None,
        ge=PROFILE_MIN_FUTURE_STATE_YEAR,
        le=PROFILE_MAX_FUTURE_STATE_YEAR,
    )
    extend_salt_cap: bool = DEFAULT_EXTEND_SALT_CAP
    asset_location_mode: Literal["tax_efficient", "uniform"] = DEFAULT_ASSET_LOCATION_MODE  # type: ignore[assignment]
    itemized_deduction_mode: Literal["from_register", "custom_override"] = DEFAULT_ITEMIZED_DEDUCTION_MODE  # type: ignore[assignment]
    joint_paycheck_p1_share_pct: FiniteFloat = Field(
        default=DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT, allow_inf_nan=False, ge=0.0, le=100.0
    )
    birth_year: Optional[StrictIntNoBool] = Field(default=None, ge=1900, le=2100)
    spouse_birth_year: Optional[StrictIntNoBool] = Field(default=None, ge=1900, le=2100)
    inflation_rate: FiniteFloat = Field(
        default=DEFAULT_INFLATION_RATE,
        allow_inf_nan=False,
        ge=CALC_MIN_INFLATION_RATE,
        le=CALC_MAX_INFLATION_RATE,
    )
    projection_dollars_mode: Literal["real", "nominal"] = DEFAULT_PROJECTION_DOLLARS_MODE
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL
    do_conversions: bool = DEFAULT_DO_CONVERSIONS
    extend_senior_bonus: bool = DEFAULT_EXTEND_SENIOR_BONUS
    enable_simplefin: bool = DEFAULT_ENABLE_SIMPLEFIN
    has_simplefin_credentials: bool = False
    swr_adjustment: FiniteFloat = Field(
        default=CALC_DEFAULT_SWR_ADJUSTMENT,
        allow_inf_nan=False,
        ge=CALC_MIN_SWR_ADJUSTMENT,
        le=CALC_MAX_SWR_ADJUSTMENT,
    )
    change_cap_upper: FiniteFloat = Field(
        default=CALC_DEFAULT_CHANGE_CAP_UPPER,
        allow_inf_nan=False,
        ge=CALC_MIN_CHANGE_CAP,
        le=CALC_MAX_CHANGE_CAP,
    )
    change_cap_lower: FiniteFloat = Field(
        default=CALC_DEFAULT_CHANGE_CAP_LOWER,
        allow_inf_nan=False,
        ge=CALC_MIN_CHANGE_CAP,
        le=CALC_MAX_CHANGE_CAP,
    )
    withdrawal_floor: FiniteFloat = Field(
        default=CALC_DEFAULT_WITHDRAWAL_FLOOR,
        allow_inf_nan=False,
        ge=CALC_MIN_WITHDRAWAL_FLOOR,
        le=CALC_MAX_WITHDRAWAL_FLOOR,
    )
    mc_runs: StrictIntNoBool = Field(
        default=DEFAULT_MC_RUNS,
        ge=CALC_MIN_MC_RUNS,
        le=CALC_MAX_MC_RUNS,
    )
    slippage_rate_pct: FiniteFloat = Field(
        default=DEFAULT_SLIPPAGE_RATE_PCT,
        allow_inf_nan=False,
        ge=CALC_MIN_SLIPPAGE_RATE_PCT,
        le=CALC_MAX_SLIPPAGE_RATE_PCT,
    )
    trend_strategy_overrides: Dict[str, Any] = Field(default_factory=dict)
    defensive_sweep_ticker: str = DEFAULT_DEFENSIVE_SWEEP_TICKER
    intraday_poll_interval: Literal["15m", "1h", "Manual"] = DEFAULT_INTRADAY_POLL_INTERVAL  # type: ignore[assignment]
    user_timezone: str = Field(default=DEFAULT_USER_TIMEZONE, max_length=USER_TIMEZONE_MAX_LEN)

    @field_validator(
        "user_timezone",
        "defensive_sweep_ticker",
        "projection_dollars_mode",
        "retirement_planning_mode",
        "retirement_spend_mode",
        mode="before",
    )
    @classmethod
    def _reject_null_required_response_strings(cls, v: Any) -> Any:
        if v is None:
            raise ValueError("Required profile string field cannot be null.")
        return v

    @field_validator("trend_strategy_overrides", mode="after")
    @classmethod
    def _reject_non_finite_trend_overrides(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        _assert_no_non_finite_floats(v, "trend_strategy_overrides")
        return v

    @field_validator("birth_year", "spouse_birth_year", mode="before")
    @classmethod
    def _validate_birth_year_fields(cls, v: Any) -> Optional[int]:
        return _validate_optional_birth_year_int(v, enforce_range=True)

    @model_validator(mode="after")
    def _reject_non_finite_extra(self) -> "UserProfileResponse":
        if self.model_extra:
            _assert_no_non_finite_floats(self.model_extra, "model_extra")
        eff_tz = self.user_timezone or get_active_user_timezone()
        max_yr = user_today(eff_tz).year - 18
        for by_val in (self.birth_year, self.spouse_birth_year):
            if by_val is not None and not (1900 <= int(by_val) <= max_yr):
                raise ValueError(f"Birth year ({by_val}) must be between 1900 and {max_yr}.")
        return self

    @field_validator("bootstrap_threshold_months", mode="before")
    @classmethod
    def _validate_resp_bootstrap_threshold(cls, v: Any) -> int:
        return validate_bootstrap_threshold_months(v, strict=True)

    @field_validator("optimization_goal", mode="before")
    @classmethod
    def _validate_optimization_goal(cls, v: Any) -> str:
        return normalize_optimization_goal(v, strict=True)

    @field_validator(
        "swr_adjustment",
        "change_cap_upper",
        "change_cap_lower",
        "withdrawal_floor",
        "slippage_rate_pct",
        mode="before",
    )
    @classmethod
    def _validate_guardrail_fields(cls, v: Any) -> float:
        return _reject_non_real_guardrail_input(v)


class PortfolioSleeveInput(_FiniteModel):
    ticker: str = Field(..., min_length=1, max_length=16)
    target_weight_pct: FiniteFloat = Field(..., gt=0.0, le=100.0)
    trend_rule: str = "none"
    defensive_ticker: str = "CASH"


class PortfolioStrategyUpdateRequest(_FiniteModel):
    sleeves: List[PortfolioSleeveInput] = Field(..., min_length=1)
    strategy_source: Optional[StrictStr] = Field(default=None, max_length=96)
    expected_version: Optional[StrictIntNoBool] = None

    @field_validator("strategy_source")
    @classmethod
    def _validate_strategy_source(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return normalize_portfolio_strategy_source(v, strict=True)


class SavedStrategyCreateRequest(_FiniteModel):
    name: str = Field(..., min_length=1, max_length=80)
    sleeves: List[PortfolioSleeveInput] = Field(..., min_length=1)


class CategoryRuleCreateRequest(_FiniteModel):
    category_key: str = Field(..., min_length=1, max_length=80)
    flow_group: str = "essential"
    tax_group: str = "none"
    annual_max_dollars: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    display_name: Optional[str] = Field(default=None, max_length=120)


class CategoryRulePatchRequest(_FiniteModel):
    new_category_key: Optional[str] = Field(default=None, min_length=1, max_length=80)
    display_name: Optional[str] = Field(default=None, max_length=120)
    flow_group: Optional[str] = None
    tax_group: Optional[str] = None
    annual_max_dollars: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    expected_version: Optional[StrictIntNoBool] = None


class CategoryRuleUpdateRequest(_FiniteModel):
    flow_group: str
    tax_group: Optional[str] = None
    annual_max_dollars: Optional[FiniteFloat] = Field(
        default=None, ge=0.0, le=PROFILE_MAX_MONETARY_ANNUAL
    )
    expected_version: Optional[StrictIntNoBool] = None


class CategoryConsolidationMapping(_FiniteModel):
    source_key: str = Field(..., min_length=1, max_length=80)
    target_key: str = Field(..., min_length=1, max_length=80)


class CategoryConsolidationRequest(_FiniteModel):
    mappings: List[CategoryConsolidationMapping] = Field(..., min_length=1)
    duplicate_backup_first: bool = False


class DatafileCreateRequest(_FiniteModel):
    display_name: str = Field(..., min_length=1, max_length=80)
    switch_to: bool = True


class DatafileSwitchRequest(_FiniteModel):
    slug: str = Field(..., min_length=1, max_length=80)


class DatafileDuplicateRequest(_FiniteModel):
    source_slug: str = Field(..., min_length=1, max_length=80)
    new_display_name: str = Field(..., min_length=1, max_length=80)
    switch_to: bool = True


class DatafileRenameRequest(_FiniteModel):
    display_name: str = Field(..., min_length=1, max_length=80)


class DemoDatafileLoadRequest(_FiniteModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sample_name: str = Field(
        default="demo_data",
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9_]{1,64}$",
    )


class SimplefinPreviewRequest(_FiniteModel):
    setup_token: Optional[str] = None
    mock_payload: Optional[Dict[str, Any]] = None

    @field_validator("mock_payload", mode="after")
    @classmethod
    def _reject_non_finite_mock_payload(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if v is not None:
            _assert_no_non_finite_floats(v, "mock_payload")
        return v


class SimplefinSyncRequest(_FiniteModel):
    setup_token: Optional[str] = None
    access_url: Optional[str] = None
    account_id: Optional[StrictIntNoBool] = None
    account_mappings: Optional[Dict[str, StrictIntNoBool]] = None
    start_date: Optional[str] = None
    mock_payload: Optional[Dict[str, Any]] = None

    @field_validator("mock_payload", mode="after")
    @classmethod
    def _reject_non_finite_mock_payload(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if v is not None:
            _assert_no_non_finite_floats(v, "mock_payload")
        return v

    @field_validator("account_id", mode="before")
    @classmethod
    def _val_sync_account_id(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise ValueError("account_id must be a positive integer.")
        fv = float(v)
        if not math.isfinite(fv) or not fv.is_integer() or int(fv) <= 0:
            raise ValueError("account_id must be a positive integer.")
        return int(fv)

    @field_validator("account_mappings", mode="before")
    @classmethod
    def _val_sync_mappings(cls, v: Any) -> Optional[Dict[str, int]]:
        if v is None:
            return None
        if not isinstance(v, dict):
            raise ValueError("account_mappings must be an object mapping SimpleFIN IDs to account IDs.")
        out: Dict[str, int] = {}
        for k, raw_aid in v.items():
            ks = str(k or "").strip()
            if not ks:
                raise ValueError("SimpleFIN account ID key cannot be empty.")
            if isinstance(raw_aid, bool) or not isinstance(raw_aid, numbers.Real):
                raise ValueError(f"Mapped account_id for {ks!r} must be a non-negative integer.")
            fv = float(raw_aid)
            if not math.isfinite(fv) or not fv.is_integer() or int(fv) < 0:
                raise ValueError(f"Mapped account_id for {ks!r} must be a non-negative integer.")
            out[ks] = int(fv)
        return out


class CSVPreviewRequest(_FiniteModel):
    account_id: Optional[StrictIntNoBool] = None
    csv_text: Optional[str] = Field(default=None, max_length=TRANSACTIONS_MAX_UPLOAD_BYTES)
    raw_text: Optional[str] = Field(default=None, max_length=TRANSACTIONS_MAX_UPLOAD_BYTES)
    raw_bytes_b64: Optional[str] = Field(
        default=None, max_length=((TRANSACTIONS_MAX_UPLOAD_BYTES + 2) // 3) * 4
    )
    filename: Optional[str] = None
    column_mapping: Optional[Dict[str, Union[str, bool]]] = None

    @model_validator(mode="after")
    def _resolve_csv_or_raw_text(self) -> "CSVPreviewRequest":
        if self.raw_bytes_b64 is not None:
            clean_b64 = self.raw_bytes_b64.strip()
            if not clean_b64:
                raise ValueError("Provide non-empty valid base64 'raw_bytes_b64'.")
            try:
                decoded = base64.b64decode(clean_b64, validate=True)
            except ValueError as exc:
                raise ValueError("Invalid base64 encoding in 'raw_bytes_b64'.") from exc
            if len(decoded) < 1:
                raise ValueError("Provide non-empty valid base64 'raw_bytes_b64'.")
            if len(decoded) > TRANSACTIONS_MAX_UPLOAD_BYTES:
                raise ValueError("Decoded 'raw_bytes_b64' exceeds maximum upload size (64 MiB).")
            self.raw_bytes_b64 = clean_b64
            return self
        resolved = self.csv_text if self.csv_text is not None else self.raw_text
        if not isinstance(resolved, str) or len(resolved) < 1:
            raise ValueError("Provide non-empty 'csv_text', 'raw_text', or 'raw_bytes_b64'.")
        if len(resolved.encode("utf-8")) > TRANSACTIONS_MAX_UPLOAD_BYTES:
            raise ValueError("CSV payload exceeds maximum upload size (64 MiB).")
        self.csv_text = resolved
        return self


def _validate_strict_finite_float(v: Any, field_label: str) -> float:
    if v is None or isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError(f"{field_label} must be a finite number.")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{field_label} must be finite.")
    return fv


def _validate_strict_int(v: Any, field_label: str) -> int:
    if v is None or isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError(f"{field_label} must be an integer.")
    fv = float(v)
    if not math.isfinite(fv) or not fv.is_integer():
        raise ValueError(f"{field_label} must be an integer.")
    return int(fv)


class QuickStartPositionItem(_FiniteModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ticker: str = Field(..., min_length=1, max_length=64)
    shares: FiniteFloat = Field(..., allow_inf_nan=False, gt=0.0, le=1_000_000_000.0)
    cost_basis: Optional[FiniteFloat] = Field(
        default=None,
        allow_inf_nan=False,
        ge=0.0,
        le=100_000_000_000.0,
    )
    asset_class: Optional[str] = Field(default=None, max_length=32)

    @field_validator("shares", mode="before")
    @classmethod
    def _val_qs_shares(cls, v: Any) -> float:
        return _validate_strict_finite_float(v, "shares")

    @field_validator("cost_basis", mode="before")
    @classmethod
    def _val_qs_cost_basis(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        return _validate_strict_finite_float(v, "cost_basis")


class QuickStartAccountItem(_FiniteModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(..., min_length=1, max_length=ACCOUNT_MAX_NAME_LENGTH)
    account_type: str = Field(..., min_length=1, max_length=32)
    owner: str = Field(default="person_1", min_length=1, max_length=32)
    institution: str = Field(default="", max_length=120)
    is_employer_plan: bool = False
    is_deductible_mortgage: bool = False
    apy_yield: FiniteFloat = Field(default=0.0, allow_inf_nan=False, ge=0.0, le=1.0)
    cash_balance: FiniteFloat = Field(
        default=0.0,
        allow_inf_nan=False,
        ge=-100_000_000_000.0,
        le=100_000_000_000.0,
    )
    positions: List[QuickStartPositionItem] = Field(default_factory=list, max_length=200)

    @field_validator("is_employer_plan", mode="before")
    @classmethod
    def _val_qs_emp_plan(cls, v: Any) -> bool:
        if v is None:
            return False
        if not isinstance(v, bool):
            raise ValueError("is_employer_plan must be a boolean.")
        return v

    @field_validator("is_deductible_mortgage", mode="before")
    @classmethod
    def _val_qs_ded_mort(cls, v: Any) -> bool:
        if v is None:
            return False
        if not isinstance(v, bool):
            raise ValueError("is_deductible_mortgage must be a boolean.")
        return v

    @field_validator("apy_yield", mode="before")
    @classmethod
    def _val_qs_apy(cls, v: Any) -> float:
        if v is None:
            return 0.0
        return _validate_strict_finite_float(v, "apy_yield")

    @field_validator("cash_balance", mode="before")
    @classmethod
    def _val_qs_cash_bal(cls, v: Any) -> float:
        if v is None:
            return 0.0
        return _validate_strict_finite_float(v, "cash_balance")


class QuickStartAccountsRequest(_FiniteModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    accounts: List[QuickStartAccountItem] = Field(default_factory=list, max_length=100)
    mark_onboarding_completed: bool = True

    @field_validator("mark_onboarding_completed", mode="before")
    @classmethod
    def _val_qs_mark_done(cls, v: Any) -> bool:
        if not isinstance(v, bool):
            raise ValueError("mark_onboarding_completed must be a boolean.")
        return v


class WhatIfOneTimeEvent(_FiniteModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    year: StrictIntNoBool = Field(..., ge=1980, le=2150)
    amount: FiniteFloat = Field(
        ...,
        allow_inf_nan=False,
        ge=-100_000_000_000.0,
        le=100_000_000_000.0,
    )
    name: str = Field(default="What-If Event", max_length=120)

    @field_validator("year", mode="before")
    @classmethod
    def _val_event_year(cls, v: Any) -> int:
        return _validate_strict_int(v, "one_time_event.year")

    @field_validator("amount", mode="before")
    @classmethod
    def _val_event_amount(cls, v: Any) -> float:
        fv = _validate_strict_finite_float(v, "one_time_event.amount")
        if 0.0 < abs(fv) < 1.0:
            raise ValueError("one_time_event.amount must be 0 or at least $1.00 in magnitude.")
        return fv


class WhatIfScenarioRequest(_FiniteModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    annual_spending: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=100_000_000.0
    )
    net_take_home_pay: Optional[FiniteFloat] = Field(
        default=None, allow_inf_nan=False, ge=0.0, le=100_000_000.0
    )
    retirement_age: Optional[StrictIntNoBool] = Field(default=None, ge=18, le=110)
    spouse_retirement_age: Optional[StrictIntNoBool] = Field(default=None, ge=18, le=110)
    swr_target_pct: Optional[FiniteFloat] = Field(default=None, allow_inf_nan=False, ge=0.5, le=15.0)
    ss_claim_age: Optional[StrictIntNoBool] = Field(default=None, ge=62, le=70)
    spouse_ss_claim_age: Optional[StrictIntNoBool] = Field(default=None, ge=62, le=70)
    plan_end_age: Optional[StrictIntNoBool] = Field(default=None, ge=50, le=120)
    spouse_plan_end_age: Optional[StrictIntNoBool] = Field(default=None, ge=50, le=120)
    one_time_event: Optional[WhatIfOneTimeEvent] = None
    retirement_planning_mode: Optional[Literal["fixed_both", "solve_age", "solve_spend"]] = None
    retirement_return_basis: Optional[str] = Field(default=None, max_length=96)
    optimization_goal: Optional[str] = Field(default=None, max_length=32)
    return_haircut: Optional[str] = Field(default=None, max_length=32)
    dp_precision: Optional[str] = Field(default=None, max_length=16)
    baseline_overrides: Optional[Dict[StrictStr, StrictStr]] = None

    @field_validator("dp_precision", mode="before")
    @classmethod
    def _val_whatif_dp_precision(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        return normalize_dp_precision(v, strict=True)

    @field_validator("retirement_planning_mode", mode="before")
    @classmethod
    def _val_whatif_planning_mode(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            raise ValueError("retirement_planning_mode cannot be empty.")
        return normalize_retirement_planning_mode(v, strict=True)

    @field_validator("annual_spending", "net_take_home_pay", "swr_target_pct", mode="before")
    @classmethod
    def _val_whatif_floats(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        return _validate_strict_finite_float(v, "What-If numeric field")

    @field_validator(
        "retirement_age",
        "spouse_retirement_age",
        "ss_claim_age",
        "spouse_ss_claim_age",
        "plan_end_age",
        "spouse_plan_end_age",
        mode="before",
    )
    @classmethod
    def _val_whatif_ints(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        return _validate_strict_int(v, "What-If age field")


class WhatIfCommitRequest(WhatIfScenarioRequest):
    expected_version: Optional[StrictIntNoBool] = None

    @field_validator("expected_version", mode="before")
    @classmethod
    def _val_whatif_exp_ver(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        return _validate_strict_int(v, "expected_version")


class WhatIfSaveDatafileRequest(WhatIfScenarioRequest):
    new_display_name: str = Field(..., min_length=1, max_length=80)


class SsClaimingSweepRequest(_FiniteModel):
    """Finite Pydantic v2 request body for `POST /api/projections/ss-sweep/stream`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    optimization_goal: Optional[str] = Field(default=None, max_length=32)
    anchor_c1: Optional[StrictIntNoBool] = Field(default=None, ge=62, le=70)
    anchor_c2: Optional[StrictIntNoBool] = Field(default=None, ge=62, le=70)
    anchor_ss_claim_age: Optional[StrictIntNoBool] = Field(default=None, ge=62, le=70)
    anchor_spouse_ss_claim_age: Optional[StrictIntNoBool] = Field(default=None, ge=62, le=70)
    include_corner_scouts: StrictBool = True
    dp_precision: str = Field(default=DP_PRECISION_STANDARD, max_length=16)
    resume: StrictBool = True
    retirement_planning_mode: Optional[Literal["fixed_both", "solve_age", "solve_spend"]] = None
    retirement_return_basis: Optional[str] = Field(default=None, max_length=96)
    return_haircut: Optional[str] = Field(default=None, max_length=32)

    @field_validator("optimization_goal", mode="before")
    @classmethod
    def _val_ss_sweep_goal(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        return normalize_optimization_goal(v, strict=True)

    @field_validator("dp_precision", mode="before")
    @classmethod
    def _val_ss_sweep_precision(cls, v: Any) -> str:
        if v is None:
            return DP_PRECISION_STANDARD
        clean = normalize_dp_precision(v, strict=True)
        if clean not in (DP_PRECISION_STANDARD, DP_PRECISION_HIGH):
            raise ValueError("dp_precision must be 'standard' or 'high'.")
        return clean

    @field_validator(
        "anchor_c1",
        "anchor_c2",
        "anchor_ss_claim_age",
        "anchor_spouse_ss_claim_age",
        mode="before",
    )
    @classmethod
    def _val_ss_sweep_ages(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        return _validate_strict_int(v, "Social Security claiming anchor age")

    @field_validator("retirement_planning_mode", mode="before")
    @classmethod
    def _val_ss_sweep_planning_mode(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            raise ValueError("retirement_planning_mode cannot be empty.")
        return normalize_retirement_planning_mode(v, strict=True)

    @field_validator("retirement_return_basis", mode="before")
    @classmethod
    def _val_ss_sweep_return_basis(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("retirement_return_basis must be a string.")
        return normalize_retirement_return_basis(v, strict=True)

    @field_validator("return_haircut", mode="before")
    @classmethod
    def _val_ss_sweep_haircut(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("return_haircut must be a string.")
        clean = v.strip()
        if clean not in VALID_RETURN_HAIRCUTS:
            raise ValueError(
                f"Invalid return_haircut {v!r}. Expected one of {sorted(VALID_RETURN_HAIRCUTS)}."
            )
        return clean


VALID_POLL_TRIGGER_TYPES = Literal[
    "both",
    "market",
    "projection",
]


class PollTriggerRequest(_FiniteModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    poll_type: VALID_POLL_TRIGGER_TYPES = "both"


class BackupImportRequest(_FiniteModel):
    """Typed envelope options for `POST /api/backup/import`."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    import_mode: Literal["replace", "replace_accounts", "merge", "new_file"] = "replace"
    preserve_category_rules: Optional[StrictBool] = None
    new_datafile_name: Optional[StrictStr] = Field(default=None, max_length=80)
    selected_account_ids: Optional[List[StrictStr]] = None
    account_overrides: Optional[Dict[StrictStr, Dict[str, Any]]] = None
    filename: Optional[StrictStr] = None
    raw_bytes_b64: Optional[StrictStr] = None
    raw_text: Optional[StrictStr] = None

    @field_validator("import_mode", mode="before")
    @classmethod
    def _normalize_import_mode(cls, v: Any) -> Any:
        if v is None:
            return "replace"
        if not isinstance(v, str):
            raise ValueError("'import_mode' must be a string.")
        clean = v.strip().lower()
        if not clean:
            return "replace"
        if clean not in {"replace", "replace_accounts", "merge", "new_file"}:
            raise ValueError(
                f"Invalid import_mode '{v}'. Expected 'replace', 'replace_accounts', 'merge', or 'new_file'."
            )
        return clean

    @field_validator("new_datafile_name", mode="before")
    @classmethod
    def _normalize_new_datafile_name(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("'new_datafile_name' must be a string.")
        cleaned = " ".join(v.strip().split())
        return cleaned or None

    @field_validator("selected_account_ids", mode="before")
    @classmethod
    def _normalize_selected_account_ids(cls, v: Any) -> Optional[List[str]]:
        if v is None:
            return None
        if not isinstance(v, list):
            raise ValueError("'selected_account_ids' must be a list of account IDs.")
        out: List[str] = []
        for item in v:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, int) and not isinstance(item, bool):
                out.append(str(item))
            else:
                raise ValueError("'selected_account_ids' elements must be strings or integers.")
        return out

    @field_validator("account_overrides", mode="before")
    @classmethod
    def _validate_account_overrides_shape(cls, v: Any) -> Any:
        if v is None:
            return None
        if not isinstance(v, dict):
            raise ValueError(
                "'account_overrides' must be a JSON object mapping account IDs to override objects."
            )
        for key, val in v.items():
            if not isinstance(key, str) or not isinstance(val, dict):
                raise ValueError(
                    f"Invalid 'account_overrides' entry for '{key}': expected an object."
                )
        return v

    @field_validator("account_overrides", mode="after")
    @classmethod
    def _reject_non_finite_account_overrides(
        cls, v: Optional[Dict[str, Dict[str, Any]]]
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        if v is not None:
            _assert_no_non_finite_floats(v, "account_overrides")
        return v

    @model_validator(mode="after")
    def _reject_non_finite_extra(self) -> "BackupImportRequest":
        if self.model_extra:
            _assert_no_non_finite_floats(self.model_extra, "model_extra")
            if (
                "payload" in self.model_extra
                and self.model_extra["payload"] is not None
                and "tables" not in self.model_extra
                and "all_items" not in self.model_extra
                and not isinstance(self.model_extra["payload"], dict)
            ):
                raise ValueError("'payload' must be a JSON object.")
        return self


class NetworkAccessUpdateRequest(_FiniteModel):
    """Desktop network bind-mode preference persisted in `<data_dir>/network_config.json`."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    bind_mode: Literal["loopback", "tailscale", "lan"]


class AuthUnlockRequest(_FiniteModel):
    """Non-loopback passcode unlock payload submitted to `POST /api/auth/unlock`."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    passcode: StrictStr = Field(..., min_length=1, max_length=128)


class NetworkPasscodeUpdateRequest(_FiniteModel):
    """User-chosen non-loopback access passcode saved via `PUT /api/network-access/passcode`."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    passcode: StrictStr = Field(..., min_length=1, max_length=128)


class ReportRunRequest(_FiniteModel):
    """Request body for `POST /api/reports/{report_id}/run` and `export.csv`."""

    filters: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("filters", mode="after")
    @classmethod
    def _reject_non_finite_filters(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        _assert_no_non_finite_floats(v, "filters")
        return v


class ReportConfigPatchRequest(_FiniteModel):
    """Request body for `PATCH /api/reports/{report_id}/config`."""

    is_hidden: Optional[bool] = None
    default_display_mode: Optional[Literal["table", "chart", "both"]] = None
    default_chart_type: Optional[Literal["bar", "grouped_bar", "stacked_bar", "line", "pie"]] = None
    saved_filters: Optional[Dict[str, Any]] = None
    sort_order: Optional[StrictIntNoBool] = Field(default=None, ge=0, le=10000)
    expected_version: Optional[StrictIntNoBool] = Field(default=None, ge=1)

    @field_validator("saved_filters", mode="after")
    @classmethod
    def _reject_non_finite_saved_filters(
        cls, v: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        if v is not None:
            _assert_no_non_finite_floats(v, "saved_filters")
        return v


class ReportVisibilityRequest(_FiniteModel):
    """Optional optimistic-concurrency body for `POST /api/reports/{report_id}/hide` and `unhide`."""

    expected_version: Optional[StrictIntNoBool] = Field(default=None, ge=1)


class UiControlAndStrategyBounds(_FiniteModel):
    """Declarative Pydantic bounds for UI view controls and nested trend-override fields."""

    trend_window: StrictIntNoBool = Field(
        default=50, ge=CALC_MIN_TREND_WINDOW, le=CALC_MAX_TREND_WINDOW
    )
    stop_loss: FiniteFloat = Field(
        default=0.90,
        ge=CALC_MIN_STOP_LOSS,
        le=CALC_MAX_STOP_LOSS,
        json_schema_extra={"x_ui_step": "0.01", "x_ui_min_decimals": 2, "x_ui_max_decimals": 2},
    )
    mma_band_weight: FiniteFloat = Field(
        default=33.33,
        ge=PROFILE_MIN_MMA_BAND_WEIGHT_PCT,
        le=PROFILE_MAX_MMA_BAND_WEIGHT_PCT,
    )
    sankey_top_n: StrictIntNoBool = Field(default=10, ge=3, le=50)
    register_row_limit: StrictIntNoBool = Field(
        default=50,
        ge=25,
        le=5000,
        json_schema_extra={"x_ui_step": "25"},
    )
    whatif_event_min_abs_dollars: FiniteFloat = Field(
        default=1.0, ge=1.0, le=MODEL_MAX_MONETARY_AMOUNT
    )
    person_age_offset: StrictIntNoBool = Field(default=45, ge=18, le=119)
    sleeve_weight_min_step: FiniteFloat = Field(
        default=0.01, ge=0.01, le=100.0, json_schema_extra={"x_ui_step": "any"}
    )
    report_custom_text: str = Field(default="", max_length=REPORT_FILTER_TEXT_MAX_LENGTH)


def _extract_field_numeric_bounds(
    model_cls: Type[BaseModel], field_name: str
) -> Tuple[Union[int, float], Union[int, float], Dict[str, Any]]:
    field_info = model_cls.model_fields[field_name]
    lower: Optional[Union[int, float]] = None
    upper: Optional[Union[int, float]] = None
    for meta in field_info.metadata:
        ge_val = getattr(meta, "ge", None)
        gt_val = getattr(meta, "gt", None)
        le_val = getattr(meta, "le", None)
        lt_val = getattr(meta, "lt", None)
        if ge_val is not None:
            lower = ge_val
        elif gt_val is not None:
            lower = gt_val
        if le_val is not None:
            upper = le_val
        elif lt_val is not None:
            upper = lt_val
    if lower is None or upper is None:
        raise RuntimeError(
            f"Missing numeric range metadata on {model_cls.__name__}.{field_name}."
        )
    extra = field_info.json_schema_extra if isinstance(field_info.json_schema_extra, dict) else {}
    return lower, upper, dict(extra)


def _extract_field_float_bounds(
    model_cls: Type[BaseModel], field_name: str, scale: float = 1.0
) -> List[float]:
    lo, hi, _ = _extract_field_numeric_bounds(model_cls, field_name)
    return [float(lo) * scale, float(hi) * scale]


def _extract_field_int_bounds(model_cls: Type[BaseModel], field_name: str) -> List[int]:
    lo, hi, _ = _extract_field_numeric_bounds(model_cls, field_name)
    return [int(lo), int(hi)]


def _extract_field_max_length(model_cls: Type[BaseModel], field_name: str) -> int:
    field_info = model_cls.model_fields[field_name]
    for meta in field_info.metadata:
        max_len = getattr(meta, "max_length", None)
        if max_len is not None:
            return int(max_len)
    raise RuntimeError(f"Missing max_length metadata on {model_cls.__name__}.{field_name}.")


def _format_ui_bound_value(
    val: Union[int, float], decimals: Optional[int] = None
) -> str:
    if decimals is not None:
        return f"{float(val):.{int(decimals)}f}"
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    fv = float(val)
    if fv.is_integer():
        return str(int(round(fv)))
    return str(fv)


def _build_numeric_control_spec(
    model_cls: Type[BaseModel],
    field_name: str,
    *,
    is_int: bool = False,
    scale: float = 1.0,
) -> Dict[str, str]:
    lo_raw, hi_raw, extra = _extract_field_numeric_bounds(model_cls, field_name)
    if is_int:
        lo_val: Union[int, float] = int(round(float(lo_raw) * scale))
        hi_val: Union[int, float] = int(round(float(hi_raw) * scale))
        step_str = str(extra.get("x_ui_step", "1"))
        return {
            "min": str(lo_val),
            "max": str(hi_val),
            "step": step_str,
        }
    lo_f = float(lo_raw) * scale
    hi_f = float(hi_raw) * scale
    step_str = str(extra.get("x_ui_step", "any"))
    min_dec = extra.get("x_ui_min_decimals")
    max_dec = extra.get("x_ui_max_decimals")
    return {
        "min": _format_ui_bound_value(lo_f, int(min_dec) if min_dec is not None else None),
        "max": _format_ui_bound_value(hi_f, int(max_dec) if max_dec is not None else None),
        "step": step_str,
    }


def _build_text_control_spec(
    model_cls: Type[BaseModel], field_name: str
) -> Dict[str, str]:
    max_len = _extract_field_max_length(model_cls, field_name)
    return {"maxlength": str(max_len)}


def build_user_input_bounds_payload() -> Dict[str, Any]:
    """
    Canonical single-owner user-input bounds payload introspected directly from
    Pydantic `FieldInfo.metadata` across `ebenezer/models.py` for `/api/runtime-config`.
    """
    curr_yr = user_today(get_active_user_timezone()).year
    birth_year_schema = _extract_field_int_bounds(UserProfileUpdateRequest, "birth_year")
    age_offset_bounds = _extract_field_int_bounds(
        UiControlAndStrategyBounds, "person_age_offset"
    )
    live_birth_year = [
        max(birth_year_schema[0], curr_yr - age_offset_bounds[1]),
        curr_yr - age_offset_bounds[0],
    ]

    swr_adjustment = _extract_field_float_bounds(UserProfileUpdateRequest, "swr_adjustment")
    change_cap = _extract_field_float_bounds(UserProfileUpdateRequest, "change_cap_upper")
    withdrawal_floor = _extract_field_float_bounds(UserProfileUpdateRequest, "withdrawal_floor")
    mc_runs = _extract_field_int_bounds(UserProfileUpdateRequest, "mc_runs")
    slippage_rate_pct = _extract_field_float_bounds(
        UserProfileUpdateRequest, "slippage_rate_pct"
    )
    trend_window = _extract_field_int_bounds(UiControlAndStrategyBounds, "trend_window")
    stop_loss = _extract_field_float_bounds(UiControlAndStrategyBounds, "stop_loss")
    swr_target_pct = _extract_field_float_bounds(UserProfileUpdateRequest, "swr_target_pct")
    household_size = _extract_field_int_bounds(UserProfileUpdateRequest, "household_size")
    state_tax_rate = _extract_field_float_bounds(UserProfileUpdateRequest, "state_tax_rate")
    local_tax_rate = _extract_field_float_bounds(UserProfileUpdateRequest, "local_tax_rate")
    future_state_year = _extract_field_int_bounds(UserProfileUpdateRequest, "future_state_year")
    ss_claim_age = _extract_field_int_bounds(UserProfileUpdateRequest, "ss_claim_age")
    pension_start_age = _extract_field_int_bounds(UserProfileUpdateRequest, "pension_start_age")
    pension_end_age = _extract_field_int_bounds(UserProfileUpdateRequest, "pension_end_age")
    retirement_age = _extract_field_int_bounds(UserProfileUpdateRequest, "retirement_age")
    plan_end_age = _extract_field_int_bounds(UserProfileUpdateRequest, "plan_end_age")
    legacy_tax_rate_pct = _extract_field_float_bounds(
        UserProfileUpdateRequest, "legacy_tax_rate", scale=100.0
    )
    inflation_rate_pct = _extract_field_float_bounds(
        UserProfileUpdateRequest, "inflation_rate", scale=100.0
    )
    mma_band_weight = _extract_field_float_bounds(
        UiControlAndStrategyBounds, "mma_band_weight"
    )
    joint_paycheck_p1_share_pct = _extract_field_float_bounds(
        UserProfileUpdateRequest, "joint_paycheck_p1_share_pct"
    )

    planned_spend_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "planned_retirement_spend"
    )
    starting_net_pay_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "starting_net_pay_annual"
    )
    starting_spending_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "starting_spending_annual"
    )
    starting_trad_contrib_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "starting_trad_contrib_annual"
    )
    starting_roth_contrib_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "starting_roth_hsa_contrib_annual"
    )
    ss_fra_bounds = _extract_field_float_bounds(UserProfileUpdateRequest, "ss_annual_fra")
    spouse_ss_fra_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "spouse_ss_annual_fra"
    )
    pension_bounds = _extract_field_float_bounds(UserProfileUpdateRequest, "pension_annual")
    spouse_pension_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "spouse_pension_annual"
    )
    aca_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "aca_benchmark_premium"
    )
    prior_2yr_magi_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "prior_2yr_magi"
    )
    prior_1yr_magi_bounds = _extract_field_float_bounds(
        UserProfileUpdateRequest, "prior_1yr_magi"
    )

    capex_year = _extract_field_int_bounds(CapExItemCreateRequest, "end_year")
    capex_recurrence_years = _extract_field_int_bounds(
        CapExItemCreateRequest, "recurrence_years"
    )
    capex_ongoing_delta = _extract_field_float_bounds(
        CapExItemCreateRequest, "ongoing_annual_spend_delta"
    )
    capex_cost = _extract_field_float_bounds(CapExItemCreateRequest, "cost")

    apy_percent = _extract_field_float_bounds(AccountCreateRequest, "apy_yield", scale=100.0)
    inherited_year = _extract_field_int_bounds(AccountCreateRequest, "inherited_death_year")
    inherited_initial_divisor = _extract_field_float_bounds(
        AccountCreateRequest, "inherited_initial_divisor"
    )

    model_monetary_signed = _extract_field_float_bounds(TransactionCreateRequest, "amount")
    model_monetary_nonneg = _extract_field_float_bounds(
        TransactionCreateRequest, "price_per_share"
    )
    quickstart_shares = _extract_field_float_bounds(QuickStartPositionItem, "shares")
    sleeve_weight_pct = _extract_field_float_bounds(PortfolioSleeveInput, "target_weight_pct")
    sleeve_weight_step_bounds = _extract_field_float_bounds(
        UiControlAndStrategyBounds, "sleeve_weight_min_step"
    )
    category_annual_max_dollars = _extract_field_float_bounds(
        CategoryRuleCreateRequest, "annual_max_dollars"
    )
    whatif_event_year = _extract_field_int_bounds(WhatIfOneTimeEvent, "year")
    whatif_event_amount = _extract_field_float_bounds(WhatIfOneTimeEvent, "amount")
    whatif_event_min_abs_bounds = _extract_field_float_bounds(
        UiControlAndStrategyBounds, "whatif_event_min_abs_dollars"
    )
    sankey_top_n = _extract_field_int_bounds(UiControlAndStrategyBounds, "sankey_top_n")
    register_row_limit = _extract_field_int_bounds(
        UiControlAndStrategyBounds, "register_row_limit"
    )

    name_max_len = _extract_field_max_length(UserProfileUpdateRequest, "person_1_name")
    user_timezone_max_len = _extract_field_max_length(
        UserProfileUpdateRequest, "user_timezone"
    )
    account_name_max_len = _extract_field_max_length(AccountCreateRequest, "name")
    tracked_tickers_max_len = _extract_field_max_length(
        UserProfileUpdateRequest, "tracked_market_tickers"
    )
    ticker_max_len = _extract_field_max_length(PortfolioSleeveInput, "ticker")
    register_ticker_max_len = _extract_field_max_length(TransactionCreateRequest, "ticker")
    portfolio_name_max_len = _extract_field_max_length(PortfolioCreateRequest, "name")
    saved_strategy_name_max_len = _extract_field_max_length(
        SavedStrategyCreateRequest, "name"
    )
    datafile_name_max_len = _extract_field_max_length(DatafileCreateRequest, "display_name")
    category_key_max_len = _extract_field_max_length(
        CategoryRuleCreateRequest, "category_key"
    )
    category_display_name_max_len = _extract_field_max_length(
        CategoryRuleCreateRequest, "display_name"
    )
    payee_rule_max_len = _extract_field_max_length(PayeeRuleUpsertRequest, "match_pattern")
    institution_max_len = _extract_field_max_length(AccountCreateRequest, "institution")
    capex_name_max_len = _extract_field_max_length(CapExItemCreateRequest, "name")
    whatif_event_name_max_len = _extract_field_max_length(WhatIfOneTimeEvent, "name")
    payee_max_len = _extract_field_max_length(TransactionCreateRequest, "payee")
    notes_max_len = _extract_field_max_length(AccountCreateRequest, "notes")
    tx_memo_max_len = _extract_field_max_length(TransactionCreateRequest, "memo")
    network_passcode_max_len = _extract_field_max_length(
        NetworkPasscodeUpdateRequest, "passcode"
    )
    report_custom_text_max_len = _extract_field_max_length(
        UiControlAndStrategyBounds, "report_custom_text"
    )

    controls: Dict[str, Dict[str, str]] = {
        "person_name": _build_text_control_spec(UserProfileUpdateRequest, "person_1_name"),
        "account_name": _build_text_control_spec(AccountCreateRequest, "name"),
        "institution": _build_text_control_spec(AccountCreateRequest, "institution"),
        "notes": _build_text_control_spec(AccountCreateRequest, "notes"),
        "tx_memo": _build_text_control_spec(TransactionCreateRequest, "memo"),
        "payee": _build_text_control_spec(TransactionCreateRequest, "payee"),
        "ticker": _build_text_control_spec(PortfolioSleeveInput, "ticker"),
        "register_ticker": _build_text_control_spec(TransactionCreateRequest, "ticker"),
        "tracked_tickers": _build_text_control_spec(
            UserProfileUpdateRequest, "tracked_market_tickers"
        ),
        "category_key": _build_text_control_spec(CategoryRuleCreateRequest, "category_key"),
        "category_display_name": _build_text_control_spec(
            CategoryRuleCreateRequest, "display_name"
        ),
        "payee_rule": _build_text_control_spec(PayeeRuleUpsertRequest, "match_pattern"),
        "saved_strategy_name": _build_text_control_spec(SavedStrategyCreateRequest, "name"),
        "portfolio_name": _build_text_control_spec(PortfolioCreateRequest, "name"),
        "datafile_name": _build_text_control_spec(DatafileCreateRequest, "display_name"),
        "capex_name": _build_text_control_spec(CapExItemCreateRequest, "name"),
        "whatif_event_name": _build_text_control_spec(WhatIfOneTimeEvent, "name"),
        "network_passcode": _build_text_control_spec(
            NetworkPasscodeUpdateRequest, "passcode"
        ),
        "report_custom_text": _build_text_control_spec(
            UiControlAndStrategyBounds, "report_custom_text"
        ),
        "birth_year": {
            "min": str(live_birth_year[0]),
            "max": str(live_birth_year[1]),
            "step": "1",
        },
        "retirement_age": _build_numeric_control_spec(
            UserProfileUpdateRequest, "retirement_age", is_int=True
        ),
        "plan_end_age": _build_numeric_control_spec(
            UserProfileUpdateRequest, "plan_end_age", is_int=True
        ),
        "ss_claim_age": _build_numeric_control_spec(
            UserProfileUpdateRequest, "ss_claim_age", is_int=True
        ),
        "pension_start_age": _build_numeric_control_spec(
            UserProfileUpdateRequest, "pension_start_age", is_int=True
        ),
        "pension_end_age": _build_numeric_control_spec(
            UserProfileUpdateRequest, "pension_end_age", is_int=True
        ),
        "household_size": _build_numeric_control_spec(
            UserProfileUpdateRequest, "household_size", is_int=True
        ),
        "mc_runs": _build_numeric_control_spec(
            UserProfileUpdateRequest, "mc_runs", is_int=True
        ),
        "trend_window": _build_numeric_control_spec(
            UiControlAndStrategyBounds, "trend_window", is_int=True
        ),
        "inherited_year": _build_numeric_control_spec(
            AccountCreateRequest, "inherited_death_year", is_int=True
        ),
        "capex_recurrence_years": _build_numeric_control_spec(
            CapExItemCreateRequest, "recurrence_years", is_int=True
        ),
        "capex_year": _build_numeric_control_spec(
            CapExItemCreateRequest, "end_year", is_int=True
        ),
        "whatif_event_year": _build_numeric_control_spec(
            WhatIfOneTimeEvent, "year", is_int=True
        ),
        "sankey_top_n": _build_numeric_control_spec(
            UiControlAndStrategyBounds, "sankey_top_n", is_int=True
        ),
        "register_row_limit": _build_numeric_control_spec(
            UiControlAndStrategyBounds, "register_row_limit", is_int=True
        ),
        "monetary_annual": _build_numeric_control_spec(
            UserProfileUpdateRequest, "planned_retirement_spend"
        ),
        "category_annual_max_dollars": _build_numeric_control_spec(
            CategoryRuleCreateRequest, "annual_max_dollars"
        ),
        "contrib_annual": _build_numeric_control_spec(
            UserProfileUpdateRequest, "starting_trad_contrib_annual"
        ),
        "aca_benchmark_premium": _build_numeric_control_spec(
            UserProfileUpdateRequest, "aca_benchmark_premium"
        ),
        "prior_magi": _build_numeric_control_spec(
            UserProfileUpdateRequest, "prior_2yr_magi"
        ),
        "joint_paycheck_p1_share_pct": _build_numeric_control_spec(
            UserProfileUpdateRequest, "joint_paycheck_p1_share_pct"
        ),
        "swr_target_pct": _build_numeric_control_spec(
            UserProfileUpdateRequest, "swr_target_pct"
        ),
        "swr_adjustment": _build_numeric_control_spec(
            UserProfileUpdateRequest, "swr_adjustment"
        ),
        "change_cap": _build_numeric_control_spec(
            UserProfileUpdateRequest, "change_cap_upper"
        ),
        "withdrawal_floor": _build_numeric_control_spec(
            UserProfileUpdateRequest, "withdrawal_floor"
        ),
        "state_tax_rate": _build_numeric_control_spec(
            UserProfileUpdateRequest, "state_tax_rate"
        ),
        "local_tax_rate": _build_numeric_control_spec(
            UserProfileUpdateRequest, "local_tax_rate"
        ),
        "future_state_year": _build_numeric_control_spec(
            UserProfileUpdateRequest, "future_state_year", is_int=True
        ),
        "legacy_tax_rate_pct": _build_numeric_control_spec(
            UserProfileUpdateRequest, "legacy_tax_rate", scale=100.0
        ),
        "inflation_rate_pct": _build_numeric_control_spec(
            UserProfileUpdateRequest, "inflation_rate", scale=100.0
        ),
        "slippage_rate_pct": _build_numeric_control_spec(
            UserProfileUpdateRequest, "slippage_rate_pct"
        ),
        "stop_loss": _build_numeric_control_spec(
            UiControlAndStrategyBounds, "stop_loss"
        ),
        "mma_band_weight": _build_numeric_control_spec(
            UiControlAndStrategyBounds, "mma_band_weight"
        ),
        "apy_percent": _build_numeric_control_spec(
            AccountCreateRequest, "apy_yield", scale=100.0
        ),
        "inherited_initial_divisor": _build_numeric_control_spec(
            AccountCreateRequest, "inherited_initial_divisor"
        ),
        "capex_ongoing_delta": _build_numeric_control_spec(
            CapExItemCreateRequest, "ongoing_annual_spend_delta"
        ),
        "capex_cost": _build_numeric_control_spec(CapExItemCreateRequest, "cost"),
        "model_monetary_signed": _build_numeric_control_spec(
            TransactionCreateRequest, "amount"
        ),
        "model_monetary_nonneg": _build_numeric_control_spec(
            TransactionCreateRequest, "price_per_share"
        ),
        "quickstart_shares": _build_numeric_control_spec(
            QuickStartPositionItem, "shares"
        ),
        "sleeve_weight_pct": _build_numeric_control_spec(
            UiControlAndStrategyBounds, "sleeve_weight_min_step"
        ),
        "whatif_event_amount": _build_numeric_control_spec(
            WhatIfOneTimeEvent, "amount"
        ),
    }

    return {
        "swr_adjustment": swr_adjustment,
        "change_cap": change_cap,
        "withdrawal_floor": withdrawal_floor,
        "mc_runs": mc_runs,
        "slippage_rate_pct": slippage_rate_pct,
        "trend_window": trend_window,
        "stop_loss": stop_loss,
        "swr_target_pct": swr_target_pct,
        "household_size": household_size,
        "state_tax_rate": state_tax_rate,
        "local_tax_rate": local_tax_rate,
        "future_state_year": future_state_year,
        "ss_claim_age": ss_claim_age,
        "pension_start_age": pension_start_age,
        "pension_end_age": pension_end_age,
        "retirement_age": retirement_age,
        "plan_end_age": plan_end_age,
        "legacy_tax_rate_pct": legacy_tax_rate_pct,
        "inflation_rate_pct": inflation_rate_pct,
        "mma_band_weight": mma_band_weight,
        "joint_paycheck_p1_share_pct": joint_paycheck_p1_share_pct,
        "monetary_max": planned_spend_bounds[1],
        "contrib_max": starting_trad_contrib_bounds[1],
        "planned_retirement_spend_max": planned_spend_bounds[1],
        "starting_net_pay_annual_max": starting_net_pay_bounds[1],
        "starting_spending_annual_max": starting_spending_bounds[1],
        "starting_trad_contrib_annual_max": starting_trad_contrib_bounds[1],
        "starting_roth_hsa_contrib_annual_max": starting_roth_contrib_bounds[1],
        "ss_annual_fra_max": ss_fra_bounds[1],
        "spouse_ss_annual_fra_max": spouse_ss_fra_bounds[1],
        "pension_annual_max": pension_bounds[1],
        "spouse_pension_annual_max": spouse_pension_bounds[1],
        "aca_benchmark_premium_max": aca_bounds[1],
        "prior_2yr_magi_max": prior_2yr_magi_bounds[1],
        "prior_1yr_magi_max": prior_1yr_magi_bounds[1],
        "capex_year": capex_year,
        "capex_recurrence_years": capex_recurrence_years,
        "capex_ongoing_delta": capex_ongoing_delta,
        "capex_cost": capex_cost,
        "birth_year_schema": birth_year_schema,
        "birth_year": live_birth_year,
        "age_offset_bounds": age_offset_bounds,
        "apy_percent": apy_percent,
        "inherited_year": inherited_year,
        "inherited_initial_divisor": inherited_initial_divisor,
        "model_monetary_signed": model_monetary_signed,
        "model_monetary_nonneg": model_monetary_nonneg,
        "quickstart_shares": quickstart_shares,
        "sleeve_weight_pct": sleeve_weight_pct,
        "sleeve_weight_min_step": sleeve_weight_step_bounds[0],
        "category_annual_max_dollars": category_annual_max_dollars,
        "whatif_event_year": whatif_event_year,
        "whatif_event_amount": whatif_event_amount,
        "whatif_event_min_abs": whatif_event_min_abs_bounds[0],
        "sankey_top_n": sankey_top_n,
        "register_row_limit": register_row_limit,
        "name_max_len": name_max_len,
        "user_timezone_max_len": user_timezone_max_len,
        "account_name_max_len": account_name_max_len,
        "tracked_tickers_max_len": tracked_tickers_max_len,
        "ticker_max_len": ticker_max_len,
        "register_ticker_max_len": register_ticker_max_len,
        "portfolio_name_max_len": portfolio_name_max_len,
        "saved_strategy_name_max_len": saved_strategy_name_max_len,
        "datafile_name_max_len": datafile_name_max_len,
        "category_key_max_len": category_key_max_len,
        "category_display_name_max_len": category_display_name_max_len,
        "payee_rule_max_len": payee_rule_max_len,
        "institution_max_len": institution_max_len,
        "capex_name_max_len": capex_name_max_len,
        "whatif_event_name_max_len": whatif_event_name_max_len,
        "payee_max_len": payee_max_len,
        "notes_max_len": notes_max_len,
        "tx_memo_max_len": tx_memo_max_len,
        "network_passcode_max_len": network_passcode_max_len,
        "report_custom_text_max_len": report_custom_text_max_len,
        "controls": controls,
    }
