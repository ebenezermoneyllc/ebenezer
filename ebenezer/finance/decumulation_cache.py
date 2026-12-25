"""
Single-Flight LRU Caches for Bellman DP Retirement Solves & Stochastic Wealth Cones.

Provides `SingleFlightState`, `single_flight_lru_cache`, `cached_retirement_solve`,
and `cached_stochastic_cone` with module-level imports of `dp_backward_optimizer`
and `stochastic_tax_engine` in strict topological DAG order.

Author: Paul Dunn
"""

from collections import OrderedDict, namedtuple
from dataclasses import replace
import functools
import inspect
import threading
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ebenezer.config import (
    ACCOUNT_TYPE_ROTH, CALC_DEFAULT_CHANGE_CAP_LOWER, CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_INFLATION_RATE, CALC_DEFAULT_SWR_ADJUSTMENT, CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DEFAULT_BOND_REAL_RETURN_PCT, DEFAULT_BOND_VOLATILITY_PCT, DEFAULT_CASH_REAL_RETURN_PCT,
    DEFAULT_CASH_VOLATILITY_PCT, DEFAULT_MC_SEED, DEFAULT_OPTIMIZATION_GOAL, DecumulationKeys,
    OPTIMIZATION_GOAL_SELF,
)
from ebenezer.progress_tracker import OperationCancelledError, check_progress_cancelled
from ebenezer.finance.asset_location import (
    ASSET_LOCATION_MODE_UNIFORM, normalize_asset_location_mode,
)
from ebenezer.finance.decumulation_models import (
    AccountState, AnnualTrajectoryRow, BeneficiaryAccountSpec, RetirementSchedules,
    StochasticDecumulationConeResult, TaxPlanningProfile, filter_active_expiring_beneficiary_trad,
    has_active_expiring_beneficiary_trad, normalize_age_qcd_schedule, normalize_age_schedule,
    validate_guardrail_params,
)
from ebenezer.finance.beneficiary_sepp_engine import compute_year0_ytd_step_context
from ebenezer.finance.decumulation_cone_engine import Stage1PolicySurface
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.dp_common import (
    DP_PRECISION_HIGH, DP_PRECISION_NOT_APPLICABLE, DP_PRECISION_STANDARD,
    build_deterministic_guardrail_swr_schedule, compute_guardrail_target_spend,
    compute_retiree_effective_tax_rate, compute_tight_dp_grid_envelopes,
    normalize_dp_precision, normalize_spending_policy, quantize_dp_ceiling,
    register_dp_tensor_cache_providers, resolve_dp_precision_config,
    resolve_dp_terminal_valuation, resolve_guardrail_year_spend,
)
from ebenezer.finance import dp_stage1_tensor
from ebenezer.finance.dp_stage1_tensor import solve_backward_induction
from ebenezer.finance.dp_beneficiary_window import (
    BeneficiaryWindow4DResult, WindowYearSpec, compute_beneficiary_4d_grid_bounds,
    solve_beneficiary_window_4d,
)
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.stochastic_tax_engine import simulate_stochastic_decumulation_cone
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE, FILING_STATUS_MARRIED_JOINT, ROTH_PENALTY_FREE_AGE,
    OwnerSeppSchedule, ScheduleADeductionInputs, build_owner_sepp_schedules,
    calculate_beneficiary_rmd_divisor, normalize_filing_status,
)

__all__ = [
    "BEN4D_HIGH_CACHE", "BEN4D_STANDARD_CACHE", "BoundedSingleFlightLruCache", "CacheStats",
    "STAGE1_HIGH_CACHE", "STAGE1_STANDARD_CACHE", "SingleFlightState",
    "WORKING_SEAM_ANCHOR_CACHE", "build_quantized_ben4d_request",
    "build_quantized_stage1_request", "cached_retirement_solve", "cached_stochastic_cone",
    "clear_all_decumulation_caches", "get_stage1_cache_stats", "resolve_cached_ben4d_window",
    "resolve_cached_stage1_surface", "resolve_cached_working_seam_anchor",
    "resolve_effective_retirement_dp_precision", "resolve_retirement_policy_surface",
    "resolve_stage1_retiree_eff_tax_rate", "single_flight_lru_cache",
]

CacheStats = namedtuple("CacheStats", ["hits", "misses", "maxsize", "currsize"])


class SingleFlightState:
    __slots__ = ("event", "has_value", "value", "exc")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.has_value = False
        self.value: Any = None
        self.exc: Optional[BaseException] = None


def single_flight_lru_cache(maxsize: int = 64):
    """
    Wraps `functools.lru_cache` with per-key single-flight coalescing so
    concurrent identical cache misses share a single computation (for both
    successes and exceptions) instead of running duplicate Bellman DP or
    Monte Carlo solves.
    """

    def _decorator(fn):
        cached_fn = functools.lru_cache(maxsize=maxsize)(fn)
        sig = inspect.signature(fn)
        inflight: Dict[Tuple[Any, ...], SingleFlightState] = {}
        inflight_lock = threading.Lock()

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            canonical_vals = tuple(bound.arguments.values())
            flight_key = (fn.__name__, canonical_vals)

            while True:
                with inflight_lock:
                    flight = inflight.get(flight_key)
                    if flight is None:
                        flight = SingleFlightState()
                        inflight[flight_key] = flight
                        is_leader = True
                    else:
                        is_leader = False

                if is_leader:
                    try:
                        val = cached_fn(*canonical_vals)
                        flight.value = val
                        flight.has_value = True
                        return val
                    except BaseException as exc:
                        flight.exc = exc
                        raise
                    finally:
                        with inflight_lock:
                            if inflight.get(flight_key) is flight:
                                inflight.pop(flight_key, None)
                        flight.event.set()
                else:
                    flight.event.wait()
                    if flight.exc is not None:
                        if isinstance(flight.exc, OperationCancelledError):
                            check_progress_cancelled()
                            continue
                        raise flight.exc
                    if flight.has_value:
                        return flight.value
                    return cached_fn(*canonical_vals)

        _wrapper.cache_info = cached_fn.cache_info  # type: ignore[attr-defined]
        _wrapper.cache_clear = cached_fn.cache_clear  # type: ignore[attr-defined]
        return _wrapper

    return _decorator


class BoundedSingleFlightLruCache:
    """
    Thread-safe bounded single-flight LRU cache with non-mutating `.contains(key)` probes
    for zero-cost sticky high-precision Stage-1 tensor promotion and Cooperative Cancellation
    isolation (`OperationCancelledError` never poisons cache state or non-cancelled followers).
    """

    def __init__(self, maxsize: int) -> None:
        self._maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._store: "OrderedDict[Any, Any]" = OrderedDict()
        self._inflight: Dict[Any, SingleFlightState] = {}
        self._hits = 0
        self._misses = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def contains(self, key: Any) -> bool:
        """Non-mutating membership check (does not compute or alter hit/miss counters)."""
        with self._lock:
            return key in self._store

    def peek(self, key: Any) -> Tuple[bool, Any]:
        """Non-mutating value lookup (does not compute, reorder LRU, or alter hit/miss counters)."""
        with self._lock:
            if key in self._store:
                return True, self._store[key]
            return False, None

    def get_if_present(self, key: Any) -> Tuple[bool, Any]:
        """Fetches an existing entry and records a cache hit without triggering computation."""
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._hits += 1
                return True, self._store[key]
            return False, None

    def get_or_compute(self, key: Any, compute_fn: Callable[[], Any]) -> Any:
        while True:
            with self._lock:
                if key in self._store:
                    self._store.move_to_end(key)
                    self._hits += 1
                    return self._store[key]
                flight = self._inflight.get(key)
                if flight is None:
                    self._misses += 1
                    flight = SingleFlightState()
                    self._inflight[key] = flight
                    is_leader = True
                else:
                    is_leader = False

            if is_leader:
                try:
                    val = compute_fn()
                    with self._lock:
                        self._store[key] = val
                        self._store.move_to_end(key)
                        while len(self._store) > self._maxsize:
                            self._store.popitem(last=False)
                    flight.value = val
                    flight.has_value = True
                    return val
                except BaseException as exc:
                    flight.exc = exc
                    raise
                finally:
                    with self._lock:
                        if self._inflight.get(key) is flight:
                            self._inflight.pop(key, None)
                    flight.event.set()
            else:
                flight.event.wait()
                if flight.exc is not None:
                    if isinstance(flight.exc, OperationCancelledError):
                        check_progress_cancelled()
                        continue
                    raise flight.exc
                if flight.has_value:
                    with self._lock:
                        self._hits += 1
                    return flight.value

    def cache_info(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                maxsize=self._maxsize,
                currsize=len(self._store),
            )

    def cache_clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0


STAGE1_STANDARD_CACHE = BoundedSingleFlightLruCache(maxsize=6)
STAGE1_HIGH_CACHE = BoundedSingleFlightLruCache(maxsize=3)
BEN4D_STANDARD_CACHE = BoundedSingleFlightLruCache(maxsize=4)
BEN4D_HIGH_CACHE = BoundedSingleFlightLruCache(maxsize=2)
WORKING_SEAM_ANCHOR_CACHE = BoundedSingleFlightLruCache(maxsize=6)


def _round_quantum(value: float, quantum: float) -> float:
    return float(round(float(value) / quantum) * quantum)


def _round_opt_quantum(value: Optional[float], quantum: float) -> Optional[float]:
    if value is None:
        return None
    return float(max(0.0, round(float(value) / quantum) * quantum))


def _quantize_schedule_a(
    sa: Optional[ScheduleADeductionInputs],
) -> Optional[ScheduleADeductionInputs]:
    if sa is None:
        return None
    return ScheduleADeductionInputs(
        property_tax=max(0.0, _round_quantum(sa.property_tax, 100.0)),
        mortgage_interest=max(0.0, _round_quantum(sa.mortgage_interest, 100.0)),
        charitable=max(0.0, _round_quantum(sa.charitable, 100.0)),
        medical=max(0.0, _round_quantum(sa.medical, 100.0)),
    )


def _quantize_schedule_a_by_year(
    sa_by_yr: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]],
) -> Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]]:
    if not sa_by_yr:
        return None
    items: List[Tuple[int, ScheduleADeductionInputs]] = []
    for yr, sa_item in sorted(sa_by_yr, key=lambda x: int(x[0])):
        q_item = _quantize_schedule_a(sa_item)
        if q_item is not None:
            items.append((int(yr), q_item))
    return tuple(items) if items else None


def build_quantized_stage1_request(
    *,
    tier: str,
    has_aca_bridge: bool,
    is_short_pre65_bridge: bool,
    has_meaningful_roth: bool,
    stage1_kwargs: Dict[str, Any],
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """
    Constructs the quantized `Stage1Key` and corresponding Stage-1 kwargs so minor checking,
    savings, and credit-card register edits reuse the cached 3D continuation surface while
    Stage-2 forward playback stays 100% cent-exact.
    """
    norm_tier = normalize_dp_precision(tier, strict=True)
    tier_cfg = resolve_dp_precision_config(norm_tier)
    do_conv = bool(stage1_kwargs["do_conversions"])

    q_max_trad = quantize_dp_ceiling(float(stage1_kwargs["grid_max_trad"]))
    q_max_roth = quantize_dp_ceiling(float(stage1_kwargs["grid_max_roth"]))
    q_max_cash = quantize_dp_ceiling(float(stage1_kwargs["grid_max_cash"]))

    q_step_trad = tier_cfg.resolve_trad_step(q_max_trad, do_conversions=do_conv)
    q_step_roth = tier_cfg.resolve_roth_step(
        q_max_roth,
        do_conversions=do_conv,
        is_short_pre65_bridge=bool(is_short_pre65_bridge),
    )
    q_step_cash = tier_cfg.resolve_cash_step(q_max_cash, do_conversions=do_conv)
    q_roth_knee, q_roth_fine_step = tier_cfg.resolve_fine_roth_knee(
        cur_max_roth=q_max_roth,
        cur_step_roth=q_step_roth,
        cur_step_trad=q_step_trad,
        has_aca_bridge=bool(has_aca_bridge),
        has_meaningful_roth=bool(has_meaningful_roth),
    )

    raw_target_spend = float(stage1_kwargs["target_spend"])
    q_target_spend = max(0.0, _round_quantum(raw_target_spend, 500.0))
    spend_shift = q_target_spend - raw_target_spend

    q_spend_items: List[Tuple[int, float]] = []
    raw_spend_sched = stage1_kwargs.get("age_spend_schedule")
    if raw_spend_sched:
        for a_k, s_v in sorted(raw_spend_sched.items()):
            q_sv = max(0.0, _round_quantum(float(s_v) + spend_shift, 500.0))
            if abs(q_sv - q_target_spend) > 1e-6:
                q_spend_items.append((int(a_k), q_sv))
    q_spend_tuple = tuple(q_spend_items)

    q_nontax_items: List[Tuple[int, float]] = []
    raw_nontax_sched = stage1_kwargs.get("age_nontaxable_inflow_schedule")
    if raw_nontax_sched:
        for a_k, n_v in sorted(raw_nontax_sched.items()):
            q_nv = max(0.0, _round_quantum(float(n_v), 500.0))
            if q_nv > 0.0:
                q_nontax_items.append((int(a_k), q_nv))
    q_nontax_tuple = tuple(q_nontax_items)

    q_supp_items: List[Tuple[int, float]] = []
    raw_supp_sched = stage1_kwargs.get("age_supplemental_income_schedule")
    if raw_supp_sched:
        for a_k, u_v in sorted(raw_supp_sched.items()):
            q_uv = max(0.0, _round_quantum(float(u_v), 500.0))
            if q_uv > 0.0:
                q_supp_items.append((int(a_k), q_uv))
    q_supp_tuple = tuple(q_supp_items)

    q_qcd_items: List[Tuple[int, float, float]] = []
    raw_qcd_sched = stage1_kwargs.get("age_qcd_schedule")
    if raw_qcd_sched:
        for a_k, (q1, q2) in sorted(raw_qcd_sched.items()):
            qq1 = round(float(q1), 2)
            qq2 = round(float(q2), 2)
            if qq1 > 0.0 or qq2 > 0.0:
                q_qcd_items.append((int(a_k), qq1, qq2))
    q_qcd_tuple = tuple(q_qcd_items)

    q_basis_pct = max(
        0.0,
        min(100.0, round(float(stage1_kwargs["taxable_basis_pct"]) * 2.0) / 2.0),
    )
    q_cash_pct = max(0.0, min(1.0, round(float(stage1_kwargs["cash_percent_cash"]), 2)))
    raw_yield = stage1_kwargs.get("taxable_interest_yield_rate")
    q_yield = (
        max(0.0, round(float(raw_yield) * 2000.0) / 2000.0)
        if raw_yield is not None
        else None
    )
    q_yng_share = max(
        0.0,
        min(1.0, round(float(stage1_kwargs["younger_spouse_trad_share"]) * 200.0) / 200.0),
    )
    q_p_qcd_inelig = max(
        0.0,
        min(1.0, round(float(stage1_kwargs.get("primary_qcd_ineligible_share", 0.0)) * 200.0) / 200.0),
    )
    q_y_qcd_inelig = max(
        0.0,
        min(1.0, round(float(stage1_kwargs.get("younger_qcd_ineligible_share", 0.0)) * 200.0) / 200.0),
    )

    norm_policy = str(stage1_kwargs["spending_policy"])
    val_swr_adj = round(float(stage1_kwargs["swr_adjustment"]), 6)
    val_cap_up = round(float(stage1_kwargs["change_cap_upper"]), 6)
    val_cap_down = round(float(stage1_kwargs["change_cap_lower"]), 6)
    val_floor = round(float(stage1_kwargs["withdrawal_floor"]), 6)
    use_dyn = bool(
        norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC and val_swr_adj > 0.0
    )
    raw_init_tot = stage1_kwargs.get("initial_total_balance")
    q_init_total = (
        max(0.0, _round_quantum(float(raw_init_tot or 0.0), 10_000.0)) if use_dyn else 0.0
    )

    ret_age = int(stage1_kwargs["retirement_age"])
    fin_age = int(stage1_kwargs["final_age"])
    cur_yr = int(stage1_kwargs["current_year"])
    by_val = int(stage1_kwargs["birth_year"]) if stage1_kwargs.get("birth_year") is not None else None
    sby_val = (
        int(stage1_kwargs["spouse_birth_year"])
        if stage1_kwargs.get("spouse_birth_year") is not None
        else None
    )
    sp_diff = int(stage1_kwargs["spouse_age_diff"])
    norm_fs = normalize_filing_status(str(stage1_kwargs["filing_status"]))
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    eff_sp_diff = sp_diff if is_mfj else 0
    hh_size = int(stage1_kwargs["household_size"])
    st_code = str(stage1_kwargs["state"]).strip().upper()
    st_rate = round(float(stage1_kwargs["state_tax_rate"]), 6)
    mkt_prem = round(float(stage1_kwargs["market_premium"]), 2)
    avoid_med = bool(stage1_kwargs["avoid_medicaid"])
    opt_goal = str(stage1_kwargs["optimization_goal"])
    ext_sb = bool(stage1_kwargs.get("extend_senior_bonus", False))
    p_end = int(stage1_kwargs["primary_end_age"]) if stage1_kwargs.get("primary_end_age") is not None else None
    s_end = int(stage1_kwargs["spouse_end_age"]) if stage1_kwargs.get("spouse_end_age") is not None else None

    en_sepp = bool(stage1_kwargs["enable_sepp"])
    init_p_sepp = stage1_kwargs.get("initial_primary_sepp")
    init_s_sepp = stage1_kwargs.get("initial_spouse_sepp")
    prim_needs_sepp = (init_p_sepp is None) and (ret_age < ROTH_PENALTY_FREE_AGE)
    sp_needs_sepp = (
        is_mfj
        and (init_s_sepp is None)
        and ((ret_age + eff_sp_diff) < ROTH_PENALTY_FREE_AGE)
    )
    needs_trad_ref = bool(
        (en_sepp and (prim_needs_sepp or sp_needs_sepp))
        or (
            q_qcd_tuple
            and (0.0 < q_p_qcd_inelig < 1.0 or 0.0 < q_y_qcd_inelig < 1.0)
        )
    )
    q_init_trad_sepp = (
        max(0.0, _round_quantum(float(stage1_kwargs.get("initial_trad_for_sepp", 0.0)), 5_000.0))
        if needs_trad_ref
        else 0.0
    )

    actual_by = by_val if by_val is not None else (cur_yr - ret_age)
    eff_sby = sby_val if (is_mfj and sby_val is not None) else (actual_by - eff_sp_diff)
    probe_prof = TaxPlanningProfile(
        filing_status=norm_fs,
        household_size=hh_size,
        state=st_code,
        state_tax_rate=st_rate,
        spouse_age_diff=eff_sp_diff,
        birth_year=actual_by,
        spouse_birth_year=eff_sby if is_mfj else None,
        primary_end_age=p_end,
        spouse_end_age=s_end if is_mfj else None,
    )
    has_senior_yr0 = probe_prof.num_seniors_at_age(ret_age) > 0
    has_senior_yr1 = ((ret_age + 1) < fin_age) and (probe_prof.num_seniors_at_age(ret_age + 1) > 0)
    raw_p2_magi = stage1_kwargs.get("prior_2yr_magi")
    raw_p1_magi = stage1_kwargs.get("prior_1yr_magi")
    q_p2_magi = (
        _round_opt_quantum(raw_p2_magi, 500.0)
        if (has_senior_yr0 or (has_senior_yr1 and raw_p1_magi is None))
        else None
    )
    q_p1_magi = _round_opt_quantum(raw_p1_magi, 500.0) if has_senior_yr1 else None
    q_p_rmd_base = _round_opt_quantum(stage1_kwargs.get("initial_primary_rmd_base"), 100.0)
    q_y_rmd_base = _round_opt_quantum(stage1_kwargs.get("initial_younger_rmd_base"), 100.0)
    q_p_emp_base = _round_opt_quantum(stage1_kwargs.get("initial_primary_emp_rmd_base"), 100.0)
    q_y_emp_base = _round_opt_quantum(stage1_kwargs.get("initial_younger_emp_rmd_base"), 100.0)

    q_p_qcd_ytd = max(0.0, _round_quantum(float(stage1_kwargs.get("initial_primary_qcd_ytd", 0.0)), 100.0))
    q_y_qcd_ytd = max(0.0, _round_quantum(float(stage1_kwargs.get("initial_younger_qcd_ytd", 0.0)), 100.0))
    q_p_rmd_ytd = max(0.0, _round_quantum(float(stage1_kwargs.get("initial_primary_rmd_ytd", 0.0)), 100.0))
    q_y_rmd_ytd = max(0.0, _round_quantum(float(stage1_kwargs.get("initial_younger_rmd_ytd", 0.0)), 100.0))
    q_p_emp_ytd = _round_opt_quantum(stage1_kwargs.get("initial_primary_emp_rmd_ytd"), 100.0)
    q_y_emp_ytd = _round_opt_quantum(stage1_kwargs.get("initial_younger_emp_rmd_ytd"), 100.0)
    q_p_conv_ytd = max(
        0.0, _round_quantum(float(stage1_kwargs.get("initial_primary_roth_converted_ytd", 0.0)), 100.0)
    )
    q_y_conv_ytd = max(
        0.0, _round_quantum(float(stage1_kwargs.get("initial_younger_roth_converted_ytd", 0.0)), 100.0)
    )
    q_p_sepp_ytd = max(0.0, _round_quantum(float(stage1_kwargs.get("initial_primary_sepp_ytd", 0.0)), 100.0))
    q_y_sepp_ytd = max(0.0, _round_quantum(float(stage1_kwargs.get("initial_younger_sepp_ytd", 0.0)), 100.0))
    q_ord_ytd = _round_opt_quantum(stage1_kwargs.get("initial_realized_ordinary_income_ytd"), 100.0)

    q_real_return = round(float(stage1_kwargs["real_return"]), 6)
    q_inflation = round(float(stage1_kwargs["inflation_rate"]), 6)
    q_legacy_tax = round(float(stage1_kwargs["legacy_tax_rate"]), 6)
    q_ret_eff_tax = (
        round(max(0.0, min(0.37, float(stage1_kwargs.get("retiree_eff_tax_rate", 0.0)))), 3)
        if opt_goal == OPTIMIZATION_GOAL_SELF
        else 0.0
    )
    raw_rhf = stage1_kwargs.get("roth_heir_factor")
    q_roth_heir = round(float(raw_rhf), 6) if raw_rhf is not None else None
    q_supp_scalar = max(0.0, _round_quantum(float(stage1_kwargs.get("supplemental_income", 0.0)), 500.0))
    q_supp_start = int(stage1_kwargs.get("supplemental_income_start_age", 0)) if q_supp_scalar > 0.0 else 0
    q_supp_end = int(stage1_kwargs.get("supplemental_income_end_age", 95)) if q_supp_scalar > 0.0 else 95

    ss_b1 = round(float(stage1_kwargs["ss_benefit"]), 2)
    ss_s1 = int(stage1_kwargs["ss_start_age"])
    ss_b2 = round(float(stage1_kwargs["spouse_ss_benefit"]), 2)
    ss_s2 = int(stage1_kwargs["spouse_ss_start_age"])
    pia_1 = round(float(stage1_kwargs.get("ss_pia_1", 0.0)), 2)
    pia_2 = round(float(stage1_kwargs.get("ss_pia_2", 0.0)), 2)

    q_local_rate = round(max(0.0, float(stage1_kwargs.get("local_tax_rate", 0.0))), 6)
    raw_flat_st = stage1_kwargs.get("flat_state_tax_rate_override")
    q_flat_st = round(max(0.0, float(raw_flat_st)), 6) if raw_flat_st is not None else None
    q_fut_state = str(stage1_kwargs.get("future_state") or "").strip().upper()
    raw_fut_yr = stage1_kwargs.get("future_state_year")
    q_fut_yr = int(raw_fut_yr) if (q_fut_state and raw_fut_yr is not None) else None
    q_sched_a = _quantize_schedule_a(stage1_kwargs.get("schedule_a"))
    q_sched_a_by_yr = _quantize_schedule_a_by_year(stage1_kwargs.get("schedule_a_by_year"))
    q_ext_salt = bool(stage1_kwargs.get("extend_salt_cap", False))
    q_loc_mode = normalize_asset_location_mode(
        stage1_kwargs.get("asset_location_mode", ASSET_LOCATION_MODE_UNIFORM)
    )
    q_w_stock = round(max(0.0, float(stage1_kwargs.get("w_stock", 1.0))), 4)
    q_w_bond = round(max(0.0, float(stage1_kwargs.get("w_bond", 0.0))), 4)
    q_w_cash = round(max(0.0, float(stage1_kwargs.get("w_cash", 0.0))), 4)
    q_r_bond = round(float(stage1_kwargs.get("r_bond", 0.0)), 6)
    q_r_cash = round(float(stage1_kwargs.get("r_cash", 0.0)), 6)
    raw_y_bond = stage1_kwargs.get("y_bond")
    q_y_bond = round(max(0.0, float(raw_y_bond)), 6) if raw_y_bond is not None else None
    raw_y_cash = stage1_kwargs.get("y_cash")
    q_y_cash = round(max(0.0, float(raw_y_cash)), 6) if raw_y_cash is not None else None
    q_y_div = round(max(0.0, float(stage1_kwargs.get("y_stock_div", 0.0))), 6)
    min_start_owner_age = min(ret_age, ret_age + eff_sp_diff) if is_mfj else ret_age
    q_init_roth_basis = (
        _round_opt_quantum(stage1_kwargs.get("initial_roth_contrib_basis"), 500.0)
        if min_start_owner_age < ROTH_PENALTY_FREE_AGE
        else None
    )

    stage1_key: Tuple[Any, ...] = (
        norm_tier,
        q_max_trad,
        q_max_roth,
        q_max_cash,
        round(q_step_trad, 4),
        round(q_step_roth, 4),
        round(q_step_cash, 4),
        round(q_roth_knee, 2),
        round(q_roth_fine_step, 4),
        ret_age,
        fin_age,
        cur_yr,
        by_val,
        sby_val,
        sp_diff,
        norm_fs,
        hh_size,
        st_code,
        st_rate,
        mkt_prem,
        avoid_med,
        do_conv,
        en_sepp,
        init_p_sepp,
        init_s_sepp,
        q_init_trad_sepp,
        q_target_spend,
        q_spend_tuple,
        q_nontax_tuple,
        q_supp_tuple,
        q_supp_scalar,
        q_supp_start,
        q_supp_end,
        ss_b1,
        ss_s1,
        ss_b2,
        ss_s2,
        pia_1,
        pia_2,
        q_yng_share,
        q_basis_pct,
        q_cash_pct,
        q_yield,
        q_real_return,
        q_inflation,
        opt_goal,
        q_legacy_tax,
        q_ret_eff_tax,
        q_roth_heir,
        ext_sb,
        p_end,
        s_end,
        norm_policy,
        val_swr_adj,
        val_cap_up,
        val_cap_down,
        val_floor,
        q_init_total,
        q_p2_magi,
        q_p1_magi,
        q_p_rmd_base,
        q_y_rmd_base,
        q_p_emp_base,
        q_y_emp_base,
        q_qcd_tuple,
        q_p_qcd_inelig,
        q_y_qcd_inelig,
        q_p_qcd_ytd,
        q_y_qcd_ytd,
        q_p_rmd_ytd,
        q_y_rmd_ytd,
        q_p_emp_ytd,
        q_y_emp_ytd,
        q_p_conv_ytd,
        q_y_conv_ytd,
        q_p_sepp_ytd,
        q_y_sepp_ytd,
        q_ord_ytd,
        q_local_rate,
        q_flat_st,
        q_fut_state,
        q_fut_yr,
        q_sched_a,
        q_sched_a_by_yr,
        q_ext_salt,
        q_loc_mode,
        q_w_stock,
        q_w_bond,
        q_w_cash,
        q_r_bond,
        q_r_cash,
        q_y_bond,
        q_y_cash,
        q_y_div,
        q_init_roth_basis,
    )

    quantized_kwargs: Dict[str, Any] = {
        "retirement_age": ret_age,
        "final_age": fin_age,
        "target_spend": q_target_spend,
        "real_return": q_real_return,
        "ss_benefit": ss_b1,
        "ss_start_age": ss_s1,
        "spouse_ss_benefit": ss_b2,
        "spouse_ss_start_age": ss_s2,
        "younger_spouse_trad_share": q_yng_share,
        "household_size": hh_size,
        "state": st_code,
        "filing_status": norm_fs,
        "market_premium": mkt_prem,
        "spouse_age_diff": sp_diff,
        "cash_percent_cash": q_cash_pct,
        "taxable_interest_yield_rate": q_yield,
        "avoid_medicaid": avoid_med,
        "legacy_tax_rate": q_legacy_tax,
        "optimization_goal": opt_goal,
        "retiree_eff_tax_rate": q_ret_eff_tax,
        "roth_heir_factor": q_roth_heir,
        "grid_max_trad": q_max_trad,
        "grid_max_roth": q_max_roth,
        "grid_max_cash": q_max_cash,
        "grid_step_trad": q_step_trad,
        "grid_step_roth": q_step_roth,
        "grid_step_cash": q_step_cash,
        "supplemental_income": q_supp_scalar,
        "supplemental_income_start_age": q_supp_start,
        "supplemental_income_end_age": q_supp_end,
        "enable_sepp": en_sepp,
        "initial_trad_for_sepp": q_init_trad_sepp,
        "do_conversions": do_conv,
        "current_year": cur_yr,
        "state_tax_rate": st_rate,
        "taxable_basis_pct": q_basis_pct,
        "inflation_rate": q_inflation,
        "age_spend_schedule": dict(q_spend_tuple) if q_spend_tuple else None,
        "age_nontaxable_inflow_schedule": dict(q_nontax_tuple) if q_nontax_tuple else None,
        "age_supplemental_income_schedule": dict(q_supp_tuple) if q_supp_tuple else None,
        "birth_year": by_val,
        "spouse_birth_year": sby_val,
        "roth_fine_knee": q_roth_knee,
        "roth_fine_step": q_roth_fine_step,
        "extend_senior_bonus": ext_sb,
        "primary_end_age": p_end,
        "spouse_end_age": s_end,
        "initial_primary_sepp": init_p_sepp,
        "initial_spouse_sepp": init_s_sepp,
        "initial_primary_rmd_base": q_p_rmd_base,
        "initial_younger_rmd_base": q_y_rmd_base,
        "initial_primary_emp_rmd_base": q_p_emp_base,
        "initial_younger_emp_rmd_base": q_y_emp_base,
        "prior_2yr_magi": q_p2_magi,
        "prior_1yr_magi": q_p1_magi,
        "spending_policy": norm_policy,
        "swr_adjustment": val_swr_adj,
        "change_cap_upper": val_cap_up,
        "change_cap_lower": val_cap_down,
        "withdrawal_floor": val_floor,
        "initial_total_balance": q_init_total,
        "ss_pia_1": pia_1,
        "ss_pia_2": pia_2,
        "age_qcd_schedule": {a: (q1, q2) for a, q1, q2 in q_qcd_tuple} if q_qcd_tuple else None,
        "primary_qcd_ineligible_share": q_p_qcd_inelig,
        "younger_qcd_ineligible_share": q_y_qcd_inelig,
        "initial_primary_qcd_ytd": q_p_qcd_ytd,
        "initial_younger_qcd_ytd": q_y_qcd_ytd,
        "initial_primary_rmd_ytd": q_p_rmd_ytd,
        "initial_younger_rmd_ytd": q_y_rmd_ytd,
        "initial_primary_emp_rmd_ytd": q_p_emp_ytd,
        "initial_younger_emp_rmd_ytd": q_y_emp_ytd,
        "initial_primary_roth_converted_ytd": q_p_conv_ytd,
        "initial_younger_roth_converted_ytd": q_y_conv_ytd,
        "initial_primary_sepp_ytd": q_p_sepp_ytd,
        "initial_younger_sepp_ytd": q_y_sepp_ytd,
        "initial_realized_ordinary_income_ytd": q_ord_ytd,
        "local_tax_rate": q_local_rate,
        "flat_state_tax_rate_override": q_flat_st,
        "future_state": q_fut_state,
        "future_state_year": q_fut_yr,
        "schedule_a": q_sched_a,
        "schedule_a_by_year": q_sched_a_by_yr,
        "extend_salt_cap": q_ext_salt,
        "asset_location_mode": q_loc_mode,
        "w_stock": q_w_stock,
        "w_bond": q_w_bond,
        "w_cash": q_w_cash,
        "r_bond": q_r_bond,
        "r_cash": q_r_cash,
        "y_bond": q_y_bond,
        "y_cash": q_y_cash,
        "y_stock_div": q_y_div,
        "initial_roth_contrib_basis": q_init_roth_basis,
        "user_timezone": stage1_kwargs.get("user_timezone"),
    }
    return stage1_key, quantized_kwargs


def _quantize_window_year_spec(ys: WindowYearSpec) -> WindowYearSpec:
    return replace(
        ys,
        earned_income=max(0.0, _round_quantum(ys.earned_income, 500.0)),
        pension_income=max(0.0, _round_quantum(ys.pension_income, 500.0)),
        ss_income=max(0.0, _round_quantum(ys.ss_income, 500.0)),
        supplemental_income=max(0.0, _round_quantum(ys.supplemental_income, 500.0)),
        nontaxable_inflow=max(0.0, _round_quantum(ys.nontaxable_inflow, 500.0)),
        target_spend=max(0.0, _round_quantum(ys.target_spend, 500.0)),
        r_ret=round(float(ys.r_ret), 6),
        market_premium=round(float(ys.market_premium), 2),
        irmaa_disc_2=round(float(ys.irmaa_disc_2), 6),
        primary_rmd_exempt_bal=max(0.0, _round_quantum(ys.primary_rmd_exempt_bal, 500.0)),
        younger_rmd_exempt_bal=max(0.0, _round_quantum(ys.younger_rmd_exempt_bal, 500.0)),
        auto_trad_contrib=max(0.0, _round_quantum(ys.auto_trad_contrib, 500.0)),
        auto_roth_hsa_contrib=max(0.0, _round_quantum(ys.auto_roth_hsa_contrib, 500.0)),
        ben_roth_mandatory_payout=max(0.0, _round_quantum(ys.ben_roth_mandatory_payout, 500.0)),
        stretch_ben_trad_rmd=max(0.0, _round_quantum(ys.stretch_ben_trad_rmd, 500.0)),
        planned_qcd_primary=round(float(ys.planned_qcd_primary), 2),
        planned_qcd_younger=round(float(ys.planned_qcd_younger), 2),
        primary_qcd_ytd=max(0.0, _round_quantum(ys.primary_qcd_ytd, 100.0)),
        younger_qcd_ytd=max(0.0, _round_quantum(ys.younger_qcd_ytd, 100.0)),
        primary_rmd_ytd=max(0.0, _round_quantum(ys.primary_rmd_ytd, 100.0)),
        younger_rmd_ytd=max(0.0, _round_quantum(ys.younger_rmd_ytd, 100.0)),
        primary_roth_converted_ytd=max(0.0, _round_quantum(ys.primary_roth_converted_ytd, 100.0)),
        younger_roth_converted_ytd=max(0.0, _round_quantum(ys.younger_roth_converted_ytd, 100.0)),
        primary_sepp_ytd=max(0.0, _round_quantum(ys.primary_sepp_ytd, 100.0)),
        younger_sepp_ytd=max(0.0, _round_quantum(ys.younger_sepp_ytd, 100.0)),
        primary_rmd_base_override=_round_opt_quantum(ys.primary_rmd_base_override, 100.0),
        younger_rmd_base_override=_round_opt_quantum(ys.younger_rmd_base_override, 100.0),
        primary_emp_rmd_base_override=_round_opt_quantum(ys.primary_emp_rmd_base_override, 100.0),
        younger_emp_rmd_base_override=_round_opt_quantum(ys.younger_emp_rmd_base_override, 100.0),
        primary_emp_rmd_ytd=_round_opt_quantum(ys.primary_emp_rmd_ytd, 100.0),
        younger_emp_rmd_ytd=_round_opt_quantum(ys.younger_emp_rmd_ytd, 100.0),
        realized_ordinary_income_ytd=max(0.0, _round_quantum(ys.realized_ordinary_income_ytd, 100.0)),
    )


def build_quantized_ben4d_request(
    *,
    tier: str,
    year_specs: Sequence[WindowYearSpec],
    profile: TaxPlanningProfile,
    expiring_trad_specs: Sequence[BeneficiaryAccountSpec],
    init_trad_bal: float,
    init_roth_bal: float,
    init_cash_bal: float,
    init_ben_balances: Dict[int, float],
    init_rmd_bases: Dict[int, float],
    post_ben_age: Optional[int],
    stage1_cache_key: Optional[Tuple[Any, ...]],
    grid_t_3d_max: Optional[float],
    grid_r_3d_max: Optional[float],
    grid_c_3d_max: Optional[float],
    legacy_tax_rate: float,
    roth_heir_factor: Optional[float],
    optimization_goal: Optional[str],
    taxable_basis_pct: float,
    retiree_eff_tax_rate: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    net_spend_by_year: Optional[Dict[int, float]] = None,
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """Constructs quantized 4D Beneficiary window cache key and quantized solver kwargs."""
    norm_tier = normalize_dp_precision(tier, strict=True)
    tier_cfg = resolve_dp_precision_config(norm_tier)
    n_t, n_r, n_c, n_b = tier_cfg.ben_4d_dims

    q_year_specs = tuple(_quantize_window_year_spec(ys) for ys in year_specs)
    q_ben_bals = {
        int(k): max(0.0, _round_quantum(float(v), 500.0)) for k, v in init_ben_balances.items()
    }
    q_rmd_bases = {
        int(k): max(0.0, _round_quantum(float(v), 100.0)) for k, v in init_rmd_bases.items()
    }
    q_max_t, q_max_r, q_max_c, q_max_b = compute_beneficiary_4d_grid_bounds(
        year_specs=q_year_specs,
        expiring_trad_specs=expiring_trad_specs,
        init_trad_bal=init_trad_bal,
        init_roth_bal=init_roth_bal,
        init_cash_bal=init_cash_bal,
        init_ben_balances=q_ben_bals,
        grid_t_3d_max=grid_t_3d_max,
        grid_r_3d_max=grid_r_3d_max,
        grid_c_3d_max=grid_c_3d_max,
        quantize=True,
    )
    q_basis_pct = max(0.0, min(100.0, round(float(taxable_basis_pct) * 2.0) / 2.0))
    q_cash_pct = max(0.0, min(1.0, round(float(profile.cash_percent_cash), 2)))
    q_yield = (
        max(0.0, round(float(profile.taxable_interest_yield_rate) * 2000.0) / 2000.0)
        if profile.taxable_interest_yield_rate is not None
        else None
    )
    q_yng_share = max(0.0, min(1.0, round(float(profile.younger_spouse_trad_share) * 200.0) / 200.0))
    q_p_inelig = max(0.0, min(1.0, round(float(profile.primary_qcd_ineligible_share) * 200.0) / 200.0))
    q_y_inelig = max(0.0, min(1.0, round(float(profile.younger_qcd_ineligible_share) * 200.0) / 200.0))
    q_loc_rate = round(max(0.0, float(profile.local_tax_rate)), 6)
    q_flat_st = (
        round(max(0.0, float(profile.flat_state_tax_rate_override)), 6)
        if profile.flat_state_tax_rate_override is not None
        else None
    )
    q_fut_st = str(profile.future_state or "").strip().upper()
    q_fut_yr = int(profile.future_state_year) if (q_fut_st and profile.future_state_year is not None) else None
    q_sa = _quantize_schedule_a(profile.schedule_a)
    q_sa_by_yr = _quantize_schedule_a_by_year(profile.schedule_a_by_year)
    q_ext_salt = bool(profile.extend_salt_cap)
    q_loc_mode = normalize_asset_location_mode(profile.asset_location_mode)
    q_ws = round(max(0.0, float(profile.w_stock)), 4)
    q_wb = round(max(0.0, float(profile.w_bond)), 4)
    q_wc = round(max(0.0, float(profile.w_cash)), 4)
    q_rb = round(float(profile.r_bond), 6)
    q_rc = round(float(profile.r_cash), 6)
    q_yb = round(max(0.0, float(profile.y_bond)), 6) if profile.y_bond is not None else None
    q_yc = round(max(0.0, float(profile.y_cash)), 6) if profile.y_cash is not None else None
    q_yd = round(max(0.0, float(profile.y_stock_div)), 6)
    q_ret_eff_4d = (
        round(max(0.0, min(0.37, float(retiree_eff_tax_rate))), 3)
        if optimization_goal == OPTIMIZATION_GOAL_SELF
        else 0.0
    )
    q_prof_leg = (
        q_ret_eff_4d
        if optimization_goal == OPTIMIZATION_GOAL_SELF
        else round(float(profile.legacy_tax_rate), 6)
    )
    q_profile = replace(
        profile,
        legacy_tax_rate=q_prof_leg,
        cash_percent_cash=q_cash_pct,
        taxable_interest_yield_rate=q_yield,
        younger_spouse_trad_share=q_yng_share,
        primary_qcd_ineligible_share=q_p_inelig,
        younger_qcd_ineligible_share=q_y_inelig,
        local_tax_rate=q_loc_rate,
        flat_state_tax_rate_override=q_flat_st,
        future_state=q_fut_st,
        future_state_year=q_fut_yr,
        schedule_a=q_sa,
        schedule_a_by_year=q_sa_by_yr,
        extend_salt_cap=q_ext_salt,
        asset_location_mode=q_loc_mode,
        w_stock=q_ws,
        w_bond=q_wb,
        w_cash=q_wc,
        r_bond=q_rb,
        r_cash=q_rc,
        y_bond=q_yb,
        y_cash=q_yc,
        y_stock_div=q_yd,
    )
    exp_specs_sig = tuple(
        (
            int(s.account_id),
            str(s.owner),
            str(s.tax_type),
            str(s.rule),
            s.death_year,
            s.final_year,
            s.beneficiary_birth_year,
            bool(s.recalc_spouse),
            round(float(s.initial_divisor_override), 4)
            if s.initial_divisor_override is not None
            else None,
            _round_quantum(float(s.ytd_rmd_withdrawn), 100.0),
            _round_quantum(float(s.eligible_ytd_qcd_distributed), 100.0),
        )
        for s in expiring_trad_specs
    )
    profile_sig = (
        str(q_profile.filing_status),
        int(q_profile.household_size),
        str(q_profile.state).strip().upper(),
        round(float(q_profile.state_tax_rate), 6),
        round(float(q_profile.per_person_aca_premium), 2),
        bool(q_profile.avoid_medicaid),
        int(q_profile.spouse_age_diff),
        q_yng_share,
        q_profile.birth_year,
        q_profile.spouse_birth_year,
        q_cash_pct,
        bool(q_profile.enable_sepp),
        round(float(q_profile.inflation_rate), 6),
        str(q_profile.optimization_goal),
        round(float(q_profile.legacy_tax_rate), 6),
        bool(q_profile.extend_senior_bonus),
        q_profile.primary_end_age,
        q_profile.spouse_end_age,
        q_yield,
        q_p_inelig,
        q_y_inelig,
        bool(q_profile.primary_is_person_2),
        q_loc_rate,
        q_flat_st,
        q_fut_st,
        q_fut_yr,
        q_sa,
        q_sa_by_yr,
        q_ext_salt,
        q_loc_mode,
        q_ws,
        q_wb,
        q_wc,
        q_rb,
        q_rc,
        q_yb,
        q_yc,
        q_yd,
    )
    q_leg_rate = round(float(legacy_tax_rate), 6)
    q_rhf = round(float(roth_heir_factor), 6) if roth_heir_factor is not None else None
    q_init_rb = _round_opt_quantum(initial_roth_contrib_basis, 500.0)
    q_net_spend_items: List[Tuple[int, float]] = []
    if net_spend_by_year:
        for y_k, ns_v in sorted(net_spend_by_year.items()):
            q_nsv = max(0.0, _round_quantum(float(ns_v), 500.0))
            if q_nsv > 0.0:
                q_net_spend_items.append((int(y_k), q_nsv))
    q_net_spend_tuple = tuple(q_net_spend_items)

    ben4d_key: Tuple[Any, ...] = (
        norm_tier,
        (n_t, n_r, n_c, n_b),
        (q_max_t, q_max_r, q_max_c, q_max_b),
        post_ben_age,
        stage1_cache_key,
        q_year_specs,
        exp_specs_sig,
        profile_sig,
        tuple(sorted(q_ben_bals.items())),
        tuple(sorted(q_rmd_bases.items())),
        q_leg_rate,
        q_ret_eff_4d,
        q_rhf,
        optimization_goal,
        q_basis_pct,
        q_init_rb,
        q_net_spend_tuple,
    )
    quantized_4d_kwargs: Dict[str, Any] = {
        "year_specs": q_year_specs,
        "profile": q_profile,
        "expiring_trad_specs": tuple(expiring_trad_specs),
        "init_trad_bal": q_max_t,
        "init_roth_bal": q_max_r,
        "init_cash_bal": q_max_c,
        "init_ben_balances": q_ben_bals,
        "init_rmd_bases": q_rmd_bases,
        "legacy_tax_rate": q_leg_rate,
        "roth_heir_factor": q_rhf,
        "optimization_goal": optimization_goal,
        "retiree_eff_tax_rate": q_ret_eff_4d,
        "taxable_basis_pct": q_basis_pct,
        "initial_roth_contrib_basis": q_init_rb,
        "net_spend_by_year": dict(q_net_spend_tuple) if q_net_spend_tuple else None,
        "n_t": n_t,
        "n_r": n_r,
        "n_c": n_c,
        "n_b": n_b,
        "max_t_override": q_max_t,
        "max_r_override": q_max_r,
        "max_c_override": q_max_c,
        "max_b_override": q_max_b,
    }
    return ben4d_key, quantized_4d_kwargs


def _compute_stage1_with_key(
    stage1_key: Tuple[Any, ...],
    quantized_kwargs: Dict[str, Any],
    *,
    cancel_check: Optional[Callable[[], None]] = None,
    emit_progress: bool = False,
) -> Dict[str, Any]:
    res = dict(
        solve_backward_induction(
            **quantized_kwargs,
            cancel_check=cancel_check,
            emit_progress=emit_progress,
        )
    )
    res["stage1_cache_key"] = stage1_key
    return res


def resolve_cached_stage1_surface(
    *,
    dp_precision: str,
    has_aca_bridge: bool,
    is_short_pre65_bridge: bool,
    has_meaningful_roth: bool,
    stage1_kwargs: Dict[str, Any],
    ben4d_probe_kwargs: Optional[Dict[str, Any]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
    emit_progress: bool = False,
) -> Tuple[Dict[str, Any], str]:
    """
    Resolves Stage-1 3D value/policy tables via `STAGE1_HIGH_CACHE` (`maxsize=3`) and
    `STAGE1_STANDARD_CACHE` (`maxsize=6`), applying sticky `"high"` promotion whenever a
    matching `"high"` tensor is already cached.
    """
    req_tier = normalize_dp_precision(dp_precision, strict=True)
    if req_tier == DP_PRECISION_STANDARD:
        high_s1_key, _ = build_quantized_stage1_request(
            tier=DP_PRECISION_HIGH,
            has_aca_bridge=has_aca_bridge,
            is_short_pre65_bridge=is_short_pre65_bridge,
            has_meaningful_roth=has_meaningful_roth,
            stage1_kwargs=stage1_kwargs,
        )
        can_promote = STAGE1_HIGH_CACHE.contains(high_s1_key)
        if can_promote and ben4d_probe_kwargs is not None:
            high_4d_key, _ = build_quantized_ben4d_request(
                tier=DP_PRECISION_HIGH,
                stage1_cache_key=high_s1_key,
                **ben4d_probe_kwargs,
            )
            can_promote = BEN4D_HIGH_CACHE.contains(high_4d_key)
        if can_promote:
            found, cached_high = STAGE1_HIGH_CACHE.get_if_present(high_s1_key)
            if found:
                return cached_high, DP_PRECISION_HIGH

    s1_key, q_kwargs = build_quantized_stage1_request(
        tier=req_tier,
        has_aca_bridge=has_aca_bridge,
        is_short_pre65_bridge=is_short_pre65_bridge,
        has_meaningful_roth=has_meaningful_roth,
        stage1_kwargs=stage1_kwargs,
    )
    target_cache = STAGE1_HIGH_CACHE if req_tier == DP_PRECISION_HIGH else STAGE1_STANDARD_CACHE
    surface = target_cache.get_or_compute(
        s1_key,
        lambda: _compute_stage1_with_key(
            s1_key,
            q_kwargs,
            cancel_check=cancel_check,
            emit_progress=emit_progress,
        ),
    )
    return surface, req_tier


def resolve_cached_working_seam_anchor(
    *,
    has_aca_bridge: bool,
    is_short_pre65_bridge: bool,
    has_meaningful_roth: bool,
    stage1_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Resolves the quantized standard-tier working->retirement seam anchor value surface via
    `WORKING_SEAM_ANCHOR_CACHE` without mutating `STAGE1_STANDARD_CACHE` / `STAGE1_HIGH_CACHE`
    stats or sticky high-precision retirement state.
    """
    s1_key, q_kwargs = build_quantized_stage1_request(
        tier=DP_PRECISION_STANDARD,
        has_aca_bridge=has_aca_bridge,
        is_short_pre65_bridge=is_short_pre65_bridge,
        has_meaningful_roth=has_meaningful_roth,
        stage1_kwargs=stage1_kwargs,
    )
    return WORKING_SEAM_ANCHOR_CACHE.get_or_compute(
        s1_key,
        lambda: dict(dp_stage1_tensor.solve_backward_induction(**q_kwargs)),
    )


def resolve_cached_ben4d_window(
    *,
    dp_precision: str,
    year_specs: Sequence[WindowYearSpec],
    profile: TaxPlanningProfile,
    expiring_trad_specs: Sequence[BeneficiaryAccountSpec],
    init_trad_bal: float,
    init_roth_bal: float,
    init_cash_bal: float,
    init_ben_balances: Dict[int, float],
    init_rmd_bases: Dict[int, float],
    v_3d_post: Optional[Any],
    grid_t_3d: Optional[Any],
    grid_r_3d: Optional[Any],
    grid_c_3d: Optional[Any],
    post_ben_age: Optional[int],
    stage1_cache_key: Optional[Tuple[Any, ...]],
    legacy_tax_rate: float,
    roth_heir_factor: Optional[float],
    optimization_goal: Optional[str],
    taxable_basis_pct: float,
    retiree_eff_tax_rate: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    net_spend_by_year: Optional[Dict[int, float]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
    emit_progress: bool = False,
    allow_sticky_promotion: bool = False,
) -> Tuple[BeneficiaryWindow4DResult, str]:
    """Resolves 4D Beneficiary window tensors via `BEN4D_HIGH_CACHE` (`maxsize=2`) and `BEN4D_STANDARD_CACHE` (`maxsize=4`)."""
    req_tier = normalize_dp_precision(dp_precision, strict=True)
    gt_max = float(grid_t_3d[-1]) if grid_t_3d is not None else None
    gr_max = float(grid_r_3d[-1]) if grid_r_3d is not None else None
    gc_max = float(grid_c_3d[-1]) if grid_c_3d is not None else None

    if req_tier == DP_PRECISION_STANDARD and allow_sticky_promotion:
        high_4d_key, _ = build_quantized_ben4d_request(
            tier=DP_PRECISION_HIGH, year_specs=year_specs, profile=profile,
            expiring_trad_specs=expiring_trad_specs, init_trad_bal=init_trad_bal,
            init_roth_bal=init_roth_bal, init_cash_bal=init_cash_bal,
            init_ben_balances=init_ben_balances, init_rmd_bases=init_rmd_bases,
            post_ben_age=post_ben_age, stage1_cache_key=stage1_cache_key,
            grid_t_3d_max=gt_max, grid_r_3d_max=gr_max, grid_c_3d_max=gc_max,
            legacy_tax_rate=legacy_tax_rate, roth_heir_factor=roth_heir_factor,
            optimization_goal=optimization_goal, retiree_eff_tax_rate=retiree_eff_tax_rate,
            taxable_basis_pct=taxable_basis_pct,
            initial_roth_contrib_basis=initial_roth_contrib_basis,
            net_spend_by_year=net_spend_by_year,
        )
        found_high, cached_4d_high = BEN4D_HIGH_CACHE.get_if_present(high_4d_key)
        if found_high:
            return cached_4d_high, DP_PRECISION_HIGH

    ben4d_key, q_4d_kwargs = build_quantized_ben4d_request(
        tier=req_tier, year_specs=year_specs, profile=profile,
        expiring_trad_specs=expiring_trad_specs, init_trad_bal=init_trad_bal,
        init_roth_bal=init_roth_bal, init_cash_bal=init_cash_bal,
        init_ben_balances=init_ben_balances, init_rmd_bases=init_rmd_bases,
        post_ben_age=post_ben_age, stage1_cache_key=stage1_cache_key,
        grid_t_3d_max=gt_max, grid_r_3d_max=gr_max, grid_c_3d_max=gc_max,
        legacy_tax_rate=legacy_tax_rate, roth_heir_factor=roth_heir_factor,
        optimization_goal=optimization_goal, retiree_eff_tax_rate=retiree_eff_tax_rate,
        taxable_basis_pct=taxable_basis_pct,
        initial_roth_contrib_basis=initial_roth_contrib_basis,
        net_spend_by_year=net_spend_by_year,
    )
    target_cache = BEN4D_HIGH_CACHE if req_tier == DP_PRECISION_HIGH else BEN4D_STANDARD_CACHE
    win_res = target_cache.get_or_compute(
        ben4d_key,
        lambda: solve_beneficiary_window_4d(
            **q_4d_kwargs,
            v_3d_post=v_3d_post,
            grid_t_3d=grid_t_3d,
            grid_r_3d=grid_r_3d,
            grid_c_3d=grid_c_3d,
            cancel_check=cancel_check,
            emit_progress=emit_progress,
        ),
    )
    return win_res, req_tier


def resolve_stage1_retiree_eff_tax_rate(
    *, optimization_goal: str, real_return: float, legacy_tax_rate: float,
    naive_kwargs: Dict[str, Any],
) -> float:
    """Computes `retiree_eff_tax_rate` from the deterministic naive baseline strictly when `optimization_goal == 'self'`."""
    eff_goal, _, _ = resolve_dp_terminal_valuation(
        float(real_return), legacy_tax_rate, optimization_goal=optimization_goal
    )
    if eff_goal != OPTIMIZATION_GOAL_SELF:
        return 0.0
    return compute_retiree_effective_tax_rate(simulate_naive_bridge_withdrawal(**naive_kwargs))


register_dp_tensor_cache_providers(resolve_cached_stage1_surface, resolve_cached_ben4d_window)


def _prepare_retirement_stage1_and_ben4d_context(
    *,
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    taxable_basis_pct: float,
    base_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    ss_benefit: float,
    ss_benefit_start_age: int,
    spouse_ss_benefit: float,
    spouse_ss_start_age: int,
    household_size: int,
    state: str,
    filing_status: str,
    per_person_market_premium: float,
    spouse_age_diff: int,
    younger_spouse_trad_share: float,
    enable_sepp: bool,
    state_tax_rate: float,
    current_year: int,
    do_conversions: bool,
    prior_2yr_magi: Optional[float],
    cash_percent_cash: float,
    spend_items: Tuple[Tuple[int, float], ...],
    nontax_items: Tuple[Tuple[int, float], ...],
    supp_items: Tuple[Tuple[int, float], ...],
    legacy_tax_rate: float,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    extend_senior_bonus: bool = False,
    primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_emp_rmd_base: Optional[float] = None,
    initial_younger_emp_rmd_base: Optional[float] = None,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    taxable_interest_yield_rate: Optional[float] = None,
    spending_policy: str = DecumulationKeys.SPENDING_POLICY_FIXED,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    initial_ben_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
    initial_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    qcd_items: Tuple[Tuple[int, float, float], ...] = (),
    primary_qcd_ineligible_share: float = 0.0,
    younger_qcd_ineligible_share: float = 0.0,
    initial_primary_qcd_ytd: float = 0.0,
    initial_younger_qcd_ytd: float = 0.0,
    initial_primary_rmd_ytd: float = 0.0,
    initial_younger_rmd_ytd: float = 0.0,
    initial_primary_emp_rmd_ytd: Optional[float] = None,
    initial_younger_emp_rmd_ytd: Optional[float] = None,
    initial_primary_roth_converted_ytd: float = 0.0,
    initial_younger_roth_converted_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0,
    initial_younger_sepp_ytd: float = 0.0,
    primary_is_person_2: bool = False,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = None,
    extend_salt_cap: bool = False,
    asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM,
    w_stock: float = 1.0,
    w_bond: float = 0.0,
    w_cash: float = 0.0,
    r_bond: float = 0.0,
    r_cash: float = 0.0,
    y_bond: Optional[float] = None,
    y_cash: Optional[float] = None,
    y_stock_div: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    initial_unseasoned_conversions: Tuple[Tuple[int, float], ...] = (),
    initial_hsa_bal: float = 0.0,
    medical_spend_items: Tuple[Tuple[int, float], ...] = (),
) -> Dict[str, Any]:
    norm_policy = normalize_spending_policy(spending_policy)
    val_swr_adj, val_cap_up, val_cap_down, val_floor = validate_guardrail_params(
        swr_adjustment, change_cap_upper, change_cap_lower, withdrawal_floor
    )
    norm_fs = normalize_filing_status(filing_status)
    is_mfj = norm_fs == FILING_STATUS_MARRIED_JOINT
    eff_spouse_age_diff = spouse_age_diff if is_mfj else 0
    eff_yng_share = max(0.0, min(1.0, float(younger_spouse_trad_share))) if is_mfj else 0.0
    eff_sp_ss_ben = spouse_ss_benefit if is_mfj else 0.0
    eff_sp_ss_start = spouse_ss_start_age if is_mfj else 67
    eff_avoid_med = round(float(per_person_market_premium), 2) > 0.0

    spend_sched = normalize_age_schedule(dict(spend_items) if spend_items else None, "age_spend_schedule")
    nontax_sched = normalize_age_schedule(
        dict(nontax_items) if nontax_items else None, "age_nontaxable_inflow_schedule"
    )
    supp_sched = normalize_age_schedule(
        dict(supp_items) if supp_items else None, "age_supplemental_income_schedule"
    )
    qcd_sched = normalize_age_qcd_schedule(
        {int(a): (float(q1), float(q2)) for a, q1, q2 in qcd_items} if qcd_items else None,
        "age_qcd_schedule",
    )
    med_sched = normalize_age_schedule(
        dict(medical_spend_items) if medical_spend_items else None,
        "age_medical_spend_schedule",
    )
    actual_by = int(birth_year) if birth_year is not None else (int(current_year) - int(retirement_age))
    eff_sby = int(spouse_birth_year) if (is_mfj and spouse_birth_year is not None) else None
    ret_eff_rate = resolve_stage1_retiree_eff_tax_rate(
        optimization_goal=optimization_goal, real_return=float(real_return),
        legacy_tax_rate=legacy_tax_rate,
        naive_kwargs={
            "trad_bal": trad_bal, "roth_bal": roth_bal, "cash_bal": cash_bal,
            "target_spend": base_spend, "retirement_age": retirement_age, "final_age": final_age,
            "real_return": float(real_return), "filing_status": norm_fs, "state": state,
            "household_size": household_size, "market_premium": per_person_market_premium,
            "cash_percent_cash": cash_percent_cash, "avoid_medicaid": eff_avoid_med,
            "spouse_age_diff": eff_spouse_age_diff, "younger_spouse_trad_share": eff_yng_share,
            "ss_benefit": ss_benefit, "ss_benefit_start_age": ss_benefit_start_age,
            "spouse_ss_benefit": eff_sp_ss_ben, "spouse_ss_start_age": eff_sp_ss_start,
            "ss_pia_1": ss_pia_1, "ss_pia_2": (ss_pia_2 if is_mfj else 0.0),
            "state_tax_rate": state_tax_rate, "current_year": current_year,
            "enable_sepp": enable_sepp, "taxable_basis_pct": taxable_basis_pct,
            "inflation_rate": float(inflation_rate), "age_spend_schedule": spend_sched,
            "age_nontaxable_inflow_schedule": nontax_sched,
            "age_supplemental_income_schedule": supp_sched,
            "prior_2yr_magi": prior_2yr_magi, "prior_1yr_magi": prior_1yr_magi,
            "birth_year": actual_by, "spouse_birth_year": eff_sby,
            "extend_senior_bonus": extend_senior_bonus,
            "primary_end_age": primary_end_age, "spouse_end_age": spouse_end_age,
            "initial_primary_sepp": initial_primary_sepp,
            "initial_spouse_sepp": initial_spouse_sepp,
            "initial_primary_rmd_base": initial_primary_rmd_base,
            "initial_younger_rmd_base": initial_younger_rmd_base,
            "initial_primary_emp_rmd_base": initial_primary_emp_rmd_base,
            "initial_younger_emp_rmd_base": initial_younger_emp_rmd_base,
            "taxable_interest_yield_rate": taxable_interest_yield_rate,
            "spending_policy": norm_policy, "swr_adjustment": val_swr_adj,
            "change_cap_upper": val_cap_up, "change_cap_lower": val_cap_down,
            "withdrawal_floor": val_floor, "beneficiary_specs": beneficiary_specs,
            "initial_ben_balances": initial_ben_balances,
            "initial_ben_rmd_bases": initial_ben_rmd_bases, "age_qcd_schedule": qcd_sched,
            "primary_qcd_ineligible_share": primary_qcd_ineligible_share,
            "younger_qcd_ineligible_share": younger_qcd_ineligible_share,
            "initial_primary_qcd_ytd": initial_primary_qcd_ytd,
            "initial_younger_qcd_ytd": initial_younger_qcd_ytd,
            "initial_primary_rmd_ytd": initial_primary_rmd_ytd,
            "initial_younger_rmd_ytd": initial_younger_rmd_ytd,
            "initial_primary_emp_rmd_ytd": initial_primary_emp_rmd_ytd,
            "initial_younger_emp_rmd_ytd": initial_younger_emp_rmd_ytd,
            "initial_primary_roth_converted_ytd": initial_primary_roth_converted_ytd,
            "initial_younger_roth_converted_ytd": initial_younger_roth_converted_ytd,
            "initial_primary_sepp_ytd": initial_primary_sepp_ytd,
            "initial_younger_sepp_ytd": initial_younger_sepp_ytd,
            "primary_is_person_2": primary_is_person_2, "local_tax_rate": local_tax_rate,
            "flat_state_tax_rate_override": flat_state_tax_rate_override,
            "future_state": future_state, "future_state_year": future_state_year,
            "schedule_a": schedule_a, "schedule_a_by_year": schedule_a_by_year,
            "extend_salt_cap": extend_salt_cap, "asset_location_mode": asset_location_mode,
            "w_stock": w_stock, "w_bond": w_bond, "w_cash": w_cash,
            "r_bond": r_bond, "r_cash": r_cash, "y_bond": y_bond, "y_cash": y_cash,
            "y_stock_div": y_stock_div, "initial_roth_contrib_basis": initial_roth_contrib_basis,
            "initial_unseasoned_conversions": initial_unseasoned_conversions,
            "initial_hsa_bal": initial_hsa_bal, "age_medical_spend_schedule": med_sched,
        },
    )
    eff_goal, dp_trad_tax_rate, dp_roth_factor = resolve_dp_terminal_valuation(
        float(real_return), legacy_tax_rate, optimization_goal=optimization_goal,
        retiree_eff_tax_rate=ret_eff_rate,
    )

    profile = TaxPlanningProfile(
        filing_status=norm_fs,
        household_size=household_size,
        state=state,
        state_tax_rate=state_tax_rate,
        per_person_aca_premium=per_person_market_premium,
        avoid_medicaid=eff_avoid_med,
        spouse_age_diff=eff_spouse_age_diff,
        younger_spouse_trad_share=eff_yng_share,
        birth_year=actual_by,
        spouse_birth_year=eff_sby,
        cash_percent_cash=cash_percent_cash,
        enable_sepp=enable_sepp,
        inflation_rate=float(inflation_rate),
        optimization_goal=eff_goal,
        legacy_tax_rate=dp_trad_tax_rate,
        medicaid_margin=1.0,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        beneficiary_specs=beneficiary_specs,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        primary_is_person_2=primary_is_person_2,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
        schedule_a=schedule_a,
        schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=asset_location_mode,
        w_stock=w_stock,
        w_bond=w_bond,
        w_cash=w_cash,
        r_bond=r_bond,
        r_cash=r_cash,
        y_bond=y_bond,
        y_cash=y_cash,
        y_stock_div=y_stock_div,
    )
    schedules = RetirementSchedules(
        base_spend=base_spend,
        ss_benefit=ss_benefit,
        ss_start_age=ss_benefit_start_age,
        spouse_ss_benefit=eff_sp_ss_ben,
        spouse_ss_start_age=eff_sp_ss_start,
        ss_pia_1=ss_pia_1,
        ss_pia_2=(ss_pia_2 if is_mfj else 0.0),
        age_spend_schedule=spend_sched,
        age_nontaxable_inflow_schedule=nontax_sched,
        age_supplemental_income_schedule=supp_sched,
        age_qcd_schedule=qcd_sched,
        age_medical_spend_schedule=med_sched,
    )
    init_acct = AccountState.from_balances(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        taxable_bal=cash_bal,
        taxable_basis_pct=taxable_basis_pct,
        is_mfj=is_mfj,
        younger_spouse_trad_share=eff_yng_share,
        beneficiary_specs=beneficiary_specs,
        beneficiary_balances=initial_ben_balances,
        primary_qcd_ineligible_share=profile.primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=profile.younger_qcd_ineligible_share,
        hsa_bal=initial_hsa_bal,
        roth_contrib_basis=initial_roth_contrib_basis,
        unseasoned_conversions=initial_unseasoned_conversions,
    )
    init_roth_plus_hsa = float(roth_bal) + max(0.0, float(initial_hsa_bal))
    init_ben_bal_map = dict(init_acct.beneficiary_balances)
    init_ben_rmd_map = (
        dict(initial_ben_rmd_bases)
        if initial_ben_rmd_bases is not None
        else {s.account_id: s.prior_year_end_bal for s in beneficiary_specs}
    )
    p_sepp_ytd_0, y_sepp_ytd_0, yr0_ord_ytd, _ = compute_year0_ytd_step_context(
        is_mfj=is_mfj,
        beneficiary_specs=beneficiary_specs,
        initial_primary_qcd_ytd=initial_primary_qcd_ytd,
        initial_younger_qcd_ytd=initial_younger_qcd_ytd,
        initial_primary_rmd_ytd=initial_primary_rmd_ytd,
        initial_younger_rmd_ytd=initial_younger_rmd_ytd,
        initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
        initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
        initial_primary_sepp_ytd=initial_primary_sepp_ytd,
        initial_younger_sepp_ytd=initial_younger_sepp_ytd,
    )
    tight_env = compute_tight_dp_grid_envelopes(
        trad_bal=trad_bal,
        roth_bal=init_roth_plus_hsa,
        cash_bal=cash_bal,
        retirement_age=retirement_age,
        final_age=final_age,
        current_year=current_year,
        real_return=float(real_return),
        profile=profile,
        schedules=schedules,
        do_conversions=bool(do_conversions),
        spending_policy=norm_policy,
        swr_adjustment=val_swr_adj,
        withdrawal_floor=val_floor,
        initial_ben_balances=init_ben_bal_map,
        initial_ben_rmd_bases=init_ben_rmd_map,
        initial_primary_sepp=initial_primary_sepp,
        initial_spouse_sepp=initial_spouse_sepp,
        initial_primary_rmd_base=initial_primary_rmd_base,
        initial_younger_rmd_base=initial_younger_rmd_base,
        initial_primary_rmd_ytd=initial_primary_rmd_ytd,
        initial_younger_rmd_ytd=initial_younger_rmd_ytd,
        initial_primary_qcd_ytd=initial_primary_qcd_ytd,
        initial_younger_qcd_ytd=initial_younger_qcd_ytd,
        initial_primary_sepp_ytd=initial_primary_sepp_ytd,
        initial_younger_sepp_ytd=initial_younger_sepp_ytd,
    )
    eff_s1_roth_basis = (
        min(max(0.0, float(roth_bal)), max(0.0, float(initial_roth_contrib_basis or 0.0)))
        if (initial_roth_contrib_basis is not None or bool(initial_unseasoned_conversions))
        else max(0.0, float(roth_bal))
    )
    stage1_kwargs: Dict[str, Any] = {
        "retirement_age": retirement_age,
        "final_age": final_age,
        "target_spend": base_spend,
        "real_return": float(real_return),
        "ss_benefit": ss_benefit,
        "ss_start_age": ss_benefit_start_age,
        "spouse_ss_benefit": eff_sp_ss_ben,
        "spouse_ss_start_age": eff_sp_ss_start,
        "younger_spouse_trad_share": eff_yng_share,
        "household_size": household_size,
        "state": state,
        "filing_status": norm_fs,
        "market_premium": per_person_market_premium,
        "spouse_age_diff": eff_spouse_age_diff,
        "cash_percent_cash": cash_percent_cash,
        "taxable_interest_yield_rate": taxable_interest_yield_rate,
        "avoid_medicaid": eff_avoid_med,
        "legacy_tax_rate": legacy_tax_rate,
        "optimization_goal": eff_goal,
        "retiree_eff_tax_rate": ret_eff_rate,
        "roth_heir_factor": dp_roth_factor,
        "grid_max_trad": tight_env.max_trad,
        "grid_max_roth": tight_env.max_roth,
        "grid_max_cash": tight_env.max_cash,
        "supplemental_income": 0.0,
        "supplemental_income_start_age": 0,
        "supplemental_income_end_age": 95,
        "enable_sepp": enable_sepp,
        "initial_trad_for_sepp": trad_bal,
        "do_conversions": bool(do_conversions),
        "current_year": current_year,
        "state_tax_rate": state_tax_rate,
        "taxable_basis_pct": taxable_basis_pct,
        "inflation_rate": float(inflation_rate),
        "age_spend_schedule": spend_sched,
        "age_nontaxable_inflow_schedule": nontax_sched,
        "age_supplemental_income_schedule": supp_sched,
        "birth_year": actual_by,
        "spouse_birth_year": eff_sby,
        "extend_senior_bonus": extend_senior_bonus,
        "primary_end_age": primary_end_age,
        "spouse_end_age": spouse_end_age,
        "initial_primary_sepp": initial_primary_sepp,
        "initial_spouse_sepp": initial_spouse_sepp,
        "initial_primary_rmd_base": initial_primary_rmd_base,
        "initial_younger_rmd_base": initial_younger_rmd_base,
        "initial_primary_emp_rmd_base": initial_primary_emp_rmd_base,
        "initial_younger_emp_rmd_base": initial_younger_emp_rmd_base,
        "prior_2yr_magi": prior_2yr_magi,
        "prior_1yr_magi": prior_1yr_magi,
        "spending_policy": norm_policy,
        "swr_adjustment": val_swr_adj,
        "change_cap_upper": val_cap_up,
        "change_cap_lower": val_cap_down,
        "withdrawal_floor": val_floor,
        "initial_total_balance": init_acct.total_bal,
        "ss_pia_1": ss_pia_1,
        "ss_pia_2": (ss_pia_2 if is_mfj else 0.0),
        "age_qcd_schedule": qcd_sched,
        "primary_qcd_ineligible_share": primary_qcd_ineligible_share,
        "younger_qcd_ineligible_share": younger_qcd_ineligible_share,
        "initial_primary_qcd_ytd": initial_primary_qcd_ytd,
        "initial_younger_qcd_ytd": initial_younger_qcd_ytd,
        "initial_primary_rmd_ytd": initial_primary_rmd_ytd,
        "initial_younger_rmd_ytd": initial_younger_rmd_ytd,
        "initial_primary_emp_rmd_ytd": initial_primary_emp_rmd_ytd,
        "initial_younger_emp_rmd_ytd": initial_younger_emp_rmd_ytd,
        "initial_primary_roth_converted_ytd": initial_primary_roth_converted_ytd,
        "initial_younger_roth_converted_ytd": initial_younger_roth_converted_ytd,
        "initial_primary_sepp_ytd": initial_primary_sepp_ytd,
        "initial_younger_sepp_ytd": initial_younger_sepp_ytd,
        "initial_realized_ordinary_income_ytd": yr0_ord_ytd,
        "local_tax_rate": local_tax_rate,
        "flat_state_tax_rate_override": flat_state_tax_rate_override,
        "future_state": future_state,
        "future_state_year": future_state_year,
        "schedule_a": schedule_a,
        "schedule_a_by_year": schedule_a_by_year,
        "extend_salt_cap": extend_salt_cap,
        "asset_location_mode": profile.asset_location_mode,
        "w_stock": profile.w_stock,
        "w_bond": profile.w_bond,
        "w_cash": profile.w_cash,
        "r_bond": profile.r_bond,
        "r_cash": profile.r_cash,
        "y_bond": profile.y_bond,
        "y_cash": profile.y_cash,
        "y_stock_div": profile.y_stock_div,
        "initial_roth_contrib_basis": eff_s1_roth_basis,
    }

    use_dyn_chk = bool(
        norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
        and val_swr_adj > 0.0
        and init_acct.total_bal > 0.0
    )
    swr_by_age_chk = (
        build_deterministic_guardrail_swr_schedule(
            retirement_age=retirement_age,
            final_age=final_age,
            initial_total_balance=init_acct.total_bal,
            base_target_spend=base_spend,
            real_return=float(real_return),
            swr_adjustment=val_swr_adj,
            change_cap_upper=val_cap_up,
            change_cap_lower=val_cap_down,
            withdrawal_floor=val_floor,
        )
        if use_dyn_chk
        else {}
    )
    floor_dollars_chk = (
        base_spend * (val_floor / 100.0)
        if (use_dyn_chk and val_floor > 0.0 and base_spend > 0.0)
        else 0.0
    )
    net_spend_by_age_chk: Dict[int, float] = {}
    net_spend_by_year_chk: Dict[int, float] = {}
    for a_ns in range(retirement_age, final_age):
        sp_ns = schedules.spend_at_age(a_ns)
        if use_dyn_chk and a_ns > retirement_age:
            est_w_ns = init_acct.total_bal * (
                max(0.0, (1.0 + float(real_return)) - swr_by_age_chk[retirement_age])
                ** (a_ns - retirement_age)
            )
            sp_ns = float(
                resolve_guardrail_year_spend(
                    compute_guardrail_target_spend(
                        est_w_ns, swr_by_age_chk[a_ns], floor_dollars_chk
                    ),
                    base_spend,
                    sp_ns,
                )
            )
        inflow_ns = (
            schedules.ss_at_age(a_ns, profile)
            + schedules.pension_at_age(a_ns, profile)
            + schedules.supplemental_at_age(a_ns)
            + schedules.nontaxable_at_age(a_ns)
        )
        ns_val = max(0.0, sp_ns - inflow_ns)
        net_spend_by_age_chk[a_ns] = ns_val
        net_spend_by_year_chk[current_year + (a_ns - retirement_age)] = ns_val

    expiring_specs = filter_active_expiring_beneficiary_trad(beneficiary_specs, init_ben_bal_map)
    expiring_ids: FrozenSet[int] = frozenset(s.account_id for s in expiring_specs)
    has_expiring_ben_trad = has_active_expiring_beneficiary_trad(
        beneficiary_specs, init_ben_bal_map
    )
    win_specs: List[WindowYearSpec] = []
    post_ben_age = final_age
    if has_expiring_ben_trad:
        max_ben_fy = max(int(s.final_year) for s in expiring_specs if s.final_year is not None)
        last_plan_yr = current_year + (final_age - retirement_age) - 1
        win_end_yr = min(max_ben_fy, last_plan_yr)
        if win_end_yr >= current_year:
            built_p_sepp, built_s_sepp = build_owner_sepp_schedules(
                trad_primary_bal=init_acct.trad_primary_bal + p_sepp_ytd_0,
                primary_age=retirement_age,
                trad_younger_bal=init_acct.trad_younger_bal + y_sepp_ytd_0,
                spouse_age=profile.spouse_age_at(retirement_age),
                enable_sepp=enable_sepp,
            )
            p_sepp_chk = initial_primary_sepp if initial_primary_sepp is not None else built_p_sepp
            s_sepp_chk = initial_spouse_sepp if initial_spouse_sepp is not None else built_s_sepp
            sim_aux = {
                s.account_id: float(init_ben_bal_map.get(s.account_id, 0.0))
                for s in beneficiary_specs
                if s.account_id not in expiring_ids
            }
            n_win_yrs = win_end_yr - current_year + 1
            r_sc = float(real_return)
            for w_i in range(n_win_yrs):
                w_yr = current_year + w_i
                w_age = retirement_age + w_i
                w_fs, w_hh, w_stat_age, _w_by, w_pa, w_sa = profile.survivor_status_at(w_age)
                w_n_sen = profile.num_seniors_at_age(w_age)
                if (w_age + 2) < final_age:
                    w_lb_fs2 = profile.survivor_status_at(w_age + 2)[0]
                    w_lb_sen2 = profile.num_seniors_at_age(w_age + 2)
                else:
                    w_lb_fs2 = w_fs
                    w_lb_sen2 = 0
                w_sp_age = profile.spouse_age_at(w_age)
                w_is_surv = bool(is_mfj and (w_pa != w_sa))
                w_oa_p = w_stat_age if w_is_surv else w_age
                w_oa_y = w_stat_age if w_is_surv else (w_sp_age if w_sp_age is not None else w_age)
                w_p_locked = bool(
                    enable_sepp and w_pa and p_sepp_chk is not None and p_sepp_chk.is_in_lock_in(w_oa_p)
                )
                w_s_locked = bool(
                    enable_sepp
                    and is_mfj
                    and w_sa
                    and s_sepp_chk is not None
                    and s_sepp_chk.is_in_lock_in(w_oa_y)
                )
                w_allow_conv = bool(
                    do_conversions and ((not w_p_locked) or (is_mfj and not w_s_locked))
                )
                br_pay = 0.0
                st_rmd = 0.0
                for s in beneficiary_specs:
                    if s.account_id in expiring_ids:
                        continue
                    sb_a = sim_aux.get(s.account_id, 0.0)
                    gb_a = max(0.0, sb_a * (1.0 + r_sc))
                    div_a = calculate_beneficiary_rmd_divisor(
                        rule=s.rule,
                        tax_year=w_yr,
                        beneficiary_birth_year=profile.beneficiary_birth_year_for(
                            s.owner, s.beneficiary_birth_year
                        ),
                        death_year=s.death_year,
                        final_year=s.final_year,
                        recalc_spouse=s.recalc_spouse,
                        initial_divisor_override=s.initial_divisor_override,
                    )
                    is_f_a = bool(s.final_year is not None and w_yr >= s.final_year)
                    if gb_a <= 1e-9 or div_a is None:
                        m_a = 0.0
                    elif is_f_a or div_a <= 1.0 + 1e-9:
                        m_a = gb_a
                    else:
                        ytd_aux_off = (
                            (s.ytd_rmd_withdrawn + s.eligible_ytd_qcd_distributed) if w_i == 0 else 0.0
                        )
                        rb_a = init_ben_rmd_map.get(s.account_id, sb_a + ytd_aux_off) if w_i == 0 else sb_a
                        m_a = min(gb_a, max(0.0, (max(0.0, rb_a) / div_a) - ytd_aux_off))
                    sim_aux[s.account_id] = max(0.0, gb_a - m_a)
                    if s.tax_type == ACCOUNT_TYPE_ROTH:
                        br_pay += m_a
                    else:
                        st_rmd += m_a
                w_q1, w_q2 = schedules.qcd_at_age(w_age)
                win_specs.append(
                    WindowYearSpec(
                        cal_year=w_yr,
                        age=w_age,
                        spouse_age=w_sp_age,
                        is_working=False,
                        earned_income=0.0,
                        pension_income=schedules.pension_at_age(w_age, profile),
                        ss_income=schedules.ss_at_age(w_age, profile),
                        supplemental_income=schedules.supplemental_at_age(w_age),
                        nontaxable_inflow=schedules.nontaxable_at_age(w_age),
                        target_spend=schedules.spend_at_age(w_age),
                        r_ret=r_sc,
                        market_premium=per_person_market_premium,
                        allow_roth_conversion=w_allow_conv,
                        filing_status=w_fs,
                        household_size=w_hh,
                        num_seniors=w_n_sen,
                        lookback_seniors_t2=w_lb_sen2,
                        lookback_fs_t2=w_lb_fs2,
                        irmaa_disc_2=max(1e-6, (1.0 + r_sc) * (1.0 + r_sc)),
                        ben_roth_mandatory_payout=br_pay,
                        stretch_ben_trad_rmd=st_rmd,
                        stat_age=w_stat_age,
                        planned_qcd_primary=w_q1,
                        planned_qcd_younger=w_q2,
                        primary_qcd_ytd=(initial_primary_qcd_ytd if w_i == 0 else 0.0),
                        younger_qcd_ytd=(initial_younger_qcd_ytd if w_i == 0 else 0.0),
                        primary_rmd_ytd=(initial_primary_rmd_ytd if w_i == 0 else 0.0),
                        younger_rmd_ytd=(initial_younger_rmd_ytd if w_i == 0 else 0.0),
                        primary_roth_converted_ytd=(
                            initial_primary_roth_converted_ytd if w_i == 0 else 0.0
                        ),
                        younger_roth_converted_ytd=(
                            initial_younger_roth_converted_ytd if w_i == 0 else 0.0
                        ),
                        primary_sepp_ytd=(p_sepp_ytd_0 if w_i == 0 else 0.0),
                        younger_sepp_ytd=(y_sepp_ytd_0 if w_i == 0 else 0.0),
                        primary_rmd_base_override=(initial_primary_rmd_base if w_i == 0 else None),
                        younger_rmd_base_override=(initial_younger_rmd_base if w_i == 0 else None),
                        primary_emp_rmd_base_override=(initial_primary_emp_rmd_base if w_i == 0 else None),
                        younger_emp_rmd_base_override=(initial_younger_emp_rmd_base if w_i == 0 else None),
                        primary_emp_rmd_ytd=(initial_primary_emp_rmd_ytd if w_i == 0 else None),
                        younger_emp_rmd_ytd=(initial_younger_emp_rmd_ytd if w_i == 0 else None),
                        realized_ordinary_income_ytd=(yr0_ord_ytd if w_i == 0 else 0.0),
                        partner_active=bool(is_mfj and w_pa and w_sa),
                        survivor_is_p2=bool(is_mfj and w_sa and not w_pa),
                    )
                )
            post_ben_age = min(final_age, retirement_age + n_win_yrs)

    return {
        "profile": profile,
        "eff_goal": eff_goal,
        "retiree_eff_tax_rate": ret_eff_rate,
        "dp_trad_tax_rate": dp_trad_tax_rate,
        "dp_roth_factor": dp_roth_factor,
        "tight_env": tight_env,
        "init_roth_plus_hsa": init_roth_plus_hsa,
        "has_meaningful_roth": bool(init_roth_plus_hsa >= 10_000.0),
        "stage1_kwargs": stage1_kwargs,
        "net_spend_by_age": net_spend_by_age_chk,
        "net_spend_by_year": net_spend_by_year_chk,
        "has_expiring_ben_trad": has_expiring_ben_trad,
        "expiring_specs": expiring_specs,
        "expiring_ids": expiring_ids,
        "win_specs": win_specs,
        "post_ben_age": post_ben_age,
        "init_ben_bal_map": init_ben_bal_map,
        "init_ben_rmd_map": init_ben_rmd_map,
        "eff_s1_roth_basis": eff_s1_roth_basis,
    }


def resolve_effective_retirement_dp_precision(
    *,
    requested_dp_precision: Optional[str],
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    taxable_basis_pct: float,
    base_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    ss_benefit: float,
    ss_benefit_start_age: int,
    spouse_ss_benefit: float,
    spouse_ss_start_age: int,
    household_size: int,
    state: str,
    filing_status: str,
    per_person_market_premium: float,
    spouse_age_diff: int,
    younger_spouse_trad_share: float,
    enable_sepp: bool,
    state_tax_rate: float,
    current_year: int,
    do_conversions: bool,
    prior_2yr_magi: float,
    cash_percent_cash: float,
    spend_items: Tuple[Tuple[int, float], ...],
    nontax_items: Tuple[Tuple[int, float], ...],
    supp_items: Tuple[Tuple[int, float], ...],
    legacy_tax_rate: float,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    extend_senior_bonus: bool = False,
    primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_emp_rmd_base: Optional[float] = None,
    initial_younger_emp_rmd_base: Optional[float] = None,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    taxable_interest_yield_rate: Optional[float] = None,
    spending_policy: str = DecumulationKeys.SPENDING_POLICY_FIXED,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    initial_ben_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
    initial_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    qcd_items: Tuple[Tuple[int, float, float], ...] = (),
    primary_qcd_ineligible_share: float = 0.0,
    younger_qcd_ineligible_share: float = 0.0,
    initial_primary_qcd_ytd: float = 0.0,
    initial_younger_qcd_ytd: float = 0.0,
    initial_primary_rmd_ytd: float = 0.0,
    initial_younger_rmd_ytd: float = 0.0,
    initial_primary_emp_rmd_ytd: Optional[float] = None,
    initial_younger_emp_rmd_ytd: Optional[float] = None,
    initial_primary_roth_converted_ytd: float = 0.0,
    initial_younger_roth_converted_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0,
    initial_younger_sepp_ytd: float = 0.0,
    primary_is_person_2: bool = False,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = None,
    extend_salt_cap: bool = False,
    asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM,
    w_stock: float = 1.0,
    w_bond: float = 0.0,
    w_cash: float = 0.0,
    r_bond: float = 0.0,
    r_cash: float = 0.0,
    y_bond: Optional[float] = None,
    y_cash: Optional[float] = None,
    y_stock_div: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    initial_unseasoned_conversions: Tuple[Tuple[int, float], ...] = (),
    initial_hsa_bal: float = 0.0,
    medical_spend_items: Tuple[Tuple[int, float], ...] = (),
) -> Tuple[str, bool]:
    """
    Determines `(effective_dp_precision, dp_can_refine)` for a retirement trajectory solve,
    performing a non-mutating sticky probe against `STAGE1_HIGH_CACHE` (and `BEN4D_HIGH_CACHE`
    when expiring Beneficiary Traditional IRAs exist) when `'standard'` is requested.
    """
    req_tier = normalize_dp_precision(requested_dp_precision, strict=False)
    has_expiring_ben_trad = has_active_expiring_beneficiary_trad(
        beneficiary_specs, initial_ben_balances
    )
    if (not do_conversions or trad_bal <= 0.0) and not has_expiring_ben_trad:
        return DP_PRECISION_NOT_APPLICABLE, False
    if req_tier == DP_PRECISION_HIGH:
        return DP_PRECISION_HIGH, True
    if STAGE1_HIGH_CACHE.cache_info().currsize == 0:
        return DP_PRECISION_STANDARD, True

    prep = _prepare_retirement_stage1_and_ben4d_context(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        taxable_basis_pct=taxable_basis_pct,
        base_spend=base_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=real_return,
        ss_benefit=ss_benefit,
        ss_benefit_start_age=ss_benefit_start_age,
        spouse_ss_benefit=spouse_ss_benefit,
        spouse_ss_start_age=spouse_ss_start_age,
        household_size=household_size,
        state=state,
        filing_status=filing_status,
        per_person_market_premium=per_person_market_premium,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_spouse_trad_share,
        enable_sepp=enable_sepp,
        state_tax_rate=state_tax_rate,
        current_year=current_year,
        do_conversions=do_conversions,
        prior_2yr_magi=prior_2yr_magi,
        cash_percent_cash=cash_percent_cash,
        spend_items=spend_items,
        nontax_items=nontax_items,
        supp_items=supp_items,
        legacy_tax_rate=legacy_tax_rate,
        prior_1yr_magi=prior_1yr_magi,
        birth_year=birth_year,
        spouse_birth_year=spouse_birth_year,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age,
        initial_primary_sepp=initial_primary_sepp,
        initial_spouse_sepp=initial_spouse_sepp,
        initial_primary_rmd_base=initial_primary_rmd_base,
        initial_younger_rmd_base=initial_younger_rmd_base,
        initial_primary_emp_rmd_base=initial_primary_emp_rmd_base,
        initial_younger_emp_rmd_base=initial_younger_emp_rmd_base,
        inflation_rate=inflation_rate,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        spending_policy=spending_policy,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        beneficiary_specs=beneficiary_specs,
        initial_ben_balances=initial_ben_balances,
        initial_ben_rmd_bases=initial_ben_rmd_bases,
        optimization_goal=optimization_goal,
        ss_pia_1=ss_pia_1,
        ss_pia_2=ss_pia_2,
        qcd_items=qcd_items,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        initial_primary_qcd_ytd=initial_primary_qcd_ytd,
        initial_younger_qcd_ytd=initial_younger_qcd_ytd,
        initial_primary_rmd_ytd=initial_primary_rmd_ytd,
        initial_younger_rmd_ytd=initial_younger_rmd_ytd,
        initial_primary_emp_rmd_ytd=initial_primary_emp_rmd_ytd,
        initial_younger_emp_rmd_ytd=initial_younger_emp_rmd_ytd,
        initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
        initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
        initial_primary_sepp_ytd=initial_primary_sepp_ytd,
        initial_younger_sepp_ytd=initial_younger_sepp_ytd,
        primary_is_person_2=primary_is_person_2,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
        schedule_a=schedule_a,
        schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=asset_location_mode,
        w_stock=w_stock,
        w_bond=w_bond,
        w_cash=w_cash,
        r_bond=r_bond,
        r_cash=r_cash,
        y_bond=y_bond,
        y_cash=y_cash,
        y_stock_div=y_stock_div,
        initial_roth_contrib_basis=initial_roth_contrib_basis,
        initial_unseasoned_conversions=initial_unseasoned_conversions,
        initial_hsa_bal=initial_hsa_bal,
        medical_spend_items=medical_spend_items,
    )
    tight_env = prep["tight_env"]
    high_s1_key, _ = build_quantized_stage1_request(
        tier=DP_PRECISION_HIGH,
        has_aca_bridge=tight_env.has_aca_bridge,
        is_short_pre65_bridge=tight_env.is_short_pre65_bridge,
        has_meaningful_roth=prep["has_meaningful_roth"],
        stage1_kwargs=prep["stage1_kwargs"],
    )
    if not STAGE1_HIGH_CACHE.contains(high_s1_key):
        return DP_PRECISION_STANDARD, True

    if prep["has_expiring_ben_trad"] and prep["win_specs"]:
        high_4d_key, _ = build_quantized_ben4d_request(
            tier=DP_PRECISION_HIGH, year_specs=prep["win_specs"], profile=prep["profile"],
            expiring_trad_specs=prep["expiring_specs"], init_trad_bal=trad_bal,
            init_roth_bal=prep["init_roth_plus_hsa"], init_cash_bal=cash_bal,
            init_ben_balances=prep["init_ben_bal_map"], init_rmd_bases=prep["init_ben_rmd_map"],
            post_ben_age=prep["post_ben_age"], stage1_cache_key=high_s1_key,
            grid_t_3d_max=tight_env.max_trad, grid_r_3d_max=tight_env.max_roth,
            grid_c_3d_max=tight_env.max_cash, legacy_tax_rate=legacy_tax_rate,
            roth_heir_factor=prep["dp_roth_factor"], optimization_goal=prep["eff_goal"],
            retiree_eff_tax_rate=prep["retiree_eff_tax_rate"],
            taxable_basis_pct=taxable_basis_pct,
            initial_roth_contrib_basis=prep["eff_s1_roth_basis"],
            net_spend_by_year=prep["net_spend_by_year"],
        )
        if not BEN4D_HIGH_CACHE.contains(high_4d_key):
            return DP_PRECISION_STANDARD, True

    return DP_PRECISION_HIGH, True


def resolve_retirement_policy_surface(
    *,
    dp_precision: str = DP_PRECISION_STANDARD,
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    taxable_basis_pct: float,
    base_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    ss_benefit: float,
    ss_benefit_start_age: int,
    spouse_ss_benefit: float,
    spouse_ss_start_age: int,
    household_size: int,
    state: str,
    filing_status: str,
    per_person_market_premium: float,
    spouse_age_diff: int,
    younger_spouse_trad_share: float,
    enable_sepp: bool,
    state_tax_rate: float,
    current_year: int,
    do_conversions: bool = True,
    prior_2yr_magi: Optional[float] = None,
    cash_percent_cash: float = 0.0,
    spend_items: Tuple[Tuple[int, float], ...] = (),
    nontax_items: Tuple[Tuple[int, float], ...] = (),
    supp_items: Tuple[Tuple[int, float], ...] = (),
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    extend_senior_bonus: bool = False,
    primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_emp_rmd_base: Optional[float] = None,
    initial_younger_emp_rmd_base: Optional[float] = None,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    taxable_interest_yield_rate: Optional[float] = None,
    spending_policy: str = DecumulationKeys.SPENDING_POLICY_FIXED,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    initial_ben_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
    initial_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    qcd_items: Tuple[Tuple[int, float, float], ...] = (),
    primary_qcd_ineligible_share: float = 0.0,
    younger_qcd_ineligible_share: float = 0.0,
    initial_primary_qcd_ytd: float = 0.0,
    initial_younger_qcd_ytd: float = 0.0,
    initial_primary_rmd_ytd: float = 0.0,
    initial_younger_rmd_ytd: float = 0.0,
    initial_primary_emp_rmd_ytd: Optional[float] = None,
    initial_younger_emp_rmd_ytd: Optional[float] = None,
    initial_primary_roth_converted_ytd: float = 0.0,
    initial_younger_roth_converted_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0,
    initial_younger_sepp_ytd: float = 0.0,
    primary_is_person_2: bool = False,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = None,
    extend_salt_cap: bool = False,
    asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM,
    w_stock: float = 1.0,
    w_bond: float = 0.0,
    w_cash: float = 0.0,
    r_bond: float = 0.0,
    r_cash: float = 0.0,
    y_bond: Optional[float] = None,
    y_cash: Optional[float] = None,
    y_stock_div: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    initial_unseasoned_conversions: Tuple[Tuple[int, float], ...] = (),
    initial_hsa_bal: float = 0.0,
    medical_spend_items: Tuple[Tuple[int, float], ...] = (),
    ref_state_items: Tuple[Tuple[int, float, float, float, float, float], ...] = (),
) -> Optional[Stage1PolicySurface]:
    """
    Reconstructs or non-mutatingly peeks the cached Stage-1 3D (and optional 4D Beneficiary)
    Bellman policy surface for closed-loop Monte Carlo replay without incrementing Stage-1
    hit/miss counters when already cached by `cached_retirement_solve`.
    """
    has_expiring_chk = has_active_expiring_beneficiary_trad(
        beneficiary_specs, initial_ben_balances
    )
    if (not do_conversions or trad_bal <= 0.0) and not has_expiring_chk:
        return None

    req_tier = normalize_dp_precision(dp_precision, strict=False)
    prep = _prepare_retirement_stage1_and_ben4d_context(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        taxable_basis_pct=taxable_basis_pct,
        base_spend=base_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=real_return,
        ss_benefit=ss_benefit,
        ss_benefit_start_age=ss_benefit_start_age,
        spouse_ss_benefit=spouse_ss_benefit,
        spouse_ss_start_age=spouse_ss_start_age,
        household_size=household_size,
        state=state,
        filing_status=filing_status,
        per_person_market_premium=per_person_market_premium,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_spouse_trad_share,
        enable_sepp=enable_sepp,
        state_tax_rate=state_tax_rate,
        current_year=current_year,
        do_conversions=do_conversions,
        prior_2yr_magi=prior_2yr_magi,
        cash_percent_cash=cash_percent_cash,
        spend_items=spend_items,
        nontax_items=nontax_items,
        supp_items=supp_items,
        legacy_tax_rate=legacy_tax_rate,
        prior_1yr_magi=prior_1yr_magi,
        birth_year=birth_year,
        spouse_birth_year=spouse_birth_year,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age,
        initial_primary_sepp=initial_primary_sepp,
        initial_spouse_sepp=initial_spouse_sepp,
        initial_primary_rmd_base=initial_primary_rmd_base,
        initial_younger_rmd_base=initial_younger_rmd_base,
        initial_primary_emp_rmd_base=initial_primary_emp_rmd_base,
        initial_younger_emp_rmd_base=initial_younger_emp_rmd_base,
        inflation_rate=inflation_rate,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        spending_policy=spending_policy,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        beneficiary_specs=beneficiary_specs,
        initial_ben_balances=initial_ben_balances,
        initial_ben_rmd_bases=initial_ben_rmd_bases,
        optimization_goal=optimization_goal,
        ss_pia_1=ss_pia_1,
        ss_pia_2=ss_pia_2,
        qcd_items=qcd_items,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        initial_primary_qcd_ytd=initial_primary_qcd_ytd,
        initial_younger_qcd_ytd=initial_younger_qcd_ytd,
        initial_primary_rmd_ytd=initial_primary_rmd_ytd,
        initial_younger_rmd_ytd=initial_younger_rmd_ytd,
        initial_primary_emp_rmd_ytd=initial_primary_emp_rmd_ytd,
        initial_younger_emp_rmd_ytd=initial_younger_emp_rmd_ytd,
        initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
        initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
        initial_primary_sepp_ytd=initial_primary_sepp_ytd,
        initial_younger_sepp_ytd=initial_younger_sepp_ytd,
        primary_is_person_2=primary_is_person_2,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
        schedule_a=schedule_a,
        schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=asset_location_mode,
        w_stock=w_stock,
        w_bond=w_bond,
        w_cash=w_cash,
        r_bond=r_bond,
        r_cash=r_cash,
        y_bond=y_bond,
        y_cash=y_cash,
        y_stock_div=y_stock_div,
        initial_roth_contrib_basis=initial_roth_contrib_basis,
        initial_unseasoned_conversions=initial_unseasoned_conversions,
        initial_hsa_bal=initial_hsa_bal,
        medical_spend_items=medical_spend_items,
    )
    tight_env = prep["tight_env"]
    s1_kwargs = prep["stage1_kwargs"]
    has_meaningful_roth = prep["has_meaningful_roth"]
    has_expiring_ben_trad = prep["has_expiring_ben_trad"]
    win_specs = prep["win_specs"]

    ben4d_probe_kwargs: Optional[Dict[str, Any]] = (
        {
            "year_specs": win_specs, "profile": prep["profile"],
            "expiring_trad_specs": prep["expiring_specs"],
            "init_trad_bal": trad_bal, "init_roth_bal": prep["init_roth_plus_hsa"],
            "init_cash_bal": cash_bal, "init_ben_balances": prep["init_ben_bal_map"],
            "init_rmd_bases": prep["init_ben_rmd_map"], "post_ben_age": prep["post_ben_age"],
            "grid_t_3d_max": tight_env.max_trad, "grid_r_3d_max": tight_env.max_roth,
            "grid_c_3d_max": tight_env.max_cash, "legacy_tax_rate": legacy_tax_rate,
            "roth_heir_factor": prep["dp_roth_factor"], "optimization_goal": prep["eff_goal"],
            "retiree_eff_tax_rate": prep["retiree_eff_tax_rate"],
            "taxable_basis_pct": taxable_basis_pct,
            "initial_roth_contrib_basis": prep["eff_s1_roth_basis"],
            "net_spend_by_year": prep["net_spend_by_year"],
        }
        if (has_expiring_ben_trad and win_specs)
        else None
    )

    s1_surface: Optional[Dict[str, Any]] = None
    active_tier = req_tier
    active_s1_key: Optional[Tuple[Any, ...]] = None

    high_s1_key, _ = build_quantized_stage1_request(
        tier=DP_PRECISION_HIGH,
        has_aca_bridge=tight_env.has_aca_bridge,
        is_short_pre65_bridge=tight_env.is_short_pre65_bridge,
        has_meaningful_roth=has_meaningful_roth,
        stage1_kwargs=s1_kwargs,
    )
    found_high, peeked_high = STAGE1_HIGH_CACHE.peek(high_s1_key)
    if found_high:
        high_ok = True
        if req_tier == DP_PRECISION_STANDARD and ben4d_probe_kwargs is not None:
            high_4d_probe, _ = build_quantized_ben4d_request(
                tier=DP_PRECISION_HIGH,
                stage1_cache_key=high_s1_key,
                **ben4d_probe_kwargs,
            )
            high_ok = BEN4D_HIGH_CACHE.contains(high_4d_probe)
        if high_ok:
            s1_surface = peeked_high
            active_tier = DP_PRECISION_HIGH
            active_s1_key = high_s1_key

    if s1_surface is None and req_tier == DP_PRECISION_STANDARD:
        std_s1_key, _ = build_quantized_stage1_request(
            tier=DP_PRECISION_STANDARD,
            has_aca_bridge=tight_env.has_aca_bridge,
            is_short_pre65_bridge=tight_env.is_short_pre65_bridge,
            has_meaningful_roth=has_meaningful_roth,
            stage1_kwargs=s1_kwargs,
        )
        found_std, peeked_std = STAGE1_STANDARD_CACHE.peek(std_s1_key)
        if found_std:
            s1_surface = peeked_std
            active_tier = DP_PRECISION_STANDARD
            active_s1_key = std_s1_key

    if s1_surface is None:
        s1_surface, active_tier = resolve_cached_stage1_surface(
            dp_precision=req_tier,
            has_aca_bridge=tight_env.has_aca_bridge,
            is_short_pre65_bridge=tight_env.is_short_pre65_bridge,
            has_meaningful_roth=has_meaningful_roth,
            stage1_kwargs=s1_kwargs,
            ben4d_probe_kwargs=ben4d_probe_kwargs,
        )
        active_s1_key = s1_surface.get("stage1_cache_key")

    win_4d: Optional[BeneficiaryWindow4DResult] = None
    if ben4d_probe_kwargs is not None:
        b4d_key, _ = build_quantized_ben4d_request(
            tier=active_tier,
            stage1_cache_key=active_s1_key,
            **ben4d_probe_kwargs,
        )
        target_4d_cache = BEN4D_HIGH_CACHE if active_tier == DP_PRECISION_HIGH else BEN4D_STANDARD_CACHE
        found_4d, peeked_4d = target_4d_cache.peek(b4d_key)
        if found_4d:
            win_4d = peeked_4d
        else:
            win_4d, _ = resolve_cached_ben4d_window(
                dp_precision=active_tier,
                v_3d_post=s1_surface["value_tables"].get(prep["post_ben_age"]),
                grid_t_3d=s1_surface["grid_trad"], grid_r_3d=s1_surface["grid_roth"],
                grid_c_3d=s1_surface["grid_cash"], stage1_cache_key=active_s1_key,
                year_specs=win_specs, profile=prep["profile"],
                expiring_trad_specs=prep["expiring_specs"],
                init_trad_bal=trad_bal, init_roth_bal=prep["init_roth_plus_hsa"],
                init_cash_bal=cash_bal, init_ben_balances=prep["init_ben_bal_map"],
                init_rmd_bases=prep["init_ben_rmd_map"], post_ben_age=prep["post_ben_age"],
                legacy_tax_rate=legacy_tax_rate, roth_heir_factor=prep["dp_roth_factor"],
                optimization_goal=prep["eff_goal"],
                retiree_eff_tax_rate=prep["retiree_eff_tax_rate"],
                taxable_basis_pct=taxable_basis_pct,
                initial_roth_contrib_basis=prep["eff_s1_roth_basis"],
                net_spend_by_year=prep["net_spend_by_year"],
            )

    ref_map = (
        {int(item_r[0]): tuple(item_r[1:]) for item_r in ref_state_items}
        if ref_state_items
        else None
    )
    prof_s = prep["profile"]
    is_self_surf = prep["eff_goal"] == OPTIMIZATION_GOAL_SELF
    return Stage1PolicySurface(
        grid_trad=s1_surface["grid_trad"], grid_roth=s1_surface["grid_roth"],
        grid_cash=s1_surface["grid_cash"], policy_tables=s1_surface["policy_tables"],
        value_tables=s1_surface.get("value_tables"),
        trad_spend_tables=s1_surface.get("trad_spend_tables"),
        preserve_stepup_tables=s1_surface.get("preserve_stepup_tables"),
        progressive_heir_tax=(not is_self_surf),
        include_estate_tax=(False if is_self_surf else None),
        win_4d=win_4d, expiring_ben_trad_ids=prep["expiring_ids"],
        mean_real_return=float(real_return), dp_trad_tax_rate=prep["dp_trad_tax_rate"],
        dp_roth_factor=prep["dp_roth_factor"], net_spend_by_age=prep["net_spend_by_age"],
        reference_trajectory=ref_map, asset_location_mode=prof_s.asset_location_mode,
        w_stock=prof_s.w_stock, w_bond=prof_s.w_bond, w_cash=prof_s.w_cash,
        mean_r_bond=prof_s.r_bond, mean_r_cash=prof_s.r_cash,
    )


def get_stage1_cache_stats() -> Dict[str, Dict[str, int]]:
    """Returns a public snapshot of hits, misses, maxsize, and currsize across all DP caches."""
    ret_info = cached_retirement_solve.cache_info()
    cone_info = cached_stochastic_cone.cache_info()
    return {
        "stage1_standard": STAGE1_STANDARD_CACHE.cache_info()._asdict(),
        "stage1_high": STAGE1_HIGH_CACHE.cache_info()._asdict(),
        "ben4d_standard": BEN4D_STANDARD_CACHE.cache_info()._asdict(),
        "ben4d_high": BEN4D_HIGH_CACHE.cache_info()._asdict(),
        "retirement_solve": {
            "hits": int(ret_info.hits),
            "misses": int(ret_info.misses),
            "maxsize": int(ret_info.maxsize or 0),
            "currsize": int(ret_info.currsize),
        },
        "stochastic_cone": {
            "hits": int(cone_info.hits),
            "misses": int(cone_info.misses),
            "maxsize": int(cone_info.maxsize or 0),
            "currsize": int(cone_info.currsize),
        },
    }


def clear_all_decumulation_caches() -> None:
    """Clears all Stage-1 3D, 4D Beneficiary, full-solve, and stochastic cone LRU caches."""
    STAGE1_STANDARD_CACHE.cache_clear()
    STAGE1_HIGH_CACHE.cache_clear()
    BEN4D_STANDARD_CACHE.cache_clear()
    BEN4D_HIGH_CACHE.cache_clear()
    WORKING_SEAM_ANCHOR_CACHE.cache_clear()
    cached_retirement_solve.cache_clear()
    cached_stochastic_cone.cache_clear()


@single_flight_lru_cache(maxsize=64)
def cached_retirement_solve(
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    taxable_basis_pct: float,
    base_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    ss_benefit: float,
    ss_benefit_start_age: int,
    spouse_ss_benefit: float,
    spouse_ss_start_age: int,
    household_size: int,
    state: str,
    filing_status: str,
    per_person_market_premium: float,
    spouse_age_diff: int,
    younger_spouse_trad_share: float,
    enable_sepp: bool,
    state_tax_rate: float,
    current_year: int,
    do_conversions: bool,
    prior_2yr_magi: float,
    cash_percent_cash: float,
    spend_items: Tuple[Tuple[int, float], ...],
    nontax_items: Tuple[Tuple[int, float], ...],
    supp_items: Tuple[Tuple[int, float], ...],
    legacy_tax_rate: float,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    extend_senior_bonus: bool = False,
    primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_emp_rmd_base: Optional[float] = None,
    initial_younger_emp_rmd_base: Optional[float] = None,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    taxable_interest_yield_rate: Optional[float] = None,
    spending_policy: str = DecumulationKeys.SPENDING_POLICY_FIXED,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    initial_ben_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
    initial_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    qcd_items: Tuple[Tuple[int, float, float], ...] = (),
    primary_qcd_ineligible_share: float = 0.0,
    younger_qcd_ineligible_share: float = 0.0,
    initial_primary_qcd_ytd: float = 0.0,
    initial_younger_qcd_ytd: float = 0.0,
    initial_primary_rmd_ytd: float = 0.0,
    initial_younger_rmd_ytd: float = 0.0,
    initial_primary_emp_rmd_ytd: Optional[float] = None,
    initial_younger_emp_rmd_ytd: Optional[float] = None,
    initial_primary_roth_converted_ytd: float = 0.0,
    initial_younger_roth_converted_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0,
    initial_younger_sepp_ytd: float = 0.0,
    primary_is_person_2: bool = False,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = None,
    extend_salt_cap: bool = False,
    asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM,
    w_stock: float = 1.0,
    w_bond: float = 0.0,
    w_cash: float = 0.0,
    r_bond: float = 0.0,
    r_cash: float = 0.0,
    y_bond: Optional[float] = None,
    y_cash: Optional[float] = None,
    y_stock_div: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    initial_unseasoned_conversions: Tuple[Tuple[int, float], ...] = (),
    initial_hsa_bal: float = 0.0,
    medical_spend_items: Tuple[Tuple[int, float], ...] = (),
    dp_precision: str = DP_PRECISION_STANDARD,
) -> Tuple[Tuple[AnnualTrajectoryRow, ...], Tuple[AnnualTrajectoryRow, ...]]:
    spend_sched = dict(spend_items) if spend_items else None
    nontax_sched = dict(nontax_items) if nontax_items else None
    supp_sched = dict(supp_items) if supp_items else None
    qcd_sched = {int(a): (float(q1), float(q2)) for a, q1, q2 in qcd_items} if qcd_items else None
    med_sched = dict(medical_spend_items) if medical_spend_items else None
    eff_avoid_medicaid = round(float(per_person_market_premium), 2) > 0.0

    naive_rows = simulate_naive_bridge_withdrawal(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        target_spend=base_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=real_return,
        filing_status=filing_status,
        state=state,
        household_size=household_size,
        market_premium=per_person_market_premium,
        cash_percent_cash=cash_percent_cash,
        avoid_medicaid=eff_avoid_medicaid,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_spouse_trad_share,
        ss_benefit=ss_benefit,
        ss_benefit_start_age=ss_benefit_start_age,
        spouse_ss_benefit=spouse_ss_benefit,
        spouse_ss_start_age=spouse_ss_start_age,
        ss_pia_1=ss_pia_1,
        ss_pia_2=ss_pia_2,
        state_tax_rate=state_tax_rate,
        current_year=current_year,
        enable_sepp=enable_sepp,
        taxable_basis_pct=taxable_basis_pct,
        inflation_rate=inflation_rate,
        age_spend_schedule=spend_sched,
        age_nontaxable_inflow_schedule=nontax_sched,
        age_supplemental_income_schedule=supp_sched,
        prior_2yr_magi=prior_2yr_magi,
        prior_1yr_magi=prior_1yr_magi,
        birth_year=birth_year,
        spouse_birth_year=spouse_birth_year,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age,
        initial_primary_sepp=initial_primary_sepp,
        initial_spouse_sepp=initial_spouse_sepp,
        initial_primary_rmd_base=initial_primary_rmd_base,
        initial_younger_rmd_base=initial_younger_rmd_base,
        initial_primary_emp_rmd_base=initial_primary_emp_rmd_base,
        initial_younger_emp_rmd_base=initial_younger_emp_rmd_base,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        spending_policy=spending_policy,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        beneficiary_specs=beneficiary_specs,
        initial_ben_balances=initial_ben_balances,
        initial_ben_rmd_bases=initial_ben_rmd_bases,
        age_qcd_schedule=qcd_sched,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        initial_primary_qcd_ytd=initial_primary_qcd_ytd,
        initial_younger_qcd_ytd=initial_younger_qcd_ytd,
        initial_primary_rmd_ytd=initial_primary_rmd_ytd,
        initial_younger_rmd_ytd=initial_younger_rmd_ytd,
        initial_primary_emp_rmd_ytd=initial_primary_emp_rmd_ytd,
        initial_younger_emp_rmd_ytd=initial_younger_emp_rmd_ytd,
        initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
        initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
        initial_primary_sepp_ytd=initial_primary_sepp_ytd,
        initial_younger_sepp_ytd=initial_younger_sepp_ytd,
        primary_is_person_2=primary_is_person_2,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
        schedule_a=schedule_a,
        schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=asset_location_mode,
        w_stock=w_stock,
        w_bond=w_bond,
        w_cash=w_cash,
        r_bond=r_bond,
        r_cash=r_cash,
        y_bond=y_bond,
        y_cash=y_cash,
        y_stock_div=y_stock_div,
        initial_roth_contrib_basis=initial_roth_contrib_basis,
        initial_unseasoned_conversions=initial_unseasoned_conversions,
        initial_hsa_bal=initial_hsa_bal,
        age_medical_spend_schedule=med_sched,
    )

    has_expiring_ben_trad = has_active_expiring_beneficiary_trad(
        beneficiary_specs, initial_ben_balances
    )
    if (not do_conversions or trad_bal <= 0.0) and not has_expiring_ben_trad:
        return tuple(naive_rows), tuple(naive_rows)

    opt_rows = run_tube_solve_withdrawal(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        target_spend=base_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=real_return,
        ss_benefit=ss_benefit,
        ss_benefit_start_age=ss_benefit_start_age,
        spouse_ss_benefit=spouse_ss_benefit,
        spouse_ss_start_age=spouse_ss_start_age,
        ss_pia_1=ss_pia_1,
        ss_pia_2=ss_pia_2,
        household_size=household_size,
        state=state,
        filing_status=filing_status,
        market_premium=per_person_market_premium,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_spouse_trad_share,
        do_conversions=bool(do_conversions),
        cash_percent_cash=cash_percent_cash,
        avoid_medicaid_for_non_seniors=eff_avoid_medicaid,
        optimization_goal=optimization_goal,
        legacy_tax_rate=legacy_tax_rate,
        enable_sepp=enable_sepp,
        taxable_basis_pct=taxable_basis_pct,
        state_tax_rate=state_tax_rate,
        inflation_rate=inflation_rate,
        current_year=current_year,
        age_spend_schedule=spend_sched,
        age_nontaxable_inflow_schedule=nontax_sched,
        age_supplemental_income_schedule=supp_sched,
        prior_2yr_magi=prior_2yr_magi,
        prior_1yr_magi=prior_1yr_magi,
        birth_year=birth_year,
        spouse_birth_year=spouse_birth_year,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age,
        initial_primary_sepp=initial_primary_sepp,
        initial_spouse_sepp=initial_spouse_sepp,
        initial_primary_rmd_base=initial_primary_rmd_base,
        initial_younger_rmd_base=initial_younger_rmd_base,
        initial_primary_emp_rmd_base=initial_primary_emp_rmd_base,
        initial_younger_emp_rmd_base=initial_younger_emp_rmd_base,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        spending_policy=spending_policy,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        beneficiary_specs=beneficiary_specs,
        initial_ben_balances=initial_ben_balances,
        initial_ben_rmd_bases=initial_ben_rmd_bases,
        age_qcd_schedule=qcd_sched,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        initial_primary_qcd_ytd=initial_primary_qcd_ytd,
        initial_younger_qcd_ytd=initial_younger_qcd_ytd,
        initial_primary_rmd_ytd=initial_primary_rmd_ytd,
        initial_younger_rmd_ytd=initial_younger_rmd_ytd,
        initial_primary_emp_rmd_ytd=initial_primary_emp_rmd_ytd,
        initial_younger_emp_rmd_ytd=initial_younger_emp_rmd_ytd,
        initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
        initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
        initial_primary_sepp_ytd=initial_primary_sepp_ytd,
        initial_younger_sepp_ytd=initial_younger_sepp_ytd,
        primary_is_person_2=primary_is_person_2,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
        schedule_a=schedule_a,
        schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=asset_location_mode,
        w_stock=w_stock,
        w_bond=w_bond,
        w_cash=w_cash,
        r_bond=r_bond,
        r_cash=r_cash,
        y_bond=y_bond,
        y_cash=y_cash,
        y_stock_div=y_stock_div,
        initial_roth_contrib_basis=initial_roth_contrib_basis,
        initial_unseasoned_conversions=initial_unseasoned_conversions,
        initial_hsa_bal=initial_hsa_bal,
        age_medical_spend_schedule=med_sched,
        dp_precision=dp_precision,
    )
    return tuple(opt_rows), tuple(naive_rows)


@single_flight_lru_cache(maxsize=64)
def cached_stochastic_cone(
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    taxable_basis_pct: float,
    base_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    volatility: float,
    ss_benefit: float,
    ss_benefit_start_age: int,
    spouse_ss_benefit: float,
    spouse_ss_start_age: int,
    household_size: int,
    state: str,
    filing_status: str,
    per_person_market_premium: float,
    spouse_age_diff: int,
    younger_spouse_trad_share: float,
    enable_sepp: bool,
    state_tax_rate: float,
    spending_policy: str,
    stocks_share: float,
    bonds_share: float,
    cash_share: float,
    conv_items: Tuple[Tuple[int, float], ...],
    trad_w_items: Tuple[Tuple[int, float], ...],
    spend_items: Tuple[Tuple[int, float], ...],
    nontax_items: Tuple[Tuple[int, float], ...],
    supp_items: Tuple[Tuple[int, float], ...],
    mc_runs: int,
    cone_start_yr: int,
    prior_2yr_magi: Optional[float] = None,
    prior_1yr_magi: Optional[float] = None,
    birth_year: Optional[int] = None,
    spouse_birth_year: Optional[int] = None,
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
    extend_senior_bonus: bool = False,
    primary_end_age: Optional[int] = None,
    spouse_end_age: Optional[int] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_emp_rmd_base: Optional[float] = None,
    initial_younger_emp_rmd_base: Optional[float] = None,
    inflation_rate: float = CALC_DEFAULT_INFLATION_RATE,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    bond_real_return: float = DEFAULT_BOND_REAL_RETURN_PCT / 100.0,
    bond_volatility: float = DEFAULT_BOND_VOLATILITY_PCT / 100.0,
    cash_real_return: float = DEFAULT_CASH_REAL_RETURN_PCT / 100.0,
    cash_volatility: float = DEFAULT_CASH_VOLATILITY_PCT / 100.0,
    taxable_interest_yield_rate: Optional[float] = None,
    seed: int = DEFAULT_MC_SEED,
    beneficiary_specs: Tuple[BeneficiaryAccountSpec, ...] = (),
    initial_ben_balances: Optional[Tuple[Tuple[int, float], ...]] = None,
    initial_ben_rmd_bases: Optional[Tuple[Tuple[int, float], ...]] = None,
    ben_vol_items: Tuple[Tuple[int, float], ...] = (),
    det_ben_start_items: Tuple[Tuple[int, float], ...] = (),
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
    qcd_items: Tuple[Tuple[int, float, float], ...] = (),
    primary_qcd_ineligible_share: float = 0.0,
    younger_qcd_ineligible_share: float = 0.0,
    initial_primary_qcd_ytd: float = 0.0,
    initial_younger_qcd_ytd: float = 0.0,
    initial_primary_rmd_ytd: float = 0.0,
    initial_younger_rmd_ytd: float = 0.0,
    initial_primary_emp_rmd_ytd: Optional[float] = None,
    initial_younger_emp_rmd_ytd: Optional[float] = None,
    initial_primary_roth_converted_ytd: float = 0.0,
    initial_younger_roth_converted_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0,
    initial_younger_sepp_ytd: float = 0.0,
    primary_is_person_2: bool = False,
    local_tax_rate: float = 0.0,
    flat_state_tax_rate_override: Optional[float] = None,
    future_state: str = "",
    future_state_year: Optional[int] = None,
    schedule_a: Optional[ScheduleADeductionInputs] = None,
    schedule_a_by_year: Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]] = None,
    extend_salt_cap: bool = False,
    asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM,
    bond_nominal_yield_rate: Optional[float] = None,
    cash_nominal_yield_rate: Optional[float] = None,
    equity_dividend_yield_rate: float = 0.0,
    initial_roth_contrib_basis: Optional[float] = None,
    initial_unseasoned_conversions: Tuple[Tuple[int, float], ...] = (),
    initial_hsa_bal: float = 0.0,
    medical_spend_items: Tuple[Tuple[int, float], ...] = (),
    closed_loop_conversions: bool = False,
    do_conversions: bool = True,
    dp_precision: str = DP_PRECISION_STANDARD,
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL,
    cash_percent_cash: Optional[float] = None,
    ref_state_items: Tuple[Tuple[int, float, float, float, float, float], ...] = (),
) -> StochasticDecumulationConeResult:
    qcd_sched = {int(a): (float(q1), float(q2)) for a, q1, q2 in qcd_items} if qcd_items else None
    med_sched = dict(medical_spend_items) if medical_spend_items else None
    policy_surface: Optional[Stage1PolicySurface] = None
    if closed_loop_conversions:
        eff_r_ret = max(-0.50, float(real_return))
        eff_cash_pct_c = (
            float(cash_percent_cash)
            if cash_percent_cash is not None
            else min(1.0, max(0.0, float(bonds_share) + float(cash_share)))
        )
        sw_c = max(0.0, float(stocks_share))
        bw_c = max(0.0, float(bonds_share))
        cw_c = max(0.0, float(cash_share))
        tw_c = sw_c + bw_c + cw_c
        if tw_c <= 0.0:
            sw_c, bw_c, cw_c = 1.0, 0.0, 0.0
        elif abs(tw_c - 1.0) > 1e-3:
            sw_c, bw_c, cw_c = sw_c / tw_c, bw_c / tw_c, cw_c / tw_c
        policy_surface = resolve_retirement_policy_surface(
            dp_precision=dp_precision,
            trad_bal=trad_bal,
            roth_bal=roth_bal,
            cash_bal=cash_bal,
            taxable_basis_pct=taxable_basis_pct,
            base_spend=base_spend,
            retirement_age=retirement_age,
            final_age=final_age,
            real_return=eff_r_ret,
            ss_benefit=ss_benefit,
            ss_benefit_start_age=ss_benefit_start_age,
            spouse_ss_benefit=spouse_ss_benefit,
            spouse_ss_start_age=spouse_ss_start_age,
            household_size=household_size,
            state=state,
            filing_status=filing_status,
            per_person_market_premium=per_person_market_premium,
            spouse_age_diff=spouse_age_diff,
            younger_spouse_trad_share=younger_spouse_trad_share,
            enable_sepp=enable_sepp,
            state_tax_rate=state_tax_rate,
            current_year=cone_start_yr,
            do_conversions=bool(do_conversions),
            prior_2yr_magi=prior_2yr_magi,
            cash_percent_cash=eff_cash_pct_c,
            spend_items=spend_items,
            nontax_items=nontax_items,
            supp_items=supp_items,
            legacy_tax_rate=legacy_tax_rate,
            prior_1yr_magi=prior_1yr_magi,
            birth_year=birth_year,
            spouse_birth_year=spouse_birth_year,
            extend_senior_bonus=extend_senior_bonus,
            primary_end_age=primary_end_age,
            spouse_end_age=spouse_end_age,
            initial_primary_sepp=initial_primary_sepp,
            initial_spouse_sepp=initial_spouse_sepp,
            initial_primary_rmd_base=initial_primary_rmd_base,
            initial_younger_rmd_base=initial_younger_rmd_base,
            initial_primary_emp_rmd_base=initial_primary_emp_rmd_base,
            initial_younger_emp_rmd_base=initial_younger_emp_rmd_base,
            inflation_rate=inflation_rate,
            taxable_interest_yield_rate=taxable_interest_yield_rate,
            spending_policy=spending_policy,
            swr_adjustment=swr_adjustment,
            change_cap_upper=change_cap_upper,
            change_cap_lower=change_cap_lower,
            withdrawal_floor=withdrawal_floor,
            beneficiary_specs=beneficiary_specs,
            initial_ben_balances=initial_ben_balances,
            initial_ben_rmd_bases=initial_ben_rmd_bases,
            optimization_goal=optimization_goal,
            ss_pia_1=ss_pia_1,
            ss_pia_2=ss_pia_2,
            qcd_items=qcd_items,
            primary_qcd_ineligible_share=primary_qcd_ineligible_share,
            younger_qcd_ineligible_share=younger_qcd_ineligible_share,
            initial_primary_qcd_ytd=initial_primary_qcd_ytd,
            initial_younger_qcd_ytd=initial_younger_qcd_ytd,
            initial_primary_rmd_ytd=initial_primary_rmd_ytd,
            initial_younger_rmd_ytd=initial_younger_rmd_ytd,
            initial_primary_emp_rmd_ytd=initial_primary_emp_rmd_ytd,
            initial_younger_emp_rmd_ytd=initial_younger_emp_rmd_ytd,
            initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
            initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
            initial_primary_sepp_ytd=initial_primary_sepp_ytd,
            initial_younger_sepp_ytd=initial_younger_sepp_ytd,
            primary_is_person_2=primary_is_person_2,
            local_tax_rate=local_tax_rate,
            flat_state_tax_rate_override=flat_state_tax_rate_override,
            future_state=future_state,
            future_state_year=future_state_year,
            schedule_a=schedule_a,
            schedule_a_by_year=schedule_a_by_year,
            extend_salt_cap=extend_salt_cap,
            asset_location_mode=asset_location_mode,
            w_stock=round(sw_c, 6),
            w_bond=round(bw_c, 6),
            w_cash=round(cw_c, 6),
            r_bond=round(float(bond_real_return), 6),
            r_cash=round(float(cash_real_return), 6),
            y_bond=bond_nominal_yield_rate,
            y_cash=cash_nominal_yield_rate,
            y_stock_div=equity_dividend_yield_rate,
            initial_roth_contrib_basis=initial_roth_contrib_basis,
            initial_unseasoned_conversions=initial_unseasoned_conversions,
            initial_hsa_bal=initial_hsa_bal,
            medical_spend_items=medical_spend_items,
            ref_state_items=ref_state_items,
        )
    return simulate_stochastic_decumulation_cone(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        taxable_basis_pct=taxable_basis_pct,
        base_spend=base_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=max(-0.50, float(real_return)),
        volatility=max(0.0, float(volatility)),
        ss_benefit=ss_benefit,
        ss_benefit_start_age=ss_benefit_start_age,
        spouse_ss_benefit=spouse_ss_benefit,
        spouse_ss_start_age=spouse_ss_start_age,
        ss_pia_1=ss_pia_1,
        ss_pia_2=ss_pia_2,
        household_size=household_size,
        state=state,
        filing_status=filing_status,
        per_person_market_premium=per_person_market_premium,
        spouse_age_diff=spouse_age_diff,
        younger_spouse_trad_share=younger_spouse_trad_share,
        enable_sepp=enable_sepp,
        state_tax_rate=state_tax_rate,
        spending_policy=spending_policy,
        stocks_share=stocks_share,
        bonds_share=bonds_share,
        cash_share=cash_share,
        planned_conversions=dict(conv_items) if conv_items else None,
        planned_trad_withdrawals=dict(trad_w_items) if trad_w_items else None,
        age_spend_schedule=dict(spend_items) if spend_items else None,
        age_nontaxable_inflow_schedule=dict(nontax_items) if nontax_items else None,
        age_supplemental_income_schedule=dict(supp_items) if supp_items else None,
        runs=max(20, int(mc_runs)),
        start_year=cone_start_yr,
        prior_2yr_magi=prior_2yr_magi,
        prior_1yr_magi=prior_1yr_magi,
        birth_year=birth_year,
        spouse_birth_year=spouse_birth_year,
        legacy_tax_rate=legacy_tax_rate,
        extend_senior_bonus=extend_senior_bonus,
        primary_end_age=primary_end_age,
        spouse_end_age=spouse_end_age,
        initial_primary_sepp=initial_primary_sepp,
        initial_spouse_sepp=initial_spouse_sepp,
        initial_primary_rmd_base=initial_primary_rmd_base,
        initial_younger_rmd_base=initial_younger_rmd_base,
        initial_primary_emp_rmd_base=initial_primary_emp_rmd_base,
        initial_younger_emp_rmd_base=initial_younger_emp_rmd_base,
        inflation_rate=inflation_rate,
        seed=seed,
        swr_adjustment=swr_adjustment,
        change_cap_upper=change_cap_upper,
        change_cap_lower=change_cap_lower,
        withdrawal_floor=withdrawal_floor,
        bond_real_return=bond_real_return,
        bond_volatility=bond_volatility,
        cash_real_return=cash_real_return,
        cash_volatility=cash_volatility,
        taxable_interest_yield_rate=taxable_interest_yield_rate,
        bond_nominal_yield_rate=bond_nominal_yield_rate,
        cash_nominal_yield_rate=cash_nominal_yield_rate,
        beneficiary_specs=beneficiary_specs,
        initial_ben_balances=initial_ben_balances,
        initial_ben_rmd_bases=initial_ben_rmd_bases,
        planned_ben_trad_withdrawals=dict(ben_vol_items) if ben_vol_items else None,
        det_ben_trad_start_bals=dict(det_ben_start_items) if det_ben_start_items else None,
        age_qcd_schedule=qcd_sched,
        primary_qcd_ineligible_share=primary_qcd_ineligible_share,
        younger_qcd_ineligible_share=younger_qcd_ineligible_share,
        initial_primary_qcd_ytd=initial_primary_qcd_ytd,
        initial_younger_qcd_ytd=initial_younger_qcd_ytd,
        initial_primary_rmd_ytd=initial_primary_rmd_ytd,
        initial_younger_rmd_ytd=initial_younger_rmd_ytd,
        initial_primary_emp_rmd_ytd=initial_primary_emp_rmd_ytd,
        initial_younger_emp_rmd_ytd=initial_younger_emp_rmd_ytd,
        initial_primary_roth_converted_ytd=initial_primary_roth_converted_ytd,
        initial_younger_roth_converted_ytd=initial_younger_roth_converted_ytd,
        initial_primary_sepp_ytd=initial_primary_sepp_ytd,
        initial_younger_sepp_ytd=initial_younger_sepp_ytd,
        primary_is_person_2=primary_is_person_2,
        local_tax_rate=local_tax_rate,
        flat_state_tax_rate_override=flat_state_tax_rate_override,
        future_state=future_state,
        future_state_year=future_state_year,
        schedule_a=schedule_a,
        schedule_a_by_year=schedule_a_by_year,
        extend_salt_cap=extend_salt_cap,
        asset_location_mode=asset_location_mode,
        equity_dividend_yield_rate=equity_dividend_yield_rate,
        initial_roth_contrib_basis=initial_roth_contrib_basis,
        initial_unseasoned_conversions=initial_unseasoned_conversions,
        initial_hsa_bal=initial_hsa_bal,
        age_medical_spend_schedule=med_sched,
        policy_surface=policy_surface,
        do_conversions=bool(do_conversions),
    )
