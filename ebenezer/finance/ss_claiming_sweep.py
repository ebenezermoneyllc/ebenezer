"""
Two-Person & Single-Filer Social Security Claiming Age Optimization Sweep (`62–70`).

Evaluates every eligible claiming pair (`9 × 9` couple or `1 × 9` single-filer) through the
unmodified two-person Bellman backward induction and cent-exact Stage-2 playback engine
(`simulate_lifecycle_trajectories(..., run_monte_carlo=False)`) across all three optimization
goals (`'heirs'`, `'self'`, `'roth_bequest'`).

Features:
  - Center-outward queue (`anchor` -> Ring-1 cardinals/diagonals -> corner scouts -> Chebyshev rings `2..8`)
  - Multi-core `spawn` worker pool opening `0` SQLite connections inside workers (`db_path=None`)
  - `< 150 ms` cooperative multi-process cancellation (`mp_ctx.Event()` + `cancellation_scope`)
  - SQLite `ss_claiming_sweeps` persistence (`complete` & resumable `partial` checkpoints)
  - `< 0.2 ms` plain-English `compute_ss_sweep_staleness_diff` freshness & drift detector
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import date, datetime
import io
import json
import multiprocessing
import numbers
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from ebenezer.capex_engine import build_lumpy_capex_schedule
from ebenezer.config import (
    DEFAULT_ASSET_LOCATION_MODE,
    DEFAULT_DEFENSIVE_SWEEP_TICKER,
    DEFAULT_DO_CONVERSIONS,
    DEFAULT_ITEMIZED_DEDUCTION_MODE,
    DEFAULT_MC_RUNS,
    DEFAULT_OPTIMIZATION_GOAL,
    DEFAULT_PERSON_1_AGE,
    DEFAULT_PERSON_2_AGE,
    DEFAULT_PLAN_END_AGE,
    DEFAULT_RETIREMENT_AGE_USER,
    DEFAULT_SLIPPAGE_RATE_PCT,
    DEFAULT_SS_CLAIM_AGE,
    DEFAULT_USER_TIMEZONE,
    DecumulationKeys,
    InvalidInputError,
    OPTIMIZATION_GOAL_HEIRS,
    OPTIMIZATION_GOAL_ROTH_BEQUEST,
    OPTIMIZATION_GOAL_SELF,
    RETIREMENT_SPEND_MODE_PLANNED_BUDGET,
    VALID_RETURN_HAIRCUTS,
    get_default_db_path,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    list_accounts,
    list_portfolio_sleeves,
    list_saved_strategies,
)
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry
from ebenezer.db.connection import (
    get_system_state,
    init_database,
    is_mcp_readonly_mode,
    list_capex_items,
    resolve_clamped_inflation_rate,
    utc_now_iso,
)
from ebenezer.db.profile_and_quotes import get_user_profile
from ebenezer.db.ss_sweep_repository import (
    VALID_SS_SWEEP_GOALS,
    get_saved_ss_sweeps,
    upsert_ss_sweep_record,
)
from ebenezer.finance.asset_location import normalize_asset_location_mode
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation import (
    build_planning_context,
    build_real_and_nominal_trajectory_summaries,
    resolve_retirement_planning_mode,
)
from ebenezer.finance.decumulation_models import (
    normalize_optimization_goal,
    normalize_retirement_planning_mode,
    normalize_retirement_spend_mode,
    resolve_advanced_simulation_params,
    resolve_guardrail_params,
    resolve_partner_work_horizon,
)
from ebenezer.finance.dp_common import (
    DP_PRECISION_HIGH,
    DP_PRECISION_STANDARD,
    compute_retiree_effective_tax_rate,
    normalize_dp_precision,
    normalize_spending_policy,
)
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.plan_assumptions import (
    FixedIncomeSleeveAssumptions,
    build_plan_assumptions,
)
from ebenezer.finance.portfolio_engine import (
    collect_sleeves_required_eod_tickers,
    evaluate_retirement_return_basis,
    get_valid_eod_tickers_set,
    resolve_effective_portfolio_sleeves,
    resolve_retirement_return_basis_selection,
)
from ebenezer.finance.strategy_config import (
    normalize_retirement_return_basis,
    validate_and_merge_trend_strategies,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    normalize_filing_status,
    resolve_effective_has_partner,
)
from ebenezer.finance.working_accumulation_step import resolve_legacy_tax_rate
from ebenezer.market_data import (
    compute_market_price_freshness,
    seed_offline_market_data_if_available,
)
from ebenezer.progress_tracker import OperationCancelledError, cancellation_scope

CLAIMING_AGES: List[int] = [62, 63, 64, 65, 66, 67, 68, 69, 70]
DISABLED_ZERO_SS_REASON: str = (
    "Enter an estimated age-67 Social Security benefit in Settings before running the claiming age sweep."
)

ENDING_OBJECTIVE_LABELS: Dict[str, str] = {
    OPTIMIZATION_GOAL_HEIRS: "Ending After-Tax Wealth to Heirs",
    OPTIMIZATION_GOAL_SELF: "Ending Spendable Value (During Your Lifetime)",
    OPTIMIZATION_GOAL_ROTH_BEQUEST: "Ending After-Tax Wealth to Heirs (Roth Bequest)",
}

OBJECTIVE_LABELS: Dict[str, str] = {
    OPTIMIZATION_GOAL_HEIRS: "Lifetime Spending + Ending After-Tax Wealth to Heirs",
    OPTIMIZATION_GOAL_SELF: "Lifetime Spending + Ending Spendable Value",
    OPTIMIZATION_GOAL_ROTH_BEQUEST: "Lifetime Spending + Ending Wealth to Heirs (Roth Bequest)",
}

SS_SWEEP_SCORING_BASIS: str = "lifetime_spend_plus_ending_v1"

__all__ = [
    "CLAIMING_AGES",
    "DISABLED_ZERO_SS_REASON",
    "ENDING_OBJECTIVE_LABELS",
    "OBJECTIVE_LABELS",
    "PreparedSsClaimingSweep",
    "SS_SWEEP_SCORING_BASIS",
    "build_center_outward_claiming_queue",
    "build_dashboard_saved_ss_sweep_payload",
    "build_ss_sweep_inputs_snapshot",
    "cell_key",
    "clamp_anchor_to_domain",
    "compute_crossover_age_vs_anchor",
    "compute_ss_sweep_staleness_diff",
    "ending_objective_label_for_goal",
    "get_ss_claiming_sweeps_overview",
    "hydrate_saved_ss_sweep_record",
    "iter_ss_claiming_sweep_events",
    "objective_label_for_goal",
    "prepare_ss_claiming_sweep_execution",
    "resolve_claiming_age_domain",
    "run_ss_claiming_sweep_sync",
]

_WORKER_CANCEL_EVENT: Any = None


def _init_ss_sweep_worker(cancel_event: Any, mcp_redirect_stdout: bool = False) -> None:
    """Initializer binding the shared `spawn` `Event` inside each child worker process."""
    global _WORKER_CANCEL_EVENT
    _WORKER_CANCEL_EVENT = cancel_event
    if mcp_redirect_stdout:
        sys.stdout = sys.stderr
        try:
            os.dup2(sys.stderr.fileno(), 1)
        except (OSError, AttributeError, ValueError, io.UnsupportedOperation):
            pass


def _worker_cancel_check() -> None:
    """Cooperative cancellation callback queried at every backward-induction age step."""
    if _WORKER_CANCEL_EVENT is not None and _WORKER_CANCEL_EVENT.is_set():
        raise OperationCancelledError("Social Security claiming sweep cancelled.")


def objective_label_for_goal(optimization_goal: str) -> str:
    """Returns the plain-English combined objective label for `'heirs'`, `'self'`, or `'roth_bequest'`."""
    clean_goal = normalize_optimization_goal(optimization_goal, strict=True)
    return OBJECTIVE_LABELS[clean_goal]


def ending_objective_label_for_goal(optimization_goal: str) -> str:
    """Returns the plain-English ending-balance component label for `'heirs'`, `'self'`, or `'roth_bequest'`."""
    clean_goal = normalize_optimization_goal(optimization_goal, strict=True)
    return ENDING_OBJECTIVE_LABELS[clean_goal]


def cell_key(c1: int, c2: Optional[int], has_partner: bool) -> str:
    """Canonical dictionary key for a claiming cell (`'67:67'` for MFJ couples, `'67'` for single-filer)."""
    if has_partner:
        if c2 is None:
            raise ValueError("c2 is required when has_partner is True.")
        return f"{int(c1)}:{int(c2)}"
    return f"{int(c1)}"


def _clamp_age_to_eligible(target_age: int, eligible_ages: Sequence[int]) -> int:
    if not eligible_ages:
        return min(70, max(62, int(target_age)))
    t_int = int(target_age)
    return min((int(a) for a in eligible_ages), key=lambda a: (abs(a - t_int), -a))


def _resolve_person_current_age(
    profile: Mapping[str, Any],
    *,
    birth_year_key: str,
    age_key: str,
    default_age: int,
    current_year: int,
) -> int:
    raw_by = profile.get(birth_year_key)
    if (
        raw_by is not None
        and not isinstance(raw_by, bool)
        and isinstance(raw_by, numbers.Integral)
        and 1880 <= int(raw_by) <= current_year
    ):
        return max(18, min(120, current_year - int(raw_by)))
    raw_age = profile.get(age_key)
    if raw_age is not None and not isinstance(raw_age, bool) and isinstance(raw_age, numbers.Real):
        return max(18, min(120, int(raw_age)))
    return default_age


def _resolve_person_claiming_eligibility(
    *,
    current_age: int,
    configured_claim_age: int,
    own_pia: float,
    has_partner: bool,
    partner_pia: float,
) -> Tuple[List[int], Dict[str, str]]:
    if own_pia <= 0.0 and (not has_partner or partner_pia <= 0.0):
        status_zero = {
            str(a): ("eligible" if a == 67 else "locked_zero_benefit")
            for a in CLAIMING_AGES
        }
        return [67], status_zero

    if current_age >= 62 and configured_claim_age < current_age:
        locked_age = min(70, max(62, int(configured_claim_age)))
        status_past_claim = {
            str(a): ("eligible" if a == locked_age else "locked_past_claim")
            for a in CLAIMING_AGES
        }
        return [locked_age], status_past_claim

    start_elig = min(70, max(62, int(current_age)))
    eligible_list = [a for a in CLAIMING_AGES if a >= start_elig]
    status_map = {
        str(a): ("eligible" if a >= start_elig else "ineligible_past")
        for a in CLAIMING_AGES
    }
    return eligible_list, status_map


def resolve_claiming_age_domain(
    profile: Mapping[str, Any],
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Resolves household claiming-age eligibility (`62..70`), past-claim locks, zero-PIA locks,
    default anchor claiming ages, and `can_run_sweep` / `disabled_reason`.
    """
    norm_fs = normalize_filing_status(
        profile.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT)
    )
    has_partner = resolve_effective_has_partner(
        norm_fs, profile.get(DecumulationKeys.HAS_PARTNER, True)
    )
    user_tz = str(profile.get(DecumulationKeys.USER_TIMEZONE) or DEFAULT_USER_TIMEZONE)
    current_year = user_today(user_tz, now_utc).year

    age_1 = _resolve_person_current_age(
        profile,
        birth_year_key=DecumulationKeys.BIRTH_YEAR,
        age_key=DecumulationKeys.AGE,
        default_age=DEFAULT_PERSON_1_AGE,
        current_year=current_year,
    )
    cfg_claim_1 = int(profile.get(DecumulationKeys.SS_CLAIM_AGE) or DEFAULT_SS_CLAIM_AGE)
    ss_fra_1 = max(0.0, float(profile.get(DecumulationKeys.SS_ANNUAL_FRA) or 0.0))
    ss_fra_2 = (
        max(0.0, float(profile.get(DecumulationKeys.SPOUSE_SS_ANNUAL_FRA) or 0.0))
        if has_partner
        else 0.0
    )

    can_run = not (ss_fra_1 <= 0.0 and (not has_partner or ss_fra_2 <= 0.0))
    disabled_reason = None if can_run else DISABLED_ZERO_SS_REASON

    c1_elig, c1_status = _resolve_person_claiming_eligibility(
        current_age=age_1,
        configured_claim_age=cfg_claim_1,
        own_pia=ss_fra_1,
        has_partner=has_partner,
        partner_pia=ss_fra_2,
    )
    clamped_c1 = _clamp_age_to_eligible(cfg_claim_1, c1_elig)

    if has_partner:
        age_2 = _resolve_person_current_age(
            profile,
            birth_year_key=DecumulationKeys.SPOUSE_BIRTH_YEAR,
            age_key=DecumulationKeys.SPOUSE_AGE,
            default_age=age_1,
            current_year=current_year,
        )
        cfg_claim_2 = int(
            profile.get(DecumulationKeys.SPOUSE_SS_CLAIM_AGE) or DEFAULT_SS_CLAIM_AGE
        )
        c2_elig, c2_status = _resolve_person_claiming_eligibility(
            current_age=age_2,
            configured_claim_age=cfg_claim_2,
            own_pia=ss_fra_2,
            has_partner=True,
            partner_pia=ss_fra_1,
        )
        clamped_c2: Optional[int] = _clamp_age_to_eligible(cfg_claim_2, c2_elig)
    else:
        c2_elig = []
        c2_status = {}
        clamped_c2 = None

    return {
        "has_partner": bool(has_partner),
        "c1_ages": list(CLAIMING_AGES),
        "c2_ages": list(CLAIMING_AGES) if has_partner else [],
        "c1_eligible_ages": c1_elig,
        "c2_eligible_ages": c2_elig if has_partner else [],
        "c1_status_by_age": c1_status,
        "c2_status_by_age": c2_status if has_partner else {},
        "eligible_count": len(c1_elig) * (len(c2_elig) if has_partner else 1),
        "default_anchor_c1": clamped_c1,
        "default_anchor_c2": clamped_c2 if has_partner else None,
        "can_run_sweep": bool(can_run),
        "disabled_reason": disabled_reason,
    }


def clamp_anchor_to_domain(
    domain: Mapping[str, Any],
    anchor_c1: Optional[int] = None,
    anchor_c2: Optional[int] = None,
) -> Tuple[int, Optional[int]]:
    """Clamps `(anchor_c1, anchor_c2)` to the nearest eligible ages in `domain`."""
    has_partner = bool(domain["has_partner"])
    c1_elig = [int(a) for a in domain["c1_eligible_ages"]]
    raw_c1 = int(domain["default_anchor_c1"] if anchor_c1 is None else anchor_c1)
    eff_c1 = _clamp_age_to_eligible(raw_c1, c1_elig)
    if not has_partner:
        return eff_c1, None
    c2_elig = [int(a) for a in domain["c2_eligible_ages"]]
    default_c2 = domain.get("default_anchor_c2")
    raw_c2 = int((default_c2 if default_c2 is not None else 67) if anchor_c2 is None else anchor_c2)
    eff_c2 = _clamp_age_to_eligible(raw_c2, c2_elig)
    return eff_c1, eff_c2


def build_center_outward_claiming_queue(
    domain: Mapping[str, Any],
    *,
    anchor_c1: Optional[int] = None,
    anchor_c2: Optional[int] = None,
    include_corner_scouts: bool = True,
    ss_pia_1: float = 0.0,
    ss_pia_2: float = 0.0,
) -> List[Tuple[int, Optional[int]]]:
    """
    Orders eligible claiming-age pairs `(c1, c2)` center-outward from `(anchor_c1, anchor_c2)`:
      0. Anchor `(anchor_c1, anchor_c2)`
      1. Ring 1 (`max(|dc1|, |dc2|) == 1`): cardinals (`|dc1| + |dc2| == 1`) before diagonals
         (`|dc1| + |dc2| == 2`), tie-breaking higher-PIA earner delay first, then `-c1`, `c2`
      2. Eligible bounding-box corners (when `include_corner_scouts=True`) not yet visited
      3. Chebyshev rings `r = 2..8` sorted by `(r, |dc1| + |dc2|, -c1, c2 or 0)`
    """
    has_partner = bool(domain["has_partner"])
    eff_c1, eff_c2 = clamp_anchor_to_domain(domain, anchor_c1, anchor_c2)
    c1_elig = [int(a) for a in domain["c1_eligible_ages"]]
    c2_elig = [int(a) for a in domain["c2_eligible_ages"]] if has_partner else []

    if has_partner:
        all_pairs: List[Tuple[int, Optional[int]]] = [
            (a1, a2) for a1 in c1_elig for a2 in c2_elig
        ]
    else:
        all_pairs = [(a1, None) for a1 in c1_elig]

    p2_higher_pia = bool(has_partner and float(ss_pia_2) > float(ss_pia_1))

    def _ring1_sort_key(pair: Tuple[int, Optional[int]]) -> Tuple[int, int, int, int, int]:
        c1, c2 = pair
        dc1 = c1 - eff_c1
        dc2 = (c2 - eff_c2) if (has_partner and c2 is not None and eff_c2 is not None) else 0
        manhattan = abs(dc1) + abs(dc2)
        primary_delay = -dc2 if p2_higher_pia else -dc1
        secondary_delay = -dc1 if p2_higher_pia else -dc2
        return (manhattan, primary_delay, secondary_delay, -c1, c2 if c2 is not None else 0)

    ordered: List[Tuple[int, Optional[int]]] = []
    visited: set[Tuple[int, Optional[int]]] = set()

    def _push(pair: Tuple[int, Optional[int]]) -> None:
        if pair not in visited:
            visited.add(pair)
            ordered.append(pair)

    anchor_pair: Tuple[int, Optional[int]] = (eff_c1, eff_c2)
    if anchor_pair in all_pairs:
        _push(anchor_pair)

    ring1_candidates = []
    for pair in all_pairs:
        if pair in visited:
            continue
        c1, c2 = pair
        dc1 = abs(c1 - eff_c1)
        dc2 = abs(c2 - eff_c2) if (has_partner and c2 is not None and eff_c2 is not None) else 0
        if max(dc1, dc2) == 1:
            ring1_candidates.append(pair)
    ring1_candidates.sort(key=_ring1_sort_key)
    for pair in ring1_candidates:
        _push(pair)

    if include_corner_scouts and c1_elig:
        min_1, max_1 = min(c1_elig), max(c1_elig)
        if has_partner and c2_elig:
            min_2, max_2 = min(c2_elig), max(c2_elig)
            corners: List[Tuple[int, Optional[int]]] = [
                (min_1, min_2),
                (min_1, max_2),
                (max_1, min_2),
                (max_1, max_2),
            ]
        else:
            corners = [(min_1, None), (max_1, None)]
        for corner in corners:
            if corner in all_pairs:
                _push(corner)

    outer_candidates = [p for p in all_pairs if p not in visited]

    def _outer_sort_key(pair: Tuple[int, Optional[int]]) -> Tuple[int, int, int, int]:
        c1, c2 = pair
        dc1 = abs(c1 - eff_c1)
        dc2 = abs(c2 - eff_c2) if (has_partner and c2 is not None and eff_c2 is not None) else 0
        chebyshev = max(dc1, dc2)
        manhattan = dc1 + dc2
        return (chebyshev, manhattan, -c1, c2 if c2 is not None else 0)

    outer_candidates.sort(key=_outer_sort_key)
    for pair in outer_candidates:
        _push(pair)

    return ordered


def compute_crossover_age_vs_anchor(
    cell_series: Sequence[Tuple[int, float]],
    anchor_series: Sequence[Tuple[int, float]],
    *,
    is_anchor: bool = False,
) -> Optional[int]:
    """
    Returns the earliest Person-1 age `t` from which `cell` stays strictly ahead (`> $0.005`)
    of `anchor` through the end of the planning horizon, or `None` on the anchor cell itself
    or whenever `cell` does not finish strictly ahead of `anchor`.
    """
    if is_anchor or not cell_series or not anchor_series:
        return None
    anchor_by_age = {int(age): float(val) for age, val in anchor_series}
    aligned: List[Tuple[int, float]] = []
    for age, val in cell_series:
        a_int = int(age)
        if a_int in anchor_by_age:
            aligned.append((a_int, float(val) - anchor_by_age[a_int]))
    if not aligned or aligned[-1][1] <= 0.005:
        return None
    earliest_idx = len(aligned) - 1
    while earliest_idx > 0 and aligned[earliest_idx - 1][1] > 0.005:
        earliest_idx -= 1
    return int(aligned[earliest_idx][0])


def _canonicalize_capex_items_for_snapshot(
    capex_items: Sequence[Mapping[str, Any]],
) -> List[List[Any]]:
    sigs: List[List[Any]] = []
    for it in capex_items:
        if bool(it.get("is_retired", False)) or bool(it.get("is_completed", False)):
            continue
        cost = round(float(it.get("cost") or 0.0), 2)
        ongoing = round(float(it.get("ongoing_annual_spend_delta") or 0.0), 2)
        if abs(cost) < 0.01 and abs(ongoing) < 0.01:
            continue
        sigs.append(
            [
                str(it.get("funding_source") or "standard").strip().lower(),
                str(it.get("owner") or "person_1").strip().lower(),
                cost,
                int(it.get("start_year") or 0),
                int(it.get("recurrence_years") or 0),
                ongoing,
                int(it["end_year"]) if it.get("end_year") is not None else None,
                int(it["max_cycles"]) if it.get("max_cycles") is not None else None,
            ]
        )
    sigs.sort(key=lambda row: json.dumps(row, separators=(",", ":")))
    return sigs


def _canonicalize_beneficiary_accounts_for_snapshot(
    buckets: Mapping[str, Any],
) -> List[List[Any]]:
    raw_bens = buckets.get("beneficiary_accounts") or []
    if not isinstance(raw_bens, Sequence):
        return []
    sigs: List[List[Any]] = []
    for b in raw_bens:
        if not isinstance(b, Mapping):
            continue
        sigs.append(
            [
                int(b.get("account_id") or 0),
                str(b.get("tax_type") or "").strip().lower(),
                str(b.get("inherited_rule") or "").strip().lower(),
                int(b["inherited_final_year"]) if b.get("inherited_final_year") is not None else None,
                int(b["inherited_death_year"]) if b.get("inherited_death_year") is not None else None,
                bool(b.get("inherited_recalc_spouse", False)),
                (
                    round(float(b["inherited_initial_divisor"]), 4)
                    if b.get("inherited_initial_divisor") is not None
                    else None
                ),
            ]
        )
    sigs.sort(key=lambda row: row[0])
    return sigs


def build_ss_sweep_inputs_snapshot(
    *,
    profile: Mapping[str, Any],
    buckets: Mapping[str, Any],
    cash_flow: Mapping[str, Any],
    capex_items: Sequence[Mapping[str, Any]],
    plan_assumptions_dict: Optional[Mapping[str, Any]],
    domain: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Captures a compact, deterministic snapshot of every household assumption, statutory setting,
    planned big-purchase / QCD schedule, return basis, and bucket/spending balance affecting
    Social Security claiming age projections.
    """
    eff_domain = (
        dict(domain)
        if domain is not None
        else resolve_claiming_age_domain(profile, now_utc=now_utc)
    )
    has_partner = bool(eff_domain["has_partner"])
    norm_fs = normalize_filing_status(
        profile.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT)
    )
    user_tz = str(profile.get(DecumulationKeys.USER_TIMEZONE) or DEFAULT_USER_TIMEZONE)
    today_dt = user_today(user_tz, now_utc)
    current_year = today_dt.year

    age_1 = _resolve_person_current_age(
        profile,
        birth_year_key=DecumulationKeys.BIRTH_YEAR,
        age_key=DecumulationKeys.AGE,
        default_age=DEFAULT_PERSON_1_AGE,
        current_year=current_year,
    )
    by_1 = int(profile.get(DecumulationKeys.BIRTH_YEAR) or (current_year - age_1))
    raw_ret_1 = int(profile.get(DecumulationKeys.RETIREMENT_AGE) or DEFAULT_RETIREMENT_AGE_USER)
    p1_hor = resolve_partner_work_horizon(
        age_1, raw_ret_1, bool(profile.get(DecumulationKeys.IS_RETIRED, False))
    )
    is_ret_1 = bool(p1_hor["effectively_retired"])
    eff_ret_1 = raw_ret_1 if is_ret_1 else int(p1_hor["effective_retirement_age"])
    end_1 = max(age_1, int(profile.get(DecumulationKeys.PLAN_END_AGE) or DEFAULT_PLAN_END_AGE))

    if has_partner:
        age_2 = _resolve_person_current_age(
            profile,
            birth_year_key=DecumulationKeys.SPOUSE_BIRTH_YEAR,
            age_key=DecumulationKeys.SPOUSE_AGE,
            default_age=DEFAULT_PERSON_2_AGE,
            current_year=current_year,
        )
        by_2: Optional[int] = int(
            profile.get(DecumulationKeys.SPOUSE_BIRTH_YEAR) or (current_year - age_2)
        )
        raw_ret_2 = int(
            profile.get(DecumulationKeys.SPOUSE_RETIREMENT_AGE) or raw_ret_1
        )
        p2_hor = resolve_partner_work_horizon(
            age_2, raw_ret_2, bool(profile.get(DecumulationKeys.SPOUSE_IS_RETIRED, False))
        )
        is_ret_2: Optional[bool] = bool(p2_hor["effectively_retired"])
        eff_ret_2: Optional[int] = (
            raw_ret_2 if is_ret_2 else int(p2_hor["effective_retirement_age"])
        )
        end_2: Optional[int] = max(
            age_2,
            int(
                profile.get(
                    DecumulationKeys.SPOUSE_PLAN_END_AGE,
                    profile.get(DecumulationKeys.PLAN_END_AGE) or DEFAULT_PLAN_END_AGE,
                )
            ),
        )
    else:
        by_2 = None
        is_ret_2 = None
        eff_ret_2 = None
        end_2 = None

    planning_mode = normalize_retirement_planning_mode(
        profile.get(DecumulationKeys.RETIREMENT_PLANNING_MODE), strict=False
    )
    spend_mode = normalize_retirement_spend_mode(
        profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE), strict=False
    )
    core_spend = max(0.0, float(cash_flow.get("core_annual_spend") or 0.0))
    eff_ret_spend = (
        max(0.0, float(profile.get(DecumulationKeys.PLANNED_RETIREMENT_SPEND) or 0.0))
        if spend_mode == RETIREMENT_SPEND_MODE_PLANNED_BUDGET
        else core_spend
    )
    inflow_bk = (
        cash_flow.get("inflow_breakdown")
        if isinstance(cash_flow.get("inflow_breakdown"), Mapping)
        else {}
    )
    earned_inc = max(
        0.0,
        float(
            inflow_bk.get("earned_income")
            if inflow_bk.get("earned_income") is not None
            else (profile.get(DecumulationKeys.STARTING_NET_PAY_ANNUAL) or 0.0)
        ),
    )

    swr_adj, cap_up, cap_lo, w_floor = resolve_guardrail_params(dict(profile))
    spending_pol = normalize_spending_policy(
        str(profile.get(DecumulationKeys.SPENDING_POLICY) or "fixed")
    )
    inf_rate = resolve_clamped_inflation_rate(profile.get(DecumulationKeys.INFLATION_RATE))
    leg_rate = resolve_legacy_tax_rate(dict(profile))

    pa_map = plan_assumptions_dict if isinstance(plan_assumptions_dict, Mapping) else {}
    wb_map = pa_map.get("working_basis") if isinstance(pa_map.get("working_basis"), Mapping) else {}
    rb_map = pa_map.get("retirement_basis") if isinstance(pa_map.get("retirement_basis"), Mapping) else {}
    ret_basis_resolved = str(
        rb_map.get("resolved_basis_id")
        or profile.get(DecumulationKeys.RETIREMENT_RETURN_BASIS)
        or "auto"
    )
    return_haircut = str(
        rb_map.get("return_haircut_label")
        or profile.get(DecumulationKeys.RETURN_HAIRCUT)
        or "0%"
    )
    work_real_pct = round(float(wb_map.get("effective_real_return_pct") or 0.0), 3)
    ret_real_pct = round(float(rb_map.get("effective_real_return_pct") or 0.0), 3)

    itemized_mode = str(
        profile.get(DecumulationKeys.ITEMIZED_DEDUCTION_MODE) or DEFAULT_ITEMIZED_DEDUCTION_MODE
    ).strip().lower()
    if itemized_mode == "custom_override":
        itemized_overrides = [
            round(float(profile.get(DecumulationKeys.OVERRIDE_PROPERTY_TAX_ANNUAL) or 0.0), 2),
            round(float(profile.get(DecumulationKeys.OVERRIDE_MORTGAGE_INTEREST_ANNUAL) or 0.0), 2),
            round(float(profile.get(DecumulationKeys.OVERRIDE_CHARITABLE_ANNUAL) or 0.0), 2),
            round(float(profile.get(DecumulationKeys.OVERRIDE_MEDICAL_ANNUAL) or 0.0), 2),
        ]
    else:
        itemized_overrides = []

    fut_state = str(profile.get(DecumulationKeys.FUTURE_STATE) or "").strip().upper()
    fut_year = (
        int(profile[DecumulationKeys.FUTURE_STATE_YEAR])
        if (fut_state and profile.get(DecumulationKeys.FUTURE_STATE_YEAR) is not None)
        else None
    )

    trad_bal = max(0.0, float(buckets.get(DecumulationKeys.TRAD_BAL) or 0.0))
    roth_bal = max(0.0, float(buckets.get(DecumulationKeys.ROTH_BAL) or 0.0))
    taxable_bal = max(0.0, float(buckets.get(DecumulationKeys.TAXABLE_BAL) or 0.0))
    cash_bal = max(0.0, float(buckets.get(DecumulationKeys.CASH_BAL) or 0.0))
    liquid_nw = max(0.0, float(buckets.get("liquid_net_worth", trad_bal + roth_bal + taxable_bal + cash_bal) or 0.0))
    liab_bal = abs(min(0.0, float(buckets.get("liability_bal") or 0.0)))

    capex_all = _canonicalize_capex_items_for_snapshot(capex_items)
    capex_standard = [r for r in capex_all if r[0] != "qcd"]
    capex_qcd = [r for r in capex_all if r[0] == "qcd"]

    raw_do_conv = profile.get(DecumulationKeys.DO_CONVERSIONS)
    do_conv = DEFAULT_DO_CONVERSIONS if raw_do_conv is None else bool(raw_do_conv)

    return {
        "scoring_basis": SS_SWEEP_SCORING_BASIS,
        "current_tax_year": int(current_year),
        "filing_status": norm_fs,
        "has_partner": has_partner,
        "household_size": max(
            2 if has_partner else 1,
            int(profile.get(DecumulationKeys.HOUSEHOLD_SIZE) or (2 if has_partner else 1)),
        ),
        "birth_year": by_1,
        "spouse_birth_year": by_2,
        "retirement_age": eff_ret_1,
        "spouse_retirement_age": eff_ret_2,
        "is_retired": is_ret_1,
        "spouse_is_retired": is_ret_2,
        "plan_end_age": end_1,
        "spouse_plan_end_age": end_2,
        "c1_eligible_ages": list(eff_domain["c1_eligible_ages"]),
        "c2_eligible_ages": list(eff_domain["c2_eligible_ages"]),
        "ss_annual_fra": round(max(0.0, float(profile.get(DecumulationKeys.SS_ANNUAL_FRA) or 0.0)), 2),
        "spouse_ss_annual_fra": (
            round(max(0.0, float(profile.get(DecumulationKeys.SPOUSE_SS_ANNUAL_FRA) or 0.0)), 2)
            if has_partner
            else 0.0
        ),
        "pension_sig": [
            round(max(0.0, float(profile.get(DecumulationKeys.PENSION_ANNUAL) or 0.0)), 2),
            int(profile.get(DecumulationKeys.PENSION_START_AGE) or eff_ret_1),
            int(profile.get(DecumulationKeys.PENSION_END_AGE) or end_1),
            bool(profile.get(DecumulationKeys.PENSION_HAS_COLA, False)),
        ],
        "spouse_pension_sig": (
            [
                round(max(0.0, float(profile.get(DecumulationKeys.SPOUSE_PENSION_ANNUAL) or 0.0)), 2),
                int(profile.get(DecumulationKeys.SPOUSE_PENSION_START_AGE) or (eff_ret_2 or eff_ret_1)),
                int(profile.get(DecumulationKeys.SPOUSE_PENSION_END_AGE) or (end_2 or end_1)),
                bool(profile.get(DecumulationKeys.SPOUSE_PENSION_HAS_COLA, False)),
            ]
            if has_partner
            else []
        ),
        "state": str(profile.get(DecumulationKeys.STATE) or "").strip().upper(),
        "state_tax_rate": round(max(0.0, float(profile.get(DecumulationKeys.STATE_TAX_RATE) or 0.0)), 4),
        "local_tax_rate": round(max(0.0, float(profile.get(DecumulationKeys.LOCAL_TAX_RATE) or 0.0)), 4),
        "future_state_sig": [fut_state, fut_year],
        "legacy_tax_rate": round(float(leg_rate), 4),
        "do_conversions": bool(do_conv),
        "enable_sepp": bool(profile.get(DecumulationKeys.ENABLE_SEPP, False)),
        "extend_senior_bonus": bool(profile.get(DecumulationKeys.EXTEND_SENIOR_BONUS, False)),
        "extend_salt_cap": bool(profile.get(DecumulationKeys.EXTEND_SALT_CAP, False)),
        "asset_location_mode": normalize_asset_location_mode(
            profile.get(DecumulationKeys.ASSET_LOCATION_MODE, DEFAULT_ASSET_LOCATION_MODE)
        ),
        "itemized_deduction_sig": [itemized_mode, itemized_overrides],
        "aca_benchmark_premium": round(
            max(0.0, float(profile.get(DecumulationKeys.ACA_BENCHMARK_PREMIUM) or 0.0)), 2
        ),
        "prior_magi_sig": [
            round(max(0.0, float(profile.get(DecumulationKeys.PRIOR_2YR_MAGI) or 0.0)), 2),
            round(max(0.0, float(profile.get(DecumulationKeys.PRIOR_1YR_MAGI) or 0.0)), 2),
        ],
        "retirement_planning_mode": planning_mode,
        "retirement_spend_mode": spend_mode,
        "swr_target_pct": (
            round(float(profile.get(DecumulationKeys.SWR_TARGET_PCT) or 4.0), 4)
            if planning_mode in ("solve_age", "solve_spend")
            else None
        ),
        "spending_policy_sig": [
            spending_pol,
            round(swr_adj, 4),
            round(cap_up, 4),
            round(cap_lo, 4),
            round(w_floor, 4),
        ],
        "inflation_rate": round(float(inf_rate), 6),
        "return_haircut": return_haircut,
        "retirement_return_basis": ret_basis_resolved,
        "working_real_return_pct": work_real_pct,
        "retirement_real_return_pct": ret_real_pct,
        "planned_big_purchases_sig": capex_standard,
        "planned_qcd_sig": capex_qcd,
        "beneficiary_sig": _canonicalize_beneficiary_accounts_for_snapshot(buckets),
        "balances": {
            "liquid_net_worth": round(liquid_nw, 2),
            "trad_bal": round(trad_bal, 2),
            "roth_bal": round(roth_bal, 2),
            "taxable_plus_cash_bal": round(taxable_bal + cash_bal, 2),
            "liability_bal": round(liab_bal, 2),
            "effective_retirement_spend": round(eff_ret_spend, 2),
            "working_earned_income": (
                round(earned_inc, 2)
                if not (is_ret_1 and (not has_partner or bool(is_ret_2)))
                else 0.0
            ),
        },
    }


def _relative_drift_pct(
    old_val: float,
    new_val: float,
    *,
    ref_base: Optional[float] = None,
    min_abs_delta: float = 100.0,
) -> float:
    delta = abs(float(new_val) - float(old_val))
    if delta < min_abs_delta:
        return 0.0
    base_old = abs(float(old_val if ref_base is None else ref_base))
    denom = base_old if base_old >= 1000.0 else max(abs(float(new_val)), 1000.0)
    return round((delta / denom) * 100.0, 6)


def compute_ss_sweep_staleness_diff(
    saved_snapshot: Mapping[str, Any],
    live_snapshot: Mapping[str, Any],
    *,
    as_of_local_date: str,
    today_local_date: str,
) -> Dict[str, Any]:
    """
    Sub-`0.2 ms` structural & quantitative drift comparison between a saved sweep's
    `inputs_snapshot` and live household settings/balances.

    Freshness classification:
      - `'current'`: `0` assumption/structural/big-purchase/tax-year diffs AND balance/spend drift `< 1.0%`
      - `'minor_drift'`: `0` assumption/structural diffs AND `1.0% <= drift < 5.0%`
      - `'assumptions_changed'`: `>= 1` assumption/structural diff OR `>= 5.0%` balance/spend drift
    """
    try:
        days_elapsed = max(
            0,
            (
                date.fromisoformat(str(today_local_date)[:10])
                - date.fromisoformat(str(as_of_local_date)[:10])
            ).days,
        )
    except ValueError:
        days_elapsed = 0

    assumption_diffs: List[str] = []

    field_checks: Tuple[Tuple[str, str], ...] = (
        ("scoring_basis", "Claiming sweep scoring formula"),
        ("current_tax_year", "Calendar tax year"),
        ("filing_status", "Tax filing status"),
        ("has_partner", "Household partner setting"),
        ("household_size", "Household size"),
        ("birth_year", "Birth year"),
        ("spouse_birth_year", "Partner birth year"),
        ("retirement_age", "Retirement age"),
        ("spouse_retirement_age", "Partner retirement age"),
        ("is_retired", "Retirement status"),
        ("spouse_is_retired", "Partner retirement status"),
        ("plan_end_age", "Plan horizon end age"),
        ("spouse_plan_end_age", "Partner plan horizon end age"),
        ("c1_eligible_ages", "Eligible claiming ages"),
        ("c2_eligible_ages", "Partner eligible claiming ages"),
        ("ss_annual_fra", "Age-67 Social Security benefit"),
        ("spouse_ss_annual_fra", "Partner age-67 Social Security benefit"),
        ("pension_sig", "Pension assumptions"),
        ("spouse_pension_sig", "Partner pension assumptions"),
        ("state", "State of residence"),
        ("state_tax_rate", "State tax rate"),
        ("local_tax_rate", "Local tax rate"),
        ("future_state_sig", "Planned state relocation"),
        ("legacy_tax_rate", "Heir tax bracket"),
        ("do_conversions", "Roth conversion setting"),
        ("enable_sepp", "Rule 72(t) early withdrawal setting"),
        ("extend_senior_bonus", "Senior deduction sunset setting"),
        ("extend_salt_cap", "SALT deduction cap setting"),
        ("asset_location_mode", "Tax location setting"),
        ("itemized_deduction_sig", "Itemized deduction settings"),
        ("aca_benchmark_premium", "ACA benchmark healthcare premium"),
        ("prior_magi_sig", "Prior-year MAGI (Medicare IRMAA lookback)"),
        ("retirement_planning_mode", "Retirement planning mode"),
        ("retirement_spend_mode", "Retirement spending mode"),
        ("swr_target_pct", "Target withdrawal rate"),
        ("spending_policy_sig", "Spending guardrail rules"),
        ("inflation_rate", "Inflation rate"),
        ("return_haircut", "Return stress haircut"),
        ("retirement_return_basis", "Retirement return basis"),
        ("planned_big_purchases_sig", "Planned big purchases"),
        ("planned_qcd_sig", "Planned charitable IRA gifts (QCD)"),
        ("beneficiary_sig", "Inherited IRA account rules"),
    )

    for key, label in field_checks:
        if key in saved_snapshot and key in live_snapshot:
            if saved_snapshot[key] != live_snapshot[key]:
                assumption_diffs.append(label)

    # Check expected real return shift (> 0.25 percentage points) when return basis ID itself stayed the same
    if "Retirement return basis" not in assumption_diffs:
        old_ret_r = float(saved_snapshot.get("retirement_real_return_pct") or 0.0)
        new_ret_r = float(live_snapshot.get("retirement_real_return_pct") or 0.0)
        old_wrk_r = float(saved_snapshot.get("working_real_return_pct") or 0.0)
        new_wrk_r = float(live_snapshot.get("working_real_return_pct") or 0.0)
        if abs(new_ret_r - old_ret_r) >= 0.25 or abs(new_wrk_r - old_wrk_r) >= 0.25:
            assumption_diffs.append("Portfolio expected return assumptions")

    saved_bals = (
        saved_snapshot.get("balances")
        if isinstance(saved_snapshot.get("balances"), Mapping)
        else {}
    )
    live_bals = (
        live_snapshot.get("balances")
        if isinstance(live_snapshot.get("balances"), Mapping)
        else {}
    )

    old_liq = float(saved_bals.get("liquid_net_worth") or 0.0)
    new_liq = float(live_bals.get("liquid_net_worth") or 0.0)
    nw_ref = old_liq if old_liq >= 1000.0 else max(new_liq, 1000.0)

    nw_drift = _relative_drift_pct(old_liq, new_liq, min_abs_delta=500.0)
    bucket_drift = max(
        _relative_drift_pct(
            float(saved_bals.get(bk) or 0.0),
            float(live_bals.get(bk) or 0.0),
            ref_base=nw_ref,
            min_abs_delta=1000.0,
        )
        for bk in ("trad_bal", "roth_bal", "taxable_plus_cash_bal", "liability_bal")
    )
    portfolio_drift = max(nw_drift, bucket_drift)

    spend_drift = _relative_drift_pct(
        float(saved_bals.get("effective_retirement_spend") or 0.0),
        float(live_bals.get("effective_retirement_spend") or 0.0),
        min_abs_delta=250.0,
    )
    income_drift = _relative_drift_pct(
        float(saved_bals.get("working_earned_income") or 0.0),
        float(live_bals.get("working_earned_income") or 0.0),
        min_abs_delta=500.0,
    )

    max_drift = max(portfolio_drift, spend_drift, income_drift)
    drift_items: List[str] = []
    if portfolio_drift >= 1.0:
        drift_items.append(f"Portfolio balances shifted {portfolio_drift:.1f}%")
    if spend_drift >= 1.0:
        drift_items.append(f"Annual spending shifted {spend_drift:.1f}%")
    if income_drift >= 1.0:
        drift_items.append(f"Working take-home pay shifted {income_drift:.1f}%")

    change_items = [*assumption_diffs, *drift_items]
    has_assumption_diff = len(assumption_diffs) > 0

    if has_assumption_diff or max_drift >= 5.0:
        freshness_state = "assumptions_changed"
    elif max_drift >= 1.0:
        freshness_state = "minor_drift"
    else:
        freshness_state = "current"

    can_resume_partial = bool(not has_assumption_diff and max_drift < 1.0)

    return {
        "as_of_local_date": str(as_of_local_date)[:10],
        "today_local_date": str(today_local_date)[:10],
        "days_elapsed": int(days_elapsed),
        "freshness_state": freshness_state,
        "can_resume_partial": can_resume_partial,
        "max_balance_drift_pct": round(float(max_drift), 2),
        "change_items": change_items,
    }


@dataclass(frozen=True)
class _SsSweepWorkerPayload:
    """Pure in-memory picklable solver bundle passed across `spawn` workers (`0` SQLite handles)."""

    base_profile: Dict[str, Any]
    buckets: Dict[str, Any]
    core_spend: float
    lumpy_schedule: List[Dict[str, Any]]
    cash_flow: Dict[str, Any]
    ret_real_return: float
    ret_volatility: float
    accum_real_return: float
    do_conversions: bool
    mc_runs: int
    ret_alloc: Optional[Dict[str, float]]
    work_alloc: Dict[str, float]
    work_div_yield: float
    ret_div_yield: float
    fixed_income_assumptions: FixedIncomeSleeveAssumptions
    has_partner: bool
    optimization_goal: str
    legacy_tax_rate: float
    inflation_rate: float
    current_year: int
    age_1: int


def _ending_objective_value_from_summary(
    summary_dict: Mapping[str, Any],
    optimization_goal: str,
) -> float:
    if optimization_goal == OPTIMIZATION_GOAL_SELF:
        return round(float(summary_dict.get(DecumulationKeys.RETIREE_SPENDABLE_OPTIMAL, 0.0)), 2)
    return round(float(summary_dict.get(DecumulationKeys.TERMINAL_WEALTH_OPTIMAL, 0.0)), 2)


def _objective_value_from_summary(
    summary_dict: Mapping[str, Any],
    optimization_goal: str,
) -> float:
    ending_val = _ending_objective_value_from_summary(summary_dict, optimization_goal)
    lifetime_spend = round(
        float(summary_dict.get(DecumulationKeys.LIFETIME_SPEND_OPTIMAL, 0.0)), 2
    )
    return round(lifetime_spend + ending_val, 2)


def _format_cell_mode_slice(
    summary_dict: Mapping[str, Any],
    opt_steps: Sequence[Mapping[str, Any]],
    *,
    optimization_goal: str,
    depleted_age: Optional[int],
) -> Dict[str, Any]:
    ending_roth = round(float(opt_steps[-1][DecumulationKeys.ROTH_BAL]), 2) if opt_steps else 0.0
    ending_obj_val = _ending_objective_value_from_summary(summary_dict, optimization_goal)
    lifetime_spend_val = round(
        float(summary_dict.get(DecumulationKeys.LIFETIME_SPEND_OPTIMAL, 0.0)), 2
    )
    return {
        "objective_value": round(lifetime_spend_val + ending_obj_val, 2),
        "lifetime_spend_optimal": lifetime_spend_val,
        "ending_objective_value": ending_obj_val,
        "terminal_wealth_optimal": round(
            float(summary_dict.get(DecumulationKeys.TERMINAL_WEALTH_OPTIMAL, 0.0)), 2
        ),
        "retiree_spendable_optimal": round(
            float(summary_dict.get(DecumulationKeys.RETIREE_SPENDABLE_OPTIMAL, 0.0)), 2
        ),
        "optimal_ending_gross_wealth": round(
            float(summary_dict.get("optimal_ending_gross_wealth", 0.0)), 2
        ),
        "ending_roth_bal": ending_roth,
        "lifetime_tax_optimal": round(
            float(summary_dict.get(DecumulationKeys.LIFETIME_TAX_OPTIMAL, 0.0)), 2
        ),
        "lifetime_health_optimal": round(
            float(summary_dict.get("lifetime_health_optimal", 0.0)), 2
        ),
        "lifetime_irmaa_surcharges": round(
            float(summary_dict.get(DecumulationKeys.LIFETIME_IRMAA_SURCHARGES, 0.0)), 2
        ),
        "lifetime_aca_subsidies": round(
            float(summary_dict.get(DecumulationKeys.LIFETIME_ACA_SUBSIDIES, 0.0)), 2
        ),
        "total_conversions": round(
            float(summary_dict.get(DecumulationKeys.TOTAL_ROTH_CONVERSIONS, 0.0)), 2
        ),
        "lifetime_rmd_optimal": round(
            float(summary_dict.get("lifetime_rmd_optimal", 0.0)), 2
        ),
        "solvency_passed": bool(summary_dict.get(DecumulationKeys.SOLVENCY_PASSED, True)),
        "depleted_age": depleted_age,
    }


def _extract_per_age_objective_series(
    lifecycle_res: Any,
    opt_steps: Sequence[Mapping[str, Any]],
    *,
    optimization_goal: str,
) -> Tuple[Tuple[int, float], ...]:
    ret_start = lifecycle_res.retirement_start_year
    if optimization_goal == OPTIMIZATION_GOAL_SELF:
        naive_rows = lifecycle_res.naive_trajectory_rows
        ref_rows = (
            [r for r in naive_rows if int(r.year) >= int(ret_start)]
            if ret_start is not None
            else list(naive_rows)
        )
        if not ref_rows:
            ref_rows = list(naive_rows)
        eff_tax_rate = compute_retiree_effective_tax_rate(ref_rows)
        out_self: List[Tuple[int, float]] = []
        cum_ret_spend = 0.0
        for row in lifecycle_res.trajectory_rows:
            if ret_start is not None and int(row.year) >= int(ret_start):
                cum_ret_spend += max(0.0, float(row.actual_spend))
            val = (
                (float(row.trad_bal) + float(row.ben_trad_bal)) * (1.0 - eff_tax_rate)
                + (float(row.roth_bal) + float(row.hsa_bal) + float(row.ben_roth_bal))
                + float(row.taxable_bal)
            )
            out_self.append((int(row.age), round(cum_ret_spend + val, 2)))
        return tuple(out_self)

    out_heirs: List[Tuple[int, float]] = []
    cum_ret_spend_h = 0.0
    for step in opt_steps:
        if ret_start is not None and int(step[DecumulationKeys.YEAR]) >= int(ret_start):
            cum_ret_spend_h += max(0.0, float(step.get(DecumulationKeys.ACTUAL_SPEND, 0.0)))
        after_tax_val = float(step.get("after_tax_bal", 0.0))
        out_heirs.append((int(step[DecumulationKeys.AGE]), round(cum_ret_spend_h + after_tax_val, 2)))
    return tuple(out_heirs)


def _evaluate_ss_sweep_cell_worker(
    payload: _SsSweepWorkerPayload,
    c1: int,
    c2: Optional[int],
) -> Tuple[Dict[str, Any], Tuple[Tuple[int, float], ...]]:
    """
    Executes a single `(c1, c2)` claiming cell inside a `spawn` child process with
    `db_path=None`, `fixed_income_assumptions` pre-supplied, and `run_monte_carlo=False`.
    """
    _worker_cancel_check()
    cell_profile = dict(payload.base_profile)
    cell_profile[DecumulationKeys.SS_CLAIM_AGE] = int(c1)
    if payload.has_partner and c2 is not None:
        cell_profile[DecumulationKeys.SPOUSE_SS_CLAIM_AGE] = int(c2)

    with cancellation_scope(_worker_cancel_check, emit_dp_progress=False):
        lifecycle_res = simulate_lifecycle_trajectories(
            profile=cell_profile,
            buckets=payload.buckets,
            base_annual_spend=payload.core_spend,
            capex_schedule=payload.lumpy_schedule,
            real_return=payload.ret_real_return,
            volatility=payload.ret_volatility,
            enable_roth_conversions=payload.do_conversions,
            mc_runs=payload.mc_runs,
            current_year=payload.current_year,
            working_real_return=payload.accum_real_return,
            retirement_allocation=payload.ret_alloc,
            db_path=None,
            cash_flow=payload.cash_flow,
            working_equity_dividend_yield=payload.work_div_yield,
            retirement_equity_dividend_yield=payload.ret_div_yield,
            working_allocation=payload.work_alloc,
            fixed_income_assumptions=payload.fixed_income_assumptions,
            run_monte_carlo=False,
        )

    traj_summaries = build_real_and_nominal_trajectory_summaries(
        lifecycle_res,
        capex_schedule=payload.lumpy_schedule,
        current_year=payload.current_year,
        age_1=payload.age_1,
        real_return=payload.ret_real_return,
        inflation_rate=payload.inflation_rate,
        legacy_tax_rate=payload.legacy_tax_rate,
        is_mfj=payload.has_partner,
    )
    opt_steps = traj_summaries["opt_steps"]
    nom_opt_steps = traj_summaries["nominal_opt_steps"]
    depleted_age = next(
        (int(r[DecumulationKeys.AGE]) for r in opt_steps if bool(r.get(DecumulationKeys.DEPLETED))),
        None,
    )
    k_str = cell_key(c1, c2, payload.has_partner)
    cell_dict: Dict[str, Any] = {
        "key": k_str,
        "c1": int(c1),
        "c2": int(c2) if payload.has_partner and c2 is not None else None,
        "crossover_age_vs_anchor": None,
        "real": _format_cell_mode_slice(
            traj_summaries["real_summary"],
            opt_steps,
            optimization_goal=payload.optimization_goal,
            depleted_age=depleted_age,
        ),
        "nominal": _format_cell_mode_slice(
            traj_summaries["nominal_summary"],
            nom_opt_steps,
            optimization_goal=payload.optimization_goal,
            depleted_age=depleted_age,
        ),
    }
    age_series = _extract_per_age_objective_series(
        lifecycle_res,
        opt_steps,
        optimization_goal=payload.optimization_goal,
    )
    return cell_dict, age_series


def _rank_cells(
    cells_map: Mapping[str, Mapping[str, Any]],
    *,
    mode_key: str,
    anchor_key: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    valid_cells = [dict(c) for c in cells_map.values() if isinstance(c, Mapping) and mode_key in c]
    if not valid_cells:
        return None, None, []

    def _desc_key(c: Dict[str, Any]) -> Tuple[int, float, int, int, int]:
        m = c[mode_key]
        solv = 1 if bool(m.get("solvency_passed", True)) else 0
        obj = float(m.get("objective_value", 0.0))
        is_anc = 1 if c.get("key") == anchor_key else 0
        return (-solv, -obj, -is_anc, int(c.get("c1", 67)), int(c.get("c2") or 0))

    ranked = sorted(valid_cells, key=_desc_key)
    best = ranked[0]
    worst = min(
        valid_cells,
        key=lambda c: (
            1 if bool(c[mode_key].get("solvency_passed", True)) else 0,
            float(c[mode_key].get("objective_value", 0.0)),
            -int(c.get("c1", 67)),
            -int(c.get("c2") or 0),
        ),
    )
    return best, worst, ranked[:5]


def hydrate_saved_ss_sweep_record(
    record: Optional[Mapping[str, Any]],
    *,
    live_inputs_snapshot: Mapping[str, Any],
    today_local_date: str,
) -> Optional[Dict[str, Any]]:
    """
    Attaches `objective_label`, `anchor_key`, `anchor_cell`, `best_cell_real`, `best_cell_nominal`,
    `worst_cell_real`, `worst_cell_nominal`, `top_cells`, and live `staleness_diff` to a persisted
    `ss_claiming_sweeps` record.
    """
    if record is None:
        return None
    goal = normalize_optimization_goal(record.get("optimization_goal"), strict=False)
    has_partner = bool(record.get("has_partner", True))
    anchor_c1 = int(record["anchor_c1"])
    raw_c2 = record.get("anchor_c2")
    anchor_c2 = int(raw_c2) if (has_partner and raw_c2 is not None) else None
    anc_key = cell_key(anchor_c1, anchor_c2, has_partner)
    cells_map = dict(record.get("cells") or {})
    saved_snap = (
        record.get("inputs_snapshot")
        if isinstance(record.get("inputs_snapshot"), Mapping)
        else {}
    )
    as_of_iso = str(record.get("as_of_local_date") or today_local_date)[:10]
    staleness = compute_ss_sweep_staleness_diff(
        saved_snap,
        live_inputs_snapshot,
        as_of_local_date=as_of_iso,
        today_local_date=today_local_date,
    )

    anchor_cell = dict(cells_map[anc_key]) if anc_key in cells_map else None
    best_real, worst_real, top_real = _rank_cells(
        cells_map, mode_key="real", anchor_key=anc_key
    )
    best_nom, worst_nom, _ = _rank_cells(
        cells_map, mode_key="nominal", anchor_key=anc_key
    )

    delta_best_real: Optional[float] = None
    if best_real is not None and anchor_cell is not None:
        delta_best_real = round(
            float(best_real["real"]["objective_value"])
            - float(anchor_cell["real"]["objective_value"]),
            2,
        )
    delta_best_nom: Optional[float] = None
    if best_nom is not None and anchor_cell is not None:
        delta_best_nom = round(
            float(best_nom["nominal"]["objective_value"])
            - float(anchor_cell["nominal"]["objective_value"]),
            2,
        )

    return {
        "optimization_goal": goal,
        "objective_label": objective_label_for_goal(goal),
        "status": str(record.get("status") or "complete"),
        "anchor_c1": anchor_c1,
        "anchor_c2": anchor_c2,
        "anchor_key": anc_key,
        "has_partner": has_partner,
        "include_corner_scouts": bool(record.get("include_corner_scouts", True)),
        "dp_precision": str(record.get("dp_precision") or DP_PRECISION_STANDARD),
        "eligible_count": int(record.get("eligible_count") or max(1, len(cells_map))),
        "completed_count": int(record.get("completed_count") or len(cells_map)),
        "as_of_local_date": as_of_iso,
        "computed_at": str(record.get("computed_at") or ""),
        "source_state_revision": int(record.get("source_state_revision") or 0),
        "staleness_diff": staleness,
        "anchor_cell": anchor_cell,
        "best_cell_real": best_real,
        "best_cell_nominal": best_nom,
        "worst_cell_real": worst_real,
        "worst_cell_nominal": worst_nom,
        "delta_best_vs_anchor_real": delta_best_real,
        "delta_best_vs_anchor_nominal": delta_best_nom,
        "top_cells": top_real,
        "cells": cells_map,
    }


def build_dashboard_saved_ss_sweep_payload(
    *,
    profile: Mapping[str, Any],
    buckets: Mapping[str, Any],
    cash_flow: Mapping[str, Any],
    capex_items: Sequence[Mapping[str, Any]],
    plan_assumptions_dict: Optional[Mapping[str, Any]],
    active_goal: str,
    db_path: Optional[Union[str, Path]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Builds `decumulation['saved_ss_sweep']` for `GET /api/dashboard` and `dashboard_snapshot.json`,
    attaching `domain` plus hydrated `complete` and `partial` records (with `< 0.2 ms` `staleness_diff`)
    for the active `optimization_goal`.
    """
    clean_goal = normalize_optimization_goal(active_goal, strict=False)
    domain = resolve_claiming_age_domain(profile, now_utc=now_utc)
    user_tz = str(profile.get(DecumulationKeys.USER_TIMEZONE) or DEFAULT_USER_TIMEZONE)
    today_iso = user_today(user_tz, now_utc).isoformat()
    live_snap = build_ss_sweep_inputs_snapshot(
        profile=profile,
        buckets=buckets,
        cash_flow=cash_flow,
        capex_items=capex_items,
        plan_assumptions_dict=plan_assumptions_dict,
        domain=domain,
        now_utc=now_utc,
    )
    saved_for_goal = get_saved_ss_sweeps(
        db_path=db_path, optimization_goal=clean_goal
    ).get(clean_goal, {"complete": None, "partial": None})
    return {
        "optimization_goal": clean_goal,
        "objective_label": objective_label_for_goal(clean_goal),
        "domain": domain,
        "complete": hydrate_saved_ss_sweep_record(
            saved_for_goal.get("complete"),
            live_inputs_snapshot=live_snap,
            today_local_date=today_iso,
        ),
        "partial": hydrate_saved_ss_sweep_record(
            saved_for_goal.get("partial"),
            live_inputs_snapshot=live_snap,
            today_local_date=today_iso,
        ),
    }


def _normalize_sweep_profile_overrides(
    profile_overrides: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not profile_overrides:
        return {}
    clean: Dict[str, Any] = {}
    if profile_overrides.get(DecumulationKeys.OPTIMIZATION_GOAL) is not None:
        clean[DecumulationKeys.OPTIMIZATION_GOAL] = normalize_optimization_goal(
            profile_overrides[DecumulationKeys.OPTIMIZATION_GOAL], strict=True
        )
    if profile_overrides.get(DecumulationKeys.RETIREMENT_PLANNING_MODE) is not None:
        clean[DecumulationKeys.RETIREMENT_PLANNING_MODE] = normalize_retirement_planning_mode(
            profile_overrides[DecumulationKeys.RETIREMENT_PLANNING_MODE], strict=True
        )
    if profile_overrides.get(DecumulationKeys.RETIREMENT_RETURN_BASIS) is not None:
        clean[DecumulationKeys.RETIREMENT_RETURN_BASIS] = normalize_retirement_return_basis(
            str(profile_overrides[DecumulationKeys.RETIREMENT_RETURN_BASIS]), strict=True
        )
    if profile_overrides.get(DecumulationKeys.RETURN_HAIRCUT) is not None:
        hc = str(profile_overrides[DecumulationKeys.RETURN_HAIRCUT]).strip()
        if hc not in VALID_RETURN_HAIRCUTS:
            raise InvalidInputError(
                f"Invalid return_haircut '{hc}'. Expected one of {sorted(VALID_RETURN_HAIRCUTS)}."
            )
        clean[DecumulationKeys.RETURN_HAIRCUT] = hc
    if profile_overrides.get(DecumulationKeys.DP_PRECISION) is not None:
        norm_dp = normalize_dp_precision(
            profile_overrides[DecumulationKeys.DP_PRECISION], strict=True
        )
        if norm_dp not in (DP_PRECISION_STANDARD, DP_PRECISION_HIGH):
            raise InvalidInputError("dp_precision must be 'standard' or 'high'.")
        clean[DecumulationKeys.DP_PRECISION] = norm_dp
    return clean


def _load_household_sweep_inputs(
    *,
    db_path: Optional[Union[str, Path]],
    clean_overrides: Mapping[str, Any],
    require_eod_sync: bool,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    resolved_db = Path(db_path) if db_path is not None else get_default_db_path()
    if not is_mcp_readonly_mode():
        init_database(db_path=resolved_db)
        seed_offline_market_data_if_available(db_path=resolved_db)

    now_kw: Dict[str, Any] = {"now_utc": now_utc} if now_utc is not None else {}
    sys_state = get_system_state(db_path=resolved_db)
    source_rev = int(sys_state["state_revision"])
    profile = get_user_profile(db_path=resolved_db, **now_kw)
    effective_profile: Dict[str, Any] = {**profile, **dict(clean_overrides)}

    user_tz = str(effective_profile.get(DecumulationKeys.USER_TIMEZONE) or DEFAULT_USER_TIMEZONE)
    today_iso = user_today(user_tz, now_utc).isoformat()

    ledger = compute_account_ledgers(db_path=resolved_db, **now_kw)
    accounts = list_accounts(db_path=resolved_db, ledger=ledger)
    as_of_iso = str(ledger.get("as_of_date") or today_iso)[:10]
    capex_items = list_capex_items(db_path=resolved_db, as_of_date=as_of_iso)
    saved_sleeves = list_portfolio_sleeves(db_path=resolved_db)
    saved_strategies = list_saved_strategies(db_path=resolved_db)

    buckets = compute_portfolio_buckets(
        db_path=resolved_db, ledger=ledger, profile=profile, **now_kw
    )
    buckets["accounts_snapshot"] = [
        {
            "id": int(a["id"]),
            "name": str(a["name"]),
            "account_type": str(a["account_type"]),
            "apy_yield": float(a.get("apy_yield", 0.0) or 0.0),
            "cash_balance": float(a.get("cash_balance", 0.0) or 0.0),
            "total_balance": float(a.get("total_balance", 0.0) or 0.0),
            "is_closed": bool(a.get("is_closed", False)),
            "is_deductible_mortgage": bool(a.get("is_deductible_mortgage", False)),
            "transaction_count": int(a.get("transaction_count", 0) or 0),
        }
        for a in accounts
    ]
    cash_flow = compute_register_cash_flow_telemetry(
        db_path=resolved_db,
        reference_date=as_of_iso,
        profile=effective_profile,
        buckets=buckets,
        capex_items=capex_items,
    )

    ctx = build_planning_context(profile=effective_profile, buckets=buckets)
    effectively_retired = ctx.effectively_retired

    effective_sleeves, _ = resolve_effective_portfolio_sleeves(
        saved_sleeves=saved_sleeves,
        buckets=buckets,
        default_trend_rule=str(profile.get("trend_rule", "none")),
        db_path=resolved_db,
    )
    ret_basis_sel = resolve_retirement_return_basis_selection(
        retirement_return_basis=str(effective_profile.get("retirement_return_basis", "auto")),
        effectively_retired=effectively_retired,
        target_sleeves=effective_sleeves,
        saved_strategies=saved_strategies,
        db_path=resolved_db,
    )
    eff_defensive_sweep = str(
        effective_profile.get("defensive_sweep_ticker") or DEFAULT_DEFENSIVE_SWEEP_TICKER
    )
    extra_strat_tickers = sorted(
        set(
            collect_sleeves_required_eod_tickers(
                effective_sleeves,
                defensive_sweep_ticker=eff_defensive_sweep,
                db_path=resolved_db,
            )
        )
        | set(
            collect_sleeves_required_eod_tickers(
                ret_basis_sel["chosen_sleeves"],
                defensive_sweep_ticker=eff_defensive_sweep,
                db_path=resolved_db,
            )
        )
    )
    if extra_strat_tickers and not is_mcp_readonly_mode():
        seed_offline_market_data_if_available(
            db_path=resolved_db, extra_tickers=extra_strat_tickers
        )

    freshness = compute_market_price_freshness(
        db_path=resolved_db, sys_state=sys_state, profile=profile, **now_kw
    )
    valid_eod_syms = get_valid_eod_tickers_set(db_path=resolved_db)
    missing_syms = sorted(set(extra_strat_tickers) - valid_eod_syms)
    needs_eod = bool(freshness.get("requires_initial_eod_sync")) or bool(missing_syms)
    if needs_eod and require_eod_sync:
        raise InvalidInputError(
            "Download closing market prices before running the Social Security claiming age sweep."
        )

    if needs_eod:
        return {
            "resolved_db": resolved_db,
            "source_state_revision": source_rev,
            "today_iso": today_iso,
            "needs_initial_eod_sync": True,
            "resolved_profile": effective_profile,
            "buckets": buckets,
            "cash_flow": cash_flow,
            "capex_items": capex_items,
            "lumpy_schedule": [],
            "plan_assumptions": None,
            "plan_assumptions_dict": None,
            "ret_alloc": None,
        }

    eff_inflation = resolve_clamped_inflation_rate(
        effective_profile.get(DecumulationKeys.INFLATION_RATE)
    )
    return_haircut_str = str(effective_profile.get("return_haircut", "0%"))
    adv_params = resolve_advanced_simulation_params(effective_profile)
    eff_slippage_rate = (
        float(adv_params.get(DecumulationKeys.SLIPPAGE_RATE_PCT, DEFAULT_SLIPPAGE_RATE_PCT))
        / 100.0
    )
    _, eff_investing_strategies = validate_and_merge_trend_strategies(
        effective_profile.get(DecumulationKeys.TREND_STRATEGY_OVERRIDES), strict=False
    )

    hh_target_basis = evaluate_retirement_return_basis(
        retirement_return_basis="target_strategy",
        effectively_retired=effectively_retired,
        target_sleeves=effective_sleeves,
        saved_strategies=saved_strategies,
        return_haircut_label=return_haircut_str,
        inflation_rate=eff_inflation,
        slippage_rate=eff_slippage_rate,
        investing_strategies=eff_investing_strategies,
        defensive_sweep_ticker=eff_defensive_sweep,
        db_path=resolved_db,
        target_sample_badge=None,
    )
    accum_badge = {k: v for k, v in hh_target_basis.items() if k != "options"}
    retirement_badge = evaluate_retirement_return_basis(
        retirement_return_basis=str(effective_profile.get("retirement_return_basis", "auto")),
        effectively_retired=effectively_retired,
        target_sleeves=effective_sleeves,
        saved_strategies=saved_strategies,
        return_haircut_label=return_haircut_str,
        inflation_rate=eff_inflation,
        slippage_rate=eff_slippage_rate,
        investing_strategies=eff_investing_strategies,
        defensive_sweep_ticker=eff_defensive_sweep,
        db_path=resolved_db,
        target_sample_badge=accum_badge,
    )
    plan_assumptions = build_plan_assumptions(
        profile=effective_profile,
        working_badge=accum_badge,
        retirement_badge=retirement_badge,
        working_is_configured=bool(effective_sleeves),
        retirement_is_configured=bool(retirement_badge.get("is_configured", True)),
        db_path=resolved_db,
    )
    plan_assumptions_dict = plan_assumptions.to_provenance_dict()

    accum_real_return = plan_assumptions.working_basis.effective_real_return_dec
    accum_volatility = plan_assumptions.working_basis.historical_volatility_dec
    ret_real_return = plan_assumptions.retirement_basis.effective_real_return_dec
    ret_volatility = plan_assumptions.retirement_basis.historical_volatility_dec

    resolved_profile, _ = resolve_retirement_planning_mode(
        profile=effective_profile,
        buckets=buckets,
        cash_flow=cash_flow,
        accum_real_return=accum_real_return,
        accum_volatility=accum_volatility,
        retirement_real_return=ret_real_return,
        retirement_volatility=ret_volatility,
        mc_runs=plan_assumptions.mc_runs,
        db_path=resolved_db,
    )

    resolved_ctx = build_planning_context(profile=resolved_profile, buckets=buckets)
    spouse_horizon = (
        ((resolved_ctx.spouse_plan_end_age or resolved_ctx.plan_end_age) - resolved_ctx.spouse_age + 1)
        if (resolved_ctx.has_partner and resolved_ctx.spouse_age is not None)
        else 0
    )
    horizon_years = max(
        10,
        resolved_ctx.plan_end_age - resolved_ctx.age + 1,
        spouse_horizon,
    )
    lumpy_schedule = build_lumpy_capex_schedule(
        capex_items=capex_items,
        start_year=resolved_ctx.current_year,
        horizon_years=horizon_years,
        current_age=resolved_ctx.age,
    )
    ret_alloc = retirement_badge.get("allocation")
    if ret_alloc and sum(float(v) for v in ret_alloc.values()) <= 0.0:
        ret_alloc = None

    return {
        "resolved_db": resolved_db,
        "source_state_revision": source_rev,
        "today_iso": today_iso,
        "needs_initial_eod_sync": False,
        "resolved_profile": resolved_profile,
        "resolved_ctx": resolved_ctx,
        "buckets": buckets,
        "cash_flow": cash_flow,
        "capex_items": capex_items,
        "lumpy_schedule": lumpy_schedule,
        "plan_assumptions": plan_assumptions,
        "plan_assumptions_dict": plan_assumptions_dict,
        "ret_alloc": dict(ret_alloc) if isinstance(ret_alloc, Mapping) else None,
        "eff_inflation": eff_inflation,
    }


def get_ss_claiming_sweeps_overview(
    *,
    db_path: Optional[Union[str, Path]] = None,
    profile_overrides: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Returns `{active_optimization_goal, objective_label, domain, by_goal}` for
    `GET /api/projections/ss-sweep` without running Bellman DP calculations.
    """
    clean_overrides = _normalize_sweep_profile_overrides(profile_overrides)
    loaded = _load_household_sweep_inputs(
        db_path=db_path,
        clean_overrides=clean_overrides,
        require_eod_sync=False,
        now_utc=now_utc,
    )
    resolved_profile = loaded["resolved_profile"]
    active_goal = normalize_optimization_goal(
        resolved_profile.get(DecumulationKeys.OPTIMIZATION_GOAL, DEFAULT_OPTIMIZATION_GOAL),
        strict=False,
    )
    domain = resolve_claiming_age_domain(resolved_profile, now_utc=now_utc)
    live_snap = build_ss_sweep_inputs_snapshot(
        profile=resolved_profile,
        buckets=loaded["buckets"],
        cash_flow=loaded["cash_flow"],
        capex_items=loaded["capex_items"],
        plan_assumptions_dict=loaded["plan_assumptions_dict"],
        domain=domain,
        now_utc=now_utc,
    )
    all_saved = get_saved_ss_sweeps(db_path=loaded["resolved_db"])
    by_goal: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {}
    for g in VALID_SS_SWEEP_GOALS:
        g_rec = all_saved.get(g) or {"complete": None, "partial": None}
        by_goal[g] = {
            "complete": hydrate_saved_ss_sweep_record(
                g_rec.get("complete"),
                live_inputs_snapshot=live_snap,
                today_local_date=loaded["today_iso"],
            ),
            "partial": hydrate_saved_ss_sweep_record(
                g_rec.get("partial"),
                live_inputs_snapshot=live_snap,
                today_local_date=loaded["today_iso"],
            ),
        }
    return {
        "active_optimization_goal": active_goal,
        "objective_label": objective_label_for_goal(active_goal),
        "domain": domain,
        "by_goal": by_goal,
    }


@dataclass
class PreparedSsClaimingSweep:
    """Validated parent-process sweep execution plan ready for SSE streaming or sync completion."""

    resolved_db: Path
    optimization_goal: str
    objective_label: str
    domain: Dict[str, Any]
    has_partner: bool
    anchor_c1: int
    anchor_c2: Optional[int]
    anchor_key: str
    include_corner_scouts: bool
    dp_precision: str
    eligible_count: int
    full_queue: List[Tuple[int, Optional[int]]]
    initial_cells: Dict[str, Dict[str, Any]]
    resumed_from_partial: bool
    today_iso: str
    source_state_revision: int
    live_inputs_snapshot: Dict[str, Any]
    worker_payload: _SsSweepWorkerPayload


def prepare_ss_claiming_sweep_execution(
    *,
    db_path: Optional[Union[str, Path]] = None,
    optimization_goal: Optional[str] = None,
    anchor_ss_claim_age: Optional[int] = None,
    anchor_spouse_ss_claim_age: Optional[int] = None,
    include_corner_scouts: bool = True,
    dp_precision: str = DP_PRECISION_STANDARD,
    profile_overrides: Optional[Mapping[str, Any]] = None,
    resume: bool = True,
    now_utc: Optional[datetime] = None,
) -> PreparedSsClaimingSweep:
    """
    Validates market EOD readiness, Social Security benefit eligibility, and input bounds once
    in the parent process and builds the pure-Python picklable `_SsSweepWorkerPayload`.
    """
    merged_ovr: Dict[str, Any] = dict(profile_overrides or {})
    if optimization_goal is not None:
        merged_ovr[DecumulationKeys.OPTIMIZATION_GOAL] = optimization_goal
    if dp_precision is not None:
        merged_ovr[DecumulationKeys.DP_PRECISION] = dp_precision
    clean_overrides = _normalize_sweep_profile_overrides(merged_ovr)

    loaded = _load_household_sweep_inputs(
        db_path=db_path,
        clean_overrides=clean_overrides,
        require_eod_sync=True,
        now_utc=now_utc,
    )
    resolved_profile = dict(loaded["resolved_profile"])
    domain = resolve_claiming_age_domain(resolved_profile, now_utc=now_utc)
    if not domain["can_run_sweep"]:
        raise InvalidInputError(str(domain["disabled_reason"] or DISABLED_ZERO_SS_REASON))

    eff_goal = normalize_optimization_goal(
        clean_overrides.get(
            DecumulationKeys.OPTIMIZATION_GOAL,
            resolved_profile.get(DecumulationKeys.OPTIMIZATION_GOAL, DEFAULT_OPTIMIZATION_GOAL),
        ),
        strict=True,
    )
    eff_dp_prec = clean_overrides.get(DecumulationKeys.DP_PRECISION, DP_PRECISION_STANDARD)
    if eff_dp_prec not in (DP_PRECISION_STANDARD, DP_PRECISION_HIGH):
        eff_dp_prec = DP_PRECISION_STANDARD

    has_partner = bool(domain["has_partner"])
    anchor_c1, anchor_c2 = clamp_anchor_to_domain(
        domain, anchor_ss_claim_age, anchor_spouse_ss_claim_age
    )
    anc_key = cell_key(anchor_c1, anchor_c2, has_partner)

    ss_pia_1 = max(0.0, float(resolved_profile.get(DecumulationKeys.SS_ANNUAL_FRA) or 0.0))
    ss_pia_2 = (
        max(0.0, float(resolved_profile.get(DecumulationKeys.SPOUSE_SS_ANNUAL_FRA) or 0.0))
        if has_partner
        else 0.0
    )
    full_queue = build_center_outward_claiming_queue(
        domain,
        anchor_c1=anchor_c1,
        anchor_c2=anchor_c2,
        include_corner_scouts=bool(include_corner_scouts),
        ss_pia_1=ss_pia_1,
        ss_pia_2=ss_pia_2,
    )
    eligible_count = len(full_queue)
    valid_keys = {cell_key(c1, c2, has_partner) for c1, c2 in full_queue}

    live_snap = build_ss_sweep_inputs_snapshot(
        profile=resolved_profile,
        buckets=loaded["buckets"],
        cash_flow=loaded["cash_flow"],
        capex_items=loaded["capex_items"],
        plan_assumptions_dict=loaded["plan_assumptions_dict"],
        domain=domain,
        now_utc=now_utc,
    )

    initial_cells: Dict[str, Dict[str, Any]] = {}
    resumed_from_partial = False
    if resume:
        saved_partial = (
            get_saved_ss_sweeps(
                db_path=loaded["resolved_db"], optimization_goal=eff_goal
            )
            .get(eff_goal, {})
            .get("partial")
        )
        if saved_partial is not None:
            p_diff = compute_ss_sweep_staleness_diff(
                saved_partial.get("inputs_snapshot") or {},
                live_snap,
                as_of_local_date=str(saved_partial.get("as_of_local_date") or loaded["today_iso"]),
                today_local_date=loaded["today_iso"],
            )
            same_anchor = (
                int(saved_partial.get("anchor_c1") or -1) == anchor_c1
                and saved_partial.get("anchor_c2") == anchor_c2
                and bool(saved_partial.get("has_partner", True)) == has_partner
                and str(saved_partial.get("dp_precision") or DP_PRECISION_STANDARD) == eff_dp_prec
            )
            if p_diff["can_resume_partial"] and same_anchor:
                raw_saved_cells = saved_partial.get("cells") or {}
                kept = {
                    str(k): dict(v)
                    for k, v in raw_saved_cells.items()
                    if str(k) in valid_keys and isinstance(v, Mapping)
                }
                if kept and len(kept) < eligible_count:
                    initial_cells = kept
                    resumed_from_partial = True

    plan_assumptions = loaded["plan_assumptions"]
    resolved_ctx = loaded["resolved_ctx"]
    eff_inflation = float(loaded["eff_inflation"])

    clean_buckets = dict(loaded["buckets"])
    clean_buckets.pop("history", None)

    sim_base_profile: Dict[str, Any] = {
        **resolved_profile,
        DecumulationKeys.OPTIMIZATION_GOAL: eff_goal,
        DecumulationKeys.INFLATION_RATE: eff_inflation,
        DecumulationKeys.DO_CONVERSIONS: bool(plan_assumptions.do_conversions),
        DecumulationKeys.DP_PRECISION: eff_dp_prec,
    }
    worker_payload = _SsSweepWorkerPayload(
        base_profile=sim_base_profile,
        buckets=clean_buckets,
        core_spend=float(loaded["cash_flow"]["core_annual_spend"]),
        lumpy_schedule=list(loaded["lumpy_schedule"]),
        cash_flow=dict(loaded["cash_flow"]),
        ret_real_return=float(plan_assumptions.retirement_basis.effective_real_return_dec),
        ret_volatility=float(plan_assumptions.retirement_basis.historical_volatility_dec),
        accum_real_return=float(plan_assumptions.working_basis.effective_real_return_dec),
        do_conversions=bool(plan_assumptions.do_conversions),
        mc_runs=int(plan_assumptions.mc_runs or DEFAULT_MC_RUNS),
        ret_alloc=loaded["ret_alloc"],
        work_alloc=dict(plan_assumptions.working_basis.allocation),
        work_div_yield=float(plan_assumptions.working_basis.equity_dividend_yield_dec),
        ret_div_yield=float(plan_assumptions.retirement_basis.equity_dividend_yield_dec),
        fixed_income_assumptions=plan_assumptions.fixed_income,
        has_partner=has_partner,
        optimization_goal=eff_goal,
        legacy_tax_rate=float(resolved_ctx.legacy_tax_rate),
        inflation_rate=eff_inflation,
        current_year=int(resolved_ctx.current_year),
        age_1=int(resolved_ctx.age),
    )

    return PreparedSsClaimingSweep(
        resolved_db=loaded["resolved_db"],
        optimization_goal=eff_goal,
        objective_label=objective_label_for_goal(eff_goal),
        domain=domain,
        has_partner=has_partner,
        anchor_c1=anchor_c1,
        anchor_c2=anchor_c2,
        anchor_key=anc_key,
        include_corner_scouts=bool(include_corner_scouts),
        dp_precision=eff_dp_prec,
        eligible_count=eligible_count,
        full_queue=full_queue,
        initial_cells=initial_cells,
        resumed_from_partial=resumed_from_partial,
        today_iso=loaded["today_iso"],
        source_state_revision=loaded["source_state_revision"],
        live_inputs_snapshot=live_snap,
        worker_payload=worker_payload,
    )


def iter_ss_claiming_sweep_events(
    prepared: PreparedSsClaimingSweep,
    *,
    persist: bool = True,
    max_workers: Optional[int] = None,
    max_cells: Optional[int] = None,
    in_process: bool = False,
    local_cancel_event: Optional[threading.Event] = None,
    on_mp_cancel_event_ready: Optional[Callable[[Any], None]] = None,
    checkpoint_every: int = 4,
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """
    Executes `prepared` across a `spawn` `ProcessPoolExecutor` (or directly in-process when
    `in_process=True`) and yields `(event_name, payload)` tuples (`'meta'`, `'cell'`, and
    `'done'` or `'cancelled'`).
    """
    if max_cells is not None:
        if isinstance(max_cells, bool) or not isinstance(max_cells, numbers.Integral) or int(max_cells) < 1:
            raise ValueError("max_cells must be a positive integer >= 1.")
        active_queue: List[Tuple[int, Optional[int]]] = list(prepared.full_queue[: int(max_cells)])
        active_keys = {cell_key(c1, c2, prepared.has_partner) for c1, c2 in active_queue}
        cells_so_far: Dict[str, Dict[str, Any]] = {
            k: v for k, v in prepared.initial_cells.items() if k in active_keys
        }
    else:
        active_queue = list(prepared.full_queue)
        cells_so_far = dict(prepared.initial_cells)

    remaining_pairs: List[Tuple[int, Optional[int]]] = [
        (c1, c2)
        for c1, c2 in active_queue
        if cell_key(c1, c2, prepared.has_partner) not in cells_so_far
    ]

    meta_payload: Dict[str, Any] = {
        "optimization_goal": prepared.optimization_goal,
        "objective_label": prepared.objective_label,
        "domain": prepared.domain,
        "has_partner": prepared.has_partner,
        "anchor_c1": prepared.anchor_c1,
        "anchor_c2": prepared.anchor_c2,
        "anchor_key": prepared.anchor_key,
        "include_corner_scouts": prepared.include_corner_scouts,
        "dp_precision": prepared.dp_precision,
        "eligible_count": prepared.eligible_count,
        "completed_count": len(cells_so_far),
        "resumed_from_partial": prepared.resumed_from_partial,
        "as_of_local_date": prepared.today_iso,
        "source_state_revision": prepared.source_state_revision,
        "queue": [
            {
                "key": cell_key(c1, c2, prepared.has_partner),
                "c1": int(c1),
                "c2": int(c2) if prepared.has_partner and c2 is not None else None,
            }
            for c1, c2 in active_queue
        ],
        "existing_cells": dict(cells_so_far),
    }
    yield ("meta", meta_payload)

    def _is_cancelled(mp_ev: Any = None) -> bool:
        if local_cancel_event is not None and local_cancel_event.is_set():
            return True
        if mp_ev is not None and mp_ev.is_set():
            return True
        return False

    def _save_partial_checkpoint(*, bump_rev: bool) -> Optional[Dict[str, Any]]:
        if not persist or not cells_so_far or len(cells_so_far) >= prepared.eligible_count:
            return None
        saved_rec = upsert_ss_sweep_record(
            optimization_goal=prepared.optimization_goal,
            status="partial",
            anchor_c1=prepared.anchor_c1,
            anchor_c2=prepared.anchor_c2,
            has_partner=prepared.has_partner,
            include_corner_scouts=prepared.include_corner_scouts,
            dp_precision=prepared.dp_precision,
            eligible_count=prepared.eligible_count,
            completed_count=len(cells_so_far),
            as_of_local_date=prepared.today_iso,
            source_state_revision=prepared.source_state_revision,
            inputs_snapshot=prepared.live_inputs_snapshot,
            cells=cells_so_far,
            bump_revision=bump_rev,
            db_path=prepared.resolved_db,
        )
        return hydrate_saved_ss_sweep_record(
            saved_rec,
            live_inputs_snapshot=prepared.live_inputs_snapshot,
            today_local_date=prepared.today_iso,
        )

    if _is_cancelled():
        hydrated_part = _save_partial_checkpoint(bump_rev=True)
        rev_now = int(get_system_state(db_path=prepared.resolved_db)["state_revision"])
        yield (
            "cancelled",
            {
                "cancelled": True,
                "optimization_goal": prepared.optimization_goal,
                "completed_count": len(cells_so_far),
                "eligible_count": prepared.eligible_count,
                "partial": hydrated_part,
                "state_revision": rev_now,
            },
        )
        return

    # If resuming from a partial checkpoint where anchor was already saved, silently compute anchor's
    # per-age series first so remaining cells get exact `crossover_age_vs_anchor` values.
    need_silent_anchor_series = (
        bool(remaining_pairs) and prepared.anchor_key in cells_so_far
    )
    anchor_pair = (prepared.anchor_c1, prepared.anchor_c2)
    work_schedule: List[Tuple[Tuple[int, Optional[int]], bool]] = []
    if need_silent_anchor_series:
        work_schedule.append((anchor_pair, True))
    for pair in remaining_pairs:
        work_schedule.append((pair, False))

    if work_schedule and in_process:
        anchor_series_ip: Optional[Tuple[Tuple[int, float], ...]] = None
        buffered_ip: List[Tuple[Dict[str, Any], Tuple[Tuple[int, float], ...]]] = []
        new_cells_since_ckpt_ip = 0
        was_cancelled_ip = False

        def _local_cancel_cb() -> None:
            if _is_cancelled():
                raise OperationCancelledError("Social Security claiming sweep cancelled.")

        for (c1_s, c2_s), is_silent in work_schedule:
            if _is_cancelled():
                was_cancelled_ip = True
                break
            try:
                with cancellation_scope(_local_cancel_cb, emit_dp_progress=False):
                    cell_out, series_out = _evaluate_ss_sweep_cell_worker(
                        prepared.worker_payload, c1_s, c2_s
                    )
            except OperationCancelledError:
                was_cancelled_ip = True
                break

            ready_ip: List[Dict[str, Any]] = []
            if is_silent:
                anchor_series_ip = series_out
            elif cell_out["key"] == prepared.anchor_key:
                anchor_series_ip = series_out
                cell_out["crossover_age_vs_anchor"] = None
                ready_ip.append(cell_out)
            elif anchor_series_ip is None:
                buffered_ip.append((cell_out, series_out))
            else:
                cell_out["crossover_age_vs_anchor"] = compute_crossover_age_vs_anchor(
                    series_out, anchor_series_ip, is_anchor=False
                )
                ready_ip.append(cell_out)

            if anchor_series_ip is not None and buffered_ip:
                for buf_cell, buf_series in buffered_ip:
                    buf_cell["crossover_age_vs_anchor"] = compute_crossover_age_vs_anchor(
                        buf_series,
                        anchor_series_ip,
                        is_anchor=(buf_cell["key"] == prepared.anchor_key),
                    )
                    ready_ip.append(buf_cell)
                buffered_ip.clear()

            for emit_cell in ready_ip:
                cells_so_far[emit_cell["key"]] = emit_cell
                new_cells_since_ckpt_ip += 1
                best_r, _, _ = _rank_cells(
                    cells_so_far, mode_key="real", anchor_key=prepared.anchor_key
                )
                best_n, _, _ = _rank_cells(
                    cells_so_far, mode_key="nominal", anchor_key=prepared.anchor_key
                )
                comp_cnt = len(cells_so_far)
                if (
                    persist
                    and comp_cnt < prepared.eligible_count
                    and (comp_cnt == 1 or new_cells_since_ckpt_ip >= max(1, int(checkpoint_every)))
                ):
                    _save_partial_checkpoint(bump_rev=False)
                    new_cells_since_ckpt_ip = 0
                yield (
                    "cell",
                    {
                        "optimization_goal": prepared.optimization_goal,
                        "key": emit_cell["key"],
                        "cell": emit_cell,
                        "completed_count": comp_cnt,
                        "eligible_count": prepared.eligible_count,
                        "percent": round(
                            (comp_cnt / float(max(1, prepared.eligible_count))) * 100.0, 1
                        ),
                        "best_cell_real": best_r,
                        "best_cell_nominal": best_n,
                    },
                )
                if _is_cancelled():
                    was_cancelled_ip = True
                    break
            if was_cancelled_ip:
                break

        if was_cancelled_ip or _is_cancelled():
            hydrated_part = _save_partial_checkpoint(bump_rev=True)
            rev_now = int(get_system_state(db_path=prepared.resolved_db)["state_revision"])
            yield (
                "cancelled",
                {
                    "cancelled": True,
                    "optimization_goal": prepared.optimization_goal,
                    "completed_count": len(cells_so_far),
                    "eligible_count": prepared.eligible_count,
                    "partial": hydrated_part,
                    "state_revision": rev_now,
                },
            )
            return
    elif work_schedule:
        mp_ctx = multiprocessing.get_context("spawn")
        mp_cancel_event = mp_ctx.Event()
        if local_cancel_event is not None and local_cancel_event.is_set():
            mp_cancel_event.set()
        if on_mp_cancel_event_ready is not None:
            on_mp_cancel_event_ready(mp_cancel_event)

        default_cores = max(1, (os.cpu_count() or 4) - 2)
        requested_w = int(max_workers) if max_workers is not None else default_cores
        workers = max(1, min(len(work_schedule), requested_w))
        max_inflight = max(2, workers * 2)

        anchor_series: Optional[Tuple[Tuple[int, float], ...]] = None
        buffered_before_anchor: List[Tuple[Dict[str, Any], Tuple[Tuple[int, float], ...]]] = []
        new_cells_since_ckpt = 0
        was_cancelled = False

        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp_ctx,
            initializer=_init_ss_sweep_worker,
            initargs=(mp_cancel_event, bool(is_mcp_readonly_mode())),
        )
        pending: Dict[Future[Any], Tuple[Tuple[int, Optional[int]], bool]] = {}
        sched_idx = 0
        try:
            while sched_idx < len(work_schedule) and len(pending) < max_inflight:
                (c1_s, c2_s), is_silent = work_schedule[sched_idx]
                fut = pool.submit(_evaluate_ss_sweep_cell_worker, prepared.worker_payload, c1_s, c2_s)
                pending[fut] = ((c1_s, c2_s), is_silent)
                sched_idx += 1

            while pending:
                if _is_cancelled(mp_cancel_event):
                    mp_cancel_event.set()
                    was_cancelled = True
                    break

                done_set, _ = wait(
                    tuple(pending.keys()),
                    timeout=0.04,
                    return_when=FIRST_COMPLETED,
                )
                if _is_cancelled(mp_cancel_event):
                    mp_cancel_event.set()
                    was_cancelled = True
                    break
                if not done_set:
                    continue

                ready_to_emit: List[Dict[str, Any]] = []
                for done_fut in done_set:
                    (_pair_done, is_silent_done) = pending.pop(done_fut)
                    try:
                        cell_out, series_out = done_fut.result()
                    except OperationCancelledError:
                        mp_cancel_event.set()
                        was_cancelled = True
                        break

                    if is_silent_done:
                        anchor_series = series_out
                    elif cell_out["key"] == prepared.anchor_key:
                        anchor_series = series_out
                        cell_out["crossover_age_vs_anchor"] = None
                        ready_to_emit.append(cell_out)
                    elif anchor_series is None:
                        buffered_before_anchor.append((cell_out, series_out))
                    else:
                        cell_out["crossover_age_vs_anchor"] = compute_crossover_age_vs_anchor(
                            series_out, anchor_series, is_anchor=False
                        )
                        ready_to_emit.append(cell_out)

                    if anchor_series is not None and buffered_before_anchor:
                        for buf_cell, buf_series in buffered_before_anchor:
                            buf_cell["crossover_age_vs_anchor"] = compute_crossover_age_vs_anchor(
                                buf_series,
                                anchor_series,
                                is_anchor=(buf_cell["key"] == prepared.anchor_key),
                            )
                            ready_to_emit.append(buf_cell)
                        buffered_before_anchor.clear()

                if was_cancelled:
                    break

                while sched_idx < len(work_schedule) and len(pending) < max_inflight:
                    if _is_cancelled(mp_cancel_event):
                        mp_cancel_event.set()
                        was_cancelled = True
                        break
                    (c1_n, c2_n), is_silent_n = work_schedule[sched_idx]
                    fut_n = pool.submit(
                        _evaluate_ss_sweep_cell_worker, prepared.worker_payload, c1_n, c2_n
                    )
                    pending[fut_n] = ((c1_n, c2_n), is_silent_n)
                    sched_idx += 1

                for emit_cell in ready_to_emit:
                    cells_so_far[emit_cell["key"]] = emit_cell
                    new_cells_since_ckpt += 1
                    best_r, _, _ = _rank_cells(
                        cells_so_far, mode_key="real", anchor_key=prepared.anchor_key
                    )
                    best_n, _, _ = _rank_cells(
                        cells_so_far, mode_key="nominal", anchor_key=prepared.anchor_key
                    )
                    comp_cnt = len(cells_so_far)
                    if (
                        persist
                        and comp_cnt < prepared.eligible_count
                        and (comp_cnt == 1 or new_cells_since_ckpt >= max(1, int(checkpoint_every)))
                    ):
                        _save_partial_checkpoint(bump_rev=False)
                        new_cells_since_ckpt = 0
                    yield (
                        "cell",
                        {
                            "optimization_goal": prepared.optimization_goal,
                            "key": emit_cell["key"],
                            "cell": emit_cell,
                            "completed_count": comp_cnt,
                            "eligible_count": prepared.eligible_count,
                            "percent": round(
                                (comp_cnt / float(max(1, prepared.eligible_count))) * 100.0, 1
                            ),
                            "best_cell_real": best_r,
                            "best_cell_nominal": best_n,
                        },
                    )
                    if _is_cancelled(mp_cancel_event):
                        mp_cancel_event.set()
                        was_cancelled = True
                        break

                if was_cancelled:
                    break
        except BaseException:
            mp_cancel_event.set()
            for f_rem in pending:
                f_rem.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            if was_cancelled:
                mp_cancel_event.set()
                for f_rem in pending:
                    f_rem.cancel()
            pool.shutdown(wait=True, cancel_futures=True)

        if was_cancelled or _is_cancelled(mp_cancel_event):
            hydrated_part = _save_partial_checkpoint(bump_rev=True)
            rev_now = int(get_system_state(db_path=prepared.resolved_db)["state_revision"])
            yield (
                "cancelled",
                {
                    "cancelled": True,
                    "optimization_goal": prepared.optimization_goal,
                    "completed_count": len(cells_so_far),
                    "eligible_count": prepared.eligible_count,
                    "partial": hydrated_part,
                    "state_revision": rev_now,
                },
            )
            return

    final_status = "complete" if len(cells_so_far) >= prepared.eligible_count else "partial"
    computed_ts = utc_now_iso()
    if persist:
        saved_complete = upsert_ss_sweep_record(
            optimization_goal=prepared.optimization_goal,
            status=final_status,
            anchor_c1=prepared.anchor_c1,
            anchor_c2=prepared.anchor_c2,
            has_partner=prepared.has_partner,
            include_corner_scouts=prepared.include_corner_scouts,
            dp_precision=prepared.dp_precision,
            eligible_count=prepared.eligible_count,
            completed_count=len(cells_so_far),
            as_of_local_date=prepared.today_iso,
            source_state_revision=prepared.source_state_revision,
            inputs_snapshot=prepared.live_inputs_snapshot,
            cells=cells_so_far,
            computed_at=computed_ts,
            bump_revision=True,
            db_path=prepared.resolved_db,
        )
    else:
        saved_complete = {
            "optimization_goal": prepared.optimization_goal,
            "status": final_status,
            "anchor_c1": prepared.anchor_c1,
            "anchor_c2": prepared.anchor_c2,
            "has_partner": prepared.has_partner,
            "include_corner_scouts": prepared.include_corner_scouts,
            "dp_precision": prepared.dp_precision,
            "eligible_count": prepared.eligible_count,
            "completed_count": len(cells_so_far),
            "as_of_local_date": prepared.today_iso,
            "computed_at": computed_ts,
            "source_state_revision": prepared.source_state_revision,
            "inputs_snapshot": prepared.live_inputs_snapshot,
            "cells": cells_so_far,
        }

    hydrated_complete = hydrate_saved_ss_sweep_record(
        saved_complete,
        live_inputs_snapshot=prepared.live_inputs_snapshot,
        today_local_date=prepared.today_iso,
    )
    assert hydrated_complete is not None
    rev_done = int(get_system_state(db_path=prepared.resolved_db)["state_revision"])
    done_payload = {
        **hydrated_complete,
        "domain": prepared.domain,
        "state_revision": rev_done,
    }
    yield ("done", done_payload)


def run_ss_claiming_sweep_sync(
    *,
    db_path: Optional[Union[str, Path]] = None,
    optimization_goal: Optional[str] = None,
    anchor_ss_claim_age: Optional[int] = None,
    anchor_spouse_ss_claim_age: Optional[int] = None,
    include_corner_scouts: bool = True,
    dp_precision: str = DP_PRECISION_STANDARD,
    persist: bool = True,
    max_workers: Optional[int] = None,
    max_cells: Optional[int] = None,
    in_process: bool = False,
    profile_overrides: Optional[Mapping[str, Any]] = None,
    resume: bool = True,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Synchronous Social Security Claiming Age Optimization Sweep entrypoint for
    `scripts/build_static_demo.py`, MCP tools, and direct Python callers.
    """
    prepared = prepare_ss_claiming_sweep_execution(
        db_path=db_path,
        optimization_goal=optimization_goal,
        anchor_ss_claim_age=anchor_ss_claim_age,
        anchor_spouse_ss_claim_age=anchor_spouse_ss_claim_age,
        include_corner_scouts=include_corner_scouts,
        dp_precision=dp_precision,
        profile_overrides=profile_overrides,
        resume=resume,
        now_utc=now_utc,
    )
    done_result: Optional[Dict[str, Any]] = None
    for ev_type, ev_payload in iter_ss_claiming_sweep_events(
        prepared,
        persist=persist,
        max_workers=max_workers,
        max_cells=max_cells,
        in_process=in_process,
    ):
        if ev_type == "done":
            done_result = ev_payload
    if done_result is None:
        raise RuntimeError("Social Security claiming sweep terminated without a completion payload.")
    return done_result
