"""
Single Unified CapEx & Major Purchases Engine for Ebenezer Money (Decisions 5 & 5b).
Supports:
  1. True Normalized Annual Run-Rate:
     Amortizes active recurring durable items (abs(Cost) / recurrence_years) while retiring
     expired or one-time historical spikes so trailing 12M transactions never double-count.
  2. Year-by-Year Lumpy CapEx / Cash-Flow Schedule:
     Generates exact calendar-year outlays, windfalls, and cumulative ongoing_annual_spend_delta
     adjustments for multi-decade retirement, Monte Carlo, and statutory tax simulations.
"""

from datetime import date, datetime
import numbers
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_OWNER_PERSON_2,
    CAPEX_FUNDING_QCD,
    CAPEX_FUNDING_STANDARD,
    ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES,
    VALID_CAPEX_FUNDING_SOURCES,
    VALID_CAPEX_OWNERS,
)
from ebenezer.finance.date_utils import add_years_clamped, user_today

VALID_CAPEX_ORIGINS = {"register_linked", "pre_existing_asset", "planned_future"}
AVERAGE_DAYS_PER_MONTH: float = 365.25 / 12.0
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_iso_calendar_date(raw: Any, field_name: str) -> date:
    """Validates a strict ISO `YYYY-MM-DD` calendar date string and returns a `datetime.date`."""
    if not isinstance(raw, str):
        raise ValueError(f"Invalid {field_name} {raw!r}. Expected YYYY-MM-DD.")
    clean = raw.strip()
    if not _ISO_DATE_RE.match(clean):
        raise ValueError(f"Invalid {field_name} '{raw}'. Expected YYYY-MM-DD.")
    try:
        return date.fromisoformat(clean)
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} '{raw}'. Expected YYYY-MM-DD.") from exc


def resolve_default_capex_target_date(
    start_year: int,
    origin_type: str,
    today: Optional[date] = None,
) -> str:
    """Resolves a deterministic ISO `YYYY-MM-DD` date when only integer `start_year` was supplied."""
    ref_today = today if today is not None else user_today()
    yr = int(start_year)
    clean_origin = str(origin_type or "planned_future").strip().lower()
    if clean_origin in ("register_linked", "pre_existing_asset"):
        if yr == ref_today.year:
            return min(ref_today, date(yr, 7, 1)).isoformat()
        return f"{yr:04d}-07-01"
    if yr == ref_today.year and ref_today.month >= 7:
        return f"{yr:04d}-12-31"
    return f"{yr:04d}-07-01"


def resolve_capex_item_dates(
    item: Mapping[str, Any],
    today: Optional[date] = None,
) -> Tuple[date, date]:
    """Resolves `(target_dt, created_dt)` for a CapEx item without masking malformed explicit dates."""
    ref_today = today if today is not None else user_today()
    origin = _require_valid_origin_type(dict(item))
    raw_target = item.get("target_date")
    if raw_target is not None and str(raw_target).strip() != "":
        target_dt = parse_iso_calendar_date(str(raw_target).strip()[:10], "target_date")
    else:
        target_dt = date.fromisoformat(
            resolve_default_capex_target_date(int(item["start_year"]), origin, today=ref_today)
        )

    raw_created = item.get("created_date")
    if raw_created is not None and str(raw_created).strip() != "":
        created_dt = parse_iso_calendar_date(str(raw_created).strip()[:10], "created_date")
    else:
        upd_str = str(item.get("updated_at") or "").strip()[:10]
        upd_dt: Optional[date] = None
        if upd_str and _ISO_DATE_RE.match(upd_str):
            try:
                upd_dt = date.fromisoformat(upd_str)
            except ValueError:
                upd_dt = None
        if origin == "planned_future":
            cand_dt = upd_dt if upd_dt is not None else ref_today
            created_dt = min(cand_dt, target_dt)
        else:
            created_dt = upd_dt if upd_dt is not None else target_dt
    return target_dt, created_dt


def _require_valid_origin_type(item: Dict[str, Any]) -> str:
    """Validates and returns canonical `origin_type`, raising `ValueError` if missing or invalid."""
    if "origin_type" not in item or item["origin_type"] is None:
        raise ValueError("CapEx item is missing required 'origin_type'.")
    origin = str(item["origin_type"]).strip()
    if origin not in VALID_CAPEX_ORIGINS:
        raise ValueError(
            f"Invalid CapEx origin_type '{origin}'. Expected one of {sorted(VALID_CAPEX_ORIGINS)}."
        )
    return origin


def normalize_capex_funding_source(raw: Any, *, allow_default: bool = True) -> str:
    """Validates and normalizes a CapEx `funding_source` ('standard' | 'qcd')."""
    if raw is None:
        if allow_default:
            return CAPEX_FUNDING_STANDARD
        raise ValueError(
            f"Invalid funding_source {raw!r}. Expected one of {sorted(VALID_CAPEX_FUNDING_SOURCES)}."
        )
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(
            f"Invalid funding_source {raw!r}. Expected one of {sorted(VALID_CAPEX_FUNDING_SOURCES)}."
        )
    clean = raw.strip().lower()
    if clean not in VALID_CAPEX_FUNDING_SOURCES:
        raise ValueError(
            f"Invalid funding_source '{raw}'. Expected one of {sorted(VALID_CAPEX_FUNDING_SOURCES)}."
        )
    return clean


def normalize_capex_owner(raw: Any, *, allow_default: bool = True) -> str:
    """Validates and normalizes a CapEx `owner` ('person_1' | 'person_2')."""
    if raw is None:
        if allow_default:
            return ACCOUNT_OWNER_PERSON_1
        raise ValueError(
            f"Invalid capex owner {raw!r}. Expected one of {sorted(VALID_CAPEX_OWNERS)}."
        )
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(
            f"Invalid capex owner {raw!r}. Expected one of {sorted(VALID_CAPEX_OWNERS)}."
        )
    clean = raw.strip().lower()
    if clean not in VALID_CAPEX_OWNERS:
        raise ValueError(
            f"Invalid capex owner '{raw}'. Expected one of {sorted(VALID_CAPEX_OWNERS)}."
        )
    return clean


def _resolve_funding_and_owner(item: Dict[str, Any]) -> Tuple[str, str]:
    """Resolves and validates `funding_source` ('standard' | 'qcd') and `owner` ('person_1' | 'person_2')."""
    fs = normalize_capex_funding_source(item.get("funding_source"), allow_default=True)
    ow = normalize_capex_owner(item.get("owner"), allow_default=True)
    return fs, ow


def is_capex_item_active_for_run_rate(
    item: Dict[str, Any],
    current_year: Optional[int] = None,
) -> bool:
    """
    Determines whether a CapEx item contributes to the current True Normalized Annual Run-Rate.
    - Retired items (is_retired == True) or one-time items (recurrence_years <= 0) do not
      contribute recurring amortization to the run-rate.
    - Repeating items with `max_cycles is None` repeat indefinitely through `end_year` / plan horizon,
      matching `build_lumpy_capex_schedule` and `_compute_item_sinking_fund_raw`.
    - Items whose `end_year` or legacy integer `max_cycles` leaves zero future replacement cycles at or
      after `current_year` are excluded from the run-rate.
    """
    origin = _require_valid_origin_type(item)
    funding_src, _ = _resolve_funding_and_owner(item)
    if current_year is None:
        current_year = user_today().year

    if bool(item.get("is_retired", False)) or funding_src == CAPEX_FUNDING_QCD:
        return False

    recurrence_years = int(item.get("recurrence_years", 0))
    if recurrence_years <= 0:
        return False

    start_year = int(item["start_year"])
    first_outlay_yr = (
        start_year + recurrence_years
        if origin in ("register_linked", "pre_existing_asset")
        else start_year
    )

    raw_mc = item.get("max_cycles")
    mc: Optional[int] = (
        int(raw_mc)
        if raw_mc is not None and str(raw_mc).strip() != ""
        else None
    )
    if mc is not None:
        if mc < 1:
            return False
        last_mc_year = first_outlay_yr + (mc - 1) * recurrence_years
        if last_mc_year < current_year:
            return False

    end_year = item.get("end_year")
    if end_year is not None:
        end_yr = int(end_year)
        if end_yr < current_year or end_yr < first_outlay_yr:
            return False
        k_max = (end_yr - first_outlay_yr) // recurrence_years
        if mc is not None:
            k_max = min(k_max, mc - 1)
        if first_outlay_yr + k_max * recurrence_years < current_year:
            return False

    return True


def calculate_normalized_run_rate(
    core_annual_spend: float,
    essential_spend: float,
    discretionary_spend: float,
    capex_items: List[Dict[str, Any]],
    current_year: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Computes the True Normalized Annual Run-Rate combining core ordinary spend,
    active durable CapEx amortization (Cost / Lifespan_Yrs), and active ongoing deltas.
    """
    if current_year is None:
        current_year = user_today().year

    amortized_capex_annual = 0.0
    active_ongoing_delta = 0.0
    item_breakdown: List[Dict[str, Any]] = []

    for item in capex_items:
        origin = _require_valid_origin_type(item)
        funding_src, item_owner = _resolve_funding_and_owner(item)
        cost = float(item["cost"])
        rec_yrs = int(item.get("recurrence_years", 0))
        start_yr = int(item["start_year"])
        end_yr = item.get("end_year")
        ongoing_delta = float(item.get("ongoing_annual_spend_delta", 0.0))
        retired = bool(item.get("is_retired", False))

        active_amort = is_capex_item_active_for_run_rate(item, current_year=current_year)
        annual_amort = (abs(cost) / float(rec_yrs)) if (active_amort and rec_yrs > 0 and cost < 0) else 0.0
        amortized_capex_annual += annual_amort

        # Ongoing delta applies if the item has already started and is not retired/ended
        delta_active = (
            not retired
            and start_yr <= current_year
            and (end_yr is None or int(end_yr) >= current_year)
        )
        applied_delta = ongoing_delta if delta_active else 0.0
        active_ongoing_delta += applied_delta

        item_breakdown.append(
            {
                "id": item.get("id"),
                "name": item["name"],
                "origin_type": origin,
                "funding_source": funding_src,
                "owner": item_owner,
                "cost": cost,
                "start_year": start_yr,
                "recurrence_years": rec_yrs,
                "end_year": int(end_yr) if end_yr is not None else None,
                "max_cycles": int(item["max_cycles"]) if item.get("max_cycles") is not None else None,
                "is_retired": retired,
                "linked_transaction_id": item.get("linked_transaction_id"),
                "is_active_amortization": active_amort,
                "annual_amortized_cost": round(annual_amort, 2),
                "ongoing_annual_spend_delta": ongoing_delta,
                "applied_ongoing_delta": round(applied_delta, 2),
            }
        )

    normalized_run_rate = max(
        0.0, float(core_annual_spend) + amortized_capex_annual + active_ongoing_delta
    )
    return {
        "current_year": current_year,
        "core_annual_spend": round(float(core_annual_spend), 2),
        "essential_spend": round(float(essential_spend), 2),
        "discretionary_spend": round(float(discretionary_spend), 2),
        "amortized_capex_annual": round(amortized_capex_annual, 2),
        "active_ongoing_spend_delta": round(active_ongoing_delta, 2),
        "true_normalized_annual_run_rate": round(normalized_run_rate, 2),
        "capex_breakdown": item_breakdown,
    }


def build_lumpy_capex_schedule(
    capex_items: List[Dict[str, Any]],
    start_year: int,
    horizon_years: int,
    current_age: int,
) -> List[Dict[str, Any]]:
    """
    Generates a year-by-year Lumpy CapEx & Cash-Flow Schedule across [start_year .. start_year + horizon_years - 1].
    Each entry contains:
      - year: Calendar year
      - age: User age in that year
      - capex_outflow: Positive dollar outflow from durable replacements / major purchases in that year
      - windfall_inflow: Positive dollar inflow from planned windfalls/downsizing in that year
      - net_cash_flow: windfall_inflow - capex_outflow (negative for net outlay, positive for net windfall)
      - ongoing_spend_delta: Net ongoing annual lifestyle spend adjustment active in that year
      - events: List of item names triggering in that year
    """
    if horizon_years <= 0:
        raise ValueError("horizon_years must be positive")

    # Intentional simplification (<1% impact): forward CapEx outlays and ongoing_annual_spend_delta
    # bucket at full calendar-year resolution rather than intra-year target_date month pro-rating
    # (< 0.5% on multi-decade terminal wealth).
    schedule: List[Dict[str, Any]] = []

    for offset in range(horizon_years):
        yr = start_year + offset
        age = current_age + offset
        capex_outflow = 0.0
        windfall_inflow = 0.0
        qcd_outflow_p1 = 0.0
        qcd_outflow_p2 = 0.0
        ongoing_delta_sum = 0.0
        events: List[str] = []
        qcd_events: List[str] = []
        event_items: List[Dict[str, Any]] = []

        for item in capex_items:
            origin = _require_valid_origin_type(item)
            funding_src, item_owner = _resolve_funding_and_owner(item)
            if bool(item.get("is_retired", False)):
                continue

            cost = float(item["cost"])
            item_start = int(item["start_year"])
            rec_yrs = int(item.get("recurrence_years", 0))
            end_yr = item.get("end_year")
            max_cycles = item.get("max_cycles")
            ongoing_delta = float(item.get("ongoing_annual_spend_delta", 0.0))
            linked_tx_id = item.get("linked_transaction_id")
            has_valid_max_cycles = max_cycles is None or int(max_cycles) >= 1

            # Determine effective first trigger year (`P0-09`): unpaid due/overdue `planned_future`
            # items (`linked_transaction_id is None and item_start < start_year`) roll into
            # `start_year`, whereas `register_linked` / `pre_existing_asset` items step strictly on
            # their physical `(yr - item_start) % rec_yrs == 0` replacement schedule (`yr > item_start`).
            effective_trigger_year = item_start
            triggers_this_year = False
            if rec_yrs <= 0:
                if origin == "planned_future":
                    if item_start >= start_year:
                        if has_valid_max_cycles and (end_yr is None or yr <= int(end_yr)) and yr == item_start:
                            triggers_this_year = True
                    elif linked_tx_id is None and has_valid_max_cycles and (end_yr is None or item_start <= int(end_yr)):
                        effective_trigger_year = start_year
                        if yr == start_year:
                            triggers_this_year = True
            else:
                if origin in ("register_linked", "pre_existing_asset"):
                    if (
                        yr > item_start
                        and (yr - item_start) % rec_yrs == 0
                        and (end_yr is None or yr <= int(end_yr))
                    ):
                        cycle_k = (yr - item_start) // rec_yrs
                        if has_valid_max_cycles and (max_cycles is None or cycle_k <= int(max_cycles)):
                            triggers_this_year = True
                else:
                    if item_start < start_year and linked_tx_id is None:
                        effective_trigger_year = start_year
                        if (
                            has_valid_max_cycles
                            and (end_yr is None or item_start <= int(end_yr))
                            and yr >= start_year
                            and (yr - start_year) % rec_yrs == 0
                            and (yr == start_year or end_yr is None or yr <= int(end_yr))
                        ):
                            cycle_k = (yr - start_year) // rec_yrs + 1
                            if max_cycles is None or cycle_k <= int(max_cycles):
                                triggers_this_year = True
                    elif (
                        yr >= item_start
                        and (yr - item_start) % rec_yrs == 0
                        and (end_yr is None or yr <= int(end_yr))
                    ):
                        cycle_k = (yr - item_start) // rec_yrs + 1
                        if has_valid_max_cycles and (max_cycles is None or cycle_k <= int(max_cycles)):
                            triggers_this_year = True

            # Ongoing annual spend delta starts at `effective_trigger_year` (never before an unpaid
            # overdue `planned_future` item triggers) and respects `end_yr` for future years.
            if (
                ongoing_delta != 0.0
                and yr >= effective_trigger_year
                and (end_yr is None or yr <= int(end_yr) or (yr == start_year and effective_trigger_year == start_year and item_start <= int(end_yr)))
            ):
                ongoing_delta_sum += ongoing_delta

            if triggers_this_year:
                if funding_src == CAPEX_FUNDING_QCD:
                    qcd_amt = abs(cost)
                    if qcd_amt > 0.0:
                        if item_owner == ACCOUNT_OWNER_PERSON_2:
                            qcd_outflow_p2 += qcd_amt
                        else:
                            qcd_outflow_p1 += qcd_amt
                        qcd_lbl = f"{item['name']} (QCD -${qcd_amt:,.0f})"
                        qcd_events.append(qcd_lbl)
                        events.append(qcd_lbl)
                        event_items.append(
                            {
                                "name": str(item["name"]),
                                "cost": -qcd_amt,
                                "funding_source": CAPEX_FUNDING_QCD,
                                "owner": item_owner,
                            }
                        )
                elif cost < 0:
                    capex_outflow += abs(cost)
                    events.append(f"{item['name']} (-${abs(cost):,.0f})")
                    event_items.append(
                        {
                            "name": str(item["name"]),
                            "cost": cost,
                            "funding_source": CAPEX_FUNDING_STANDARD,
                            "owner": item_owner,
                        }
                    )
                elif cost > 0:
                    windfall_inflow += cost
                    events.append(f"{item['name']} (+${cost:,.0f})")
                    event_items.append(
                        {
                            "name": str(item["name"]),
                            "cost": cost,
                            "funding_source": CAPEX_FUNDING_STANDARD,
                            "owner": item_owner,
                        }
                    )

        net_cf = windfall_inflow - capex_outflow
        qcd_total = qcd_outflow_p1 + qcd_outflow_p2
        schedule.append(
            {
                "year": yr,
                "age": age,
                "capex_outflow": round(capex_outflow, 2),
                "windfall_inflow": round(windfall_inflow, 2),
                "net_cash_flow": round(net_cf, 2),
                "qcd_outflow": round(qcd_total, 2),
                "qcd_outflow_p1": round(qcd_outflow_p1, 2),
                "qcd_outflow_p2": round(qcd_outflow_p2, 2),
                "ongoing_spend_delta": round(ongoing_delta_sum, 2),
                "events": events,
                "qcd_events": qcd_events,
                "event_items": event_items,
            }
        )

    return schedule


def _resolve_as_of_date(
    as_of_date: Optional[Union[str, date]],
    user_timezone: Optional[str] = None,
) -> date:
    if as_of_date is None:
        return user_today(user_timezone)
    if isinstance(as_of_date, datetime):
        return user_today(user_timezone, as_of_date)
    if isinstance(as_of_date, date):
        return as_of_date
    clean = str(as_of_date).strip()
    if not clean:
        return user_today(user_timezone)
    return parse_iso_calendar_date(clean[:10], "as_of_date")


def _compute_item_sinking_fund_raw(
    item: Mapping[str, Any],
    *,
    accounts_by_id: Optional[Mapping[int, Mapping[str, Any]]] = None,
    ref_today: date,
) -> Tuple[Dict[str, Any], float, bool]:
    origin = _require_valid_origin_type(dict(item))
    funding_src, _ = _resolve_funding_and_owner(dict(item))
    cost = float(item["cost"])
    rec_yrs = int(item.get("recurrence_years", 0) or 0)
    raw_end_yr = item.get("end_year")
    end_yr = int(raw_end_yr) if raw_end_yr is not None and str(raw_end_yr).strip() != "" else None
    raw_mc = item.get("max_cycles")
    max_cycles = (
        int(raw_mc)
        if raw_mc is not None and str(raw_mc).strip() != ""
        else None
    )
    retired = bool(item.get("is_retired", False))
    target_dt, created_dt = resolve_capex_item_dates(item, today=ref_today)

    raw_faid = item.get("funding_account_id")
    faid: Optional[int] = None
    if (
        funding_src != CAPEX_FUNDING_QCD
        and raw_faid is not None
        and not isinstance(raw_faid, bool)
        and str(raw_faid).strip() != ""
    ):
        if isinstance(raw_faid, numbers.Integral):
            cand_id = int(raw_faid)
        else:
            cand_id = int(str(raw_faid).strip())
        if cand_id > 0:
            faid = cand_id

    acct = accounts_by_id.get(faid) if (faid is not None and accounts_by_id is not None) else None
    funding_account_name = str(acct["name"]) if acct is not None and acct.get("name") else None
    acct_is_open_eligible = bool(
        acct is not None
        and not bool(acct.get("is_closed", False))
        and not bool(acct.get("is_inherited", False))
        and str(acct.get("account_type") or "").strip().lower()
        in ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES
    )

    accrued_reserve = 0.0
    raw_daily_pace = 0.0
    next_due_date: Optional[str] = None
    days_until_due: Optional[int] = None
    saving_progress_pct = 0.0
    is_due_or_overdue = False

    if not retired and funding_src == CAPEX_FUNDING_STANDARD and cost < 0.0:
        abs_cost = abs(cost)
        if origin == "planned_future":
            if (max_cycles is None or max_cycles >= 1) and (
                end_yr is None or target_dt.year <= end_yr
            ):
                next_due_date = target_dt.isoformat()
                days_until_due = (target_dt - ref_today).days
                if ref_today >= target_dt:
                    accrued_reserve = round(abs_cost, 2)
                    raw_daily_pace = 0.0
                    saving_progress_pct = 100.0
                    is_due_or_overdue = True
                elif created_dt >= target_dt:
                    accrued_reserve = round(abs_cost, 2)
                    raw_daily_pace = 0.0
                    saving_progress_pct = 100.0
                else:
                    total_days = max(1, (target_dt - created_dt).days)
                    elapsed_days = max(0, (ref_today - created_dt).days)
                    progress = min(1.0, max(0.0, elapsed_days / float(total_days)))
                    accrued_reserve = round(abs_cost * progress, 2)
                    raw_daily_pace = abs_cost / float(total_days)
                    saving_progress_pct = round(progress * 100.0, 1)
        elif rec_yrs > 0:
            cycle_start = target_dt
            cycle_due = add_years_clamped(target_dt, rec_yrs)
            expired = (
                (max_cycles is not None and max_cycles < 1)
                or (end_yr is not None and cycle_due.year > end_yr)
            )
            if not expired:
                next_due_date = cycle_due.isoformat()
                days_until_due = (cycle_due - ref_today).days
                if ref_today >= cycle_due:
                    accrued_reserve = round(abs_cost, 2)
                    raw_daily_pace = 0.0
                    saving_progress_pct = 100.0
                    is_due_or_overdue = True
                else:
                    total_days = max(1, (cycle_due - cycle_start).days)
                    elapsed_days = max(0, (ref_today - cycle_start).days)
                    progress = min(1.0, max(0.0, elapsed_days / float(total_days)))
                    accrued_reserve = round(abs_cost * progress, 2)
                    raw_daily_pace = abs_cost / float(total_days)
                    saving_progress_pct = round(progress * 100.0, 1)

    enrichment = {
        "target_date": target_dt.isoformat(),
        "created_date": created_dt.isoformat(),
        "funding_account_id": faid,
        "funding_account_name": funding_account_name,
        "next_due_date": next_due_date,
        "days_until_due": days_until_due,
        "accrued_reserve": accrued_reserve,
        "daily_saving_pace": round(raw_daily_pace, 2),
        "monthly_saving_pace": round(raw_daily_pace * AVERAGE_DAYS_PER_MONTH, 2),
        "saving_progress_pct": saving_progress_pct,
        "is_due_or_overdue": is_due_or_overdue,
    }
    return enrichment, raw_daily_pace, acct_is_open_eligible


def evaluate_capex_item_sinking_fund(
    item: Mapping[str, Any],
    *,
    accounts_by_id: Optional[Mapping[int, Mapping[str, Any]]] = None,
    as_of_date: Optional[Union[str, date]] = None,
) -> Dict[str, Any]:
    """Computes pro-rata accrued reserve, daily/monthly saving pace, and due status for one Big Purchase."""
    ref_today = _resolve_as_of_date(as_of_date)
    enrichment, _, _ = _compute_item_sinking_fund_raw(
        item, accounts_by_id=accounts_by_id, ref_today=ref_today
    )
    return enrichment


def compute_capex_sinking_fund_telemetry(
    capex_items: List[Dict[str, Any]],
    accounts: List[Dict[str, Any]],
    as_of_date: Optional[Union[str, date]] = None,
) -> Dict[str, Any]:
    """
    Enriches all `capex_items` with pro-rata sinking-fund accrual & saving pace and aggregates
    per-account deferred-expense totals (`capex_reserved_dollars`, `balance_after_capex`, pace, due items).
    """
    ref_today = _resolve_as_of_date(as_of_date)
    accounts_by_id: Dict[int, Mapping[str, Any]] = {
        int(a["id"]): a for a in accounts if a.get("id") is not None
    }

    per_acct_accum: Dict[int, Dict[str, Any]] = {
        aid: {
            "capex_item_count": 0,
            "capex_reserved_dollars": 0.0,
            "raw_daily_pace": 0.0,
            "capex_nearest_days_until_due": None,
            "due_capex_count": 0,
        }
        for aid in accounts_by_id
    }

    enriched_items: List[Dict[str, Any]] = []
    due_capex_items: List[Dict[str, Any]] = []
    total_reserved = 0.0
    total_raw_daily_pace = 0.0

    for raw_item in capex_items:
        enrichment, raw_daily, acct_eligible = _compute_item_sinking_fund_raw(
            raw_item, accounts_by_id=accounts_by_id, ref_today=ref_today
        )
        merged = {**raw_item, **enrichment}
        enriched_items.append(merged)

        is_active_obligation = bool(
            enrichment["accrued_reserve"] > 0.0
            or raw_daily > 0.0
            or enrichment["is_due_or_overdue"]
        )
        if is_active_obligation:
            total_reserved += float(enrichment["accrued_reserve"])
            total_raw_daily_pace += raw_daily

        if enrichment["is_due_or_overdue"]:
            due_capex_items.append(
                {
                    "id": merged.get("id"),
                    "name": str(merged["name"]),
                    "cost": float(merged["cost"]),
                    "target_date": enrichment["next_due_date"] or enrichment["target_date"],
                    "next_due_date": enrichment["next_due_date"],
                    "origin_target_date": enrichment["target_date"],
                    "days_until_due": enrichment["days_until_due"],
                    "recurrence_years": int(merged.get("recurrence_years", 0) or 0),
                    "funding_account_id": enrichment["funding_account_id"],
                    "funding_account_name": enrichment["funding_account_name"],
                    "version": int(merged.get("version", 1) or 1),
                }
            )

        faid = enrichment["funding_account_id"]
        if faid is not None and acct_eligible and faid in per_acct_accum and is_active_obligation:
            bucket = per_acct_accum[faid]
            bucket["capex_item_count"] += 1
            bucket["capex_reserved_dollars"] += float(enrichment["accrued_reserve"])
            bucket["raw_daily_pace"] += raw_daily
            d_until = enrichment["days_until_due"]
            if d_until is not None:
                prev_min = bucket["capex_nearest_days_until_due"]
                if prev_min is None or int(d_until) < int(prev_min):
                    bucket["capex_nearest_days_until_due"] = int(d_until)
            if enrichment["is_due_or_overdue"]:
                bucket["due_capex_count"] += 1

    by_account_id: Dict[int, Dict[str, Any]] = {}
    for aid, acct in accounts_by_id.items():
        acc = per_acct_accum[aid]
        reserved_amt = round(float(acc["capex_reserved_dollars"]), 2)
        daily_pace = round(float(acc["raw_daily_pace"]), 2)
        monthly_pace = round(float(acc["raw_daily_pace"]) * AVERAGE_DAYS_PER_MONTH, 2)
        tot_bal = float(acct.get("total_balance", 0.0) or 0.0)
        end_bal = float(acct.get("ending_total_balance", tot_bal) or 0.0)
        by_account_id[aid] = {
            "capex_item_count": int(acc["capex_item_count"]),
            "capex_reserved_dollars": reserved_amt,
            "capex_daily_pace_dollars": daily_pace,
            "capex_monthly_pace_dollars": monthly_pace,
            "capex_nearest_days_until_due": acc["capex_nearest_days_until_due"],
            "due_capex_count": int(acc["due_capex_count"]),
            "balance_after_capex": round(tot_bal - reserved_amt, 2),
            "ending_balance_after_capex": round(end_bal - reserved_amt, 2),
        }

    return {
        "as_of_date": ref_today.isoformat(),
        "items": enriched_items,
        "due_capex_items": due_capex_items,
        "total_reserved_dollars": round(total_reserved, 2),
        "total_daily_pace_dollars": round(total_raw_daily_pace, 2),
        "total_monthly_pace_dollars": round(total_raw_daily_pace * AVERAGE_DAYS_PER_MONTH, 2),
        "by_account_id": by_account_id,
    }

