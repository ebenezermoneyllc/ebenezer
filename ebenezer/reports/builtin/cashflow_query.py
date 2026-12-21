"""
Shared SQL-view (`v_cashflow_entries`) query, date-window, account/owner, and transfer helpers
for Ebenezer Money's built-in cash-flow and tax-preparation reports.

Enforces `$0.01` classification parity with `ebenezer.db.cashflow_telemetry` (`accumulate_cash_leg_into`,
`is_debt_interest_leg`, `DEBT_INTEREST_CATEGORIES`, `default_spend_tier_for_category`, and
`normalize_spending_or_system_category`) while resolving all household dates strictly through
`user_today(user_timezone)` and zero deferred inside-function imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ebenezer.config import (
    ACCOUNT_OWNER_JOINT,
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_TYPE_CREDIT_CARD,
    ACCOUNT_TYPE_HSA,
    ACCOUNT_TYPE_LOAN,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TRADITIONAL,
    CASH_ACCOUNT_TYPES,
    DEFAULT_PERSON_1_AGE,
    DEFAULT_USER_TIMEZONE,
    FLOW_GROUP_EARNED_INCOME,
    FLOW_GROUP_RETIREMENT_CONTRIBUTION,
    LIABILITY_ACCOUNT_TYPES,
    RECONCILE_STATUS_SUPERSEDED,
    TAX_SHELTERED_ACCOUNT_TYPES,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_SHARES_IN,
)
from ebenezer.db.cashflow_telemetry import (
    DEBT_INTEREST_CATEGORIES,
    accumulate_cash_leg_into,
    is_debt_interest_leg,
)
from ebenezer.db.categories_and_payees import (
    default_spend_tier_for_category,
    format_category_display_label,
    infer_standard_expense_category_and_tier,
    list_category_rules,
    load_category_rules_map as _load_conn_category_rules_map,
    normalize_spending_or_system_category,
    resolve_category_rule_entry,
)
from ebenezer.db.connection import (
    get_active_user_timezone,
    get_db_connection,
    init_database,
    validate_iso_date,
)
from ebenezer.finance.date_utils import add_years_clamped, user_today, validate_user_timezone
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    normalize_filing_status,
    resolve_effective_has_partner,
    resolve_effective_individual_owner,
)

ACCOUNT_TYPE_LABELS: Dict[str, str] = {
    "checking": "Checking",
    "savings": "Savings",
    "cash": "Cash",
    "taxable": "Taxable Brokerage",
    "traditional": "Traditional IRA / 401(k)",
    "roth": "Roth IRA / 401(k)",
    "hsa": "HSA",
    "credit_card": "Credit Card",
    "loan": "Loan / Mortgage",
    "other_asset": "Other Asset",
}

VALID_OWNER_FILTER_VALUES: Tuple[str, ...] = ("all", "person_1", "person_2", "joint")


@dataclass(frozen=True)
class ReportDateWindow:
    """Resolved `[start_date, end_date]` report date range anchored to `user_today(user_tz)`."""

    resolved_period: str
    start_date: Optional[str]
    end_date: str
    query_end_date: str
    prorate_factor: float
    period_label: str
    today_iso: str
    today_year: int


@dataclass(frozen=True)
class NormalizedCashflowLeg:
    """Single normalized row from `v_cashflow_entries` after debt-interest disambiguation."""

    tx_id: int
    posted_date: str
    account_id: int
    account_name: str
    account_type: str
    account_owner: str
    effective_owner: str
    individual_owner: str
    is_closed: bool
    is_inherited: bool
    is_deductible_mortgage: bool
    is_employer_plan: bool
    tx_type: str
    payee: str
    leg_amount: float
    raw_category: str
    category_key: str
    leg_memo: str
    shares_delta: float
    price_per_share: float
    cost_basis_delta: float
    fee: float
    ticker: str
    is_linked_capex: bool
    is_linked_capex_windfall: bool
    is_capex_excluded_candidate: bool
    has_sibling_loan_transfer: bool
    has_sibling_deductible_mortgage_transfer: bool
    external_retirement_contrib: float


@dataclass(frozen=True)
class HouseholdOwnerContext:
    """Resolved household filing/partner metadata and account dictionary from a read connection."""

    user_timezone: str
    filing_status: str
    has_partner: bool
    person_1_name: str
    person_2_name: str
    person_1_age: int
    person_2_age: int
    person_1_birth_year: int
    person_2_birth_year: Optional[int]
    accounts_by_id: Dict[int, Dict[str, Any]]
    ordered_account_ids: Tuple[int, ...]


def format_account_type_label(account_type: str) -> str:
    clean = str(account_type or "").strip().lower()
    return ACCOUNT_TYPE_LABELS.get(clean, clean.replace("_", " ").title() or "Account")


def format_report_category_label(cat_key: str, display_name: Optional[str] = None) -> str:
    """
    Formats a normalized category key for user-facing report tables, charts, and CSVs,
    mapping system `'capex'` to plain-English `'Big Purchases'` when no custom display name exists.
    """
    if display_name and str(display_name).strip():
        return str(display_name).strip()
    clean = str(cat_key or "").strip().lower()
    if clean == "capex":
        return "Big Purchases"
    return format_category_display_label(cat_key, display_name)


def accumulate_report_cash_leg_into(
    leg: NormalizedCashflowLeg,
    inflows_dict: Dict[str, float],
    cat_outflows_dict: Dict[str, float],
    cat_credits_dict: Dict[str, float],
    *,
    include_capex: bool = False,
    rules_by_cat: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> bool:
    """
    Report-aware wrapper around `accumulate_cash_leg_into`:
      - When `include_capex=False`, skips `leg.is_capex_excluded_candidate` legs identically to
        Overview's normalized run-rate baseline (`compute_overview_sankey`).
      - When `include_capex=True`:
          * Positive windfall inflows linked to `capex_items` with `cost > 0` classify as
            `inflows_dict['other_inflows']` rather than negative-spend expense credits.
          * Outflows (`leg_amount < 0`) and unlinked/rebate credits (`leg_amount > 0`) on
            `category_key == 'capex'` accumulate as spending/refunds under `'capex'` (`'Big Purchases'`).
    """
    if not include_capex and leg.is_capex_excluded_candidate:
        return False
    if leg.tx_type not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
        return False

    if (
        include_capex
        and leg.is_linked_capex_windfall
        and leg.leg_amount > 0.0
    ):
        if leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES:
            inflows_dict["other_inflows"] = inflows_dict.get("other_inflows", 0.0) + leg.leg_amount
        return False

    if include_capex and leg.category_key == "capex":
        if leg.leg_amount < 0.0:
            cat_outflows_dict["capex"] = cat_outflows_dict.get("capex", 0.0) + abs(leg.leg_amount)
            return True
        if leg.leg_amount > 0.0:
            if leg.account_type in TAX_SHELTERED_ACCOUNT_TYPES:
                return False
            cat_credits_dict["capex"] = cat_credits_dict.get("capex", 0.0) + leg.leg_amount
            return True
        return False

    return accumulate_cash_leg_into(
        leg.leg_amount,
        leg.category_key,
        leg.account_type,
        inflows_dict,
        cat_outflows_dict,
        cat_credits_dict,
        rules_by_cat,
    )


def format_owner_display_label(
    owner_key: str,
    ctx: HouseholdOwnerContext,
) -> str:
    clean = str(owner_key or ACCOUNT_OWNER_PERSON_1).strip().lower()
    if clean == ACCOUNT_OWNER_JOINT and ctx.has_partner:
        return "Joint"
    if clean == ACCOUNT_OWNER_PERSON_2 and ctx.has_partner:
        return f"{ctx.person_2_name} (Partner)" if ctx.person_2_name != "Person 2" else "Person 2"
    return ctx.person_1_name or "Person 1"


def _query_cashflow_years_in_conn(conn: sqlite3.Connection) -> Tuple[List[str], int]:
    tz_name = get_active_user_timezone(conn=conn)
    today_dt = user_today(tz_name)
    today_iso = today_dt.isoformat()
    rows = conn.execute(
        """
        SELECT DISTINCT SUBSTR(posted_date, 1, 4) AS yr
        FROM transactions
        WHERE COALESCE(reconcile_status, 'active') != ?
          AND SUBSTR(posted_date, 1, 10) <= ?
        ORDER BY yr DESC
        """,
        (RECONCILE_STATUS_SUPERSEDED, today_iso),
    ).fetchall()
    years = [
        str(r["yr"])
        for r in rows
        if r["yr"] is not None and re.fullmatch(r"\d{4}", str(r["yr"]))
    ]
    return years, today_dt.year


def get_cashflow_available_years(
    db_path: Optional[Union[str, Path]] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
) -> Tuple[List[str], int]:
    """
    Returns `(available_years_desc, current_household_year)` for active register rows up to
    `user_today(user_timezone)` without creating an on-disk SQLite file when uninitialized.
    """
    if conn is not None:
        return _query_cashflow_years_in_conn(conn)
    if db_path is not None:
        p = Path(db_path)
        if not p.is_file() or p.stat().st_size == 0:
            return [], user_today(DEFAULT_USER_TIMEZONE).year
    init_database(db_path=db_path)
    with get_db_connection(db_path=db_path, write=False) as rconn:
        return _query_cashflow_years_in_conn(rconn)


def resolve_report_date_window(
    validated_filters: Mapping[str, Any],
    *,
    user_tz: str,
    default_period: str = "last_12m",
) -> ReportDateWindow:
    """
    Resolves `calendar_year` (`'last_12m'`, `'ytd'`, `'YYYY'`, `'all'`, `'custom'`) and
    `start_date` / `end_date` strictly against `user_today(user_tz)`, clamping `query_end_date`
    to `<= today.isoformat()` so future-dated upcoming rows are never counted as realized activity.
    """
    clean_tz = validate_user_timezone(user_tz or DEFAULT_USER_TIMEZONE)
    today_dt = user_today(clean_tz)
    today_iso = today_dt.isoformat()

    raw_cal = validated_filters.get("calendar_year")
    raw_start = validated_filters.get("start_date")
    raw_end = validated_filters.get("end_date")

    if raw_cal is None or not str(raw_cal).strip():
        if raw_start or raw_end:
            period = "custom"
        else:
            period = str(default_period).strip().lower()
    else:
        period = str(raw_cal).strip().lower()

    if period == "last_12m":
        start_dt = add_years_clamped(today_dt, -1) + timedelta(days=1)
        start_iso: Optional[str] = start_dt.isoformat()
        end_iso = today_iso
        query_end_iso = today_iso
        prorate_factor = 1.0
        period_label = "Last 12 Months"
    elif period == "ytd":
        start_dt = date(today_dt.year, 1, 1)
        start_iso = start_dt.isoformat()
        end_iso = today_iso
        query_end_iso = today_iso
        win_days = max(1, (today_dt - start_dt).days + 1)
        prorate_factor = win_days / 365.25
        period_label = f"{today_dt.year} Year to Date"
    elif re.fullmatch(r"\d{4}", period):
        yr = int(period)
        start_iso = f"{yr:04d}-01-01"
        if yr < today_dt.year:
            end_iso = f"{yr:04d}-12-31"
            query_end_iso = end_iso
            prorate_factor = 1.0
            period_label = f"Calendar Year {yr:04d}"
        elif yr == today_dt.year:
            end_iso = today_iso
            query_end_iso = today_iso
            win_days = max(1, (today_dt - date(yr, 1, 1)).days + 1)
            prorate_factor = win_days / 365.25
            period_label = f"{yr:04d} Year to Date"
        else:
            end_iso = f"{yr:04d}-12-31"
            query_end_iso = today_iso
            prorate_factor = 1.0
            period_label = f"Calendar Year {yr:04d}"
    elif period == "all":
        start_iso = None
        end_iso = today_iso
        query_end_iso = today_iso
        prorate_factor = 1.0
        period_label = "All Years"
    elif period == "custom":
        start_iso = validate_iso_date(str(raw_start), "start_date") if raw_start else None
        end_iso = (
            validate_iso_date(str(raw_end), "end_date")
            if raw_end
            else today_iso
        ) or today_iso
        if start_iso is not None and start_iso > end_iso:
            raise ValueError(f"start_date ({start_iso}) cannot be after end_date ({end_iso}).")
        query_end_iso = min(end_iso, today_iso)
        if start_iso is not None:
            s_dt = date.fromisoformat(start_iso)
            e_dt = date.fromisoformat(query_end_iso if start_iso <= query_end_iso else end_iso)
            win_days = max(1, (e_dt - s_dt).days + 1)
            prorate_factor = win_days / 365.25
            period_label = f"{start_iso} to {end_iso}"
        else:
            prorate_factor = 1.0
            period_label = f"Up to {end_iso}"
    else:
        raise ValueError(f"Unsupported calendar_year filter value: {raw_cal!r}.")

    return ReportDateWindow(
        resolved_period=period,
        start_date=start_iso,
        end_date=end_iso,
        query_end_date=query_end_iso,
        prorate_factor=prorate_factor,
        period_label=period_label,
        today_iso=today_iso,
        today_year=today_dt.year,
    )


def load_household_owner_context(conn: sqlite3.Connection) -> HouseholdOwnerContext:
    """Loads `user_profile` partner/age/timezone rules and all `accounts` from `conn`."""
    user_tz = get_active_user_timezone(conn=conn)
    today_dt = user_today(user_tz)

    prof_row = conn.execute(
        """
        SELECT person_1_name, person_2_name, filing_status, has_partner,
               birth_year, spouse_birth_year
        FROM user_profile
        WHERE id = 1
        """
    ).fetchone()

    if prof_row is not None:
        raw_fs = str(prof_row["filing_status"] or FILING_STATUS_MARRIED_JOINT)
        norm_fs = normalize_filing_status(raw_fs)
        has_partner = resolve_effective_has_partner(norm_fs, bool(prof_row["has_partner"]))
        p1_name = str(prof_row["person_1_name"] or "Person 1").strip() or "Person 1"
        p2_name = str(prof_row["person_2_name"] or "Person 2").strip() or "Person 2"
        p1_by = (
            int(prof_row["birth_year"])
            if prof_row["birth_year"] is not None
            else (today_dt.year - DEFAULT_PERSON_1_AGE)
        )
        p2_by = (
            int(prof_row["spouse_birth_year"])
            if (has_partner and prof_row["spouse_birth_year"] is not None)
            else None
        )
    else:
        norm_fs = FILING_STATUS_MARRIED_JOINT
        has_partner = True
        p1_name = "Person 1"
        p2_name = "Person 2"
        p1_by = today_dt.year - DEFAULT_PERSON_1_AGE
        p2_by = None

    p1_age = max(18, min(120, today_dt.year - p1_by))
    p2_age = (
        max(18, min(120, (today_dt.year - p2_by) if p2_by is not None else p1_age))
        if has_partner
        else p1_age
    )

    acct_rows = conn.execute(
        """
        SELECT id, name, account_type, owner,
               COALESCE(is_closed, 0) AS is_closed,
               COALESCE(is_inherited, 0) AS is_inherited,
               COALESCE(is_employer_plan, 0) AS is_employer_plan,
               COALESCE(is_deductible_mortgage, 0) AS is_deductible_mortgage
        FROM accounts
        ORDER BY id ASC
        """
    ).fetchall()

    accounts_by_id: Dict[int, Dict[str, Any]] = {}
    ordered_ids: List[int] = []
    for ar in acct_rows:
        aid = int(ar["id"])
        name = str(ar["name"] or f"Account {aid}")
        acct_type = str(ar["account_type"] or "").strip().lower()
        raw_owner = str(ar["owner"] or ACCOUNT_OWNER_PERSON_1).strip().lower()
        is_closed = bool(ar["is_closed"])
        eff_owner = (
            ACCOUNT_OWNER_JOINT
            if (has_partner and raw_owner == ACCOUNT_OWNER_JOINT)
            else resolve_effective_individual_owner(raw_owner, has_partner)
        )
        indiv_owner = resolve_effective_individual_owner(raw_owner, has_partner)
        accounts_by_id[aid] = {
            "id": aid,
            "name": name,
            "display_name": f"{name} (Closed)" if is_closed else name,
            "account_type": acct_type,
            "raw_owner": raw_owner,
            "effective_owner": eff_owner,
            "individual_owner": indiv_owner,
            "is_closed": is_closed,
            "is_inherited": bool(ar["is_inherited"]),
            "is_employer_plan": bool(ar["is_employer_plan"]),
            "is_deductible_mortgage": bool(ar["is_deductible_mortgage"]),
        }
        ordered_ids.append(aid)

    return HouseholdOwnerContext(
        user_timezone=user_tz,
        filing_status=norm_fs,
        has_partner=has_partner,
        person_1_name=p1_name,
        person_2_name=p2_name,
        person_1_age=p1_age,
        person_2_age=p2_age,
        person_1_birth_year=p1_by,
        person_2_birth_year=p2_by,
        accounts_by_id=accounts_by_id,
        ordered_account_ids=tuple(ordered_ids),
    )


def resolve_selected_accounts(
    ctx: HouseholdOwnerContext,
    raw_account_ids: Optional[Sequence[int]],
    *,
    owner_filter: str = "all",
) -> Tuple[List[int], List[int]]:
    """
    Validates `raw_account_ids` (defaulting `None` to all open accounts `not is_closed`) and
    returns `(selected_account_ids, owner_filtered_account_ids)`.
    """
    clean_owner = str(owner_filter or "all").strip().lower()
    if clean_owner not in VALID_OWNER_FILTER_VALUES:
        raise ValueError(
            f"Filter 'owner' value {owner_filter!r} must be one of {sorted(VALID_OWNER_FILTER_VALUES)}."
        )

    if raw_account_ids is None:
        selected_ids = [
            aid for aid in ctx.ordered_account_ids if not ctx.accounts_by_id[aid]["is_closed"]
        ]
    else:
        selected_ids = []
        seen: set[int] = set()
        for raw_aid in raw_account_ids:
            aid = int(raw_aid)
            if aid not in ctx.accounts_by_id:
                raise ValueError(f"Account id={aid} does not exist.")
            if aid not in seen:
                seen.add(aid)
                selected_ids.append(aid)

    if clean_owner == "all":
        filtered_ids = list(selected_ids)
    else:
        filtered_ids = [
            aid
            for aid in selected_ids
            if ctx.accounts_by_id[aid]["effective_owner"] == clean_owner
        ]

    return selected_ids, filtered_ids


def load_category_rules_map(
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Loads `category_rules` indexed by canonical normalized `category_key`."""
    rules = list_category_rules(db_path=db_path)
    return {
        normalize_spending_or_system_category(str(r["category_key"]), ""): r
        for r in rules
    }


def detect_excluded_hidden_accounts_warning(
    conn: sqlite3.Connection,
    ctx: HouseholdOwnerContext,
    *,
    selected_account_ids: Sequence[int],
    window: ReportDateWindow,
    owner_filter: str = "all",
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Detects closed accounts omitted from `selected_account_ids` that have active rows in `window`,
    returning `(excluded_hidden_accounts, warning_dict_or_none)` compatible with `tab_reports.js`'s
    one-click `Show & Include Hidden Account(s)` action.
    """
    if window.start_date is not None and window.start_date > window.query_end_date:
        return [], None

    selected_set = {int(a) for a in selected_account_ids}
    clean_owner = str(owner_filter or "all").strip().lower()
    candidate_ids = [
        aid
        for aid in ctx.ordered_account_ids
        if ctx.accounts_by_id[aid]["is_closed"]
        and aid not in selected_set
        and (
            clean_owner == "all"
            or ctx.accounts_by_id[aid]["effective_owner"] == clean_owner
        )
    ]
    if not candidate_ids:
        return [], None

    ph = ",".join("?" for _ in candidate_ids)
    date_clauses = ["COALESCE(t.reconcile_status, 'active') != ?", "SUBSTR(t.posted_date, 1, 10) <= ?"]
    date_params: List[Any] = [RECONCILE_STATUS_SUPERSEDED, window.query_end_date]
    if window.start_date is not None:
        date_clauses.append("SUBSTR(t.posted_date, 1, 10) >= ?")
        date_params.append(window.start_date)
    date_sql = " AND ".join(date_clauses)

    union_params: List[Any] = [
        *candidate_ids,
        *date_params,
        *candidate_ids,
        *date_params,
        *candidate_ids,
        *date_params,
    ]
    rows = conn.execute(
        f"""
        SELECT hidden_aid AS account_id, COUNT(DISTINCT tx_id) AS leg_count
        FROM (
            SELECT t.account_id AS hidden_aid, t.id AS tx_id
            FROM transactions t
            WHERE t.account_id IN ({ph}) AND {date_sql}
            UNION
            SELECT t.transfer_account_id AS hidden_aid, COALESCE(t.transfer_tx_id, t.id) AS tx_id
            FROM transactions t
            WHERE t.transfer_account_id IN ({ph}) AND {date_sql}
            UNION
            SELECT ts.transfer_account_id AS hidden_aid, COALESCE(ts.transfer_tx_id, t.id) AS tx_id
            FROM transaction_splits ts
            JOIN transactions t ON t.id = ts.transaction_id
            WHERE COALESCE(t.is_split, 0) = 1
              AND ts.transfer_account_id IN ({ph})
              AND {date_sql}
        )
        GROUP BY hidden_aid
        ORDER BY hidden_aid ASC
        """,
        union_params,
    ).fetchall()

    excluded: List[Dict[str, Any]] = []
    for hr in rows:
        cnt = int(hr["leg_count"] or 0)
        haid = int(hr["account_id"])
        if cnt <= 0 or haid not in ctx.accounts_by_id:
            continue
        acct = ctx.accounts_by_id[haid]
        excluded.append(
            {
                "account_id": haid,
                "account_name": acct["name"],
                "account_type": acct["account_type"],
                "tx_count": cnt,
            }
        )

    if not excluded:
        return [], None

    n_hidden = len(excluded)
    noun = "hidden account" if n_hidden == 1 else "hidden accounts"
    verb = "is" if n_hidden == 1 else "are"
    pronoun = "it" if n_hidden == 1 else "them"
    summaries = ", ".join(
        f"{item['account_name']} ({item['tx_count']} {'entry' if item['tx_count'] == 1 else 'entries'})"
        for item in excluded
    )
    warning_obj = {
        "severity": "warning",
        "warning_type": "excluded_hidden_accounts",
        "title": "Hidden accounts with activity excluded",
        "account_ids": [item["account_id"] for item in excluded],
        "accounts": excluded,
        "message": (
            f"{n_hidden} {noun} ({summaries}) had register activity in {window.period_label} and {verb} "
            f"currently excluded — check \"Show hidden accounts\" or click below to include {pronoun}."
        ),
    }
    return excluded, warning_obj


def fetch_cashflow_legs(
    conn: sqlite3.Connection,
    ctx: HouseholdOwnerContext,
    *,
    account_ids: Sequence[int],
    window: ReportDateWindow,
    rules_by_cat: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[NormalizedCashflowLeg]:
    """
    Reads `v_cashflow_entries` for `account_ids` within `window`, applying canonical category
    normalization, SQLite `category_rules`-driven external retirement contribution extraction,
    CapEx identification, and debt-interest disambiguation (`interest` outflow on `credit_card` /
    `loan` or split loan payment -> `interest_expense`).
    """
    if not account_ids:
        return []
    if window.start_date is not None and window.start_date > window.query_end_date:
        return []
    eff_rules = rules_by_cat if rules_by_cat is not None else _load_conn_category_rules_map(conn)

    ph = ",".join("?" for _ in account_ids)
    where_clauses = [
        f"account_id IN ({ph})",
        "posted_date <= ?",
    ]
    params: List[Any] = [*[int(a) for a in account_ids], window.query_end_date]
    if window.start_date is not None:
        where_clauses.append("posted_date >= ?")
        params.append(window.start_date)

    windfall_rows = conn.execute(
        """
        SELECT DISTINCT linked_transaction_id
        FROM capex_items
        WHERE linked_transaction_id IS NOT NULL
          AND COALESCE(is_retired, 0) = 0
          AND COALESCE(cost, 0.0) > 0.0
        """
    ).fetchall()
    linked_windfall_tx_ids = {int(wr["linked_transaction_id"]) for wr in windfall_rows}

    raw_rows = conn.execute(
        f"""
        SELECT tx_id, posted_date, account_id, account_name, account_type, account_owner,
               is_closed, is_inherited, is_deductible_mortgage, tx_type, payee,
               leg_amount, leg_category, leg_memo, shares_delta, price_per_share,
               cost_basis_delta, is_linked_capex, is_employer_plan, fee, ticker,
               has_sibling_loan_transfer, has_sibling_deductible_mortgage_transfer
        FROM v_cashflow_entries
        WHERE {' AND '.join(where_clauses)}
        ORDER BY posted_date ASC, tx_id ASC
        """,
        params,
    ).fetchall()

    out: List[NormalizedCashflowLeg] = []
    for r in raw_rows:
        aid = int(r["account_id"])
        acct_info = ctx.accounts_by_id.get(aid)
        acct_type = str(r["account_type"] or "").strip().lower()
        raw_owner = str(r["account_owner"] or ACCOUNT_OWNER_PERSON_1).strip().lower()
        eff_owner = (
            acct_info["effective_owner"]
            if acct_info is not None
            else (
                ACCOUNT_OWNER_JOINT
                if (ctx.has_partner and raw_owner == ACCOUNT_OWNER_JOINT)
                else resolve_effective_individual_owner(raw_owner, ctx.has_partner)
            )
        )
        indiv_owner = (
            acct_info["individual_owner"]
            if acct_info is not None
            else resolve_effective_individual_owner(raw_owner, ctx.has_partner)
        )
        is_closed = bool(r["is_closed"])
        is_inherited = bool(r["is_inherited"])
        is_ded_mort = bool(r["is_deductible_mortgage"])
        is_emp_plan = bool(r["is_employer_plan"])
        tx_t = str(r["tx_type"] or TX_TYPE_CASH_OUT).strip().lower()
        payee_s = str(r["payee"] or "").strip()
        leg_amt = float(r["leg_amount"] or 0.0)
        raw_cat = str(r["leg_category"] or "").strip()
        norm_cat = normalize_spending_or_system_category(raw_cat, "") if raw_cat else ""
        memo_s = str(r["leg_memo"] or "").strip()
        sh_d = float(r["shares_delta"] or 0.0)
        pps = float(r["price_per_share"] or 0.0)
        cb_d = float(r["cost_basis_delta"] or 0.0)
        fee_v = float(r["fee"] or 0.0)
        sym = str(r["ticker"] or "").strip().upper()
        tx_id_int = int(r["tx_id"])
        is_linked_capex = bool(int(r["is_linked_capex"] or 0) == 1)
        is_linked_windfall = is_linked_capex and (tx_id_int in linked_windfall_tx_ids)
        has_sib_loan = bool(int(r["has_sibling_loan_transfer"] or 0) == 1)
        has_sib_mort = bool(int(r["has_sibling_deductible_mortgage_transfer"] or 0) == 1)

        ext_ret_val = 0.0
        norm_fg = str(resolve_category_rule_entry(norm_cat, eff_rules)["flow_group"])
        if (
            not is_inherited
            and acct_type in (ACCOUNT_TYPE_TRADITIONAL, ACCOUNT_TYPE_ROTH, ACCOUNT_TYPE_HSA)
            and norm_fg in (FLOW_GROUP_RETIREMENT_CONTRIBUTION, FLOW_GROUP_EARNED_INCOME)
        ):
            if tx_t == TX_TYPE_CASH_IN and leg_amt > 0.0 and not is_linked_capex:
                ext_ret_val = leg_amt
            elif tx_t == TX_TYPE_SHARES_IN and sh_d > 0.0:
                ext_ret_val = cb_d if cb_d > 0.0 else (sh_d * pps)

        is_capex_cand = bool(is_linked_capex or norm_cat == "capex")
        eff_cat = norm_cat
        if (
            tx_t in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
            and leg_amt < 0.0
            and eff_cat == "interest"
            and (acct_type in (ACCOUNT_TYPE_CREDIT_CARD, ACCOUNT_TYPE_LOAN) or has_sib_loan)
        ):
            eff_cat = "interest_expense"

        out.append(
            NormalizedCashflowLeg(
                tx_id=tx_id_int,
                posted_date=str(r["posted_date"])[:10],
                account_id=aid,
                account_name=acct_info["display_name"] if acct_info is not None else str(r["account_name"] or ""),
                account_type=acct_type,
                account_owner=raw_owner,
                effective_owner=eff_owner,
                individual_owner=indiv_owner,
                is_closed=is_closed,
                is_inherited=is_inherited,
                is_deductible_mortgage=is_ded_mort,
                is_employer_plan=is_emp_plan,
                tx_type=tx_t,
                payee=payee_s,
                leg_amount=leg_amt,
                raw_category=raw_cat,
                category_key=eff_cat,
                leg_memo=memo_s,
                shares_delta=sh_d,
                price_per_share=pps,
                cost_basis_delta=cb_d,
                fee=fee_v,
                ticker=sym,
                is_linked_capex=is_linked_capex,
                is_linked_capex_windfall=is_linked_windfall,
                is_capex_excluded_candidate=is_capex_cand,
                has_sibling_loan_transfer=has_sib_loan,
                has_sibling_deductible_mortgage_transfer=has_sib_mort,
                external_retirement_contrib=ext_ret_val,
            )
        )
    return out


def fetch_loan_payment_transfers(
    conn: sqlite3.Connection,
    ctx: HouseholdOwnerContext,
    *,
    account_ids: Sequence[int],
    window: ReportDateWindow,
) -> List[Dict[str, Any]]:
    """
    Fetches positive principal / P&I transfer legs received on `loan` accounts within `window`,
    excluding `Liability -> Liability` refinance rollovers (`src_type in LIABILITY_ACCOUNT_TYPES`)
    and matching whenever either the destination loan or the source funding account is in
    `account_ids` (so paid-off closed loans funded from open checking accounts are counted once).
    """
    if not account_ids:
        return []
    if window.start_date is not None and window.start_date > window.query_end_date:
        return []

    loan_ids = [
        aid
        for aid, info in ctx.accounts_by_id.items()
        if info["account_type"] == ACCOUNT_TYPE_LOAN
    ]
    if not loan_ids:
        return []

    selected_set = {int(a) for a in account_ids}
    ph = ",".join("?" for _ in loan_ids)
    where_parts = [
        f"t.account_id IN ({ph})",
        "COALESCE(t.reconcile_status, 'active') != ?",
        "t.amount > 0",
        "SUBSTR(t.posted_date, 1, 10) <= ?",
        "(UPPER(TRIM(COALESCE(t.tx_type, ''))) = 'TRANSFER' OR t.transfer_account_id IS NOT NULL OR t.transfer_tx_id IS NOT NULL)",
    ]
    params: List[Any] = [*loan_ids, RECONCILE_STATUS_SUPERSEDED, window.query_end_date]
    if window.start_date is not None:
        where_parts.append("SUBSTR(t.posted_date, 1, 10) >= ?")
        params.append(window.start_date)

    rows = conn.execute(
        f"""
        SELECT t.id, t.account_id, SUBSTR(t.posted_date, 1, 10) AS posted_date,
               t.amount, t.payee, t.transfer_account_id,
               (SELECT t_cp.account_id FROM transactions t_cp WHERE t_cp.id = t.transfer_tx_id) AS cp_account_id
        FROM transactions t
        WHERE {' AND '.join(where_parts)}
        ORDER BY SUBSTR(t.posted_date, 1, 10) ASC, t.id ASC
        """,
        params,
    ).fetchall()

    results: List[Dict[str, Any]] = []
    for r in rows:
        loan_aid = int(r["account_id"])
        src_aid = (
            int(r["transfer_account_id"])
            if r["transfer_account_id"] is not None
            else (int(r["cp_account_id"]) if r["cp_account_id"] is not None else None)
        )
        src_type = ctx.accounts_by_id[src_aid]["account_type"] if (src_aid is not None and src_aid in ctx.accounts_by_id) else ""
        if src_type in LIABILITY_ACCOUNT_TYPES:
            continue
        if loan_aid not in selected_set and (src_aid is None or src_aid not in selected_set):
            continue
        results.append(
            {
                "tx_id": int(r["id"]),
                "loan_account_id": loan_aid,
                "source_account_id": src_aid,
                "posted_date": str(r["posted_date"])[:10],
                "amount": float(r["amount"] or 0.0),
                "payee": str(r["payee"] or "").strip(),
            }
        )
    return results


def fetch_retirement_contribution_transfers(
    conn: sqlite3.Connection,
    ctx: HouseholdOwnerContext,
    *,
    account_ids: Sequence[int],
    window: ReportDateWindow,
) -> List[Dict[str, Any]]:
    """
    Fetches `Checking / Savings / Cash -> non-inherited Traditional / Roth / HSA` contribution
    transfers within `window`, strictly excluding rollovers or conversions from non-cash accounts.
    """
    if not account_ids:
        return []
    if window.start_date is not None and window.start_date > window.query_end_date:
        return []

    selected_set = {int(a) for a in account_ids}
    sheltered_ids = [
        aid
        for aid, info in ctx.accounts_by_id.items()
        if aid in selected_set
        and not info["is_inherited"]
        and info["account_type"] in (ACCOUNT_TYPE_TRADITIONAL, ACCOUNT_TYPE_ROTH, ACCOUNT_TYPE_HSA)
    ]
    if not sheltered_ids:
        return []

    ph = ",".join("?" for _ in sheltered_ids)
    where_parts = [
        f"t.account_id IN ({ph})",
        "COALESCE(t.reconcile_status, 'active') != ?",
        "t.amount > 0",
        "SUBSTR(t.posted_date, 1, 10) <= ?",
        "(UPPER(TRIM(COALESCE(t.tx_type, ''))) = 'TRANSFER' OR t.transfer_account_id IS NOT NULL OR t.transfer_tx_id IS NOT NULL)",
    ]
    params: List[Any] = [*sheltered_ids, RECONCILE_STATUS_SUPERSEDED, window.query_end_date]
    if window.start_date is not None:
        where_parts.append("SUBSTR(t.posted_date, 1, 10) >= ?")
        params.append(window.start_date)

    rows = conn.execute(
        f"""
        SELECT t.id, t.account_id, SUBSTR(t.posted_date, 1, 10) AS posted_date,
               t.amount, t.payee, t.category, t.transfer_account_id,
               (SELECT t_cp.account_id FROM transactions t_cp WHERE t_cp.id = t.transfer_tx_id) AS cp_account_id,
               (SELECT t_cp.category FROM transactions t_cp WHERE t_cp.id = t.transfer_tx_id) AS cp_category
        FROM transactions t
        WHERE {' AND '.join(where_parts)}
        ORDER BY SUBSTR(t.posted_date, 1, 10) ASC, t.id ASC
        """,
        params,
    ).fetchall()

    results: List[Dict[str, Any]] = []
    for r in rows:
        dest_aid = int(r["account_id"])
        src_aid = (
            int(r["transfer_account_id"])
            if r["transfer_account_id"] is not None
            else (int(r["cp_account_id"]) if r["cp_account_id"] is not None else None)
        )
        if src_aid is None or src_aid not in ctx.accounts_by_id:
            continue
        src_info = ctx.accounts_by_id[src_aid]
        if src_info["account_type"] not in CASH_ACCOUNT_TYPES:
            continue
        dest_info = ctx.accounts_by_id[dest_aid]
        dest_cat = normalize_spending_or_system_category(str(r["category"] or ""), "transfer")
        cp_cat = normalize_spending_or_system_category(str(r["cp_category"] or ""), "")
        eff_cat = cp_cat if (dest_cat in ("", "transfer") and cp_cat not in ("", "transfer")) else dest_cat
        results.append(
            {
                "tx_id": int(r["id"]),
                "dest_account_id": dest_aid,
                "dest_account_name": dest_info["display_name"],
                "dest_account_type": dest_info["account_type"],
                "dest_is_employer_plan": bool(dest_info["is_employer_plan"]),
                "individual_owner": dest_info["individual_owner"],
                "source_account_id": src_aid,
                "source_account_name": src_info["display_name"],
                "posted_date": str(r["posted_date"])[:10],
                "amount": float(r["amount"] or 0.0),
                "category_key": eff_cat,
            }
        )
    return results


__all__ = [
    "ACCOUNT_TYPE_LABELS",
    "DEBT_INTEREST_CATEGORIES",
    "HouseholdOwnerContext",
    "NormalizedCashflowLeg",
    "ReportDateWindow",
    "VALID_OWNER_FILTER_VALUES",
    "accumulate_cash_leg_into",
    "accumulate_report_cash_leg_into",
    "default_spend_tier_for_category",
    "detect_excluded_hidden_accounts_warning",
    "fetch_cashflow_legs",
    "fetch_loan_payment_transfers",
    "fetch_retirement_contribution_transfers",
    "format_account_type_label",
    "format_category_display_label",
    "format_owner_display_label",
    "format_report_category_label",
    "get_cashflow_available_years",
    "infer_standard_expense_category_and_tier",
    "is_debt_interest_leg",
    "load_category_rules_map",
    "load_household_owner_context",
    "normalize_spending_or_system_category",
    "resolve_category_rule_entry",
    "resolve_report_date_window",
    "resolve_selected_accounts",
]
