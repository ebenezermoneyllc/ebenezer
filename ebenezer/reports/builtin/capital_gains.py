"""
Built-in Starter Report: Capital Gains & Realized Cost Basis (`capital_gains`).

Replays active security register entries chronologically from Day 0 per `(account_id, ticker)`
using 64-bit Python floating-point lot accounting across FIFO, Specific-ID simulation (LIFO per
IRS Treas. Reg. §1.1012-1), and Average Cost (matching `compute_account_ledgers()`), with exact
IRS §1222(3) holding-period classification and explicit flagging of Day-0 opening lots and
un-costed `shares_in` acquisitions without silent `$0` cost-basis fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ebenezer.config import (
    ACCOUNT_TYPE_TAXABLE,
    INVESTMENT_ACCOUNT_TYPES,
    RECONCILE_STATUS_SUPERSEDED,
    TX_TYPE_BUY,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
)
from ebenezer.db.accounts_and_portfolios import compute_share_acquisition_cost_basis
from ebenezer.db.connection import get_active_user_timezone, get_db_connection
from ebenezer.finance.date_utils import add_years_clamped, user_today
from ebenezer.reports.contract import (
    ReportChartSeriesSpec,
    ReportChartSpec,
    ReportColumnSpec,
    ReportDefinition,
    ReportFilterSpec,
)

COST_BASIS_METHOD_FIFO = "fifo"
COST_BASIS_METHOD_LIFO = "specific_id_lifo"
COST_BASIS_METHOD_AVG = "average_cost"
VALID_COST_BASIS_METHODS: Tuple[str, ...] = (
    COST_BASIS_METHOD_FIFO,
    COST_BASIS_METHOD_LIFO,
    COST_BASIS_METHOD_AVG,
)

CAPITAL_GAINS_NOTICE = (
    "Informational register estimate only — not tax-filing advice. Figures reflect active "
    "security sales recorded in your account register and do not automatically adjust historical "
    "cost basis for IRC §1091 wash sales (see the 30-day wash-sale overlap indicator on Portfolios). "
    "Specific-ID (LIFO) simulates newest-first lot selection per IRS Treas. Reg. §1.1012-1."
)

_BASIS_STATUS_LABELS: Dict[str, str] = {
    "verified": "Verified",
    "missing_opening_basis": "Missing Day-0 Opening Basis",
    "missing_shares_in_basis": "Missing shares_in Basis",
    "missing_acquisition_basis": "Missing Acquisition Basis",
    "missing_acquisition_lot": "Unmatched Shortfall",
}

_BASIS_STATUS_DETAILS: Dict[str, str] = {
    "missing_opening_basis": "Day-0 opening shares lack stored cost basis",
    "missing_shares_in_basis": "Un-costed shares_in row lacks cost basis",
    "missing_acquisition_basis": "Acquisition row is missing cost basis",
    "missing_acquisition_lot": "Sold shares exceed recorded share acquisitions",
}


@dataclass
class _TaxLot:
    acq_date: str
    shares: float
    total_basis: float
    is_opening_lot: bool
    is_missing_basis: bool
    missing_reason: str
    source_tx_id: int
    source_tx_type: str


@dataclass
class _AverageCostPool:
    shares: float = 0.0
    known_basis: float = 0.0
    unknown_basis_shares: float = 0.0
    missing_reasons: Set[str] = field(default_factory=set)


@dataclass
class _BucketAccumulator:
    label: str
    group_type: str
    group_key: str
    tx_count: int = 0
    verified_count: int = 0
    missing_basis_count: int = 0
    verified_basis: float = 0.0
    verified_proceeds: float = 0.0
    missing_proceeds: float = 0.0

    def add_verified(self, *, proceeds: float, basis: float) -> None:
        self.tx_count += 1
        self.verified_count += 1
        self.verified_proceeds += proceeds
        self.verified_basis += basis

    def add_missing(self, *, proceeds: float) -> None:
        self.tx_count += 1
        self.missing_basis_count += 1
        self.missing_proceeds += proceeds

    def to_dict(self) -> Dict[str, Any]:
        all_proceeds = self.verified_proceeds + self.missing_proceeds
        has_verified = self.verified_count > 0
        price_paid: Optional[float] = round(self.verified_basis, 2) if has_verified else None
        gain_loss: Optional[float] = (
            round(self.verified_proceeds - self.verified_basis, 2) if has_verified else None
        )
        return {
            "group_type": self.group_type,
            "group_key": self.group_key,
            "label": self.label,
            "tx_count": self.tx_count,
            "verified_count": self.verified_count,
            "missing_basis_count": self.missing_basis_count,
            "price_paid": price_paid,
            "price_sold": round(all_proceeds, 2),
            "verified_price_sold": round(self.verified_proceeds, 2),
            "missing_basis_proceeds": round(self.missing_proceeds, 2),
            "gain_loss": gain_loss,
        }


def is_long_term_holding(acq_date_iso: str, sell_date_iso: str) -> bool:
    """
    Exact IRS §1222(3) 1-year holding period rule:
      - Held more than 1 year (`sell_date > anniversary`) -> Long-Term (`True`).
      - Held 1 year or less (`sell_date <= anniversary`) -> Short-Term (`False`).
      - Feb 29 acquisitions reach their 1-year anniversary on Feb 28 of the following year,
        becoming Long-Term starting March 1 (`sell_date > YYYY-02-28`).
    """
    acq_d = date.fromisoformat(acq_date_iso)
    sell_d = date.fromisoformat(sell_date_iso)
    anniversary = add_years_clamped(acq_d, 1)
    return sell_d > anniversary


def _resolve_missing_status(reasons: Set[str]) -> str:
    if "opening" in reasons:
        return "missing_opening_basis"
    if "shares_in" in reasons:
        return "missing_shares_in_basis"
    if "acquisition" in reasons:
        return "missing_acquisition_basis"
    return "missing_acquisition_lot"


def _format_acq_dates_label(acq_dates: Sequence[str]) -> str:
    clean = sorted({dt for dt in acq_dates if dt})
    if not clean:
        return "—"
    if len(clean) == 1:
        return clean[0]
    return f"Multiple ({clean[0]}..{clean[-1]})"


def _format_holding_label(st_shares: float, lt_shares: float, has_shortfall: bool) -> str:
    if st_shares > 1e-9 and lt_shares > 1e-9:
        return "Mixed (ST + LT)"
    if lt_shares > 1e-9:
        return "Long-Term"
    if st_shares > 1e-9:
        return "Short-Term"
    if has_shortfall:
        return "Unknown"
    return "Short-Term"


def get_capital_gains_available_years(
    db_path: Optional[Path] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
) -> Tuple[List[str], int]:
    """
    Returns `(sorted_years_desc, current_user_year)` for active security `sell` rows across all
    investment accounts, using `user_today(user_timezone)` for the household calendar year.
    """
    own_conn = conn is None
    if own_conn:
        with get_db_connection(db_path=db_path, write=False) as ro_conn:
            return get_capital_gains_available_years(db_path=db_path, conn=ro_conn)

    assert conn is not None
    user_tz = get_active_user_timezone(conn=conn)
    today_year = int(user_today(user_tz).year)
    inv_placeholders = ",".join("?" for _ in INVESTMENT_ACCOUNT_TYPES)
    rows = conn.execute(
        f"""
        SELECT DISTINCT substr(t.posted_date, 1, 4) AS yr
        FROM transactions t
        JOIN accounts a ON a.id = t.account_id
        WHERE a.account_type IN ({inv_placeholders})
          AND t.tx_type = ?
          AND COALESCE(t.reconcile_status, 'active') != ?
          AND t.shares_delta < -1e-9
          AND UPPER(TRIM(COALESCE(t.ticker, ''))) NOT IN ('', 'CASH')
        ORDER BY yr DESC
        """,
        [*sorted(INVESTMENT_ACCOUNT_TYPES), TX_TYPE_SELL, RECONCILE_STATUS_SUPERSEDED],
    ).fetchall()

    years_set: Set[int] = set()
    for r in rows:
        raw_yr = str(r["yr"] or "").strip()
        if len(raw_yr) == 4 and raw_yr.isdigit():
            years_set.add(int(raw_yr))
    return ([str(y) for y in sorted(years_set, reverse=True)], today_year)


def _apply_lot_acquisition(
    lots: List[_TaxLot],
    pool: _AverageCostPool,
    *,
    tx_id: int,
    tx_t: str,
    posted_date: str,
    sh_d: float,
    pps: float,
    cb_d: float,
    amt: float,
    fee: float,
    row_cat: str,
) -> None:
    acq_basis = compute_share_acquisition_cost_basis(
        tx_type=tx_t,
        shares_delta=sh_d,
        price_per_share=pps,
        cost_basis_delta=cb_d,
        amount=amt,
        fee=fee,
    )
    is_opening_lot = tx_t == TX_TYPE_SHARES_IN and row_cat == "opening"
    is_missing_basis = (
        (tx_t == TX_TYPE_SHARES_IN and abs(cb_d) <= 1e-9)
        or (tx_t in (TX_TYPE_BUY, TX_TYPE_REINVEST_DIV) and acq_basis <= 1e-9)
    )
    if is_opening_lot:
        missing_reason = "opening"
    elif tx_t == TX_TYPE_SHARES_IN:
        missing_reason = "shares_in"
    else:
        missing_reason = "acquisition"

    clean_basis = 0.0 if is_missing_basis else max(0.0, float(acq_basis))

    if pool.shares < -1e-9:
        pool.shares += sh_d
        if pool.shares > 1e-9:
            net_frac = pool.shares / sh_d
            pool.known_basis = max(0.0, net_frac * clean_basis)
            pool.unknown_basis_shares = pool.shares if is_missing_basis else 0.0
            pool.missing_reasons.clear()
            if is_missing_basis:
                pool.missing_reasons.add(missing_reason)
            lots.append(
                _TaxLot(
                    acq_date=posted_date,
                    shares=pool.shares,
                    total_basis=pool.known_basis,
                    is_opening_lot=is_opening_lot,
                    is_missing_basis=is_missing_basis,
                    missing_reason=missing_reason if is_missing_basis else "",
                    source_tx_id=tx_id,
                    source_tx_type=tx_t,
                )
            )
        else:
            pool.known_basis = 0.0
            pool.unknown_basis_shares = 0.0
            pool.missing_reasons.clear()
        return

    lots.append(
        _TaxLot(
            acq_date=posted_date,
            shares=sh_d,
            total_basis=clean_basis,
            is_opening_lot=is_opening_lot,
            is_missing_basis=is_missing_basis,
            missing_reason=missing_reason if is_missing_basis else "",
            source_tx_id=tx_id,
            source_tx_type=tx_t,
        )
    )
    pool.shares += sh_d
    pool.known_basis = max(0.0, pool.known_basis + clean_basis)
    if is_missing_basis:
        pool.unknown_basis_shares += sh_d
        pool.missing_reasons.add(missing_reason)


def _apply_stock_split(
    lots: List[_TaxLot],
    pool: _AverageCostPool,
    *,
    sh_d: float,
) -> None:
    pre_sh = pool.shares
    post_sh = pre_sh + sh_d
    if pre_sh > 1e-9 and post_sh > 1e-9:
        sp_ratio = post_sh / pre_sh
        for lot in lots:
            lot.shares *= sp_ratio
        pool.shares = post_sh
        pool.unknown_basis_shares *= sp_ratio
    else:
        lots.clear()
        pool.shares = max(0.0, post_sh) if post_sh > 1e-9 else 0.0
        if post_sh <= 1e-9:
            pool.shares = post_sh if post_sh < -1e-9 else 0.0
            pool.known_basis = 0.0
            pool.unknown_basis_shares = 0.0
            pool.missing_reasons.clear()


def _apply_basis_adjustment(
    lots: List[_TaxLot],
    pool: _AverageCostPool,
    *,
    cb_d: float,
) -> None:
    if abs(cb_d) <= 1e-9 or pool.shares <= 1e-9:
        return
    pre_lot_sh = sum(lot.shares for lot in lots)
    if pre_lot_sh > 1e-9:
        for lot in lots:
            lot.total_basis = max(0.0, lot.total_basis + cb_d * (lot.shares / pre_lot_sh))
    pool.known_basis = max(0.0, pool.known_basis + cb_d)


def _apply_non_sale_removal(
    lots: List[_TaxLot],
    pool: _AverageCostPool,
    *,
    sh_d: float,
    cb_d: float,
    cost_basis_method: str,
) -> None:
    remove_shares = abs(sh_d)
    prev_sh = pool.shares
    if cb_d != 0.0:
        pool.known_basis = max(0.0, pool.known_basis + cb_d)
        if prev_sh > 1e-9:
            relief_ratio = min(1.0, remove_shares / prev_sh)
            pool.unknown_basis_shares = max(0.0, pool.unknown_basis_shares * (1.0 - relief_ratio))
    else:
        if prev_sh > 1e-9:
            relief_ratio = min(1.0, remove_shares / prev_sh)
            pool.known_basis = max(0.0, pool.known_basis * (1.0 - relief_ratio))
            pool.unknown_basis_shares = max(0.0, pool.unknown_basis_shares * (1.0 - relief_ratio))

    pool.shares += sh_d
    if pool.shares <= 1e-9:
        if pool.shares >= -1e-9:
            pool.shares = 0.0
        pool.known_basis = 0.0
        pool.unknown_basis_shares = 0.0
        pool.missing_reasons.clear()
        lots.clear()
        return

    remaining = remove_shares
    pop_idx = -1 if cost_basis_method == COST_BASIS_METHOD_LIFO else 0
    while remaining > 1e-9 and lots:
        lot = lots[pop_idx]
        take = min(remaining, lot.shares)
        if take >= lot.shares - 1e-9:
            lots.pop(pop_idx)
        else:
            frac_removed = take / lot.shares
            lot.shares -= take
            lot.total_basis = max(0.0, lot.total_basis * (1.0 - frac_removed))
        remaining -= take


def _process_sale(
    lots: List[_TaxLot],
    pool: _AverageCostPool,
    *,
    tx_id: int,
    posted_date: str,
    sold_shares: float,
    price_sold_raw: float,
    cost_basis_method: str,
) -> Dict[str, Any]:
    if cost_basis_method == COST_BASIS_METHOD_AVG:
        prev_sh = pool.shares
        prev_known_basis = pool.known_basis
        prev_unknown_shares = pool.unknown_basis_shares
        has_shortfall = sold_shares > prev_sh + 1e-9
        has_unknown_basis = prev_unknown_shares > 1e-9
        missing_reasons = set(pool.missing_reasons) if has_unknown_basis else set()
        if has_shortfall:
            missing_reasons.add("shortfall")

        if prev_sh > 1e-9:
            relief_ratio = min(1.0, sold_shares / prev_sh)
            price_paid_raw = prev_known_basis * relief_ratio
        else:
            relief_ratio = 0.0
            price_paid_raw = 0.0

        pool.known_basis = max(0.0, prev_known_basis * (1.0 - relief_ratio))
        pool.unknown_basis_shares = max(0.0, prev_unknown_shares * (1.0 - relief_ratio))
        pool.shares = prev_sh - sold_shares
        if pool.shares <= 1e-9:
            if pool.shares >= -1e-9:
                pool.shares = 0.0
            pool.known_basis = 0.0
            pool.unknown_basis_shares = 0.0
            pool.missing_reasons.clear()

        is_missing = bool(missing_reasons)
        basis_status = _resolve_missing_status(missing_reasons) if is_missing else "verified"
        return {
            "is_missing": is_missing,
            "basis_status": basis_status,
            "acq_date": "Blended (Average Cost)",
            "holding_period": "Blended / N/A (Average Cost)",
            "price_paid_raw": None if is_missing else price_paid_raw,
            "price_sold_raw": price_sold_raw,
            "st_shares": 0.0,
            "lt_shares": 0.0,
            "st_proceeds_raw": 0.0,
            "st_basis_raw": 0.0,
            "lt_proceeds_raw": 0.0,
            "lt_basis_raw": 0.0,
        }

    # FIFO or Specific-ID (LIFO) lot relief
    remaining = sold_shares
    pop_idx = -1 if cost_basis_method == COST_BASIS_METHOD_LIFO else 0
    matched_acq_dates: List[str] = []
    missing_reasons_lots: Set[str] = set()
    st_shares = 0.0
    lt_shares = 0.0
    st_proceeds_raw = 0.0
    st_basis_raw = 0.0
    lt_proceeds_raw = 0.0
    lt_basis_raw = 0.0

    while remaining > 1e-9 and lots:
        lot = lots[pop_idx]
        take = min(remaining, lot.shares)
        frac_lot = take / lot.shares if lot.shares > 1e-9 else 0.0
        leg_basis = 0.0 if lot.is_missing_basis else (lot.total_basis * frac_lot)
        leg_proceeds = price_sold_raw * (take / sold_shares)
        matched_acq_dates.append(lot.acq_date)
        if lot.is_missing_basis:
            missing_reasons_lots.add(lot.missing_reason or "acquisition")

        if is_long_term_holding(lot.acq_date, posted_date):
            lt_shares += take
            lt_proceeds_raw += leg_proceeds
            lt_basis_raw += leg_basis
        else:
            st_shares += take
            st_proceeds_raw += leg_proceeds
            st_basis_raw += leg_basis

        if take >= lot.shares - 1e-9:
            lots.pop(pop_idx)
        else:
            lot.shares -= take
            lot.total_basis = max(0.0, lot.total_basis - leg_basis)
        remaining -= take

    # Keep Average Cost pool in sync for short-cover / net share tracking
    pool.shares -= sold_shares
    if pool.shares <= 1e-9 and pool.shares >= -1e-9:
        pool.shares = 0.0

    has_shortfall = remaining > 1e-9
    if has_shortfall:
        missing_reasons_lots.add("shortfall")

    is_missing = bool(missing_reasons_lots)
    basis_status = _resolve_missing_status(missing_reasons_lots) if is_missing else "verified"
    total_basis_raw = st_basis_raw + lt_basis_raw
    return {
        "is_missing": is_missing,
        "basis_status": basis_status,
        "acq_date": _format_acq_dates_label(matched_acq_dates),
        "holding_period": _format_holding_label(st_shares, lt_shares, has_shortfall),
        "price_paid_raw": None if is_missing else total_basis_raw,
        "price_sold_raw": price_sold_raw,
        "st_shares": st_shares,
        "lt_shares": lt_shares,
        "st_proceeds_raw": st_proceeds_raw,
        "st_basis_raw": st_basis_raw,
        "lt_proceeds_raw": lt_proceeds_raw,
        "lt_basis_raw": lt_basis_raw,
    }


def _build_capital_gains_charts(
    *,
    tax_subtotals: List[Dict[str, Any]],
    hp_subtotals: List[Dict[str, Any]],
    cost_basis_method: str,
) -> List[Dict[str, Any]]:
    charts: List[Dict[str, Any]] = []
    if not tax_subtotals and not hp_subtotals:
        return charts

    summary_series = (
        ReportChartSeriesSpec(
            key="price_paid",
            label="Cost Basis (Verified)",
            viz_group="semantic",
            viz_token="text_muted",
        ),
        ReportChartSeriesSpec(
            key="price_sold",
            label="Proceeds",
            viz_group="semantic",
            viz_token="accent",
        ),
        ReportChartSeriesSpec(
            key="gain_loss",
            label="Realized Gain / Loss",
            viz_group="semantic",
            viz_token="green",
        ),
    )

    if len(tax_subtotals) > 1 or cost_basis_method == COST_BASIS_METHOD_AVG:
        primary_rows = tuple(
            {
                "category": sub["label"],
                "price_paid": sub["price_paid"],
                "price_sold": sub["price_sold"],
                "gain_loss": sub["gain_loss"],
            }
            for sub in tax_subtotals
        )
        primary_title = "Realized Capital Gains by Tax Bucket"
    else:
        primary_rows = tuple(
            {
                "category": sub["label"],
                "price_paid": sub["price_paid"],
                "price_sold": sub["price_sold"],
                "gain_loss": sub["gain_loss"],
            }
            for sub in hp_subtotals
        )
        primary_title = "Realized Capital Gains by Holding Period"

    charts.append(
        ReportChartSpec(
            chart_id="capital_gains_summary_chart",
            title=primary_title,
            chart_type="grouped_bar",
            allowed_chart_types=("grouped_bar", "stacked_bar", "bar", "pie"),
            x_key="category",
            y_format="currency",
            x_title="Category",
            y_title="Amount ($)",
            series=summary_series,
            data_rows=primary_rows,
        ).to_dict()
    )

    if (
        len(tax_subtotals) > 1
        and cost_basis_method in (COST_BASIS_METHOD_FIFO, COST_BASIS_METHOD_LIFO)
        and hp_subtotals
    ):
        hp_rows = tuple(
            {
                "category": sub["label"],
                "price_paid": sub["price_paid"],
                "price_sold": sub["price_sold"],
                "gain_loss": sub["gain_loss"],
            }
            for sub in hp_subtotals
        )
        charts.append(
            ReportChartSpec(
                chart_id="capital_gains_holding_period_chart",
                title="Realized Capital Gains by Holding Period",
                chart_type="grouped_bar",
                allowed_chart_types=("grouped_bar", "stacked_bar", "bar", "pie"),
                x_key="category",
                y_format="currency",
                x_title="Holding Period",
                y_title="Amount ($)",
                series=summary_series,
                data_rows=hp_rows,
            ).to_dict()
        )

    return charts


def run_capital_gains_report(
    filters: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes the Capital Gains & Realized Cost Basis report deterministically in 64-bit Python
    against the active SQLite register without date-truncating prior lot acquisitions or splits.
    """
    cost_basis_method = str(filters.get("cost_basis_method") or COST_BASIS_METHOD_FIFO).strip()
    if cost_basis_method not in VALID_COST_BASIS_METHODS:
        raise ValueError(
            f"Invalid cost_basis_method {cost_basis_method!r}; expected one of {VALID_COST_BASIS_METHODS}."
        )

    raw_account_ids = filters.get("account_ids")
    raw_calendar_year = filters.get("calendar_year")
    raw_start_date = filters.get("start_date")
    raw_end_date = filters.get("end_date")

    with get_db_connection(db_path=db_path, write=False) as conn:
        acct_rows = conn.execute(
            "SELECT id, name, account_type, owner, is_closed FROM accounts ORDER BY is_closed ASC, id ASC"
        ).fetchall()
        investment_accts: Dict[int, Dict[str, Any]] = {}
        ordered_inv_ids: List[int] = []
        for r in acct_rows:
            acct_type = str(r["account_type"] or "").strip().lower()
            if acct_type not in INVESTMENT_ACCOUNT_TYPES:
                continue
            aid = int(r["id"])
            is_closed = bool(r["is_closed"])
            raw_name = str(r["name"] or f"Account {aid}")
            display_name = f"{raw_name} (Closed)" if is_closed else raw_name
            investment_accts[aid] = {
                "id": aid,
                "name": raw_name,
                "display_name": display_name,
                "account_type": acct_type,
                "owner": str(r["owner"] or "person_1").strip().lower(),
                "is_closed": is_closed,
                "tax_classification": (
                    "Taxable" if acct_type == ACCOUNT_TYPE_TAXABLE else "Tax-Advantaged"
                ),
            }
            ordered_inv_ids.append(aid)

        if raw_account_ids is None:
            selected_account_ids = [
                aid
                for aid in ordered_inv_ids
                if investment_accts[aid]["account_type"] == ACCOUNT_TYPE_TAXABLE
                and not investment_accts[aid]["is_closed"]
            ]
        else:
            selected_account_ids = []
            for aid in raw_account_ids:
                aid_int = int(aid)
                if aid_int not in investment_accts:
                    raise ValueError(
                        f"Account id={aid_int} is missing or not an investment account "
                        f"({sorted(INVESTMENT_ACCOUNT_TYPES)})."
                    )
                selected_account_ids.append(aid_int)

        available_years, today_year = get_capital_gains_available_years(conn=conn)
        today_year_str = str(today_year)

        if raw_calendar_year is None:
            if raw_start_date is not None or raw_end_date is not None:
                resolved_year = "custom"
            else:
                has_current_year_sell = False
                if selected_account_ids:
                    ph_sel = ",".join("?" for _ in selected_account_ids)
                    hit = conn.execute(
                        f"""
                        SELECT 1 FROM transactions
                        WHERE account_id IN ({ph_sel})
                          AND tx_type = ?
                          AND COALESCE(reconcile_status, 'active') != ?
                          AND shares_delta < -1e-9
                          AND substr(posted_date, 1, 4) = ?
                          AND UPPER(TRIM(COALESCE(ticker, ''))) NOT IN ('', 'CASH')
                        LIMIT 1
                        """,
                        [*selected_account_ids, TX_TYPE_SELL, RECONCILE_STATUS_SUPERSEDED, today_year_str],
                    ).fetchone()
                    has_current_year_sell = hit is not None
                else:
                    has_current_year_sell = today_year_str in available_years
                resolved_year = today_year_str if has_current_year_sell else "all"
        else:
            resolved_year = str(raw_calendar_year).strip().lower()

        if resolved_year not in ("all", "custom"):
            eff_start_date: Optional[str] = f"{resolved_year}-01-01"
            eff_end_date: Optional[str] = f"{resolved_year}-12-31"
        else:
            eff_start_date = raw_start_date
            eff_end_date = raw_end_date
            if eff_start_date and eff_end_date and eff_start_date > eff_end_date:
                raise ValueError(
                    f"start_date ({eff_start_date}) cannot be after end_date ({eff_end_date})."
                )

        if selected_account_ids:
            acct_placeholders = ",".join("?" for _ in selected_account_ids)
            tx_rows = conn.execute(
                f"""
                SELECT id, account_id, posted_date, tx_type, amount, category, ticker,
                       shares_delta, price_per_share, fee, cost_basis_delta
                FROM transactions
                WHERE account_id IN ({acct_placeholders})
                  AND COALESCE(reconcile_status, 'active') != ?
                  AND UPPER(TRIM(COALESCE(ticker, ''))) NOT IN ('', 'CASH')
                ORDER BY account_id ASC, posted_date ASC, id ASC
                """,
                [*selected_account_ids, RECONCILE_STATUS_SUPERSEDED],
            ).fetchall()
        else:
            tx_rows = []

        selected_id_set = set(selected_account_ids)
        has_selected_tax_adv = any(
            investment_accts[aid]["account_type"] != ACCOUNT_TYPE_TAXABLE
            for aid in selected_account_ids
        )
        check_tax_adv_hidden = has_selected_tax_adv or not selected_account_ids
        candidate_hidden_ids = [
            aid
            for aid in ordered_inv_ids
            if investment_accts[aid]["is_closed"]
            and aid not in selected_id_set
            and (
                investment_accts[aid]["account_type"] == ACCOUNT_TYPE_TAXABLE
                or check_tax_adv_hidden
            )
        ]
        excluded_hidden_accounts: List[Dict[str, Any]] = []
        if candidate_hidden_ids:
            hidden_ph = ",".join("?" for _ in candidate_hidden_ids)
            hidden_where = [
                f"account_id IN ({hidden_ph})",
                "tx_type = ?",
                "COALESCE(reconcile_status, 'active') != ?",
                "shares_delta < -1e-9",
                "UPPER(TRIM(COALESCE(ticker, ''))) NOT IN ('', 'CASH')",
            ]
            hidden_params: List[Any] = [
                *candidate_hidden_ids,
                TX_TYPE_SELL,
                RECONCILE_STATUS_SUPERSEDED,
            ]
            if eff_start_date is not None:
                hidden_where.append("substr(posted_date, 1, 10) >= ?")
                hidden_params.append(eff_start_date)
            if eff_end_date is not None:
                hidden_where.append("substr(posted_date, 1, 10) <= ?")
                hidden_params.append(eff_end_date)
            hidden_rows = conn.execute(
                f"""
                SELECT account_id,
                       COUNT(*) AS sale_count,
                       SUM(
                           CASE
                               WHEN COALESCE(amount, 0.0) > 0.0 THEN amount
                               ELSE MAX(
                                   0.0,
                                   ABS(COALESCE(shares_delta, 0.0)) * MAX(0.0, COALESCE(price_per_share, 0.0))
                                   - MAX(0.0, COALESCE(fee, 0.0))
                               )
                           END
                       ) AS total_proceeds
                FROM transactions
                WHERE {' AND '.join(hidden_where)}
                GROUP BY account_id
                ORDER BY account_id ASC
                """,
                hidden_params,
            ).fetchall()
            for hr in hidden_rows:
                haid = int(hr["account_id"])
                scnt = int(hr["sale_count"] or 0)
                if scnt <= 0 or haid not in investment_accts:
                    continue
                h_info = investment_accts[haid]
                excluded_hidden_accounts.append(
                    {
                        "account_id": haid,
                        "account_name": h_info["name"],
                        "account_type": h_info["account_type"],
                        "tax_classification": h_info["tax_classification"],
                        "sale_count": scnt,
                        "proceeds": round(float(hr["total_proceeds"] or 0.0), 2),
                    }
                )
            excluded_hidden_accounts.sort(
                key=lambda item: (0 if item["account_type"] == ACCOUNT_TYPE_TAXABLE else 1, item["account_id"])
            )

    lots_by_key: Dict[Tuple[int, str], List[_TaxLot]] = {}
    pools_by_key: Dict[Tuple[int, str], _AverageCostPool] = {}
    output_rows: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    taxable_acc = _BucketAccumulator("Taxable", "tax_classification", "taxable")
    tax_adv_acc = _BucketAccumulator("Tax-Advantaged", "tax_classification", "tax_advantaged")
    st_acc = _BucketAccumulator("Short-Term (≤ 1 year)", "holding_period", "short_term")
    lt_acc = _BucketAccumulator("Long-Term (> 1 year)", "holding_period", "long_term")
    unknown_hp_acc = _BucketAccumulator("Unknown Holding Period", "holding_period", "unknown")
    blended_acc = _BucketAccumulator(
        "Blended / N/A (Average Cost)", "holding_period", "blended"
    )

    total_shares_sold = 0.0
    total_verified_count = 0
    total_missing_count = 0
    total_verified_basis = 0.0
    total_verified_proceeds = 0.0
    total_missing_proceeds = 0.0

    for r in tx_rows:
        aid = int(r["account_id"])
        acct_info = investment_accts[aid]
        sym = str(r["ticker"] or "").strip().upper()
        if not sym or sym == "CASH":
            continue

        key = (aid, sym)
        lots = lots_by_key.setdefault(key, [])
        pool = pools_by_key.setdefault(key, _AverageCostPool())

        tx_id = int(r["id"])
        posted_date = str(r["posted_date"] or "")[:10]
        tx_t = str(r["tx_type"] or "").strip().lower()
        sh_d = float(r["shares_delta"] or 0.0)
        pps = float(r["price_per_share"] or 0.0)
        cb_d = float(r["cost_basis_delta"] or 0.0)
        amt = float(r["amount"] or 0.0)
        fee = float(r["fee"] or 0.0)
        row_cat = str(r["category"] or "").strip().lower()

        if tx_t == TX_TYPE_STOCK_SPLIT:
            _apply_stock_split(lots, pool, sh_d=sh_d)
            continue

        if sh_d > 1e-9 and tx_t in (TX_TYPE_BUY, TX_TYPE_REINVEST_DIV, TX_TYPE_SHARES_IN):
            _apply_lot_acquisition(
                lots,
                pool,
                tx_id=tx_id,
                tx_t=tx_t,
                posted_date=posted_date,
                sh_d=sh_d,
                pps=pps,
                cb_d=cb_d,
                amt=amt,
                fee=fee,
                row_cat=row_cat,
            )
            continue

        if abs(sh_d) <= 1e-9 and abs(cb_d) > 1e-9:
            _apply_basis_adjustment(lots, pool, cb_d=cb_d)
            continue

        if tx_t == TX_TYPE_SHARES_OUT and sh_d < -1e-9:
            _apply_non_sale_removal(
                lots,
                pool,
                sh_d=sh_d,
                cb_d=cb_d,
                cost_basis_method=cost_basis_method,
            )
            continue

        if tx_t != TX_TYPE_SELL or sh_d >= -1e-9:
            continue

        sold_shares = abs(sh_d)
        if amt > 0.0:
            price_sold_raw = amt
        else:
            price_sold_raw = max(0.0, sold_shares * max(0.0, pps) - max(0.0, fee))

        sale_outcome = _process_sale(
            lots,
            pool,
            tx_id=tx_id,
            posted_date=posted_date,
            sold_shares=sold_shares,
            price_sold_raw=price_sold_raw,
            cost_basis_method=cost_basis_method,
        )

        if eff_start_date is not None and posted_date < eff_start_date:
            continue
        if eff_end_date is not None and posted_date > eff_end_date:
            continue

        is_missing = bool(sale_outcome["is_missing"])
        basis_status = str(sale_outcome["basis_status"])
        price_paid_raw: Optional[float] = sale_outcome["price_paid_raw"]
        price_paid_disp = round(price_paid_raw, 2) if price_paid_raw is not None else None
        price_sold_disp = round(price_sold_raw, 2)
        gain_loss_disp = (
            round(price_sold_raw - price_paid_raw, 2) if price_paid_raw is not None else None
        )

        tax_cls = acct_info["tax_classification"]
        tax_acc = taxable_acc if tax_cls == "Taxable" else tax_adv_acc
        total_shares_sold += sold_shares

        if is_missing:
            total_missing_count += 1
            total_missing_proceeds += price_sold_raw
            tax_acc.add_missing(proceeds=price_sold_raw)
            if cost_basis_method == COST_BASIS_METHOD_AVG:
                blended_acc.add_missing(proceeds=price_sold_raw)
            else:
                st_sh = float(sale_outcome["st_shares"])
                lt_sh = float(sale_outcome["lt_shares"])
                if st_sh > 1e-9 and lt_sh <= 1e-9:
                    st_acc.add_missing(proceeds=price_sold_raw)
                elif lt_sh > 1e-9 and st_sh <= 1e-9:
                    lt_acc.add_missing(proceeds=price_sold_raw)
                elif st_sh > 1e-9 and lt_sh > 1e-9:
                    st_frac = st_sh / sold_shares if sold_shares > 1e-9 else 0.5
                    st_acc.add_missing(proceeds=price_sold_raw * st_frac)
                    lt_acc.add_missing(proceeds=price_sold_raw * (1.0 - st_frac))
                else:
                    unknown_hp_acc.add_missing(proceeds=price_sold_raw)

            detail_msg = _BASIS_STATUS_DETAILS.get(
                basis_status, "Cost basis is missing for one or more lots"
            )
            warnings.append(
                {
                    "severity": "warning",
                    "basis_status": basis_status,
                    "tx_id": tx_id,
                    "posted_date": posted_date,
                    "account_id": aid,
                    "account_name": acct_info["display_name"],
                    "ticker": sym,
                    "shares_sold": round(sold_shares, 6),
                    "price_sold": price_sold_disp,
                    "detail": detail_msg,
                }
            )
            flags_list = [basis_status]
        else:
            assert price_paid_raw is not None
            total_verified_count += 1
            total_verified_basis += price_paid_raw
            total_verified_proceeds += price_sold_raw
            tax_acc.add_verified(proceeds=price_sold_raw, basis=price_paid_raw)
            if cost_basis_method == COST_BASIS_METHOD_AVG:
                blended_acc.add_verified(proceeds=price_sold_raw, basis=price_paid_raw)
            else:
                st_sh = float(sale_outcome["st_shares"])
                lt_sh = float(sale_outcome["lt_shares"])
                if st_sh > 1e-9:
                    st_acc.add_verified(
                        proceeds=float(sale_outcome["st_proceeds_raw"]),
                        basis=float(sale_outcome["st_basis_raw"]),
                    )
                if lt_sh > 1e-9:
                    lt_acc.add_verified(
                        proceeds=float(sale_outcome["lt_proceeds_raw"]),
                        basis=float(sale_outcome["lt_basis_raw"]),
                    )
            detail_msg = ""
            flags_list = []

        st_proc_val = (
            round(float(sale_outcome["st_proceeds_raw"]), 2)
            if not is_missing and cost_basis_method != COST_BASIS_METHOD_AVG
            else None
        )
        st_basis_val = (
            round(float(sale_outcome["st_basis_raw"]), 2)
            if not is_missing and cost_basis_method != COST_BASIS_METHOD_AVG
            else None
        )
        st_gl_val = (
            round(float(sale_outcome["st_proceeds_raw"]) - float(sale_outcome["st_basis_raw"]), 2)
            if not is_missing and cost_basis_method != COST_BASIS_METHOD_AVG
            else None
        )
        lt_proc_val = (
            round(float(sale_outcome["lt_proceeds_raw"]), 2)
            if not is_missing and cost_basis_method != COST_BASIS_METHOD_AVG
            else None
        )
        lt_basis_val = (
            round(float(sale_outcome["lt_basis_raw"]), 2)
            if not is_missing and cost_basis_method != COST_BASIS_METHOD_AVG
            else None
        )
        lt_gl_val = (
            round(float(sale_outcome["lt_proceeds_raw"]) - float(sale_outcome["lt_basis_raw"]), 2)
            if not is_missing and cost_basis_method != COST_BASIS_METHOD_AVG
            else None
        )

        output_rows.append(
            {
                "tx_id": tx_id,
                "posted_date": posted_date,
                "account_id": aid,
                "account_name": acct_info["display_name"],
                "account_type": acct_info["account_type"],
                "is_closed": acct_info["is_closed"],
                "tax_classification": tax_cls,
                "ticker": sym,
                "shares_sold": round(sold_shares, 6),
                "acq_date": str(sale_outcome["acq_date"]),
                "holding_period": str(sale_outcome["holding_period"]),
                "price_paid": price_paid_disp,
                "price_sold": price_sold_disp,
                "gain_loss": gain_loss_disp,
                "basis_status": basis_status,
                "basis_status_label": _BASIS_STATUS_LABELS.get(basis_status, basis_status),
                "basis_flag_detail": detail_msg,
                "_flags": flags_list,
                "short_term_proceeds": st_proc_val,
                "short_term_cost_basis": st_basis_val,
                "short_term_gain_loss": st_gl_val,
                "long_term_proceeds": lt_proc_val,
                "long_term_cost_basis": lt_basis_val,
                "long_term_gain_loss": lt_gl_val,
            }
        )

    output_rows.sort(key=lambda row: (row["posted_date"], row["account_id"], row["tx_id"]))

    tax_subtotals: List[Dict[str, Any]] = []
    for acc in (taxable_acc, tax_adv_acc):
        if acc.tx_count > 0:
            tax_subtotals.append(acc.to_dict())

    hp_subtotals: List[Dict[str, Any]] = []
    if output_rows:
        if cost_basis_method == COST_BASIS_METHOD_AVG:
            hp_subtotals.append(blended_acc.to_dict())
        else:
            hp_subtotals.append(st_acc.to_dict())
            hp_subtotals.append(lt_acc.to_dict())
            if unknown_hp_acc.tx_count > 0:
                hp_subtotals.append(unknown_hp_acc.to_dict())

    subtotals = [*tax_subtotals, *hp_subtotals]

    total_tx_count = total_verified_count + total_missing_count
    total_all_proceeds = total_verified_proceeds + total_missing_proceeds
    has_any_verified = total_verified_count > 0
    totals: Dict[str, Any] = {
        "label": "Grand Total",
        "transaction_count": total_tx_count,
        "verified_transaction_count": total_verified_count,
        "missing_basis_transaction_count": total_missing_count,
        "shares_sold": round(total_shares_sold, 6),
        "price_paid": round(total_verified_basis, 2) if has_any_verified else None,
        "price_sold": round(total_all_proceeds, 2),
        "verified_price_sold": round(total_verified_proceeds, 2),
        "missing_basis_proceeds": round(total_missing_proceeds, 2),
        "gain_loss": (
            round(total_verified_proceeds - total_verified_basis, 2)
            if has_any_verified
            else None
        ),
    }

    summary_cards: List[Dict[str, Any]] = [
        {
            "key": "price_sold",
            "label": "Total Proceeds (All Sales)",
            "value": totals["price_sold"],
            "format": "currency",
        },
        {
            "key": "price_paid",
            "label": "Cost Basis (Verified Lots)",
            "value": totals["price_paid"],
            "format": "currency",
        },
        {
            "key": "gain_loss",
            "label": "Realized Gain / Loss (Verified)",
            "value": totals["gain_loss"],
            "format": "currency",
        },
        {
            "key": "transaction_count",
            "label": "Disposals Included",
            "value": total_tx_count,
            "format": "count",
            "subtext": (
                f"{total_missing_count} missing-basis sale(s) flagged"
                if total_missing_count > 0
                else f"{total_verified_count} verified sale(s)"
            ),
        },
    ]

    if excluded_hidden_accounts:
        if resolved_year not in ("all", "custom"):
            period_phrase = f"in {resolved_year}"
        elif eff_start_date or eff_end_date:
            period_phrase = f"from {eff_start_date or 'start'} to {eff_end_date or 'end'}"
        else:
            period_phrase = "in the selected period"
        acct_summaries = "; ".join(
            f"{item['account_name']} [{item['tax_classification']}]: "
            f"{item['sale_count']} {'sale' if item['sale_count'] == 1 else 'sales'}, "
            f"${item['proceeds']:,.2f} proceeds"
            for item in excluded_hidden_accounts
        )
        n_hidden = len(excluded_hidden_accounts)
        noun = "hidden account" if n_hidden == 1 else "hidden accounts"
        verb = "is" if n_hidden == 1 else "are"
        pronoun = "it" if n_hidden == 1 else "them"
        warnings.insert(
            0,
            {
                "severity": "warning",
                "warning_type": "excluded_hidden_accounts",
                "title": "Hidden accounts with sales excluded",
                "account_ids": [item["account_id"] for item in excluded_hidden_accounts],
                "accounts": excluded_hidden_accounts,
                "message": (
                    f"{n_hidden} {noun} ({acct_summaries}) had sales {period_phrase} and {verb} "
                    f"currently excluded — check \"Show hidden accounts\" or click below to include {pronoun}."
                ),
            },
        )

    charts = _build_capital_gains_charts(
        tax_subtotals=tax_subtotals,
        hp_subtotals=hp_subtotals,
        cost_basis_method=cost_basis_method,
    )

    return {
        "report_id": "capital_gains",
        "columns": [c.to_dict() for c in CAPITAL_GAINS_REPORT.columns],
        "rows": output_rows,
        "subtotals": subtotals,
        "totals": totals,
        "summary_cards": summary_cards,
        "warnings": warnings,
        "excluded_hidden_accounts": excluded_hidden_accounts,
        "charts": charts,
        "applied_filters": {
            "calendar_year": resolved_year,
            "start_date": eff_start_date,
            "end_date": eff_end_date,
            "account_ids": selected_account_ids,
            "cost_basis_method": cost_basis_method,
            "available_years": available_years,
        },
        "notice": CAPITAL_GAINS_NOTICE,
    }


CAPITAL_GAINS_REPORT = ReportDefinition(
    report_id="capital_gains",
    title="Capital Gains & Realized Cost Basis",
    subtitle="Realized gains and losses from active investment register sales",
    category="Tax & Ledger",
    description=(
        "Calculates realized gains and losses from recorded security sales using FIFO, "
        "Specific-ID simulation (LIFO), or Average Cost, with Taxable vs. Tax-Advantaged "
        "and holding-period subtotals."
    ),
    notice=CAPITAL_GAINS_NOTICE,
    filters=(
        ReportFilterSpec(
            key="calendar_year",
            label="Tax / Calendar Year",
            filter_type="calendar_year",
            default=None,
            options=(
                {"value": "all", "label": "All Years"},
                {"value": "custom", "label": "Custom dates"},
            ),
            help_text="Select a calendar year, All Years, or Custom dates.",
        ),
        ReportFilterSpec(
            key="start_date",
            label="Start Date",
            filter_type="date",
            default=None,
        ),
        ReportFilterSpec(
            key="end_date",
            label="End Date",
            filter_type="date",
            default=None,
        ),
        ReportFilterSpec(
            key="account_ids",
            label="Investment Accounts",
            filter_type="account_multi",
            default=None,
            include_closed_accounts=True,
            allowed_account_types=tuple(sorted(INVESTMENT_ACCOUNT_TYPES)),
            default_account_types=(ACCOUNT_TYPE_TAXABLE,),
            help_text="Pre-selects active Taxable accounts; toggle Show hidden accounts to include closed accounts.",
        ),
        ReportFilterSpec(
            key="cost_basis_method",
            label="Cost-Basis Method",
            filter_type="select",
            default=COST_BASIS_METHOD_FIFO,
            options=(
                {"value": COST_BASIS_METHOD_FIFO, "label": "FIFO (First-In, First-Out — Default)"},
                {
                    "value": COST_BASIS_METHOD_LIFO,
                    "label": "Specific-ID Simulation (LIFO order, IRS Treas. Reg. §1.1012-1)",
                },
                {
                    "value": COST_BASIS_METHOD_AVG,
                    "label": "Average Cost (Matches Accounts Register Ledger)",
                },
            ),
        ),
    ),
    columns=(
        ReportColumnSpec(key="posted_date", label="Sale Date", col_type="date", align="left"),
        ReportColumnSpec(key="account_name", label="Account", col_type="text", align="left"),
        ReportColumnSpec(
            key="tax_classification", label="Tax Bucket", col_type="badge", align="left"
        ),
        ReportColumnSpec(key="ticker", label="Ticker", col_type="text", align="left"),
        ReportColumnSpec(key="shares_sold", label="Shares Sold", col_type="number", align="right"),
        ReportColumnSpec(key="acq_date", label="Acquired Date", col_type="text", align="left"),
        ReportColumnSpec(
            key="holding_period", label="Holding Period", col_type="badge", align="left"
        ),
        ReportColumnSpec(
            key="price_paid", label="Price Paid (Basis)", col_type="currency", align="right"
        ),
        ReportColumnSpec(
            key="price_sold", label="Price Sold (Proceeds)", col_type="currency", align="right"
        ),
        ReportColumnSpec(key="gain_loss", label="Gain / Loss", col_type="currency", align="right"),
        ReportColumnSpec(
            key="basis_status_label", label="Basis Status", col_type="flag", align="left"
        ),
    ),
    default_display_mode="table",
    default_chart_type="grouped_bar",
    allowed_chart_types=("grouped_bar", "stacked_bar", "bar", "pie"),
    supports_csv=True,
    runner=run_capital_gains_report,
)

REPORT = CAPITAL_GAINS_REPORT

__all__ = [
    "CAPITAL_GAINS_NOTICE",
    "CAPITAL_GAINS_REPORT",
    "COST_BASIS_METHOD_AVG",
    "COST_BASIS_METHOD_FIFO",
    "COST_BASIS_METHOD_LIFO",
    "REPORT",
    "VALID_COST_BASIS_METHODS",
    "get_capital_gains_available_years",
    "is_long_term_holding",
    "run_capital_gains_report",
]
