"""
Big Purchases & Planned QCD (`capex_items`) SQLite WAL Repository.

Provides atomic row-level `create_capex_item`, `update_capex_item`, `complete_capex_item`,
and `delete_capex_item` mutations with optimistic concurrency (`expected_version` -> `ConflictError`),
`state_revision` bumping, and 64-bit sinking-fund enrichment (`evaluate_capex_item_sinking_fund`).
`list_capex_items` is defined in `ebenezer.db.connection` and re-exported here for callers.
"""

from contextlib import nullcontext
from datetime import date
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Optional, Union

from ebenezer.capex_engine import (
    add_years_clamped,
    evaluate_capex_item_sinking_fund,
    normalize_capex_funding_source,
    normalize_capex_owner,
    resolve_default_capex_target_date,
)
from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1,
    CAPEX_FUNDING_QCD,
    CAPEX_FUNDING_STANDARD,
    DecumulationKeys,
    RECONCILE_STATUS_ACTIVE,
    RECONCILE_STATUS_SUPERSEDED,
    SECURITY_TX_TYPES,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    VALID_CAPEX_ORIGINS,
)
from ebenezer.db.connection import (
    ConflictError,
    bump_state_revision,
    get_active_user_timezone,
    get_db_connection,
    list_capex_items,
    utc_now_iso,
    validate_capex_funding_account_in_conn,
    validate_iso_date,
)
from ebenezer.finance.date_utils import user_today

__all__ = [
    "complete_capex_item",
    "create_capex_item",
    "delete_capex_item",
    "list_capex_items",
    "normalize_capex_funding_source",
    "normalize_capex_owner",
    "update_capex_item",
]


def _enrich_capex_row_in_conn(conn: sqlite3.Connection, row: sqlite3.Row) -> Dict[str, Any]:
    res = dict(row)
    res[DecumulationKeys.IS_RETIRED] = bool(res[DecumulationKeys.IS_RETIRED])
    acct_rows = conn.execute(
        "SELECT id, name, account_type, is_closed, is_inherited FROM accounts"
    ).fetchall()
    acct_map = {int(r["id"]): dict(r) for r in acct_rows}
    eff_tz = get_active_user_timezone(conn=conn)
    return {
        **res,
        **evaluate_capex_item_sinking_fund(
            res, accounts_by_id=acct_map, as_of_date=user_today(eff_tz)
        ),
    }


def create_capex_item(
    name: str,
    origin_type: str,
    cost: float,
    start_year: Optional[int] = None,
    recurrence_years: int = 0,
    ongoing_annual_spend_delta: float = 0.0,
    end_year: Optional[int] = None,
    max_cycles: Optional[int] = None,
    linked_transaction_id: Optional[int] = None,
    is_retired: bool = False,
    notes: str = "",
    funding_source: str = CAPEX_FUNDING_STANDARD,
    owner: str = ACCOUNT_OWNER_PERSON_1,
    db_path: Optional[Union[str, Path]] = None,
    *,
    target_date: Optional[str] = None,
    created_date: Optional[str] = None,
    funding_account_id: Optional[int] = None,
    bump_revision: bool = True,
    conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Any]:
    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        raise ValueError("Big Purchase name cannot be empty or whitespace.")
    if len(clean_name) > 120:
        raise ValueError("Big Purchase name must be at most 120 characters.")
    clean_origin = str(origin_type or "").strip().lower()
    if clean_origin not in VALID_CAPEX_ORIGINS:
        raise ValueError(
            f"Invalid origin_type '{origin_type}'. Expected one of {sorted(VALID_CAPEX_ORIGINS)}."
        )
    clean_funding = normalize_capex_funding_source(funding_source, allow_default=False)
    clean_owner = normalize_capex_owner(owner, allow_default=False)
    if clean_origin == "register_linked" and linked_transaction_id is None:
        raise ValueError(
            "Big Purchase origin_type 'register_linked' requires a linked register transaction."
        )
    if clean_funding == CAPEX_FUNDING_QCD and clean_origin == "register_linked":
        raise ValueError(
            "Planned QCD items cannot use 'register_linked' origin_type; past register QCD entries are never extrapolated."
        )
    eff_cost = float(cost)
    if not math.isfinite(eff_cost):
        raise ValueError("cost must be a finite number.")
    if clean_funding == CAPEX_FUNDING_QCD:
        if eff_cost == 0.0:
            raise ValueError("Planned QCD items require a non-zero charitable distribution amount.")
        eff_cost = -abs(eff_cost)
    norm_target = validate_iso_date(target_date, "target_date")
    norm_created = validate_iso_date(created_date, "created_date")
    now = utc_now_iso()
    with (
        nullcontext(conn)
        if conn is not None
        else get_db_connection(db_path=db_path, write=True)
    ) as active_conn:
        today_dt = user_today(get_active_user_timezone(conn=active_conn))
        today_iso = today_dt.isoformat()
        if linked_transaction_id is not None:
            tx_chk = active_conn.execute(
                "SELECT id, posted_date FROM transactions WHERE id = ?",
                (int(linked_transaction_id),),
            ).fetchone()
            if tx_chk is None:
                raise ValueError(
                    f"Linked transaction id={linked_transaction_id} does not exist."
                )
            if norm_target is None and clean_origin == "register_linked":
                norm_target = str(tx_chk["posted_date"])[:10]
        if norm_target is not None:
            eff_target_date = norm_target
            eff_start_year = int(eff_target_date[:4])
        else:
            if start_year is None:
                raise ValueError("Provide 'target_date' (YYYY-MM-DD) or 'start_year'.")
            eff_start_year = int(start_year)
            eff_target_date = resolve_default_capex_target_date(
                eff_start_year, clean_origin, today=today_dt
            )
        if norm_created is not None:
            if clean_origin == "planned_future" and norm_created > eff_target_date:
                raise ValueError(
                    f"Saving start date ({norm_created}) cannot be after the purchase date ({eff_target_date})."
                )
            eff_created_date = norm_created
        else:
            eff_created_date = (
                min(today_iso, eff_target_date)
                if clean_origin == "planned_future"
                else eff_target_date
            )
        if end_year is not None and int(end_year) < eff_start_year:
            raise ValueError(
                f"end_year ({int(end_year)}) cannot be earlier than start_year ({eff_start_year})."
            )
        clean_faid = validate_capex_funding_account_in_conn(
            active_conn, funding_account_id, clean_funding
        )
        cur = active_conn.execute(
            """
            INSERT INTO capex_items (
                name, origin_type, funding_source, owner, funding_account_id,
                cost, start_year, target_date, created_date, recurrence_years,
                ongoing_annual_spend_delta, end_year, max_cycles,
                linked_transaction_id, is_retired, notes, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                name.strip(),
                clean_origin,
                clean_funding,
                clean_owner,
                clean_faid,
                eff_cost,
                eff_start_year,
                eff_target_date,
                eff_created_date,
                int(recurrence_years),
                float(ongoing_annual_spend_delta),
                int(end_year) if end_year is not None else None,
                int(max_cycles) if max_cycles is not None else None,
                int(linked_transaction_id) if linked_transaction_id is not None else None,
                1 if is_retired else 0,
                notes.strip(),
                now,
            ),
        )
        item_id = int(cur.lastrowid)
        if bump_revision:
            bump_state_revision("create_capex_item", conn=active_conn)
        row = active_conn.execute("SELECT * FROM capex_items WHERE id = ?", (item_id,)).fetchone()
        return _enrich_capex_row_in_conn(active_conn, row)


def update_capex_item(
    item_id: int,
    updates: Dict[str, Any],
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT * FROM capex_items WHERE id = ?", (item_id,)).fetchone()
        if not curr:
            raise ValueError(f"CapEx item id={item_id} not found.")
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on capex_item {item_id}: expected {expected_version}, found {curr['version']}"
            )
        nullable_allowed = {"end_year", "max_cycles", "funding_account_id"}
        allowed = {
            "name",
            "origin_type",
            "funding_source",
            "owner",
            "funding_account_id",
            "cost",
            "start_year",
            "target_date",
            "created_date",
            "recurrence_years",
            "ongoing_annual_spend_delta",
            "end_year",
            "max_cycles",
            "is_retired",
            "notes",
        }
        clean = {
            k: v
            for k, v in updates.items()
            if k in allowed and (v is not None or k in nullable_allowed)
        }
        if "name" in clean:
            raw_cx_nm = clean["name"]
            clean_cx_nm = raw_cx_nm.strip() if isinstance(raw_cx_nm, str) else ""
            if not clean_cx_nm:
                raise ValueError("Big Purchase name cannot be empty or whitespace.")
            if len(clean_cx_nm) > 120:
                raise ValueError("Big Purchase name must be at most 120 characters.")
            clean["name"] = clean_cx_nm
        if "origin_type" in clean:
            norm_orig = str(clean["origin_type"]).strip().lower()
            if norm_orig not in VALID_CAPEX_ORIGINS:
                raise ValueError(
                    f"Invalid origin_type '{clean['origin_type']}'. Expected one of {sorted(VALID_CAPEX_ORIGINS)}."
                )
            if norm_orig == "register_linked" and curr["linked_transaction_id"] is None:
                raise ValueError(
                    "Big Purchase origin_type 'register_linked' requires a linked register transaction."
                )
            clean["origin_type"] = norm_orig
        if "funding_source" in clean:
            clean["funding_source"] = normalize_capex_funding_source(
                clean["funding_source"], allow_default=False
            )
        if "owner" in clean:
            clean["owner"] = normalize_capex_owner(clean["owner"], allow_default=False)
        eff_orig_u = str(clean.get("origin_type", curr["origin_type"]))
        eff_fund_u = str(clean.get("funding_source", curr["funding_source"]))
        if eff_fund_u == CAPEX_FUNDING_QCD and eff_orig_u == "register_linked":
            raise ValueError(
                "Planned QCD items cannot use 'register_linked' origin_type; past register QCD entries are never extrapolated."
            )
        if "target_date" in clean:
            raw_td_u = clean.get("target_date")
            if raw_td_u is not None and str(raw_td_u).strip() != "":
                norm_td_u = str(validate_iso_date(str(raw_td_u), "target_date"))
                clean["target_date"] = norm_td_u
                clean["start_year"] = int(norm_td_u[:4])
            else:
                clean.pop("target_date", None)
        if "start_year" in clean and "target_date" not in clean:
            new_sy = int(clean["start_year"])
            clean["start_year"] = new_sy
            curr_td_s = str(curr["target_date"] or "").strip()[:10]
            if curr_td_s and re.match(r"^\d{4}-\d{2}-\d{2}$", curr_td_s):
                prev_dt = date.fromisoformat(curr_td_s)
                clean["target_date"] = add_years_clamped(prev_dt, new_sy - prev_dt.year).isoformat()
            else:
                clean["target_date"] = resolve_default_capex_target_date(
                    new_sy,
                    eff_orig_u,
                    today=user_today(get_active_user_timezone(conn=conn)),
                )
        if "created_date" in clean:
            raw_cd_u = clean.get("created_date")
            if raw_cd_u is not None and str(raw_cd_u).strip() != "":
                clean["created_date"] = str(validate_iso_date(str(raw_cd_u), "created_date"))
            else:
                clean.pop("created_date", None)
        if eff_orig_u == "planned_future":
            final_td = str(clean.get("target_date") or curr["target_date"] or "").strip()[:10]
            final_cd = str(clean.get("created_date") or curr["created_date"] or "").strip()[:10]
            if "created_date" in clean and final_td and final_cd > final_td:
                raise ValueError(
                    f"Saving start date ({final_cd}) cannot be after the purchase date ({final_td})."
                )
            if (
                ("target_date" in clean or "start_year" in clean)
                and "created_date" not in clean
                and final_td
                and final_cd > final_td
            ):
                clean["created_date"] = final_td
        if eff_fund_u == CAPEX_FUNDING_QCD:
            if "funding_account_id" in clean and clean["funding_account_id"] is not None:
                validate_capex_funding_account_in_conn(
                    conn, clean["funding_account_id"], eff_fund_u
                )
            clean["funding_account_id"] = None
        elif "funding_account_id" in clean:
            clean["funding_account_id"] = validate_capex_funding_account_in_conn(
                conn, clean["funding_account_id"], eff_fund_u
            )
        if "cost" in clean or "funding_source" in clean:
            raw_c_u = float(clean.get("cost", curr["cost"]))
            if not math.isfinite(raw_c_u):
                raise ValueError("cost must be a finite number.")
            if eff_fund_u == CAPEX_FUNDING_QCD:
                if raw_c_u == 0.0:
                    raise ValueError("Planned QCD items require a non-zero charitable distribution amount.")
                clean["cost"] = -abs(raw_c_u)
            elif "cost" in clean:
                clean["cost"] = raw_c_u
        if DecumulationKeys.IS_RETIRED in clean:
            clean[DecumulationKeys.IS_RETIRED] = 1 if bool(clean[DecumulationKeys.IS_RETIRED]) else 0
        final_sy_u = int(clean.get("start_year", curr["start_year"]))
        final_ey_raw = clean["end_year"] if "end_year" in clean else curr["end_year"]
        if final_ey_raw is not None:
            if int(final_ey_raw) < final_sy_u or int(final_ey_raw) > 2200:
                raise ValueError(
                    f"end_year ({int(final_ey_raw)}) must be between start_year ({final_sy_u}) and 2200."
                )
        if clean:
            now = utc_now_iso()
            clauses = [f"{k} = ?" for k in clean.keys()] + ["version = version + 1", "updated_at = ?"]
            params = list(clean.values()) + [now, item_id]
            conn.execute(f"UPDATE capex_items SET {', '.join(clauses)} WHERE id = ?", params)
            bump_state_revision("update_capex_item", conn=conn)
        row = conn.execute("SELECT * FROM capex_items WHERE id = ?", (item_id,)).fetchone()
        return _enrich_capex_row_in_conn(conn, row)


def complete_capex_item(
    item_id: int,
    *,
    linked_transaction_id: Optional[int] = None,
    completed_date: Optional[str] = None,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Resolves a due or completed Big Purchase without double-counting:
      - When `linked_transaction_id` is supplied, transitions the item to `register_linked`
        anchored to that register transaction's `posted_date` and `amount` (decrementing
        `max_cycles` by 1 when transitioning a repeating `planned_future` item, or retiring
        if `max_cycles == 1`).
      - Otherwise marks the purchase completed as of `completed_date` (defaulting to UTC today):
        retiring one-time items (`is_retired = True`) or advancing repeating items as
        `pre_existing_asset` anchored at `completed_date`.
    """
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT * FROM capex_items WHERE id = ?", (int(item_id),)).fetchone()
        if not curr:
            raise LookupError(f"CapEx item id={item_id} not found.")
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on capex_item {item_id}: expected {expected_version}, found {curr['version']}"
            )
        curr_orig = str(curr["origin_type"] or "planned_future").strip().lower()
        curr_fund = str(curr["funding_source"] or CAPEX_FUNDING_STANDARD).strip().lower()
        curr_cost = float(curr["cost"])
        rec_yrs = int(curr["recurrence_years"] or 0)
        curr_mc = int(curr["max_cycles"]) if curr["max_cycles"] is not None else None
        curr_end_yr = int(curr["end_year"]) if curr["end_year"] is not None else None
        ongoing_delta = float(curr["ongoing_annual_spend_delta"] or 0.0)
        today_dt = user_today(get_active_user_timezone(conn=conn))
        today_iso = today_dt.isoformat()
        now = utc_now_iso()

        if linked_transaction_id is not None:
            if curr_fund == CAPEX_FUNDING_QCD:
                raise ValueError(
                    "Planned QCD items cannot use 'register_linked' origin_type; categorize the IRA distribution as 'qcd' in the register and mark the planned QCD item completed."
                )
            tx_id_clean = int(linked_transaction_id)
            if (
                rec_yrs > 0
                and curr_orig == "register_linked"
                and curr["linked_transaction_id"] is not None
                and int(curr["linked_transaction_id"]) == tx_id_clean
            ):
                raise ValueError(
                    "Select the new replacement purchase transaction rather than the already-linked prior purchase."
                )
            tx = conn.execute(
                """
                SELECT id, posted_date, tx_type, amount, ticker, shares_delta,
                       is_split, transfer_account_id, transfer_tx_id, reconcile_status
                FROM transactions WHERE id = ?
                """,
                (tx_id_clean,),
            ).fetchone()
            if tx is None:
                raise ValueError(f"Linked transaction id={tx_id_clean} does not exist.")
            if (
                str(tx["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
                == RECONCILE_STATUS_SUPERSEDED
            ):
                raise ValueError("Cannot link a superseded register transaction.")
            if int(tx["is_split"] or 0) == 1:
                raise ValueError(
                    "Cannot link a split parent transaction directly to a Big Purchase."
                )
            tx_t_clean = str(tx["tx_type"] or "cash_out").strip().lower()
            tx_ticker = str(tx["ticker"] or "").strip().upper()
            if (
                tx_t_clean in SECURITY_TX_TYPES
                or tx_t_clean in ("transfer", "opening_cash", "balance_adjustment")
                or tx_ticker not in ("", "CASH")
                or abs(float(tx["shares_delta"] or 0.0)) > 1e-9
                or tx["transfer_account_id"] is not None
                or tx["transfer_tx_id"] is not None
            ):
                raise ValueError(
                    "Cannot link a security trade, internal transfer, opening balance, or statement adjustment to a Big Purchase."
                )
            dup = conn.execute(
                "SELECT id, name FROM capex_items WHERE linked_transaction_id = ? AND id != ?",
                (tx_id_clean, int(item_id)),
            ).fetchone()
            if dup is not None:
                raise ValueError(
                    f"Transaction #{tx_id_clean} is already linked to '{dup['name']}'."
                )
            tx_amt = float(tx["amount"] or 0.0)
            if abs(tx_amt) < 1e-9:
                raise ValueError("Cannot link a $0.00 transaction to a Big Purchase.")
            if curr_cost < 0.0:
                if tx_t_clean != TX_TYPE_CASH_OUT or tx_amt >= 0.0:
                    raise ValueError(
                        "Select an expense outflow entry (negative cash_out amount) to link to this Big Purchase."
                    )
                tx_cost = -round(abs(tx_amt), 2)
            elif curr_cost > 0.0:
                if tx_t_clean != TX_TYPE_CASH_IN or tx_amt <= 0.0:
                    raise ValueError(
                        "Select a windfall inflow entry (positive cash_in amount) to link to this Big Purchase."
                    )
                tx_cost = round(abs(tx_amt), 2)
            else:
                tx_cost = round(tx_amt, 2)

            new_target_dt = date.fromisoformat(str(tx["posted_date"])[:10])
            next_rec_yrs = rec_yrs
            next_retired = 0
            if rec_yrs <= 0:
                next_mc: Optional[int] = curr_mc
            elif curr_mc is not None:
                if curr_mc <= 1:
                    next_rec_yrs = 0
                    next_mc = None
                else:
                    next_mc = curr_mc - 1
            else:
                next_mc = None

            if next_rec_yrs > 0:
                while add_years_clamped(new_target_dt, next_rec_yrs) <= today_dt:
                    new_target_dt = add_years_clamped(new_target_dt, next_rec_yrs)

            tx_dt = new_target_dt.isoformat()
            tx_yr = new_target_dt.year
            next_end_yr = (
                max(curr_end_yr, tx_yr) if curr_end_yr is not None else None
            )
            conn.execute(
                """
                UPDATE capex_items
                SET origin_type = 'register_linked', linked_transaction_id = ?,
                    cost = ?, start_year = ?, target_date = ?, created_date = ?,
                    recurrence_years = ?, end_year = ?, max_cycles = ?, is_retired = ?,
                    version = version + 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    tx_id_clean,
                    tx_cost,
                    tx_yr,
                    tx_dt,
                    tx_dt,
                    next_rec_yrs,
                    next_end_yr,
                    next_mc,
                    next_retired,
                    now,
                    int(item_id),
                ),
            )
        else:
            explicit_comp = validate_iso_date(completed_date, "completed_date")
            comp_dt_obj = (
                date.fromisoformat(explicit_comp) if explicit_comp is not None else today_dt
            )
            next_orig = (
                "pre_existing_asset"
                if curr_orig in ("register_linked", "pre_existing_asset")
                else curr_orig
            )
            next_rec_yrs_unl = rec_yrs
            if rec_yrs <= 0:
                next_mc = curr_mc
                if abs(ongoing_delta) >= 1e-9:
                    next_orig = "pre_existing_asset"
                    next_retired = 0
                else:
                    next_retired = 1
                next_created_dt = str(curr["created_date"] or comp_dt_obj.isoformat())[:10]
            elif curr_mc is not None and curr_mc <= 1:
                if abs(ongoing_delta) >= 1e-9:
                    next_orig = "pre_existing_asset"
                    next_rec_yrs_unl = 0
                    next_mc = None
                    next_retired = 0
                else:
                    next_mc = 1
                    next_retired = 1
                next_created_dt = str(curr["created_date"] or comp_dt_obj.isoformat())[:10]
            else:
                next_orig = "pre_existing_asset"
                next_mc = (curr_mc - 1) if curr_mc is not None else None
                next_retired = 0
                if rec_yrs > 0:
                    while add_years_clamped(comp_dt_obj, rec_yrs) <= today_dt:
                        comp_dt_obj = add_years_clamped(comp_dt_obj, rec_yrs)
                next_created_dt = comp_dt_obj.isoformat()
                if (
                    curr_end_yr is not None
                    and add_years_clamped(comp_dt_obj, rec_yrs).year > curr_end_yr
                    and abs(ongoing_delta) < 1e-9
                ):
                    next_retired = 1

            comp_dt = comp_dt_obj.isoformat()
            comp_yr = comp_dt_obj.year
            next_end_yr = (
                max(curr_end_yr, comp_yr) if curr_end_yr is not None else None
            )
            conn.execute(
                """
                UPDATE capex_items
                SET origin_type = ?, linked_transaction_id = NULL,
                    start_year = ?, target_date = ?, created_date = ?, recurrence_years = ?,
                    end_year = ?, max_cycles = ?, is_retired = ?, version = version + 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    next_orig,
                    comp_yr,
                    comp_dt,
                    next_created_dt,
                    next_rec_yrs_unl,
                    next_end_yr,
                    next_mc,
                    next_retired,
                    now,
                    int(item_id),
                ),
            )

        bump_state_revision("complete_capex_item", conn=conn)
        row = conn.execute("SELECT * FROM capex_items WHERE id = ?", (int(item_id),)).fetchone()
        return _enrich_capex_row_in_conn(conn, row)


def delete_capex_item(
    item_id: int,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT id, version FROM capex_items WHERE id = ?", (item_id,)).fetchone()
        if not curr:
            return False
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on capex_item {item_id}: expected {expected_version}, found {curr['version']}"
            )
        cur = conn.execute("DELETE FROM capex_items WHERE id = ?", (item_id,))
        if cur.rowcount > 0:
            bump_state_revision("delete_capex_item", conn=conn)
            return True
        return False
