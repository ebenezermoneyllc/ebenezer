"""
Unified Single-Register Transactions, Splits, Transfer Mirrors & Statement Import Repository.
"""

from contextlib import nullcontext
from datetime import datetime
import logging
import math
import numbers
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

from ebenezer.config import (
    ASSET_CLASS_CASH, ENTRY_SOURCE_DOWNLOADED, ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
    ENTRY_SOURCE_USER_ENTERED, INVESTMENT_ACCOUNT_TYPES, LIABILITY_ACCOUNT_TYPES,
    RECONCILE_STATUS_ACTIVE, RECONCILE_STATUS_SUPERSEDED, SECURITY_TX_TYPES,
    TX_TYPE_BALANCE_ADJUSTMENT, TX_TYPE_BUY, TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT,
    TX_TYPE_OPENING_CASH, TX_TYPE_REINVEST_DIV, TX_TYPE_SELL, TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT, TX_TYPE_STOCK_SPLIT, TX_TYPE_TRANSFER, VALID_ENTRY_SOURCES,
)
from ebenezer.ticker_metadata import infer_ticker_asset_class
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    ensure_positive_shares_price_available_in_conn,
)
from ebenezer.db.categories_and_payees import (
    auto_learn_payee_rule_in_conn,
    build_register_bucket_where_clause,
    build_register_exact_category_where_clause,
    build_register_parent_category_where_clause,
    build_register_search_where_clause,
    demote_detached_transfer_row_in_conn,
    ensure_register_categories_in_rules_in_conn,
    normalize_spending_or_system_category,
    normalize_transfer_mirror_payee,
    normalize_unlinked_transfer_fields,
)
from ebenezer.db.connection import (
    ConflictError,
    bump_state_revision,
    compute_legacy_raw_statement_fingerprints,
    compute_raw_statement_fingerprint,
    compute_transaction_fingerprint,
    dedupe_or_upgrade_downloaded_tx_in_conn,
    detach_linked_capex_items_in_conn,
    get_active_user_timezone,
    get_db_connection,
    is_real_external_id,
    is_unclaimed_mirror_external_id,
    sync_register_capex_link_in_conn,
    utc_now_iso,
    validate_iso_date,
)
from ebenezer.finance.date_utils import user_today_iso
from ebenezer.market_data import (
    try_seed_register_tickers,
)
from ebenezer.tx_type_inference import (
    infer_cash_tx_type,
    infer_tx_type,
    normalize_security_ticker,
)

logger = logging.getLogger(__name__)

RETIREMENT_DISTRIBUTION_CATEGORIES: Set[str] = {
    "rmd",
    "roth_conversion",
    "sepp_distribution",
}
PRESERVED_TRANSFER_CATEGORIES: Set[str] = RETIREMENT_DISTRIBUTION_CATEGORIES | {
    "contribution",
    "nondeductible_ira_contribution",
}

_DEFAULT_SECURITY_PAYEES: Dict[str, str] = {
    TX_TYPE_BUY: "Buy {ticker}",
    TX_TYPE_SELL: "Sell {ticker}",
    TX_TYPE_REINVEST_DIV: "Reinvest Dividend — {ticker}",
    TX_TYPE_SHARES_IN: "Opening Shares — {ticker}",
    TX_TYPE_SHARES_OUT: "Remove Shares — {ticker}",
    TX_TYPE_STOCK_SPLIT: "Stock Split — {ticker}",
}


def normalize_register_fields(
    tx_type: Optional[str],
    payee: str,
    amount: Optional[float],
    category: str,
    ticker: str,
    asset_class: Optional[str],
    shares_delta: Optional[float],
    price_per_share: float,
    fee: float,
    cost_basis_delta: Optional[float],
    transfer_account_id: Optional[int],
    *,
    raw_action: Optional[str] = None,
    preserve_explicit_security_amount: bool = False,
    allow_negative_cost_basis_delta: bool = False,
) -> Dict[str, Any]:
    norm_sym = normalize_security_ticker(ticker)
    norm_cat = normalize_spending_or_system_category(category, "essential")
    has_explicit_type = bool((tx_type or "").strip())
    allow_zero_sh_basis = bool(
        allow_negative_cost_basis_delta
        and cost_basis_delta is not None
        and abs(float(cost_basis_delta)) >= 0.01
    )
    raw_type = infer_tx_type(
        tx_type=tx_type,
        raw_action=raw_action,
        ticker=norm_sym,
        shares_delta=shares_delta,
        price_per_share=price_per_share,
        amount=amount,
        category=norm_cat,
        transfer_account_id=transfer_account_id,
        demote_unlinked_transfer=not has_explicit_type,
        require_valid_quantities=True,
        allow_zero_shares_basis_adjustment=allow_zero_sh_basis,
    )

    if raw_type != TX_TYPE_TRANSFER and transfer_account_id is not None:
        raise ValueError(
            f"Register entry type '{raw_type}' cannot specify transfer_account_id; use tx_type='transfer'."
        )

    norm_payee = (payee or "").strip()

    if raw_type in SECURITY_TX_TYPES:
        if not norm_sym:
            raise ValueError(f"Register entry type '{raw_type}' requires a security ticker symbol.")
        norm_cls = infer_ticker_asset_class(norm_sym, asset_class)
        raw_sh = float(shares_delta if shares_delta is not None else 0.0)
        norm_price = float(price_per_share or 0.0)
        norm_fee = float(fee or 0.0)
        if norm_price < 0.0 or norm_fee < 0.0:
            raise ValueError("price_per_share and fee must be non-negative.")

        if raw_type == TX_TYPE_BUY:
            abs_sh = abs(raw_sh)
            if abs_sh <= 0.0:
                raise ValueError("Buy entry requires shares > 0.")
            norm_sh = abs_sh
            if (
                preserve_explicit_security_amount
                and amount is not None
                and abs(float(amount)) > 0.0
            ):
                total_cost = round(abs(float(amount)), 2)
                if norm_price == 0.0 and total_cost > norm_fee and abs_sh > 0.0:
                    norm_price = round((total_cost - norm_fee) / abs_sh, 8)
            else:
                total_cost = round(abs_sh * norm_price + norm_fee, 2)
            norm_amt = -total_cost
            norm_basis = total_cost
            if norm_cat == "essential":
                norm_cat = "investment"
        elif raw_type == TX_TYPE_SELL:
            abs_sh = abs(raw_sh)
            if abs_sh <= 0.0:
                raise ValueError("Sell entry requires shares > 0.")
            norm_sh = -abs_sh
            if (
                preserve_explicit_security_amount
                and amount is not None
                and abs(float(amount)) > 0.0
            ):
                proceeds = round(abs(float(amount)), 2)
                if norm_price == 0.0 and abs_sh > 0.0:
                    norm_price = round((proceeds + norm_fee) / abs_sh, 8)
            else:
                proceeds = round(abs_sh * norm_price - norm_fee, 2)
            norm_amt = proceeds
            norm_basis = 0.0
            if norm_cat == "essential":
                norm_cat = "investment"
        elif raw_type == TX_TYPE_REINVEST_DIV:
            abs_sh = abs(raw_sh)
            if abs_sh <= 0.0:
                raise ValueError("Reinvest dividend entry requires shares > 0.")
            norm_sh = abs_sh
            if preserve_explicit_security_amount:
                if cost_basis_delta is not None and float(cost_basis_delta) > 0.0:
                    reinv_val = round(float(cost_basis_delta), 2)
                elif amount is not None and abs(float(amount)) > 0.0:
                    reinv_val = round(abs(float(amount)), 2)
                else:
                    reinv_val = round(abs_sh * norm_price + norm_fee, 2)
                if norm_price == 0.0 and reinv_val > norm_fee and abs_sh > 0.0:
                    norm_price = round((reinv_val - norm_fee) / abs_sh, 8)
            else:
                reinv_val = round(abs_sh * norm_price + norm_fee, 2)
            norm_amt = 0.0
            norm_basis = reinv_val
            if norm_cat == "essential":
                norm_cat = "dividend"
        elif raw_type == TX_TYPE_SHARES_IN:
            abs_sh = abs(raw_sh)
            if abs_sh <= 0.0:
                if (
                    allow_negative_cost_basis_delta
                    and cost_basis_delta is not None
                    and abs(float(cost_basis_delta)) >= 0.01
                ):
                    norm_sh = 0.0
                    norm_amt = 0.0
                    norm_price = 0.0
                    norm_fee = 0.0
                    norm_basis = round(float(cost_basis_delta), 2)
                    if norm_cat == "essential":
                        norm_cat = "adjustment"
                else:
                    raise ValueError("Opening/add shares entry requires shares > 0.")
            else:
                norm_sh = abs_sh
                norm_amt = 0.0
                if cost_basis_delta is not None:
                    raw_cb_delta = float(cost_basis_delta)
                    norm_basis = round(
                        raw_cb_delta if allow_negative_cost_basis_delta else max(0.0, raw_cb_delta),
                        2,
                    )
                    if norm_price == 0.0 and abs_sh > 0.0 and norm_basis > 0.0:
                        norm_price = round(norm_basis / abs_sh, 6)
                else:
                    norm_basis = round(abs_sh * norm_price + norm_fee, 2)
                if norm_cat == "essential":
                    norm_cat = "opening"
        elif raw_type == TX_TYPE_SHARES_OUT:
            abs_sh = abs(raw_sh)
            if abs_sh <= 0.0:
                raise ValueError("Remove shares entry requires shares > 0.")
            norm_sh = -abs_sh
            norm_amt = 0.0
            norm_basis = (
                round(float(cost_basis_delta), 2)
                if (allow_negative_cost_basis_delta and cost_basis_delta is not None)
                else 0.0
            )
            if norm_cat == "essential":
                norm_cat = "transfer"
        else:  # TX_TYPE_STOCK_SPLIT
            if abs(raw_sh) <= 0.0:
                raise ValueError("Stock split entry requires non-zero shares_delta.")
            norm_sh = raw_sh
            norm_amt = 0.0
            norm_price = 0.0
            norm_fee = 0.0
            norm_basis = 0.0
            norm_cat = "adjustment"

        if not norm_payee:
            norm_payee = _DEFAULT_SECURITY_PAYEES[raw_type].format(ticker=norm_sym)
        return {
            "tx_type": raw_type,
            "payee": norm_payee,
            "amount": norm_amt,
            "category": norm_cat,
            "ticker": norm_sym,
            "asset_class": norm_cls,
            "shares_delta": norm_sh,
            "price_per_share": norm_price,
            "fee": norm_fee,
            "cost_basis_delta": norm_basis,
            "transfer_account_id": None,
        }

    # Cash-only register entry types
    if amount is None:
        raise ValueError(f"Register entry type '{raw_type}' requires a numeric amount.")
    raw_amt = float(amount)
    if raw_type == TX_TYPE_CASH_OUT:
        norm_amt = -abs(raw_amt) if raw_amt != 0.0 else 0.0
    elif raw_type == TX_TYPE_CASH_IN:
        norm_amt = abs(raw_amt)
        if norm_cat == "essential":
            norm_cat = "other_inflow"
    elif raw_type == TX_TYPE_TRANSFER:
        norm_amt = raw_amt
        if norm_cat == "essential":
            norm_cat = "transfer"
    elif raw_type == TX_TYPE_OPENING_CASH:
        norm_amt = raw_amt
        norm_cat = "opening"
    else:  # TX_TYPE_BALANCE_ADJUSTMENT
        norm_amt = raw_amt
        norm_cat = "adjustment"

    if not norm_payee:
        if raw_type == TX_TYPE_OPENING_CASH:
            norm_payee = "Opening Cash Balance"
        elif raw_type == TX_TYPE_BALANCE_ADJUSTMENT:
            norm_payee = "Statement Balance Adjustment"
        elif raw_type == TX_TYPE_TRANSFER:
            norm_payee = "Account Transfer"
        else:
            raise ValueError("Payee/description cannot be empty.")

    if (
        raw_type == TX_TYPE_CASH_IN
        and allow_negative_cost_basis_delta
        and norm_sym
        and cost_basis_delta is not None
        and float(cost_basis_delta) < 0.0
        and transfer_account_id is None
    ):
        cash_sym = norm_sym
        cash_cls = infer_ticker_asset_class(norm_sym, asset_class)
        cash_basis = round(float(cost_basis_delta), 2)
    else:
        cash_sym = ""
        cash_cls = ASSET_CLASS_CASH
        cash_basis = 0.0

    return {
        "tx_type": raw_type,
        "payee": norm_payee,
        "amount": round(norm_amt, 2),
        "category": norm_cat,
        "ticker": cash_sym,
        "asset_class": cash_cls,
        "shares_delta": 0.0,
        "price_per_share": 0.0,
        "fee": 0.0,
        "cost_basis_delta": cash_basis,
        "transfer_account_id": int(transfer_account_id) if transfer_account_id is not None else None,
    }


def load_splits_by_tx_ids(
    conn: sqlite3.Connection,
    tx_ids: List[int],
    acct_names: Optional[Dict[int, str]] = None,
) -> Dict[int, List[Dict[str, Any]]]:
    if not tx_ids:
        return {}
    if acct_names is None:
        acct_names = {
            int(r["id"]): str(r["name"])
            for r in conn.execute("SELECT id, name FROM accounts").fetchall()
        }
    ph = ",".join("?" for _ in tx_ids)
    s_rows = conn.execute(
        f"""
        SELECT id, transaction_id, split_order, amount, category, memo,
               transfer_account_id, transfer_tx_id
        FROM transaction_splits
        WHERE transaction_id IN ({ph})
        ORDER BY transaction_id ASC, split_order ASC, id ASC
        """,
        tx_ids,
    ).fetchall()
    out: Dict[int, List[Dict[str, Any]]] = {}
    for sr in s_rows:
        s_item = dict(sr)
        s_t_acct = s_item.get("transfer_account_id")
        s_item["counterpart_account_name"] = (
            acct_names.get(int(s_t_acct), "") if s_t_acct is not None else ""
        )
        out.setdefault(int(s_item["transaction_id"]), []).append(s_item)
    return out


def validate_and_normalize_splits(
    conn: sqlite3.Connection,
    raw_splits: Any,
    parent_account_id: int,
    parent_amount: float,
) -> List[Dict[str, Any]]:
    if not isinstance(raw_splits, list) or len(raw_splits) < 2:
        raise ValueError("A split register entry requires at least 2 split lines.")
    if (
        parent_amount is None
        or isinstance(parent_amount, bool)
        or not isinstance(parent_amount, numbers.Real)
        or not math.isfinite(float(parent_amount))
    ):
        raise ValueError("Parent amount for split entry must be a finite number.")

    parent_cents = int(round(float(parent_amount) * 100))
    normalized: List[Dict[str, Any]] = []
    total_split_cents = 0

    for idx, raw_item in enumerate(raw_splits):
        if hasattr(raw_item, "model_dump"):
            s_dict = raw_item.model_dump()
        elif isinstance(raw_item, dict):
            s_dict = raw_item
        else:
            raise ValueError(f"Split line {idx + 1} must be an object.")

        raw_s_amt = s_dict.get("amount")
        if (
            raw_s_amt is None
            or isinstance(raw_s_amt, bool)
            or not isinstance(raw_s_amt, numbers.Real)
        ):
            raise ValueError(f"Split line {idx + 1} requires a finite numeric amount.")
        raw_amt = float(raw_s_amt)
        if not math.isfinite(raw_amt):
            raise ValueError(f"Split line {idx + 1} amount must be finite.")
        s_cents = int(round(raw_amt * 100))
        if s_cents == 0:
            raise ValueError(f"Split line {idx + 1} must have a non-zero amount.")
        s_amt = round(s_cents / 100.0, 2)
        total_split_cents += s_cents

        s_memo = str(s_dict.get("memo") or "").strip()
        raw_cat = normalize_spending_or_system_category(s_dict.get("category"), "")
        if raw_cat == "split":
            raise ValueError(f"Split line {idx + 1} category cannot be 'split'.")

        raw_t_acct = s_dict.get("transfer_account_id")
        if raw_t_acct is not None:
            if isinstance(raw_t_acct, bool) or (
                isinstance(raw_t_acct, float)
                and (not math.isfinite(raw_t_acct) or not raw_t_acct.is_integer())
            ):
                raise ValueError(
                    f"Split line {idx + 1} transfer_account_id must be a valid integer account ID."
                )
            try:
                cp_id = int(raw_t_acct)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Split line {idx + 1} transfer_account_id must be a valid integer account ID."
                ) from exc
            if cp_id == int(parent_account_id):
                raise ValueError("Cannot transfer from an account to itself in a split line.")
            cp_row = conn.execute("SELECT id, name FROM accounts WHERE id = ?", (cp_id,)).fetchone()
            if not cp_row:
                raise ValueError(f"Split line {idx + 1} transfer counterpart account id={cp_id} does not exist.")
            s_cat = raw_cat if raw_cat in PRESERVED_TRANSFER_CATEGORIES else "transfer"
            s_t_acct: Optional[int] = cp_id
        else:
            if not raw_cat:
                s_cat = "other_inflow" if s_cents > 0 else "essential"
            else:
                s_cat = raw_cat
            s_t_acct = None

        normalized.append(
            {
                "split_order": idx,
                "amount": s_amt,
                "amount_cents": s_cents,
                "category": s_cat,
                "memo": s_memo,
                "transfer_account_id": s_t_acct,
            }
        )

    if total_split_cents != parent_cents:
        raise ValueError(
            f"Split amounts sum to ${total_split_cents / 100.0:,.2f}, "
            f"which does not equal register entry total ${parent_cents / 100.0:,.2f}."
        )
    return normalized


def _resolve_mirror_payee(conn: sqlite3.Connection, account_id: int, raw_payee: str) -> str:
    row = conn.execute("SELECT name FROM accounts WHERE id = ?", (int(account_id),)).fetchone()
    return normalize_transfer_mirror_payee(raw_payee, str(row["name"] or "") if row else "")


def _assert_unique_tx_fingerprint(
    conn: sqlite3.Connection,
    fp: str,
    exclude_id: Optional[int] = None,
    msg: str = "Duplicate counterpart transfer entry detected (matching account, date, amount, and payee).",
) -> None:
    if exclude_id is None:
        clash = conn.execute("SELECT id FROM transactions WHERE fingerprint = ?", (fp,)).fetchone()
    else:
        clash = conn.execute("SELECT id FROM transactions WHERE fingerprint = ? AND id != ?", (fp, exclude_id)).fetchone()
    if clash is not None:
        raise ValueError(msg)


def insert_paired_transfer_mirror_in_conn(
    conn: sqlite3.Connection,
    *,
    account_id: int,
    posted_date: str,
    payee: str,
    amount: float,
    category: str,
    transfer_account_id: int,
    transfer_tx_id: int,
    memo: str,
    external_id: str,
    now: str,
    entry_source: str = ENTRY_SOURCE_USER_ENTERED,
    assert_unique_fp: bool = False,
) -> int:
    """
    Canonical paired-transfer mirror `INSERT` (`DRY-6` / `P1-05`) shared across
    `transactions.py` and `reconcile_and_capex.py`. Always initializes `reconciled = 0`
    so creating a transfer in Account A never corrupts Account B's statement watermark.
    """
    mirror_fp = compute_transaction_fingerprint(
        account_id=int(account_id),
        posted_date=posted_date,
        amount=float(amount),
        payee=payee,
        external_id=external_id,
        tx_type=TX_TYPE_TRANSFER,
    )
    if assert_unique_fp:
        _assert_unique_tx_fingerprint(conn, mirror_fp)
    m_cur = conn.execute(
        """
        INSERT INTO transactions (
            account_id, posted_date, tx_type, payee, amount, category,
            ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
            transfer_account_id, transfer_tx_id, reconciled, is_split,
            entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
            memo, external_id, fingerprint, version, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, '', 'cash', 0.0, 0.0, 0.0, 0.0, ?, ?, 0, 0, ?, 'active', NULL, '', ?, ?, ?, 1, ?)
        """,
        (
            int(account_id), posted_date, TX_TYPE_TRANSFER, payee, float(amount), category,
            int(transfer_account_id), int(transfer_tx_id), entry_source, memo, external_id, mirror_fp, now,
        ),
    )
    return int(m_cur.lastrowid)


def cleanup_detached_counterpart_in_conn(
    conn: sqlite3.Connection,
    mirror_tx_id: int,
    parent_tx_id: int,
    now: str,
    *,
    parent_was_liability: Optional[bool] = None,
) -> None:
    """
    Canonical counterpart detachment helper (`DRY-11` / `P0-04`):
      - Unlinks split parents (`is_split=1`) without deleting them;
      - Demotes `downloaded` / statement-backed rows (`raw_statement_fingerprint` or real `FITID`)
        into unlinked `cash_in`/`cash_out` entries via `demote_detached_transfer_row_in_conn` so
        statement `FITID` provenance is never deleted;
      - Deletes synthetic unclaimed manual mirror rows.
    """
    m_row = conn.execute(
        """
        SELECT id, account_id, posted_date, tx_type, payee, amount, category, ticker, shares_delta,
               is_split, entry_source, external_id, raw_statement_fingerprint, fingerprint
        FROM transactions WHERE id = ?
        """,
        (int(mirror_tx_id),),
    ).fetchone()
    if m_row is None:
        return
    m_id = int(m_row["id"])
    if int(m_row["is_split"] or 0) == 1:
        conn.execute(
            "UPDATE transaction_splits SET transfer_account_id = NULL, transfer_tx_id = NULL WHERE transaction_id = ? AND transfer_tx_id = ?",
            (m_id, int(parent_tx_id)),
        )
        conn.execute("UPDATE transactions SET version = version + 1, updated_at = ? WHERE id = ?", (now, m_id))
        return
    is_synthetic_mirror = (
        is_unclaimed_mirror_external_id(m_row["external_id"])
        and str(m_row["entry_source"] or "").strip().lower() != ENTRY_SOURCE_DOWNLOADED
        and not bool(str(m_row["raw_statement_fingerprint"] or "").strip())
    )
    if not is_synthetic_mirror:
        eff_parent_liab = parent_was_liability
        if eff_parent_liab is None:
            p_acct = conn.execute(
                """
                SELECT a.account_type
                FROM transactions t
                JOIN accounts a ON a.id = t.account_id
                WHERE t.id = ?
                """,
                (int(parent_tx_id),),
            ).fetchone()
            eff_parent_liab = (
                str(p_acct["account_type"] or "").strip().lower() in LIABILITY_ACCOUNT_TYPES
                if p_acct is not None
                else False
            )
        demote_detached_transfer_row_in_conn(
            conn,
            m_row,
            now,
            counterpart_was_liability=bool(eff_parent_liab),
        )
    else:
        conn.execute("DELETE FROM transactions WHERE id = ?", (m_id,))


def _sync_split_rows_and_mirrors(
    conn: sqlite3.Connection,
    *,
    tx_id: int,
    parent_account_id: int,
    posted_date: str,
    payee: str,
    parent_memo: str,
    external_id: Optional[str],
    normalized_splits: List[Dict[str, Any]],
    now: str,
    old_direct_mirror_id: Optional[int] = None,
    old_direct_transfer_account_id: Optional[int] = None,
    old_direct_amount: float = 0.0,
    old_parent_was_liability: Optional[bool] = None,
) -> None:
    old_split_rows = conn.execute(
        "SELECT transfer_account_id, transfer_tx_id, amount FROM transaction_splits WHERE transaction_id = ? AND (transfer_account_id IS NOT NULL OR transfer_tx_id IS NOT NULL) ORDER BY split_order ASC, id ASC",
        (tx_id,),
    ).fetchall()
    reusable_mirrors_by_acct: Dict[int, List[Tuple[int, sqlite3.Row, int]]] = {}
    all_old_mirror_ids: List[int] = []
    unmirrored_s2s_by_acct: Dict[int, List[int]] = {}
    if old_direct_mirror_id is not None:
        dm_id = int(old_direct_mirror_id)
        dm_row = conn.execute("SELECT * FROM transactions WHERE id = ?", (dm_id,)).fetchone()
        if dm_row is not None:
            all_old_mirror_ids.append(dm_id)
            if int(dm_row["is_split"] or 0) == 0:
                cp_dm = (
                    int(old_direct_transfer_account_id)
                    if old_direct_transfer_account_id is not None
                    else int(dm_row["account_id"])
                )
                if int(dm_row["account_id"]) == cp_dm:
                    dm_cents = int(round(float(old_direct_amount) * 100))
                    reusable_mirrors_by_acct.setdefault(cp_dm, []).append((dm_id, dm_row, dm_cents))
    for om in old_split_rows:
        om_cents = int(round(float(om["amount"]) * 100))
        if om["transfer_tx_id"] is not None:
            m_id = int(om["transfer_tx_id"])
            all_old_mirror_ids.append(m_id)
            if om["transfer_account_id"] is not None:
                cp_old = int(om["transfer_account_id"])
                cand_row = conn.execute(
                    "SELECT * FROM transactions WHERE id = ? AND account_id = ?", (m_id, cp_old)
                ).fetchone()
                if cand_row is not None:
                    reusable_mirrors_by_acct.setdefault(cp_old, []).append((m_id, cand_row, om_cents))
        elif om["transfer_account_id"] is not None:
            unmirrored_s2s_by_acct.setdefault(int(om["transfer_account_id"]), []).append(om_cents)

    xfer_indices_by_acct: Dict[int, List[Tuple[int, int]]] = {}
    for idx, sp in enumerate(normalized_splits):
        if sp["transfer_account_id"] is not None:
            sp_cents = int(sp.get("amount_cents", round(float(sp["amount"]) * 100)))
            xfer_indices_by_acct.setdefault(int(sp["transfer_account_id"]), []).append((idx, sp_cents))

    split_assignments: Dict[int, Tuple[str, Optional[Tuple[int, sqlite3.Row]]]] = {}
    for cp_id_int, idx_cents_list in xfer_indices_by_acct.items():
        s2s_pool = unmirrored_s2s_by_acct.get(cp_id_int, [])
        mir_pool = reusable_mirrors_by_acct.get(cp_id_int, [])
        for idx, sp_cents in idx_cents_list:
            if idx not in split_assignments and sp_cents in s2s_pool:
                s2s_pool.remove(sp_cents)
                split_assignments[idx] = ("unmirrored", None)
        for idx, sp_cents in idx_cents_list:
            if idx in split_assignments:
                continue
            match_pos = next((p for p, item in enumerate(mir_pool) if item[2] == sp_cents), None)
            if match_pos is not None:
                m_id, cand_row, _ = mir_pool.pop(match_pos)
                split_assignments[idx] = ("reuse", (m_id, cand_row))
        for idx, _ in idx_cents_list:
            if idx not in split_assignments and s2s_pool:
                s2s_pool.pop(0)
                split_assignments[idx] = ("unmirrored", None)
        for idx, _ in idx_cents_list:
            if idx not in split_assignments and mir_pool:
                m_id, cand_row, _ = mir_pool.pop(0)
                split_assignments[idx] = ("reuse", (m_id, cand_row))

    conn.execute("DELETE FROM transaction_splits WHERE transaction_id = ?", (tx_id,))
    mirror_payee = _resolve_mirror_payee(conn, int(parent_account_id), payee)
    reused_mirror_ids: Set[int] = set()
    for idx, sp in enumerate(normalized_splits):
        sp_cur = conn.execute(
            "INSERT INTO transaction_splits (transaction_id, split_order, amount, category, memo, transfer_account_id, transfer_tx_id) VALUES (?, ?, ?, ?, ?, ?, NULL)",
            (tx_id, int(sp["split_order"]), float(sp["amount"]), str(sp["category"]), str(sp["memo"]), sp["transfer_account_id"]),
        )
        split_id = int(sp_cur.lastrowid)
        cp_id = sp["transfer_account_id"]
        if cp_id is not None:
            cp_id_int = int(cp_id)
            mirror_amt = round(-float(sp["amount"]), 2)
            mirror_memo = str(sp["memo"]) if sp["memo"] else parent_memo
            sp_cat = str(sp.get("category") or "").strip().lower()
            mirror_cat = sp_cat if sp_cat in PRESERVED_TRANSFER_CATEGORIES else "transfer"
            action, reuse_pair = split_assignments.get(idx, ("insert_new", None))
            if action == "unmirrored":
                mirror_tx_id: Optional[int] = None
            elif action == "reuse" and reuse_pair is not None:
                cand_m_id, cand_row = reuse_pair
                m_ext = cand_row["external_id"] or f"split-transfer-mirror-{tx_id}-{split_id}"
                cand_fp = compute_transaction_fingerprint(
                    account_id=cp_id_int, posted_date=posted_date, amount=mirror_amt,
                    payee=mirror_payee, external_id=m_ext, tx_type=TX_TYPE_TRANSFER,
                )
                if conn.execute(
                    "SELECT id FROM transactions WHERE fingerprint = ? AND id != ?", (cand_fp, cand_m_id)
                ).fetchone() is not None:
                    m_ext = f"{m_ext}:{split_id}"
                    cand_fp = compute_transaction_fingerprint(
                        account_id=cp_id_int, posted_date=posted_date, amount=mirror_amt,
                        payee=mirror_payee, external_id=m_ext, tx_type=TX_TYPE_TRANSFER,
                    )
                    _assert_unique_tx_fingerprint(conn, cand_fp, exclude_id=cand_m_id)
                conn.execute(
                    """
                    UPDATE transactions
                    SET posted_date = ?, tx_type = ?, payee = ?, amount = ?, category = ?,
                        transfer_account_id = ?, transfer_tx_id = ?,
                        memo = ?, external_id = ?, fingerprint = ?, is_split = 0,
                        version = version + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (posted_date, TX_TYPE_TRANSFER, mirror_payee, mirror_amt, mirror_cat, int(parent_account_id), tx_id, mirror_memo, m_ext, cand_fp, now, cand_m_id),
                )
                reused_mirror_ids.add(cand_m_id)
                mirror_tx_id = cand_m_id
            else:
                mirror_ext = f"{external_id}:split-mirror:{split_id}" if external_id else f"split-transfer-mirror-{tx_id}-{split_id}"
                mirror_tx_id = insert_paired_transfer_mirror_in_conn(
                    conn, account_id=cp_id_int, posted_date=posted_date, payee=mirror_payee,
                    amount=mirror_amt, category=mirror_cat, transfer_account_id=int(parent_account_id),
                    transfer_tx_id=tx_id, memo=mirror_memo, external_id=mirror_ext, now=now,
                    assert_unique_fp=True,
                )
            if mirror_tx_id is not None:
                conn.execute("UPDATE transaction_splits SET transfer_tx_id = ? WHERE id = ?", (mirror_tx_id, split_id))

    for old_m_id in all_old_mirror_ids:
        if old_m_id not in reused_mirror_ids:
            cleanup_detached_counterpart_in_conn(
                conn,
                old_m_id,
                tx_id,
                now,
                parent_was_liability=old_parent_was_liability,
            )

VALID_TX_SORT_COLUMNS = frozenset({"date", "payee", "category", "amount"})
VALID_TX_SORT_DIRS = frozenset({"asc", "desc"})


def _resolve_tx_order_sql(
    sort_by: Optional[str] = "date",
    sort_dir: Optional[str] = "desc",
    *,
    alias: str = "t.",
) -> Tuple[str, str, str]:
    clean_by = str(sort_by or "date").strip().lower()
    if clean_by not in VALID_TX_SORT_COLUMNS:
        raise ValueError(
            f"Invalid sort_by '{sort_by}'. Expected one of {sorted(VALID_TX_SORT_COLUMNS)}."
        )
    clean_dir = str(sort_dir or "desc").strip().lower()
    if clean_dir not in VALID_TX_SORT_DIRS:
        raise ValueError(
            f"Invalid sort_dir '{sort_dir}'. Expected one of {sorted(VALID_TX_SORT_DIRS)}."
        )
    sql_dir = "ASC" if clean_dir == "asc" else "DESC"
    if clean_by == "date":
        order_sql = f"{alias}posted_date {sql_dir}, {alias}id {sql_dir}"
    elif clean_by == "payee":
        order_sql = f"EB_LOWER(COALESCE({alias}payee, '')) {sql_dir}, {alias}posted_date DESC, {alias}id DESC"
    elif clean_by == "category":
        order_sql = f"EB_LOWER(COALESCE({alias}category, '')) {sql_dir}, {alias}posted_date DESC, {alias}id DESC"
    else:
        order_sql = f"{alias}amount {sql_dir}, {alias}posted_date DESC, {alias}id DESC"
    return clean_by, clean_dir, order_sql


def _query_transactions_core(
    account_id: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    category: Optional[str] = None,
    bucket: Optional[str] = None,
    search: Optional[str] = None,
    include_superseded: bool = True,
    include_closed: bool = True,
    sort_by: str = "date",
    sort_dir: str = "desc",
    offset: int = 0,
    limit: int = 500,
    per_account_limit: Optional[int] = None,
    max_limit: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    ledger: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], int, int]:
    limit_i = int(limit)
    offset_i = int(offset)
    if limit_i < 1:
        raise ValueError("limit must be >= 1.")
    if max_limit is not None and limit_i > int(max_limit):
        raise ValueError(f"limit must be <= {int(max_limit)}.")
    if offset_i < 0:
        raise ValueError("offset must be >= 0.")

    _, _, order_sql_t = _resolve_tx_order_sql(sort_by, sort_dir, alias="t.")
    _, _, order_sql_sub = _resolve_tx_order_sql(sort_by, sort_dir, alias="")

    norm_start = validate_iso_date(start_date, "start_date")
    norm_end = validate_iso_date(end_date, "end_date")
    if norm_start is not None and norm_end is not None and norm_start > norm_end:
        raise ValueError("start_date cannot be after end_date.")

    base_where_clauses: List[str] = []
    base_where_params: List[Any] = []
    if account_id is not None:
        base_where_clauses.append("t.account_id = ?")
        base_where_params.append(int(account_id))
    elif not include_closed:
        base_where_clauses.append("COALESCE(a.is_closed, 0) = 0")
    if not include_superseded:
        base_where_clauses.append("COALESCE(t.reconcile_status, 'active') != 'superseded'")

    cat_clean = str(category or "").strip().lower()
    if cat_clean.startswith("parent:"):
        parent_key = cat_clean[len("parent:") :].strip()
        cat_sql, cat_params = build_register_parent_category_where_clause(parent_key)
        base_where_clauses.append(cat_sql)
        base_where_params.extend(cat_params)
    else:
        if cat_clean.startswith("exact:"):
            cat_clean = cat_clean[len("exact:") :].strip()
        if cat_clean:
            cat_sql, cat_params = build_register_exact_category_where_clause(cat_clean)
            base_where_clauses.append(cat_sql)
            base_where_params.extend(cat_params)

    bucket_clean = str(bucket or "").strip().lower()
    s_clauses, s_params = build_register_search_where_clause(search)
    base_where_clauses.extend(s_clauses)
    base_where_params.extend(s_params)

    resolved_ledger = ledger if ledger is not None else compute_account_ledgers(db_path=db_path)
    today_iso = str(
        resolved_ledger.get("as_of_date")
        or user_today_iso(get_active_user_timezone(db_path=db_path))
    )[:10]
    running_map = resolved_ledger["running_cash_by_tx_id"]
    acct_names = resolved_ledger["acct_names_by_id"]

    hidden_after_end_count = 0
    split_mirror_ids: Set[int] = set()
    with get_db_connection(db_path=db_path, write=False) as conn:
        if bucket_clean and bucket_clean != "all":
            b_sql, b_params = build_register_bucket_where_clause(conn, bucket_clean)
            base_where_clauses.append(b_sql)
            base_where_params.extend(b_params)

        where_clauses: List[str] = list(base_where_clauses)
        where_params: List[Any] = list(base_where_params)
        if norm_start is not None:
            where_clauses.append("t.posted_date >= ?")
            where_params.append(norm_start)
        if norm_end is not None:
            where_clauses.append("t.posted_date <= ?")
            where_params.append(norm_end)
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        if norm_end is not None:
            after_clauses = [*base_where_clauses, "SUBSTR(t.posted_date, 1, 10) > ?"]
            after_params = [*base_where_params, norm_end]
            after_where_sql = f"WHERE {' AND '.join(after_clauses)}"
            after_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM transactions t
                JOIN accounts a ON a.id = t.account_id
                {after_where_sql}
                """,
                after_params,
            ).fetchone()
            hidden_after_end_count = int(after_row["cnt"]) if after_row else 0

        if account_id is None and per_account_limit is not None and int(per_account_limit) > 0:
            per_lim_i = int(per_account_limit)
            cnt_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt FROM (
                    SELECT ROW_NUMBER() OVER (
                        PARTITION BY t.account_id
                        ORDER BY t.posted_date DESC, t.id DESC
                    ) AS _rn
                    FROM transactions t
                    JOIN accounts a ON a.id = t.account_id
                    {where_sql}
                )
                WHERE _rn <= ?
                """,
                [*where_params, per_lim_i],
            ).fetchone()
            total_count = int(cnt_row["cnt"]) if cnt_row else 0
            rows = conn.execute(
                f"""
                SELECT * FROM (
                    SELECT t.*, a.name AS account_name, a.account_type,
                           ROW_NUMBER() OVER (
                               PARTITION BY t.account_id
                               ORDER BY {order_sql_t}
                           ) AS _rn
                    FROM transactions t
                    JOIN accounts a ON a.id = t.account_id
                    {where_sql}
                )
                WHERE _rn <= ?
                ORDER BY {order_sql_sub}
                LIMIT ? OFFSET ?
                """,
                [*where_params, per_lim_i, limit_i, offset_i],
            ).fetchall()
        else:
            cnt_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM transactions t
                JOIN accounts a ON a.id = t.account_id
                {where_sql}
                """,
                where_params,
            ).fetchone()
            total_count = int(cnt_row["cnt"]) if cnt_row else 0
            rows = conn.execute(
                f"""
                SELECT t.*, a.name AS account_name, a.account_type
                FROM transactions t
                JOIN accounts a ON a.id = t.account_id
                {where_sql}
                ORDER BY {order_sql_t}
                LIMIT ? OFFSET ?
                """,
                [*where_params, limit_i, offset_i],
            ).fetchall()

        if any(int(r["is_split"] or 0) == 0 for r in rows):
            split_mirror_ids = {
                int(mr[0])
                for mr in conn.execute(
                    "SELECT DISTINCT transfer_tx_id FROM transaction_splits WHERE transfer_tx_id IS NOT NULL"
                ).fetchall()
            }
        split_tx_ids = [int(r["id"]) for r in rows if int(r["is_split"] or 0) == 1]
        splits_by_tx = load_splits_by_tx_ids(conn, split_tx_ids, acct_names=acct_names)

    out: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item.pop("_rn", None)
        tx_id = int(item["id"])
        is_sp_m = tx_id in split_mirror_ids
        out.append(
            _hydrate_register_tx_dict(
                item,
                tx_id=tx_id,
                is_sp_mirror=is_sp_m,
                splits_for_tx=splits_by_tx.get(tx_id, []),
                running_map=running_map,
                today_iso=today_iso,
                acct_names=acct_names,
            )
        )
    return out, total_count, hidden_after_end_count


def _hydrate_register_tx_dict(
    item: Dict[str, Any],
    *,
    tx_id: int,
    is_sp_mirror: bool,
    splits_for_tx: List[Dict[str, Any]],
    running_map: Mapping[int, float],
    today_iso: str,
    acct_names: Mapping[int, str],
) -> Dict[str, Any]:
    is_sp = bool(item.get("is_split", 0))
    item["reconciled"] = bool(item.get("reconciled", 0))
    item["is_split"] = is_sp
    item["is_split_mirror_leg"] = bool(not is_sp and is_sp_mirror)
    item["splits"] = splits_for_tx if is_sp else []
    item["entry_source"] = str(item.get("entry_source") or ENTRY_SOURCE_USER_ENTERED)
    item["reconcile_status"] = str(item.get("reconcile_status") or RECONCILE_STATUS_ACTIVE)
    item["superseded_by_tx_id"] = (
        int(item["superseded_by_tx_id"]) if item.get("superseded_by_tx_id") is not None else None
    )
    item["reconcile_bridge_window"] = str(item.get("reconcile_bridge_window") or "")
    item["running_cash"] = float(running_map.get(tx_id, 0.0))
    item["is_upcoming"] = bool(str(item["posted_date"])[:10] > today_iso)
    t_acct = item.get("transfer_account_id")
    item["counterpart_account_name"] = acct_names.get(int(t_acct), "") if t_acct is not None else ""
    return item


def list_transactions(
    account_id: Optional[int] = None,
    limit: int = 500,
    offset: int = 0,
    per_account_limit: Optional[int] = None,
    include_superseded: bool = True,
    sort_by: str = "date",
    sort_dir: str = "desc",
    db_path: Optional[Union[str, Path]] = None,
    *,
    ledger: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Lists unified register entries annotated with chronological `running_cash` and `is_split_mirror_leg`."""
    rows, _, _ = _query_transactions_core(
        account_id=account_id,
        include_superseded=include_superseded,
        sort_by=sort_by,
        sort_dir=sort_dir,
        offset=offset,
        limit=limit,
        per_account_limit=per_account_limit,
        max_limit=None,
        db_path=db_path,
        ledger=ledger,
    )
    return rows


def query_transactions(
    account_id: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    category: Optional[str] = None,
    bucket: Optional[str] = None,
    search: Optional[str] = None,
    include_superseded: bool = False,
    include_closed: bool = True,
    sort_by: str = "date",
    sort_dir: str = "desc",
    offset: int = 0,
    limit: int = 250,
    max_limit: int = 5000,
    db_path: Optional[Union[str, Path]] = None,
    *,
    ledger: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Queries filtered register entries with sort and pagination metadata (`total_count`, `truncated`, `hidden_after_end_count`)."""
    norm_sort_by, norm_sort_dir, _ = _resolve_tx_order_sql(sort_by, sort_dir)
    offset_i = int(offset)
    rows, total_count, hidden_after_end_count = _query_transactions_core(
        account_id=account_id,
        start_date=start_date,
        end_date=end_date,
        category=category,
        bucket=bucket,
        search=search,
        include_superseded=include_superseded,
        include_closed=include_closed,
        sort_by=norm_sort_by,
        sort_dir=norm_sort_dir,
        offset=offset_i,
        limit=limit,
        per_account_limit=None,
        max_limit=max_limit,
        db_path=db_path,
        ledger=ledger,
    )
    return {
        "transactions": rows,
        "total_count": total_count,
        "truncated": bool((offset_i + len(rows)) < total_count),
        "hidden_after_end_count": hidden_after_end_count,
        "sort_by": norm_sort_by,
        "sort_dir": norm_sort_dir,
    }


def create_transaction(
    account_id: int,
    posted_date: str,
    payee: str = "",
    amount: Optional[float] = None,
    category: str = "essential",
    memo: str = "",
    external_id: Optional[str] = None,
    recurrence_years: int = 0,
    ongoing_annual_spend_delta: float = 0.0,
    tx_type: Optional[str] = None,
    ticker: str = "",
    asset_class: Optional[str] = None,
    shares_delta: Optional[float] = None,
    price_per_share: float = 0.0,
    fee: float = 0.0,
    cost_basis_delta: Optional[float] = None,
    transfer_account_id: Optional[int] = None,
    splits: Optional[List[Any]] = None,
    reconciled: bool = False,
    entry_source: Optional[str] = None,
    reconcile_bridge_window: str = "",
    allow_duplicate_skip: bool = False,
    bump_revision: bool = True,
    preserve_explicit_security_amount: bool = False,
    allow_negative_cost_basis_delta: bool = False,
    batch_occurrence_index: int = 0,
    capex_link: Optional[Mapping[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    raw_statement_payee: Optional[str] = None,
    conn: Optional[sqlite3.Connection] = None,
    skip_market_seed: bool = False,
) -> Dict[str, Any]:
    """
    Atomically inserts an entry into `transactions` (supporting cash, securities, paired transfers,
    multi-leg split entries, and CapEx auto-linking). Seeds empirical EOD market data automatically
    when a security ticker is used.
    """
    norm_date = posted_date.strip()[:10]
    if len(norm_date) != 10:
        raise ValueError(f"Invalid posted_date '{posted_date}'. Expected YYYY-MM-DD.")
    datetime.strptime(norm_date, "%Y-%m-%d")

    has_splits = splits is not None
    if has_splits:
        norm_sym_probe = normalize_security_ticker(ticker)
        raw_type_probe = (tx_type or "").strip().lower()
        if (
            raw_type_probe in SECURITY_TX_TYPES
            or bool(norm_sym_probe)
            or abs(float(shares_delta or 0.0)) > 0.0
        ):
            raise ValueError("Split lines are supported only on cash register entries, not security trades.")
        if raw_type_probe in (TX_TYPE_OPENING_CASH, TX_TYPE_BALANCE_ADJUSTMENT):
            raise ValueError("Split lines are supported only on cash inflows and outflows.")
        if transfer_account_id is not None:
            raise ValueError(
                "A split register entry must specify transfer_account_id on individual split lines, not on the parent entry."
            )
        if not raw_type_probe or raw_type_probe == TX_TYPE_TRANSFER:
            eff_create_type: Optional[str] = infer_cash_tx_type(amount)
        else:
            eff_create_type = tx_type
    else:
        eff_create_type = tx_type

    norm = normalize_register_fields(
        tx_type=eff_create_type,
        payee=payee,
        amount=amount,
        category="split" if has_splits else category,
        ticker=ticker,
        asset_class=asset_class,
        shares_delta=shares_delta,
        price_per_share=price_per_share,
        fee=fee,
        cost_basis_delta=cost_basis_delta,
        transfer_account_id=None if has_splits else transfer_account_id,
        preserve_explicit_security_amount=preserve_explicit_security_amount,
        allow_negative_cost_basis_delta=allow_negative_cost_basis_delta,
    )
    if has_splits:
        norm["category"] = "split"
        norm["transfer_account_id"] = None
        norm["tx_type"] = infer_cash_tx_type(float(norm["amount"]))
    elif norm["tx_type"] == TX_TYPE_TRANSFER and norm["transfer_account_id"] is None:
        raise ValueError(
            "Transfer register entries require a counterpart transfer_account_id; "
            "use tx_type='cash_in' or 'cash_out' for external transfers."
        )

    if norm["transfer_account_id"] is not None and int(norm["transfer_account_id"]) == int(account_id):
        raise ValueError("Cannot transfer from an account to itself.")

    if norm["ticker"]:
        if not re.match(r"^[A-Z0-9._\-^:/]{1,32}$", norm["ticker"]):
            raise ValueError(f"Invalid ticker symbol '{norm['ticker']}'.")
        if not skip_market_seed and conn is None:
            try_seed_register_tickers([norm["ticker"]], db_path=db_path)
        if (
            norm["tx_type"] != TX_TYPE_STOCK_SPLIT
            and float(norm["shares_delta"] or 0.0) > 1e-9
        ):
            with (
                nullcontext(conn)
                if conn is not None
                else get_db_connection(db_path=db_path, write=False)
            ) as rconn_chk:
                ensure_positive_shares_price_available_in_conn(rconn_chk, norm)

    if entry_source is not None:
        eff_entry_source = str(entry_source).strip().lower()
        if eff_entry_source not in VALID_ENTRY_SOURCES:
            raise ValueError(
                f"Invalid entry_source '{entry_source}'. Expected one of {sorted(VALID_ENTRY_SOURCES)}."
            )
    elif norm["tx_type"] in (TX_TYPE_OPENING_CASH, TX_TYPE_BALANCE_ADJUSTMENT):
        eff_entry_source = ENTRY_SOURCE_SYSTEM_ADJUSTMENT
    else:
        eff_entry_source = ENTRY_SOURCE_USER_ENTERED

    clean_bridge_window = str(reconcile_bridge_window or "").strip()
    occ = max(0, int(batch_occurrence_index))
    clean_ext_base = str(external_id).strip() if external_id is not None else ""
    ext_or_none: Optional[str] = clean_ext_base if clean_ext_base else None
    stored_ext: Optional[str] = (
        (f"{ext_or_none}#occ:{occ}" if ext_or_none else f"occ:{occ}")
        if occ > 0
        else ext_or_none
    )

    fp = compute_transaction_fingerprint(
        account_id=account_id,
        posted_date=norm_date,
        amount=norm["amount"],
        payee=norm["payee"],
        external_id=stored_ext,
        tx_type=norm["tx_type"],
        ticker=norm["ticker"],
        shares_delta=norm["shares_delta"],
    )
    dl_fp = compute_transaction_fingerprint(
        account_id=account_id,
        posted_date=norm_date,
        amount=norm["amount"],
        payee=norm["payee"],
        external_id=f"dl:{stored_ext or fp[:16]}",
        tx_type=norm["tx_type"],
        ticker=norm["ticker"],
        shares_delta=norm["shares_delta"],
    )
    is_dl_create = eff_entry_source == ENTRY_SOURCE_DOWNLOADED
    raw_stmt_amt: Optional[float] = round(float(norm["amount"]), 2) if is_dl_create else None
    raw_stmt_payee_c = " ".join(str(raw_statement_payee or "").strip().split()) or norm["payee"]
    raw_stmt_fp = (
        compute_raw_statement_fingerprint(
            account_id=0,
            posted_date=norm_date,
            tx_type=norm["tx_type"],
            amount=float(norm["amount"]),
            payee=raw_stmt_payee_c,
            external_id=stored_ext,
            ticker=norm["ticker"],
            shares_delta=float(norm["shares_delta"]),
        )
        if is_dl_create
        else ""
    )
    legacy_raw_stmt_fps = (
        compute_legacy_raw_statement_fingerprints(
            account_id=int(account_id),
            posted_date=norm_date,
            tx_type=norm["tx_type"],
            amount=float(norm["amount"]),
            payee=raw_stmt_payee_c,
            external_id=stored_ext,
            ticker=norm["ticker"],
            shares_delta=float(norm["shares_delta"]),
        )
        if is_dl_create
        else ()
    )
    now = utc_now_iso()

    with (
        nullcontext(conn)
        if conn is not None
        else get_db_connection(db_path=db_path, write=True)
    ) as active_conn:
        acct = active_conn.execute("SELECT id, name FROM accounts WHERE id = ?", (account_id,)).fetchone()
        if not acct:
            raise ValueError(f"Account id={account_id} does not exist.")

        normalized_splits: List[Dict[str, Any]] = []
        if has_splits:
            normalized_splits = validate_and_normalize_splits(
                active_conn,
                splits,
                parent_account_id=int(account_id),
                parent_amount=float(norm["amount"]),
            )

        counterpart_acct = None
        if norm["transfer_account_id"] is not None:
            counterpart_acct = active_conn.execute(
                "SELECT id, name FROM accounts WHERE id = ?",
                (int(norm["transfer_account_id"]),),
            ).fetchone()
            if not counterpart_acct:
                raise ValueError(f"Transfer counterpart account id={norm['transfer_account_id']} does not exist.")

        existing, fp, upgrade_user_entry = dedupe_or_upgrade_downloaded_tx_in_conn(
            active_conn,
            account_id=int(account_id),
            fp=fp,
            dl_fp=dl_fp,
            raw_stmt_fp=raw_stmt_fp,
            alt_raw_stmt_fps=legacy_raw_stmt_fps,
            is_dl_create=is_dl_create,
            allow_duplicate_skip=allow_duplicate_skip,
            occ=occ,
            real_ext_id=stored_ext if is_real_external_id(stored_ext) else None,
            is_security=bool(norm["ticker"]),
            tx_type=norm["tx_type"],
            ticker=norm["ticker"],
            shares_delta=float(norm["shares_delta"]),
            incoming_amt=float(norm["amount"]),
            norm_date=norm_date,
            bump_revision=bump_revision,
            now=now,
        )

        if existing:
            if allow_duplicate_skip:
                res = dict(existing)
                res["reconciled"] = bool(res.get("reconciled", 0))
                res["is_split"] = bool(res.get("is_split", 0))
                res["splits"] = (
                    load_splits_by_tx_ids(active_conn, [int(res["id"])]).get(int(res["id"]), [])
                    if res["is_split"]
                    else []
                )
                res["deduplicated"] = True
                res["upgraded_user_entry"] = upgrade_user_entry
                return res
            raise ValueError("Duplicate register entry detected (matching account, date, amount/shares, and payee).")

        reconciled_int = 1 if reconciled else 0
        clean_memo = memo.strip()
        cur = active_conn.execute(
            """
            INSERT INTO transactions (
                account_id, posted_date, tx_type, payee, amount, category,
                ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                transfer_account_id, transfer_tx_id, reconciled, is_split,
                entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                memo, external_id, raw_statement_fingerprint, raw_statement_amount, fingerprint, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, 'active', NULL, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                int(account_id),
                norm_date,
                norm["tx_type"],
                norm["payee"],
                float(norm["amount"]),
                norm["category"],
                norm["ticker"],
                norm["asset_class"],
                float(norm["shares_delta"]),
                float(norm["price_per_share"]),
                float(norm["fee"]),
                float(norm["cost_basis_delta"]),
                norm["transfer_account_id"],
                reconciled_int,
                1 if has_splits else 0,
                eff_entry_source,
                clean_bridge_window,
                clean_memo,
                stored_ext,
                raw_stmt_fp,
                raw_stmt_amt,
                fp,
                now,
            ),
        )
        tx_id = int(cur.lastrowid)

        if has_splits:
            _sync_split_rows_and_mirrors(
                active_conn,
                tx_id=tx_id,
                parent_account_id=int(account_id),
                posted_date=norm_date,
                payee=norm["payee"],
                parent_memo=clean_memo,
                external_id=stored_ext,
                normalized_splits=normalized_splits,
                now=now,
            )
        elif counterpart_acct is not None:
            cp_id = int(counterpart_acct["id"])
            mirror_amt = round(-float(norm["amount"]), 2)
            mirror_payee = normalize_transfer_mirror_payee(norm["payee"], str(acct["name"] or ""))
            mirror_ext = f"{stored_ext}:mirror:{tx_id}" if stored_ext else f"transfer-mirror-{tx_id}"
            mirror_tx_id = insert_paired_transfer_mirror_in_conn(
                active_conn, account_id=cp_id, posted_date=norm_date, payee=mirror_payee,
                amount=mirror_amt, category=norm["category"], transfer_account_id=int(account_id),
                transfer_tx_id=tx_id, memo=clean_memo, external_id=mirror_ext, now=now,
                entry_source=eff_entry_source, assert_unique_fp=True,
            )
            active_conn.execute("UPDATE transactions SET transfer_tx_id = ? WHERE id = ?", (mirror_tx_id, tx_id))

        ensure_register_categories_in_rules_in_conn(
            active_conn,
            [sp["category"] for sp in normalized_splits] if has_splits else [norm["category"]],
            now_iso=now,
        )
        should_link_capex = sync_register_capex_link_in_conn(
            active_conn,
            transaction_id=tx_id,
            posted_date_iso=norm_date,
            payee=norm["payee"],
            amount=float(norm["amount"]),
            cost_basis_delta=float(norm["cost_basis_delta"]),
            memo=clean_memo,
            now_iso=now,
            is_create=True,
            capex_link=capex_link,
            legacy_recurrence_years=int(recurrence_years),
            legacy_ongoing_delta=float(ongoing_annual_spend_delta),
            category_key=norm["category"],
            tx_type=norm["tx_type"],
            is_split=bool(has_splits),
        )

        if (
            eff_entry_source == ENTRY_SOURCE_USER_ENTERED
            and not has_splits
            and norm["tx_type"] in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
            and norm["transfer_account_id"] is None
            and int(recurrence_years) == 0
            and not should_link_capex
        ):
            auto_learn_payee_rule_in_conn(
                active_conn,
                payee=norm["payee"],
                category=norm["category"],
                now=now,
                allow_generic_tier_category=False,
            )

        if bump_revision:
            bump_state_revision("create_transaction", conn=active_conn)
        row = active_conn.execute("SELECT * FROM transactions WHERE id = ?", (tx_id,)).fetchone()
        res = dict(row)
        res["reconciled"] = bool(res.get("reconciled", 0))
        res["is_split"] = bool(res.get("is_split", 0))
        res["splits"] = load_splits_by_tx_ids(active_conn, [tx_id]).get(tx_id, []) if res["is_split"] else []
        res["deduplicated"] = False
        return res


def update_transaction(
    transaction_id: int,
    updates: Dict[str, Any],
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    with get_db_connection(db_path=db_path, write=False) as rconn:
        curr_probe = rconn.execute("SELECT * FROM transactions WHERE id = ?", (transaction_id,)).fetchone()
        if not curr_probe:
            raise ValueError(f"Transaction id={transaction_id} not found.")
        next_ticker = str(updates.get("ticker", curr_probe["ticker"]) or "").strip().upper()

    if next_ticker and next_ticker != "CASH":
        if not re.match(r"^[A-Z0-9._\-^:/]{1,32}$", next_ticker):
            raise ValueError(f"Invalid ticker symbol '{next_ticker}'.")
        try_seed_register_tickers([next_ticker], db_path=db_path)

    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT * FROM transactions WHERE id = ?", (transaction_id,)).fetchone()
        if not curr:
            raise ValueError(f"Transaction id={transaction_id} not found.")
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on transaction {transaction_id}: expected {expected_version}, found {curr['version']}"
            )

        new_date = str(updates.get("posted_date", curr["posted_date"])).strip()[:10]
        datetime.strptime(new_date, "%Y-%m-%d")

        old_account_id = int(curr["account_id"])
        old_acct_row = conn.execute(
            "SELECT id, name, account_type FROM accounts WHERE id = ?",
            (old_account_id,),
        ).fetchone()
        old_acct_was_liability = (
            str(old_acct_row["account_type"] or "").strip().lower() in LIABILITY_ACCOUNT_TYPES
            if old_acct_row is not None
            else False
        )
        if "account_id" in updates:
            raw_aid = updates["account_id"]
            if (
                raw_aid is None
                or isinstance(raw_aid, bool)
                or not isinstance(raw_aid, numbers.Integral)
                or int(raw_aid) <= 0
            ):
                raise ValueError("account_id must be a positive integer.")
            new_account_id = int(raw_aid)
        else:
            new_account_id = old_account_id
        account_changed = new_account_id != old_account_id
        target_acct_row: Optional[sqlite3.Row] = old_acct_row
        if account_changed:
            target_acct_row = conn.execute(
                "SELECT id, name, account_type FROM accounts WHERE id = ?",
                (new_account_id,),
            ).fetchone()
            if not target_acct_row:
                raise ValueError(f"Account id={new_account_id} does not exist.")
            if (
                str(curr["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
                == RECONCILE_STATUS_SUPERSEDED
            ):
                raise ValueError(
                    "Cannot move a superseded register entry to another account; restore it first."
                )

        curr_is_split = bool(int(curr["is_split"] or 0))
        linked_parent_row: Optional[sqlite3.Row] = None
        if not curr_is_split and curr["transfer_tx_id"] is not None:
            linked_parent_row = conn.execute(
                "SELECT id, is_split FROM transactions WHERE id = ?",
                (int(curr["transfer_tx_id"]),),
            ).fetchone()
        is_split_mirror_leg = bool(
            linked_parent_row is not None and int(linked_parent_row["is_split"] or 0) == 1
        )

        if is_split_mirror_leg:
            if account_changed:
                raise ValueError(
                    "Cannot move a split transfer mirror entry to another account directly; edit the parent split entry instead."
                )
            if "splits" in updates and updates["splits"] is not None:
                raise ValueError(
                    "Cannot attach splits to a paired transfer mirror entry; edit the parent split entry instead."
                )
            if (
                "amount" in updates
                and updates["amount"] is not None
                and int(round(float(updates["amount"]) * 100)) != int(round(float(curr["amount"]) * 100))
            ):
                raise ValueError(
                    "Cannot change the amount of a split transfer mirror entry directly; edit the parent split entry instead."
                )
            if (
                "tx_type" in updates
                and updates["tx_type"] is not None
                and str(updates["tx_type"]).strip().lower() != TX_TYPE_TRANSFER
            ):
                raise ValueError(
                    "Cannot change tx_type on a split transfer mirror entry; edit the parent split entry instead."
                )
            if "transfer_account_id" in updates:
                req_t_acct = updates["transfer_account_id"]
                curr_t_acct_val = (
                    int(curr["transfer_account_id"])
                    if curr["transfer_account_id"] is not None
                    else None
                )
                if (
                    req_t_acct is None
                    or isinstance(req_t_acct, bool)
                    or not isinstance(req_t_acct, numbers.Integral)
                    or int(req_t_acct) != curr_t_acct_val
                ):
                    raise ValueError(
                        "Cannot change or clear transfer_account_id on a split transfer mirror entry; edit the parent split entry instead."
                    )

        has_splits_key = "splits" in updates
        next_splits_raw = updates.get("splits") if has_splits_key else None
        next_is_split = (
            (next_splits_raw is not None)
            if has_splits_key
            else curr_is_split
        )

        eff_amount = (
            float(updates["amount"])
            if "amount" in updates and updates["amount"] is not None
            else float(curr["amount"])
        )
        explicit_type = updates.get("tx_type")

        if next_is_split:
            norm_sym_probe = str(updates.get("ticker", curr["ticker"]) or "").strip().upper()
            raw_type_probe = str(explicit_type or "").strip().lower()
            next_sh_probe = float(
                updates["shares_delta"]
                if "shares_delta" in updates and updates["shares_delta"] is not None
                else float(curr["shares_delta"])
            )
            if (
                raw_type_probe in SECURITY_TX_TYPES
                or (norm_sym_probe and norm_sym_probe != "CASH")
                or abs(next_sh_probe) > 0.0
            ):
                raise ValueError("Split lines are supported only on cash register entries, not security trades.")
            if raw_type_probe in (TX_TYPE_OPENING_CASH, TX_TYPE_BALANCE_ADJUSTMENT):
                raise ValueError("Split lines are supported only on cash inflows and outflows.")
            if "transfer_account_id" in updates and updates["transfer_account_id"] is not None:
                raise ValueError(
                    "A split register entry must specify transfer_account_id on individual split lines, not on the parent entry."
                )
            if raw_type_probe in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
                eff_type: Optional[str] = raw_type_probe
            else:
                eff_type = infer_cash_tx_type(eff_amount)
            eff_cat = "split"
            eff_transfer_acct_id: Optional[int] = None
        else:
            raw_explicit_type = (
                str(explicit_type).strip().lower()
                if explicit_type is not None and str(explicit_type).strip()
                else None
            )
            has_t_acct_key = "transfer_account_id" in updates
            raw_t_acct_upd = updates.get("transfer_account_id") if has_t_acct_key else None
            curr_tx_t = str(curr["tx_type"] or "").strip().lower()
            curr_t_acct = curr["transfer_account_id"]

            if raw_explicit_type is not None:
                eff_type = raw_explicit_type
                if raw_explicit_type != TX_TYPE_TRANSFER:
                    if not has_t_acct_key or raw_t_acct_upd is None:
                        eff_transfer_acct_id = None
                    else:
                        eff_transfer_acct_id = raw_t_acct_upd
                else:
                    eff_transfer_acct_id = (
                        raw_t_acct_upd if has_t_acct_key else curr_t_acct
                    )
            else:
                if has_t_acct_key:
                    if raw_t_acct_upd is not None:
                        eff_type = TX_TYPE_TRANSFER
                        eff_transfer_acct_id = raw_t_acct_upd
                    else:
                        if curr_tx_t == TX_TYPE_TRANSFER or curr_is_split:
                            eff_type = infer_cash_tx_type(eff_amount)
                        else:
                            eff_type = curr_tx_t
                        eff_transfer_acct_id = None
                else:
                    if (
                        "amount" in updates
                        and updates["amount"] is not None
                        and curr_tx_t in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
                    ):
                        eff_type = infer_cash_tx_type(eff_amount)
                    elif curr_is_split:
                        eff_type = infer_cash_tx_type(eff_amount)
                    else:
                        eff_type = curr_tx_t
                    eff_transfer_acct_id = curr_t_acct

            if "category" in updates and updates["category"] is not None:
                eff_cat = str(updates["category"])
            elif curr_is_split and str(curr["category"]) == "split":
                eff_cat = "other_inflow" if eff_amount >= 0 else "essential"
            elif (
                raw_explicit_type is None
                and has_t_acct_key
                and raw_t_acct_upd is not None
            ):
                curr_cat_l = str(curr["category"] or "").strip().lower()
                eff_cat = (
                    curr_cat_l
                    if curr_cat_l in PRESERVED_TRANSFER_CATEGORIES
                    else "transfer"
                )
            elif (
                curr_tx_t == TX_TYPE_TRANSFER
                and eff_type in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
            ):
                curr_cat_l = str(curr["category"] or "").strip().lower()
                eff_cat = (
                    ("other_inflow" if eff_type == TX_TYPE_CASH_IN else "essential")
                    if curr_cat_l == "transfer"
                    else curr_cat_l
                )
            else:
                eff_cat = str(curr["category"])

        curr_entry_source = str(curr["entry_source"] or "").strip().lower()
        curr_tx_type_norm = str(curr["tx_type"] or "").strip().lower()
        is_system_adj_same_type = (
            curr_entry_source == ENTRY_SOURCE_SYSTEM_ADJUSTMENT
            and str(eff_type or "").strip().lower() == curr_tx_type_norm
        )
        allow_system_neg_basis = (
            is_system_adj_same_type
            and eff_type in (TX_TYPE_SHARES_IN, TX_TYPE_SHARES_OUT)
        )
        norm = normalize_register_fields(
            tx_type=eff_type,
            payee=str(updates.get("payee", curr["payee"])),
            amount=eff_amount,
            category=eff_cat,
            ticker=str(updates.get("ticker", curr["ticker"])),
            asset_class=updates.get("asset_class", curr["asset_class"]),
            shares_delta=(
                updates["shares_delta"]
                if "shares_delta" in updates and updates["shares_delta"] is not None
                else float(curr["shares_delta"])
            ),
            price_per_share=(
                float(updates["price_per_share"])
                if "price_per_share" in updates and updates["price_per_share"] is not None
                else float(curr["price_per_share"])
            ),
            fee=(
                float(updates["fee"])
                if "fee" in updates and updates["fee"] is not None
                else float(curr["fee"])
            ),
            cost_basis_delta=(
                updates["cost_basis_delta"]
                if "cost_basis_delta" in updates
                else (
                    (
                        float(curr["cost_basis_delta"])
                        if curr["cost_basis_delta"] is not None
                        else None
                    )
                    if (
                        eff_type == TX_TYPE_SHARES_IN
                        or (is_system_adj_same_type and eff_type == TX_TYPE_SHARES_OUT)
                        or (
                            eff_type == TX_TYPE_CASH_IN
                            and bool(next_ticker and next_ticker != "CASH")
                            and float(curr["cost_basis_delta"] or 0.0) < 0.0
                        )
                    )
                    else None
                )
            ),
            transfer_account_id=eff_transfer_acct_id,
            allow_negative_cost_basis_delta=(
                allow_system_neg_basis
                or (
                    eff_type == TX_TYPE_CASH_IN
                    and bool(next_ticker and next_ticker != "CASH")
                    and float(curr["cost_basis_delta"] or 0.0) < 0.0
                )
            ),
        )

        if account_changed and (
            norm["tx_type"] in SECURITY_TX_TYPES or abs(float(norm["shares_delta"] or 0.0)) > 1e-9
        ):
            tgt_acct_type = (
                str(target_acct_row["account_type"] or "").strip().lower()
                if target_acct_row is not None
                else ""
            )
            if tgt_acct_type not in INVESTMENT_ACCOUNT_TYPES:
                tgt_acct_name = (
                    str(target_acct_row["name"] or f"Account {new_account_id}")
                    if target_acct_row is not None
                    else f"Account {new_account_id}"
                )
                raise ValueError(
                    f"Account '{tgt_acct_name}' cannot hold security share transactions ({norm['tx_type']}); "
                    f"choose an investment account ({sorted(INVESTMENT_ACCOUNT_TYPES)}) or change Entry type to a cash entry."
                )

        if norm["ticker"]:
            if not re.match(r"^[A-Z0-9._\-^:/]{1,32}$", norm["ticker"]):
                raise ValueError(f"Invalid ticker symbol '{norm['ticker']}'.")
            if (
                norm["tx_type"] != TX_TYPE_STOCK_SPLIT
                and float(norm["shares_delta"] or 0.0) > 1e-9
            ):
                ensure_positive_shares_price_available_in_conn(
                    conn, norm, exclude_tx_ids=[int(transaction_id)]
                )

        if next_is_split:
            norm["category"] = "split"
            norm["transfer_account_id"] = None
            norm["tx_type"] = infer_cash_tx_type(float(norm["amount"]))
        else:
            if norm["tx_type"] == TX_TYPE_TRANSFER and norm["transfer_account_id"] is None:
                if raw_explicit_type == TX_TYPE_TRANSFER:
                    raise ValueError(
                        "Transfer register entries require a counterpart transfer_account_id; "
                        "use tx_type='cash_in' or 'cash_out' for external transfers."
                    )
                norm["tx_type"], norm["category"] = normalize_unlinked_transfer_fields(
                    norm["tx_type"], float(norm["amount"]), norm["category"], None
                )
            if norm["transfer_account_id"] is not None:
                if int(norm["transfer_account_id"]) == new_account_id:
                    raise ValueError("Cannot transfer from an account to itself.")
                cp_chk = conn.execute(
                    "SELECT id FROM accounts WHERE id = ?",
                    (int(norm["transfer_account_id"]),),
                ).fetchone()
                if not cp_chk:
                    raise ValueError(
                        f"Transfer counterpart account id={norm['transfer_account_id']} does not exist."
                    )

        normalized_splits: List[Dict[str, Any]] = []
        if has_splits_key and next_splits_raw is not None:
            normalized_splits = validate_and_normalize_splits(
                conn,
                next_splits_raw,
                parent_account_id=new_account_id,
                parent_amount=float(norm["amount"]),
            )
        elif next_is_split and not has_splits_key:
            existing_sp_rows = conn.execute(
                "SELECT amount, transfer_account_id FROM transaction_splits WHERE transaction_id = ?",
                (transaction_id,),
            ).fetchall()
            for ex_sp in existing_sp_rows:
                if (
                    ex_sp["transfer_account_id"] is not None
                    and int(ex_sp["transfer_account_id"]) == new_account_id
                ):
                    raise ValueError("Cannot transfer from an account to itself in a split line.")
            existing_sum_cents = sum(int(round(float(r["amount"]) * 100)) for r in existing_sp_rows)
            parent_cents = int(round(float(norm["amount"]) * 100))
            if existing_sum_cents != parent_cents:
                raise ValueError(
                    "Cannot change total amount of a split register entry without updating its split lines."
                )

        new_memo = str(updates.get("memo", curr["memo"])).strip()
        new_reconciled = (
            (1 if bool(updates["reconciled"]) else 0)
            if "reconciled" in updates and updates["reconciled"] is not None
            else (0 if account_changed else int(curr["reconciled"]))
        )
        new_bridge_window = "" if account_changed else str(curr["reconcile_bridge_window"] or "")
        new_fp = compute_transaction_fingerprint(
            account_id=new_account_id,
            posted_date=new_date,
            amount=norm["amount"],
            payee=norm["payee"],
            external_id=curr["external_id"],
            tx_type=norm["tx_type"],
            ticker=norm["ticker"],
            shares_delta=norm["shares_delta"],
        )

        mirror_payee = _resolve_mirror_payee(conn, new_account_id, norm["payee"])

        reused_split_mirror_id: Optional[int] = None
        old_sp_mirrors_all: List[sqlite3.Row] = []
        if curr_is_split and not next_is_split:
            old_sp_mirrors_all = conn.execute(
                """
                SELECT transfer_account_id, transfer_tx_id, amount
                FROM transaction_splits
                WHERE transaction_id = ? AND transfer_tx_id IS NOT NULL
                ORDER BY split_order ASC, id ASC
                """,
                (transaction_id,),
            ).fetchall()
            if norm["tx_type"] == TX_TYPE_TRANSFER and norm["transfer_account_id"] is not None:
                tgt_cp_id = int(norm["transfer_account_id"])
                tgt_cents = int(round(float(norm["amount"]) * 100))
                fallback_cand: Optional[int] = None
                for osm in old_sp_mirrors_all:
                    if osm["transfer_account_id"] is None or int(osm["transfer_account_id"]) != tgt_cp_id:
                        continue
                    osm_mid = int(osm["transfer_tx_id"])
                    osm_row = conn.execute(
                        "SELECT id, account_id, is_split FROM transactions WHERE id = ?",
                        (osm_mid,),
                    ).fetchone()
                    if osm_row is None or int(osm_row["is_split"] or 0) != 0 or int(osm_row["account_id"]) != tgt_cp_id:
                        continue
                    if int(round(float(osm["amount"]) * 100)) == tgt_cents:
                        reused_split_mirror_id = osm_mid
                        break
                    if fallback_cand is None:
                        fallback_cand = osm_mid
                if reused_split_mirror_id is None:
                    reused_split_mirror_id = fallback_cand

        swap_mirror_row_for_fp: Optional[sqlite3.Row] = None
        if not next_is_split and not is_split_mirror_leg and norm["tx_type"] == TX_TYPE_TRANSFER:
            cand_pre_mirror_id = curr["transfer_tx_id"] if not curr_is_split else reused_split_mirror_id
            if cand_pre_mirror_id is not None:
                swap_mirror_row_for_fp = conn.execute(
                    "SELECT * FROM transactions WHERE id = ?",
                    (int(cand_pre_mirror_id),),
                ).fetchone()

        if swap_mirror_row_for_fp is not None:
            fp_conflict = conn.execute(
                "SELECT id FROM transactions WHERE fingerprint = ? AND id NOT IN (?, ?)",
                (new_fp, transaction_id, int(swap_mirror_row_for_fp["id"])),
            ).fetchone()
        else:
            fp_conflict = conn.execute(
                "SELECT id FROM transactions WHERE fingerprint = ? AND id != ?",
                (new_fp, transaction_id),
            ).fetchone()
        if fp_conflict is not None:
            raise ValueError(
                "Duplicate register entry detected (matching account, date, amount/shares, and payee)."
            )

        # Pre-check mirror fingerprint uniqueness BEFORE deleting/mutating any splits or mirrors
        if next_is_split and not has_splits_key:
            sp_mirrors_pre = conn.execute(
                """
                SELECT t.id AS mirror_id, t.account_id AS mirror_acct_id,
                       t.amount AS mirror_amt, t.external_id AS mirror_ext
                FROM transaction_splits ts
                JOIN transactions t ON t.id = ts.transfer_tx_id
                WHERE ts.transaction_id = ?
                """,
                (transaction_id,),
            ).fetchall()
            seen_sp_mirror_fps: Set[str] = set()
            for sm in sp_mirrors_pre:
                m_id = int(sm["mirror_id"])
                m_fp = compute_transaction_fingerprint(
                    account_id=int(sm["mirror_acct_id"]),
                    posted_date=new_date,
                    amount=float(sm["mirror_amt"]),
                    payee=mirror_payee,
                    external_id=sm["mirror_ext"],
                    tx_type=TX_TYPE_TRANSFER,
                )
                if m_fp in seen_sp_mirror_fps:
                    raise ValueError(
                        "Duplicate counterpart transfer entry detected (matching account, date, amount, and payee)."
                    )
                seen_sp_mirror_fps.add(m_fp)
                _assert_unique_tx_fingerprint(conn, m_fp, exclude_id=m_id)
        elif not next_is_split and not is_split_mirror_leg and norm["tx_type"] == TX_TYPE_TRANSFER:
            pre_mirror_row = swap_mirror_row_for_fp
            if pre_mirror_row is not None:
                pre_cp_id = (
                    int(norm["transfer_account_id"])
                    if norm["transfer_account_id"] is not None
                    else int(pre_mirror_row["account_id"])
                )
                pre_mirror_amt = round(-float(norm["amount"]), 2)
                pre_mirror_fp = compute_transaction_fingerprint(
                    account_id=pre_cp_id,
                    posted_date=new_date,
                    amount=pre_mirror_amt,
                    payee=mirror_payee,
                    external_id=pre_mirror_row["external_id"],
                    tx_type=TX_TYPE_TRANSFER,
                )
                if pre_mirror_fp == new_fp:
                    raise ValueError(
                        "Duplicate counterpart transfer entry detected (matching account, date, amount, and payee)."
                    )
                clash_m = conn.execute(
                    "SELECT id FROM transactions WHERE fingerprint = ? AND id NOT IN (?, ?)",
                    (pre_mirror_fp, int(pre_mirror_row["id"]), transaction_id),
                ).fetchone()
                if clash_m is not None:
                    raise ValueError(
                        "Duplicate counterpart transfer entry detected (matching account, date, amount, and payee)."
                    )
            elif norm["transfer_account_id"] is not None:
                pre_cp_id = int(norm["transfer_account_id"])
                pre_mirror_amt = round(-float(norm["amount"]), 2)
                pre_mirror_ext = (
                    f"{curr['external_id']}:mirror:{transaction_id}"
                    if curr["external_id"]
                    else f"transfer-mirror-{transaction_id}"
                )
                pre_mirror_fp = compute_transaction_fingerprint(
                    account_id=pre_cp_id,
                    posted_date=new_date,
                    amount=pre_mirror_amt,
                    payee=mirror_payee,
                    external_id=pre_mirror_ext,
                    tx_type=TX_TYPE_TRANSFER,
                )
                if pre_mirror_fp == new_fp:
                    raise ValueError(
                        "Duplicate counterpart transfer entry detected (matching account, date, amount, and payee)."
                    )
                _assert_unique_tx_fingerprint(conn, pre_mirror_fp, exclude_id=transaction_id)

        now = utc_now_iso()

        # Preserve direct 1-to-1 mirror for reuse when converting `0 -> 1` into a split (`MF-11`)
        old_direct_mirror_id = curr["transfer_tx_id"] if not curr_is_split else None
        seed_direct_mirror_for_split: Optional[int] = None
        next_direct_mirror_id: Optional[int] = (
            int(old_direct_mirror_id) if old_direct_mirror_id is not None else reused_split_mirror_id
        )
        if old_direct_mirror_id is not None and not is_split_mirror_leg:
            if next_is_split and has_splits_key and next_splits_raw is not None:
                conn.execute("UPDATE transactions SET transfer_tx_id = NULL WHERE id = ?", (transaction_id,))
                seed_direct_mirror_for_split = int(old_direct_mirror_id)
                next_direct_mirror_id = None
            elif next_is_split or norm["tx_type"] != TX_TYPE_TRANSFER or norm["transfer_account_id"] is None:
                conn.execute("UPDATE transactions SET transfer_tx_id = NULL WHERE id = ?", (transaction_id,))
                cleanup_detached_counterpart_in_conn(
                    conn,
                    int(old_direct_mirror_id),
                    transaction_id,
                    now,
                    parent_was_liability=old_acct_was_liability,
                )
                next_direct_mirror_id = None

        # If un-splitting (`splits=None`), reuse matching split mirror (`MF-11`) and detach/delete the rest
        if curr_is_split and not next_is_split:
            conn.execute("DELETE FROM transaction_splits WHERE transaction_id = ?", (transaction_id,))
            for om in old_sp_mirrors_all:
                om_mid = int(om["transfer_tx_id"])
                if reused_split_mirror_id is not None and om_mid == reused_split_mirror_id:
                    continue
                cleanup_detached_counterpart_in_conn(
                    conn,
                    om_mid,
                    transaction_id,
                    now,
                    parent_was_liability=old_acct_was_liability,
                )

        if (
            swap_mirror_row_for_fp is not None
            and next_direct_mirror_id is not None
            and int(swap_mirror_row_for_fp["id"]) == next_direct_mirror_id
            and str(swap_mirror_row_for_fp["fingerprint"] or "") == new_fp
        ):
            conn.execute(
                "UPDATE transactions SET fingerprint = ? WHERE id = ?",
                (f"swap-pending-{next_direct_mirror_id}-{now}", next_direct_mirror_id),
            )

        if account_changed:
            conn.execute(
                """
                UPDATE transactions
                SET superseded_by_tx_id = NULL, version = version + 1, updated_at = ?
                WHERE account_id = ? AND superseded_by_tx_id = ?
                """,
                (now, old_account_id, transaction_id),
            )

        conn.execute(
            """
            UPDATE transactions
            SET account_id = ?, posted_date = ?, tx_type = ?, payee = ?, amount = ?, category = ?,
                ticker = ?, asset_class = ?, shares_delta = ?, price_per_share = ?,
                fee = ?, cost_basis_delta = ?, transfer_account_id = ?, transfer_tx_id = ?,
                reconciled = ?, reconcile_bridge_window = ?, is_split = ?, memo = ?,
                fingerprint = ?, version = version + 1, updated_at = ?
            WHERE id = ?
            """,
            (
                new_account_id, new_date, norm["tx_type"], norm["payee"], float(norm["amount"]), norm["category"],
                norm["ticker"], norm["asset_class"], float(norm["shares_delta"]), float(norm["price_per_share"]),
                float(norm["fee"]), float(norm["cost_basis_delta"]),
                None if next_is_split else norm["transfer_account_id"],
                None if next_is_split else next_direct_mirror_id,
                new_reconciled, new_bridge_window, 1 if next_is_split else 0, new_memo, new_fp, now, transaction_id,
            ),
        )

        if has_splits_key and next_splits_raw is not None:
            _sync_split_rows_and_mirrors(
                conn,
                tx_id=transaction_id,
                parent_account_id=new_account_id,
                posted_date=new_date,
                payee=norm["payee"],
                parent_memo=new_memo,
                external_id=curr["external_id"],
                normalized_splits=normalized_splits,
                now=now,
                old_direct_mirror_id=seed_direct_mirror_for_split,
                old_direct_transfer_account_id=(
                    int(curr["transfer_account_id"])
                    if curr["transfer_account_id"] is not None
                    else None
                ),
                old_direct_amount=float(curr["amount"] or 0.0),
                old_parent_was_liability=old_acct_was_liability,
            )
        elif next_is_split and not has_splits_key:
            # Synchronize date, payee, memo, and parent transfer_account_id onto split transfer mirrors while preserving mirror.reconciled
            sp_mirrors = conn.execute(
                """
                SELECT ts.memo AS split_memo, t.id AS mirror_id, t.account_id AS mirror_acct_id,
                       t.amount AS mirror_amt, t.external_id AS mirror_ext
                FROM transaction_splits ts
                JOIN transactions t ON t.id = ts.transfer_tx_id
                WHERE ts.transaction_id = ?
                """,
                (transaction_id,),
            ).fetchall()
            for sm in sp_mirrors:
                m_id = int(sm["mirror_id"])
                m_memo = str(sm["split_memo"] or "").strip() or new_memo
                m_fp = compute_transaction_fingerprint(
                    account_id=int(sm["mirror_acct_id"]),
                    posted_date=new_date,
                    amount=float(sm["mirror_amt"]),
                    payee=mirror_payee,
                    external_id=sm["mirror_ext"],
                    tx_type=TX_TYPE_TRANSFER,
                )
                conn.execute(
                    """
                    UPDATE transactions
                    SET posted_date = ?, payee = ?, transfer_account_id = ?, memo = ?,
                        fingerprint = ?, version = version + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_date, mirror_payee, new_account_id, m_memo, m_fp, now, m_id),
                )
        elif not is_split_mirror_leg and norm["tx_type"] == TX_TYPE_TRANSFER:
            # Keep paired 1-to-1 transfer mirror row synchronized (preserving mirror.reconciled on same account)
            if next_direct_mirror_id is not None:
                mirror_row = conn.execute(
                    "SELECT * FROM transactions WHERE id = ?",
                    (next_direct_mirror_id,),
                ).fetchone()
                if mirror_row:
                    target_cp_id = (
                        int(norm["transfer_account_id"])
                        if norm["transfer_account_id"] is not None
                        else int(mirror_row["account_id"])
                    )
                    mirror_rec_keep = (
                        int(mirror_row["reconciled"] or 0)
                        if target_cp_id == int(mirror_row["account_id"])
                        else 0
                    )
                    mirror_amt = round(-float(norm["amount"]), 2)
                    mirror_fp = compute_transaction_fingerprint(
                        account_id=target_cp_id,
                        posted_date=new_date,
                        amount=mirror_amt,
                        payee=mirror_payee,
                        external_id=mirror_row["external_id"],
                        tx_type=TX_TYPE_TRANSFER,
                    )
                    conn.execute(
                        """
                        UPDATE transactions
                        SET account_id = ?, posted_date = ?, tx_type = ?, payee = ?, amount = ?, category = ?,
                            transfer_account_id = ?, transfer_tx_id = ?, reconciled = ?, memo = ?,
                            fingerprint = ?, version = version + 1, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            target_cp_id, new_date, TX_TYPE_TRANSFER, mirror_payee, mirror_amt, norm["category"],
                            new_account_id, transaction_id, mirror_rec_keep, new_memo,
                            mirror_fp, now, next_direct_mirror_id,
                        ),
                    )
                else:
                    next_direct_mirror_id = None
            if next_direct_mirror_id is None and norm["transfer_account_id"] is not None:
                cp_id = int(norm["transfer_account_id"])
                mirror_amt = round(-float(norm["amount"]), 2)
                mirror_ext = (
                    f"{curr['external_id']}:mirror:{transaction_id}"
                    if curr["external_id"]
                    else f"transfer-mirror-{transaction_id}"
                )
                new_m_id = insert_paired_transfer_mirror_in_conn(
                    conn, account_id=cp_id, posted_date=new_date, payee=mirror_payee,
                    amount=mirror_amt, category=norm["category"], transfer_account_id=new_account_id,
                    transfer_tx_id=transaction_id, memo=new_memo, external_id=mirror_ext, now=now,
                )
                conn.execute("UPDATE transactions SET transfer_tx_id = ? WHERE id = ?", (new_m_id, transaction_id))

        ensure_register_categories_in_rules_in_conn(
            conn,
            [sp["category"] for sp in normalized_splits]
            if (has_splits_key and next_splits_raw is not None)
            else ([norm["category"]] if not next_is_split else []),
            now_iso=now,
        )
        has_linked_capex = sync_register_capex_link_in_conn(
            conn,
            transaction_id=transaction_id,
            posted_date_iso=new_date,
            payee=norm["payee"],
            amount=float(norm["amount"]),
            cost_basis_delta=float(norm["cost_basis_delta"]),
            memo=new_memo,
            now_iso=now,
            is_create=False,
            capex_link=updates.get("capex_link"),
            has_capex_link_key=("capex_link" in updates and updates["capex_link"] is not None),
            tx_type=norm["tx_type"],
            is_split=bool(next_is_split or norm["transfer_account_id"] is not None or next_direct_mirror_id is not None),
        )

        if (
            not next_is_split
            and not is_split_mirror_leg
            and not has_linked_capex
            and norm["tx_type"] in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
            and norm["transfer_account_id"] is None
            and next_direct_mirror_id is None
            and str(curr["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
            != RECONCILE_STATUS_SUPERSEDED
            and (("payee" in updates and updates["payee"] is not None) or ("category" in updates and updates["category"] is not None))
        ):
            auto_learn_payee_rule_in_conn(
                conn,
                payee=norm["payee"],
                category=norm["category"],
                now=now,
                allow_generic_tier_category=bool("category" in updates and updates["category"] is not None),
            )

        bump_state_revision("update_transaction", conn=conn)
        row = conn.execute("SELECT * FROM transactions WHERE id = ?", (transaction_id,)).fetchone()
        res = dict(row)
        res["reconciled"] = bool(res.get("reconciled", 0))
        res["is_split"] = bool(res.get("is_split", 0))
        res["is_split_mirror_leg"] = bool(not res["is_split"] and is_split_mirror_leg)
        res["splits"] = (
            load_splits_by_tx_ids(conn, [transaction_id]).get(transaction_id, [])
            if res["is_split"]
            else []
        )
        return res


def build_inline_transaction_patch_result(
    transaction_id: int,
    db_path: Optional[Union[str, Path]] = None,
    *,
    ledger: Optional[Dict[str, Any]] = None,
    updated_tx: Optional[Dict[str, Any]] = None,
    previous_account_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Assembles a lightweight `< 15ms` inline-edit response containing the hydrated transaction row,
    updated `running_cash_by_tx_id` for affected account(s), per-account cash/total balances, and
    `state_revision` without invoking Bellman DP or Monte Carlo engines.
    """
    tx_id = int(transaction_id)
    resolved_ledger = ledger if ledger is not None else compute_account_ledgers(db_path=db_path)
    today_iso = str(
        resolved_ledger.get("as_of_date")
        or user_today_iso(get_active_user_timezone(db_path=db_path))
    )[:10]
    running_map = resolved_ledger["running_cash_by_tx_id"]
    acct_names = resolved_ledger["acct_names_by_id"]
    accts_by_id = resolved_ledger.get("accounts_by_id") or {
        int(a["id"]): a for a in resolved_ledger["accounts"]
    }

    with get_db_connection(db_path=db_path, write=False) as conn:
        if updated_tx is not None:
            item = dict(updated_tx)
            aid_u = int(item["account_id"])
            acct_meta = accts_by_id.get(aid_u)
            item["account_name"] = str(acct_meta["name"]) if acct_meta else acct_names.get(aid_u, "")
            item["account_type"] = str(acct_meta["account_type"]) if acct_meta else ""
            is_sp = bool(item.get("is_split", 0))
            is_sp_mirror = bool(item.get("is_split_mirror_leg", False))
            splits_list: List[Dict[str, Any]] = []
            for sp_raw in (item.get("splits") or []) if is_sp else []:
                sp_d = dict(sp_raw)
                sp_t_acct = sp_d.get("transfer_account_id")
                sp_d["counterpart_account_name"] = (
                    acct_names.get(int(sp_t_acct), "") if sp_t_acct is not None else ""
                )
                splits_list.append(sp_d)
            splits_map = {tx_id: splits_list} if is_sp else {}
        else:
            row = conn.execute(
                """
                SELECT t.*, a.name AS account_name, a.account_type,
                       EXISTS (
                           SELECT 1 FROM transaction_splits ts_m
                           WHERE ts_m.transfer_tx_id = t.id
                       ) AS _is_split_mirror
                FROM transactions t
                JOIN accounts a ON a.id = t.account_id
                WHERE t.id = ?
                """,
                (tx_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Transaction id={tx_id} not found.")
            item = dict(row)
            is_sp_mirror = bool(item.pop("_is_split_mirror", 0))
            is_sp = bool(item.get("is_split", 0))
            splits_map = load_splits_by_tx_ids(conn, [tx_id], acct_names=acct_names) if is_sp else {}

        affected_acct_ids = {int(item["account_id"])}
        if previous_account_id is not None and int(previous_account_id) > 0:
            affected_acct_ids.add(int(previous_account_id))
        if item.get("transfer_account_id") is not None:
            affected_acct_ids.add(int(item["transfer_account_id"]))
        for sp in splits_map.get(tx_id, []):
            if sp.get("transfer_account_id") is not None:
                affected_acct_ids.add(int(sp["transfer_account_id"]))

        ph_accts = ",".join("?" for _ in affected_acct_ids)
        acct_tx_ids = [
            int(r["id"])
            for r in conn.execute(
                f"SELECT id FROM transactions WHERE account_id IN ({ph_accts})",
                sorted(affected_acct_ids),
            ).fetchall()
        ]
        sys_row = conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()

    _hydrate_register_tx_dict(
        item,
        tx_id=tx_id,
        is_sp_mirror=is_sp_mirror,
        splits_for_tx=splits_map.get(tx_id, []),
        running_map=running_map,
        today_iso=today_iso,
        acct_names=acct_names,
    )

    scoped_running_map: Dict[str, float] = {
        str(tid): float(running_map.get(tid, 0.0)) for tid in acct_tx_ids if tid in running_map
    }
    account_balances = [
        {
            "id": int(a["id"]),
            "cash_balance": float(a["cash_balance"]),
            "invested_value": float(a["invested_value"]),
            "total_balance": float(a["total_balance"]),
            "ending_cash_balance": float(a["ending_cash_balance"]),
            "ending_total_balance": float(a["ending_total_balance"]),
            "transaction_count": int(a["transaction_count"]),
            "upcoming_transaction_count": int(a.get("upcoming_transaction_count", 0)),
            "capex_item_count": int(a.get("capex_item_count", 0)),
            "capex_reserved_dollars": float(a.get("capex_reserved_dollars", 0.0)),
            "capex_daily_pace_dollars": float(a.get("capex_daily_pace_dollars", 0.0)),
            "capex_monthly_pace_dollars": float(a.get("capex_monthly_pace_dollars", 0.0)),
            "capex_nearest_days_until_due": a.get("capex_nearest_days_until_due"),
            "due_capex_count": int(a.get("due_capex_count", 0)),
            "balance_after_capex": float(a.get("balance_after_capex", a["total_balance"])),
            "ending_balance_after_capex": float(
                a.get("ending_balance_after_capex", a["ending_total_balance"])
            ),
            "version": int(a["version"]),
        }
        for a in resolved_ledger["accounts"]
    ]
    state_rev = int(sys_row["state_revision"]) if sys_row else 1
    return {
        **item,
        "register_context": {
            "affected_account_ids": sorted(affected_acct_ids),
            "running_cash_by_tx_id": scoped_running_map,
            "account_balances": account_balances,
            "state_revision": state_rev,
        },
    }


def delete_transaction_in_conn(
    conn: sqlite3.Connection,
    transaction_id: int,
    now: str,
    *,
    expected_version: Optional[int] = None,
) -> List[int]:
    """
    Canonical transaction, paired-transfer mirror, split-mirror, and `capex_items.linked_transaction_id`
    deletion cascade (`DRY-13`) shared across `delete_transaction` and `bulk_delete_transactions`.
    Returns the list of all deleted `transactions.id` values (`[]` if `transaction_id` was absent).
    """
    tid = int(transaction_id)
    row = conn.execute(
        "SELECT id, version, is_split, transfer_tx_id FROM transactions WHERE id = ?",
        (tid,),
    ).fetchone()
    if not row:
        return []
    if expected_version is not None and int(row["version"]) != int(expected_version):
        raise ConflictError(
            f"Version conflict on transaction {tid}: expected {expected_version}, found {row['version']}"
        )

    removed_ids: List[int] = []
    detach_linked_capex_items_in_conn(conn, now_iso=now, transaction_id=tid)

    if int(row["is_split"] or 0) == 1:
        mirror_ids = [
            int(r["transfer_tx_id"])
            for r in conn.execute(
                "SELECT transfer_tx_id FROM transaction_splits WHERE transaction_id = ? AND transfer_tx_id IS NOT NULL",
                (tid,),
            ).fetchall()
        ]
        conn.execute("DELETE FROM transactions WHERE id = ?", (tid,))
        removed_ids.append(tid)
        for m_id in mirror_ids:
            detach_linked_capex_items_in_conn(conn, now_iso=now, transaction_id=m_id)
            cur_m = conn.execute("DELETE FROM transactions WHERE id = ?", (m_id,))
            if cur_m.rowcount > 0:
                removed_ids.append(m_id)
    else:
        mirror_id = row["transfer_tx_id"]
        parent_split_row = (
            conn.execute(
                "SELECT id, is_split FROM transactions WHERE id = ?",
                (int(mirror_id),),
            ).fetchone()
            if mirror_id is not None
            else None
        )
        if parent_split_row is not None and int(parent_split_row["is_split"] or 0) == 1:
            parent_id = int(parent_split_row["id"])
            conn.execute(
                """
                UPDATE transaction_splits
                SET transfer_account_id = NULL, transfer_tx_id = NULL
                WHERE transaction_id = ? AND transfer_tx_id = ?
                """,
                (parent_id, tid),
            )
            conn.execute(
                "UPDATE transactions SET version = version + 1, updated_at = ? WHERE id = ?",
                (now, parent_id),
            )
            conn.execute("DELETE FROM transactions WHERE id = ?", (tid,))
            removed_ids.append(tid)
        else:
            conn.execute("DELETE FROM transactions WHERE id = ?", (tid,))
            removed_ids.append(tid)
            if mirror_id is not None:
                m_int = int(mirror_id)
                detach_linked_capex_items_in_conn(conn, now_iso=now, transaction_id=m_int)
                cur_m = conn.execute("DELETE FROM transactions WHERE id = ?", (m_int,))
                if cur_m.rowcount > 0:
                    removed_ids.append(m_int)
    if removed_ids:
        ph_rem = ",".join("?" for _ in removed_ids)
        conn.execute(
            f"""
            UPDATE transactions
            SET superseded_by_tx_id = NULL, version = version + 1, updated_at = ?
            WHERE superseded_by_tx_id IN ({ph_rem})
            """,
            [now, *removed_ids],
        )
    return removed_ids


def delete_transaction(
    transaction_id: int,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Deletes a register entry and atomically cleans up paired transfer mirror legs (including split mirrors)."""
    with get_db_connection(db_path=db_path, write=True) as conn:
        now = utc_now_iso()
        removed = delete_transaction_in_conn(
            conn,
            int(transaction_id),
            now,
            expected_version=expected_version,
        )
        if not removed:
            return False
        bump_state_revision("delete_transaction", conn=conn)
        return True
