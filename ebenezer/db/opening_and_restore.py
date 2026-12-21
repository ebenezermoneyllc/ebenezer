"""
Day-0 Account Opening Setup & Superseded Transaction Restore Repository.
"""

from datetime import datetime, timedelta
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Set, Union

from ebenezer.config import (
    ENTRY_SOURCE_DOWNLOADED,
    ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
    ENTRY_SOURCE_USER_ENTERED,
    INVESTMENT_ACCOUNT_TYPES,
    LIABILITY_ACCOUNT_TYPES,
    RECONCILE_STATUS_ACTIVE,
    RECONCILE_STATUS_SUPERSEDED,
    SECURITY_TX_TYPES,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_SHARES_IN,
    TX_TYPE_TRANSFER,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    ensure_positive_shares_price_available_in_conn,
    hydrate_account_row,
)
from ebenezer.db.categories_and_payees import (
    demote_detached_transfer_row_in_conn,
    resolve_imported_payee_and_category,
)
from ebenezer.db.connection import (
    ConflictError,
    TAX_SHELTERED_INVESTMENT_TYPES,
    bump_state_revision,
    compute_transaction_fingerprint,
    get_db_connection,
    utc_now_iso,
)
from ebenezer.db.profile_and_quotes import get_latest_and_prev_ticker_prices
from ebenezer.db.transactions import (
    RETIREMENT_DISTRIBUTION_CATEGORIES,
    cleanup_detached_counterpart_in_conn,
    insert_paired_transfer_mirror_in_conn,
    load_splits_by_tx_ids,
    normalize_register_fields,
)
from ebenezer.market_data import try_seed_register_tickers


def _resolve_unwound_statement_category_in_conn(
    conn: sqlite3.Connection,
    payee: str,
    amount: float,
) -> str:
    """Re-resolves a downloaded statement row's unsplit category without preserving ported retirement/split tags."""
    rule_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT * FROM payee_rules
            ORDER BY CASE WHEN source = 'manual' THEN 0 ELSE 1 END ASC,
                     match_pattern ASC,
                     id ASC
            """
        ).fetchall()
    ]
    _, cand_cat = resolve_imported_payee_and_category(
        str(payee or ""),
        float(amount or 0.0),
        None,
        rules=rule_rows,
    )
    cand_l = str(cand_cat or "").strip().lower()
    if (
        cand_l
        and cand_l not in ("uncategorized", "income", "other_inflow", "split", "transfer")
        and cand_l not in RETIREMENT_DISTRIBUTION_CATEGORIES
    ):
        return cand_l
    return "other_inflow" if float(amount or 0.0) >= 0.0 else "essential"



def set_account_opening_setup(
    account_id: int,
    *,
    as_of_date: str,
    opening_cash_balance: Optional[float] = None,
    opening_positions: Optional[List[Dict[str, Any]]] = None,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Sets or updates Day-0 `Opening Cash Balance` (`tx_type='opening_cash'`) and
    `Opening Shares — <TICKER>` (`tx_type='shares_in'`, `category='opening'`, `$0.00` cash impact)
    without marking later unreviewed register transactions reconciled:
      - Anchors at `min(earliest_non_opening_active_tx_date, as_of_date) - 1 day` when active
        entries exist, or `as_of_date` when the account has `0` entries.
      - Rejects `opening_positions` on non-investment accounts (`ValueError` -> `HTTP 400`).
      - Strips `cost_basis_total` on tax-sheltered accounts (`traditional`, `roth`, `hsa`).
      - Enforces optimistic concurrency (`expected_version` -> `ConflictError` / `HTTP 409`).
    """
    eff_as_of = str(as_of_date or "").strip()[:10]
    if not eff_as_of:
        raise ValueError("as_of_date is required (YYYY-MM-DD).")
    datetime.strptime(eff_as_of, "%Y-%m-%d")

    raw_positions = opening_positions or []
    if opening_cash_balance is None and not raw_positions:
        raise ValueError("Provide an opening cash balance or at least one opening share position.")

    seen_syms: Set[str] = set()
    clean_positions: List[Dict[str, Any]] = []
    for item in raw_positions:
        sym = str(item.get("ticker") or "").strip().upper()
        if not sym or sym == "CASH":
            raise ValueError("Each opening share position requires a valid non-CASH ticker symbol.")
        if sym in seen_syms:
            raise ValueError(f"Duplicate ticker '{sym}' in opening_positions.")
        seen_syms.add(sym)
        sh_val = float(item["shares"])
        if not math.isfinite(sh_val) or sh_val < 0.0:
            raise ValueError(f"Opening shares for '{sym}' must be finite and >= 0.")
        clean_positions.append(
            {
                "ticker": sym,
                "shares": round(sh_val, 6),
                "cost_basis_total": item.get("cost_basis_total"),
                "price_per_share": item.get("price_per_share"),
                "asset_class": item.get("asset_class"),
            }
        )

    if seen_syms:
        try_seed_register_tickers(sorted(seen_syms), db_path=db_path)

    entries_out: List[Dict[str, Any]] = []
    with get_db_connection(db_path=db_path, write=True) as conn:
        acct_row = conn.execute("SELECT * FROM accounts WHERE id = ?", (int(account_id),)).fetchone()
        if not acct_row:
            raise LookupError(f"Account id={account_id} not found.")
        if expected_version is not None and int(acct_row["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on account {account_id}: expected {expected_version}, found {acct_row['version']}"
            )
        acct = hydrate_account_row(acct_row)
        acct_type = str(acct.get("account_type") or "").strip().lower()
        if clean_positions and acct_type not in INVESTMENT_ACCOUNT_TYPES:
            raise ValueError(
                f"Account '{acct['name']}' ({acct_type}) does not hold investment share positions."
            )
        is_tax_sheltered = acct_type in TAX_SHELTERED_INVESTMENT_TYPES

        active_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM transactions
                WHERE account_id = ?
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                ORDER BY posted_date ASC, id ASC
                """,
                (int(account_id),),
            ).fetchall()
        ]
        existing_open_cash = [
            r for r in active_rows if str(r.get("tx_type") or "") == TX_TYPE_OPENING_CASH
        ]
        existing_open_shares = [
            r
            for r in active_rows
            if str(r.get("tx_type") or "") == TX_TYPE_SHARES_IN
            and str(r.get("category") or "") == "opening"
        ]
        opening_ids = {int(r["id"]) for r in existing_open_cash} | {
            int(r["id"]) for r in existing_open_shares
        }
        other_dates = [
            str(r["posted_date"])[:10]
            for r in active_rows
            if int(r["id"]) not in opening_ids and r.get("posted_date")
        ]
        if other_dates:
            ref_iso = min(min(other_dates), eff_as_of)
            anchor_date = (datetime.strptime(ref_iso, "%Y-%m-%d").date() - timedelta(days=1)).isoformat()
        else:
            anchor_date = eff_as_of

        now = utc_now_iso()
        if opening_cash_balance is not None:
            cash_amt = round(float(opening_cash_balance), 2)
            cash_norm = normalize_register_fields(
                tx_type=TX_TYPE_OPENING_CASH,
                payee="Opening Cash Balance",
                amount=cash_amt,
                category="opening",
                ticker="",
                asset_class=None,
                shares_delta=0.0,
                price_per_share=0.0,
                fee=0.0,
                cost_basis_delta=0.0,
                transfer_account_id=None,
            )
            if existing_open_cash:
                primary_cash = existing_open_cash[0]
                pc_id = int(primary_cash["id"])
                ext_c = str(primary_cash.get("external_id") or f"opening-setup:cash:{account_id}")
                fp_c = compute_transaction_fingerprint(
                    account_id=int(account_id),
                    posted_date=anchor_date,
                    amount=cash_norm["amount"],
                    payee=cash_norm["payee"],
                    external_id=ext_c,
                    tx_type=cash_norm["tx_type"],
                )
                conn.execute(
                    """
                    UPDATE transactions
                    SET posted_date = ?, payee = ?, amount = ?, category = 'opening',
                        reconciled = 1, external_id = ?, fingerprint = ?,
                        version = version + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (anchor_date, cash_norm["payee"], float(cash_norm["amount"]), ext_c, fp_c, now, pc_id),
                )
                for extra_c in existing_open_cash[1:]:
                    conn.execute(
                        "UPDATE transactions SET reconcile_status = 'superseded', version = version + 1, updated_at = ? WHERE id = ?",
                        (now, int(extra_c["id"])),
                    )
                entries_out.append(dict(conn.execute("SELECT * FROM transactions WHERE id = ?", (pc_id,)).fetchone()))
            else:
                ext_c = f"opening-setup:cash:{account_id}:{now}"
                fp_c = compute_transaction_fingerprint(
                    account_id=int(account_id),
                    posted_date=anchor_date,
                    amount=cash_norm["amount"],
                    payee=cash_norm["payee"],
                    external_id=ext_c,
                    tx_type=cash_norm["tx_type"],
                )
                cur_c = conn.execute(
                    """
                    INSERT INTO transactions (
                        account_id, posted_date, tx_type, payee, amount, category,
                        ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                        transfer_account_id, transfer_tx_id, reconciled, is_split,
                        entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                        memo, external_id, fingerprint, version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'opening', '', 'cash', 0.0, 0.0, 0.0, 0.0, NULL, NULL, 1, 0, ?, 'active', NULL, '', ?, ?, ?, 1, ?)
                    """,
                    (
                        int(account_id),
                        anchor_date,
                        cash_norm["tx_type"],
                        cash_norm["payee"],
                        float(cash_norm["amount"]),
                        ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
                        f"Opening cash setup as of {anchor_date}",
                        ext_c,
                        fp_c,
                        now,
                    ),
                )
                entries_out.append(
                    dict(conn.execute("SELECT * FROM transactions WHERE id = ?", (int(cur_c.lastrowid),)).fetchone())
                )

        if clean_positions:
            prices_info = get_latest_and_prev_ticker_prices(
                tickers=sorted(seen_syms),
                db_path=db_path,
                conn=conn,
                as_of_date=anchor_date,
            )
            missing_syms = [
                s_chk
                for s_chk in sorted(seen_syms)
                if float((prices_info.get(s_chk) or {}).get("last_price") or 0.0) <= 0.0
            ]
            latest_prices_fallback = (
                get_latest_and_prev_ticker_prices(
                    tickers=missing_syms,
                    db_path=db_path,
                    conn=conn,
                )
                if missing_syms
                else {}
            )
            open_by_sym: Dict[str, List[Dict[str, Any]]] = {}
            for sr in existing_open_shares:
                s_sym = str(sr.get("ticker") or "").strip().upper()
                if s_sym:
                    open_by_sym.setdefault(s_sym, []).append(sr)

            for idx, pos in enumerate(clean_positions):
                sym = pos["ticker"]
                tgt_sh = float(pos["shares"])
                existing_for_sym = open_by_sym.get(sym, [])
                if tgt_sh <= 1e-9:
                    for old_s in existing_for_sym:
                        conn.execute(
                            "UPDATE transactions SET reconcile_status = 'superseded', version = version + 1, updated_at = ? WHERE id = ?",
                            (now, int(old_s["id"])),
                        )
                    continue

                px_in = pos.get("price_per_share")
                raw_cb_input = pos.get("cost_basis_total")
                cb_in_val = (
                    float(raw_cb_input)
                    if (raw_cb_input is not None and float(raw_cb_input) > 0.0)
                    else 0.0
                )
                eod_px = float((prices_info.get(sym) or {}).get("last_price") or 0.0)
                if eod_px <= 0.0:
                    eod_px = float((latest_prices_fallback.get(sym) or {}).get("last_price") or 0.0)
                if px_in is not None and float(px_in) > 0.0:
                    px_val = float(px_in)
                elif eod_px > 0.0:
                    px_val = eod_px
                elif cb_in_val > 0.0 and tgt_sh > 0.0:
                    px_val = round(cb_in_val / tgt_sh, 6)
                else:
                    px_val = 0.0
                if is_tax_sheltered:
                    eff_basis = 0.0
                elif raw_cb_input is not None:
                    eff_basis = max(0.0, round(float(raw_cb_input), 2))
                else:
                    eff_basis = round(tgt_sh * px_val, 2)

                pos_norm = normalize_register_fields(
                    tx_type=TX_TYPE_SHARES_IN,
                    payee=f"Opening Shares — {sym}",
                    amount=0.0,
                    category="opening",
                    ticker=sym,
                    asset_class=pos.get("asset_class"),
                    shares_delta=tgt_sh,
                    price_per_share=round(px_val, 6) if px_val > 0.0 else 0.0,
                    fee=0.0,
                    cost_basis_delta=eff_basis,
                    transfer_account_id=None,
                )
                ensure_positive_shares_price_available_in_conn(
                    conn,
                    pos_norm,
                    exclude_tx_ids=[int(r["id"]) for r in existing_for_sym],
                )
                if existing_for_sym:
                    primary_s = existing_for_sym[0]
                    ps_id = int(primary_s["id"])
                    ext_s = str(primary_s.get("external_id") or f"opening-setup:pos:{account_id}:{sym}")
                    fp_s = compute_transaction_fingerprint(
                        account_id=int(account_id),
                        posted_date=anchor_date,
                        amount=0.0,
                        payee=pos_norm["payee"],
                        external_id=ext_s,
                        tx_type=pos_norm["tx_type"],
                        ticker=sym,
                        shares_delta=pos_norm["shares_delta"],
                    )
                    conn.execute(
                        """
                        UPDATE transactions
                        SET posted_date = ?, payee = ?, amount = 0.0, category = 'opening',
                            ticker = ?, asset_class = ?, shares_delta = ?, price_per_share = ?,
                            cost_basis_delta = ?, reconciled = 1, external_id = ?, fingerprint = ?,
                            version = version + 1, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            anchor_date,
                            pos_norm["payee"],
                            sym,
                            pos_norm["asset_class"],
                            float(pos_norm["shares_delta"]),
                            float(pos_norm["price_per_share"]),
                            float(pos_norm["cost_basis_delta"]),
                            ext_s,
                            fp_s,
                            now,
                            ps_id,
                        ),
                    )
                    for extra_s in existing_for_sym[1:]:
                        conn.execute(
                            "UPDATE transactions SET reconcile_status = 'superseded', version = version + 1, updated_at = ? WHERE id = ?",
                            (now, int(extra_s["id"])),
                        )
                    entries_out.append(dict(conn.execute("SELECT * FROM transactions WHERE id = ?", (ps_id,)).fetchone()))
                else:
                    ext_s = f"opening-setup:pos:{account_id}:{sym}:{now}:{idx}"
                    fp_s = compute_transaction_fingerprint(
                        account_id=int(account_id),
                        posted_date=anchor_date,
                        amount=0.0,
                        payee=pos_norm["payee"],
                        external_id=ext_s,
                        tx_type=pos_norm["tx_type"],
                        ticker=sym,
                        shares_delta=pos_norm["shares_delta"],
                    )
                    cur_s = conn.execute(
                        """
                        INSERT INTO transactions (
                            account_id, posted_date, tx_type, payee, amount, category,
                            ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                            transfer_account_id, transfer_tx_id, reconciled, is_split,
                            entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                            memo, external_id, fingerprint, version, updated_at
                        ) VALUES (?, ?, ?, ?, 0.0, 'opening', ?, ?, ?, ?, 0.0, ?, NULL, NULL, 1, 0, ?, 'active', NULL, '', ?, ?, ?, 1, ?)
                        """,
                        (
                            int(account_id),
                            anchor_date,
                            pos_norm["tx_type"],
                            pos_norm["payee"],
                            sym,
                            pos_norm["asset_class"],
                            float(pos_norm["shares_delta"]),
                            float(pos_norm["price_per_share"]),
                            float(pos_norm["cost_basis_delta"]),
                            ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
                            f"Opening shares setup as of {anchor_date}",
                            ext_s,
                            fp_s,
                            now,
                        ),
                    )
                    entries_out.append(
                        dict(conn.execute("SELECT * FROM transactions WHERE id = ?", (int(cur_s.lastrowid),)).fetchone())
                    )

        conn.execute(
            "UPDATE accounts SET version = version + 1, updated_at = ? WHERE id = ?",
            (now, int(account_id)),
        )
        bump_state_revision("account_opening_setup", conn=conn)

    updated_acct = compute_account_ledgers(db_path=db_path)["accounts_by_id"][int(account_id)]
    return {
        "account_id": int(account_id),
        "anchor_date": anchor_date,
        "entries": entries_out,
        "account": updated_acct,
    }


def restore_transaction(
    transaction_id: int,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    1-click undo/restore for a `reconcile_status == 'superseded'` manual entry:
    restores `reconcile_status = 'active'`, clears `superseded_by_tx_id`, restores or re-links any
    paired transfer mirror leg, increments `version`, and bumps `state_revision`.
    """
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT * FROM transactions WHERE id = ?", (int(transaction_id),)).fetchone()
        if not curr:
            raise LookupError(f"Transaction id={transaction_id} not found.")
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on transaction {transaction_id}: expected {expected_version}, found {curr['version']}"
            )
        if str(curr["reconcile_status"] or RECONCILE_STATUS_ACTIVE) != RECONCILE_STATUS_SUPERSEDED:
            raise ValueError(f"Transaction id={transaction_id} is already active.")

        now = utc_now_iso()
        requested_id = int(curr["id"])
        tx_id = requested_id

        # `MF-08`: If `curr` is a co-superseded mirror leg of a Step-3-superseded manual source `u_id`
        # (`u_id` is `superseded` with `superseded_by_tx_id IS NULL`), pivot restore root to `u_id`
        # so `u_id` and ALL co-superseded counterpart mirrors reactivate atomically with `$0.00` drift.
        raw_sup_by = curr["superseded_by_tx_id"]
        if raw_sup_by is not None:
            parent_u = conn.execute(
                "SELECT * FROM transactions WHERE id = ?",
                (int(raw_sup_by),),
            ).fetchone()
            if (
                parent_u is not None
                and str(parent_u["reconcile_status"] or "") == RECONCILE_STATUS_SUPERSEDED
                and parent_u["superseded_by_tx_id"] is None
            ):
                p_u_id = int(parent_u["id"])
                is_co_sup_mirror = bool(
                    (curr["transfer_tx_id"] is not None and int(curr["transfer_tx_id"]) == p_u_id)
                    or conn.execute(
                        "SELECT 1 FROM transaction_splits WHERE transaction_id = ? AND transfer_tx_id = ? LIMIT 1",
                        (p_u_id, requested_id),
                    ).fetchone()
                    is not None
                )
                if is_co_sup_mirror:
                    curr = parent_u
                    tx_id = p_u_id

        co_sup_mirror_ids = [
            int(r["id"])
            for r in conn.execute(
                "SELECT id FROM transactions WHERE superseded_by_tx_id = ? AND reconcile_status = 'superseded'",
                (tx_id,),
            ).fetchall()
        ]
        # Restore any unclaimed synthetic mirrors that were superseded specifically by `tx_id`
        if co_sup_mirror_ids:
            conn.execute(
                """
                UPDATE transactions
                SET reconcile_status = 'active', superseded_by_tx_id = NULL,
                    version = version + 1, updated_at = ?
                WHERE superseded_by_tx_id = ? AND reconcile_status = 'superseded'
                """,
                (now, tx_id),
            )

        sup_by_id = curr["superseded_by_tx_id"]
        next_direct_mirror_id = curr["transfer_tx_id"]
        if int(curr["is_split"] or 0) == 1:
            sp_rows = conn.execute(
                "SELECT * FROM transaction_splits WHERE transaction_id = ? ORDER BY split_order ASC, id ASC",
                (tx_id,),
            ).fetchall()
            sup_sp_rows: List[sqlite3.Row] = []
            if sup_by_id is not None:
                sup_sp_rows = conn.execute(
                    """
                    SELECT * FROM transaction_splits
                    WHERE transaction_id = ? AND transfer_tx_id IS NOT NULL
                    ORDER BY split_order ASC, id ASC
                    """,
                    (int(sup_by_id),),
                ).fetchall()
            consumed_sup_sp_ids: Set[int] = set()
            sup_parent_touched = False

            for sp in sp_rows:
                if sp["transfer_account_id"] is not None and sp["transfer_tx_id"] is None:
                    cp_id = int(sp["transfer_account_id"])
                    cp_exists = conn.execute("SELECT id FROM accounts WHERE id = ?", (cp_id,)).fetchone()
                    if not cp_exists:
                        continue
                    sp_cat = str(sp["category"] or "").strip().lower()
                    mirror_cat = (
                        sp_cat
                        if sp_cat in RETIREMENT_DISTRIBUTION_CATEGORIES
                        else "transfer"
                    )
                    m_amt = round(-float(sp["amount"]), 2)

                    # Unwind ported split mirror from `superseded_by_tx_id` if present
                    matched_sup_sp: Optional[sqlite3.Row] = None
                    sp_amt_r = round(float(sp["amount"]), 2)
                    for cand_sp in sup_sp_rows:
                        cand_sp_id = int(cand_sp["id"])
                        if cand_sp_id in consumed_sup_sp_ids:
                            continue
                        if (
                            cand_sp["transfer_account_id"] is not None
                            and int(cand_sp["transfer_account_id"]) == cp_id
                            and round(float(cand_sp["amount"]), 2) == sp_amt_r
                        ):
                            matched_sup_sp = cand_sp
                            break
                    if matched_sup_sp is None:
                        for cand_sp in sup_sp_rows:
                            cand_sp_id = int(cand_sp["id"])
                            if cand_sp_id in consumed_sup_sp_ids:
                                continue
                            if (
                                cand_sp["transfer_account_id"] is not None
                                and int(cand_sp["transfer_account_id"]) == cp_id
                            ):
                                matched_sup_sp = cand_sp
                                break

                    unwound_mirror_id: Optional[int] = None
                    if matched_sup_sp is not None:
                        cand_m_id = int(matched_sup_sp["transfer_tx_id"])
                        m_row = conn.execute(
                            "SELECT * FROM transactions WHERE id = ? AND account_id = ?",
                            (cand_m_id, cp_id),
                        ).fetchone()
                        if m_row is not None:
                            consumed_sup_sp_ids.add(int(matched_sup_sp["id"]))
                            sup_sp_cat_l = str(matched_sup_sp["category"] or "").strip().lower()
                            sup_sp_amt = float(matched_sup_sp["amount"] or 0.0)
                            next_sup_sp_cat = (
                                ("other_inflow" if sup_sp_amt >= 0.0 else "essential")
                                if (
                                    sup_sp_cat_l == "transfer"
                                    or sup_sp_cat_l in RETIREMENT_DISTRIBUTION_CATEGORIES
                                )
                                else (
                                    sup_sp_cat_l
                                    or ("other_inflow" if sup_sp_amt >= 0.0 else "essential")
                                )
                            )
                            conn.execute(
                                """
                                UPDATE transaction_splits
                                SET category = ?, transfer_tx_id = NULL, transfer_account_id = NULL
                                WHERE id = ?
                                """,
                                (next_sup_sp_cat, int(matched_sup_sp["id"])),
                            )
                            sup_parent_touched = True
                            cand_m_fp = compute_transaction_fingerprint(
                                account_id=cp_id,
                                posted_date=str(m_row["posted_date"])[:10],
                                amount=m_amt,
                                payee=str(m_row["payee"]),
                                external_id=m_row["external_id"],
                                tx_type=TX_TYPE_TRANSFER,
                                ticker=str(m_row["ticker"] or ""),
                                shares_delta=float(m_row["shares_delta"] or 0.0),
                            )
                            m_clash = conn.execute(
                                "SELECT id FROM transactions WHERE fingerprint = ? AND id != ?",
                                (cand_m_fp, cand_m_id),
                            ).fetchone()
                            final_m_fp = str(m_row["fingerprint"]) if m_clash else cand_m_fp
                            conn.execute(
                                """
                                UPDATE transactions
                                SET transfer_account_id = ?, transfer_tx_id = ?, amount = ?, category = ?,
                                    fingerprint = ?, version = version + 1, updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    int(curr["account_id"]),
                                    tx_id,
                                    m_amt,
                                    mirror_cat,
                                    final_m_fp,
                                    now,
                                    cand_m_id,
                                ),
                            )
                            unwound_mirror_id = cand_m_id

                    if unwound_mirror_id is not None:
                        conn.execute(
                            "UPDATE transaction_splits SET transfer_tx_id = ? WHERE id = ?",
                            (unwound_mirror_id, int(sp["id"])),
                        )
                    else:
                        m_ext = f"split-transfer-mirror-{tx_id}-{int(sp['id'])}-restored-{now}"
                        rest_m_id = insert_paired_transfer_mirror_in_conn(
                            conn, account_id=cp_id, posted_date=str(curr["posted_date"])[:10],
                            payee=str(curr["payee"]), amount=m_amt, category=mirror_cat,
                            transfer_account_id=int(curr["account_id"]), transfer_tx_id=tx_id,
                            memo=str(sp["memo"] or curr["memo"] or ""), external_id=m_ext, now=now,
                            entry_source=str(curr["entry_source"] or ENTRY_SOURCE_USER_ENTERED),
                        )
                        conn.execute("UPDATE transaction_splits SET transfer_tx_id = ? WHERE id = ?", (rest_m_id, int(sp["id"])))
            if sup_by_id is not None:
                sup_hdr = conn.execute(
                    """
                    SELECT id, amount, category, payee, is_split, entry_source, raw_statement_fingerprint
                    FROM transactions WHERE id = ?
                    """,
                    (int(sup_by_id),),
                ).fetchone()
                if sup_hdr is not None:
                    sup_is_statement_row = (
                        str(sup_hdr["entry_source"] or "").strip().lower() != ENTRY_SOURCE_USER_ENTERED
                        or bool(str(sup_hdr["raw_statement_fingerprint"] or "").strip())
                    )
                    if sup_is_statement_row and int(sup_hdr["is_split"] or 0) == 1:
                        for cand_sp in sup_sp_rows:
                            cand_sp_id = int(cand_sp["id"])
                            if cand_sp_id not in consumed_sup_sp_ids and cand_sp["transfer_tx_id"] is not None:
                                cleanup_detached_counterpart_in_conn(
                                    conn, int(cand_sp["transfer_tx_id"]), int(sup_by_id), now
                                )
                        conn.execute(
                            "DELETE FROM transaction_splits WHERE transaction_id = ?",
                            (int(sup_by_id),),
                        )
                        next_hdr_cat = _resolve_unwound_statement_category_in_conn(
                            conn,
                            str(sup_hdr["payee"] or ""),
                            float(sup_hdr["amount"] or 0.0),
                        )
                        conn.execute(
                            "UPDATE transactions SET is_split = 0, category = ?, version = version + 1, updated_at = ? WHERE id = ?",
                            (next_hdr_cat, now, int(sup_by_id)),
                        )
                    elif sup_parent_touched:
                        sup_hdr_cat_l = str(sup_hdr["category"] or "").strip().lower()
                        if (
                            sup_hdr_cat_l == "transfer"
                            or sup_hdr_cat_l in RETIREMENT_DISTRIBUTION_CATEGORIES
                        ):
                            sup_hdr_amt = float(sup_hdr["amount"] or 0.0)
                            next_hdr_cat = (
                                "split"
                                if int(sup_hdr["is_split"] or 0) == 1
                                else ("other_inflow" if sup_hdr_amt >= 0.0 else "essential")
                            )
                            conn.execute(
                                "UPDATE transactions SET category = ?, version = version + 1, updated_at = ? WHERE id = ?",
                                (next_hdr_cat, now, int(sup_by_id)),
                            )
                        else:
                            conn.execute(
                                "UPDATE transactions SET version = version + 1, updated_at = ? WHERE id = ?",
                                (now, int(sup_by_id)),
                            )
        elif curr["transfer_account_id"] is not None and next_direct_mirror_id is None:
            cp_id = int(curr["transfer_account_id"])
            cp_exists = conn.execute("SELECT id FROM accounts WHERE id = ?", (cp_id,)).fetchone()
            if cp_exists:
                m_amt = round(-float(curr["amount"]), 2)
                u_cat_l = str(curr["category"] or "").strip().lower()
                mirror_cat = (
                    u_cat_l
                    if u_cat_l in RETIREMENT_DISTRIBUTION_CATEGORIES
                    else (u_cat_l or "transfer")
                )
                if sup_by_id is not None:
                    sup_row = conn.execute(
                        "SELECT * FROM transactions WHERE id = ?",
                        (int(sup_by_id),),
                    ).fetchone()
                    if (
                        sup_row is not None
                        and int(sup_row["is_split"] or 0) == 0
                        and sup_row["transfer_tx_id"] is not None
                    ):
                        ported_m_id = int(sup_row["transfer_tx_id"])
                        m_row = conn.execute(
                            "SELECT * FROM transactions WHERE id = ? AND account_id = ?",
                            (ported_m_id, cp_id),
                        ).fetchone()
                        if m_row is not None:
                            cp_acct_r = conn.execute(
                                "SELECT account_type FROM accounts WHERE id = ?",
                                (cp_id,),
                            ).fetchone()
                            cp_is_liab = (
                                str(cp_acct_r["account_type"] or "").strip().lower() in LIABILITY_ACCOUNT_TYPES
                                if cp_acct_r is not None
                                else False
                            )
                            demote_detached_transfer_row_in_conn(
                                conn,
                                sup_row,
                                now,
                                unwind_ported_retirement_category=True,
                                counterpart_was_liability=cp_is_liab,
                            )
                            if int(m_row["is_split"] or 0) == 1:
                                conn.execute(
                                    """
                                    UPDATE transaction_splits
                                    SET transfer_tx_id = ?
                                    WHERE transaction_id = ? AND transfer_tx_id = ?
                                    """,
                                    (tx_id, ported_m_id, int(sup_by_id)),
                                )
                                conn.execute(
                                    "UPDATE transactions SET version = version + 1, updated_at = ? WHERE id = ?",
                                    (now, ported_m_id),
                                )
                                next_direct_mirror_id = ported_m_id
                            else:
                                cand_m_fp = compute_transaction_fingerprint(
                                    account_id=cp_id,
                                    posted_date=str(m_row["posted_date"])[:10],
                                    amount=m_amt,
                                    payee=str(m_row["payee"]),
                                    external_id=m_row["external_id"],
                                    tx_type=TX_TYPE_TRANSFER,
                                    ticker=str(m_row["ticker"] or ""),
                                    shares_delta=float(m_row["shares_delta"] or 0.0),
                                )
                                m_clash = conn.execute(
                                    "SELECT id FROM transactions WHERE fingerprint = ? AND id != ?",
                                    (cand_m_fp, ported_m_id),
                                ).fetchone()
                                final_m_fp = str(m_row["fingerprint"]) if m_clash else cand_m_fp
                                conn.execute(
                                    """
                                    UPDATE transactions
                                    SET transfer_account_id = ?, transfer_tx_id = ?, amount = ?, category = ?,
                                        fingerprint = ?, version = version + 1, updated_at = ?
                                    WHERE id = ?
                                    """,
                                    (
                                        int(curr["account_id"]),
                                        tx_id,
                                        m_amt,
                                        mirror_cat,
                                        final_m_fp,
                                        now,
                                        ported_m_id,
                                    ),
                                )
                                next_direct_mirror_id = ported_m_id
                if next_direct_mirror_id is None:
                    m_ext = f"transfer-mirror-{tx_id}-restored-{now}"
                    next_direct_mirror_id = insert_paired_transfer_mirror_in_conn(
                        conn, account_id=cp_id, posted_date=str(curr["posted_date"])[:10],
                        payee=str(curr["payee"]), amount=m_amt, category=mirror_cat,
                        transfer_account_id=int(curr["account_id"]), transfer_tx_id=tx_id,
                        memo=str(curr["memo"] or ""), external_id=m_ext, now=now,
                        entry_source=str(curr["entry_source"] or ENTRY_SOURCE_USER_ENTERED),
                    )
        elif sup_by_id is not None and curr["transfer_account_id"] is None:
            sup_row = conn.execute(
                """
                SELECT id, amount, category, payee, is_split, transfer_account_id, tx_type
                FROM transactions WHERE id = ?
                """,
                (int(sup_by_id),),
            ).fetchone()
            if (
                sup_row is not None
                and int(sup_row["is_split"] or 0) == 0
                and sup_row["transfer_account_id"] is None
                and str(sup_row["tx_type"] or "").strip().lower() not in SECURITY_TX_TYPES
            ):
                sup_cat_l = str(sup_row["category"] or "").strip().lower()
                curr_cat_l = str(curr["category"] or "").strip().lower()
                if sup_cat_l and sup_cat_l == curr_cat_l:
                    orig_cat = _resolve_unwound_statement_category_in_conn(
                        conn,
                        str(sup_row["payee"] or ""),
                        float(sup_row["amount"] or 0.0),
                    )
                    if orig_cat != str(sup_row["category"] or ""):
                        conn.execute(
                            "UPDATE transactions SET category = ?, version = version + 1, updated_at = ? WHERE id = ?",
                            (orig_cat, now, int(sup_by_id)),
                        )

        if sup_by_id is not None and int(curr["is_split"] or 0) == 0:
            rest_dt = str(curr["posted_date"])[:10]
            rest_abs = round(abs(float(curr["amount"] or 0.0)), 2)
            if rest_abs > 1e-9:
                conn.execute(
                    """
                    UPDATE capex_items
                    SET linked_transaction_id = ?, origin_type = 'register_linked',
                        cost = CASE WHEN cost < 0.0 THEN -? ELSE ? END,
                        start_year = ?, target_date = ?, version = version + 1, updated_at = ?
                    WHERE linked_transaction_id = ?
                    """,
                    (tx_id, rest_abs, rest_abs, int(rest_dt[:4]), rest_dt, now, int(sup_by_id)),
                )
        elif sup_by_id is None:
            unretire_ids = [tx_id, *co_sup_mirror_ids]
            ph_unret = ",".join("?" for _ in unretire_ids)
            conn.execute(
                f"""
                UPDATE capex_items
                SET is_retired = 0, version = version + 1, updated_at = ?
                WHERE linked_transaction_id IN ({ph_unret})
                  AND is_retired = 2
                """,
                [now, *unretire_ids],
            )

        if sup_by_id is not None:
            sup_rec_chk = conn.execute(
                """
                SELECT id, entry_source, raw_statement_fingerprint
                FROM transactions WHERE id = ?
                """,
                (int(sup_by_id),),
            ).fetchone()
            if sup_rec_chk is not None and (
                str(sup_rec_chk["entry_source"] or "").strip().lower() == ENTRY_SOURCE_DOWNLOADED
                or bool(str(sup_rec_chk["raw_statement_fingerprint"] or "").strip())
            ):
                conn.execute(
                    """
                    UPDATE transactions
                    SET reconciled = 0, version = version + 1, updated_at = ?
                    WHERE id = ? AND COALESCE(reconciled, 0) != 0
                    """,
                    (now, int(sup_by_id)),
                )

        conn.execute(
            """
            UPDATE transactions
            SET reconcile_status = 'active',
                superseded_by_tx_id = NULL,
                transfer_tx_id = ?,
                version = version + 1,
                updated_at = ?
            WHERE id = ?
            """,
            (next_direct_mirror_id, now, tx_id),
        )
        bump_state_revision("restore_transaction", conn=conn)

        restored = conn.execute(
            """
            SELECT t.*,
                   EXISTS (
                       SELECT 1 FROM transaction_splits ts_m
                       WHERE ts_m.transfer_tx_id = t.id
                   ) AS _is_split_mirror
            FROM transactions t
            WHERE t.id = ?
            """,
            (requested_id,),
        ).fetchone()
        res = dict(restored)
        is_sp_m = bool(res.pop("_is_split_mirror", 0))
        res["reconciled"] = bool(res.get("reconciled", 0))
        res["is_split"] = bool(res.get("is_split", 0))
        res["is_split_mirror_leg"] = bool(not res["is_split"] and is_sp_m)
        res["splits"] = (
            load_splits_by_tx_ids(conn, [requested_id]).get(requested_id, [])
            if res["is_split"]
            else []
        )
        return res


__all__ = [
    "TAX_SHELTERED_INVESTMENT_TYPES",
    "restore_transaction",
    "set_account_opening_setup",
]
