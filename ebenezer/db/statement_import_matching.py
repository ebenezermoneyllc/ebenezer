"""
Statement Import Deduplication, Dual-Fingerprint Upgrade & ±5-Day Cross-Account Transfer Matching.
"""

from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Optional, Set, Tuple, Union

from ebenezer.config import (
    ASSET_CLASS_CASH,
    ENTRY_SOURCE_DOWNLOADED,
    LIABILITY_ACCOUNT_TYPES,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_SHARES_IN,
    TX_TYPE_TRANSFER,
)
from ebenezer.db.categories_and_payees import (
    ensure_register_categories_in_rules_in_conn,
    normalize_unlinked_transfer_fields,
)
from ebenezer.db.connection import (
    bump_state_revision,
    compute_legacy_raw_statement_fingerprints,
    compute_raw_statement_fingerprint,
    compute_transaction_fingerprint,
    dedupe_or_upgrade_downloaded_tx_in_conn,
    get_db_connection,
    is_real_external_id,
    is_unclaimed_mirror_external_id,
    upgrade_user_entry_row,
    utc_now_iso,
)
from ebenezer.db.transactions import (
    PRESERVED_TRANSFER_CATEGORIES,
    RETIREMENT_DISTRIBUTION_CATEGORIES,
    create_transaction,
    normalize_register_fields,
)


_TRANSFER_INTENT_CATEGORIES: Set[str] = {
    "transfer",
    "contribution",
    "nondeductible_ira_contribution",
    "taxable_withdrawal",
    "rmd",
    "roth_conversion",
    "sepp_distribution",
}
_TRANSFER_MATCHABLE_TX_TYPES: Set[str] = {
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_TRANSFER,
}
_TRANSFER_INTENT_CUE_RE = re.compile(
    r"\b(?:"
    r"transfer(?:s|red)?|xfer|autopay|auto[- ]pay|payment(?:s)?|pymt|"
    r"thank\s+you|online\s+banking|ach|bill\s*pay|epay|sweep|cash\s+advance|"
    r"contribution(?:s)?|distribution(?:s)?|rollover(?:s)?|"
    r"from\s+chk|to\s+chk|from\s+sav|to\s+sav|from\s+checking|to\s+checking|from\s+savings|to\s+savings"
    r")\b",
    re.IGNORECASE,
)



def _mentions_counterpart_account(text: str, acct_name: str, acct_inst: str) -> bool:
    if not text:
        return False
    for raw_term in (acct_name, acct_inst):
        term = (raw_term or "").strip()
        if len(term) >= 3:
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE):
                return True
    return False


def import_statement_transaction(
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
    raw_statement_payee: Optional[str] = None,
    claimed_mirror_ids: Optional[Set[int]] = None,
    claimed_unlinked_ids: Optional[Set[int]] = None,
    bump_revision: bool = True,
    preserve_explicit_security_amount: bool = False,
    allow_negative_cost_basis_delta: bool = False,
    batch_occurrence_index: int = 0,
    db_path: Optional[Union[str, Path]] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
    skip_market_seed: bool = False,
) -> Dict[str, Any]:
    """
    Atomically imports a statement entry into `transactions` with:
      1. Exact SHA-256 `fingerprint` (and claimed-mirror external_id / fingerprint) deduplication.
      2. Scenario A — Existing paired transfer mirror-leg reconciliation in target Account `B`
         within ±5 calendar days without inserting a duplicate row.
      3. Scenario B — Cross-account opposite-sign unlinked entry pairing (`A != B`) within ±5
         calendar days guarded by transfer-intent cues, liability payment direction, or explicit
         transfer/retirement categories.
      4. Standard unlinked cash or security insertion fallback.
    """
    norm_date = posted_date.strip()[:10]
    if len(norm_date) != 10:
        raise ValueError(f"Invalid posted_date '{posted_date}'. Expected YYYY-MM-DD.")
    incoming_dt = datetime.strptime(norm_date, "%Y-%m-%d").date()

    norm = normalize_register_fields(
        tx_type=tx_type,
        payee=payee,
        amount=amount,
        category=category,
        ticker=ticker,
        asset_class=asset_class,
        shares_delta=shares_delta,
        price_per_share=price_per_share,
        fee=fee,
        cost_basis_delta=cost_basis_delta,
        transfer_account_id=None,
        preserve_explicit_security_amount=preserve_explicit_security_amount,
        allow_negative_cost_basis_delta=allow_negative_cost_basis_delta,
    )

    if norm["ticker"]:
        eff_sec_category = (
            "transfer"
            if (
                norm["tx_type"] == TX_TYPE_SHARES_IN
                and str(category or "essential").strip().lower() == "essential"
            )
            else category
        )
        sec_res = create_transaction(
            account_id=account_id,
            posted_date=norm_date,
            payee=payee,
            amount=amount,
            category=eff_sec_category,
            memo=memo,
            external_id=external_id,
            recurrence_years=recurrence_years,
            ongoing_annual_spend_delta=ongoing_annual_spend_delta,
            tx_type=tx_type,
            ticker=ticker,
            asset_class=asset_class,
            shares_delta=shares_delta,
            price_per_share=price_per_share,
            fee=fee,
            cost_basis_delta=cost_basis_delta,
            entry_source=ENTRY_SOURCE_DOWNLOADED,
            allow_duplicate_skip=True,
            bump_revision=bump_revision,
            preserve_explicit_security_amount=preserve_explicit_security_amount,
            allow_negative_cost_basis_delta=allow_negative_cost_basis_delta,
            batch_occurrence_index=batch_occurrence_index,
            db_path=db_path,
            raw_statement_payee=raw_statement_payee,
            conn=conn,
            skip_market_seed=skip_market_seed,
        )
        sec_res["matched_transfer"] = False
        sec_res["matched_mirror_only"] = False
        return sec_res

    occ = max(0, int(batch_occurrence_index))
    clean_ext = str(external_id).strip() if external_id is not None else ""
    ext_or_none: Optional[str] = clean_ext if clean_ext else None
    eff_ext: Optional[str] = (
        (f"{ext_or_none}#occ:{occ}" if ext_or_none else f"occ:{occ}")
        if occ > 0
        else ext_or_none
    )
    incoming_amt = round(float(norm["amount"]), 2)
    clean_memo = memo.strip()

    fp = compute_transaction_fingerprint(
        account_id=account_id,
        posted_date=norm_date,
        amount=incoming_amt,
        payee=norm["payee"],
        external_id=eff_ext,
        tx_type=norm["tx_type"],
        ticker="",
        shares_delta=0.0,
    )
    dl_fp = compute_transaction_fingerprint(
        account_id=account_id,
        posted_date=norm_date,
        amount=incoming_amt,
        payee=norm["payee"],
        external_id=f"dl:{eff_ext or fp[:16]}",
        tx_type=norm["tx_type"],
        ticker="",
        shares_delta=0.0,
    )
    matched_fp_token = f"matched-fp:{fp}"
    raw_payee_clean = " ".join(str(raw_statement_payee or "").strip().split())
    norm_payee_clean = " ".join(str(norm["payee"] or "").strip().split())
    eff_raw_payee = raw_payee_clean or norm["payee"]
    raw_stmt_fp = compute_raw_statement_fingerprint(
        account_id=0,
        posted_date=norm_date,
        tx_type=norm["tx_type"],
        amount=incoming_amt,
        payee=eff_raw_payee,
        external_id=eff_ext,
        ticker="",
        shares_delta=0.0,
    )
    legacy_raw_stmt_fps = compute_legacy_raw_statement_fingerprints(
        account_id=int(account_id),
        posted_date=norm_date,
        tx_type=norm["tx_type"],
        amount=incoming_amt,
        payee=eff_raw_payee,
        external_id=eff_ext,
        ticker="",
        shares_delta=0.0,
    )
    has_distinct_raw_payee = bool(
        raw_payee_clean and raw_payee_clean.lower() != norm_payee_clean.lower()
    )
    raw_fp: Optional[str] = None
    raw_dl_fp: Optional[str] = None
    raw_matched_fp_token: Optional[str] = None
    if has_distinct_raw_payee:
        raw_fp = compute_transaction_fingerprint(
            account_id=account_id,
            posted_date=norm_date,
            amount=incoming_amt,
            payee=raw_payee_clean,
            external_id=eff_ext,
            tx_type=norm["tx_type"],
            ticker="",
            shares_delta=0.0,
        )
        raw_dl_fp = compute_transaction_fingerprint(
            account_id=account_id,
            posted_date=norm_date,
            amount=incoming_amt,
            payee=raw_payee_clean,
            external_id=f"dl:{eff_ext or raw_fp[:16]}",
            tx_type=norm["tx_type"],
            ticker="",
            shares_delta=0.0,
        )
        raw_matched_fp_token = f"matched-fp:{raw_fp}"

    with (
        nullcontext(conn)
        if conn is not None
        else get_db_connection(db_path=db_path, write=True)
    ) as active_conn:
        acct_b = active_conn.execute(
            "SELECT id, name, account_type, institution FROM accounts WHERE id = ?",
            (int(account_id),),
        ).fetchone()
        if not acct_b:
            raise ValueError(f"Account id={account_id} does not exist.")

        # 1. Exact SHA-256 fingerprint (checking both normalized & raw statement payee) or claimed mirror deduplication
        min_date = (incoming_dt - timedelta(days=5)).isoformat()
        max_date = (incoming_dt + timedelta(days=5)).isoformat()

        cand_tokens = (
            [tok for tok in (matched_fp_token, raw_matched_fp_token) if tok is not None]
            if eff_ext is None
            else None
        )
        existing, fp, upgrade_user_entry = dedupe_or_upgrade_downloaded_tx_in_conn(
            active_conn,
            account_id=int(account_id),
            fp=fp,
            dl_fp=dl_fp,
            raw_stmt_fp=raw_stmt_fp,
            alt_raw_stmt_fps=legacy_raw_stmt_fps,
            is_dl_create=True,
            allow_duplicate_skip=True,
            occ=occ,
            real_ext_id=eff_ext if is_real_external_id(eff_ext) else None,
            is_security=False,
            tx_type=norm["tx_type"],
            ticker="",
            shares_delta=0.0,
            incoming_amt=incoming_amt,
            norm_date=norm_date,
            raw_fp=raw_fp,
            raw_dl_fp=raw_dl_fp,
            matched_fp_tokens=cand_tokens,
            bump_revision=bump_revision,
        )

        if existing is not None:
            res = dict(existing)
            res["reconciled"] = bool(res.get("reconciled", 0))
            res["deduplicated"] = True
            res["upgraded_user_entry"] = upgrade_user_entry
            res["matched_transfer"] = False
            res["matched_mirror_only"] = False
            return res

        can_match_cash_transfer = (
            norm["ticker"] == ""
            and abs(float(norm["shares_delta"])) == 0.0
            and abs(incoming_amt) >= 0.01
            and norm["tx_type"] in _TRANSFER_MATCHABLE_TX_TYPES
            and int(recurrence_years) == 0
        )

        if can_match_cash_transfer:
            # 2. Scenario A — Existing paired mirror leg already present in target Account B
            mirror_rows = active_conn.execute(
                """
                SELECT * FROM transactions
                WHERE account_id = ?
                  AND tx_type = ?
                  AND transfer_tx_id IS NOT NULL
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                  AND posted_date >= ?
                  AND posted_date <= ?
                ORDER BY id ASC
                """,
                (int(account_id), TX_TYPE_TRANSFER, min_date, max_date),
            ).fetchall()

            best_mirror: Optional[sqlite3.Row] = None
            best_mirror_key: Optional[Tuple[int, int]] = None
            for m_row in mirror_rows:
                m_id = int(m_row["id"])
                if claimed_mirror_ids is not None and m_id in claimed_mirror_ids:
                    continue
                if round(float(m_row["amount"]), 2) != incoming_amt:
                    continue
                if not is_unclaimed_mirror_external_id(m_row["external_id"]):
                    continue
                try:
                    m_dt = datetime.strptime(str(m_row["posted_date"])[:10], "%Y-%m-%d").date()
                except ValueError:
                    continue
                day_diff = abs((incoming_dt - m_dt).days)
                if day_diff > 5:
                    continue
                cand_key = (day_diff, m_id)
                if best_mirror_key is None or cand_key < best_mirror_key:
                    best_mirror_key = cand_key
                    best_mirror = m_row

            if best_mirror is not None:
                m_id = int(best_mirror["id"])
                now = utc_now_iso()
                claimed_ext = eff_ext if eff_ext is not None else matched_fp_token
                candidate_m_fp = compute_transaction_fingerprint(
                    account_id=int(account_id),
                    posted_date=str(best_mirror["posted_date"])[:10],
                    amount=float(best_mirror["amount"]),
                    payee=str(best_mirror["payee"]),
                    external_id=claimed_ext,
                    tx_type=str(best_mirror["tx_type"]),
                    ticker=str(best_mirror["ticker"] or ""),
                    shares_delta=float(best_mirror["shares_delta"] or 0.0),
                )
                fp_collision = active_conn.execute(
                    "SELECT id FROM transactions WHERE fingerprint = ? AND id != ?",
                    (candidate_m_fp, m_id),
                ).fetchone()
                final_m_fp = str(best_mirror["fingerprint"]) if fp_collision is not None else candidate_m_fp

                active_conn.execute(
                    """
                    UPDATE transactions
                    SET reconciled = 1, entry_source = ?, external_id = ?, raw_statement_fingerprint = ?,
                        raw_statement_amount = ?, fingerprint = ?, version = version + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (ENTRY_SOURCE_DOWNLOADED, claimed_ext, raw_stmt_fp, incoming_amt, final_m_fp, now, m_id),
                )
                if bump_revision:
                    bump_state_revision("match_transfer_mirror", conn=active_conn)
                if claimed_mirror_ids is not None:
                    claimed_mirror_ids.add(m_id)
                updated_m = active_conn.execute("SELECT * FROM transactions WHERE id = ?", (m_id,)).fetchone()
                res = dict(updated_m)
                res["reconciled"] = bool(res.get("reconciled", 0))
                res["deduplicated"] = False
                res["matched_transfer"] = True
                res["matched_mirror_only"] = True
                return res

            # 3. Scenario B — Unlinked opposite-sign entry in another account A != B
            if norm["category"] != "capex":
                unlinked_rows = active_conn.execute(
                    """
                    SELECT t.*, a.name AS acct_name, a.account_type AS acct_type, a.institution AS acct_institution
                    FROM transactions t
                    JOIN accounts a ON a.id = t.account_id
                    WHERE t.account_id != ?
                      AND t.transfer_tx_id IS NULL
                      AND t.transfer_account_id IS NULL
                      AND COALESCE(t.is_split, 0) = 0
                      AND COALESCE(t.reconcile_status, 'active') != 'superseded'
                      AND COALESCE(t.ticker, '') = ''
                      AND t.tx_type IN ('cash_in', 'cash_out', 'transfer')
                      AND EB_LOWER(TRIM(COALESCE(t.category, ''))) != 'capex'
                      AND t.posted_date >= ?
                      AND t.posted_date <= ?
                      AND NOT EXISTS (
                          SELECT 1 FROM capex_items c WHERE c.linked_transaction_id = t.id
                      )
                    ORDER BY t.id ASC
                    """,
                    (int(account_id), min_date, max_date),
                ).fetchall()

                inc_type = str(norm["tx_type"]).strip().lower()
                inc_cat = str(norm["category"]).strip().lower()
                inc_text = f"{norm['payee']} {clean_memo}".strip()
                acct_b_type = str(acct_b["account_type"] or "").strip().lower()
                acct_b_name = str(acct_b["name"] or "")
                acct_b_inst = str(acct_b["institution"] or "")

                best_unlinked: Optional[sqlite3.Row] = None
                best_unlinked_key: Optional[Tuple[int, int]] = None
                for u_row in unlinked_rows:
                    u_id = int(u_row["id"])
                    if claimed_unlinked_ids is not None and u_id in claimed_unlinked_ids:
                        continue
                    if abs(float(u_row["shares_delta"] or 0.0)) > 1e-9:
                        continue
                    u_amt = float(u_row["amount"])
                    if round(u_amt + incoming_amt, 2) != 0.0:
                        continue
                    try:
                        u_dt = datetime.strptime(str(u_row["posted_date"])[:10], "%Y-%m-%d").date()
                    except ValueError:
                        continue
                    day_diff = abs((incoming_dt - u_dt).days)
                    if day_diff > 5:
                        continue

                    u_type = str(u_row["tx_type"] or "").strip().lower()
                    u_cat = str(u_row["category"] or "").strip().lower()
                    acct_a_type = str(u_row["acct_type"] or "").strip().lower()
                    acct_a_name = str(u_row["acct_name"] or "")
                    acct_a_inst = str(u_row["acct_institution"] or "")
                    u_text = f"{u_row['payee'] or ''} {u_row['memo'] or ''}".strip()

                    intent_cat_or_type = (
                        inc_type == TX_TYPE_TRANSFER
                        or u_type == TX_TYPE_TRANSFER
                        or inc_cat in _TRANSFER_INTENT_CATEGORIES
                        or u_cat in _TRANSFER_INTENT_CATEGORIES
                    )
                    intent_liability = (
                        (
                            acct_b_type in LIABILITY_ACCOUNT_TYPES
                            and acct_a_type not in LIABILITY_ACCOUNT_TYPES
                            and (incoming_amt > 0.0 or acct_b_type == "loan")
                        )
                        or (
                            acct_a_type in LIABILITY_ACCOUNT_TYPES
                            and acct_b_type not in LIABILITY_ACCOUNT_TYPES
                            and (u_amt > 0.0 or acct_a_type == "loan")
                        )
                    )
                    intent_text_cue = (
                        bool(_TRANSFER_INTENT_CUE_RE.search(inc_text))
                        or bool(_TRANSFER_INTENT_CUE_RE.search(u_text))
                        or _mentions_counterpart_account(u_text, acct_b_name, acct_b_inst)
                        or _mentions_counterpart_account(inc_text, acct_a_name, acct_a_inst)
                    )
                    if not (intent_cat_or_type or intent_liability or intent_text_cue):
                        continue

                    cand_key = (day_diff, u_id)
                    if best_unlinked_key is None or cand_key < best_unlinked_key:
                        best_unlinked_key = cand_key
                        best_unlinked = u_row

                if best_unlinked is not None:
                    u_id = int(best_unlinked["id"])
                    u_acct_id = int(best_unlinked["account_id"])
                    u_cat = str(best_unlinked["category"] or "").strip().lower()
                    if inc_cat in PRESERVED_TRANSFER_CATEGORIES:
                        eff_cat = inc_cat
                    elif u_cat in PRESERVED_TRANSFER_CATEGORIES:
                        eff_cat = u_cat
                    else:
                        eff_cat = "transfer"

                    now = utc_now_iso()
                    n_cur = active_conn.execute(
                        """
                        INSERT INTO transactions (
                            account_id, posted_date, tx_type, payee, amount, category,
                            ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                            transfer_account_id, transfer_tx_id, reconciled,
                            entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                            memo, external_id, raw_statement_fingerprint, raw_statement_amount, fingerprint, version, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, '', ?, 0.0, 0.0, 0.0, 0.0, ?, ?, 1, 'downloaded', 'active', NULL, '', ?, ?, ?, ?, ?, 1, ?)
                        """,
                        (
                            int(account_id),
                            norm_date,
                            TX_TYPE_TRANSFER,
                            norm["payee"],
                            incoming_amt,
                            eff_cat,
                            ASSET_CLASS_CASH,
                            u_acct_id,
                            u_id,
                            clean_memo,
                            eff_ext,
                            raw_stmt_fp,
                            incoming_amt,
                            fp,
                            now,
                        ),
                    )
                    n_id = int(n_cur.lastrowid)
                    active_conn.execute(
                        """
                        UPDATE transactions
                        SET tx_type = ?, category = ?, transfer_account_id = ?, transfer_tx_id = ?,
                            version = version + 1, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            TX_TYPE_TRANSFER,
                            eff_cat,
                            int(account_id),
                            n_id,
                            now,
                            u_id,
                        ),
                    )
                    if bump_revision:
                        bump_state_revision("link_imported_transfer", conn=active_conn)
                    if claimed_unlinked_ids is not None:
                        claimed_unlinked_ids.add(u_id)
                    inserted_n = active_conn.execute("SELECT * FROM transactions WHERE id = ?", (n_id,)).fetchone()
                    res = dict(inserted_n)
                    res["reconciled"] = bool(res.get("reconciled", 0))
                    res["deduplicated"] = False
                    res["matched_transfer"] = True
                    res["matched_mirror_only"] = False
                    return res

        # 4. Standard unlinked cash insertion
        now = utc_now_iso()
        unlinked_type, unlinked_cat = normalize_unlinked_transfer_fields(
            norm["tx_type"], incoming_amt, norm["category"], None
        )
        ensure_register_categories_in_rules_in_conn(active_conn, [unlinked_cat], now_iso=now)
        cur = active_conn.execute(
            """
            INSERT INTO transactions (
                account_id, posted_date, tx_type, payee, amount, category,
                ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                transfer_account_id, transfer_tx_id, reconciled,
                entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                memo, external_id, raw_statement_fingerprint, raw_statement_amount, fingerprint, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, '', ?, 0.0, 0.0, 0.0, 0.0, NULL, NULL, 0, 'downloaded', 'active', NULL, '', ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                int(account_id),
                norm_date,
                unlinked_type,
                norm["payee"],
                incoming_amt,
                unlinked_cat,
                ASSET_CLASS_CASH,
                clean_memo,
                eff_ext,
                raw_stmt_fp,
                incoming_amt,
                fp,
                now,
            ),
        )
        tx_id = int(cur.lastrowid)

        if (
            norm["tx_type"] in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
            and abs(float(incoming_amt)) >= 0.005
            and (int(recurrence_years) > 0 or unlinked_cat == "capex")
        ):
            start_yr = int(norm_date[:4])
            posted_dt_iso = str(norm_date)[:10]
            active_conn.execute(
                """
                INSERT INTO capex_items (
                    name, origin_type, cost, start_year, target_date, created_date, recurrence_years,
                    ongoing_annual_spend_delta, linked_transaction_id, is_retired, notes, version, updated_at
                ) VALUES (?, 'register_linked', ?, ?, ?, ?, ?, ?, ?, 0, ?, 1, ?)
                """,
                (
                    norm["payee"],
                    float(incoming_amt),
                    start_yr,
                    posted_dt_iso,
                    posted_dt_iso,
                    int(recurrence_years),
                    float(ongoing_annual_spend_delta),
                    tx_id,
                    clean_memo,
                    now,
                ),
            )

        if bump_revision:
            bump_state_revision("create_transaction", conn=active_conn)
        row = active_conn.execute("SELECT * FROM transactions WHERE id = ?", (tx_id,)).fetchone()
        res = dict(row)
        res["reconciled"] = bool(res.get("reconciled", 0))
        res["deduplicated"] = False
        res["matched_transfer"] = False
        res["matched_mirror_only"] = False
        return res

__all__ = [
    "RETIREMENT_DISTRIBUTION_CATEGORIES",
    "import_statement_transaction",
    "is_real_external_id",
    "is_unclaimed_mirror_external_id",
    "upgrade_user_entry_row",
]
