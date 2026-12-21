"""
Bulk Register Mutations (`bulk_update_transactions`, `bulk_delete_transactions`)
and Day-0 Quick-Start Onboarding (`create_quick_start_accounts_batch`) Repository.
"""

from datetime import timedelta
import math
import numbers
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Union

from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_TYPE_CREDIT_CARD,
    ACCOUNT_TYPE_LOAN,
    ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
    ENTRY_SOURCE_USER_ENTERED,
    INVESTMENT_ACCOUNT_TYPES,
    PRIMARY_PORTFOLIO_ID,
    RECONCILE_STATUS_ACTIVE,
    RECONCILE_STATUS_SUPERSEDED,
    TAX_SHELTERED_ACCOUNT_TYPES,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_SHARES_IN,
    VALID_ACCOUNT_TYPES,
)
from ebenezer.db.accounts_and_portfolios import (
    ensure_positive_shares_price_available_in_conn,
    list_accounts,
    normalize_deductible_mortgage_flag,
    normalize_employer_plan_flag,
    validate_account_owner,
    validate_apy_yield_decimal,
)
from ebenezer.db.categories_and_payees import (
    auto_learn_payee_rule_in_conn,
    ensure_register_categories_in_rules_in_conn,
    validate_payee_rule_category,
)
from ebenezer.db.connection import (
    ConflictError,
    bump_state_revision,
    compute_transaction_fingerprint,
    get_active_user_timezone,
    get_db_connection,
    init_database,
    seed_primary_portfolio,
    utc_now_iso,
)
from ebenezer.db.transactions import delete_transaction_in_conn, normalize_register_fields
from ebenezer.finance.date_utils import user_today
from ebenezer.market_data import try_seed_register_tickers

__all__ = [
    "bulk_delete_transactions",
    "bulk_update_transactions",
    "create_quick_start_accounts_batch",
]


def _normalize_bulk_tx_ids(transaction_ids: Sequence[int]) -> List[int]:
    if not isinstance(transaction_ids, Sequence) or isinstance(transaction_ids, (str, bytes)):
        raise ValueError("transaction_ids must be a non-empty list of transaction IDs.")
    deduped: List[int] = []
    seen: Set[int] = set()
    for raw in transaction_ids:
        if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
            raise ValueError(f"Invalid transaction ID {raw!r}; expected a positive integer.")
        tid = int(raw)
        if tid <= 0:
            raise ValueError(f"Invalid transaction ID {tid}; expected a positive integer.")
        if tid not in seen:
            seen.add(tid)
            deduped.append(tid)
    if not deduped:
        raise ValueError("Select at least one register entry.")
    if len(deduped) > 5000:
        raise ValueError("Bulk transaction operations are capped at 5,000 entries per request.")
    return deduped


def _normalize_bulk_expected_versions(
    expected_versions: Optional[Mapping[Any, Any]],
) -> Dict[int, int]:
    if expected_versions is None:
        return {}
    if not isinstance(expected_versions, Mapping):
        raise ValueError("expected_versions must be a mapping of transaction_id to version.")
    out: Dict[int, int] = {}
    for raw_k, raw_v in expected_versions.items():
        if isinstance(raw_k, bool):
            raise ValueError(f"Invalid transaction ID {raw_k!r} in expected_versions.")
        if isinstance(raw_k, numbers.Integral):
            tid = int(raw_k)
        elif isinstance(raw_k, str) and raw_k.strip().isdigit():
            tid = int(raw_k.strip())
        else:
            raise ValueError(f"Invalid transaction ID {raw_k!r} in expected_versions.")
        if tid <= 0:
            raise ValueError(f"Invalid transaction ID {tid} in expected_versions.")
        if isinstance(raw_v, bool) or not isinstance(raw_v, numbers.Integral):
            raise ValueError(f"Invalid expected_version {raw_v!r} for transaction {tid}.")
        ver = int(raw_v)
        if ver <= 0:
            raise ValueError(f"Invalid expected_version {ver} for transaction {tid}.")
        out[tid] = ver
    return out


def bulk_update_transactions(
    transaction_ids: Sequence[int],
    category: str,
    expected_versions: Optional[Mapping[Any, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Atomically recategorizes eligible plain active non-split cash entries under a single
    `DB_WRITE_LOCK` and single `bump_state_revision`, skipping splits, transfers, security
    trades, opening/adjustment anchors, and superseded rows.
    """
    init_database(db_path=db_path)
    clean_ids = _normalize_bulk_tx_ids(transaction_ids)
    norm_exp_versions = _normalize_bulk_expected_versions(expected_versions)
    norm_cat = validate_payee_rule_category(category)
    now = utc_now_iso()

    with get_db_connection(db_path=db_path, write=True) as conn:
        ph = ",".join("?" for _ in clean_ids)
        rows = conn.execute(
            f"""
            SELECT id, version, payee, tx_type, category, is_split, transfer_account_id, transfer_tx_id,
                   ticker, shares_delta, reconcile_status
            FROM transactions
            WHERE id IN ({ph})
            """,
            clean_ids,
        ).fetchall()
        row_by_id = {int(r["id"]): r for r in rows}

        if norm_exp_versions:
            for tid in clean_ids:
                if tid in norm_exp_versions:
                    exp_v = norm_exp_versions[tid]
                    r_chk = row_by_id.get(tid)
                    if r_chk is None:
                        raise ConflictError(
                            f"Version conflict on transaction {tid}: row no longer exists (expected {exp_v})."
                        )
                    if int(r_chk["version"]) != exp_v:
                        raise ConflictError(
                            f"Version conflict on transaction {tid}: expected {exp_v}, found {r_chk['version']}"
                        )

        updated_ids: List[int] = []
        learned_payees: List[str] = []
        skipped_count = 0

        for tid in clean_ids:
            r = row_by_id.get(tid)
            if r is None:
                skipped_count += 1
                continue
            tx_t = str(r["tx_type"] or "").strip().lower()
            cur_cat = str(r["category"] or "").strip().lower()
            is_sp = bool(int(r["is_split"] or 0))
            rec_st = str(r["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
            has_sym = bool(str(r["ticker"] or "").strip())
            has_sh = abs(float(r["shares_delta"] or 0.0)) > 0.0
            if (
                is_sp
                or rec_st == RECONCILE_STATUS_SUPERSEDED
                or tx_t not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
                or r["transfer_account_id"] is not None
                or r["transfer_tx_id"] is not None
                or has_sym
                or has_sh
                or cur_cat in ("opening", "adjustment", "split", "transfer")
            ):
                skipped_count += 1
                continue

            conn.execute(
                """
                UPDATE transactions
                SET category = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE id = ?
                """,
                (norm_cat, now, tid),
            )
            updated_ids.append(tid)
            learned_payees.append(str(r["payee"] or ""))

        for p_str in dict.fromkeys(learned_payees):
            auto_learn_payee_rule_in_conn(
                conn,
                payee=p_str,
                category=norm_cat,
                now=now,
                allow_generic_tier_category=True,
            )

        if updated_ids:
            ensure_register_categories_in_rules_in_conn(conn, [norm_cat], now_iso=now)
            bump_state_revision("bulk_update_transactions", conn=conn)
        sys_row = conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()
        return {
            "updated_count": len(updated_ids),
            "skipped_count": skipped_count,
            "updated_ids": updated_ids,
            "category": norm_cat,
            "state_revision": int(sys_row["state_revision"]) if sys_row else 1,
        }


def bulk_delete_transactions(
    transaction_ids: Sequence[int],
    expected_versions: Optional[Mapping[Any, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Atomically deletes selected register entries (cleaning up paired transfer mirrors, split
    legs/mirrors, split-mirror parent links, and `capex_items.linked_transaction_id`) under
    one `DB_WRITE_LOCK` and one `bump_state_revision`.
    """
    init_database(db_path=db_path)
    clean_ids = _normalize_bulk_tx_ids(transaction_ids)
    norm_exp_versions = _normalize_bulk_expected_versions(expected_versions)
    now = utc_now_iso()
    deleted_primary_ids: List[int] = []
    all_removed_ids: Set[int] = set()

    with get_db_connection(db_path=db_path, write=True) as conn:
        if norm_exp_versions:
            ph = ",".join("?" for _ in clean_ids)
            pre_rows = {
                int(r["id"]): int(r["version"])
                for r in conn.execute(
                    f"SELECT id, version FROM transactions WHERE id IN ({ph})",
                    clean_ids,
                ).fetchall()
            }
            for tid in clean_ids:
                if tid in norm_exp_versions:
                    exp_v = norm_exp_versions[tid]
                    if tid not in pre_rows:
                        raise ConflictError(
                            f"Version conflict on transaction {tid}: row no longer exists (expected {exp_v})."
                        )
                    if pre_rows[tid] != exp_v:
                        raise ConflictError(
                            f"Version conflict on transaction {tid}: expected {exp_v}, found {pre_rows[tid]}"
                        )
        for tid in clean_ids:
            if tid in all_removed_ids:
                continue
            removed = delete_transaction_in_conn(conn, tid, now)
            if not removed:
                continue
            deleted_primary_ids.append(tid)
            all_removed_ids.update(removed)

        if all_removed_ids:
            bump_state_revision("bulk_delete_transactions", conn=conn)
        sys_row = conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()
        return {
            "deleted_count": len(deleted_primary_ids),
            "deleted_ids": sorted(all_removed_ids),
            "state_revision": int(sys_row["state_revision"]) if sys_row else 1,
        }


def create_quick_start_accounts_batch(
    accounts_spec: List[Dict[str, Any]],
    *,
    mark_onboarding_completed: bool = True,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Atomically creates Quick-Start accounts alongside backdated `opening_cash` and optional
    `shares_in` position entries under a single `DB_WRITE_LOCK` transaction, seeding EOD
    market data for any non-`CASH` security tickers up front.
    """
    init_database(db_path=db_path)
    normalized_items: List[Dict[str, Any]] = []
    all_tickers: Set[str] = set()

    for idx, raw_item in enumerate(accounts_spec or []):
        if not isinstance(raw_item, dict):
            raise ValueError(f"Quick-start account row {idx + 1} must be an object.")
        clean_name = str(raw_item.get("name") or "").strip()
        if not clean_name:
            raise ValueError(f"Quick-start account row {idx + 1} name cannot be empty.")
        norm_type = str(raw_item.get("account_type") or "").strip().lower()
        if norm_type not in VALID_ACCOUNT_TYPES:
            raise ValueError(
                f"Invalid account_type '{raw_item.get('account_type')}' on row {idx + 1}. "
                f"Must be one of {sorted(VALID_ACCOUNT_TYPES)}."
            )
        norm_owner = validate_account_owner(str(raw_item.get("owner") or ACCOUNT_OWNER_PERSON_1), norm_type)
        emp_int = normalize_employer_plan_flag(
            norm_type,
            False,
            raw_item.get("is_employer_plan", False),
            strict_bool_or_int01=True,
        )
        ded_mort_int = normalize_deductible_mortgage_flag(
            norm_type,
            raw_item.get("is_deductible_mortgage", False),
            strict_bool_or_int01=True,
        )
        apy_val = validate_apy_yield_decimal(
            raw_item.get("apy_yield", 0.0),
            f"apy_yield on '{clean_name}'",
        )

        raw_cash = raw_item.get("cash_balance", 0.0)
        if isinstance(raw_cash, bool) or not isinstance(raw_cash, numbers.Real):
            raise ValueError(f"cash_balance on '{clean_name}' must be a finite number.")
        cash_val = float(raw_cash)
        if not math.isfinite(cash_val):
            raise ValueError(f"cash_balance on '{clean_name}' must be finite.")
        if norm_type in (ACCOUNT_TYPE_CREDIT_CARD, ACCOUNT_TYPE_LOAN) and abs(cash_val) >= 0.005:
            cash_val = -abs(cash_val)

        raw_positions = raw_item.get("positions") or []
        if not isinstance(raw_positions, list):
            raise ValueError(f"positions on '{clean_name}' must be a list.")
        if raw_positions and norm_type not in INVESTMENT_ACCOUNT_TYPES:
            raise ValueError(
                f"Account '{clean_name}' ({norm_type}) cannot hold ticker positions; "
                f"use an investment account type ({sorted(INVESTMENT_ACCOUNT_TYPES)})."
            )

        norm_positions: List[Dict[str, Any]] = []
        for p_idx, pos in enumerate(raw_positions):
            if not isinstance(pos, dict):
                raise ValueError(f"Position {p_idx + 1} on '{clean_name}' must be an object.")
            sym = str(pos.get("ticker") or "").strip().upper()
            if not sym or sym == "CASH":
                raise ValueError(f"Position {p_idx + 1} on '{clean_name}' requires a valid non-CASH ticker.")
            raw_sh = pos.get("shares")
            if raw_sh is None or isinstance(raw_sh, bool) or not isinstance(raw_sh, numbers.Real):
                raise ValueError(f"Shares for {sym} on '{clean_name}' must be a positive number.")
            sh_val = float(raw_sh)
            if not math.isfinite(sh_val) or sh_val <= 0.0:
                raise ValueError(f"Shares for {sym} on '{clean_name}' must be greater than 0.")
            raw_cb = pos.get("cost_basis")
            cb_val: Optional[float] = None
            if raw_cb is not None:
                if isinstance(raw_cb, bool) or not isinstance(raw_cb, numbers.Real):
                    raise ValueError(f"cost_basis for {sym} on '{clean_name}' must be a non-negative number.")
                cb_f = float(raw_cb)
                if not math.isfinite(cb_f) or cb_f < 0.0:
                    raise ValueError(f"cost_basis for {sym} on '{clean_name}' must be >= 0.")
                cb_val = round(cb_f, 2)
            all_tickers.add(sym)
            norm_positions.append(
                {
                    "ticker": sym,
                    "shares": sh_val,
                    "cost_basis": cb_val,
                    "asset_class": pos.get("asset_class"),
                }
            )

        normalized_items.append(
            {
                "name": clean_name,
                "account_type": norm_type,
                "owner": norm_owner,
                "institution": str(raw_item.get("institution") or "").strip(),
                "apy_yield": apy_val,
                "is_employer_plan": emp_int,
                "is_deductible_mortgage": ded_mort_int,
                "cash_balance": round(cash_val, 2),
                "positions": norm_positions,
            }
        )

    latest_prices: Dict[str, float] = {}
    if all_tickers:
        for sym_chk in sorted(all_tickers):
            if not re.match(r"^[A-Z0-9._\-^:/]{1,32}$", sym_chk):
                raise ValueError(f"Invalid ticker symbol '{sym_chk}'.")
        sorted_syms = sorted(all_tickers)
        try_seed_register_tickers(sorted_syms, db_path=db_path)
        with get_db_connection(db_path=db_path, write=False) as rconn:
            for sym in sorted_syms:
                px_row = rconn.execute(
                    """
                    SELECT close_price
                    FROM market_prices
                    WHERE ticker = ?
                      AND COALESCE(source, 'eod') = 'eod'
                    ORDER BY price_date DESC
                    LIMIT 1
                    """,
                    (sym,),
                ).fetchone()
                if px_row is None:
                    px_row = rconn.execute(
                        """
                        SELECT close_price
                        FROM market_prices
                        WHERE ticker = ?
                          AND COALESCE(source, 'eod') != 'eod'
                        ORDER BY price_date DESC
                        LIMIT 1
                        """,
                        (sym,),
                    ).fetchone()
                if px_row is not None:
                    latest_prices[sym] = max(0.0, float(px_row["close_price"] or 0.0))

    for item in normalized_items:
        for pos in item["positions"]:
            sym = pos["ticker"]
            eod_px = latest_prices.get(sym, 0.0)
            has_pos_cb = pos["cost_basis"] is not None and float(pos["cost_basis"]) > 0.0
            if eod_px <= 0.0 and not has_pos_cb:
                raise ValueError(
                    f"Enter a positive cost basis for '{sym}' on '{item['name']}' or download closing market prices first."
                )

    open_date = (
        user_today(get_active_user_timezone(db_path=db_path)) - timedelta(days=1)
    ).isoformat()
    now = utc_now_iso()
    created_account_ids: List[int] = []
    tx_created_count = 0

    with get_db_connection(db_path=db_path, write=True) as conn:
        seed_primary_portfolio(conn)
        for item in normalized_items:
            pid = PRIMARY_PORTFOLIO_ID if item["account_type"] in INVESTMENT_ACCOUNT_TYPES else None
            cur_acct = conn.execute(
                """
                INSERT INTO accounts (
                    name, account_type, owner, is_closed, portfolio_id, institution, apy_yield, notes,
                    csv_column_mapping_json, is_employer_plan, is_deductible_mortgage, simplefin_account_id,
                    is_inherited, inherited_rule, inherited_final_year, inherited_death_year,
                    inherited_recalc_spouse, inherited_initial_divisor, version, updated_at
                ) VALUES (?, ?, ?, 0, ?, ?, ?, '', '{}', ?, ?, NULL, 0, '', NULL, NULL, 0, NULL, 1, ?)
                """,
                (
                    item["name"],
                    item["account_type"],
                    item["owner"],
                    pid,
                    item["institution"],
                    float(item["apy_yield"]),
                    int(item["is_employer_plan"]),
                    int(item["is_deductible_mortgage"]),
                    now,
                ),
            )
            acct_id = int(cur_acct.lastrowid)
            created_account_ids.append(acct_id)

            cash_bal = float(item["cash_balance"])
            if abs(cash_bal) >= 0.005:
                norm_cash = normalize_register_fields(
                    tx_type=TX_TYPE_OPENING_CASH,
                    payee="Opening balance",
                    amount=cash_bal,
                    category="opening",
                    ticker="",
                    asset_class="cash",
                    shares_delta=0.0,
                    price_per_share=0.0,
                    fee=0.0,
                    cost_basis_delta=0.0,
                    transfer_account_id=None,
                )
                ext_id = f"quickstart:cash:{acct_id}"
                fp_cash = compute_transaction_fingerprint(
                    account_id=acct_id,
                    posted_date=open_date,
                    amount=norm_cash["amount"],
                    payee=norm_cash["payee"],
                    external_id=ext_id,
                    tx_type=norm_cash["tx_type"],
                    ticker="",
                    shares_delta=0.0,
                )
                conn.execute(
                    """
                    INSERT INTO transactions (
                        account_id, posted_date, tx_type, payee, amount, category,
                        ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                        transfer_account_id, transfer_tx_id, reconciled, is_split,
                        entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                        memo, external_id, fingerprint, version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, '', 'cash', 0.0, 0.0, 0.0, 0.0, NULL, NULL, 1, 0, ?, 'active', NULL, '', '', ?, ?, 1, ?)
                    """,
                    (
                        acct_id,
                        open_date,
                        norm_cash["tx_type"],
                        norm_cash["payee"],
                        float(norm_cash["amount"]),
                        norm_cash["category"],
                        ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
                        ext_id,
                        fp_cash,
                        now,
                    ),
                )
                tx_created_count += 1

            is_tax_sheltered_acct = item["account_type"] in TAX_SHELTERED_ACCOUNT_TYPES
            for p_idx, pos in enumerate(item["positions"]):
                sym = pos["ticker"]
                sh = float(pos["shares"])
                eod_px = latest_prices.get(sym, 0.0)
                if pos["cost_basis"] is not None:
                    cb_in = float(pos["cost_basis"])
                    eff_px = (
                        eod_px
                        if eod_px > 0.0
                        else (round(cb_in / sh, 6) if (cb_in > 0.0 and sh > 0.0) else 0.0)
                    )
                    cb_delta = 0.0 if is_tax_sheltered_acct else cb_in
                else:
                    eff_px = eod_px
                    cb_delta = 0.0 if is_tax_sheltered_acct else round(sh * eod_px, 2)
                norm_pos = normalize_register_fields(
                    tx_type=TX_TYPE_SHARES_IN,
                    payee=f"Opening position ({sym})",
                    amount=0.0,
                    category="opening",
                    ticker=sym,
                    asset_class=pos.get("asset_class"),
                    shares_delta=sh,
                    price_per_share=eff_px,
                    fee=0.0,
                    cost_basis_delta=cb_delta,
                    transfer_account_id=None,
                )
                ensure_positive_shares_price_available_in_conn(conn, norm_pos)
                pos_ext_id = f"quickstart:pos:{acct_id}:{sym}:{p_idx + 1}"
                fp_pos = compute_transaction_fingerprint(
                    account_id=acct_id,
                    posted_date=open_date,
                    amount=0.0,
                    payee=norm_pos["payee"],
                    external_id=pos_ext_id,
                    tx_type=norm_pos["tx_type"],
                    ticker=norm_pos["ticker"],
                    shares_delta=norm_pos["shares_delta"],
                )
                conn.execute(
                    """
                    INSERT INTO transactions (
                        account_id, posted_date, tx_type, payee, amount, category,
                        ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                        transfer_account_id, transfer_tx_id, reconciled, is_split,
                        entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                        memo, external_id, fingerprint, version, updated_at
                    ) VALUES (?, ?, ?, ?, 0.0, ?, ?, ?, ?, ?, 0.0, ?, NULL, NULL, 1, 0, ?, 'active', NULL, '', '', ?, ?, 1, ?)
                    """,
                    (
                        acct_id,
                        open_date,
                        norm_pos["tx_type"],
                        norm_pos["payee"],
                        norm_pos["category"],
                        norm_pos["ticker"],
                        norm_pos["asset_class"],
                        float(norm_pos["shares_delta"]),
                        float(norm_pos["price_per_share"]),
                        float(norm_pos["cost_basis_delta"]),
                        ENTRY_SOURCE_USER_ENTERED,
                        pos_ext_id,
                        fp_pos,
                        now,
                    ),
                )
                tx_created_count += 1

        if mark_onboarding_completed:
            conn.execute(
                "UPDATE user_profile SET onboarding_completed = 1, version = version + 1, updated_at = ? WHERE id = 1",
                (now,),
            )

        if normalized_items or mark_onboarding_completed:
            bump_state_revision("quick_start_accounts", conn=conn)

        sys_after = conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()
        prof_after = conn.execute("SELECT onboarding_completed FROM user_profile WHERE id = 1").fetchone()

    all_accts = list_accounts(db_path=db_path)
    created_set = set(created_account_ids)
    created_dicts = [a for a in all_accts if int(a["id"]) in created_set]
    return {
        "accounts_created": created_dicts,
        "transactions_created": tx_created_count,
        "onboarding_completed": bool(prof_after["onboarding_completed"] if prof_after else 0),
        "state_revision": int(sys_after["state_revision"] if sys_after else 1),
    }
