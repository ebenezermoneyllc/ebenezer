"""
Statement-as-Truth Reconciliation, Day-0 Opening Setup & Transaction Restore Repository.
"""

from datetime import datetime, timedelta
import logging
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ebenezer.config import (
    ENTRY_SOURCE_DOWNLOADED,
    ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
    ENTRY_SOURCE_USER_ENTERED,
    INVESTMENT_ACCOUNT_TYPES,
    RECONCILE_STATUS_ACTIVE,
    TX_TYPE_BALANCE_ADJUSTMENT,
    TX_TYPE_BUY,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    TX_TYPE_TRANSFER,
)
from ebenezer.db.accounts_and_portfolios import (
    apply_register_share_row_to_pos_state,
    build_split_valuation_context,
    compute_account_ledgers,
    ensure_positive_shares_price_available_in_conn,
    hydrate_account_row,
    scale_quote_for_register_splits,
)
from ebenezer.db.categories_and_payees import auto_learn_payee_rule_in_conn
from ebenezer.db.connection import (
    ConflictError,
    TAX_SHELTERED_INVESTMENT_TYPES,
    bump_state_revision,
    compute_transaction_fingerprint,
    get_active_user_timezone,
    get_db_connection,
    utc_now_iso,
)
from ebenezer.db.profile_and_quotes import get_latest_and_prev_ticker_prices
from ebenezer.db.transactions import (
    RETIREMENT_DISTRIBUTION_CATEGORIES,
    cleanup_detached_counterpart_in_conn,
    is_unclaimed_mirror_external_id,
    load_splits_by_tx_ids,
    normalize_register_fields,
)
from ebenezer.finance.date_utils import user_today_iso
from ebenezer.market_data import try_seed_register_tickers
from ebenezer.tx_type_inference import infer_cash_tx_type

logger = logging.getLogger(__name__)

_RECONCILE_PAYEE_NOISE_TOKENS: Set[str] = {
    "pos",
    "debit",
    "credit",
    "card",
    "purchase",
    "ach",
    "online",
    "payment",
    "pymt",
    "the",
    "inc",
    "llc",
    "corp",
    "co",
    "store",
    "www",
    "com",
}

SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING: str = (
    "A balance_adjustment will match your account balance to the statement, however "
    "unimported transactions in the skipped period are not categorized—so category "
    "income and spending totals for that period will be inaccurate unless you import "
    "the missing statement."
)


def _payee_tokens(raw_payee: str) -> Set[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", (raw_payee or "").lower()) if len(w) >= 2 and not w.isdigit()]
    filtered = {w for w in words if w not in _RECONCILE_PAYEE_NOISE_TOKENS}
    return filtered if filtered else set(words)


def _payee_similarity_score(payee_a: str, payee_b: str) -> Tuple[float, bool]:
    toks_a = _payee_tokens(payee_a)
    toks_b = _payee_tokens(payee_b)
    if not toks_a or not toks_b:
        return 0.0, False
    overlap = toks_a & toks_b
    if overlap:
        union_len = max(1, len(toks_a | toks_b))
        return len(overlap) / union_len, True
    for ta in toks_a:
        if len(ta) >= 4:
            for tb in toks_b:
                if len(tb) >= 4 and (ta.startswith(tb) or tb.startswith(ta) or ta in tb or tb in ta):
                    return 0.35, True
    return 0.0, False


def _parse_bridge_window(raw_window: str) -> Optional[Tuple[str, str]]:
    clean = str(raw_window or "").strip()
    if ".." not in clean:
        return None
    parts = clean.split("..", 1)
    start_s = parts[0].strip()[:10]
    end_s = parts[1].strip()[:10]
    if len(start_s) != 10 or len(end_s) != 10:
        return None
    try:
        datetime.strptime(start_s, "%Y-%m-%d")
        datetime.strptime(end_s, "%Y-%m-%d")
    except ValueError:
        return None
    return (start_s, end_s) if start_s <= end_s else (end_s, start_s)


def _serialize_reconcile_tx_row(
    row_dict: Dict[str, Any],
    splits_by_tx: Dict[int, List[Dict[str, Any]]],
    acct_names: Dict[int, str],
) -> Dict[str, Any]:
    tx_id = int(row_dict["id"])
    is_sp = bool(int(row_dict.get("is_split") or 0))
    t_acct = row_dict.get("transfer_account_id")
    return {
        "id": tx_id,
        "account_id": int(row_dict["account_id"]),
        "posted_date": str(row_dict["posted_date"])[:10],
        "tx_type": str(row_dict.get("tx_type") or TX_TYPE_CASH_OUT),
        "payee": str(row_dict.get("payee") or ""),
        "amount": round(float(row_dict.get("amount") or 0.0), 2),
        "category": str(row_dict.get("category") or "essential"),
        "ticker": str(row_dict.get("ticker") or ""),
        "shares_delta": float(row_dict.get("shares_delta") or 0.0),
        "memo": str(row_dict.get("memo") or ""),
        "is_split": is_sp,
        "splits": splits_by_tx.get(tx_id, []) if is_sp else [],
        "transfer_account_id": int(t_acct) if t_acct is not None else None,
        "transfer_tx_id": (
            int(row_dict["transfer_tx_id"]) if row_dict.get("transfer_tx_id") is not None else None
        ),
        "counterpart_account_name": acct_names.get(int(t_acct), "") if t_acct is not None else "",
        "reconciled": bool(int(row_dict.get("reconciled") or 0)),
        "entry_source": str(row_dict.get("entry_source") or ENTRY_SOURCE_USER_ENTERED),
        "reconcile_status": str(row_dict.get("reconcile_status") or RECONCILE_STATUS_ACTIVE),
        "reconcile_bridge_window": str(row_dict.get("reconcile_bridge_window") or ""),
        "version": int(row_dict.get("version") or 1),
    }


_HEALABLE_BRIDGE_TX_TYPES: frozenset[str] = frozenset(
    {TX_TYPE_BALANCE_ADJUSTMENT, TX_TYPE_SHARES_IN, TX_TYPE_SHARES_OUT, TX_TYPE_STOCK_SPLIT}
)

_NON_EDITABLE_DOWNLOADED_CATEGORY_KEYS: frozenset[str] = frozenset(
    {
        "split",
        "opening",
        "adjustment",
        "reconcile_adjustment",
        "investment",
        "transfer",
    }
)


def _resolve_downloaded_category_overrides(
    category_overrides: Optional[List[Dict[str, Any]]],
    dl_by_id: Dict[int, Dict[str, Any]],
    paired_dl_ids: Set[int],
) -> Dict[int, str]:
    """
    Validates and normalizes user category selections on unlinked plain-cash `downloaded_only`
    statement rows. Ignores IDs subsequently paired in `paired_dl_ids` (where manual categories
    or splits govern) and raises `ValueError` on unknown IDs, non-cash trades, or system-only keys.
    """
    if not category_overrides:
        return {}
    resolved: Dict[int, str] = {}
    for ovr in category_overrides:
        d_id = int(ovr["downloaded_tx_id"])
        raw_cat = str(ovr.get("category") or "").strip()
        if not raw_cat:
            raise ValueError(f"Category override for downloaded_tx_id={d_id} cannot be empty.")
        d_row = dl_by_id.get(d_id)
        if d_row is None:
            raise ValueError(
                f"Invalid category_override: downloaded_tx_id={d_id} is not an unreconciled downloaded entry in this window."
            )
        if d_id in paired_dl_ids:
            continue
        tx_t = str(d_row.get("tx_type") or "").strip().lower()
        if (
            tx_t not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
            or bool(int(d_row.get("is_split") or 0))
            or d_row.get("transfer_account_id") is not None
            or d_row.get("transfer_tx_id") is not None
        ):
            raise ValueError(
                f"Category override is supported only on unlinked cash entries (downloaded_tx_id={d_id}, tx_type='{tx_t}')."
            )
        probe_key = raw_cat.lower()
        if probe_key in _NON_EDITABLE_DOWNLOADED_CATEGORY_KEYS:
            raise ValueError(
                f"System category '{raw_cat}' cannot be assigned directly to downloaded cash entry id={d_id}."
            )
        norm = normalize_register_fields(
            tx_type=tx_t,
            payee=str(d_row.get("payee") or "Statement Entry"),
            amount=float(d_row.get("amount") or 0.0),
            category=raw_cat,
            ticker="",
            asset_class=None,
            shares_delta=0.0,
            price_per_share=0.0,
            fee=0.0,
            cost_basis_delta=0.0,
            transfer_account_id=None,
        )
        norm_cat = str(norm["category"])
        if norm_cat in _NON_EDITABLE_DOWNLOADED_CATEGORY_KEYS:
            raise ValueError(
                f"System category '{norm_cat}' cannot be assigned directly to downloaded cash entry id={d_id}."
            )
        resolved[d_id] = norm_cat
    return resolved


def _compute_planned_reconcile_adjustments(
    conn: sqlite3.Connection,
    *,
    account_id: int = 0,
    acct_type: str,
    projected_active_rows: List[Dict[str, Any]],
    has_downloaded_batch: bool,
    is_first_balance_reconcile: bool,
    has_opening_shares: bool,
    effective_as_of: str,
    use_opening_date: bool,
    target_cash_balance: Optional[float],
    derived_ending_balance: float,
    statement_opening_balance: Optional[float],
    opening_balance_diff: float,
    ending_balance_diff: float,
    residual_ending_diff: float,
    date_gap_detected: bool,
    gap_detected: bool,
    gap_window: Optional[List[str]],
    insert_balance_adjustment: Optional[bool],
    target_positions: Optional[List[Dict[str, Any]]],
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    """
    Shared pure planner computing `(cash_adj_specs, share_adj_specs, cash_diff)` for both
    `preview_account_reconcile` (`planned_adjustments`) and `reconcile_account` so live UI
    previews and committed SQLite adjustments agree penny-for-penny and share-for-share.
    """
    proj_dates = [str(r["posted_date"])[:10] for r in projected_active_rows if r.get("posted_date")]
    min_dt_str = min(proj_dates) if proj_dates else None

    cash_adj_specs: List[Dict[str, Any]] = []
    cash_diff = 0.0

    if has_downloaded_batch:
        if is_first_balance_reconcile:
            if target_cash_balance is not None and insert_balance_adjustment is not False:
                cash_diff = round(float(target_cash_balance) - float(derived_ending_balance), 2)
                if abs(cash_diff) >= 0.01:
                    anchor_ref_iso = min(min_dt_str[:10], effective_as_of) if min_dt_str else effective_as_of
                    anchor_dt = (
                        (datetime.strptime(anchor_ref_iso, "%Y-%m-%d").date() - timedelta(days=1)).isoformat()
                        if (use_opening_date and min_dt_str)
                        else effective_as_of
                    )
                    c_type = TX_TYPE_OPENING_CASH if use_opening_date else TX_TYPE_BALANCE_ADJUSTMENT
                    cash_adj_specs.append(
                        {
                            "kind": "cash",
                            "posted_date": anchor_dt,
                            "tx_type": c_type,
                            "payee": (
                                "Opening Cash Balance (Reconciled)"
                                if use_opening_date
                                else "Statement Balance Adjustment"
                            ),
                            "amount": cash_diff,
                            "pre_adjustment_balance": round(float(derived_ending_balance), 2),
                            "category": "opening" if use_opening_date else "adjustment",
                            "memo": f"Matched statement cash balance (${float(target_cash_balance):,.2f})",
                            "bridge_window": "",
                        }
                    )
        else:
            should_bridge_opening = (
                statement_opening_balance is not None
                and abs(float(opening_balance_diff)) >= 0.01
                and insert_balance_adjustment is not False
            )
            if should_bridge_opening:
                cash_diff = round(float(opening_balance_diff), 2)
                gw = gap_window or [effective_as_of, effective_as_of]
                cash_adj_specs.append(
                    {
                        "kind": "cash",
                        "posted_date": gw[1],
                        "tx_type": TX_TYPE_BALANCE_ADJUSTMENT,
                        "payee": "Skipped Statement Balance Adjustment",
                        "amount": cash_diff,
                        "pre_adjustment_balance": round(float(derived_ending_balance), 2),
                        "category": "adjustment",
                        "memo": f"Bridged skipped period ({gw[0]}..{gw[1]}) to statement opening balance",
                        "bridge_window": f"{gw[0]}..{gw[1]}",
                    }
                )
                if insert_balance_adjustment is True and abs(float(residual_ending_diff)) >= 0.01:
                    res_diff = round(float(residual_ending_diff), 2)
                    cash_diff = round(cash_diff + res_diff, 2)
                    cash_adj_specs.append(
                        {
                            "kind": "cash",
                            "posted_date": effective_as_of,
                            "tx_type": TX_TYPE_BALANCE_ADJUSTMENT,
                            "payee": "Statement Balance Adjustment",
                            "amount": res_diff,
                            "pre_adjustment_balance": round(
                                float(derived_ending_balance) + float(opening_balance_diff), 2
                            ),
                            "category": "adjustment",
                            "memo": f"Matched statement cash balance (${float(target_cash_balance):,.2f})",
                            "bridge_window": "",
                        }
                    )
            elif insert_balance_adjustment is True and target_cash_balance is not None:
                eff_diff = round(float(ending_balance_diff), 2)
                if abs(eff_diff) >= 0.01:
                    cash_diff = eff_diff
                    if date_gap_detected and gap_window:
                        gw = gap_window
                        cash_adj_specs.append(
                            {
                                "kind": "cash",
                                "posted_date": gw[1],
                                "tx_type": TX_TYPE_BALANCE_ADJUSTMENT,
                                "payee": "Skipped Statement Balance Adjustment",
                                "amount": cash_diff,
                                "pre_adjustment_balance": round(float(derived_ending_balance), 2),
                                "category": "adjustment",
                                "memo": f"Bridged skipped period ({gw[0]}..{gw[1]}) to statement balance",
                                "bridge_window": f"{gw[0]}..{gw[1]}",
                            }
                        )
                    else:
                        cash_adj_specs.append(
                            {
                                "kind": "cash",
                                "posted_date": effective_as_of,
                                "tx_type": TX_TYPE_BALANCE_ADJUSTMENT,
                                "payee": "Statement Balance Adjustment",
                                "amount": cash_diff,
                                "pre_adjustment_balance": round(float(derived_ending_balance), 2),
                                "category": "adjustment",
                                "memo": f"Matched statement cash balance (${float(target_cash_balance):,.2f})",
                                "bridge_window": "",
                            }
                        )
            elif target_cash_balance is not None:
                cash_diff = round(float(ending_balance_diff), 2)
    else:
        # Manual-only account (`0` downloaded rows in window)
        if target_cash_balance is not None:
            curr_active_cash = round(float(derived_ending_balance), 2)
            cash_diff = round(float(target_cash_balance) - curr_active_cash, 2)
            if abs(cash_diff) >= 0.01 and insert_balance_adjustment is not False:
                if is_first_balance_reconcile:
                    if use_opening_date and min_dt_str:
                        anchor_ref_iso = min(min_dt_str[:10], effective_as_of)
                        earliest_dt = datetime.strptime(anchor_ref_iso, "%Y-%m-%d").date()
                        adj_dt = (earliest_dt - timedelta(days=1)).isoformat()
                        c_type = TX_TYPE_OPENING_CASH
                        c_payee = "Opening Cash Balance (Reconciled)"
                    else:
                        has_on_or_before = bool(min_dt_str and min_dt_str[:10] <= effective_as_of)
                        adj_dt = effective_as_of
                        c_type = TX_TYPE_OPENING_CASH if not has_on_or_before else TX_TYPE_BALANCE_ADJUSTMENT
                        c_payee = "Opening Cash Balance" if not has_on_or_before else "Statement Balance Adjustment"
                    cash_adj_specs.append(
                        {
                            "kind": "cash",
                            "posted_date": adj_dt,
                            "tx_type": c_type,
                            "payee": c_payee,
                            "amount": cash_diff,
                            "pre_adjustment_balance": curr_active_cash,
                            "category": "opening" if c_type == TX_TYPE_OPENING_CASH else "adjustment",
                            "memo": f"Matched statement cash balance (${float(target_cash_balance):,.2f})",
                            "bridge_window": "",
                        }
                    )
                elif gap_detected and gap_window:
                    gw = gap_window
                    cash_adj_specs.append(
                        {
                            "kind": "cash",
                            "posted_date": gw[1],
                            "tx_type": TX_TYPE_BALANCE_ADJUSTMENT,
                            "payee": "Skipped Statement Balance Adjustment",
                            "amount": cash_diff,
                            "pre_adjustment_balance": curr_active_cash,
                            "category": "adjustment",
                            "memo": f"Bridged skipped period ({gw[0]}..{gw[1]}) to statement balance",
                            "bridge_window": f"{gw[0]}..{gw[1]}",
                        }
                    )
                else:
                    # Repeat manual reconcile: never backdate to Day-0 or emit opening_cash
                    cash_adj_specs.append(
                        {
                            "kind": "cash",
                            "posted_date": effective_as_of,
                            "tx_type": TX_TYPE_BALANCE_ADJUSTMENT,
                            "payee": "Statement Balance Adjustment",
                            "amount": cash_diff,
                            "pre_adjustment_balance": curr_active_cash,
                            "category": "adjustment",
                            "memo": f"Matched statement cash balance (${float(target_cash_balance):,.2f})",
                            "bridge_window": "",
                        }
                    )

    share_adj_specs: List[Dict[str, Any]] = []
    if not target_positions or acct_type not in INVESTMENT_ACCOUNT_TYPES:
        return cash_adj_specs, share_adj_specs, cash_diff

    pos_cutoff_iso = effective_as_of
    curr_pos_state: Dict[str, Dict[str, Any]] = {}
    for sr in projected_active_rows:
        sr_dt = str(sr.get("posted_date") or "")[:10]
        if sr_dt > pos_cutoff_iso:
            continue
        sym_sr = str(sr.get("ticker") or "").strip().upper()
        if not sym_sr or sym_sr == "CASH":
            continue
        apply_register_share_row_to_pos_state(curr_pos_state, sr)

    pos_anchor_ref_iso = min(min_dt_str[:10], effective_as_of) if min_dt_str else effective_as_of
    is_first_share_setup = bool(is_first_balance_reconcile and not has_opening_shares)
    opening_pos_adj_date = (
        (datetime.strptime(pos_anchor_ref_iso, "%Y-%m-%d").date() - timedelta(days=1)).isoformat()
        if (use_opening_date and min_dt_str and is_first_share_setup)
        else effective_as_of
    )
    is_skipped_bridge = bool(not is_first_balance_reconcile and gap_detected and gap_window)
    bridge_date_iso = gap_window[1] if (is_skipped_bridge and gap_window) else pos_cutoff_iso
    bridge_win_str = f"{gap_window[0]}..{gap_window[1]}" if (is_skipped_bridge and gap_window) else ""

    req_syms = sorted(
        {
            str(tgt.get("ticker") or "").strip().upper()
            for tgt in target_positions
            if str(tgt.get("ticker") or "").strip() and str(tgt.get("ticker") or "").strip().upper() != "CASH"
        }
    )
    px_cutoff = bridge_date_iso if is_skipped_bridge else pos_cutoff_iso
    prices_info = (
        get_latest_and_prev_ticker_prices(
            tickers=req_syms, db_path=db_path, conn=conn, as_of_date=px_cutoff
        )
        if req_syms
        else {}
    )
    split_ctx = build_split_valuation_context(
        conn, projected_active_rows, req_syms, cutoff_date=px_cutoff
    )
    eff_aid = int(account_id or (projected_active_rows[0]["account_id"] if projected_active_rows else 0))
    is_tax_sheltered = acct_type in TAX_SHELTERED_INVESTMENT_TYPES

    for tgt in target_positions:
        sym = str(tgt.get("ticker") or "").strip().upper()
        if not sym or sym == "CASH":
            continue
        tgt_shares = float(tgt["target_shares"])
        curr_st = curr_pos_state.get(sym, {})
        curr_shares = float(curr_st.get("shares") or 0.0)
        curr_basis_total = (
            max(0.0, float(curr_st.get("cost_basis") or 0.0))
            if curr_shares > 0.0
            else 0.0
        )
        sh_diff = round(tgt_shares - curr_shares, 6)
        if is_skipped_bridge:
            ticker_pos_adj_date = bridge_date_iso
        elif is_first_share_setup and abs(curr_shares) <= 1e-9:
            ticker_pos_adj_date = opening_pos_adj_date
        else:
            ticker_pos_adj_date = pos_cutoff_iso

        basis_opt = None if is_tax_sheltered else tgt.get("cost_basis_total")
        cls_opt = tgt.get("asset_class")
        explicit_split = bool(tgt.get("is_stock_split", False))
        px_meta = prices_info.get(sym) or {}
        px_val = float(px_meta.get("last_price") or 0.0)
        if px_val > 0.0:
            px_val = scale_quote_for_register_splits(
                split_ctx,
                eff_aid,
                sym,
                px_val,
                str(px_meta.get("as_of_date") or ""),
                pos_cutoff_iso,
            )
        if px_val <= 0.0:
            px_val = float(curr_st.get("last_trade_price") or 0.0)
        if px_val <= 0.0 and curr_shares > 1e-9 and curr_basis_total > 0.0:
            px_val = curr_basis_total / curr_shares

        if abs(sh_diff) <= 1e-6:
            if basis_opt is not None and curr_shares > 1e-6:
                target_b = max(0.0, round(float(basis_opt), 2))
                basis_diff = round(target_b - curr_basis_total, 2)
                if abs(basis_diff) >= 0.01:
                    share_adj_specs.append(
                        {
                            "kind": "shares",
                            "posted_date": pos_cutoff_iso,
                            "tx_type": TX_TYPE_SHARES_IN,
                            "payee": f"Cost Basis Adjustment — {sym}",
                            "category": "adjustment",
                            "ticker": sym,
                            "asset_class": cls_opt,
                            "shares_delta": 0.0,
                            "price_per_share": 0.0,
                            "cost_basis_delta": basis_diff,
                            "memo": f"Matched statement cost basis (${target_b:,.2f})",
                            "bridge_window": "",
                        }
                    )
            continue

        if sh_diff > 0.0:
            if explicit_split and curr_shares > 0.0:
                share_adj_specs.append(
                    {
                        "kind": "shares",
                        "posted_date": ticker_pos_adj_date,
                        "tx_type": TX_TYPE_STOCK_SPLIT,
                        "payee": f"Stock Split / Share Adjustment — {sym}",
                        "category": "adjustment",
                        "ticker": sym,
                        "asset_class": cls_opt,
                        "shares_delta": sh_diff,
                        "price_per_share": 0.0,
                        "cost_basis_delta": 0.0,
                        "memo": f"Matched statement share count ({tgt_shares:g} sh)",
                        "bridge_window": bridge_win_str,
                    }
                )
            else:
                if is_tax_sheltered:
                    basis_to_add = 0.0
                elif basis_opt is not None:
                    basis_to_add = round(max(0.0, float(basis_opt)) - curr_basis_total, 2)
                else:
                    basis_to_add = round(sh_diff * px_val, 2)

                if is_skipped_bridge:
                    s_payee = f"Skipped Statement Share Adjustment — {sym}"
                    s_cat = "adjustment"
                elif is_first_share_setup and curr_shares <= 0.0:
                    s_payee = f"Opening Shares — {sym}"
                    s_cat = "opening"
                else:
                    s_payee = f"Share Adjustment — {sym}"
                    s_cat = "adjustment"

                share_adj_specs.append(
                    {
                        "kind": "shares",
                        "posted_date": ticker_pos_adj_date,
                        "tx_type": TX_TYPE_SHARES_IN,
                        "payee": s_payee,
                        "category": s_cat,
                        "ticker": sym,
                        "asset_class": cls_opt,
                        "shares_delta": sh_diff,
                        "price_per_share": round(px_val, 4) if px_val > 0.0 else 0.0,
                        "cost_basis_delta": basis_to_add,
                        "memo": (
                            f"Bridged skipped period ({bridge_win_str}) to statement share count ({tgt_shares:g} sh)"
                            if is_skipped_bridge
                            else f"Matched statement share count ({tgt_shares:g} sh)"
                        ),
                        "bridge_window": bridge_win_str,
                    }
                )
        else:
            s_out_payee = (
                f"Skipped Statement Share Adjustment — {sym}"
                if is_skipped_bridge
                else f"Share Adjustment — {sym}"
            )
            s_out_memo = (
                f"Bridged skipped period ({bridge_win_str}) to statement share count ({tgt_shares:g} sh)"
                if is_skipped_bridge
                else f"Matched statement share count ({tgt_shares:g} sh)"
            )
            if basis_opt is None:
                share_adj_specs.append(
                    {
                        "kind": "shares",
                        "posted_date": ticker_pos_adj_date,
                        "tx_type": TX_TYPE_SHARES_OUT,
                        "payee": s_out_payee,
                        "category": "adjustment",
                        "ticker": sym,
                        "asset_class": cls_opt,
                        "shares_delta": sh_diff,
                        "price_per_share": round(px_val, 4) if px_val > 0.0 else 0.0,
                        "cost_basis_delta": None,
                        "memo": s_out_memo,
                        "bridge_window": bridge_win_str,
                    }
                )
            else:
                target_b = max(0.0, round(float(basis_opt), 2))
                if tgt_shares <= 1e-6:
                    basis_diff = round(-curr_basis_total, 2)
                    share_adj_specs.append(
                        {
                            "kind": "shares",
                            "posted_date": ticker_pos_adj_date,
                            "tx_type": TX_TYPE_SHARES_OUT,
                            "payee": s_out_payee,
                            "category": "adjustment",
                            "ticker": sym,
                            "asset_class": cls_opt,
                            "shares_delta": sh_diff,
                            "price_per_share": round(px_val, 4) if px_val > 0.0 else 0.0,
                            "cost_basis_delta": basis_diff,
                            "memo": s_out_memo,
                            "bridge_window": bridge_win_str,
                        }
                    )
                else:
                    basis_diff = round(target_b - curr_basis_total, 2)
                    if abs(basis_diff) >= 0.01:
                        share_adj_specs.append(
                            {
                                "kind": "shares",
                                "posted_date": ticker_pos_adj_date,
                                "tx_type": TX_TYPE_SHARES_OUT,
                                "payee": s_out_payee,
                                "category": "adjustment",
                                "ticker": sym,
                                "asset_class": cls_opt,
                                "shares_delta": sh_diff,
                                "price_per_share": round(px_val, 4) if px_val > 0.0 else 0.0,
                                "cost_basis_delta": basis_diff,
                                "memo": s_out_memo,
                                "bridge_window": bridge_win_str,
                            }
                        )
                    else:
                        share_adj_specs.append(
                            {
                                "kind": "shares",
                                "posted_date": ticker_pos_adj_date,
                                "tx_type": TX_TYPE_SHARES_OUT,
                                "payee": s_out_payee,
                                "category": "adjustment",
                                "ticker": sym,
                                "asset_class": cls_opt,
                                "shares_delta": sh_diff,
                                "price_per_share": round(px_val, 4) if px_val > 0.0 else 0.0,
                                "cost_basis_delta": 0.0,
                                "memo": s_out_memo,
                                "bridge_window": bridge_win_str,
                            }
                        )
                        post_relief = (
                            max(0.0, curr_basis_total * (1.0 - min(1.0, abs(sh_diff) / curr_shares)))
                            if curr_shares > 1e-9
                            else 0.0
                        )
                        gap_b = round(target_b - post_relief, 2)
                        if abs(gap_b) >= 0.01:
                            share_adj_specs.append(
                                {
                                    "kind": "shares",
                                    "posted_date": ticker_pos_adj_date,
                                    "tx_type": TX_TYPE_SHARES_IN,
                                    "payee": f"Cost Basis Adjustment — {sym}",
                                    "category": "adjustment",
                                    "ticker": sym,
                                    "asset_class": cls_opt,
                                    "shares_delta": 0.0,
                                    "price_per_share": 0.0,
                                    "cost_basis_delta": gap_b,
                                    "memo": f"Matched statement cost basis (${target_b:,.2f})",
                                    "bridge_window": bridge_win_str,
                                }
                            )

    return cash_adj_specs, share_adj_specs, cash_diff


def _plan_account_reconcile(
    conn: sqlite3.Connection,
    *,
    account_id: int,
    window_start: Optional[str] = None,
    window_end: Optional[str] = None,
    as_of_date: Optional[str] = None,
    statement_opening_balance: Optional[float] = None,
    target_cash_balance: Optional[float] = None,
    target_positions: Optional[List[Dict[str, Any]]] = None,
    insert_balance_adjustment: Optional[bool] = None,
    use_opening_date: bool = True,
    pair_overrides: Optional[List[Dict[str, Any]]] = None,
    category_overrides: Optional[List[Dict[str, Any]]] = None,
    unpair_tx_ids: Optional[List[int]] = None,
    keep_pending_tx_ids: Optional[List[int]] = None,
    supersede_tx_ids: Optional[List[int]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    acct_row = conn.execute("SELECT * FROM accounts WHERE id = ?", (int(account_id),)).fetchone()
    if not acct_row:
        raise ValueError(f"Account id={account_id} not found.")
    acct = hydrate_account_row(acct_row)
    acct_type = str(acct.get("account_type") or "").strip().lower()
    non_cash_targets = [
        t for t in (target_positions or [])
        if str(t.get("ticker") or "").strip() and str(t.get("ticker") or "").strip().upper() != "CASH"
    ]
    if non_cash_targets and acct_type not in INVESTMENT_ACCOUNT_TYPES:
        raise ValueError(
            f"Account '{acct['name']}' ({acct_type}) does not hold investment share positions."
        )

    acct_names = {
        int(r["id"]): str(r["name"])
        for r in conn.execute("SELECT id, name FROM accounts").fetchall()
    }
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
    active_by_id: Dict[int, Dict[str, Any]] = {int(r["id"]): r for r in active_rows}
    split_ids = [int(r["id"]) for r in active_rows if int(r.get("is_split") or 0) == 1]
    splits_by_tx = load_splits_by_tx_ids(conn, split_ids, acct_names=acct_names)

    unrec_dl_all = [
        r
        for r in active_rows
        if str(r.get("entry_source") or "") == ENTRY_SOURCE_DOWNLOADED
        and int(r.get("reconciled") or 0) == 0
    ]

    explicit_start = str(window_start or "").strip()[:10]
    explicit_end = str(window_end or "").strip()[:10]
    if explicit_start:
        datetime.strptime(explicit_start, "%Y-%m-%d")
    if explicit_end:
        datetime.strptime(explicit_end, "%Y-%m-%d")

    eff_window_start: Optional[str] = None
    eff_window_end: Optional[str] = None
    if explicit_start and explicit_end:
        if explicit_start > explicit_end:
            raise ValueError(f"window_start ({explicit_start}) cannot be after window_end ({explicit_end}).")
        eff_window_start = explicit_start
        eff_window_end = explicit_end
    elif unrec_dl_all:
        dl_min = min(str(r["posted_date"])[:10] for r in unrec_dl_all)
        dl_max = max(str(r["posted_date"])[:10] for r in unrec_dl_all)
        meta_start = acct.get("last_download_start") or ""
        meta_end = acct.get("last_download_end") or ""
        if (
            meta_start
            and meta_end
            and meta_start <= meta_end
            and meta_start <= dl_max
            and meta_end >= dl_min
        ):
            eff_window_start = min(dl_min, meta_start)
            eff_window_end = max(dl_max, meta_end)
        else:
            eff_window_start = explicit_start or dl_min
            eff_window_end = explicit_end or dl_max
        if eff_window_start > eff_window_end:
            eff_window_start, eff_window_end = eff_window_end, eff_window_start

    dl_in_window = (
        [
            r
            for r in unrec_dl_all
            if eff_window_start <= str(r["posted_date"])[:10] <= eff_window_end
        ]
        if (eff_window_start and eff_window_end)
        else []
    )
    has_downloaded_batch = bool(dl_in_window or (explicit_start and explicit_end))
    last_rec_date_probe = str(acct.get("last_reconciled_date") or "").strip()[:10]
    dl_meta_as_of = str(acct.get("last_download_as_of") or acct.get("last_download_end") or "").strip()[:10]
    has_unreconciled_dl_meta = bool(
        has_downloaded_batch
        or not last_rec_date_probe
        or (dl_meta_as_of and dl_meta_as_of > last_rec_date_probe)
    )

    today_str = user_today_iso(get_active_user_timezone(db_path=db_path))
    suggested_as_of = (
        (acct.get("last_download_as_of") if has_unreconciled_dl_meta else "")
        or eff_window_end
        or today_str
    )
    effective_as_of = (str(as_of_date).strip()[:10] if as_of_date else suggested_as_of)[:10]
    datetime.strptime(effective_as_of, "%Y-%m-%d")

    suggested_ending_bal = (
        acct.get("last_download_ledger_bal") if has_unreconciled_dl_meta else None
    )
    eff_target_cash: Optional[float] = (
        round(float(target_cash_balance), 2) if target_cash_balance is not None else None
    )

    # Detect temporary skipped-period bridge rows (cash + share bridges) overlapped & healed by `[eff_window_start, eff_window_end]`
    healed_bridge_rows: List[Dict[str, Any]] = []
    healed_bridge_ids: Set[int] = set()
    if eff_window_start and eff_window_end:
        dl_syms_in_window = {
            str(d.get("ticker") or "").strip().upper()
            for d in dl_in_window
            if str(d.get("ticker") or "").strip()
        }
        tgt_syms_in_req = {
            str(tp.get("ticker") or "").strip().upper()
            for tp in (target_positions or [])
            if str(tp.get("ticker") or "").strip()
        }
        for r in active_rows:
            r_type = str(r.get("tx_type") or "")
            if r_type not in _HEALABLE_BRIDGE_TX_TYPES:
                continue
            bw = _parse_bridge_window(str(r.get("reconcile_bridge_window") or ""))
            if bw is None:
                continue
            b_start, b_end = bw
            if eff_window_start <= b_end and eff_window_end >= b_start:
                if r_type == TX_TYPE_STOCK_SPLIT:
                    br_sym = str(r.get("ticker") or "").strip().upper()
                    if (
                        br_sym
                        and br_sym not in dl_syms_in_window
                        and br_sym not in tgt_syms_in_req
                        and not (eff_window_start <= b_start and eff_window_end >= b_end)
                    ):
                        continue
                healed_bridge_rows.append(r)
                healed_bridge_ids.add(int(r["id"]))

    has_opening_anchor = any(str(r.get("tx_type") or "") == TX_TYPE_OPENING_CASH for r in active_rows)
    has_opening_shares = any(
        str(r.get("tx_type") or "") == TX_TYPE_SHARES_IN and str(r.get("category") or "") == "opening"
        for r in active_rows
    )
    prior_reconciled_dates = [
        str(r["posted_date"])[:10]
        for r in active_rows
        if int(r.get("reconciled") or 0) == 1
        and int(r["id"]) not in healed_bridge_ids
        and (
            str(r["posted_date"])[:10] < eff_window_start
            if eff_window_start
            else str(r["posted_date"])[:10] <= effective_as_of
        )
        and not (
            str(r.get("tx_type") or "") == TX_TYPE_SHARES_IN
            and str(r.get("category") or "") == "opening"
        )
        and not (
            str(r.get("tx_type") or "") == TX_TYPE_TRANSFER
            and r.get("transfer_tx_id") is not None
            and str(r.get("entry_source") or "") == ENTRY_SOURCE_DOWNLOADED
            and bool(str(r.get("raw_statement_fingerprint") or "").strip())
        )
    ]
    last_rec_date = str(acct.get("last_reconciled_date") or "").strip()[:10]
    is_first_balance_reconcile = (
        (not has_opening_anchor)
        and (not last_rec_date)
        and (not prior_reconciled_dates)
    )
    opening_anchor_date = ""
    if not last_rec_date and (has_opening_anchor or has_opening_shares) and eff_window_start:
        opening_dates = [
            str(r["posted_date"])[:10]
            for r in active_rows
            if str(r["posted_date"])[:10] < eff_window_start
            and (
                str(r.get("tx_type") or "") == TX_TYPE_OPENING_CASH
                or (
                    str(r.get("tx_type") or "") == TX_TYPE_SHARES_IN
                    and str(r.get("category") or "") == "opening"
                )
            )
        ]
        if opening_dates:
            opening_anchor_date = max(opening_dates)
    inferred_reconciled_anchor_date = (
        max(prior_reconciled_dates) if (not last_rec_date and prior_reconciled_dates) else ""
    )
    prior_anchor_date = last_rec_date or opening_anchor_date or inferred_reconciled_anchor_date

    register_starting_balance = (
        round(
            sum(
                float(r["amount"])
                for r in active_rows
                if str(r["posted_date"])[:10] < eff_window_start and int(r["id"]) not in healed_bridge_ids
            ),
            2,
        )
        if eff_window_start
        else round(
            sum(
                float(r["amount"])
                for r in active_rows
                if str(r["posted_date"])[:10] <= effective_as_of
            ),
            2,
        )
    )

    date_gap_detected = False
    gap_window: Optional[List[str]] = None
    if eff_window_start and prior_anchor_date and prior_anchor_date < eff_window_start:
        w_start_dt = datetime.strptime(eff_window_start, "%Y-%m-%d").date()
        l_rec_dt = datetime.strptime(prior_anchor_date, "%Y-%m-%d").date()
        if (w_start_dt - l_rec_dt).days > 7:
            reconciled_in_gap = any(
                int(r.get("reconciled") or 0) == 1
                and str(r.get("entry_source") or "") == ENTRY_SOURCE_DOWNLOADED
                and prior_anchor_date < str(r["posted_date"])[:10] < eff_window_start
                for r in active_rows
            )
            if not reconciled_in_gap:
                date_gap_detected = True
                gap_window = [
                    (l_rec_dt + timedelta(days=1)).isoformat(),
                    (w_start_dt - timedelta(days=1)).isoformat(),
                ]

    eff_stmt_opening: Optional[float] = (
        round(float(statement_opening_balance), 2)
        if statement_opening_balance is not None
        else None
    )
    opening_balance_diff = (
        round(eff_stmt_opening - register_starting_balance, 2)
        if (eff_stmt_opening is not None and eff_window_start)
        else 0.0
    )
    gap_detected = bool(date_gap_detected or abs(opening_balance_diff) >= 0.01)
    if gap_detected and gap_window is None and eff_window_start:
        w_start_dt = datetime.strptime(eff_window_start, "%Y-%m-%d").date()
        gap_end_iso = (w_start_dt - timedelta(days=1)).isoformat()
        if prior_anchor_date and prior_anchor_date < eff_window_start:
            l_rec_dt = datetime.strptime(prior_anchor_date, "%Y-%m-%d").date()
            gap_start_iso = min(gap_end_iso, (l_rec_dt + timedelta(days=1)).isoformat())
        else:
            prior_dates = [
                str(r["posted_date"])[:10]
                for r in active_rows
                if str(r["posted_date"])[:10] < eff_window_start and int(r["id"]) not in healed_bridge_ids
            ]
            gap_start_iso = min(prior_dates) if prior_dates else gap_end_iso
        gap_window = [gap_start_iso, gap_end_iso]

    unpair_set: Set[int] = {int(x) for x in (unpair_tx_ids or [])}
    keep_pending_set: Set[int] = {int(x) for x in (keep_pending_tx_ids or [])}
    supersede_set: Set[int] = {int(x) for x in (supersede_tx_ids or [])}

    matched_pairs: List[Dict[str, Any]] = []
    paired_ue_ids: Set[int] = set()
    paired_dl_ids: Set[int] = set()

    if dl_in_window and eff_window_start and eff_window_end:
        w_start_dt = datetime.strptime(eff_window_start, "%Y-%m-%d").date()
        w_end_dt = datetime.strptime(eff_window_end, "%Y-%m-%d").date()
        # Never pull manual entries from a skipped prior period `< eff_window_start`
        match_min_iso = eff_window_start if date_gap_detected else (w_start_dt - timedelta(days=5)).isoformat()
        match_max_iso = (w_end_dt + timedelta(days=5)).isoformat()

        dl_by_id: Dict[int, Dict[str, Any]] = {int(r["id"]): r for r in dl_in_window}
        ue_candidates = [
            r
            for r in active_rows
            if str(r.get("entry_source") or ENTRY_SOURCE_USER_ENTERED) == ENTRY_SOURCE_USER_ENTERED
            and int(r.get("reconciled") or 0) == 0
            and match_min_iso <= str(r["posted_date"])[:10] <= match_max_iso
        ]

        # 0. Explicit user `pair_overrides` first
        for ovr in pair_overrides or []:
            u_id = int(ovr["user_tx_id"])
            d_id = int(ovr["downloaded_tx_id"])
            if u_id in unpair_set or d_id in unpair_set or u_id in paired_ue_ids or d_id in paired_dl_ids:
                continue
            u_row = active_by_id.get(u_id)
            d_row = dl_by_id.get(d_id)
            if u_row is None or d_row is None:
                raise ValueError(f"Invalid pair_override: user_tx_id={u_id}, downloaded_tx_id={d_id}.")
            if str(u_row.get("entry_source") or ENTRY_SOURCE_USER_ENTERED) != ENTRY_SOURCE_USER_ENTERED:
                raise ValueError(f"Transaction id={u_id} is not a manual user_entered entry.")
            paired_ue_ids.add(u_id)
            paired_dl_ids.add(d_id)
            amt_delta = round(float(d_row["amount"]) - float(u_row["amount"]), 2)
            u_dt = datetime.strptime(str(u_row["posted_date"])[:10], "%Y-%m-%d").date()
            d_dt = datetime.strptime(str(d_row["posted_date"])[:10], "%Y-%m-%d").date()
            matched_pairs.append(
                {
                    "match_type": "manual_override",
                    "amount_delta": amt_delta,
                    "day_diff": abs((d_dt - u_dt).days),
                    "user_tx": u_row,
                    "downloaded_tx": d_row,
                }
            )

        # 1. Tier 1 — Exact amount (`abs(dl.amount - ue.amount) < 0.005`) within ±5 calendar days
        tier1_candidates: List[Tuple[Tuple[int, int, float, int, int], Dict[str, Any], Dict[str, Any], int]] = []
        for u_row in ue_candidates:
            u_id = int(u_row["id"])
            if u_id in paired_ue_ids or u_id in unpair_set:
                continue
            u_dt = datetime.strptime(str(u_row["posted_date"])[:10], "%Y-%m-%d").date()
            u_amt = float(u_row["amount"])
            u_sym = str(u_row.get("ticker") or "").strip().upper()
            u_sh = float(u_row.get("shares_delta") or 0.0)
            for d_row in dl_in_window:
                d_id = int(d_row["id"])
                if d_id in paired_dl_ids or d_id in unpair_set:
                    continue
                d_sym = str(d_row.get("ticker") or "").strip().upper()
                d_sh = float(d_row.get("shares_delta") or 0.0)
                both_zero_sh_cash = (
                    abs(u_sh) <= 1e-9
                    and abs(d_sh) <= 1e-9
                    and str(u_row.get("tx_type") or "") in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, TX_TYPE_TRANSFER)
                    and str(d_row.get("tx_type") or "") in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, TX_TYPE_TRANSFER)
                )
                if both_zero_sh_cash:
                    if u_sym and d_sym and u_sym != d_sym:
                        continue
                else:
                    if u_sym != d_sym or (u_sym and abs(d_sh - u_sh) > 1e-6):
                        continue
                d_amt = float(d_row["amount"])
                if (u_amt < 0.0) != (d_amt < 0.0) and not (abs(u_amt) < 0.005 and abs(d_amt) < 0.005):
                    continue
                if abs(d_amt - u_amt) >= 0.005:
                    continue
                d_dt = datetime.strptime(str(d_row["posted_date"])[:10], "%Y-%m-%d").date()
                day_diff = abs((d_dt - u_dt).days)
                if day_diff > 5:
                    continue
                sim_score, has_tok = _payee_similarity_score(str(u_row["payee"]), str(d_row["payee"]))
                rank_key = (0 if has_tok else 1, day_diff, -sim_score, u_id, d_id)
                tier1_candidates.append((rank_key, u_row, d_row, day_diff))

        _commit_ranked_reconcile_pairs(
            tier1_candidates,
            match_type="exact",
            exact_zero_delta=True,
            paired_ue_ids=paired_ue_ids,
            paired_dl_ids=paired_dl_ids,
            matched_pairs=matched_pairs,
        )

        # 2. Tier 2 — Near-amount fuzzy proposal (`±5d`, same sign, shared payee token within `max($25, 20%)`
        #    for cash rows, or matching ticker + tx_type + exact shares within `max($25, 2%)` for fee-differing share trades)
        _SHARE_TRADE_NEAR_TYPES = (TX_TYPE_BUY, TX_TYPE_SELL, TX_TYPE_REINVEST_DIV)
        tier2_candidates: List[Tuple[Tuple[int, float, float, int, int], Dict[str, Any], Dict[str, Any], int]] = []
        for u_row in ue_candidates:
            u_id = int(u_row["id"])
            if u_id in paired_ue_ids or u_id in unpair_set:
                continue
            u_sh = float(u_row.get("shares_delta") or 0.0)
            u_tx_t = str(u_row.get("tx_type") or "")
            u_sym_2 = str(u_row.get("ticker") or "").strip().upper()
            is_u_cash = abs(u_sh) <= 1e-9 and u_tx_t in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, TX_TYPE_TRANSFER)
            is_u_share_trade = abs(u_sh) > 1e-9 and u_tx_t in _SHARE_TRADE_NEAR_TYPES and bool(u_sym_2)
            if not is_u_cash and not is_u_share_trade:
                continue
            u_amt = float(u_row["amount"])
            if is_u_cash and abs(u_amt) < 0.01:
                continue
            u_dt = datetime.strptime(str(u_row["posted_date"])[:10], "%Y-%m-%d").date()
            max_tol = max(25.0, (0.02 if is_u_share_trade else 0.20) * abs(u_amt))
            for d_row in dl_in_window:
                d_id = int(d_row["id"])
                if d_id in paired_dl_ids or d_id in unpair_set:
                    continue
                d_sh = float(d_row.get("shares_delta") or 0.0)
                d_tx_t = str(d_row.get("tx_type") or "")
                d_sym_2 = str(d_row.get("ticker") or "").strip().upper()
                d_amt = float(d_row["amount"])
                if is_u_share_trade:
                    if d_tx_t != u_tx_t or d_sym_2 != u_sym_2 or abs(d_sh - u_sh) > 1e-6:
                        continue
                    if (u_amt < 0.0) != (d_amt < 0.0) and not (abs(u_amt) < 0.005 and abs(d_amt) < 0.005):
                        continue
                else:
                    if abs(d_sh) > 1e-9 or d_tx_t not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, TX_TYPE_TRANSFER):
                        continue
                    if u_sym_2 and d_sym_2 and u_sym_2 != d_sym_2:
                        continue
                    if abs(d_amt) < 0.01 or (u_amt < 0.0) != (d_amt < 0.0):
                        continue
                abs_diff = abs(d_amt - u_amt)
                if abs_diff > max_tol + 1e-9:
                    continue
                d_dt = datetime.strptime(str(d_row["posted_date"])[:10], "%Y-%m-%d").date()
                day_diff = abs((d_dt - u_dt).days)
                if day_diff > 5:
                    continue
                sim_score, has_tok = _payee_similarity_score(str(u_row["payee"]), str(d_row["payee"]))
                if not is_u_share_trade and not has_tok:
                    continue
                pct_diff = abs_diff / max(1.0, abs(u_amt))
                rank_key = (day_diff, -sim_score, pct_diff, u_id, d_id)
                tier2_candidates.append((rank_key, u_row, d_row, day_diff))

        _commit_ranked_reconcile_pairs(
            tier2_candidates,
            match_type="near_amount",
            exact_zero_delta=False,
            paired_ue_ids=paired_ue_ids,
            paired_dl_ids=paired_dl_ids,
            matched_pairs=matched_pairs,
        )

    dl_by_id_all: Dict[int, Dict[str, Any]] = {int(r["id"]): r for r in dl_in_window}
    downloaded_only_rows = [r for r in dl_in_window if int(r["id"]) not in paired_dl_ids]
    resolved_dl_categories = _resolve_downloaded_category_overrides(
        category_overrides, dl_by_id_all, paired_dl_ids
    )
    changed_dl_categories: Dict[int, str] = {
        d_id: next_cat
        for d_id, next_cat in resolved_dl_categories.items()
        if str(dl_by_id_all[d_id].get("category") or "essential") != next_cat
    }

    user_entered_only_items: List[Dict[str, Any]] = []
    superseded_unmatched_ue_ids: Set[int] = set()
    kept_pending_ue_ids: Set[int] = set()

    if has_downloaded_batch and eff_window_start and eff_window_end:
        w_start_dt = datetime.strptime(eff_window_start, "%Y-%m-%d").date()
        w_end_dt = datetime.strptime(eff_window_end, "%Y-%m-%d").date()
        ue_unpair_min_iso = (
            eff_window_start
            if date_gap_detected
            else (w_start_dt - timedelta(days=5)).isoformat()
        )
        post_cutoff_iso = (w_end_dt + timedelta(days=5)).isoformat()
        if effective_as_of > post_cutoff_iso and (
            datetime.strptime(effective_as_of, "%Y-%m-%d").date() - w_end_dt
        ).days <= 14:
            ue_upper_iso = effective_as_of
        else:
            ue_upper_iso = post_cutoff_iso

        for r in active_rows:
            r_id = int(r["id"])
            if r_id in paired_ue_ids:
                continue
            if str(r.get("entry_source") or ENTRY_SOURCE_USER_ENTERED) != ENTRY_SOURCE_USER_ENTERED:
                continue
            if int(r.get("reconciled") or 0) == 1:
                continue
            p_iso = str(r["posted_date"])[:10]
            in_unpair_grace = r_id in unpair_set and ue_unpair_min_iso <= p_iso <= ue_upper_iso
            if not in_unpair_grace and (p_iso < eff_window_start or p_iso > ue_upper_iso):
                continue
            r_dt = datetime.strptime(p_iso, "%Y-%m-%d").date()
            days_before_end = (w_end_dt - r_dt).days
            default_action = (
                "keep_pending"
                if (r_id in unpair_set or days_before_end <= 5)
                else "supersede"
            )
            if r_id in keep_pending_set:
                resolved_action = "keep_pending"
            elif r_id in supersede_set:
                resolved_action = "supersede"
            else:
                resolved_action = default_action

            if resolved_action == "supersede":
                superseded_unmatched_ue_ids.add(r_id)
            else:
                kept_pending_ue_ids.add(r_id)

            user_entered_only_items.append(
                {
                    "tx": r,
                    "default_action": default_action,
                    "action": resolved_action,
                    "days_before_window_end": days_before_end,
                }
            )

    all_superseded_ids = healed_bridge_ids | paired_ue_ids | superseded_unmatched_ue_ids

    # Projected balances after superseding matched/unmatched/healed rows (before any new cash adjustment)
    projected_active_rows = [r for r in active_rows if int(r["id"]) not in all_superseded_ids]
    projected_register_cash = round(sum(float(r["amount"]) for r in projected_active_rows), 2)

    if has_downloaded_batch and eff_window_end:
        projected_cleared_cash = round(
            sum(
                float(r["amount"])
                for r in projected_active_rows
                if str(r["posted_date"])[:10] <= eff_window_end and int(r["id"]) not in kept_pending_ue_ids
            ),
            2,
        )
    else:
        projected_cleared_cash = round(
            sum(
                float(r["amount"])
                for r in projected_active_rows
                if str(r["posted_date"])[:10] <= effective_as_of
            ),
            2,
        )

    derived_ending_balance = projected_cleared_cash
    ending_balance_diff = (
        round(eff_target_cash - derived_ending_balance, 2)
        if eff_target_cash is not None
        else 0.0
    )

    bridge_needed = False
    suggested_bridge_amount = 0.0
    if not is_first_balance_reconcile and has_downloaded_batch:
        if eff_stmt_opening is not None and abs(opening_balance_diff) >= 0.01:
            bridge_needed = True
            suggested_bridge_amount = opening_balance_diff
        elif date_gap_detected and eff_target_cash is not None and abs(ending_balance_diff) >= 0.01:
            bridge_needed = True
            suggested_bridge_amount = ending_balance_diff

    residual_ending_diff = (
        round(eff_target_cash - (derived_ending_balance + suggested_bridge_amount), 2)
        if (eff_target_cash is not None and not is_first_balance_reconcile)
        else 0.0
    )
    discrepancy_detected = bool(
        not is_first_balance_reconcile
        and eff_target_cash is not None
        and (
            (has_downloaded_batch and (abs(ending_balance_diff) >= 0.01 or abs(residual_ending_diff) >= 0.01))
            or (not has_downloaded_batch and abs(ending_balance_diff) >= 0.01)
        )
    )

    # Prior-reconcile watermark drift check (`<= last_reconciled_date` vs `last_statement_balance`)
    prior_reconcile_drift = 0.0
    prior_reconcile_drift_detected = False
    prior_reconcile_drift_warning = ""
    last_stmt_bal = acct.get("last_statement_balance")
    if last_rec_date and last_stmt_bal is not None:
        l_rec_dt_obj = datetime.strptime(last_rec_date, "%Y-%m-%d").date()
        wm_cash_sum = 0.0
        for r in projected_active_rows:
            r_iso = str(r["posted_date"])[:10]
            if r_iso > last_rec_date:
                continue
            in_backfill_window = bool(
                eff_window_start
                and eff_window_end
                and eff_window_start <= r_iso <= eff_window_end
                and int(r["id"]) not in kept_pending_ue_ids
            )
            is_reconciled_row = int(r.get("reconciled") or 0) == 1
            r_dt_obj = datetime.strptime(r_iso, "%Y-%m-%d").date()
            is_older_backdated_manual = (
                not is_reconciled_row
                and int(r["id"]) not in kept_pending_ue_ids
                and (l_rec_dt_obj - r_dt_obj).days > 5
            )
            if is_reconciled_row or in_backfill_window or is_older_backdated_manual:
                wm_cash_sum += float(r["amount"])
        prior_reconcile_drift = round(wm_cash_sum - float(last_stmt_bal), 2)
        if abs(prior_reconcile_drift) >= 0.01:
            prior_reconcile_drift_detected = True
            sign_ch = "+" if prior_reconcile_drift > 0 else "-"
            prior_reconcile_drift_warning = (
                f"Entries on or before your {last_rec_date} statement watermark changed by "
                f"{sign_ch}${abs(prior_reconcile_drift):,.2f} (reconciled balance was "
                f"${float(last_stmt_bal):,.2f}, register now totals ${wm_cash_sum:,.2f}). "
                "Review edited or deleted prior entries before inserting a new adjustment."
            )

    gap_warning = (
        SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING
        if (gap_detected or bridge_needed)
        else ""
    )
    discrepancy_warning = ""
    if discrepancy_detected and not bridge_needed and abs(residual_ending_diff) >= 0.01:
        discrepancy_warning = (
            f"Derived statement balance (${derived_ending_balance:,.2f}) differs from "
            f"statement ending balance (${eff_target_cash:,.2f}) by "
            f"{'+' if residual_ending_diff >= 0 else '-'}${abs(residual_ending_diff):,.2f}. "
            "Check for missing download dates or a skipped statement before inserting a balance adjustment."
        )
    elif bridge_needed:
        discrepancy_warning = SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING

    pos_state_as_of: Dict[str, Dict[str, Any]] = {}
    for r in projected_active_rows:
        r_dt_iso = str(r["posted_date"])[:10]
        if r_dt_iso > effective_as_of:
            continue
        apply_register_share_row_to_pos_state(pos_state_as_of, r)

    open_syms_as_of = sorted(
        sym for sym, st in pos_state_as_of.items() if abs(float(st["shares"])) > 1e-6
    )
    prices_as_of = (
        get_latest_and_prev_ticker_prices(tickers=open_syms_as_of, conn=conn, as_of_date=effective_as_of)
        if open_syms_as_of
        else {}
    )
    prev_split_ctx = build_split_valuation_context(
        conn, projected_active_rows, open_syms_as_of, cutoff_date=effective_as_of
    )
    preview_positions: List[Dict[str, Any]] = []
    for sym in open_syms_as_of:
        st = pos_state_as_of[sym]
        net_sh = float(st["shares"])
        basis_tot = max(0.0, float(st["cost_basis"])) if net_sh > 0.0 else 0.0
        avg_cost = (basis_tot / net_sh) if net_sh > 0.0 else 0.0
        px_entry = prices_as_of.get(sym)
        if px_entry is not None and float(px_entry["last_price"]) > 0.0:
            latest_px_date = str(px_entry["as_of_date"] or "")
            latest_px = scale_quote_for_register_splits(
                prev_split_ctx, int(account_id), sym, float(px_entry["last_price"]), latest_px_date, effective_as_of
            )
        elif float(st.get("last_trade_price") or 0.0) > 0.0:
            latest_px = float(st["last_trade_price"])
            latest_px_date = str(st.get("last_trade_date") or "")
        else:
            latest_px = round(avg_cost, 4) if avg_cost > 0.0 else 0.0
            latest_px_date = ""
        mkt_val = net_sh * latest_px
        preview_positions.append(
            {
                "ticker": sym,
                "asset_class": st["asset_class"],
                "shares": round(net_sh, 6),
                "cost_basis_total": round(basis_tot, 2),
                "avg_cost_per_share": round(avg_cost, 4),
                "latest_price": round(latest_px, 4),
                "latest_price_date": latest_px_date,
                "market_value": round(mkt_val, 2),
            }
        )

    # Statement `<INVPOS><UNITS>` share check on investment accounts
    dl_positions = acct.get("last_download_positions") or []
    dl_pos_as_of = str(acct.get("last_download_as_of") or acct.get("last_download_end") or "").strip()[:10]
    has_stmt_pos = bool(
        acct_type in INVESTMENT_ACCOUNT_TYPES
        and has_unreconciled_dl_meta
        and dl_positions
        and dl_pos_as_of
        and (
            dl_pos_as_of == effective_as_of
            or (
                has_downloaded_batch
                and eff_window_end
                and effective_as_of in (dl_pos_as_of, eff_window_end)
            )
        )
    )
    if has_stmt_pos:
        stmt_by_sym = {str(p["ticker"]).upper(): float(p["shares"]) for p in dl_positions}
        reg_by_sym = {str(p["ticker"]).upper(): float(p["shares"]) for p in preview_positions}
        check_syms = sorted(set(stmt_by_sym.keys()) | set(reg_by_sym.keys()))
        pos_mismatches: List[Dict[str, Any]] = []
        for sym in check_syms:
            reg_sh = round(reg_by_sym.get(sym, 0.0), 6)
            stmt_sh = round(stmt_by_sym.get(sym, 0.0), 6)
            diff_sh = round(stmt_sh - reg_sh, 6)
            if abs(diff_sh) > 1e-6:
                pos_mismatches.append(
                    {
                        "ticker": sym,
                        "register_shares": reg_sh,
                        "statement_shares": stmt_sh,
                        "shares_diff": diff_sh,
                    }
                )
        statement_positions_check = {
            "has_statement_positions": True,
            "as_of_date": dl_pos_as_of,
            "all_match": len(pos_mismatches) == 0,
            "checked_ticker_count": len(check_syms),
            "matched_ticker_count": len(check_syms) - len(pos_mismatches),
            "mismatches": pos_mismatches,
            "statement_positions": dl_positions,
        }
    else:
        statement_positions_check = {
            "has_statement_positions": False,
            "as_of_date": "",
            "all_match": False,
            "checked_ticker_count": 0,
            "matched_ticker_count": 0,
            "mismatches": [],
            "statement_positions": [],
        }

    rec_start_iso = eff_window_start if (has_downloaded_batch and eff_window_start) else None
    rec_cutoff_iso = eff_window_end if (has_downloaded_batch and eff_window_end) else effective_as_of
    unreconciled_to_mark_count = sum(
        1
        for r in projected_active_rows
        if int(r.get("reconciled") or 0) == 0
        and int(r["id"]) not in kept_pending_ue_ids
        and (
            rec_start_iso <= str(r["posted_date"])[:10] <= rec_cutoff_iso
            if rec_start_iso
            else str(r["posted_date"])[:10] <= rec_cutoff_iso
        )
    )

    cash_adj_specs, share_adj_specs, planned_cash_diff = _compute_planned_reconcile_adjustments(
        conn,
        account_id=int(account_id),
        acct_type=acct_type,
        projected_active_rows=projected_active_rows,
        has_downloaded_batch=has_downloaded_batch,
        is_first_balance_reconcile=is_first_balance_reconcile,
        has_opening_shares=has_opening_shares,
        effective_as_of=effective_as_of,
        use_opening_date=use_opening_date,
        target_cash_balance=eff_target_cash,
        derived_ending_balance=derived_ending_balance,
        statement_opening_balance=eff_stmt_opening,
        opening_balance_diff=opening_balance_diff,
        ending_balance_diff=ending_balance_diff,
        residual_ending_diff=residual_ending_diff,
        date_gap_detected=date_gap_detected,
        gap_detected=gap_detected,
        gap_window=gap_window,
        insert_balance_adjustment=insert_balance_adjustment,
        target_positions=target_positions,
        db_path=db_path,
    )

    return {
        "acct": acct,
        "acct_type": acct_type,
        "acct_names": acct_names,
        "splits_by_tx": splits_by_tx,
        "active_rows": active_rows,
        "projected_active_rows": projected_active_rows,
        "positions": preview_positions,
        "statement_positions_check": statement_positions_check,
        "unreconciled_to_mark_count": unreconciled_to_mark_count,
        "cash_adj_specs": cash_adj_specs,
        "share_adj_specs": share_adj_specs,
        "planned_adjustments": [*cash_adj_specs, *share_adj_specs],
        "planned_cash_diff": planned_cash_diff,
        "has_downloaded_batch": has_downloaded_batch,
        "window_start": eff_window_start,
        "window_end": eff_window_end,
        "effective_as_of": effective_as_of,
        "suggested_as_of_date": suggested_as_of,
        "suggested_statement_ending_balance": suggested_ending_bal,
        "is_first_balance_reconcile": is_first_balance_reconcile,
        "has_opening_anchor": has_opening_anchor,
        "has_opening_shares": has_opening_shares,
        "register_starting_balance": register_starting_balance,
        "statement_opening_balance": eff_stmt_opening,
        "opening_balance_diff": opening_balance_diff,
        "date_gap_detected": date_gap_detected,
        "gap_detected": gap_detected,
        "gap_window": gap_window,
        "gap_warning": gap_warning,
        "bridge_needed": bridge_needed,
        "suggested_bridge_amount": suggested_bridge_amount,
        "prior_reconcile_drift": prior_reconcile_drift,
        "prior_reconcile_drift_detected": prior_reconcile_drift_detected,
        "prior_reconcile_drift_warning": prior_reconcile_drift_warning,
        "target_cash_balance": eff_target_cash,
        "derived_ending_balance": derived_ending_balance,
        "projected_register_cash": projected_register_cash,
        "ending_balance_diff": ending_balance_diff,
        "residual_ending_diff": residual_ending_diff,
        "discrepancy_detected": discrepancy_detected,
        "discrepancy_warning": discrepancy_warning,
        "matched_pairs": matched_pairs,
        "downloaded_only_rows": downloaded_only_rows,
        "resolved_dl_categories": resolved_dl_categories,
        "changed_dl_categories": changed_dl_categories,
        "user_entered_only_items": user_entered_only_items,
        "healed_bridge_rows": healed_bridge_rows,
        "kept_pending_ue_ids": kept_pending_ue_ids,
    }


def _commit_ranked_reconcile_pairs(
    candidates: List[Tuple[Any, Dict[str, Any], Dict[str, Any], int]],
    *,
    match_type: str,
    exact_zero_delta: bool,
    paired_ue_ids: Set[int],
    paired_dl_ids: Set[int],
    matched_pairs: List[Dict[str, Any]],
) -> None:
    candidates.sort(key=lambda x: x[0])
    for _, u_row, d_row, day_diff in candidates:
        u_id = int(u_row["id"])
        d_id = int(d_row["id"])
        if u_id in paired_ue_ids or d_id in paired_dl_ids:
            continue
        paired_ue_ids.add(u_id)
        paired_dl_ids.add(d_id)
        matched_pairs.append(
            {
                "match_type": match_type,
                "amount_delta": (
                    0.0
                    if exact_zero_delta
                    else round(float(d_row["amount"]) - float(u_row["amount"]), 2)
                ),
                "day_diff": day_diff,
                "user_tx": u_row,
                "downloaded_tx": d_row,
            }
        )


def preview_account_reconcile(
    account_id: int,
    window_start: Optional[str] = None,
    window_end: Optional[str] = None,
    as_of_date: Optional[str] = None,
    statement_opening_balance: Optional[float] = None,
    target_cash_balance: Optional[float] = None,
    target_positions: Optional[List[Dict[str, Any]]] = None,
    insert_balance_adjustment: Optional[bool] = None,
    pair_overrides: Optional[List[Dict[str, Any]]] = None,
    category_overrides: Optional[List[Dict[str, Any]]] = None,
    unpair_tx_ids: Optional[List[int]] = None,
    keep_pending_tx_ids: Optional[List[int]] = None,
    supersede_tx_ids: Optional[List[int]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Computes a read-only Statement-as-Truth reconciliation diff preview for `account_id`
    without mutating SQLite rows.
    """
    with get_db_connection(db_path=db_path, write=False) as conn:
        plan = _plan_account_reconcile(
            conn,
            account_id=account_id,
            window_start=window_start,
            window_end=window_end,
            as_of_date=as_of_date,
            statement_opening_balance=statement_opening_balance,
            target_cash_balance=target_cash_balance,
            target_positions=target_positions,
            insert_balance_adjustment=insert_balance_adjustment,
            pair_overrides=pair_overrides,
            category_overrides=category_overrides,
            unpair_tx_ids=unpair_tx_ids,
            keep_pending_tx_ids=keep_pending_tx_ids,
            supersede_tx_ids=supersede_tx_ids,
            db_path=db_path,
        )

    splits_by_tx = plan["splits_by_tx"]
    acct_names = plan["acct_names"]
    acct = plan["acct"]

    matched_out = []
    for mp in plan["matched_pairs"]:
        u_ser = _serialize_reconcile_tx_row(mp["user_tx"], splits_by_tx, acct_names)
        d_ser = _serialize_reconcile_tx_row(mp["downloaded_tx"], splits_by_tx, acct_names)
        split_adj = 0.0
        if u_ser["is_split"] and u_ser["splits"]:
            u_sp_cents = sum(int(round(float(s["amount"]) * 100)) for s in u_ser["splits"])
            d_cents = int(round(float(d_ser["amount"]) * 100))
            split_adj = round((d_cents - u_sp_cents) / 100.0, 2)
        matched_out.append(
            {
                "match_type": mp["match_type"],
                "amount_delta": mp["amount_delta"],
                "day_diff": mp["day_diff"],
                "split_reconcile_adjustment": split_adj,
                "user_tx": u_ser,
                "downloaded_tx": d_ser,
            }
        )

    resolved_dl_cats = plan["resolved_dl_categories"]
    dl_only_out = []
    for r in plan["downloaded_only_rows"]:
        ser_dl = _serialize_reconcile_tx_row(r, splits_by_tx, acct_names)
        if ser_dl["id"] in resolved_dl_cats:
            ser_dl["category"] = resolved_dl_cats[ser_dl["id"]]
        dl_only_out.append(ser_dl)
    ue_only_out = [
        {
            **_serialize_reconcile_tx_row(item["tx"], splits_by_tx, acct_names),
            "default_action": item["default_action"],
            "action": item["action"],
            "days_before_window_end": item["days_before_window_end"],
        }
        for item in plan["user_entered_only_items"]
    ]
    healed_out = [
        _serialize_reconcile_tx_row(r, splits_by_tx, acct_names)
        for r in plan["healed_bridge_rows"]
    ]

    return {
        "account_id": int(account_id),
        "account_name": acct["name"],
        "account_type": plan["acct_type"],
        "account_version": int(acct["version"]),
        "last_reconciled_date": acct["last_reconciled_date"],
        "last_statement_balance": acct["last_statement_balance"],
        "has_downloaded_batch": plan["has_downloaded_batch"],
        "window_start": plan["window_start"],
        "window_end": plan["window_end"],
        "effective_as_of": plan["effective_as_of"],
        "suggested_as_of_date": plan["suggested_as_of_date"],
        "suggested_statement_ending_balance": plan["suggested_statement_ending_balance"],
        "is_first_balance_reconcile": plan["is_first_balance_reconcile"],
        "register_starting_balance": plan["register_starting_balance"],
        "statement_opening_balance": plan["statement_opening_balance"],
        "opening_balance_diff": plan["opening_balance_diff"],
        "gap_detected": plan["gap_detected"],
        "gap_window": plan["gap_window"],
        "gap_warning": plan["gap_warning"],
        "bridge_needed": plan["bridge_needed"],
        "suggested_bridge_amount": plan["suggested_bridge_amount"],
        "prior_reconcile_drift": plan["prior_reconcile_drift"],
        "prior_reconcile_drift_detected": plan["prior_reconcile_drift_detected"],
        "prior_reconcile_drift_warning": plan["prior_reconcile_drift_warning"],
        "target_cash_balance": plan["target_cash_balance"],
        "derived_ending_balance": plan["derived_ending_balance"],
        "projected_register_cash": plan["projected_register_cash"],
        "ending_balance_diff": plan["ending_balance_diff"],
        "residual_ending_diff": plan["residual_ending_diff"],
        "discrepancy_detected": plan["discrepancy_detected"],
        "discrepancy_warning": plan["discrepancy_warning"],
        "matched": matched_out,
        "downloaded_only": dl_only_out,
        "user_entered_only": ue_only_out,
        "healed_bridge_adjustments": healed_out,
        "positions": plan["positions"],
        "statement_positions_check": plan["statement_positions_check"],
        "unreconciled_to_mark_count": plan["unreconciled_to_mark_count"],
        "categorized_downloaded_count": len(plan["changed_dl_categories"]),
        "planned_adjustments": plan["planned_adjustments"],
    }


def reconcile_account(
    account_id: int,
    target_cash_balance: Optional[float] = None,
    target_positions: Optional[List[Dict[str, Any]]] = None,
    as_of_date: Optional[str] = None,
    use_opening_date: bool = True,
    mark_existing_reconciled: bool = True,
    window_start: Optional[str] = None,
    window_end: Optional[str] = None,
    statement_opening_balance: Optional[float] = None,
    insert_balance_adjustment: Optional[bool] = None,
    pair_overrides: Optional[List[Dict[str, Any]]] = None,
    category_overrides: Optional[List[Dict[str, Any]]] = None,
    unpair_tx_ids: Optional[List[int]] = None,
    keep_pending_tx_ids: Optional[List[int]] = None,
    supersede_tx_ids: Optional[List[int]] = None,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Statement-as-Truth ("Easy Button") & Manual Account Reconciliation:
      - When unreconciled `downloaded` rows exist in `[window_start, window_end]`, matches manual
        `user_entered` entries to `downloaded` rows (porting categories, memos, splits + explicit
        `reconcile_adjustment` split delta, paired transfer mirrors with zero duplicates, and
        `capex_items.linked_transaction_id`), marks matched/selected manual rows `superseded`,
        protects cutoff-window `keep_pending` items, and self-heals overlapped `reconcile_bridge_window`
        adjustments when backfilling a previously skipped statement.
      - Sets Day-0 `opening_cash` anchor on an account's first balance reconcile (or when
        `use_opening_date=True` on a manual-only account without a prior anchor), warns on repeat
        reconcile discrepancies unless `insert_balance_adjustment` / skipped-period bridge is confirmed,
        reconciles optional `target_positions`, and increments `accounts.version` + `state_revision`.
    """
    # Pre-seed market prices for any requested target_positions outside the write lock
    for tgt in target_positions or []:
        sym_probe = str(tgt.get("ticker") or "").strip().upper()
        if sym_probe and sym_probe != "CASH":
            if float(tgt["target_shares"]) < 0.0:
                raise ValueError(f"target_shares for '{sym_probe}' must be non-negative.")

            try_seed_register_tickers([sym_probe], db_path=db_path)

    superseded_ids_applied: List[int] = []
    healed_bridge_ids_applied: List[int] = []
    matched_count = 0

    with get_db_connection(db_path=db_path, write=True) as conn:
        acct_curr = conn.execute("SELECT * FROM accounts WHERE id = ?", (int(account_id),)).fetchone()
        if not acct_curr:
            raise ValueError(f"Account id={account_id} not found.")
        if expected_version is not None and int(acct_curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on account {account_id}: expected {expected_version}, found {acct_curr['version']}"
            )

        plan = _plan_account_reconcile(
            conn,
            account_id=account_id,
            window_start=window_start,
            window_end=window_end,
            as_of_date=as_of_date,
            statement_opening_balance=statement_opening_balance,
            target_cash_balance=target_cash_balance,
            target_positions=target_positions,
            insert_balance_adjustment=insert_balance_adjustment,
            use_opening_date=use_opening_date,
            pair_overrides=pair_overrides,
            category_overrides=category_overrides,
            unpair_tx_ids=unpair_tx_ids,
            keep_pending_tx_ids=keep_pending_tx_ids,
            supersede_tx_ids=supersede_tx_ids,
            db_path=db_path,
        )

        now = utc_now_iso()
        has_dl_batch = bool(plan["has_downloaded_batch"])
        eff_window_end = plan["window_end"]
        effective_as_of = plan["effective_as_of"]
        splits_by_tx = plan["splits_by_tx"]

        # 1. Self-heal any overlapped skipped-period bridge adjustment rows
        for br_row in plan["healed_bridge_rows"]:
            br_id = int(br_row["id"])
            conn.execute(
                """
                UPDATE transactions
                SET reconcile_status = 'superseded', superseded_by_tx_id = NULL,
                    version = version + 1, updated_at = ?
                WHERE id = ?
                """,
                (now, br_id),
            )
            healed_bridge_ids_applied.append(br_id)
            superseded_ids_applied.append(br_id)

        # 2. Port enrichments from matched `user_entered` rows onto `downloaded` rows & supersede `ue`
        for mp in plan["matched_pairs"]:
            u_row = mp["user_tx"]
            d_row = mp["downloaded_tx"]
            u_id = int(u_row["id"])
            d_id = int(d_row["id"])
            d_amt = round(float(d_row["amount"]), 2)
            d_cents = int(round(d_amt * 100))

            u_memo = str(u_row.get("memo") or "").strip()
            d_memo = str(d_row.get("memo") or "").strip()
            if u_memo:
                merged_memo = u_memo if (not d_memo or u_memo == d_memo or d_memo in u_memo) else (
                    d_memo if u_memo in d_memo else f"{u_memo} | {d_memo}"
                )
            else:
                merged_memo = d_memo

            # Re-point any register-linked big purchases (`capex_items.linked_transaction_id`)
            d_dt_capex = str(d_row["posted_date"])[:10]
            d_abs = round(abs(d_amt), 2)
            if d_abs > 1e-9:
                conn.execute(
                    """
                    UPDATE capex_items
                    SET linked_transaction_id = ?,
                        cost = CASE WHEN cost < 0.0 THEN -? ELSE ? END,
                        start_year = ?, target_date = ?,
                        version = version + 1, updated_at = ?
                    WHERE linked_transaction_id = ?
                    """,
                    (d_id, d_abs, d_abs, int(d_dt_capex[:4]), d_dt_capex, now, u_id),
                )

            next_d_tx_type = str(d_row.get("tx_type") or TX_TYPE_CASH_OUT)
            next_d_cat = str(d_row.get("category") or "essential")
            next_d_is_split = int(d_row.get("is_split") or 0)
            next_d_t_acct = d_row.get("transfer_account_id")
            next_d_t_tx = d_row.get("transfer_tx_id")
            next_d_ext = d_row.get("external_id")
            next_d_fp = str(d_row["fingerprint"])
            d_old_sp_mirrors = [
                int(r["transfer_tx_id"])
                for r in conn.execute(
                    "SELECT transfer_tx_id FROM transaction_splits WHERE transaction_id = ? AND transfer_tx_id IS NOT NULL",
                    (d_id,),
                ).fetchall()
            ] if next_d_is_split == 1 else []

            if int(u_row.get("is_split") or 0) == 1:
                u_splits = list(splits_by_tx.get(u_id, []))
                if u_splits:
                    u_sp_cents = sum(int(round(float(s["amount"]) * 100)) for s in u_splits)
                    delta_cents = d_cents - u_sp_cents

                    conn.execute("DELETE FROM transaction_splits WHERE transaction_id = ?", (d_id,))
                    ported_mirror_ids_set: Set[int] = set()
                    for sp_idx, sp in enumerate(u_splits):
                        sp_mirror_id = sp.get("transfer_tx_id")
                        ported_mirror_id: Optional[int] = None
                        sp_cat = str(sp.get("category") or "").strip().lower()
                        mirror_cat = (
                            sp_cat
                            if sp_cat in RETIREMENT_DISTRIBUTION_CATEGORIES
                            else "transfer"
                        )
                        if sp_mirror_id is not None:
                            m_chk = conn.execute(
                                "SELECT * FROM transactions WHERE id = ?",
                                (int(sp_mirror_id),),
                            ).fetchone()
                            if m_chk is not None:
                                ported_mirror_id = int(sp_mirror_id)
                                ported_mirror_ids_set.add(ported_mirror_id)
                                conn.execute(
                                    """
                                    UPDATE transactions
                                    SET transfer_tx_id = ?, category = ?, version = version + 1, updated_at = ?
                                    WHERE id = ?
                                    """,
                                    (d_id, mirror_cat, now, ported_mirror_id),
                                )
                        conn.execute(
                            """
                            INSERT INTO transaction_splits (
                                transaction_id, split_order, amount, category, memo,
                                transfer_account_id, transfer_tx_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                d_id, sp_idx, round(float(sp["amount"]), 2), str(sp["category"]),
                                str(sp.get("memo") or ""), sp.get("transfer_account_id"), ported_mirror_id,
                            ),
                        )

                    if delta_cents != 0:
                        delta_amt = round(delta_cents / 100.0, 2)
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO category_rules (
                                category_key, display_name, flow_group, tax_group,
                                annual_max_dollars, is_system, version, updated_at
                            ) VALUES ('reconcile_adjustment', 'Reconcile Adjustment', 'ledger_system', 'none', NULL, 1, 1, ?)
                            """,
                            (now,),
                        )
                        conn.execute(
                            """
                            INSERT INTO transaction_splits (
                                transaction_id, split_order, amount, category, memo,
                                transfer_account_id, transfer_tx_id
                            ) VALUES (?, ?, ?, 'reconcile_adjustment', 'Difference vs. manual entry', NULL, NULL)
                            """,
                            (d_id, len(u_splits), delta_amt),
                        )

                    # Release live mirror ownership from `u_id`'s split rows and detach `d_id`'s old unported mirrors
                    conn.execute(
                        "UPDATE transaction_splits SET transfer_tx_id = NULL WHERE transaction_id = ?",
                        (u_id,),
                    )
                    for old_sm_id in d_old_sp_mirrors:
                        if old_sm_id not in ported_mirror_ids_set:
                            cleanup_detached_counterpart_in_conn(conn, old_sm_id, d_id, now)
                    if next_d_t_tx is not None and int(next_d_t_tx) not in ported_mirror_ids_set:
                        cleanup_detached_counterpart_in_conn(conn, int(next_d_t_tx), d_id, now)
                    next_d_is_split = 1
                    next_d_cat = "split"
                    next_d_tx_type = infer_cash_tx_type(d_amt)
                    next_d_t_acct = None
                    next_d_t_tx = None
            else:
                if next_d_is_split == 1:
                    for old_sm_id in d_old_sp_mirrors:
                        cleanup_detached_counterpart_in_conn(conn, old_sm_id, d_id, now)
                    conn.execute("DELETE FROM transaction_splits WHERE transaction_id = ?", (d_id,))
                    next_d_is_split = 0
                    if str(next_d_cat).strip().lower() == "split":
                        next_d_cat = "other_inflow" if d_amt >= 0.0 else "essential"
                u_cat = str(u_row.get("category") or "").strip().lower()
                if u_row.get("transfer_account_id") is not None:
                    cp_id = int(u_row["transfer_account_id"])
                    u_mirror_id = u_row.get("transfer_tx_id")
                    resolved_split_cat = ""
                    d_old_cp = (
                        conn.execute("SELECT * FROM transactions WHERE id = ?", (int(next_d_t_tx),)).fetchone()
                        if next_d_t_tx is not None
                        else None
                    )
                    m_row = (
                        conn.execute("SELECT * FROM transactions WHERE id = ?", (int(u_mirror_id),)).fetchone()
                        if u_mirror_id is not None
                        else None
                    )
                    keep_downloaded_d_cp = (
                        d_old_cp is not None
                        and int(d_old_cp["account_id"]) == cp_id
                        and int(d_old_cp["is_split"] or 0) == 0
                        and (
                            str(d_old_cp["entry_source"] or "").strip().lower() == ENTRY_SOURCE_DOWNLOADED
                            or bool(str(d_old_cp["raw_statement_fingerprint"] or "").strip())
                            or (bool(d_old_cp["external_id"]) and not is_unclaimed_mirror_external_id(d_old_cp["external_id"]))
                        )
                        and (m_row is None or is_unclaimed_mirror_external_id(m_row["external_id"]))
                    )
                    if keep_downloaded_d_cp:
                        if m_row is not None and int(m_row["id"]) != int(d_old_cp["id"]):
                            conn.execute("UPDATE transactions SET transfer_tx_id = NULL WHERE id = ?", (u_id,))
                            cleanup_detached_counterpart_in_conn(conn, int(m_row["id"]), u_id, now)
                        conn.execute(
                            "UPDATE transactions SET transfer_account_id = ?, transfer_tx_id = ?, version = version + 1, updated_at = ? WHERE id = ?",
                            (int(account_id), d_id, now, int(d_old_cp["id"])),
                        )
                        next_d_t_tx = int(d_old_cp["id"])
                    elif m_row is not None:
                        if next_d_t_tx is not None and int(next_d_t_tx) != int(u_mirror_id):
                            cleanup_detached_counterpart_in_conn(conn, int(next_d_t_tx), d_id, now)
                        if int(m_row["is_split"] or 0) == 1:
                            matched_sp_rows = conn.execute(
                                "SELECT id, category FROM transaction_splits WHERE transaction_id = ? AND transfer_tx_id = ?",
                                (int(u_mirror_id), u_id),
                            ).fetchall()
                            resolved_split_cat = next(
                                (
                                    str(sr["category"] or "").strip().lower()
                                    for sr in matched_sp_rows
                                    if str(sr["category"] or "").strip().lower() in RETIREMENT_DISTRIBUTION_CATEGORIES
                                ),
                                "",
                            )
                            conn.execute(
                                "UPDATE transaction_splits SET transfer_tx_id = ? WHERE transaction_id = ? AND transfer_tx_id = ?",
                                (d_id, int(u_mirror_id), u_id),
                            )
                            conn.execute("UPDATE transactions SET version = version + 1, updated_at = ? WHERE id = ?", (now, int(u_mirror_id)))
                            cp_id = int(m_row["account_id"])
                            next_d_t_tx = int(u_mirror_id)
                        else:
                            mirror_amt = round(-d_amt, 2)
                            cand_m_fp = compute_transaction_fingerprint(
                                account_id=int(m_row["account_id"]), posted_date=str(m_row["posted_date"])[:10],
                                amount=mirror_amt, payee=str(m_row["payee"]), external_id=m_row["external_id"],
                                tx_type=str(m_row["tx_type"]), ticker=str(m_row["ticker"] or ""),
                                shares_delta=float(m_row["shares_delta"] or 0.0),
                            )
                            m_clash = conn.execute("SELECT id FROM transactions WHERE fingerprint = ? AND id != ?", (cand_m_fp, int(u_mirror_id))).fetchone()
                            final_m_fp = str(m_row["fingerprint"]) if m_clash else cand_m_fp
                            conn.execute(
                                """
                                UPDATE transactions
                                SET transfer_tx_id = ?, amount = ?, fingerprint = ?, version = version + 1, updated_at = ?
                                WHERE id = ?
                                """,
                                (d_id, mirror_amt, final_m_fp, now, int(u_mirror_id)),
                            )
                            next_d_t_tx = int(u_mirror_id)
                    next_d_t_acct = cp_id
                    next_d_tx_type = TX_TYPE_TRANSFER
                    next_d_cat = (
                        resolved_split_cat
                        if resolved_split_cat in RETIREMENT_DISTRIBUTION_CATEGORIES
                        else (u_cat if u_cat in RETIREMENT_DISTRIBUTION_CATEGORIES else "transfer")
                    )
                    if not next_d_ext:
                        next_d_ext = f"matched-fp:{next_d_fp}"
                    cand_d_fp = compute_transaction_fingerprint(
                        account_id=int(account_id), posted_date=str(d_row["posted_date"])[:10],
                        amount=d_amt, payee=str(d_row["payee"]), external_id=next_d_ext,
                        tx_type=next_d_tx_type, ticker=str(d_row.get("ticker") or ""),
                        shares_delta=float(d_row.get("shares_delta") or 0.0),
                    )
                    d_clash = conn.execute("SELECT id FROM transactions WHERE fingerprint = ? AND id != ?", (cand_d_fp, d_id)).fetchone()
                    if not d_clash:
                        next_d_fp = cand_d_fp
                    conn.execute("UPDATE transactions SET transfer_tx_id = NULL WHERE id = ?", (u_id,))
                elif u_cat and u_cat != "split":
                    next_d_cat = u_cat

            conn.execute(
                """
                UPDATE transactions
                SET tx_type = ?, category = ?, is_split = ?, transfer_account_id = ?, transfer_tx_id = ?,
                    memo = ?, external_id = ?, fingerprint = ?, reconciled = 1,
                    version = version + 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    next_d_tx_type,
                    next_d_cat,
                    next_d_is_split,
                    next_d_t_acct,
                    next_d_t_tx,
                    merged_memo,
                    next_d_ext,
                    next_d_fp,
                    now,
                    d_id,
                ),
            )
            conn.execute(
                """
                UPDATE transactions
                SET reconcile_status = 'superseded', superseded_by_tx_id = ?,
                    version = version + 1, updated_at = ?
                WHERE id = ?
                """,
                (d_id, now, u_id),
            )
            superseded_ids_applied.append(u_id)
            matched_count += 1

        # 2b. Apply user category selections to unmatched `downloaded_only` plain-cash rows
        categorized_dl_ids_applied: List[int] = []
        dl_only_by_id = {int(r["id"]): r for r in plan["downloaded_only_rows"]}
        for dl_id_cat, next_cat_val in sorted(plan["changed_dl_categories"].items()):
            conn.execute(
                """
                UPDATE transactions
                SET category = ?, version = version + 1, updated_at = ?
                WHERE id = ? AND account_id = ?
                """,
                (next_cat_val, now, int(dl_id_cat), int(account_id)),
            )
            categorized_dl_ids_applied.append(int(dl_id_cat))
            dl_row_cat = dl_only_by_id.get(int(dl_id_cat))
            has_capex_row = (
                conn.execute(
                    "SELECT 1 FROM capex_items WHERE linked_transaction_id = ? AND COALESCE(is_retired, 0) = 0 LIMIT 1",
                    (int(dl_id_cat),),
                ).fetchone()
                is not None
            )
            if dl_row_cat is not None and not has_capex_row:
                auto_learn_payee_rule_in_conn(
                    conn,
                    payee=str(dl_row_cat.get("payee") or ""),
                    category=next_cat_val,
                    now=now,
                    allow_generic_tier_category=True,
                )

        # 3. Supersede unmatched `user_entered` rows in `[window_start, window_end]` resolved to `'supersede'`
        step3_capex_retire_ids: List[int] = []
        for item in plan["user_entered_only_items"]:
            if item["action"] != "supersede":
                continue
            u_row = item["tx"]
            u_id = int(u_row["id"])
            conn.execute(
                """
                UPDATE transactions
                SET reconcile_status = 'superseded', superseded_by_tx_id = NULL,
                    version = version + 1, updated_at = ?
                WHERE id = ?
                """,
                (now, u_id),
            )
            step3_capex_retire_ids.append(u_id)
            superseded_ids_applied.append(u_id)

            # Also supersede unclaimed synthetic transfer mirrors owned by this unmatched manual row
            if int(u_row.get("is_split") or 0) == 1:
                sp_m_rows = conn.execute(
                    """
                    SELECT t.id, t.external_id
                    FROM transaction_splits ts
                    JOIN transactions t ON t.id = ts.transfer_tx_id
                    WHERE ts.transaction_id = ?
                    """,
                    (u_id,),
                ).fetchall()
                for sm in sp_m_rows:
                    if is_unclaimed_mirror_external_id(sm["external_id"]):
                        sm_id = int(sm["id"])
                        conn.execute(
                            """
                            UPDATE transactions
                            SET reconcile_status = 'superseded', superseded_by_tx_id = ?,
                                version = version + 1, updated_at = ?
                            WHERE id = ?
                            """,
                            (u_id, now, sm_id),
                        )
                        step3_capex_retire_ids.append(sm_id)
            elif u_row.get("transfer_tx_id") is not None:
                m_row = conn.execute(
                    "SELECT id, external_id FROM transactions WHERE id = ?",
                    (int(u_row["transfer_tx_id"]),),
                ).fetchone()
                if m_row is not None and is_unclaimed_mirror_external_id(m_row["external_id"]):
                    m_id = int(m_row["id"])
                    conn.execute(
                        """
                        UPDATE transactions
                        SET reconcile_status = 'superseded', superseded_by_tx_id = ?,
                            version = version + 1, updated_at = ?
                        WHERE id = ?
                        """,
                        (u_id, now, m_id),
                    )
                    step3_capex_retire_ids.append(m_id)

        if step3_capex_retire_ids:
            conn.executemany(
                """
                UPDATE capex_items
                SET is_retired = 2, version = version + 1, updated_at = ?
                WHERE linked_transaction_id = ?
                  AND COALESCE(is_retired, 0) = 0
                """,
                [(now, tid_r) for tid_r in step3_capex_retire_ids],
            )

        def _insert_system_adj_on_conn(
            *,
            adj_date_s: str,
            tx_type_s: str,
            payee_s: str,
            amount_v: Optional[float] = None,
            category_s: str = "adjustment",
            ticker_s: str = "",
            asset_class_s: Optional[str] = None,
            shares_delta_v: Optional[float] = None,
            price_per_share_v: float = 0.0,
            cost_basis_delta_v: Optional[float] = None,
            memo_s: str = "",
            ext_id_s: str = "",
            bridge_win_s: str = "",
        ) -> Dict[str, Any]:
            adj_norm = normalize_register_fields(
                tx_type=tx_type_s,
                payee=payee_s,
                amount=amount_v,
                category=category_s,
                ticker=ticker_s,
                asset_class=asset_class_s,
                shares_delta=shares_delta_v,
                price_per_share=price_per_share_v,
                fee=0.0,
                cost_basis_delta=cost_basis_delta_v,
                transfer_account_id=None,
                allow_negative_cost_basis_delta=True,
            )
            ensure_positive_shares_price_available_in_conn(conn, adj_norm)
            adj_fp = compute_transaction_fingerprint(
                account_id=int(account_id),
                posted_date=adj_date_s,
                amount=adj_norm["amount"],
                payee=adj_norm["payee"],
                external_id=ext_id_s,
                tx_type=adj_norm["tx_type"],
                ticker=adj_norm["ticker"],
                shares_delta=adj_norm["shares_delta"],
            )
            adj_cur = conn.execute(
                """
                INSERT INTO transactions (
                    account_id, posted_date, tx_type, payee, amount, category,
                    ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                    transfer_account_id, transfer_tx_id, reconciled, is_split,
                    entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                    memo, external_id, fingerprint, version, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 1, 0, ?, 'active', NULL, ?, ?, ?, ?, 1, ?)
                """,
                (
                    int(account_id),
                    adj_date_s,
                    adj_norm["tx_type"],
                    adj_norm["payee"],
                    float(adj_norm["amount"]),
                    adj_norm["category"],
                    adj_norm["ticker"],
                    adj_norm["asset_class"],
                    float(adj_norm["shares_delta"]),
                    float(adj_norm["price_per_share"]),
                    float(adj_norm["fee"]),
                    float(adj_norm["cost_basis_delta"]),
                    ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
                    bridge_win_s,
                    memo_s.strip(),
                    ext_id_s,
                    adj_fp,
                    now,
                ),
            )
            new_adj_id = int(adj_cur.lastrowid)
            adj_row = dict(
                conn.execute("SELECT * FROM transactions WHERE id = ?", (new_adj_id,)).fetchone()
            )
            adj_row["reconciled"] = True
            adj_row["is_split"] = False
            adj_row["splits"] = []
            adj_row["deduplicated"] = False
            return adj_row

        post_supersede_rows = [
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
        cash_adj_specs, share_adj_specs, cash_diff = _compute_planned_reconcile_adjustments(
            conn,
            account_id=int(account_id),
            acct_type=plan["acct_type"],
            projected_active_rows=post_supersede_rows,
            has_downloaded_batch=has_dl_batch,
            is_first_balance_reconcile=plan["is_first_balance_reconcile"],
            has_opening_shares=plan["has_opening_shares"],
            effective_as_of=effective_as_of,
            use_opening_date=use_opening_date,
            target_cash_balance=plan["target_cash_balance"],
            derived_ending_balance=float(plan["derived_ending_balance"]),
            statement_opening_balance=plan["statement_opening_balance"],
            opening_balance_diff=float(plan["opening_balance_diff"]),
            ending_balance_diff=float(plan["ending_balance_diff"]),
            residual_ending_diff=float(plan["residual_ending_diff"]),
            date_gap_detected=bool(plan["date_gap_detected"]),
            gap_detected=bool(plan["gap_detected"]),
            gap_window=plan["gap_window"],
            insert_balance_adjustment=insert_balance_adjustment,
            target_positions=target_positions,
            db_path=db_path,
        )

        adjustments_created: List[Dict[str, Any]] = []
        for spec_idx, cash_spec in enumerate(cash_adj_specs):
            unique_ext = f"reconcile-cash-{account_id}-{now}-{spec_idx}"
            created_cash_tx = _insert_system_adj_on_conn(
                adj_date_s=cash_spec["posted_date"],
                tx_type_s=cash_spec["tx_type"],
                payee_s=cash_spec["payee"],
                amount_v=cash_spec["amount"],
                category_s=cash_spec["category"],
                memo_s=cash_spec["memo"],
                ext_id_s=unique_ext,
                bridge_win_s=cash_spec["bridge_window"],
            )
            adjustments_created.append(created_cash_tx)

        for idx, sh_spec in enumerate(share_adj_specs):
            sym = sh_spec["ticker"]
            unique_ext = f"reconcile-pos-{account_id}-{sym}-{now}-{idx}"
            pos_tx = _insert_system_adj_on_conn(
                adj_date_s=sh_spec["posted_date"],
                tx_type_s=sh_spec["tx_type"],
                payee_s=sh_spec["payee"],
                category_s=sh_spec["category"],
                ticker_s=sym,
                asset_class_s=sh_spec["asset_class"],
                shares_delta_v=sh_spec["shares_delta"],
                price_per_share_v=float(sh_spec.get("price_per_share") or 0.0),
                cost_basis_delta_v=sh_spec["cost_basis_delta"],
                memo_s=sh_spec["memo"],
                ext_id_s=unique_ext,
                bridge_win_s=sh_spec["bridge_window"],
            )
            adjustments_created.append(pos_tx)

        # Mark cleared rows reconciled (strictly scoping to `[window_start, rec_cutoff_iso]` for downloaded
        # batches so skipped prior periods stay untouched, and preserving `keep_pending` manual entries!)
        rec_start_iso = plan["window_start"] if (has_dl_batch and plan["window_start"]) else None
        rec_cutoff_iso = eff_window_end if (has_dl_batch and eff_window_end) else effective_as_of
        kept_pending_ids = sorted(plan["kept_pending_ue_ids"])
        if mark_existing_reconciled:
            date_clause = (
                "AND posted_date >= ? AND posted_date <= ?"
                if rec_start_iso
                else "AND posted_date <= ?"
            )
            date_params: List[Any] = (
                [rec_start_iso, rec_cutoff_iso] if rec_start_iso else [rec_cutoff_iso]
            )
            if kept_pending_ids:
                ph_kp = ",".join("?" for _ in kept_pending_ids)
                conn.execute(
                    f"""
                    UPDATE transactions
                    SET reconciled = 1, version = version + 1, updated_at = ?
                    WHERE account_id = ?
                      {date_clause}
                      AND reconciled = 0
                      AND COALESCE(reconcile_status, 'active') != 'superseded'
                      AND id NOT IN ({ph_kp})
                    """,
                    [now, int(account_id), *date_params, *kept_pending_ids],
                )
            else:
                conn.execute(
                    f"""
                    UPDATE transactions
                    SET reconciled = 1, version = version + 1, updated_at = ?
                    WHERE account_id = ?
                      {date_clause}
                      AND reconciled = 0
                      AND COALESCE(reconcile_status, 'active') != 'superseded'
                    """,
                    [now, int(account_id), *date_params],
                )

        # Update account reconciliation watermark when reconciling a statement (`mark_existing_reconciled` or `has_dl_batch`)
        prev_last_rec = str(acct_curr["last_reconciled_date"] or "").strip()[:10]
        if mark_existing_reconciled or has_dl_batch:
            next_last_rec = max(prev_last_rec, rec_cutoff_iso) if prev_last_rec else rec_cutoff_iso
            next_stmt_bal = (
                round(float(target_cash_balance), 2)
                if (target_cash_balance is not None and (not prev_last_rec or rec_cutoff_iso >= prev_last_rec))
                else acct_curr["last_statement_balance"]
            )
        else:
            next_last_rec = prev_last_rec
            next_stmt_bal = acct_curr["last_statement_balance"]
        conn.execute(
            """
            UPDATE accounts
            SET last_reconciled_date = ?,
                last_statement_balance = ?,
                version = version + 1,
                updated_at = ?
            WHERE id = ?
            """,
            (next_last_rec, next_stmt_bal, now, int(account_id)),
        )
        bump_state_revision("reconcile_account", conn=conn)

    updated_acct = compute_account_ledgers(db_path=db_path)["accounts_by_id"][int(account_id)]
    return {
        "account_id": int(account_id),
        "cash_diff": cash_diff,
        "adjustments_created": adjustments_created,
        "matched_count": matched_count,
        "categorized_count": len(categorized_dl_ids_applied),
        "categorized_tx_ids": categorized_dl_ids_applied,
        "superseded_tx_ids": superseded_ids_applied,
        "healed_bridge_tx_ids": healed_bridge_ids_applied,
        "kept_pending_tx_ids": sorted(plan["kept_pending_ue_ids"]),
        "window_start": plan["window_start"],
        "window_end": plan["window_end"],
        "gap_detected": plan["gap_detected"],
        "gap_window": plan["gap_window"],
        "gap_warning": plan["gap_warning"],
        "discrepancy_detected": bool(plan["discrepancy_detected"] and not cash_adj_specs),
        "discrepancy_warning": plan["discrepancy_warning"] if not cash_adj_specs else plan["gap_warning"],
        "prior_reconcile_drift": plan["prior_reconcile_drift"],
        "prior_reconcile_drift_detected": plan["prior_reconcile_drift_detected"],
        "prior_reconcile_drift_warning": plan["prior_reconcile_drift_warning"],
        "account": updated_acct,
    }



__all__ = [
    "SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING",
    "preview_account_reconcile",
    "reconcile_account",
]
