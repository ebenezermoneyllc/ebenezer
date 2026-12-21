"""
Forward-Looking 30-Day Cross-Account IRC §1091 Wash-Sale Overlap Engine.

Computes strictly descriptive overlap flags across household accounts (`Taxable`,
`Traditional`, `Roth`, `HSA`, spousal & Inherited IRAs) with zero buy/sell or
tax-filing directives.
"""

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ebenezer.config import (
    ACCOUNT_TYPE_HSA,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TAXABLE,
    ACCOUNT_TYPE_TRADITIONAL,
    INVESTMENT_ACCOUNT_TYPES,
    TX_TYPE_BUY,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
)
from ebenezer.db.accounts_and_portfolios import compute_share_acquisition_cost_basis
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.connection import get_active_user_timezone, get_db_connection
from ebenezer.finance.actual_returns_engine import parse_optional_iso_date
from ebenezer.finance.date_utils import user_today_iso


def compute_wash_sale_exposure(
    db_path: Optional[Union[str, Path]] = None,
    buckets: Optional[Dict[str, Any]] = None,
    allocation_drift: Optional[Dict[str, Any]] = None,
    trade_highlights: Optional[List[Dict[str, Any]]] = None,
    portfolio_positions: Optional[List[Dict[str, Any]]] = None,
    as_of_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes forward-looking 30-day cross-account IRC §1091 wash-sale overlap flags across
    all household accounts (`Taxable`, `Traditional`, `Roth`, `HSA`, spousal & Inherited IRAs):
      1. Case 1 (`case_1_sell_at_loss`): Pending trend `SELL` / trim on an open `Taxable`
         unrealized loss (`< -$0.01`) with a `[today - 30d, today]` purchase/DRIP, partial-trim
         retained `Taxable` shares, or open `Traditional`/`Roth`/`HSA` holding (`[today, today + 30d]`
         dividend reinvestment overlap).
      2. Case 2 (`case_2_buy_after_loss_sale`): Pending trend `BUY` / addition within 30 days
         after a realized `Taxable` loss sale (`[today - 30d, today]`).
      3. Case 3 (`case_3_holding_overlap` + `active_cooling_off_windows`): Always-on `Taxable`
         loss holding overlaps and active 30-day post-loss cooling-off windows (even when `0`
         shares remain in `Taxable`).

    All descriptions report strictly factual account names, dates, and 30-day window boundaries
    with zero buy/sell or tax-filing directives.
    """
    eff_buckets = buckets if buckets is not None else compute_portfolio_buckets(db_path=db_path)
    as_of_iso = (
        parse_optional_iso_date(as_of_date, "as_of_date")
        or parse_optional_iso_date(eff_buckets.get("as_of_date"), "as_of_date")
        or user_today_iso(get_active_user_timezone(db_path=db_path))
    )
    as_of_dt = date.fromisoformat(as_of_iso)
    lookback_start_iso = (as_of_dt - timedelta(days=30)).isoformat()
    extended_acq_start_iso = (as_of_dt - timedelta(days=60)).isoformat()
    forward_end_iso = (as_of_dt + timedelta(days=30)).isoformat()

    with get_db_connection(db_path=db_path, write=False) as conn:
        ph_inv = ",".join("?" for _ in INVESTMENT_ACCOUNT_TYPES)
        acct_rows = conn.execute(
            f"""
            SELECT id, name, EB_LOWER(TRIM(account_type)) AS account_type, owner,
                   COALESCE(is_inherited, 0) AS is_inherited
            FROM accounts
            WHERE EB_LOWER(TRIM(account_type)) IN ({ph_inv})
            ORDER BY id ASC
            """,
            list(INVESTMENT_ACCOUNT_TYPES),
        ).fetchall()

        inv_aids = [int(r["id"]) for r in acct_rows]
        tx_rows = []
        if inv_aids:
            ph_a = ",".join("?" for _ in inv_aids)
            tx_rows = conn.execute(
                f"""
                SELECT id, account_id, SUBSTR(posted_date, 1, 10) AS p_date,
                       EB_LOWER(TRIM(tx_type)) AS tx_type, amount,
                       EB_LOWER(TRIM(COALESCE(category, ''))) AS category,
                       UPPER(TRIM(COALESCE(ticker, ''))) AS ticker,
                       shares_delta, price_per_share, cost_basis_delta,
                       COALESCE(fee, 0.0) AS fee,
                       EB_LOWER(TRIM(COALESCE(entry_source, 'user_entered'))) AS entry_source
                FROM transactions
                WHERE account_id IN ({ph_a})
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                  AND SUBSTR(posted_date, 1, 10) <= ?
                  AND TRIM(COALESCE(ticker, '')) != ''
                  AND UPPER(TRIM(COALESCE(ticker, ''))) != 'CASH'
                ORDER BY p_date ASC, id ASC
                """,
                [*inv_aids, as_of_iso],
            ).fetchall()

    acct_meta = {
        int(r["id"]): {
            "id": int(r["id"]),
            "name": str(r["name"]),
            "account_type": str(r["account_type"]),
            "owner": str(r["owner"] or "person_1"),
            "is_inherited": bool(r["is_inherited"]),
        }
        for r in acct_rows
    }

    recent_acqs_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    extended_acqs_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    recent_loss_sales_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    taxable_lots_state: Dict[Tuple[int, str], Tuple[float, float]] = {}
    eod_shares_by_acct_sym_date: Dict[Tuple[int, str, str], float] = {}

    for r in tx_rows:
        tx_id = int(r["id"])
        aid = int(r["account_id"])
        meta = acct_meta.get(aid)
        if meta is None:
            continue
        sym = str(r["ticker"])
        p_date = str(r["p_date"])
        tx_t = str(r["tx_type"])
        cat = str(r["category"])
        sh_d = float(r["shares_delta"] or 0.0)
        amt = float(r["amount"] or 0.0)
        px = float(r["price_per_share"] or 0.0)
        cb_d = float(r["cost_basis_delta"] or 0.0)
        fee = float(r["fee"] or 0.0)
        entry_src = str(r["entry_source"] or "user_entered")
        at = meta["account_type"]

        # Track acquisitions across [as_of - 60d, as_of] (covering [min_loss_sale_date - 30d, as_of] and [as_of - 30d, as_of])
        if (
            extended_acq_start_iso <= p_date <= as_of_iso
            and sh_d > 1e-6
            and tx_t in (TX_TYPE_BUY, TX_TYPE_REINVEST_DIV, TX_TYPE_SHARES_IN)
            and cat != "opening"
            and entry_src != "system_adjustment"
        ):
            acq_entry = {
                "tx_id": tx_id,
                "account_id": aid,
                "account_name": meta["name"],
                "account_type": at,
                "owner": meta["owner"],
                "posted_date": p_date,
                "tx_type": tx_t,
                "is_drip": tx_t == TX_TYPE_REINVEST_DIV,
                "shares": round(sh_d, 4),
            }
            extended_acqs_by_sym.setdefault(sym, []).append(acq_entry)
            if lookback_start_iso <= p_date <= as_of_iso:
                recent_acqs_by_sym.setdefault(sym, []).append(acq_entry)

        # Track running average cost basis in Taxable accounts to detect realized loss sales in [today - 30d, today]
        if at == ACCOUNT_TYPE_TAXABLE:
            cur_sh, cur_cb = taxable_lots_state.get((aid, sym), (0.0, 0.0))
            if tx_t == TX_TYPE_STOCK_SPLIT:
                post_sh = max(0.0, cur_sh + sh_d)
                taxable_lots_state[(aid, sym)] = (post_sh, 0.0 if post_sh <= 1e-8 else cur_cb)
            elif tx_t in (TX_TYPE_BUY, TX_TYPE_REINVEST_DIV, TX_TYPE_SHARES_IN) and sh_d > 1e-8:
                added_cb = compute_share_acquisition_cost_basis(
                    tx_type=tx_t,
                    shares_delta=sh_d,
                    price_per_share=px,
                    cost_basis_delta=cb_d,
                    amount=amt,
                    fee=fee,
                )
                taxable_lots_state[(aid, sym)] = (cur_sh + sh_d, max(0.0, cur_cb + max(0.0, added_cb)))
            elif tx_t in (TX_TYPE_SELL, TX_TYPE_SHARES_OUT) and sh_d < -1e-8 and cur_sh > 1e-8:
                sold_sh = min(cur_sh, abs(sh_d))
                rem_sh = max(0.0, cur_sh - sold_sh)
                if tx_t == TX_TYPE_SHARES_OUT and cb_d != 0.0:
                    basis_removed = max(0.0, min(cur_cb, -cb_d))
                    rem_cb = 0.0 if rem_sh <= 1e-8 else max(0.0, cur_cb + cb_d)
                else:
                    frac = sold_sh / cur_sh
                    basis_removed = cur_cb * frac
                    rem_cb = 0.0 if rem_sh <= 1e-8 else max(0.0, cur_cb - basis_removed)
                taxable_lots_state[(aid, sym)] = (rem_sh, rem_cb)
                if tx_t == TX_TYPE_SELL and lookback_start_iso <= p_date <= as_of_iso:
                    proceeds = amt if amt > 0.0 else max(0.0, sold_sh * px - fee)
                    realized_pnl = proceeds - basis_removed
                    if realized_pnl < -0.01:
                        sale_dt = date.fromisoformat(p_date)
                        win_start = (sale_dt - timedelta(days=30)).isoformat()
                        win_end = (sale_dt + timedelta(days=30)).isoformat()
                        first_clear_dt = (sale_dt + timedelta(days=31)).isoformat()
                        recent_loss_sales_by_sym.setdefault(sym, []).append(
                            {
                                "tx_id": tx_id,
                                "ticker": sym,
                                "account_id": aid,
                                "account_name": meta["name"],
                                "sale_date": p_date,
                                "shares_sold": round(sold_sh, 4),
                                "remaining_shares_after_sale": round(rem_sh, 4),
                                "realized_loss": round(realized_pnl, 2),
                                "window_start_date": win_start,
                                "window_ends_date": win_end,
                                "first_clear_date": first_clear_dt,
                            }
                        )
            elif abs(sh_d) <= 1e-8 and cb_d != 0.0 and cur_sh > 1e-8:
                taxable_lots_state[(aid, sym)] = (cur_sh, max(0.0, cur_cb + cb_d))
            eod_shares_by_acct_sym_date[(aid, sym, p_date)] = taxable_lots_state.get(
                (aid, sym), (0.0, 0.0)
            )[0]

    # Collect open household positions from buckets (all portfolios + unassigned investment accounts)
    all_positions: List[Dict[str, Any]] = []
    seen_pos_keys: Set[Tuple[int, str]] = set()
    raw_bucket_positions = eff_buckets.get("positions")
    if isinstance(raw_bucket_positions, list) and raw_bucket_positions:
        source_positions = list(raw_bucket_positions)
    else:
        source_positions = []
        for pb in (eff_buckets.get("by_portfolio") or {}).values():
            for p_row in pb.get("positions") or []:
                source_positions.append(p_row)
        if portfolio_positions:
            source_positions.extend(portfolio_positions)

    for p_row in source_positions:
        aid = int(p_row["account_id"])
        sym = str(p_row["ticker"]).strip().upper()
        if sym in ("", "CASH") or (aid, sym) in seen_pos_keys:
            continue
        if float(p_row.get("shares", 0.0)) <= 1e-6:
            continue
        seen_pos_keys.add((aid, sym))
        all_positions.append(p_row)

    taxable_losses_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    sheltered_holdings_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for p_row in all_positions:
        sym = str(p_row["ticker"]).strip().upper()
        at = str(p_row.get("account_type") or "").strip().lower()
        ug = float(p_row.get("unrealized_gain", 0.0))
        if at == ACCOUNT_TYPE_TAXABLE and ug < -0.01:
            taxable_losses_by_sym.setdefault(sym, []).append(p_row)
        elif at in (ACCOUNT_TYPE_TRADITIONAL, ACCOUNT_TYPE_ROTH, ACCOUNT_TYPE_HSA):
            sheltered_holdings_by_sym.setdefault(sym, []).append(p_row)

    def _describe_overlap_sources(
        sym: str,
        loss_accts: List[Dict[str, Any]],
        acqs: List[Dict[str, Any]],
        sheltered: List[Dict[str, Any]],
        is_partial_trim: bool = False,
    ) -> Tuple[str, List[str]]:
        tot_loss = sum(float(x.get("unrealized_gain", 0.0)) for x in loss_accts)
        loss_names = ", ".join(sorted({str(x.get("account_name") or "Taxable Account") for x in loss_accts}))
        reasons: List[str] = []
        if acqs:
            latest_a = acqs[-1]
            kind_lbl = "dividend reinvestment" if latest_a["is_drip"] else "purchase"
            reasons.append(
                f"a {kind_lbl} of {latest_a['shares']:g} shares occurred in {latest_a['account_name']} on {latest_a['posted_date']} "
                f"(within the 30-day window starting {lookback_start_iso})"
            )
        if sheltered:
            sh_names = ", ".join(sorted({str(s.get("account_name") or "Retirement Account") for s in sheltered}))
            reasons.append(
                f"matching shares are held in {sh_names} (where dividend reinvestment through {forward_end_iso} overlaps under IRC §1091)"
            )
        if is_partial_trim:
            reasons.append(
                "a partial position reduction retains open taxable shares alongside any 30-day replacement activity"
            )
        joined = "; and ".join(reasons)
        desc = (
            f"{sym} shows an unrealized loss of -${abs(tot_loss):,.0f} in {loss_names}, and {joined}."
        )
        return desc, reasons

    highlight_flags_by_ticker: Dict[str, Dict[str, Any]] = {}
    sleeve_flags_by_ticker: Dict[str, Dict[str, Any]] = {}

    drift_rows_by_sym: Dict[str, Dict[str, Any]] = {}
    for d_row in (allocation_drift or {}).get("rows") or []:
        if d_row.get("is_cash_reserve"):
            continue
        drift_rows_by_sym[str(d_row.get("ticker") or "").strip().upper()] = d_row

    hl_by_sym: Dict[str, Dict[str, Any]] = {
        str(h.get("ticker") or "").strip().upper(): h for h in (trade_highlights or [])
    }

    candidate_syms = sorted(set(drift_rows_by_sym.keys()) | set(hl_by_sym.keys()))
    for sym in candidate_syms:
        hl_item = hl_by_sym.get(sym)
        dr_item = drift_rows_by_sym.get(sym)
        hl_action = str(hl_item.get("action") or "") if hl_item else ""

        sig_adj_w = float(dr_item.get("signal_adjusted_weight_pct", 0.0)) if dr_item else 0.0
        tgt_w = float(dr_item.get("target_weight_pct", 0.0)) if dr_item else 0.0
        drift_d = float(dr_item.get("drift_dollars", 0.0)) if dr_item else 0.0
        latest_sig = float(dr_item.get("latest_signal", 1.0)) if dr_item else 1.0

        is_sell_or_trim = (hl_action == "SELL") or (latest_sig < 1.0 - 1e-4 and drift_d > 1.0)
        is_partial_trim = is_sell_or_trim and (0.0 < sig_adj_w < tgt_w - 1e-4)
        is_buy_signal = (hl_action == "BUY") or (sig_adj_w > 0.0 and drift_d < -1.0)

        # Case 1: Pending SELL / trim on open Taxable unrealized loss
        loss_accts = taxable_losses_by_sym.get(sym) or []
        if is_sell_or_trim and loss_accts:
            acqs = recent_acqs_by_sym.get(sym) or []
            sheltered = sheltered_holdings_by_sym.get(sym) or []
            if acqs or sheltered or is_partial_trim:
                desc, reasons = _describe_overlap_sources(
                    sym, loss_accts, acqs, sheltered, is_partial_trim=is_partial_trim
                )
                flag_obj = {
                    "case": "case_1_sell_at_loss",
                    "ticker": sym,
                    "badge_label": "30d Wash-Sale Overlap",
                    "unrealized_loss": round(
                        sum(float(x.get("unrealized_gain", 0.0)) for x in loss_accts), 2
                    ),
                    "window_start_date": lookback_start_iso,
                    "window_ends_date": forward_end_iso,
                    "reasons": reasons,
                    "description": desc,
                }
                sleeve_flags_by_ticker[sym] = flag_obj
                if hl_action == "SELL":
                    highlight_flags_by_ticker[sym] = flag_obj

        # Case 2: Pending BUY within 30 days of a realized Taxable loss sale
        loss_sales = recent_loss_sales_by_sym.get(sym) or []
        if is_buy_signal and loss_sales and sym not in sleeve_flags_by_ticker:
            latest_sale = loss_sales[-1]
            desc_c2 = (
                f"{sym} recorded a realized loss of -${abs(latest_sale['realized_loss']):,.0f} in "
                f"{latest_sale['account_name']} on {latest_sale['sale_date']}. "
                f"30-day IRC §1091 window runs through {latest_sale['window_ends_date']} inclusive; "
                f"first clear repurchase date is {latest_sale['first_clear_date']}."
            )
            flag_c2 = {
                "case": "case_2_buy_after_loss_sale",
                "ticker": sym,
                "badge_label": f"30d Window Thru {latest_sale['window_ends_date']}",
                "sale_date": latest_sale["sale_date"],
                "realized_loss": latest_sale["realized_loss"],
                "account_name": latest_sale["account_name"],
                "window_start_date": latest_sale["window_start_date"],
                "window_ends_date": latest_sale["window_ends_date"],
                "first_clear_date": latest_sale["first_clear_date"],
                "description": desc_c2,
            }
            sleeve_flags_by_ticker[sym] = flag_c2
            if hl_action == "BUY":
                highlight_flags_by_ticker[sym] = flag_c2
        elif hl_action == "BUY" and loss_sales:
            latest_sale = loss_sales[-1]
            highlight_flags_by_ticker[sym] = {
                "case": "case_2_buy_after_loss_sale",
                "ticker": sym,
                "badge_label": f"30d Window Thru {latest_sale['window_ends_date']}",
                "sale_date": latest_sale["sale_date"],
                "realized_loss": latest_sale["realized_loss"],
                "account_name": latest_sale["account_name"],
                "window_start_date": latest_sale["window_start_date"],
                "window_ends_date": latest_sale["window_ends_date"],
                "first_clear_date": latest_sale["first_clear_date"],
                "description": (
                    f"{sym} recorded a realized loss of -${abs(latest_sale['realized_loss']):,.0f} in "
                    f"{latest_sale['account_name']} on {latest_sale['sale_date']}. "
                    f"30-day IRC §1091 window runs through {latest_sale['window_ends_date']} inclusive; "
                    f"first clear repurchase date is {latest_sale['first_clear_date']}."
                ),
            }

    # Case 3a: Always-on open Taxable loss position overlaps
    position_flags_by_key: Dict[str, Dict[str, Any]] = {}
    for sym, loss_accts in taxable_losses_by_sym.items():
        acqs = recent_acqs_by_sym.get(sym) or []
        sheltered = sheltered_holdings_by_sym.get(sym) or []
        if not acqs and not sheltered:
            continue
        for pos_row in loss_accts:
            aid = int(pos_row["account_id"])
            desc_p, reasons_p = _describe_overlap_sources(sym, [pos_row], acqs, sheltered, is_partial_trim=False)
            position_flags_by_key[f"{aid}:{sym}"] = {
                "case": "case_3_holding_overlap",
                "ticker": sym,
                "account_id": aid,
                "account_name": str(pos_row.get("account_name") or ""),
                "badge_label": "30d Cross-Account Overlap",
                "unrealized_loss": round(float(pos_row.get("unrealized_gain", 0.0)), 2),
                "window_start_date": lookback_start_iso,
                "window_ends_date": forward_end_iso,
                "reasons": reasons_p,
                "description": desc_p,
            }

    # Case 3b: Active [-30d, +30d] loss-sale windows (even when 0 shares remain in Taxable)
    active_cooling_off_windows: List[Dict[str, Any]] = []
    for sym, sales_list in sorted(recent_loss_sales_by_sym.items()):
        ext_acqs = extended_acqs_by_sym.get(sym) or []
        for s_ev in sales_list:
            win_start_iso = s_ev["window_start_date"]
            win_end_iso = s_ev["window_ends_date"]
            sale_aid = int(s_ev["account_id"])
            rem_after = float(s_ev.get("remaining_shares_after_sale", 0.0))
            eod_sale_day_sh = eod_shares_by_acct_sym_date.get(
                (sale_aid, sym, s_ev["sale_date"]), rem_after
            )
            overlapping_acqs = [
                a
                for a in ext_acqs
                if win_start_iso <= a["posted_date"] <= win_end_iso
                and (
                    int(a["account_id"]) != sale_aid
                    or a["posted_date"] > s_ev["sale_date"]
                    or (
                        a["posted_date"] == s_ev["sale_date"]
                        and (int(a["tx_id"]) > int(s_ev["tx_id"]) or eod_sale_day_sh > 1e-6)
                    )
                    or (a["posted_date"] < s_ev["sale_date"] and rem_after > 1e-6)
                )
            ]
            cross_acct_acqs = [a for a in overlapping_acqs if int(a["account_id"]) != sale_aid]
            overlap_suffix = ""
            if overlapping_acqs:
                la = overlapping_acqs[-1]
                overlap_suffix = (
                    f" Replacement activity recorded in {la['account_name']} on {la['posted_date']}."
                )
            active_cooling_off_windows.append(
                {
                    **s_ev,
                    "has_replacement_activity": bool(overlapping_acqs),
                    "has_cross_account_replacement": bool(cross_acct_acqs),
                    "replacement_acquisitions": overlapping_acqs,
                    "description": (
                        f"{sym} recorded a realized loss of -${abs(s_ev['realized_loss']):,.0f} in "
                        f"{s_ev['account_name']} on {s_ev['sale_date']} "
                        f"(30-day IRC §1091 window runs through {s_ev['window_ends_date']} inclusive; "
                        f"first clear repurchase date is {s_ev['first_clear_date']}).{overlap_suffix}"
                    ),
                }
            )
    active_cooling_off_windows.sort(key=lambda w: (w["window_ends_date"], w["ticker"]))

    return {
        "as_of_date": as_of_iso,
        "lookback_start_date": lookback_start_iso,
        "forward_end_date": forward_end_iso,
        "has_any_exposure": bool(
            highlight_flags_by_ticker
            or sleeve_flags_by_ticker
            or position_flags_by_key
            or active_cooling_off_windows
        ),
        "highlight_flags_by_ticker": highlight_flags_by_ticker,
        "sleeve_flags_by_ticker": sleeve_flags_by_ticker,
        "position_flags_by_key": position_flags_by_key,
        "active_cooling_off_windows": active_cooling_off_windows,
    }
