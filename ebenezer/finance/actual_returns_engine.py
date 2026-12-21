"""
Actual Portfolio Personal Returns (`TWR` & `XIRR` vs. Cash-Flow-Matched Benchmarks) Engine.

Reconstructs daily mark-to-market balances and external cash flows from `transactions`
across each tracked portfolio (`by_portfolio[pid]`) and all household investment accounts
(`all_accounts`), chaining closed rollover accounts (`is_closed == 1`) across active dates.
"""

from datetime import date, timedelta
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from ebenezer.config import (
    INVESTMENT_ACCOUNT_TYPES,
    PRIMARY_PORTFOLIO_ID,
    TX_TYPE_BALANCE_ADJUSTMENT,
    TX_TYPE_BUY,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_TRANSFER,
)
from ebenezer.db.accounts_and_portfolios import list_portfolios
from ebenezer.db.connection import get_active_user_timezone, get_db_connection
from ebenezer.finance.core import (
    calculate_twr_metrics,
    calculate_xirr,
)
from ebenezer.finance.date_utils import user_today_iso
from ebenezer.market_data import (
    query_eod_coverage_by_ticker,
    seed_offline_market_data_if_available,
)
from ebenezer.ticker_metadata import (
    build_post_date_split_adjustments,
    lookup_post_date_split_factor,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_INTERNAL_YIELD_CATS = frozenset({"dividend", "interest"})
_INTERNAL_FEE_CATS = frozenset({"fee", "fees", "advisory_fee", "interest_expense"})
_ACTUAL_RETURN_WINDOWS: Tuple[Tuple[str, str, Optional[int]], ...] = (
    ("ytd", "YTD", None),
    ("1y", "1Y", 365),
    ("3y", "3Y", 365 * 3),
    ("5y", "5Y", 365 * 5),
    ("max", "Max", None),
)


def parse_optional_iso_date(raw: Optional[str], label: str) -> Optional[str]:
    if raw is None:
        return None
    clean = str(raw).strip()
    if not clean:
        return None
    if not _ISO_DATE_RE.match(clean):
        raise ValueError(f"Invalid '{label}' date '{raw}': expected YYYY-MM-DD.")
    try:
        date.fromisoformat(clean)
    except ValueError as exc:
        raise ValueError(f"Invalid '{label}' calendar date '{raw}': {exc}") from exc
    return clean


def _empty_actual_return_scope(scope_id: str, scope_label: str, as_of_iso: str) -> Dict[str, Any]:
    return {
        "scope_id": scope_id,
        "scope_label": scope_label,
        "has_history": False,
        "inception_date": "",
        "as_of_date": as_of_iso,
        "included_closed_accounts": 0,
        "windows": {},
    }


def _simulate_benchmark_on_flows(
    start_val: float,
    w_flows: np.ndarray,
    bench_rets: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulates a cash-flow-matched benchmark path starting at `start_val` subject to external
    cash flows `w_flows` (`w_flows[0] == 0.0`) and period returns `bench_rets`.

    Withdrawals (`flow < 0`) are clamped to executable post-return benchmark balance
    (`actual_bench_flow = max(flow, -v_after_ret)`) so `v_end == v_start + sum(exec_flows) + dollar_gain`
    holds identically and depleted/underperforming benchmarks never fabricate phantom gains or XIRR.
    """
    n_pts = len(w_flows)
    bench_vals = np.zeros(n_pts, dtype=np.float64)
    exec_flows = np.zeros(n_pts, dtype=np.float64)
    if n_pts == 0:
        return bench_vals, exec_flows
    bench_vals[0] = max(0.0, float(start_val))
    for k in range(1, n_pts):
        flow = float(w_flows[k])
        r_k = float(bench_rets[k])
        if flow > 0.0:
            actual_bench_flow = flow
            bench_vals[k] = max(0.0, (bench_vals[k - 1] + actual_bench_flow) * (1.0 + r_k))
        else:
            v_after_ret = max(0.0, bench_vals[k - 1] * (1.0 + r_k))
            actual_bench_flow = max(flow, -v_after_ret) if flow < 0.0 else 0.0
            bench_vals[k] = max(0.0, v_after_ret + actual_bench_flow)
        exec_flows[k] = actual_bench_flow
    return bench_vals, exec_flows


def compute_actual_portfolio_returns(
    db_path: Optional[Union[str, Path]] = None,
    portfolios: Optional[List[Dict[str, Any]]] = None,
    as_of_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Reconstructs daily mark-to-market balances and external cash flows from `transactions`
    across each tracked portfolio (`by_portfolio[pid]`) and all household investment accounts
    (`all_accounts`), chaining closed rollover accounts (`is_closed == 1`) across their active
    dates without return resets, and comparing realized `TWR` and `XIRR` against cash-flow-matched
    `S&P 500 (SPY)` and `Classic 60/40` (`60% SPY / 40% AGG`).
    """
    as_of_iso = parse_optional_iso_date(as_of_date, "as_of_date") or user_today_iso(
        get_active_user_timezone(db_path=db_path)
    )
    port_list = list(portfolios) if portfolios is not None else list_portfolios(db_path=db_path)

    seed_offline_market_data_if_available(db_path=db_path, extra_tickers=["SPY", "AGG"])

    with get_db_connection(db_path=db_path, write=False) as conn:
        bench_max_rows = conn.execute(
            """
            SELECT UPPER(TRIM(ticker)) AS sym, MAX(SUBSTR(price_date, 1, 10)) AS max_dt
            FROM market_prices
            WHERE COALESCE(source, 'eod') = 'eod'
              AND UPPER(TRIM(ticker)) IN ('SPY', 'AGG')
            GROUP BY UPPER(TRIM(ticker))
            """
        ).fetchall()
        bench_max_by_sym = {str(r["sym"]): str(r["max_dt"] or "") for r in bench_max_rows}
        has_bench_eod = bool(bench_max_by_sym.get("SPY") and bench_max_by_sym.get("AGG"))
        max_bench_eod = (
            min(bench_max_by_sym["SPY"], bench_max_by_sym["AGG"]) if has_bench_eod else ""
        )
        if as_of_date is None and max_bench_eod:
            as_of_iso = min(as_of_iso, max_bench_eod)

        ph_inv = ",".join("?" for _ in INVESTMENT_ACCOUNT_TYPES)
        acct_rows = conn.execute(
            f"""
            SELECT id, name, account_type, owner, COALESCE(portfolio_id, ?) AS portfolio_id,
                   COALESCE(is_closed, 0) AS is_closed, COALESCE(is_inherited, 0) AS is_inherited
            FROM accounts
            WHERE EB_LOWER(TRIM(account_type)) IN ({ph_inv})
            ORDER BY id ASC
            """,
            [PRIMARY_PORTFOLIO_ID, *INVESTMENT_ACCOUNT_TYPES],
        ).fetchall()

        empty_all = _empty_actual_return_scope("all", "All Investment Accounts", as_of_iso)
        if not acct_rows or not has_bench_eod:
            return {
                "as_of_date": as_of_iso,
                "all_accounts": empty_all,
                "by_portfolio": {
                    str(p["id"]): _empty_actual_return_scope(str(p["id"]), str(p["name"]), as_of_iso)
                    for p in port_list
                },
                "empty_scope": empty_all,
            }

        inv_aids = [int(r["id"]) for r in acct_rows]
        ph_aids = ",".join("?" for _ in inv_aids)
        tx_rows = conn.execute(
            f"""
            SELECT id, is_split, account_id, SUBSTR(posted_date, 1, 10) AS p_date,
                   tx_type, amount, category, ticker, shares_delta, price_per_share,
                   cost_basis_delta, fee, transfer_account_id, transfer_tx_id
            FROM transactions
            WHERE account_id IN ({ph_aids})
              AND COALESCE(reconcile_status, 'active') != 'superseded'
              AND SUBSTR(posted_date, 1, 10) <= ?
            ORDER BY p_date ASC, id ASC
            """,
            [*inv_aids, as_of_iso],
        ).fetchall()

        split_ids = [int(r["id"]) for r in tx_rows if int(r["is_split"] or 0) == 1]
        splits_by_tx: Dict[int, List[Any]] = {}
        if split_ids:
            ph_sp = ",".join("?" for _ in split_ids)
            for sr in conn.execute(
                f"""
                SELECT transaction_id, amount, category, transfer_account_id, transfer_tx_id
                FROM transaction_splits
                WHERE transaction_id IN ({ph_sp})
                ORDER BY id ASC
                """,
                split_ids,
            ).fetchall():
                splits_by_tx.setdefault(int(sr["transaction_id"]), []).append(sr)

        xfer_pair_ids = sorted(
            {
                int(r["transfer_tx_id"])
                for r in tx_rows
                if r["transfer_tx_id"] is not None and r["transfer_account_id"] is None
            }
        )
        xfer_acct_by_tx_id: Dict[int, int] = {int(r["id"]): int(r["account_id"]) for r in tx_rows}
        if xfer_pair_ids:
            missing_xids = [xid for xid in xfer_pair_ids if xid not in xfer_acct_by_tx_id]
            if missing_xids:
                ph_x = ",".join("?" for _ in missing_xids)
                for xr in conn.execute(
                    f"SELECT id, account_id FROM transactions WHERE id IN ({ph_x})",
                    missing_xids,
                ).fetchall():
                    xfer_acct_by_tx_id[int(xr["id"])] = int(xr["account_id"])

    if not tx_rows:
        return {
            "as_of_date": as_of_iso,
            "all_accounts": empty_all,
            "by_portfolio": {
                str(p["id"]): _empty_actual_return_scope(str(p["id"]), str(p["name"]), as_of_iso)
                for p in port_list
            },
            "empty_scope": empty_all,
        }

    held_syms = sorted(
        {
            str(r["ticker"] or "").strip().upper()
            for r in tx_rows
            if str(r["ticker"] or "").strip().upper() not in ("", "CASH")
        }
    )
    needed_syms = sorted({"SPY", "AGG", *held_syms})
    seed_offline_market_data_if_available(db_path=db_path, extra_tickers=needed_syms)

    min_tx_date = str(tx_rows[0]["p_date"])
    query_px_start = (date.fromisoformat(min_tx_date) - timedelta(days=15)).isoformat()
    with get_db_connection(db_path=db_path, write=False) as conn:
        eod_cov_ar = query_eod_coverage_by_ticker(conn, needed_syms)
        ph_s = ",".join("?" for _ in needed_syms)
        raw_mp_rows = conn.execute(
            f"""
            SELECT ticker, price_date, close_price, COALESCE(adj_close, close_price) AS adj_px,
                   COALESCE(source, 'eod') AS src
            FROM market_prices
            WHERE ticker IN ({ph_s})
              AND price_date >= ?
              AND price_date <= ?
              AND close_price > 0.0
            ORDER BY price_date ASC
            """,
            [*needed_syms, query_px_start, as_of_iso],
        ).fetchall()
        future_split_rows = conn.execute(
            f"""
            SELECT id, account_id, SUBSTR(posted_date, 1, 10) AS p_date,
                   tx_type, amount, category, ticker, shares_delta, price_per_share,
                   cost_basis_delta, fee
            FROM transactions
            WHERE account_id IN ({ph_aids})
              AND COALESCE(reconcile_status, 'active') != 'superseded'
              AND SUBSTR(posted_date, 1, 10) > ?
              AND EB_LOWER(TRIM(COALESCE(tx_type, ''))) = 'stock_split'
            ORDER BY p_date ASC, id ASC
            """,
            [*inv_aids, as_of_iso],
        ).fetchall()
        split_tx_rows: List[Any] = list(tx_rows)
        split_mp_rows_extra: List[Any] = []
        if future_split_rows:
            max_future_split_dt = max(str(r["p_date"]) for r in future_split_rows)
            split_tx_rows = conn.execute(
                f"""
                SELECT id, account_id, SUBSTR(posted_date, 1, 10) AS p_date,
                       tx_type, amount, category, ticker, shares_delta, price_per_share,
                       cost_basis_delta, fee
                FROM transactions
                WHERE account_id IN ({ph_aids})
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                  AND SUBSTR(posted_date, 1, 10) <= ?
                ORDER BY p_date ASC, id ASC
                """,
                [*inv_aids, max_future_split_dt],
            ).fetchall()
            split_syms = sorted(
                {
                    str(r["ticker"] or "").strip().upper()
                    for r in future_split_rows
                    if str(r["ticker"] or "").strip().upper() not in ("", "CASH")
                }
            )
            if split_syms:
                ph_sp_s = ",".join("?" for _ in split_syms)
                split_mp_rows_extra = conn.execute(
                    f"""
                    SELECT ticker, price_date, close_price, COALESCE(source, 'eod') AS src
                    FROM market_prices
                    WHERE ticker IN ({ph_sp_s})
                      AND price_date > ?
                      AND close_price > 0.0
                    ORDER BY price_date ASC
                    """,
                    [*split_syms, as_of_iso],
                ).fetchall()
    mp_rows = []
    for r in raw_mp_rows:
        s_u = str(r["ticker"]).upper()
        dt_r = str(r["price_date"])[:10]
        src_r = str(r["src"] or "eod")
        e_cnt, e_lo, e_hi = eod_cov_ar.get(s_u, (0, "", ""))
        if src_r != "eod" and e_cnt > 0 and e_lo <= dt_r <= e_hi:
            continue
        mp_rows.append(r)

    if eod_cov_ar.get("SPY", (0, "", ""))[0] < 2 or eod_cov_ar.get("AGG", (0, "", ""))[0] < 2:
        empty_sync = {**empty_all, "requires_initial_eod_sync": True}
        return {
            "as_of_date": as_of_iso,
            "requires_initial_eod_sync": True,
            "all_accounts": empty_sync,
            "by_portfolio": {
                str(p["id"]): {
                    **_empty_actual_return_scope(str(p["id"]), str(p["name"]), as_of_iso),
                    "requires_initial_eod_sync": True,
                }
                for p in port_list
            },
            "empty_scope": empty_sync,
        }

    mp_dates_set: Set[str] = {
        str(r["price_date"])[:10]
        for r in mp_rows
        if min_tx_date <= str(r["price_date"])[:10] <= as_of_iso
    }
    tx_dates_set: Set[str] = {str(r["p_date"]) for r in tx_rows}
    grid_dates = sorted(mp_dates_set | tx_dates_set)
    if grid_dates[-1] < as_of_iso and mp_rows:
        max_avail_mp = max(str(r["price_date"])[:10] for r in mp_rows)
        if max_avail_mp > grid_dates[-1]:
            grid_dates.append(max_avail_mp)
    n_grid = len(grid_dates)
    date_to_idx = {d: idx for idx, d in enumerate(grid_dates)}

    close_by_sym: Dict[str, np.ndarray] = {}
    adj_by_sym: Dict[str, np.ndarray] = {}
    raw_mp_by_sym: Dict[str, List[Tuple[str, float, float]]] = {s: [] for s in needed_syms}
    for r in mp_rows:
        s_u = str(r["ticker"]).upper()
        raw_mp_by_sym.setdefault(s_u, []).append(
            (str(r["price_date"])[:10], float(r["close_price"]), float(r["adj_px"]))
        )

    tx_fallback_px: Dict[str, List[Tuple[str, float]]] = {}
    for r in tx_rows:
        sym = str(r["ticker"] or "").strip().upper()
        px = float(r["price_per_share"] or 0.0)
        if px <= 0.0:
            sh_d = abs(float(r["shares_delta"] or 0.0))
            amt_abs = abs(float(r["amount"] or 0.0))
            if sh_d > 1e-9 and amt_abs > 0.0:
                px = amt_abs / sh_d
        if sym and sym != "CASH" and px > 0.0:
            tx_fallback_px.setdefault(sym, []).append((str(r["p_date"]), px))

    for sym in needed_syms:
        obs = raw_mp_by_sym.get(sym) or []
        fb = tx_fallback_px.get(sym) or []
        c_vec = np.zeros(n_grid, dtype=np.float64)
        a_vec = np.zeros(n_grid, dtype=np.float64)
        if obs:
            obs_dates = [o[0] for o in obs]
            obs_c = [o[1] for o in obs]
            obs_a = [o[2] for o in obs]
            first_obs_d = obs_dates[0]
            ptr = 0
            fb_ptr = 0
            last_fb = fb[0][1] if fb else obs_c[0]
            last_c = obs_c[0]
            last_a = obs_a[0]
            for g_i, g_d in enumerate(grid_dates):
                if g_d < first_obs_d and fb:
                    while fb_ptr < len(fb) and fb[fb_ptr][0] <= g_d:
                        last_fb = fb[fb_ptr][1]
                        fb_ptr += 1
                    c_vec[g_i] = last_fb
                    a_vec[g_i] = last_fb
                    continue
                while ptr < len(obs_dates) and obs_dates[ptr] <= g_d:
                    last_c = obs_c[ptr]
                    last_a = obs_a[ptr]
                    ptr += 1
                c_vec[g_i] = last_c
                a_vec[g_i] = last_a
        elif fb:
            ptr = 0
            last_p = fb[0][1]
            for g_i, g_d in enumerate(grid_dates):
                while ptr < len(fb) and fb[ptr][0] <= g_d:
                    last_p = fb[ptr][1]
                    ptr += 1
                c_vec[g_i] = last_p
                a_vec[g_i] = last_p
        close_by_sym[sym] = c_vec
        adj_by_sym[sym] = a_vec

    split_mp_dates: Dict[str, List[str]] = {
        s_k: [o[0] for o in obs_l] for s_k, obs_l in raw_mp_by_sym.items() if obs_l
    }
    split_mp_closes: Dict[str, List[float]] = {
        s_k: [o[1] for o in obs_l] for s_k, obs_l in raw_mp_by_sym.items() if obs_l
    }
    for ex_r in split_mp_rows_extra:
        s_u = str(ex_r["ticker"]).upper()
        dt_r = str(ex_r["price_date"])[:10]
        src_r = str(ex_r["src"] or "eod")
        e_cnt, e_lo, e_hi = eod_cov_ar.get(s_u, (0, "", ""))
        if src_r != "eod" and e_cnt > 0 and e_lo <= dt_r <= e_hi:
            continue
        split_mp_dates.setdefault(s_u, []).append(dt_r)
        split_mp_closes.setdefault(s_u, []).append(float(ex_r["close_price"]))

    split_adjustments = build_post_date_split_adjustments(
        split_tx_rows,
        split_mp_dates,
        split_mp_closes,
    )

    spy_adj = adj_by_sym["SPY"]
    agg_adj = adj_by_sym["AGG"]
    spy_ret = np.zeros(n_grid, dtype=np.float64)
    agg_ret = np.zeros(n_grid, dtype=np.float64)
    if n_grid > 1:
        spy_ret[1:] = np.where(spy_adj[:-1] > 0.0, (spy_adj[1:] / np.maximum(spy_adj[:-1], 1e-9)) - 1.0, 0.0)
        agg_ret[1:] = np.where(agg_adj[:-1] > 0.0, (agg_adj[1:] / np.maximum(agg_adj[:-1], 1e-9)) - 1.0, 0.0)
    bench_60_40_ret = 0.60 * spy_ret + 0.40 * agg_ret

    acct_info = {
        int(r["id"]): {
            "id": int(r["id"]),
            "name": str(r["name"]),
            "portfolio_id": str(r["portfolio_id"] or PRIMARY_PORTFOLIO_ID).strip() or PRIMARY_PORTFOLIO_ID,
            "is_closed": bool(r["is_closed"]),
        }
        for r in acct_rows
    }
    first_tx_date_by_aid: Dict[int, str] = {}
    last_tx_date_by_aid: Dict[int, str] = {}
    txs_by_date_idx: Dict[int, List[Any]] = {}
    for r in tx_rows:
        aid = int(r["account_id"])
        pd_s = str(r["p_date"])
        if aid not in first_tx_date_by_aid or pd_s < first_tx_date_by_aid[aid]:
            first_tx_date_by_aid[aid] = pd_s
        last_tx_date_by_aid[aid] = pd_s
        txs_by_date_idx.setdefault(date_to_idx[pd_s], []).append(r)

    def _evaluate_scope(scope_id: str, scope_label: str, scope_aids: Set[int]) -> Dict[str, Any]:
        if not scope_aids:
            return _empty_actual_return_scope(scope_id, scope_label, grid_dates[-1])

        cash_bal: Dict[int, float] = {aid: 0.0 for aid in scope_aids}
        sh_bal: Dict[int, Dict[str, float]] = {aid: {} for aid in scope_aids}
        closed_zeroed: Set[int] = set()
        included_closed_cnt = sum(
            1 for aid in scope_aids if acct_info[aid]["is_closed"] and aid in last_tx_date_by_aid
        )

        port_vals = np.zeros(n_grid, dtype=np.float64)
        ext_flows = np.zeros(n_grid, dtype=np.float64)

        for g_i, g_d in enumerate(grid_dates):
            day_cf = 0.0
            for r in txs_by_date_idx.get(g_i, ()):
                aid = int(r["account_id"])
                if aid not in scope_aids:
                    continue
                amt = float(r["amount"] or 0.0)
                sh_d = float(r["shares_delta"] or 0.0)
                sym = str(r["ticker"] or "").strip().upper()
                tx_t = str(r["tx_type"] or "").strip().lower()
                cat = str(r["category"] or "").strip().lower()

                cash_bal[aid] += amt
                if sym and sym != "CASH" and abs(sh_d) > 1e-12:
                    sh_bal[aid][sym] = sh_bal[aid].get(sym, 0.0) + sh_d

                if int(r["is_split"] or 0) == 1:
                    for sp in splits_by_tx.get(int(r["id"]), ()):
                        sp_amt = float(sp["amount"] or 0.0)
                        sp_cat = str(sp["category"] or "").strip().lower()
                        sp_taid = sp["transfer_account_id"]
                        sp_txid = sp["transfer_tx_id"]
                        other_aid = (
                            int(sp_taid)
                            if sp_taid is not None
                            else (xfer_acct_by_tx_id.get(int(sp_txid)) if sp_txid is not None else None)
                        )
                        if other_aid is not None:
                            if other_aid not in scope_aids:
                                day_cf += sp_amt
                        elif sp_cat not in _INTERNAL_YIELD_CATS and sp_cat not in _INTERNAL_FEE_CATS:
                            day_cf += sp_amt
                    continue

                if tx_t in (TX_TYPE_BUY, TX_TYPE_SELL, TX_TYPE_REINVEST_DIV, "stock_split"):
                    continue
                if tx_t in (TX_TYPE_OPENING_CASH, TX_TYPE_BALANCE_ADJUSTMENT):
                    day_cf += amt
                elif tx_t == TX_TYPE_TRANSFER or r["transfer_account_id"] is not None or r["transfer_tx_id"] is not None:
                    other_aid = (
                        int(r["transfer_account_id"])
                        if r["transfer_account_id"] is not None
                        else (
                            xfer_acct_by_tx_id.get(int(r["transfer_tx_id"]))
                            if r["transfer_tx_id"] is not None
                            else None
                        )
                    )
                    if other_aid is None or other_aid not in scope_aids:
                        day_cf += amt
                elif tx_t in (TX_TYPE_SHARES_IN, TX_TYPE_SHARES_OUT) and sym and sym != "CASH":
                    px_g = (
                        float(close_by_sym[sym][g_i])
                        * lookup_post_date_split_factor(split_adjustments, aid, sym, g_d)
                        if sym in close_by_sym and close_by_sym[sym][g_i] > 0.0
                        else float(r["price_per_share"] or 0.0)
                    )
                    day_cf += sh_d * px_g
                elif tx_t == TX_TYPE_CASH_IN:
                    if cat not in _INTERNAL_YIELD_CATS:
                        day_cf += amt
                elif tx_t == TX_TYPE_CASH_OUT:
                    if cat not in _INTERNAL_FEE_CATS:
                        day_cf += amt

            # For closed accounts at or after their closing transaction date, zero any unrolled residual
            # via a neutralizing closeout outflow so TWR/XIRR neither suffer an artificial drop nor leak post-closure gains.
            for aid in scope_aids:
                if (
                    acct_info[aid]["is_closed"]
                    and aid not in closed_zeroed
                    and aid in last_tx_date_by_aid
                    and (
                        (last_tx_date_by_aid[aid] > first_tx_date_by_aid[aid] and g_d >= last_tx_date_by_aid[aid])
                        or g_d > last_tx_date_by_aid[aid]
                        or g_i == n_grid - 1
                    )
                ):
                    res_val = cash_bal[aid] + sum(
                        max(0.0, sh_q)
                        * float(close_by_sym[s_k][g_i])
                        * lookup_post_date_split_factor(split_adjustments, aid, s_k, g_d)
                        for s_k, sh_q in sh_bal[aid].items()
                        if sh_q > 1e-8 and s_k in close_by_sym
                    )
                    if abs(res_val) > 1e-4:
                        day_cf -= res_val
                    cash_bal[aid] = 0.0
                    sh_bal[aid].clear()
                    closed_zeroed.add(aid)

            tot_v = 0.0
            for aid in scope_aids:
                inv_v = sum(
                    max(0.0, sh_q)
                    * float(close_by_sym[s_k][g_i])
                    * lookup_post_date_split_factor(split_adjustments, aid, s_k, g_d)
                    for s_k, sh_q in sh_bal[aid].items()
                    if sh_q > 1e-8 and s_k in close_by_sym
                )
                tot_v += max(0.0, cash_bal[aid] + inv_v)
            port_vals[g_i] = tot_v
            ext_flows[g_i] = day_cf

        funded_indices = [
            idx for idx in range(n_grid) if port_vals[idx] > 0.01 or abs(ext_flows[idx]) > 0.01
        ]
        if len(funded_indices) < 2:
            return _empty_actual_return_scope(scope_id, scope_label, grid_dates[-1])

        first_idx = funded_indices[0]
        end_idx = n_grid - 1
        end_dt = date.fromisoformat(grid_dates[end_idx])
        inception_iso = grid_dates[first_idx]

        windows_out: Dict[str, Any] = {}
        for win_key, win_label, lookback_days in _ACTUAL_RETURN_WINDOWS:
            if win_key == "max":
                s_idx = first_idx
            elif win_key == "ytd":
                prior_yr_end = f"{end_dt.year - 1}-12-31"
                cand_idxs = [i for i in range(first_idx, end_idx) if grid_dates[i] <= prior_yr_end]
                s_idx = cand_idxs[-1] if cand_idxs else first_idx
            else:
                assert lookback_days is not None
                target_iso = (end_dt - timedelta(days=lookback_days)).isoformat()
                cand_idxs = [i for i in range(first_idx, end_idx) if grid_dates[i] <= target_iso]
                s_idx = cand_idxs[-1] if cand_idxs else first_idx

            if end_idx <= s_idx:
                continue

            w_dates = grid_dates[s_idx : end_idx + 1]
            w_vals = port_vals[s_idx : end_idx + 1]
            w_flows = np.zeros(len(w_dates), dtype=np.float64)
            if len(w_dates) > 1:
                w_flows[1:] = ext_flows[s_idx + 1 : end_idx + 1]

            start_val = float(w_vals[0])
            net_invested_curve = start_val + np.cumsum(w_flows)

            w_spy_rets = spy_ret[s_idx : end_idx + 1]
            w_c60_rets = bench_60_40_ret[s_idx : end_idx + 1]
            spy_vals, spy_exec_flows = _simulate_benchmark_on_flows(start_val, w_flows, w_spy_rets)
            c60_vals, c60_exec_flows = _simulate_benchmark_on_flows(start_val, w_flows, w_c60_rets)

            allow_ann = win_key != "ytd"

            def _build_entity_metrics(
                label_s: str,
                series_arr: np.ndarray,
                entity_flows: np.ndarray,
            ) -> Dict[str, Any]:
                twr_m = calculate_twr_metrics(
                    w_dates,
                    series_arr,
                    entity_flows,
                    annualize_when_ge_365=allow_ann,
                )
                irr_dates: List[str] = [w_dates[0]]
                irr_cfs: List[float] = [-float(series_arr[0])]
                for k_i in range(1, len(w_dates)):
                    if abs(float(entity_flows[k_i])) > 1e-6:
                        irr_dates.append(w_dates[k_i])
                        irr_cfs.append(-float(entity_flows[k_i]))
                irr_dates.append(w_dates[-1])
                irr_cfs.append(float(series_arr[-1]))
                raw_xirr = calculate_xirr(irr_dates, irr_cfs)
                span_d = int(twr_m["span_days"])
                is_ann_flag = bool(twr_m["is_annualized"])
                if raw_xirr is None:
                    xirr_pct: Optional[float] = None
                elif is_ann_flag:
                    xirr_pct = round(float(raw_xirr) * 100.0, 2)
                else:
                    # Express sub-1Y / YTD money-weighted return on the same unannualized period basis as TWR
                    period_mwr = (
                        math.pow(1.0 + float(raw_xirr), float(span_d) / 365.25) - 1.0
                        if (1.0 + float(raw_xirr)) > 0.0 and span_d > 0
                        else float(raw_xirr or 0.0)
                    )
                    xirr_pct = round(period_mwr * 100.0, 2)
                ann_xirr_pct = round(float(raw_xirr) * 100.0, 2) if raw_xirr is not None else None
                end_v = round(float(series_arr[-1]), 2)
                start_v = round(float(series_arr[0]), 2)
                entity_net_c = round(float(np.sum(entity_flows[1:])), 2)
                d_gain = round(end_v - start_v - entity_net_c, 2)
                return {
                    "name": label_s,
                    "starting_value": start_v,
                    "net_contributions": entity_net_c,
                    "ending_value": end_v,
                    "dollar_gain": d_gain,
                    "twr_pct": twr_m["twr_pct"],
                    "cumulative_return_pct": twr_m["cumulative_return_pct"],
                    "xirr_pct": xirr_pct,
                    "annualized_xirr_pct": ann_xirr_pct,
                    "is_annualized": is_ann_flag,
                    "volatility_pct": twr_m["volatility_pct"],
                    "max_drawdown_pct": twr_m["max_drawdown_pct"],
                }

            port_metrics = _build_entity_metrics("My Actual Portfolio", w_vals, w_flows)
            spy_metrics = _build_entity_metrics(
                "Cash-Flow-Matched S&P 500 (SPY)", spy_vals, spy_exec_flows
            )
            c60_metrics = _build_entity_metrics(
                "Cash-Flow-Matched Classic 60/40", c60_vals, c60_exec_flows
            )

            # Downsample chart arrays gently if > 600 points while keeping start, end, and cash-flow dates exact
            if len(w_dates) > 600:
                step_stride = max(1, len(w_dates) // 450)
                keep_idx = sorted(
                    {
                        0,
                        len(w_dates) - 1,
                        *range(0, len(w_dates), step_stride),
                        *(i for i in range(1, len(w_dates)) if abs(float(w_flows[i])) > 1e-4),
                    }
                )
            else:
                keep_idx = list(range(len(w_dates)))

            windows_out[win_key] = {
                "key": win_key,
                "label": win_label,
                "start_date": w_dates[0],
                "end_date": w_dates[-1],
                "span_days": int((date.fromisoformat(w_dates[-1]) - date.fromisoformat(w_dates[0])).days),
                "is_annualized": bool(port_metrics["is_annualized"]),
                "is_since_inception_clipped": bool(win_key not in ("max", "ytd") and s_idx == first_idx),
                "dates": [w_dates[i] for i in keep_idx],
                "portfolio_values": [round(float(w_vals[i]), 2) for i in keep_idx],
                "net_invested_values": [round(float(net_invested_curve[i]), 2) for i in keep_idx],
                "spy_matched_values": [round(float(spy_vals[i]), 2) for i in keep_idx],
                "classic_60_40_matched_values": [round(float(c60_vals[i]), 2) for i in keep_idx],
                "comparison": [port_metrics, spy_metrics, c60_metrics],
            }

        return {
            "scope_id": scope_id,
            "scope_label": scope_label,
            "has_history": bool(windows_out),
            "inception_date": inception_iso,
            "as_of_date": grid_dates[-1],
            "included_closed_accounts": included_closed_cnt,
            "windows": windows_out,
        }

    all_scope = _evaluate_scope("all", "All Investment Accounts", set(acct_info.keys()))
    by_port_out: Dict[str, Dict[str, Any]] = {}
    for p in port_list:
        pid = str(p["id"])
        pname = str(p["name"])
        p_aids = {aid for aid, meta in acct_info.items() if meta["portfolio_id"] == pid}
        by_port_out[pid] = _evaluate_scope(pid, pname, p_aids)

    return {
        "as_of_date": all_scope["as_of_date"],
        "all_accounts": all_scope,
        "by_portfolio": by_port_out,
        "empty_scope": _empty_actual_return_scope("empty", "No Investment History", as_of_iso),
    }
