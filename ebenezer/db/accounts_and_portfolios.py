"""
Accounts, Average Cost Register Ledgers, Named Portfolios, Sleeves & Saved Strategies.
"""

from contextlib import nullcontext
from datetime import datetime, timezone
import json
import logging
import math
import numbers
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
import uuid

from ebenezer.capex_engine import compute_capex_sinking_fund_telemetry
from ebenezer.config import (
    ACCOUNT_OWNER_JOINT,
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_TYPE_CASH,
    ACCOUNT_TYPE_CHECKING,
    ACCOUNT_TYPE_CREDIT_CARD,
    ACCOUNT_TYPE_HSA,
    ACCOUNT_TYPE_LOAN,
    ACCOUNT_TYPE_OTHER_ASSET,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_SAVINGS,
    ACCOUNT_TYPE_TAXABLE,
    ACCOUNT_TYPE_TRADITIONAL,
    BENEFICIARY_RULE_NONE,
    DecumulationKeys,
    ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES,
    INDIVIDUAL_ONLY_ACCOUNT_TYPES,
    INHERITABLE_ACCOUNT_TYPES,
    INVESTMENT_ACCOUNT_TYPES,
    LIABILITY_ACCOUNT_TYPES,
    PRIMARY_PORTFOLIO_ID,
    RECONCILE_STATUS_ACTIVE,
    RECONCILE_STATUS_SUPERSEDED,
    TX_TYPE_BUY,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    VALID_ACCOUNT_OWNERS,
    VALID_ACCOUNT_TYPES,
)
from ebenezer.db.categories_and_payees import demote_detached_transfer_row_in_conn
from ebenezer.db.connection import (
    ConflictError,
    bump_state_revision,
    detach_linked_capex_items_in_conn,
    get_active_user_timezone,
    get_db_connection,
    utc_now_iso,
    validate_apy_yield_decimal,
    validate_inherited_account_fields,
    validate_iso_date,
)
from ebenezer.db.profile_and_quotes import (
    get_latest_and_prev_ticker_prices,
    normalize_trend_rule_value,
)
from ebenezer.finance.date_utils import (
    get_latest_settled_trading_date,
    get_nyse_display_session_info,
    user_today,
)
from ebenezer.finance.strategy_config import (
    YAHOO_TICKER_SYNTAX_RE,
    normalize_defensive_sweep_ticker,
    normalize_portfolio_strategy_source,
)
from ebenezer.market_data import (
    load_aligned_price_matrix,
    seed_offline_market_data_if_available,
)
from ebenezer.ticker_metadata import (
    build_split_valuation_context,
    infer_ticker_asset_class,
    scale_quote_for_register_splits,
)
from ebenezer.text_keys import normalize_display_text

logger = logging.getLogger(__name__)

def validate_account_owner(raw_owner: Any, account_type: str) -> str:
    owner_s = str(raw_owner or ACCOUNT_OWNER_PERSON_1).strip().lower()
    if owner_s not in VALID_ACCOUNT_OWNERS:
        raise ValueError(f"Invalid owner '{raw_owner}'. Expected one of {sorted(VALID_ACCOUNT_OWNERS)}.")
    if account_type in INDIVIDUAL_ONLY_ACCOUNT_TYPES and owner_s == ACCOUNT_OWNER_JOINT:
        raise ValueError(
            f"Account type '{account_type}' must belong to an individual ('person_1' or 'person_2'), not 'joint'."
        )
    return owner_s


def infer_account_type_from_name(
    account_name: str,
    *,
    has_securities: bool = False,
    md_type_code: Optional[str] = None,
) -> str:
    """
    Canonical keyword-based `account_type` classifier (`DRY-21`) shared across
    `ingestion.py`, `quicken_import.py`, and `moneydance_import.py`.
    """
    lower = str(account_name or "").strip().lower()
    if md_type_code is not None:
        md_t = str(md_type_code).strip().lower()
        if md_t == "c":
            return ACCOUNT_TYPE_CREDIT_CARD
        if md_t == "l":
            return ACCOUNT_TYPE_LOAN
        if md_t == "a":
            return ACCOUNT_TYPE_OTHER_ASSET
        if md_t == "b":
            if re.search(r"\b(sav|savings|money\s*market|mma|hysa|reserve|cd|certificate)\b", lower):
                return ACCOUNT_TYPE_SAVINGS
            return ACCOUNT_TYPE_CHECKING
        if md_t == "v":
            if "roth" in lower:
                return ACCOUNT_TYPE_ROTH
            if re.search(r"\bhsa\b|health\s*savings", lower):
                return ACCOUNT_TYPE_HSA
            if re.search(
                r"\bira\b|401k|401\(k\)|403b|403\(b\)|457|rollover|\bsep\b|simple\s*ira|traditional|pension|retire|keogh|thrift|\btsp\b",
                lower,
            ):
                return ACCOUNT_TYPE_TRADITIONAL
            return ACCOUNT_TYPE_TAXABLE

    if "roth" in lower:
        return ACCOUNT_TYPE_ROTH
    if re.search(r"\bhsa\b|health\s*savings", lower):
        return ACCOUNT_TYPE_HSA
    if re.search(
        r"401k|401\(k\)|403b|403\(b\)|457|\bira\b|traditional|rollover|\bsep\b|simple\s*ira|\btsp\b|keogh",
        lower,
    ):
        return ACCOUNT_TYPE_TRADITIONAL
    if re.search(r"\b(?:visa|mastercard|amex|discover|citicard|card)\b|american\s*express|credit\s*card", lower):
        return ACCOUNT_TYPE_CREDIT_CARD
    if re.search(r"mortgag|\bloan\b|\bheloc\b|line\s*of\s*credit", lower):
        return ACCOUNT_TYPE_LOAN
    if re.search(r"brokerage|taxable|\btrust\b|\binvestment\b", lower):
        return ACCOUNT_TYPE_TAXABLE
    if re.search(r"saving|savings|\bhysa\b|high[- ]yield", lower):
        return ACCOUNT_TYPE_SAVINGS
    if re.search(r"money\s*market|\bmmf\b|petty\s*cash|certificate\s*of\s*deposit|\bcd\b", lower):
        return ACCOUNT_TYPE_CASH
    if re.search(r"real\s*estate|\bproperty\b|\bvehicle\b", lower):
        return ACCOUNT_TYPE_OTHER_ASSET
    if has_securities:
        return ACCOUNT_TYPE_TAXABLE
    return ACCOUNT_TYPE_CHECKING


def infer_account_owner_from_name(account_name: str, account_type: str) -> str:
    """
    Canonical keyword-based `owner` classifier (`DRY-21`) shared across
    `ingestion.py`, `quicken_import.py`, and `moneydance_import.py`, forcing
    individual-only retirement types (`traditional`, `roth`, `hsa`) off `'joint'`.
    """
    norm_type = str(account_type or ACCOUNT_TYPE_CHECKING).strip().lower()
    lower = str(account_name or "").strip().lower()
    if norm_type not in INDIVIDUAL_ONLY_ACCOUNT_TYPES and re.search(r"\bjoint\b|\bhousehold\b", lower):
        return ACCOUNT_OWNER_JOINT
    if re.search(r"\bspouse\b|\bwife\b|\bhusband\b|\bpartner\b", lower):
        return ACCOUNT_OWNER_PERSON_2
    return ACCOUNT_OWNER_PERSON_1


def parse_download_positions(
    raw_val: Any,
    *,
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """
    Parses and normalizes statement `<INVPOS><UNITS>` holdings (`[{"ticker": "VTI", "shares": 100.0}, ...]`).
    Sums duplicate sub-lots per symbol, skips `'CASH'`, and sorts deterministically by ticker.
    """
    if raw_val is None or raw_val == "":
        return []
    if isinstance(raw_val, str):
        text = raw_val.strip()
        if not text:
            return []
        try:
            decoded = json.loads(text)
        except Exception as exc:
            if strict:
                raise ValueError(f"Invalid last_download_positions_json: {exc}") from exc
            return []
    elif isinstance(raw_val, list):
        decoded = raw_val
    else:
        if strict:
            raise ValueError("last_download_positions_json must be a JSON array.")
        return []

    if not isinstance(decoded, list):
        if strict:
            raise ValueError("last_download_positions_json must decode to a list.")
        return []

    shares_by_sym: Dict[str, float] = {}
    for idx, item in enumerate(decoded):
        if not isinstance(item, Mapping):
            if strict:
                raise ValueError(f"last_download_positions[{idx}] must be an object.")
            continue
        sym = str(item.get("ticker") or "").strip().upper()
        if not sym:
            if strict:
                raise ValueError(f"last_download_positions[{idx}] is missing 'ticker'.")
            continue
        if sym == "CASH":
            continue
        sh_raw = item.get("shares")
        if isinstance(sh_raw, bool) or sh_raw is None:
            if strict:
                raise ValueError(f"last_download_positions[{idx}].shares must be a finite number >= 0.")
            continue
        try:
            sh_val = float(sh_raw)
        except (TypeError, ValueError) as exc:
            if strict:
                raise ValueError(f"last_download_positions[{idx}].shares must be numeric.") from exc
            continue
        if not math.isfinite(sh_val) or sh_val < 0.0:
            if strict:
                raise ValueError(f"last_download_positions[{idx}].shares must be finite and >= 0.")
            continue
        shares_by_sym[sym] = shares_by_sym.get(sym, 0.0) + sh_val

    return [
        {"ticker": sym, "shares": round(total_sh, 6)}
        for sym, total_sh in sorted(shares_by_sym.items())
    ]


def normalize_download_positions_json(raw_val: Any, *, strict: bool = False) -> str:
    """Returns canonical compact JSON string (`'[]'` when empty) for `accounts.last_download_positions_json`."""
    normalized = parse_download_positions(raw_val, strict=strict)
    return json.dumps(normalized, separators=(",", ":"))


def _clean_csv_mapping_dict(
    raw_mapping: Any,
    *,
    stringify_values: bool = True,
    strip_whitespace: bool = False,
) -> Dict[str, Any]:
    if not isinstance(raw_mapping, Mapping):
        return {}
    out: Dict[str, Any] = {}
    for k, v in raw_mapping.items():
        if v is None:
            continue
        key_s = str(k).strip() if strip_whitespace else str(k)
        if strip_whitespace and not key_s:
            continue
        if not stringify_values:
            out[key_s] = v
        elif isinstance(v, bool):
            out[key_s] = "true" if v else "false"
        else:
            out[key_s] = str(v).strip() if strip_whitespace else str(v)
    return out


def hydrate_account_row(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    raw_map = d.get("csv_column_mapping_json") or "{}"
    try:
        d["csv_column_mapping"] = _clean_csv_mapping_dict(
            json.loads(raw_map), stringify_values=False
        )
    except Exception:
        d["csv_column_mapping"] = {}
    d["owner"] = str(d.get("owner") or ACCOUNT_OWNER_PERSON_1).strip().lower()
    d["is_closed"] = bool(d.get("is_closed", 0))
    acct_type = str(d.get("account_type") or "").strip().lower()
    raw_pid = str(d.get("portfolio_id") or "").strip()
    if acct_type in INVESTMENT_ACCOUNT_TYPES:
        d["portfolio_id"] = raw_pid or PRIMARY_PORTFOLIO_ID
    else:
        d["portfolio_id"] = None
    d["is_inherited"] = bool(d.get("is_inherited", 0))
    d["is_employer_plan"] = bool(
        bool(d.get("is_employer_plan", 0))
        and acct_type in INHERITABLE_ACCOUNT_TYPES
        and not d["is_inherited"]
    )
    d["is_deductible_mortgage"] = bool(
        bool(d.get("is_deductible_mortgage", 0))
        and acct_type == ACCOUNT_TYPE_LOAN
    )
    raw_sf_aid = d.get("simplefin_account_id")
    d["simplefin_account_id"] = (
        (str(raw_sf_aid).strip() or None) if raw_sf_aid is not None else None
    )
    d["inherited_rule"] = str(d.get("inherited_rule") or "").strip().lower()
    d["inherited_final_year"] = (
        int(d["inherited_final_year"]) if d.get("inherited_final_year") is not None else None
    )
    d["inherited_death_year"] = (
        int(d["inherited_death_year"]) if d.get("inherited_death_year") is not None else None
    )
    d["inherited_recalc_spouse"] = bool(d.get("inherited_recalc_spouse", 0))
    d["inherited_initial_divisor"] = (
        round(float(d["inherited_initial_divisor"]), 4)
        if d.get("inherited_initial_divisor") is not None
        else None
    )
    d["last_reconciled_date"] = str(d.get("last_reconciled_date") or "").strip()[:10]
    d["last_statement_balance"] = (
        round(float(d["last_statement_balance"]), 2)
        if d.get("last_statement_balance") is not None
        else None
    )
    d["last_download_start"] = str(d.get("last_download_start") or "").strip()[:10]
    d["last_download_end"] = str(d.get("last_download_end") or "").strip()[:10]
    d["last_download_ledger_bal"] = (
        round(float(d["last_download_ledger_bal"]), 2)
        if d.get("last_download_ledger_bal") is not None
        else None
    )
    d["last_download_as_of"] = str(d.get("last_download_as_of") or "").strip()[:10]
    dl_pos_list = parse_download_positions(d.get("last_download_positions_json"), strict=False)
    d["last_download_positions_json"] = json.dumps(dl_pos_list, separators=(",", ":"))
    d["last_download_positions"] = dl_pos_list
    d["transaction_count"] = int(d.get("transaction_count", 0))
    return d


def extract_register_trade_unit_price(row: Mapping[str, Any]) -> Optional[float]:
    """
    Extracts an empirical per-share transaction price (`> 0`) from an active security
    register row (`price_per_share`, or implied from `cost_basis_delta` / `amount` & `fee`),
    returning `None` for stock splits or unpriced share transfers.
    """
    tx_t = str(row["tx_type"] or "").strip().lower()
    if tx_t == TX_TYPE_STOCK_SPLIT:
        return None
    pps = float(row["price_per_share"] or 0.0)
    if math.isfinite(pps) and pps > 0.0:
        return pps
    sh_abs = abs(float(row["shares_delta"] or 0.0))
    if sh_abs <= 1e-9:
        return None
    basis_ov = float(row["cost_basis_delta"] or 0.0)
    if math.isfinite(basis_ov) and basis_ov > 0.0:
        return basis_ov / sh_abs
    amt = float(row["amount"] or 0.0)
    fee = max(0.0, float(row["fee"] or 0.0))
    if tx_t in (TX_TYPE_BUY, TX_TYPE_REINVEST_DIV) and abs(amt) > fee:
        return (abs(amt) - fee) / sh_abs
    if tx_t == TX_TYPE_SELL and abs(amt) > 0.0:
        return (abs(amt) + fee) / sh_abs
    return None


def ensure_positive_shares_price_available_in_conn(
    conn: sqlite3.Connection,
    norm_row: Mapping[str, Any],
    *,
    exclude_tx_ids: Optional[List[int]] = None,
) -> None:
    """
    Verifies that any non-`stock_split` positive-share security entry (`shares_in`, `buy`,
    `reinvest_div`) has at least one positive valuation source (`price_per_share > 0`,
    `abs(cost_basis_delta) > 0`, positive `market_prices.close_price`, or another active
    priced register row for `ticker`) before committing to SQLite so `compute_account_ledgers()`
    never encounters an unpriced holding.
    """
    tx_t = str(norm_row.get("tx_type") or "").strip().lower()
    if tx_t == TX_TYPE_STOCK_SPLIT:
        return
    sh_delta = float(norm_row.get("shares_delta") or 0.0)
    if sh_delta <= 1e-9:
        return
    sym = str(norm_row.get("ticker") or "").strip().upper()
    if not sym or sym == "CASH":
        return

    unit_px = extract_register_trade_unit_price(norm_row)
    if unit_px is not None and unit_px > 0.0:
        return
    if abs(float(norm_row.get("cost_basis_delta") or 0.0)) > 1e-9:
        return

    mp_row = conn.execute(
        "SELECT 1 FROM market_prices WHERE ticker = ? AND close_price > 0.0 AND adj_close > 0.0 LIMIT 1",
        (sym,),
    ).fetchone()
    if mp_row is not None:
        return

    excl = [int(x) for x in (exclude_tx_ids or [])]
    if excl:
        ph = ",".join("?" for _ in excl)
        tx_rows = conn.execute(
            f"""
            SELECT tx_type, shares_delta, price_per_share, cost_basis_delta, amount, fee
            FROM transactions
            WHERE UPPER(TRIM(ticker)) = ?
              AND COALESCE(reconcile_status, 'active') != 'superseded'
              AND id NOT IN ({ph})
            """,
            [sym, *excl],
        ).fetchall()
    else:
        tx_rows = conn.execute(
            """
            SELECT tx_type, shares_delta, price_per_share, cost_basis_delta, amount, fee
            FROM transactions
            WHERE UPPER(TRIM(ticker)) = ?
              AND COALESCE(reconcile_status, 'active') != 'superseded'
            """,
            (sym,),
        ).fetchall()

    for r in tx_rows:
        other_px = extract_register_trade_unit_price(r)
        if other_px is not None and other_px > 0.0:
            return

    raise ValueError(
        f"Enter a unit share price or total market value/cost basis for '{sym}' — no market quote is available."
    )


def compute_share_acquisition_cost_basis(
    tx_type: str,
    shares_delta: float,
    price_per_share: float,
    cost_basis_delta: float,
    amount: float,
    fee: float,
) -> float:
    """
    Canonical cost-basis addition for a share acquisition (`shares_delta > 0`), shared across
    `apply_register_share_row_to_pos_state` and `compute_wash_sale_exposure`.

    When `cost_basis_delta == 0.0` and `price_per_share == 0.0` on a cash purchase (`amount < 0.0`,
    `tx_type != 'shares_in'`), `abs(amount)` already embeds any commission `fee`.
    """
    if cost_basis_delta != 0.0:
        return float(cost_basis_delta)
    if tx_type == TX_TYPE_SHARES_IN:
        return 0.0
    if price_per_share > 0.0:
        return shares_delta * price_per_share + fee
    if amount < 0.0:
        return abs(amount)
    return max(0.0, fee)


def apply_register_share_row_to_pos_state(
    pos_state: Dict[str, Dict[str, Any]],
    r: Mapping[str, Any],
) -> None:
    """Applies a single active share register row chronologically to per-ticker Average Cost `pos_state`."""
    sym = str(r["ticker"] or "").strip().upper()
    if not sym or sym == "CASH":
        return

    sh_d = float(r["shares_delta"] or 0.0)
    tx_t = str(r["tx_type"] or "").strip().lower()
    row_cat = (
        str(r["category"] or "").strip().lower()
        if ("category" in r if isinstance(r, dict) else "category" in r.keys())
        else ""
    )
    row_cls = infer_ticker_asset_class(sym, r["asset_class"] if r["asset_class"] else None)

    st = pos_state.setdefault(
        sym,
        {
            "shares": 0.0,
            "cost_basis": 0.0,
            "asset_class": row_cls,
            "last_trade_price": 0.0,
            "last_trade_date": "",
            "last_trade_tx_id": 0,
            "last_non_opening_trade_price": 0.0,
            "last_non_opening_trade_date": "",
            "last_non_opening_trade_tx_id": 0,
        },
    )
    if r["asset_class"] and str(r["asset_class"]).strip().lower() in ("stock", "bond", "cash"):
        row_explicit_cls = str(r["asset_class"]).strip().lower()
        if row_explicit_cls != "cash" or sym in ("BIL", "SGOV", "SHV", "USFR", "TFLO"):
            st["asset_class"] = row_explicit_cls

    if tx_t == TX_TYPE_STOCK_SPLIT:
        pre_sh = float(st["shares"])
        post_sh = pre_sh + sh_d
        if pre_sh > 1e-9 and post_sh > 1e-9:
            sp_ratio = post_sh / pre_sh
            if float(st.get("last_trade_price") or 0.0) > 0.0:
                st["last_trade_price"] = float(st["last_trade_price"]) / sp_ratio
            if float(st.get("last_non_opening_trade_price") or 0.0) > 0.0:
                st["last_non_opening_trade_price"] = float(st["last_non_opening_trade_price"]) / sp_ratio
        st["shares"] = post_sh
        if st["shares"] <= 1e-9:
            st["cost_basis"] = 0.0
        return

    u_px = extract_register_trade_unit_price(r)  # type: ignore[arg-type]
    if u_px is not None and u_px > 0.0:
        p_dt = str(r["posted_date"] or "")[:10]
        r_id = int(r["id"]) if ("id" in r if isinstance(r, dict) else "id" in r.keys()) else 0
        st["last_trade_price"] = float(u_px)
        st["last_trade_date"] = p_dt
        st["last_trade_tx_id"] = r_id
        is_synthetic_opening = tx_t == TX_TYPE_SHARES_IN and row_cat == "opening"
        if not is_synthetic_opening:
            st["last_non_opening_trade_price"] = float(u_px)
            st["last_non_opening_trade_date"] = p_dt
            st["last_non_opening_trade_tx_id"] = r_id

    if sh_d > 0.0:
        basis_add = compute_share_acquisition_cost_basis(
            tx_type=tx_t,
            shares_delta=sh_d,
            price_per_share=float(r["price_per_share"] or 0.0),
            cost_basis_delta=float(r["cost_basis_delta"] or 0.0),
            amount=float(r["amount"] or 0.0),
            fee=float(r["fee"] or 0.0),
        )
        if st["shares"] < 0.0:
            st["shares"] += sh_d
            if st["shares"] > 1e-9:
                st["cost_basis"] = max(0.0, (st["shares"] / sh_d) * max(0.0, basis_add))
            else:
                st["cost_basis"] = 0.0
        else:
            st["shares"] += sh_d
            st["cost_basis"] = max(0.0, st["cost_basis"] + basis_add)
    elif sh_d < 0.0:
        basis_override = float(r["cost_basis_delta"] or 0.0)
        if tx_t == TX_TYPE_SHARES_OUT and basis_override != 0.0:
            st["cost_basis"] = max(0.0, st["cost_basis"] + basis_override)
        else:
            prev_sh = st["shares"]
            if prev_sh > 1e-9:
                relief_ratio = min(1.0, abs(sh_d) / prev_sh)
                st["cost_basis"] = max(0.0, st["cost_basis"] * (1.0 - relief_ratio))
        st["shares"] += sh_d
        if st["shares"] <= 1e-9:
            st["cost_basis"] = 0.0
    else:
        basis_override = float(r["cost_basis_delta"] or 0.0)
        if basis_override != 0.0 and st["shares"] > 1e-9:
            st["cost_basis"] = max(0.0, st["cost_basis"] + basis_override)


def compute_account_ledgers(
    db_path: Optional[Union[str, Path]] = None,
    as_of_date: Optional[str] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
    skip_market_seed: bool = False,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Scans `transactions` in strict chronological `(posted_date ASC, id ASC)` order per account to
    deterministically compute:
      - `running_cash_by_tx_id`: Running cash balance after each register entry across all active rows
        (including future-dated upcoming rows `posted_date > today_iso`)
      - Today-scoped (`posted_date <= today_iso`) per-account `cash_balance`, `invested_value`,
        `total_balance`, and derived security `positions` (using Average Cost basis relief)
      - Full-register ending & upcoming fields per account (`upcoming_transaction_count`,
        `upcoming_cash_delta`, `ending_cash_balance`, `ending_invested_value`, `ending_total_balance`,
        `next_upcoming_date`)
      - Cross-account `positions` list marked to latest empirical EOD prices (falling back to
        the security's most recent `<= today_iso` register trade price when `market_prices` has no rows,
        or future trade price only when zero `<= today_iso` trade rows exist)
    Rows with `reconcile_status == 'superseded'` have `$0.00` and `0` share impact.
    """
    explicit_as_of = as_of_date is not None and bool(str(as_of_date).strip())
    eff_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    display_info = get_nyse_display_session_info(eff_now) if not explicit_as_of else None

    with (
        nullcontext(conn)
        if conn is not None
        else get_db_connection(db_path=db_path, write=False)
    ) as active_conn:
        user_tz = get_active_user_timezone(conn=active_conn)
        acct_rows = active_conn.execute("SELECT * FROM accounts ORDER BY id ASC").fetchall()
        tx_rows = active_conn.execute(
            "SELECT * FROM transactions ORDER BY account_id ASC, posted_date ASC, id ASC"
        ).fetchall()
        capex_rows = active_conn.execute(
            "SELECT * FROM capex_items ORDER BY start_year ASC, target_date ASC, id ASC"
        ).fetchall()

    if explicit_as_of:
        today_iso = str(validate_iso_date(str(as_of_date).strip()[:10], "as_of_date"))
        expected_eod_iso = today_iso
    else:
        today_iso = user_today(user_tz, eff_now).isoformat()
        expected_eod_iso = get_latest_settled_trading_date(eff_now).isoformat()

    accounts_raw = [hydrate_account_row(r) for r in acct_rows]
    acct_by_id = {int(a["id"]): a for a in accounts_raw}

    tx_by_acct: Dict[int, List[sqlite3.Row]] = {int(a["id"]): [] for a in accounts_raw}
    upcoming_tx_rows: List[sqlite3.Row] = []
    for r in tx_rows:
        aid = int(r["account_id"])
        if aid in tx_by_acct:
            tx_by_acct[aid].append(r)
            rec_st = str(r["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
            if rec_st != RECONCILE_STATUS_SUPERSEDED:
                dt_iso = str(r["posted_date"])[:10]
                if dt_iso > today_iso:
                    upcoming_tx_rows.append(r)

    running_cash_by_tx_id: Dict[int, float] = {}
    cash_today_by_acct: Dict[int, float] = {}
    ending_cash_by_acct: Dict[int, float] = {}
    active_cnt_by_acct: Dict[int, int] = {}
    unreconciled_dl_cnt_by_acct: Dict[int, int] = {}
    upcoming_cnt_by_acct: Dict[int, int] = {}
    next_upcoming_by_acct: Dict[int, Optional[str]] = {}
    superseded_cnt_by_acct: Dict[int, int] = {}
    pos_state_today_by_acct: Dict[int, Dict[str, Dict[str, Any]]] = {}
    pos_state_all_by_acct: Dict[int, Dict[str, Dict[str, Any]]] = {}
    open_tickers: Set[str] = set()

    for acct in accounts_raw:
        aid = int(acct["id"])
        rows_for_acct = tx_by_acct.get(aid, [])
        running_cash_all = 0.0
        cash_today = 0.0
        active_cnt = 0
        unreconciled_dl_cnt = 0
        upcoming_cnt = 0
        next_upcoming_dt: Optional[str] = None
        superseded_cnt = 0
        pos_state_today: Dict[str, Dict[str, Any]] = {}
        pos_state_all: Dict[str, Dict[str, Any]] = {}

        for r in rows_for_acct:
            tx_id = int(r["id"])
            rec_status = str(r["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
            if rec_status == RECONCILE_STATUS_SUPERSEDED:
                superseded_cnt += 1
                running_cash_by_tx_id[tx_id] = round(running_cash_all, 2)
                continue

            active_cnt += 1
            if str(r["entry_source"] or "").strip().lower() == "downloaded" and int(r["reconciled"] or 0) == 0:
                unreconciled_dl_cnt += 1
            row_dt_iso = str(r["posted_date"])[:10]
            amt = float(r["amount"])
            running_cash_all += amt
            running_cash_by_tx_id[tx_id] = round(running_cash_all, 2)
            apply_register_share_row_to_pos_state(pos_state_all, r)

            if row_dt_iso <= today_iso:
                cash_today += amt
                apply_register_share_row_to_pos_state(pos_state_today, r)
            else:
                upcoming_cnt += 1
                if next_upcoming_dt is None or row_dt_iso < next_upcoming_dt:
                    next_upcoming_dt = row_dt_iso

        cash_today_by_acct[aid] = round(cash_today, 2)
        ending_cash_by_acct[aid] = round(running_cash_all, 2)
        active_cnt_by_acct[aid] = active_cnt
        unreconciled_dl_cnt_by_acct[aid] = unreconciled_dl_cnt
        upcoming_cnt_by_acct[aid] = upcoming_cnt
        next_upcoming_by_acct[aid] = next_upcoming_dt
        superseded_cnt_by_acct[aid] = superseded_cnt
        pos_state_today_by_acct[aid] = pos_state_today
        pos_state_all_by_acct[aid] = pos_state_all
        for st_map in (pos_state_today, pos_state_all):
            for sym, st in st_map.items():
                if abs(float(st["shares"])) > 1e-6:
                    open_tickers.add(sym)

    prices_info = (
        get_latest_and_prev_ticker_prices(
            tickers=sorted(open_tickers),
            db_path=db_path,
            conn=conn,
            as_of_date=today_iso if explicit_as_of else None,
            include_intraday=not explicit_as_of,
            now_utc=eff_now,
        )
        if open_tickers
        else {}
    )
    missing_tickers = [sym for sym in sorted(open_tickers) if sym not in prices_info]
    if missing_tickers and not (skip_market_seed or conn is not None):
        if seed_offline_market_data_if_available(db_path=db_path, extra_tickers=missing_tickers):
            prices_info = get_latest_and_prev_ticker_prices(
                tickers=sorted(open_tickers),
                db_path=db_path,
                conn=conn,
                as_of_date=today_iso if explicit_as_of else None,
                include_intraday=not explicit_as_of,
                now_utc=eff_now,
            )

    with (
        nullcontext(conn)
        if conn is not None
        else get_db_connection(db_path=db_path, write=False)
    ) as sp_conn:
        split_ctx_all = build_split_valuation_context(sp_conn, tx_rows, sorted(open_tickers))

    # Cross-account split-scaled trade price fallbacks (`MF-04`, `MF-06`)
    cross_non_open_today: Dict[str, Tuple[str, int, float]] = {}
    cross_any_today: Dict[str, Tuple[str, int, float]] = {}
    cross_any_all: Dict[str, Tuple[str, int, float]] = {}
    for st_map_t in pos_state_today_by_acct.values():
        for sym_k, st_v in st_map_t.items():
            px_no = float(st_v.get("last_non_opening_trade_price") or 0.0)
            if px_no > 0.0:
                k_no = (str(st_v.get("last_non_opening_trade_date") or ""), int(st_v.get("last_non_opening_trade_tx_id") or 0))
                prev_no = cross_non_open_today.get(sym_k)
                if prev_no is None or k_no >= (prev_no[0], prev_no[1]):
                    cross_non_open_today[sym_k] = (k_no[0], k_no[1], px_no)
            px_any = float(st_v.get("last_trade_price") or 0.0)
            if px_any > 0.0:
                k_any = (str(st_v.get("last_trade_date") or ""), int(st_v.get("last_trade_tx_id") or 0))
                prev_any = cross_any_today.get(sym_k)
                if prev_any is None or k_any >= (prev_any[0], prev_any[1]):
                    cross_any_today[sym_k] = (k_any[0], k_any[1], px_any)
    for st_map_a in pos_state_all_by_acct.values():
        for sym_k, st_v in st_map_a.items():
            px_all_v = float(st_v.get("last_trade_price") or 0.0)
            if px_all_v > 0.0:
                k_all = (str(st_v.get("last_trade_date") or ""), int(st_v.get("last_trade_tx_id") or 0))
                prev_all_v = cross_any_all.get(sym_k)
                if prev_all_v is None or k_all >= (prev_all_v[0], prev_all_v[1]):
                    cross_any_all[sym_k] = (k_all[0], k_all[1], px_all_v)

    def _resolve_pos_price_data(
        aid_p: int,
        sym: str,
        st_scope: Mapping[str, Any],
        shares_cutoff_iso: str,
    ) -> Tuple[float, float, str, Optional[str], str]:
        """
        Resolves `(live_price, prev_close, as_of_date, prev_date, price_source)` already scaled
        to `st_scope`'s share basis (`MF-04`, `MF-06`).
        """
        no_px = float(st_scope.get("last_non_opening_trade_price") or 0.0)
        no_dt = str(st_scope.get("last_non_opening_trade_date") or "")[:10]
        if no_px <= 0.0 and shares_cutoff_iso == today_iso and sym in cross_non_open_today:
            no_dt, _, no_px = cross_non_open_today[sym]

        if sym in prices_info:
            p_info = prices_info[sym]
            p_as_of = str(p_info.get("as_of_date") or "")[:10]
            if no_px > 0.0 and no_dt > p_as_of:
                return no_px, no_px, no_dt, None, "register_trade"
            p_src_mp = str(p_info.get("price_source") or "eod")
            p_prev_dt_mp = p_info.get("prev_date")
            from_mp = p_src_mp in ("eod", "spot", "archive_spot")
            lp = scale_quote_for_register_splits(
                split_ctx_all,
                aid_p,
                sym,
                float(p_info["last_price"]),
                p_as_of or shares_cutoff_iso,
                shares_cutoff_iso,
                from_market_prices=from_mp,
            )
            pc = scale_quote_for_register_splits(
                split_ctx_all,
                aid_p,
                sym,
                float(p_info["prev_close"]),
                str(p_prev_dt_mp or p_as_of or shares_cutoff_iso)[:10],
                shares_cutoff_iso,
                from_market_prices=from_mp,
            )
            return lp, pc, p_as_of, p_prev_dt_mp, p_src_mp

        own_px = float(st_scope.get("last_trade_price") or 0.0)
        own_dt = str(st_scope.get("last_trade_date") or "")[:10]
        if own_px > 0.0:
            return own_px, own_px, own_dt, None, "register_trade"
        if shares_cutoff_iso == today_iso and sym in cross_any_today:
            fb_dt, _, fb_px = cross_any_today[sym]
            return fb_px, fb_px, fb_dt, None, "register_trade"
        if sym in cross_any_all:
            fb_dt_all, _, fb_px_all = cross_any_all[sym]
            scaled_fb = scale_quote_for_register_splits(
                split_ctx_all,
                aid_p,
                sym,
                fb_px_all,
                "9999-12-31",
                shares_cutoff_iso,
                from_market_prices=False,
            )
            return scaled_fb, scaled_fb, fb_dt_all, None, "register_trade"
        raise ValueError(f"Missing empirical EOD price for register ticker '{sym}'.")

    enriched_accounts: List[Dict[str, Any]] = []
    all_positions: List[Dict[str, Any]] = []

    for acct in accounts_raw:
        aid = int(acct["id"])
        pos_state_today = pos_state_today_by_acct[aid]
        pos_state_all = pos_state_all_by_acct[aid]
        acct_positions: List[Dict[str, Any]] = []
        today_live_price_by_sym: Dict[str, float] = {}
        invested_val = 0.0
        for sym in sorted(pos_state_today.keys()):
            st = pos_state_today[sym]
            net_sh = float(st["shares"])
            if abs(net_sh) <= 1e-6:
                continue
            live_price, prev_close, p_as_of, p_prev_dt, p_src = _resolve_pos_price_data(
                aid, sym, st, today_iso
            )
            today_live_price_by_sym[sym] = live_price
            mkt_val = net_sh * live_price
            basis_tot = max(0.0, float(st["cost_basis"])) if net_sh > 0 else 0.0
            avg_cost = (basis_tot / net_sh) if net_sh > 0 else 0.0
            unrealized = mkt_val - basis_tot
            unrealized_pct = (unrealized / basis_tot) * 100.0 if basis_tot > 1e-9 else 0.0
            if display_info is not None and display_info["is_open_or_settling"]:
                has_valid_day_change = (
                    p_src in ("intraday_live", "eod")
                    and p_prev_dt is not None
                    and p_as_of >= str(display_info["active_display_session_iso"])
                )
            else:
                has_valid_day_change = (
                    p_src == "eod" and p_prev_dt is not None and p_as_of >= expected_eod_iso
                )
            if has_valid_day_change:
                day_change_dollars: Optional[float] = round((live_price - prev_close) * net_sh, 2)
                day_change_pct: Optional[float] = (
                    round(((live_price - prev_close) / prev_close) * 100.0, 2)
                    if prev_close > 1e-9
                    else 0.0
                )
            else:
                day_change_dollars = None
                day_change_pct = None
            invested_val += mkt_val

            pos_obj = {
                "account_id": aid,
                "account_name": acct["name"],
                "account_type": acct["account_type"],
                "owner": acct.get("owner", ACCOUNT_OWNER_PERSON_1),
                "is_inherited": bool(acct.get("is_inherited", False)),
                "is_closed": bool(acct.get("is_closed", False)),
                "portfolio_id": acct.get("portfolio_id"),
                "ticker": sym,
                "asset_class": st["asset_class"],
                "shares": round(net_sh, 6),
                "avg_cost_per_share": round(avg_cost, 4),
                "cost_basis_total": round(basis_tot, 2),
                "live_price": round(live_price, 2),
                "prev_close": round(prev_close, 2),
                "price_as_of_date": p_as_of,
                "price_source": p_src,
                "day_change_dollars": day_change_dollars,
                "day_change_pct": day_change_pct,
                "market_value": round(mkt_val, 2),
                "unrealized_gain": round(unrealized, 2),
                "unrealized_gain_pct": round(unrealized_pct, 2),
            }
            acct_positions.append(pos_obj)
            all_positions.append(pos_obj)

        ending_invested_val = 0.0
        for sym in sorted(pos_state_all.keys()):
            st_all = pos_state_all[sym]
            net_sh_all = float(st_all["shares"])
            if abs(net_sh_all) <= 1e-6:
                continue
            if sym in today_live_price_by_sym:
                px_all = scale_quote_for_register_splits(
                    split_ctx_all,
                    aid,
                    sym,
                    today_live_price_by_sym[sym],
                    today_iso,
                    "9999-12-31",
                    from_market_prices=False,
                )
            else:
                px_all, _, _, _, _ = _resolve_pos_price_data(
                    aid, sym, st_all, "9999-12-31"
                )
            ending_invested_val += net_sh_all * px_all

        cash_bal_acct = cash_today_by_acct[aid]
        inv_val_acct = round(invested_val, 2)
        ending_cash_acct = ending_cash_by_acct[aid]
        ending_inv_acct = round(ending_invested_val, 2)
        enriched_accounts.append(
            {
                **acct,
                "transaction_count": active_cnt_by_acct.get(aid, 0),
                "unreconciled_download_count": unreconciled_dl_cnt_by_acct.get(aid, 0),
                "superseded_transaction_count": superseded_cnt_by_acct.get(aid, 0),
                "upcoming_transaction_count": upcoming_cnt_by_acct.get(aid, 0),
                "upcoming_cash_delta": round(ending_cash_acct - cash_bal_acct, 2),
                "cash_balance": cash_bal_acct,
                "invested_value": inv_val_acct,
                "total_balance": round(cash_bal_acct + inv_val_acct, 2),
                "ending_cash_balance": ending_cash_acct,
                "ending_invested_value": ending_inv_acct,
                "ending_total_balance": round(ending_cash_acct + ending_inv_acct, 2),
                "next_upcoming_date": next_upcoming_by_acct.get(aid),
                "positions": acct_positions,
            }
        )

    raw_capex_items = [
        {**dict(r), DecumulationKeys.IS_RETIRED: bool(r[DecumulationKeys.IS_RETIRED])}
        for r in capex_rows
    ]
    sf_telemetry = compute_capex_sinking_fund_telemetry(
        capex_items=raw_capex_items,
        accounts=enriched_accounts,
        as_of_date=today_iso,
    )
    sf_by_acct = sf_telemetry["by_account_id"]
    enriched_accounts = [{**a, **sf_by_acct[int(a["id"])]} for a in enriched_accounts]

    return {
        "as_of_date": today_iso,
        "accounts": enriched_accounts,
        "accounts_by_id": {int(a["id"]): a for a in enriched_accounts},
        "positions": all_positions,
        "running_cash_by_tx_id": running_cash_by_tx_id,
        "acct_names_by_id": {aid: a["name"] for aid, a in acct_by_id.items()},
        "upcoming_tx_rows": upcoming_tx_rows,
        "capex_sinking_fund": sf_telemetry,
    }


# ---------------------------------------------------------------------------
# Accounts CRUD
# ---------------------------------------------------------------------------
def list_accounts(
    db_path: Optional[Union[str, Path]] = None,
    *,
    ledger: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Returns all accounts enriched with live register `cash_balance`, `invested_value`, `total_balance`, and isolated `positions`."""
    resolved_ledger = ledger if ledger is not None else compute_account_ledgers(db_path=db_path)
    return [
        {**a, "positions": [dict(p) for p in a["positions"]]}
        for a in resolved_ledger["accounts"]
    ]


def record_account_download_metadata(
    account_id: int,
    download_start: Optional[str] = None,
    download_end: Optional[str] = None,
    ledger_balance: Optional[float] = None,
    ledger_as_of: Optional[str] = None,
    clear_ledger_balance_when_none: bool = True,
    download_positions: Optional[List[Dict[str, Any]]] = None,
    clear_positions_when_none: bool = True,
    bump_revision: bool = True,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
) -> bool:
    """
    Atomically records downloaded statement window (`last_download_start..last_download_end`),
    optional statement `<LEDGERBAL>` (`last_download_ledger_bal` + `last_download_as_of`),
    and optional `<INVPOS><UNITS>` holdings (`last_download_positions_json`) on an account.
    Returns `True` if any metadata column changed, else `False`.
    """
    norm_start = str(download_start or "").strip()[:10]
    norm_end = str(download_end or "").strip()[:10]
    norm_as_of = str(ledger_as_of or "").strip()[:10]
    for iso_candidate in (norm_start, norm_end, norm_as_of):
        if iso_candidate:
            datetime.strptime(iso_candidate, "%Y-%m-%d")

    now = utc_now_iso()
    with (
        nullcontext(conn)
        if conn is not None
        else get_db_connection(db_path=db_path, write=True)
    ) as active_conn:
        row = active_conn.execute(
            """
            SELECT id, version, last_download_start, last_download_end,
                   last_download_ledger_bal, last_download_as_of, last_download_positions_json
            FROM accounts
            WHERE id = ?
            """,
            (int(account_id),),
        ).fetchone()
        if not row:
            raise ValueError(f"Account id={account_id} not found.")
        if expected_version is not None and int(row["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on account {account_id}: expected {expected_version}, found {row['version']}"
            )

        existing_stmt_date = str(
            row["last_download_as_of"] or row["last_download_end"] or ""
        ).strip()[:10]
        incoming_as_of = norm_as_of or norm_end
        is_newer_or_equal_stmt = (
            not existing_stmt_date
            or not incoming_as_of
            or incoming_as_of >= existing_stmt_date
        )

        updates: Dict[str, Any] = {}
        if is_newer_or_equal_stmt:
            if norm_start and str(row["last_download_start"] or "") != norm_start:
                updates["last_download_start"] = norm_start
            if norm_end and str(row["last_download_end"] or "") != norm_end:
                updates["last_download_end"] = norm_end
            if ledger_balance is not None:
                rounded_bal = round(float(ledger_balance), 2)
                target_as_of = norm_as_of or norm_end
                curr_bal = row["last_download_ledger_bal"]
                if curr_bal is None or round(float(curr_bal), 2) != rounded_bal:
                    updates["last_download_ledger_bal"] = rounded_bal
                if str(row["last_download_as_of"] or "") != target_as_of:
                    updates["last_download_as_of"] = target_as_of
            elif clear_ledger_balance_when_none:
                if row["last_download_ledger_bal"] is not None:
                    updates["last_download_ledger_bal"] = None
                if str(row["last_download_as_of"] or "") != "":
                    updates["last_download_as_of"] = ""

            curr_pos_json = str(row["last_download_positions_json"] or "[]")
            if download_positions is not None:
                target_pos_json = normalize_download_positions_json(download_positions, strict=False)
                if curr_pos_json != target_pos_json:
                    updates["last_download_positions_json"] = target_pos_json
            elif clear_positions_when_none:
                if curr_pos_json != "[]":
                    updates["last_download_positions_json"] = "[]"

        if updates:
            updates["updated_at"] = now
            set_clauses = [f"{col} = ?" for col in updates.keys()] + ["version = version + 1"]
            set_sql = ", ".join(set_clauses)
            active_conn.execute(
                f"UPDATE accounts SET {set_sql} WHERE id = ?",
                [*updates.values(), int(account_id)],
            )
            if bump_revision:
                bump_state_revision("record_download_metadata", conn=active_conn)
            return True
        return False


def get_account_csv_mapping(
    account_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, str]:
    with get_db_connection(db_path=db_path, write=False) as conn:
        row = conn.execute(
            "SELECT csv_column_mapping_json FROM accounts WHERE id = ?",
            (account_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Account id={account_id} not found.")
        try:
            return _clean_csv_mapping_dict(
                json.loads(row["csv_column_mapping_json"] or "{}"),
                stringify_values=True,
                strip_whitespace=False,
            )
        except Exception:
            return {}


def save_account_csv_mapping(
    account_id: int,
    mapping: Dict[str, Any],
    bump_revision: bool = True,
    db_path: Optional[Union[str, Path]] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Any]:
    clean_map = _clean_csv_mapping_dict(
        mapping or {}, stringify_values=True, strip_whitespace=True
    )
    return update_account(
        account_id=account_id,
        updates={"csv_column_mapping_json": json.dumps(clean_map)},
        bump_revision=bump_revision,
        db_path=db_path,
        conn=conn,
    )


def _resolve_account_portfolio_id(
    conn: sqlite3.Connection,
    account_type: str,
    raw_portfolio_id: Any,
) -> Optional[str]:
    clean_pid = (
        str(raw_portfolio_id).strip()
        if raw_portfolio_id is not None and str(raw_portfolio_id).strip()
        else None
    )
    if account_type in INVESTMENT_ACCOUNT_TYPES:
        if clean_pid is None:
            clean_pid = PRIMARY_PORTFOLIO_ID
        row = conn.execute("SELECT id FROM portfolios WHERE id = ?", (clean_pid,)).fetchone()
        if not row:
            raise ValueError(f"Portfolio '{clean_pid}' not found.")
        return clean_pid
    if clean_pid is not None:
        raise ValueError(
            f"Account type '{account_type}' cannot be assigned to a portfolio; "
            f"only investment accounts ({sorted(INVESTMENT_ACCOUNT_TYPES)}) support portfolio_id."
        )
    return None


def _normalize_account_type_scoped_flag(
    raw_flag: Any,
    *,
    field_label: str,
    is_eligible: bool,
    strict_bool_or_int01: bool = False,
) -> int:
    if raw_flag is None:
        return 0
    if strict_bool_or_int01:
        if isinstance(raw_flag, bool):
            flag_bool = raw_flag
        elif isinstance(raw_flag, int) and raw_flag in (0, 1):
            flag_bool = bool(raw_flag)
        else:
            raise ValueError(f"{field_label} must be a boolean (or 0/1 integer).")
    else:
        flag_bool = bool(raw_flag)
    return 1 if (flag_bool and is_eligible) else 0


def normalize_employer_plan_flag(
    account_type: str,
    is_inherited: bool,
    raw_flag: Any,
    *,
    strict_bool_or_int01: bool = False,
) -> int:
    norm_type = str(account_type or "").strip().lower()
    return _normalize_account_type_scoped_flag(
        raw_flag,
        field_label="is_employer_plan",
        is_eligible=(norm_type in INHERITABLE_ACCOUNT_TYPES and not bool(is_inherited)),
        strict_bool_or_int01=strict_bool_or_int01,
    )


def normalize_deductible_mortgage_flag(
    account_type: str,
    raw_flag: Any,
    *,
    strict_bool_or_int01: bool = False,
) -> int:
    norm_type = str(account_type or "").strip().lower()
    return _normalize_account_type_scoped_flag(
        raw_flag,
        field_label="is_deductible_mortgage",
        is_eligible=(norm_type == ACCOUNT_TYPE_LOAN),
        strict_bool_or_int01=strict_bool_or_int01,
    )


def normalize_simplefin_account_id(raw_id: Any) -> Optional[str]:
    if raw_id is None:
        return None
    if not isinstance(raw_id, str):
        raise ValueError("simplefin_account_id must be a string or null.")
    clean = raw_id.strip()
    if len(clean) > 128:
        raise ValueError("simplefin_account_id must be 128 characters or fewer.")
    return clean if clean else None


def create_account(
    name: str,
    account_type: str,
    institution: str = "",
    apy_yield: float = 0.0,
    notes: str = "",
    owner: str = ACCOUNT_OWNER_PERSON_1,
    is_closed: bool = False,
    portfolio_id: Optional[str] = None,
    csv_column_mapping: Optional[Dict[str, Any]] = None,
    is_employer_plan: bool = False,
    is_deductible_mortgage: bool = False,
    simplefin_account_id: Optional[str] = None,
    is_inherited: bool = False,
    inherited_rule: str = BENEFICIARY_RULE_NONE,
    inherited_final_year: Optional[int] = None,
    inherited_death_year: Optional[int] = None,
    inherited_recalc_spouse: bool = False,
    inherited_initial_divisor: Optional[float] = None,
    bump_revision: bool = True,
    db_path: Optional[Union[str, Path]] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Any]:
    norm_type = account_type.strip().lower()
    if norm_type not in VALID_ACCOUNT_TYPES:
        raise ValueError(f"Invalid account_type '{account_type}'. Must be one of {sorted(VALID_ACCOUNT_TYPES)}")
    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        raise ValueError("Account name cannot be empty.")
    if len(clean_name) > 200:
        raise ValueError("Account name must be at most 200 characters.")
    norm_owner = validate_account_owner(owner, norm_type)
    inh_fields = validate_inherited_account_fields(
        account_type=norm_type,
        is_inherited=is_inherited,
        inherited_rule=inherited_rule,
        inherited_final_year=inherited_final_year,
        inherited_death_year=inherited_death_year,
        inherited_recalc_spouse=inherited_recalc_spouse,
        inherited_initial_divisor=inherited_initial_divisor,
    )
    emp_plan_int = normalize_employer_plan_flag(
        norm_type,
        bool(inh_fields["is_inherited"]),
        is_employer_plan,
        strict_bool_or_int01=True,
    )
    ded_mort_int = normalize_deductible_mortgage_flag(
        norm_type,
        is_deductible_mortgage,
        strict_bool_or_int01=True,
    )
    norm_sfin_aid = normalize_simplefin_account_id(simplefin_account_id)
    norm_apy = validate_apy_yield_decimal(apy_yield, "apy_yield")
    closed_int = 1 if bool(is_closed) else 0
    map_json = json.dumps(csv_column_mapping or {})
    now = utc_now_iso()
    with (
        nullcontext(conn)
        if conn is not None
        else get_db_connection(db_path=db_path, write=True)
    ) as active_conn:
        resolved_pid = _resolve_account_portfolio_id(active_conn, norm_type, portfolio_id)
        cur = active_conn.execute(
            """
            INSERT INTO accounts (
                name, account_type, owner, is_closed, portfolio_id, institution, apy_yield, notes,
                csv_column_mapping_json, is_employer_plan, is_deductible_mortgage, simplefin_account_id,
                is_inherited, inherited_rule, inherited_final_year,
                inherited_death_year, inherited_recalc_spouse, inherited_initial_divisor,
                version, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                name.strip(),
                norm_type,
                norm_owner,
                closed_int,
                resolved_pid,
                institution.strip(),
                norm_apy,
                notes.strip(),
                map_json,
                emp_plan_int,
                ded_mort_int,
                norm_sfin_aid,
                inh_fields["is_inherited"],
                inh_fields["inherited_rule"],
                inh_fields["inherited_final_year"],
                inh_fields["inherited_death_year"],
                inh_fields["inherited_recalc_spouse"],
                inh_fields["inherited_initial_divisor"],
                now,
            ),
        )
        acct_id = int(cur.lastrowid)
        if bump_revision:
            bump_state_revision("create_account", conn=active_conn)
        if conn is not None:
            row = active_conn.execute("SELECT * FROM accounts WHERE id = ?", (acct_id,)).fetchone()
            return {
                **hydrate_account_row(row),
                "transaction_count": 0,
                "unreconciled_download_count": 0,
                "superseded_transaction_count": 0,
                "upcoming_transaction_count": 0,
                "upcoming_cash_delta": 0.0,
                "cash_balance": 0.0,
                "invested_value": 0.0,
                "total_balance": 0.0,
                "ending_cash_balance": 0.0,
                "ending_invested_value": 0.0,
                "ending_total_balance": 0.0,
                "next_upcoming_date": None,
                "capex_item_count": 0,
                "capex_reserved_dollars": 0.0,
                "capex_daily_pace_dollars": 0.0,
                "capex_monthly_pace_dollars": 0.0,
                "capex_nearest_days_until_due": None,
                "due_capex_count": 0,
                "balance_after_capex": 0.0,
                "ending_balance_after_capex": 0.0,
                "positions": [],
            }
    return compute_account_ledgers(db_path=db_path)["accounts_by_id"][acct_id]


def update_account(
    account_id: int,
    updates: Dict[str, Any],
    expected_version: Optional[int] = None,
    bump_revision: bool = True,
    db_path: Optional[Union[str, Path]] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Any]:
    with (
        nullcontext(conn)
        if conn is not None
        else get_db_connection(db_path=db_path, write=True)
    ) as active_conn:
        curr = active_conn.execute("SELECT * FROM accounts WHERE id = ?", (account_id,)).fetchone()
        if not curr:
            raise ValueError(f"Account id={account_id} not found.")
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on account {account_id}: expected {expected_version}, found {curr['version']}"
            )
        normalized_updates = dict(updates)
        has_pid_update = "portfolio_id" in normalized_updates
        raw_pid_update = normalized_updates.pop("portfolio_id", None) if has_pid_update else None
        inh_keys = (
            "is_inherited",
            "inherited_rule",
            "inherited_final_year",
            "inherited_death_year",
            "inherited_recalc_spouse",
            "inherited_initial_divisor",
        )
        has_inh_update = any(k in normalized_updates for k in inh_keys)
        inh_updates = {k: normalized_updates.pop(k) for k in inh_keys if k in normalized_updates}
        has_emp_update = "is_employer_plan" in normalized_updates
        raw_emp_update = normalized_updates.pop("is_employer_plan", None) if has_emp_update else None
        has_mort_update = "is_deductible_mortgage" in normalized_updates
        raw_mort_update = (
            normalized_updates.pop("is_deductible_mortgage", None) if has_mort_update else None
        )
        has_sfin_update = "simplefin_account_id" in normalized_updates
        raw_sfin_update = normalized_updates.pop("simplefin_account_id", None) if has_sfin_update else None

        if "csv_column_mapping" in normalized_updates and normalized_updates["csv_column_mapping"] is not None:
            normalized_updates["csv_column_mapping_json"] = json.dumps(normalized_updates.pop("csv_column_mapping"))
        allowed = {
            "name",
            "account_type",
            "owner",
            "is_closed",
            "institution",
            "apy_yield",
            "notes",
            "csv_column_mapping_json",
        }
        if "name" in normalized_updates:
            raw_name = normalized_updates["name"]
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("Account name cannot be empty.")
            if len(raw_name.strip()) > 200:
                raise ValueError("Account name must be at most 200 characters.")
            normalized_updates["name"] = raw_name.strip()

        clean: Dict[str, Any] = {
            k: v for k, v in normalized_updates.items() if k in allowed and v is not None
        }
        eff_type = str(clean.get("account_type", curr["account_type"])).strip().lower()
        if eff_type not in VALID_ACCOUNT_TYPES:
            raise ValueError(f"Invalid account_type '{eff_type}'.")
        if "account_type" in clean:
            clean["account_type"] = eff_type

        eff_owner_raw = clean.get("owner", curr["owner"] if "owner" in curr.keys() else ACCOUNT_OWNER_PERSON_1)
        if "owner" in clean:
            clean["owner"] = validate_account_owner(eff_owner_raw, eff_type)
        elif eff_type in INDIVIDUAL_ONLY_ACCOUNT_TYPES and str(eff_owner_raw).strip().lower() == ACCOUNT_OWNER_JOINT:
            clean["owner"] = ACCOUNT_OWNER_PERSON_1

        if "is_closed" in clean:
            clean["is_closed"] = 1 if bool(clean["is_closed"]) else 0
        if "apy_yield" in clean:
            clean["apy_yield"] = validate_apy_yield_decimal(clean["apy_yield"], "apy_yield")

        curr_pid = curr["portfolio_id"] if "portfolio_id" in curr.keys() else None
        if has_pid_update:
            clean["portfolio_id"] = _resolve_account_portfolio_id(active_conn, eff_type, raw_pid_update)
        else:
            if eff_type not in INVESTMENT_ACCOUNT_TYPES and curr_pid is not None:
                clean["portfolio_id"] = None
            elif eff_type in INVESTMENT_ACCOUNT_TYPES and (not curr_pid or not str(curr_pid).strip()):
                clean["portfolio_id"] = PRIMARY_PORTFOLIO_ID

        curr_is_inh = bool(curr["is_inherited"]) if "is_inherited" in curr.keys() else False
        if has_inh_update or (curr_is_inh and "account_type" in clean):
            if "is_inherited" in inh_updates:
                eff_is_inh = bool(inh_updates["is_inherited"])
            elif eff_type not in INHERITABLE_ACCOUNT_TYPES:
                eff_is_inh = False
            else:
                eff_is_inh = curr_is_inh

            if not eff_is_inh:
                validated_inh = validate_inherited_account_fields(eff_type, False)
            else:
                eff_rule = (
                    inh_updates["inherited_rule"]
                    if "inherited_rule" in inh_updates and inh_updates["inherited_rule"] is not None
                    else (curr["inherited_rule"] if "inherited_rule" in curr.keys() else BENEFICIARY_RULE_NONE)
                )
                eff_fy = (
                    inh_updates["inherited_final_year"]
                    if "inherited_final_year" in inh_updates
                    else (curr["inherited_final_year"] if "inherited_final_year" in curr.keys() else None)
                )
                eff_dy = (
                    inh_updates["inherited_death_year"]
                    if "inherited_death_year" in inh_updates
                    else (curr["inherited_death_year"] if "inherited_death_year" in curr.keys() else None)
                )
                eff_recalc = (
                    bool(inh_updates["inherited_recalc_spouse"])
                    if "inherited_recalc_spouse" in inh_updates and inh_updates["inherited_recalc_spouse"] is not None
                    else bool(curr["inherited_recalc_spouse"] if "inherited_recalc_spouse" in curr.keys() else 0)
                )
                eff_div = (
                    inh_updates["inherited_initial_divisor"]
                    if "inherited_initial_divisor" in inh_updates
                    else (curr["inherited_initial_divisor"] if "inherited_initial_divisor" in curr.keys() else None)
                )
                validated_inh = validate_inherited_account_fields(
                    account_type=eff_type,
                    is_inherited=True,
                    inherited_rule=eff_rule,
                    inherited_final_year=eff_fy,
                    inherited_death_year=eff_dy,
                    inherited_recalc_spouse=eff_recalc,
                    inherited_initial_divisor=eff_div,
                )
            clean.update(validated_inh)

        final_is_inh = bool(clean.get("is_inherited", curr_is_inh))
        curr_is_emp = bool(curr["is_employer_plan"]) if "is_employer_plan" in curr.keys() else False
        if has_emp_update or "account_type" in clean or "is_inherited" in clean:
            cand_emp = raw_emp_update if (has_emp_update and raw_emp_update is not None) else curr_is_emp
            clean["is_employer_plan"] = normalize_employer_plan_flag(
                eff_type,
                final_is_inh,
                cand_emp,
                strict_bool_or_int01=has_emp_update and raw_emp_update is not None,
            )
        curr_is_mort = (
            bool(curr["is_deductible_mortgage"])
            if "is_deductible_mortgage" in curr.keys()
            else False
        )
        if has_mort_update or "account_type" in clean:
            cand_mort = (
                raw_mort_update if (has_mort_update and raw_mort_update is not None) else curr_is_mort
            )
            clean["is_deductible_mortgage"] = normalize_deductible_mortgage_flag(
                eff_type,
                cand_mort,
                strict_bool_or_int01=has_mort_update and raw_mort_update is not None,
            )
        if has_sfin_update:
            clean["simplefin_account_id"] = normalize_simplefin_account_id(raw_sfin_update)

        if clean:
            now = utc_now_iso()
            clauses = [f"{k} = ?" for k in clean.keys()] + ["version = version + 1", "updated_at = ?"]
            params = list(clean.values()) + [now, account_id]
            active_conn.execute(f"UPDATE accounts SET {', '.join(clauses)} WHERE id = ?", params)
            final_is_closed = bool(clean.get("is_closed", curr["is_closed"]))
            if (
                final_is_closed
                or final_is_inh
                or eff_type not in ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES
            ):
                active_conn.execute(
                    """
                    UPDATE capex_items
                    SET funding_account_id = NULL, version = version + 1, updated_at = ?
                    WHERE funding_account_id = ?
                    """,
                    (now, account_id),
                )
            if bump_revision:
                bump_state_revision("update_account", conn=active_conn)
        if conn is not None:
            return compute_account_ledgers(
                db_path=db_path,
                conn=active_conn,
                skip_market_seed=True,
            )["accounts_by_id"][account_id]
    return compute_account_ledgers(db_path=db_path)["accounts_by_id"][account_id]


def _hydrate_portfolio_row(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["strategy_source"] = normalize_portfolio_strategy_source(
        d.get("strategy_source"), strict=False
    )
    d["is_primary"] = bool(d.get("is_primary", 0))
    d["sort_order"] = int(d.get("sort_order", 0))
    d["version"] = int(d.get("version", 1))
    return d


def _attach_portfolio_children(
    conn: sqlite3.Connection,
    portfolios: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not portfolios:
        return []
    sleeve_rows = conn.execute(
        "SELECT * FROM portfolio_sleeves ORDER BY sort_order ASC, id ASC"
    ).fetchall()
    sleeves_by_pid: Dict[str, List[Dict[str, Any]]] = {}
    for sr in sleeve_rows:
        sd = dict(sr)
        pid = str(sd.get("portfolio_id") or PRIMARY_PORTFOLIO_ID)
        sleeves_by_pid.setdefault(pid, []).append(sd)

    acct_rows = conn.execute(
        "SELECT id, portfolio_id FROM accounts "
        "WHERE portfolio_id IS NOT NULL AND COALESCE(is_closed, 0) = 0 "
        "ORDER BY id ASC"
    ).fetchall()
    accts_by_pid: Dict[str, List[int]] = {}
    for ar in acct_rows:
        pid = str(ar["portfolio_id"]).strip()
        if pid:
            accts_by_pid.setdefault(pid, []).append(int(ar["id"]))

    for p in portfolios:
        pid = str(p["id"])
        p["sleeves"] = sleeves_by_pid.get(pid, [])
        p["account_ids"] = accts_by_pid.get(pid, [])
    return portfolios


def list_portfolios(db_path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Returns all named tracked portfolios ordered primary-first, then `sort_order, name, id`."""
    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            "SELECT * FROM portfolios ORDER BY is_primary DESC, sort_order ASC, name ASC, id ASC"
        ).fetchall()
        portfolios = [_hydrate_portfolio_row(r) for r in rows]
        return _attach_portfolio_children(conn, portfolios)


def get_portfolio(
    portfolio_id: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
    """Returns a single portfolio dictionary (with `sleeves` and `account_ids`), or `None`."""
    clean_pid = str(portfolio_id or "").strip()
    if not clean_pid:
        return None
    with get_db_connection(db_path=db_path, write=False) as conn:
        row = conn.execute("SELECT * FROM portfolios WHERE id = ?", (clean_pid,)).fetchone()
        if not row:
            return None
        hydrated = _hydrate_portfolio_row(row)
        return _attach_portfolio_children(conn, [hydrated])[0]


def _validate_portfolio_account_ids(
    conn: sqlite3.Connection,
    account_ids: Optional[Sequence[int]],
) -> Optional[List[int]]:
    if account_ids is None:
        return None
    seen: Set[int] = set()
    clean_ids: List[int] = []
    for raw_id in account_ids:
        if isinstance(raw_id, bool) or not isinstance(raw_id, numbers.Integral):
            raise ValueError("Account IDs must be positive integers.")
        aid = int(raw_id)
        if aid <= 0:
            raise ValueError(f"Account id={aid} not found.")
        if aid not in seen:
            seen.add(aid)
            clean_ids.append(aid)
    if not clean_ids:
        return []

    by_id: Dict[int, sqlite3.Row] = {}
    for start in range(0, len(clean_ids), 500):
        chunk = clean_ids[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT id, name, account_type FROM accounts WHERE id IN ({placeholders})",
            chunk,
        ).fetchall()
        for row in rows:
            by_id[int(row["id"])] = row

    for aid in clean_ids:
        row = by_id.get(aid)
        if row is None:
            raise ValueError(f"Account id={aid} not found.")
        acct_type = str(row["account_type"] or "")
        if acct_type not in INVESTMENT_ACCOUNT_TYPES:
            raise ValueError(
                f"Account '{row['name']}' ({acct_type}) cannot be assigned to a portfolio; "
                f"only investment accounts ({sorted(INVESTMENT_ACCOUNT_TYPES)}) are eligible."
            )
    return clean_ids


def create_portfolio(
    name: str,
    clone_from_portfolio_id: Optional[str] = None,
    sort_order: Optional[int] = None,
    account_ids: Optional[Sequence[int]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Creates a new named tracked portfolio, optionally cloning sleeves and assigning investment accounts."""
    clean_name = normalize_display_text(name)
    if not clean_name:
        raise ValueError("Portfolio name cannot be empty.")
    if len(clean_name) > 80:
        raise ValueError("Portfolio name must be 80 characters or fewer.")

    clone_pid = (
        str(clone_from_portfolio_id).strip()
        if clone_from_portfolio_id is not None and str(clone_from_portfolio_id).strip()
        else None
    )

    now = utc_now_iso()
    pid = str(uuid.uuid4())
    with get_db_connection(db_path=db_path, write=True) as conn:
        dup = conn.execute(
            "SELECT id FROM portfolios WHERE EB_LOWER(TRIM(name)) = EB_LOWER(?)",
            (clean_name,),
        ).fetchone()
        if dup:
            raise ValueError(f"A portfolio named '{clean_name}' already exists.")

        cloned_strategy_source = ""
        if clone_pid is not None:
            src_row = conn.execute(
                "SELECT id, strategy_source FROM portfolios WHERE id = ?",
                (clone_pid,),
            ).fetchone()
            if not src_row:
                raise ValueError(f"Source portfolio '{clone_pid}' for cloning not found.")
            cloned_strategy_source = normalize_portfolio_strategy_source(
                src_row["strategy_source"], strict=False
            )
            if cloned_strategy_source.startswith("saved:"):
                ref_ss_id = cloned_strategy_source[len("saved:") :]
                if not conn.execute(
                    "SELECT 1 FROM saved_strategies WHERE id = ?", (ref_ss_id,)
                ).fetchone():
                    cloned_strategy_source = ""

        if sort_order is None:
            max_row = conn.execute("SELECT COALESCE(MAX(sort_order), 0) AS mx FROM portfolios").fetchone()
            eff_sort = int(max_row["mx"]) + 1 if max_row else 1
        else:
            eff_sort = int(sort_order)
            if eff_sort < 0:
                raise ValueError("sort_order must be non-negative.")

        clean_account_ids = _validate_portfolio_account_ids(conn, account_ids)

        conn.execute(
            """
            INSERT INTO portfolios (id, name, strategy_source, is_primary, sort_order, version, created_at, updated_at)
            VALUES (?, ?, ?, 0, ?, 1, ?, ?)
            """,
            (pid, clean_name, cloned_strategy_source, eff_sort, now, now),
        )

        if clone_pid is not None:
            src_sleeves = conn.execute(
                """
                SELECT ticker, target_weight_pct, trend_rule, defensive_ticker, sort_order
                FROM portfolio_sleeves
                WHERE portfolio_id = ?
                ORDER BY sort_order ASC, id ASC
                """,
                (clone_pid,),
            ).fetchall()
            if src_sleeves:
                conn.executemany(
                    """
                    INSERT INTO portfolio_sleeves (
                        portfolio_id, ticker, target_weight_pct, trend_rule, defensive_ticker,
                        sort_order, version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    [
                        (
                            pid,
                            s["ticker"],
                            float(s["target_weight_pct"]),
                            s["trend_rule"],
                            s["defensive_ticker"],
                            int(s["sort_order"]),
                            now,
                        )
                        for s in src_sleeves
                    ],
                )

        if clean_account_ids:
            for start in range(0, len(clean_account_ids), 500):
                chunk = clean_account_ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(
                    f"""
                    UPDATE accounts
                    SET portfolio_id = ?, version = version + 1, updated_at = ?
                    WHERE id IN ({placeholders})
                      AND COALESCE(portfolio_id, '') != ?
                    """,
                    [pid, now, *chunk, pid],
                )

        bump_state_revision("create_portfolio", conn=conn)
        row = conn.execute("SELECT * FROM portfolios WHERE id = ?", (pid,)).fetchone()
        hydrated = _hydrate_portfolio_row(row)
        return _attach_portfolio_children(conn, [hydrated])[0]


def update_portfolio(
    portfolio_id: str,
    updates: Dict[str, Any],
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Updates a portfolio's `name`, `sort_order`, and/or assigned `account_ids` with optimistic concurrency enforcement."""
    pid = str(portfolio_id or "").strip()
    if not pid:
        raise LookupError("Portfolio id cannot be empty.")

    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT * FROM portfolios WHERE id = ?", (pid,)).fetchone()
        if not curr:
            raise LookupError(f"Portfolio '{pid}' not found.")
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on portfolio '{pid}': expected {expected_version}, found {curr['version']}"
            )

        clean_account_ids = (
            _validate_portfolio_account_ids(conn, updates["account_ids"])
            if "account_ids" in updates and updates["account_ids"] is not None
            else None
        )

        clean: Dict[str, Any] = {}
        if "name" in updates and updates["name"] is not None:
            clean_name = normalize_display_text(updates["name"])
            if not clean_name:
                raise ValueError("Portfolio name cannot be empty.")
            if len(clean_name) > 80:
                raise ValueError("Portfolio name must be 80 characters or fewer.")
            dup = conn.execute(
                "SELECT id FROM portfolios WHERE EB_LOWER(TRIM(name)) = EB_LOWER(?) AND id != ?",
                (clean_name, pid),
            ).fetchone()
            if dup:
                raise ValueError(f"A portfolio named '{clean_name}' already exists.")
            if clean_name != str(curr["name"] or ""):
                clean["name"] = clean_name

        if "sort_order" in updates and updates["sort_order"] is not None:
            so = int(updates["sort_order"])
            if so < 0:
                raise ValueError("sort_order must be non-negative.")
            if so != int(curr["sort_order"]):
                clean["sort_order"] = so

        now = utc_now_iso()
        accounts_changed = 0
        if clean_account_ids is not None:
            if pid == PRIMARY_PORTFOLIO_ID:
                for start in range(0, len(clean_account_ids), 500):
                    chunk = clean_account_ids[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cur = conn.execute(
                        f"""
                        UPDATE accounts
                        SET portfolio_id = ?, version = version + 1, updated_at = ?
                        WHERE id IN ({placeholders})
                          AND COALESCE(portfolio_id, '') != ?
                        """,
                        [PRIMARY_PORTFOLIO_ID, now, *chunk, PRIMARY_PORTFOLIO_ID],
                    )
                    accounts_changed += int(cur.rowcount or 0)
            else:
                target_set = set(clean_account_ids)
                for start in range(0, len(clean_account_ids), 500):
                    chunk = clean_account_ids[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cur = conn.execute(
                        f"""
                        UPDATE accounts
                        SET portfolio_id = ?, version = version + 1, updated_at = ?
                        WHERE id IN ({placeholders})
                          AND COALESCE(portfolio_id, '') != ?
                        """,
                        [pid, now, *chunk, pid],
                    )
                    accounts_changed += int(cur.rowcount or 0)
                existing_rows = conn.execute(
                    "SELECT id FROM accounts WHERE portfolio_id = ?",
                    (pid,),
                ).fetchall()
                to_detach = [int(r["id"]) for r in existing_rows if int(r["id"]) not in target_set]
                for start in range(0, len(to_detach), 500):
                    chunk = to_detach[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    cur = conn.execute(
                        f"""
                        UPDATE accounts
                        SET portfolio_id = ?, version = version + 1, updated_at = ?
                        WHERE id IN ({placeholders})
                          AND COALESCE(portfolio_id, '') = ?
                        """,
                        [PRIMARY_PORTFOLIO_ID, now, *chunk, pid],
                    )
                    accounts_changed += int(cur.rowcount or 0)

        if clean or accounts_changed > 0:
            clauses = [f"{k} = ?" for k in clean.keys()] + ["version = version + 1", "updated_at = ?"]
            params = list(clean.values()) + [now, pid]
            conn.execute(f"UPDATE portfolios SET {', '.join(clauses)} WHERE id = ?", params)
            bump_state_revision("update_portfolio", conn=conn)

        row = conn.execute("SELECT * FROM portfolios WHERE id = ?", (pid,)).fetchone()
        hydrated = _hydrate_portfolio_row(row)
        return _attach_portfolio_children(conn, [hydrated])[0]


def delete_portfolio(
    portfolio_id: str,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Deletes a secondary portfolio, reassigning its assigned investment accounts to `'primary'`
    and removing its target sleeves. Rejects deleting `'primary'` with `ValueError`.
    """
    pid = str(portfolio_id or "").strip()
    if pid == PRIMARY_PORTFOLIO_ID:
        raise ValueError("The primary portfolio cannot be deleted.")
    if not pid:
        return False

    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT * FROM portfolios WHERE id = ?", (pid,)).fetchone()
        if not curr:
            return False
        if int(curr["is_primary"] or 0) == 1:
            raise ValueError("The primary portfolio cannot be deleted.")
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on portfolio '{pid}': expected {expected_version}, found {curr['version']}"
            )

        now = utc_now_iso()
        conn.execute(
            """
            UPDATE accounts
            SET portfolio_id = ?, version = version + 1, updated_at = ?
            WHERE portfolio_id = ?
            """,
            (PRIMARY_PORTFOLIO_ID, now, pid),
        )
        conn.execute("DELETE FROM portfolio_sleeves WHERE portfolio_id = ?", (pid,))
        conn.execute("DELETE FROM portfolios WHERE id = ?", (pid,))
        bump_state_revision("delete_portfolio", conn=conn)
        return True


def list_portfolio_sleeves(
    portfolio_id: Optional[str] = PRIMARY_PORTFOLIO_ID,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Returns configured target portfolio sleeves ordered by `sort_order, id`."""
    with get_db_connection(db_path=db_path, write=False) as conn:
        if portfolio_id is None:
            rows = conn.execute(
                "SELECT * FROM portfolio_sleeves ORDER BY portfolio_id ASC, sort_order ASC, id ASC"
            ).fetchall()
        else:
            pid = str(portfolio_id).strip() or PRIMARY_PORTFOLIO_ID
            rows = conn.execute(
                "SELECT * FROM portfolio_sleeves WHERE portfolio_id = ? ORDER BY sort_order ASC, id ASC",
                (pid,),
            ).fetchall()
        return [dict(r) for r in rows]


def validate_and_normalize_sleeve_rows(
    sleeves: Sequence[Mapping[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
    *,
    verify_eod_prices: bool = True,
    context_label: str = "Target portfolio strategy",
) -> List[Dict[str, Any]]:
    """
    Canonical sleeve-set validator (`DRY-18`, `MF-38`) shared across `replace_portfolio_sleeves`,
    `create_saved_strategy`, and all `backup_io.py` import modes (`replace`, `replace_accounts`, `merge`):
      - Rejects empty sleeve lists, non-mapping rows, invalid tickers (`YAHOO_TICKER_SYNTAX_RE`),
        and duplicate `ticker` symbols within the same portfolio/strategy.
      - Enforces `0 < target_weight_pct <= 100`, `Σ target_weight_pct == 100.0% ± 0.105%`,
        `CASH` `trend_rule == 'none'`, `BIL -> 'none'`, and valid `defensive_ticker`.
    """
    if not isinstance(sleeves, Sequence) or isinstance(sleeves, (str, bytes)) or not sleeves:
        raise ValueError(f"{context_label} must contain at least one sleeve.")

    normalized_rows: List[Dict[str, Any]] = []
    seen_sleeve_keys: Set[Tuple[str, str, str]] = set()
    non_cash_syms: List[str] = []
    total_w = 0.0

    for idx, raw in enumerate(sleeves):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{context_label} sleeve {idx + 1} must be an object.")
        sym = str(raw.get("ticker") or "").strip().upper()
        if not sym or (sym != "CASH" and not YAHOO_TICKER_SYNTAX_RE.match(sym)):
            raise ValueError(
                f"{context_label} sleeve {idx + 1} has an invalid ticker symbol '{raw.get('ticker')}'."
            )

        raw_w = raw.get("target_weight_pct")
        if isinstance(raw_w, bool):
            raise ValueError(f"Sleeve {idx + 1} ({sym}) has an invalid target_weight_pct.")
        try:
            w = float(raw_w)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Sleeve {idx + 1} ({sym}) has an invalid target_weight_pct.") from exc
        if not math.isfinite(w) or w <= 0.0 or w > 100.0:
            raise ValueError(f"Sleeve {idx + 1} ({sym}) weight must be between 0% and 100%.")
        rule = normalize_trend_rule_value(raw.get("trend_rule", "none"))
        if sym == "CASH" and rule != "none":
            raise ValueError("A permanent CASH sleeve must use trend_rule='none'.")
        if sym == "BIL":
            rule = "none"
        def_sym = normalize_defensive_sweep_ticker(
            raw.get("defensive_ticker") or "CASH", strict=True
        )
        sleeve_key = (sym, rule, def_sym)
        if sleeve_key in seen_sleeve_keys:
            raise ValueError(
                f"{context_label} contains duplicate sleeve ticker '{sym}' with rule '{rule}'."
            )
        seen_sleeve_keys.add(sleeve_key)
        total_w += w
        if sym != "CASH":
            non_cash_syms.append(sym)
        if def_sym != "CASH":
            non_cash_syms.append(def_sym)
        normalized_rows.append(
            {
                "ticker": sym,
                "target_weight_pct": round(w, 4),
                "trend_rule": rule,
                "defensive_ticker": def_sym,
                "sort_order": idx,
            }
        )

    if abs(total_w - 100.0) > 0.105:
        raise ValueError(
            f"Target sleeve weights must sum to 100.0% (currently {total_w:.2f}%)."
        )

    if len(normalized_rows) == 1:
        normalized_rows[0]["target_weight_pct"] = 100.0
    else:
        prior_sum = sum(float(r["target_weight_pct"]) for r in normalized_rows[:-1])
        normalized_rows[-1]["target_weight_pct"] = round(max(0.0001, 100.0 - prior_sum), 4)

    if verify_eod_prices and non_cash_syms:
        load_aligned_price_matrix(sorted(set(non_cash_syms)), db_path=db_path)

    return normalized_rows


def _verify_portfolio_version_and_strategy_source_in_conn(
    conn: sqlite3.Connection,
    pid: str,
    expected_version: Optional[int],
    norm_source: str,
) -> None:
    p_row = conn.execute("SELECT id, version FROM portfolios WHERE id = ?", (pid,)).fetchone()
    if not p_row:
        raise LookupError(f"Portfolio '{pid}' not found.")
    if expected_version is not None and int(p_row["version"]) != int(expected_version):
        raise ConflictError(
            f"Version conflict on portfolio '{pid}': expected {expected_version}, found {p_row['version']}"
        )
    if norm_source.startswith("saved:"):
        ref_ss = conn.execute(
            "SELECT 1 FROM saved_strategies WHERE id = ?",
            (norm_source[len("saved:") :],),
        ).fetchone()
        if not ref_ss:
            raise ValueError("Saved strategy not found.")


def replace_portfolio_sleeves(
    sleeves: List[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
    portfolio_id: str = PRIMARY_PORTFOLIO_ID,
    expected_version: Optional[int] = None,
    strategy_source: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Atomically validates and replaces `portfolio_sleeves` (`Σ target_weight_pct == 100.0% ± 0.10%`)
    for `portfolio_id`, verifying every non-`CASH` ticker has empirical EOD price history.
    """
    pid = str(portfolio_id or "").strip() or PRIMARY_PORTFOLIO_ID
    norm_source = (
        normalize_portfolio_strategy_source(strategy_source, strict=True)
        if strategy_source is not None
        else ""
    )
    with get_db_connection(db_path=db_path, write=False) as rconn:
        _verify_portfolio_version_and_strategy_source_in_conn(
            rconn, pid, expected_version, norm_source
        )

    normalized_rows = validate_and_normalize_sleeve_rows(sleeves, db_path=db_path)

    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        _verify_portfolio_version_and_strategy_source_in_conn(
            conn, pid, expected_version, norm_source
        )
        conn.execute("DELETE FROM portfolio_sleeves WHERE portfolio_id = ?", (pid,))
        conn.executemany(
            """
            INSERT INTO portfolio_sleeves (
                portfolio_id, ticker, target_weight_pct, trend_rule, defensive_ticker, sort_order, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            [
                (
                    pid,
                    r["ticker"],
                    r["target_weight_pct"],
                    r["trend_rule"],
                    r["defensive_ticker"],
                    r["sort_order"],
                    now,
                )
                for r in normalized_rows
            ],
        )
        conn.execute(
            "UPDATE portfolios SET strategy_source = ?, version = version + 1, updated_at = ? WHERE id = ?",
            (norm_source, now, pid),
        )
        bump_state_revision("replace_portfolio_sleeves", conn=conn)
        rows = conn.execute(
            "SELECT * FROM portfolio_sleeves WHERE portfolio_id = ? ORDER BY sort_order ASC, id ASC",
            (pid,),
        ).fetchall()
        return [dict(r) for r in rows]


def _serialize_saved_strategy_row(row: sqlite3.Row) -> Dict[str, Any]:
    raw = dict(row)
    raw["sleeves"] = json.loads(raw["sleeves_json"])
    return raw


def list_saved_strategies(db_path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Returns all named saved portfolio strategies ordered by `updated_at DESC, name ASC`."""
    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            "SELECT id, name, sleeves_json, created_at, updated_at FROM saved_strategies ORDER BY updated_at DESC, name ASC"
        ).fetchall()
        return [_serialize_saved_strategy_row(r) for r in rows]


def create_saved_strategy(
    name: str,
    sleeves: List[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Atomically validates and stores a named portfolio strategy in `saved_strategies`
    inside `DB_WRITE_LOCK` and bumps `state_revision`.
    """
    clean_name = normalize_display_text(name)
    if not clean_name:
        raise ValueError("Strategy name cannot be empty.")
    if len(clean_name) > 80:
        raise ValueError("Strategy name must be 80 characters or fewer.")

    normalized_rows = validate_and_normalize_sleeve_rows(sleeves, db_path=db_path)
    sleeves_payload = [
        {
            "ticker": r["ticker"],
            "target_weight_pct": r["target_weight_pct"],
            "trend_rule": r["trend_rule"],
            "defensive_ticker": r["defensive_ticker"],
        }
        for r in normalized_rows
    ]
    sleeves_json = json.dumps(sleeves_payload)
    strategy_id = str(uuid.uuid4())
    now = utc_now_iso()

    with get_db_connection(db_path=db_path, write=True) as conn:
        existing = conn.execute(
            "SELECT id FROM saved_strategies WHERE EB_LOWER(TRIM(name)) = EB_LOWER(?)",
            (clean_name,),
        ).fetchone()
        if existing is not None:
            raise ValueError(f"A saved strategy named '{clean_name}' already exists.")
        conn.execute(
            """
            INSERT INTO saved_strategies (id, name, sleeves_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (strategy_id, clean_name, sleeves_json, now, now),
        )
        bump_state_revision("create_saved_strategy", conn=conn)
        row = conn.execute(
            "SELECT id, name, sleeves_json, created_at, updated_at FROM saved_strategies WHERE id = ?",
            (strategy_id,),
        ).fetchone()
        return _serialize_saved_strategy_row(row)


def delete_saved_strategy(
    strategy_id: str,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Atomically deletes a saved portfolio strategy by `id` inside `DB_WRITE_LOCK`
    and bumps `state_revision`.
    """
    clean_id = str(strategy_id or "").strip()
    if not clean_id:
        return False
    with get_db_connection(db_path=db_path, write=True) as conn:
        cur = conn.execute("DELETE FROM saved_strategies WHERE id = ?", (clean_id,))
        if cur.rowcount > 0:
            now = utc_now_iso()
            conn.execute(
                """
                UPDATE user_profile
                SET retirement_return_basis = 'auto',
                    version = version + 1,
                    updated_at = ?
                WHERE id = 1
                  AND TRIM(COALESCE(retirement_return_basis, '')) = ?
                """,
                (now, f"saved:{clean_id}"),
            )
            conn.execute(
                """
                UPDATE portfolios
                SET strategy_source = '',
                    version = version + 1,
                    updated_at = ?
                WHERE TRIM(COALESCE(strategy_source, '')) = ?
                """,
                (now, f"saved:{clean_id}"),
            )
            bump_state_revision("delete_saved_strategy", conn=conn)
            return True
        return False


def delete_account(
    account_id: int,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute(
            "SELECT id, version, account_type FROM accounts WHERE id = ?",
            (account_id,),
        ).fetchone()
        if not curr:
            return False
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on account {account_id}: expected {expected_version}, found {curr['version']}"
            )
        deleted_is_liab = str(curr["account_type"] or "").strip().lower() in LIABILITY_ACCOUNT_TYPES
        detach_linked_capex_items_in_conn(conn, now_iso=now, account_id=account_id)
        conn.execute(
            """
            UPDATE capex_items
            SET funding_account_id = NULL, version = version + 1, updated_at = ?
            WHERE funding_account_id = ?
            """,
            (now, account_id),
        )
        detached_flat_rows = conn.execute(
            """
            SELECT t.id, t.account_id, t.posted_date, t.tx_type, t.payee, t.amount,
                   t.category, t.ticker, t.shares_delta, t.external_id, t.fingerprint,
                   a.account_type AS surv_account_type
            FROM transactions t
            JOIN accounts a ON a.id = t.account_id
            WHERE t.account_id != ?
              AND COALESCE(t.is_split, 0) = 0
              AND (
                  t.transfer_account_id = ?
                  OR t.transfer_tx_id IN (SELECT id FROM transactions WHERE account_id = ?)
              )
            ORDER BY t.id ASC
            """,
            (account_id, account_id, account_id),
        ).fetchall()
        for det_r in detached_flat_rows:
            surv_is_liab = (
                str(det_r["surv_account_type"] or "").strip().lower() in LIABILITY_ACCOUNT_TYPES
            )
            demote_detached_transfer_row_in_conn(
                conn,
                det_r,
                now,
                preserve_transfer_category=True,
                counterpart_was_liability=deleted_is_liab,
                row_is_liability=surv_is_liab,
            )
        conn.execute(
            """
            UPDATE transactions
            SET transfer_tx_id = NULL, transfer_account_id = NULL, version = version + 1, updated_at = ?
            WHERE account_id != ?
              AND COALESCE(is_split, 0) = 1
              AND (
                  transfer_account_id = ?
                  OR transfer_tx_id IN (SELECT id FROM transactions WHERE account_id = ?)
              )
            """,
            (now, account_id, account_id, account_id),
        )
        conn.execute(
            """
            UPDATE transactions
            SET version = version + 1, updated_at = ?
            WHERE account_id != ?
              AND id IN (
                  SELECT DISTINCT transaction_id
                  FROM transaction_splits
                  WHERE transfer_account_id = ?
                     OR transfer_tx_id IN (SELECT id FROM transactions WHERE account_id = ?)
              )
            """,
            (now, account_id, account_id, account_id),
        )
        conn.execute(
            """
            UPDATE transaction_splits
            SET transfer_tx_id = NULL, transfer_account_id = NULL
            WHERE transaction_id NOT IN (SELECT id FROM transactions WHERE account_id = ?)
              AND (
                  transfer_account_id = ?
                  OR transfer_tx_id IN (SELECT id FROM transactions WHERE account_id = ?)
              )
            """,
            (account_id, account_id, account_id),
        )
        cur = conn.execute("DELETE FROM accounts WHERE id = ?", (account_id,))
        if cur.rowcount > 0:
            bump_state_revision("delete_account", conn=conn)
            return True
        return False
