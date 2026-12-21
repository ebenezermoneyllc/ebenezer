"""
Single-owner transaction-type inference and cash-direction resolution for Ebenezer Money (`v0.9.0` Workstream `2e`).

Every register entry path — CSV/TSV (`ebenezer/ingestion.py`), OFX/QFX (`ebenezer/ofx_parser.py`),
Moneydance (`ebenezer/moneydance_import.py`), Quicken (`ebenezer/quicken_import.py`),
SimpleFIN (`ebenezer/simplefin_sync.py`), `ebenezer_backup_v1` import
(`ebenezer/db/backup_validators.py` and `ebenezer/db/backup_io.py`), and manual/API register
normalization (`ebenezer/db/transactions.py` and `ebenezer/db/categories_and_payees.py`) —
resolves `tx_type` through this module so security, transfer, opening, adjustment, and cash sign
rules never drift apart.
"""

import math
from typing import FrozenSet, Optional

from ebenezer.config import (
    SECURITY_TX_TYPES,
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
    VALID_TX_TYPES,
)
from ebenezer.text_keys import normalize_text_key

BUY_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {
        "buy",
        "bought",
        "buyx",
        "boughtx",
        "cvrshrt",
        "purchase",
        "buystock",
        "buymf",
        "buyother",
        "buydebt",
        "buyopt",
    }
)
SELL_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {
        "sell",
        "sold",
        "sellx",
        "soldx",
        "shtsell",
        "redemption",
        "sellstock",
        "sellmf",
        "sellother",
        "selldebt",
        "sellopt",
    }
)
REINVEST_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {
        "reinvdiv",
        "reinvest",
        "reinvint",
        "reinvlg",
        "reinvsh",
        "reinvmd",
        "drip",
        "reinvest_div",
    }
)
SHARES_IN_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {"shrsin", "shares_in", "added", "add shares", "transfer in", "journal in"}
)
SHARES_OUT_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {"shrsout", "shares_out", "removed", "remove shares", "transfer out", "journal out"}
)
STOCK_SPLIT_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {"stksplit", "stock_split", "split shares", "stock split", "split"}
)
ALL_SECURITY_ACTION_TOKENS: FrozenSet[str] = (
    BUY_ACTION_TOKENS
    | SELL_ACTION_TOKENS
    | REINVEST_ACTION_TOKENS
    | SHARES_IN_ACTION_TOKENS
    | SHARES_OUT_ACTION_TOKENS
    | STOCK_SPLIT_ACTION_TOKENS
)

CASH_DIV_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {
        "div",
        "divx",
        "cglong",
        "cgshort",
        "cgmid",
        "cglongx",
        "cgshortx",
        "dividend",
        "income",
        "retrocash",
    }
)
CASH_INTEREST_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {"intinc", "intincx", "interest", "margint", "margintx", "margininterest"}
)
CASH_EXPENSE_ACTION_TOKENS: FrozenSet[str] = frozenset(
    {"invexpense", "margininterest", "margint", "margintx"}
)
CASH_TRANSFER_ACTION_TOKENS: FrozenSet[str] = frozenset({"transfer", "jrnlfund", "xfer"})

_SECURITY_ACTION_SUBSTRINGS = (
    "reinvest",
    "drip",
    "split",
    "sell",
    "sold",
    "redemption",
    "buy",
    "bought",
    "purchase",
    "shares_in",
    "transfer in",
    "journal in",
    "add shares",
    "shares_out",
    "transfer out",
    "journal out",
    "remove shares",
)

_SECURITY_REQUIRED_SHARES_ERRORS = {
    TX_TYPE_BUY: "Buy entry requires shares > 0.",
    TX_TYPE_SELL: "Sell entry requires shares > 0.",
    TX_TYPE_REINVEST_DIV: "Reinvest dividend entry requires shares > 0.",
    TX_TYPE_SHARES_IN: "Opening/add shares entry requires shares > 0.",
    TX_TYPE_SHARES_OUT: "Remove shares entry requires shares > 0.",
    TX_TYPE_STOCK_SPLIT: "Stock split entry requires non-zero shares_delta.",
}


def _coerce_finite_optional_float(value: Optional[float], field_name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be a finite number.")
    return num


def normalize_security_ticker(ticker: Optional[str]) -> str:
    """Strips and uppercases a security symbol, mapping cash sentinel `'CASH'` to `''`."""
    norm_sym = (ticker or "").strip().upper()
    if norm_sym == "CASH":
        return ""
    return norm_sym


def infer_cash_tx_type(amount: Optional[float], *, zero_is_cash_out: bool = False) -> str:
    """
    Resolves `'cash_in'` vs `'cash_out'` from a signed cash amount:
      - `zero_is_cash_out=False` (default): `amount >= 0.0 -> 'cash_in'`, else `'cash_out'`.
      - `zero_is_cash_out=True` (unlinked transfer demotion & explicit fee/margin expense):
        `amount > 0.0 -> 'cash_in'`, else `'cash_out'`.
    """
    val = _coerce_finite_optional_float(amount, "amount")
    if val is None:
        return TX_TYPE_CASH_OUT
    if zero_is_cash_out:
        return TX_TYPE_CASH_IN if val > 0.0 else TX_TYPE_CASH_OUT
    return TX_TYPE_CASH_IN if val >= 0.0 else TX_TYPE_CASH_OUT


def is_security_action_keyword(
    raw_action: Optional[str],
    *,
    allow_substring_match: bool = False,
) -> bool:
    """Returns `True` when `raw_action` names a security trade, split, DRIP, or share-transfer action."""
    act = normalize_text_key(raw_action)
    if not act:
        return False
    if act in ALL_SECURITY_ACTION_TOKENS or act in SECURITY_TX_TYPES:
        return True
    if allow_substring_match:
        return any(sub in act for sub in _SECURITY_ACTION_SUBSTRINGS)
    return False


def _validate_security_shares(
    candidate: str,
    shares_delta: Optional[float],
    *,
    allow_zero_shares_basis_adjustment: bool,
) -> None:
    sh_opt = _coerce_finite_optional_float(shares_delta, "shares_delta")
    sh = sh_opt if sh_opt is not None else 0.0
    if abs(sh) > 0.0:
        return
    if candidate == TX_TYPE_SHARES_IN and allow_zero_shares_basis_adjustment:
        return
    raise ValueError(_SECURITY_REQUIRED_SHARES_ERRORS[candidate])


def infer_tx_type(
    *,
    tx_type: Optional[str] = None,
    raw_action: Optional[str] = None,
    ticker: Optional[str] = None,
    shares_delta: Optional[float] = None,
    price_per_share: Optional[float] = None,
    amount: Optional[float] = None,
    category: Optional[str] = None,
    transfer_account_id: Optional[int] = None,
    demote_unlinked_transfer: bool = True,
    zero_amount_cash_out: bool = False,
    require_valid_quantities: bool = True,
    allow_zero_shares_basis_adjustment: bool = False,
) -> str:
    """
    Infers or validates the canonical register `tx_type` (`VALID_TX_TYPES`) from structural and
    action-tag inputs across all 7 Ebenezer Money entry paths.
    """
    norm_sym = normalize_security_ticker(ticker)
    sh_opt = _coerce_finite_optional_float(shares_delta, "shares_delta")
    pr_opt = _coerce_finite_optional_float(price_per_share, "price_per_share")
    amt = _coerce_finite_optional_float(amount, "amount")
    raw_explicit = (tx_type or "").strip().lower()
    if raw_explicit:
        if raw_explicit not in VALID_TX_TYPES:
            raise ValueError(
                f"Unsupported tx_type '{raw_explicit}'. Expected one of {sorted(VALID_TX_TYPES)}."
            )
        if raw_explicit in SECURITY_TX_TYPES:
            if require_valid_quantities:
                if not norm_sym:
                    raise ValueError(
                        f"Register entry type '{raw_explicit}' requires a security ticker symbol."
                    )
                _validate_security_shares(
                    raw_explicit,
                    sh_opt,
                    allow_zero_shares_basis_adjustment=allow_zero_shares_basis_adjustment,
                )
            return raw_explicit
        if (
            raw_explicit == TX_TYPE_TRANSFER
            and demote_unlinked_transfer
            and transfer_account_id is None
        ):
            demoted = infer_cash_tx_type(amt, zero_is_cash_out=True)
            if require_valid_quantities and amt is None:
                raise ValueError(f"Register entry type '{demoted}' requires a numeric amount.")
            return demoted
        if require_valid_quantities and amt is None:
            raise ValueError(f"Register entry type '{raw_explicit}' requires a numeric amount.")
        return raw_explicit

    act = normalize_text_key(raw_action)
    sh = sh_opt if sh_opt is not None else 0.0
    pr = pr_opt if pr_opt is not None else 0.0

    if norm_sym:
        if act in SECURITY_TX_TYPES:
            candidate = act
        elif act == "reinvest shares" and amt is not None and amt < 0.0:
            candidate = TX_TYPE_BUY
        elif act in REINVEST_ACTION_TOKENS or any(w in act for w in ("reinvest", "drip")):
            candidate = TX_TYPE_REINVEST_DIV
        elif act in STOCK_SPLIT_ACTION_TOKENS or "split" in act:
            candidate = TX_TYPE_STOCK_SPLIT
        elif act in SELL_ACTION_TOKENS or any(w in act for w in ("sell", "sold", "redemption")):
            candidate = TX_TYPE_SELL
        elif act in BUY_ACTION_TOKENS or any(w in act for w in ("buy", "bought", "purchase")):
            candidate = TX_TYPE_BUY
        elif act in SHARES_IN_ACTION_TOKENS or any(
            w in act for w in ("opening", "shares_in", "transfer in", "journal in", "add shares")
        ):
            candidate = TX_TYPE_SHARES_IN
        elif act in SHARES_OUT_ACTION_TOKENS or any(
            w in act for w in ("shares_out", "transfer out", "journal out", "remove shares")
        ):
            candidate = TX_TYPE_SHARES_OUT
        elif ("journal" in act or act in ("jrnlsec", "transfer")) and (
            amt is None or abs(amt) < 1e-9
        ):
            candidate = TX_TYPE_SHARES_IN if sh >= 0.0 else TX_TYPE_SHARES_OUT
        elif sh < 0.0:
            if pr > 0.0 or (amt is not None and amt > 0.0):
                candidate = TX_TYPE_SELL
            else:
                candidate = TX_TYPE_SHARES_OUT
        elif (pr > 0.0 and (amt is None or amt < 0.0)) or (amt is not None and amt < 0.0):
            candidate = TX_TYPE_BUY
        else:
            candidate = TX_TYPE_SHARES_IN

        if require_valid_quantities:
            _validate_security_shares(
                candidate,
                shares_delta,
                allow_zero_shares_basis_adjustment=allow_zero_shares_basis_adjustment,
            )
        return candidate

    if act in SECURITY_TX_TYPES:
        if require_valid_quantities:
            raise ValueError(f"Register entry type '{act}' requires a security ticker symbol.")
        return act

    norm_cat = normalize_text_key(category)
    is_transfer_intent = (
        transfer_account_id is not None
        or act in CASH_TRANSFER_ACTION_TOKENS
        or "transfer" in act
        or norm_cat == "transfer"
    )
    if is_transfer_intent:
        if transfer_account_id is not None or not demote_unlinked_transfer:
            candidate = TX_TYPE_TRANSFER
        else:
            candidate = infer_cash_tx_type(amt, zero_is_cash_out=True)
    elif act == TX_TYPE_OPENING_CASH or "opening" in act:
        candidate = TX_TYPE_OPENING_CASH
    elif act == TX_TYPE_BALANCE_ADJUSTMENT or "adjust" in act or "reconcil" in act:
        candidate = TX_TYPE_BALANCE_ADJUSTMENT
    elif act == TX_TYPE_CASH_IN:
        candidate = TX_TYPE_CASH_IN
    elif act == TX_TYPE_CASH_OUT:
        candidate = TX_TYPE_CASH_OUT
    else:
        is_expense_action = zero_amount_cash_out or act in CASH_EXPENSE_ACTION_TOKENS
        candidate = infer_cash_tx_type(amt, zero_is_cash_out=is_expense_action)

    if require_valid_quantities and amt is None:
        raise ValueError(f"Register entry type '{candidate}' requires a numeric amount.")
    return candidate


__all__ = [
    "ALL_SECURITY_ACTION_TOKENS",
    "BUY_ACTION_TOKENS",
    "CASH_DIV_ACTION_TOKENS",
    "CASH_EXPENSE_ACTION_TOKENS",
    "CASH_INTEREST_ACTION_TOKENS",
    "CASH_TRANSFER_ACTION_TOKENS",
    "REINVEST_ACTION_TOKENS",
    "SELL_ACTION_TOKENS",
    "SHARES_IN_ACTION_TOKENS",
    "SHARES_OUT_ACTION_TOKENS",
    "STOCK_SPLIT_ACTION_TOKENS",
    "infer_cash_tx_type",
    "infer_tx_type",
    "is_security_action_keyword",
    "normalize_security_ticker",
]
