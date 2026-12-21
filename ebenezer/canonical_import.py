"""
Frozen Canonical Import Boundary Contract (`v0.9.0` Workstream 3).

Every external statement and archive importer — CSV/TSV (`ebenezer/ingestion.py`),
OFX/QFX (`ebenezer/ofx_parser.py`), Moneydance (`ebenezer/moneydance_import.py`),
Quicken (`ebenezer/quicken_import.py`), SimpleFIN (`ebenezer/simplefin_sync.py`), and
`ebenezer_backup_v1` (`ebenezer/db/backup_validators.py` and `ebenezer/db/backup_io.py`) —
constructs and validates a `CanonicalStatementBatch` of `CanonicalRegisterDraft` rows before
writing to SQLite (`ebenezer/db/*`).

Single-validator invariants enforced on construction:
  1. Unicode `NFC` composition across all text fields via `ebenezer/text_keys.py`.
  2. Strict 10-character `YYYY-MM-DD` calendar ISO dates.
  3. Cent-exact split conservation (`Σ split_cents == parent amount_cents`, `>= 2` non-zero legs).
  4. Explicit canonical `tx_type` resolution via `ebenezer/tx_type_inference.py`.
  5. Unlinked-transfer demotion (`tx_type == 'transfer'` with `transfer_account_id is None`
     demotes to `'cash_in'` / `'cash_out'` while preserving `'transfer'` or explicit categories).

This module is a low-level leaf (stdlib + `ebenezer.config` + `ebenezer.text_keys` +
`ebenezer.tx_type_inference`) so both top-level external adapters and `ebenezer/db/*`
backup validators can import it at module top level with zero import cycles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import math
import numbers
import re
from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

from ebenezer.config import (
    ASSET_CLASS_CASH,
    ENTRY_SOURCE_DOWNLOADED,
    LEGACY_IMPORT_CATEGORY_ALIASES,
    RECONCILE_STATUS_ACTIVE,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_SHARES_IN,
    TX_TYPE_TRANSFER,
    VALID_ENTRY_SOURCES,
    VALID_RECONCILE_STATUSES,
)
from ebenezer.text_keys import normalize_nfc_text
from ebenezer.tx_type_inference import (
    infer_tx_type,
    normalize_security_ticker,
)

VALID_CANONICAL_IMPORT_SOURCES: FrozenSet[str] = frozenset(
    {
        "csv",
        "ofx",
        "moneydance_json",
        "quicken_csv",
        "simplefin",
        "ebenezer_backup_v1",
    }
)

_ISO_DATE_EXACT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _coerce_finite_float(raw_val: Any, field_name: str) -> float:
    if raw_val is None or isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
        raise ValueError(f"{field_name} must be a finite number.")
    try:
        val = float(raw_val)
    except OverflowError as exc:
        raise ValueError(f"{field_name} must be finite.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite.")
    return val


def _coerce_optional_int(raw_val: Any, field_name: str) -> Optional[int]:
    if raw_val is None:
        return None
    if isinstance(raw_val, bool):
        raise ValueError(f"{field_name} must be a valid integer.")
    if isinstance(raw_val, numbers.Integral):
        return int(raw_val)
    if isinstance(raw_val, numbers.Real):
        val = _coerce_finite_float(raw_val, field_name)
        if not val.is_integer():
            raise ValueError(f"{field_name} must be a valid integer.")
        return int(val)
    raise ValueError(f"{field_name} must be a valid integer.")


def _coerce_strict_bool(raw_val: Any, field_name: str) -> bool:
    if isinstance(raw_val, bool):
        return raw_val
    if isinstance(raw_val, numbers.Integral) and int(raw_val) in (0, 1):
        return bool(int(raw_val))
    raise ValueError(f"{field_name} must be a boolean or integer in (0, 1); got {raw_val!r}.")


def validate_canonical_iso_date(raw_date: Any, field_name: str = "posted_date") -> str:
    """Enforces an exact 10-character calendar-valid `YYYY-MM-DD` ISO date string."""
    if raw_date is None or not isinstance(raw_date, str):
        raise ValueError(f"Invalid {field_name} '{raw_date}'. Expected YYYY-MM-DD.")
    clean = normalize_nfc_text(raw_date, strip=True)
    if not _ISO_DATE_EXACT_RE.fullmatch(clean):
        raise ValueError(f"Invalid {field_name} '{raw_date}'. Expected YYYY-MM-DD.")
    try:
        date.fromisoformat(clean)
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} '{raw_date}'. Expected YYYY-MM-DD.") from exc
    return clean


def normalize_import_category_boundary_alias(raw_cat: str) -> str:
    """Collapses deprecated starter synonym keys strictly at external import/archive boundaries."""
    clean = normalize_nfc_text(raw_cat, strip=True).lower()
    if not clean:
        return ""
    if clean in LEGACY_IMPORT_CATEGORY_ALIASES:
        return LEGACY_IMPORT_CATEGORY_ALIASES[clean]
    probe = re.sub(r"[^a-z0-9:]+", "_", clean).strip("_")
    return LEGACY_IMPORT_CATEGORY_ALIASES.get(probe, clean)


@dataclass(frozen=True)
class CanonicalSplitDraft:
    """Frozen child split line inside a `CanonicalRegisterDraft`."""

    split_order: int
    amount: float
    category: str
    memo: str = ""
    transfer_account_id: Optional[int] = None
    transfer_tx_id: Optional[int] = None
    split_id: Optional[int] = None
    mirror_draft_index: Optional[int] = None
    amount_cents: int = field(init=False)

    def __post_init__(self) -> None:
        order_val = _coerce_optional_int(self.split_order, "split_order")
        if order_val is None:
            raise ValueError("split_order must be an integer.")
        amt_f = _coerce_finite_float(self.amount, "split.amount")
        amt_cents = int(round(amt_f * 100))
        if amt_cents == 0:
            raise ValueError("Split line amount must be non-zero.")
        cat_norm = normalize_import_category_boundary_alias(self.category)
        if not cat_norm:
            raise ValueError("Split line requires a non-empty category.")
        if cat_norm == "split":
            raise ValueError("Split child line cannot have category 'split'.")
        memo_norm = normalize_nfc_text(self.memo, strip=True)
        ta_id = _coerce_optional_int(self.transfer_account_id, "split.transfer_account_id")
        ttx_id = _coerce_optional_int(self.transfer_tx_id, "split.transfer_tx_id")
        sp_id = _coerce_optional_int(self.split_id, "split.split_id")
        mirror_idx = _coerce_optional_int(self.mirror_draft_index, "split.mirror_draft_index")

        object.__setattr__(self, "split_order", order_val)
        object.__setattr__(self, "amount", round(amt_f, 2))
        object.__setattr__(self, "amount_cents", amt_cents)
        object.__setattr__(self, "category", cat_norm)
        object.__setattr__(self, "memo", memo_norm)
        object.__setattr__(self, "transfer_account_id", ta_id)
        object.__setattr__(self, "transfer_tx_id", ttx_id)
        object.__setattr__(self, "split_id", sp_id)
        object.__setattr__(self, "mirror_draft_index", mirror_idx)


    def to_backup_split_dict(self, transaction_id: int) -> Dict[str, Any]:
        """Serializes this child split into a `ebenezer_backup_v1` `transaction_splits` row."""
        out: Dict[str, Any] = {
            "transaction_id": int(transaction_id),
            "split_order": self.split_order,
            "amount": self.amount,
            "category": self.category,
            "memo": self.memo,
            "transfer_account_id": self.transfer_account_id,
            "transfer_tx_id": self.transfer_tx_id,
        }
        if self.split_id is not None:
            out["id"] = self.split_id
        return out


@dataclass(frozen=True)
class CanonicalRegisterDraft:
    """Frozen canonical register transaction draft validated at the external import boundary."""

    posted_date: str
    tx_type: Optional[str] = None
    payee: str = ""
    amount: float = 0.0
    category: str = ""
    ticker: str = ""
    asset_class: str = ASSET_CLASS_CASH
    shares_delta: float = 0.0
    price_per_share: float = 0.0
    fee: float = 0.0
    cost_basis_delta: Optional[float] = None
    memo: str = ""
    external_id: Optional[str] = None
    raw_statement_payee: str = ""
    account_id: Optional[int] = None
    account_name: str = ""
    account_type: str = ""
    transfer_account_id: Optional[int] = None
    transfer_tx_id: Optional[int] = None
    reconciled: bool = False
    is_split: bool = False
    splits: Tuple[CanonicalSplitDraft, ...] = ()
    entry_source: str = ENTRY_SOURCE_DOWNLOADED
    reconcile_status: str = RECONCILE_STATUS_ACTIVE
    superseded_by_tx_id: Optional[int] = None
    reconcile_bridge_window: str = ""
    raw_statement_fingerprint: str = ""
    raw_statement_amount: Optional[float] = None
    fingerprint: str = ""
    raw_action: Optional[str] = None
    allow_zero_shares_basis_adjustment: bool = False
    allow_negative_cost_basis_delta: bool = False
    preserve_explicit_security_amount: bool = False
    recurrence_years: int = 0
    line_number: int = 0
    source_tx_id: Optional[int] = None
    mirror_draft_index: Optional[int] = None
    sort_tie: int = 0
    ofx_tag: str = ""
    raw_tx_type: str = ""
    amount_cents: int = field(init=False)

    def __post_init__(self) -> None:
        norm_date = validate_canonical_iso_date(self.posted_date, "posted_date")
        payee_norm = normalize_nfc_text(self.payee, strip=True)
        raw_payee_norm = normalize_nfc_text(self.raw_statement_payee, strip=True)
        memo_norm = normalize_nfc_text(self.memo)
        acct_name_norm = normalize_nfc_text(self.account_name, strip=True)
        acct_type_norm = normalize_nfc_text(self.account_type, strip=True).lower()
        cat_norm = normalize_import_category_boundary_alias(self.category)
        asset_norm = normalize_nfc_text(self.asset_class, strip=True).lower() or ASSET_CLASS_CASH
        bridge_norm = normalize_nfc_text(self.reconcile_bridge_window, strip=True)
        raw_fp_norm = normalize_nfc_text(self.raw_statement_fingerprint, strip=True)
        fp_norm = normalize_nfc_text(self.fingerprint, strip=True)
        raw_act_norm = (
            normalize_nfc_text(self.raw_action, strip=True)
            if self.raw_action is not None
            else None
        )
        ofx_tag_norm = normalize_nfc_text(self.ofx_tag, strip=True).upper()
        raw_type_norm = normalize_nfc_text(self.raw_tx_type, strip=True).lower()
        ext_norm: Optional[str] = (
            normalize_nfc_text(self.external_id, strip=True)
            if self.external_id is not None
            else None
        )

        entry_src = normalize_nfc_text(self.entry_source, strip=True).lower() or ENTRY_SOURCE_DOWNLOADED
        if entry_src not in VALID_ENTRY_SOURCES:
            raise ValueError(f"Invalid entry_source '{self.entry_source}'.")
        rec_status = (
            normalize_nfc_text(self.reconcile_status, strip=True).lower() or RECONCILE_STATUS_ACTIVE
        )
        if rec_status not in VALID_RECONCILE_STATUSES:
            raise ValueError(f"Invalid reconcile_status '{self.reconcile_status}'.")

        amt_f = _coerce_finite_float(self.amount, "amount")
        sh_f = _coerce_finite_float(self.shares_delta, "shares_delta")
        pr_f = _coerce_finite_float(self.price_per_share, "price_per_share")
        fee_f = _coerce_finite_float(self.fee, "fee")
        if fee_f < 0.0:
            raise ValueError("fee cannot be negative.")
        cb_f: Optional[float] = (
            _coerce_finite_float(self.cost_basis_delta, "cost_basis_delta")
            if self.cost_basis_delta is not None
            else None
        )
        raw_stmt_amt: Optional[float] = None
        if self.raw_statement_amount is not None:
            raw_stmt_amt = round(_coerce_finite_float(self.raw_statement_amount, "raw_statement_amount"), 2)

        amt_cents = int(round(amt_f * 100))
        amt_rounded = round(amt_f, 2)

        acct_id = _coerce_optional_int(self.account_id, "account_id")
        ta_id = _coerce_optional_int(self.transfer_account_id, "transfer_account_id")
        ttx_id = _coerce_optional_int(self.transfer_tx_id, "transfer_tx_id")
        sup_id = _coerce_optional_int(self.superseded_by_tx_id, "superseded_by_tx_id")
        src_tid = _coerce_optional_int(self.source_tx_id, "source_tx_id")
        mirror_idx = _coerce_optional_int(self.mirror_draft_index, "mirror_draft_index")
        rec_yrs = _coerce_optional_int(self.recurrence_years, "recurrence_years") or 0
        line_no = _coerce_optional_int(self.line_number, "line_number") or 0
        tie_val = _coerce_optional_int(self.sort_tie, "sort_tie") or 0

        reconciled_bool = _coerce_strict_bool(self.reconciled, "reconciled")
        is_split_bool = _coerce_strict_bool(self.is_split, "is_split")
        allow_zero_sh_bool = bool(self.allow_zero_shares_basis_adjustment)
        allow_neg_cb_bool = bool(self.allow_negative_cost_basis_delta)
        preserve_sec_amt_bool = bool(self.preserve_explicit_security_amount)

        if not isinstance(self.splits, Sequence) or isinstance(self.splits, (str, bytes)):
            raise ValueError("splits must be a sequence of CanonicalSplitDraft instances.")
        splits_tuple = tuple(self.splits)
        for sp in splits_tuple:
            if not isinstance(sp, CanonicalSplitDraft):
                raise ValueError("Every split entry must be a CanonicalSplitDraft.")

        norm_ticker = normalize_security_ticker(self.ticker)
        explicit_tx_type = normalize_nfc_text(self.tx_type, strip=True).lower() if self.tx_type else ""
        is_md_self_xfr = bool(ext_norm and ext_norm.startswith("md:selfxfr:"))
        has_counterpart_link = ta_id is not None or mirror_idx is not None

        if is_split_bool or len(splits_tuple) > 0:
            if not is_split_bool:
                raise ValueError(
                    f"Transaction on {norm_date} has is_split=False with {len(splits_tuple)} split line(s) attached."
                )
            if len(splits_tuple) < 2:
                raise ValueError(
                    f"Split transaction on {norm_date} requires at least 2 split lines."
                )
            if norm_ticker or abs(sh_f) > 0.0:
                raise ValueError("Split parent transaction cannot carry a security ticker or shares_delta.")
            if has_counterpart_link:
                raise ValueError("Split parent transaction cannot carry a top-level transfer link.")
            if cat_norm not in ("", "split"):
                raise ValueError(f"Split parent transaction category must be 'split'; got '{cat_norm}'.")
            cat_norm = "split"
            if explicit_tx_type and explicit_tx_type not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
                raise ValueError(
                    f"Split parent transaction tx_type must be 'cash_in' or 'cash_out'; got '{explicit_tx_type}'."
                )
            resolved_tx_type = infer_tx_type(
                tx_type=explicit_tx_type or None,
                amount=amt_rounded,
                category="split",
                transfer_account_id=None,
                demote_unlinked_transfer=False,
            )
            if resolved_tx_type not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
                raise ValueError(
                    f"Split parent transaction tx_type must be 'cash_in' or 'cash_out'; got '{resolved_tx_type}'."
                )
            if acct_id is not None:
                for sp in splits_tuple:
                    if sp.transfer_account_id is not None and sp.transfer_account_id == acct_id:
                        raise ValueError("Split line cannot transfer to its own parent account.")
            split_sum_cents = sum(sp.amount_cents for sp in splits_tuple)
            if split_sum_cents != amt_cents:
                raise ValueError(
                    f"Split amounts ({split_sum_cents / 100.0:.2f}) do not sum to parent amount ({amt_cents / 100.0:.2f})."
                )
        else:
            eff_allow_zero_sh = allow_zero_sh_bool or (
                explicit_tx_type == TX_TYPE_SHARES_IN and abs(sh_f) == 0.0 and abs(cb_f or 0.0) > 0.0
            )
            eff_ta_for_infer = ta_id if ta_id is not None else (0 if mirror_idx is not None else None)
            pre_demote_type = infer_tx_type(
                tx_type=explicit_tx_type or None,
                raw_action=raw_act_norm,
                ticker=norm_ticker,
                shares_delta=sh_f,
                price_per_share=pr_f,
                amount=amt_rounded,
                category=cat_norm or None,
                transfer_account_id=eff_ta_for_infer,
                demote_unlinked_transfer=False,
                allow_zero_shares_basis_adjustment=eff_allow_zero_sh,
            )
            if pre_demote_type == TX_TYPE_TRANSFER and not has_counterpart_link and not is_md_self_xfr:
                resolved_tx_type = infer_tx_type(
                    tx_type=TX_TYPE_TRANSFER,
                    amount=amt_rounded,
                    category=cat_norm or "transfer",
                    transfer_account_id=None,
                    demote_unlinked_transfer=True,
                )
                if cat_norm in ("", "uncategorized", "unknown"):
                    cat_norm = "transfer"
            else:
                resolved_tx_type = pre_demote_type

        object.__setattr__(self, "posted_date", norm_date)
        object.__setattr__(self, "tx_type", resolved_tx_type)
        object.__setattr__(self, "payee", payee_norm)
        object.__setattr__(self, "amount", amt_rounded)
        object.__setattr__(self, "amount_cents", amt_cents)
        object.__setattr__(self, "category", cat_norm)
        object.__setattr__(self, "ticker", norm_ticker)
        object.__setattr__(self, "asset_class", asset_norm)
        object.__setattr__(self, "shares_delta", sh_f)
        object.__setattr__(self, "price_per_share", pr_f)
        object.__setattr__(self, "fee", fee_f)
        object.__setattr__(self, "cost_basis_delta", cb_f)
        object.__setattr__(self, "memo", memo_norm)
        object.__setattr__(self, "external_id", ext_norm)
        object.__setattr__(self, "raw_statement_payee", raw_payee_norm)
        object.__setattr__(self, "account_id", acct_id)
        object.__setattr__(self, "account_name", acct_name_norm)
        object.__setattr__(self, "account_type", acct_type_norm)
        object.__setattr__(self, "transfer_account_id", ta_id)
        object.__setattr__(self, "transfer_tx_id", ttx_id)
        object.__setattr__(self, "reconciled", reconciled_bool)
        object.__setattr__(self, "is_split", is_split_bool)
        object.__setattr__(self, "splits", splits_tuple)
        object.__setattr__(self, "entry_source", entry_src)
        object.__setattr__(self, "reconcile_status", rec_status)
        object.__setattr__(self, "superseded_by_tx_id", sup_id)
        object.__setattr__(self, "reconcile_bridge_window", bridge_norm)
        object.__setattr__(self, "raw_statement_fingerprint", raw_fp_norm)
        object.__setattr__(self, "raw_statement_amount", raw_stmt_amt)
        object.__setattr__(self, "fingerprint", fp_norm)
        object.__setattr__(self, "raw_action", raw_act_norm)
        object.__setattr__(self, "allow_zero_shares_basis_adjustment", allow_zero_sh_bool)
        object.__setattr__(self, "allow_negative_cost_basis_delta", allow_neg_cb_bool)
        object.__setattr__(self, "preserve_explicit_security_amount", preserve_sec_amt_bool)
        object.__setattr__(self, "recurrence_years", rec_yrs)
        object.__setattr__(self, "line_number", line_no)
        object.__setattr__(self, "source_tx_id", src_tid)
        object.__setattr__(self, "mirror_draft_index", mirror_idx)
        object.__setattr__(self, "sort_tie", tie_val)
        object.__setattr__(self, "ofx_tag", ofx_tag_norm)
        object.__setattr__(self, "raw_tx_type", raw_type_norm)

    def to_backup_transaction_dict(self, now_iso: str) -> Dict[str, Any]:
        """Serializes this draft into a `ebenezer_backup_v1` `transactions` row."""
        return {
            "id": int(self.source_tx_id or 0),
            "account_id": int(self.account_id or 0),
            "posted_date": self.posted_date,
            "tx_type": str(self.tx_type),
            "payee": self.payee,
            "amount": self.amount,
            "category": self.category,
            "ticker": self.ticker,
            "asset_class": self.asset_class,
            "shares_delta": self.shares_delta,
            "price_per_share": self.price_per_share,
            "fee": self.fee,
            "cost_basis_delta": float(
                self.cost_basis_delta if self.cost_basis_delta is not None else 0.0
            ),
            "transfer_account_id": self.transfer_account_id,
            "transfer_tx_id": self.transfer_tx_id,
            "reconciled": 1 if self.reconciled else 0,
            "is_split": 1 if self.is_split else 0,
            "entry_source": self.entry_source,
            "reconcile_status": self.reconcile_status,
            "superseded_by_tx_id": self.superseded_by_tx_id,
            "reconcile_bridge_window": self.reconcile_bridge_window,
            "memo": self.memo,
            "external_id": self.external_id,
            "fingerprint": self.fingerprint,
            "version": 1,
            "updated_at": now_iso,
        }


@dataclass(frozen=True)
class CanonicalStatementBatch:
    """Frozen batch of canonical register drafts emitted by an external import adapter."""

    source_format: str
    rows: Tuple[CanonicalRegisterDraft, ...] = ()
    spot_prices: Tuple[Tuple[str, str, float], ...] = ()
    profile_id: str = ""
    preamble_rows_skipped: int = 0
    headers: Tuple[str, ...] = ()
    resolved_mapping: Tuple[Tuple[str, str], ...] = ()
    multi_account_mode: bool = False

    def __post_init__(self) -> None:
        fmt_norm = normalize_nfc_text(self.source_format, strip=True).lower()
        if fmt_norm not in VALID_CANONICAL_IMPORT_SOURCES:
            raise ValueError(
                f"Unsupported canonical import source_format '{self.source_format}'. "
                f"Expected one of {sorted(VALID_CANONICAL_IMPORT_SOURCES)}."
            )
        if not isinstance(self.rows, Sequence) or isinstance(self.rows, (str, bytes)):
            raise ValueError("rows must be a sequence of CanonicalRegisterDraft instances.")
        rows_tuple = tuple(self.rows)
        for row in rows_tuple:
            if not isinstance(row, CanonicalRegisterDraft):
                raise ValueError("Every row in CanonicalStatementBatch must be a CanonicalRegisterDraft.")

        if not isinstance(self.spot_prices, Sequence) or isinstance(self.spot_prices, (str, bytes)):
            raise ValueError("spot_prices must be a sequence of (ticker, date, price) triples.")
        norm_spots = []
        for sp_idx, item in enumerate(self.spot_prices):
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise ValueError(f"spot_prices[{sp_idx + 1}] must be a (ticker, date, price) triple.")
            sym = normalize_nfc_text(item[0], strip=True).upper()
            if not sym:
                raise ValueError(f"spot_prices[{sp_idx + 1}] ticker cannot be empty.")
            sp_dt = validate_canonical_iso_date(item[1], f"spot_prices[{sp_idx + 1}].date")
            sp_px = _coerce_finite_float(item[2], f"spot_prices[{sp_idx + 1}].price")
            if sp_px <= 0.0:
                raise ValueError(f"spot_prices[{sp_idx + 1}].price must be > 0.")
            norm_spots.append((sym, sp_dt, sp_px))

        prof_norm = normalize_nfc_text(self.profile_id, strip=True).lower()
        preamble_val = _coerce_optional_int(self.preamble_rows_skipped, "preamble_rows_skipped") or 0
        if preamble_val < 0:
            raise ValueError("preamble_rows_skipped cannot be negative.")
        headers_tuple = tuple(normalize_nfc_text(h, strip=True) for h in self.headers)
        if isinstance(self.resolved_mapping, Mapping):
            mapping_items = tuple(
                (normalize_nfc_text(k, strip=True), normalize_nfc_text(v, strip=True))
                for k, v in self.resolved_mapping.items()
            )
        else:
            mapping_items = tuple(
                (normalize_nfc_text(k, strip=True), normalize_nfc_text(v, strip=True))
                for k, v in self.resolved_mapping
            )

        object.__setattr__(self, "source_format", fmt_norm)
        object.__setattr__(self, "rows", rows_tuple)
        object.__setattr__(self, "spot_prices", tuple(norm_spots))
        object.__setattr__(self, "profile_id", prof_norm)
        object.__setattr__(self, "preamble_rows_skipped", preamble_val)
        object.__setattr__(self, "headers", headers_tuple)
        object.__setattr__(self, "resolved_mapping", mapping_items)
        object.__setattr__(self, "multi_account_mode", bool(self.multi_account_mode))

    def resolved_mapping_dict(self) -> Dict[str, str]:
        """Returns a mutable copy of `resolved_mapping` for JSON serialization."""
        return dict(self.resolved_mapping)


__all__ = [
    "CanonicalRegisterDraft",
    "CanonicalSplitDraft",
    "CanonicalStatementBatch",
    "VALID_CANONICAL_IMPORT_SOURCES",
    "validate_canonical_iso_date",
]
