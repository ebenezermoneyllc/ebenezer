"""
Quicken Classic (Mac & Windows) and Multi-Account Register CSV/TSV Importer for Ebenezer Money.

Detects Quicken register exports and multi-account CSV/TSV tables, strips report preambles
and summary footers, groups multi-leg split transactions, deduplicates and links `[Counterpart]`
paired transfers across accounts, maps unselected transfer counterparts to category spend-tier
rules, and outputs canonical `ebenezer_backup_v1` dictionaries and `#archive-preview-dialog`
manifests.
"""

import csv
from datetime import date, datetime
import hashlib
import io
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ebenezer.canonical_import import (
    CanonicalStatementBatch,
)
from ebenezer.config import (
    ACCOUNT_OWNER_JOINT,
    ASSET_CLASS_CASH,
    INDIVIDUAL_ONLY_ACCOUNT_TYPES,
    INVESTMENT_ACCOUNT_TYPES,
    LEGACY_IMPORT_CATEGORY_ALIASES,
    PRIMARY_PORTFOLIO_ID,
    TX_TYPE_BALANCE_ADJUSTMENT,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    TX_TYPE_TRANSFER,
    VALID_ACCOUNT_OWNERS,
    VALID_ACCOUNT_TYPES,
)
from ebenezer.db.accounts_and_portfolios import (
    infer_account_owner_from_name,
    infer_account_type_from_name,
)
from ebenezer.db.categories_and_payees import (
    CANONICAL_NON_SPEND_SEED_KEYS,
    infer_standard_expense_category_and_tier,
    normalize_category_key,
    normalize_transfer_mirror_payee,
    normalize_unlinked_transfer_fields,
    spend_tier_for_unselected_account_type,
    unselected_account_category,
)
from ebenezer.db.connection import (
    count_unquoted_tabular_delimiters,
    utc_now_iso,
)
from ebenezer.moneydance_import import (
    finalize_archive_backup_dict,
    finalize_archive_canonical_drafts,
    preview_backup_import_dict,
)
from ebenezer.finance.date_utils import eastern_today
from ebenezer.ingestion import PAYEE_CATEGORY_KEYWORDS, normalize_imported_account_type
from ebenezer.progress_tracker import ProgressThrottler, progress_scope, update_progress
from ebenezer.ticker_metadata import infer_ticker_asset_class
from ebenezer.tx_type_inference import (
    CASH_DIV_ACTION_TOKENS,
    CASH_INTEREST_ACTION_TOKENS,
    infer_cash_tx_type,
    infer_tx_type,
    is_security_action_keyword,
)

MAX_TRANSFER_MATCH_DAYS: int = 5

_DATE_HEADERS = (
    "date",
    "posted_date",
    "transaction date",
    "posting date",
    "trade date",
    "settlement date",
)
_ACCOUNT_HEADERS = (
    "account",
    "account name",
    "account_name",
    "register",
    "account title",
)
_ACCOUNT_TYPE_HEADERS = (
    "account_type",
    "account type",
    "acct_type",
    "tax bucket",
    "account category",
)
_SPLIT_HEADERS = ("split",)
_PAYEE_HEADERS = (
    "payee",
    "description",
    "payee/security",
    "merchant",
    "name",
    "memo_payee",
)
_MEMO_HEADERS = (
    "memo/notes",
    "memo",
    "notes",
    "note",
    "details",
)
_CATEGORY_HEADERS = (
    "category",
    "category/tag",
)
_TAG_HEADERS = (
    "tags",
    "tag",
)
_CLR_HEADERS = (
    "clr",
    "status",
    "cleared",
    "reconciled",
)
_NUM_HEADERS = (
    "num",
    "check #",
    "check number",
    "reference",
    "ref",
    "external_id",
    "id",
    "fitid",
)
_AMOUNT_HEADERS = (
    "amount",
    "net amount",
    "transaction amount",
    "value",
    "cash",
    "inv. amt",
    "invest amt",
    "total",
)
_DEBIT_HEADERS = (
    "debit",
    "payment",
    "withdrawal",
    "outflow",
    "decrease",
    "amount debit",
)
_CREDIT_HEADERS = (
    "credit",
    "deposit",
    "inflow",
    "increase",
    "amount credit",
)
_ACTION_HEADERS = (
    "action",
    "tx_type",
    "trans type",
    "activity",
    "transaction action",
    "type",
)
_SECURITY_HEADERS = (
    "security",
    "security name",
    "security description",
)
_TICKER_HEADERS = (
    "ticker",
    "symbol",
    "quote/symbol",
)
_SHARES_HEADERS = (
    "shares",
    "quantity",
    "qty",
    "no. shares",
    "units",
    "shares_delta",
)
_PRICE_HEADERS = (
    "price",
    "quote/price",
    "price_per_share",
    "trade price",
    "unit price",
)
_COMMISSION_HEADERS = (
    "commission",
    "fee",
    "comm",
    "fees",
)

_TRANSFER_BRACKET_RE = re.compile(
    r"^\s*(?:(?:transfer|transfers|xfr)\s*(?::|to|from)?\s*)?\[([^\[\]]+)\](?:\s*/.*)?\s*$",
    re.IGNORECASE,
)
_SUMMARY_ROW_RE = re.compile(
    r"^\s*(?:overall\s+total|grand\s+total|net\s+total|total(?:\b|\s|:|-)|ending\s+balance|balance\s+forward|balance\s*$)",
    re.IGNORECASE,
)
_SEPARATOR_CELL_RE = re.compile(r"^[\-=_\s]+$")


def extract_quicken_transfer_target(raw_category: str) -> Optional[str]:
    """
    Extracts the counterpart account name from Quicken bracketed transfer categories
    such as `'[Checking]'`, `'[Vanguard Brokerage]'`, `'Transfer:[Savings]'`, or `'[Checking]/Tag'`.
    """
    if not isinstance(raw_category, str):
        return None
    match = _TRANSFER_BRACKET_RE.match(raw_category)
    if not match:
        return None
    target = " ".join(match.group(1).strip().split())
    return target if target else None


def parse_quicken_amount(
    raw: Any,
    *,
    line_number: Optional[int] = None,
    field_name: str = "Amount",
) -> Optional[float]:
    """
    Parses Quicken currency and share strings (`$1,234.56`, `-$1,234.56`, `($125.40)`,
    `(125.40)`, `+500.00`, trailing `-`, commas, and blank cells). Returns `None` on blank.
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        prefix = f"Line {line_number}: " if line_number is not None else ""
        raise ValueError(f"{prefix}Invalid {field_name} value {raw!r}.")
    s = str(raw).strip()
    if not s:
        return None

    compact = s.replace(" ", "").replace("\u00a0", "")
    is_neg = False
    if (compact.startswith("(") and compact.endswith(")")) or (
        compact.startswith("$(") and compact.endswith(")")
    ):
        is_neg = True
        compact = compact.replace("(", "", 1)[:-1]
    elif compact.endswith("-"):
        is_neg = True
        compact = compact[:-1]

    cleaned = compact.replace("$", "").replace(",", "")
    if cleaned.startswith("-"):
        is_neg = not is_neg
        cleaned = cleaned[1:]
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:]

    prefix = f"Line {line_number}: " if line_number is not None else ""
    if not cleaned:
        raise ValueError(f"{prefix}Invalid {field_name} value {raw!r}.")

    try:
        val = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"{prefix}Invalid {field_name} value {raw!r}.") from exc

    if not math.isfinite(val):
        raise ValueError(f"{prefix}{field_name} value {raw!r} must be finite.")

    if is_neg and val != 0.0:
        val = -val
    return 0.0 if val == 0.0 else val


def parse_quicken_date(raw_date: Any, *, line_number: Optional[int] = None) -> str:
    """
    Normalizes Quicken and register dates (`YYYY-MM-DD`, `M/D/YYYY`, `MM/DD/YYYY`,
    `M/D/YY`, `YYYY/MM/DD`) to strict ISO `YYYY-MM-DD`, raising a line-numbered
    `ValueError` when unparseable.
    """
    prefix = f"Line {line_number}: " if line_number is not None else ""
    if raw_date is None or isinstance(raw_date, bool):
        raise ValueError(f"{prefix}Transaction date cannot be empty.")

    s = str(raw_date).strip()
    if not s:
        raise ValueError(f"{prefix}Transaction date cannot be empty.")

    # Normalize Quicken space-padded slashes or apostrophe year separators (e.g. "3/ 5/2026" or "3/ 5'26")
    norm = re.sub(r"\s*/\s*", "/", s)
    norm = norm.replace("'", "/")

    # Take date prefix if timestamp suffix present (e.g., "2026-03-15 00:00:00")
    token = norm.split()[0] if " " in norm else norm

    m_iso = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})\Z", token)
    if m_iso:
        yr, mo, dy = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            return date(yr, mo, dy).isoformat()
        except ValueError as exc:
            raise ValueError(f"{prefix}Invalid calendar date {raw_date!r}: {exc}") from exc

    m_ymd_slash = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})\Z", token)
    if m_ymd_slash:
        yr, mo, dy = int(m_ymd_slash.group(1)), int(m_ymd_slash.group(2)), int(m_ymd_slash.group(3))
        try:
            return date(yr, mo, dy).isoformat()
        except ValueError as exc:
            raise ValueError(f"{prefix}Invalid calendar date {raw_date!r}: {exc}") from exc

    m_mdy = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})\Z", token)
    if m_mdy:
        mo, dy, yr_raw = int(m_mdy.group(1)), int(m_mdy.group(2)), m_mdy.group(3)
        if len(yr_raw) == 2:
            yr_two = int(yr_raw)
            yr = 2000 + yr_two if yr_two <= 68 else 1900 + yr_two
        else:
            yr = int(yr_raw)
        try:
            return date(yr, mo, dy).isoformat()
        except ValueError as exc:
            raise ValueError(f"{prefix}Invalid calendar date {raw_date!r}: {exc}") from exc

    for fmt in ("%d-%b-%Y", "%b %d, %Y"):
        try:
            return datetime.strptime(norm, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    raise ValueError(
        f"{prefix}Unrecognized transaction date {raw_date!r}. "
        "Expected YYYY-MM-DD, M/D/YYYY, M/D/YY, or YYYY/MM/DD."
    )


def _locate_quicken_header(clean_text: str) -> Optional[Tuple[int, str, List[str]]]:
    """
    Scans initial lines of `clean_text` (skipping report titles, date-range subtitles,
    and blank preamble lines) to locate `(header_line_index_0based, delimiter, raw_headers)`.
    Returns `None` if no valid multi-account / Quicken register header row is found.
    """
    lines = clean_text.splitlines()
    scan_limit = min(len(lines), 40)
    date_set = set(_DATE_HEADERS)
    acct_set = set(_ACCOUNT_HEADERS)
    val_set = (
        set(_AMOUNT_HEADERS)
        | set(_DEBIT_HEADERS)
        | set(_CREDIT_HEADERS)
        | set(_SHARES_HEADERS)
        | set(_ACTION_HEADERS)
    )

    for idx in range(scan_limit):
        raw_line = lines[idx]
        if not raw_line.strip():
            continue
        tabs, commas = count_unquoted_tabular_delimiters(raw_line)
        if tabs == 0 and commas == 0:
            continue

        candidates = ["\t", ","] if tabs >= commas and tabs > 0 else ([",", "\t"] if tabs > 0 else [","])
        for delim in candidates:
            try:
                parsed = next(csv.reader([raw_line], delimiter=delim))
            except csv.Error:
                continue
            lower_cols = {c.lstrip("\ufeff").strip().lower() for c in parsed if c.lstrip("\ufeff").strip()}
            if (lower_cols & date_set) and (lower_cols & acct_set) and (lower_cols & val_set):
                return idx, delim, [c.lstrip("\ufeff") for c in parsed]

    return None


def _build_column_map(raw_headers: List[str]) -> Dict[str, Optional[int]]:
    lower_to_idx: Dict[str, int] = {}
    for idx, h in enumerate(raw_headers):
        norm = h.strip().lower()
        if norm and norm not in lower_to_idx:
            lower_to_idx[norm] = idx

    def _find(candidates: Tuple[str, ...], exclude: Set[int] = frozenset()) -> Optional[int]:
        for cand in candidates:
            if cand in lower_to_idx and lower_to_idx[cand] not in exclude:
                return lower_to_idx[cand]
        return None

    used: Set[int] = set()

    def _claim(candidates: Tuple[str, ...]) -> Optional[int]:
        found = _find(candidates, used)
        if found is not None:
            used.add(found)
        return found

    split_col = _claim(_SPLIT_HEADERS)
    date_col = _claim(_DATE_HEADERS)
    account_col = _claim(_ACCOUNT_HEADERS)
    account_type_col = _claim(_ACCOUNT_TYPE_HEADERS)
    action_col = _claim(_ACTION_HEADERS)
    payee_col = _claim(_PAYEE_HEADERS)
    security_col = _claim(_SECURITY_HEADERS)
    ticker_col = _claim(_TICKER_HEADERS)
    shares_col = _claim(_SHARES_HEADERS)
    price_col = _claim(_PRICE_HEADERS)
    commission_col = _claim(_COMMISSION_HEADERS)
    category_col = _claim(_CATEGORY_HEADERS)
    memo_col = _claim(_MEMO_HEADERS)
    tag_col = _claim(_TAG_HEADERS)
    clr_col = _claim(_CLR_HEADERS)
    num_col = _claim(_NUM_HEADERS)
    amount_col = _claim(_AMOUNT_HEADERS)
    debit_col = _claim(_DEBIT_HEADERS)
    credit_col = _claim(_CREDIT_HEADERS)

    leading_unnamed_col: Optional[int] = (
        0 if raw_headers and not raw_headers[0].strip() and 0 not in used else None
    )

    return {
        "split": split_col,
        "leading_unnamed": leading_unnamed_col,
        "date": date_col,
        "account": account_col,
        "account_type": account_type_col,
        "action": action_col,
        "payee": payee_col,
        "security": security_col,
        "ticker": ticker_col,
        "shares": shares_col,
        "price": price_col,
        "commission": commission_col,
        "category": category_col,
        "memo": memo_col,
        "tag": tag_col,
        "clr": clr_col,
        "num": num_col,
        "amount": amount_col,
        "debit": debit_col,
        "credit": credit_col,
    }


def _cell(row: List[str], col_idx: Optional[int], num_headers: int = 0) -> str:
    if col_idx is None or col_idx < 0 or col_idx >= len(row) or row[col_idx] is None:
        return ""
    if (
        num_headers > 0
        and col_idx == num_headers - 1
        and len(row) > num_headers
        and re.match(r"^\s*[\(\+\-\$]*\d{1,3}\s*$", row[col_idx])
        and all(re.match(r"^\s*\d{3}(?:\.\d+)?\)?\s*$", extra or "") for extra in row[num_headers:])
    ):
        return ",".join(c.strip() for c in row[col_idx:])
    return row[col_idx].strip()


def _is_separator_or_summary_row(
    row: List[str],
    col_map: Dict[str, Optional[int]],
) -> bool:
    non_empty = [c.strip() for c in row if c and c.strip()]
    if not non_empty:
        return True
    if all(_SEPARATOR_CELL_RE.match(c) is not None for c in non_empty):
        return True

    raw_date = _cell(row, col_map["date"])
    if raw_date and _SUMMARY_ROW_RE.match(raw_date):
        return True

    if not raw_date:
        for check_key in ("split", "leading_unnamed", "account", "payee", "category"):
            val = _cell(row, col_map[check_key])
            if val and _SUMMARY_ROW_RE.match(val):
                return True
        first_text = non_empty[0]
        if _SUMMARY_ROW_RE.match(first_text):
            return True

    return False


def _slugify_account_key(name: str, used_keys: Set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "account"
    base = base[:56]
    if base not in used_keys:
        used_keys.add(base)
        return base
    seq = 2
    while True:
        cand = f"{base}_{seq}"
        if cand not in used_keys:
            used_keys.add(cand)
            return cand
        seq += 1


def _map_quicken_category(
    raw_category: str,
    payee: str,
    is_inflow: bool,
    seeded_category_rules: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Maps a Quicken category/tag string:
      - Uncategorized rows fall back to payee keyword heuristics (`PAYEE_CATEGORY_KEYWORDS`).
      - Inflows map to Ebenezer Money's statutory tax/income buckets (`dividend`, `interest`,
        `social_security`, `pension`, `rmd`, `roth_conversion`, `salary`, `opening`, `other_inflow`).
      - Expense categories preserve the user's exact hierarchical `Parent: Subcategory` path
        (`auto:fuel` with `display_name = "Auto: Fuel"`), seeding initial `flow_group` in `category_rules`.
    """
    cat_no_tag = raw_category.split("/", 1)[0].strip() if raw_category else ""
    lower_cat = cat_no_tag.lower()
    if lower_cat in ("", "uncategorized", "not categorized", "none", "--split--", "split"):
        lower_p = payee.lower()
        for kw, mapped in PAYEE_CATEGORY_KEYWORDS.items():
            if kw in lower_p:
                return mapped
        return "salary" if is_inflow else "uncategorized"

    if is_inflow:
        if re.search(r"divid|\bdiv\b|cap\s*gain", lower_cat):
            return "dividend"
        if re.search(r"interest|\bint\b|yield", lower_cat):
            return "interest"
        if re.search(r"social\s*security|\bssa\b|\bssdi\b", lower_cat):
            return "social_security"
        if re.search(r"pension|annuit|retirement\s*income|ira\s*distrib|401k\s*distrib", lower_cat):
            return "pension"
        if re.search(r"\brmd\b|required\s*minimum", lower_cat):
            return "rmd"
        if re.search(r"roth\s*conversion", lower_cat):
            return "roth_conversion"
        if re.search(
            r"reimb|refund|rebate|reward|cash\s*back|cashback|gift|tax\s*refund|other_inflow",
            lower_cat,
        ):
            return "other_inflow"
        if re.search(r"salar|wage|paycheck|payroll|w-2|earned\s*income|bonus", lower_cat):
            return "salary"
        if lower_cat == "income":
            return "salary"
        if "opening" in lower_cat:
            return "opening"
        return "other_inflow"

    if lower_cat == "opening" or "opening balance" in lower_cat:
        return "opening"

    orig_parts = [" ".join(p.strip().split()) for p in cat_no_tag.split(":") if p.strip()]
    if orig_parts:
        display_label = ": ".join(orig_parts)
        try:
            cat_key = normalize_category_key(display_label)
        except ValueError:
            cat_key = "uncategorized"
        cat_key = LEGACY_IMPORT_CATEGORY_ALIASES.get(cat_key, cat_key)
        if cat_key in CANONICAL_NON_SPEND_SEED_KEYS and cat_key != "capex":
            cat_key = f"{cat_key}_expense"
        if seeded_category_rules is not None and cat_key not in CANONICAL_NON_SPEND_SEED_KEYS:
            if cat_key not in seeded_category_rules:
                _, inferred_tier = infer_standard_expense_category_and_tier(display_label)
                seeded_category_rules[cat_key] = (inferred_tier, display_label)
        return cat_key
    return "uncategorized"


def _resolve_security_symbol(
    raw_ticker: str,
    raw_security: str,
    fallback_by_sec_name: Dict[str, str],
    used_fallback_syms: Set[str],
) -> str:
    clean_sym = re.sub(r"\s+", "", (raw_ticker or "").strip().upper())
    if clean_sym.startswith("^"):
        clean_sym = clean_sym[1:]
    if clean_sym and clean_sym not in ("NONE", "N/A", "NULL", "CASH"):
        return clean_sym

    sec_text = (raw_security or "").strip()
    if sec_text:
        m_paren = re.search(r"[\(\[]([A-Z]{1,5})[\)\]]\s*$", sec_text)
        if m_paren:
            cand = m_paren.group(1)
            if cand != "CASH":
                return cand
        if re.match(r"^[A-Z]{1,5}\Z", sec_text):
            if sec_text != "CASH":
                return sec_text

        key_lower = sec_text.lower()
        if key_lower in fallback_by_sec_name:
            return fallback_by_sec_name[key_lower]

        slug = re.sub(r"[^A-Z0-9]+", "_", sec_text.upper()).strip("_")[:12] or "SEC"
        candidate = f"MD_{slug}"
        seq = 2
        while candidate in used_fallback_syms:
            candidate = f"MD_{slug[:9]}_{seq}"
            seq += 1
        used_fallback_syms.add(candidate)
        fallback_by_sec_name[key_lower] = candidate
        return candidate

    return ""


def _parse_reconciled(raw_clr: str) -> int:
    return 1 if str(raw_clr or "").strip().lower() in {"r", "x", "1", "true", "yes", "reconciled"} else 0


def _extract_row_cash_amount(
    row: List[str],
    col_map: Dict[str, Optional[int]],
    line_number: int,
    num_headers: int = 0,
) -> Optional[float]:
    raw_amt = _cell(row, col_map["amount"], num_headers=num_headers)
    if raw_amt:
        return parse_quicken_amount(raw_amt, line_number=line_number, field_name="Amount")

    raw_debit = _cell(row, col_map["debit"], num_headers=num_headers)
    raw_credit = _cell(row, col_map["credit"], num_headers=num_headers)
    if raw_debit or raw_credit:
        d_val = parse_quicken_amount(raw_debit, line_number=line_number, field_name="Debit/Payment") or 0.0
        c_val = parse_quicken_amount(raw_credit, line_number=line_number, field_name="Credit/Deposit") or 0.0
        return round(abs(c_val) - abs(d_val), 2)

    return None


def _parse_quicken_records(text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Parses `text` into `(discovered_accounts, parsed_transactions)` prior to account
    selection or transfer pairing. Raises `ValueError` (with line numbers) on invalid input.
    """
    if not isinstance(text, str):
        raise ValueError("Quicken CSV/TSV input must be text.")
    clean = text.lstrip("\ufeff")
    if not clean.strip():
        raise ValueError("Quicken CSV/TSV file cannot be empty.")
    if "\x00" in clean or clean.startswith("PK\x03\x04") or clean.startswith("%PDF-"):
        raise ValueError(
            "Binary file detected (such as Excel .xlsx or PDF). Export as plain-text .csv or .tsv first."
        )

    located = _locate_quicken_header(clean)
    if located is None:
        raise ValueError(
            "Could not locate a Quicken or multi-account register header row with 'Date', 'Account', and 'Amount'."
        )

    header_line_idx, delimiter, raw_headers = located
    col_map = _build_column_map(raw_headers)
    lines = clean.splitlines()
    total_body_lines = max(1, len(lines) - (header_line_idx + 1))
    body_text = "\n".join(lines[header_line_idx + 1 :])
    reader = csv.reader(io.StringIO(body_text), delimiter=delimiter)
    parse_throttler = ProgressThrottler(every_n=250)

    raw_entries: List[Dict[str, Any]] = []
    current_parent: Optional[Dict[str, Any]] = None
    last_account_name: str = ""

    acct_order: List[str] = []
    acct_display_by_lower: Dict[str, str] = {}
    acct_explicit_type_by_lower: Dict[str, str] = {}
    acct_has_sec_by_lower: Dict[str, bool] = {}

    def _register_account(acct_name: str, raw_acct_type: str, line_num: int) -> str:
        norm_name = " ".join(acct_name.strip().split())
        low = norm_name.lower()
        if low not in acct_display_by_lower:
            acct_display_by_lower[low] = norm_name
            acct_order.append(low)
        if raw_acct_type:
            norm_t = normalize_imported_account_type(raw_acct_type)
            prev_t = acct_explicit_type_by_lower.get(low)
            if prev_t and prev_t != norm_t:
                raise ValueError(
                    f"Line {line_num}: Conflicting account types '{prev_t}' vs '{norm_t}' for account '{norm_name}'."
                )
            acct_explicit_type_by_lower[low] = norm_t
        return low

    while True:
        row_start_line = header_line_idx + 1 + reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            err_line = header_line_idx + 1 + max(1, reader.line_num)
            raise ValueError(f"Line {err_line}: Malformed CSV/TSV row ({exc}).") from exc

        line_num = header_line_idx + 1 + reader.line_num
        parse_throttler.tick(
            min(reader.line_num, total_body_lines),
            total_body_lines,
            lambda c, t: f"Parsing Quicken export ({c:,} of {t:,} rows)…",
            phase="quicken_parse",
        )

        if not row or all(not str(c or "").strip() for c in row):
            continue

        if _is_separator_or_summary_row(row, col_map):
            current_parent = None
            continue

        split_cell = _cell(row, col_map["split"]).lower()
        lead_cell = _cell(row, col_map["leading_unnamed"]).lower()
        is_explicit_split_child = split_cell == "s" or lead_cell == "s"

        raw_date = _cell(row, col_map["date"])
        raw_acct = _cell(row, col_map["account"])
        raw_acct_type = _cell(row, col_map["account_type"])
        raw_action = _cell(row, col_map["action"])
        raw_payee = _cell(row, col_map["payee"])
        raw_sec = _cell(row, col_map["security"])
        raw_ticker = _cell(row, col_map["ticker"])
        raw_shares = _cell(row, col_map["shares"])
        raw_price = _cell(row, col_map["price"])
        raw_comm = _cell(row, col_map["commission"])
        raw_cat = _cell(row, col_map["category"])
        raw_memo = _cell(row, col_map["memo"])
        raw_tag = _cell(row, col_map["tag"])
        raw_clr = _cell(row, col_map["clr"])
        raw_num = _cell(row, col_map["num"])

        cash_amt = _extract_row_cash_amount(row, col_map, line_num, num_headers=len(raw_headers))

        non_empty_cells = [str(c).strip() for c in row if c and str(c).strip()]
        if (
            len(non_empty_cells) == 1
            and cash_amt is None
            and not raw_shares
            and not is_explicit_split_child
        ):
            # Skip single-cell Quicken report section banners (e.g. "INFLOWS", "OUTFLOWS")
            # unless the sole cell is an actual date missing required columns.
            sole_is_date = False
            if raw_date:
                try:
                    parse_quicken_date(raw_date)
                    sole_is_date = True
                except ValueError:
                    sole_is_date = False
            if not sole_is_date:
                if raw_acct and not raw_date:
                    _register_account(raw_acct, raw_acct_type, line_num)
                    last_account_name = " ".join(raw_acct.strip().split())
                current_parent = None
                continue

        # Child split row detection: explicit "S" marker OR blank Date directly under a parent row
        if is_explicit_split_child or not raw_date:
            if not is_explicit_split_child and not raw_date:
                # Section banner row in grouped Quicken report (Account name alone, no Amount/Shares)
                if raw_acct and cash_amt is None and not raw_shares and not raw_cat:
                    _register_account(raw_acct, raw_acct_type, line_num)
                    last_account_name = " ".join(raw_acct.strip().split())
                    current_parent = None
                    continue
                if current_parent is None:
                    raise ValueError(
                        f"Line {row_start_line}: Transaction date cannot be empty unless attached to a parent split row."
                    )

            if current_parent is None:
                raise ValueError(
                    f"Line {line_num}: Split child row ('S') encountered without a preceding parent transaction."
                )

            leg_memo = raw_memo
            if raw_tag:
                leg_memo = f"{leg_memo} [{raw_tag}]".strip() if leg_memo else f"[{raw_tag}]"

            if cash_amt is None or abs(float(cash_amt)) < 0.005:
                if leg_memo and not current_parent["memo"]:
                    current_parent["memo"] = leg_memo
                continue

            current_parent["child_legs"].append(
                {
                    "line_number": line_num,
                    "amount": round(float(cash_amt), 2),
                    "raw_category": raw_cat,
                    "payee": raw_payee,
                    "memo": leg_memo,
                }
            )
            continue

        # Parent / top-level transaction row
        posted_date = parse_quicken_date(raw_date, line_number=line_num)
        eff_acct_name = raw_acct or last_account_name
        if not eff_acct_name:
            raise ValueError(f"Line {line_num}: Account name cannot be empty.")

        acct_lower = _register_account(eff_acct_name, raw_acct_type, line_num)
        last_account_name = acct_display_by_lower[acct_lower]

        # Skip voided Quicken checks (**VOID** / VOID:) with blank or $0.00 amount
        if (
            raw_payee
            and re.search(r"(?:^\*\*void\*\*|^void\b|\bvoided\b)", raw_payee.strip(), re.IGNORECASE)
            and (cash_amt is None or abs(float(cash_amt)) < 0.005)
            and not raw_shares
        ):
            current_parent = None
            continue

        shares_val = (
            parse_quicken_amount(raw_shares, line_number=line_num, field_name="Shares")
            if raw_shares
            else None
        )
        price_val = (
            parse_quicken_amount(raw_price, line_number=line_num, field_name="Price")
            if raw_price
            else None
        )
        comm_val = (
            parse_quicken_amount(raw_comm, line_number=line_num, field_name="Commission")
            if raw_comm
            else None
        )

        memo_full = raw_memo
        if raw_tag:
            memo_full = f"{memo_full} [{raw_tag}]".strip() if memo_full else f"[{raw_tag}]"

        entry: Dict[str, Any] = {
            "line_number": line_num,
            "acct_lower": acct_lower,
            "posted_date": posted_date,
            "date_obj": date.fromisoformat(posted_date),
            "raw_action": raw_action,
            "raw_payee": raw_payee,
            "raw_security": raw_sec,
            "raw_ticker": raw_ticker,
            "shares_val": shares_val,
            "price_val": price_val,
            "comm_val": comm_val,
            "cash_amt": round(float(cash_amt), 2) if cash_amt is not None else None,
            "raw_category": raw_cat,
            "memo": memo_full,
            "reconciled": _parse_reconciled(raw_clr),
            "check_num": raw_num,
            "child_legs": [],
        }
        raw_entries.append(entry)
        current_parent = entry

    used_acct_keys: Set[str] = set()
    acct_key_by_lower: Dict[str, str] = {}
    for low in sorted(acct_order):
        disp = acct_display_by_lower[low]
        acct_key_by_lower[low] = _slugify_account_key(disp, used_acct_keys)

    fallback_by_sec_name: Dict[str, str] = {}
    used_fallback_syms: Set[str] = set()
    parsed_txs: List[Dict[str, Any]] = []

    for entry in raw_entries:
        line_num = int(entry["line_number"])
        acct_lower = str(entry["acct_lower"])
        acct_key = acct_key_by_lower[acct_lower]
        acct_name = acct_display_by_lower[acct_lower]
        act_norm = str(entry["raw_action"] or "").strip().lower()
        raw_cat = str(entry["raw_category"] or "").strip()
        raw_payee = str(entry["raw_payee"] or "").strip()
        raw_sec = str(entry["raw_security"] or "").strip()
        raw_ticker = str(entry["raw_ticker"] or "").strip()
        shares_val = entry["shares_val"]
        price_val = float(entry["price_val"] or 0.0)
        fee_val = round(abs(float(entry["comm_val"] or 0.0)), 2)
        cash_amt = entry["cash_amt"]
        child_legs: List[Dict[str, Any]] = entry["child_legs"]

        is_sec_action = is_security_action_keyword(act_norm)
        has_sec_fields = bool(
            (raw_ticker or raw_sec)
            and shares_val is not None
            and abs(float(shares_val)) > 1e-9
            and act_norm not in CASH_DIV_ACTION_TOKENS
            and act_norm not in CASH_INTEREST_ACTION_TOKENS
        )

        # 1. Investment security transaction (Buy, Sell, ReinvDiv, ShrsIn, ShrsOut, StkSplit)
        if is_sec_action or has_sec_fields:
            sym = _resolve_security_symbol(raw_ticker, raw_sec, fallback_by_sec_name, used_fallback_syms)
            if not sym:
                raise ValueError(
                    f"Line {line_num}: Investment action '{entry['raw_action'] or 'trade'}' requires a Ticker or Security name."
                )
            if shares_val is None or abs(float(shares_val)) <= 1e-9:
                raise ValueError(
                    f"Line {line_num}: Investment action '{entry['raw_action'] or sym}' requires non-zero Shares."
                )

            acct_has_sec_by_lower[acct_lower] = True
            sh_abs = round(abs(float(shares_val)), 6)
            sec_label = raw_sec or sym
            payee = raw_payee or f"{entry['raw_action'] or 'Trade'} — {sec_label}"
            xfer_target_name = extract_quicken_transfer_target(raw_cat)
            xfer_target_key = (
                acct_key_by_lower.get(xfer_target_name.lower()) if xfer_target_name else None
            )

            if is_sec_action:
                sec_infer_amt: Optional[float] = cash_amt
            elif cash_amt is not None and abs(float(cash_amt)) > 0.0:
                sec_infer_amt = (
                    -abs(float(cash_amt)) if float(shares_val) > 0.0 else abs(float(cash_amt))
                )
            else:
                sec_infer_amt = 0.0

            tx_t = infer_tx_type(
                raw_action=act_norm if is_sec_action else "",
                ticker=sym,
                shares_delta=float(shares_val),
                price_per_share=abs(price_val),
                amount=sec_infer_amt,
            )

            if tx_t == TX_TYPE_REINVEST_DIV:
                cat = "dividend"
                sh_delta = sh_abs
                reinv_dollars = (
                    abs(float(cash_amt))
                    if cash_amt is not None and abs(float(cash_amt)) > 0.0
                    else round(sh_abs * abs(price_val) + fee_val, 2)
                )
                unit_p = (
                    round(abs(price_val), 6)
                    if abs(price_val) > 0.0
                    else (round(reinv_dollars / sh_abs, 6) if sh_abs > 0.0 else 0.0)
                )
                eff_amt = 0.0
                basis_delta = round(reinv_dollars, 2)
                eff_fee = 0.0
            elif tx_t == TX_TYPE_STOCK_SPLIT:
                cat = "adjustment"
                sh_delta = round(float(shares_val), 6)
                unit_p = 0.0
                eff_amt = 0.0
                basis_delta = 0.0
                eff_fee = 0.0
            elif tx_t == TX_TYPE_SHARES_IN:
                raw_cat_low = raw_cat.strip().lower()
                cue_text = f"{act_norm} {raw_payee} {entry.get('memo') or ''}".lower()
                is_transfer_cue = bool(
                    xfer_target_name
                    or any(kw in cue_text for kw in ("transfer", "rollover", "xfer", "journal"))
                )
                norm_raw_cat_low = LEGACY_IMPORT_CATEGORY_ALIASES.get(raw_cat_low, raw_cat_low)
                is_explicit_opening = (
                    norm_raw_cat_low in ("opening", "opening balance")
                    or (
                        not is_transfer_cue
                        and (
                            "opening" in act_norm
                            or bool(
                                re.search(
                                    r"\bopening\b",
                                    f"{raw_payee} {entry.get('memo') or ''}".lower(),
                                )
                            )
                        )
                    )
                )
                if is_explicit_opening:
                    cat = "opening"
                elif norm_raw_cat_low in (
                    "contribution",
                    "nondeductible_ira_contribution",
                    "employer_match",
                ):
                    cat = norm_raw_cat_low
                else:
                    cat = "transfer"
                sh_delta = sh_abs
                basis_delta = (
                    round(abs(float(cash_amt)), 2)
                    if cash_amt is not None and abs(float(cash_amt)) > 0.0
                    else round(sh_abs * abs(price_val), 2)
                )
                unit_p = (
                    round(abs(price_val), 6)
                    if abs(price_val) > 0.0
                    else (round(basis_delta / sh_abs, 6) if basis_delta > 0.0 else 0.0)
                )
                eff_amt = 0.0
                eff_fee = 0.0
            elif tx_t == TX_TYPE_SHARES_OUT:
                cat = "transfer"
                sh_delta = -sh_abs
                unit_p = 0.0
                eff_amt = 0.0
                basis_delta = 0.0
                eff_fee = 0.0
            elif tx_t == TX_TYPE_SELL:
                cat = "investment"
                sh_delta = -sh_abs
                eff_amt = (
                    round(abs(float(cash_amt)), 2)
                    if cash_amt is not None and abs(float(cash_amt)) > 0.0
                    else round(max(0.0, sh_abs * abs(price_val) - fee_val), 2)
                )
                unit_p = (
                    round(abs(price_val), 6)
                    if abs(price_val) > 0.0
                    else (round((eff_amt + fee_val) / sh_abs, 6) if sh_abs > 0.0 else 0.0)
                )
                basis_delta = 0.0
                eff_fee = fee_val
            else:
                # Buy / Bought / BuyX
                cat = "investment"
                sh_delta = sh_abs
                gross_cost = (
                    round(abs(float(cash_amt)), 2)
                    if cash_amt is not None and abs(float(cash_amt)) > 0.0
                    else round(sh_abs * abs(price_val) + fee_val, 2)
                )
                eff_amt = -gross_cost if gross_cost > 0.0 else 0.0
                unit_p = (
                    round(abs(price_val), 6)
                    if abs(price_val) > 0.0
                    else (round(max(0.0, gross_cost - fee_val) / sh_abs, 6) if sh_abs > 0.0 else 0.0)
                )
                basis_delta = gross_cost
                eff_fee = fee_val

            x_xfer_leg: Optional[Dict[str, Any]] = None
            if (
                xfer_target_name
                and xfer_target_key != acct_key
                and act_norm in ("buyx", "boughtx", "sellx", "soldx")
                and abs(eff_amt) >= 0.005
            ):
                # BuyX pulls +gross_cost into brokerage from [Counterpart]; SellX sweeps -proceeds to [Counterpart]
                x_xfer_leg = {
                    "amount": round(-eff_amt, 2),
                    "target_name": xfer_target_name,
                    "target_key": xfer_target_key,
                    "memo": entry["memo"],
                }

            parsed_txs.append(
                {
                    "kind": "security",
                    "line_number": line_num,
                    "acct_key": acct_key,
                    "acct_name": acct_name,
                    "posted_date": entry["posted_date"],
                    "date_obj": entry["date_obj"],
                    "tx_type": tx_t,
                    "payee": payee,
                    "amount": eff_amt,
                    "category": cat,
                    "ticker": sym,
                    "asset_class": infer_ticker_asset_class(sym),
                    "shares_delta": sh_delta,
                    "price_per_share": unit_p,
                    "fee": eff_fee,
                    "cost_basis_delta": basis_delta,
                    "reconciled": entry["reconciled"],
                    "memo": entry["memo"],
                    "check_num": entry["check_num"],
                    "x_xfer_leg": x_xfer_leg,
                }
            )
            continue

        # 2. Cash dividend / interest actions on investment registers (Div, IntInc)
        if act_norm in CASH_DIV_ACTION_TOKENS or act_norm in CASH_INTEREST_ACTION_TOKENS:
            if raw_ticker or raw_sec:
                acct_has_sec_by_lower[acct_lower] = True
            amt_val = round(float(cash_amt or 0.0), 2)
            if act_norm in CASH_DIV_ACTION_TOKENS:
                eff_amt = abs(amt_val)
                tx_t = infer_tx_type(raw_action=act_norm, amount=eff_amt)
                cat = "dividend"
                sec_lbl = raw_sec or raw_ticker
                payee = raw_payee or (f"Dividend — {sec_lbl}" if sec_lbl else "Dividend Income")
            else:
                is_margin_exp = act_norm.startswith("margint") or amt_val < 0.0
                eff_amt = -abs(amt_val) if is_margin_exp else abs(amt_val)
                tx_t = infer_tx_type(
                    raw_action=act_norm,
                    amount=eff_amt,
                    zero_amount_cash_out=is_margin_exp,
                )
                cat = "investment" if is_margin_exp else "interest"
                payee = raw_payee or ("Margin Interest" if is_margin_exp else "Interest Income")

            xfer_target_name = extract_quicken_transfer_target(raw_cat)
            xfer_target_key = (
                acct_key_by_lower.get(xfer_target_name.lower()) if xfer_target_name else None
            )
            x_xfer_leg = None
            if (
                xfer_target_name
                and xfer_target_key != acct_key
                and act_norm.endswith("x")
                and abs(eff_amt) >= 0.005
            ):
                x_xfer_leg = {
                    "amount": round(-eff_amt, 2),
                    "target_name": xfer_target_name,
                    "target_key": xfer_target_key,
                    "memo": entry["memo"],
                }

            parsed_txs.append(
                {
                    "kind": "cash",
                    "line_number": line_num,
                    "acct_key": acct_key,
                    "acct_name": acct_name,
                    "posted_date": entry["posted_date"],
                    "date_obj": entry["date_obj"],
                    "explicit_tx_type": tx_t,
                    "payee": payee,
                    "amount": eff_amt,
                    "raw_category": cat,
                    "transfer_target_name": None,
                    "transfer_target_key": None,
                    "reconciled": entry["reconciled"],
                    "memo": entry["memo"],
                    "check_num": entry["check_num"],
                    "x_xfer_leg": x_xfer_leg,
                }
            )
            continue

        # 3. Multi-leg split transaction
        if child_legs:
            legs_sum = round(sum(float(lg["amount"]) for lg in child_legs), 2)
            parent_amt = round(float(cash_amt), 2) if cash_amt is not None else legs_sum
            diff = round(parent_amt - legs_sum, 2)
            normalized_legs: List[Dict[str, Any]] = [dict(lg) for lg in child_legs]
            if abs(diff) > 0.0:
                if abs(diff) <= 0.05 and normalized_legs:
                    normalized_legs[-1]["amount"] = round(float(normalized_legs[-1]["amount"]) + diff, 2)
                else:
                    normalized_legs.append(
                        {
                            "line_number": line_num,
                            "amount": diff,
                            "raw_category": "other_inflow" if diff > 0.0 else "uncategorized",
                            "payee": raw_payee,
                            "memo": "Unallocated split remainder",
                        }
                    )
            normalized_legs = [lg for lg in normalized_legs if abs(float(lg["amount"])) >= 0.005]
            if not normalized_legs:
                continue

            # Enrich transfer targets on each leg
            enriched_legs: List[Dict[str, Any]] = []
            for lg in normalized_legs:
                t_name = extract_quicken_transfer_target(str(lg["raw_category"]))
                t_key = acct_key_by_lower.get(t_name.lower()) if t_name else None
                enriched_legs.append(
                    {
                        **lg,
                        "transfer_target_name": t_name,
                        "transfer_target_key": t_key,
                    }
                )

            if len(enriched_legs) == 1:
                sole = enriched_legs[0]
                sole_payee = raw_payee or sole["payee"] or sole["raw_category"] or (
                    "Deposit" if parent_amt >= 0.0 else "Expense"
                )
                parsed_txs.append(
                    {
                        "kind": "cash",
                        "line_number": line_num,
                        "acct_key": acct_key,
                        "acct_name": acct_name,
                        "posted_date": entry["posted_date"],
                        "date_obj": entry["date_obj"],
                        "explicit_tx_type": None,
                        "payee": sole_payee,
                        "amount": parent_amt,
                        "raw_category": str(sole["raw_category"]),
                        "transfer_target_name": sole["transfer_target_name"],
                        "transfer_target_key": sole["transfer_target_key"],
                        "reconciled": entry["reconciled"],
                        "memo": entry["memo"] or str(sole["memo"]),
                        "check_num": entry["check_num"],
                        "x_xfer_leg": None,
                    }
                )
            else:
                parent_payee = (
                    raw_payee
                    or next((str(lg["payee"]) for lg in enriched_legs if lg["payee"]), "")
                    or ("Split Deposit" if parent_amt >= 0.0 else "Split Entry")
                )
                parsed_txs.append(
                    {
                        "kind": "split",
                        "line_number": line_num,
                        "acct_key": acct_key,
                        "acct_name": acct_name,
                        "posted_date": entry["posted_date"],
                        "date_obj": entry["date_obj"],
                        "payee": parent_payee,
                        "amount": parent_amt,
                        "legs": enriched_legs,
                        "reconciled": entry["reconciled"],
                        "memo": entry["memo"],
                        "check_num": entry["check_num"],
                    }
                )
            continue

        # 4. Standard single-line cash / transfer / opening balance row
        if cash_amt is None:
            raise ValueError(f"Line {line_num}: Missing transaction Amount.")

        xfer_target_name = extract_quicken_transfer_target(raw_cat)
        xfer_target_key = (
            acct_key_by_lower.get(xfer_target_name.lower()) if xfer_target_name else None
        )
        explicit_tx_t: Optional[str] = None
        lower_payee = raw_payee.lower()
        lower_cat = raw_cat.lower()

        if (
            act_norm == TX_TYPE_OPENING_CASH
            or "opening balance" in lower_payee
            or LEGACY_IMPORT_CATEGORY_ALIASES.get(lower_cat, lower_cat) in ("opening", "opening balance")
        ):
            explicit_tx_t = TX_TYPE_OPENING_CASH
        elif act_norm == TX_TYPE_BALANCE_ADJUSTMENT or "balance adjustment" in lower_payee:
            explicit_tx_t = TX_TYPE_BALANCE_ADJUSTMENT

        # Self-referencing `[Same Account]` in Quicken is an Opening Balance or intra-account transfer
        if xfer_target_key == acct_key:
            xfer_target_name = None
            xfer_target_key = None
            if "opening" in lower_payee or explicit_tx_t == TX_TYPE_OPENING_CASH:
                explicit_tx_t = TX_TYPE_OPENING_CASH
                raw_cat = "opening"
            else:
                explicit_tx_t = TX_TYPE_TRANSFER
                raw_cat = "transfer"

        fallback_payee = (
            raw_payee
            or (f"Transfer — {xfer_target_name}" if xfer_target_name else "")
            or raw_cat
            or ("Opening Balance" if explicit_tx_t == TX_TYPE_OPENING_CASH else "")
            or ("Deposit" if float(cash_amt) >= 0.0 else "Payment")
        )

        parsed_txs.append(
            {
                "kind": "cash",
                "line_number": line_num,
                "acct_key": acct_key,
                "acct_name": acct_name,
                "posted_date": entry["posted_date"],
                "date_obj": entry["date_obj"],
                "explicit_tx_type": explicit_tx_t,
                "payee": fallback_payee,
                "amount": round(float(cash_amt), 2),
                "raw_category": raw_cat,
                "transfer_target_name": xfer_target_name,
                "transfer_target_key": xfer_target_key,
                "reconciled": entry["reconciled"],
                "memo": entry["memo"],
                "check_num": entry["check_num"],
                "x_xfer_leg": None,
            }
        )

    discovered_accounts: List[Dict[str, Any]] = []
    for low in sorted(acct_order):
        acct_key = acct_key_by_lower[low]
        disp_name = acct_display_by_lower[low]
        has_sec = bool(acct_has_sec_by_lower.get(low, False))
        inferred_type = acct_explicit_type_by_lower.get(low) or infer_account_type_from_name(
            disp_name,
            has_securities=has_sec,
        )
        default_owner = infer_account_owner_from_name(disp_name, inferred_type)
        discovered_accounts.append(
            {
                "acct_key": acct_key,
                "name": disp_name,
                "inferred_type": inferred_type,
                "default_owner": default_owner,
            }
        )

    return discovered_accounts, parsed_txs


def _match_transfer_endpoints(parsed_txs: List[Dict[str, Any]]) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """
    Matches Quicken transfer endpoints across discovered accounts within `±5` days with
    exact opposite `-amount` (`cents_a == -cents_b`) and reciprocal `[Account]` references.

    Endpoint key is `(tx_idx, leg_slot)` where:
      - `leg_slot == -2` for a top-level `'cash'` row
      - `leg_slot >= 0` for a `'split'` row's child leg index
      - `leg_slot == -1` for an `'x_xfer_leg'` (`BuyX`/`SellX`/`DivX`)
    """
    endpoints: List[Dict[str, Any]] = []
    for tx_idx, ptx in enumerate(parsed_txs):
        src_key = ptx["acct_key"]
        dt_obj = ptx["date_obj"]
        kind = ptx["kind"]

        if kind == "cash":
            dst_key = ptx.get("transfer_target_key")
            cents = int(round(float(ptx["amount"]) * 100))
            if dst_key and dst_key != src_key and cents != 0:
                endpoints.append(
                    {
                        "ep_id": (tx_idx, -2),
                        "src": src_key,
                        "dst": dst_key,
                        "date_obj": dt_obj,
                        "cents": cents,
                        "line": int(ptx["line_number"]),
                    }
                )
        elif kind == "split":
            for leg_i, lg in enumerate(ptx["legs"]):
                dst_key = lg.get("transfer_target_key")
                cents = int(round(float(lg["amount"]) * 100))
                if dst_key and dst_key != src_key and cents != 0:
                    endpoints.append(
                        {
                            "ep_id": (tx_idx, leg_i),
                            "src": src_key,
                            "dst": dst_key,
                            "date_obj": dt_obj,
                            "cents": cents,
                            "line": int(lg["line_number"]),
                        }
                    )

        x_leg = ptx.get("x_xfer_leg")
        if x_leg:
            dst_key = x_leg.get("target_key")
            cents = int(round(float(x_leg["amount"]) * 100))
            if dst_key and dst_key != src_key and cents != 0:
                endpoints.append(
                    {
                        "ep_id": (tx_idx, -1),
                        "src": src_key,
                        "dst": dst_key,
                        "date_obj": dt_obj,
                        "cents": cents,
                        "line": int(ptx["line_number"]),
                    }
                )

    candidates: List[Tuple[int, int, int, int, int]] = []
    n_eps = len(endpoints)
    for i in range(n_eps):
        ep_a = endpoints[i]
        for j in range(i + 1, n_eps):
            ep_b = endpoints[j]
            if ep_a["src"] != ep_b["dst"] or ep_a["dst"] != ep_b["src"]:
                continue
            if ep_a["cents"] != -ep_b["cents"]:
                continue
            day_diff = abs((ep_a["date_obj"] - ep_b["date_obj"]).days)
            if day_diff <= MAX_TRANSFER_MATCH_DAYS:
                candidates.append((day_diff, ep_a["line"], ep_b["line"], i, j))

    candidates.sort()
    matched_indices: Set[int] = set()
    pair_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for _, _, _, i, j in candidates:
        if i in matched_indices or j in matched_indices:
            continue
        matched_indices.add(i)
        matched_indices.add(j)
        id_a = endpoints[i]["ep_id"]
        id_b = endpoints[j]["ep_id"]
        pair_map[id_a] = id_b
        pair_map[id_b] = id_a

    return pair_map


def convert_quicken_to_backup_dict(
    text: str,
    selected_account_ids: Optional[Iterable[str]] = None,
    account_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    _parsed_records: Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Converts Quicken Classic (Mac & Windows) or multi-account CSV/TSV register text
    into a canonical `ebenezer_backup_v1` dictionary ready for `import_backup_dict()`.
    """
    with progress_scope("quicken_convert", "Parsing Quicken export…"):
        return _convert_quicken_to_backup_dict_impl(
            text,
            selected_account_ids=selected_account_ids,
            account_overrides=account_overrides,
            _parsed_records=_parsed_records,
        )


def _convert_quicken_to_backup_dict_impl(
    text: str,
    selected_account_ids: Optional[Iterable[str]] = None,
    account_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    _parsed_records: Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    discovered_accounts, parsed_txs = (
        _parsed_records if _parsed_records is not None else _parse_quicken_records(text)
    )
    now_iso = utc_now_iso()
    today_iso = eastern_today().isoformat()

    key_lookup: Dict[str, str] = {}
    for idx_1based, a in enumerate(discovered_accounts, start=1):
        ak = a["acct_key"]
        key_lookup[ak] = ak
        key_lookup[ak.lower()] = ak
        key_lookup[a["name"].lower()] = ak
        key_lookup[str(idx_1based)] = ak

    if selected_account_ids is None:
        selected_keys: Set[str] = {a["acct_key"] for a in discovered_accounts}
    else:
        selected_keys = set()
        for raw_id in selected_account_ids:
            norm_raw = str(raw_id or "").strip()
            if not norm_raw:
                continue
            resolved = key_lookup.get(norm_raw) or key_lookup.get(norm_raw.lower())
            if resolved:
                selected_keys.add(resolved)

    resolved_overrides: Dict[str, Dict[str, Any]] = {}
    for raw_k, ovr_val in (account_overrides or {}).items():
        if not isinstance(ovr_val, dict):
            continue
        norm_k = str(raw_k or "").strip()
        target_ak = key_lookup.get(norm_k) or key_lookup.get(norm_k.lower())
        if target_ak:
            resolved_overrides[target_ak] = dict(ovr_val)

    wc_acct_id_by_key: Dict[str, int] = {}
    effective_type_by_key: Dict[str, str] = {
        a["acct_key"]: str(a["inferred_type"]) for a in discovered_accounts
    }
    accounts_out: List[Dict[str, Any]] = []

    selected_discovered = [a for a in discovered_accounts if a["acct_key"] in selected_keys]
    for wc_id, a in enumerate(selected_discovered, start=1):
        ak = a["acct_key"]
        wc_acct_id_by_key[ak] = wc_id
        ovr = resolved_overrides.get(ak, {})

        wc_type = str(ovr.get("account_type") or a["inferred_type"]).strip().lower()
        if wc_type not in VALID_ACCOUNT_TYPES:
            raise ValueError(f"Invalid account_type override '{wc_type}' for account '{a['name']}'.")
        effective_type_by_key[ak] = wc_type

        if "owner" in ovr and ovr["owner"] is not None and str(ovr["owner"]).strip():
            owner_val = str(ovr["owner"]).strip().lower()
            if owner_val not in VALID_ACCOUNT_OWNERS:
                raise ValueError(f"Invalid owner '{owner_val}' for account '{a['name']}'.")
            if wc_type in INDIVIDUAL_ONLY_ACCOUNT_TYPES and owner_val == ACCOUNT_OWNER_JOINT:
                raise ValueError(
                    f"Account '{a['name']}' ({wc_type}) cannot be 'joint'; choose 'person_1' or 'person_2'."
                )
        else:
            owner_val = infer_account_owner_from_name(a["name"], wc_type)

        is_closed_int = 1 if bool(ovr.get("is_closed", False)) else 0
        accounts_out.append(
            {
                "id": wc_id,
                "name": a["name"],
                "account_type": wc_type,
                "owner": owner_val,
                "is_closed": is_closed_int,
                "portfolio_id": PRIMARY_PORTFOLIO_ID if wc_type in INVESTMENT_ACCOUNT_TYPES else None,
                "institution": "",
                "apy_yield": 0.0,
                "notes": "",
                "csv_column_mapping_json": "{}",
                "last_reconciled_date": "",
                "last_statement_balance": None,
                "last_download_start": "",
                "last_download_end": "",
                "last_download_ledger_bal": None,
                "last_download_as_of": "",
                "version": 1,
                "updated_at": now_iso,
            }
        )

    update_progress("Matching paired transfers across accounts…", phase="quicken_convert", indeterminate=True)
    pair_map = _match_transfer_endpoints(parsed_txs)

    draft_rows: List[Dict[str, Any]] = []
    draft_splits: List[Dict[str, Any]] = []
    # Bidirectional tx-to-tx transfer links `(draft_idx_a, draft_idx_b)`
    paired_draft_links: List[Tuple[int, int]] = []
    # One-way `mirror_draft_idx -> parent_split_draft_idx`
    mirror_to_parent_links: List[Tuple[int, int]] = []
    seeded_category_rules: Dict[str, str] = {}
    spot_price_by_sym: Dict[str, Tuple[str, float]] = {}

    # Maps matched endpoint `(tx_idx, leg_slot)` -> emitted `draft_idx` (or split dict index)
    top_draft_by_ep: Dict[Tuple[int, int], int] = {}
    parent_draft_by_tx_idx: Dict[int, int] = {}
    split_draft_idx_by_ep: Dict[Tuple[int, int], int] = {}

    def _seed_unselected_rule(counterpart_name: str, counterpart_key: Optional[str]) -> str:
        cat_key = unselected_account_category(counterpart_name)
        c_type = (
            effective_type_by_key[counterpart_key]
            if counterpart_key and counterpart_key in effective_type_by_key
            else infer_account_type_from_name(counterpart_name)
        )
        if cat_key not in seeded_category_rules:
            seeded_category_rules[cat_key] = spend_tier_for_unselected_account_type(c_type)
        return cat_key

    def _append_draft(row: Dict[str, Any]) -> int:
        d_idx = len(draft_rows)
        draft_rows.append(row)
        sym = str(row.get("ticker") or "").strip().upper()
        if sym and sym != "CASH":
            pr = float(row.get("price_per_share") or 0.0)
            prev = spot_price_by_sym.get(sym)
            dt_str = str(row["posted_date"])
            if pr > 0.0:
                if prev is None or dt_str >= prev[0]:
                    spot_price_by_sym[sym] = (min(dt_str, today_iso), pr)
        return d_idx

    # Pass 1: Emit rows for selected accounts + handle unselected-source unmatched inflows
    def _ptx_content_hash(ptx_row: Dict[str, Any]) -> str:
        r_kind = str(ptx_row.get("kind") or "")
        r_acct = " ".join(str(ptx_row.get("acct_key") or "").strip().lower().split())
        r_dt = str(ptx_row.get("posted_date") or "")[:10]
        r_type = str(ptx_row.get("tx_type") or ptx_row.get("explicit_tx_type") or "").strip().lower()
        r_amt = int(round(float(ptx_row.get("amount") or 0.0) * 100))
        r_sym = str(ptx_row.get("ticker") or "").strip().upper()
        r_sh = int(round(float(ptx_row.get("shares_delta") or 0.0) * 1_000_000))
        r_px = int(round(float(ptx_row.get("price_per_share") or 0.0) * 1_000_000))
        r_fee = int(round(float(ptx_row.get("fee") or 0.0) * 100))
        r_payee = " ".join(str(ptx_row.get("payee") or "").strip().lower().split())
        r_chk = " ".join(str(ptx_row.get("check_num") or "").strip().lower().split())
        if r_kind == "split":
            legs_sig = ";".join(
                f"{int(round(float(lg.get('amount') or 0.0) * 100))}:"
                f"{' '.join(str(lg.get('raw_category') or '').strip().lower().split())}:"
                f"{' '.join(str(lg.get('transfer_target_key') or '').strip().lower().split())}"
                for lg in (ptx_row.get("legs") or [])
            )
            cat_sig = f"split[{legs_sig}]"
        else:
            raw_cat_s = " ".join(
                str(ptx_row.get("raw_category") or ptx_row.get("category") or "").strip().lower().split()
            )
            xfer_s = " ".join(str(ptx_row.get("transfer_target_key") or "").strip().lower().split())
            x_leg = ptx_row.get("x_xfer_leg")
            x_sig = (
                f"{int(round(float(x_leg.get('amount') or 0.0) * 100))}:"
                f"{str(x_leg.get('target_key') or '').strip().lower()}"
                if isinstance(x_leg, dict)
                else ""
            )
            cat_sig = f"{raw_cat_s}|{xfer_s}|{x_sig}"
        canon = (
            f"{r_acct}|{r_dt}|{r_kind}|{r_type}|{r_amt}|{r_sym}|"
            f"{r_sh}|{r_px}|{r_fee}|{r_payee}|{r_chk}|{cat_sig}"
        )
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]

    seen_ptx_hash_counts: Dict[str, int] = {}
    total_parsed_txs = len(parsed_txs)
    conv_throttler = ProgressThrottler(every_n=250)
    for tx_idx, ptx in enumerate(parsed_txs):
        conv_throttler.tick(
            tx_idx + 1,
            total_parsed_txs,
            lambda c, t: f"Converting Quicken entries ({c:,} of {t:,} rows)…",
            phase="quicken_convert",
        )
        src_key = ptx["acct_key"]
        src_name = ptx["acct_name"]
        src_selected = src_key in wc_acct_id_by_key
        kind = ptx["kind"]
        posted_date = ptx["posted_date"]
        sort_tie = int(ptx["line_number"])
        reconciled_int = int(ptx["reconciled"])
        ptx_hash = _ptx_content_hash(ptx)
        same_day_occ = seen_ptx_hash_counts.get(ptx_hash, 0)
        seen_ptx_hash_counts[ptx_hash] = same_day_occ + 1
        ext_prefix = f"qkn:{ptx_hash}:{same_day_occ}"

        # Unselected source account: only emit unmatched transfers targeting a SELECTED account
        if not src_selected:
            def _emit_unselected_source_inflow(
                ep: Tuple[int, int],
                dst_key: Optional[str],
                raw_amt: Any,
                memo_str: str,
                ext_id_str: str,
            ) -> None:
                if dst_key and dst_key in wc_acct_id_by_key and ep not in pair_map:
                    opp_amt = round(-float(raw_amt), 2)
                    if abs(opp_amt) >= 0.005:
                        cat_src = _seed_unselected_rule(src_name, src_key)
                        _append_draft(
                            {
                                "account_id": wc_acct_id_by_key[dst_key],
                                "posted_date": posted_date,
                                "sort_tie": sort_tie,
                                "tx_type": infer_cash_tx_type(opp_amt, zero_is_cash_out=True),
                                "payee": normalize_transfer_mirror_payee(ptx["payee"], src_name),
                                "amount": opp_amt,
                                "category": cat_src,
                                "ticker": "",
                                "asset_class": ASSET_CLASS_CASH,
                                "shares_delta": 0.0,
                                "price_per_share": 0.0,
                                "fee": 0.0,
                                "cost_basis_delta": 0.0,
                                "transfer_account_id": None,
                                "reconciled": reconciled_int,
                                "is_split": 0,
                                "memo": memo_str,
                                "external_id": ext_id_str,
                            }
                        )

            if kind == "cash":
                _emit_unselected_source_inflow(
                    (tx_idx, -2),
                    ptx.get("transfer_target_key"),
                    ptx["amount"],
                    ptx["memo"],
                    f"{ext_prefix}:unsel-src",
                )
            elif kind == "split":
                for leg_i, lg in enumerate(ptx["legs"]):
                    _emit_unselected_source_inflow(
                        (tx_idx, leg_i),
                        lg.get("transfer_target_key"),
                        lg["amount"],
                        str(lg["memo"]) or ptx["memo"],
                        f"{ext_prefix}:unsel-split:{leg_i}",
                    )
            x_leg_unsel = ptx.get("x_xfer_leg")
            if x_leg_unsel:
                _emit_unselected_source_inflow(
                    (tx_idx, -1),
                    x_leg_unsel.get("target_key"),
                    x_leg_unsel["amount"],
                    str(x_leg_unsel["memo"]) or ptx["memo"],
                    f"{ext_prefix}:unsel-xxfr",
                )
            continue

        wc_src_id = wc_acct_id_by_key[src_key]

        def _emit_x_transfer_leg(x_leg: Optional[Dict[str, Any]], *, tag: str) -> None:
            if not x_leg:
                return
            ep_x = (tx_idx, -1)
            x_amt = float(x_leg["amount"])
            t_name = str(x_leg["target_name"])
            t_key = x_leg.get("target_key")
            if t_key and t_key in wc_acct_id_by_key:
                wc_dst_id = wc_acct_id_by_key[t_key]
                d_x = _append_draft(
                    {
                        "account_id": wc_src_id,
                        "posted_date": posted_date,
                        "sort_tie": sort_tie,
                        "tx_type": TX_TYPE_TRANSFER,
                        "payee": f"Transfer — {t_name}",
                        "amount": x_amt,
                        "category": "transfer",
                        "ticker": "",
                        "asset_class": ASSET_CLASS_CASH,
                        "shares_delta": 0.0,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": wc_dst_id,
                        "reconciled": reconciled_int,
                        "is_split": 0,
                        "memo": x_leg["memo"],
                        "external_id": f"{ext_prefix}:{tag}",
                    }
                )
                top_draft_by_ep[ep_x] = d_x
                if ep_x not in pair_map:
                    d_m = _append_draft(
                        {
                            "account_id": wc_dst_id,
                            "posted_date": posted_date,
                            "sort_tie": sort_tie,
                            "tx_type": TX_TYPE_TRANSFER,
                            "payee": f"Transfer — {src_name}",
                            "amount": round(-x_amt, 2),
                            "category": "transfer",
                            "ticker": "",
                            "asset_class": ASSET_CLASS_CASH,
                            "shares_delta": 0.0,
                            "price_per_share": 0.0,
                            "fee": 0.0,
                            "cost_basis_delta": 0.0,
                            "transfer_account_id": wc_src_id,
                            "reconciled": reconciled_int,
                            "is_split": 0,
                            "memo": x_leg["memo"],
                            "external_id": f"{ext_prefix}:{tag}:mirror",
                        }
                    )
                    paired_draft_links.append((d_x, d_m))
            else:
                cat_u = _seed_unselected_rule(t_name, t_key)
                _append_draft(
                    {
                        "account_id": wc_src_id,
                        "posted_date": posted_date,
                        "sort_tie": sort_tie,
                        "tx_type": infer_cash_tx_type(x_amt),
                        "payee": f"Transfer — {t_name}",
                        "amount": x_amt,
                        "category": cat_u,
                        "ticker": "",
                        "asset_class": ASSET_CLASS_CASH,
                        "shares_delta": 0.0,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "is_split": 0,
                        "memo": x_leg["memo"],
                        "external_id": f"{ext_prefix}:{tag}:unsel",
                    }
                )

        # Selected security row
        if kind == "security":
            _append_draft(
                {
                    "account_id": wc_src_id,
                    "posted_date": posted_date,
                    "sort_tie": sort_tie,
                    "tx_type": ptx["tx_type"],
                    "payee": ptx["payee"],
                    "amount": float(ptx["amount"]),
                    "category": ptx["category"],
                    "ticker": ptx["ticker"],
                    "asset_class": ptx["asset_class"],
                    "shares_delta": float(ptx["shares_delta"]),
                    "price_per_share": float(ptx["price_per_share"]),
                    "fee": float(ptx["fee"]),
                    "cost_basis_delta": float(ptx["cost_basis_delta"]),
                    "transfer_account_id": None,
                    "reconciled": reconciled_int,
                    "is_split": 0,
                    "memo": ptx["memo"],
                    "external_id": f"{ext_prefix}:sec",
                }
            )
            _emit_x_transfer_leg(ptx.get("x_xfer_leg"), tag="xxfr")
            continue

        # Selected multi-leg split row
        if kind == "split":
            net_amt = float(ptx["amount"])
            parent_d_idx = _append_draft(
                {
                    "account_id": wc_src_id,
                    "posted_date": posted_date,
                    "sort_tie": sort_tie,
                    "tx_type": infer_cash_tx_type(net_amt),
                    "payee": ptx["payee"],
                    "amount": net_amt,
                    "category": "split",
                    "ticker": "",
                    "asset_class": ASSET_CLASS_CASH,
                    "shares_delta": 0.0,
                    "price_per_share": 0.0,
                    "fee": 0.0,
                    "cost_basis_delta": 0.0,
                    "transfer_account_id": None,
                    "reconciled": reconciled_int,
                    "is_split": 1,
                    "memo": ptx["memo"],
                    "external_id": f"{ext_prefix}:split",
                }
            )
            parent_draft_by_tx_idx[tx_idx] = parent_d_idx

            for leg_i, lg in enumerate(ptx["legs"]):
                leg_amt = float(lg["amount"])
                t_name = lg.get("transfer_target_name")
                t_key = lg.get("transfer_target_key")
                ep_leg = (tx_idx, leg_i)

                if t_name and t_key != src_key:
                    if t_key and t_key in wc_acct_id_by_key:
                        wc_dst_id = wc_acct_id_by_key[t_key]
                        mirror_d_idx: Optional[int] = None
                        if ep_leg not in pair_map and abs(leg_amt) >= 0.005:
                            mirror_d_idx = _append_draft(
                                {
                                    "account_id": wc_dst_id,
                                    "posted_date": posted_date,
                                    "sort_tie": sort_tie,
                                    "tx_type": TX_TYPE_TRANSFER,
                                    "payee": normalize_transfer_mirror_payee(ptx["payee"], src_name),
                                    "amount": round(-leg_amt, 2),
                                    "category": "transfer",
                                    "ticker": "",
                                    "asset_class": ASSET_CLASS_CASH,
                                    "shares_delta": 0.0,
                                    "price_per_share": 0.0,
                                    "fee": 0.0,
                                    "cost_basis_delta": 0.0,
                                    "transfer_account_id": wc_src_id,
                                    "reconciled": reconciled_int,
                                    "is_split": 0,
                                    "memo": str(lg["memo"]) or ptx["memo"],
                                    "external_id": f"{ext_prefix}:split:{leg_i}:mirror",
                                }
                            )
                            mirror_to_parent_links.append((mirror_d_idx, parent_d_idx))

                        sp_rec_idx = len(draft_splits)
                        draft_splits.append(
                            {
                                "parent_draft_idx": parent_d_idx,
                                "split_order": leg_i,
                                "amount": leg_amt,
                                "category": "transfer",
                                "memo": str(lg["memo"]),
                                "transfer_account_id": wc_dst_id,
                                "mirror_draft_idx": mirror_d_idx,
                            }
                        )
                        split_draft_idx_by_ep[ep_leg] = sp_rec_idx
                        continue

                    # Unselected or unexported counterpart on split leg
                    cat_u = _seed_unselected_rule(t_name, t_key)
                    draft_splits.append(
                        {
                            "parent_draft_idx": parent_d_idx,
                            "split_order": leg_i,
                            "amount": leg_amt,
                            "category": cat_u,
                            "memo": str(lg["memo"]),
                            "transfer_account_id": None,
                            "mirror_draft_idx": None,
                        }
                    )
                    continue

                if t_key == src_key:
                    leg_cat = "transfer"
                else:
                    leg_cat = _map_quicken_category(
                        str(lg["raw_category"]),
                        str(lg["payee"]) or ptx["payee"],
                        is_inflow=(leg_amt > 0.0),
                        seeded_category_rules=seeded_category_rules,
                    )
                draft_splits.append(
                    {
                        "parent_draft_idx": parent_d_idx,
                        "split_order": leg_i,
                        "amount": leg_amt,
                        "category": leg_cat,
                        "memo": str(lg["memo"]),
                        "transfer_account_id": None,
                        "mirror_draft_idx": None,
                    }
                )
            continue

        # Selected single-line cash / transfer / opening row
        amt = float(ptx["amount"])
        t_name = ptx.get("transfer_target_name")
        t_key = ptx.get("transfer_target_key")
        ep_top = (tx_idx, -2)

        if t_name and t_key != src_key:
            if t_key and t_key in wc_acct_id_by_key:
                wc_dst_id = wc_acct_id_by_key[t_key]
                d_main = _append_draft(
                    {
                        "account_id": wc_src_id,
                        "posted_date": posted_date,
                        "sort_tie": sort_tie,
                        "tx_type": TX_TYPE_TRANSFER,
                        "payee": ptx["payee"],
                        "amount": amt,
                        "category": "transfer",
                        "ticker": "",
                        "asset_class": ASSET_CLASS_CASH,
                        "shares_delta": 0.0,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": wc_dst_id,
                        "reconciled": reconciled_int,
                        "is_split": 0,
                        "memo": ptx["memo"],
                        "external_id": f"{ext_prefix}:xfr",
                    }
                )
                top_draft_by_ep[ep_top] = d_main
                if ep_top not in pair_map and abs(amt) >= 0.005:
                    d_mirror = _append_draft(
                        {
                            "account_id": wc_dst_id,
                            "posted_date": posted_date,
                            "sort_tie": sort_tie,
                            "tx_type": TX_TYPE_TRANSFER,
                            "payee": normalize_transfer_mirror_payee(ptx["payee"], src_name),
                            "amount": round(-amt, 2),
                            "category": "transfer",
                            "ticker": "",
                            "asset_class": ASSET_CLASS_CASH,
                            "shares_delta": 0.0,
                            "price_per_share": 0.0,
                            "fee": 0.0,
                            "cost_basis_delta": 0.0,
                            "transfer_account_id": wc_src_id,
                            "reconciled": reconciled_int,
                            "is_split": 0,
                            "memo": ptx["memo"],
                            "external_id": f"{ext_prefix}:xfr:mirror",
                        }
                    )
                    paired_draft_links.append((d_main, d_mirror))
                continue

            # Unselected or unexported counterpart on top-level row
            cat_u = _seed_unselected_rule(t_name, t_key)
            _append_draft(
                {
                    "account_id": wc_src_id,
                    "posted_date": posted_date,
                    "sort_tie": sort_tie,
                    "tx_type": infer_cash_tx_type(amt, zero_is_cash_out=True),
                    "payee": ptx["payee"],
                    "amount": amt,
                    "category": cat_u,
                    "ticker": "",
                    "asset_class": ASSET_CLASS_CASH,
                    "shares_delta": 0.0,
                    "price_per_share": 0.0,
                    "fee": 0.0,
                    "cost_basis_delta": 0.0,
                    "transfer_account_id": None,
                    "reconciled": reconciled_int,
                    "is_split": 0,
                    "memo": ptx["memo"],
                    "external_id": f"{ext_prefix}:unsel",
                }
            )
            continue

        explicit_t = ptx.get("explicit_tx_type")
        if explicit_t == TX_TYPE_OPENING_CASH:
            tx_t = TX_TYPE_OPENING_CASH
            cat = "opening"
        elif explicit_t == TX_TYPE_BALANCE_ADJUSTMENT:
            tx_t = TX_TYPE_BALANCE_ADJUSTMENT
            cat = "adjustment"
        elif explicit_t == TX_TYPE_TRANSFER:
            tx_t, cat = normalize_unlinked_transfer_fields(
                TX_TYPE_TRANSFER,
                amt,
                "transfer",
                None,
            )
        else:
            cat = _map_quicken_category(
                str(ptx["raw_category"]),
                ptx["payee"],
                is_inflow=(amt > 0.0),
                seeded_category_rules=seeded_category_rules,
            )
            tx_t = (
                TX_TYPE_OPENING_CASH
                if cat == "opening"
                else infer_tx_type(amount=amt, category=cat, demote_unlinked_transfer=True)
            )

        _append_draft(
            {
                "account_id": wc_src_id,
                "posted_date": posted_date,
                "sort_tie": sort_tie,
                "tx_type": tx_t,
                "payee": ptx["payee"],
                "amount": amt,
                "category": cat,
                "ticker": "",
                "asset_class": ASSET_CLASS_CASH,
                "shares_delta": 0.0,
                "price_per_share": 0.0,
                "fee": 0.0,
                "cost_basis_delta": 0.0,
                "transfer_account_id": None,
                "reconciled": reconciled_int,
                "is_split": 0,
                "memo": ptx["memo"],
                "external_id": f"{ext_prefix}:cash",
            }
        )

        _emit_x_transfer_leg(ptx.get("x_xfer_leg"), tag="divxxfr")

    # Pass 2: Wire matched pair_map endpoints when BOTH accounts were selected
    visited_pairs: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    for ep_a, ep_b in pair_map.items():
        canon_pair = (ep_a, ep_b) if ep_a < ep_b else (ep_b, ep_a)
        if canon_pair in visited_pairs:
            continue
        visited_pairs.add(canon_pair)

        src_a = parsed_txs[ep_a[0]]["acct_key"]
        src_b = parsed_txs[ep_b[0]]["acct_key"]
        if src_a not in wc_acct_id_by_key or src_b not in wc_acct_id_by_key:
            continue

        a_is_top = ep_a in top_draft_by_ep
        b_is_top = ep_b in top_draft_by_ep
        a_is_split = ep_a in split_draft_idx_by_ep
        b_is_split = ep_b in split_draft_idx_by_ep

        if a_is_top and b_is_top:
            paired_draft_links.append((top_draft_by_ep[ep_a], top_draft_by_ep[ep_b]))
        elif a_is_split and b_is_top:
            sp_idx = split_draft_idx_by_ep[ep_a]
            draft_splits[sp_idx]["mirror_draft_idx"] = top_draft_by_ep[ep_b]
            mirror_to_parent_links.append((top_draft_by_ep[ep_b], parent_draft_by_tx_idx[ep_a[0]]))
        elif a_is_top and b_is_split:
            sp_idx = split_draft_idx_by_ep[ep_b]
            draft_splits[sp_idx]["mirror_draft_idx"] = top_draft_by_ep[ep_a]
            mirror_to_parent_links.append((top_draft_by_ep[ep_a], parent_draft_by_tx_idx[ep_b[0]]))
        elif a_is_split and b_is_split:
            # Split-to-split counterparts retain `transfer_account_id` on each leg while
            # keeping `transfer_tx_id = None` (`counterpart.is_split == 0` DB invariant).
            pass

    # Pass 3: Assign chronological transaction IDs, link `transfer_tx_id`,
    #         validate through `CanonicalStatementBatch`, and stamp SHA-256 fingerprints
    spot_prices_tuples: List[Tuple[str, str, float]] = [
        (sym, dt_iso, round(p_val, 4))
        for sym, (dt_iso, p_val) in sorted(spot_price_by_sym.items())
    ]
    batch = CanonicalStatementBatch(
        source_format="quicken_csv",
        rows=finalize_archive_canonical_drafts(
            draft_rows=draft_rows,
            draft_splits=draft_splits,
            paired_links=paired_draft_links,
            mirror_to_parent_links=mirror_to_parent_links,
            dup_suffix_mode="counter",
        ),
        spot_prices=spot_prices_tuples,
    )
    return finalize_archive_backup_dict(
        batch=batch,
        last_mutation_type="quicken_import",
        now_iso=now_iso,
        accounts_out=accounts_out,
        seeded_category_rules=seeded_category_rules,
        include_primary_portfolio=True,
        spot_prices_as_lists=True,
    )


def preview_quicken_import_text(text: str) -> Dict[str, Any]:
    """
    Inspects a Quicken Classic (Mac & Windows) or multi-account CSV/TSV register export
    without mutating SQLite, delegating manifest aggregation to `preview_backup_import_dict` (`DRY-22`).
    """
    parsed_records = _parse_quicken_records(text)
    discovered_accounts = parsed_records[0]
    full_backup = convert_quicken_to_backup_dict(text, _parsed_records=parsed_records)
    return preview_backup_import_dict(
        full_backup,
        source_format="quicken_csv",
        requires_account_selection=True,
        md_ids=[str(disc["acct_key"]) for disc in discovered_accounts],
    )
