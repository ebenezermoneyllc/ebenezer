"""
Read-Only Transaction & Investment Register Ingestion Engine for Ebenezer Money.
Supports:
  1. Strict CSV bank & brokerage statement inspection, saved per-account column mapping,
     atomic pre-commit line-numbered validation, negative-share reconciliation warnings,
     and deterministic SHA-256 deduplication.
  2. Local OFX / QFX (SGML & XML) bank and brokerage statement import.
  3. Optional SimpleFIN Bridge read-only token pull integration.
All channels are strictly read-only and never execute writes to external financial institutions.
"""

import csv
from decimal import Decimal, InvalidOperation
import io
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ebenezer.canonical_import import CanonicalRegisterDraft, CanonicalStatementBatch
from ebenezer.config import (
    TX_TYPE_BUY,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    VALID_ACCOUNT_TYPES,
    ZERO_PII_AI_CONVERTER_PROMPT,
)
from ebenezer.csv_profiles import (
    detect_csv_institution_profile,
    locate_profile_header_line_offset,
    parse_bool_flag,
    resolve_profile_column_mapping,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    create_account,
    get_account_csv_mapping,
    infer_account_owner_from_name,
    infer_account_type_from_name,
    list_accounts,
    record_account_download_metadata,
    save_account_csv_mapping,
)
from ebenezer.db.categories_and_payees import (
    PAYEE_CATEGORY_KEYWORDS,
    infer_category,
    load_payee_rules_readonly,
    resolve_imported_payee_and_category,
)
from ebenezer.db.connection import (
    bump_state_revision,
    get_db_connection,
    get_external_source_flags,
    is_mcp_readonly_mode,
    normalize_statement_date_str,
    sniff_tabular_delimiter,
)
from ebenezer.db.statement_import_matching import import_statement_transaction
from ebenezer.market_data import try_seed_register_tickers
from ebenezer.ofx_parser import (
    extract_ofx_statement_metadata,
    import_ofx_transactions,
)
from ebenezer.progress_tracker import ProgressThrottler, progress_scope
import ebenezer.simplefin_sync as simplefin_sync
from ebenezer.tx_type_inference import (
    infer_tx_type,
    is_security_action_keyword,
    normalize_security_ticker,
)
from ebenezer.simplefin_sync import (
    SIMPLEFIN_DISABLED_ERROR,
    disconnect_simplefin_credentials,
    fetch_simplefin_accounts,
    scrub_claim_url,
    scrub_url_credentials,
)
from ebenezer.text_keys import normalize_text_key

logger = logging.getLogger(__name__)

_ACCOUNT_TYPE_ALIASES: Dict[str, str] = {
    "checking": "checking",
    "checking account": "checking",
    "bank": "checking",
    "bank checking": "checking",
    "savings": "savings",
    "savings account": "savings",
    "high yield savings": "savings",
    "hysa": "savings",
    "cash": "cash",
    "money market": "cash",
    "mmf": "cash",
    "cd": "cash",
    "cash management": "cash",
    "taxable": "taxable",
    "brokerage": "taxable",
    "taxable brokerage": "taxable",
    "investment": "taxable",
    "individual": "taxable",
    "joint": "taxable",
    "joint brokerage": "taxable",
    "individual brokerage": "taxable",
    "traditional": "traditional",
    "traditional ira": "traditional",
    "trad ira": "traditional",
    "ira": "traditional",
    "rollover ira": "traditional",
    "sep ira": "traditional",
    "simple ira": "traditional",
    "401k": "traditional",
    "401(k)": "traditional",
    "traditional 401k": "traditional",
    "traditional 401(k)": "traditional",
    "403b": "traditional",
    "403(b)": "traditional",
    "457": "traditional",
    "457(b)": "traditional",
    "pre-tax": "traditional",
    "pretax": "traditional",
    "deferred": "traditional",
    "roth": "roth",
    "roth ira": "roth",
    "roth 401k": "roth",
    "roth 401(k)": "roth",
    "roth 403b": "roth",
    "tax-free": "roth",
    "hsa": "hsa",
    "health savings": "hsa",
    "health savings account": "hsa",
    "credit_card": "credit_card",
    "credit card": "credit_card",
    "card": "credit_card",
    "credit": "credit_card",
    "visa": "credit_card",
    "mastercard": "credit_card",
    "amex": "credit_card",
    "loan": "loan",
    "mortgage": "loan",
    "auto loan": "loan",
    "student loan": "loan",
    "heloc": "loan",
    "liability": "loan",
    "debt": "loan",
    "other_asset": "other_asset",
    "other asset": "other_asset",
    "home": "other_asset",
    "real estate": "other_asset",
    "property": "other_asset",
    "vehicle": "other_asset",
    "asset": "other_asset",
}


class CSVValidationError(ValueError):
    """Raised when a CSV import fails header mapping or row-level schema validation."""

    def __init__(
        self,
        message: str,
        line_errors: Optional[List[Dict[str, Any]]] = None,
        preamble_rows_skipped: int = 0,
        resolved_mapping: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.line_errors: List[Dict[str, Any]] = line_errors or []
        self.preamble_rows_skipped: int = int(preamble_rows_skipped)
        self.resolved_mapping: Dict[str, str] = dict(resolved_mapping or {})


_CR_DR_SUFFIX_RE = re.compile(r"^(.*?[\d\)])\s*(CR|DR)\.?$", re.IGNORECASE)
_SPACE_THOUSANDS_RE = re.compile(r"^\d{1,3}(?: \d{3})+(?:[.,]\d+)?$")
_COMMA_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_DOT_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+$")
_OFX_ENCODING_HEADER_RE = re.compile(r"(?m)^\s*ENCODING\s*:\s*([A-Za-z0-9._\-]+)", re.IGNORECASE)
_OFX_CHARSET_HEADER_RE = re.compile(r"(?m)^\s*CHARSET\s*:\s*([A-Za-z0-9._\-]+)", re.IGNORECASE)
_XML_ENCODING_DECL_RE = re.compile(
    r"<\?(?:xml|OFX)\b[^>]*\bencoding\s*=\s*[\"']([A-Za-z0-9._\-]+)[\"']",
    re.IGNORECASE,
)


def _map_declared_statement_charset(raw_token: str) -> str:
    tok = (raw_token or "").strip().upper()
    if tok in ("1252", "WINDOWS-1252", "CP1252", "CP-1252", "ANSI"):
        return "cp1252"
    if tok in ("ISO-8859-1", "8859-1", "ISO8859-1", "LATIN-1", "LATIN1"):
        return "latin-1"
    if tok in ("UTF-8", "UTF8", "UNICODE"):
        return "utf-8"
    return ""


def decode_uploaded_statement_bytes(raw_bytes: bytes, filename: str = "") -> Tuple[str, str]:
    """
    Decodes raw uploaded statement bytes (`.csv`, `.tsv`, `.ofx`, `.qfx`, `.json`) into
    `(decoded_text, detected_encoding)` without mangling Windows-1252 punctuation (`’`, `–`,
    `€`, `£`) or accented characters (`Café`) into `\\ufffd`:
      1. Preserves binary container prefixes (`.xlsx` ZIP `PK\\x03\\x04`, `%PDF-`, OLE2 `.xls`)
         so downstream validators emit clean binary-format errors.
      2. Detects UTF-32, UTF-16 LE (`\\xff\\xfe`), UTF-16 BE (`\\xfe\\xff`), and UTF-8 BOM (`\\xef\\xbb\\xbf`).
      3. Detects BOM-less UTF-16 LE / BE via interleaved even/odd null-byte ratios (`> 0.30`).
      4. Honors OFX v1 `CHARSET:` / `ENCODING:` and XML `encoding="..."` headers in the first 1024 bytes.
      5. Tries strict UTF-8 and falls back to Windows-1252 (`cp1252`) on `UnicodeDecodeError`.
    """
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("raw_bytes must be a bytes-like object.")
    data = bytes(raw_bytes)
    if not data:
        return "", "utf-8"

    if data.startswith((b"PK\x03\x04", b"%PDF-", b"\xd0\xcf\x11\xe0")):
        return data.decode("latin-1"), "binary"

    if data.startswith(b"\xff\xfe\x00\x00"):
        return data[4:].decode("utf-32-le", errors="replace").lstrip("\ufeff"), "utf-32-le"
    if data.startswith(b"\x00\x00\xfe\xff"):
        return data[4:].decode("utf-32-be", errors="replace").lstrip("\ufeff"), "utf-32-be"
    if data.startswith(b"\xff\xfe"):
        return data[2:].decode("utf-16-le", errors="replace").lstrip("\ufeff"), "utf-16-le"
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", errors="replace").lstrip("\ufeff"), "utf-16-be"
    if data.startswith(b"\xef\xbb\xbf"):
        try:
            return data.decode("utf-8-sig"), "utf-8-sig"
        except UnicodeDecodeError:
            return data[3:].decode("cp1252", errors="replace"), "cp1252"

    sample = data[:4096]
    even_ratio = 0.0
    odd_ratio = 0.0
    if len(sample) >= 4:
        n_pairs = len(sample) // 2
        even_nulls = sample[0 : n_pairs * 2 : 2].count(0)
        odd_nulls = sample[1 : n_pairs * 2 : 2].count(0)
        even_ratio = even_nulls / n_pairs
        odd_ratio = odd_nulls / n_pairs
        if odd_ratio > 0.30 and even_ratio < 0.05 and len(data) % 2 == 0:
            try:
                return data.decode("utf-16-le").lstrip("\ufeff"), "utf-16-le"
            except UnicodeDecodeError:
                pass
        if even_ratio > 0.30 and odd_ratio < 0.05 and len(data) % 2 == 0:
            try:
                return data.decode("utf-16-be").lstrip("\ufeff"), "utf-16-be"
            except UnicodeDecodeError:
                pass

    head_ascii = data[:1024].decode("ascii", errors="ignore")
    m_enc = _OFX_ENCODING_HEADER_RE.search(head_ascii)
    m_cs = _OFX_CHARSET_HEADER_RE.search(head_ascii)
    m_xml = _XML_ENCODING_DECL_RE.search(head_ascii)
    enc_mapped = _map_declared_statement_charset(m_enc.group(1) if m_enc else "")
    cs_raw = (m_cs.group(1).strip().upper() if m_cs else "")
    cs_mapped = _map_declared_statement_charset(cs_raw)
    xml_mapped = _map_declared_statement_charset(m_xml.group(1) if m_xml else "")

    if enc_mapped == "utf-8" or (cs_raw == "NONE" and not xml_mapped):
        try:
            return data.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            fallback_cs = cs_mapped if cs_mapped in ("cp1252", "latin-1") else "cp1252"
            return data.decode(fallback_cs, errors="replace"), fallback_cs

    declared_single_byte = (
        cs_mapped if cs_mapped in ("cp1252", "latin-1") else (
            xml_mapped if xml_mapped in ("cp1252", "latin-1") else ""
        )
    )
    if declared_single_byte:
        return data.decode(declared_single_byte, errors="replace"), declared_single_byte

    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        if odd_ratio > 0.30 and odd_ratio > even_ratio * 3.0:
            return data.decode("utf-16-le", errors="replace").lstrip("\ufeff"), "utf-16-le"
        if even_ratio > 0.30 and even_ratio > odd_ratio * 3.0:
            return data.decode("utf-16-be", errors="replace").lstrip("\ufeff"), "utf-16-be"
        return data.decode("cp1252", errors="replace"), "cp1252"


def _parse_amount_str(raw_amount: str) -> float:
    """
    Parses CSV/TSV currency and quantity strings into a finite `float` via `Decimal`,
    supporting `$`, `€`, `£`, `¥`, parenthesized negatives `($1,234.56)`, trailing `-`,
    trailing accounting suffixes (`125.40 DR` -> `-125.40`, `89.10 CR` -> `+89.10`),
    dual-separator US (`1,234.56`) and European (`1.234,56`) decimals, and single-comma
    decimals (`-45,67` -> `-45.67`, `120,5` -> `120.5`) while preserving 3-digit US
    thousands grouping (`1,000` -> `1000.0`, `12,345,678` -> `12345678.0`).
    """
    if raw_amount is None or isinstance(raw_amount, bool):
        raise ValueError("Amount cannot be empty.")
    s = (
        str(raw_amount)
        .replace("\u00a0", " ")
        .replace("\u202f", " ")
        .replace("\u2212", "-")
        .strip()
    )
    if not s:
        raise ValueError("Amount cannot be empty.")

    cr_dr_flag = ""
    m_crdr = _CR_DR_SUFFIX_RE.match(s)
    if m_crdr:
        s = m_crdr.group(1).strip()
        cr_dr_flag = m_crdr.group(2).upper()

    is_neg = False
    seen_sign = False
    seen_parens = False
    for _ in range(4):
        if s.startswith("(") and s.endswith(")") and not seen_parens:
            is_neg = True
            seen_parens = True
            s = s[1:-1].strip()
        elif s.endswith("-") and len(s) > 1 and not seen_sign:
            is_neg = True
            seen_sign = True
            s = s[:-1].strip()
        elif s.startswith("-") and not seen_sign:
            is_neg = True
            seen_sign = True
            s = s[1:].strip()
        elif s.startswith("+") and not seen_sign:
            seen_sign = True
            s = s[1:].strip()
        elif s and s[0] in ("$", "€", "£", "¥"):
            s = s[1:].strip()
        elif s and s[-1] in ("$", "€", "£", "¥"):
            s = s[:-1].strip()
        else:
            break

    if _SPACE_THOUSANDS_RE.match(s):
        s = s.replace(" ", "")

    if not s or not re.match(r"^(?:\d[\d.,]*|[.,]\d+)\Z", s):
        raise ValueError(f"Invalid numeric amount '{raw_amount}'.")

    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            if s.count(",") != 1:
                raise ValueError(f"Invalid numeric amount '{raw_amount}'.")
            norm_num = s.replace(".", "").replace(",", ".")
        else:
            if s.count(".") != 1:
                raise ValueError(f"Invalid numeric amount '{raw_amount}'.")
            norm_num = s.replace(",", "")
    elif "," in s:
        if s.count(",") == 1:
            int_part, frac_part = s.split(",", 1)
            if not frac_part or not frac_part.isdigit() or (int_part and not int_part.isdigit()):
                raise ValueError(f"Invalid numeric amount '{raw_amount}'.")
            if len(frac_part) in (1, 2) or len(frac_part) >= 4:
                norm_num = f"{int_part or '0'}.{frac_part}"
            elif len(frac_part) == 3 and 1 <= len(int_part) <= 3 and int_part[0] != "0":
                norm_num = f"{int_part}{frac_part}"
            elif int_part == "0" or not int_part:
                norm_num = f"0.{frac_part}"
            else:
                raise ValueError(f"Invalid numeric amount '{raw_amount}'.")
        elif _COMMA_THOUSANDS_RE.match(s):
            norm_num = s.replace(",", "")
        else:
            raise ValueError(f"Invalid numeric amount '{raw_amount}'.")
    elif s.count(".") > 1:
        if _DOT_THOUSANDS_RE.match(s):
            norm_num = s.replace(".", "")
        else:
            raise ValueError(f"Invalid numeric amount '{raw_amount}'.")
    else:
        norm_num = s

    try:
        dec = Decimal(norm_num)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid numeric amount '{raw_amount}'.") from exc
    if not dec.is_finite():
        raise ValueError(f"Amount '{raw_amount}' must be finite.")

    if cr_dr_flag == "DR":
        is_neg = True
    elif cr_dr_flag == "CR" and not is_neg:
        is_neg = False

    val = float(dec)
    if val == 0.0:
        return 0.0
    return -val if is_neg else val


def _detect_csv_delimiter(clean_text: str) -> str:
    return sniff_tabular_delimiter(clean_text)


def normalize_imported_account_type(raw_account_type: str) -> str:
    """Normalizes explicit CSV/TSV account type strings into one of the 10 canonical Ebenezer Money types."""
    cleaned = re.sub(r"[\s\-]+", " ", (raw_account_type or "").strip().lower()).strip()
    if not cleaned:
        return ""
    if cleaned in VALID_ACCOUNT_TYPES:
        return cleaned
    underscored = cleaned.replace(" ", "_")
    if underscored in VALID_ACCOUNT_TYPES:
        return underscored
    if cleaned in _ACCOUNT_TYPE_ALIASES:
        return _ACCOUNT_TYPE_ALIASES[cleaned]
    valid_list = ", ".join(sorted(VALID_ACCOUNT_TYPES))
    raise ValueError(f"Unrecognized account type '{raw_account_type}'. Expected one of: {valid_list}.")


def _infer_default_account_type(account_name: str, has_securities: bool) -> str:
    """Infers a sensible default account_type for auto-created multi-account rows (`DRY-21`)."""
    return infer_account_type_from_name(account_name, has_securities=has_securities)


def _compute_share_warnings(
    validated_rows: List[Dict[str, Any]],
    fallback_account_id: Optional[int],
    db_path: Optional[Union[str, Path]],
) -> List[str]:
    """Detects tickers whose net share count would become negative per account after importing `validated_rows`."""
    starting_by_key: Dict[Tuple[str, str], float] = {}
    label_by_acct_key: Dict[str, str] = {}
    multi_account = False

    try:
        accounts_by_id = compute_account_ledgers(db_path=db_path).get("accounts_by_id", {})
        for aid, acct in accounts_by_id.items():
            key = f"id:{int(aid)}"
            label_by_acct_key[key] = str(acct.get("name") or f"Account #{aid}")
            for p in acct.get("positions", []):
                starting_by_key[(key, str(p["ticker"]).upper())] = float(p["shares"])
    except Exception:
        pass

    acct_keys_seen: Set[str] = set()
    running = dict(starting_by_key)
    touched: Set[Tuple[str, str]] = set()

    for row in sorted(validated_rows, key=lambda r: (r["posted_date"], r["line_number"])):
        sym = str(row.get("ticker") or "").strip().upper()
        if not sym or sym == "CASH":
            continue
        res_aid = row.get("resolved_account_id")
        acct_name = str(row.get("account_name") or "").strip()
        if res_aid is not None and int(res_aid) > 0:
            acct_key = f"id:{int(res_aid)}"
            if acct_name and acct_key not in label_by_acct_key:
                label_by_acct_key[acct_key] = acct_name
        elif acct_name:
            acct_key = f"new:{normalize_text_key(acct_name)}"
            label_by_acct_key[acct_key] = acct_name
        elif fallback_account_id is not None and int(fallback_account_id) > 0:
            acct_key = f"id:{int(fallback_account_id)}"
        else:
            acct_key = "id:0"

        acct_keys_seen.add(acct_key)
        pair = (acct_key, sym)
        touched.add(pair)
        tx_t = str(row.get("tx_type") or "")
        sh = float(row.get("shares_delta") or 0.0)
        if tx_t in (TX_TYPE_SELL, TX_TYPE_SHARES_OUT):
            running[pair] = running.get(pair, 0.0) - abs(sh)
        elif tx_t == TX_TYPE_STOCK_SPLIT:
            running[pair] = running.get(pair, 0.0) + sh
        else:
            running[pair] = running.get(pair, 0.0) + abs(sh)

    if len(acct_keys_seen) > 1 or any(k.startswith("new:") for k in acct_keys_seen):
        multi_account = True

    warnings: List[str] = []
    for acct_key, sym in sorted(touched):
        end_sh = round(running.get((acct_key, sym), 0.0), 6)
        if end_sh < -1e-6:
            prefix = f"{label_by_acct_key.get(acct_key, 'Account')} — " if multi_account else ""
            warnings.append(
                f"{prefix}{sym} ends at {end_sh:g} shares because a sale occurred without a prior Opening Shares or Buy entry. "
                "Use Reconcile after import to match your brokerage share count."
            )
    return warnings


def parse_and_validate_csv_rows(
    csv_text: str,
    account_id: Optional[int] = None,
    column_mapping: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[
    CanonicalStatementBatch,
    List[str],
    Dict[str, str],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[str],
    str,
    int,
]:
    """
    Fingerprints CSV or TSV headers via `ebenezer.csv_profiles`, validates all non-blank data
    rows without mutating SQLite, and constructs a frozen `CanonicalStatementBatch`.
    """
    clean_csv = csv_text.lstrip("\ufeff")
    if not clean_csv.strip():
        raise CSVValidationError("CSV content cannot be empty.")
    if "\x00" in clean_csv or clean_csv.startswith("PK\x03\x04") or clean_csv.startswith("%PDF-"):
        raise CSVValidationError(
            "Binary file detected (such as Excel .xlsx or PDF). Export or save as plain-text .csv or .tsv first."
        )

    fallback_account_id: Optional[int] = (
        int(account_id) if (account_id is not None and int(account_id) > 0) else None
    )
    multi_account_mode = fallback_account_id is None

    saved_map: Dict[str, str] = {}
    if fallback_account_id is not None:
        try:
            saved_map = get_account_csv_mapping(fallback_account_id, db_path=db_path)
        except Exception:
            saved_map = {}

    physical_lines = clean_csv.splitlines(keepends=True)
    profile = detect_csv_institution_profile(physical_lines)
    header_line_idx = locate_profile_header_line_offset(
        physical_lines,
        profile=profile,
        explicit_mapping=column_mapping,
        saved_mapping=saved_map,
        multi_account_mode=multi_account_mode,
    )
    preamble_rows_skipped = header_line_idx
    header_line_num = header_line_idx + 1
    table_text = "".join(physical_lines[header_line_idx:]) if header_line_idx > 0 else clean_csv

    delimiter = _detect_csv_delimiter(table_text)
    detected_delimiter = "tab" if delimiter == "\t" else "comma"
    reader = csv.reader(io.StringIO(table_text), delimiter=delimiter)
    try:
        raw_headers = next(reader)
    except StopIteration as exc:
        raise CSVValidationError("CSV file is missing a header row.") from exc
    except csv.Error as exc:
        raise CSVValidationError(f"Unable to parse CSV/TSV header row: {exc}") from exc

    headers = [str(h).lstrip("\ufeff").strip() for h in raw_headers if str(h).strip()]
    if not headers:
        raise CSVValidationError("CSV file header row contains no column names.")

    resolved = resolve_profile_column_mapping(
        headers,
        profile=profile,
        explicit_mapping=column_mapping,
        saved_mapping=saved_map,
        multi_account_mode=multi_account_mode,
    )
    line_errors: List[Dict[str, Any]] = []

    has_security_cols = bool(resolved["ticker_col"] and resolved["shares_col"])
    has_cash_amt_cols = bool(resolved["amount_col"] or resolved["debit_col"] or resolved["credit_col"])

    if fallback_account_id is None and not resolved["account_col"]:
        line_errors.append(
            {
                "line_number": header_line_num,
                "column": "Account",
                "raw_value": ", ".join(headers),
                "message": (
                    f"Line {header_line_num} (Header): Select a target account or map an 'Account' column for multi-account import. "
                    f"Found columns: {headers}."
                ),
            }
        )
    if not resolved["date_col"]:
        line_errors.append(
            {
                "line_number": header_line_num,
                "column": "Date",
                "raw_value": ", ".join(headers),
                "message": (
                    f"Line {header_line_num} (Header): Missing Date column mapping. Found columns: {headers}. "
                    "Select your Date column in the mapper or rename it to 'Date'."
                ),
            }
        )
    if not resolved["payee_col"] and not has_security_cols:
        line_errors.append(
            {
                "line_number": header_line_num,
                "column": "Payee",
                "raw_value": ", ".join(headers),
                "message": (
                    f"Line {header_line_num} (Header): Missing Payee/Description column mapping. Found columns: {headers}. "
                    "Select your Payee column in the mapper or rename it to 'Payee'."
                ),
            }
        )
    if not has_cash_amt_cols and not has_security_cols:
        line_errors.append(
            {
                "line_number": header_line_num,
                "column": "Amount",
                "raw_value": ", ".join(headers),
                "message": (
                    f"Line {header_line_num} (Header): Missing Amount (or Debit/Credit, or Ticker+Shares) column mapping. "
                    f"Found columns: {headers}."
                ),
            }
        )

    if line_errors:
        empty_batch = CanonicalStatementBatch(
            source_format="csv",
            rows=(),
            profile_id=profile.profile_id,
            preamble_rows_skipped=preamble_rows_skipped,
            headers=headers,
            resolved_mapping=resolved,
            multi_account_mode=multi_account_mode,
        )
        return (
            empty_batch,
            list(empty_batch.headers),
            empty_batch.resolved_mapping_dict(),
            [],
            line_errors,
            [],
            detected_delimiter,
            preamble_rows_skipped,
        )

    existing_by_id: Dict[int, Dict[str, Any]] = {}
    existing_by_lower_name: Dict[str, Dict[str, Any]] = {}
    try:
        for acct in list_accounts(db_path=db_path):
            aid = int(acct["id"])
            existing_by_id[aid] = acct
            existing_by_lower_name[normalize_text_key(acct["name"])] = acct
    except Exception:
        pass
    payee_rules_list = load_payee_rules_readonly(db_path=db_path)

    clean_col_idx: Dict[str, int] = {}
    lower_col_to_clean: Dict[str, str] = {}
    for idx, raw_h in enumerate(raw_headers):
        stripped = str(raw_h).lstrip("\ufeff").strip()
        if stripped and stripped not in clean_col_idx:
            clean_col_idx[stripped] = idx
            lower_col_to_clean[stripped.lower()] = stripped

    def _cell(row_vals: List[str], col_name: str) -> str:
        if not col_name or col_name not in clean_col_idx:
            return ""
        pos = clean_col_idx[col_name]
        return row_vals[pos].strip() if pos < len(row_vals) and row_vals[pos] is not None else ""

    has_user_fee_override = (
        (column_mapping is not None and "fee_col" in column_mapping and column_mapping["fee_col"] is not None)
        or (bool(saved_map) and "fee_col" in saved_map and saved_map["fee_col"] is not None)
    )
    extra_fee_header_names: List[str] = []
    if not has_user_fee_override and profile.extra_fee_columns:
        for extra_cand in profile.extra_fee_columns:
            matched_extra = lower_col_to_clean.get(extra_cand.lower(), "")
            if matched_extra and matched_extra != resolved["fee_col"]:
                extra_fee_header_names.append(matched_extra)

    validated_rows: List[Dict[str, Any]] = []
    invert_sign = parse_bool_flag(resolved.get("invert_sign"))
    explicit_new_acct_types: Dict[str, str] = {}
    new_acct_has_securities: Dict[str, bool] = {}

    debit_col_has_positive = False
    debit_idx = clean_col_idx.get(resolved["debit_col"]) if resolved["debit_col"] else None
    if profile.allow_mixed_sign_debit_inflow and debit_idx is not None:
        try:
            probe_reader = csv.reader(io.StringIO(table_text), delimiter=delimiter)
            next(probe_reader, None)
            for p_row in probe_reader:
                if debit_idx < len(p_row) and p_row[debit_idx] and p_row[debit_idx].strip():
                    try:
                        if _parse_amount_str(p_row[debit_idx].strip()) > 0.0:
                            debit_col_has_positive = True
                            break
                    except ValueError:
                        continue
        except csv.Error:
            pass

    while True:
        row_offset = header_line_idx + reader.line_num + 1
        try:
            row_vals = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            err_line = max(row_offset, header_line_idx + reader.line_num)
            line_errors.append(
                {
                    "line_number": err_line,
                    "column": "CSV",
                    "raw_value": "",
                    "message": f"Line {err_line}: Malformed CSV/TSV row ({exc}).",
                }
            )
            break
        if not row_vals or all(not str(c or "").strip() for c in row_vals):
            continue

        raw_date = _cell(row_vals, resolved["date_col"])
        raw_payee = _cell(row_vals, resolved["payee_col"])
        raw_amt = _cell(row_vals, resolved["amount_col"])
        raw_debit = _cell(row_vals, resolved["debit_col"])
        raw_credit = _cell(row_vals, resolved["credit_col"])
        raw_action = _cell(row_vals, resolved["tx_type_col"])
        raw_ticker = normalize_security_ticker(_cell(row_vals, resolved["ticker_col"]))
        raw_shares = _cell(row_vals, resolved["shares_col"])
        raw_price = _cell(row_vals, resolved["price_col"])
        raw_fee = _cell(row_vals, resolved["fee_col"])
        raw_acct_name = _cell(row_vals, resolved["account_col"])
        raw_acct_type = _cell(row_vals, resolved["account_type_col"])

        if profile.should_skip_raw_row(
            raw_date=raw_date,
            raw_payee=raw_payee,
            raw_amt=raw_amt,
            raw_debit=raw_debit,
            raw_credit=raw_credit,
            raw_shares=raw_shares,
            has_prior_valid_rows=bool(validated_rows),
        ):
            continue

        if fallback_account_id is None and not raw_acct_name:
            line_errors.append(
                {
                    "line_number": row_offset,
                    "column": resolved["account_col"] or "Account",
                    "raw_value": "",
                    "message": (
                        f"Line {row_offset} ({resolved['account_col'] or 'Account'}): "
                        "Account name cannot be empty when importing into multiple accounts."
                    ),
                }
            )
            continue

        norm_acct_type = ""
        if raw_acct_type and (raw_acct_name or resolved["account_col"]):
            try:
                norm_acct_type = normalize_imported_account_type(raw_acct_type)
            except ValueError as exc:
                line_errors.append(
                    {
                        "line_number": row_offset,
                        "column": resolved["account_type_col"] or "Account_Type",
                        "raw_value": raw_acct_type,
                        "message": f"Line {row_offset} ({resolved['account_type_col'] or 'Account_Type'}): {exc}",
                    }
                )
                continue

        if raw_acct_name:
            acct_lower = normalize_text_key(raw_acct_name)
            if acct_lower not in existing_by_lower_name and norm_acct_type:
                prev_t = explicit_new_acct_types.get(acct_lower)
                if prev_t and prev_t != norm_acct_type:
                    line_errors.append(
                        {
                            "line_number": row_offset,
                            "column": resolved["account_type_col"] or "Account_Type",
                            "raw_value": raw_acct_type,
                            "message": (
                                f"Line {row_offset} ({resolved['account_type_col'] or 'Account_Type'}): "
                                f"Conflicting account types '{prev_t}' vs '{norm_acct_type}' for new account '{raw_acct_name}'."
                            ),
                        }
                    )
                    continue
                explicit_new_acct_types[acct_lower] = norm_acct_type

        if not raw_date:
            line_errors.append(
                {
                    "line_number": row_offset,
                    "column": resolved["date_col"],
                    "raw_value": "",
                    "message": f"Line {row_offset} ({resolved['date_col']}): Date value is empty.",
                }
            )
            continue

        try:
            posted_date = normalize_statement_date_str(raw_date)
        except ValueError as exc:
            line_errors.append(
                {
                    "line_number": row_offset,
                    "column": resolved["date_col"],
                    "raw_value": raw_date,
                    "message": f"Line {row_offset} ({resolved['date_col']}): {exc}",
                }
            )
            continue

        if not raw_payee and not raw_ticker:
            line_errors.append(
                {
                    "line_number": row_offset,
                    "column": resolved["payee_col"] or "Payee",
                    "raw_value": "",
                    "message": f"Line {row_offset}: Payee/Description cannot be empty on a cash entry.",
                }
            )
            continue

        memo = _cell(row_vals, resolved["memo_col"])
        amount_val: Optional[float] = None
        amt_col_label = resolved["amount_col"] or f"{resolved['debit_col']}/{resolved['credit_col']}" or "Amount"
        try:
            if raw_amt:
                amount_val = _parse_amount_str(raw_amt)
                if invert_sign and amount_val != 0.0:
                    amount_val = -amount_val
            elif raw_debit or raw_credit:
                raw_d_parsed = _parse_amount_str(raw_debit) if raw_debit else 0.0
                c_val = abs(_parse_amount_str(raw_credit)) if raw_credit else 0.0
                if (
                    profile.allow_mixed_sign_debit_inflow
                    and raw_debit
                    and not raw_credit
                    and debit_col_has_positive
                    and raw_d_parsed < 0.0
                ):
                    amount_val = abs(raw_d_parsed)
                else:
                    amount_val = c_val - abs(raw_d_parsed)
                if invert_sign and amount_val != 0.0:
                    amount_val = -amount_val
            elif not raw_ticker:
                raise ValueError("Amount cell is empty.")
        except ValueError as exc:
            line_errors.append(
                {
                    "line_number": row_offset,
                    "column": amt_col_label,
                    "raw_value": raw_amt or f"debit={raw_debit}, credit={raw_credit}",
                    "message": f"Line {row_offset} ({amt_col_label}): {exc}",
                }
            )
            continue

        shares_val: Optional[float] = None
        price_val = 0.0
        fee_val = 0.0
        orig_cash_ticker = ""
        if raw_ticker:
            try:
                shares_val = _parse_amount_str(raw_shares) if raw_shares else None
                if shares_val is None or abs(shares_val) <= 0.0:
                    act_l = (raw_action or "").strip().lower()
                    payee_l = (raw_payee or "").strip().lower()
                    is_cash_div_leg = profile.is_zero_share_cash_dividend_leg(
                        raw_action=raw_action,
                        amount_val=amount_val,
                    )
                    is_sec_act = (not is_cash_div_leg) and (
                        is_security_action_keyword(act_l, allow_substring_match=True)
                        or (act_l == "opening" and amount_val is None)
                        or (
                            act_l == ""
                            and any(
                                w in payee_l
                                for w in ("reinvest", "drip", "stock split", "buy ", "bought ", "sell ", "sold ")
                            )
                        )
                    )
                    cash_probe_type = (
                        infer_tx_type(
                            raw_action=raw_action,
                            ticker="",
                            shares_delta=None,
                            price_per_share=0.0,
                            amount=amount_val,
                            category="",
                            demote_unlinked_transfer=True,
                            require_valid_quantities=False,
                        )
                        if amount_val is not None
                        else ""
                    )
                    if is_sec_act or amount_val is None or cash_probe_type not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
                        raise ValueError("Shares quantity must be non-zero when Ticker is specified.")
                    orig_cash_ticker = raw_ticker
                    if raw_payee:
                        if orig_cash_ticker not in raw_payee.upper() and orig_cash_ticker not in memo.upper():
                            raw_payee = f"{raw_payee} — {orig_cash_ticker}"
                    else:
                        base_lbl = raw_action.strip() or (
                            "Cash Inflow" if float(amount_val) >= 0.0 else "Cash Outflow"
                        )
                        raw_payee = f"{base_lbl} — {orig_cash_ticker}"
                    raw_ticker = ""
                    shares_val = None
                else:
                    price_val = abs(_parse_amount_str(raw_price)) if raw_price else 0.0
                    fee_val = abs(_parse_amount_str(raw_fee)) if raw_fee else 0.0
                    for extra_fee_col in extra_fee_header_names:
                        extra_raw = _cell(row_vals, extra_fee_col)
                        if extra_raw:
                            fee_val = round(fee_val + abs(_parse_amount_str(extra_raw)), 2)
                    if profile.should_skip_core_sweep_row(
                        ticker=raw_ticker,
                        shares_val=shares_val,
                        price_val=price_val,
                        amount_val=amount_val,
                        raw_action=raw_action,
                        raw_payee=raw_payee,
                    ):
                        continue
            except ValueError as exc:
                line_errors.append(
                    {
                        "line_number": row_offset,
                        "column": resolved["shares_col"] or "Shares",
                        "raw_value": raw_shares,
                        "message": f"Line {row_offset}: {exc}",
                    }
                )
                continue

        raw_cat = _cell(row_vals, resolved["category_col"])
        if raw_ticker:
            resolved_cash_payee = raw_payee
            inferred_cat = infer_category(raw_payee or raw_ticker, float(amount_val or 0.0), raw_cat or None)
        else:
            resolved_cash_payee, inferred_cat = resolve_imported_payee_and_category(
                raw_payee,
                float(amount_val or 0.0),
                raw_cat or None,
                rules=payee_rules_list,
            )
            if (
                not raw_cat.strip()
                and amount_val is not None
                and float(amount_val) > 0.0
                and "dividend" in (raw_action or "").strip().lower()
                and inferred_cat in ("income", "uncategorized", "other_inflow")
            ):
                inferred_cat = "dividend"
            if (
                orig_cash_ticker
                and orig_cash_ticker not in resolved_cash_payee.upper()
                and orig_cash_ticker not in memo.upper()
            ):
                memo = f"{memo} ({orig_cash_ticker})".strip() if memo else orig_cash_ticker
        tx_type = infer_tx_type(
            raw_action=raw_action,
            ticker=raw_ticker,
            shares_delta=shares_val,
            price_per_share=price_val,
            amount=amount_val,
            category=inferred_cat,
            demote_unlinked_transfer=True,
        )
        if not raw_ticker and "transfer" in (raw_action or "").strip().lower() and inferred_cat in ("uncategorized", "essential", "income", "other_inflow"):
            inferred_cat = "transfer"
        if raw_ticker and tx_type == TX_TYPE_SHARES_IN and not raw_cat.strip():
            act_low = (raw_action or "").strip().lower()
            payee_low = (raw_payee or "").lower()
            has_transfer_cue = any(
                kw in act_low or kw in payee_low
                for kw in ("transfer", "rollover", "xfer", "journal")
            )
            if "opening" in act_low or (
                not has_transfer_cue and re.search(r"\bopening\b", payee_low)
            ):
                inferred_cat = "opening"
            elif inferred_cat in ("uncategorized", "essential", "income", "other_inflow"):
                inferred_cat = "transfer"

        cost_basis_val: Optional[float] = None
        has_explicit_security_amount = bool(
            raw_ticker and amount_val is not None and abs(float(amount_val)) > 0.0
        )
        if raw_ticker:
            abs_sh = abs(float(shares_val or 0.0))
            if tx_type == TX_TYPE_BUY:
                if has_explicit_security_amount:
                    target_cost = round(abs(float(amount_val)), 2)
                    if price_val <= 0.0 and target_cost > fee_val and abs_sh > 0.0:
                        price_val = round((target_cost - fee_val) / abs_sh, 8)
                    preview_amt = -target_cost
                    cost_basis_val = target_cost
                else:
                    calc_cost = round(abs_sh * price_val + fee_val, 2)
                    preview_amt = -calc_cost
                    cost_basis_val = calc_cost
                norm_sh = abs_sh
            elif tx_type == TX_TYPE_SELL:
                if has_explicit_security_amount:
                    target_proceeds = round(abs(float(amount_val)), 2)
                    if price_val <= 0.0 and abs_sh > 0.0:
                        price_val = round((target_proceeds + fee_val) / abs_sh, 8)
                    preview_amt = target_proceeds
                else:
                    preview_amt = round(abs_sh * price_val - fee_val, 2)
                cost_basis_val = 0.0
                norm_sh = -abs_sh
            elif tx_type == TX_TYPE_REINVEST_DIV:
                preview_amt = 0.0
                if has_explicit_security_amount:
                    target_reinv = round(abs(float(amount_val)), 2)
                    if price_val <= 0.0 and target_reinv > fee_val and abs_sh > 0.0:
                        price_val = round((target_reinv - fee_val) / abs_sh, 8)
                    cost_basis_val = target_reinv
                else:
                    cost_basis_val = round(abs_sh * price_val + fee_val, 2)
                norm_sh = abs_sh
            elif tx_type == TX_TYPE_SHARES_OUT:
                preview_amt = 0.0
                cost_basis_val = 0.0
                norm_sh = -abs_sh
            elif tx_type == TX_TYPE_STOCK_SPLIT:
                preview_amt = 0.0
                cost_basis_val = 0.0
                norm_sh = float(shares_val or 0.0)
            else:
                preview_amt = 0.0
                norm_sh = abs_sh
            eff_payee = raw_payee or f"{tx_type.replace('_', ' ').title()} — {raw_ticker}"
        else:
            preview_amt = round(float(amount_val or 0.0), 2)
            norm_sh = 0.0
            eff_payee = resolved_cash_payee

        ext_id = _cell(row_vals, resolved["external_id_col"]) or None
        raw_rec = _cell(row_vals, resolved["recurrence_years_col"])
        rec_years = 0
        if raw_rec:
            if not raw_rec.isdigit():
                line_errors.append(
                    {
                        "line_number": row_offset,
                        "column": resolved["recurrence_years_col"],
                        "raw_value": raw_rec,
                        "message": f"Line {row_offset} ({resolved['recurrence_years_col']}): Recurrence years must be a non-negative integer.",
                    }
                )
                continue
            rec_years = int(raw_rec)

        if raw_acct_name:
            acct_lower = normalize_text_key(raw_acct_name)
            if raw_ticker:
                new_acct_has_securities[acct_lower] = True

        row_dict: Dict[str, Any] = {
            "line_number": row_offset,
            "posted_date": posted_date,
            "tx_type": tx_type,
            "payee": eff_payee,
            "amount": preview_amt,
            "ticker": raw_ticker,
            "shares_delta": norm_sh,
            "price_per_share": price_val,
            "fee": fee_val,
            "category": inferred_cat,
            "memo": memo,
            "external_id": ext_id,
            "recurrence_years": rec_years,
            "_raw_account_name": raw_acct_name,
            "_raw_statement_payee": raw_payee,
            "_raw_action": raw_action,
            "_has_explicit_security_amount": has_explicit_security_amount,
        }
        if cost_basis_val is not None:
            row_dict["cost_basis_delta"] = cost_basis_val
        validated_rows.append(row_dict)

    if not validated_rows and not line_errors:
        line_errors.append(
            {
                "line_number": header_line_num + 1,
                "column": "CSV",
                "raw_value": "",
                "message": "CSV file contains a header row but 0 transaction rows.",
            }
        )

    fallback_acct = existing_by_id.get(fallback_account_id) if fallback_account_id is not None else None
    canonical_drafts: List[CanonicalRegisterDraft] = []
    for row in validated_rows:
        raw_acct = str(row.pop("_raw_account_name", "") or "").strip()
        if raw_acct:
            acct_lower = normalize_text_key(raw_acct)
            matched = existing_by_lower_name.get(acct_lower)
            if matched:
                row["account_name"] = str(matched["name"])
                row["account_type"] = str(matched["account_type"])
                row["resolved_account_id"] = int(matched["id"])
                row["will_create_account"] = False
            else:
                inferred_type = explicit_new_acct_types.get(acct_lower) or _infer_default_account_type(
                    raw_acct, bool(new_acct_has_securities.get(acct_lower))
                )
                row["account_name"] = raw_acct
                row["account_type"] = inferred_type
                row["resolved_account_id"] = None
                row["will_create_account"] = True
        elif fallback_acct is not None:
            row["account_name"] = str(fallback_acct["name"])
            row["account_type"] = str(fallback_acct["account_type"])
            row["resolved_account_id"] = int(fallback_acct["id"])
            row["will_create_account"] = False
        else:
            row["account_name"] = ""
            row["account_type"] = ""
            row["resolved_account_id"] = fallback_account_id
            row["will_create_account"] = False

        has_explicit_cb = "cost_basis_delta" in row
        draft = CanonicalRegisterDraft(
            posted_date=row["posted_date"],
            tx_type=row["tx_type"],
            payee=row["payee"],
            raw_statement_payee=row["_raw_statement_payee"] or row["payee"],
            amount=row["amount"],
            category=row["category"],
            ticker=row["ticker"],
            shares_delta=row["shares_delta"],
            price_per_share=row["price_per_share"],
            fee=row["fee"],
            cost_basis_delta=row.get("cost_basis_delta"),
            memo=row["memo"],
            external_id=row["external_id"],
            account_id=row["resolved_account_id"],
            account_name=row["account_name"],
            account_type=row["account_type"],
            raw_action=row.get("_raw_action") or None,
            preserve_explicit_security_amount=bool(row.get("_has_explicit_security_amount")),
            recurrence_years=row["recurrence_years"],
            line_number=row["line_number"],
        )
        canonical_drafts.append(draft)
        row["posted_date"] = draft.posted_date
        row["tx_type"] = draft.tx_type
        row["payee"] = draft.payee
        row["amount"] = draft.amount
        row["ticker"] = draft.ticker
        row["shares_delta"] = draft.shares_delta
        row["price_per_share"] = draft.price_per_share
        row["fee"] = draft.fee
        row["category"] = draft.category
        row["memo"] = draft.memo
        row["external_id"] = draft.external_id
        row["account_name"] = draft.account_name
        row["account_type"] = draft.account_type
        row["_raw_statement_payee"] = draft.raw_statement_payee
        if has_explicit_cb:
            row["cost_basis_delta"] = draft.cost_basis_delta

    batch = CanonicalStatementBatch(
        source_format="csv",
        rows=canonical_drafts if not line_errors else (),
        profile_id=profile.profile_id,
        preamble_rows_skipped=preamble_rows_skipped,
        headers=headers,
        resolved_mapping=resolved,
        multi_account_mode=multi_account_mode,
    )
    warnings = (
        _compute_share_warnings(validated_rows, fallback_account_id=fallback_account_id, db_path=db_path)
        if not line_errors
        else []
    )
    return (
        batch,
        list(batch.headers),
        batch.resolved_mapping_dict(),
        validated_rows,
        line_errors,
        warnings,
        detected_delimiter,
        preamble_rows_skipped,
    )


def inspect_csv_headers_and_preview(
    csv_text: str,
    account_id: Optional[int] = None,
    column_mapping: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Inspects a CSV or TSV file without mutating SQLite, returning detected headers, delimiter,
    resolved column mapping, preamble rows skipped, a 5-row normalized preview, line-numbered
    validation errors, reconciliation warnings, and the Zero-PII AI prompt.
    """
    (
        _batch,
        headers,
        resolved,
        validated_rows,
        line_errors,
        warnings,
        detected_delimiter,
        preamble_rows_skipped,
    ) = parse_and_validate_csv_rows(
        csv_text=csv_text,
        account_id=account_id,
        column_mapping=column_mapping,
        db_path=db_path,
    )
    header_line_num = preamble_rows_skipped + 1
    new_accounts = list(
        dict.fromkeys(
            f"{r['account_name']} ({r['account_type']})"
            for r in validated_rows
            if r.get("will_create_account") and r.get("account_name")
        )
    )
    return {
        "headers": headers,
        "detected_delimiter": detected_delimiter,
        "preamble_rows_skipped": preamble_rows_skipped,
        "resolved_mapping": resolved,
        "accounts_to_create": new_accounts,
        "total_data_rows": len(validated_rows)
        + len([e for e in line_errors if e["line_number"] > header_line_num]),
        "valid_row_count": len(validated_rows),
        "valid": len(line_errors) == 0 and len(validated_rows) > 0,
        "preview_rows": [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in validated_rows[:5]
        ],
        "line_errors": line_errors[:25],
        "error_count": len(line_errors),
        "warnings": warnings,
        "zero_pii_ai_prompt": ZERO_PII_AI_CONVERTER_PROMPT,
    }


def import_csv_transactions(
    account_id: Optional[int],
    csv_text: str,
    column_mapping: Optional[Dict[str, Any]] = None,
    save_mapping: bool = False,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Validates every CSV or TSV row up-front, auto-creates any missing accounts referenced by an
    optional `Account` column, and atomically imports new records into `transactions` with
    deterministic SHA-256 deduplication and cross-account transfer linking.
    """
    with progress_scope("csv_import", "Validating CSV statement rows…"):
        return _import_csv_transactions_impl(
            account_id=account_id,
            csv_text=csv_text,
            column_mapping=column_mapping,
            save_mapping=save_mapping,
            db_path=db_path,
        )


def _import_csv_transactions_impl(
    account_id: Optional[int],
    csv_text: str,
    column_mapping: Optional[Dict[str, Any]] = None,
    save_mapping: bool = False,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    (
        batch,
        _headers,
        resolved,
        validated_rows,
        line_errors,
        warnings,
        detected_delimiter,
        preamble_rows_skipped,
    ) = parse_and_validate_csv_rows(
        csv_text=csv_text,
        account_id=account_id,
        column_mapping=column_mapping,
        db_path=db_path,
    )
    if line_errors:
        summary = "; ".join(err["message"] for err in line_errors[:5])
        if len(line_errors) > 5:
            summary += f" (+{len(line_errors) - 5} additional row errors)"
        raise CSVValidationError(
            f"CSV import aborted ({len(line_errors)} validation error(s)): {summary}",
            line_errors=line_errors,
            preamble_rows_skipped=preamble_rows_skipped,
            resolved_mapping=resolved,
        )

    fallback_account_id: Optional[int] = (
        int(account_id) if (account_id is not None and int(account_id) > 0) else None
    )
    existing_accounts = list_accounts(db_path=db_path)
    acct_by_id: Dict[int, Dict[str, Any]] = {int(a["id"]): a for a in existing_accounts}
    acct_id_by_lower_name: Dict[str, int] = {
        normalize_text_key(a["name"]): int(a["id"]) for a in existing_accounts
    }
    existing_ids: Set[int] = set(acct_by_id.keys())

    needs_fallback = any(
        (r.get("resolved_account_id") is not None and int(r["resolved_account_id"]) == fallback_account_id and not r.get("will_create_account"))
        or (not r.get("account_name") and fallback_account_id is not None)
        for r in validated_rows
    )
    if fallback_account_id is not None and (needs_fallback or save_mapping):
        if fallback_account_id not in existing_ids:
            raise ValueError(f"Account id={fallback_account_id} does not exist.")
        if bool(acct_by_id[fallback_account_id].get("is_closed", False)):
            raise ValueError(
                f"Target account id={fallback_account_id} is closed and cannot receive CSV imports."
            )

    for item in validated_rows:
        acct_name = str(item.get("account_name") or "").strip()
        acct_key_pre = normalize_text_key(acct_name)
        check_aid: Optional[int] = None
        if acct_key_pre and acct_key_pre in acct_id_by_lower_name:
            check_aid = acct_id_by_lower_name[acct_key_pre]
        elif item.get("resolved_account_id") is not None and int(item["resolved_account_id"]) > 0:
            check_aid = int(item["resolved_account_id"])
        elif fallback_account_id is not None:
            check_aid = fallback_account_id
        if check_aid is not None:
            if check_aid not in acct_by_id:
                raise ValueError(f"Account id={check_aid} does not exist.")
            if bool(acct_by_id[check_aid].get("is_closed", False)):
                raise ValueError(
                    f"Target account id={check_aid} is closed and cannot receive CSV imports."
                )

    csv_tickers = sorted(
        {
            draft.ticker
            for draft in batch.rows
            if draft.ticker
        }
    )
    if csv_tickers:
        try_seed_register_tickers(csv_tickers, db_path=db_path)

    did_mutate = False
    created_account_names: List[str] = []
    imported_count = 0
    deduplicated_count = 0
    matched_transfers = 0
    imported_ids: List[int] = []
    target_account_ids: List[int] = []
    seen_target_ids: Set[int] = set()
    dates_by_acct: Dict[int, List[str]] = {}
    claimed_mirror_ids: Set[int] = set()
    claimed_unlinked_ids: Set[int] = set()

    with get_db_connection(db_path=db_path, write=True) as conn:
        acct_status_rows = conn.execute(
            "SELECT id, EB_LOWER(TRIM(name)) AS lower_name, COALESCE(is_closed, 0) AS is_closed FROM accounts"
        ).fetchall()
        conn_closed_by_id = {int(r["id"]): bool(r["is_closed"]) for r in acct_status_rows}
        conn_id_by_lower_name = {str(r["lower_name"]): int(r["id"]) for r in acct_status_rows}
        if fallback_account_id is not None and (needs_fallback or save_mapping):
            if fallback_account_id not in conn_closed_by_id:
                raise ValueError(f"Account id={fallback_account_id} does not exist.")
            if conn_closed_by_id[fallback_account_id]:
                raise ValueError(
                    f"Target account id={fallback_account_id} is closed and cannot receive CSV imports."
                )

        for draft in batch.rows:
            acct_name = draft.account_name
            if not acct_name:
                continue
            acct_lower = normalize_text_key(acct_name)
            if acct_lower not in conn_id_by_lower_name:
                acct_type = draft.account_type or "checking"
                created_acct = create_account(
                    name=acct_name,
                    account_type=acct_type,
                    owner=infer_account_owner_from_name(acct_name, acct_type),
                    bump_revision=False,
                    db_path=db_path,
                    conn=conn,
                )
                new_aid = int(created_acct["id"])
                conn_id_by_lower_name[acct_lower] = new_aid
                conn_closed_by_id[new_aid] = False
                created_account_names.append(str(created_acct["name"]))
                did_mutate = True

        if save_mapping and fallback_account_id is not None and fallback_account_id in conn_closed_by_id:
            save_account_csv_mapping(
                account_id=fallback_account_id,
                mapping=resolved,
                bump_revision=False,
                db_path=db_path,
                conn=conn,
            )
            did_mutate = True

        total_csv_rows = len(batch.rows)
        csv_throttler = ProgressThrottler(every_n=250)
        seen_batch_keys: Dict[Tuple[Any, ...], int] = {}
        for row_ord, draft in enumerate(batch.rows, start=1):
            csv_throttler.tick(
                row_ord,
                total_csv_rows,
                lambda c, t: f"Importing transactions ({c:,} of {t:,} rows)…",
                phase="csv_import",
            )
            acct_name = draft.account_name
            acct_key = normalize_text_key(acct_name)
            if acct_key and acct_key in conn_id_by_lower_name:
                row_account_id = conn_id_by_lower_name[acct_key]
            elif draft.account_id is not None and int(draft.account_id) > 0:
                row_account_id = int(draft.account_id)
            elif fallback_account_id is not None:
                row_account_id = fallback_account_id
            else:
                raise ValueError(f"Line {draft.line_number}: Unable to resolve target account.")

            if row_account_id not in conn_closed_by_id:
                raise ValueError(f"Account id={row_account_id} does not exist.")
            if conn_closed_by_id[row_account_id]:
                raise ValueError(
                    f"Target account id={row_account_id} is closed and cannot receive CSV imports."
                )

            if row_account_id not in seen_target_ids:
                seen_target_ids.add(row_account_id)
                target_account_ids.append(row_account_id)
            dates_by_acct.setdefault(row_account_id, []).append(draft.posted_date)

            b_key = (
                int(row_account_id),
                draft.posted_date,
                str(draft.tx_type or "").strip().lower(),
                draft.amount,
                draft.ticker,
                round(float(draft.shares_delta), 6),
                " ".join((draft.raw_statement_payee or draft.payee).strip().lower().split()),
                str(draft.external_id or "").strip().lower(),
            )
            batch_occ = seen_batch_keys.get(b_key, 0)
            seen_batch_keys[b_key] = batch_occ + 1

            res = import_statement_transaction(
                account_id=row_account_id,
                posted_date=draft.posted_date,
                tx_type=draft.tx_type,
                payee=draft.payee,
                raw_statement_payee=draft.raw_statement_payee or draft.payee,
                amount=draft.amount,
                ticker=draft.ticker,
                shares_delta=draft.shares_delta,
                price_per_share=draft.price_per_share,
                fee=draft.fee,
                cost_basis_delta=draft.cost_basis_delta,
                category=draft.category,
                memo=draft.memo,
                external_id=draft.external_id,
                recurrence_years=draft.recurrence_years,
                claimed_mirror_ids=claimed_mirror_ids,
                claimed_unlinked_ids=claimed_unlinked_ids,
                bump_revision=False,
                preserve_explicit_security_amount=draft.preserve_explicit_security_amount,
                batch_occurrence_index=batch_occ,
                db_path=db_path,
                conn=conn,
                skip_market_seed=True,
            )
            if res.get("deduplicated"):
                deduplicated_count += 1
                if res.get("upgraded_user_entry"):
                    did_mutate = True
            elif res.get("matched_mirror_only"):
                matched_transfers += 1
                did_mutate = True
            else:
                imported_count += 1
                imported_ids.append(int(res["id"]))
                did_mutate = True
                if res.get("matched_transfer"):
                    matched_transfers += 1

        for aid, dts in dates_by_acct.items():
            if dts:
                if record_account_download_metadata(
                    account_id=aid,
                    download_start=min(dts),
                    download_end=max(dts),
                    ledger_balance=None,
                    ledger_as_of=None,
                    clear_ledger_balance_when_none=True,
                    bump_revision=False,
                    db_path=db_path,
                    conn=conn,
                ):
                    did_mutate = True

        if not is_mcp_readonly_mode():
            lock_cur = conn.execute(
                "UPDATE system_state SET created_via_mcp = 0 WHERE id = 1 AND COALESCE(created_via_mcp, 0) != 0"
            )
            if lock_cur.rowcount:
                did_mutate = True

        if did_mutate:
            bump_state_revision("import_csv_batch", db_path=db_path, conn=conn)

    primary_account_id = fallback_account_id if fallback_account_id is not None else (
        target_account_ids[0] if target_account_ids else 0
    )
    return {
        "source": "csv",
        "detected_delimiter": detected_delimiter,
        "preamble_rows_skipped": preamble_rows_skipped,
        "account_id": primary_account_id,
        "target_account_ids": target_account_ids,
        "accounts_created": created_account_names,
        "imported_count": imported_count,
        "deduplicated_count": deduplicated_count,
        "matched_transfers": matched_transfers,
        "imported_ids": imported_ids,
        "resolved_mapping": resolved,
        "warnings": warnings,
    }



def exchange_simplefin_setup_token(
    setup_token: str,
    db_path: Optional[Union[str, Path]] = None,
) -> str:
    """Exchanges a Base64 SimpleFIN Setup Token for a persistent read-only Access URL."""
    return simplefin_sync.exchange_simplefin_setup_token(
        setup_token=setup_token,
        db_path=db_path,
        external_source_flags_fn=get_external_source_flags,
    )


def preview_simplefin_accounts(
    setup_token: Optional[str] = None,
    slug: Optional[str] = None,
    mock_payload: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Previews SimpleFIN accounts while preserving `ingestion` token/flag monkeypatches."""
    return simplefin_sync.preview_simplefin_accounts(
        setup_token=setup_token,
        slug=slug,
        mock_payload=mock_payload,
        db_path=db_path,
        exchange_token_fn=exchange_simplefin_setup_token,
        external_source_flags_fn=get_external_source_flags,
    )


def sync_simplefin_transactions(
    account_id: Optional[int] = None,
    access_url: Optional[str] = None,
    setup_token: Optional[str] = None,
    mock_payload: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    account_mappings: Optional[Dict[str, int]] = None,
    start_date: Optional[str] = None,
    slug: Optional[str] = None,
) -> Dict[str, Any]:
    """Syncs SimpleFIN accounts while preserving `ingestion` token/flag monkeypatches."""
    return simplefin_sync.sync_simplefin_transactions(
        account_id=account_id,
        access_url=access_url,
        setup_token=setup_token,
        mock_payload=mock_payload,
        db_path=db_path,
        account_mappings=account_mappings,
        start_date=start_date,
        slug=slug,
        exchange_token_fn=exchange_simplefin_setup_token,
        external_source_flags_fn=get_external_source_flags,
    )


__all__ = [
    "CSVValidationError",
    "PAYEE_CATEGORY_KEYWORDS",
    "SIMPLEFIN_DISABLED_ERROR",
    "ZERO_PII_AI_CONVERTER_PROMPT",
    "decode_uploaded_statement_bytes",
    "disconnect_simplefin_credentials",
    "exchange_simplefin_setup_token",
    "extract_ofx_statement_metadata",
    "fetch_simplefin_accounts",
    "import_csv_transactions",
    "import_ofx_transactions",
    "infer_category",
    "inspect_csv_headers_and_preview",
    "normalize_imported_account_type",
    "parse_and_validate_csv_rows",
    "preview_simplefin_accounts",
    "resolve_imported_payee_and_category",
    "scrub_claim_url",
    "scrub_url_credentials",
    "sync_simplefin_transactions",
]
