"""
Zero-PII Import Diagnostic Report Generator for Ebenezer Money.

Produces compact (`<= 30` lines, `<= 2,400` characters) structural diagnostic summaries
for failed `CSV`/`TSV`, `OFX`/`QFX`, and `JSON`/archive imports so users can copy or email
`support@ebenezermoney.com` without exposing filenames, account numbers, institution IDs,
personal names, medical/merchant payees, securities, or dollar magnitudes.
"""

import csv
from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from ebenezer.config import APP_DOMAIN
from ebenezer.db.connection import sniff_tabular_delimiter
from ebenezer.ingestion import decode_uploaded_statement_bytes

SUPPORT_EMAIL: str = f"support@{APP_DOMAIN}"
MAX_DIAGNOSTIC_LINES: int = 30
MAX_DIAGNOSTIC_CHARS: int = 2400
MAX_HEADER_CELL_CHARS: int = 40
MAX_DIAGNOSTIC_COLS_SHOWN: int = 12
MAX_LINE_WIDTH_CHARS: int = 118

SAFE_FILE_EXTENSIONS: FrozenSet[str] = frozenset(
    {
        ".csv",
        ".tsv",
        ".txt",
        ".ofx",
        ".qfx",
        ".json",
        ".xlsx",
        ".xls",
        ".pdf",
        ".zip",
    }
)

SAFE_HEADER_VOCAB: FrozenSet[str] = frozenset(
    {
        "date",
        "post",
        "posted",
        "posting",
        "trans",
        "transaction",
        "transactions",
        "trade",
        "settlement",
        "settle",
        "effective",
        "entry",
        "value",
        "dt",
        "time",
        "day",
        "month",
        "year",
        "years",
        "run",
        "description",
        "desc",
        "original",
        "payee",
        "merchant",
        "memo",
        "note",
        "notes",
        "narrative",
        "details",
        "reference",
        "ref",
        "id",
        "fitid",
        "check",
        "serial",
        "number",
        "num",
        "no",
        "code",
        "type",
        "action",
        "activity",
        "status",
        "cleared",
        "reconciled",
        "clr",
        "category",
        "categories",
        "sub",
        "subcategory",
        "tag",
        "tags",
        "split",
        "amount",
        "amounts",
        "amt",
        "net",
        "total",
        "gross",
        "signed",
        "debit",
        "debits",
        "dr",
        "withdrawal",
        "withdrawals",
        "outflow",
        "charge",
        "charges",
        "credit",
        "credits",
        "cr",
        "deposit",
        "deposits",
        "inflow",
        "payment",
        "payments",
        "balance",
        "balances",
        "bal",
        "running",
        "beginning",
        "ending",
        "summary",
        "symbol",
        "ticker",
        "cusip",
        "isin",
        "security",
        "instrument",
        "asset",
        "fund",
        "shares",
        "share",
        "quantity",
        "qty",
        "units",
        "unit",
        "price",
        "rate",
        "cost",
        "basis",
        "commission",
        "comm",
        "fee",
        "fees",
        "tax",
        "taxes",
        "dividend",
        "interest",
        "currency",
        "ccy",
        "usd",
        "eur",
        "gbp",
        "cad",
        "jpy",
        "account",
        "accounts",
        "acct",
        "name",
        "holder",
        "register",
        "portfolio",
        "owner",
        "institution",
        "bank",
        "card",
        "external",
        "recurrence",
        "in",
        "out",
        "to",
        "from",
        "of",
        "or",
        "and",
        "per",
    }
)

SAFE_ENUM_TOKENS: FrozenSet[str] = frozenset(
    {
        "BUY",
        "SELL",
        "DEBIT",
        "CREDIT",
        "REINVEST",
        "REINVEST_DIV",
        "DIV",
        "SPLIT",
        "STOCK_SPLIT",
        "XFER",
        "TRANSFER",
        "CHECK",
        "ACH",
        "POS",
        "ATM",
        "FEE",
        "CASH_IN",
        "CASH_OUT",
        "SHARES_IN",
        "SHARES_OUT",
        "OPENING_CASH",
        "BALANCE_ADJUSTMENT",
        "IN",
        "OUT",
        "DR",
        "CR",
        "TRUE",
        "FALSE",
        "YES",
        "NO",
    }
)

_MONTH_NAMES: FrozenSet[str] = frozenset(
    {
        "jan",
        "january",
        "feb",
        "february",
        "mar",
        "march",
        "apr",
        "april",
        "may",
        "jun",
        "june",
        "jul",
        "july",
        "aug",
        "august",
        "sep",
        "sept",
        "september",
        "oct",
        "october",
        "nov",
        "november",
        "dec",
        "december",
    }
)

SAFE_DIAGNOSTIC_ERROR_VOCAB: FrozenSet[str] = SAFE_HEADER_VOCAB | frozenset(
    {
        "line",
        "row",
        "rows",
        "header",
        "headers",
        "column",
        "columns",
        "cell",
        "cells",
        "file",
        "files",
        "content",
        "input",
        "cannot",
        "could",
        "be",
        "empty",
        "missing",
        "invalid",
        "unrecognized",
        "malformed",
        "expected",
        "found",
        "select",
        "target",
        "map",
        "mapper",
        "mapping",
        "rename",
        "it",
        "your",
        "for",
        "with",
        "without",
        "when",
        "where",
        "is",
        "are",
        "was",
        "not",
        "must",
        "at",
        "least",
        "one",
        "two",
        "three",
        "between",
        "valid",
        "numeric",
        "finite",
        "integer",
        "non",
        "negative",
        "zero",
        "specified",
        "format",
        "yyyy",
        "mm",
        "dd",
        "csv",
        "tsv",
        "ofx",
        "qfx",
        "json",
        "xml",
        "sgml",
        "binary",
        "detected",
        "such",
        "as",
        "excel",
        "xlsx",
        "xls",
        "pdf",
        "export",
        "save",
        "plain",
        "text",
        "first",
        "before",
        "after",
        "aborted",
        "validation",
        "error",
        "errors",
        "additional",
        "unable",
        "parse",
        "resolve",
        "locate",
        "conflicting",
        "types",
        "vs",
        "new",
        "multiple",
        "multi",
        "import",
        "importing",
        "into",
        "contains",
        "contain",
        "does",
        "do",
        "statement",
        "tags",
        "tag",
        "blocks",
        "block",
        "stmttrn",
        "invtranlist",
        "schema",
        "revision",
        "current",
        "release",
        "upgrade",
        "newer",
        "positive",
        "requires",
        "supports",
        "up",
        "to",
        "tables",
        "table",
        "payload",
        "object",
        "objects",
        "list",
        "dict",
        "dictionary",
        "string",
        "boolean",
        "bool",
        "null",
        "none",
        "key",
        "keys",
        "unknown",
        "unsupported",
        "duplicate",
        "orphan",
        "foreign",
        "version",
        "conflict",
        "stale",
        "mode",
        "real",
        "nominal",
        "fixed",
        "dynamic",
        "auto",
        "primary",
        "quicken",
        "moneydance",
        "archive",
        "backup",
        "ebenezer",
        "checking",
        "savings",
        "cash",
        "taxable",
        "traditional",
        "roth",
        "hsa",
        "loan",
        "asset",
        "other",
        "ma",
        "sma",
        "mma",
        "haircut",
        "return",
        "volatility",
        "guardrail",
        "floor",
        "cap",
        "upper",
        "lower",
        "adjustment",
        "factor",
        "runs",
        "monte",
        "carlo",
        "slippage",
        "tracked",
        "market",
        "intraday",
        "poll",
        "interval",
        "tickers",
        "synthetic",
        "symbols",
        "allowed",
        "supported",
        "characters",
        "field",
        "limit",
        "larger",
        "than",
        "unclosed",
        "quote",
        "unexpected",
        "end",
        "data",
        "decode",
    }
)

SAFE_QUOTED_LITERALS: FrozenSet[str] = frozenset(
    {
        "Date",
        "Amount",
        "Payee",
        "Account",
        "Account_Type",
        "Ticker",
        "Shares",
        "Price",
        "Fee",
        "Category",
        "Memo",
        "Action",
        "CSV",
        "TSV",
        "OFX",
        "QFX",
        "ebenezer_backup_v1",
        "backup_schema_revision",
        "real",
        "nominal",
        "fixed",
        "dynamic",
        "none",
        "MA",
        "SMA",
        "MMA",
        "15m",
        "1h",
        "Daily",
        "Manual",
        "primary",
        "checking",
        "savings",
        "cash",
        "taxable",
        "traditional",
        "roth",
        "hsa",
        "credit_card",
        "loan",
        "other_asset",
    }
)

SAFE_OFX_CONTAINERS: Tuple[str, ...] = (
    "SIGNONMSGSRSV1",
    "SIGNONMSGSRSV2",
    "BANKMSGSRSV1",
    "BANKMSGSRSV2",
    "CREDITCARDMSGSRSV1",
    "CREDITCARDMSGSRSV2",
    "INVSTMTMSGSRSV1",
    "INVSTMTMSGSRSV2",
    "SECLISTMSGSRSV1",
    "SECLISTMSGSRSV2",
    "STMTRS",
    "CCSTMTRS",
    "INVSTMTRS",
    "BANKTRANLIST",
    "INVTRANLIST",
    "INVPOSLIST",
    "SECLIST",
    "LEDGERBAL",
    "INVBAL",
)

SAFE_OFX_TX_TAGS: Tuple[str, ...] = (
    "STMTTRN",
    "BUYSTOCK",
    "SELLSTOCK",
    "BUYMF",
    "SELLMF",
    "BUYOTHER",
    "SELLOTHER",
    "BUYDEBT",
    "SELLDEBT",
    "BUYOPT",
    "SELLOPT",
    "REINVEST",
    "INCOME",
    "INVEXPENSE",
    "JRNLFUND",
    "JRNLSEC",
    "TRANSFER",
    "SPLIT",
    "MARGININTEREST",
    "RETROCASH",
    "RETOFCAP",
)

SAFE_OFX_INNER_TAGS: FrozenSet[str] = frozenset(
    {
        *SAFE_OFX_CONTAINERS,
        *SAFE_OFX_TX_TAGS,
        "INVBUY",
        "INVSELL",
        "INVTRAN",
        "INVBANKTRAN",
        "SECID",
        "SECINFO",
        "STOCKINFO",
        "MFINFO",
        "OTHERINFO",
        "DEBTINFO",
        "OPTINFO",
        "INVPOS",
        "POSSTOCK",
        "POSMF",
        "POSOTHER",
        "POSDEBT",
        "POSOPT",
        "TRNTYPE",
        "DTPOSTED",
        "DTUSER",
        "DTAVAIL",
        "DTTRADE",
        "DTSETTLE",
        "DTASOF",
        "DTPRICEASOF",
        "DTSTART",
        "DTEND",
        "TRNAMT",
        "FITID",
        "SRVRTID",
        "CHECKNUM",
        "REFNUM",
        "SIC",
        "PAYEEID",
        "NAME",
        "PAYEE",
        "EXTDNAME",
        "MEMO",
        "CURRENCY",
        "ORIGCURRENCY",
        "CURRATE",
        "CURSYM",
        "UNIQUEID",
        "UNIQUEIDTYPE",
        "SECNAME",
        "TICKER",
        "FIID",
        "UNITS",
        "UNITPRICE",
        "MARKUP",
        "MARKDOWN",
        "COMMISSION",
        "TAXES",
        "FEES",
        "LOAD",
        "WITHHOLDING",
        "TAXEXEMPT",
        "TOTAL",
        "GAIN",
        "SUBACCTSEC",
        "SUBACCTFUND",
        "SUBACCTFROM",
        "SUBACCTTO",
        "BUYTYPE",
        "SELLTYPE",
        "INCOMETYPE",
        "TFERACTION",
        "POSTYPE",
        "OLDUNITS",
        "NEWUNITS",
        "NUMERATOR",
        "DENOMINATOR",
        "MKTVAL",
        "HELDINACCT",
        "BALAMT",
        "AVAILCASH",
    }
)

SAFE_JSON_KEYS: FrozenSet[str] = frozenset(
    {
        "schema",
        "backup_schema_revision",
        "app_version",
        "source_format",
        "exported_at",
        "meta",
        "spot_prices",
        "tables",
        "all_items",
        "metadata",
        "local_settings",
        "payload",
        "raw_text",
        "import_mode",
        "selected_account_ids",
        "account_overrides",
        "new_datafile_name",
        "system_state",
        "user_profile",
        "portfolios",
        "accounts",
        "transactions",
        "transaction_splits",
        "capex_items",
        "portfolio_sleeves",
        "saved_strategies",
        "category_rules",
        "payee_rules",
        "market_ticker_backfill_status",
        "funding_account_id",
        "target_date",
        "created_date",
        "funding_source",
        "intraday_poll_interval",
    }
)

SAFE_MD_OBJ_TYPES: FrozenSet[str] = frozenset(
    {"acct", "txn", "curr", "csnap", "csplit", "rem", "sec", "oltxns"}
)

_NUMERIC_DATE_RE = re.compile(
    r"^(\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4})(?:([T\s]+)(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*(AM|PM|Z|[+-]\d{2}:?\d{2})?)?$",
    re.IGNORECASE,
)
_DMY_ALPHA_DATE_RE = re.compile(r"^(\d{1,2})([\-\s/]+)([A-Za-z]{3,9})([\-\s/]+)(\d{2,4})$")
_MDY_ALPHA_DATE_RE = re.compile(r"^([A-Za-z]{3,9})(\.?\s+)(\d{1,2})(,?\s+)(\d{2,4})$")
_OFX_TS_TZ_RE = re.compile(
    r"^(\d{8,14})(?:\.(\d+))?(?:\s*(\[[^\]]*\])|(Z|[+-]\d{2}:?\d{2}))$",
    re.IGNORECASE,
)
_OFX_YYYYMMDD_RE = re.compile(r"^(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$")
_CR_DR_MASK_RE = re.compile(r"^(.*?[\d\)])\s*(CR|DR)\.?$", re.IGNORECASE)
_NUMERIC_BODY_CHARS_RE = re.compile(r"^[\d$€£¥+\-(),.\s]+$")
_HEADER_TOKEN_RE = re.compile(r"([^\W\d_]+|\d+|[ _\-/().,:#%$&']+)", re.UNICODE)
_PLACEHOLDER_TOKEN_RE = re.compile(
    r"(?:VAL_SHAPE\([^)]*\)|<(?:EMPTY|ACCTID|BANKID|FID|ORG|TICKER|REDACTED_COLS|VENDOR_TAG|UNRECOGNIZED|KEY:(?:\d+|100\+)|WORD:(?:\d+|100\+)|TEXT:(?:\d+|100\+)|SYM:(?:\d+|100\+))>)"
)


def _bucket_len(length: int) -> str:
    if length <= 0:
        return "0"
    if length <= 99:
        return str(length)
    return "100+"


def _bucket_count(count: int) -> str:
    if count <= 0:
        return "0"
    if count <= 5:
        return str(count)
    if count <= 25:
        return "6-25"
    if count <= 100:
        return "26-100"
    if count <= 500:
        return "101-500"
    return "500+"


def _bucket_byte_size(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "0B"
    if num_bytes < 1024:
        return "<1KB"
    if num_bytes < 10 * 1024:
        return "1-10KB"
    if num_bytes < 100 * 1024:
        return "10-100KB"
    if num_bytes < 1024 * 1024:
        return "100KB-1MB"
    return ">1MB"


def extract_safe_extension(filename: str) -> str:
    """Extracts ONLY a lowercase file extension allowlist token (never the filename stem)."""
    if not filename or not isinstance(filename, str):
        return "<none>"
    suffix = Path(filename.strip()).suffix.lower()
    if not suffix:
        return "<none>"
    if suffix in SAFE_FILE_EXTENSIONS:
        return suffix
    return "<other_ext>"


def _mask_date_shape(s: str, *, allow_bare_ofx_date: bool = True) -> Optional[str]:
    m_num = _NUMERIC_DATE_RE.match(s)
    if m_num:
        d_part = re.sub(r"\d", "d", m_num.group(1))
        if not m_num.group(3):
            return d_part
        sep = "T" if "T" in (m_num.group(2) or "").upper() else " "
        t_part = re.sub(r"\d", "d", m_num.group(3))
        tz_raw = m_num.group(4) or ""
        if tz_raw.upper() in ("AM", "PM"):
            tz_part = " AA"
        elif tz_raw:
            tz_part = re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "d", tz_raw))
        else:
            tz_part = ""
        return f"{d_part}{sep}{t_part}{tz_part}"

    m_dmy = _DMY_ALPHA_DATE_RE.match(s)
    if m_dmy and m_dmy.group(3).lower() in _MONTH_NAMES:
        d1 = "d" * len(m_dmy.group(1))
        y1 = "d" * len(m_dmy.group(5))
        s1 = "-" if "-" in m_dmy.group(2) else ("/" if "/" in m_dmy.group(2) else " ")
        s2 = "-" if "-" in m_dmy.group(4) else ("/" if "/" in m_dmy.group(4) else " ")
        return f"{d1}{s1}Aaa{s2}{y1}"

    m_mdy = _MDY_ALPHA_DATE_RE.match(s)
    if m_mdy and m_mdy.group(1).lower() in _MONTH_NAMES:
        d1 = "d" * len(m_mdy.group(3))
        y1 = "d" * len(m_mdy.group(5))
        comma = "," if "," in m_mdy.group(4) else ""
        return f"Aaa {d1}{comma} {y1}"

    m_ofx_tz = _OFX_TS_TZ_RE.match(s)
    if m_ofx_tz:
        base_d = "d" * len(m_ofx_tz.group(1))
        frac_d = f".{'d' * len(m_ofx_tz.group(2))}" if m_ofx_tz.group(2) else ""
        br = m_ofx_tz.group(3) or m_ofx_tz.group(4) or ""
        masked_br = re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "d", br))
        return f"{base_d}{frac_d}{masked_br}"

    if allow_bare_ofx_date and _OFX_YYYYMMDD_RE.match(s):
        return "dddddddd"

    return None


def _mask_numeric_shape(s: str) -> Optional[str]:
    norm = s.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2212", "-").strip()
    suffix = ""
    m_crdr = _CR_DR_MASK_RE.match(norm)
    if m_crdr:
        norm = m_crdr.group(1).strip()
        suffix = f" {m_crdr.group(2).upper()}"

    if not norm or not any(ch.isdigit() for ch in norm):
        return None
    if not _NUMERIC_BODY_CHARS_RE.match(norm):
        return None

    compact = re.sub(r"\s+", " ", norm)
    last_dot = compact.rfind(".")
    last_comma = compact.rfind(",")
    last_sep = max(last_dot, last_comma)

    if last_sep >= 0:
        tail = compact[last_sep + 1 :]
        m_tail = re.match(r"^(\d{1,2})([\)\-\+$€£¥\s]*)$", tail)
        if m_tail:
            head = compact[:last_sep]
            sep_ch = compact[last_sep]
            masked_head = re.sub(r"\d+", "d+", head)
            masked_dec = "d" * len(m_tail.group(1))
            return f"{masked_head}{sep_ch}{masked_dec}{m_tail.group(2)}{suffix}"

    return f"{re.sub(r'\d+', 'd+', compact)}{suffix}"


def mask_cell_shape(val: Any, role: str = "unknown") -> str:
    """
    Converts a raw cell or scalar value into a Zero-PII structural shape:
      - Role-tagged identifiers -> `<ACCTID>`, `<BANKID>`, `<FID>`, `<ORG>`, `<TICKER>`
      - Dates/timestamps -> `dd/dd/dddd`, `dddd-dd-dd`, `dd-Aaa-dddd`, `dddddddd`
      - Currency/numbers -> `($d+,d+.dd)`, `$d+.dd`, `-d+,dd`, `d+.dd DR`, `d+` (hiding magnitude)
      - Payees, names, merchants, memos, free text -> `<TEXT:len>`
    """
    if val is None:
        return "<EMPTY>"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"

    role_low = (role or "unknown").strip().lower()
    if role_low in ("account_id", "acctid"):
        return "<ACCTID>"
    if role_low == "bankid":
        return "<BANKID>"
    if role_low == "fid":
        return "<FID>"
    if role_low == "org":
        return "<ORG>"
    if role_low == "ticker":
        return "<TICKER>"

    s = str(val).lstrip("\ufeff").strip()
    if not s:
        return "<EMPTY>"

    if role_low in ("payee", "memo", "name", "account_name", "merchant", "category"):
        return f"<TEXT:{_bucket_len(len(s))}>"

    dt_shape = _mask_date_shape(s, allow_bare_ofx_date=(role_low in ("date", "ofx_date")))
    if dt_shape is not None:
        return dt_shape

    num_shape = _mask_numeric_shape(s)
    if num_shape is not None:
        return num_shape

    if role_low in ("unknown", "action", "type", "status") and s.upper() in SAFE_ENUM_TOKENS:
        return s.upper()

    if not any(ch.isalpha() or ch.isdigit() for ch in s):
        return f"<SYM:{_bucket_len(len(s))}>"

    return f"<TEXT:{_bucket_len(len(s))}>"


def sanitize_header_cell(cell: Any) -> str:
    """
    Sanitizes a candidate CSV/TSV header cell using strict allowlist vocabulary matching:
      - Empty cell -> `<EMPTY>`
      - Data-like cell (date or signed/currency number with no non-month letters) -> `VAL_SHAPE(...)`
      - Standard words in `SAFE_HEADER_VOCAB` -> preserved (`"Post Date"`, `"Transaction Description"`)
      - Any non-allowlist word -> `<WORD:N>` (`"Paul"` -> `<WORD:4>`, `"Mayo"` -> `<WORD:4>`)
      - Any digit run -> `d+` (`"4491"` -> `d+`, `"987654321"` -> `d+`)
    """
    if cell is None:
        return "<EMPTY>"
    s = str(cell).lstrip("\ufeff").strip()
    if not s:
        return "<EMPTY>"

    dt_shape = _mask_date_shape(s, allow_bare_ofx_date=False)
    if dt_shape is not None:
        return f"VAL_SHAPE({dt_shape})"

    num_shape = _mask_numeric_shape(s)
    if num_shape is not None:
        return f"VAL_SHAPE({num_shape})"

    has_alnum = any(ch.isalpha() or ch.isdigit() for ch in s)
    if not has_alnum:
        return f"<SYM:{_bucket_len(len(s))}>"

    out_parts: List[str] = []
    pos = 0
    for m in _HEADER_TOKEN_RE.finditer(s):
        if m.start() > pos:
            out_parts.append("?")
        tok = m.group(0)
        if tok.isdigit():
            out_parts.append("d+")
        elif tok[0].isalpha():
            if tok.isascii() and tok.lower() in SAFE_HEADER_VOCAB:
                out_parts.append(tok)
            else:
                out_parts.append(f"<WORD:{_bucket_len(len(tok))}>")
        else:
            collapsed = re.sub(r"\s+", " ", tok)
            out_parts.append(collapsed)
        pos = m.end()
    if pos < len(s):
        out_parts.append("?")

    rendered = "".join(out_parts).strip()
    if len(rendered) > MAX_HEADER_CELL_CHARS:
        return rendered[: MAX_HEADER_CELL_CHARS - 3] + "..."
    return rendered


def sanitize_error_message(msg: str, max_line_number: int = 500) -> str:
    """
    Scrubs any exception or validator message through quoted-span shape masking plus
    an explicit English error-word allowlist so embedded column names, account names,
    payees, or amounts inside `ValueError` messages can never leak PII.
    """
    if not msg:
        return "<none>"
    text = " ".join(str(msg).splitlines()).strip()
    if not text:
        return "<none>"

    # 1. Redact bracketed column arrays such as `Found columns: ['Paul Dunn', ...]`
    text = re.sub(r"\[[^\[\]]*\]", "<REDACTED_COLS>", text)

    line_cap = max(1, min(int(max_line_number), 999))
    preserved_slots: List[str] = []

    def _stash(val: str) -> str:
        idx = len(preserved_slots)
        preserved_slots.append(val)
        return f"\x00SLOT{idx}\x00"

    # 2. Mask quoted literals unless exact canonical schema keyword
    def _replace_quoted(m: re.Match[str]) -> str:
        q_char = m.group(1)
        inner = m.group(2)
        if inner in SAFE_QUOTED_LITERALS:
            return _stash(f"{q_char}{inner}{q_char}")
        return _stash(f"{q_char}{mask_cell_shape(inner)}{q_char}")

    text = re.sub(r"(?<![A-Za-z])(['\"])([^\r\n]{0,160}?)\1(?![A-Za-z])", _replace_quoted, text)

    # 3. Preserve Line <N> up to max_line_number (clamped <= 999) before scrubbing remaining digits
    text = _PLACEHOLDER_TOKEN_RE.sub(lambda m: _stash(m.group(0)), text)

    def _preserve_line_ref(m: re.Match[str]) -> str:
        num = int(m.group(2))
        safe_num = str(num) if 1 <= num <= line_cap else "999+"
        return _stash(f"{m.group(1)} {safe_num}")

    text = re.sub(r"\b(Line|line)\s+(\d+)\b", _preserve_line_ref, text)

    # 4. Scrub all remaining words and numbers against SAFE_DIAGNOSTIC_ERROR_VOCAB
    scrubbed_parts: List[str] = []
    idx = 0
    token_re = re.compile(r"\x00SLOT\d+\x00|[^\W\d_]+|\d+", re.UNICODE)
    for m in token_re.finditer(text):
        if m.start() > idx:
            gap = text[idx : m.start()]
            scrubbed_parts.append(re.sub(r"[^ \t.,:;()/\-+='\"<>?]", "", gap))
        tok = m.group(0)
        if tok.startswith("\x00SLOT"):
            slot_i = int(tok[5:-1])
            scrubbed_parts.append(preserved_slots[slot_i])
        elif tok in ("d", "dd"):
            scrubbed_parts.append(tok)
        elif tok.isdigit():
            scrubbed_parts.append("d+")
        else:
            if tok.isascii() and tok.lower() in SAFE_DIAGNOSTIC_ERROR_VOCAB:
                scrubbed_parts.append(tok)
            else:
                scrubbed_parts.append(f"<WORD:{_bucket_len(len(tok))}>")
        idx = m.end()
    if idx < len(text):
        gap = text[idx:]
        scrubbed_parts.append(re.sub(r"[^ \t.,:;()/\-+='\"<>?]", "", gap))

    cleaned = re.sub(r"\s+", " ", "".join(scrubbed_parts)).strip()
    if len(cleaned) > 160:
        return cleaned[:157] + "..."
    return cleaned


def _format_row_cells(cells: Sequence[str], *, max_cols: int = MAX_DIAGNOSTIC_COLS_SHOWN) -> str:
    shown = list(cells[:max_cols])
    extra = len(cells) - len(shown)
    body = ", ".join(shown)
    if extra > 0:
        body = f"{body}, (+{_bucket_count(extra)} cols)"
    return f"[{body}]"


def _sniff_delim_for_diag(text: str) -> str:
    return sniff_tabular_delimiter(text)


def _build_csv_diagnostic_lines(
    raw_text: str,
    *,
    error_message: str,
    line_errors: Optional[Sequence[Mapping[str, Any]]],
    resolved_mapping: Optional[Mapping[str, Any]],
    preamble_rows_skipped: int,
    max_line_num: int,
) -> List[str]:
    lines: List[str] = []
    clean = raw_text.lstrip("\ufeff")
    if not clean.strip():
        lines.append("CSV_Structure: empty_input")
        if error_message:
            lines.append(f"Error: {sanitize_error_message(error_message, max_line_num)}")
        return lines

    if "\x00" in clean or clean.startswith("PK\x03\x04") or clean.startswith("%PDF-"):
        sig = (
            "zip_or_xlsx"
            if clean.startswith("PK\x03\x04")
            else ("pdf" if clean.startswith("%PDF-") else "embedded_nul_binary")
        )
        lines.append(f"Binary_Signature: {sig}")
        if error_message:
            lines.append(f"Error: {sanitize_error_message(error_message, max_line_num)}")
        return lines

    delim = _sniff_delim_for_diag(clean)
    delim_label = "tab" if delim == "\t" else "comma"

    phys_lines = clean.splitlines()
    non_empty_rows: List[Tuple[int, List[str]]] = []
    for idx_0, raw_ln in enumerate(phys_lines):
        if not raw_ln.strip():
            continue
        try:
            parsed = next(csv.reader([raw_ln], delimiter=delim))
        except (StopIteration, csv.Error):
            parsed = [raw_ln]
        non_empty_rows.append((idx_0 + 1, parsed))
        if len(non_empty_rows) >= 18:
            break

    row1_cols = len(non_empty_rows[0][1]) if non_empty_rows else 0
    hdr_line_target = preamble_rows_skipped + 1 if preamble_rows_skipped > 0 else (non_empty_rows[0][0] if non_empty_rows else 1)
    lines.append(
        f"CSV_Layout: delimiter={delim_label} | row1_cols={_bucket_count(row1_cols)} | preamble_skipped={_bucket_count(preamble_rows_skipped)}"
    )

    if non_empty_rows:
        r1_num, r1_vals = non_empty_rows[0]
        r1_sanitized = [sanitize_header_cell(c) for c in r1_vals]
        r1_tag = "Preamble_Row" if preamble_rows_skipped > 0 else "Row1_Header_Cand"
        lines.append(f"{r1_tag}(L{min(r1_num, 999)}): {_format_row_cells(r1_sanitized)}")

    header_row_idx_in_non_empty = 0
    if preamble_rows_skipped > 0:
        for pos_i, (lnum, rvals) in enumerate(non_empty_rows):
            if lnum >= hdr_line_target:
                header_row_idx_in_non_empty = pos_i
                hdr_sanitized = [sanitize_header_cell(c) for c in rvals]
                lines.append(f"Detected_Header(L{min(lnum, 999)}): {_format_row_cells(hdr_sanitized)}")
                break

    sample_entries = non_empty_rows[header_row_idx_in_non_empty + 1 : header_row_idx_in_non_empty + 4]
    for s_lnum, s_vals in sample_entries:
        shaped = [mask_cell_shape(c) for c in s_vals]
        lines.append(f"Row_Shape(L{min(s_lnum, 999)}): {_format_row_cells(shaped)}")

    if resolved_mapping:
        mapped_pairs: List[str] = []
        for canonical_k in (
            "date_col",
            "payee_col",
            "amount_col",
            "debit_col",
            "credit_col",
            "ticker_col",
            "shares_col",
            "price_col",
            "account_col",
        ):
            raw_mapped = str(resolved_mapping.get(canonical_k) or "").strip()
            if raw_mapped:
                short_k = canonical_k.replace("_col", "")
                mapped_pairs.append(f"{short_k}->{sanitize_header_cell(raw_mapped)}")
        lines.append(f"Mapped_Cols: {', '.join(mapped_pairs) if mapped_pairs else '<none>'}")

    if error_message:
        lines.append(f"Error_Summary: {sanitize_error_message(error_message, max_line_num)}")

    if line_errors:
        shown_errs = list(line_errors[:4])
        for err in shown_errs:
            raw_ln_num = err.get("line_number")
            ln_lbl = (
                f"L{int(raw_ln_num)}"
                if isinstance(raw_ln_num, int) and 1 <= int(raw_ln_num) <= min(max_line_num, 999)
                else "L?"
            )
            col_lbl = sanitize_header_cell(err.get("column") or "CSV")
            val_lbl = mask_cell_shape(err.get("raw_value"))
            msg_lbl = sanitize_error_message(str(err.get("message") or ""), max_line_num)
            lines.append(f"Line_Err({ln_lbl}, col={col_lbl}, shape={val_lbl}): {msg_lbl}")
        if len(line_errors) > len(shown_errs):
            rem = len(line_errors) - len(shown_errs)
            lines.append(f"More_Line_Errors: +{_bucket_count(rem)} additional validation error(s)")

    return lines


def _safe_ofx_header_enum(key: str, raw_val: str) -> str:
    val = (raw_val or "").strip().upper()
    if not val:
        return "absent"
    if key == "OFXHEADER":
        return val if val in ("100", "200") else "other"
    if key == "VERSION":
        return val if val in ("102", "103", "151", "160", "200", "202", "203", "211", "220") else "other"
    if key == "ENCODING":
        return val if val in ("USASCII", "UTF-8", "UTF8", "UNICODE", "ISO-8859-1") else "other"
    if key == "CHARSET":
        return val if val in ("1252", "WINDOWS-1252", "CP1252", "ISO-8859-1", "8859-1", "NONE") else "other"
    return "present"


def _extract_first_tag_raw(block: str, tag: str) -> str:
    esc = re.escape(tag)
    m_open = re.search(rf"<{esc}(?:\s+[^>]*)?(\s*/?)>", block, re.IGNORECASE)
    if not m_open or m_open.group(1).strip() == "/":
        return ""
    rest = block[m_open.end() :]
    m_cdata = re.match(r"\s*<!\[CDATA\[(.*?)\]\]>", rest, re.DOTALL)
    if m_cdata:
        return m_cdata.group(1).strip()
    m_val = re.match(r"([^<\r\n]*)", rest)
    return m_val.group(1).strip() if m_val else ""


def _build_ofx_diagnostic_lines(
    raw_text: str,
    *,
    error_message: str,
    max_line_num: int,
) -> List[str]:
    lines: List[str] = []
    text = raw_text or ""
    head = text[:1500]

    is_xml = bool(re.search(r"<\?xml\b|<\?OFX\b|OFXHEADER\s*=\s*[\"']2\d\d[\"']", head, re.IGNORECASE))
    syntax = "xml_v2" if is_xml else ("sgml_v1" if "<OFX" in text.upper() else "unrecognized")

    hdr_vals: Dict[str, str] = {}
    for h_key in ("OFXHEADER", "VERSION", "ENCODING", "CHARSET"):
        m_kv = re.search(rf"(?m)^\s*{h_key}\s*:\s*([^\r\n]+)", head, re.IGNORECASE)
        if not m_kv:
            m_kv = re.search(rf"\b{h_key}\s*=\s*[\"']([^\"']+)[\"']", head, re.IGNORECASE)
        hdr_vals[h_key] = _safe_ofx_header_enum(h_key, m_kv.group(1) if m_kv else "")

    intu_present = "present" if re.search(r"<INTU\.BID\b", text, re.IGNORECASE) else "absent"
    lines.append(
        f"OFX_Header: syntax={syntax} | OFXHEADER={hdr_vals['OFXHEADER']} | VERSION={hdr_vals['VERSION']} | "
        f"ENCODING={hdr_vals['ENCODING']} | CHARSET={hdr_vals['CHARSET']} | INTU.BID={intu_present}"
    )

    found_containers = [
        tag for tag in SAFE_OFX_CONTAINERS if re.search(rf"<{tag}\b", text, re.IGNORECASE)
    ]
    lines.append(
        f"Containers: {', '.join(found_containers[:10]) if found_containers else '<none>'}"
    )

    id_placeholders: List[str] = []
    for raw_tag, placeholder in (
        ("ACCTID", "<ACCTID>"),
        ("BANKID", "<BANKID>"),
        ("FID", "<FID>"),
        ("ORG", "<ORG>"),
    ):
        if re.search(rf"<{raw_tag}\b", text, re.IGNORECASE):
            id_placeholders.append(placeholder)
    lines.append(f"Redacted_ID_Tags: {', '.join(id_placeholders) if id_placeholders else '<none>'}")

    stmttrn_matches = list(
        re.finditer(
            r"<(STMTTRN)\b[^>]*>(.*?)(?:</STMTTRN\s*>|(?=<STMTTRN\b)|(?=</BANKTRANLIST\s*>)|(?=<LEDGERBAL\b)|$)",
            text,
            re.DOTALL | re.IGNORECASE,
        )
    )
    inv_alt = "|".join(t for t in SAFE_OFX_TX_TAGS if t != "STMTTRN")
    inv_matches = list(
        re.finditer(
            rf"<({inv_alt})\b[^>]*>(.*?)(?:</\1\s*>|(?=<(?:{inv_alt}|INVBANKTRAN)\b)|(?=</INVTRANLIST\s*>)|$)",
            text,
            re.DOTALL | re.IGNORECASE,
        )
    )
    secinfo_cnt = len(re.findall(r"<SECINFO\b", text, re.IGNORECASE))
    invpos_cnt = len(re.findall(r"<INVPOS\b", text, re.IGNORECASE))
    lines.append(
        f"Block_Counts: STMTTRN={_bucket_count(len(stmttrn_matches))} | INV_TX={_bucket_count(len(inv_matches))} | "
        f"SECINFO={_bucket_count(secinfo_cnt)} | INVPOS={_bucket_count(invpos_cnt)}"
    )

    sample_blocks: List[Tuple[str, str]] = []
    for m_b in (stmttrn_matches + inv_matches)[:2]:
        sample_blocks.append((m_b.group(1).upper(), m_b.group(2)))

    for idx_b, (b_tag, b_body) in enumerate(sample_blocks, start=1):
        inner_raw_tags = re.findall(r"<\s*([A-Za-z0-9._]+)\b", b_body)
        safe_inner: List[str] = []
        seen_t: set[str] = set()
        for t_cand in inner_raw_tags:
            t_up = t_cand.upper()
            mapped_t = t_up if t_up in SAFE_OFX_INNER_TAGS else "<VENDOR_TAG>"
            if mapped_t not in seen_t:
                seen_t.add(mapped_t)
                safe_inner.append(mapped_t)
        dt_val = (
            _extract_first_tag_raw(b_body, "DTPOSTED")
            or _extract_first_tag_raw(b_body, "DTTRADE")
            or _extract_first_tag_raw(b_body, "DTSETTLE")
        )
        amt_val = (
            _extract_first_tag_raw(b_body, "TRNAMT")
            or _extract_first_tag_raw(b_body, "TOTAL")
            or _extract_first_tag_raw(b_body, "UNITS")
        )
        dt_mask = mask_cell_shape(dt_val, role="ofx_date") if dt_val else "<EMPTY>"
        amt_mask = mask_cell_shape(amt_val) if amt_val else "<EMPTY>"
        tag_list_str = ",".join(safe_inner[:10])
        lines.append(
            f"Sample_Block_{idx_b}(<{b_tag}>): {tag_list_str or '<none>'} | dt={dt_mask} | amt={amt_mask}"
        )

    if error_message:
        lines.append(f"Error_Summary: {sanitize_error_message(error_message, max_line_num)}")
    return lines


def _build_json_diagnostic_lines(
    json_payload: Any,
    *,
    error_message: str,
) -> List[str]:
    lines: List[str] = []
    if not isinstance(json_payload, Mapping):
        root_t = type(json_payload).__name__ if json_payload is not None else "null"
        lines.append(f"JSON_Structure: root_type={root_t}")
        if error_message:
            lines.append(f"Error_Summary: {sanitize_error_message(error_message, 100)}")
        return lines

    unwrapped: Mapping[str, Any] = (
        json_payload["payload"]
        if (
            isinstance(json_payload.get("payload"), Mapping)
            and "tables" not in json_payload
            and "all_items" not in json_payload
        )
        else json_payload
    )

    safe_keys: List[str] = []
    for k in list(unwrapped.keys())[:12]:
        k_str = str(k)
        if k_str in SAFE_JSON_KEYS:
            safe_keys.append(k_str)
        else:
            safe_keys.append(f"<KEY:{_bucket_len(len(k_str))}>")

    raw_schema = unwrapped.get("schema")
    if raw_schema == "ebenezer_backup_v1":
        schema_lbl = "ebenezer_backup_v1"
    elif isinstance(unwrapped.get("all_items"), list):
        schema_lbl = "moneydance_json"
    elif raw_schema is None:
        schema_lbl = "<absent>"
    else:
        schema_lbl = "<UNRECOGNIZED>"

    lines.append(f"JSON_Root: schema={schema_lbl} | top_keys=[{', '.join(safe_keys)}]")

    tables_obj = unwrapped.get("tables")
    if isinstance(tables_obj, Mapping):
        tbl_states: List[str] = []
        for tbl_name in (
            "user_profile",
            "portfolios",
            "accounts",
            "transactions",
            "transaction_splits",
            "capex_items",
            "portfolio_sleeves",
            "saved_strategies",
            "category_rules",
            "payee_rules",
            "market_ticker_backfill_status",
        ):
            if tbl_name in tables_obj:
                t_val = tables_obj[tbl_name]
                if isinstance(t_val, list):
                    tbl_states.append(f"{tbl_name}={'non_empty' if len(t_val) > 0 else 'empty'}")
                else:
                    tbl_states.append(f"{tbl_name}=invalid_type")
        lines.append(f"Backup_Tables: {', '.join(tbl_states) if tbl_states else '<none>'}")

    all_items = unwrapped.get("all_items")
    if isinstance(all_items, list):
        obj_types: List[str] = []
        seen_ot: set[str] = set()
        for item in all_items[:200]:
            if isinstance(item, Mapping):
                ot = str(item.get("obj_type") or "").strip().lower()
                if ot:
                    safe_ot = ot if ot in SAFE_MD_OBJ_TYPES else "<other_obj>"
                    if safe_ot not in seen_ot:
                        seen_ot.add(safe_ot)
                        obj_types.append(safe_ot)
        lines.append(
            f"Archive_Items: count={_bucket_count(len(all_items))} | obj_types=[{', '.join(obj_types)}]"
        )

    if error_message:
        lines.append(f"Error_Summary: {sanitize_error_message(error_message, 100)}")
    return lines


def _enforce_diagnostic_bounds(lines: Sequence[str]) -> str:
    clamped_lines: List[str] = []
    for ln in lines:
        single = " ".join(str(ln).splitlines()).strip()
        if not single:
            continue
        if len(single) > MAX_LINE_WIDTH_CHARS:
            single = single[: MAX_LINE_WIDTH_CHARS - 3] + "..."
        clamped_lines.append(single)

    if len(clamped_lines) > MAX_DIAGNOSTIC_LINES:
        clamped_lines = [
            *clamped_lines[: MAX_DIAGNOSTIC_LINES - 1],
            "... (truncated to 30-line Zero-PII diagnostic cap)",
        ]

    joined = "\n".join(clamped_lines)
    while len(joined) > MAX_DIAGNOSTIC_CHARS and len(clamped_lines) > 2:
        clamped_lines = [
            *clamped_lines[:-2],
            "... (truncated to Zero-PII character cap)",
        ]
        joined = "\n".join(clamped_lines)
    return joined[:MAX_DIAGNOSTIC_CHARS]


def build_zero_pii_import_diagnostic(
    *,
    raw_text: Optional[str] = None,
    raw_bytes: Optional[bytes] = None,
    json_payload: Optional[Any] = None,
    filename: str = "",
    detected_encoding: str = "",
    channel: str = "auto",
    error_message: str = "",
    line_errors: Optional[Sequence[Mapping[str, Any]]] = None,
    resolved_mapping: Optional[Mapping[str, Any]] = None,
    preamble_rows_skipped: int = 0,
) -> str:
    """
    Builds a Zero-PII import diagnostic report (`<= 30` lines, `<= 2,400` chars) suitable
    for sharing with `support@ebenezermoney.com`.
    """
    eff_encoding = detected_encoding
    eff_text = raw_text

    if eff_text is None and raw_bytes is not None:
        eff_text, decoded_enc = decode_uploaded_statement_bytes(raw_bytes, filename=filename)
        if not eff_encoding:
            eff_encoding = decoded_enc

    if (
        eff_text is None
        and isinstance(json_payload, Mapping)
        and isinstance(json_payload.get("raw_text"), str)
    ):
        eff_text = json_payload["raw_text"]
        if channel in ("auto", "backup_preview", "backup_import"):
            channel = "quicken_csv"

    ext = extract_safe_extension(filename)
    if not eff_encoding:
        eff_encoding = "json" if (eff_text is None and json_payload is not None) else "utf-8"

    upper_probe = (eff_text or "")[:2048].upper()
    ch_low = (channel or "auto").strip().lower()

    if ch_low in ("ofx", "qfx") or (
        ch_low == "auto"
        and eff_text is not None
        and (
            ext in (".ofx", ".qfx")
            or "OFXHEADER:" in upper_probe
            or "<OFX" in upper_probe
            or "<STMTTRN" in upper_probe
            or "<INVTRANLIST" in upper_probe
        )
    ):
        fmt = "qfx" if ext == ".qfx" else "ofx"
    elif eff_text is None and json_payload is not None:
        fmt = "json"
    elif ch_low == "quicken_csv":
        fmt = "quicken_csv"
    else:
        fmt = "tsv" if ext == ".tsv" else "csv"

    phys_line_count = len(eff_text.splitlines()) if eff_text else 0
    size_bytes = (
        len(raw_bytes)
        if raw_bytes is not None
        else (len(eff_text.encode("utf-8", errors="replace")) if eff_text is not None else 0)
    )

    out_lines: List[str] = [
        "=== Ebenezer Money Zero-PII Import Diagnostic v1 ===",
        f"Support: {SUPPORT_EMAIL} (Safe to share: zero names, payees, account IDs, or balances)",
        f"Context: format={fmt} | ext={ext} | encoding={eff_encoding} | size={_bucket_byte_size(size_bytes)} | lines={_bucket_count(phys_line_count)}",
    ]

    if fmt in ("ofx", "qfx"):
        out_lines.extend(
            _build_ofx_diagnostic_lines(
                eff_text or "",
                error_message=error_message,
                max_line_num=max(phys_line_count, 100),
            )
        )
    elif fmt == "json":
        out_lines.extend(
            _build_json_diagnostic_lines(
                json_payload,
                error_message=error_message,
            )
        )
    else:
        out_lines.extend(
            _build_csv_diagnostic_lines(
                eff_text or "",
                error_message=error_message,
                line_errors=line_errors,
                resolved_mapping=resolved_mapping,
                preamble_rows_skipped=preamble_rows_skipped,
                max_line_num=max(phys_line_count, 1),
            )
        )

    return _enforce_diagnostic_bounds(out_lines)
