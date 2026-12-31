"""
Read-Only OFX 1.x SGML & OFX 2.x XML / QFX Statement Parser & Importer (`<STMTTRN>`, `<INVTRANLIST>`, `<INVPOS>`).
"""

from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
import html
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from ebenezer.canonical_import import CanonicalRegisterDraft, CanonicalStatementBatch
from ebenezer.config import (
    ENTRY_SOURCE_DOWNLOADED,
    TX_TYPE_CASH_IN,
)
from ebenezer.db.accounts_and_portfolios import record_account_download_metadata
from ebenezer.db.backup_io import upsert_archive_spot_prices_in_conn
from ebenezer.db.categories_and_payees import (
    load_payee_rules_readonly,
    resolve_imported_payee_and_category,
)
from ebenezer.db.connection import (
    bump_state_revision,
    get_db_connection,
    is_mcp_readonly_mode,
    normalize_statement_date_str,
)
from ebenezer.db.statement_import_matching import import_statement_transaction
from ebenezer.db.transactions import create_transaction
from ebenezer.market_data import try_seed_register_tickers
from ebenezer.progress_tracker import ProgressThrottler, progress_scope
from ebenezer.tx_type_inference import infer_cash_tx_type, infer_tx_type


_OFX_CENT_QUANT = Decimal("0.01")

_OFX_INV_TX_TAGS: Tuple[str, ...] = (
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

_OFX_INV_TAGS_ALT = "|".join(_OFX_INV_TX_TAGS)

_STMTTRN_BLOCK_RE = re.compile(
    r"<STMTTRN\b[^>]*>(.*?)(?:</STMTTRN\s*>|(?=<STMTTRN\b)|(?=</BANKTRANLIST\s*>)|(?=<SUBACCTFUND\b)|(?=</INVBANKTRAN\s*>)|(?=<DTSTART\b)|(?=<DTEND\b)|(?=<LEDGERBAL\b)|(?=<AVAILBAL\b)|$)",
    re.DOTALL | re.IGNORECASE,
)

_INVTRANLIST_BLOCK_RE = re.compile(
    r"<INVTRANLIST\b[^>]*>(.*?)(?:</INVTRANLIST\s*>|(?=<INVPOSLIST\b)|(?=<INVBAL\b)|(?=<INV401KBAL\b)|(?=</INVSTMTRS\s*>)|$)",
    re.DOTALL | re.IGNORECASE,
)

_INV_TX_BLOCK_RE = re.compile(
    rf"<({_OFX_INV_TAGS_ALT})\b[^>]*>(.*?)(?:</\1\s*>|(?=<(?:{_OFX_INV_TAGS_ALT}|INVBANKTRAN)\b)|(?=</INVTRANLIST\s*>)|$)",
    re.DOTALL | re.IGNORECASE,
)

_SECINFO_BLOCK_RE = re.compile(
    r"<SECINFO\b[^>]*>(.*?)(?:</SECINFO\s*>|(?=<SECINFO\b)|(?=</STOCKINFO\s*>)|(?=</MFINFO\s*>)|(?=</OTHERINFO\s*>)|(?=</DEBTINFO\s*>)|(?=</OPTINFO\s*>)|(?=</SECLIST\s*>)|$)",
    re.DOTALL | re.IGNORECASE,
)

_INVPOS_BLOCK_RE = re.compile(
    r"<INVPOS\b[^>]*>(.*?)(?:</INVPOS\s*>|(?=<INVPOS\b)|(?=</POSSTOCK\s*>)|(?=</POSMF\s*>)|(?=</POSOTHER\s*>)|(?=</POSDEBT\s*>)|(?=</POSOPT\s*>)|(?=</INVPOSLIST\s*>)|$)",
    re.DOTALL | re.IGNORECASE,
)


def _quantize_ofx_cents(val: Decimal) -> Decimal:
    """Rounds a Decimal monetary amount to exact cents using banker's rounding (ROUND_HALF_EVEN)."""
    return val.quantize(_OFX_CENT_QUANT, rounding=ROUND_HALF_EVEN)


def _parse_ofx_decimal(raw_amount: str) -> Decimal:
    """
    Parses an OFX/QFX numeric string into an exact `Decimal`, supporting standard dot decimals
    (`-123.45`), European/Brazilian comma decimals (`-123,45`, `1.234,56`), US thousands commas
    (`1,234.56`), currency prefixes (`$`, `€`, `£`), parenthesized negatives, and leading `+`.
    """
    clean = (
        (raw_amount or "")
        .replace("$", "")
        .replace("€", "")
        .replace("£", "")
        .replace("\u00a0", "")
        .replace(" ", "")
        .replace("\t", "")
        .strip()
    )
    if not clean:
        raise ValueError("OFX numeric value cannot be empty.")
    if clean.startswith("(") and clean.endswith(")"):
        clean = "-" + clean[1:-1].strip()
    elif clean.endswith("-"):
        clean = "-" + clean[:-1].strip()
    elif clean.startswith("+"):
        clean = clean[1:].strip()

    sign_prefix = ""
    if clean.startswith(("-", "+")):
        if clean[0] == "-":
            sign_prefix = "-"
        clean = clean[1:].strip()

    if "," in clean and "." in clean:
        if clean.rfind(",") > clean.rfind("."):
            clean = clean.replace(".", "").replace(",", ".")
        else:
            clean = clean.replace(",", "")
    elif "," in clean:
        if clean.count(",") == 1:
            int_part, frac_part = clean.split(",", 1)
            if (
                len(frac_part) == 3
                and frac_part.isdigit()
                and 1 <= len(int_part) <= 3
                and int_part.isdigit()
                and int_part[0] != "0"
            ):
                clean = f"{int_part}{frac_part}"
            else:
                clean = clean.replace(",", ".")
        else:
            clean = clean.replace(",", "")

    full_token = f"{sign_prefix}{clean}"
    try:
        dec = Decimal(full_token)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid OFX numeric amount '{raw_amount}'.") from exc
    if not dec.is_finite():
        raise ValueError(f"OFX numeric amount '{raw_amount}' must be finite.")
    return dec


def _extract_ofx_tag(block: str, tag: str) -> str:
    """
    Extracts the text value of the first `<TAG>` in `block` across OFX 1.x SGML and OFX 2.x XML:
      - Self-closing empty XML tags (`<TAG/>`) -> `""`
      - XML `<![CDATA[...]]>` blocks -> trimmed literal CDATA content
      - Closed XML/SGML tags (`<TAG>...</TAG>`, including empty `<TAG></TAG>`) -> unescaped text
      - Unclosed SGML 1.x leaf tags (`<TAG>value\\n<NEXT>` or empty `<TAG>\\n<NEXT>`) -> unescaped text (`""` when empty)
    """
    esc_tag = re.escape(tag)
    m_open = re.search(rf"<{esc_tag}(?:\s+[^>]*)?(\s*/?)>", block, re.IGNORECASE)
    if not m_open:
        return ""
    if m_open.group(1).strip() == "/":
        return ""

    rest = block[m_open.end() :]
    m_cdata = re.match(r"\s*<!\[CDATA\[(.*?)\]\]>", rest, re.DOTALL)
    if m_cdata:
        return m_cdata.group(1).strip()

    m_closed = re.match(rf"([^<]*?)</{esc_tag}\s*>", rest, re.DOTALL | re.IGNORECASE)
    if m_closed:
        return html.unescape(m_closed.group(1).strip())

    m_sgml = re.match(r"([^\r\n<]*)", rest)
    return html.unescape(m_sgml.group(1).strip()) if m_sgml else ""


def _extract_all_ofx_tag_values(block: str, tag: str) -> List[str]:
    """Extracts all non-empty occurrences of `<TAG>` across a multi-statement OFX document."""
    esc_tag = re.escape(tag)
    values: List[str] = []
    for m_open in re.finditer(rf"<{esc_tag}(?:\s+[^>]*)?(\s*/?)>", block, re.IGNORECASE):
        if m_open.group(1).strip() == "/":
            continue
        rest = block[m_open.end() :]
        m_cdata = re.match(r"\s*<!\[CDATA\[(.*?)\]\]>", rest, re.DOTALL)
        if m_cdata:
            val = m_cdata.group(1).strip()
        else:
            m_closed = re.match(rf"([^<]*?)</{esc_tag}\s*>", rest, re.DOTALL | re.IGNORECASE)
            if m_closed:
                val = html.unescape(m_closed.group(1).strip())
            else:
                m_sgml = re.match(r"([^\r\n<]*)", rest)
                val = html.unescape(m_sgml.group(1).strip()) if m_sgml else ""
        if val:
            values.append(val)
    return values


def _resolve_ofx_security(
    uid: str,
    inline_ticker: str,
    sec_meta_by_uid: Dict[str, Dict[str, str]],
    require_symbol: bool,
) -> Tuple[str, str]:
    """
    Resolves `(ticker_symbol, human_label)` from inline `<TICKER>`, `<SECLIST>` `<SECINFO>`,
    or clean 401(k) unitized fund identifiers when `<TICKER>` is absent.
    """
    clean_inline = (inline_ticker or "").strip().upper()
    if clean_inline == "CASH":
        clean_inline = ""
    clean_uid = (uid or "").strip()
    meta = sec_meta_by_uid.get(clean_uid, {})
    mapped_tkr = str(meta.get("ticker") or "").strip().upper()
    if mapped_tkr == "CASH":
        mapped_tkr = ""
    secname = str(meta.get("secname") or "").strip()
    fiid = str(meta.get("fiid") or "").strip()

    resolved_tkr = clean_inline or mapped_tkr
    if not resolved_tkr and require_symbol:
        if clean_uid:
            resolved_tkr = re.sub(r"[^A-Z0-9._^-]+", "_", clean_uid.upper()).strip("_")
        elif fiid or secname:
            slug = re.sub(r"[^A-Z0-9]+", "_", (fiid or secname).upper()).strip("_")[:10]
            if slug:
                resolved_tkr = f"MD_OFX_{slug}"

    human_label = clean_inline or mapped_tkr or secname or clean_uid or resolved_tkr
    return resolved_tkr, human_label


def extract_ofx_statement_metadata(ofx_text: str) -> Dict[str, Any]:
    """
    Extracts statement window dates (`download_start`, `download_end`), ending cash/ledger balance
    (`ledger_balance`, `ledger_balance_cents`, `ledger_as_of`), statement message types
    (`STMTRS`, `CCSTMTRS`, `INVSTMTRS`), Quicken `<INTU.BID>`, and OFX format (`sgml_v1` / `xml_v2`).
    """
    if not ofx_text or not ofx_text.strip():
        raise ValueError("OFX/QFX content cannot be empty.")

    upper_probe = ofx_text.upper()
    if not any(
        tok in upper_probe
        for tok in ("<OFX", "<STMTRS", "<CCSTMTRS", "<INVSTMTRS", "<STMTTRN", "<INVTRANLIST")
    ):
        raise ValueError("Input does not contain valid OFX/QFX statement tags.")

    statement_types: List[str] = []
    for st_tag in ("STMTRS", "CCSTMTRS", "INVSTMTRS"):
        if re.search(rf"<{st_tag}\b", ofx_text, re.IGNORECASE):
            statement_types.append(st_tag)

    dtstarts: List[str] = []
    for raw_s in _extract_all_ofx_tag_values(ofx_text, "DTSTART"):
        try:
            dtstarts.append(normalize_statement_date_str(raw_s))
        except ValueError:
            continue

    dtends: List[str] = []
    for raw_e in _extract_all_ofx_tag_values(ofx_text, "DTEND"):
        try:
            dtends.append(normalize_statement_date_str(raw_e))
        except ValueError:
            continue

    ofx_dtstart: Optional[str] = min(dtstarts) if dtstarts else None
    ofx_dtend: Optional[str] = max(dtends) if dtends else None
    if ofx_dtstart and ofx_dtend and ofx_dtstart > ofx_dtend:
        ofx_dtstart, ofx_dtend = ofx_dtend, ofx_dtstart

    ledger_dec: Optional[Decimal] = None
    ledger_as_of: Optional[str] = None

    for m_ledger in re.finditer(
        r"<LEDGERBAL\b[^>]*>(.*?)(?:</LEDGERBAL\s*>|(?=<AVAILBAL\b)|(?=</STMTRS\s*>)|(?=</CCSTMTRS\s*>)|(?=</INVSTMTRS\s*>)|$)",
        ofx_text,
        re.DOTALL | re.IGNORECASE,
    ):
        ledger_blk = m_ledger.group(1)
        raw_balamt = _extract_ofx_tag(ledger_blk, "BALAMT")
        raw_dtasof = _extract_ofx_tag(ledger_blk, "DTASOF")
        if raw_balamt and ledger_dec is None:
            try:
                ledger_dec = _quantize_ofx_cents(_parse_ofx_decimal(raw_balamt))
            except ValueError:
                ledger_dec = None
        if raw_dtasof and ledger_as_of is None:
            try:
                ledger_as_of = normalize_statement_date_str(raw_dtasof)
            except ValueError:
                ledger_as_of = None
        if ledger_dec is not None and ledger_as_of is not None:
            break

    if ledger_dec is None or ledger_as_of is None:
        m_inv = re.search(
            r"<INVSTMTRS\b[^>]*>(.*?)(?:</INVSTMTRS\s*>|$)",
            ofx_text,
            re.DOTALL | re.IGNORECASE,
        )
        if m_inv:
            inv_body = m_inv.group(1)
            inv_header = re.split(
                r"<(?:INVTRANLIST|INVPOSLIST|INVBAL|INV401KBAL)\b",
                inv_body,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            if ledger_as_of is None:
                raw_inv_asof = _extract_ofx_tag(inv_header, "DTASOF")
                if raw_inv_asof:
                    try:
                        ledger_as_of = normalize_statement_date_str(raw_inv_asof)
                    except ValueError:
                        ledger_as_of = None
            if ledger_dec is None:
                m_invbal = re.search(
                    r"<INVBAL\b[^>]*>(.*?)(?:</INVBAL\s*>|(?=</INVSTMTRS\s*>)|$)",
                    inv_body,
                    re.DOTALL | re.IGNORECASE,
                )
                if m_invbal:
                    invbal_body = m_invbal.group(1)
                    raw_availcash = _extract_ofx_tag(invbal_body, "AVAILCASH")
                    if raw_availcash:
                        try:
                            ledger_dec = _quantize_ofx_cents(_parse_ofx_decimal(raw_availcash))
                        except ValueError:
                            ledger_dec = None
                    if ledger_dec is None or ledger_dec == Decimal("0.00"):
                        raw_margin = _extract_ofx_tag(invbal_body, "MARGINBALANCE")
                        margin_zero = True
                        if raw_margin:
                            try:
                                margin_zero = _quantize_ofx_cents(_parse_ofx_decimal(raw_margin)) == Decimal("0.00")
                            except ValueError:
                                margin_zero = True
                        if margin_zero:
                            for m_bal in re.finditer(
                                r"<BAL\b[^>]*>(.*?)(?:</BAL\s*>|(?=<BAL\b)|(?=</BALLIST\s*>)|$)",
                                invbal_body,
                                re.DOTALL | re.IGNORECASE,
                            ):
                                bal_blk = m_bal.group(1)
                                if _extract_ofx_tag(bal_blk, "BALTYPE").strip().upper() != "DOLLAR":
                                    continue
                                bal_lbl = (
                                    f"{_extract_ofx_tag(bal_blk, 'NAME')} {_extract_ofx_tag(bal_blk, 'DESC')}"
                                ).lower()
                                if not re.search(r"sweep|cash|money\s*market", bal_lbl):
                                    continue
                                raw_bval = _extract_ofx_tag(bal_blk, "VALUE")
                                if raw_bval:
                                    try:
                                        ledger_dec = _quantize_ofx_cents(_parse_ofx_decimal(raw_bval))
                                        break
                                    except ValueError:
                                        continue

    is_xml = bool(
        re.search(r"<\?xml\b|<\?OFX\b|OFXHEADER\s*=\s*[\"']2\d\d[\"']", ofx_text, re.IGNORECASE)
    )
    intu_bid = _extract_ofx_tag(ofx_text, "INTU.BID") or None
    ledger_balance = float(ledger_dec) if ledger_dec is not None else None
    ledger_balance_cents = (
        int((ledger_dec * 100).to_integral_value()) if ledger_dec is not None else None
    )

    return {
        "download_start": ofx_dtstart,
        "download_end": ofx_dtend,
        "ledger_balance": ledger_balance,
        "ledger_balance_cents": ledger_balance_cents,
        "ledger_as_of": ledger_as_of,
        "statement_types": statement_types,
        "intu_bid": intu_bid,
        "ofx_format": "xml_v2" if is_xml else "sgml_v1",
    }


def _parse_ofx_transactions_and_spots(
    ofx_text: str,
    rules: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    allow_empty_transactions: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, float]], Dict[str, Any]]:
    """
    Internal parser returning `(parsed_transactions, empirical_spot_prices, statement_metadata)`.
    """
    meta = extract_ofx_statement_metadata(ofx_text)
    fallback_spot_dt = meta["ledger_as_of"] or meta["download_end"]
    has_invpos_section = bool(re.search(r"<\s*INVPOS(?:LIST)?\b", ofx_text, re.IGNORECASE))
    can_accept_empty_tx = bool(
        allow_empty_transactions and (meta["ledger_balance"] is not None or has_invpos_section)
    )

    sec_meta_by_uid: Dict[str, Dict[str, str]] = {}
    raw_sec_spots: List[Tuple[str, str, str, float]] = []

    for m_sec in _SECINFO_BLOCK_RE.finditer(ofx_text):
        sec_blk = m_sec.group(1)
        uid = _extract_ofx_tag(sec_blk, "UNIQUEID").strip()
        tkr = _extract_ofx_tag(sec_blk, "TICKER").strip().upper()
        secname = _extract_ofx_tag(sec_blk, "SECNAME").strip()
        fiid = _extract_ofx_tag(sec_blk, "FIID").strip()
        if uid:
            existing = sec_meta_by_uid.get(uid)
            if existing is None:
                sec_meta_by_uid[uid] = {"ticker": tkr, "secname": secname, "fiid": fiid}
            else:
                if tkr and not existing.get("ticker"):
                    existing["ticker"] = tkr
                if secname and not existing.get("secname"):
                    existing["secname"] = secname
                if fiid and not existing.get("fiid"):
                    existing["fiid"] = fiid

        raw_uprice = _extract_ofx_tag(sec_blk, "UNITPRICE")
        raw_asof = _extract_ofx_tag(sec_blk, "DTASOF")
        if raw_uprice:
            try:
                u_price = float(abs(_parse_ofx_decimal(raw_uprice)))
            except ValueError:
                u_price = 0.0
            if u_price > 0.0:
                raw_sec_spots.append((uid, tkr, raw_asof, u_price))

    raw_blocks: List[Tuple[int, str, str]] = []
    for m_stmt in _STMTTRN_BLOCK_RE.finditer(ofx_text):
        raw_blocks.append((m_stmt.start(), "STMTTRN", m_stmt.group(1)))

    invtran_regions = list(_INVTRANLIST_BLOCK_RE.finditer(ofx_text))
    if invtran_regions:
        for m_reg in invtran_regions:
            reg_offset = m_reg.start(1)
            for m_inv in _INV_TX_BLOCK_RE.finditer(m_reg.group(1)):
                raw_blocks.append((reg_offset + m_inv.start(), m_inv.group(1).upper(), m_inv.group(2)))
    else:
        for m_inv in _INV_TX_BLOCK_RE.finditer(ofx_text):
            raw_blocks.append((m_inv.start(), m_inv.group(1).upper(), m_inv.group(2)))

    if not raw_blocks and not can_accept_empty_tx:
        raise ValueError("No <STMTTRN> or investment transaction blocks found in OFX/QFX file.")

    raw_blocks.sort(key=lambda item: item[0])

    parsed_rows: List[Dict[str, Any]] = []
    trade_spot_prices: List[Tuple[str, str, float]] = []

    for _pos, tag_upper, blk in raw_blocks:
        if tag_upper == "STMTTRN":
            dt_raw = _extract_ofx_tag(blk, "DTPOSTED") or _extract_ofx_tag(blk, "DTUSER")
            amt_raw = _extract_ofx_tag(blk, "TRNAMT")
            if not dt_raw or not amt_raw:
                continue
            posted_date = normalize_statement_date_str(dt_raw)
            amt_dec = _quantize_ofx_cents(_parse_ofx_decimal(amt_raw))
            amount = float(amt_dec)
            amount_cents = int((amt_dec * 100).to_integral_value())
            fitid = _extract_ofx_tag(blk, "FITID") or None
            name = (
                _extract_ofx_tag(blk, "NAME")
                or _extract_ofx_tag(blk, "PAYEE")
                or _extract_ofx_tag(blk, "MEMO")
            )
            memo = _extract_ofx_tag(blk, "MEMO")
            raw_payee = name if name else "OFX Statement Entry"
            payee, category = resolve_imported_payee_and_category(
                raw_payee, amount, None, rules=rules
            )
            tx_t = infer_tx_type(
                amount=amount,
                category=category,
                demote_unlinked_transfer=False,
            )

            row_obj: Dict[str, Any] = {
                "posted_date": posted_date,
                "tx_type": tx_t,
                "payee": payee,
                "amount": amount,
                "amount_cents": amount_cents,
                "ticker": "",
                "shares_delta": 0.0,
                "price_per_share": 0.0,
                "fee": 0.0,
                "category": category,
                "memo": memo,
                "external_id": fitid,
                "ofx_tag": "STMTTRN",
            }
            if payee != raw_payee:
                row_obj["raw_payee"] = raw_payee
            parsed_rows.append(row_obj)
            continue

        dt_raw = (
            _extract_ofx_tag(blk, "DTTRADE")
            or _extract_ofx_tag(blk, "DTSETTLE")
            or _extract_ofx_tag(blk, "DTPOSTED")
        )
        if not dt_raw:
            continue
        posted_date = normalize_statement_date_str(dt_raw)
        fitid = _extract_ofx_tag(blk, "FITID") or None
        memo = _extract_ofx_tag(blk, "MEMO")
        uid = _extract_ofx_tag(blk, "UNIQUEID")
        inline_tkr = _extract_ofx_tag(blk, "TICKER")

        if tag_upper == "RETOFCAP":
            total_raw = _extract_ofx_tag(blk, "TOTAL") or _extract_ofx_tag(blk, "TRNAMT")
            if not total_raw:
                continue
            amt_dec = _quantize_ofx_cents(_parse_ofx_decimal(total_raw))
            amount = float(amt_dec)
            amount_cents = int((amt_dec * 100).to_integral_value())
            roc_sym, sec_label = _resolve_ofx_security(
                uid=uid,
                inline_ticker=inline_tkr,
                sec_meta_by_uid=sec_meta_by_uid,
                require_symbol=bool(uid or inline_tkr),
            )
            tx_t = infer_tx_type(amount=amount)
            base_payee = memo or "Return of Capital"
            payee = (
                f"{base_payee} — {sec_label}"
                if sec_label and sec_label.upper() not in base_payee.upper()
                else base_payee
            )
            roc_basis = (
                -round(abs(amount), 2)
                if (roc_sym and tx_t == TX_TYPE_CASH_IN and abs(amount) > 0.0)
                else 0.0
            )
            parsed_rows.append(
                {
                    "posted_date": posted_date,
                    "tx_type": tx_t,
                    "payee": payee,
                    "amount": amount,
                    "amount_cents": amount_cents,
                    "ticker": roc_sym if roc_basis < 0.0 else "",
                    "shares_delta": 0.0,
                    "price_per_share": 0.0,
                    "fee": 0.0,
                    "cost_basis_delta": roc_basis,
                    "category": "investment",
                    "memo": memo,
                    "external_id": fitid,
                    "ofx_tag": tag_upper,
                    "_allow_negative_cost_basis_delta": roc_basis < 0.0,
                }
            )
            continue

        if tag_upper in ("INCOME", "RETROCASH", "INVEXPENSE", "MARGININTEREST", "JRNLFUND"):
            total_raw = _extract_ofx_tag(blk, "TOTAL") or _extract_ofx_tag(blk, "TRNAMT")
            if not total_raw:
                continue
            amt_dec = _quantize_ofx_cents(_parse_ofx_decimal(total_raw))
            amount = float(amt_dec)
            amount_cents = int((amt_dec * 100).to_integral_value())
            _sym_unused, sec_label = _resolve_ofx_security(
                uid=uid,
                inline_ticker=inline_tkr,
                sec_meta_by_uid=sec_meta_by_uid,
                require_symbol=False,
            )

            if tag_upper in ("INCOME", "RETROCASH"):
                inc_type = _extract_ofx_tag(blk, "INCOMETYPE").upper()
                category = "interest" if inc_type in ("INTEREST", "INT") else "dividend"
                tx_t = infer_tx_type(raw_action=tag_upper, amount=amount)
                base_payee = memo or ("Interest Income" if category == "interest" else "Dividend Income")
                if sec_label and sec_label.upper() not in base_payee.upper():
                    payee = f"{base_payee} — {sec_label}"
                else:
                    payee = base_payee
            elif tag_upper in ("INVEXPENSE", "MARGININTEREST"):
                category = "investment"
                tx_t = infer_tx_type(
                    raw_action=tag_upper,
                    amount=amount,
                    zero_amount_cash_out=True,
                )
                default_lbl = "Margin Interest" if tag_upper == "MARGININTEREST" else "Investment Expense"
                base_payee = memo or default_lbl
                if sec_label and sec_label.upper() not in base_payee.upper():
                    payee = f"{base_payee} — {sec_label}"
                else:
                    payee = base_payee
            else:  # JRNLFUND
                category = "transfer"
                tx_t = infer_tx_type(
                    raw_action=tag_upper,
                    amount=amount,
                    category=category,
                    demote_unlinked_transfer=False,
                )
                payee = memo or "Cash Journal Transfer"

            parsed_rows.append(
                {
                    "posted_date": posted_date,
                    "tx_type": tx_t,
                    "payee": payee,
                    "amount": amount,
                    "amount_cents": amount_cents,
                    "ticker": "",
                    "shares_delta": 0.0,
                    "price_per_share": 0.0,
                    "fee": 0.0,
                    "category": category,
                    "memo": memo,
                    "external_id": fitid,
                    "ofx_tag": tag_upper,
                }
            )
            continue

        ticker, sec_label = _resolve_ofx_security(
            uid=uid,
            inline_ticker=inline_tkr,
            sec_meta_by_uid=sec_meta_by_uid,
            require_symbol=True,
        )
        if not ticker:
            continue

        if tag_upper == "SPLIT":
            old_u_raw = _extract_ofx_tag(blk, "OLDUNITS")
            new_u_raw = _extract_ofx_tag(blk, "NEWUNITS")
            units_raw = _extract_ofx_tag(blk, "UNITS")
            if old_u_raw and new_u_raw:
                split_delta_dec = _parse_ofx_decimal(new_u_raw) - _parse_ofx_decimal(old_u_raw)
            elif units_raw:
                split_delta_dec = _parse_ofx_decimal(units_raw)
            else:
                continue
            if abs(split_delta_dec) <= Decimal("0"):
                continue
            split_sh_float = float(split_delta_dec)
            parsed_rows.append(
                {
                    "posted_date": posted_date,
                    "tx_type": infer_tx_type(
                        raw_action=tag_upper,
                        ticker=ticker,
                        shares_delta=split_sh_float,
                        amount=0.0,
                    ),
                    "payee": memo or f"Stock Split — {sec_label}",
                    "amount": 0.0,
                    "amount_cents": 0,
                    "ticker": ticker,
                    "shares_delta": split_sh_float,
                    "price_per_share": 0.0,
                    "fee": 0.0,
                    "category": "adjustment",
                    "memo": memo,
                    "external_id": fitid,
                    "ofx_tag": tag_upper,
                }
            )
            continue

        units_raw = _extract_ofx_tag(blk, "UNITS")
        if not units_raw:
            continue
        raw_units_dec = _parse_ofx_decimal(units_raw)
        abs_units_dec = abs(raw_units_dec)
        if abs_units_dec <= Decimal("0"):
            continue

        price_raw = _extract_ofx_tag(blk, "UNITPRICE")
        price_dec = abs(_parse_ofx_decimal(price_raw)) if price_raw else Decimal("0")
        comm_raw = _extract_ofx_tag(blk, "COMMISSION")
        fees_raw = _extract_ofx_tag(blk, "FEES")
        taxes_raw = _extract_ofx_tag(blk, "TAXES")
        markup_raw = _extract_ofx_tag(blk, "MARKUP")
        markdown_raw = _extract_ofx_tag(blk, "MARKDOWN")
        total_raw = _extract_ofx_tag(blk, "TOTAL")

        explicit_fee_dec = Decimal("0")
        for extra_fee_raw in (comm_raw, fees_raw, taxes_raw, markup_raw, markdown_raw):
            if extra_fee_raw:
                explicit_fee_dec += abs(_parse_ofx_decimal(extra_fee_raw))
        explicit_fee_cents = _quantize_ofx_cents(explicit_fee_dec)

        abs_sh_float = float(abs_units_dec)
        raw_price_float = float(price_dec)
        eff_price = raw_price_float
        eff_fee = float(explicit_fee_cents)

        cost_basis_delta_val: Optional[float] = None
        has_explicit_sec_amt = False
        if tag_upper in ("TRANSFER", "JRNLSEC"):
            tfer_act = _extract_ofx_tag(blk, "TFERACTION").upper()
            is_out = tfer_act == "OUT" or (tfer_act != "IN" and raw_units_dec < Decimal("0"))
            norm_sh = -abs_sh_float if is_out else abs_sh_float
            ofx_xfer_action = (
                f"transfer {tfer_act.lower()}" if tfer_act in ("IN", "OUT") else tag_upper
            )
            tx_t = infer_tx_type(
                raw_action=ofx_xfer_action,
                ticker=ticker,
                shares_delta=norm_sh,
                amount=0.0,
            )
            category = "transfer"
            amt_dec = Decimal("0.00")
            eff_fee = 0.0
        elif tag_upper == "REINVEST":
            norm_sh = abs_sh_float
            category = "dividend"
            amt_dec = Decimal("0.00")
            if total_raw:
                reinv_abs_cents = _quantize_ofx_cents(abs(_parse_ofx_decimal(total_raw)))
                if reinv_abs_cents > Decimal("0.00"):
                    target_reinv = float(reinv_abs_cents)
                    cost_basis_delta_val = target_reinv
                    has_explicit_sec_amt = True
                    if eff_price <= 0.0 and target_reinv > eff_fee:
                        eff_price = round((target_reinv - eff_fee) / abs_sh_float, 8)
            if cost_basis_delta_val is None:
                cost_basis_delta_val = float(_quantize_ofx_cents(abs_units_dec * price_dec + explicit_fee_cents))
            tx_t = infer_tx_type(
                raw_action=tag_upper,
                ticker=ticker,
                shares_delta=norm_sh,
                price_per_share=eff_price,
                amount=0.0,
            )
        elif tag_upper.startswith("SELL"):
            norm_sh = -abs_sh_float
            category = "investment"
            if total_raw:
                total_dec = _quantize_ofx_cents(_parse_ofx_decimal(total_raw))
                if total_dec >= Decimal("0.00"):
                    target_proceeds = float(total_dec)
                    has_explicit_sec_amt = True
                    if eff_price <= 0.0 and target_proceeds > 0.0:
                        eff_price = round((target_proceeds + eff_fee) / abs_sh_float, 8)
                    amt_dec = total_dec
                else:
                    amt_dec = _quantize_ofx_cents(abs_units_dec * price_dec - explicit_fee_cents)
            else:
                amt_dec = _quantize_ofx_cents(abs_units_dec * price_dec - explicit_fee_cents)
            tx_t = infer_tx_type(
                raw_action=tag_upper,
                ticker=ticker,
                shares_delta=norm_sh,
                price_per_share=eff_price,
                amount=float(amt_dec),
            )
        else:  # BUYSTOCK, BUYMF, BUYOTHER, BUYDEBT, BUYOPT
            norm_sh = abs_sh_float
            category = "investment"
            if total_raw:
                total_abs_cents = _quantize_ofx_cents(abs(_parse_ofx_decimal(total_raw)))
                if total_abs_cents > Decimal("0.00"):
                    target_cost = float(total_abs_cents)
                    cost_basis_delta_val = target_cost
                    has_explicit_sec_amt = True
                    if eff_price <= 0.0 and target_cost > eff_fee:
                        eff_price = round((target_cost - eff_fee) / abs_sh_float, 8)
                    amt_dec = -total_abs_cents
                else:
                    amt_dec = -_quantize_ofx_cents(abs_units_dec * price_dec + explicit_fee_cents)
            else:
                amt_dec = -_quantize_ofx_cents(abs_units_dec * price_dec + explicit_fee_cents)
            tx_t = infer_tx_type(
                raw_action=tag_upper,
                ticker=ticker,
                shares_delta=norm_sh,
                price_per_share=eff_price,
                amount=float(amt_dec),
            )

        spot_candidate_price = raw_price_float if raw_price_float > 0.0 else eff_price
        if spot_candidate_price > 0.0:
            trade_spot_prices.append((ticker, posted_date, spot_candidate_price))

        default_payee = f"{tx_t.replace('_', ' ').title()} — {sec_label}"
        payee = memo or default_payee
        amount = float(amt_dec)
        amount_cents = int((amt_dec * 100).to_integral_value())

        row_out: Dict[str, Any] = {
            "posted_date": posted_date,
            "tx_type": tx_t,
            "payee": payee,
            "amount": amount,
            "amount_cents": amount_cents,
            "ticker": ticker,
            "shares_delta": norm_sh,
            "price_per_share": eff_price,
            "fee": eff_fee,
            "category": category,
            "memo": memo,
            "external_id": fitid,
            "ofx_tag": tag_upper,
            "_has_explicit_security_amount": has_explicit_sec_amt,
        }
        if cost_basis_delta_val is not None:
            row_out["cost_basis_delta"] = cost_basis_delta_val
        parsed_rows.append(row_out)

    if not parsed_rows and not can_accept_empty_tx:
        raise ValueError("OFX/QFX statement contains zero valid transactions.")

    default_spot_date = fallback_spot_dt or (
        max(r["posted_date"] for r in parsed_rows) if parsed_rows else ""
    )
    invpos_spot_prices: List[Tuple[str, str, float]] = []
    invpos_symbols: Set[str] = set()
    invpos_units_by_sym: Dict[str, float] = {}

    for m_pos in _INVPOS_BLOCK_RE.finditer(ofx_text):
        pos_blk = m_pos.group(1)
        pos_uid = _extract_ofx_tag(pos_blk, "UNIQUEID")
        pos_inline_tkr = _extract_ofx_tag(pos_blk, "TICKER")
        pos_tkr, _lbl = _resolve_ofx_security(
            uid=pos_uid,
            inline_ticker=pos_inline_tkr,
            sec_meta_by_uid=sec_meta_by_uid,
            require_symbol=True,
        )
        raw_pos_units = _extract_ofx_tag(pos_blk, "UNITS")
        if pos_tkr and pos_tkr != "CASH" and raw_pos_units:
            try:
                u_val = float(_parse_ofx_decimal(raw_pos_units))
            except ValueError:
                u_val = -1.0
            if math.isfinite(u_val) and u_val >= 0.0:
                invpos_units_by_sym[pos_tkr] = invpos_units_by_sym.get(pos_tkr, 0.0) + u_val

        raw_pos_price = _extract_ofx_tag(pos_blk, "UNITPRICE")
        raw_pos_dt = _extract_ofx_tag(pos_blk, "DTPRICEASOF")
        if pos_tkr and raw_pos_price:
            try:
                p_val = float(abs(_parse_ofx_decimal(raw_pos_price)))
            except ValueError:
                p_val = 0.0
            if p_val > 0.0:
                p_dt = default_spot_date
                if raw_pos_dt:
                    try:
                        p_dt = normalize_statement_date_str(raw_pos_dt)
                    except ValueError:
                        p_dt = default_spot_date
                if p_dt:
                    invpos_spot_prices.append((pos_tkr, p_dt, p_val))
                    invpos_symbols.add(pos_tkr)

    meta["download_positions"] = (
        [
            {"ticker": sym, "shares": round(tot_u, 6)}
            for sym, tot_u in sorted(invpos_units_by_sym.items())
        ]
        if has_invpos_section
        else None
    )

    secinfo_spot_prices: List[Tuple[str, str, float]] = []
    for sec_uid, sec_tkr, raw_sec_dt, sec_price in raw_sec_spots:
        resolved_sym, _lbl = _resolve_ofx_security(
            uid=sec_uid,
            inline_ticker=sec_tkr,
            sec_meta_by_uid=sec_meta_by_uid,
            require_symbol=True,
        )
        if resolved_sym and resolved_sym not in invpos_symbols and sec_price > 0.0:
            s_dt = default_spot_date
            if raw_sec_dt:
                try:
                    s_dt = normalize_statement_date_str(raw_sec_dt)
                except ValueError:
                    s_dt = default_spot_date
            if s_dt:
                secinfo_spot_prices.append((resolved_sym, s_dt, sec_price))

    # Order lowest-to-highest precedence (<SECINFO> fallback -> trade price -> <INVPOS> closing price)
    spot_prices: List[Tuple[str, str, float]] = [
        *secinfo_spot_prices,
        *trade_spot_prices,
        *invpos_spot_prices,
    ]
    canonical_drafts: List[CanonicalRegisterDraft] = []
    for row in parsed_rows:
        has_explicit_cb = "cost_basis_delta" in row
        draft = CanonicalRegisterDraft(
            posted_date=row["posted_date"],
            tx_type=row["tx_type"],
            payee=row["payee"],
            raw_statement_payee=row.get("raw_payee") or row["payee"],
            amount=row["amount"],
            category=row["category"],
            ticker=row["ticker"],
            shares_delta=row["shares_delta"],
            price_per_share=row["price_per_share"],
            fee=row["fee"],
            cost_basis_delta=row.get("cost_basis_delta"),
            memo=row["memo"],
            external_id=row["external_id"],
            allow_negative_cost_basis_delta=bool(row.get("_allow_negative_cost_basis_delta")),
            preserve_explicit_security_amount=bool(row.get("_has_explicit_security_amount")),
            ofx_tag=row["ofx_tag"],
            raw_tx_type=row["tx_type"],
        )
        canonical_drafts.append(draft)
        row["posted_date"] = draft.posted_date
        row["payee"] = draft.payee
        row["amount"] = draft.amount
        row["amount_cents"] = draft.amount_cents
        row["ticker"] = draft.ticker
        row["shares_delta"] = draft.shares_delta
        row["price_per_share"] = draft.price_per_share
        row["fee"] = draft.fee
        row["category"] = draft.category
        row["memo"] = draft.memo
        row["external_id"] = draft.external_id
        if "raw_payee" in row:
            row["raw_payee"] = draft.raw_statement_payee
        if has_explicit_cb:
            row["cost_basis_delta"] = draft.cost_basis_delta

    batch = CanonicalStatementBatch(
        source_format="ofx",
        rows=canonical_drafts,
        spot_prices=spot_prices,
    )
    return batch, parsed_rows, meta


def build_ofx_canonical_batch(
    ofx_text: str,
    rules: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    allow_empty_transactions: bool = False,
) -> Tuple[CanonicalStatementBatch, Dict[str, Any]]:
    """Parses an OFX/QFX statement into `(CanonicalStatementBatch, statement_metadata)`."""
    batch, _parsed_rows, meta = _parse_ofx_transactions_and_spots(
        ofx_text,
        rules=rules,
        allow_empty_transactions=allow_empty_transactions,
    )
    return batch, meta


def import_ofx_transactions(
    account_id: int,
    ofx_text: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Parses OFX / QFX (both SGML 1.x and XML 2.x) bank (`<STMTTRN>`) and investment
    (`<INVTRANLIST>`) statements with FITID + SHA-256 fingerprint deduplication, empirical
    statement spot-price seeding, and deterministic cross-account transfer matching.
    """
    with progress_scope("ofx_import", "Parsing OFX/QFX statement…"):
        return _import_ofx_transactions_impl(
            account_id=account_id,
            ofx_text=ofx_text,
            db_path=db_path,
        )


def _import_ofx_transactions_impl(
    account_id: int,
    ofx_text: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    with get_db_connection(db_path=db_path, write=False) as rconn:
        acct_chk = rconn.execute(
            "SELECT id, COALESCE(is_closed, 0) AS is_closed FROM accounts WHERE id = ?",
            (int(account_id),),
        ).fetchone()
    if not acct_chk:
        raise ValueError(f"Account id={account_id} does not exist.")
    if bool(acct_chk["is_closed"]):
        raise ValueError(
            f"Target account id={account_id} is closed and cannot receive OFX/QFX imports."
        )

    ofx_payee_rules = load_payee_rules_readonly(db_path=db_path)
    batch, meta = build_ofx_canonical_batch(
        ofx_text,
        rules=ofx_payee_rules,
        allow_empty_transactions=True,
    )

    ofx_tickers = sorted(
        {
            draft.ticker
            for draft in batch.rows
            if draft.ticker
        }
    )
    if ofx_tickers:
        try_seed_register_tickers(ofx_tickers, db_path=db_path)

    did_mutate = False
    imported_count = 0
    deduplicated_count = 0
    matched_transfers = 0
    imported_ids: List[int] = []
    seen_ofx_dates: List[str] = []
    claimed_mirror_ids: Set[int] = set()
    claimed_unlinked_ids: Set[int] = set()

    ofx_dtstart = meta["download_start"]
    ofx_dtend = meta["download_end"]
    ledger_balance = meta["ledger_balance"]
    ledger_as_of = meta["ledger_as_of"]

    with get_db_connection(db_path=db_path, write=True) as conn:
        acct_row = conn.execute(
            "SELECT id, COALESCE(is_closed, 0) AS is_closed FROM accounts WHERE id = ?",
            (int(account_id),),
        ).fetchone()
        if not acct_row:
            raise ValueError(f"Account id={account_id} does not exist.")
        if bool(acct_row["is_closed"]):
            raise ValueError(
                f"Target account id={account_id} is closed and cannot receive OFX/QFX imports."
            )
        if batch.spot_prices:
            upsert_archive_spot_prices_in_conn(conn, list(batch.spot_prices))

        total_ofx_rows = len(batch.rows)
        ofx_throttler = ProgressThrottler(every_n=250)
        seen_batch_keys: Dict[Tuple[Any, ...], int] = {}
        for row_ord, draft in enumerate(batch.rows, start=1):
            ofx_throttler.tick(
                row_ord,
                total_ofx_rows,
                lambda c, t: f"Importing transactions ({c:,} of {t:,} rows)…",
                phase="ofx_import",
            )
            posted_date = draft.posted_date
            seen_ofx_dates.append(posted_date)

            eff_ofx_btype = (
                str(draft.tx_type or "").strip().lower()
                if draft.ticker
                else infer_cash_tx_type(draft.amount)
            )
            b_key = (
                int(account_id),
                posted_date,
                eff_ofx_btype,
                draft.amount,
                draft.ticker,
                round(float(draft.shares_delta), 6),
                " ".join((draft.raw_statement_payee or draft.payee).strip().lower().split()),
                str(draft.external_id or "").strip().lower(),
            )
            batch_occ = seen_batch_keys.get(b_key, 0)
            seen_batch_keys[b_key] = batch_occ + 1

            if draft.ticker:
                res = create_transaction(
                    account_id=account_id,
                    posted_date=posted_date,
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
                    entry_source=ENTRY_SOURCE_DOWNLOADED,
                    allow_duplicate_skip=True,
                    bump_revision=False,
                    preserve_explicit_security_amount=draft.preserve_explicit_security_amount,
                    allow_negative_cost_basis_delta=draft.allow_negative_cost_basis_delta,
                    batch_occurrence_index=batch_occ,
                    db_path=db_path,
                    conn=conn,
                    skip_market_seed=True,
                )
                if res.get("deduplicated"):
                    deduplicated_count += 1
                    if res.get("upgraded_user_entry"):
                        did_mutate = True
                else:
                    imported_count += 1
                    imported_ids.append(int(res["id"]))
                    did_mutate = True
            else:
                res = import_statement_transaction(
                    account_id=account_id,
                    posted_date=posted_date,
                    tx_type=draft.tx_type,
                    payee=draft.payee,
                    raw_statement_payee=draft.raw_statement_payee or draft.payee,
                    amount=draft.amount,
                    category=draft.category,
                    memo=draft.memo,
                    external_id=draft.external_id,
                    claimed_mirror_ids=claimed_mirror_ids,
                    claimed_unlinked_ids=claimed_unlinked_ids,
                    bump_revision=False,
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

        eff_dl_start = ofx_dtstart or (min(seen_ofx_dates) if seen_ofx_dates else None)
        eff_dl_end = ofx_dtend or (max(seen_ofx_dates) if seen_ofx_dates else None)
        if eff_dl_start and eff_dl_end and eff_dl_start > eff_dl_end:
            eff_dl_start, eff_dl_end = eff_dl_end, eff_dl_start
        if seen_ofx_dates:
            if eff_dl_start:
                eff_dl_start = min(eff_dl_start, min(seen_ofx_dates))
            if eff_dl_end:
                eff_dl_end = max(eff_dl_end, max(seen_ofx_dates))

        dl_positions = meta.get("download_positions")
        if dl_positions is not None and len(dl_positions) == 0:
            cutoff_iso = str(ledger_as_of or eff_dl_end or "")[:10]
            acct_syms = [
                str(r["sym"])
                for r in conn.execute(
                    """
                    SELECT UPPER(TRIM(ticker)) AS sym
                    FROM transactions
                    WHERE account_id = ?
                      AND COALESCE(reconcile_status, 'active') != 'superseded'
                      AND TRIM(COALESCE(ticker, '')) != ''
                      AND UPPER(TRIM(ticker)) != 'CASH'
                      AND (? = '' OR SUBSTR(posted_date, 1, 10) <= ?)
                    GROUP BY UPPER(TRIM(ticker))
                    HAVING ABS(SUM(COALESCE(shares_delta, 0.0))) > 1e-6
                    ORDER BY sym ASC
                    """,
                    (int(account_id), cutoff_iso, cutoff_iso),
                ).fetchall()
            ]
            if acct_syms:
                dl_positions = [{"ticker": sym, "shares": 0.0} for sym in acct_syms]
        if eff_dl_start or eff_dl_end or ledger_balance is not None or ledger_as_of is not None or dl_positions is not None:
            if record_account_download_metadata(
                account_id=account_id,
                download_start=eff_dl_start,
                download_end=eff_dl_end,
                ledger_balance=ledger_balance,
                ledger_as_of=ledger_as_of or eff_dl_end,
                clear_ledger_balance_when_none=(ledger_balance is None),
                download_positions=dl_positions,
                clear_positions_when_none=(dl_positions is None),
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
            bump_state_revision("import_ofx_batch", db_path=db_path, conn=conn)

    return {
        "source": "ofx",
        "account_id": account_id,
        "imported_count": imported_count,
        "deduplicated_count": deduplicated_count,
        "matched_transfers": matched_transfers,
        "imported_ids": imported_ids,
        "download_start": eff_dl_start,
        "download_end": eff_dl_end,
        "ledger_balance": ledger_balance,
        "ledger_as_of": ledger_as_of or eff_dl_end,
        "download_positions": dl_positions or [],
    }

__all__ = [
    "build_ofx_canonical_batch",
    "extract_ofx_statement_metadata",
    "import_ofx_transactions",
]
