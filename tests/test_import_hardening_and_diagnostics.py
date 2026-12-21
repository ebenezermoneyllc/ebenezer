"""
Clean-Room Import Encoding, Multi-Separator Amount Parsing, Bank CSV Preamble Detection,
and Zero-PII Import Diagnostic Generator Tests.
"""
from ebenezer.finance.date_utils import eastern_today

import base64
from datetime import timedelta
import io
import json
import logging
from pathlib import Path
from typing import List

from fastapi.testclient import TestClient
import pytest

from ebenezer.database import (
    compute_account_ledgers,
    create_account,
    create_transaction,
    get_account_csv_mapping,
    get_db_connection,
    get_system_state,
    init_database,
    list_accounts,
    list_transactions,
    update_account,
    update_transaction,
    update_user_profile,
    upsert_archive_spot_prices_in_conn,
)
from ebenezer.import_diagnostics import (
    MAX_DIAGNOSTIC_CHARS,
    MAX_DIAGNOSTIC_LINES,
    SUPPORT_EMAIL,
    build_zero_pii_import_diagnostic,
    extract_safe_extension,
    mask_cell_shape,
    sanitize_error_message,
    sanitize_header_cell,
)
from ebenezer.ingestion import (
    CSVValidationError,
    decode_uploaded_statement_bytes,
    import_csv_transactions,
    import_ofx_transactions,
    inspect_csv_headers_and_preview,
    sync_simplefin_transactions,
)
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded

PII_CANARIES: tuple[str, ...] = (
    "paul",
    "dunn",
    "987654321",
    "4491",
    "mayo",
    "oncology",
    "842,193",
    "842193",
    "99887766",
    "sensitive",
    "vanguard",
    "chase",
    "paul_dunn_statement",
)


def _recent_iso_dates(count: int = 4) -> List[str]:
    base = eastern_today() - timedelta(days=max(20, count * 2))
    return [(base + timedelta(days=i * 2)).isoformat() for i in range(count)]


def _assert_zero_pii_and_bounded(report: str) -> None:
    assert isinstance(report, str) and report.strip() != ""
    lines = report.splitlines()
    assert 1 <= len(lines) <= MAX_DIAGNOSTIC_LINES, f"Exceeded 30-line cap ({len(lines)} lines):\n{report}"
    assert len(report) <= MAX_DIAGNOSTIC_CHARS, f"Exceeded char cap ({len(report)} chars)"
    assert SUPPORT_EMAIL in report
    lower_report = report.lower()
    for canary in PII_CANARIES:
        assert canary not in lower_report, f"PII canary '{canary}' leaked in diagnostic:\n{report}"


# ---------------------------------------------------------------------------
# 1. Smart Byte Decoding (BOMs, BOM-less UTF-16, CP1252 CSV & QFX, Latin-1)
# ---------------------------------------------------------------------------
def test_decode_uploaded_statement_bytes_across_encodings_and_ofx_headers() -> None:
    d1, d2 = _recent_iso_dates(2)
    csv_unicode = (
        "Date,Description,Amount\n"
        f"{d1},Joe’s Café – Espresso,-6.75\n"
        f"{d2},Euro Wire € / £ Rebate,125.50\n"
    )

    # 1. UTF-8 with BOM
    txt_u8_bom, enc_u8_bom = decode_uploaded_statement_bytes(
        b"\xef\xbb\xbf" + csv_unicode.encode("utf-8"),
        filename="stmt.csv",
    )
    assert enc_u8_bom == "utf-8-sig"
    assert not txt_u8_bom.startswith("\ufeff")
    assert "Joe’s Café – Espresso" in txt_u8_bom
    assert "\ufffd" not in txt_u8_bom

    # 2. UTF-16 LE with BOM and without BOM
    txt_u16le_bom, enc_u16le_bom = decode_uploaded_statement_bytes(
        b"\xff\xfe" + csv_unicode.encode("utf-16-le"),
        filename="stmt.csv",
    )
    assert enc_u16le_bom == "utf-16-le"
    assert txt_u16le_bom == csv_unicode
    assert "\ufffd" not in txt_u16le_bom

    txt_u16le_nobom, enc_u16le_nobom = decode_uploaded_statement_bytes(
        csv_unicode.encode("utf-16-le"),
        filename="stmt.csv",
    )
    assert enc_u16le_nobom == "utf-16-le"
    assert txt_u16le_nobom == csv_unicode

    # 3. UTF-16 BE with BOM and without BOM
    txt_u16be_bom, enc_u16be_bom = decode_uploaded_statement_bytes(
        b"\xfe\xff" + csv_unicode.encode("utf-16-be"),
        filename="stmt.csv",
    )
    assert enc_u16be_bom == "utf-16-be"
    assert txt_u16be_bom == csv_unicode

    txt_u16be_nobom, enc_u16be_nobom = decode_uploaded_statement_bytes(
        csv_unicode.encode("utf-16-be"),
        filename="stmt.csv",
    )
    assert enc_u16be_nobom == "utf-16-be"
    assert txt_u16be_nobom == csv_unicode

    # 4. Windows-1252 CSV (curly apostrophe 0x92, en-dash 0x96, euro 0x80, pound 0xa3, é 0xe9)
    cp1252_bytes = csv_unicode.encode("cp1252")
    with pytest.raises(UnicodeDecodeError):
        cp1252_bytes.decode("utf-8")
    txt_cp1252, enc_cp1252 = decode_uploaded_statement_bytes(cp1252_bytes, filename="bank.csv")
    assert enc_cp1252 == "cp1252"
    assert txt_cp1252 == csv_unicode
    assert "\ufffd" not in txt_cp1252

    # 5. OFX v1 header CHARSET:1252 vs CHARSET:ISO-8859-1 vs ENCODING:UTF-8
    dt_ofx = d1.replace("-", "")
    qfx_cp1252_str = (
        "OFXHEADER:100\nDATA:OFXSGML\nVERSION:102\nENCODING:USASCII\nCHARSET:1252\n"
        "<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>"
        f"<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{dt_ofx}<TRNAMT>-18.40<FITID>CP-1"
        "<NAME>Patisserie Café – Boulangerie’s €</STMTTRN>"
        "</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"
    )
    txt_qfx, enc_qfx = decode_uploaded_statement_bytes(
        qfx_cp1252_str.encode("cp1252"),
        filename="card.qfx",
    )
    assert enc_qfx == "cp1252"
    assert "Patisserie Café – Boulangerie’s €" in txt_qfx
    assert "\ufffd" not in txt_qfx

    ofx_latin1_str = (
        "OFXHEADER:100\nENCODING:USASCII\nCHARSET:ISO-8859-1\n"
        f"<OFX><STMTRS><BANKTRANLIST><STMTTRN><DTPOSTED>{dt_ofx}<TRNAMT>-9.50<NAME>Café £</STMTTRN>"
        "</BANKTRANLIST></STMTRS></OFX>"
    )
    txt_l1, enc_l1 = decode_uploaded_statement_bytes(ofx_latin1_str.encode("latin-1"), filename="eu.ofx")
    assert enc_l1 == "latin-1"
    assert "Café £" in txt_l1

    # 6. Binary container preservation (.xlsx ZIP & PDF) and empty bytes
    txt_empty, enc_empty = decode_uploaded_statement_bytes(b"")
    assert txt_empty == "" and enc_empty == "utf-8"

    txt_zip, enc_zip = decode_uploaded_statement_bytes(b"PK\x03\x04\x14\x00\x00\x00binary")
    assert enc_zip == "binary" and txt_zip.startswith("PK\x03\x04")

    with pytest.raises(ValueError, match="bytes-like"):
        decode_uploaded_statement_bytes("not-bytes")  # type: ignore[arg-type]


def test_fastapi_import_file_preserves_utf16_utf8bom_and_cp1252_csv_and_qfx(
    empty_db_path: Path,
) -> None:
    d1, d2, d3, d4 = _recent_iso_dates(4)
    acct = create_account("Encoding Register", "checking", db_path=empty_db_path)
    acct_id = int(acct["id"])

    csv_cp1252 = (
        "Date,Payee,Amount,Memo\n"
        f"{d1},L’Artisan Café – Downtown,-14.25,€ Espresso & Pastry\n"
    ).encode("cp1252")

    csv_utf16_le = (
        b"\xff\xfe"
        + (
            "Date,Payee,Amount,Memo\n"
            f"{d2},Baker’s Table – Uptown,-28.50,£ Lunch\n"
        ).encode("utf-16-le")
    )

    csv_utf16_be = (
        b"\xfe\xff"
        + (
            "Date,Payee,Amount,Memo\n"
            f"{d3},Consulting Retainer – Q4,1500.00,Wire\n"
        ).encode("utf-16-be")
    )

    qfx_cp1252 = (
        "OFXHEADER:100\nDATA:OFXSGML\nVERSION:102\nENCODING:USASCII\nCHARSET:1252\n"
        "<OFX><SIGNONMSGSRSV1><SONRS><INTU.BID>10898</SONRS></SIGNONMSGSRSV1>"
        "<BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>"
        f"<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{d4.replace('-', '')}<TRNAMT>-42.25<FITID>QFX-1252-1"
        "<NAME>Marché Café – Rive’s €</STMTTRN>"
        "</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"
    ).encode("cp1252")

    with TestClient(app) as client:
        for fname, payload_bytes, expected_enc in (
            ("cp1252.csv", csv_cp1252, "cp1252"),
            ("utf16le.csv", csv_utf16_le, "utf-16-le"),
            ("utf16be.csv", csv_utf16_be, "utf-16-be"),
            ("cp1252.qfx", qfx_cp1252, "cp1252"),
        ):
            resp = client.post(
                "/api/transactions/import-file",
                data={"account_id": str(acct_id)},
                files={"file": (fname, io.BytesIO(payload_bytes), "application/octet-stream")},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["imported_count"] == 1
            assert body["detected_encoding"] == expected_enc

    txns = list_transactions(account_id=acct_id, db_path=empty_db_path)
    assert len(txns) == 4
    payees = {t["payee"] for t in txns}
    assert "L’Artisan Café – Downtown" in payees
    assert "Baker’s Table – Uptown" in payees
    assert "Consulting Retainer – Q4" in payees
    assert "Marché Café – Rive’s €" in payees
    for t in txns:
        assert "\ufffd" not in t["payee"]
        assert "\ufffd" not in (t["memo"] or "")

    ledger = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][acct_id]
    assert ledger["cash_balance"] == pytest.approx(1500.00 - 14.25 - 28.50 - 42.25)


# ---------------------------------------------------------------------------
# 2. Multi-Separator, Currency Symbols & CR/DR Accounting Amount Parsing
# ---------------------------------------------------------------------------
def test_multi_separator_comma_decimal_and_cr_dr_amounts(empty_db_path: Path) -> None:
    dates = _recent_iso_dates(14)
    acct = create_account("Multi-Format Bank", "checking", db_path=empty_db_path)
    acct_id = int(acct["id"])

    rows_spec = [
        (dates[0], "US Comma Dot Positive", '"$1,234.56"', 1234.56),
        (dates[1], "US Parenthesized Negative", '"($1,234.56)"', -1234.56),
        (dates[2], "Trailing Minus", "1234.56-", -1234.56),
        (dates[3], "Leading Plus", "+1234.56", 1234.56),
        (dates[4], "European Dot Thousands Comma Cents", '"€1.234,56"', 1234.56),
        (dates[5], "Single Comma Two Decimal Digits", '"-45,67"', -45.67),
        (dates[6], "Single Comma One Decimal Digit", '"120,5"', 120.50),
        (dates[7], "US Single Comma Thousands Integer", '"1,000"', 1000.00),
        (dates[8], "US Multi Comma Millions Integer", '"12,345,678"', 12345678.00),
        (dates[9], "Accounting Debit Suffix", "125.40 DR", -125.40),
        (dates[10], "Accounting Credit Suffix", "89.10 CR", 89.10),
        (dates[11], "UK Pound Positive", "£250.25", 250.25),
        (dates[12], "Yen Integer", '"¥5,000"', 5000.00),
        (dates[13], "Zero Balance Row", "-0,00", 0.00),
    ]

    csv_lines = ["Date,Description,Amount"]
    for dt_s, desc, raw_amt, _ in rows_spec:
        csv_lines.append(f"{dt_s},{desc},{raw_amt}")
    csv_payload = "\n".join(csv_lines) + "\n"

    preview = inspect_csv_headers_and_preview(csv_payload, account_id=acct_id, db_path=empty_db_path)
    assert preview["valid"] is True
    assert preview["valid_row_count"] == len(rows_spec)

    imp = import_csv_transactions(acct_id, csv_payload, db_path=empty_db_path)
    assert imp["imported_count"] == len(rows_spec)

    expected_sum = round(sum(item[3] for item in rows_spec), 2)
    ledger = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][acct_id]
    assert ledger["cash_balance"] == pytest.approx(expected_sum, abs=1e-6)

    # European 6-decimal comma-separated brokerage shares ("12,345678")
    brok = create_account("Euro Fractional Brokerage", "taxable", db_path=empty_db_path)
    eu_shares_csv = (
        "Date,Action,Ticker,Shares,Price,Amount\n"
        f'{dates[0]},Buy,VTI,"12,345678","250,00","-3.086,42"\n'
    )
    prev_eu_sh = inspect_csv_headers_and_preview(eu_shares_csv, account_id=int(brok["id"]), db_path=empty_db_path)
    assert prev_eu_sh["valid"] is True
    assert prev_eu_sh["preview_rows"][0]["shares_delta"] == pytest.approx(12.345678)

    # Reject ambiguous or non-numeric words ending near CR/DR or malformed separators
    for bad_amt in ("125.40 DROP", "DR", "--100.00", "12,34,56", "12.34.56.78", "NaN", "Inf"):
        bad_csv = f"Date,Description,Amount\n{dates[0]},Bad Entry,\"{bad_amt}\"\n"
        prev_bad = inspect_csv_headers_and_preview(bad_csv, account_id=acct_id, db_path=empty_db_path)
        assert prev_bad["valid"] is False, f"Expected {bad_amt!r} to fail validation"
        assert prev_bad["line_errors"][0]["line_number"] == 2


# ---------------------------------------------------------------------------
# 3. Single-Account Bank/Brokerage CSV Preamble Auto-Detection & Line Numbers
# ---------------------------------------------------------------------------
def test_csv_preamble_auto_skipping_and_exact_original_line_numbers(empty_db_path: Path) -> None:
    d1, d2, d3 = _recent_iso_dates(3)
    chk = create_account("BofA Checking", "checking", db_path=empty_db_path)
    chk_id = int(chk["id"])

    # 4 preamble lines (lines 1..4) + real header on Line 5 + 2 valid rows on Lines 6..7
    preamble_csv = (
        "Description,,Summary Amt.\n"
        'Beginning balance as of 01/01,,"10,000.00"\n'
        'Total credits,,"2,500.00"\n'
        "\n"
        "Date,Description,Amount,Running Bal.\n"
        f'{d1},Neighborhood Grocer,-84.20,"9,915.80"\n'
        f'{d2},Direct Deposit Payroll,"2,500.00","12,415.80"\n'
    )

    prev = inspect_csv_headers_and_preview(preamble_csv, account_id=chk_id, db_path=empty_db_path)
    assert prev["valid"] is True
    assert prev["preamble_rows_skipped"] == 4
    assert prev["headers"] == ["Date", "Description", "Amount", "Running Bal."]
    assert prev["valid_row_count"] == 2
    assert prev["preview_rows"][0]["line_number"] == 6
    assert prev["preview_rows"][1]["line_number"] == 7

    imp = import_csv_transactions(chk_id, preamble_csv, db_path=empty_db_path)
    assert imp["preamble_rows_skipped"] == 4
    assert imp["imported_count"] == 2
    assert imp["deduplicated_count"] == 0
    ledger = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][chk_id]
    assert ledger["cash_balance"] == pytest.approx(2500.00 - 84.20)

    # Error on original physical Line 8 (after 4 preamble lines + header on Line 5 + 2 valid rows on Lines 6..7)
    preamble_with_line8_err = (
        preamble_csv
        + "99/99/2026,Malformed Date Row,-15.00,12400.80\n"
        + f"{d3},Malformed Amount Row,NOT_NUMERIC,12400.80\n"
    )
    with pytest.raises(CSVValidationError) as exc_info:
        import_csv_transactions(chk_id, preamble_with_line8_err, db_path=empty_db_path)
    assert exc_info.value.preamble_rows_skipped == 4
    assert [e["line_number"] for e in exc_info.value.line_errors] == [8, 9]
    assert "Line 8" in exc_info.value.line_errors[0]["message"]
    assert "Line 9" in exc_info.value.line_errors[1]["message"]

    # Explicit column_mapping matching Row 1 keeps Row 1 untouched (`preamble_rows_skipped == 0`)
    custom_row1_csv = (
        "Cleared Day,Vendor Label,Signed Cash\n"
        f"{d1},Utility Bill,-110.00\n"
    )
    explicit_prev = inspect_csv_headers_and_preview(
        custom_row1_csv,
        account_id=chk_id,
        column_mapping={
            "date_col": "Cleared Day",
            "payee_col": "Vendor Label",
            "amount_col": "Signed Cash",
        },
        db_path=empty_db_path,
    )
    assert explicit_prev["valid"] is True
    assert explicit_prev["preamble_rows_skipped"] == 0


# ---------------------------------------------------------------------------
# 4. Adversarial Zero-PII Canary Suite & Strict <= 30-Line Cap Across APIs
# ---------------------------------------------------------------------------
def test_header_allowlist_and_magnitude_free_shape_masking_primitives() -> None:
    # Standard financial headers preserved verbatim
    assert sanitize_header_cell("Post Date") == "Post Date"
    assert sanitize_header_cell("Transaction Description") == "Transaction Description"
    assert sanitize_header_cell("Debit Amount") == "Debit Amount"
    assert sanitize_header_cell("Account Name") == "Account Name"

    # PII words & account digits in headers scrubbed via allowlist
    s_custom = sanitize_header_cell("Paul's Chase 4491")
    assert s_custom == "<WORD:4>'<WORD:1> <WORD:5> d+"
    for canary in ("paul", "chase", "4491"):
        assert canary not in s_custom.lower()

    assert sanitize_header_cell("Mayo Clinic Oncology") == "<WORD:4> <WORD:6> <WORD:8>"
    assert sanitize_header_cell("08/22/2026") == "VAL_SHAPE(dd/dd/dddd)"
    assert sanitize_header_cell("$842,193.55") == "VAL_SHAPE($d+,d+.dd)"
    assert sanitize_header_cell("") == "<EMPTY>"

    # Order-of-magnitude equivalence ($5 vs $500,000; $1,000 vs $999,999)
    assert mask_cell_shape("$5.00") == mask_cell_shape("$500000.00") == "$d+.dd"
    assert mask_cell_shape("$1,000.00") == mask_cell_shape("$999,999.00") == "$d+,d+.dd"
    assert mask_cell_shape("($124,892.40)") == "($d+,d+.dd)"
    assert mask_cell_shape("-45,67") == "-d+,dd"
    assert mask_cell_shape("125.40 DR") == "d+.dd DR"
    assert mask_cell_shape("Mayo Clinic Oncology") == "<TEXT:20>"
    assert mask_cell_shape("987654321", role="acctid") == "<ACCTID>"
    assert extract_safe_extension("Paul_Dunn_Statement_987654321.csv") == ".csv"
    assert extract_safe_extension("Paul_Dunn_Secret") == "<none>"

    scrubbed_err = sanitize_error_message(
        "Line 4 (Paul's Chase 4491): Invalid numeric amount 'Mayo Clinic $842,193.55'. Found columns: ['Paul Dunn', '987654321']."
    )
    for canary in PII_CANARIES:
        assert canary not in scrubbed_err.lower()
    assert "Line 4" in scrubbed_err

    # Apostrophe inside single-quoted error literal stays masked as a single span
    scrubbed_apos = sanitize_error_message("Invalid numeric amount 'Paul's $842,193.55'.")
    for canary in PII_CANARIES:
        assert canary not in scrubbed_apos.lower()
    assert "'<TEXT:18>'" in scrubbed_apos

    # XML v2 CDATA date/amount shape masking in OFX diagnostic
    xml_cdata_ofx = (
        '<?xml version="1.0" encoding="utf-8"?>'
        "<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>"
        "<STMTTRN><DTPOSTED><![CDATA[20260822]]></DTPOSTED>"
        "<TRNAMT><![CDATA[-842193.55]]></TRNAMT>"
        "<NAME><![CDATA[Paul Dunn Mayo Oncology]]></NAME></STMTTRN>"
        "</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"
    )
    cdata_diag = build_zero_pii_import_diagnostic(raw_text=xml_cdata_ofx, filename="Paul_Dunn.ofx", error_message="Test")
    _assert_zero_pii_and_bounded(cdata_diag)
    assert "dt=dddddddd" in cdata_diag
    assert "amt=-d+.dd" in cdata_diag


def test_adversarial_zero_pii_diagnostics_across_csv_ofx_json_and_api_endpoints(
    empty_db_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    acct = create_account("Canary Target Checking", "checking", db_path=empty_db_path)
    acct_id = int(acct["id"])
    caplog.set_level(logging.INFO, logger="ebenezer")

    # Case A: Headerless Wells Fargo-style CSV starting with PII on Row 1
    headerless_csv = (
        '"08/22/2026","-842,193.55","*","","Mayo Clinic Oncology"\n'
        '"08/24/2026","-42.50","*","","Paul Dunn Pharmacy 4491"\n'
    )

    # Case B: Preamble with PII + Standard Vocab Headers + Custom PII Column + Broken Row
    preamble_pii_csv = (
        "Account Holder,Paul Dunn\n"
        "Account Number,Acct 987654321\n"
        'Summary Balance,"$842,193.55"\n'
        "Post Date,Transaction Description,Debit Amount,Paul's Chase 4491\n"
        "bad-date-99887766,Mayo Clinic Oncology,$842193.55xyz,SENSITIVE PAYEE\n"
    )

    # Case C: Failing OFX/QFX with <ACCTID>, <ORG>, <FID>, <NAME>, <MEMO>, and custom vendor tag
    failing_ofx = (
        "OFXHEADER:100\nDATA:OFXSGML\nVERSION:102\nENCODING:USASCII\nCHARSET:1252\n"
        "<OFX><SIGNONMSGSRSV1><SONRS><FI><ORG>Vanguard</ORG><FID>4491</FID></FI>"
        "<INTU.BID>99887766</SONRS></SIGNONMSGSRSV1>"
        "<BANKMSGSRSV1><STMTTRNRS><STMTRS>"
        "<BANKACCTFROM><BANKID>987654321</BANKID><ACCTID>99887766</ACCTID></BANKACCTFROM>"
        "<BANKTRANLIST>"
        "<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>NOT_A_VALID_DATE<TRNAMT>-842193.55"
        "<NAME>SENSITIVE PAYEE<MEMO>Paul Dunn Mayo Clinic Oncology"
        "<PAUL.PRIVATE>842,193.55</PAUL.PRIVATE></STMTTRN>"
        "</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"
    )

    # Case D: Failing JSON Backup & Quicken Migration Payloads with PII
    failing_backup_json = {
        "schema": "ebenezer_backup_v1",
        "Paul_Dunn_Custom_Key": "Acct 987654321",
        "tables": {
            "user_profile": [{"id": 1, "person_1_name": "Paul Dunn", "return_haircut": "Paul_4491_Bad"}],
            "accounts": [{"id": 1, "name": "Paul's Chase 4491", "account_type": "checking"}],
            "transactions": [
                {
                    "account_id": 99887766,
                    "posted_date": "2026-08-22",
                    "tx_type": "cash_out",
                    "payee": "Mayo Clinic Oncology SENSITIVE",
                    "amount": -842193.55,
                }
            ],
        },
    }

    with TestClient(app) as client:
        # 1. POST /api/transactions/preview-csv (valid == False on headerless CSV)
        r_prev_hl = client.post(
            "/api/transactions/preview-csv",
            json={"csv_text": headerless_csv, "account_id": acct_id},
        )
        assert r_prev_hl.status_code == 200
        b_prev_hl = r_prev_hl.json()
        assert b_prev_hl["valid"] is False
        assert b_prev_hl["support_email"] == SUPPORT_EMAIL
        _assert_zero_pii_and_bounded(b_prev_hl["diagnostic_report"])
        assert "VAL_SHAPE(dd/dd/dddd)" in b_prev_hl["diagnostic_report"]
        assert "VAL_SHAPE(-d+,d+.dd)" in b_prev_hl["diagnostic_report"]

        # 2. POST /api/transactions/import-file (HTTP 400 on preamble + standard & custom headers)
        r_imp_pii = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={
                "file": (
                    "Paul_Dunn_Statement_987654321.csv",
                    io.BytesIO(preamble_pii_csv.encode("utf-8")),
                    "text/csv",
                )
            },
        )
        assert r_imp_pii.status_code == 400
        b_imp_pii = r_imp_pii.json()
        assert b_imp_pii["support_email"] == SUPPORT_EMAIL
        diag_pii = b_imp_pii["diagnostic_report"]
        _assert_zero_pii_and_bounded(diag_pii)
        # Standard allowlisted headers MUST appear intact while custom words/digits are masked
        assert "Post Date" in diag_pii
        assert "Transaction Description" in diag_pii
        assert "Debit Amount" in diag_pii

        # 3. POST /api/transactions/import-file (HTTP 400 on failing OFX/QFX with <ACCTID>/<ORG>/<NAME>)
        r_imp_ofx = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={
                "file": (
                    "Paul_Dunn_Vanguard_99887766.qfx",
                    io.BytesIO(failing_ofx.encode("cp1252")),
                    "application/x-ofx",
                )
            },
        )
        assert r_imp_ofx.status_code == 400
        b_imp_ofx = r_imp_ofx.json()
        assert b_imp_ofx["support_email"] == SUPPORT_EMAIL
        diag_ofx = b_imp_ofx["diagnostic_report"]
        _assert_zero_pii_and_bounded(diag_ofx)
        assert "INTU.BID=present" in diag_ofx
        assert "<ACCTID>" in diag_ofx and "<ORG>" in diag_ofx
        assert "BANKMSGSRSV1" in diag_ofx
        assert "<STMTTRN>" in diag_ofx

        # 4. POST /api/backup/preview-import & POST /api/backup/import (HTTP 400 on JSON & raw_text)
        r_bprev = client.post(
            "/api/backup/preview-import",
            json={"raw_text": headerless_csv},
        )
        assert r_bprev.status_code == 400
        assert r_bprev.json()["support_email"] == SUPPORT_EMAIL
        _assert_zero_pii_and_bounded(r_bprev.json()["diagnostic_report"])

        r_bimp = client.post("/api/backup/import", json=failing_backup_json)
        assert r_bimp.status_code == 400
        assert r_bimp.json()["support_email"] == SUPPORT_EMAIL
        diag_json = r_bimp.json()["diagnostic_report"]
        _assert_zero_pii_and_bounded(diag_json)
        assert "ebenezer_backup_v1" in diag_json

    # 5. Stress test: 40 columns and 500 broken rows still stay strictly <= 30 lines & <= 2400 chars
    wide_headers = ["Post Date", "Transaction Description", "Debit Amount"] + [
        f"Paul Custom {4490 + i}" for i in range(37)
    ]
    stress_lines = [",".join(wide_headers)]
    for i in range(500):
        row_cells = [f"bad-date-{i}", "Mayo Clinic Oncology", "$842,193.55?"] + [
            f"Paul Dunn {987654321 + i}" for _ in range(37)
        ]
        stress_lines.append(",".join(f'"{c}"' for c in row_cells))
    stress_csv = "\n".join(stress_lines) + "\n"

    with TestClient(app) as client:
        r_stress = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={"file": ("Paul_Dunn_Statement.csv", io.BytesIO(stress_csv.encode("utf-8")), "text/csv")},
        )
        assert r_stress.status_code == 400
        _assert_zero_pii_and_bounded(r_stress.json()["diagnostic_report"])

    # 6. Direct investment OFX (<INVSTMTMSGSRSV1> / <BUYOTHER>) & Moneydance archive JSON diagnostics
    failing_inv_ofx_bytes = (
        "OFXHEADER:100\nVERSION:102\nENCODING:USASCII\nCHARSET:1252\n"
        "<OFX><INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>"
        "<INVACCTFROM><BROKERID>vanguard.com</BROKERID><ACCTID>99887766</ACCTID></INVACCTFROM>"
        "<INVTRANLIST><BUYOTHER><INVBUY><INVTRAN><FITID>4491<DTTRADE>20269999"
        "<MEMO>Paul Dunn Mayo Oncology</INVTRAN>"
        "<SECID><UNIQUEID>987654321<UNIQUEIDTYPE>CUSIP</SECID>"
        "<UNITS>12.5<UNITPRICE>100.00<TOTAL>-842193.55</INVBUY></BUYOTHER></INVTRANLIST>"
        "</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1></OFX>"
    ).encode("cp1252")
    inv_diag = build_zero_pii_import_diagnostic(
        raw_bytes=failing_inv_ofx_bytes,
        filename="Paul_Dunn_Statement.qfx",
        error_message="Unrecognized transaction date format '20269999' for Paul Dunn.",
    )
    _assert_zero_pii_and_bounded(inv_diag)
    assert "INVSTMTMSGSRSV1" in inv_diag
    assert "<BUYOTHER>" in inv_diag
    assert "DTTRADE" in inv_diag and "UNITS" in inv_diag

    md_diag = build_zero_pii_import_diagnostic(
        json_payload={
            "all_items": [
                {"obj_type": "acct", "name": "Paul's Chase 4491", "id": "987654321"},
                {"obj_type": "txn", "desc": "Mayo Clinic Oncology", "amt": -84219355},
            ],
            "Paul_Secret": "SENSITIVE",
        },
        filename="Paul_Dunn_Archive.json",
        error_message="Archive validation failed on 'Paul Dunn 99887766'.",
    )
    _assert_zero_pii_and_bounded(md_diag)
    assert "moneydance_json" in md_diag

    # Rule 11 check: Zero ERROR/CRITICAL logs on expected HTTP 400 validation errors
    high_sev_logs = [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert high_sev_logs == [], f"Expected 400 errors must not log at ERROR+: {high_sev_logs}"


def test_csv_brokerage_explicit_settlement_amount_and_backsolved_price(
    empty_db_path: Path,
) -> None:
    """
    P0-08 Regression: Honors explicit CSV brokerage settlement `Amount`, back-solves
    `price_per_share` when `Price` is blank, preserves `Reinvest` `Amount=0.00` fallback
    to `shares * price + fee`, and keeps manual `create_transaction` / `update_transaction`
    recalculation unchanged.
    """
    brok = create_account("Settlement Brokerage", "taxable", db_path=empty_db_path)
    bid = int(brok["id"])

    csv_payload = (
        "Date,Action,Ticker,Shares,Price,Fee,Amount,Payee\n"
        "2026-01-02,Deposit,,,,,20000.00,Funding Wire\n"
        "2026-01-05,Buy,VTI,10,,5.00,-2505.00,Buy 10 VTI No Price\n"
        "2026-01-06,,VTI,10,,0.00,-2500.00,Inferred Buy No Action No Price\n"
        "2026-01-10,,VTI,-10,,4.95,2495.05,Inferred Sell No Action No Price\n"
        "2026-01-15,Buy,QQQ,3.333,150.01,0.00,-500.00,Fractional Drift Buy\n"
        "2026-01-20,Reinvest,QQQ,0.5,,0.00,-235.00,DRIP No Price Explicit Amount\n"
        "2026-01-25,Reinvest,QQQ,0.5,470.00,0.00,0.00,DRIP Zero Amount Explicit Price\n"
    )

    prev = inspect_csv_headers_and_preview(csv_payload, account_id=bid, db_path=empty_db_path)
    assert prev["valid"] is True

    imp = import_csv_transactions(bid, csv_payload, db_path=empty_db_path)
    assert imp["imported_count"] == 7

    txs = {t["payee"]: t for t in list_transactions(account_id=bid, db_path=empty_db_path)}

    buy_1 = txs["Buy 10 VTI No Price"]
    assert buy_1["tx_type"] == "buy"
    assert buy_1["price_per_share"] == pytest.approx(250.0)
    assert buy_1["amount"] == pytest.approx(-2505.00)
    assert buy_1["cost_basis_delta"] == pytest.approx(2505.00)

    buy_2 = txs["Inferred Buy No Action No Price"]
    assert buy_2["tx_type"] == "buy"
    assert buy_2["price_per_share"] == pytest.approx(250.0)
    assert buy_2["amount"] == pytest.approx(-2500.00)
    assert buy_2["cost_basis_delta"] == pytest.approx(2500.00)

    sell_1 = txs["Inferred Sell No Action No Price"]
    assert sell_1["tx_type"] == "sell"
    assert sell_1["price_per_share"] == pytest.approx(250.0)
    assert sell_1["amount"] == pytest.approx(2495.05)

    frac_buy = txs["Fractional Drift Buy"]
    assert frac_buy["tx_type"] == "buy"
    assert frac_buy["amount"] == pytest.approx(-500.00)
    assert frac_buy["cost_basis_delta"] == pytest.approx(500.00)

    drip_no_px = txs["DRIP No Price Explicit Amount"]
    assert drip_no_px["tx_type"] == "reinvest_div"
    assert drip_no_px["price_per_share"] == pytest.approx(470.0)
    assert drip_no_px["amount"] == pytest.approx(0.0)
    assert drip_no_px["cost_basis_delta"] == pytest.approx(235.00)

    drip_zero_amt = txs["DRIP Zero Amount Explicit Price"]
    assert drip_zero_amt["tx_type"] == "reinvest_div"
    assert drip_zero_amt["amount"] == pytest.approx(0.0)
    assert drip_zero_amt["cost_basis_delta"] == pytest.approx(235.00)

    # Manual create_transaction & update_transaction still recompute shares * price +/- fee
    manual_reinv = create_transaction(
        account_id=bid,
        posted_date="2026-02-01",
        tx_type="reinvest_div",
        ticker="VTI",
        shares_delta=2.0,
        price_per_share=250.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    assert manual_reinv["cost_basis_delta"] == pytest.approx(500.0)
    updated_reinv = update_transaction(
        manual_reinv["id"],
        {"shares_delta": 3.0, "cost_basis_delta": 500.0},
        db_path=empty_db_path,
    )
    assert updated_reinv["cost_basis_delta"] == pytest.approx(750.0)


def test_ofx_archive_spot_source_invpos_precedence_and_eod_upgrade(
    tmp_path: Path,
) -> None:
    """
    P2-03 & Caveat 3 Regression:
      1. `import_ofx_transactions` stamps `market_prices.source == 'archive_spot'`.
      2. `<INVPOS>` closing price overrides undated `<SECINFO>` fallback on the same date.
      3. Subsequent `ensure_market_data_seeded` upgrades `VNQ` / `VEA` `'archive_spot'` dates
         to empirical `'eod'` OHLC rows.
    """
    ofx_db = tmp_path / "ofx_spot_only.db"
    init_database(db_path=ofx_db)
    brok = create_account("OFX Spot Brokerage", "taxable", db_path=ofx_db)
    ofx_payload = """<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>20250630
<INVTRANLIST>
<BUYSTOCK><INVBUY>
  <INVTRAN><FITID>OFFLINE-BUY-1<DTTRADE>20250625<MEMO>Buy OFFLINE99</INVTRAN>
  <SECID><UNIQUEID>999888777<UNIQUEIDTYPE>CUSIP</SECID>
  <UNITS>10<UNITPRICE>88.00<TOTAL>-880.00
</INVBUY></BUYSTOCK>
</INVTRANLIST>
<INVPOSLIST>
<POSSTOCK><INVPOS>
  <SECID><UNIQUEID>999888777<UNIQUEIDTYPE>CUSIP</SECID>
  <UNITS>10<UNITPRICE>99.50<MKTVAL>995.00<DTPRICEASOF>20250630
</INVPOS></POSSTOCK>
</INVPOSLIST>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST>
<STOCKINFO><SECINFO>
  <SECID><UNIQUEID>999888777<UNIQUEIDTYPE>CUSIP</SECID>
  <SECNAME>Offline Synthetic Trust<UNITPRICE>50.00
</SECINFO></STOCKINFO>
</SECLIST></SECLISTMSGSRSV1>
</OFX>"""
    import_ofx_transactions(brok["id"], ofx_payload, db_path=ofx_db)

    with get_db_connection(db_path=ofx_db, write=False) as conn:
        spot_rows = {
            str(r["price_date"]): (float(r["adj_close"]), str(r["source"]))
            for r in conn.execute(
                "SELECT price_date, adj_close, source FROM market_prices WHERE ticker = '999888777'"
            ).fetchall()
        }
    assert spot_rows["2025-06-30"][0] == pytest.approx(99.50)  # <INVPOS> beat <SECINFO> $50.00
    assert spot_rows["2025-06-30"][1] == "archive_spot"
    assert spot_rows["2025-06-25"][1] == "archive_spot"

    # Seed an archive_spot row for bundled ticker VEA on a bundled date, then verify
    # ensure_market_data_seeded upgrades it cleanly to empirical 'eod' OHLC data.
    with get_db_connection(db_path=ofx_db, write=True) as conn:
        inserted_vea = upsert_archive_spot_prices_in_conn(
            conn,
            [("VEA", "2025-06-30", 51.25)],
        )
        assert inserted_vea == 1
        pre_vea = conn.execute(
            "SELECT adj_close, source FROM market_prices WHERE ticker = 'VEA' AND price_date = '2025-06-30'"
        ).fetchone()
        assert pre_vea is not None
        assert float(pre_vea["adj_close"]) == pytest.approx(51.25)
        assert pre_vea["source"] == "archive_spot"

    ensure_market_data_seeded(db_path=ofx_db, extra_tickers=["VEA"])
    with get_db_connection(db_path=ofx_db, write=True) as conn:
        upgraded = conn.execute(
            "SELECT adj_close, source FROM market_prices WHERE ticker = 'VEA' AND price_date = '2025-06-30'"
        ).fetchone()
        assert upgraded is not None
        assert upgraded["source"] == "eod"
        assert float(upgraded["adj_close"]) != pytest.approx(51.25)

        # Direct upsert_archive_spot_prices_in_conn last-wins dedup check
        inserted = upsert_archive_spot_prices_in_conn(
            conn,
            [("CUSTOMX", "2026-01-15", 10.0), ("CUSTOMX", "2026-01-15", 12.5)],
        )
        assert inserted == 1
        cx_row = conn.execute(
            "SELECT adj_close, source FROM market_prices WHERE ticker = 'CUSTOMX' AND price_date = '2026-01-15'"
        ).fetchone()
        assert cx_row is not None
        assert float(cx_row["adj_close"]) == pytest.approx(12.5)
        assert cx_row["source"] == "archive_spot"


def test_p1_12_preview_csv_and_backup_endpoints_preserve_raw_cp1252_and_utf16_bytes(
    empty_db_path: Path,
) -> None:
    init_database(db_path=empty_db_path)
    chk = create_account("Raw Byte Checking", "checking", db_path=empty_db_path)
    today_iso = eastern_today().isoformat()
    special_payee = "Café ’N’ Co – €42.50 £10 é"
    csv_str = f"Date,Payee,Amount\n{today_iso},{special_payee},-42.50\n"
    cp1252_csv = csv_str.encode("cp1252")
    utf16_le_bom_csv = csv_str.encode("utf-16")
    utf16_le_nobom_csv = csv_str.encode("utf-16-le")

    with TestClient(app) as client:
        for label, payload_bytes, fname in (
            ("cp1252", cp1252_csv, "cp1252.csv"),
            ("utf16_bom", utf16_le_bom_csv, "utf16_bom.csv"),
            ("utf16_nobom", utf16_le_nobom_csv, "utf16_nobom.csv"),
        ):
            r_mp = client.post(
                "/api/transactions/preview-csv",
                data={"account_id": str(chk["id"])},
                files={"file": (fname, payload_bytes, "text/csv")},
            )
            assert r_mp.status_code == 200, f"{label} multipart failed: {r_mp.text}"
            j_mp = r_mp.json()
            assert j_mp["valid"] is True
            assert j_mp["preview_rows"][0]["payee"] == special_payee
            assert "\ufffd" not in j_mp["preview_rows"][0]["payee"]

            r_b64 = client.post(
                "/api/transactions/preview-csv",
                json={
                    "account_id": chk["id"],
                    "raw_bytes_b64": base64.b64encode(payload_bytes).decode("ascii"),
                    "filename": fname,
                },
            )
            assert r_b64.status_code == 200, f"{label} raw_bytes_b64 failed: {r_b64.text}"
            j_b64 = r_b64.json()
            assert j_b64["valid"] is True
            assert j_b64["preview_rows"][0]["payee"] == special_payee
            assert "\ufffd" not in j_b64["preview_rows"][0]["payee"]

        # Quicken CSV in CP1252 via /api/backup/preview-import and /api/backup/import
        quicken_cp1252 = (
            "Date,Payee,Category,Amount,Account\n"
            f"{today_iso},{special_payee},Dining,-18.25,Quicken ’26 – €\n"
        ).encode("cp1252")
        for transport, kwargs in (
            (
                "multipart",
                {"files": {"file": ("quicken_cp1252.csv", quicken_cp1252, "text/csv")}},
            ),
            (
                "b64",
                {
                    "json": {
                        "raw_bytes_b64": base64.b64encode(quicken_cp1252).decode("ascii"),
                        "filename": "quicken_cp1252.csv",
                    }
                },
            ),
        ):
            r_qprev = client.post("/api/backup/preview-import", **kwargs)
            assert r_qprev.status_code == 200, f"quicken preview {transport}: {r_qprev.text}"
            assert r_qprev.json()["accounts"][0]["name"] == "Quicken ’26 – €"

        r_qimp = client.post(
            "/api/backup/import",
            data={"import_mode": "replace"},
            files={"file": ("quicken_cp1252.csv", quicken_cp1252, "text/csv")},
        )
        assert r_qimp.status_code == 200, r_qimp.text
        q_accts = list_accounts(db_path=empty_db_path)
        assert q_accts[0]["name"] == "Quicken ’26 – €"
        q_txs = list_transactions(account_id=q_accts[0]["id"], db_path=empty_db_path)
        assert q_txs[0]["payee"] == special_payee
        assert "\ufffd" not in q_txs[0]["payee"]

        # Moneydance JSON in UTF-16-LE via /api/backup/preview-import and /api/backup/import
        md_obj = {
            "all_items": [
                {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
                {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
                {"obj_type": "acct", "id": "b1", "type": "b", "parentid": "root", "name": "Euro ’26 – €", "currid": "USD", "sbal": "10000"},
                {"obj_type": "acct", "id": "e1", "type": "e", "parentid": "root", "name": "Dining", "currid": "USD"},
                {"obj_type": "txn", "id": "t1", "acctid": "b1", "dt": today_iso.replace("-", ""), "desc": special_payee, "0.acctid": "e1", "0.pamt": "-500", "0.samt": "500"},
            ]
        }
        md_utf16_bytes = json.dumps(md_obj, ensure_ascii=False).encode("utf-16")
        r_mprev = client.post(
            "/api/backup/preview-import",
            files={"file": ("md_utf16.json", md_utf16_bytes, "application/json")},
        )
        assert r_mprev.status_code == 200, r_mprev.text
        assert r_mprev.json()["accounts"][0]["name"] == "Euro ’26 – €"

        r_mimp = client.post(
            "/api/backup/import",
            data={"import_mode": "replace", "selected_account_ids_json": json.dumps(["b1"])},
            files={"file": ("md_utf16.json", md_utf16_bytes, "application/json")},
        )
        assert r_mimp.status_code == 200, r_mimp.text
        md_accts = list_accounts(db_path=empty_db_path)
        assert md_accts[0]["name"] == "Euro ’26 – €"
        md_txs = list_transactions(account_id=md_accts[0]["id"], db_path=empty_db_path)
        assert any(t["payee"] == special_payee for t in md_txs)

        # Ebenezer Money backup JSON in CP1252 via /api/backup/import (raw_bytes_b64 + multipart)
        wc_backup = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Backup ’26 – €", "account_type": "checking"}],
                "transactions": [
                    {
                        "id": 1,
                        "account_id": 1,
                        "posted_date": today_iso,
                        "tx_type": "cash_out",
                        "payee": special_payee,
                        "amount": -25.0,
                        "category": "dining",
                    }
                ],
            },
        }
        wc_cp1252 = json.dumps(wc_backup, ensure_ascii=False).encode("cp1252")
        r_wimp = client.post(
            "/api/backup/import",
            json={
                "raw_bytes_b64": base64.b64encode(wc_cp1252).decode("ascii"),
                "filename": "backup_cp1252.json",
            },
        )
        assert r_wimp.status_code == 200, r_wimp.text
        wc_accts = list_accounts(db_path=empty_db_path)
        assert wc_accts[0]["name"] == "Backup ’26 – €"
        assert list_transactions(account_id=wc_accts[0]["id"], db_path=empty_db_path)[0]["payee"] == special_payee


def test_p1_13_csv_and_ofx_reject_closed_accounts_and_empty_ofx_missing_account(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "closed_guard.db"
    init_database(db_path=db_file)
    open_acct = create_account("Open Checking", "checking", db_path=db_file)
    closed_acct = create_account("Closed Checking", "checking", db_path=db_file)
    update_account(closed_acct["id"], {"is_closed": True}, db_path=db_file)
    rev0 = int(get_system_state(db_path=db_file)["state_revision"])

    today_iso = eastern_today().isoformat()

    # 1. Closed fallback account on CSV (with save_mapping=True) -> rejected, mapping unsaved
    with pytest.raises(ValueError, match="closed"):
        import_csv_transactions(
            account_id=closed_acct["id"],
            csv_text=f"Date,Payee,Amount\n{today_iso},Coffee,-5.00\n",
            save_mapping=True,
            db_path=db_file,
        )
    assert get_account_csv_mapping(closed_acct["id"], db_path=db_file) == {}
    assert list_transactions(account_id=closed_acct["id"], db_path=db_file) == []
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev0

    # 2. Multi-account CSV referencing new account + existing closed account -> new account NOT created
    multi_csv = (
        "Date,Payee,Amount,Account\n"
        f"{today_iso},Valid Deposit,100.00,Brand New Savings\n"
        f"{today_iso},Closed Charge,-20.00,Closed Checking\n"
    )
    with pytest.raises(ValueError, match="closed"):
        import_csv_transactions(
            account_id=open_acct["id"],
            csv_text=multi_csv,
            column_mapping={"account_col": "Account"},
            db_path=db_file,
        )
    assert [a["name"] for a in list_accounts(db_path=db_file)] == ["Open Checking", "Closed Checking"]
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev0

    # 3. Closed target account on OFX -> rejected
    d_ofx = today_iso.replace("-", "")
    ofx_body = (
        "<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>"
        f"<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{d_ofx}<TRNAMT>-12.00<FITID>C-1<NAME>Tea</STMTTRN>"
        "</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"
    )
    with pytest.raises(ValueError, match="closed"):
        import_ofx_transactions(account_id=closed_acct["id"], ofx_text=ofx_body, db_path=db_file)
    assert list_transactions(account_id=closed_acct["id"], db_path=db_file) == []
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev0

    # 4. Empty OFX targeting non-existent account_id -> raises ValueError
    with pytest.raises(ValueError, match="does not exist"):
        import_ofx_transactions(
            account_id=999999,
            ofx_text="<OFX><BANKMSGSRSV1></BANKMSGSRSV1></OFX>",
            db_path=db_file,
        )


def test_p1_13_csv_ofx_and_simplefin_mid_batch_failure_atomic_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "batch_rollback.db"
    init_database(db_path=db_file)
    update_user_profile(
        {"market_poll_interval": "Manual", "enable_simplefin": True},
        db_path=db_file,
    )
    chk = create_account("Primary Checking", "checking", db_path=db_file)
    brok = create_account("Primary Brokerage", "taxable", db_path=db_file)
    rev0 = int(get_system_state(db_path=db_file)["state_revision"])
    today_iso = eastern_today().isoformat()
    d_ofx = today_iso.replace("-", "")

    # 1. CSV: row 1 creates new account + saves mapping + inserts tx, row 2 fails mid-transaction -> full rollback
    bad_csv = (
        "Date,Action,Payee,Ticker,Shares,Price,Amount,Account\n"
        f"{today_iso},cash_in,Initial Deposit,,,,500.00,New Rollback Checking\n"
        f"{today_iso},buy,Buy Unknown,ZZZZUNKNOWN,2,50.00,-100.00,Primary Brokerage\n"
    )
    import ebenezer.ingestion as ing_mod

    real_import_stmt_tx = ing_mod.import_statement_transaction

    def _fail_on_second_csv_row(*args, **kwargs):
        if kwargs.get("ticker") == "ZZZZUNKNOWN":
            raise ValueError("Simulated mid-CSV transaction failure")
        return real_import_stmt_tx(*args, **kwargs)

    with monkeypatch.context() as mp_csv:
        mp_csv.setattr(ing_mod, "import_statement_transaction", _fail_on_second_csv_row)
        with pytest.raises(ValueError, match="Simulated mid-CSV transaction failure"):
            import_csv_transactions(
                account_id=chk["id"],
                csv_text=bad_csv,
                column_mapping={"account_col": "Account"},
                save_mapping=True,
                db_path=db_file,
            )
    assert [a["name"] for a in list_accounts(db_path=db_file)] == ["Primary Checking", "Primary Brokerage"]
    assert get_account_csv_mapping(chk["id"], db_path=db_file) == {}
    assert list_transactions(db_path=db_file) == []
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev0

    # 2. OFX: <INVPOS> spot price + row 1 valid cash + simulated row 2 DB failure -> zero spots, zero txs
    ofx_payload = f"""<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>{d_ofx}
<INVTRANLIST>
<INVBANKTRAN><STMTTRN><TRNTYPE>CREDIT<DTPOSTED>{d_ofx}<TRNAMT>250.00<FITID>OFX-OK-1<NAME>Cash Deposit</STMTTRN></INVBANKTRAN>
<BUYSTOCK><INVBUY>
  <INVTRAN><FITID>OFX-FAIL-2<DTTRADE>{d_ofx}<MEMO>Buy OFFLINE77</INVTRAN>
  <SECID><UNIQUEID>777666555<UNIQUEIDTYPE>CUSIP</SECID>
  <UNITS>5<UNITPRICE>40.00<TOTAL>-200.00
</INVBUY></BUYSTOCK>
</INVTRANLIST>
<INVPOSLIST>
<POSSTOCK><INVPOS>
  <SECID><UNIQUEID>777666555<UNIQUEIDTYPE>CUSIP</SECID>
  <UNITS>5<UNITPRICE>42.00<MKTVAL>210.00<DTPRICEASOF>{d_ofx}
</INVPOS></POSSTOCK>
</INVPOSLIST>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
</OFX>"""

    def _boom_create_tx(*_args, **_kwargs):
        raise RuntimeError("Simulated mid-OFX failure")

    monkeypatch.setattr("ebenezer.ofx_parser.create_transaction", _boom_create_tx)
    with pytest.raises(RuntimeError, match="Simulated mid-OFX failure"):
        import_ofx_transactions(account_id=brok["id"], ofx_text=ofx_payload, db_path=db_file)

    with get_db_connection(db_path=db_file, write=False) as conn:
        spot_cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM market_prices WHERE ticker = '777666555'"
        ).fetchone()["c"]
        acct_row = conn.execute(
            "SELECT last_download_start FROM accounts WHERE id = ?", (brok["id"],)
        ).fetchone()
    assert int(spot_cnt) == 0
    assert (acct_row["last_download_start"] or "") == ""
    assert list_transactions(db_path=db_file) == []
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev0

    # 3. SimpleFIN: account_mappings + valid row 1 + invalid row 2 -> mapping, row 1, watermarks all roll back
    bad_sfin = {
        "accounts": [
            {
                "id": "sf-a",
                "name": "Checking",
                "balance": "500.00",
                "balance-date": today_iso,
                "transactions": [
                    {"id": "sf-ok-1", "posted": today_iso, "amount": "-15.00", "description": "Valid Coffee"},
                    {"id": "sf-bad-2", "posted": today_iso, "amount": float("nan"), "description": "Bad Amount"},
                ],
            }
        ]
    }
    with pytest.raises(ValueError):
        sync_simplefin_transactions(
            account_mappings={"sf-a": chk["id"]},
            mock_payload=bad_sfin,
            db_path=db_file,
        )
    chk_after = list_accounts(db_path=db_file)[0]
    assert chk_after["simplefin_account_id"] is None
    assert (chk_after["last_download_start"] or "") == ""
    assert list_transactions(db_path=db_file) == []
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev0


def test_backup_preview_and_import_reject_invalid_envelope_types_without_500(
    empty_db_path: Path,
) -> None:
    """
    M5 Iteration 2 Regression: All JSON (`raw_bytes_b64`, `raw_text`, `payload`, raw dict) and
    `multipart/form-data` paths on `/api/backup/preview-import` and `/api/backup/import` must
    strictly validate envelope field types and return 400/422 (never HTTP 500).
    """
    init_database(db_path=empty_db_path)
    today_iso = eastern_today().isoformat()
    md_obj = {
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b1", "type": "b", "parentid": "root", "name": "Checking", "currid": "USD", "sbal": "10000"},
        ]
    }
    md_bytes = json.dumps(md_obj).encode("utf-8")
    md_b64 = base64.b64encode(md_bytes).decode("ascii")
    quicken_csv = f"Date,Payee,Category,Amount,Account\n{today_iso},Coffee,Dining,-5.00,Checking\n"

    with TestClient(app) as client:
        # 1. Non-dict JSON bodies on both preview and import -> 400/422 (never 500)
        for endpoint in ("/api/backup/preview-import", "/api/backup/import"):
            for bad_root in ([], 123, "bad", None):
                r_root = client.post(endpoint, json=bad_root)
                assert r_root.status_code in (400, 422), (
                    f"{endpoint} with {bad_root!r} returned {r_root.status_code}: {r_root.text}"
                )

        # 2. Invalid envelope types on /api/backup/preview-import -> 400/422
        for bad_preview in (
            {"raw_bytes_b64": 123, "filename": "md.json"},
            {"raw_text": 123},
            {"raw_bytes_b64": md_b64, "filename": ["bad"]},
            {"payload": ["not_a_dict"]},
        ):
            r_prev = client.post("/api/backup/preview-import", json=bad_preview)
            assert r_prev.status_code in (400, 422), (
                f"/api/backup/preview-import with {bad_preview!r} returned {r_prev.status_code}: {r_prev.text}"
            )

        # 3. Invalid envelope fields across all 4 JSON modes on /api/backup/import
        invalid_envelope_cases = [
            {"selected_account_ids": 123},
            {"selected_account_ids": "bad_str"},
            {"selected_account_ids": {"a": 1}},
            {"selected_account_ids": [True]},
            {"selected_account_ids": [[]]},
            {"account_overrides": "bad"},
            {"account_overrides": ["bad"]},
            {"account_overrides": 123},
            {"account_overrides": {"b1": "bad"}},
            {"new_datafile_name": ["bad"]},
            {"new_datafile_name": 123},
            {"import_mode": 123},
            {"import_mode": ["replace"]},
            {"import_mode": "invalid_mode"},
        ]
        base_transports = [
            ("raw_bytes_b64", {"raw_bytes_b64": md_b64, "filename": "md.json"}),
            ("raw_text", {"raw_text": quicken_csv}),
            ("payload", {"payload": md_obj}),
            ("raw_dict", dict(md_obj)),
        ]
        for mode_label, base_body in base_transports:
            for extra in invalid_envelope_cases:
                body = {**base_body, **extra}
                r_bad = client.post("/api/backup/import", json=body)
                assert r_bad.status_code in (400, 422), (
                    f"{mode_label} with {extra!r} returned {r_bad.status_code}: {r_bad.text}"
                )

        # 4. Multipart form-data invalid envelope fields -> 400/422
        multipart_bad_cases = [
            {"selected_account_ids_json": "123"},
            {"selected_account_ids_json": '"bad_str"'},
            {"selected_account_ids_json": "[true]"},
            {"selected_account_ids_json": "[[]]"},
            {"account_overrides_json": '"bad"'},
            {"account_overrides_json": '["bad"]'},
            {"account_overrides_json": '{"b1": "bad"}'},
            {"import_mode": "invalid_mode"},
        ]
        for bad_form in multipart_bad_cases:
            r_mp = client.post(
                "/api/backup/import",
                data=bad_form,
                files={"file": ("md.json", md_bytes, "application/json")},
            )
            assert r_mp.status_code in (400, 422), (
                f"multipart with {bad_form!r} returned {r_mp.status_code}: {r_mp.text}"
            )

        # 5. Valid integer selected_account_ids on ebenezer_backup_v1 succeeds cleanly
        wc_backup = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [
                    {"id": 1, "name": "Keep Checking", "account_type": "checking"},
                    {"id": 2, "name": "Skip Savings", "account_type": "savings"},
                ],
                "transactions": [],
            },
        }
        r_ok = client.post(
            "/api/backup/import",
            json={"payload": wc_backup, "selected_account_ids": [1]},
        )
        assert r_ok.status_code == 200, r_ok.text
        assert [a["name"] for a in list_accounts(db_path=empty_db_path)] == ["Keep Checking"]


def test_sync_simplefin_transactions_handles_null_transactions_and_rejects_non_list(
    tmp_path: Path,
) -> None:
    """M5 Iteration 2 Regression: `transactions: null` on a SimpleFIN account syncs cleanly as `[]`."""
    db_file = tmp_path / "sfin_null_tx.db"
    init_database(db_path=db_file)
    update_user_profile({"enable_simplefin": True}, db_path=db_file)
    chk = create_account("SimpleFIN Checking", "checking", db_path=db_file)
    today_iso = eastern_today().isoformat()
    rev0 = int(get_system_state(db_path=db_file)["state_revision"])

    null_tx_payload = {
        "accounts": [
            {
                "id": "sf-null-tx",
                "name": "Checking",
                "balance": "1234.56",
                "balance-date": today_iso,
                "transactions": None,
            }
        ]
    }
    res = sync_simplefin_transactions(
        account_mappings={"sf-null-tx": chk["id"]},
        mock_payload=null_tx_payload,
        db_path=db_file,
    )
    assert res["imported_count"] == 0
    assert list_transactions(account_id=chk["id"], db_path=db_file) == []
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev0 + 1

    bad_tx_payload = {
        "accounts": [
            {
                "id": "sf-null-tx",
                "name": "Checking",
                "balance": "1234.56",
                "balance-date": today_iso,
                "transactions": "not-a-list",
            }
        ]
    }
    with pytest.raises(ValueError, match="Invalid SimpleFIN transactions list"):
        sync_simplefin_transactions(
            account_mappings={"sf-null-tx": chk["id"]},
            mock_payload=bad_tx_payload,
            db_path=db_file,
        )
