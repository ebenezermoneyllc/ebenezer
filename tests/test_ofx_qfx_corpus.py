"""
Parameterized Real-World MIT-Licensed OFX / QFX Corpus & Parser Hardening Tests.
Covers SGML v1.02, Quicken Web Connect (.qfx / <INTU.BID>), empty/unclosed SGML tags,
European/Brazilian comma-decimal amounts, OFX v2.x XML (<![CDATA[...]]>), <SECLIST>
CUSIP-to-ticker resolution, 401(k) unitized funds, investment sub-tags, and FastAPI
POST /api/transactions/import-file SHA-256 re-import idempotency.
"""

from datetime import datetime
from decimal import Decimal, ROUND_HALF_EVEN
import io
from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient
import pytest

from ebenezer.config import (
    TX_TYPE_BUY,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    TX_TYPE_TRANSFER,
    VALID_TX_TYPES,
)
from ebenezer.database import compute_account_ledgers, create_account, get_system_state
from ebenezer.ingestion import (
    extract_ofx_statement_metadata,
    import_ofx_transactions,
)
from ebenezer.ofx_parser import build_ofx_canonical_batch
from ebenezer.main import app
from ebenezer.market_data import is_synthetic_or_non_yahoo_symbol

OFX_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "ofx"
CENT_QUANT = Decimal("0.01")

CORPUS_SPECS: Dict[str, Dict[str, Any]] = {
    "checking.ofx": {
        "account_type": "checking",
        "ofx_format": "sgml_v1",
        "statement_types": ["STMTRS"],
        "intu_bid": "51123",
        "download_start": "2000-01-01",
        "download_end": "2013-05-25",
        "ledger_balance_cents": 10099,
        "ledger_as_of": "2013-05-25",
        "row_count": 3,
        "sum_amount_cents": -5950,
        "net_shares": {},
    },
    "credit_card.qfx": {
        "account_type": "credit_card",
        "ofx_format": "sgml_v1",
        "statement_types": ["CCSTMTRS"],
        "intu_bid": "00015",
        "download_start": "2026-03-23",
        "download_end": "2026-05-13",
        "ledger_balance_cents": 90453,
        "ledger_as_of": "2026-05-19",
        "row_count": 5,
        "sum_amount_cents": 8048,
        "net_shares": {},
    },
    "suncorp_xml200.ofx": {
        "account_type": "checking",
        "ofx_format": "xml_v2",
        "statement_types": ["STMTRS"],
        "intu_bid": None,
        "download_start": "2013-06-18",
        "download_end": "2013-12-15",
        "ledger_balance_cents": 123412,
        "ledger_as_of": "2013-12-15",
        "row_count": 1,
        "sum_amount_cents": -1685,
        "net_shares": {},
    },
    "ofx-v102-empty-tags.ofx": {
        "account_type": "checking",
        "ofx_format": "sgml_v1",
        "statement_types": ["STMTRS"],
        "intu_bid": None,
        "download_start": "2018-05-06",
        "download_end": "2018-08-04",
        "ledger_balance_cents": None,
        "ledger_as_of": None,
        "row_count": 1,
        "sum_amount_cents": 1234,
        "net_shares": {},
    },
    "stmtrs_unclosed_empty.ofx": {
        "account_type": "checking",
        "ofx_format": "sgml_v1",
        "statement_types": ["STMTRS"],
        "intu_bid": None,
        "download_start": "2019-09-18",
        "download_end": "2019-09-23",
        "ledger_balance_cents": None,
        "ledger_as_of": "2019-09-24",
        "row_count": 5,
        "sum_amount_cents": 58500,
        "net_shares": {},
    },
    "stmtrs_comma_decimal.ofx": {
        "account_type": "checking",
        "ofx_format": "sgml_v1",
        "statement_types": ["STMTRS", "CCSTMTRS"],
        "intu_bid": "1810",
        "download_start": "2005-08-01",
        "download_end": "2018-04-29",
        "ledger_balance_cents": 63550,
        "ledger_as_of": "2018-04-29",
        "row_count": 20,
        "sum_amount_cents": 96250,
        "net_shares": {},
    },
    "fidelity.ofx": {
        "account_type": "taxable",
        "ofx_format": "sgml_v1",
        "statement_types": ["INVSTMTRS"],
        "intu_bid": None,
        "download_start": "2012-07-10",
        "download_end": "2012-09-08",
        "ledger_balance_cents": 1807398,
        "ledger_as_of": "2012-09-08",
        "row_count": 17,
        "sum_amount_cents": -1052667,
        "net_shares": {
            "INTC": 100.911,
            "SDRL": 128.0,
            "HI": 115.0,
            "CLCT": 70.573,
            "XIN": 390.909,
            "SPY": -8.035,
        },
    },
    "invstmtrs_xml202.ofx": {
        "account_type": "taxable",
        "ofx_format": "xml_v2",
        "statement_types": ["INVSTMTRS"],
        "intu_bid": None,
        "download_start": "2009-06-08",
        "download_end": "2012-02-18",
        "ledger_balance_cents": None,
        "ledger_as_of": "2012-02-08",
        "row_count": 6,
        "sum_amount_cents": 70127,
        "net_shares": {
            "122022322": -968.75,
            "355055155": 3.037,
        },
    },
    "investment_401k.ofx": {
        "account_type": "traditional",
        "ofx_format": "sgml_v1",
        "statement_types": ["INVSTMTRS"],
        "intu_bid": "1234",
        "download_start": "2014-04-01",
        "download_end": "2014-06-30",
        "ledger_balance_cents": None,
        "ledger_as_of": "2014-06-30",
        "row_count": 3,
        "sum_amount_cents": -19720,
        "net_shares": {
            "FOO": 8.846699,
            "BAR": 6.800992,
            "BAZ": -9.060702,
        },
    },
    "vanguard401k.ofx": {
        "account_type": "traditional",
        "ofx_format": "sgml_v1",
        "statement_types": ["INVSTMTRS"],
        "intu_bid": "84022",
        "download_start": "2014-09-16",
        "download_end": "2014-10-18",
        "ledger_balance_cents": None,
        "ledger_as_of": "2014-10-17",
        "row_count": 5,
        "sum_amount_cents": -201900,
        "net_shares": {
            "92202V351": 44.75022,
        },
    },
}


def test_ofx_corpus_mit_license_inventory_and_completeness() -> None:
    """Verifies every vendored .ofx/.qfx fixture is covered by THIRD_PARTY_LICENSES.md and corpus specs."""
    license_doc = OFX_FIXTURES_DIR / "THIRD_PARTY_LICENSES.md"
    assert license_doc.is_file()
    license_text = license_doc.read_text(encoding="utf-8")
    assert "Permission is hereby granted, free of charge" in license_text

    on_disk = sorted(
        p.name
        for p in OFX_FIXTURES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".ofx", ".qfx")
    )
    assert on_disk == sorted(CORPUS_SPECS.keys())
    assert any(name.endswith(".qfx") for name in on_disk)

    for fname in on_disk:
        assert fname in license_text, f"Missing license attribution for {fname}"


@pytest.mark.parametrize("fixture_name", sorted(CORPUS_SPECS.keys()))
def test_corpus_parse_rows_metadata_and_exact_conservation(fixture_name: str) -> None:
    """
    Verifies across every vendored .ofx and .qfx fixture:
      1. Zero parser crashes, exact expected row count, valid ISO YYYY-MM-DD dates, and valid tx_types.
      2. Exact Decimal (ROUND_HALF_EVEN) / integer-cent cash conservation and per-security share totals.
      3. Statement metadata accuracy (<DTSTART>, <DTEND>, <LEDGERBAL>, <DTASOF>, <INTU.BID>, XML vs SGML).
    """
    spec = CORPUS_SPECS[fixture_name]
    raw_text = (OFX_FIXTURES_DIR / fixture_name).read_text(encoding="utf-8")

    meta = extract_ofx_statement_metadata(raw_text)
    assert meta["ofx_format"] == spec["ofx_format"]
    assert meta["statement_types"] == spec["statement_types"]
    assert meta["intu_bid"] == spec["intu_bid"]
    assert meta["download_start"] == spec["download_start"]
    assert meta["download_end"] == spec["download_end"]
    assert meta["ledger_balance_cents"] == spec["ledger_balance_cents"]
    assert meta["ledger_as_of"] == spec["ledger_as_of"]
    if spec["ledger_balance_cents"] is None:
        assert meta["ledger_balance"] is None
    else:
        assert meta["ledger_balance"] == pytest.approx(spec["ledger_balance_cents"] / 100.0)

    rows = build_ofx_canonical_batch(raw_text)[0].rows
    assert len(rows) == spec["row_count"]

    total_cents = 0
    total_dec = Decimal("0.00")
    shares_by_sym: Dict[str, float] = {}

    for row in rows:
        posted = row.posted_date
        assert len(posted) == 10
        datetime.strptime(posted, "%Y-%m-%d")
        assert row.tx_type in VALID_TX_TYPES
        assert isinstance(row.payee, str) and row.payee.strip() != ""

        row_dec = Decimal(str(row.amount)).quantize(CENT_QUANT, rounding=ROUND_HALF_EVEN)
        row_cents = int((row_dec * 100).to_integral_value())
        assert row.amount_cents == row_cents
        total_cents += row_cents
        total_dec += row_dec

        sym = row.ticker
        if sym:
            assert sym == sym.strip().upper()
            assert abs(float(row.shares_delta)) > 0.0
            shares_by_sym[sym] = round(shares_by_sym.get(sym, 0.0) + float(row.shares_delta), 6)
        else:
            assert float(row.shares_delta) == 0.0

    assert total_cents == spec["sum_amount_cents"]
    assert int((total_dec * 100).to_integral_value()) == spec["sum_amount_cents"]
    assert shares_by_sym == spec["net_shares"]


def test_cusip_to_ticker_resolution_and_cdata_entity_decoding() -> None:
    """
    Verifies brokerage CUSIPs resolve to exact <SECLIST> <TICKER> symbols (with zero raw CUSIPs
    leaked when <TICKER> exists), tickerless 401(k) CITs resolve cleanly without triggering network
    symbol classification, and XML CDATA / HTML entities decode accurately.
    """
    fidelity_rows = build_ofx_canonical_batch((OFX_FIXTURES_DIR / "fidelity.ofx").read_text(encoding="utf-8"))[0].rows
    fidelity_cusips = {
        "458140100",
        "G7945E105",
        "431571108",
        "19421R200",
        "98417P105",
        "756577102",
        "78462F103",
    }
    resolved_tickers = {r.ticker for r in fidelity_rows if r.ticker}
    assert resolved_tickers == {"INTC", "SDRL", "HI", "CLCT", "XIN", "SPY"}
    assert resolved_tickers.isdisjoint(fidelity_cusips)
    for row in fidelity_rows:
        for raw_cusip in fidelity_cusips:
            assert raw_cusip not in row.payee

    income_rows = [r for r in fidelity_rows if r.ofx_tag == "INCOME"]
    assert len(income_rows) == 4
    assert {r.payee for r in income_rows} == {
        "DIVIDEND RECEIVED — SPY",
        "DIVIDEND RECEIVED — XIN",
        "DIVIDEND RECEIVED — CLCT",
        "DIVIDEND RECEIVED — INTC",
    }
    assert all(r.category == "dividend" for r in income_rows)

    # 401(k) with <SECLIST> <TICKER> + <TRANSFER> IN/OUT
    k401_rows = build_ofx_canonical_batch((OFX_FIXTURES_DIR / "investment_401k.ofx").read_text(encoding="utf-8"))[0].rows
    assert [(r.tx_type, r.ticker, r.shares_delta) for r in k401_rows] == [
        (TX_TYPE_BUY, "FOO", pytest.approx(8.846699)),
        (TX_TYPE_SHARES_IN, "BAR", pytest.approx(6.800992)),
        (TX_TYPE_SHARES_OUT, "BAZ", pytest.approx(-9.060702)),
    ]

    # Tickerless 401(k) unitized CIT (<SECINFO> has <UNIQUEID>92202V351 and <SECNAME>, no <TICKER>)
    vg401k_rows = build_ofx_canonical_batch((OFX_FIXTURES_DIR / "vanguard401k.ofx").read_text(encoding="utf-8"))[0].rows
    assert len(vg401k_rows) == 5
    assert all(r.ticker == "92202V351" for r in vg401k_rows)
    assert is_synthetic_or_non_yahoo_symbol("92202V351") is True

    # XML v2 investment sub-tags (BUYMF, BUYSTOCK, INCOME, REINVEST, SELLMF, INVBANKTRAN STMTTRN)
    xml_inv_rows = build_ofx_canonical_batch((OFX_FIXTURES_DIR / "invstmtrs_xml202.ofx").read_text(encoding="utf-8"))[0].rows
    assert [r.tx_type for r in xml_inv_rows] == [
        TX_TYPE_BUY,
        TX_TYPE_BUY,
        TX_TYPE_CASH_IN,
        TX_TYPE_REINVEST_DIV,
        TX_TYPE_SELL,
        TX_TYPE_CASH_IN,
    ]

    # XML v2 <![CDATA[...]]> and QFX &amp; entity decoding
    suncorp_rows = build_ofx_canonical_batch((OFX_FIXTURES_DIR / "suncorp_xml200.ofx").read_text(encoding="utf-8"))[0].rows
    assert suncorp_rows[0].payee == "EFTPOS WDL HANDYWAY ALDI STORE"
    assert suncorp_rows[0].memo == "EFTPOS WDL HANDYWAY ALDI STORE   GEELONG WEST VICAU"

    qfx_rows = build_ofx_canonical_batch((OFX_FIXTURES_DIR / "credit_card.qfx").read_text(encoding="utf-8"))[0].rows
    assert any(r.payee == "T&T SUPERMARKET" for r in qfx_rows)

    empty_tag_rows = build_ofx_canonical_batch(
        (OFX_FIXTURES_DIR / "ofx-v102-empty-tags.ofx").read_text(encoding="utf-8")
    )[0].rows
    assert empty_tag_rows[0].external_id is None
    assert empty_tag_rows[0].payee == "CBA:Transfer"


@pytest.mark.parametrize("fixture_name", sorted(CORPUS_SPECS.keys()))
def test_fastapi_import_file_and_reimport_sha256_idempotency(
    fixture_name: str,
    empty_db_path: Path,
) -> None:
    """
    Imports every vendored .ofx and .qfx fixture through POST /api/transactions/import-file:
      - Pass 1 inserts N > 0 rows and matches exact cent-rounded cash balance and net share positions.
      - Pass 2 inserts 0 rows (deduplicated_count == N) while preserving cash balance and positions bit-for-bit.
    """
    spec = CORPUS_SPECS[fixture_name]
    acct = create_account(
        name=f"Corpus {fixture_name}",
        account_type=spec["account_type"],
        db_path=empty_db_path,
    )
    acct_id = int(acct["id"])
    raw_bytes = (OFX_FIXTURES_DIR / fixture_name).read_bytes()
    rev_before = int(get_system_state(db_path=empty_db_path)["state_revision"])

    with TestClient(app) as client:
        resp1 = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={"file": (fixture_name, io.BytesIO(raw_bytes), "application/x-ofx")},
        )
        assert resp1.status_code == 200, resp1.text
        body1 = resp1.json()
        assert body1["source"] == "ofx"
        assert body1["imported_count"] == spec["row_count"]
        assert body1["deduplicated_count"] == 0
        rev_after_pass1 = int(get_system_state(db_path=empty_db_path)["state_revision"])
        assert rev_after_pass1 > rev_before

        ledger1 = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][acct_id]
        assert round(float(ledger1["cash_balance"]) * 100) == spec["sum_amount_cents"]
        expected_open_shares = {
            sym: sh for sym, sh in spec["net_shares"].items() if abs(sh) > 1e-6
        }
        actual_positions_1 = {p["ticker"]: p["shares"] for p in ledger1["positions"]}
        assert actual_positions_1 == pytest.approx(expected_open_shares, abs=1e-6)
        if fixture_name == "invstmtrs_xml202.ofx":
            reinv_pos = next(p for p in ledger1["positions"] if p["ticker"] == "355055155")
            assert reinv_pos["cost_basis_total"] == pytest.approx(545.88 + 6.97)

        # Pass 2: Re-uploading the exact same OFX/QFX file inserts 0 rows and leaves ledger bit-for-bit identical
        resp2 = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={"file": (fixture_name, io.BytesIO(raw_bytes), "application/x-ofx")},
        )
        assert resp2.status_code == 200, resp2.text
        body2 = resp2.json()
        assert body2["imported_count"] == 0
        assert body2["deduplicated_count"] == spec["row_count"]
        assert int(get_system_state(db_path=empty_db_path)["state_revision"]) == rev_after_pass1

        ledger2 = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][acct_id]
        assert ledger2["cash_balance"] == ledger1["cash_balance"]
        assert ledger2["invested_value"] == ledger1["invested_value"]
        assert ledger2["total_balance"] == ledger1["total_balance"]
        assert ledger2["transaction_count"] == ledger1["transaction_count"]
        assert ledger2["positions"] == ledger1["positions"]


def test_sgml_unclosed_empty_tags_comma_decimals_and_extended_inv_subtags(
    empty_db_path: Path,
) -> None:
    """
    Tests targeted parser edge cases at the root:
      1. Empty unclosed SGML tags (<MEMO>\\n<NAME>..., <FITID>\\n<TRNAMT>...) resolve to '' / None
         without swallowing the following sibling tag.
      2. European comma-decimal amounts (-123,45, 1.234,56, banker's .005 rounding) conserve cents.
      3. BUYOTHER, SELLOTHER, INVEXPENSE, JRNLFUND, SPLIT, zero-unit TRANSFER skip, and UID-less <SECINFO>.
    """
    sgml_edge = """OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<BANKMSGSRSV1><STMTTRNRS><STMTRS>
<BANKTRANLIST>
<DTSTART>20250101
<DTEND>20250131
<STMTTRN>
<TRNTYPE>DEBIT
<DTPOSTED>20250110120000[-5:EST]
<FITID>
<MEMO>
<NAME>Boulangerie &amp; Cafe
<TRNAMT>-123,45
</STMTTRN>
<STMTTRN>
<TRNTYPE>CREDIT
<DTPOSTED>20250115
<FITID>EUR-2
<NAME>Wire Deposit
<MEMO>   
<TRNAMT>1.234,56
</STMTTRN>
</BANKTRANLIST>
<LEDGERBAL>
<BALAMT>1.111,11
<DTASOF>20250131
</LEDGERBAL>
</STMTRS></STMTTRNRS></BANKMSGSRSV1>
</OFX>"""
    meta = extract_ofx_statement_metadata(sgml_edge)
    assert meta["ledger_balance"] == pytest.approx(1111.11)
    assert meta["ledger_balance_cents"] == 111111
    assert meta["ledger_as_of"] == "2025-01-31"

    rows = build_ofx_canonical_batch(sgml_edge)[0].rows
    assert len(rows) == 2
    assert rows[0].external_id is None
    assert rows[0].memo == ""
    assert rows[0].payee == "Boulangerie & Cafe"
    assert rows[0].amount_cents == -12345
    assert rows[1].memo == ""
    assert rows[1].amount_cents == 123456

    inv_extended = """<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>20250630
<INVTRANLIST>
<DTSTART>20250601
<DTEND>20250630
<BUYOTHER>
  <INVBUY>
    <INVTRAN><FITID>EXT-1<DTTRADE>20250605<MEMO>Buy REIT ETF</INVTRAN>
    <SECID><UNIQUEID>922908553<UNIQUEIDTYPE>CUSIP</SECID>
    <UNITS>10<UNITPRICE>82.50<COMMISSION>1.25<FEES>0.25<TOTAL>-826.50
  </INVBUY>
</BUYOTHER>
<SELLOTHER>
  <INVSELL>
    <INVTRAN><FITID>EXT-2<DTTRADE>20250610<MEMO>Trim REIT ETF</INVTRAN>
    <SECID><UNIQUEID>922908553<UNIQUEIDTYPE>CUSIP</SECID>
    <UNITS>-4<UNITPRICE>85.00<COMMISSION>1.00<FEES>0.50<TOTAL>338.50
  </INVSELL>
</SELLOTHER>
<SPLIT>
  <INVTRAN><FITID>EXT-3<DTTRADE>20250615<MEMO>2-for-1 Split</INVTRAN>
  <SECID><UNIQUEID>922908553<UNIQUEIDTYPE>CUSIP</SECID>
  <OLDUNITS>6<NEWUNITS>12
</SPLIT>
<INVEXPENSE>
  <INVTRAN><FITID>EXT-4<DTTRADE>20250620<MEMO>Custodial Fee</INVTRAN>
  <SECID><UNIQUEID>922908553<UNIQUEIDTYPE>CUSIP</SECID>
  <TOTAL>-15.00
</INVEXPENSE>
<JRNLFUND>
  <INVTRAN><FITID>EXT-5<DTTRADE>20250625<MEMO>Sweep Cash Journal</INVTRAN>
  <SUBACCTFROM>CASH<SUBACCTTO>MARGIN<TOTAL>500.00
</JRNLFUND>
<TRANSFER>
  <INVTRAN><FITID>EXT-ZERO<DTTRADE>20250626<MEMO>Zero Unit Balance Ping</INVTRAN>
  <SECID><UNIQUEID>922908553<UNIQUEIDTYPE>CUSIP</SECID>
  <UNITS>0<TFERACTION>IN<UNITPRICE>85.00
</TRANSFER>
</INVTRANLIST>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST>
<OTHERINFO><SECINFO>
  <SECID><UNIQUEID>922908553<UNIQUEIDTYPE>CUSIP</SECID>
  <SECNAME>Vanguard Real Estate ETF<TICKER>vnq
</SECINFO></OTHERINFO>
</SECLIST></SECLISTMSGSRSV1>
</OFX>"""
    ext_rows = build_ofx_canonical_batch(inv_extended)[0].rows
    assert len(ext_rows) == 5
    assert [r.tx_type for r in ext_rows] == [
        TX_TYPE_BUY,
        TX_TYPE_SELL,
        TX_TYPE_STOCK_SPLIT,
        TX_TYPE_CASH_OUT,
        TX_TYPE_CASH_IN,
    ]
    assert ext_rows[4].raw_tx_type == TX_TYPE_TRANSFER
    assert ext_rows[4].category == "transfer"
    assert ext_rows[0].ticker == "VNQ"
    assert ext_rows[0].fee == pytest.approx(1.50)
    assert ext_rows[0].amount_cents == -82650
    assert ext_rows[1].ticker == "VNQ"
    assert ext_rows[1].shares_delta == pytest.approx(-4.0)
    assert ext_rows[1].fee == pytest.approx(1.50)
    assert ext_rows[1].amount_cents == 33850
    assert ext_rows[2].shares_delta == pytest.approx(6.0)
    assert ext_rows[3].amount_cents == -1500
    assert ext_rows[3].payee == "Custodial Fee — VNQ"
    assert ext_rows[4].amount_cents == 50000

    brok = create_account("Extended Brokerage", "taxable", db_path=empty_db_path)
    imp = import_ofx_transactions(brok["id"], inv_extended, db_path=empty_db_path)
    assert imp["imported_count"] == 5
    led = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][brok["id"]]
    assert led["cash_balance"] == pytest.approx(-826.50 + 338.50 - 15.00 + 500.00)
    assert led["positions"][0]["ticker"] == "VNQ"
    assert led["positions"][0]["shares"] == pytest.approx(12.0)

    # Missing <UNITPRICE> derived from <TOTAL>/<UNITS> & <INVPOS> closing price precedence over undated <SECINFO>
    inv_precedence = """<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>20250731
<INVTRANLIST>
<BUYMF>
  <INVBUY>
    <INVTRAN><FITID>PREC-1<DTTRADE>20250710<MEMO>Payroll Contribution</INVTRAN>
    <SECID><UNIQUEID>999888777<UNIQUEIDTYPE>CUSIP</SECID>
    <UNITS>10<TOTAL>-250.00
  </INVBUY>
</BUYMF>
</INVTRANLIST>
<INVPOSLIST>
<POSMF><INVPOS>
  <SECID><UNIQUEID>999888777<UNIQUEIDTYPE>CUSIP</SECID>
  <UNITS>10<UNITPRICE>27.50<MKTVAL>275.00<DTPRICEASOF>20250730
</INVPOS></POSMF>
</INVPOSLIST>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST>
<MFINFO><SECINFO>
  <SECID><UNIQUEID>999888777<UNIQUEIDTYPE>CUSIP</SECID>
  <SECNAME>Stable Unitized Trust<UNITPRICE>12.00
</SECINFO></MFINFO>
</SECLIST></SECLISTMSGSRSV1>
</OFX>"""
    k_acct = create_account("Precedence 401k", "traditional", db_path=empty_db_path)
    import_ofx_transactions(k_acct["id"], inv_precedence, db_path=empty_db_path)
    k_led = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][k_acct["id"]]
    assert k_led["positions"][0]["ticker"] == "999888777"
    assert k_led["positions"][0]["avg_cost_per_share"] == pytest.approx(25.00)
    assert k_led["positions"][0]["live_price"] == pytest.approx(27.50)
    assert k_led["positions"][0]["market_value"] == pytest.approx(275.00)

    # Error boundaries
    with pytest.raises(ValueError, match="empty"):
        build_ofx_canonical_batch("   ")
    with pytest.raises(ValueError, match="OFX/QFX"):
        extract_ofx_statement_metadata("not an ofx payload")
    with pytest.raises(ValueError, match="No <STMTTRN>"):
        build_ofx_canonical_batch("<OFX><SIGNONMSGSRSV1></SIGNONMSGSRSV1></OFX>")

    with TestClient(app) as client:
        bad_resp = client.post(
            "/api/transactions/import-file",
            data={"account_id": "0"},
            files={"file": ("checking.ofx", io.BytesIO(sgml_edge.encode("utf-8")), "application/x-ofx")},
        )
        assert bad_resp.status_code == 400
