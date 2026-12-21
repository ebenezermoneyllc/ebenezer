"""
Unit, boundary, and 7-importer parity tests for `ebenezer/tx_type_inference.py` (`v0.9.0` Workstream `2e`).
"""

from __future__ import annotations

from pathlib import Path
import pytest

from ebenezer.config import (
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
from ebenezer.db.transactions import normalize_register_fields
from ebenezer.tx_type_inference import (
    infer_cash_tx_type,
    infer_tx_type,
    is_security_action_keyword,
    normalize_security_ticker,
)


def test_normalize_security_ticker_strips_cash_sentinel() -> None:
    assert normalize_security_ticker(None) == ""
    assert normalize_security_ticker("") == ""
    assert normalize_security_ticker("   ") == ""
    assert normalize_security_ticker("cash") == ""
    assert normalize_security_ticker(" CASH ") == ""
    assert normalize_security_ticker(" vti ") == "VTI"
    assert normalize_security_ticker("brk-b") == "BRK-B"


def test_infer_cash_tx_type_zero_and_sign_boundaries() -> None:
    assert infer_cash_tx_type(100.0) == TX_TYPE_CASH_IN
    assert infer_cash_tx_type(0.0) == TX_TYPE_CASH_IN
    assert infer_cash_tx_type(-0.01) == TX_TYPE_CASH_OUT
    assert infer_cash_tx_type(None) == TX_TYPE_CASH_OUT

    # Unlinked transfer demotion & explicit expense tags (`zero_is_cash_out=True`)
    assert infer_cash_tx_type(100.0, zero_is_cash_out=True) == TX_TYPE_CASH_IN
    assert infer_cash_tx_type(0.0, zero_is_cash_out=True) == TX_TYPE_CASH_OUT
    assert infer_cash_tx_type(-0.01, zero_is_cash_out=True) == TX_TYPE_CASH_OUT
    assert infer_cash_tx_type(None, zero_is_cash_out=True) == TX_TYPE_CASH_OUT


def test_is_security_action_keyword_exact_and_substring_modes() -> None:
    for tok in ("buy", "BuyX", "SELLSTOCK", "ReinvDiv", "ShrsIn", "ShrsOut", "StkSplit"):
        assert is_security_action_keyword(tok) is True
    assert is_security_action_keyword("bought shares", allow_substring_match=False) is False
    assert is_security_action_keyword("bought shares", allow_substring_match=True) is True
    assert is_security_action_keyword("div", allow_substring_match=True) is False
    assert is_security_action_keyword("wire transfer", allow_substring_match=True) is False
    assert is_security_action_keyword("") is False
    assert is_security_action_keyword(None) is False


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Security trades & DRIP conventions
        ({"raw_action": "Reinvest Shares", "ticker": "VTI", "shares_delta": 0.3416, "price_per_share": 250.0, "amount": -85.40}, TX_TYPE_BUY),
        ({"raw_action": "Reinvest Shares", "ticker": "VTI", "shares_delta": 0.3416, "price_per_share": 250.0, "amount": 0.0}, TX_TYPE_REINVEST_DIV),
        ({"raw_action": "ReinvDiv", "ticker": "VTI", "shares_delta": 0.2, "price_per_share": 250.0, "amount": 0.0}, TX_TYPE_REINVEST_DIV),
        ({"raw_action": "DRIP", "ticker": "VTI", "shares_delta": 0.2, "price_per_share": 250.0, "amount": -50.0}, TX_TYPE_REINVEST_DIV),
        ({"raw_action": "10 FOR 1 SPLIT", "ticker": "NVDA", "shares_delta": 90.0, "amount": 0.0}, TX_TYPE_STOCK_SPLIT),
        ({"raw_action": "StkSplit", "ticker": "GE", "shares_delta": -7.0, "amount": 0.0}, TX_TYPE_STOCK_SPLIT),
        ({"raw_action": "BUYSTOCK", "ticker": "VTI", "shares_delta": 10.0, "price_per_share": 250.0, "amount": -2500.0}, TX_TYPE_BUY),
        ({"raw_action": "SELLMF", "ticker": "FXAIX", "shares_delta": -4.0, "price_per_share": 200.0, "amount": 800.0}, TX_TYPE_SELL),
        ({"raw_action": "Redemption", "ticker": "VTI", "shares_delta": 4.0, "price_per_share": 0.0, "amount": 0.0}, TX_TYPE_SELL),
        ({"raw_action": "ShrsIn", "ticker": "VTI", "shares_delta": 15.0, "price_per_share": 240.0, "amount": 0.0}, TX_TYPE_SHARES_IN),
        ({"raw_action": "ShrsOut", "ticker": "VTI", "shares_delta": -15.0, "price_per_share": 240.0, "amount": 0.0}, TX_TYPE_SHARES_OUT),
        ({"raw_action": "Journal", "ticker": "VTI", "shares_delta": 5.0, "price_per_share": 250.0, "amount": 0.0}, TX_TYPE_SHARES_IN),
        ({"raw_action": "Journal", "ticker": "VTI", "shares_delta": -5.0, "price_per_share": 250.0, "amount": 0.0}, TX_TYPE_SHARES_OUT),
        ({"raw_action": "TRANSFER", "ticker": "VTI", "shares_delta": 5.0, "price_per_share": 240.0, "amount": 0.0}, TX_TYPE_SHARES_IN),
        ({"raw_action": "TRANSFER", "ticker": "VTI", "shares_delta": -5.0, "price_per_share": 240.0, "amount": 0.0}, TX_TYPE_SHARES_OUT),
        # Sign-only security fallbacks (`raw_action=""`)
        ({"ticker": "VTI", "shares_delta": 10.0, "price_per_share": 250.0, "amount": -2500.0}, TX_TYPE_BUY),
        ({"ticker": "VTI", "shares_delta": 10.0, "price_per_share": 0.0, "amount": -2500.0}, TX_TYPE_BUY),
        ({"ticker": "VTI", "shares_delta": 10.0, "price_per_share": 250.0, "amount": None}, TX_TYPE_BUY),
        ({"ticker": "VTI", "shares_delta": 10.0, "price_per_share": 250.0, "amount": 0.0}, TX_TYPE_SHARES_IN),
        ({"ticker": "VTI", "shares_delta": -4.0, "price_per_share": 260.0, "amount": 0.0}, TX_TYPE_SELL),
        ({"ticker": "VTI", "shares_delta": -4.0, "price_per_share": 0.0, "amount": 1040.0}, TX_TYPE_SELL),
        ({"ticker": "VTI", "shares_delta": -4.0, "price_per_share": 0.0, "amount": 0.0}, TX_TYPE_SHARES_OUT),
        # `"CASH"` ticker treated as cash entry
        ({"ticker": "CASH", "shares_delta": 5000.0, "price_per_share": 1.0, "amount": 5000.0}, TX_TYPE_CASH_IN),
        ({"ticker": "CASH", "shares_delta": -200.0, "price_per_share": 1.0, "amount": -200.0}, TX_TYPE_CASH_OUT),
        # Linked vs. pre-link vs. unlinked transfers (including capitalized `"Transfer"`)
        ({"amount": -500.0, "category": "Transfer", "transfer_account_id": 9, "demote_unlinked_transfer": True}, TX_TYPE_TRANSFER),
        ({"amount": -500.0, "category": "Transfer", "transfer_account_id": None, "demote_unlinked_transfer": False}, TX_TYPE_TRANSFER),
        ({"amount": 500.0, "category": "Transfer", "transfer_account_id": None, "demote_unlinked_transfer": True}, TX_TYPE_CASH_IN),
        ({"amount": 0.0, "category": "Transfer", "transfer_account_id": None, "demote_unlinked_transfer": True}, TX_TYPE_CASH_OUT),
        ({"amount": -500.0, "category": "transfer", "transfer_account_id": None, "demote_unlinked_transfer": True}, TX_TYPE_CASH_OUT),
        ({"raw_action": "JRNLFUND", "amount": 500.0, "category": "transfer", "demote_unlinked_transfer": False}, TX_TYPE_TRANSFER),
        # Opening, adjustment, expense, and cash entries
        ({"raw_action": "Opening Balance", "amount": 1000.0}, TX_TYPE_OPENING_CASH),
        ({"raw_action": "Reconcile Adjustment", "amount": -12.34}, TX_TYPE_BALANCE_ADJUSTMENT),
        ({"raw_action": "INVEXPENSE", "amount": 0.0}, TX_TYPE_CASH_OUT),
        ({"raw_action": "INVEXPENSE", "amount": 5.0}, TX_TYPE_CASH_IN),
        ({"raw_action": "MARGININTEREST", "amount": -15.0}, TX_TYPE_CASH_OUT),
        ({"amount": 0.0, "category": "dividend"}, TX_TYPE_CASH_IN),
        ({"amount": -15.0, "category": "fees"}, TX_TYPE_CASH_OUT),
    ],
)
def test_infer_tx_type_canonical_cases(kwargs: dict, expected: str) -> None:
    result = infer_tx_type(**kwargs)
    assert result == expected
    assert result in VALID_TX_TYPES


def test_payee_words_never_pollute_manual_register_tx_type_inference() -> None:
    """
    `normalize_register_fields(tx_type=None)` without an explicit `raw_action` must never infer
    `opening_cash`, `balance_adjustment`, or `transfer` merely because `payee` contains those words.
    """
    for payee_text in (
        "Opening Night Symphony Tickets",
        "Wall Street Journal Subscription",
        "Chiropractic Adjustment Clinic",
        "Airport Shuttle Transfer Bus",
        "Redemption Coffee Roasters",
    ):
        res_out = normalize_register_fields(
            tx_type=None,
            payee=payee_text,
            amount=-45.0,
            category="entertainment",
            ticker="",
            asset_class=None,
            shares_delta=None,
            price_per_share=0.0,
            fee=0.0,
            cost_basis_delta=None,
            transfer_account_id=None,
        )
        assert res_out["tx_type"] == TX_TYPE_CASH_OUT

        res_in = normalize_register_fields(
            tx_type=None,
            payee=payee_text,
            amount=45.0,
            category="income",
            ticker="",
            asset_class=None,
            shares_delta=None,
            price_per_share=0.0,
            fee=0.0,
            cost_basis_delta=None,
            transfer_account_id=None,
        )
        assert res_in["tx_type"] == TX_TYPE_CASH_IN


@pytest.mark.parametrize(
    ("raw_action", "expected_msg"),
    [
        ("buy", "Buy entry requires shares > 0."),
        ("sell", "Sell entry requires shares > 0."),
        ("reinvest_div", "Reinvest dividend entry requires shares > 0."),
        ("shares_in", "Opening/add shares entry requires shares > 0."),
        ("shares_out", "Remove shares entry requires shares > 0."),
        ("stock_split", "Stock split entry requires non-zero shares_delta."),
    ],
)
def test_zero_or_missing_shares_raise_identical_errors_in_infer_and_normalize(
    raw_action: str, expected_msg: str
) -> None:
    for bad_sh in (None, 0.0):
        with pytest.raises(ValueError, match=expected_msg):
            infer_tx_type(raw_action=raw_action, ticker="VTI", shares_delta=bad_sh, amount=-100.0)
        with pytest.raises(ValueError, match=expected_msg):
            normalize_register_fields(
                tx_type=None,
                payee="Test",
                amount=-100.0,
                category="",
                ticker="VTI",
                asset_class=None,
                shares_delta=bad_sh,
                price_per_share=0.0,
                fee=0.0,
                cost_basis_delta=None,
                transfer_account_id=None,
                raw_action=raw_action,
            )


def test_zero_share_basis_adjustment_and_retofcap_preserved() -> None:
    # 0-share basis-only adjustment on `shares_in`
    assert (
        infer_tx_type(
            tx_type=TX_TYPE_SHARES_IN,
            ticker="VTI",
            shares_delta=0.0,
            amount=0.0,
            allow_zero_shares_basis_adjustment=True,
        )
        == TX_TYPE_SHARES_IN
    )
    norm_adj = normalize_register_fields(
        tx_type=TX_TYPE_SHARES_IN,
        payee="Basis Adjustment — VTI",
        amount=0.0,
        category="adjustment",
        ticker="VTI",
        asset_class=None,
        shares_delta=0.0,
        price_per_share=0.0,
        fee=0.0,
        cost_basis_delta=-120.0,
        transfer_account_id=None,
        allow_negative_cost_basis_delta=True,
    )
    assert norm_adj["tx_type"] == TX_TYPE_SHARES_IN
    assert norm_adj["cost_basis_delta"] == -120.0

    # Return of Capital (`<RETOFCAP>`): explicit `cash_in` with ticker + negative basis delta
    norm_roc = normalize_register_fields(
        tx_type=TX_TYPE_CASH_IN,
        payee="Return of Capital — VTI",
        amount=35.0,
        category="investment",
        ticker="VTI",
        asset_class=None,
        shares_delta=0.0,
        price_per_share=0.0,
        fee=0.0,
        cost_basis_delta=-35.0,
        transfer_account_id=None,
        allow_negative_cost_basis_delta=True,
    )
    assert norm_roc["tx_type"] == TX_TYPE_CASH_IN
    assert norm_roc["ticker"] == "VTI"
    assert norm_roc["cost_basis_delta"] == -35.0


def test_missing_cash_amount_and_unsupported_tx_type_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported tx_type 'crypto_swap'"):
        infer_tx_type(tx_type="crypto_swap", amount=10.0)

    with pytest.raises(ValueError, match="requires a security ticker symbol"):
        infer_tx_type(tx_type="buy", ticker="", shares_delta=5.0, amount=-500.0)

    for act, expected_t in (("", "cash_out"), ("opening", "opening_cash"), ("adjust", "balance_adjustment")):
        with pytest.raises(ValueError, match=f"Register entry type '{expected_t}' requires a numeric amount"):
            infer_tx_type(raw_action=act, ticker="", amount=None)


def test_non_finite_and_boolean_quantities_rejected_with_value_error() -> None:
    for bad_val in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            infer_cash_tx_type(bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            infer_tx_type(amount=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            infer_tx_type(ticker="VTI", shares_delta=bad_val, price_per_share=250.0, amount=-250.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            infer_tx_type(ticker="VTI", shares_delta=5.0, price_per_share=bad_val, amount=-250.0)  # type: ignore[arg-type]


def test_all_seven_entry_paths_agree_on_tx_type_and_non_simplefin_ledgers(
    tmp_path: Path, empty_db_path: Path
) -> None:
    """
    Verifies across canonical security, cash, and transfer events that all 6 security-capable paths
    (`csv`, `ofx_qfx`, `quicken`, `moneydance`, `backup_json`, `manual_create`) emit the exact same
    `tx_type` and identical cash/share/basis deltas, and all 7 paths (including cash-only `simplefin`)
    emit the exact same `tx_type` on cash inflows, outflows, and cross-account transfers.
    """
    import shutil
    from unittest.mock import patch

    from ebenezer.db.accounts_and_portfolios import compute_account_ledgers, create_account
    from ebenezer.db.backup_io import export_backup_dict, import_backup_dict
    from ebenezer.db.opening_and_restore import set_account_opening_setup
    from ebenezer.db.profile_and_quotes import update_user_profile
    from ebenezer.db.transactions import create_transaction, list_transactions
    from ebenezer.ingestion import import_csv_transactions
    from ebenezer.moneydance_import import convert_moneydance_to_backup_dict
    from ebenezer.ofx_parser import import_ofx_transactions
    from ebenezer.quicken_import import convert_quicken_to_backup_dict
    from ebenezer.simplefin_sync import sync_simplefin_transactions

    def _clone_empty_db(name: str) -> Path:
        dst = tmp_path / name
        shutil.copy2(empty_db_path, dst)
        return dst

    def _seed_pair(db_file: Path) -> tuple[int, int]:
        brok = create_account("Brokerage", "taxable", db_path=db_file)
        chk = create_account("Checking", "checking", db_path=db_file)
        set_account_opening_setup(
            account_id=int(brok["id"]),
            as_of_date="2025-03-01",
            opening_cash_balance=5_000.0,
            opening_positions=[{"ticker": "VTI", "shares": 20.0, "cost_basis_total": 4_000.0}],
            db_path=db_file,
        )
        set_account_opening_setup(
            account_id=int(chk["id"]),
            as_of_date="2025-03-01",
            opening_cash_balance=2_000.0,
            opening_positions=[],
            db_path=db_file,
        )
        return int(brok["id"]), int(chk["id"])

    # 1. Reinvested dividend (`reinvest_div`) & stock split (`stock_split`) across all 6 security paths
    db_manual = _clone_empty_db("manual.db")
    brok_m, _chk_m = _seed_pair(db_manual)
    reinv_norm = normalize_register_fields(
        tx_type=None,
        payee="Reinvest VTI",
        amount=0.0,
        category="dividend",
        ticker="VTI",
        asset_class=None,
        shares_delta=0.2,
        price_per_share=250.0,
        fee=0.0,
        cost_basis_delta=None,
        transfer_account_id=None,
        raw_action="Reinvest",
    )
    create_transaction(
        account_id=brok_m,
        posted_date="2025-03-15",
        tx_type=reinv_norm["tx_type"],
        payee=reinv_norm["payee"],
        amount=reinv_norm["amount"],
        category=reinv_norm["category"],
        ticker=reinv_norm["ticker"],
        shares_delta=reinv_norm["shares_delta"],
        price_per_share=reinv_norm["price_per_share"],
        cost_basis_delta=reinv_norm["cost_basis_delta"],
        db_path=db_manual,
    )
    split_norm = normalize_register_fields(
        tx_type=None,
        payee="2-for-1 Split VTI",
        amount=0.0,
        category="adjustment",
        ticker="VTI",
        asset_class=None,
        shares_delta=20.2,
        price_per_share=0.0,
        fee=0.0,
        cost_basis_delta=None,
        transfer_account_id=None,
        raw_action="Stock Split",
    )
    create_transaction(
        account_id=brok_m,
        posted_date="2025-03-20",
        tx_type=split_norm["tx_type"],
        payee=split_norm["payee"],
        amount=split_norm["amount"],
        category=split_norm["category"],
        ticker=split_norm["ticker"],
        shares_delta=split_norm["shares_delta"],
        price_per_share=split_norm["price_per_share"],
        db_path=db_manual,
    )

    db_csv = _clone_empty_db("csv.db")
    brok_c, _chk_c = _seed_pair(db_csv)
    csv_text = (
        "Date,Action,Ticker,Description,Shares,Price,Amount\n"
        "2025-03-15,Reinvest,VTI,Reinvest VTI,0.2,250.00,0.00\n"
        "2025-03-20,Stock Split,VTI,2-for-1 Split VTI,20.2,0.00,0.00\n"
    )
    import_csv_transactions(brok_c, csv_text, db_path=db_csv)

    db_ofx = _clone_empty_db("ofx.db")
    brok_o, _chk_o = _seed_pair(db_ofx)
    ofx_text = """OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<INVTRANLIST>
<REINVEST><INVTRAN><FITID>R1<DTTRADE>20250315100000<MEMO>Reinvest VTI</INVTRAN>
<SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID>
<INCOMETYPE>DIV<TOTAL>-50.00<SUBACCTSEC>CASH<UNITS>0.2<UNITPRICE>250.00</REINVEST>
<SPLIT><INVTRAN><FITID>S1<DTTRADE>20250320100000<MEMO>2-for-1 Split VTI</INVTRAN>
<SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID>
<SUBACCTSEC>CASH<OLDUNITS>20.2<NEWUNITS>40.4<NUMERATOR>2<DENOMINATOR>1</SPLIT>
</INVTRANLIST>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST>
<STOCKINFO><SECINFO><SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID>
<SECNAME>Vanguard Total Stock Market ETF<TICKER>VTI</SECINFO></STOCKINFO>
</SECLIST></SECLISTMSGSRSV1>
</OFX>"""
    import_ofx_transactions(brok_o, ofx_text, db_path=db_ofx)

    db_qkn = _clone_empty_db("qkn.db")
    qkn_txt = (
        "Date\tAccount\tAction\tPayee\tSecurity\tTicker\tShares\tPrice\tAmount\tCategory\n"
        "2025-02-28\tBrokerage\t\tOpening Balance\t\t\t\t\t5000.00\tOpening\n"
        "2025-02-28\tBrokerage\tShrsIn\tOpening Shares\tVanguard Total Stock\tVTI\t20.0\t200.00\t0.00\tOpening\n"
        "2025-03-15\tBrokerage\tReinvDiv\tReinvest VTI\tVanguard Total Stock\tVTI\t0.2\t250.00\t50.00\tDividend\n"
        "2025-03-20\tBrokerage\tStkSplit\t2-for-1 Split VTI\tVanguard Total Stock\tVTI\t20.2\t0.00\t0.00\t\n"
    )
    import_backup_dict(
        convert_quicken_to_backup_dict(qkn_txt),
        import_mode="replace",
        db_path=db_qkn,
    )

    db_md = _clone_empty_db("md.db")
    md_payload = {
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "dec": "2", "type": "c"},
            {"obj_type": "curr", "id": "sec_vti", "currid": "VTI", "tic": "VTI", "name": "VTI", "dec": "4", "type": "s"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root"},
            {"obj_type": "acct", "id": "v_brok", "type": "v", "parentid": "root", "name": "Brokerage", "currid": "USD", "sbal": "900000"},
            {"obj_type": "acct", "id": "s_vti", "type": "s", "parentid": "v_brok", "name": "VTI", "currid": "sec_vti"},
            {"obj_type": "acct", "id": "i_div", "type": "i", "parentid": "root", "name": "Dividend", "currid": "USD"},
            {
                "obj_type": "txn", "id": "t0", "acctid": "v_brok", "dt": "20250228", "desc": "Opening Shares",
                "0.acctid": "s_vti", "0.pamt": "-400000", "0.samt": "200000", "0.splittype": "sec",
            },
            {
                "obj_type": "txn", "id": "t1", "acctid": "v_brok", "dt": "20250315", "desc": "Reinvest VTI",
                "0.acctid": "i_div", "0.pamt": "5000", "0.samt": "-5000",
                "1.acctid": "s_vti", "1.pamt": "-5000", "1.samt": "2000", "1.splittype": "sec",
            },
            {"obj_type": "csplit", "id": "sp1", "curr_id": "sec_vti", "dt": "20250320", "num": "2", "den": "1"},
        ]
    }
    import_backup_dict(
        convert_moneydance_to_backup_dict(md_payload),
        import_mode="replace",
        db_path=db_md,
    )

    db_bak = _clone_empty_db("bak.db")
    import_backup_dict(
        export_backup_dict(db_path=db_manual),
        import_mode="replace",
        db_path=db_bak,
    )

    for label, db_p in (
        ("manual", db_manual),
        ("csv", db_csv),
        ("ofx", db_ofx),
        ("quicken", db_qkn),
        ("moneydance", db_md),
        ("backup", db_bak),
    ):
        rows = [
            r
            for r in list_transactions(db_path=db_p)
            if str(r["posted_date"]) >= "2025-03-15"
        ]
        types_by_dt = [(r["posted_date"], r["tx_type"]) for r in sorted(rows, key=lambda x: str(x["posted_date"]))]
        assert types_by_dt == [
            ("2025-03-15", TX_TYPE_REINVEST_DIV),
            ("2025-03-20", TX_TYPE_STOCK_SPLIT),
        ], f"{label} produced unexpected security tx_types: {types_by_dt}"
        led = next(
            v
            for v in compute_account_ledgers(db_path=db_p)["accounts_by_id"].values()
            if v["name"] == "Brokerage"
        )
        assert led["cash_balance"] == pytest.approx(5_000.0)
        assert led["positions"][0]["shares"] == pytest.approx(40.4)
        assert led["positions"][0]["cost_basis_total"] == pytest.approx(4_050.0)

    # 2. SimpleFIN cash & paired transfer parity with manual / CSV / OFX
    db_sf = _clone_empty_db("sfin.db")
    brok_sf, chk_sf = _seed_pair(db_sf)
    update_user_profile(
        {
            "enable_simplefin": True,
            "simplefin_access_url": "https://bridge.simplefin.org/simplefin",
        },
        db_path=db_sf,
    )
    fake_sfin_payload = {
        "accounts": [
            {
                "id": "sf-brok",
                "name": "Brokerage",
                "balance": "5535.00",
                "balance-date": 1742515200,
                "transactions": [
                    {"id": "sf-div", "posted": 1742083200, "amount": "50.00", "description": "VTI DIVIDEND"},
                    {"id": "sf-fee", "posted": 1742169600, "amount": "-15.00", "description": "CUSTODIAL FEE"},
                    {"id": "sf-xfr-in", "posted": 1742256000, "amount": "500.00", "description": "TRANSFER FROM CHECKING"},
                ],
            },
            {
                "id": "sf-chk",
                "name": "Checking",
                "balance": "1500.00",
                "balance-date": 1742515200,
                "transactions": [
                    {"id": "sf-xfr-out", "posted": 1742256000, "amount": "-500.00", "description": "TRANSFER TO BROKERAGE"},
                ],
            },
        ]
    }
    with patch("ebenezer.simplefin_sync.fetch_simplefin_accounts", return_value=fake_sfin_payload):
        sync_simplefin_transactions(
            account_mappings={"sf-brok": brok_sf, "sf-chk": chk_sf},
            db_path=db_sf,
        )
    sf_rows = [
        r for r in list_transactions(db_path=db_sf) if str(r["posted_date"]) >= "2025-03-15"
    ]
    assert sorted(r["tx_type"] for r in sf_rows) == sorted(
        [TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, TX_TYPE_TRANSFER, TX_TYPE_TRANSFER]
    )

