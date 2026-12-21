"""
Hermetic Unit & API Oracle Tests for Sub-batch 2A-3:
  - P0-5: Intra-batch occurrence-indexed statement deduplication across CSV, OFX, and SimpleFIN
    (including in-place active `user_entered` -> `downloaded` upgrade on Pass 1 and 0 mutations on Pass 2).
  - P1-6: Content-addressed Quicken / Monarch / YNAB `external_id`s (`qkn:{sha256_hex_16}:{occ}`)
    surviving `+30`-line newest-first CSV row shifts with `0` duplicates under `import_mode="merge"`.
  - P1-7: `import_backup_dict(..., import_mode="merge")` merging `capex_items` across
    `planned_future`, `pre_existing_asset`, and `register_linked` origins with remapped
    `funding_account_id` and `linked_transaction_id`, `max_cycles` preservation, and 100% idempotency.
  - P1-8 & P2-5: Brokerage `0`-share CSV cash `Dividend` / `Foreign Tax` rows with `Ticker` populated;
    OFX `<UNITS>1,000</UNITS>` thousands parsing; OFX `<RETOFCAP>` taxable cost-basis reduction
    (clamped at `$0.00`); leap-day ISO timestamps (`"2024-02-29 00:00:00"`, `"2024-02-29T14:22:10Z"`);
    OFX 4-decimal DRIP `<TOTAL>` cent conservation (`$0.00` phantom fee); selective restore of
    `"id"`-less backup accounts.
  - P1-9 & B-Gui-1: Moneydance `6.5%` mortgage `loan` APR (`0.065`), `22.9%` `credit_card` APR
    (`0.229`), and `0.5%` `checking` APY (`0.005`, NOT `0.50`); `build_zero_pii_import_diagnostic`
    preserving `v0.8.0` structural JSON keys (`"app_version"`, `"payee_rules"`, `"saved_strategies"`, etc.).
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

import pytest

from ebenezer.config import (
    ENTRY_SOURCE_DOWNLOADED,
    RECONCILE_STATUS_ACTIVE,
    TX_TYPE_SHARES_IN,
)
from ebenezer.database import (
    compute_account_ledgers,
    create_account,
    create_capex_item,
    create_transaction,
    delete_account,
    export_backup_dict,
    get_db_connection,
    get_system_state,
    import_backup_dict,
    import_statement_transaction,
    init_database,
    list_accounts,
    list_capex_items,
    list_transactions,
    update_capex_item,
    update_transaction,
    update_user_profile,
)
from ebenezer.db.connection import normalize_statement_date_str
from ebenezer.import_diagnostics import build_zero_pii_import_diagnostic
from ebenezer.ingestion import (
    CSVValidationError,
    import_csv_transactions,
    import_ofx_transactions,
)
from ebenezer.market_data import ensure_market_data_seeded
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict, preview_backup_import_dict
from ebenezer.quicken_import import convert_quicken_to_backup_dict
from ebenezer.simplefin_sync import sync_simplefin_transactions


def test_p0_5_intra_batch_occurrence_deduplication_csv_ofx_simplefin_and_user_upgrade(tmp_path: Path):
    tx_dt = (eastern_today() - timedelta(days=15)).isoformat()
    tx_dt_ofx = tx_dt.replace("-", "") + "120000"
    tx_ts_unix = int(datetime.strptime(tx_dt, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

    # 1. CSV: Two identical -$4.75 "Blue Bottle" charges on the same day
    db_csv = tmp_path / "p05_csv.db"
    init_database(db_path=db_csv)
    chk_csv = create_account("Coffee Checking", "checking", db_path=db_csv)
    two_coffee_csv = (
        "Date,Payee,Amount\n"
        f"{tx_dt},Blue Bottle,-4.75\n"
        f"{tx_dt},Blue Bottle,-4.75\n"
    )
    csv_p1 = import_csv_transactions(account_id=chk_csv["id"], csv_text=two_coffee_csv, db_path=db_csv)
    assert csv_p1["imported_count"] == 2
    assert csv_p1["deduplicated_count"] == 0
    assert compute_account_ledgers(db_path=db_csv)["accounts_by_id"][chk_csv["id"]]["cash_balance"] == pytest.approx(-9.50)

    rev_after_p1 = get_system_state(db_path=db_csv)["state_revision"]
    csv_p2 = import_csv_transactions(account_id=chk_csv["id"], csv_text=two_coffee_csv, db_path=db_csv)
    assert csv_p2["imported_count"] == 0
    assert csv_p2["deduplicated_count"] == 2
    assert compute_account_ledgers(db_path=db_csv)["accounts_by_id"][chk_csv["id"]]["cash_balance"] == pytest.approx(-9.50)
    assert get_system_state(db_path=db_csv)["state_revision"] == rev_after_p1

    # 2. OFX without unique <FITID> (duplicate non-unique FITID across same-day charges)
    db_ofx = tmp_path / "p05_ofx.db"
    init_database(db_path=db_ofx)
    chk_ofx = create_account("OFX Coffee Card", "credit_card", db_path=db_ofx)
    two_coffee_ofx = f"""OFXHEADER:100
<OFX><CREDITCARDMSGSRSV1><CCSTMTTRNRS><CCSTMTRS>
<BANKTRANLIST>
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{tx_dt_ofx}<TRNAMT>-4.75<FITID>NONUNIQUE-1<NAME>Blue Bottle</STMTTRN>
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{tx_dt_ofx}<TRNAMT>-4.75<FITID>NONUNIQUE-1<NAME>Blue Bottle</STMTTRN>
</BANKTRANLIST>
</CCSTMTRS></CCSTMTTRNRS></CREDITCARDMSGSRSV1></OFX>"""
    ofx_p1 = import_ofx_transactions(account_id=chk_ofx["id"], ofx_text=two_coffee_ofx, db_path=db_ofx)
    assert ofx_p1["imported_count"] == 2
    assert ofx_p1["deduplicated_count"] == 0
    assert compute_account_ledgers(db_path=db_ofx)["accounts_by_id"][chk_ofx["id"]]["cash_balance"] == pytest.approx(-9.50)

    ofx_p2 = import_ofx_transactions(account_id=chk_ofx["id"], ofx_text=two_coffee_ofx, db_path=db_ofx)
    assert ofx_p2["imported_count"] == 0
    assert ofx_p2["deduplicated_count"] == 2
    assert compute_account_ledgers(db_path=db_ofx)["accounts_by_id"][chk_ofx["id"]]["cash_balance"] == pytest.approx(-9.50)

    # 3. SimpleFIN without unique transaction IDs
    db_sf = tmp_path / "p05_sfin.db"
    init_database(db_path=db_sf)
    update_user_profile({"enable_simplefin": True}, db_path=db_sf)
    chk_sf = create_account("SimpleFIN Checking", "checking", db_path=db_sf)
    sfin_payload = {
        "accounts": [
            {
                "id": "sf-chk-1",
                "transactions": [
                    {"posted": tx_ts_unix, "amount": "-4.75", "description": "Blue Bottle"},
                    {"posted": tx_ts_unix, "amount": "-4.75", "description": "Blue Bottle"},
                ],
            }
        ]
    }
    sf_p1 = sync_simplefin_transactions(
        account_id=chk_sf["id"], mock_payload=sfin_payload, db_path=db_sf
    )
    assert sf_p1["imported_count"] == 2
    assert sf_p1["deduplicated_count"] == 0
    assert compute_account_ledgers(db_path=db_sf)["accounts_by_id"][chk_sf["id"]]["cash_balance"] == pytest.approx(-9.50)

    sf_p2 = sync_simplefin_transactions(
        account_id=chk_sf["id"], mock_payload=sfin_payload, db_path=db_sf
    )
    assert sf_p2["imported_count"] == 0
    assert sf_p2["deduplicated_count"] == 2
    assert compute_account_ledgers(db_path=db_sf)["accounts_by_id"][chk_sf["id"]]["cash_balance"] == pytest.approx(-9.50)

    # 4. 1 manual `user_entered` coffee + 2-coffee CSV -> 2 active rows (-$9.50), preserving user category & memo
    db_ue = tmp_path / "p05_ue_upgrade.db"
    init_database(db_path=db_ue)
    chk_ue = create_account("Manual + Statement Checking", "checking", db_path=db_ue)
    ue_row = create_transaction(
        account_id=chk_ue["id"],
        posted_date=tx_dt,
        payee="Blue Bottle",
        amount=-4.75,
        category="dining",
        memo="Morning cappuccino",
        db_path=db_ue,
    )
    ue_csv_p1 = import_csv_transactions(account_id=chk_ue["id"], csv_text=two_coffee_csv, db_path=db_ue)
    assert ue_csv_p1["imported_count"] == 1
    assert ue_csv_p1["deduplicated_count"] == 1

    active_rows = [
        t for t in list_transactions(account_id=chk_ue["id"], db_path=db_ue)
        if t["reconcile_status"] == RECONCILE_STATUS_ACTIVE
    ]
    assert len(active_rows) == 2
    assert compute_account_ledgers(db_path=db_ue)["accounts_by_id"][chk_ue["id"]]["cash_balance"] == pytest.approx(-9.50)
    upgraded = next(t for t in active_rows if t["id"] == ue_row["id"])
    assert upgraded["entry_source"] == ENTRY_SOURCE_DOWNLOADED
    assert upgraded["category"] == "dining"
    assert upgraded["memo"] == "Morning cappuccino"

    ue_csv_p2 = import_csv_transactions(account_id=chk_ue["id"], csv_text=two_coffee_csv, db_path=db_ue)
    assert ue_csv_p2["imported_count"] == 0
    assert ue_csv_p2["deduplicated_count"] == 2
    assert compute_account_ledgers(db_path=db_ue)["accounts_by_id"][chk_ue["id"]]["cash_balance"] == pytest.approx(-9.50)


def test_p1_6_newest_first_quicken_monarch_shifted_lines_zero_duplicates_on_merge(tmp_path: Path):
    yr = eastern_today().year - 1
    nov_rows = [
        f"{yr}-11-28,Whole Foods,Groceries,Household Checking,-124.50,",
        f"{yr}-11-20,Savings Sweep,[Emergency Savings],Household Checking,-500.00,",
        f"{yr}-11-20,Savings Sweep,[Household Checking],Emergency Savings,500.00,",
        f"{yr}-11-15,Blue Bottle,Dining,Household Checking,-4.75,",
        f"{yr}-11-15,Blue Bottle,Dining,Household Checking,-4.75,",
        f"{yr}-11-05,City Water,Utilities,Household Checking,-68.20,1042",
    ]
    header = "Date,Merchant,Category,Account,Amount,Check Number\n"
    nov_csv = header + "\n".join(nov_rows) + "\n"

    dec_rows = [
        f"{yr}-12-{31 - (i % 28):02d},December Merchant {i + 1},Shopping,Household Checking,-{10 + i}.25,"
        for i in range(30)
    ]
    dec_plus_nov_csv = header + "\n".join(dec_rows + nov_rows) + "\n"

    db_qkn = tmp_path / "p16_quicken_merge.db"
    init_database(db_path=db_qkn)

    nov_bk = convert_quicken_to_backup_dict(nov_csv)
    for tx in nov_bk["tables"]["transactions"]:
        assert re.match(r"^qkn:[0-9a-f]{16}:\d+", str(tx["external_id"]))

    res_nov = import_backup_dict(nov_bk, import_mode="replace", db_path=db_qkn)
    assert res_nov["transactions"] == 6

    dec_bk = convert_quicken_to_backup_dict(dec_plus_nov_csv)
    res_merge = import_backup_dict(dec_bk, import_mode="merge", db_path=db_qkn)
    assert res_merge["skipped_duplicates"] == 6
    assert res_merge["transactions"] == 30

    all_txs = list_transactions(db_path=db_qkn)
    assert len(all_txs) == 36
    nov_txs_after = [t for t in all_txs if t["posted_date"].startswith(f"{yr}-11-")]
    assert len(nov_txs_after) == 6


def test_p1_7_backup_merge_capex_items_remapping_and_idempotent_remerge(tmp_path: Path):
    now_dt = eastern_today()
    past_dt = (now_dt - timedelta(days=30)).isoformat()
    fut_dt = (now_dt + timedelta(days=400)).isoformat()
    created_dt = (now_dt - timedelta(days=60)).isoformat()

    dst_db = tmp_path / "p17_dst.db"
    init_database(db_path=dst_db)
    pre_acct = create_account("Preexisting Checking", "checking", db_path=dst_db)
    create_transaction(pre_acct["id"], past_dt, payee="Seed Deposit", amount=1000.0, category="salary", db_path=dst_db)

    incoming_backup = {
        "schema": "ebenezer_backup_v1",
        "app_version": "0.8.0",
        "tables": {
            "accounts": [
                {"id": 1, "name": "Sinking Fund Savings", "account_type": "savings", "owner": "person_1"},
                {"id": 2, "name": "Rollover IRA", "account_type": "traditional", "owner": "person_1"},
            ],
            "transactions": [
                {
                    "id": 1,
                    "account_id": 1,
                    "posted_date": past_dt,
                    "tx_type": "cash_out",
                    "payee": "Solar Roof Install",
                    "amount": -18500.00,
                    "category": "capex",
                }
            ],
            "capex_items": [
                {
                    "id": 1,
                    "name": "EV Replacement",
                    "origin_type": "planned_future",
                    "funding_source": "standard",
                    "owner": "person_1",
                    "funding_account_id": 1,
                    "cost": -42000.00,
                    "start_year": int(fut_dt[:4]),
                    "target_date": fut_dt,
                    "created_date": created_dt,
                    "recurrence_years": 10,
                    "max_cycles": 2,
                    "ongoing_annual_spend_delta": -600.0,
                },
                {
                    "id": 2,
                    "name": "Existing HVAC",
                    "origin_type": "pre_existing_asset",
                    "funding_source": "standard",
                    "owner": "person_1",
                    "funding_account_id": 2,  # traditional IRA is ineligible -> cleared to None
                    "cost": -12000.00,
                    "start_year": int(past_dt[:4]),
                    "target_date": past_dt,
                    "created_date": created_dt,
                    "recurrence_years": 15,
                },
                {
                    "id": 3,
                    "name": "Solar Roof Install",
                    "origin_type": "register_linked",
                    "funding_source": "standard",
                    "owner": "person_1",
                    "cost": -18500.00,
                    "start_year": int(past_dt[:4]),
                    "target_date": past_dt,
                    "created_date": past_dt,
                    "recurrence_years": 25,
                    "linked_transaction_id": 1,
                },
            ],
        },
    }

    m1 = import_backup_dict(incoming_backup, import_mode="merge", db_path=dst_db)
    assert m1["accounts"] == 2
    assert m1["transactions"] == 1
    assert m1["capex_items"] == 3

    accts_by_name = {a["name"]: a for a in list_accounts(db_path=dst_db)}
    remapped_sav_id = accts_by_name["Sinking Fund Savings"]["id"]
    assert remapped_sav_id != 1
    solar_tx = next(t for t in list_transactions(db_path=dst_db) if t["payee"] == "Solar Roof Install")
    assert solar_tx["id"] != 1

    cx_by_name = {c["name"]: c for c in list_capex_items(db_path=dst_db)}
    assert set(cx_by_name.keys()) == {"EV Replacement", "Existing HVAC", "Solar Roof Install"}
    assert cx_by_name["EV Replacement"]["funding_account_id"] == remapped_sav_id
    assert cx_by_name["EV Replacement"]["max_cycles"] == 2
    assert cx_by_name["Existing HVAC"]["funding_account_id"] is None
    assert cx_by_name["Solar Roof Install"]["origin_type"] == "register_linked"
    assert cx_by_name["Solar Roof Install"]["linked_transaction_id"] == solar_tx["id"]

    # Repeat merge is 100% idempotent (0 duplicate CapEx items)
    m2 = import_backup_dict(incoming_backup, import_mode="merge", db_path=dst_db)
    assert m2["capex_items"] == 0
    assert len(list_capex_items(db_path=dst_db)) == 3


def test_p1_8_and_p2_5_csv_zero_share_dividend_ofx_thousands_ret_of_cap_leap_day_drip_and_idless_accounts(
    tmp_path: Path,
):
    db_file = tmp_path / "p18_p25.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file, extra_tickers=["VTI", "VXUS"])
    brok = create_account("Taxable Brokerage", "taxable", db_path=db_file)

    tx_dt1 = (eastern_today() - timedelta(days=40)).isoformat()
    tx_dt2 = (eastern_today() - timedelta(days=20)).isoformat()
    tx_dt3 = (eastern_today() - timedelta(days=10)).isoformat()

    # P1-8(a): Brokerage CSV cash Dividend / Foreign Tax with Ticker populated and Shares="" / "0"
    brok_cash_csv = (
        "Date,Action,Ticker,Shares,Price,Amount,Payee\n"
        f"{tx_dt1},Dividend,VTI,,0,42.50,Quarterly Dividend\n"
        f"{tx_dt1},Foreign Tax,VXUS,0,, -3.15,Foreign Tax Paid\n"
    )
    res_csv = import_csv_transactions(account_id=brok["id"], csv_text=brok_cash_csv, db_path=db_file)
    assert res_csv["imported_count"] == 2
    csv_txs = list_transactions(account_id=brok["id"], db_path=db_file)
    assert all(t["ticker"] == "" and t["shares_delta"] == 0.0 for t in csv_txs)
    assert any("VTI" in t["payee"] and t["amount"] == pytest.approx(42.50) for t in csv_txs)
    assert any("VXUS" in t["payee"] and t["amount"] == pytest.approx(-3.15) for t in csv_txs)

    # Security trade with Shares == 0 must STILL be rejected
    with pytest.raises(CSVValidationError) as exc_info:
        import_csv_transactions(
            account_id=brok["id"],
            csv_text=f"Date,Action,Ticker,Shares,Price,Amount,Payee\n{tx_dt1},Buy,VTI,0,250.00,-250.00,Buy VTI\n",
            db_path=db_file,
        )
    assert any("non-zero" in err["message"] for err in exc_info.value.line_errors)

    # P1-8(b), P1-8(c), and P2-5(b): OFX `<UNITS>1,000</UNITS>`, `<RETOFCAP>`, and 4-decimal DRIP `<TOTAL>`
    d1_ofx = tx_dt1.replace("-", "") + "160000"
    d2_ofx = tx_dt2.replace("-", "") + "160000"
    d3_ofx = tx_dt3.replace("-", "") + "160000"
    ofx_inv = f"""OFXHEADER:100
<OFX>
<SECLISTMSGSRSV1><SECLIST>
<STOCKINFO><SECINFO><SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>Vanguard Total Stock<TICKER>VTI</SECINFO></STOCKINFO>
</SECLIST></SECLISTMSGSRSV1>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<INVTRANLIST>
<BUYSTOCK><INVBUY><INVTRAN><FITID>BUY-1000<DTTRADE>{d1_ofx}</INVTRAN>
<SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID>
<UNITS>1,000</UNITS><UNITPRICE>25.00</UNITPRICE><TOTAL>-25,000.00</TOTAL>
</INVBUY><BUYTYPE>BUY</BUYSTOCK>
<REINVEST><INVTRAN><FITID>DRIP-4DEC<DTTRADE>{d2_ofx}<MEMO>VTI DRIP</INVTRAN>
<SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID>
<INCOMETYPE>DIV<TOTAL>-134.01</TOTAL><UNITS>1.2345</UNITS><UNITPRICE>108.55</UNITPRICE>
</REINVEST>
<RETOFCAP><INVTRAN><FITID>ROC-1<DTTRADE>{d3_ofx}<MEMO>Return of Capital Distribution</INVTRAN>
<SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID>
<TOTAL>600.00</TOTAL>
</RETOFCAP>
</INVTRANLIST>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
</OFX>"""
    res_ofx = import_ofx_transactions(account_id=brok["id"], ofx_text=ofx_inv, db_path=db_file)
    assert res_ofx["imported_count"] == 3

    brok_txs = {t["external_id"]: t for t in list_transactions(account_id=brok["id"], db_path=db_file) if t["external_id"]}
    assert brok_txs["BUY-1000"]["shares_delta"] == pytest.approx(1000.0)
    assert brok_txs["BUY-1000"]["amount"] == pytest.approx(-25000.0)
    assert brok_txs["DRIP-4DEC"]["shares_delta"] == pytest.approx(1.2345)
    assert brok_txs["DRIP-4DEC"]["cost_basis_delta"] == pytest.approx(134.01)
    assert brok_txs["DRIP-4DEC"]["fee"] == pytest.approx(0.0)
    assert brok_txs["ROC-1"]["tx_type"] == "cash_in"
    assert brok_txs["ROC-1"]["amount"] == pytest.approx(600.00)
    assert brok_txs["ROC-1"]["cost_basis_delta"] == pytest.approx(-600.00)

    ledger_brok = compute_account_ledgers(db_path=db_file)["accounts_by_id"][brok["id"]]
    vti_pos = next(p for p in ledger_brok["positions"] if p["ticker"] == "VTI")
    assert vti_pos["shares"] == pytest.approx(1001.2345)
    assert vti_pos["cost_basis_total"] == pytest.approx(25000.00 + 134.01 - 600.00)
    assert ledger_brok["cash_balance"] == pytest.approx(42.50 - 3.15 - 25000.00 + 600.00)

    # Oversized <RETOFCAP> clamps cost basis cleanly at $0.00 without going negative
    ofx_roc_clamp = f"""OFXHEADER:100
<OFX><SECLISTMSGSRSV1><SECLIST>
<STOCKINFO><SECINFO><SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID><TICKER>VTI</SECINFO></STOCKINFO>
</SECLIST></SECLISTMSGSRSV1>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS><INVTRANLIST>
<RETOFCAP><INVTRAN><FITID>ROC-CLAMP<DTTRADE>{d3_ofx}</INVTRAN>
<SECID><UNIQUEID>922908769<UNIQUEIDTYPE>CUSIP</SECID><TOTAL>30000.00</TOTAL></RETOFCAP>
</INVTRANLIST></INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1></OFX>"""
    import_ofx_transactions(account_id=brok["id"], ofx_text=ofx_roc_clamp, db_path=db_file)
    vti_clamped = next(
        p for p in compute_account_ledgers(db_path=db_file)["accounts_by_id"][brok["id"]]["positions"]
        if p["ticker"] == "VTI"
    )
    assert vti_clamped["cost_basis_total"] == pytest.approx(0.0)

    # P2-5(a): Leap-day ISO timestamps normalize cleanly, while non-leap Feb 29 still fails
    assert normalize_statement_date_str("2024-02-29 00:00:00") == "2024-02-29"
    assert normalize_statement_date_str("2024-02-29T14:22:10Z") == "2024-02-29"
    with pytest.raises(ValueError):
        normalize_statement_date_str("2023-02-29 00:00:00")

    # P2-5(c): Selective restore of `"id"`-less custom accounts in `ebenezer_backup_v1`
    idless_backup = {
        "schema": "ebenezer_backup_v1",
        "app_version": "0.8.0",
        "tables": {
            "accounts": [
                {"name": "Idless Checking", "account_type": "checking"},
                {"name": "Idless Savings", "account_type": "savings"},
            ],
            "transactions": [
                {
                    "account_id": 2,
                    "posted_date": tx_dt1,
                    "tx_type": "cash_in",
                    "payee": "Opening Deposit",
                    "amount": 2500.00,
                    "category": "other_inflow",
                }
            ],
        },
    }
    prev_manifest = preview_backup_import_dict(idless_backup)
    assert prev_manifest["total_account_count"] == 2
    assert [a["md_id"] for a in prev_manifest["accounts"]] == ["1", "2"]

    db_sel = tmp_path / "p25c_idless_sel.db"
    init_database(db_path=db_sel)
    import_backup_dict(idless_backup, selected_account_ids=["2"], import_mode="replace", db_path=db_sel)
    restored_accts = list_accounts(db_path=db_sel)
    assert len(restored_accts) == 1
    assert restored_accts[0]["name"] == "Idless Savings"
    assert restored_accts[0]["cash_balance"] == pytest.approx(2500.00)


def test_p1_9_and_b_gui_1_moneydance_apr_apy_and_zero_pii_safe_json_keys():
    md_payload = {
        "all_items": [
            {"obj_type": "curr", "id": "curr-usd", "currid": "USD", "dec": "2", "type": "c"},
            {
                "obj_type": "acct",
                "id": "root",
                "type": "r",
                "name": "Root",
                "currid": "curr-usd",
            },
            {
                "obj_type": "acct",
                "id": "loan-1",
                "parentid": "root",
                "type": "l",
                "name": "Primary Mortgage",
                "currid": "curr-usd",
                "apr": "6.5",
            },
            {
                "obj_type": "acct",
                "id": "cc-1",
                "parentid": "root",
                "type": "c",
                "name": "Rewards Visa",
                "currid": "curr-usd",
                "rate": "22.9",
            },
            {
                "obj_type": "acct",
                "id": "chk-1",
                "parentid": "root",
                "type": "b",
                "name": "Everyday Checking",
                "currid": "curr-usd",
                "interest_rate": "0.5",
            },
        ]
    }
    converted = convert_moneydance_to_backup_dict(md_payload)
    apy_by_name = {a["name"]: a["apy_yield"] for a in converted["tables"]["accounts"]}
    assert apy_by_name["Primary Mortgage"] == pytest.approx(0.065)
    assert apy_by_name["Rewards Visa"] == pytest.approx(0.229)
    assert apy_by_name["Everyday Checking"] == pytest.approx(0.005)

    bad_backup_dict = {
        "schema": "ebenezer_backup_v1",
        "app_version": "0.8.0",
        "funding_account_id": 1,
        "target_date": "2028-06-01",
        "created_date": "2026-01-01",
        "funding_source": "standard",
        "tables": {
            "payee_rules": [],
            "saved_strategies": [],
            "market_ticker_backfill_status": [],
        },
    }
    diag = build_zero_pii_import_diagnostic(
        json_payload=bad_backup_dict,
        filename="backup.json",
        error_message="Invalid capex_items entry.",
    )
    assert "app_version" in diag
    assert "payee_rules" in diag
    assert "saved_strategies" in diag
    assert "market_ticker_backfill_status" in diag
    assert "funding_account_id" in diag
    assert "<KEY:11>" not in diag


def test_raap_pass2_backup_merge_and_replace_deduplicate_linked_transaction_id(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "raap_merge_ltid.db"
    init_database(db_path=db_path)
    today = eastern_today()
    tx_dt = (today - timedelta(days=12)).isoformat()

    chk = create_account("Checking", "checking", owner="person_1", db_path=db_path)
    roof_tx = create_transaction(
        chk["id"],
        tx_dt,
        "Roofing Contractor",
        -22_000.0,
        tx_type="cash_out",
        category="housing",
        db_path=db_path,
    )
    cap_row = create_capex_item(
        name="Roof",
        origin_type="register_linked",
        cost=-22_000.0,
        start_year=today.year,
        target_date=tx_dt,
        recurrence_years=20,
        linked_transaction_id=roof_tx["id"],
        funding_account_id=chk["id"],
        db_path=db_path,
    )

    exported = export_backup_dict(db_path=db_path)
    # Rename the live CapEx item so its (name, origin, date, cost, ltid) tuple differs from the backup
    update_capex_item(cap_row["id"], {"name": "Main House Roof"}, db_path=db_path)

    merge_res = import_backup_dict(exported, db_path=db_path, import_mode="merge")
    assert merge_res["capex_items"] == 0
    items_after = list_capex_items(db_path=db_path)
    assert len(items_after) == 1
    assert items_after[0]["name"] == "Main House Roof"
    assert items_after[0]["linked_transaction_id"] == roof_tx["id"]

    # Also verify import_mode="replace" rejects crafted backups with duplicate linked_transaction_id
    dup_backup = {
        **exported,
        "tables": {
            **exported["tables"],
            "capex_items": [
                dict(exported["tables"]["capex_items"][0]),
                {**exported["tables"]["capex_items"][0], "id": 999, "name": "Duplicate Roof Link"},
            ],
        },
    }
    with pytest.raises(ValueError, match="Duplicate linked_transaction_id"):
        import_backup_dict(dup_backup, db_path=db_path, import_mode="replace")


def test_a1_importers_distinguish_rollover_transfer_from_explicit_opening(tmp_path: Path) -> None:
    tx_dt = (eastern_today() - timedelta(days=20)).isoformat()

    # 1. Quicken ShrsIn: transfer/rollover defaults to 'transfer', explicit Opening stays 'opening'
    quicken_csv = (
        "Date,Account,Action,Payee,Security,Ticker,Shares,Price,Amount,Category,Memo\n"
        f"{tx_dt},Rollover IRA,ShrsIn,Transfer In VTI,Vanguard Total Stock,VTI,50,,,\"[Old 401k]\",Rollover\n"
        f"{tx_dt},Existing IRA,ShrsIn,Opening Shares,Vanguard Total Stock,VTI,25,,,Opening,Day 0\n"
    )
    q_backup = convert_quicken_to_backup_dict(quicken_csv)
    q_cats = {tx["payee"]: tx["category"] for tx in q_backup["tables"]["transactions"]}
    assert q_cats["Transfer In VTI"] == "transfer"
    assert q_cats["Opening Shares"] == "opening"

    # 2. Moneydance SHARES_IN (single-security + md:msec: swap)
    md_payload = {
        "all_items": [
            {"obj_type": "curr", "id": "curr-usd", "id_s": "USD", "name": "US Dollar", "rate": "1", "dec": "2"},
            {"obj_type": "curr", "id": "sec-vti", "id_s": "VTI", "name": "VTI ETF", "currid": "VTI", "currtype": "s", "rate": "1", "dec": "4"},
            {"obj_type": "curr", "id": "sec-bnd", "id_s": "BND", "name": "BND ETF", "currid": "BND", "currtype": "s", "rate": "1", "dec": "4"},
            {"obj_type": "acct", "id": "ira-1", "parentid": "root", "type": "v", "name": "Rollover IRA", "currid": "curr-usd"},
            {"obj_type": "acct", "id": "ira-vti", "parentid": "ira-1", "type": "s", "name": "VTI", "currid": "sec-vti"},
            {"obj_type": "acct", "id": "ira-bnd", "parentid": "ira-1", "type": "s", "name": "BND", "currid": "sec-bnd"},
            {
                "obj_type": "txn",
                "id": "md-roll-1",
                "acctid": "ira-1",
                "dt": tx_dt.replace("-", ""),
                "desc": "401k Rollover In",
                "0.acctid": "ira-vti",
                "0.pamt": "0",
                "0.samt": "1000000",
                "0.desc": "Rollover VTI",
            },
            {
                "obj_type": "txn",
                "id": "md-open-1",
                "acctid": "ira-1",
                "dt": tx_dt.replace("-", ""),
                "desc": "Opening Balance Shares",
                "0.acctid": "ira-vti",
                "0.pamt": "0",
                "0.samt": "500000",
                "0.desc": "Opening",
            },
            {
                "obj_type": "txn",
                "id": "md-swap-1",
                "acctid": "ira-1",
                "dt": tx_dt.replace("-", ""),
                "desc": "Fund Exchange",
                "0.acctid": "ira-vti",
                "0.pamt": "0",
                "0.samt": "-200000",
                "0.desc": "Out",
                "1.acctid": "ira-bnd",
                "1.pamt": "0",
                "1.samt": "400000",
                "1.desc": "In",
            },
        ]
    }
    md_bk = convert_moneydance_to_backup_dict(md_payload)
    md_cats = {tx["external_id"]: tx["category"] for tx in md_bk["tables"]["transactions"]}
    assert md_cats["md:sec:md-roll-1"] == "transfer"
    assert md_cats["md:sec:md-open-1"] == "opening"
    assert md_cats["md:msec:md-swap-1:1"] == "transfer"

    # 3. CSV shares_in + import_statement_transaction vs direct create_transaction
    db_csv = tmp_path / "a1_csv.db"
    init_database(db_path=db_csv)
    ensure_market_data_seeded(db_path=db_csv)
    ira = create_account("IRA", "traditional", db_path=db_csv)
    csv_txt = (
        "Date,Action,Payee,Ticker,Shares,Price\n"
        f"{tx_dt},Transfer In,Rollover VTI,VTI,20,250\n"
        f"{tx_dt},Opening,Day 0 BND,BND,10,75\n"
    )
    import_csv_transactions(account_id=ira["id"], csv_text=csv_txt, db_path=db_csv)
    imp_stmt = import_statement_transaction(
        account_id=ira["id"],
        posted_date=tx_dt,
        tx_type=TX_TYPE_SHARES_IN,
        payee="Direct Stmt Rollover",
        ticker="SPY",
        shares_delta=5.0,
        price_per_share=500.0,
        db_path=db_csv,
    )
    direct_open = create_transaction(
        account_id=ira["id"],
        posted_date=tx_dt,
        tx_type=TX_TYPE_SHARES_IN,
        payee="Direct Create Opening",
        ticker="QQQ",
        shares_delta=5.0,
        price_per_share=400.0,
        db_path=db_csv,
    )
    by_payee = {t["payee"]: t["category"] for t in list_transactions(account_id=ira["id"], db_path=db_csv)}
    assert by_payee["Rollover VTI"] == "transfer"
    assert by_payee["Day 0 BND"] == "opening"
    assert imp_stmt["category"] == "transfer"
    assert direct_open["category"] == "opening"


def test_a2_external_id_dedup_survives_payee_edits_cash_and_security(tmp_path: Path) -> None:
    today = eastern_today()
    tx_dt = (today - timedelta(days=12)).isoformat()
    tx_ts_unix = int(datetime.strptime(tx_dt, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

    db_cash = tmp_path / "a2_cash.db"
    init_database(db_path=db_cash)
    chk = create_account("Checking", "checking", db_path=db_cash)
    sav = create_account("Savings", "savings", db_path=db_cash)
    out_row = import_statement_transaction(
        chk["id"], tx_dt, payee="SQ *BLUE BOTTLE COFFEE", amount=-42.50, tx_type="cash_out", external_id="FIT-CASH-OUT-1", db_path=db_cash,
    )
    update_transaction(out_row["id"], {"payee": "Blue Bottle"}, db_path=db_cash)

    # Paired transfer whose counterpart account was deleted (transfer_tx_id IS NULL) still deduplicates after payee edit
    xfer_row = create_transaction(
        chk["id"], tx_dt, "Transfer to Sav", -200.0,
        tx_type="transfer", transfer_account_id=sav["id"], external_id="FIT-XFER-1", entry_source="downloaded", db_path=db_cash,
    )
    update_transaction(xfer_row["id"], {"payee": "Edited Orphaned Transfer"}, db_path=db_cash)
    delete_account(sav["id"], db_path=db_cash)
    res_xfer_reimp = import_statement_transaction(
        chk["id"], tx_dt, payee="BANK TRANSFER", amount=-200.0, tx_type="cash_out", external_id="FIT-XFER-1", db_path=db_cash,
    )
    assert res_xfer_reimp["deduplicated"] is True
    assert res_xfer_reimp["payee"] == "Edited Orphaned Transfer"

    # Different amount with same external_id stays distinct; superseded row does not block re-import
    res_diff_amt = import_statement_transaction(
        chk["id"], tx_dt, payee="Different Amt", amount=-43.50, tx_type="cash_out", external_id="FIT-CASH-OUT-1", db_path=db_cash,
    )
    assert res_diff_amt["deduplicated"] is False

    # Marking the edited FITID row `superseded` allows re-importing the same <FITID> cleanly
    with get_db_connection(db_path=db_cash, write=True) as conn:
        conn.execute(
            "UPDATE transactions SET reconcile_status = 'superseded' WHERE id = ?",
            (out_row["id"],),
        )
    res_superseded_reimp = import_statement_transaction(
        chk["id"], tx_dt, payee="SQ *BLUE BOTTLE COFFEE", amount=-42.50, tx_type="cash_out", external_id="FIT-CASH-OUT-1", db_path=db_cash,
    )
    assert res_superseded_reimp["deduplicated"] is False
    assert res_superseded_reimp["id"] != out_row["id"]

    # Synthetic external_id tokens never falsely trigger external_id dedup
    res_syn_1 = import_statement_transaction(
        chk["id"], tx_dt, payee="Mirror A", amount=-99.0, tx_type="cash_out", external_id="transfer-mirror-999", db_path=db_cash,
    )
    res_syn_2 = import_statement_transaction(
        chk["id"], tx_dt, payee="Mirror B", amount=-99.0, tx_type="cash_out", external_id="transfer-mirror-999", db_path=db_cash,
    )
    assert res_syn_1["id"] != res_syn_2["id"]
    assert res_syn_2["deduplicated"] is False

    # 2. SimpleFIN cash external_id + edited payee
    db_sf = tmp_path / "a2_sfin.db"
    init_database(db_path=db_sf)
    update_user_profile({"enable_simplefin": True}, db_path=db_sf)
    sf_chk = create_account("SF Checking", "checking", simplefin_account_id="sf-acct-1", db_path=db_sf)
    sf_payload = {
        "accounts": [
            {
                "id": "sf-acct-1",
                "name": "SF Checking",
                "transactions": [
                    {"id": "sf-tx-100", "posted": tx_ts_unix, "amount": "-18.75", "description": "TRADER JOE #123"},
                ],
            }
        ]
    }
    sf_p1 = sync_simplefin_transactions(mock_payload=sf_payload, db_path=db_sf)
    assert sf_p1["imported_count"] == 1
    sf_tx = list_transactions(account_id=sf_chk["id"], db_path=db_sf)[0]
    update_transaction(sf_tx["id"], {"payee": "Trader Joe's"}, db_path=db_sf)
    sf_rev = get_system_state(db_path=db_sf)["state_revision"]
    sf_p2 = sync_simplefin_transactions(mock_payload=sf_payload, db_path=db_sf)
    assert sf_p2["imported_count"] == 0
    assert sf_p2["deduplicated_count"] == 1
    assert get_system_state(db_path=db_sf)["state_revision"] == sf_rev
    assert list_transactions(account_id=sf_chk["id"], db_path=db_sf)[0]["payee"] == "Trader Joe's"


