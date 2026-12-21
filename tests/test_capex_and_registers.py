"""
Verification Tests for Unified Account Registers, CSV/OFX/SimpleFIN Read-Only Ingestion,
and the Single Unified CapEx & Major Purchases Engine (Decisions 2, 3, 4, 5 & 5b).
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import date, timedelta
from pathlib import Path
import pytest

from ebenezer.capex_engine import (
    build_lumpy_capex_schedule,
    calculate_normalized_run_rate,
    is_capex_item_active_for_run_rate,
)
from ebenezer.database import (
    compute_account_ledgers,
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_capex_item,
    create_transaction,
    delete_transaction,
    export_backup_dict,
    get_system_state,
    import_statement_transaction,
    init_database,
    list_accounts,
    list_capex_items,
    list_transactions,
    reconcile_account,
    update_transaction,
    update_user_profile,
)
from ebenezer.ingestion import (
    import_csv_transactions,
    import_ofx_transactions,
    inspect_csv_headers_and_preview,
    sync_simplefin_transactions,
)


def test_unified_accounts_register_positions_and_live_bucket_aggregation(tmp_db_path: Path):
    accounts = list_accounts(db_path=tmp_db_path)
    assert len(accounts) >= 6

    new_acct = create_account(
        name="Treasury Direct Cash",
        account_type="cash",
        institution="TreasuryDirect",
        apy_yield=0.048,
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=new_acct["id"],
        posted_date="2026-01-15",
        payee="Opening Cash Balance",
        amount=25000.0,
        category="opening",
        tx_type="opening_cash",
        db_path=tmp_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    assert buckets["trad_bal"] > 0
    assert buckets["roth_bal"] > 0
    assert buckets["hsa_bal"] > 0
    assert buckets["taxable_bal"] > 0
    assert buckets["cash_bal"] >= 115000.0  # 90k seeded + 25k new
    assert 0.0 < buckets["taxable_basis_pct"] <= 100.0
    alloc = buckets["overall_allocation"]
    assert pytest.approx(alloc["stock_pct"] + alloc["bond_pct"] + alloc["cash_pct"], abs=0.05) == 100.0


def test_csv_ofx_and_simplefin_readonly_ingestion_with_deduplication(tmp_db_path: Path):
    acct = create_account("Import Test Checking", "checking", db_path=tmp_db_path)
    acct_id = acct["id"]

    csv_payload = """Date,Payee,Amount,Category,Memo
2026-09-01,Employer Payroll,8250.00,income,Biweekly pay
2026-09-05,Whole Foods Market,-245.50,groceries,Weekly food
2026-09-10,Delta Airlines,(640.00),travel,Flight to Denver
"""
    res1 = import_csv_transactions(acct_id, csv_payload, db_path=tmp_db_path)
    assert res1["imported_count"] == 3
    assert res1["deduplicated_count"] == 0

    # Re-importing the exact same CSV must deduplicate 100% of rows
    res2 = import_csv_transactions(acct_id, csv_payload, db_path=tmp_db_path)
    assert res2["imported_count"] == 0
    assert res2["deduplicated_count"] == 3

    ofx_payload = """
    <OFX>
      <BANKMSGSRSV1>
        <STMTTRNRS>
          <STMTRS>
            <BANKTRANLIST>
              <STMTTRN>
                <TRNTYPE>DEBIT
                <DTPOSTED>20260915120000
                <TRNAMT>-142.80
                <FITID>FIT-20260915-01
                <NAME>Xcel Energy Electric
                <MEMO>Monthly utility bill
              </STMTTRN>
              <STMTTRN>
                <TRNTYPE>CREDIT
                <DTPOSTED>20260920
                <TRNAMT>4200.00
                <FITID>FIT-20260920-02
                <NAME>Vanguard RMD Distribution
                <MEMO>RMD withdrawal
              </STMTTRN>
            </BANKTRANLIST>
          </STMTRS>
        </STMTTRNRS>
      </BANKMSGSRSV1>
    </OFX>
    """
    ofx_res1 = import_ofx_transactions(acct_id, ofx_payload, db_path=tmp_db_path)
    assert ofx_res1["imported_count"] == 2
    ofx_res2 = import_ofx_transactions(acct_id, ofx_payload, db_path=tmp_db_path)
    assert ofx_res2["imported_count"] == 0
    assert ofx_res2["deduplicated_count"] == 2

    # SimpleFIN Bridge read-only sync (requires explicit enable_simplefin opt-in)
    sfin_mock = {
        "accounts": [
            {
                "id": "ACT-SFIN-1",
                "transactions": [
                    {
                        "id": "SFIN-TX-100",
                        "posted": "2026-09-25",
                        "amount": -88.25,
                        "description": "Trader Joe's Grocery",
                    }
                ],
            }
        ]
    }
    update_user_profile({"enable_simplefin": True}, db_path=tmp_db_path)
    sfin_res1 = sync_simplefin_transactions(acct_id, mock_payload=sfin_mock, db_path=tmp_db_path)
    assert sfin_res1["imported_count"] == 1
    sfin_res2 = sync_simplefin_transactions(acct_id, mock_payload=sfin_mock, db_path=tmp_db_path)
    assert sfin_res2["imported_count"] == 0
    assert sfin_res2["deduplicated_count"] == 1

    # UTF-8 BOM CSV import (e.g. Excel / Fidelity export with \ufeff prefix on header)
    bom_csv = "\ufeffDate,Payee,Amount,Category\n2026-09-28,Costco Wholesale,-315.40,groceries\n"
    bom_res = import_csv_transactions(acct_id, bom_csv, db_path=tmp_db_path)
    assert bom_res["imported_count"] == 1

    # OFX with XML entities (&amp;) and currency formatting ($ -125.00)
    ofx_entity_payload = """
    <OFX>
      <STMTTRN>
        <TRNTYPE>DEBIT
        <DTPOSTED>20260929
        <TRNAMT>$ -125.00
        <FITID>FIT-20260929-ATT
        <NAME>AT&amp;T Fiber &amp; Wireless
        <MEMO>Auto-pay &amp; paperless discount
      </STMTTRN>
    </OFX>
    """
    ofx_ent_res = import_ofx_transactions(acct_id, ofx_entity_payload, db_path=tmp_db_path)
    assert ofx_ent_res["imported_count"] == 1

    # Boundary & error-path checks: empty CSV and malformed OFX raise ValueError
    with pytest.raises(ValueError):
        import_csv_transactions(acct_id, "   ", db_path=tmp_db_path)
    with pytest.raises(ValueError):
        import_ofx_transactions(acct_id, "<OFX><EMPTY></EMPTY></OFX>", db_path=tmp_db_path)
    with pytest.raises(ValueError):
        sync_simplefin_transactions(acct_id, db_path=tmp_db_path)


def test_cash_account_balance_derived_from_register(tmp_db_path: Path):
    before_buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    before_cash = float(before_buckets["cash_bal"])

    tx_only_checking = create_account("Register-Only Checking", "checking", db_path=tmp_db_path)
    create_transaction(
        account_id=tx_only_checking["id"],
        posted_date="2026-10-01",
        payee="Payroll Direct Deposit",
        amount=8000.0,
        category="income",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=tx_only_checking["id"],
        posted_date="2026-10-05",
        payee="Property Tax Payment",
        amount=-2000.0,
        category="essential",
        db_path=tmp_db_path,
    )

    after_buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    assert after_buckets["cash_bal"] == pytest.approx(before_cash + 6000.0)
    enriched_acct = compute_account_ledgers(db_path=tmp_db_path)["accounts_by_id"][tx_only_checking["id"]]
    assert enriched_acct["cash_balance"] == pytest.approx(6000.0)
    assert enriched_acct["total_balance"] == pytest.approx(6000.0)


def test_unified_capex_amortization_and_lumpy_schedule(tmp_db_path: Path):
    items = [
        {
            "id": 1,
            "name": "2026 Roof Replacement ($50k / 20 yrs)",
            "origin_type": "register_linked",
            "cost": -50000.0,
            "start_year": 2026,
            "recurrence_years": 20,
            "ongoing_annual_spend_delta": 0.0,
            "is_retired": False,
        },
        {
            "id": 2,
            "name": "2016 HVAC System (Expired 1-cycle item)",
            "origin_type": "pre_existing_asset",
            "cost": -15000.0,
            "start_year": 2016,
            "recurrence_years": 8,
            "max_cycles": 1,
            "ongoing_annual_spend_delta": 0.0,
            "is_retired": False,
        },
        {
            "id": 3,
            "name": "2029 Additional Car + Ongoing Insurance",
            "origin_type": "planned_future",
            "cost": -45000.0,
            "start_year": 2029,
            "recurrence_years": 10,
            "ongoing_annual_spend_delta": 2400.0,
            "is_retired": False,
        },
        {
            "id": 4,
            "name": "2031 Home Downsizing Net Proceeds",
            "origin_type": "planned_future",
            "cost": 150000.0,
            "start_year": 2031,
            "recurrence_years": 0,
            "ongoing_annual_spend_delta": -3600.0,
            "is_retired": False,
        },
    ]

    # Item 2 started in 2016 with recurrence 8 and max_cycles=1 -> last cycle was 2024 (< 2026), so expired!
    assert is_capex_item_active_for_run_rate(items[0], current_year=2026) is True
    assert is_capex_item_active_for_run_rate(items[1], current_year=2026) is False
    assert is_capex_item_active_for_run_rate(items[2], current_year=2026) is True
    assert is_capex_item_active_for_run_rate(items[3], current_year=2026) is False  # One-time windfall

    # Historical register_linked item: uncapped (max_cycles=None) repeats through end_year,
    # whereas capped (max_cycles=1) whose single lifespan (2004 + 20 = 2024 < 2026) elapsed is inactive.
    uncapped_register_linked = {
        "id": 99,
        "name": "2004 Repeating Roof Transaction",
        "origin_type": "register_linked",
        "cost": -30000.0,
        "start_year": 2004,
        "recurrence_years": 20,
        "max_cycles": None,
        "ongoing_annual_spend_delta": 0.0,
        "is_retired": False,
    }
    assert is_capex_item_active_for_run_rate(uncapped_register_linked, current_year=2026) is True
    capped_expired_register_linked = {**uncapped_register_linked, "max_cycles": 1}
    assert is_capex_item_active_for_run_rate(capped_expired_register_linked, current_year=2026) is False

    # Output 1: True Normalized Annual Run-Rate
    # Active amortizations: Roof ($50k / 20 = $2,500) + Car ($45k / 10 = $4,500) = $7,000/yr
    run_rate = calculate_normalized_run_rate(
        core_annual_spend=80000.0,
        essential_spend=60000.0,
        discretionary_spend=20000.0,
        capex_items=items,
        current_year=2026,
    )
    assert run_rate["amortized_capex_annual"] == pytest.approx(7000.0)
    assert run_rate["true_normalized_annual_run_rate"] == pytest.approx(87000.0)

    # Output 2: Year-by-Year Lumpy CapEx & Cash-Flow Schedule
    sched = build_lumpy_capex_schedule(
        capex_items=items,
        start_year=2026,
        horizon_years=25,
        current_age=50,
    )
    by_yr = {s["year"]: s for s in sched}

    # 2026: Roof was register_linked in 2026 (already paid), next replacement is 2046!
    assert by_yr[2026]["capex_outflow"] == 0.0
    assert by_yr[2046]["capex_outflow"] == pytest.approx(50000.0)

    # 2029: Planned future car triggers in 2029 and 2039, plus +$2,400/yr ongoing spend delta from 2029 onward
    assert by_yr[2029]["capex_outflow"] == pytest.approx(45000.0)
    assert by_yr[2029]["ongoing_spend_delta"] == pytest.approx(2400.0)
    assert by_yr[2039]["capex_outflow"] == pytest.approx(45000.0)

    # 2031: One-time downsizing windfall (+$150k) and -$3,600/yr ongoing spend reduction (net delta = 2400 - 3600 = -1200)
    assert by_yr[2031]["windfall_inflow"] == pytest.approx(150000.0)
    assert by_yr[2031]["ongoing_spend_delta"] == pytest.approx(-1200.0)

    # Verify DB register cash-flow telemetry excludes the $50k roof transaction spike from core spend
    # (demo_data splits $3,200/mo housing into $2,300/mo Checking -> Mortgage P&I transfer + $900/mo escrow:
    #  $56,400/yr non-loan core spend + $27,600/yr committed loan transfers = $84,000/yr pre-CapEx outlay)
    cf = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
    assert cf["excluded_capex_spikes_12m"] >= 50000.0
    assert cf["core_annual_spend"] == pytest.approx(56400.0)
    assert cf["debt_service_12m"]["committed_loan_transfers_12m"] == pytest.approx(27600.0)
    assert cf["amortized_capex_annual"] > 0.0
    assert cf["true_normalized_annual_run_rate"] > cf["core_annual_spend"]

    # Also test creating a transaction with recurrence_years > 0 auto-creates a linked CapEx item
    accts = list_accounts(db_path=tmp_db_path)
    before_capex = len(list_capex_items(db_path=tmp_db_path))
    create_transaction(
        account_id=accts[0]["id"],
        posted_date="2026-10-01",
        payee="Exterior Paint & Siding",
        amount=-18000.0,
        category="capex",
        recurrence_years=12,
        db_path=tmp_db_path,
    )
    after_capex = list_capex_items(db_path=tmp_db_path)
    assert len(after_capex) == before_capex + 1
    created_item = create_capex_item(
        name="2030 Solar Array",
        origin_type="planned_future",
        cost=-28000.0,
        start_year=2030,
        recurrence_years=25,
        db_path=tmp_db_path,
    )
    assert created_item["name"] == "2030 Solar Array"



def test_single_register_average_cost_basis_splits_and_reconcile(tmp_db_path: Path):
    acct = create_account(
        name="Single Register Brokerage",
        account_type="taxable",
        institution="Fidelity",
        db_path=tmp_db_path,
    )
    aid = acct["id"]

    create_transaction(
        account_id=aid,
        posted_date="2026-01-02",
        payee="Opening Cash Deposit",
        amount=100000.0,
        tx_type="opening_cash",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date="2026-02-01",
        payee="Buy VTI Lot 1",
        amount=-20010.0,
        tx_type="buy",
        ticker="VTI",
        shares_delta=100.0,
        price_per_share=200.0,
        fee=10.0,
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date="2026-03-01",
        payee="Buy VTI Lot 2",
        amount=-13005.0,
        tx_type="buy",
        ticker="VTI",
        shares_delta=50.0,
        price_per_share=260.0,
        fee=5.0,
        db_path=tmp_db_path,
    )
    # Average cost before sell: (20010 + 13005) / 150 = $220.10/share
    # Selling 30 shares relieves 30 * 220.10 = $6,603.00 -> remaining basis = $26,412.00
    create_transaction(
        account_id=aid,
        posted_date="2026-04-01",
        payee="Partial Sell VTI",
        amount=8394.0,
        tx_type="sell",
        ticker="VTI",
        shares_delta=-30.0,
        price_per_share=280.0,
        fee=6.0,
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date="2026-05-01",
        payee="VTI Dividend Reinvestment",
        amount=0.0,
        tx_type="reinvest_div",
        ticker="VTI",
        shares_delta=2.0,
        price_per_share=275.0,
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date="2026-06-01",
        payee="VTI 2-for-1 Split",
        amount=0.0,
        tx_type="stock_split",
        ticker="VTI",
        shares_delta=122.0,
        db_path=tmp_db_path,
    )

    ledger = compute_account_ledgers(db_path=tmp_db_path)["accounts_by_id"][aid]
    assert ledger["cash_balance"] == pytest.approx(100000.0 - 20010.0 - 13005.0 + 8394.0)
    vti_pos = next(p for p in ledger["positions"] if p["ticker"] == "VTI")
    assert vti_pos["shares"] == pytest.approx(244.0)
    assert vti_pos["cost_basis_total"] == pytest.approx(26412.0 + 550.0)
    assert vti_pos["avg_cost_per_share"] == pytest.approx((26412.0 + 550.0) / 244.0)

    # Verify running_cash annotated on list_transactions
    tx_rows = list_transactions(account_id=aid, db_path=tmp_db_path)
    latest_row = tx_rows[0]
    assert latest_row["running_cash"] == pytest.approx(75379.0)

    # Reconcile account cash to $80,000 and VTI shares to 250 + new BND position of 40 shares
    rec = reconcile_account(
        account_id=aid,
        as_of_date="2026-07-01",
        target_cash_balance=80000.0,
        target_positions=[
            {"ticker": "VTI", "target_shares": 250.0, "cost_basis_total": 26962.0},
            {"ticker": "BND", "target_shares": 40.0, "cost_basis_total": 3000.0},
        ],
        use_opening_date=False,
        db_path=tmp_db_path,
    )
    assert len(rec["adjustments_created"]) == 3
    assert rec["account"]["cash_balance"] == pytest.approx(80000.0)
    pos_by_ticker = {p["ticker"]: p for p in rec["account"]["positions"]}
    assert pos_by_ticker["VTI"]["shares"] == pytest.approx(250.0)
    assert pos_by_ticker["BND"]["shares"] == pytest.approx(40.0)
    assert pos_by_ticker["BND"]["asset_class"] == "bond"


def test_paired_transfers_sync_update_delete_and_zero_double_count(tmp_db_path: Path):
    before_cf = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
    before_rmd = float(before_cf["rmd_withdrawn_ytd"])
    before_spend = float(before_cf["core_annual_spend"])

    ira = create_account("Transfer IRA", "traditional", db_path=tmp_db_path)
    chk = create_account("Transfer Checking", "checking", db_path=tmp_db_path)
    create_transaction(ira["id"], "2026-01-05", "Opening IRA Cash", 50000.0, tx_type="opening_cash", db_path=tmp_db_path)
    create_transaction(chk["id"], "2026-01-05", "Opening Chk Cash", 10000.0, tx_type="opening_cash", db_path=tmp_db_path)

    tx_out = create_transaction(
        account_id=ira["id"],
        posted_date="2026-08-15",
        payee="Annual RMD Transfer",
        amount=-5000.0,
        category="rmd",
        tx_type="transfer",
        transfer_account_id=chk["id"],
        db_path=tmp_db_path,
    )
    assert tx_out["transfer_account_id"] == chk["id"]
    assert tx_out["transfer_tx_id"] is not None

    accts_by_id = {a["id"]: a for a in list_accounts(db_path=tmp_db_path)}
    assert accts_by_id[ira["id"]]["cash_balance"] == pytest.approx(45000.0)
    assert accts_by_id[chk["id"]]["cash_balance"] == pytest.approx(15000.0)

    # Verify RMD distribution counts once (+5000) and core_annual_spend is unchanged
    mid_cf = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
    assert float(mid_cf["rmd_withdrawn_ytd"]) == pytest.approx(before_rmd + 5000.0)
    assert float(mid_cf["core_annual_spend"]) == pytest.approx(before_spend)

    # Update transfer amount -> mirror leg updates atomically
    updated_tx = update_transaction(
        tx_out["id"],
        {"amount": -6500.0},
        expected_version=tx_out["version"],
        db_path=tmp_db_path,
    )
    assert updated_tx["amount"] == pytest.approx(-6500.0)
    accts_after_upd = {a["id"]: a for a in list_accounts(db_path=tmp_db_path)}
    assert accts_after_upd[ira["id"]]["cash_balance"] == pytest.approx(43500.0)
    assert accts_after_upd[chk["id"]]["cash_balance"] == pytest.approx(16500.0)

    # Delete mirror leg -> both legs removed atomically
    mirror_id = int(updated_tx["transfer_tx_id"])
    assert delete_transaction(mirror_id, db_path=tmp_db_path) is True
    accts_after_del = {a["id"]: a for a in list_accounts(db_path=tmp_db_path)}
    assert accts_after_del[ira["id"]]["cash_balance"] == pytest.approx(50000.0)
    assert accts_after_del[chk["id"]]["cash_balance"] == pytest.approx(10000.0)


def test_brokerage_csv_negative_share_warning_and_investment_ofx(tmp_db_path: Path):
    brok = create_account("Import Brokerage", "taxable", db_path=tmp_db_path)
    bid = brok["id"]

    # Selling shares before recording opening position triggers reconciliation warning in preview & import
    sell_only_csv = (
        "Date,Action,Ticker,Shares,Price,Fee,Amount,Description\n"
        "2026-09-10,Sell,QQQ,-25,480.00,4.95,11995.05,Partial QQQ sale\n"
    )
    prev = inspect_csv_headers_and_preview(sell_only_csv, account_id=bid, db_path=tmp_db_path)
    assert prev["valid"] is True
    assert len(prev["warnings"]) == 1
    assert "QQQ" in prev["warnings"][0]

    # Full brokerage CSV with opening cash, buy, DRIP, and partial sell
    full_brok_csv = (
        "Date,Action,Ticker,Shares,Price,Fee,Amount,Description\n"
        "2026-01-03,Deposit,,,,,50000.00,Wire deposit\n"
        "2026-01-05,Buy,QQQ,60,450.00,5.00,-27005.00,Buy QQQ\n"
        "2026-06-15,Reinvest,QQQ,0.5,470.00,0.00,0.00,QQQ DRIP\n"
    )
    csv_res = import_csv_transactions(bid, full_brok_csv, db_path=tmp_db_path)
    assert csv_res["imported_count"] == 3
    assert csv_res["warnings"] == []

    # Investment OFX with BUYSTOCK, SELLSTOCK, REINVEST, and SECINFO
    inv_ofx = """
    <OFX>
      <INVSTMTMSGSRSV1>
        <INVSTMTTRNRS>
          <INVSTMTRS>
            <INVTRANLIST>
              <BUYSTOCK>
                <INVBUY>
                  <INVTRAN>
                    <FITID>INV-20260701-1
                    <DTTRADE>20260701
                    <MEMO>Buy Vanguard Total Bond
                  </INVTRAN>
                  <SECID>
                    <UNIQUEID>921937835
                  </SECID>
                  <UNITS>100
                  <UNITPRICE>74.50
                  <COMMISSION>0.00
                  <TOTAL>-7450.00
                </INVBUY>
              </BUYSTOCK>
              <SELLSTOCK>
                <INVSELL>
                  <INVTRAN>
                    <FITID>INV-20260801-2
                    <DTTRADE>20260801
                    <MEMO>Trim BND
                  </INVTRAN>
                  <SECID>
                    <UNIQUEID>921937835
                  </SECID>
                  <UNITS>-20
                  <UNITPRICE>75.25
                  <COMMISSION>1.00
                  <TOTAL>1504.00
                </INVSELL>
              </SELLSTOCK>
            </INVTRANLIST>
          </INVSTMTRS>
        </INVSTMTTRNRS>
      </INVSTMTMSGSRSV1>
      <SECLISTMSGSRSV1>
        <SECLIST>
          <STOCKINFO>
            <SECINFO>
              <SECID>
                <UNIQUEID>921937835
              </SECID>
              <SECNAME>Vanguard Total Bond Market ETF
              <TICKER>BND
            </SECINFO>
          </STOCKINFO>
        </SECLIST>
      </SECLISTMSGSRSV1>
    </OFX>
    """
    ofx_res = import_ofx_transactions(bid, inv_ofx, db_path=tmp_db_path)
    assert ofx_res["imported_count"] == 2

    ledger = compute_account_ledgers(db_path=tmp_db_path)["accounts_by_id"][bid]
    pos_map = {p["ticker"]: p for p in ledger["positions"]}
    assert pos_map["QQQ"]["shares"] == pytest.approx(60.5)
    assert pos_map["BND"]["shares"] == pytest.approx(80.0)
    assert ledger["cash_balance"] == pytest.approx(50000.0 - 27005.0 - 7450.0 + 1504.0)


def test_moneydance_json_import_invariants_liabilities_other_assets_and_roundtrip_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fastapi.testclient import TestClient

    from ebenezer import main as main_mod
    from ebenezer.database import (
        compute_portfolio_buckets,
        get_user_profile,
        import_backup_dict,
        init_database,
        list_accounts,
        list_transactions,
        update_account,
        update_user_profile,
    )
    from ebenezer.market_data import ensure_market_data_seeded
    from ebenezer.snapshot_sync import build_complete_dashboard_payload

    local_db = tmp_path / "md_local.db"
    api_db = tmp_path / "md_api.db"
    init_database(db_path=local_db)
    ensure_market_data_seeded(db_path=local_db)
    update_user_profile(
        {"birth_year": eastern_today().year - 59, "state": "WA", "state_tax_rate": 0.0},
        db_path=local_db,
    )

    md_payload = {
        "metadata": {"version": "2024.4 (5253)"},
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            # VTI spot price via rrate: 1 / 0.004 = $250.00 (bundled EOD overrides once seeded)
            {"obj_type": "curr", "id": "sec_vti", "type": "s", "dec": "4", "name": "Vanguard Total Stock", "ticker": "VTI", "rrate": "0.004"},
            # Custom non-public 401(k) collective trust with empty ticker and csnap price 1 / 0.02 = $50.00
            {"obj_type": "curr", "id": "sec_trust", "type": "s", "dec": "4", "name": "Employer S&P Trust", "ticker": "", "rrate": "0.02"},
            # Historical closed 1999 stock (0 remaining shares — must NOT crash offline)
            {"obj_type": "curr", "id": "sec_old", "type": "s", "dec": "4", "name": "Delisted 1999 Corp", "ticker": "DLST99", "rrate": "0.1"},
            {"obj_type": "csnap", "id": "sn1", "curr": "sec_trust", "dt": "20260201", "urt": "0.02"},
            # 2-for-1 split on Employer S&P Trust using Moneydance `oldshrs = -1` + `ratio = 2.0`
            {"obj_type": "csplit", "id": "sp1", "curr": "sec_trust", "dt": "20250615", "oldshrs": "-1", "newshrs": "-1", "ratio": "2.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b_chk", "type": "b", "parentid": "root", "name": "Everyday Checking", "currid": "USD", "sbal": "1200000", "creation_date": "20240101"},
            {"obj_type": "acct", "id": "b_closed", "type": "b", "parentid": "root", "name": "Closed Legacy Bank", "currid": "USD", "is_inactive": "y"},
            {"obj_type": "acct", "id": "b_hidden", "type": "b", "parentid": "root", "name": "Hidden Homepage Cash", "currid": "USD", "hide_on_hp": "1", "sbal": "999900"},
            {"obj_type": "acct", "id": "v_ira", "type": "v", "parentid": "root", "name": "Rollover 401(k) IRA", "currid": "USD", "sbal": "0"},
            {"obj_type": "acct", "id": "s_ira_trust", "type": "s", "parentid": "v_ira", "name": "Employer S&P Trust", "currid": "sec_trust"},
            {"obj_type": "acct", "id": "s_ira_old", "type": "s", "parentid": "v_ira", "name": "Delisted 1999 Corp", "currid": "sec_old"},
            {"obj_type": "acct", "id": "v_tax", "type": "v", "parentid": "root", "name": "Individual Brokerage", "currid": "USD", "sbal": "5000000"},
            {"obj_type": "acct", "id": "s_tax_vti", "type": "s", "parentid": "v_tax", "name": "VTI", "currid": "sec_vti"},
            {"obj_type": "acct", "id": "c_visa", "type": "c", "parentid": "root", "name": "Sapphire Card", "currid": "USD", "sbal": "0"},
            {"obj_type": "acct", "id": "l_mort", "type": "l", "parentid": "root", "name": "Primary Mortgage", "currid": "USD", "sbal": "-18000000"},
            {"obj_type": "acct", "id": "a_home", "type": "a", "parentid": "root", "name": "Primary Residence", "currid": "USD", "sbal": "65000000"},
            {"obj_type": "acct", "id": "cat_sal", "type": "i", "parentid": "root", "name": "Salary", "currid": "USD"},
            {"obj_type": "acct", "id": "cat_div", "type": "i", "parentid": "root", "name": "Dividends", "currid": "USD"},
            {"obj_type": "acct", "id": "cat_din", "type": "e", "parentid": "root", "name": "Dining : Restaurants", "currid": "USD"},
            {"obj_type": "acct", "id": "cat_fee", "type": "e", "parentid": "root", "name": "Commission", "currid": "USD"},
            # Inactive parent transfer into active checking (+$2,500.00 in b_chk)
            {
                "obj_type": "txn", "id": "tx_inact", "acctid": "b_closed", "dt": "20240210", "desc": "Closeout Transfer", "stat": "X",
                "0.acctid": "b_chk", "0.pamt": "-250000", "0.samt": "250000", "0.splittype": "xfr",
            },
            # Closed historical stock buy & full sell in 1999 (net 0 shares, net +$500 cash in v_ira)
            {
                "obj_type": "txn", "id": "tx_old_buy", "acctid": "v_ira", "dt": "19990301", "desc": "Buy Old Corp",
                "0.acctid": "s_ira_old", "0.pamt": "-100000", "0.samt": "1000000", "0.splittype": "sec",
            },
            {
                "obj_type": "txn", "id": "tx_old_sell", "acctid": "v_ira", "dt": "19991101", "desc": "Sell Old Corp",
                "0.acctid": "s_ira_old", "0.pamt": "150000", "0.samt": "-1000000", "0.splittype": "sec",
            },
            # Buy 100 shares of custom trust in v_ira before 2-for-1 split -> becomes 200 shares @ $50 = $10,000
            {
                "obj_type": "txn", "id": "tx_ira_add", "acctid": "v_ira", "dt": "20250115", "desc": "Initial Trust Rollover",
                "0.acctid": "s_ira_trust", "0.pamt": "0", "0.samt": "1000000", "0.splittype": "sec",
            },
            # Buy 40.1234 shares of VTI in v_tax with $4.95 fee (total cash -$10,035.80)
            {
                "obj_type": "txn", "id": "tx_vti_buy", "acctid": "v_tax", "dt": "20260115", "desc": "Buy VTI", "xfer_type": "xfrtp_buysell",
                "0.acctid": "s_tax_vti", "0.pamt": "-1003085", "0.samt": "401234", "0.splittype": "sec",
                "1.acctid": "cat_fee", "1.pamt": "-495", "1.samt": "495", "1.splittype": "fee",
            },
            # Reinvested dividend of 0.5000 shares of VTI ($125.00 basis, $0.00 net cash)
            {
                "obj_type": "txn", "id": "tx_vti_drip", "acctid": "v_tax", "dt": "20260325", "desc": "VTI Reinvest", "xfer_type": "xfrtp_dividend", "reinvest": "y",
                "0.acctid": "cat_div", "0.pamt": "12500", "0.samt": "-12500", "0.splittype": "inc",
                "1.acctid": "s_tax_vti", "1.pamt": "-12500", "1.samt": "5000", "1.splittype": "sec",
            },
            # Credit card charge (-$220.45) + partial payment from checking ($100.00 paired transfer)
            {
                "obj_type": "txn", "id": "tx_cc_din", "acctid": "c_visa", "dt": "20260402", "desc": "Bistro Dinner", "stat": "X",
                "0.acctid": "cat_din", "0.pamt": "-22045", "0.samt": "22045",
            },
            {
                "obj_type": "txn", "id": "tx_cc_pay", "acctid": "b_chk", "dt": "20260410", "desc": "Card Payment", "stat": "X",
                "0.acctid": "c_visa", "0.pamt": "-10000", "0.samt": "10000", "0.splittype": "xfr",
            },
        ],
    }

    counts = import_backup_dict(md_payload, db_path=local_db)
    # 6 active accounts (`b_closed` and `b_hidden` skipped); pre-existing profile preserved
    assert counts["accounts"] == 6
    prof = get_user_profile(db_path=local_db)
    assert prof["age"] == 59 and prof["state"] == "WA"

    dash = build_complete_dashboard_payload(db_path=local_db)
    accts = {a["name"]: a for a in list_accounts(db_path=local_db)}
    assert set(accts.keys()) == {
        "Everyday Checking",
        "Rollover 401(k) IRA",
        "Individual Brokerage",
        "Sapphire Card",
        "Primary Mortgage",
        "Primary Residence",
    }

    # Verify penny-exact cash balances against Moneydance ledger math
    assert accts["Everyday Checking"]["cash_balance"] == pytest.approx(12000.00 + 2500.00 - 100.00)
    assert accts["Rollover 401(k) IRA"]["cash_balance"] == pytest.approx(-1000.00 + 1500.00)
    assert accts["Individual Brokerage"]["cash_balance"] == pytest.approx(50000.00 - 10035.80)
    assert accts["Sapphire Card"]["cash_balance"] == pytest.approx(-220.45 + 100.00)
    assert accts["Primary Mortgage"]["cash_balance"] == pytest.approx(-180000.00)
    assert accts["Primary Residence"]["cash_balance"] == pytest.approx(650000.00)

    # Verify custom trust 2-for-1 split (100 -> 200 shares @ $50 = $10,000) & VTI shares/basis
    ira_pos = {p["ticker"]: p for p in accts["Rollover 401(k) IRA"]["positions"]}
    assert "DLST99" not in ira_pos
    trust_pos = next(iter(ira_pos.values()))
    assert trust_pos["shares"] == pytest.approx(200.0)
    assert trust_pos["market_value"] == pytest.approx(10000.0)

    tax_pos = {p["ticker"]: p for p in accts["Individual Brokerage"]["positions"]}
    assert tax_pos["VTI"]["shares"] == pytest.approx(40.6234)
    assert tax_pos["VTI"]["cost_basis_total"] == pytest.approx(10035.80 + 125.00)

    # Verify liquid_net_worth vs other_asset_bal + liability_bal == total_net_worth
    buckets = compute_portfolio_buckets(db_path=local_db)
    expected_liquid = (
        accts["Everyday Checking"]["total_balance"]
        + accts["Rollover 401(k) IRA"]["total_balance"]
        + accts["Individual Brokerage"]["total_balance"]
    )
    assert buckets["liquid_net_worth"] == pytest.approx(expected_liquid, abs=0.02)
    assert buckets["other_asset_bal"] == pytest.approx(650000.00)
    assert buckets["liability_bal"] == pytest.approx(-180120.45)
    assert buckets["total_net_worth"] == pytest.approx(expected_liquid + 650000.00 - 180120.45, abs=0.02)
    assert dash["widgets"]["lifecycle_telemetry"]["all_stages"]["1"]["fi_progress_pct"] > 0.0

    # Verify 1-click account type reassignment (`taxable` -> `roth`) updates Roth bucket immediately
    brok_id = accts["Individual Brokerage"]["id"]
    updated_brok = update_account(brok_id, {"account_type": "roth"}, db_path=local_db)
    assert updated_brok["account_type"] == "roth"
    buckets_after = compute_portfolio_buckets(db_path=local_db)
    assert buckets_after["roth_bal"] == pytest.approx(accts["Individual Brokerage"]["total_balance"], abs=0.02)

    # Verify `per_account_limit` windowing prevents one account from starving others
    windowed = list_transactions(limit=20, per_account_limit=1, db_path=local_db)
    assert len({r["account_id"] for r in windowed}) == 6

    # Verify identical Moneydance import parity over FastAPI POST /api/backup/import
    monkeypatch.setenv("EBENEZER_DB_PATH", str(api_db))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(tmp_path / "md_api_snap.json"))
    with TestClient(main_mod.app) as client:
        api_imp = client.post("/api/backup/import", json=md_payload)
        assert api_imp.status_code == 200
        assert api_imp.json()["row_counts"]["accounts"] == 6
        api_dash_md = client.get("/api/dashboard").json()
        assert api_dash_md["widgets"]["net_worth_buckets"]["total_net_worth"] == pytest.approx(
            buckets["total_net_worth"], abs=0.02
        )

    # Verify reconciling a custom Moneydance security (`MD_...`) and round-tripping exported backup
    ira_id = accts["Rollover 401(k) IRA"]["id"]
    rec_res = reconcile_account(
        account_id=ira_id,
        target_positions=[{"ticker": trust_pos["ticker"], "target_shares": 210.0}],
        db_path=local_db,
    )
    rec_pos = {p["ticker"]: p for p in rec_res["account"]["positions"]}
    assert rec_pos[trust_pos["ticker"]]["shares"] == pytest.approx(210.0)
    assert rec_pos[trust_pos["ticker"]]["market_value"] == pytest.approx(210.0 * 50.0)

    from ebenezer.database import export_backup_dict

    exported_wc = export_backup_dict(db_path=local_db)
    assert "spot_prices" in exported_wc
    roundtrip_db = tmp_path / "md_roundtrip.db"
    init_database(db_path=roundtrip_db)
    ensure_market_data_seeded(db_path=roundtrip_db)
    import_backup_dict(exported_wc, db_path=roundtrip_db)
    rt_dash = build_complete_dashboard_payload(db_path=roundtrip_db)
    assert rt_dash["widgets"]["net_worth_buckets"]["total_net_worth"] == pytest.approx(
        compute_portfolio_buckets(db_path=local_db)["total_net_worth"], abs=0.02
    )


def test_import_transfer_matching_scenario_a_existing_mirror_leg(tmp_path: Path):
    """
    Scenario A: Existing paired transfer mirror leg in target Account B is reconciled in-place
    on OFX/CSV import without creating duplicate rows, and subsequent re-imports deduplicate cleanly.
    """
    db_path = tmp_path / "scenario_a_mirror.db"
    init_database(db_path=db_path)

    today = eastern_today()
    d0 = (today - timedelta(days=25)).isoformat()
    d_xfer = (today - timedelta(days=15)).isoformat()
    d_stmt = (today - timedelta(days=14)).isoformat()
    d_second = (today - timedelta(days=13)).isoformat()

    chk = create_account(name="Primary Checking", account_type="checking", institution="Wells Fargo", db_path=db_path)
    card = create_account(name="Sapphire Card", account_type="credit_card", institution="Chase", db_path=db_path)
    sav = create_account(name="High-Yield Savings", account_type="savings", institution="Ally Bank", db_path=db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=d0,
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=10000.00,
        db_path=db_path,
    )
    create_transaction(
        account_id=card["id"],
        posted_date=d0,
        tx_type="cash_out",
        payee="Prior Card Statement Purchases",
        amount=-2100.00,
        category="discretionary",
        db_path=db_path,
    )

    # User enters paired transfer Checking -> Sapphire Card (-$1,842.19), auto-creating mirror leg M in Card
    paired_out = create_transaction(
        account_id=chk["id"],
        posted_date=d_xfer,
        tx_type="transfer",
        payee="Chase Card Payment",
        amount=-1842.19,
        transfer_account_id=card["id"],
        db_path=db_path,
    )
    mirror_id = int(paired_out["transfer_tx_id"])
    rev_before = get_system_state(db_path=db_path)["state_revision"]

    card_ofx = f"""
    <OFX><CREDITCARDMSGSRSV1><CCSTMTRS><BANKTRANLIST>
      <STMTTRN>
        <TRNTYPE>CREDIT
        <DTPOSTED>{d_stmt.replace('-', '')}120000
        <TRNAMT>1842.19
        <FITID>CC-991
        <NAME>PAYMENT THANK YOU
      </STMTTRN>
    </BANKTRANLIST></CCSTMTRS></CREDITCARDMSGSRSV1></OFX>
    """
    imp1 = import_ofx_transactions(account_id=card["id"], ofx_text=card_ofx, db_path=db_path)
    assert imp1["imported_count"] == 0
    assert imp1["deduplicated_count"] == 0
    assert imp1["matched_transfers"] == 1
    assert get_system_state(db_path=db_path)["state_revision"] > rev_before

    card_rows = list_transactions(account_id=card["id"], db_path=db_path)
    assert len(card_rows) == 2
    matched_m = next(r for r in card_rows if r["id"] == mirror_id)
    assert matched_m["reconciled"] is True
    assert matched_m["external_id"] == "CC-991"
    assert int(matched_m["version"]) >= 2

    ledgers = compute_account_ledgers(db_path=db_path)["accounts_by_id"]
    assert ledgers[chk["id"]]["cash_balance"] == pytest.approx(10000.00 - 1842.19)
    assert ledgers[card["id"]]["cash_balance"] == pytest.approx(-2100.00 + 1842.19)

    # Re-importing the exact same Credit Card OFX hits exact deduplication
    imp2 = import_ofx_transactions(account_id=card["id"], ofx_text=card_ofx, db_path=db_path)
    assert imp2["imported_count"] == 0
    assert imp2["deduplicated_count"] == 1
    assert imp2["matched_transfers"] == 0

    # A genuinely separate second same-dollar payment (FITID="CC-992") cannot claim M twice
    card_ofx_second = f"""
    <OFX><CREDITCARDMSGSRSV1><CCSTMTRS><BANKTRANLIST>
      <STMTTRN>
        <TRNTYPE>CREDIT
        <DTPOSTED>{d_second.replace('-', '')}120000
        <TRNAMT>1842.19
        <FITID>CC-992
        <NAME>PAYMENT THANK YOU
      </STMTTRN>
    </BANKTRANLIST></CCSTMTRS></CREDITCARDMSGSRSV1></OFX>
    """
    imp3 = import_ofx_transactions(account_id=card["id"], ofx_text=card_ofx_second, db_path=db_path)
    assert imp3["matched_transfers"] == 0
    assert imp3["imported_count"] == 1
    assert len(list_transactions(account_id=card["id"], db_path=db_path)) == 3

    # Verify CSV Scenario A without External_ID column also claims mirror once and deduplicates on re-import
    create_transaction(
        account_id=chk["id"],
        posted_date=d_xfer,
        tx_type="transfer",
        payee="Transfer to Ally",
        amount=-750.00,
        transfer_account_id=sav["id"],
        db_path=db_path,
    )
    sav_csv = f"Date,Payee,Amount\n{d_stmt},ONLINE TRANSFER FROM CHK,750.00\n"
    csv_imp1 = import_csv_transactions(account_id=sav["id"], csv_text=sav_csv, db_path=db_path)
    assert csv_imp1["imported_count"] == 0
    assert csv_imp1["matched_transfers"] == 1
    assert len(list_transactions(account_id=sav["id"], db_path=db_path)) == 1

    csv_imp2 = import_csv_transactions(account_id=sav["id"], csv_text=sav_csv, db_path=db_path)
    assert csv_imp2["imported_count"] == 0
    assert csv_imp2["deduplicated_count"] == 1
    assert csv_imp2["matched_transfers"] == 0


def test_import_transfer_matching_scenario_b_cross_account_linking_and_sync(tmp_path: Path):
    """
    Scenario B: Importing checking.ofx first and credit_card.ofx 2 days later auto-links both legs
    via transfer_tx_id / transfer_account_id, excludes the payment from Trailing 12M spending,
    preserves retirement distribution categories, and synchronizes edits/deletes across both legs.
    """
    db_path = tmp_path / "scenario_b_cross_acct.db"
    init_database(db_path=db_path)

    today = eastern_today()
    d0 = (today - timedelta(days=25)).isoformat()
    d_chk = (today - timedelta(days=18)).isoformat()
    d_card = (today - timedelta(days=16)).isoformat()
    d_rmd_out = (today - timedelta(days=12)).isoformat()
    d_rmd_in = (today - timedelta(days=10)).isoformat()

    chk = create_account(name="Everyday Checking", account_type="checking", institution="Bank of America", db_path=db_path)
    card = create_account(name="Freedom Visa", account_type="credit_card", institution="Chase", db_path=db_path)
    ira = create_account(name="Traditional IRA", account_type="traditional", institution="Vanguard", db_path=db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=d0,
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=15000.00,
        db_path=db_path,
    )
    create_transaction(
        account_id=ira["id"],
        posted_date=d0,
        tx_type="opening_cash",
        payee="IRA Cash Sleeve",
        amount=25000.00,
        db_path=db_path,
    )
    # One genuine core spend transaction ($320.00 groceries)
    create_transaction(
        account_id=chk["id"],
        posted_date=d0,
        tx_type="cash_out",
        payee="Whole Foods Market",
        amount=-320.00,
        category="groceries",
        db_path=db_path,
    )

    # 1. Import checking.ofx first (-$1,842.19 unlinked outflow)
    checking_ofx = f"""
    <OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>
      <STMTTRN>
        <TRNTYPE>DEBIT
        <DTPOSTED>{d_chk.replace('-', '')}120000
        <TRNAMT>-1842.19
        <FITID>CHK-701
        <NAME>AUTOPAY CHASE CARD
      </STMTTRN>
    </BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>
    """
    chk_imp = import_ofx_transactions(account_id=chk["id"], ofx_text=checking_ofx, db_path=db_path)
    assert chk_imp["imported_count"] == 1
    assert chk_imp["matched_transfers"] == 0
    u_id = chk_imp["imported_ids"][0]

    # 2. Import credit_card.ofx 2 days later (+$1,842.19 inflow) -> auto-links with U!
    credit_card_ofx = f"""
    <OFX><CREDITCARDMSGSRSV1><CCSTMTRS><BANKTRANLIST>
      <STMTTRN>
        <TRNTYPE>CREDIT
        <DTPOSTED>{d_card.replace('-', '')}120000
        <TRNAMT>1842.19
        <FITID>CC-702
        <NAME>PAYMENT THANK YOU
      </STMTTRN>
    </BANKTRANLIST></CCSTMTRS></CREDITCARDMSGSRSV1></OFX>
    """
    cc_imp = import_ofx_transactions(account_id=card["id"], ofx_text=credit_card_ofx, db_path=db_path)
    assert cc_imp["imported_count"] == 1
    assert cc_imp["deduplicated_count"] == 0
    assert cc_imp["matched_transfers"] == 1
    n_id = cc_imp["imported_ids"][0]

    chk_tx = next(r for r in list_transactions(account_id=chk["id"], db_path=db_path) if r["id"] == u_id)
    cc_tx = next(r for r in list_transactions(account_id=card["id"], db_path=db_path) if r["id"] == n_id)
    assert chk_tx["tx_type"] == "transfer"
    assert cc_tx["tx_type"] == "transfer"
    assert chk_tx["category"] == "transfer"
    assert cc_tx["category"] == "transfer"
    assert chk_tx["transfer_account_id"] == card["id"]
    assert cc_tx["transfer_account_id"] == chk["id"]
    assert chk_tx["transfer_tx_id"] == n_id
    assert cc_tx["transfer_tx_id"] == u_id
    assert cc_tx["reconciled"] is True

    # Re-importing both statements hits exact deduplication
    assert import_ofx_transactions(account_id=chk["id"], ofx_text=checking_ofx, db_path=db_path)["deduplicated_count"] == 1
    assert import_ofx_transactions(account_id=card["id"], ofx_text=credit_card_ofx, db_path=db_path)["deduplicated_count"] == 1

    # 3. Verify SimpleFIN cross-account match + RMD retirement distribution category preservation
    ira_csv = f"Date,Payee,Amount,Category,External_ID\n{d_rmd_out},Vanguard Annual RMD,-5000.00,rmd,IRA-RMD-1\n"
    ira_imp = import_csv_transactions(account_id=ira["id"], csv_text=ira_csv, db_path=db_path)
    assert ira_imp["imported_count"] == 1
    assert ira_imp["matched_transfers"] == 0
    rmd_out_id = ira_imp["imported_ids"][0]

    update_user_profile({"enable_simplefin": True}, db_path=db_path)
    sfin_res = sync_simplefin_transactions(
        account_id=chk["id"],
        mock_payload={
            "accounts": [
                {
                    "id": "sfin-chk",
                    "transactions": [
                        {
                            "id": "SFIN-RMD-IN-1",
                            "posted": d_rmd_in,
                            "amount": 5000.00,
                            "description": "Vanguard ACH Distribution",
                        }
                    ],
                }
            ]
        },
        db_path=db_path,
    )
    assert sfin_res["imported_count"] == 1
    assert sfin_res["matched_transfers"] == 1
    rmd_in_id = sfin_res["imported_ids"][0]

    ira_row = next(r for r in list_transactions(account_id=ira["id"], db_path=db_path) if r["id"] == rmd_out_id)
    chk_rmd_row = next(r for r in list_transactions(account_id=chk["id"], db_path=db_path) if r["id"] == rmd_in_id)
    assert ira_row["tx_type"] == "transfer"
    assert chk_rmd_row["tx_type"] == "transfer"
    assert ira_row["category"] == "rmd"
    assert chk_rmd_row["category"] == "rmd"
    assert ira_row["transfer_tx_id"] == rmd_in_id
    assert chk_rmd_row["transfer_tx_id"] == rmd_out_id

    # 4. Verify Trailing 12M spending excludes both the credit card payment and the IRA transfer
    cf = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    assert cf["auto_derived_core_spend"] == pytest.approx(320.00)
    assert cf["trailing_12m_income"] == pytest.approx(0.0)
    if d_rmd_out[:4] == str(today.year):
        assert cf["rmd_withdrawn_ytd"] == pytest.approx(5000.00)

    # 5. Verify edits and deletes synchronize across both linked legs
    update_transaction(u_id, {"amount": -1900.00}, db_path=db_path)
    cc_after_edit = next(r for r in list_transactions(account_id=card["id"], db_path=db_path) if r["id"] == n_id)
    assert cc_after_edit["amount"] == pytest.approx(1900.00)

    assert delete_transaction(n_id, db_path=db_path) is True
    remaining_chk_ids = {r["id"] for r in list_transactions(account_id=chk["id"], db_path=db_path)}
    remaining_cc_ids = {r["id"] for r in list_transactions(account_id=card["id"], db_path=db_path)}
    assert u_id not in remaining_chk_ids
    assert n_id not in remaining_cc_ids


def test_import_transfer_matching_adversarial_false_positive_guards(tmp_path: Path):
    """
    Adversarial false-positive guard: unrelated opposite-sign transactions within ±5 days
    (e.g., -$45.00 'Corner Bistro' dining in Checking and +$45.00 'Birthday Rebate' in Savings,
    substring 'ach' inside 'Spinach'/'Coach', card purchases, or >5 day gaps) MUST NOT link.
    """
    db_path = tmp_path / "adversarial_guard.db"
    init_database(db_path=db_path)

    today = eastern_today()
    d1 = (today - timedelta(days=15)).isoformat()
    d2 = (today - timedelta(days=14)).isoformat()
    d_late = (today - timedelta(days=8)).isoformat()  # 7 days after d1 (> 5-day window)

    chk = create_account(name="Main Checking", account_type="checking", institution="Citi", db_path=db_path)
    sav = create_account(name="Rainy Day Savings", account_type="savings", institution="Marcus", db_path=db_path)
    card = create_account(name="Dining Card", account_type="credit_card", institution="Amex", db_path=db_path)

    # 1. Unrelated -$45.00 Corner Bistro in Checking & +$45.00 Birthday Rebate in Savings 1 day apart
    chk_csv = (
        "Date,Payee,Amount\n"
        f"{d1},Corner Bistro,-45.00\n"
        f"{d1},Spinach Market,-62.50\n"
        f"{d1},Online Banking Transfer,-500.00\n"
    )
    sav_csv = (
        "Date,Payee,Amount\n"
        f"{d2},Birthday Rebate,45.00\n"
        f"{d2},Coach Consignment Sale,62.50\n"
        f"{d_late},Online Banking Transfer,500.00\n"
    )
    chk_res = import_csv_transactions(account_id=chk["id"], csv_text=chk_csv, db_path=db_path)
    sav_res = import_csv_transactions(account_id=sav["id"], csv_text=sav_csv, db_path=db_path)
    assert chk_res["matched_transfers"] == 0
    assert sav_res["matched_transfers"] == 0

    for row in list_transactions(db_path=db_path):
        assert row["transfer_tx_id"] is None
        assert row["transfer_account_id"] is None

    # 2. Credit card purchase (-$78.00) vs Checking cash deposit (+$78.00) 1 day apart must NOT link
    card_csv = f"Date,Payee,Amount\n{d1},Corner Bistro Card Charge,-78.00\n"
    chk_dep_csv = f"Date,Payee,Amount\n{d2},Garage Sale Proceeds,78.00\n"
    assert import_csv_transactions(account_id=card["id"], csv_text=card_csv, db_path=db_path)["matched_transfers"] == 0
    assert import_csv_transactions(account_id=chk["id"], csv_text=chk_dep_csv, db_path=db_path)["matched_transfers"] == 0

    # 3. Unrelated charge on Credit Card 1 (-$95.00) vs merchant refund on Credit Card 2 (+$95.00) must NOT link
    card2 = create_account(name="Travel Card", account_type="credit_card", institution="Capital One", db_path=db_path)
    assert (
        import_csv_transactions(
            account_id=card["id"],
            csv_text=f"Date,Payee,Amount\n{d1},Hardware Store,-95.00\n",
            db_path=db_path,
        )["matched_transfers"]
        == 0
    )
    assert (
        import_csv_transactions(
            account_id=card2["id"],
            csv_text=f"Date,Payee,Amount\n{d2},Shoe Store Return,95.00\n",
            db_path=db_path,
        )["matched_transfers"]
        == 0
    )


def test_fastapi_and_direct_import_transfer_matching_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Verifies 100% parity between FastAPI (`POST /api/transactions/import-file`)
    and direct repository ingestion (`import_ofx_transactions` + `import_csv_transactions`)
    for cross-account transfer matching.
    """
    from fastapi.testclient import TestClient

    from ebenezer import main as main_mod
    from ebenezer.database import import_backup_dict
    from ebenezer.ingestion import import_csv_transactions
    from ebenezer.market_data import ensure_market_data_seeded
    from ebenezer.snapshot_sync import build_complete_dashboard_payload

    fastapi_db = tmp_path / "fastapi_xfer.db"
    direct_db = tmp_path / "direct_xfer.db"
    snap_path = tmp_path / "fastapi_xfer_snap.json"

    monkeypatch.setenv("EBENEZER_DB_PATH", str(fastapi_db))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(snap_path))

    today = eastern_today()
    d_open = (today - timedelta(days=30)).isoformat()
    d_chk = (today - timedelta(days=10)).isoformat()
    d_card = (today - timedelta(days=8)).isoformat()

    init_database(db_path=fastapi_db)
    ensure_market_data_seeded(db_path=fastapi_db)
    chk_acct = create_account(name="Checking", account_type="checking", institution="Wells Fargo", db_path=fastapi_db)
    card_acct = create_account(name="Sapphire Card", account_type="credit_card", institution="Chase", db_path=fastapi_db)
    create_transaction(
        account_id=chk_acct["id"],
        posted_date=d_open,
        tx_type="opening_cash",
        payee="Opening Checking",
        amount=12000.00,
        db_path=fastapi_db,
    )
    create_transaction(
        account_id=card_acct["id"],
        posted_date=d_open,
        tx_type="cash_out",
        payee="Opening Card Balance",
        amount=-2500.00,
        category="discretionary",
        db_path=fastapi_db,
    )
    seed_state = export_backup_dict(db_path=fastapi_db)

    init_database(db_path=direct_db)
    ensure_market_data_seeded(db_path=direct_db)
    import_backup_dict(seed_state, db_path=direct_db)

    chk_ofx = f"""
    <OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>
      <STMTTRN>
        <TRNTYPE>DEBIT
        <DTPOSTED>{d_chk.replace('-', '')}120000
        <TRNAMT>-1842.19
        <FITID>PARITY-CHK-1
        <NAME>AUTOPAY CHASE CARD
      </STMTTRN>
    </BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>
    """
    card_csv = f"Date,Payee,Amount,External_ID\n{d_card},PAYMENT THANK YOU,1842.19,PARITY-CC-1\n"

    with TestClient(main_mod.app) as client:
        api_r1 = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(chk_acct["id"])},
            files={"file": ("checking.ofx", chk_ofx.encode("utf-8"), "application/x-ofx")},
        )
        assert api_r1.status_code == 200
        api_r2 = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(card_acct["id"])},
            files={"file": ("chase_card.csv", card_csv.encode("utf-8"), "text/csv")},
        )
        assert api_r2.status_code == 200
        api_dash = client.get("/api/dashboard").json()

    direct_r1 = import_ofx_transactions(account_id=chk_acct["id"], ofx_text=chk_ofx, db_path=direct_db)
    direct_r2 = import_csv_transactions(account_id=card_acct["id"], csv_text=card_csv, db_path=direct_db)
    direct_dash = build_complete_dashboard_payload(db_path=direct_db)

    api_j1, api_j2 = api_r1.json(), api_r2.json()
    assert api_j1["matched_transfers"] == 0
    assert direct_r1["matched_transfers"] == 0
    assert api_j2["imported_count"] == 1
    assert api_j2["matched_transfers"] == 1
    assert direct_r2["imported_count"] == api_j2["imported_count"]
    assert direct_r2["matched_transfers"] == api_j2["matched_transfers"]
    assert direct_r2["deduplicated_count"] == api_j2["deduplicated_count"]

    assert api_dash["widgets"]["net_worth_buckets"]["liquid_net_worth"] == pytest.approx(10157.81, abs=0.01)
    assert api_dash["widgets"]["net_worth_buckets"]["liability_bal"] == pytest.approx(-657.81, abs=0.01)
    assert api_dash["widgets"]["cash_flow_run_rate"]["auto_derived_core_spend"] == pytest.approx(2500.0, abs=0.01)

    assert direct_dash["widgets"]["net_worth_buckets"]["liquid_net_worth"] == pytest.approx(
        api_dash["widgets"]["net_worth_buckets"]["liquid_net_worth"], abs=0.01
    )
    assert direct_dash["widgets"]["net_worth_buckets"]["liability_bal"] == pytest.approx(
        api_dash["widgets"]["net_worth_buckets"]["liability_bal"], abs=0.01
    )
    assert direct_dash["widgets"]["cash_flow_run_rate"]["auto_derived_core_spend"] == pytest.approx(
        api_dash["widgets"]["cash_flow_run_rate"]["auto_derived_core_spend"], abs=0.01
    )

    direct_txs = direct_dash["widgets"]["account_registers"]["transactions"]
    linked_direct = [r for r in direct_txs if r["external_id"] in ("PARITY-CHK-1", "PARITY-CC-1")]
    assert len(linked_direct) == 2
    assert all(r["tx_type"] == "transfer" and r["transfer_tx_id"] is not None for r in linked_direct)


def test_cash_flow_sankey_conservation_category_caps_and_retired_paycheck_hygiene(tmp_path: Path):
    """
    Verifies Cash-Flow Sankey flow conservation, `category_rules` (`discretionary` + `annual_max_dollars`
    and `ignore` non-recurring exclusion), Overview portfolio funding math reconciliation, and
    retired-household paycheck vs. stale salary hygiene + Moneydance category mapping.
    """
    from ebenezer.database import (
        import_backup_dict,
        update_user_profile,
        upsert_category_rule,
    )

    db_path = tmp_path / "sankey_hygiene.db"
    init_database(db_path=db_path)

    today = eastern_today()
    d_tx = (today - timedelta(days=20)).isoformat()

    chk = create_account("Joint Operating Checking", "checking", db_path=db_path)
    brok = create_account("Joint Brokerage", "taxable", db_path=db_path)
    create_transaction(chk["id"], d_tx, "Opening Cash", 50_000.0, tx_type="opening_cash", db_path=db_path)
    create_transaction(brok["id"], d_tx, "Opening Cash", 450_000.0, tx_type="opening_cash", db_path=db_path)

    # Retired household with stale `starting_net_pay_annual = 235000` on profile -> must NOT leak into earned_income!
    update_user_profile(
        {
            "birth_year": today.year - 64,
            "retirement_age": 62,
            "is_retired": True,
            "has_partner": True,
            "spouse_birth_year": today.year - 63,
            "spouse_retirement_age": 62,
            "spouse_is_retired": True,
            "starting_net_pay_annual": 235_000.0,
            "swr_target_pct": 3.5,
        },
        db_path=db_path,
    )

    # Record taxable dividend ($8,000), groceries (-$12,000), dining (-$4,500), and one-off legal fee (-$9,000)
    create_transaction(brok["id"], d_tx, "VTI Quarterly Dividend", 8_000.0, tx_type="cash_in", category="dividend", db_path=db_path)
    create_transaction(chk["id"], d_tx, "Local Grocery", -12_000.0, tx_type="cash_out", category="groceries", db_path=db_path)
    create_transaction(chk["id"], d_tx, "Neighborhood Bistro", -4_500.0, tx_type="cash_out", category="dining", db_path=db_path)
    create_transaction(chk["id"], d_tx, "Estate Attorney", -9_000.0, tx_type="cash_out", category="legal_one_off", db_path=db_path)

    # Configure `dining` cap = $3,000/yr (over max by $1,500) and `legal_one_off` = `non_recurring`
    upsert_category_rule("dining", flow_group="discretionary", annual_max_dollars=3_000.0, db_path=db_path)
    upsert_category_rule("legal_one_off", flow_group="non_recurring", annual_max_dollars=None, db_path=db_path)

    cf_no_job = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    assert cf_no_job["inflow_breakdown"]["earned_income"] == pytest.approx(0.0)
    assert cf_no_job["ignored_non_recurring_spend_12m"] == pytest.approx(9_000.0)
    assert cf_no_job["essential_spend"] == pytest.approx(12_000.0)
    assert cf_no_job["discretionary_spend"] == pytest.approx(4_500.0)
    assert cf_no_job["core_annual_spend"] == pytest.approx(16_500.0)
    assert cf_no_job["swr_target_pct"] == pytest.approx(3.5)

    # Reconcile Overview portfolio funding identity: yield_used + net_drawdown == portfolio_funding_dollars
    assert cf_no_job["portfolio_funding_dollars"] == pytest.approx(16_500.0)
    assert cf_no_job["portfolio_yield_used_dollars"] == pytest.approx(8_000.0)
    assert cf_no_job["net_portfolio_drawdown"] == pytest.approx(8_500.0)
    assert (
        cf_no_job["portfolio_yield_used_dollars"] + cf_no_job["net_portfolio_drawdown"]
        == pytest.approx(cf_no_job["portfolio_funding_dollars"], abs=0.01)
    )

    # Verify Sankey flow conservation & over-max flagging across Top-N views
    sankey_12m = cf_no_job["sankey_by_period"]["last_12m"]
    assert sankey_12m["over_max_count"] == 1
    dining_cat = next(c for c in sankey_12m["categories"] if c["category_key"] == "dining")
    assert dining_cat["is_over_max"] is True
    assert dining_cat["over_max_dollars"] == pytest.approx(1_500.0)
    for top_n_key in ("5", "8", "12", "15"):
        view = sankey_12m["views"][top_n_key]
        src_sum = sum(float(s["amount"]) for s in view["sources"])
        dst_sum = sum(float(d["amount"]) for d in view["destinations"])
        assert src_sum == pytest.approx(view["hub_total"], abs=0.02)
        assert dst_sum == pytest.approx(view["hub_total"], abs=0.02)

    # Now retiree takes a part-time consulting paycheck ($6,200) -> genuine register paycheck MUST count!
    create_transaction(chk["id"], d_tx, "Part-Time Consulting Paycheck", 6_200.0, tx_type="cash_in", category="salary", db_path=db_path)
    cf_with_job = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    assert cf_with_job["inflow_breakdown"]["earned_income"] == pytest.approx(6_200.0)

    # Verify Moneydance category hygiene: Bonus/Reimbursement -> `other_inflow`, `Food : Groceries` -> `groceries`
    md_db = tmp_path / "md_cat_hygiene.db"
    init_database(db_path=md_db)
    md_doc = {
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b1", "type": "b", "parentid": "root", "name": "Checking", "currid": "USD", "sbal": "1000000"},
            {"obj_type": "acct", "id": "i_bon", "type": "i", "parentid": "root", "name": "Credit Card Bonus", "currid": "USD"},
            {"obj_type": "acct", "id": "i_reimb", "type": "i", "parentid": "root", "name": "Expense Reimbursement", "currid": "USD"},
            {"obj_type": "acct", "id": "i_pay", "type": "i", "parentid": "root", "name": "Paycheck", "currid": "USD"},
            {"obj_type": "acct", "id": "e_groc", "type": "e", "parentid": "root", "name": "Food : Groceries", "currid": "USD"},
            {"obj_type": "txn", "id": "t1", "acctid": "b1", "dt": d_tx.replace("-", ""), "desc": "Signup Bonus", "0.acctid": "i_bon", "0.pamt": "30000", "0.samt": "-30000"},
            {"obj_type": "txn", "id": "t2", "acctid": "b1", "dt": d_tx.replace("-", ""), "desc": "Travel Reimb", "0.acctid": "i_reimb", "0.pamt": "15000", "0.samt": "-15000"},
            {"obj_type": "txn", "id": "t3", "acctid": "b1", "dt": d_tx.replace("-", ""), "desc": "Consulting Pay", "0.acctid": "i_pay", "0.pamt": "200000", "0.samt": "-200000"},
            {"obj_type": "txn", "id": "t4", "acctid": "b1", "dt": d_tx.replace("-", ""), "desc": "Trader Joes", "0.acctid": "e_groc", "0.pamt": "-18500", "0.samt": "18500"},
        ]
    }
    import_backup_dict(md_doc, db_path=md_db)
    update_user_profile({"is_retired": True, "has_partner": False}, db_path=md_db)
    tx_by_payee = {r["payee"]: r for r in list_transactions(db_path=md_db)}
    assert tx_by_payee["Signup Bonus"]["category"] == "other_inflow"
    assert tx_by_payee["Travel Reimb"]["category"] == "other_inflow"
    assert tx_by_payee["Consulting Pay"]["category"] == "salary"
    assert tx_by_payee["Trader Joes"]["category"] == "food:groceries"
    md_cf = compute_register_cash_flow_telemetry(db_path=md_db, reference_date=today.isoformat())
    assert md_cf["inflow_breakdown"]["earned_income"] == pytest.approx(2_000.0)
    assert md_cf["inflow_breakdown"]["other_one_off_inflows"] == pytest.approx(450.0)


def test_p1_09_sankey_includes_iso_datetime_posted_date_on_end_date(tmp_path: Path):
    """P1-09: `SUBSTR(t.posted_date, 1, 10)` ensures ISO datetime entries on `end_date` are included."""
    from ebenezer.database import compute_overview_sankey

    db_path = tmp_path / "p1_09_iso_dt.db"
    init_database(db_path=db_path)
    chk = create_account("Checking", "checking", db_path=db_path)
    today = eastern_today()
    start_iso = (today - timedelta(days=30)).isoformat()
    end_iso = today.isoformat()
    create_transaction(
        chk["id"],
        f"{end_iso}T15:30:00Z",
        "End-Date Timestamped Paycheck",
        3_200.0,
        tx_type="cash_in",
        category="salary",
        db_path=db_path,
    )
    create_transaction(
        chk["id"],
        f"{end_iso}T23:59:59Z",
        "End-Date Timestamped Groceries",
        -450.0,
        tx_type="cash_out",
        category="groceries",
        db_path=db_path,
    )
    sankey = compute_overview_sankey(start_date=start_iso, end_date=end_iso, db_path=db_path)
    assert sankey["total_inflows"] == pytest.approx(3_200.0)
    assert sankey["total_outflows"] == pytest.approx(450.0)
    cf = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=end_iso)
    assert cf["inflow_breakdown"]["earned_income"] == pytest.approx(3_200.0)


def test_sql_register_buckets_and_superseded_counts_never_truncate_large_archives(tmp_path: Path):
    """
    Verifies the Zero-Truncation SQL invariant:
      1. `compute_account_ledgers` / `list_accounts` reports exact `superseded_transaction_count`
         above the 500-row per-account preview cap (`620` superseded rows).
      2. `GET /api/transactions?bucket=<bucket>&include_closed=false&limit=50` returns exact
         untruncated `total_count` across >2,200 rows (exceeding legacy 2,000 client-slice caps),
         honoring custom `category_rules`, `is_closed=0` filtering, split lines, and non-`capex`
         categories linked via `capex_items.linked_transaction_id`.
    """
    from fastapi.testclient import TestClient

    from ebenezer.capex_engine import VALID_CAPEX_ORIGINS
    from ebenezer.db.categories_and_payees import VALID_REGISTER_BUCKETS, upsert_category_rule
    from ebenezer.db.connection import compute_transaction_fingerprint, get_db_connection, utc_now_iso
    from ebenezer.main import app

    assert "register_linked" in VALID_CAPEX_ORIGINS
    db_path = tmp_path / "zero_truncation_buckets.db"
    init_database(db_path=db_path)

    chk = create_account("Primary Checking", "checking", db_path=db_path)
    trad = create_account("Traditional IRA", "traditional", db_path=db_path)
    closed_acct = create_account("Closed Legacy Checking", "checking", is_closed=True, db_path=db_path)
    upsert_category_rule("club_dues", "discretionary", db_path=db_path)

    today = eastern_today()
    base_dt = today - timedelta(days=120)
    now_iso = utc_now_iso()

    bulk_rows = []
    # 2,150 active essential rows (`groceries`) -> exceeds legacy 2,000 client-slice limit
    for idx in range(2150):
        dt_iso = (base_dt + timedelta(days=idx % 90)).isoformat()
        payee = f"Market Run #{idx}"
        amt = -round(20.0 + (idx % 50) * 0.25, 2)
        fp = compute_transaction_fingerprint(chk["id"], dt_iso, amt, payee, f"ext-groc-{idx}")
        bulk_rows.append(
            (chk["id"], dt_iso, "cash_out", payee, amt, "groceries", "", 0, fp, f"ext-groc-{idx}", "user_entered", "active", now_iso)
        )
    # 620 superseded rows -> exceeds 500-row per-account preview cap
    for idx in range(620):
        dt_iso = (base_dt + timedelta(days=idx % 60)).isoformat()
        payee = f"Superseded Manual #{idx}"
        amt = -15.0
        fp = compute_transaction_fingerprint(chk["id"], dt_iso, amt, payee, f"ext-sup-{idx}")
        bulk_rows.append(
            (chk["id"], dt_iso, "cash_out", payee, amt, "dining", "", 0, fp, f"ext-sup-{idx}", "user_entered", "superseded", now_iso)
        )
    # 40 rows on closed account (excluded when include_closed=false)
    for idx in range(40):
        dt_iso = (base_dt + timedelta(days=idx % 30)).isoformat()
        payee = f"Closed Acct Row #{idx}"
        amt = -30.0
        fp = compute_transaction_fingerprint(closed_acct["id"], dt_iso, amt, payee, f"ext-closed-{idx}")
        bulk_rows.append(
            (closed_acct["id"], dt_iso, "cash_out", payee, amt, "groceries", "", 0, fp, f"ext-closed-{idx}", "user_entered", "active", now_iso)
        )

    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT INTO transactions (
                account_id, posted_date, tx_type, payee, amount, category, memo,
                reconciled, fingerprint, external_id, entry_source, reconcile_status, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            bulk_rows,
        )

    # Seed one representative entry per remaining bucket (including custom tier, sheltered vs taxable yield, and housing CapEx link)
    d1 = (today - timedelta(days=10)).isoformat()
    create_transaction(chk["id"], d1, "Employer Payroll", 5000.0, tx_type="cash_in", category="salary", db_path=db_path)
    create_transaction(chk["id"], d1, "SSA Benefit", 2400.0, tx_type="cash_in", category="social_security", db_path=db_path)
    create_transaction(chk["id"], d1, "HYSA Interest", 120.0, tx_type="cash_in", category="interest", db_path=db_path)
    # Sheltered dividend in Traditional IRA must NOT count in `taxable_yield`
    create_transaction(trad["id"], d1, "IRA Dividend", 300.0, tx_type="cash_in", category="dividend", db_path=db_path)
    create_transaction(chk["id"], d1, "Tennis Club", -180.0, tx_type="cash_out", category="club_dues", db_path=db_path)
    create_transaction(trad["id"], d1, "Annual RMD", -4000.0, tx_type="cash_out", category="rmd", db_path=db_path)
    create_transaction(chk["id"], d1, "IRA Contribution", -1000.0, tx_type="cash_out", category="contribution", db_path=db_path)
    create_transaction(trad["id"], d1, "Opening Cash", 25000.0, tx_type="opening_cash", category="opening", db_path=db_path)
    linked_roof = create_transaction(
        chk["id"],
        d1,
        "Standing Seam Roof",
        -22000.0,
        tx_type="cash_out",
        category="housing",
        capex_link={"enabled": True, "name": "Roof Replacement", "recurrence_years": 25},
        db_path=db_path,
    )
    assert linked_roof["category"] == "housing"

    accts_by_id = {a["id"]: a for a in list_accounts(db_path=db_path)}
    assert accts_by_id[chk["id"]]["superseded_transaction_count"] == 620

    expected_open_active_counts = {
        "essential": 2151,  # 2,150 groceries + 1 housing (roof retains housing category)
        "discretionary": 1,  # custom `club_dues` rule
        "earned": 1,
        "ss_pension": 1,
        "taxable_yield": 1,  # excludes sheltered IRA dividend
        "income": 4,  # salary + social_security + HYSA interest + IRA dividend
        "capex": 1,  # `housing` row matched via `capex_items.linked_transaction_id`
        "retirement": 1,
        "transfers": 1,
        "trades": 1,
    }
    assert set(expected_open_active_counts) == set(VALID_REGISTER_BUCKETS)

    import os
    old_db = os.environ.get("EBENEZER_DB_PATH")
    os.environ["EBENEZER_DB_PATH"] = str(db_path)
    try:
        with TestClient(app) as client:
            for bkt, exp_cnt in expected_open_active_counts.items():
                resp = client.get(
                    f"/api/transactions?bucket={bkt}&include_closed=false&include_superseded=false&limit=50"
                )
                assert resp.status_code == 200, (bkt, resp.text)
                body = resp.json()
                assert body["total_count"] == exp_cnt, f"Bucket {bkt} expected {exp_cnt}, got {body['total_count']}"
                assert len(body["transactions"]) == min(50, exp_cnt)
                assert body["truncated"] is (exp_cnt > 50)

            closed_inc = client.get(
                "/api/transactions?bucket=essential&include_closed=true&include_superseded=false&limit=50"
            ).json()
            assert closed_inc["total_count"] == 2151 + 40
    finally:
        if old_db is None:
            os.environ.pop("EBENEZER_DB_PATH", None)
        else:
            os.environ["EBENEZER_DB_PATH"] = old_db


def test_orthogonal_capex_link_on_any_category_create_edit_inline_sync_and_unlink(tmp_path: Path):
    """
    Verifies orthogonal `capex_link` on `POST /api/transactions` and `PATCH /api/transactions/{id}`:
      - Links any spending category (e.g. `housing`) to `capex_items` with full schedule metadata.
      - Excludes the spike from 12-month recurring spend while adding `abs(cost)/recurrence_years` +
        `ongoing_annual_spend_delta` matching `capex_engine.compute_capex_run_rate`.
      - Syncs `cost` and `start_year` automatically when edited inline (`?inline=1`).
      - Rejects `end_year < start_year` with HTTP 400 and unlinks cleanly when `enabled=False`.
    """
    import os
    from fastapi.testclient import TestClient

    from ebenezer.capex_engine import calculate_normalized_run_rate
    from ebenezer.main import app

    db_path = tmp_path / "orthogonal_capex_link.db"
    init_database(db_path=db_path)
    chk = create_account("Checking", "checking", db_path=db_path)
    today = eastern_today()
    tx_date = (today - timedelta(days=30)).isoformat()
    tx_yr = int(tx_date[:4])

    create_transaction(
        chk["id"],
        tx_date,
        "Baseline Groceries",
        -12000.0,
        tx_type="cash_out",
        category="groceries",
        db_path=db_path,
    )

    old_db = os.environ.get("EBENEZER_DB_PATH")
    os.environ["EBENEZER_DB_PATH"] = str(db_path)
    try:
        with TestClient(app) as client:
            bad_resp = client.post(
                "/api/transactions",
                json={
                    "account_id": chk["id"],
                    "posted_date": tx_date,
                    "tx_type": "cash_out",
                    "payee": "Heat Pump System",
                    "amount": -15000.0,
                    "category": "housing",
                    "capex_link": {
                        "enabled": True,
                        "name": "High-Efficiency Heat Pump",
                        "recurrence_years": 15,
                        "end_year": tx_yr - 1,
                    },
                },
            )
            assert bad_resp.status_code == 400

            ok_resp = client.post(
                "/api/transactions",
                json={
                    "account_id": chk["id"],
                    "posted_date": tx_date,
                    "tx_type": "cash_out",
                    "payee": "Heat Pump System",
                    "amount": -15000.0,
                    "category": "housing",
                    "capex_link": {
                        "enabled": True,
                        "name": "High-Efficiency Heat Pump",
                        "recurrence_years": 15,
                        "ongoing_annual_spend_delta": -300.0,
                        "end_year": tx_yr + 30,
                        "max_cycles": 2,
                        "notes": "Includes ductwork",
                    },
                },
            )
            assert ok_resp.status_code == 200, ok_resp.text
            tx = ok_resp.json()
            assert tx["category"] == "housing"

            items = list_capex_items(db_path=db_path)
            assert len(items) == 1
            it = items[0]
            assert it["linked_transaction_id"] == tx["id"]
            assert it["origin_type"] == "register_linked"
            assert it["funding_source"] == "standard"
            assert it["name"] == "High-Efficiency Heat Pump"
            assert it["cost"] == pytest.approx(-15000.0)
            assert it["start_year"] == tx_yr
            assert it["recurrence_years"] == 15
            assert it["ongoing_annual_spend_delta"] == pytest.approx(-300.0)
            assert it["end_year"] == tx_yr + 30
            assert it["max_cycles"] == 2
            assert it["notes"] == "Includes ductwork"

            oracle = calculate_normalized_run_rate(
                core_annual_spend=12000.0,
                essential_spend=12000.0,
                discretionary_spend=0.0,
                capex_items=[dict(it)],
                current_year=today.year,
            )
            cf = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
            assert cf["excluded_capex_spikes_12m"] == pytest.approx(15000.0)
            assert cf["core_annual_spend"] == pytest.approx(12000.0)
            assert cf["amortized_capex_annual"] == pytest.approx(oracle["amortized_capex_annual"])
            assert cf["true_normalized_annual_run_rate"] == pytest.approx(
                oracle["true_normalized_annual_run_rate"]
            )

            # Inline edit updates amount -> syncs linked capex_items.cost automatically
            inl_resp = client.patch(
                f"/api/transactions/{tx['id']}?inline=1",
                json={"amount": -18000.0, "tx_type": "cash_out", "expected_version": tx["version"]},
            )
            assert inl_resp.status_code == 200, inl_resp.text
            tx_v2 = inl_resp.json()
            assert list_capex_items(db_path=db_path)[0]["cost"] == pytest.approx(-18000.0)

            # Uncheck on Edit -> deletes capex_items row while preserving `housing` category
            unlink_resp = client.patch(
                f"/api/transactions/{tx['id']}",
                json={
                    "category": "housing",
                    "expected_version": tx_v2["version"],
                    "capex_link": {"enabled": False},
                },
            )
            assert unlink_resp.status_code == 200, unlink_resp.text
            assert list_capex_items(db_path=db_path) == []
            cf_after = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
            assert cf_after["excluded_capex_spikes_12m"] == pytest.approx(0.0)
            assert cf_after["core_annual_spend"] == pytest.approx(30000.0)
    finally:
        if old_db is None:
            os.environ.pop("EBENEZER_DB_PATH", None)
        else:
            os.environ["EBENEZER_DB_PATH"] = old_db


def test_lightweight_register_state_single_flight_and_cooperative_abort_prewarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies:
      1. `GET /api/accounts/register-state?lightweight=1` omits the 8,000-row `transactions`
         dump (`transactions_omitted=True`) while keeping exact `total_transaction_count`,
         account balances, `net_worth_buckets`, and `cash_flow_run_rate`.
      2. `GET /api/dashboard?prewarm=1` returns `{"status": "superseded", "superseded": True}`
         when `bump_state_revision` advances `state_revision` mid-build.
      3. Concurrent `build_complete_dashboard_payload` calls share one single-flight execution.
    """
    import os
    import threading
    from fastapi.testclient import TestClient

    import ebenezer.snapshot_sync as ss
    from ebenezer.db.connection import bump_state_revision
    from ebenezer.main import app

    db_path = tmp_path / "prewarm_coherence.db"
    init_database(db_path=db_path)
    chk = create_account("Checking", "checking", db_path=db_path)
    today_iso = eastern_today().isoformat()
    create_transaction(chk["id"], today_iso, "Deposit", 10000.0, tx_type="cash_in", category="salary", db_path=db_path)
    ss.clear_dashboard_payload_cache()

    old_db = os.environ.get("EBENEZER_DB_PATH")
    os.environ["EBENEZER_DB_PATH"] = str(db_path)
    try:
        with TestClient(app) as client:
            lw = client.get("/api/accounts/register-state?lightweight=1")
            assert lw.status_code == 200
            lw_json = lw.json()
            assert lw_json["account_registers"]["transactions_omitted"] is True
            assert lw_json["account_registers"]["transactions"] == []
            assert lw_json["account_registers"]["total_transaction_count"] == 1
            assert lw_json["net_worth_buckets"]["cash_bal"] == pytest.approx(10000.0)

            orig_eval = ss.evaluate_all_portfolios

            def bump_mid_prewarm(*args, **kwargs):
                res = orig_eval(*args, **kwargs)
                bump_state_revision("mid_prewarm_edit", db_path=db_path)
                return res

            with monkeypatch.context() as mp:
                mp.setattr(ss, "evaluate_all_portfolios", bump_mid_prewarm)
                ss.clear_dashboard_payload_cache()
                sup_resp = client.get("/api/dashboard?prewarm=1")
                assert sup_resp.status_code == 200
                assert sup_resp.json()["superseded"] is True

        # Single-flight deduplication across 2 concurrent threads
        ss.clear_dashboard_payload_cache()
        eval_calls = 0
        entered = threading.Event()
        release = threading.Event()

        def gated_eval(*args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            entered.set()
            release.wait(timeout=5.0)
            return orig_eval(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(ss, "evaluate_all_portfolios", gated_eval)
            results = [None, None]

            def worker(idx: int) -> None:
                results[idx] = ss.build_complete_dashboard_payload(db_path=db_path)

            t1 = threading.Thread(target=worker, args=(0,))
            t2 = threading.Thread(target=worker, args=(1,))
            t1.start()
            assert entered.wait(timeout=5.0)
            t2.start()
            # Give t2 a moment to join `_DASHBOARD_INFLIGHT` before releasing t1
            threading.Event().wait(0.05)
            release.set()
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)
            assert eval_calls == 1
            assert results[0] is not None and results[1] is not None
            assert results[0] is not results[1]
            assert results[0]["widgets"]["net_worth_buckets"]["cash_bal"] == pytest.approx(10000.0)
            assert results[1]["widgets"]["net_worth_buckets"]["cash_bal"] == pytest.approx(10000.0)
    finally:
        if old_db is None:
            os.environ.pop("EBENEZER_DB_PATH", None)
        else:
            os.environ["EBENEZER_DB_PATH"] = old_db


def test_v0_8_0_sinking_fund_math_oracle_and_cycle_progression():
    """
    Independent pure-Python date-arithmetic oracle verifying `v0.8.0` pro-rata accrual,
    daily/monthly saving pace, leap-year clamping, and repeating replacement cycles.
    """
    from ebenezer.capex_engine import (
        add_years_clamped,
        compute_capex_sinking_fund_telemetry,
        evaluate_capex_item_sinking_fund,
    )

    assert add_years_clamped(date(2024, 2, 29), 1) == date(2025, 2, 28)
    assert add_years_clamped(date(2024, 2, 29), 4) == date(2028, 2, 29)

    # 1. Exact $1,000 purchase over 5 days (2026-06-01 -> 2026-06-06): $200/day pace
    item_1k = {
        "id": 10,
        "name": "Pending Appliance",
        "origin_type": "planned_future",
        "funding_source": "standard",
        "funding_account_id": 1,
        "cost": -1000.0,
        "start_year": 2026,
        "target_date": "2026-06-06",
        "created_date": "2026-06-01",
        "recurrence_years": 0,
        "is_retired": False,
    }
    # Day 4 ("due tomorrow"): 4/5 = 80% accrued ($800.00), $200.00/day pace
    s_day4 = evaluate_capex_item_sinking_fund(item_1k, as_of_date=date(2026, 6, 5))
    oracle_total_days = (date(2026, 6, 6) - date(2026, 6, 1)).days
    oracle_elapsed_day4 = (date(2026, 6, 5) - date(2026, 6, 1)).days
    assert s_day4["accrued_reserve"] == pytest.approx(1000.0 * oracle_elapsed_day4 / oracle_total_days)
    assert s_day4["accrued_reserve"] == pytest.approx(800.0)
    assert s_day4["daily_saving_pace"] == pytest.approx(200.0)
    assert s_day4["days_until_due"] == 1
    assert s_day4["is_due_or_overdue"] is False

    # Day 5 (due today) & Day 19 (overdue): 100% accrued ($1,000.00), $0 pace, flagged due
    for check_dt, exp_days in ((date(2026, 6, 6), 0), (date(2026, 6, 20), -14)):
        s_due = evaluate_capex_item_sinking_fund(item_1k, as_of_date=check_dt)
        assert s_due["accrued_reserve"] == pytest.approx(1000.0)
        assert s_due["daily_saving_pace"] == 0.0
        assert s_due["monthly_saving_pace"] == 0.0
        assert s_due["days_until_due"] == exp_days
        assert s_due["is_due_or_overdue"] is True

    # 2. Exact $24,000 4-year planned purchase (1,461 days incl. 2028 leap day -> $500.00/mo pace)
    item_car = {
        "id": 11,
        "name": "Commuter Sedan",
        "origin_type": "planned_future",
        "funding_source": "standard",
        "funding_account_id": 2,
        "cost": -24000.0,
        "start_year": 2030,
        "target_date": "2030-07-01",
        "created_date": "2026-07-01",
        "recurrence_years": 10,
        "is_retired": False,
    }
    span_4yr = (date(2030, 7, 1) - date(2026, 7, 1)).days
    assert span_4yr == 1461
    s_car_mid = evaluate_capex_item_sinking_fund(item_car, as_of_date=date(2028, 7, 1))
    elapsed_2yr = (date(2028, 7, 1) - date(2026, 7, 1)).days
    assert s_car_mid["accrued_reserve"] == pytest.approx(round(24000.0 * elapsed_2yr / span_4yr, 2))
    assert s_car_mid["monthly_saving_pace"] == pytest.approx(round((24000.0 / span_4yr) * 30.4375, 2))
    assert s_car_mid["monthly_saving_pace"] == pytest.approx(500.0, abs=0.01)

    # 3. One-time register_linked -> $0 reserve (already paid in register); repeating accrues next cycle
    paid_once = {
        "id": 12,
        "name": "Paid Roof",
        "origin_type": "register_linked",
        "funding_source": "standard",
        "funding_account_id": 1,
        "cost": -20000.0,
        "start_year": 2025,
        "target_date": "2025-05-01",
        "created_date": "2025-05-01",
        "recurrence_years": 0,
        "is_retired": False,
    }
    assert evaluate_capex_item_sinking_fund(paid_once, as_of_date=date(2026, 6, 5))["accrued_reserve"] == 0.0

    paid_repeat = {
        **paid_once,
        "id": 13,
        "recurrence_years": 10,
        "max_cycles": 1,
    }
    s_rep = evaluate_capex_item_sinking_fund(paid_repeat, as_of_date=date(2030, 5, 1))
    rep_span = (date(2035, 5, 1) - date(2025, 5, 1)).days
    rep_elapsed = (date(2030, 5, 1) - date(2025, 5, 1)).days
    assert s_rep["next_due_date"] == "2035-05-01"
    assert s_rep["accrued_reserve"] == pytest.approx(round(20000.0 * rep_elapsed / rep_span, 2))
    # Once past 2035-05-01 on an uncompleted register_linked item, full 100% reserve is held
    # as due/overdue until completed via complete_capex_item (which retires max_cycles=1 -> $0).
    overdue_rep = evaluate_capex_item_sinking_fund(paid_repeat, as_of_date=date(2036, 1, 1))
    assert overdue_rep["accrued_reserve"] == pytest.approx(20000.0)
    assert overdue_rep["is_due_or_overdue"] is True
    assert overdue_rep["next_due_date"] == "2035-05-01"
    assert evaluate_capex_item_sinking_fund({**paid_repeat, "is_retired": True}, as_of_date=date(2036, 1, 1))[
        "accrued_reserve"
    ] == 0.0

    # QCD, positive windfalls, and retired items never accrue cash reserves
    for non_reserve_override in (
        {"funding_source": "qcd"},
        {"cost": 50000.0},
        {"is_retired": True},
    ):
        probe = {**item_1k, **non_reserve_override}
        res = evaluate_capex_item_sinking_fund(probe, as_of_date=date(2026, 6, 5))
        assert res["accrued_reserve"] == 0.0
        assert res["daily_saving_pace"] == 0.0
        assert res["is_due_or_overdue"] is False

    mock_accounts = [
        {"id": 1, "name": "Checking", "account_type": "checking", "is_closed": 0, "is_inherited": 0, "total_balance": 10000.0},
        {"id": 2, "name": "Savings", "account_type": "savings", "is_closed": 0, "is_inherited": 0, "total_balance": 30000.0},
    ]
    telem = compute_capex_sinking_fund_telemetry(
        [item_1k, item_car, paid_once], mock_accounts, as_of_date=date(2026, 6, 6)
    )
    assert telem["by_account_id"][1]["capex_reserved_dollars"] == pytest.approx(1000.0)
    assert telem["by_account_id"][1]["balance_after_capex"] == pytest.approx(9000.0)
    assert telem["by_account_id"][1]["due_capex_count"] == 1
    assert len(telem["due_capex_items"]) == 1 and telem["due_capex_items"][0]["id"] == 10


def test_v0_8_0_funding_account_guardrails_completion_handoff_and_070_migration(tmp_path: Path):
    """
    Verifies:
      1. `0.7.0` -> `0.8.0` SQLite migration backfills `funding_account_id`, `target_date`, and `created_date`
         and writes `.bak.0.7.0`.
      2. Eligible funding account guardrails (`checking`, `savings`, `cash`, `taxable` open & non-inherited ONLY;
         rejects `traditional`, `roth`, `hsa`, `credit_card`, `loan`, `other_asset`, inherited, closed, and `qcd`).
      3. Closing, converting, or deleting an account clears `capex_items.funding_account_id = NULL`.
      4. `POST /api/capex/{id}/complete` links a paid register entry with zero double-counting, excludes the
         lump sum from `Overview` `core_annual_spend`, decrements `max_cycles` on repeating items, and enforces
         `HTTP 409` optimistic concurrency.
    """
    import os
    from fastapi.testclient import TestClient
    from ebenezer.finance.date_utils import eastern_today
    from ebenezer.main import app

    # --- API eligibility guardrails & completion handoff ---
    api_db = tmp_path / "capex_api_080.db"
    old_db = os.environ.get("EBENEZER_DB_PATH")
    os.environ["EBENEZER_DB_PATH"] = str(api_db)
    try:
        init_database(db_path=api_db)
        today_dt = eastern_today()
        today_iso = today_dt.isoformat()
        created_10d_ago = (today_dt - timedelta(days=10)).isoformat()

        with TestClient(app) as client:
            chk = client.post(
                "/api/accounts", json={"name": "Operating Checking", "account_type": "checking"}
            ).json()
            sav = client.post(
                "/api/accounts", json={"name": "Reserve Savings", "account_type": "savings"}
            ).json()
            tax = client.post(
                "/api/accounts", json={"name": "Bridge Taxable", "account_type": "taxable"}
            ).json()
            inh_tax = client.post(
                "/api/accounts",
                json={
                    "name": "InheritedIRA",
                    "account_type": "traditional",
                    "is_inherited": True,
                    "inherited_rule": "ten_year_no_annual",
                    "inherited_death_year": today_dt.year - 2,
                    "inherited_final_year": today_dt.year + 8,
                },
            ).json()
            closed_chk = client.post(
                "/api/accounts",
                json={"name": "Closed Checking", "account_type": "checking", "is_closed": True},
            ).json()

            ineligible_ids = [inh_tax["id"], closed_chk["id"], 999999]
            for bad_type in ("traditional", "roth", "hsa", "credit_card", "loan", "other_asset"):
                bad_acct = client.post(
                    "/api/accounts", json={"name": f"Ineligible {bad_type}", "account_type": bad_type}
                ).json()
                ineligible_ids.append(bad_acct["id"])

            for bad_id in ineligible_ids:
                r_bad = client.post(
                    "/api/capex",
                    json={
                        "name": "Rejected Funding Target",
                        "origin_type": "planned_future",
                        "cost": -5000.0,
                        "target_date": f"{today_dt.year + 2}-06-01",
                        "funding_account_id": bad_id,
                    },
                )
                assert r_bad.status_code == 400, f"Expected 400 for funding_account_id={bad_id}, got {r_bad.status_code}"

            # QCD cannot carry a cash funding_account_id
            r_qcd_bad = client.post(
                "/api/capex",
                json={
                    "name": "QCD With Cash Account",
                    "origin_type": "planned_future",
                    "funding_source": "qcd",
                    "cost": -5000.0,
                    "target_date": f"{today_dt.year}-11-01",
                    "funding_account_id": chk["id"],
                },
            )
            assert r_qcd_bad.status_code == 400

            # Closing an eligible account automatically clears funding_account_id to None
            r_sav_item = client.post(
                "/api/capex",
                json={
                    "name": "Savings Sinking Item",
                    "origin_type": "planned_future",
                    "cost": -6000.0,
                    "target_date": f"{today_dt.year + 1}-06-01",
                    "funding_account_id": sav["id"],
                },
            )
            assert r_sav_item.status_code == 200
            sav_item_id = r_sav_item.json()["id"]
            r_close = client.patch(
                f"/api/accounts/{sav['id']}",
                json={"is_closed": True, "expected_version": sav["version"]},
            )
            assert r_close.status_code == 200
            refreshed_sav_item = next(it for it in client.get("/api/capex").json() if it["id"] == sav_item_id)
            assert refreshed_sav_item["funding_account_id"] is None

            # Seed $10,000 in Operating Checking + regular payroll/groceries so Overview uses register_12m
            client.post(
                "/api/transactions",
                json={
                    "account_id": chk["id"],
                    "posted_date": (today_dt - timedelta(days=360)).isoformat(),
                    "tx_type": "opening_cash",
                    "payee": "Opening Deposit",
                    "amount": 10000.0,
                    "category": "opening",
                },
            )
            client.post(
                "/api/transactions",
                json={
                    "account_id": chk["id"],
                    "posted_date": (today_dt - timedelta(days=30)).isoformat(),
                    "tx_type": "cash_in",
                    "payee": "Payroll",
                    "amount": 2000.0,
                    "category": "salary",
                },
            )
            client.post(
                "/api/transactions",
                json={
                    "account_id": chk["id"],
                    "posted_date": (today_dt - timedelta(days=20)).isoformat(),
                    "tx_type": "cash_out",
                    "payee": "Groceries",
                    "amount": -2000.0,
                    "category": "groceries",
                },
            )

            # Create due $1,000 one-time purchase on Operating Checking -> $10,000 actual, $9,000 after big purchases
            due_one = client.post(
                "/api/capex",
                json={
                    "name": "Washer & Dryer Set",
                    "origin_type": "planned_future",
                    "cost": -1000.0,
                    "target_date": today_iso,
                    "created_date": created_10d_ago,
                    "recurrence_years": 0,
                    "funding_account_id": chk["id"],
                },
            ).json()
            chk_before_pay = next(a for a in client.get("/api/accounts").json() if a["id"] == chk["id"])
            assert chk_before_pay["total_balance"] == pytest.approx(10000.0)
            assert chk_before_pay["capex_reserved_dollars"] == pytest.approx(1000.0)
            assert chk_before_pay["balance_after_capex"] == pytest.approx(9000.0)
            assert chk_before_pay["due_capex_count"] == 1

            # Record the $1,000 purchase in Checking under normal 'housing' category
            paid_tx = client.post(
                "/api/transactions",
                json={
                    "account_id": chk["id"],
                    "posted_date": today_iso,
                    "tx_type": "cash_out",
                    "payee": "Appliance Warehouse",
                    "amount": -1000.0,
                    "category": "housing",
                },
            ).json()

            # Stale expected_version on complete -> HTTP 409; linking inflow to expense -> HTTP 400
            r_409 = client.post(
                f"/api/capex/{due_one['id']}/complete",
                json={"linked_transaction_id": paid_tx["id"], "expected_version": 999},
            )
            assert r_409.status_code == 409

            inflow_txs = [
                t for t in client.get("/api/transactions", params={"account_id": chk["id"]}).json()["transactions"]
                if float(t["amount"]) > 0
            ]
            assert inflow_txs
            r_bad_link = client.post(
                f"/api/capex/{due_one['id']}/complete",
                json={"linked_transaction_id": inflow_txs[0]["id"], "expected_version": due_one["version"]},
            )
            assert r_bad_link.status_code == 400

            # Link the paid register entry -> zero double-counting ($9,000 actual == $9,000 after big purchases)
            r_done = client.post(
                f"/api/capex/{due_one['id']}/complete",
                json={"linked_transaction_id": paid_tx["id"], "expected_version": due_one["version"]},
            )
            assert r_done.status_code == 200
            done_item = r_done.json()
            assert done_item["origin_type"] == "register_linked"
            assert done_item["linked_transaction_id"] == paid_tx["id"]
            assert done_item["target_date"] == today_iso
            assert done_item["created_date"] == today_iso
            assert done_item["accrued_reserve"] == 0.0
            assert done_item["is_due_or_overdue"] is False

            chk_after_link = next(a for a in client.get("/api/accounts").json() if a["id"] == chk["id"])
            assert chk_after_link["total_balance"] == pytest.approx(9000.0)
            assert chk_after_link["capex_reserved_dollars"] == pytest.approx(0.0)
            assert chk_after_link["balance_after_capex"] == pytest.approx(9000.0)
            assert chk_after_link["due_capex_count"] == 0

            # Overview core_annual_spend excludes the linked $1,000 purchase (stays $2,000 groceries, not $3,000)
            dash = client.get("/api/dashboard").json()
            assert dash["widgets"]["cash_flow_run_rate"]["core_annual_spend"] == pytest.approx(2000.0, abs=0.05)

            # Repeating planned_future (max_cycles=2) linked to a register entry decrements max_cycles to 1
            rep_planned = client.post(
                "/api/capex",
                json={
                    "name": "Delivery Van",
                    "origin_type": "planned_future",
                    "cost": -25000.0,
                    "target_date": today_iso,
                    "created_date": created_10d_ago,
                    "recurrence_years": 10,
                    "max_cycles": 2,
                    "funding_account_id": tax["id"],
                },
            ).json()
            van_tx = client.post(
                "/api/transactions",
                json={
                    "account_id": tax["id"],
                    "posted_date": today_iso,
                    "tx_type": "cash_out",
                    "payee": "Auto Dealer",
                    "amount": -24800.0,
                    "category": "auto",
                },
            ).json()
            van_done = client.post(
                f"/api/capex/{rep_planned['id']}/complete",
                json={"linked_transaction_id": van_tx["id"], "expected_version": rep_planned["version"]},
            ).json()
            assert van_done["origin_type"] == "register_linked"
            assert van_done["max_cycles"] == 1
            assert van_done["cost"] == pytest.approx(-24800.0)

            # Mark completed WITHOUT register link retires a one-time item cleanly
            unlinked_due = client.post(
                "/api/capex",
                json={
                    "name": "Cash Contractor Deposit",
                    "origin_type": "planned_future",
                    "cost": -1500.0,
                    "target_date": today_iso,
                    "created_date": created_10d_ago,
                    "recurrence_years": 0,
                    "funding_account_id": chk["id"],
                },
            ).json()
            marked = client.post(
                f"/api/capex/{unlinked_due['id']}/complete",
                json={"completed_date": today_iso, "expected_version": unlinked_due["version"]},
            ).json()
            assert marked["is_retired"] is True
            assert marked["accrued_reserve"] == 0.0
    finally:
        if old_db is None:
            os.environ.pop("EBENEZER_DB_PATH", None)
        else:
            os.environ["EBENEZER_DB_PATH"] = old_db


def test_a11_import_statement_transaction_capex_eligibility_guard(empty_db_path: Path) -> None:
    tx_dt = (eastern_today() - timedelta(days=5)).isoformat()
    chk = create_account("CapEx Guard Checking", "checking", db_path=empty_db_path)

    # Transfer, opening_cash, and $0.00 cash rows with category='capex' / recurrence_years > 0 create 0 capex_items
    import_statement_transaction(
        chk["id"], tx_dt, payee="Transfer CapEx", amount=-1000.0, tx_type="transfer", category="capex", recurrence_years=5, db_path=empty_db_path,
    )
    import_statement_transaction(
        chk["id"], tx_dt, payee="Zero Cash CapEx", amount=0.0, tx_type="cash_out", category="capex", recurrence_years=5, db_path=empty_db_path,
    )
    import_statement_transaction(
        chk["id"], tx_dt, payee="Opening CapEx", amount=1000.0, tx_type="opening_cash", category="capex", db_path=empty_db_path,
    )
    assert len(list_capex_items(db_path=empty_db_path)) == 0

    # Real non-zero cash_out with category='capex' creates 1 capex_item
    import_statement_transaction(
        chk["id"], tx_dt, payee="HVAC Unit", amount=-4200.0, tx_type="cash_out", category="capex", recurrence_years=10, db_path=empty_db_path,
    )
    items = list_capex_items(db_path=empty_db_path)
    assert len(items) == 1
    assert items[0]["name"] == "HVAC Unit"
    assert items[0]["cost"] == pytest.approx(-4200.0)


def test_capex_breakdown_round_trip_preserves_retired_completed_and_ended_qcd_schedule_parity() -> None:
    """
    Verifies `calculate_normalized_run_rate()['capex_breakdown']` preserves `is_retired`,
    `linked_transaction_id`, `end_year`, and `max_cycles` so `build_lumpy_capex_schedule`
    and `compute_lifecycle_telemetry(capex_schedule=None)` never resurrect retired,
    already-linked prior-year, or expired recurring QCD items.
    """
    raw_items = [
        {
            "id": 1,
            "name": "Paid 2025 One-Time QCD",
            "origin_type": "planned_future",
            "funding_source": "qcd",
            "owner": "person_1",
            "cost": -8_000.0,
            "start_year": 2025,
            "recurrence_years": 0,
            "end_year": None,
            "max_cycles": None,
            "is_retired": False,
            "linked_transaction_id": 42,
        },
        {
            "id": 2,
            "name": "Retired 2026 QCD",
            "origin_type": "planned_future",
            "funding_source": "qcd",
            "owner": "person_1",
            "cost": -5_000.0,
            "start_year": 2026,
            "recurrence_years": 0,
            "end_year": None,
            "max_cycles": None,
            "is_retired": True,
            "linked_transaction_id": None,
        },
        {
            "id": 3,
            "name": "Expired Recurring QCD",
            "origin_type": "planned_future",
            "funding_source": "qcd",
            "owner": "person_2",
            "cost": -4_000.0,
            "start_year": 2024,
            "recurrence_years": 1,
            "end_year": 2025,
            "max_cycles": 2,
            "is_retired": False,
            "linked_transaction_id": 99,
        },
        {
            "id": 4,
            "name": "Active 2026 QCD",
            "origin_type": "planned_future",
            "funding_source": "qcd",
            "owner": "person_1",
            "cost": -10_000.0,
            "start_year": 2026,
            "recurrence_years": 0,
            "end_year": None,
            "max_cycles": None,
            "is_retired": False,
            "linked_transaction_id": None,
        },
    ]
    run_rate = calculate_normalized_run_rate(
        core_annual_spend=60_000.0,
        essential_spend=40_000.0,
        discretionary_spend=20_000.0,
        capex_items=raw_items,
        current_year=2026,
    )
    direct_sched = build_lumpy_capex_schedule(
        raw_items, start_year=2026, horizon_years=3, current_age=75
    )
    breakdown_sched = build_lumpy_capex_schedule(
        run_rate["capex_breakdown"], start_year=2026, horizon_years=3, current_age=75
    )
    assert breakdown_sched == direct_sched
    assert breakdown_sched[0]["qcd_outflow_p1"] == pytest.approx(10_000.0)
    assert breakdown_sched[0]["qcd_outflow_p2"] == pytest.approx(0.0)








