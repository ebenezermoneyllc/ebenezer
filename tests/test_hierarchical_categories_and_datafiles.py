"""
Integration & Adversarial Tests for Stream 3:
  1. Verbatim hierarchical category preservation (`Auto: Fuel`, `Bills: Gas`, `Home: Insurance`,
     `Auto: Insurance`, and `Interest` expense non-collision with `interest` inflow).
  2. Previewed Spending Category Consolidation (`GET /api/categories/consolidate-preview` and
     `POST /api/categories/consolidate` with `duplicate_backup_first=True` and `Bills: Gas` -> `utilities`).
  3. Multiple Named Datafiles API (`/api/datafiles/*` + `/api/datafiles/load-demo`).
  4. Backup/Migration `import_mode` (`new_file`, `merge` with SHA-256 `skipped_duplicates`, and `replace_accounts`).
  5. Advanced Settings `user_profile` persistence (`do_conversions`, `extend_senior_bonus`,
     fixed-income yields/vols, `mc_runs`, `slippage_rate_pct`, `trend_strategy_overrides`, and
     `GET /api/profile/empirical-sleeve-defaults`).
"""
from ebenezer.finance.date_utils import eastern_today

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from ebenezer.database import (
    compute_register_cash_flow_telemetry,
    create_account,
    create_transaction,
    export_backup_dict,
    get_db_connection,
    import_backup_dict,
    init_database,
    list_accounts,
    list_transactions,
)
from ebenezer.main import app
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict
from ebenezer.quicken_import import convert_quicken_to_backup_dict


def _sample_moneydance_hierarchical_archive() -> dict:
    return {
        "all_items": [
            {"obj_type": "acct", "id": "root", "type": "r", "name": "My Finances"},
            {"obj_type": "acct", "id": "b_chk", "type": "b", "parentid": "root", "name": "Main Checking", "sbal": "500000"},
            {"obj_type": "acct", "id": "e_exp", "type": "e", "parentid": "root", "name": "Expenses"},
            {"obj_type": "acct", "id": "e_auto", "type": "e", "parentid": "e_exp", "name": "Auto"},
            {"obj_type": "acct", "id": "e_auto_fuel", "type": "e", "parentid": "e_auto", "name": "Fuel"},
            {"obj_type": "acct", "id": "e_auto_ins", "type": "e", "parentid": "e_auto", "name": "Insurance"},
            {"obj_type": "acct", "id": "e_home", "type": "e", "parentid": "e_exp", "name": "Home"},
            {"obj_type": "acct", "id": "e_home_ins", "type": "e", "parentid": "e_home", "name": "Insurance"},
            {"obj_type": "acct", "id": "e_bills", "type": "e", "parentid": "e_exp", "name": "Bills"},
            {"obj_type": "acct", "id": "e_bills_gas", "type": "e", "parentid": "e_bills", "name": "Gas"},
            {"obj_type": "acct", "id": "e_dining", "type": "e", "parentid": "e_exp", "name": "Dining"},
            {"obj_type": "acct", "id": "e_coffee", "type": "e", "parentid": "e_dining", "name": "Coffee Shops"},
            {"obj_type": "acct", "id": "e_loan_int", "type": "e", "parentid": "root", "name": "Interest"},
            {"obj_type": "acct", "id": "i_sal", "type": "i", "parentid": "root", "name": "Salary"},
            {
                "obj_type": "txn",
                "id": "tx1",
                "dt": "20260601",
                "acctid": "b_chk",
                "desc": "Shell Station",
                "0.acctid": "e_auto_fuel",
                "0.pamt": "-6500",
                "0.samt": "6500",
            },
            {
                "obj_type": "txn",
                "id": "tx2",
                "dt": "20260602",
                "acctid": "b_chk",
                "desc": "GEICO Auto",
                "0.acctid": "e_auto_ins",
                "0.pamt": "-14000",
                "0.samt": "14000",
            },
            {
                "obj_type": "txn",
                "id": "tx3",
                "dt": "20260603",
                "acctid": "b_chk",
                "desc": "Chubb Homeowners",
                "0.acctid": "e_home_ins",
                "0.pamt": "-22000",
                "0.samt": "22000",
            },
            {
                "obj_type": "txn",
                "id": "tx4",
                "dt": "20260604",
                "acctid": "b_chk",
                "desc": "Xcel Heating Gas",
                "0.acctid": "e_bills_gas",
                "0.pamt": "-9500",
                "0.samt": "9500",
            },
            {
                "obj_type": "txn",
                "id": "tx5",
                "dt": "20260605",
                "acctid": "b_chk",
                "desc": "Blue Bottle",
                "0.acctid": "e_coffee",
                "0.pamt": "-1850",
                "0.samt": "1850",
            },
            {
                "obj_type": "txn",
                "id": "tx6",
                "dt": "20260606",
                "acctid": "b_chk",
                "desc": "Margin Interest Charge",
                "0.acctid": "e_loan_int",
                "0.pamt": "-4000",
                "0.samt": "4000",
            },
            {
                "obj_type": "txn",
                "id": "tx7",
                "dt": "20260615",
                "acctid": "b_chk",
                "desc": "Employer Payroll",
                "0.acctid": "i_sal",
                "0.pamt": "450000",
                "0.samt": "-450000",
            },
        ]
    }


def test_verbatim_hierarchical_categories_and_previewed_consolidation(tmp_db_path: Path) -> None:
    md_archive = _sample_moneydance_hierarchical_archive()
    backup_dict = convert_moneydance_to_backup_dict(md_archive)
    tx_by_payee = {t["payee"]: t for t in backup_dict["tables"]["transactions"] if t["payee"] != "Opening Balance"}

    assert tx_by_payee["Shell Station"]["category"] == "auto:fuel"
    assert tx_by_payee["GEICO Auto"]["category"] == "auto:insurance"
    assert tx_by_payee["Chubb Homeowners"]["category"] == "home:insurance"
    assert tx_by_payee["Xcel Heating Gas"]["category"] == "bills:gas"
    assert tx_by_payee["Blue Bottle"]["category"] == "dining:coffee_shops"
    assert tx_by_payee["Margin Interest Charge"]["category"] == "interest_expense"
    assert tx_by_payee["Employer Payroll"]["category"] == "salary"

    rules_by_key = {r["category_key"]: r for r in backup_dict["tables"]["category_rules"]}
    assert rules_by_key["auto:fuel"]["display_name"] == "Auto: Fuel"
    assert rules_by_key["auto:fuel"]["flow_group"] == "essential"
    assert rules_by_key["dining:coffee_shops"]["display_name"] == "Dining: Coffee Shops"
    assert rules_by_key["dining:coffee_shops"]["flow_group"] == "discretionary"
    assert rules_by_key["interest_expense"]["display_name"] == "Interest"

    # Quicken hierarchical categories are likewise preserved verbatim
    q_csv = (
        "Account,Date,Payee,Category,Amount\n"
        "Checking,2026-06-10,Exxon,Auto:Fuel,-52.40\n"
        "Checking,2026-06-11,Xcel,Bills:Gas,-88.10\n"
    )
    q_backup = convert_quicken_to_backup_dict(q_csv)
    q_cats = {t["payee"]: t["category"] for t in q_backup["tables"]["transactions"]}
    assert q_cats["Exxon"] == "auto:fuel"
    assert q_cats["Xcel"] == "bills:gas"

    with TestClient(app) as client:
        imp_res = client.post("/api/backup/import", json=md_archive)
        assert imp_res.status_code == 200

        cf = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
        summary_by_key = {c["category_key"]: c for c in cf["category_summary"]}
        assert summary_by_key["auto:fuel"]["label"] == "Auto: Fuel"
        assert summary_by_key["auto:insurance"]["label"] == "Auto: Insurance"
        assert summary_by_key["home:insurance"]["label"] == "Home: Insurance"
        assert summary_by_key["bills:gas"]["label"] == "Bills: Gas"

        # Preview consolidation: verify "Bills: Gas" maps to "utilities" (NOT "transportation"!)
        prev = client.get("/api/categories/consolidate-preview").json()
        sugg_by_src = {s["source_key"]: s for s in prev["suggestions"]}
        assert sugg_by_src["auto:fuel"]["suggested_target_key"] == "transportation"
        assert sugg_by_src["bills:gas"]["suggested_target_key"] == "utilities"
        assert sugg_by_src["dining:coffee_shops"]["suggested_target_key"] == "dining"
        assert sugg_by_src["auto:insurance"]["suggested_target_key"] == "insurance"
        assert sugg_by_src["home:insurance"]["suggested_target_key"] == "insurance"

        # Apply consolidation with duplicate_backup_first=True
        mappings = [
            {"source_key": s["source_key"], "target_key": s["suggested_target_key"]}
            for s in prev["suggestions"]
            if s["default_selected"] and s["suggested_target_key"]
        ]
        cons_resp = client.post(
            "/api/categories/consolidate",
            json={"mappings": mappings, "duplicate_backup_first": True},
        )
        assert cons_resp.status_code == 200
        cons_body = cons_resp.json()
        assert cons_body["consolidated_categories"] >= 5
        assert cons_body["backup_datafile"]["display_name"].endswith("(Pre-Consolidation Backup)")

        # Active DB now has consolidated categories while backup datafile preserves original hierarchy
        active_df = cons_body["datafiles"]
        dash_after = client.get("/api/dashboard").json()
        txs_after = dash_after["widgets"]["account_registers"]["transactions"]
        cats_after = {t["payee"]: t["category"] for t in txs_after if t["payee"] != "Opening Balance"}
        assert cats_after["Shell Station"] == "transportation"
        assert cats_after["Xcel Heating Gas"] == "utilities"
        assert cats_after["Blue Bottle"] == "dining"

        # Switch to the pre-consolidation backup file and verify original hierarchical categories remain intact!
        backup_slug = cons_body["backup_datafile"]["slug"]
        sw_resp = client.post("/api/datafiles/switch", json={"slug": backup_slug})
        assert sw_resp.status_code == 200
        dash_bak = client.get("/api/dashboard").json()
        bak_cats = {
            t["payee"]: t["category"]
            for t in dash_bak["widgets"]["account_registers"]["transactions"]
            if t["payee"] != "Opening Balance"
        }
        assert bak_cats["Shell Station"] == "auto:fuel"
        assert bak_cats["Xcel Heating Gas"] == "bills:gas"
        assert active_df["active_slug"] != backup_slug


def test_import_modes_merge_dedup_new_file_and_load_demo() -> None:
    q_csv_batch_1 = (
        "Account,Date,Payee,Category,Amount\n"
        "Primary Checking,2026-05-01,Trader Joes,Food:Groceries,-125.00\n"
        "Primary Checking,2026-05-02,City Water,Bills:Water,-64.00\n"
    )
    q_csv_batch_2 = (
        "Account,Date,Payee,Category,Amount\n"
        "Primary Checking,2026-05-01,Trader Joes,Food:Groceries,-125.00\n"
        "Primary Checking,2026-05-02,City Water,Bills:Water,-64.00\n"
        "Primary Checking,2026-05-10,REI Co-op,Recreation:Gear,-210.00\n"
    )
    with TestClient(app) as client:
        pass

        now_yr = eastern_today().year
        # Customize active household profile before migrating Quicken CSV into a new_file
        prof_patch = client.patch(
            "/api/profile",
            json={
                "person_1_name": "Casey",
                "birth_year": now_yr - 63,
                "has_partner": True,
                "person_2_name": "Morgan",
                "spouse_birth_year": now_yr - 60,
                "state": "TX",
                "state_tax_rate": 0.0,
            },
        )
        assert prof_patch.status_code == 200

        # Preview raw Quicken CSV via /api/backup/preview-import
        prev_q = client.post("/api/backup/preview-import", json={"raw_text": q_csv_batch_1})
        assert prev_q.status_code == 200
        assert prev_q.json()["source_format"] == "quicken_csv"
        assert prev_q.json()["total_account_count"] == 1

        # Import into a brand-new named datafile ("Quicken Import") — carries over Casey/Morgan profile!
        imp_new = client.post(
            "/api/backup/import",
            json={
                "raw_text": q_csv_batch_1,
                "import_mode": "new_file",
                "new_datafile_name": "Quicken Import",
            },
        )
        assert imp_new.status_code == 200
        new_slug = imp_new.json()["datafile"]["slug"]
        assert imp_new.json()["datafiles"]["active_slug"] == new_slug
        assert imp_new.json()["row_counts"]["transactions"] == 2
        migrated_prof = client.get("/api/profile").json()
        assert migrated_prof["person_1_name"] == "Casey"
        assert int(migrated_prof["birth_year"]) == now_yr - 63
        assert int(migrated_prof["spouse_birth_year"]) == now_yr - 60
        assert migrated_prof["state"] == "TX"
        assert int(migrated_prof["version"]) == 1

        # Re-importing overlapping batch 2 in 'merge' mode skips the 2 existing rows and adds only the 1 new row!
        imp_merge = client.post(
            "/api/backup/import",
            json={
                "raw_text": q_csv_batch_2,
                "import_mode": "merge",
            },
        )
        assert imp_merge.status_code == 200
        rc = imp_merge.json()["row_counts"]
        assert rc["skipped_duplicates"] == 2
        assert rc["transactions"] == 1
        assert rc["accounts"] == 0

        # Load demo data opens/refreshes dedicated 'demo_household' without overwriting 'Quicken Import'
        demo_res = client.post("/api/datafiles/load-demo")
        assert demo_res.status_code == 200
        assert demo_res.json()["active_slug"] == "demo_household"
        assert demo_res.json()["active_display_name"] == "Demo: Mid-Career Family"

        # Named sample scenario loads into isolated 'demo_starter_debt_paydown'
        starter_res = client.post(
            "/api/datafiles/load-demo",
            json={"sample_name": "starter_debt_paydown"},
        )
        assert starter_res.status_code == 200
        assert starter_res.json()["active_slug"] == "demo_starter_debt_paydown"
        assert starter_res.json()["active_display_name"] == "Demo: Starter & Debt"
        assert starter_res.json()["datafile"]["is_demo"] is True

        # Unknown sample returns 404; invalid sample_name / extra keys return 422
        assert client.post("/api/datafiles/load-demo", json={"sample_name": "no_such_sample"}).status_code == 404
        assert client.post("/api/datafiles/load-demo", json={"sample_name": "../bad"}).status_code == 422
        assert client.post("/api/datafiles/load-demo", json={"sample_name": True}).status_code == 422
        assert client.post("/api/datafiles/load-demo", json={"sample_name": "demo_data", "extra": 1}).status_code == 422

        # Creating a brand-new datafile OR importing into 'new_file' while on 'demo_starter_debt_paydown'
        # does NOT copy Maya's demo profile!
        fresh_from_demo = client.post(
            "/api/datafiles",
            json={"display_name": "Fresh From Demo", "switch_to": True},
        )
        assert fresh_from_demo.status_code == 200
        fresh_prof = client.get("/api/profile").json()
        assert fresh_prof["person_1_name"] == "Person 1"

        client.post("/api/datafiles/switch", json={"slug": "demo_starter_debt_paydown"})
        imp_from_demo = client.post(
            "/api/backup/import",
            json={
                "raw_text": q_csv_batch_2,
                "import_mode": "new_file",
                "new_datafile_name": "Imported While On Demo",
            },
        )
        assert imp_from_demo.status_code == 200
        assert client.get("/api/profile").json()["person_1_name"] == "Person 1"

        # Switch back to 'Quicken Import', then create another datafile — DOES copy Casey/Morgan profile!
        client.post("/api/datafiles/switch", json={"slug": new_slug})
        dash_q = client.get("/api/dashboard").json()
        assert dash_q["widgets"]["account_registers"]["total_transaction_count"] == 3
        carried = client.post(
            "/api/datafiles",
            json={"display_name": "Casey Alt Scenario", "switch_to": True},
        )
        assert carried.status_code == 200
        carried_prof = client.get("/api/profile").json()
        assert carried_prof["person_1_name"] == "Casey"
        assert int(carried_prof["birth_year"]) == now_yr - 63


def test_delete_sole_remaining_datafile_api_resets_to_fresh_my_household() -> None:
    with TestClient(app) as client:
        demo_res = client.post("/api/datafiles/load-demo")
        assert demo_res.status_code == 200
        assert demo_res.json()["active_slug"] == "demo_household"

        # Prime dashboard cache on demo_household before deleting down to sole datafile
        dash_demo = client.get("/api/dashboard").json()
        assert len(dash_demo["widgets"]["account_registers"]["accounts"]) >= 1

        # Delete my_household so demo_household becomes the sole remaining datafile
        del_first = client.delete("/api/datafiles/my_household")
        assert del_first.status_code == 200
        assert del_first.json()["deleted_slug"] == "my_household"
        assert del_first.json()["reset_to_default"] is False
        assert del_first.json()["active_slug"] == "demo_household"
        assert len(del_first.json()["files"]) == 1

        # Delete the sole remaining datafile (demo_household) -> resets to empty My Household
        del_sole = client.delete("/api/datafiles/demo_household")
        assert del_sole.status_code == 200
        sole_body = del_sole.json()
        assert sole_body["deleted_slug"] == "demo_household"
        assert sole_body["reset_to_default"] is True
        assert sole_body["active_slug"] == "my_household"
        assert sole_body["active_display_name"] == "My Household"
        assert len(sole_body["files"]) == 1
        assert sole_body["files"][0]["slug"] == "my_household"
        assert sole_body["files"][0]["account_count"] == 0
        assert sole_body["files"][0]["transaction_count"] == 0

        # Dashboard cache must be invalidated immediately, reflecting empty unconfigured My Household
        dash_reset = client.get("/api/dashboard").json()
        assert dash_reset["datafiles"]["active_slug"] == "my_household"
        assert dash_reset["widgets"]["account_registers"]["accounts"] == []
        assert dash_reset["user_profile"]["profile_configured"] is False
        assert dash_reset["user_profile"]["onboarding_completed"] is False


def test_advanced_settings_profile_endpoints_and_legacy_key_tolerance() -> None:
    with TestClient(app) as client:
        rt = client.get("/api/runtime-config").json()
        assert "defaults" in rt
        assert rt["defaults"]["survival_floor_dollars"] == 1000.0
        assert len(rt["defaults"]["model_portfolios"]) == 4

        # Removed manual empirical-fill endpoint returns 404 (no dead endpoints)
        emp = client.get("/api/profile/empirical-sleeve-defaults")
        assert emp.status_code == 404

        # Legacy 4 bond/cash keys in a PATCH/PUT payload are silently ignored (no HTTP 422)
        patch_resp = client.patch(
            "/api/profile",
            json={
                "retirement_return_basis": "boglehead_3_fund",
                "do_conversions": False,
                "extend_senior_bonus": True,
                "bond_real_return_pct": 2.1,
                "bond_volatility_pct": 6.0,
                "cash_real_return_pct": 0.7,
                "cash_volatility_pct": 1.2,
                "mc_runs": 150,
                "slippage_rate_pct": 0.10,
                "trend_strategy_overrides": {
                    "stock-etfs": {
                        "MA": {"ma_short": 40, "ma_long": 180, "stop_loss": 0.92}
                    }
                },
            },
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()
        assert updated["retirement_return_basis"] == "boglehead_3_fund"
        assert updated["do_conversions"] is False
        assert updated["extend_senior_bonus"] is True
        assert updated["mc_runs"] == 150
        assert updated["slippage_rate_pct"] == pytest.approx(0.10)
        assert "bond_real_return_pct" not in updated
        assert "bond_volatility_pct" not in updated
        assert "cash_real_return_pct" not in updated
        assert "cash_volatility_pct" not in updated
        assert updated["trend_strategy_overrides"]["stock-etfs"]["STRATEGY_MA"][0]["ma_short"] == 40
        assert updated["trend_strategy_overrides"]["stock-etfs"]["STRATEGY_MA"][0]["stop_loss"] == pytest.approx(0.92)

        # Invalid MMA band weights not summing to 100% rejected with HTTP 400/422
        bad_mma = client.patch(
            "/api/profile",
            json={
                "trend_strategy_overrides": {
                    "stock-etfs": {
                        "MMA": [
                            {"ma_short": 65, "ma_long": 250, "stop_loss": 0.96, "percent_of_portfolio": 50.0},
                            {"ma_short": 125, "ma_long": 250, "stop_loss": 0.94, "percent_of_portfolio": 20.0},
                            {"ma_short": 250, "ma_long": 250, "stop_loss": 0.92, "percent_of_portfolio": 10.0},
                        ]
                    }
                }
            },
        )
        assert bad_mma.status_code in (400, 422)


def test_merge_backup_preserves_all_account_and_transaction_metadata_losslessly(
    tmp_path: Path,
) -> None:
    """
    P0-07 Regression: Verifies `_merge_backup_tables_into_conn` preserves all 15 new-account
    metadata columns (apy_yield, notes, csv_column_mapping_json, 6 reconcile/download watermarks,
    6 inherited_* columns) and transaction metadata (`superseded_by_tx_id` remapped in both
    forward and backward ID order, `reconcile_bridge_window`, `entry_source`, `reconcile_status`).
    """
    src_db = tmp_path / "p0_07_src.db"
    init_database(db_path=src_db)

    inh_ira = create_account(
        name="Inherited Trad IRA",
        account_type="traditional",
        institution="Fidelity",
        owner="person_1",
        is_inherited=True,
        inherited_rule="ten_year_annual_rmd",
        inherited_final_year=2034,
        inherited_death_year=2024,
        inherited_initial_divisor=22.4,
        db_path=src_db,
    )
    inh_stretch = create_account(
        name="Inherited Stretch IRA",
        account_type="traditional",
        institution="Schwab",
        owner="person_1",
        is_inherited=True,
        inherited_rule="lifetime_stretch",
        inherited_death_year=2023,
        inherited_recalc_spouse=True,
        db_path=src_db,
    )
    chk = create_account(
        name="High Yield Checking",
        account_type="checking",
        institution="Ally",
        apy_yield=0.0425,
        notes="Primary household operating account",
        csv_column_mapping={"date_col": "Post Date", "payee_col": "Merchant", "amount_col": "Amt"},
        db_path=src_db,
    )
    chk_id = int(chk["id"])

    with get_db_connection(db_path=src_db, write=True) as conn:
        conn.execute(
            """
            UPDATE accounts
            SET last_reconciled_date = '2026-01-31',
                last_statement_balance = 12345.67,
                last_download_start = '2026-01-01',
                last_download_end = '2026-01-31',
                last_download_ledger_bal = 12345.67,
                last_download_as_of = '2026-02-01'
            WHERE id = ?
            """,
            (chk_id,),
        )

    # Create forward-superseded pair (tx1 -> tx2) and backward-superseded pair (tx4 -> tx3)
    tx1 = create_transaction(
        account_id=chk_id,
        posted_date="2026-01-10",
        payee="Manual Coffee",
        amount=-6.50,
        category="dining",
        entry_source="user_entered",
        db_path=src_db,
    )
    tx2 = create_transaction(
        account_id=chk_id,
        posted_date="2026-01-11",
        payee="Posted Coffee",
        amount=-6.50,
        category="dining",
        entry_source="downloaded",
        db_path=src_db,
    )
    tx3 = create_transaction(
        account_id=chk_id,
        posted_date="2026-01-15",
        payee="Posted Utility",
        amount=-95.00,
        category="utilities",
        entry_source="downloaded",
        db_path=src_db,
    )
    tx4 = create_transaction(
        account_id=chk_id,
        posted_date="2026-01-14",
        payee="Manual Utility",
        amount=-95.00,
        category="utilities",
        entry_source="user_entered",
        db_path=src_db,
    )
    bridge_tx = create_transaction(
        account_id=chk_id,
        posted_date="2026-01-31",
        tx_type="balance_adjustment",
        payee="Statement Bridge",
        amount=100.00,
        entry_source="system_adjustment",
        reconcile_bridge_window="2026-01-01..2026-01-31",
        db_path=src_db,
    )
    with get_db_connection(db_path=src_db, write=True) as conn:
        conn.execute(
            "UPDATE transactions SET reconcile_status = 'superseded', superseded_by_tx_id = ? WHERE id = ?",
            (int(tx2["id"]), int(tx1["id"])),
        )
        conn.execute(
            "UPDATE transactions SET reconcile_status = 'superseded', superseded_by_tx_id = ? WHERE id = ?",
            (int(tx3["id"]), int(tx4["id"])),
        )

    exported = export_backup_dict(db_path=src_db)

    # Destination DB already has 1 existing account so ALL account/transaction IDs shift during merge!
    dst_db = tmp_path / "p0_07_dst.db"
    init_database(db_path=dst_db)
    existing_acct = create_account("Preexisting Savings", "savings", db_path=dst_db)
    create_transaction(
        account_id=existing_acct["id"],
        posted_date="2026-01-01",
        tx_type="opening_cash",
        amount=5000.0,
        db_path=dst_db,
    )

    merge_counts = import_backup_dict(exported, import_mode="merge", db_path=dst_db)
    assert merge_counts["accounts"] == 3
    assert merge_counts["transactions"] == 5

    dst_accts = {a["name"]: a for a in list_accounts(db_path=dst_db)}
    m_inh = dst_accts["Inherited Trad IRA"]
    assert m_inh["id"] != inh_ira["id"]
    assert m_inh["is_inherited"] is True
    assert m_inh["inherited_rule"] == "ten_year_annual_rmd"
    assert m_inh["inherited_final_year"] == 2034
    assert m_inh["inherited_death_year"] == 2024
    assert m_inh["inherited_recalc_spouse"] is False
    assert m_inh["inherited_initial_divisor"] == pytest.approx(22.4)

    m_stretch = dst_accts["Inherited Stretch IRA"]
    assert m_stretch["id"] != inh_stretch["id"]
    assert m_stretch["is_inherited"] is True
    assert m_stretch["inherited_rule"] == "lifetime_stretch"
    assert m_stretch["inherited_death_year"] == 2023
    assert m_stretch["inherited_recalc_spouse"] is True

    with get_db_connection(db_path=dst_db, write=False) as conn:
        m_chk_row = dict(
            conn.execute("SELECT * FROM accounts WHERE name = 'High Yield Checking'").fetchone()
        )
        assert m_chk_row["id"] != chk_id
        assert m_chk_row["apy_yield"] == pytest.approx(0.0425)
        assert m_chk_row["notes"] == "Primary household operating account"
        assert "Post Date" in m_chk_row["csv_column_mapping_json"]
        assert m_chk_row["last_reconciled_date"] == "2026-01-31"
        assert m_chk_row["last_statement_balance"] == pytest.approx(12345.67)
        assert m_chk_row["last_download_start"] == "2026-01-01"
        assert m_chk_row["last_download_end"] == "2026-01-31"
        assert m_chk_row["last_download_ledger_bal"] == pytest.approx(12345.67)
        assert m_chk_row["last_download_as_of"] == "2026-02-01"

        dst_tx_rows = {
            str(r["payee"]): dict(r)
            for r in conn.execute(
                "SELECT * FROM transactions WHERE account_id = ?", (m_chk_row["id"],)
            ).fetchall()
        }
        assert dst_tx_rows["Manual Coffee"]["entry_source"] == "user_entered"
        assert dst_tx_rows["Manual Coffee"]["reconcile_status"] == "superseded"
        assert dst_tx_rows["Manual Coffee"]["superseded_by_tx_id"] == dst_tx_rows["Posted Coffee"]["id"]
        assert dst_tx_rows["Manual Coffee"]["superseded_by_tx_id"] != int(tx2["id"])

        assert dst_tx_rows["Manual Utility"]["reconcile_status"] == "superseded"
        assert dst_tx_rows["Manual Utility"]["superseded_by_tx_id"] == dst_tx_rows["Posted Utility"]["id"]
        assert dst_tx_rows["Manual Utility"]["superseded_by_tx_id"] != int(tx3["id"])

        assert dst_tx_rows["Statement Bridge"]["entry_source"] == "system_adjustment"
        assert dst_tx_rows["Statement Bridge"]["reconcile_bridge_window"] == "2026-01-01..2026-01-31"
        assert int(bridge_tx["id"]) != dst_tx_rows["Statement Bridge"]["id"]

    # Invalid entry_source / reconcile_status / bool numeric in merge mode must raise ValueError
    for mut_key, mut_val in (
        ("entry_source", "bogus_source"),
        ("reconcile_status", "archived"),
        ("amount", True),
    ):
        bad_merge = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 99, "name": "Reject Acct", "account_type": "checking"}],
                "transactions": [
                    {
                        "id": 999,
                        "account_id": 99,
                        "posted_date": "2026-02-01",
                        "tx_type": "cash_out",
                        "payee": "Bad Row",
                        "amount": -10.0,
                        mut_key: mut_val,
                    }
                ],
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(bad_merge, import_mode="merge", db_path=dst_db)


def test_replace_without_external_id_export_merge_deduplicates_and_keeps_intra_batch_duplicates_distinct(
    tmp_path: Path,
) -> None:
    """
    M4 Challenger Defect 1 Regression: Verifies `replace` (without `external_id` or `fingerprint`)
    -> `export_backup_dict` -> `merge` deduplicates 100% on the same DB and across DBs with
    remapped `account_id`, while keeping identical intra-batch no-`external_id` rows distinct.
    """
    bk_no_ext = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [{"id": 1, "name": "Everyday Checking", "account_type": "checking"}],
            "transactions": [
                {
                    "account_id": 1,
                    "posted_date": "2026-03-10",
                    "tx_type": "cash_out",
                    "payee": "Morning Coffee",
                    "amount": -5.25,
                    "category": "dining",
                },
                {
                    "account_id": 1,
                    "posted_date": "2026-03-10",
                    "tx_type": "cash_out",
                    "payee": "Morning Coffee",
                    "amount": -5.25,
                    "category": "dining",
                },
                {
                    "account_id": 1,
                    "posted_date": "2026-03-11",
                    "tx_type": "cash_out",
                    "payee": "City Grocery",
                    "amount": -42.10,
                    "category": "groceries",
                },
            ],
        },
    }

    db1 = tmp_path / "m4_d1_src.db"
    rep_counts = import_backup_dict(bk_no_ext, import_mode="replace", db_path=db1)
    assert rep_counts["transactions"] == 3
    db1_txs = list_transactions(db_path=db1)
    assert len(db1_txs) == 3

    exp1 = export_backup_dict(db_path=db1)
    # Same-DB merge of exported backup must deduplicate 100%
    same_merge_exp = import_backup_dict(exp1, import_mode="merge", db_path=db1)
    assert same_merge_exp["skipped_duplicates"] == 3
    assert same_merge_exp["transactions"] == 0

    # Same-DB merge of raw no-external_id backup must also deduplicate 100%
    same_merge_raw = import_backup_dict(bk_no_ext, import_mode="merge", db_path=db1)
    assert same_merge_raw["skipped_duplicates"] == 3
    assert same_merge_raw["transactions"] == 0

    # Cross-DB merge where account_id remaps 1 -> 2
    db2 = tmp_path / "m4_d1_dst.db"
    init_database(db_path=db2)
    create_account("Preexisting Savings", "savings", db_path=db2)

    cross_1 = import_backup_dict(exp1, import_mode="merge", db_path=db2)
    assert cross_1["accounts"] == 1
    assert cross_1["transactions"] == 3
    assert cross_1["skipped_duplicates"] == 0

    # Second merge of same export into db2 must deduplicate 100%
    cross_2 = import_backup_dict(exp1, import_mode="merge", db_path=db2)
    assert cross_2["accounts"] == 0
    assert cross_2["transactions"] == 0
    assert cross_2["skipped_duplicates"] == 3

    # Export from db2 (with remapped account_id=2) merged back into db2 and db1 must also deduplicate 100%
    exp2 = export_backup_dict(db_path=db2)
    cross_loop_db2 = import_backup_dict(exp2, import_mode="merge", db_path=db2)
    assert cross_loop_db2["skipped_duplicates"] == 3
    assert cross_loop_db2["transactions"] == 0

    cross_loop_db1 = import_backup_dict(exp2, import_mode="merge", db_path=db1)
    assert cross_loop_db1["skipped_duplicates"] == 3
    assert cross_loop_db1["transactions"] == 0


def test_milestone_2b_legacy_sqlite_table_rebuild_synonym_dedup_system_immutability_and_4mode_backup(
    tmp_path: Path,
) -> None:
    import sqlite3
    from ebenezer.config import APP_VERSION, LEGACY_IMPORT_CATEGORY_ALIASES
    from ebenezer.db.categories_and_payees import (
        CANONICAL_SYSTEM_CATEGORY_KEYS,
        create_category_rule,
        delete_category_rule,
        list_category_rules,
        list_payee_rules,
        update_category_rule,
        upsert_category_rule,
    )
    from ebenezer.ingestion import import_csv_transactions

    # 1. Build a pre-Milestone-2b 0.10.0 SQLite DB with `spend_tier`-only `category_rules` + legacy synonyms
    legacy_db = tmp_path / "pre_m2b_household.db"
    init_database(db_path=legacy_db)
    raw = sqlite3.connect(str(legacy_db))
    try:
        raw.executescript(
            """
            DROP TABLE category_rules;
            CREATE TABLE category_rules (
                category_key TEXT PRIMARY KEY,
                display_name TEXT NOT NULL DEFAULT '',
                spend_tier TEXT NOT NULL DEFAULT 'essential',
                annual_max_dollars REAL,
                version INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );
            INSERT INTO accounts (id, name, account_type, owner, is_closed, version, updated_at)
            VALUES (1, 'Legacy Checking', 'checking', 'person_1', 0, 1, '2026-01-01T00:00:00Z'),
                   (2, 'Legacy 401k', 'traditional', 'person_1', 0, 1, '2026-01-01T00:00:00Z');
            INSERT INTO category_rules (category_key, display_name, spend_tier, annual_max_dollars, version, updated_at)
            VALUES ('medical', 'Doctor Bills', 'essential', 2500.0, 1, '2026-01-01T00:00:00Z'),
                   ('reimbursable_trip', 'Work Trip', 'ignore', NULL, 1, '2026-01-01T00:00:00Z'),
                   ('dining', 'Dining Out', 'discretionary', 3600.0, 2, '2026-01-01T00:00:00Z');
            INSERT INTO transactions (id, account_id, posted_date, tx_type, payee, amount, is_split, category, fingerprint, version, updated_at)
            VALUES (1, 1, '2026-01-02', 'opening_cash', 'Opening', 10000.0, 0, 'opening_balance', 'fp-leg-1', 1, '2026-01-02T00:00:00Z'),
                   (2, 1, '2026-01-15', 'cash_in', 'Payroll', 5000.0, 0, 'paycheck', 'fp-leg-2', 1, '2026-01-15T00:00:00Z'),
                   (3, 1, '2026-01-20', 'cash_out', 'Clinic', -250.0, 0, 'medical', 'fp-leg-3', 1, '2026-01-20T00:00:00Z'),
                   (4, 2, '2026-01-15', 'cash_in', 'Deferral', 900.0, 0, '401k_contribution', 'fp-leg-4', 1, '2026-01-15T00:00:00Z'),
                   (5, 1, '2026-01-25', 'cash_in', 'Split Pay', 4000.0, 1, 'split', 'fp-leg-5', 1, '2026-01-25T00:00:00Z');
            INSERT INTO transaction_splits (transaction_id, split_order, amount, category, memo)
            VALUES (5, 0, 4500.0, 'wages', 'Gross'),
                   (5, 1, -500.0, 'hsa_contribution', 'HSA');
            INSERT INTO payee_rules (match_pattern, normalized_payee, category, match_mode, source, version, updated_at)
            VALUES ('clinic', 'City Clinic', 'medical', 'contains', 'manual', 1, '2026-01-20T00:00:00Z');
            """
        )
        raw.commit()
    finally:
        raw.close()

    # Run `init_database` table-rebuild upgrade + synonym deduplication
    init_database(db_path=legacy_db)
    bak_files = list(tmp_path.glob(f"pre_m2b_household.db.bak.{APP_VERSION}*"))
    assert len(bak_files) == 1 and bak_files[0].stat().st_size > 0

    chk_conn = sqlite3.connect(str(legacy_db))
    try:
        cols = {r[1] for r in chk_conn.execute("PRAGMA table_info(category_rules)").fetchall()}
        assert {"category_key", "display_name", "flow_group", "tax_group", "annual_max_dollars", "is_system"} <= cols
        assert "spend_tier" not in cols
    finally:
        chk_conn.close()

    rules_map = {r["category_key"]: r for r in list_category_rules(db_path=legacy_db)}
    assert not (set(rules_map) & set(LEGACY_IMPORT_CATEGORY_ALIASES))
    assert sum(1 for r in rules_map.values() if int(r["is_system"]) == 1) == len(CANONICAL_SYSTEM_CATEGORY_KEYS)
    assert rules_map["reimbursable_trip"]["flow_group"] == "non_recurring"
    assert float(rules_map["healthcare"]["annual_max_dollars"]) == pytest.approx(2500.0)
    assert float(rules_map["dining"]["annual_max_dollars"]) == pytest.approx(3600.0)

    upgraded_txs = {t["payee"]: t for t in list_transactions(db_path=legacy_db)}
    assert upgraded_txs["Opening"]["category"] == "opening"
    assert upgraded_txs["Payroll"]["category"] == "salary"
    assert upgraded_txs["Clinic"]["category"] == "healthcare"
    assert upgraded_txs["Deferral"]["category"] == "contribution"
    assert [s["category"] for s in upgraded_txs["Split Pay"]["splits"]] == ["salary", "contribution"]
    assert list_payee_rules(db_path=legacy_db)[0]["category"] == "healthcare"

    # 2. Protected system immutability & Form 8606 reservation checks
    for sys_key in ("transfer", "contribution", "nondeductible_ira_contribution", "rmd", "dividend"):
        with pytest.raises(ValueError):
            create_category_rule(sys_key, flow_group="essential", db_path=legacy_db)
        with pytest.raises(ValueError):
            update_category_rule(sys_key, {"flow_group": "essential"}, db_path=legacy_db)
        with pytest.raises(ValueError):
            upsert_category_rule(sys_key, flow_group="essential", db_path=legacy_db)
        with pytest.raises(ValueError):
            delete_category_rule(sys_key, db_path=legacy_db)

    with pytest.raises(ValueError, match="form_8606_nondeductible_ira"):
        create_category_rule(
            "custom_ira_note",
            flow_group="other_inflow",
            tax_group="form_8606_nondeductible_ira",
            db_path=legacy_db,
        )

    # 3. 4-mode legacy `spend_tier` backup import + boundary CSV alias normalization
    legacy_backup = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [
                {"id": 1, "name": "Checking", "account_type": "checking", "owner": "person_1"},
                {"id": 2, "name": "Trad IRA", "account_type": "traditional", "owner": "person_1"},
            ],
            "category_rules": [
                {"category_key": "medical", "display_name": "Medical", "spend_tier": "essential", "annual_max_dollars": 1800.0},
                {"category_key": "work_exp", "display_name": "Work Exp", "spend_tier": "ignore", "annual_max_dollars": None},
            ],
            "transactions": [
                {"id": 1, "account_id": 1, "posted_date": "2026-02-01", "tx_type": "cash_in", "payee": "Employer", "amount": 4200.0, "category": "paycheck"},
                {"id": 2, "account_id": 1, "posted_date": "2026-02-03", "tx_type": "cash_out", "payee": "Doctor", "amount": -150.0, "category": "medical"},
                {"id": 3, "account_id": 2, "posted_date": "2026-02-05", "tx_type": "cash_in", "payee": "IRA Contrib", "amount": 1000.0, "category": "ira_contribution"},
            ],
        },
    }
    for idx, (mode, keep_rules) in enumerate(
        (("replace", False), ("merge", False), ("replace_accounts", False), ("replace_accounts", True))
    ):
        mode_db = tmp_path / f"m2b_4mode_{idx}.db"
        init_database(db_path=mode_db)
        if keep_rules:
            upsert_category_rule("groceries", flow_group="discretionary", annual_max_dollars=999.0, db_path=mode_db)
        import_backup_dict(
            legacy_backup,
            import_mode=mode,
            preserve_category_rules=keep_rules,
            db_path=mode_db,
        )
        m_rules = {r["category_key"]: r for r in list_category_rules(db_path=mode_db)}
        assert not (set(m_rules) & set(LEGACY_IMPORT_CATEGORY_ALIASES))
        assert m_rules["work_exp"]["flow_group"] == "non_recurring"
        if keep_rules:
            assert m_rules["groceries"]["flow_group"] == "discretionary"
        m_tx_cats = {t["payee"]: t["category"] for t in list_transactions(db_path=mode_db)}
        assert m_tx_cats == {"Employer": "salary", "Doctor": "healthcare", "IRA Contrib": "contribution"}

    csv_db = tmp_path / "m2b_csv_alias.db"
    init_database(db_path=csv_db)
    csv_chk = create_account("CSV Checking", "checking", db_path=csv_db)
    import_csv_transactions(
        csv_chk["id"],
        "Date,Payee,Amount,Category\n2026-03-01,Payroll Dept,3500.00,Wages\n2026-03-02,Dental Care,-180.00,Medical\n",
        db_path=csv_db,
    )
    csv_cats = {t["payee"]: t["category"] for t in list_transactions(db_path=csv_db)}
    assert csv_cats == {"Payroll Dept": "salary", "Dental Care": "healthcare"}


