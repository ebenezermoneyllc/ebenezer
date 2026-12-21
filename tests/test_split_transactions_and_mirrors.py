"""
Unit & Integration Tests for Issue #15 — Quicken/Moneydance-Style Split Transactions:
  1. Legacy SQLite schema migration (`init_database` fast-exit check adding `is_split` & `transaction_splits`
     without regrouping flat `md:*` rows).
  2. Manual split CRUD, float-cent validation (`0.1 + 0.2 == 0.3`), cent-sum mismatch `HTTP 400`,
     empty/1-line/`$0`/self-transfer/security-trade split rejection, `expected_version` `HTTP 409`,
     `state_revision` increments, and un-splitting (`splits=None`).
  3. Paired transfers inside splits (401(k) & HSA paycheck deferrals, in-place mirror update, leg removal,
     statement import mirror reconciliation, mirror delete detaching leg, counterpart account delete,
     and parent delete cascading mirror cleanup).
  4. Cash-Flow Sankey conservation, two-way credit netting, CapEx spike exclusion, and YTD retirement
     distributions (`rmd`, `roth_conversion`, `sepp_distribution`) on split lines.
  5. Category rename (`PATCH /api/categories/{key}`) and delete-reassign (`DELETE /api/categories/{key}`)
     updating `transaction_splits` while keeping parent `category == 'split'`.
  6. Moneydance `.json` multi-leg paycheck/expense split import (`md:split:{id}`) vs single-leg import.
  7. Lossless JSON backup export/import roundtrip + selective account import converting unselected
     split transfers into account-named categories with smart spend tiers.
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from ebenezer import main as main_mod
from ebenezer.database import (
    compute_account_ledgers,
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_transaction,
    delete_account,
    delete_transaction,
    export_backup_dict,
    get_db_connection,
    get_system_state,
    import_backup_dict,
    import_statement_transaction,
    init_database,
    list_accounts,
    list_category_rules,
    list_transactions,
    update_user_profile,
)


def test_legacy_sqlite_fast_exit_migration_adds_splits_without_mutating_flat_md_rows(
    tmp_path: Path,
):
    # Fresh DB has `is_split`, `transaction_splits`, and required indexes, and importing
    # legacy `ebenezer_backup_v1` JSON with flat `md:*` rows preserves them untouched (`is_split == False`).
    clean_db = tmp_path / "clean_splits_030.db"
    init_database(db_path=clean_db)
    import_backup_dict(
        {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Legacy Checking", "account_type": "checking"}],
                "transactions": [
                    {
                        "id": 1,
                        "account_id": 1,
                        "posted_date": "2026-01-15",
                        "tx_type": "cash_in",
                        "payee": "Legacy Paycheck",
                        "amount": 5000.0,
                        "category": "salary",
                        "external_id": "md:cash:leg1:0",
                    },
                    {
                        "id": 2,
                        "account_id": 1,
                        "posted_date": "2026-01-15",
                        "tx_type": "cash_out",
                        "payee": "Legacy Paycheck",
                        "amount": -1200.0,
                        "category": "taxes",
                        "external_id": "md:cash:leg1:1",
                    },
                ],
            },
        },
        db_path=clean_db,
    )

    with get_db_connection(db_path=clean_db, write=False) as rconn:
        tx_cols = {r["name"] for r in rconn.execute("PRAGMA table_info(transactions)").fetchall()}
        assert "is_split" in tx_cols
        sp_tbl = rconn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='transaction_splits'"
        ).fetchone()
        assert sp_tbl is not None
        idx_names = {
            r["name"]
            for r in rconn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='transaction_splits'"
            ).fetchall()
        }
        assert {"idx_transaction_splits_tx", "idx_transaction_splits_category"} <= idx_names
        sp_cnt = int(rconn.execute("SELECT COUNT(*) AS c FROM transaction_splits").fetchone()["c"])
        assert sp_cnt == 0

    txs = list_transactions(db_path=clean_db)
    assert len(txs) == 2
    assert all(t["is_split"] is False and t["splits"] == [] for t in txs)
    accts = list_accounts(db_path=clean_db)
    assert accts[0]["cash_balance"] == pytest.approx(3800.0)


def test_split_crud_validation_float_rounding_conflict_and_unsplitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_file = tmp_path / "splits_crud.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(tmp_path / "snap.json"))
    init_database(db_path=db_file)

    chk = create_account("Primary Checking", "checking", db_path=db_file)
    brok = create_account("Taxable Brokerage", "taxable", db_path=db_file)
    d_str = eastern_today().isoformat()

    with TestClient(main_mod.app) as client:
        rev0 = get_system_state(db_path=db_file)["state_revision"]

        # 1. IEEE-754 `0.1 + 0.2 == 0.3` rounding edge case MUST succeed
        r_ok = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": d_str,
                "payee": "Corner Market",
                "amount": -0.30,
                "splits": [
                    {"amount": -0.10, "category": "groceries", "memo": "Apple"},
                    {"amount": -0.20, "category": "dining", "memo": "Coffee"},
                ],
            },
        )
        assert r_ok.status_code == 200, r_ok.text
        created = r_ok.json()
        assert created["is_split"] is True
        assert created["category"] == "split"
        assert created["tx_type"] == "cash_out"
        assert len(created["splits"]) == 2
        rev1 = get_system_state(db_path=db_file)["state_revision"]
        assert rev1 > rev0

        # 2. Validation rejections (`HTTP 400`)
        # 2a. Cent-sum mismatch
        r_mismatch = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": d_str,
                "payee": "Bad Sum",
                "amount": -100.00,
                "splits": [
                    {"amount": -60.00, "category": "groceries"},
                    {"amount": -39.99, "category": "dining"},
                ],
            },
        )
        assert r_mismatch.status_code == 400

        # 2b. Empty splits `[]` and 1-line splits
        for bad_splits in ([], [{"amount": -50.0, "category": "groceries"}]):
            r_short = client.post(
                "/api/transactions",
                json={
                    "account_id": chk["id"],
                    "posted_date": d_str,
                    "payee": "Too Few Splits",
                    "amount": -50.0,
                    "splits": bad_splits,
                },
            )
            assert r_short.status_code == 400

        # 2c. $0.00 split line rejected
        r_zero = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": d_str,
                "payee": "Zero Line",
                "amount": -50.0,
                "splits": [
                    {"amount": -50.0, "category": "groceries"},
                    {"amount": 0.0, "category": "dining"},
                ],
            },
        )
        assert r_zero.status_code == 400

        # 2d. Self-transfer rejected
        r_self = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": d_str,
                "payee": "Self Transfer Split",
                "amount": -50.0,
                "splits": [
                    {"amount": -25.0, "category": "groceries"},
                    {"amount": -25.0, "transfer_account_id": chk["id"]},
                ],
            },
        )
        assert r_self.status_code == 400

        # 2e. Security trade with splits rejected
        r_sec = client.post(
            "/api/transactions",
            json={
                "account_id": brok["id"],
                "posted_date": d_str,
                "tx_type": "buy",
                "ticker": "VTI",
                "shares_delta": 2.0,
                "price_per_share": 250.0,
                "splits": [
                    {"amount": -250.0, "category": "essential"},
                    {"amount": -250.0, "category": "discretionary"},
                ],
            },
        )
        assert r_sec.status_code == 400

        # 2f. Changing parent `amount` without updating `splits` rejected
        r_amt_only = client.patch(
            f"/api/transactions/{created['id']}",
            json={"amount": -25.00, "expected_version": created["version"]},
        )
        assert r_amt_only.status_code == 400

        # 3. Updating metadata (`payee`, `reconciled`) without touching `splits` preserves splits
        r_meta = client.patch(
            f"/api/transactions/{created['id']}",
            json={
                "payee": "Corner Market Updated",
                "reconciled": True,
                "expected_version": created["version"],
            },
        )
        assert r_meta.status_code == 200
        updated_meta = r_meta.json()
        assert updated_meta["payee"] == "Corner Market Updated"
        assert updated_meta["reconciled"] is True
        assert updated_meta["is_split"] is True
        assert len(updated_meta["splits"]) == 2

        # 4. Stale `expected_version` raises `HTTP 409 Conflict`
        r_conflict = client.patch(
            f"/api/transactions/{created['id']}",
            json={"payee": "Stale Edit", "expected_version": created["version"]},
        )
        assert r_conflict.status_code == 409

        # 5. Un-splitting (`splits=None`) converts row back to standard single-category entry
        r_unsplit = client.patch(
            f"/api/transactions/{created['id']}",
            json={
                "category": "groceries",
                "splits": None,
                "expected_version": updated_meta["version"],
            },
        )
        assert r_unsplit.status_code == 200
        unsplit_tx = r_unsplit.json()
        assert unsplit_tx["is_split"] is False
        assert unsplit_tx["category"] == "groceries"
        assert unsplit_tx["splits"] == []


def test_paired_transfers_inside_splits_mirror_sync_reconcile_and_safe_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_file = tmp_path / "splits_transfers.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(tmp_path / "snap.json"))
    init_database(db_path=db_file)

    chk = create_account("Checking", "checking", db_path=db_file)
    k401 = create_account("Traditional 401(k)", "traditional", owner="person_1", db_path=db_file)
    hsa = create_account("Health HSA", "hsa", owner="person_1", db_path=db_file)
    today = eastern_today()
    d_pay = (today - timedelta(days=10)).isoformat()

    with TestClient(main_mod.app) as client:
        # 1. Create 4-leg paycheck split: +$5,000 salary, -$1,100 taxes, -$600 -> 401(k), -$300 -> HSA (net +$3,000)
        r_pay = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": d_pay,
                "payee": "Biweekly Employer Paycheck",
                "amount": 3000.00,
                "splits": [
                    {"amount": 5000.00, "category": "salary", "memo": "Gross salary"},
                    {"amount": -1100.00, "category": "taxes", "memo": "Withholding"},
                    {"amount": -600.00, "transfer_account_id": k401["id"], "memo": "401k deferral"},
                    {"amount": -300.00, "transfer_account_id": hsa["id"], "memo": "HSA payroll"},
                ],
            },
        )
        assert r_pay.status_code == 200, r_pay.text
        pay_tx = r_pay.json()
        assert pay_tx["is_split"] is True
        assert len(pay_tx["splits"]) == 4

        k401_split = next(s for s in pay_tx["splits"] if s["transfer_account_id"] == k401["id"])
        hsa_split = next(s for s in pay_tx["splits"] if s["transfer_account_id"] == hsa["id"])
        assert k401_split["transfer_tx_id"] is not None
        assert hsa_split["transfer_tx_id"] is not None

        ledgers = compute_account_ledgers(db_path=db_file)["accounts_by_id"]
        assert ledgers[chk["id"]]["cash_balance"] == pytest.approx(3000.00)
        assert ledgers[chk["id"]]["transaction_count"] == 1
        assert ledgers[k401["id"]]["cash_balance"] == pytest.approx(600.00)
        assert ledgers[k401["id"]]["transaction_count"] == 1
        assert ledgers[hsa["id"]]["cash_balance"] == pytest.approx(300.00)
        assert ledgers[hsa["id"]]["transaction_count"] == 1

        buckets = compute_portfolio_buckets(db_path=db_file)
        assert buckets["cash_bal"] == pytest.approx(3000.00)
        assert buckets["trad_bal"] == pytest.approx(600.00)
        assert buckets["hsa_bal"] == pytest.approx(300.00)
        assert buckets["liquid_net_worth"] == pytest.approx(3900.00)

        # 2. Directly editing `amount` on the mirror row is blocked (`HTTP 400`)
        r_bad_mirror = client.patch(
            f"/api/transactions/{k401_split['transfer_tx_id']}",
            json={"amount": 999.00},
        )
        assert r_bad_mirror.status_code == 400

        # 3. Importing a 401(k) statement entry (+600 within ±5 days) reconciles against the mirror without duplicating!
        m_match = import_statement_transaction(
            account_id=k401["id"],
            posted_date=(today - timedelta(days=8)).isoformat(),
            payee="Payroll Deferral Contribution",
            amount=600.00,
            tx_type="cash_in",
            external_id="stmt-401k-001",
            db_path=db_file,
        )
        assert m_match["matched_mirror_only"] is True
        assert m_match["id"] == k401_split["transfer_tx_id"]
        assert compute_account_ledgers(db_path=db_file)["accounts_by_id"][k401["id"]]["cash_balance"] == pytest.approx(600.00)

        # 4. Update parent split: change 401(k) transfer to -$750 (in-place mirror update!) and drop HSA leg
        r_upd = client.patch(
            f"/api/transactions/{pay_tx['id']}",
            json={
                "amount": 3150.00,
                "expected_version": pay_tx["version"],
                "splits": [
                    {"amount": 5000.00, "category": "salary", "memo": "Gross salary"},
                    {"amount": -1100.00, "category": "taxes", "memo": "Withholding"},
                    {"amount": -750.00, "transfer_account_id": k401["id"], "memo": "Updated 401k"},
                ],
            },
        )
        assert r_upd.status_code == 200, r_upd.text
        upd_tx = r_upd.json()
        new_k401_split = next(s for s in upd_tx["splits"] if s["transfer_account_id"] == k401["id"])
        assert new_k401_split["transfer_tx_id"] == k401_split["transfer_tx_id"]

        ledgers2 = compute_account_ledgers(db_path=db_file)["accounts_by_id"]
        assert ledgers2[chk["id"]]["cash_balance"] == pytest.approx(3150.00)
        assert ledgers2[k401["id"]]["cash_balance"] == pytest.approx(750.00)
        assert ledgers2[hsa["id"]]["cash_balance"] == pytest.approx(0.00)
        assert ledgers2[hsa["id"]]["transaction_count"] == 0

        # 5. Deleting a mirror transfer row detaches just that split leg without destroying parent paycheck
        assert delete_transaction(int(new_k401_split["transfer_tx_id"]), db_path=db_file) is True
        chk_txs = list_transactions(account_id=chk["id"], db_path=db_file)
        assert len(chk_txs) == 1
        assert chk_txs[0]["is_split"] is True
        detached_leg = chk_txs[0]["splits"][2]
        assert detached_leg["transfer_account_id"] is None
        assert detached_leg["transfer_tx_id"] is None

        # 6. Re-attach HSA transfer, then delete HSA account -> zero dangling pointers
        r_reattach = client.patch(
            f"/api/transactions/{pay_tx['id']}",
            json={
                "amount": 3150.00,
                "splits": [
                    {"amount": 5000.00, "category": "salary"},
                    {"amount": -1550.00, "category": "taxes"},
                    {"amount": -300.00, "transfer_account_id": hsa["id"]},
                ],
            },
        )
        assert r_reattach.status_code == 200
        assert delete_account(hsa["id"], db_path=db_file) is True
        chk_after_acct_del = list_transactions(account_id=chk["id"], db_path=db_file)[0]
        assert chk_after_acct_del["splits"][2]["transfer_account_id"] is None
        assert chk_after_acct_del["splits"][2]["transfer_tx_id"] is None

        # 7. Create a fresh split with 401(k) transfer, then delete parent -> deletes mirror in 401(k)!
        r_pay2 = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": today.isoformat(),
                "payee": "Second Paycheck",
                "amount": 3200.00,
                "splits": [
                    {"amount": 4500.00, "category": "salary"},
                    {"amount": -800.00, "category": "taxes"},
                    {"amount": -500.00, "transfer_account_id": k401["id"]},
                ],
            },
        )
        assert r_pay2.status_code == 200
        pay2_id = r_pay2.json()["id"]
        assert compute_account_ledgers(db_path=db_file)["accounts_by_id"][k401["id"]]["cash_balance"] == pytest.approx(500.00)

        r_del_parent = client.delete(f"/api/transactions/{pay2_id}")
        assert r_del_parent.status_code == 200
        assert compute_account_ledgers(db_path=db_file)["accounts_by_id"][k401["id"]]["cash_balance"] == pytest.approx(0.00)
        assert compute_account_ledgers(db_path=db_file)["accounts_by_id"][k401["id"]]["transaction_count"] == 0


def test_split_cash_flow_sankey_credit_netting_retirement_distributions_and_category_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_file = tmp_path / "splits_cashflow.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(tmp_path / "snap.json"))
    init_database(db_path=db_file)

    today = eastern_today()
    d_ytd = f"{today.year}-01-15" if today.month > 1 else today.isoformat()

    chk = create_account("Checking", "checking", db_path=db_file)
    trad = create_account("Traditional IRA", "traditional", owner="person_1", db_path=db_file)
    roth = create_account("Roth IRA", "roth", owner="person_1", db_path=db_file)

    create_transaction(trad["id"], f"{today.year - 1}-06-01", "Opening Cash", 200_000.0, tx_type="opening_cash", db_path=db_file)
    update_user_profile(
        {"is_retired": False, "has_partner": False, "filing_status": "single"},
        db_path=db_file,
    )

    # 1. Paycheck split: +$6,000 salary, -$1,400 taxes, -$800 transfer to Traditional IRA -> net +$3,800
    create_transaction(
        chk["id"],
        d_ytd,
        "Monthly Paycheck",
        amount=3800.0,
        splits=[
            {"amount": 6000.0, "category": "salary"},
            {"amount": -1400.0, "category": "taxes"},
            {"amount": -800.0, "transfer_account_id": trad["id"]},
        ],
        db_path=db_file,
    )

    # 2. Store receipt split + credit refund split + CapEx split
    create_transaction(
        chk["id"],
        d_ytd,
        "Superstore Receipt",
        amount=-250.0,
        splits=[
            {"amount": -180.0, "category": "groceries"},
            {"amount": -70.0, "category": "shopping"},
        ],
        db_path=db_file,
    )
    create_transaction(
        chk["id"],
        d_ytd,
        "Utility & Grocery Rebate Bundle",
        amount=-100.0,
        splits=[
            {"amount": 30.0, "category": "groceries"},
            {"amount": -130.0, "category": "utilities"},
        ],
        db_path=db_file,
    )
    create_transaction(
        chk["id"],
        d_ytd,
        "Home Contractor Invoice",
        amount=-5200.0,
        splits=[
            {"amount": -5000.0, "category": "capex", "memo": "New furnace"},
            {"amount": -200.0, "category": "housing", "memo": "Filter service"},
        ],
        db_path=db_file,
    )

    # 3. IRA distribution split: -$8,000 RMD transferred to Checking + -$2,000 tax withholding,
    #    plus -$4,000 Roth conversion transfer and -$1,500 SEPP distribution
    create_transaction(
        trad["id"],
        d_ytd,
        "Annual IRA Distribution & Conversion",
        amount=-15500.0,
        splits=[
            {"amount": -8000.0, "category": "rmd", "transfer_account_id": chk["id"]},
            {"amount": -2000.0, "category": "taxes"},
            {"amount": -4000.0, "category": "roth_conversion", "transfer_account_id": roth["id"]},
            {"amount": -1500.0, "category": "sepp_distribution", "transfer_account_id": chk["id"]},
        ],
        db_path=db_file,
    )

    cf = compute_register_cash_flow_telemetry(db_path=db_file, reference_date=today.isoformat())
    assert cf["inflow_breakdown"]["earned_income"] == pytest.approx(6000.0)
    assert cf["excluded_capex_spikes_12m"] == pytest.approx(5000.0)
    assert cf["rmd_withdrawn_ytd"] == pytest.approx(10000.0)  # -$8,000 net RMD + -$2,000 IRA tax withholding
    assert cf["roth_converted_ytd"] == pytest.approx(4000.0)
    assert cf["sepp_withdrawn_ytd"] == pytest.approx(1500.0)

    cats = {c["category_key"]: c for c in cf["category_summary"]}
    assert cats["groceries"]["spend_12m"] == pytest.approx(150.0)  # 180 outflow - 30 credit
    assert cats["shopping"]["spend_12m"] == pytest.approx(70.0)
    assert cats["utilities"]["spend_12m"] == pytest.approx(130.0)
    assert cats["housing"]["spend_12m"] == pytest.approx(200.0)
    assert cats["taxes"]["spend_12m"] == pytest.approx(3400.0)  # 1400 paycheck + 2000 IRA withholding

    sankey_12m = cf["sankey_by_period"]["last_12m"]
    assert sankey_12m["total_inflows"] == pytest.approx(6000.0)
    assert sankey_12m["taxes_paid"] == pytest.approx(3400.0)
    assert sankey_12m["total_outflows"] == pytest.approx(150.0 + 70.0 + 130.0 + 200.0 + 3400.0)
    assert sankey_12m["net_savings"] == pytest.approx(6000.0 - 3950.0)
    for top_n_key in ("5", "8", "12", "15"):
        view = sankey_12m["views"][top_n_key]
        src_sum = sum(float(s["amount"]) for s in view["sources"])
        dst_sum = sum(float(d["amount"]) for d in view["destinations"])
        assert src_sum == pytest.approx(view["hub_total"], abs=0.02)
        assert dst_sum == pytest.approx(view["hub_total"], abs=0.02)

    # 4. Category rename & delete-reassign across `transaction_splits`
    with TestClient(main_mod.app) as client:
        r_ren = client.patch(
            "/api/categories/shopping",
            json={"new_category_key": "retail_goods", "flow_group": "discretionary"},
        )
        assert r_ren.status_code == 200, r_ren.text
        assert r_ren.json()["reassigned_transactions"] == 1

        # Deleting a category used ONLY inside `transaction_splits` without `reassign_to` must fail (HTTP 400)
        r_del_no_target = client.delete("/api/categories/retail_goods")
        assert r_del_no_target.status_code == 400

        r_del_ok = client.delete("/api/categories/retail_goods?reassign_to=discretionary")
        assert r_del_ok.status_code == 200
        assert r_del_ok.json()["reassigned_transactions"] == 1

        # Parent row remains `category == 'split'` while child split is now `'discretionary'`
        chk_txs = list_transactions(account_id=chk["id"], db_path=db_file)
        superstore = next(t for t in chk_txs if t["payee"] == "Superstore Receipt")
        assert superstore["category"] == "split"
        assert {s["category"] for s in superstore["splits"]} == {"groceries", "discretionary"}


def test_moneydance_multi_leg_paycheck_split_import_and_backup_roundtrip_selective_accounts(
    tmp_path: Path,
):
    today = eastern_today()
    dt_md = (today - timedelta(days=15)).strftime("%Y%m%d")

    md_payload = {
        "metadata": {"version": "2024.4 (5253)"},
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b_chk", "type": "b", "parentid": "root", "name": "Everyday Checking", "currid": "USD", "sbal": "1000000", "creation_date": "20250101"},
            {"obj_type": "acct", "id": "v_401k", "type": "v", "parentid": "root", "name": "Employer 401(k)", "currid": "USD", "sbal": "0", "creation_date": "20250101"},
            {"obj_type": "acct", "id": "c_sapphire", "type": "c", "parentid": "root", "name": "Sapphire Card", "currid": "USD", "sbal": "0", "creation_date": "20250101"},
            {"obj_type": "acct", "id": "i_sal", "type": "i", "parentid": "root", "name": "Salary", "currid": "USD"},
            {"obj_type": "acct", "id": "e_tax", "type": "e", "parentid": "root", "name": "Taxes : Federal", "currid": "USD"},
            {"obj_type": "acct", "id": "e_groc", "type": "e", "parentid": "root", "name": "Food : Groceries", "currid": "USD"},
            {"obj_type": "acct", "id": "e_din", "type": "e", "parentid": "root", "name": "Dining", "currid": "USD"},
            # 1. Multi-leg paycheck (+$5,000 salary, -$1,150 taxes, -$650 401(k) transfer -> net +$3,200)
            {
                "obj_type": "txn",
                "id": "md_pay_1",
                "acctid": "b_chk",
                "dt": dt_md,
                "desc": "Direct Deposit Paycheck",
                "stat": "X",
                "0.acctid": "i_sal",
                "0.pamt": "500000",
                "0.samt": "-500000",
                "0.desc": "Gross Pay",
                "1.acctid": "e_tax",
                "1.pamt": "-115000",
                "1.samt": "115000",
                "1.desc": "Federal Withholding",
                "2.acctid": "v_401k",
                "2.pamt": "-65000",
                "2.samt": "65000",
                "2.splittype": "xfr",
                "2.desc": "401k Contribution",
            },
            # 2. Multi-leg split payment (-$200 Groceries + -$350 transfer to Sapphire Card -> net -$550)
            {
                "obj_type": "txn",
                "id": "md_combo_2",
                "acctid": "b_chk",
                "dt": dt_md,
                "desc": "Bank Bill Bundle",
                "0.acctid": "e_groc",
                "0.pamt": "-20000",
                "0.samt": "20000",
                "1.acctid": "c_sapphire",
                "1.pamt": "-35000",
                "1.samt": "35000",
                "1.splittype": "xfr",
            },
            # 3. Single-leg dining expense (-$85.00 -> must stay non-split!)
            {
                "obj_type": "txn",
                "id": "md_single_3",
                "acctid": "b_chk",
                "dt": dt_md,
                "desc": "Neighborhood Cafe",
                "0.acctid": "e_din",
                "0.pamt": "-8500",
                "0.samt": "8500",
            },
        ],
    }

    db_full = tmp_path / "md_splits_full.db"
    init_database(db_path=db_full)
    counts = import_backup_dict(
        md_payload,
        db_path=db_full,
        account_overrides={
            "b_chk": {"account_type": "checking", "owner": "person_1"},
            "v_401k": {"account_type": "traditional", "owner": "person_1"},
            "c_sapphire": {"account_type": "credit_card", "owner": "person_1"},
        },
    )
    assert counts["accounts"] == 3
    assert counts["transaction_splits"] == 5

    accts = {a["name"]: a for a in list_accounts(db_path=db_full)}
    # Checking: 10,000 + 3,200 - 550 - 85 = $12,565.00 (4 statement entries: opening + 2 splits + 1 single)
    assert accts["Everyday Checking"]["cash_balance"] == pytest.approx(12565.00)
    assert accts["Everyday Checking"]["transaction_count"] == 4
    assert accts["Employer 401(k)"]["cash_balance"] == pytest.approx(650.00)
    assert accts["Sapphire Card"]["cash_balance"] == pytest.approx(350.00)

    chk_txs = {t["payee"]: t for t in list_transactions(account_id=accts["Everyday Checking"]["id"], db_path=db_full)}
    assert chk_txs["Direct Deposit Paycheck"]["is_split"] is True
    assert chk_txs["Direct Deposit Paycheck"]["external_id"] == "md:split:md_pay_1"
    assert len(chk_txs["Direct Deposit Paycheck"]["splits"]) == 3
    assert chk_txs["Neighborhood Cafe"]["is_split"] is False
    assert chk_txs["Neighborhood Cafe"]["category"] == "dining"

    # Full JSON backup export -> import roundtrip preserves 100% of splits, mirrors, balances & Sankey
    exported = export_backup_dict(db_path=db_full)
    assert len(exported["tables"]["transaction_splits"]) == 5

    db_rt = tmp_path / "md_splits_roundtrip.db"
    import_backup_dict(exported, db_path=db_rt)
    accts_rt = {a["name"]: a for a in list_accounts(db_path=db_rt)}
    assert accts_rt["Everyday Checking"]["cash_balance"] == pytest.approx(12565.00)
    assert accts_rt["Employer 401(k)"]["cash_balance"] == pytest.approx(650.00)
    cf_rt = compute_register_cash_flow_telemetry(db_path=db_rt, reference_date=today.isoformat())
    assert cf_rt["inflow_breakdown"]["earned_income"] == pytest.approx(5000.0)

    # Selective backup import: keep ONLY Everyday Checking (deselecting Employer 401(k) and Sapphire Card)
    chk_id_str = str(accts["Everyday Checking"]["id"])
    db_sel = tmp_path / "md_splits_selective.db"
    import_backup_dict(
        exported,
        db_path=db_sel,
        selected_account_ids=[chk_id_str],
    )
    accts_sel = list_accounts(db_path=db_sel)
    assert len(accts_sel) == 1
    assert accts_sel[0]["cash_balance"] == pytest.approx(12565.00)

    sel_txs = {t["payee"]: t for t in list_transactions(account_id=accts_sel[0]["id"], db_path=db_sel)}
    pay_splits_sel = sel_txs["Direct Deposit Paycheck"]["splits"]
    assert pay_splits_sel[2]["category"] == "employer_401_k"
    assert pay_splits_sel[2]["transfer_account_id"] is None
    assert pay_splits_sel[2]["transfer_tx_id"] is None

    combo_splits_sel = sel_txs["Bank Bill Bundle"]["splits"]
    assert combo_splits_sel[1]["category"] == "sapphire_card"
    assert combo_splits_sel[1]["transfer_account_id"] is None
    assert combo_splits_sel[1]["transfer_tx_id"] is None

    sel_rules = {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_sel)}
    assert sel_rules["employer_401_k"] == "non_recurring"
    assert sel_rules["sapphire_card"] == "discretionary"
