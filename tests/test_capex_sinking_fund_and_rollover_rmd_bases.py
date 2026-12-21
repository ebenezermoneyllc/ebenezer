"""
Hermetic Unit & API Oracle Tests for Sub-batch 2A-2:
  - P0-1 & P1-1: Repeating CapEx sinking-fund hold-until-complete & uncapped max_cycles=None parity
  - P1-2 & P2-3: CapEx completion detaching/guards, transfer/$0/split/sign detach, reconcile cost sync & restore
  - P0-6: Unpriced 401(k)/CIT shares_in pre-commit guard & tax-sheltered opening unit_price preservation
  - P0-3: Mid-year closed 401(k) cash rollover & open 401(k)/IRA in-kind shares_in rollover Dec-31 RMD conservation
  - P1-3, P1-4, P1-5, P2-2, P2-4: transactions.csv bucket/closed/exact:, negative interest SQL bucket,
    consolidation built-in tier + superseded rewrite, category DELETE expected_version 409, account whitespace & 0.8.0 date guard
  - P1-14, P1-19, P1-20, P1-22, P2-10, B-Proj-3: What-If +$1 ex-CapEx Δtarget_fi == +$1/swr_dec & save-datafile paycheck
    persistence, foreground waiter joining superseded ?prewarm=1 returning non-torn R2 payload + secrets/metadata cache key,
    gdrive_sync_path clearing & non-default sole-file state_revision monotonicity, EXPLAIN QUERY PLAN reverse PK seeks,
    PollTriggerRequest validation, and projections-schedule.csv QCD_Distribution + Unfunded_Shortfall columns.
"""
from ebenezer.finance.date_utils import eastern_today

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import timedelta
import io
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Dict

from fastapi.testclient import TestClient
import pytest

from sample_fixtures import DEMO_DATA_FILE, load_sample_file, shift_sample_dates
from ebenezer.capex_engine import (
    add_years_clamped,
    build_lumpy_capex_schedule,
    calculate_normalized_run_rate,
    compute_capex_sinking_fund_telemetry,
    evaluate_capex_item_sinking_fund,
    is_capex_item_active_for_run_rate,
)
from ebenezer.config import DecumulationKeys
from ebenezer.database import (
    apply_category_consolidation,
    compute_account_ledgers,
    compute_overview_sankey,
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_capex_item,
    create_category_rule,
    create_transaction,
    export_backup_dict,
    get_db_connection,
    get_latest_and_prev_ticker_prices,
    get_market_strip_quotes,
    get_system_state,
    get_user_profile,
    import_statement_transaction,
    init_database,
    list_accounts,
    list_capex_items,
    list_category_rules,
    list_transactions,
    preview_account_reconcile,
    preview_category_consolidation,
    reconcile_account,
    restore_transaction,
    update_account,
    update_capex_item,
    update_transaction,
    update_user_profile,
)
from ebenezer.ingestion import import_ofx_transactions
from ebenezer.datafile_manager import (
    DEFAULT_DATAFILE_SLUG,
    create_datafile,
    delete_datafile,
    duplicate_datafile,
    ensure_demo_datafile,
    list_datafiles,
    rename_datafile,
    resolve_active_db_path,
)
from ebenezer.finance.tax_engine import get_rmd_factor
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded, refresh_all_market_data
from ebenezer.secrets_store import SECRETS_FILENAME
from ebenezer.snapshot_sync import (
    _dashboard_payload_cache_key,
    build_complete_dashboard_payload,
    clear_dashboard_payload_cache,
)
from ebenezer.ticker_metadata import get_runtime_ticker_metadata_path


# ---------------------------------------------------------------------------
# 1. P0-1 & P1-1: Repeating CapEx Sinking Fund Hold-Until-Complete & Run-Rate Parity
# ---------------------------------------------------------------------------


def test_p0_1_p1_1_repeating_capex_sinking_fund_hold_and_run_rate_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "p0_1_capex.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)

    today = eastern_today()
    chk = create_account("Checking", "checking", owner="person_1", db_path=db_path)
    create_transaction(
        chk["id"],
        (today - timedelta(days=360)).isoformat(),
        "Opening Cash",
        50_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_path,
    )

    # P1-1: Historical 2020-05-01 repeating item (recurrence_years=5, max_cycles=None) stays active in current year
    hist_yr = today.year - 6
    hist_item = {
        "id": 77,
        "name": "Exterior Paint",
        "origin_type": "pre_existing_asset",
        "funding_source": "standard",
        "owner": "person_1",
        "funding_account_id": chk["id"],
        "cost": -15_000.0,
        "start_year": hist_yr,
        "target_date": f"{hist_yr}-05-01",
        "created_date": f"{hist_yr}-05-01",
        "recurrence_years": 5,
        "max_cycles": None,
        "end_year": None,
        "ongoing_annual_spend_delta": 0.0,
        "is_retired": False,
    }
    assert is_capex_item_active_for_run_rate(hist_item, current_year=today.year) is True
    rr = calculate_normalized_run_rate(
        core_annual_spend=60_000.0,
        essential_spend=45_000.0,
        discretionary_spend=15_000.0,
        capex_items=[hist_item],
        current_year=today.year,
    )
    assert rr["amortized_capex_annual"] == pytest.approx(15_000.0 / 5.0)
    sched = build_lumpy_capex_schedule(
        capex_items=[hist_item],
        start_year=today.year,
        horizon_years=25,
        current_age=50,
    )
    trigger_years = [row["year"] for row in sched if row["capex_outflow"] > 0.0]
    assert len(trigger_years) >= 4
    for yr in trigger_years:
        assert (yr - hist_yr) % 5 == 0

    # P0-1: Repeating pre_existing_asset & register_linked at due - 1d, due, and due + 14d
    origin_due_14d_ago = add_years_clamped(today - timedelta(days=14), -5)
    expected_due = add_years_clamped(origin_due_14d_ago, 5)

    with TestClient(app) as client:
        prior_tx = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": origin_due_14d_ago.isoformat(),
                "tx_type": "cash_out",
                "payee": "HVAC Installer",
                "amount": -12_000.0,
                "category": "housing",
                "capex_link": {
                    "enabled": True,
                    "name": "Heat Pump Compressor",
                    "recurrence_years": 5,
                    "funding_account_id": chk["id"],
                },
            },
        ).json()
        linked_item = list_capex_items(db_path=db_path)[0]
        pre_item = client.post(
            "/api/capex",
            json={
                "name": "Water Heater",
                "origin_type": "pre_existing_asset",
                "cost": -3_600.0,
                "target_date": origin_due_14d_ago.isoformat(),
                "recurrence_years": 5,
                "funding_account_id": chk["id"],
            },
        ).json()

        for item_dict, abs_cost in ((linked_item, 12_000.0), (pre_item, 3_600.0)):
            total_span = (expected_due - origin_due_14d_ago).days
            s_minus_1 = evaluate_capex_item_sinking_fund(
                item_dict, as_of_date=expected_due - timedelta(days=1)
            )
            assert s_minus_1["is_due_or_overdue"] is False
            assert s_minus_1["next_due_date"] == expected_due.isoformat()
            assert s_minus_1["accrued_reserve"] == pytest.approx(
                round(abs_cost * (total_span - 1) / total_span, 2)
            )

            for due_probe in (expected_due, expected_due + timedelta(days=14)):
                s_due = evaluate_capex_item_sinking_fund(item_dict, as_of_date=due_probe)
                assert s_due["accrued_reserve"] == pytest.approx(abs_cost)
                assert s_due["saving_progress_pct"] == pytest.approx(100.0)
                assert s_due["is_due_or_overdue"] is True
                assert s_due["next_due_date"] == expected_due.isoformat()

        accts_live = list_accounts(db_path=db_path)
        sf_tel = compute_capex_sinking_fund_telemetry(
            list_capex_items(db_path=db_path), accts_live, as_of_date=today
        )
        due_by_id = {int(d["id"]): d for d in sf_tel["due_capex_items"]}
        assert due_by_id[linked_item["id"]]["target_date"] == expected_due.isoformat()
        assert due_by_id[linked_item["id"]]["next_due_date"] == expected_due.isoformat()
        assert due_by_id[pre_item["id"]]["target_date"] == expected_due.isoformat()

        # Complete pre_item via POST /api/capex/{id}/complete -> cycle k+1 starts at 0%
        r_comp_pre = client.post(
            f"/api/capex/{pre_item['id']}/complete",
            json={"expected_version": pre_item["version"]},
        )
        assert r_comp_pre.status_code == 200, r_comp_pre.text
        done_pre = r_comp_pre.json()
        assert done_pre["accrued_reserve"] == pytest.approx(0.0)
        assert done_pre["saving_progress_pct"] == pytest.approx(0.0)
        assert done_pre["is_due_or_overdue"] is False
        assert done_pre["target_date"] == today.isoformat()
        assert done_pre["next_due_date"] == add_years_clamped(today, 5).isoformat()

        # Complete linked_item by linking a new purchase tx bought 5 days before today -> cycle k+1 accrues cleanly
        early_buy_dt = (today - timedelta(days=5)).isoformat()
        new_tx = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": early_buy_dt,
                "tx_type": "cash_out",
                "payee": "HVAC Replacement Co",
                "amount": -12_500.0,
                "category": "housing",
            },
        ).json()
        # Re-linking the OLD prior_tx must fail with 400
        r_same_old = client.post(
            f"/api/capex/{linked_item['id']}/complete",
            json={"linked_transaction_id": prior_tx["id"], "expected_version": linked_item["version"]},
        )
        assert r_same_old.status_code == 400

        r_comp_link = client.post(
            f"/api/capex/{linked_item['id']}/complete",
            json={"linked_transaction_id": new_tx["id"], "expected_version": linked_item["version"]},
        )
        assert r_comp_link.status_code == 200, r_comp_link.text
        done_link = r_comp_link.json()
        assert done_link["linked_transaction_id"] == new_tx["id"]
        assert done_link["cost"] == pytest.approx(-12_500.0)
        assert done_link["is_due_or_overdue"] is False
        assert done_link["next_due_date"] == add_years_clamped(today - timedelta(days=5), 5).isoformat()


# ---------------------------------------------------------------------------
# 2. P1-2 & P2-3: Unlinked Detach, Link Guards, Transfer/$0 Detach, Reconcile & Restore
# ---------------------------------------------------------------------------


def test_p1_2_p2_3_capex_detach_guards_reconcile_cost_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "p1_2_capex.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)

    today = eastern_today()
    dt_tx = (today - timedelta(days=20)).isoformat()
    chk = create_account("Checking", "checking", owner="person_1", db_path=db_path)
    sav = create_account("Savings", "savings", owner="person_1", db_path=db_path)
    tax = create_account("Brokerage", "taxable", owner="person_1", db_path=db_path)

    # P1-2(c): end_year < start_year rejected across create_capex_item & update_capex_item
    with pytest.raises(ValueError, match="end_year"):
        create_capex_item(
            name="Bad End Year",
            origin_type="planned_future",
            cost=-5_000.0,
            start_year=today.year + 2,
            end_year=today.year + 1,
            db_path=db_path,
        )
    valid_cap = create_capex_item(
        name="Valid Window",
        origin_type="planned_future",
        cost=-5_000.0,
        start_year=today.year + 2,
        end_year=today.year + 5,
        db_path=db_path,
    )
    with pytest.raises(ValueError, match="end_year"):
        update_capex_item(
            valid_cap["id"],
            {"end_year": today.year},
            expected_version=valid_cap["version"],
            db_path=db_path,
        )

    with TestClient(app) as client:
        # P1-2(a): Unlinked Mark completed on register_linked clears linked_transaction_id & sets pre_existing_asset
        reg_tx = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": dt_tx,
                "tx_type": "cash_out",
                "payee": "Solar Inverter",
                "amount": -4_200.0,
                "category": "housing",
                "capex_link": {"enabled": True, "name": "Solar Inverter", "recurrence_years": 10},
            },
        ).json()
        cap_inv = next(c for c in list_capex_items(db_path=db_path) if c["name"] == "Solar Inverter")
        r_unlinked = client.post(
            f"/api/capex/{cap_inv['id']}/complete",
            json={"completed_date": today.isoformat(), "expected_version": cap_inv["version"]},
        )
        assert r_unlinked.status_code == 200
        detached = r_unlinked.json()
        assert detached["origin_type"] == "pre_existing_asset"
        assert detached["linked_transaction_id"] is None

        # Editing the old register transaction must NOT pull target_date backward!
        update_transaction(
            reg_tx["id"],
            {"amount": -4_350.0, "posted_date": (today - timedelta(days=25)).isoformat()},
            db_path=db_path,
        )
        after_edit_inv = next(c for c in list_capex_items(db_path=db_path) if c["id"] == cap_inv["id"])
        assert after_edit_inv["target_date"] == today.isoformat()
        assert after_edit_inv["cost"] == pytest.approx(-4_200.0)

        # P1-2(b): Reject trade, split, transfer, opening_cash, superseded, and sign mismatch in complete_capex_item
        buy_tx = create_transaction(
            tax["id"],
            dt_tx,
            "Buy VTI",
            -1_000.0,
            tx_type="buy",
            ticker="VTI",
            shares_delta=4.0,
            price_per_share=250.0,
            db_path=db_path,
        )
        split_tx = create_transaction(
            chk["id"],
            dt_tx,
            "Split Store",
            -500.0,
            tx_type="cash_out",
            splits=[{"category": "housing", "amount": -300.0}, {"category": "groceries", "amount": -200.0}],
            db_path=db_path,
        )
        xfer_tx = create_transaction(
            chk["id"],
            dt_tx,
            "Xfer",
            -500.0,
            tx_type="transfer",
            transfer_account_id=sav["id"],
            db_path=db_path,
        )
        inflow_tx = create_transaction(
            chk["id"], dt_tx, "Bonus", 2_000.0, tx_type="cash_in", category="salary", db_path=db_path
        )
        for bad_tx_id in (buy_tx["id"], split_tx["id"], xfer_tx["id"], inflow_tx["id"]):
            resp_bad = client.post(
                f"/api/capex/{valid_cap['id']}/complete",
                json={"linked_transaction_id": bad_tx_id},
            )
            assert resp_bad.status_code == 400

        # Windfall item (cost > 0) rejects cash_out and preserves +abs(tx.amount) on cash_in
        windfall_cap = create_capex_item(
            name="Boat Sale Windfall",
            origin_type="planned_future",
            cost=18_000.0,
            start_year=today.year,
            db_path=db_path,
        )
        outflow_tx = create_transaction(
            chk["id"], dt_tx, "Expense", -18_000.0, tx_type="cash_out", category="housing", db_path=db_path
        )
        assert (
            client.post(
                f"/api/capex/{windfall_cap['id']}/complete",
                json={"linked_transaction_id": outflow_tx["id"]},
            ).status_code
            == 400
        )
        sale_inflow_tx = create_transaction(
            chk["id"], dt_tx, "Boat Buyer", 19_250.0, tx_type="cash_in", category="other_inflow", db_path=db_path
        )
        r_wf_ok = client.post(
            f"/api/capex/{windfall_cap['id']}/complete",
            json={"linked_transaction_id": sale_inflow_tx["id"]},
        )
        assert r_wf_ok.status_code == 200
        assert r_wf_ok.json()["cost"] == pytest.approx(19_250.0)

        # P1-2(c): Converting a register_linked transaction to transfer or $0 deletes stale capex_items row
        conv_tx = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": dt_tx,
                "tx_type": "cash_out",
                "payee": "Fence Contractor",
                "amount": -8_000.0,
                "category": "housing",
                "capex_link": {"enabled": True, "name": "Cedar Fence", "recurrence_years": 15},
            },
        ).json()
        assert any(c["name"] == "Cedar Fence" for c in list_capex_items(db_path=db_path))
        update_transaction(
            conv_tx["id"],
            {"tx_type": "transfer", "transfer_account_id": sav["id"]},
            db_path=db_path,
        )
        assert not any(c["name"] == "Cedar Fence" for c in list_capex_items(db_path=db_path))

        zero_tx = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": dt_tx,
                "tx_type": "cash_out",
                "payee": "Patio Pavers",
                "amount": -6_000.0,
                "category": "housing",
                "capex_link": {"enabled": True, "name": "Patio Pavers", "recurrence_years": 20},
            },
        ).json()
        assert any(c["name"] == "Patio Pavers" for c in list_capex_items(db_path=db_path))
        update_transaction(zero_tx["id"], {"amount": 0.0}, db_path=db_path)
        assert not any(c["name"] == "Patio Pavers" for c in list_capex_items(db_path=db_path))

        # P2-3: Near-amount reconcile syncs capex_items.cost & target_date; restore_transaction restores both
        rec_dt_manual = (today - timedelta(days=12)).isoformat()
        rec_dt_dl = (today - timedelta(days=11)).isoformat()
        manual_roof = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": rec_dt_manual,
                "tx_type": "cash_out",
                "payee": "Apex Roofing",
                "amount": -15_000.0,
                "category": "housing",
                "capex_link": {"enabled": True, "name": "Apex Roof", "recurrence_years": 25},
            },
        ).json()
        dl_roof = import_statement_transaction(
            account_id=chk["id"],
            posted_date=rec_dt_dl,
            amount=-15_045.0,
            payee="APEX ROOFING LLC",
            external_id="dl-apex-roof-1",
            db_path=db_path,
        )
        reconcile_account(
            account_id=chk["id"],
            window_start=(today - timedelta(days=15)).isoformat(),
            window_end=today.isoformat(),
            pair_overrides=[{"downloaded_tx_id": dl_roof["id"], "user_tx_id": manual_roof["id"]}],
            db_path=db_path,
        )
        cap_after_rec = next(c for c in list_capex_items(db_path=db_path) if c["name"] == "Apex Roof")
        assert cap_after_rec["linked_transaction_id"] == dl_roof["id"]
        assert cap_after_rec["cost"] == pytest.approx(-15_045.0)
        assert cap_after_rec["target_date"] == rec_dt_dl

        restore_transaction(manual_roof["id"], db_path=db_path)
        cap_after_rest = next(c for c in list_capex_items(db_path=db_path) if c["name"] == "Apex Roof")
        assert cap_after_rest["linked_transaction_id"] == manual_roof["id"]
        assert cap_after_rest["cost"] == pytest.approx(-15_000.0)
        assert cap_after_rest["target_date"] == rec_dt_manual


# ---------------------------------------------------------------------------
# 3. P0-6: Unpriced 401(k) CIT shares_in Pre-Commit Guard on 0-EOD Cold Boot
# ---------------------------------------------------------------------------


def test_p0_6_unpriced_cit_shares_in_rejected_before_commit_on_zero_eod_cold_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold_db = tmp_path / "cold_cit.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(cold_db))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    init_database(db_path=cold_db)
    today_iso = eastern_today().isoformat()

    with TestClient(app) as client:
        k401 = client.post(
            "/api/accounts",
            json={
                "name": "Workplace 401(k)",
                "account_type": "traditional",
                "owner": "person_1",
                "is_employer_plan": True,
            },
        ).json()

        # 1. Unpriced shares_in via POST /api/transactions -> HTTP 400 before COMMIT
        r_bad_tx = client.post(
            "/api/transactions",
            json={
                "account_id": k401["id"],
                "posted_date": today_iso,
                "tx_type": "shares_in",
                "ticker": "VANGUARD_CIT_2045",
                "shares_delta": 100.0,
                "price_per_share": 0.0,
            },
        )
        assert r_bad_tx.status_code == 400
        assert "VANGUARD_CIT_2045" in r_bad_tx.json()["detail"]

        # 2. Unpriced opening-setup -> HTTP 400 before COMMIT
        r_bad_open = client.post(
            f"/api/accounts/{k401['id']}/opening-setup",
            json={
                "as_of_date": today_iso,
                "opening_cash": 0.0,
                "opening_positions": [{"ticker": "VANGUARD_CIT_2045", "shares": 100.0}],
            },
        )
        assert r_bad_open.status_code == 400

        # 3. Unpriced quick-start-accounts -> HTTP 400 before COMMIT
        r_bad_qs = client.post(
            "/api/onboarding/quick-start-accounts",
            json={
                "accounts": [
                    {
                        "name": "Unpriced CIT Roth",
                        "account_type": "roth",
                        "owner": "person_1",
                        "positions": [{"ticker": "VANGUARD_CIT45", "shares": 50.0}],
                    }
                ]
            },
        )
        assert r_bad_qs.status_code == 400

        # Dashboard stays 100% healthy HTTP 200
        assert client.get("/api/dashboard").status_code == 200

        # 4. Tax-sheltered opening-setup with cost_basis_total > 0 preserves unit_price before stripping basis
        r_ok_open = client.post(
            f"/api/accounts/{k401['id']}/opening-setup",
            json={
                "as_of_date": today_iso,
                "opening_cash": 0.0,
                "opening_positions": [
                    {"ticker": "VANGUARD_CIT45", "shares": 200.0, "cost_basis_total": 15_000.0}
                ],
            },
        )
        assert r_ok_open.status_code == 200, r_ok_open.text
        assert r_ok_open.json()["account"]["invested_value"] == pytest.approx(15_000.0)
        assert r_ok_open.json()["entries"][0]["price_per_share"] == pytest.approx(75.0)
        assert r_ok_open.json()["entries"][0]["cost_basis_delta"] == pytest.approx(0.0)

        # 5. Tax-sheltered quick-start-accounts with cost_basis > 0 also succeeds on 0-EOD cold boot
        r_ok_qs = client.post(
            "/api/onboarding/quick-start-accounts",
            json={
                "accounts": [
                    {
                        "name": "QuickStart HSA",
                        "account_type": "hsa",
                        "owner": "person_1",
                        "positions": [{"ticker": "FIDELITY_CIT99", "shares": 80.0, "cost_basis": 8_000.0}],
                    }
                ]
            },
        )
        assert r_ok_qs.status_code == 200, r_ok_qs.text
        dash = client.get("/api/dashboard")
        assert dash.status_code == 200
        assert dash.json()["widgets"]["net_worth_buckets"]["trad_bal"] == pytest.approx(15_000.0)
        assert dash.json()["widgets"]["net_worth_buckets"]["hsa_bal"] == pytest.approx(8_000.0)


# ---------------------------------------------------------------------------
# 4. P0-3: Closed 401(k) Cash Rollover & Open 401(k) In-Kind shares_in Rollover RMD Base
# ---------------------------------------------------------------------------


def test_p0_3_mid_year_cash_and_in_kind_rollovers_conserve_exact_dec31_rmd_base(
    tmp_path: Path,
) -> None:
    cur_yr = eastern_today().year
    prior_yr = cur_yr - 1
    prior_dt = f"{prior_yr}-12-15"
    roll_dt = f"{cur_yr}-01-10"
    as_of_dt = f"{cur_yr}-02-15"
    age_75 = 75
    expected_rmd = 500_000.0 / get_rmd_factor(age_75)

    # Case A: Closed 401(k) -> Rollover IRA cash rollover + pre-closure YTD RMD
    db_cash = tmp_path / "rollover_cash.db"
    init_database(db_path=db_cash)
    update_user_profile(
        {"birth_year": cur_yr - age_75, "retirement_age": 65, "is_retired": True},
        db_path=db_cash,
    )
    chk_a = create_account("Checking", "checking", owner="person_1", db_path=db_cash)
    old_401k = create_account(
        "Old Employer 401(k)",
        "traditional",
        owner="person_1",
        is_employer_plan=True,
        db_path=db_cash,
    )
    roll_ira_a = create_account("Rollover IRA", "traditional", owner="person_1", db_path=db_cash)
    create_transaction(
        old_401k["id"], prior_dt, "Prior 401k Balance", 500_000.0, tx_type="opening_cash", db_path=db_cash
    )
    create_transaction(
        old_401k["id"],
        roll_dt,
        "Partial RMD Before Rollover",
        -10_000.0,
        tx_type="transfer",
        category="rmd",
        transfer_account_id=chk_a["id"],
        db_path=db_cash,
    )
    create_transaction(
        old_401k["id"],
        roll_dt,
        "Direct Cash Rollover",
        -490_000.0,
        tx_type="transfer",
        category="transfer",
        transfer_account_id=roll_ira_a["id"],
        db_path=db_cash,
    )
    update_account(old_401k["id"], {"is_closed": True}, db_path=db_cash)

    bkt_a = compute_portfolio_buckets(as_of_date=as_of_dt, db_path=db_cash)
    cf_a = compute_register_cash_flow_telemetry(reference_date=as_of_dt, db_path=db_cash)
    assert bkt_a[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(500_000.0)
    assert bkt_a["prior_year_end_p1_employer_plan_bal"] == pytest.approx(0.0)
    assert cf_a["person_1_rmd_withdrawn_ytd"] == pytest.approx(10_000.0)
    assert (bkt_a[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] / get_rmd_factor(age_75)) == pytest.approx(
        expected_rmd
    )

    # Case B: Open 401(k) -> Rollover IRA in-kind VTI shares_in rollover (neither $0 nor 2x)
    db_inkind = tmp_path / "rollover_inkind.db"
    init_database(db_path=db_inkind)
    update_user_profile(
        {"birth_year": cur_yr - age_75, "retirement_age": 65, "is_retired": True},
        db_path=db_inkind,
    )
    with get_db_connection(db_path=db_inkind, write=True) as conn:
        for dt_p, px in ((f"{prior_yr}-12-31", 250.0), (roll_dt, 255.0), (as_of_dt, 260.0)):
            conn.execute(
                "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('VTI', ?, ?, ?, ?, 0.04, 'eod')",
                (dt_p, px, px, px),
            )
    open_401k = create_account(
        "Open 401(k)", "traditional", owner="person_1", is_employer_plan=True, db_path=db_inkind
    )
    roll_ira_b = create_account("In-Kind Rollover IRA", "traditional", owner="person_1", db_path=db_inkind)
    create_transaction(
        open_401k["id"],
        prior_dt,
        "Opening VTI",
        0.0,
        tx_type="shares_in",
        category="opening",
        ticker="VTI",
        shares_delta=2_000.0,
        price_per_share=250.0,
        db_path=db_inkind,
    )
    create_transaction(
        open_401k["id"],
        roll_dt,
        "In-Kind Rollover Out",
        0.0,
        tx_type="shares_out",
        category="transfer",
        ticker="VTI",
        shares_delta=-2_000.0,
        price_per_share=255.0,
        db_path=db_inkind,
    )
    create_transaction(
        roll_ira_b["id"],
        roll_dt,
        "In-Kind Rollover In",
        0.0,
        tx_type="shares_in",
        category="transfer",
        ticker="VTI",
        shares_delta=2_000.0,
        price_per_share=255.0,
        db_path=db_inkind,
    )
    bkt_b = compute_portfolio_buckets(as_of_date=as_of_dt, db_path=db_inkind)
    assert bkt_b[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(500_000.0)
    assert bkt_b[DecumulationKeys.TRAD_BAL] == pytest.approx(2_000.0 * 260.0)


# ---------------------------------------------------------------------------
# 5. P1-3, P1-4, P1-5, P2-2, P2-4: CSV Export, Negative Interest SQL, Categories & Guards
# ---------------------------------------------------------------------------


def test_p1_3_p1_4_p1_5_p2_2_p2_4_buckets_categories_exports_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cats_and_buckets.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)

    today_iso = eastern_today().isoformat()
    chk = create_account("Main Checking", "checking", owner="person_1", db_path=db_path)
    closed_acct = create_account(
        "Closed Savings", "savings", owner="person_1", is_closed=True, db_path=db_path
    )

    # P2-4: Whitespace account name rejected on update_account
    with pytest.raises(ValueError, match="empty"):
        update_account(chk["id"], {"name": "   "}, db_path=db_path)

    # P1-4: Positive vs negative interest (flat + split)
    pos_int = create_transaction(
        chk["id"], today_iso, "HYSA Interest", 85.0, tx_type="cash_in", category="interest", db_path=db_path
    )
    neg_int = create_transaction(
        chk["id"], today_iso, "Margin Interest", -210.0, tx_type="cash_out", category="interest", db_path=db_path
    )
    split_loan = create_transaction(
        chk["id"],
        today_iso,
        "Mortgage Split",
        -1_500.0,
        tx_type="cash_out",
        splits=[
            {"category": "interest", "amount": -900.0},
            {"category": "housing", "amount": -600.0},
        ],
        db_path=db_path,
    )
    closed_tx = create_transaction(
        closed_acct["id"],
        today_iso,
        "Old Electric",
        -110.0,
        tx_type="cash_out",
        category="utilities",
        db_path=db_path,
    )

    with TestClient(app) as client:
        inc_ids = {
            t["id"]
            for t in client.get("/api/transactions", params={"bucket": "income"}).json()["transactions"]
        }
        ess_ids = {
            t["id"]
            for t in client.get("/api/transactions", params={"bucket": "essential"}).json()["transactions"]
        }
        assert pos_int["id"] in inc_ids
        assert neg_int["id"] not in inc_ids
        assert split_loan["id"] not in inc_ids
        assert neg_int["id"] in ess_ids
        assert split_loan["id"] in ess_ids
        assert pos_int["id"] not in ess_ids

        # P1-3: transactions.csv honors bucket, include_closed=false, exact: prefix, and rejects invalid bucket
        r_bad_bkt = client.get("/api/export/transactions.csv?bucket=not_a_bucket")
        assert r_bad_bkt.status_code == 400

        r_csv_open = client.get("/api/export/transactions.csv?bucket=essential&include_closed=false")
        assert r_csv_open.status_code == 200
        open_rows = list(csv.DictReader(io.StringIO(r_csv_open.text)))
        assert all(r["Account"] != "Closed Savings" for r in open_rows)
        assert any(r["Payee"] == "Margin Interest" for r in open_rows)

        r_csv_exact = client.get("/api/export/transactions.csv?category=exact:utilities&include_closed=true")
        assert r_csv_exact.status_code == 200
        exact_rows = list(csv.DictReader(io.StringIO(r_csv_exact.text)))
        assert len(exact_rows) == 1 and exact_rows[0]["Payee"] == "Old Electric"
        assert closed_tx["id"] > 0

        # P1-5 & P2-2: Consolidation preserves built-in utilities 'essential' tier & rewrites superseded rows
        create_category_rule(
            "legacy_util_ignored",
            flow_group="non_recurring",
            annual_max_dollars=250.0,
            db_path=db_path,
        )
        act_u = create_transaction(
            chk["id"],
            today_iso,
            "City Water",
            -95.0,
            tx_type="cash_out",
            category="legacy_util_ignored",
            db_path=db_path,
        )
        sup_u = create_transaction(
            chk["id"],
            today_iso,
            "Superseded Water",
            -95.0,
            tx_type="cash_out",
            category="legacy_util_ignored",
            db_path=db_path,
        )
        with get_db_connection(db_path=db_path, write=True) as conn:
            conn.execute(
                "UPDATE transactions SET reconcile_status = 'superseded', superseded_by_tx_id = ? WHERE id = ?",
                (act_u["id"], sup_u["id"]),
            )
        prev_c = preview_category_consolidation(db_path=db_path)
        sug_u = next(s for s in prev_c["suggestions"] if s["source_key"] == "legacy_util_ignored")
        assert sug_u["tx_count"] == 1

        app_c = apply_category_consolidation(
            [{"source_key": "legacy_util_ignored", "target_key": "utilities"}],
            db_path=db_path,
        )
        assert app_c["updated_transactions"] == 1
        rules_by_key = {r["category_key"]: r for r in list_category_rules(db_path=db_path)}
        assert rules_by_key["utilities"]["flow_group"] == "essential"
        assert rules_by_key["utilities"]["annual_max_dollars"] is None

        rest_sup = restore_transaction(sup_u["id"], db_path=db_path)
        assert rest_sup["category"] == "utilities"

        # P2-2: PATCH display_name without renaming key + DELETE expected_version -> HTTP 409
        custom_r = client.post(
            "/api/categories",
            json={"category_key": "pet_care", "flow_group": "discretionary"},
        ).json()
        patched_r = client.patch(
            "/api/categories/pet_care",
            json={"display_name": "Dogs & Vet", "expected_version": custom_r["version"]},
        )
        assert patched_r.status_code == 200
        assert patched_r.json()["display_name"] == "Dogs & Vet"

        r_del_409 = client.delete(
            "/api/categories/pet_care",
            params={"expected_version": custom_r["version"]},
        )
        assert r_del_409.status_code == 409
        r_del_200 = client.delete(
            "/api/categories/pet_care",
            params={"expected_version": patched_r.json()["version"]},
        )
        assert r_del_200.status_code == 200


# ---------------------------------------------------------------------------
# 6. P1-14, P1-19, P1-20, P1-22, P2-10, B-Proj-3
# ---------------------------------------------------------------------------


def test_p1_14_what_if_ex_capex_spend_delta_and_save_datafile_paycheck_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "wi_store"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")

    active_db = resolve_active_db_path()
    load_sample_file("demo", db_path=active_db)
    ensure_market_data_seeded(db_path=active_db)
    update_user_profile({"mc_runs": 60, "swr_target_pct": 4.0}, db_path=active_db)

    with TestClient(app) as client:
        wi_1 = client.post(
            "/api/projections/what-if",
            json={
                "annual_spending": 80_000.0,
                "optimization_goal": "self",
                "retirement_return_basis": "classic_60_40",
            },
        ).json()
        wi_2 = client.post(
            "/api/projections/what-if",
            json={
                "annual_spending": 80_001.0,
                "optimization_goal": "self",
                "retirement_return_basis": "classic_60_40",
            },
        ).json()
        fi_1 = wi_1["what_if"]["real"]["accumulation"]["target_fi_number"]
        fi_2 = wi_2["what_if"]["real"]["accumulation"]["target_fi_number"]
        assert (fi_2 - fi_1) == pytest.approx(1.0 / 0.04, abs=0.05)

        # Save What-If net_take_home_pay onto register_12m scenario datafile -> earned_income matches target!
        cf_before = compute_register_cash_flow_telemetry(db_path=active_db)
        assert cf_before["cash_flow_source"] == "register_12m"
        target_pay = round(float(cf_before["inflow_breakdown"]["earned_income"]) + 24_500.0, 2)

        r_save = client.post(
            "/api/projections/what-if/save-datafile",
            json={
                "new_display_name": "Higher Pay Branch",
                "net_take_home_pay": target_pay,
                "optimization_goal": "self",
                "retirement_return_basis": "classic_60_40",
            },
        )
        assert r_save.status_code == 200, r_save.text
        saved_body = r_save.json()
        saved_db = Path(saved_body["datafile"]["db_path"])
        assert saved_body["user_profile"]["optimization_goal"] == "self"
        assert saved_body["user_profile"]["retirement_return_basis"] == "classic_60_40"

        cf_saved = compute_register_cash_flow_telemetry(db_path=saved_db)
        assert cf_saved["inflow_breakdown"]["earned_income"] == pytest.approx(target_pay, abs=0.05)

        # B-Proj-3: Verify QCD_Distribution, Actual_Spend, and Unfunded_Shortfall columns in projections-schedule.csv
        r_proj_csv = client.get("/api/export/projections-schedule.csv?tax_mode=optimal&dollars_mode=real")
        assert r_proj_csv.status_code == 200
        reader = csv.DictReader(io.StringIO(r_proj_csv.text))
        assert reader.fieldnames is not None
        for req_col in ("Actual_Spend", "Unfunded_Shortfall", "QCD_Distribution"):
            assert req_col in reader.fieldnames


def test_p1_19_cache_key_sidecars_and_foreground_waiter_restarts_superseded_prewarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "cache_dir"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "cache.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))

    load_sample_file("demo", db_path=db_path)
    ensure_market_data_seeded(db_path=db_path)
    update_user_profile({"mc_runs": 50, "do_conversions": False}, db_path=db_path)
    clear_dashboard_payload_cache()

    sys_st = get_system_state(db_path=db_path)
    k0 = _dashboard_payload_cache_key(db_path, sys_st)
    sec_path = data_dir / SECRETS_FILENAME
    sec_path.write_text('{"version": 1}\n', encoding="utf-8")
    k1 = _dashboard_payload_cache_key(db_path, sys_st)
    assert k1 != k0

    meta_path = get_runtime_ticker_metadata_path()
    meta_path.write_text('{"SPY": {"name": "S&P 500"}}\n', encoding="utf-8")
    k2 = _dashboard_payload_cache_key(db_path, sys_st)
    assert k2 != k1

    # Foreground caller joins an in-flight ?prewarm=1 build while a concurrent mutation bumps R1 -> R2:
    # foreground caller must receive a clean, non-torn R2 payload reflecting the R2 mutation!
    clear_dashboard_payload_cache()
    entered_prewarm = threading.Event()
    allow_continue = threading.Event()
    real_compute_buckets = compute_portfolio_buckets
    call_idx = {"n": 0}

    def _hooked_buckets(*args, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            entered_prewarm.set()
            allow_continue.wait(timeout=5.0)
        return real_compute_buckets(*args, **kwargs)

    monkeypatch.setattr("ebenezer.snapshot_sync.compute_portfolio_buckets", _hooked_buckets)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_prewarm = pool.submit(
            build_complete_dashboard_payload,
            db_path=db_path,
            abort_on_revision_change=True,
        )
        assert entered_prewarm.wait(timeout=5.0)

        fut_fg = pool.submit(
            build_complete_dashboard_payload,
            db_path=db_path,
            abort_on_revision_change=False,
        )
        time.sleep(0.05)

        # Mutate DB to R2 AFTER prewarm already captured R1 system_state & ledgers
        chk_r2 = create_account("R2 Cash Vault", "checking", owner="person_1", db_path=db_path)
        create_transaction(
            chk_r2["id"],
            eastern_today().isoformat(),
            "R2 Deposit",
            77_777.0,
            tx_type="opening_cash",
            category="opening",
            db_path=db_path,
        )
        r2_rev = get_system_state(db_path=db_path)["state_revision"]
        allow_continue.set()

        fg_payload = fut_fg.result(timeout=60.0)
        pw_payload = fut_prewarm.result(timeout=60.0)

    assert fg_payload["system_state"]["state_revision"] == r2_rev
    assert any(
        a["name"] == "R2 Cash Vault"
        for a in fg_payload["widgets"]["account_registers"]["accounts"]
    )
    assert pw_payload["system_state"]["state_revision"] == r2_rev


def test_p1_20_gdrive_sync_cleared_and_monotonic_revision_on_non_default_sole_reset_and_rename(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "df_p120"
    sync_dir = tmp_path / "gdrive_folder"
    sync_dir.mkdir(parents=True)

    init_list = list_datafiles(data_dir=data_dir)
    my_db = Path(init_list["active_db_path"])
    ensure_market_data_seeded(db_path=my_db)
    update_user_profile({"gdrive_sync_path": str(sync_dir)}, db_path=my_db)
    assert get_user_profile(db_path=my_db)["gdrive_sync_path"] == str(sync_dir)

    # 1. New datafile seeded from my_db clears gdrive_sync_path
    created = create_datafile(
        "Branch One",
        data_dir=data_dir,
        switch_to=False,
        seed_profile_from_db=my_db,
    )
    branch_db = Path(created["datafile"]["db_path"])
    assert get_user_profile(db_path=branch_db)["gdrive_sync_path"] == ""

    # 2. Duplicated datafile clears gdrive_sync_path
    duped = duplicate_datafile(
        DEFAULT_DATAFILE_SLUG,
        "Duplicated Plan",
        data_dir=data_dir,
        switch_to=True,
    )
    dup_db = Path(duped["datafile"]["db_path"])
    assert get_user_profile(db_path=dup_db)["gdrive_sync_path"] == ""

    # 3. Demo datafile clears gdrive_sync_path even if backup payload contained one
    today = eastern_today()
    demo_dict = shift_sample_dates(json.loads(DEMO_DATA_FILE.read_text(encoding="utf-8")), today=today)
    demo_dict["tables"]["user_profile"][0]["gdrive_sync_path"] = str(sync_dir)
    demo_res = ensure_demo_datafile(demo_dict, data_dir=data_dir)
    demo_db = Path(demo_res["datafile"]["db_path"])
    assert get_user_profile(db_path=demo_db)["gdrive_sync_path"] == ""

    # 4. rename_datafile bumps state_revision
    rev_before_ren = get_system_state(db_path=dup_db)["state_revision"]
    rename_datafile(duped["datafile"]["slug"], "Renamed Plan", data_dir=data_dir)
    assert get_system_state(db_path=dup_db)["state_revision"] > rev_before_ren

    # 5. Sole-datafile reset on NON-DEFAULT slug preserves strictly monotonic state_revision (> prev_rev)
    delete_datafile(DEFAULT_DATAFILE_SLUG, data_dir=data_dir)
    delete_datafile(created["datafile"]["slug"], data_dir=data_dir)
    delete_datafile(demo_res["datafile"]["slug"], data_dir=data_dir)
    prev_sole_rev = get_system_state(db_path=dup_db)["state_revision"]
    assert prev_sole_rev >= 2

    sole_reset = delete_datafile(duped["datafile"]["slug"], data_dir=data_dir)
    assert sole_reset["reset_to_default"] is True
    fresh_default_db = Path(sole_reset["active_db_path"])
    new_default_rev = get_system_state(db_path=fresh_default_db)["state_revision"]
    assert new_default_rev > prev_sole_rev


def test_p1_22_market_prices_queries_use_reverse_pk_index_with_zero_temp_btree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "pk_seek.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    init_database(db_path=db_path)

    with get_db_connection(db_path=db_path, write=True) as conn:
        for sym, base_px in (("SPY", 500.0), ("BND", 75.0), ("QQQ", 430.0)):
            for d_idx in range(1, 15):
                dt_s = f"2025-10-{d_idx:02d}"
                px = base_px + d_idx
                conn.execute(
                    "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES (?, ?, ?, ?, ?, 0.04, 'eod')",
                    (sym, dt_s, px - 0.5, px, px),
                )
        acct = conn.execute(
            "INSERT INTO accounts (name, account_type, owner, portfolio_id, version, updated_at) VALUES ('Tax', 'taxable', 'person_1', 'primary', 1, '2025-10-15T00:00:00Z')"
        )
        aid = int(acct.lastrowid)
        conn.execute(
            """
            INSERT INTO transactions (
                account_id, posted_date, tx_type, payee, amount, category,
                ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                reconciled, is_split, fingerprint, version, updated_at
            ) VALUES (?, '2025-10-14', 'shares_in', 'Open SPY', 0.0, 'opening', 'SPY', 'stock', 10.0, 514.0, 0.0, 5140.0, 1, 0, 'fp-spy-pk', 1, '2025-10-15T00:00:00Z')
            """,
            (aid,),
        )

    executed_sql: list[str] = []
    orig_connect = sqlite3.connect

    def _tracing_connect(*args, **kwargs):
        c = orig_connect(*args, **kwargs)
        c.set_trace_callback(executed_sql.append)
        return c

    monkeypatch.setattr(sqlite3, "connect", _tracing_connect)

    p_map = get_latest_and_prev_ticker_prices(tickers=["SPY", "BND"], db_path=db_path)
    assert p_map["SPY"]["last_price"] == pytest.approx(514.0)
    assert p_map["SPY"]["prev_close"] == pytest.approx(513.0)

    strip = get_market_strip_quotes(["SPY", "QQQ"], db_path=db_path)
    assert strip[0]["last_price"] == pytest.approx(514.0)

    bk = export_backup_dict(db_path=db_path)
    assert any(sp[0] == "SPY" and float(sp[2]) == pytest.approx(514.0) for sp in bk["spot_prices"])
    refresh_all_market_data(db_path=db_path)

    monkeypatch.setattr(sqlite3, "connect", orig_connect)
    mp_selects = [
        s.strip()
        for s in executed_sql
        if s.strip().upper().startswith("SELECT") and "MARKET_PRICES" in s.upper()
    ]
    assert mp_selects
    for sql_stmt in mp_selects:
        assert "ROW_NUMBER()" not in sql_stmt.upper()

    with get_db_connection(db_path=db_path, write=False) as check_conn:
        for limit_sql, params in (
            (
                "SELECT ticker, price_date, adj_close, 'eod' AS src FROM market_prices WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod' ORDER BY price_date DESC LIMIT 2",
                ("SPY",),
            ),
            (
                "SELECT price_date, adj_close FROM market_prices WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod' AND price_date <= ? ORDER BY price_date DESC LIMIT 10",
                ("SPY", "2025-10-14"),
            ),
            (
                "SELECT price_date, adj_close FROM market_prices WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod' ORDER BY price_date DESC LIMIT 1",
                ("SPY",),
            ),
        ):
            plan_rows = check_conn.execute(f"EXPLAIN QUERY PLAN {limit_sql}", params).fetchall()
            plan_txt = " | ".join(str(dict(r)) for r in plan_rows)
            assert "sqlite_autoindex_market_prices_1" in plan_txt
            assert "USE TEMP B-TREE" not in plan_txt.upper()


def test_p2_10_poll_trigger_literal_validation_and_refresh_value_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "poll_val.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    init_database(db_path=db_path)

    captured: list[Dict[str, bool]] = []

    def _fake_polls(*, force_market: bool = False, force_projection: bool = False, **_kw):
        captured.append({"market": bool(force_market), "projection": bool(force_projection)})
        return {"market_polled": force_market, "projection_polled": force_projection}

    monkeypatch.setattr("ebenezer.main.evaluate_and_run_due_polls", _fake_polls)

    with TestClient(app) as client:
        for q_val, exp_m, exp_p in (
            ("both", True, True),
            ("market", True, False),
            ("projection", False, True),
        ):
            r_q = client.post(f"/api/poll/trigger?poll_type={q_val}")
            assert r_q.status_code == 200
            assert captured[-1] == {"market": exp_m, "projection": exp_p}

        for body_val, exp_m, exp_p in (
            ("both", True, True),
            ("market", True, False),
            ("projection", False, True),
        ):
            r_b = client.post("/api/poll/trigger", json={"poll_type": body_val})
            assert r_b.status_code == 200
            assert captured[-1] == {"market": exp_m, "projection": exp_p}

        for legacy_alias in ("all", "market_data", "financial", "typo"):
            assert client.post(f"/api/poll/trigger?poll_type={legacy_alias}").status_code == 422
            assert client.post("/api/poll/trigger", json={"poll_type": legacy_alias}).status_code == 422

        def _raise_val_err(*_a, **_kw):
            raise ValueError("Invalid ticker symbol in refresh")

        monkeypatch.setattr("ebenezer.main.evaluate_and_run_due_polls", _raise_val_err)
        monkeypatch.setattr("ebenezer.main.refresh_all_market_data", _raise_val_err)
        monkeypatch.setattr("ebenezer.main.export_dashboard_snapshot", _raise_val_err)

        with caplog.at_level(logging.WARNING, logger="ebenezer"):
            for route in ("/api/poll/trigger", "/api/market-data/refresh", "/api/portfolio/refresh"):
                resp = client.post(route)
                assert resp.status_code == 400
                assert "Invalid ticker symbol" in resp.json()["detail"]
        assert not any(rec.levelno >= logging.ERROR for rec in caplog.records)


def test_raap_pass1_final_cycle_linked_capex_and_what_if_two_earner_pay_cut_conservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- Part A: Final-cycle complete_capex_item with linked_transaction_id stays active (!is_retired),
    #     surfaces in bucket='capex' & excluded_capex_spikes_12m, and pausing (is_retired=True) restores spend ---
    db_cap = tmp_path / "raap_capex_final.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_cap))
    init_database(db_path=db_cap)
    today = eastern_today()
    tx_dt = (today - timedelta(days=10)).isoformat()
    chk = create_account("Checking", "checking", owner="person_1", db_path=db_cap)
    create_transaction(
        chk["id"],
        (today - timedelta(days=360)).isoformat(),
        "Opening Cash",
        100_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_cap,
    )

    with TestClient(app) as client:
        # 1) Legacy max_cycles=1 repeating item completed by linking a register transaction
        mc1_item = create_capex_item(
            name="Final Cycle Roof",
            origin_type="planned_future",
            cost=-18_000.0,
            start_year=today.year,
            target_date=tx_dt,
            recurrence_years=15,
            max_cycles=1,
            funding_account_id=chk["id"],
            db_path=db_cap,
        )
        roof_tx = create_transaction(
            chk["id"],
            tx_dt,
            "Final Roof Contractor",
            -18_400.0,
            tx_type="cash_out",
            category="housing",
            db_path=db_cap,
        )
        r_mc1 = client.post(
            f"/api/capex/{mc1_item['id']}/complete",
            json={"linked_transaction_id": roof_tx["id"], "expected_version": mc1_item["version"]},
        )
        assert r_mc1.status_code == 200, r_mc1.text
        done_mc1 = r_mc1.json()
        assert done_mc1["is_retired"] is False
        assert done_mc1["recurrence_years"] == 0
        assert done_mc1["accrued_reserve"] == pytest.approx(0.0)

        # 2) end_year-bounded repeating item where next cycle > end_year completed by linking a register tx
        end_item = create_capex_item(
            name="Bounded Boiler",
            origin_type="planned_future",
            cost=-9_500.0,
            start_year=today.year,
            target_date=tx_dt,
            recurrence_years=15,
            end_year=today.year + 5,
            funding_account_id=chk["id"],
            db_path=db_cap,
        )
        boiler_tx = create_transaction(
            chk["id"],
            tx_dt,
            "Boiler Replacement Co",
            -9_600.0,
            tx_type="cash_out",
            category="housing",
            db_path=db_cap,
        )
        r_end = client.post(
            f"/api/capex/{end_item['id']}/complete",
            json={"linked_transaction_id": boiler_tx["id"], "expected_version": end_item["version"]},
        )
        assert r_end.status_code == 200, r_end.text
        done_end = r_end.json()
        assert done_end["is_retired"] is False
        assert done_end["accrued_reserve"] == pytest.approx(0.0)
        assert is_capex_item_active_for_run_rate(done_end, current_year=today.year) is False

        # Both newly linked final-cycle purchases appear in bucket='capex' AND excluded_capex_spikes_12m
        capex_bucket_ids = {
            int(t["id"])
            for t in client.get("/api/transactions?bucket=capex").json()["transactions"]
        }
        assert roof_tx["id"] in capex_bucket_ids
        assert boiler_tx["id"] in capex_bucket_ids

        cf_active = compute_register_cash_flow_telemetry(db_path=db_cap)
        assert cf_active["excluded_capex_spikes_12m"] == pytest.approx(28_000.0)
        assert cf_active["auto_derived_core_spend"] == pytest.approx(0.0)

        # Explicitly pausing (is_retired=True) restores the transaction to core 12m spend & drops from bucket='capex'
        update_capex_item(done_mc1["id"], {"is_retired": True}, db_path=db_cap)
        capex_bucket_after_pause = {
            int(t["id"])
            for t in client.get("/api/transactions?bucket=capex").json()["transactions"]
        }
        assert roof_tx["id"] not in capex_bucket_after_pause
        assert boiler_tx["id"] in capex_bucket_after_pause
        cf_paused = compute_register_cash_flow_telemetry(db_path=db_cap)
        assert cf_paused["excluded_capex_spikes_12m"] == pytest.approx(9_600.0)
        assert cf_paused["auto_derived_core_spend"] == pytest.approx(18_400.0)

    # --- Part B: 2-earner register_12m What-If pay cut (-$40,000) via save-datafile ---
    data_dir = tmp_path / "raap_wi_paycut"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")

    base_db = resolve_active_db_path()
    init_database(db_path=base_db)
    ensure_market_data_seeded(db_path=base_db)
    update_user_profile(
        {
            "filing_status": "married_filing_jointly",
            "has_partner": True,
            "birth_year": today.year - 42,
            "spouse_birth_year": today.year - 40,
            "retirement_age": 62,
            "spouse_retirement_age": 62,
            "is_retired": False,
            "spouse_is_retired": False,
            "mc_runs": 50,
        },
        db_path=base_db,
    )
    chk_p1 = create_account("P1 Checking", "checking", owner="person_1", db_path=base_db)
    chk_p2 = create_account("P2 Checking", "checking", owner="person_2", db_path=base_db)
    # Seed > 350 days of history so cash_flow_source == "register_12m", with small cash balances ($5k each)
    create_transaction(
        chk_p1["id"],
        (today - timedelta(days=360)).isoformat(),
        "P1 Prior Salary",
        80_000.0,
        tx_type="cash_in",
        category="salary",
        db_path=base_db,
    )
    create_transaction(
        chk_p1["id"],
        (today - timedelta(days=200)).isoformat(),
        "P1 Living Outflow",
        -75_000.0,
        tx_type="cash_out",
        category="housing",
        db_path=base_db,
    )
    create_transaction(
        chk_p2["id"],
        (today - timedelta(days=300)).isoformat(),
        "P2 Prior Salary",
        60_000.0,
        tx_type="cash_in",
        category="salary",
        db_path=base_db,
    )
    create_transaction(
        chk_p2["id"],
        (today - timedelta(days=180)).isoformat(),
        "P2 Living Outflow",
        -55_000.0,
        tx_type="cash_out",
        category="groceries",
        db_path=base_db,
    )

    buckets_pre = compute_portfolio_buckets(db_path=base_db)
    cf_pre = compute_register_cash_flow_telemetry(db_path=base_db)
    assert cf_pre["cash_flow_source"] == "register_12m"
    assert cf_pre["inflow_breakdown"]["earned_income"] == pytest.approx(140_000.0)
    assert buckets_pre["liquid_net_worth"] == pytest.approx(10_000.0)

    with TestClient(app) as client:
        r_cut = client.post(
            "/api/projections/what-if/save-datafile",
            json={
                "new_display_name": "Pay Cut Scenario",
                "net_take_home_pay": 100_000.0,  # -$40,000 pay cut across P1 ($80k) + P2 ($60k)!
            },
        )
        assert r_cut.status_code == 200, r_cut.text
        cut_db = Path(r_cut.json()["datafile"]["db_path"])

    buckets_cut = compute_portfolio_buckets(db_path=cut_db)
    accts_cut = {a["name"]: a for a in list_accounts(db_path=cut_db)}
    # Today's account cash balances & liquid net worth are 100% conserved ($0.00 drift, zero phantom debt)
    assert accts_cut["P1 Checking"]["cash_balance"] == pytest.approx(5_000.0, abs=0.01)
    assert accts_cut["P2 Checking"]["cash_balance"] == pytest.approx(5_000.0, abs=0.01)
    assert buckets_cut["liquid_net_worth"] == pytest.approx(10_000.0, abs=0.01)

    cf_cut = compute_register_cash_flow_telemetry(db_path=cut_db)
    sankey_cut = compute_overview_sankey(db_path=cut_db)
    scale = 100_000.0 / 140_000.0
    assert cf_cut["inflow_breakdown"]["earned_income"] == pytest.approx(100_000.0, abs=0.05)
    assert cf_cut["reg_earned_p1_12m"] == pytest.approx(80_000.0 * scale, abs=0.05)
    assert cf_cut["reg_earned_p2_12m"] == pytest.approx(60_000.0 * scale, abs=0.05)
    sankey_12m_earned = next(
        s["amount"]
        for s in cf_cut["sankey_by_period"]["last_12m"]["sources"]
        if s["key"] == "earned_salary"
    )
    sankey_standalone_earned = next(
        s["amount"] for s in sankey_cut["sources"] if s["key"] == "earned_salary"
    )
    assert sankey_12m_earned == pytest.approx(100_000.0, abs=0.05)
    assert sankey_standalone_earned == pytest.approx(100_000.0, abs=0.05)

    # --- Part C (RAAP Pass 2): Chained What-If `save-datafile` calls on the same `today_iso` with an
    #     identical step delta (+$10,000 -> $110k, then +$10,000 -> $120k) must NEVER collide on fingerprint! ---
    with TestClient(app) as client:
        r_chain_1 = client.post(
            "/api/projections/what-if/save-datafile",
            json={
                "new_display_name": "Pay Step 1",
                "net_take_home_pay": 110_000.0,  # +$10,000 delta on cut_db ($100k -> $110k)
            },
        )
        assert r_chain_1.status_code == 200, r_chain_1.text
        step1_db = Path(r_chain_1.json()["datafile"]["db_path"])
        assert compute_register_cash_flow_telemetry(db_path=step1_db)["inflow_breakdown"][
            "earned_income"
        ] == pytest.approx(110_000.0, abs=0.05)

        r_chain_2 = client.post(
            "/api/projections/what-if/save-datafile",
            json={
                "new_display_name": "Pay Step 2",
                "net_take_home_pay": 120_000.0,  # IDENTICAL +$10,000 delta on step1_db ($110k -> $120k)!
            },
        )
        assert r_chain_2.status_code == 200, r_chain_2.text
        step2_db = Path(r_chain_2.json()["datafile"]["db_path"])
        cf_step2 = compute_register_cash_flow_telemetry(db_path=step2_db)
        buckets_step2 = compute_portfolio_buckets(db_path=step2_db)
        assert cf_step2["inflow_breakdown"]["earned_income"] == pytest.approx(120_000.0, abs=0.05)
        assert buckets_step2["liquid_net_worth"] == pytest.approx(10_000.0, abs=0.01)


def test_a1_rollover_shares_in_never_doubles_prior_year_end_trad_bal(tmp_path: Path) -> None:
    cur_yr = eastern_today().year
    prior_yr = cur_yr - 1
    prior_dt = f"{prior_yr}-12-15"
    roll_dt = f"{cur_yr}-02-10"
    roll_ofx_dt = roll_dt.replace("-", "") + "120000"
    as_of_dt = f"{cur_yr}-03-15"

    # Case 1: OFX <TRANSFER><TFERACTION>IN rollover from 401(k) -> Rollover IRA stamps category='transfer'
    db_ofx = tmp_path / "a1_ofx.db"
    init_database(db_path=db_ofx)
    update_user_profile({"birth_year": cur_yr - 75, "retirement_age": 65, "is_retired": True}, db_path=db_ofx)
    with get_db_connection(db_path=db_ofx, write=True) as conn:
        for dt_p, px in ((f"{prior_yr}-12-31", 250.0), (roll_dt, 250.0), (as_of_dt, 260.0)):
            conn.execute(
                "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('VTI', ?, ?, ?, ?, 0.04, 'eod')",
                (dt_p, px, px, px),
            )
    acct_401k = create_account("Old 401(k)", "traditional", owner="person_1", is_employer_plan=True, db_path=db_ofx)
    acct_ira = create_account("Rollover IRA", "traditional", owner="person_1", db_path=db_ofx)
    create_transaction(
        acct_401k["id"], prior_dt, "Opening VTI", 0.0,
        tx_type="shares_in", category="opening", ticker="VTI", shares_delta=1000.0, price_per_share=250.0, db_path=db_ofx,
    )
    create_transaction(
        acct_401k["id"], roll_dt, "Rollover Out", 0.0,
        tx_type="shares_out", category="transfer", ticker="VTI", shares_delta=-1000.0, price_per_share=250.0, db_path=db_ofx,
    )
    ofx_roll = f"""OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>{roll_ofx_dt}
<INVTRANLIST>
<DTSTART>{cur_yr}0201000000
<DTEND>{roll_ofx_dt}
<TRANSFER><INVTRAN><FITID>ofx-roll-in-1<DTTRADE>{roll_ofx_dt}<MEMO>Rollover In VTI</INVTRAN><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>1000<UNITPRICE>250<TFERACTION>IN</TRANSFER>
</INVTRANLIST>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST><STOCKINFO><SECINFO><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><SECNAME>Vanguard Total Stock<TICKER>VTI</SECINFO></STOCKINFO></SECLIST></SECLISTMSGSRSV1>
</OFX>"""
    imp_res = import_ofx_transactions(acct_ira["id"], ofx_roll, db_path=db_ofx)
    assert imp_res["imported_count"] == 1
    ira_txs = list_transactions(account_id=acct_ira["id"], db_path=db_ofx)
    assert ira_txs[0]["category"] == "transfer"
    bkt_ofx = compute_portfolio_buckets(as_of_date=as_of_dt, db_path=db_ofx)
    assert bkt_ofx[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(250_000.0)

    # Case 2: Legacy/manual shares_in with category='opening' matched within +-30d to prior 401(k) shares_out
    # AND Rollover IRA also holds an opening_cash anchor ($50k) -> backs out rollover $250k, leaving $50k + $250k = $300k
    db_man = tmp_path / "a1_manual.db"
    init_database(db_path=db_man)
    update_user_profile({"birth_year": cur_yr - 75, "retirement_age": 65, "is_retired": True}, db_path=db_man)
    with get_db_connection(db_path=db_man, write=True) as conn:
        for dt_p, px in ((f"{prior_yr}-12-31", 250.0), (roll_dt, 250.0), (as_of_dt, 250.0)):
            conn.execute(
                "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('VTI', ?, ?, ?, ?, 0.04, 'eod')",
                (dt_p, px, px, px),
            )
    a401 = create_account("401k", "traditional", owner="person_1", is_employer_plan=True, db_path=db_man)
    aira = create_account("Rollover IRA", "traditional", owner="person_1", db_path=db_man)
    p2_ira = create_account("Spouse IRA", "traditional", owner="person_2", db_path=db_man)
    create_transaction(
        a401["id"], prior_dt, "Open 401k VTI", 0.0,
        tx_type="shares_in", category="opening", ticker="VTI", shares_delta=1000.0, price_per_share=250.0, db_path=db_man,
    )
    create_transaction(
        a401["id"], roll_dt, "Out VTI", 0.0,
        tx_type="shares_out", category="transfer", ticker="VTI", shares_delta=-1000.0, price_per_share=250.0, db_path=db_man,
    )
    create_transaction(
        aira["id"], f"{cur_yr}-01-05", "Existing IRA Cash", 50_000.0, tx_type="opening_cash", db_path=db_man,
    )
    create_transaction(
        aira["id"], roll_dt, "Manual Legacy Rollover In", 0.0,
        tx_type="shares_in", category="opening", ticker="VTI", shares_delta=1000.0, price_per_share=250.0, db_path=db_man,
    )
    # Different owner (person_2) explicit opening shares_in must still anchor person_2's prior Dec-31 base
    create_transaction(
        p2_ira["id"], roll_dt, "Spouse Day-0 VTI", 0.0,
        tx_type="shares_in", category="opening", ticker="VTI", shares_delta=400.0, price_per_share=250.0, db_path=db_man,
    )
    bkt_man = compute_portfolio_buckets(as_of_date=as_of_dt, db_path=db_man)
    assert bkt_man[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(300_000.0)
    assert bkt_man[DecumulationKeys.PRIOR_YEAR_END_PERSON_2_TRAD_BAL] == pytest.approx(100_000.0)

    # Case 3: Pre-v0.8.0 downloaded shares_in with category='opening' and NO 401(k) imported -> $0 prior base (no fake anchor)
    db_dl = tmp_path / "a1_dl_orphan.db"
    init_database(db_path=db_dl)
    with get_db_connection(db_path=db_dl, write=True) as conn:
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('VTI', ?, 250.0, 250.0, 250.0, 0.04, 'eod')",
            (roll_dt,),
        )
    ira_only = create_account("Solo Rollover IRA", "traditional", owner="person_1", db_path=db_dl)
    create_transaction(
        ira_only["id"], roll_dt, "Downloaded Legacy Rollover", 0.0,
        tx_type="shares_in", category="opening", ticker="VTI", shares_delta=500.0, price_per_share=250.0,
        entry_source="downloaded", db_path=db_dl,
    )
    bkt_dl = compute_portfolio_buckets(as_of_date=as_of_dt, db_path=db_dl)
    assert bkt_dl[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(0.0)


def test_a5_get_latest_and_prev_ticker_prices_uses_unadjusted_close_price(tmp_path: Path) -> None:
    db_path = tmp_path / "a5_close_vs_adj.db"
    init_database(db_path=db_path)
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('SCHD', '2025-10-13', 103.5, 104.0, 97.0, 0.04, 'eod')"
        )
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('SCHD', '2025-10-14', 104.5, 105.0, 98.0, 0.04, 'eod')"
        )
        plan_rows = conn.execute(
            "EXPLAIN QUERY PLAN SELECT ticker, price_date, close_price, adj_close, 'eod' AS src FROM market_prices WHERE ticker = ? AND price_date <= ? AND COALESCE(source, 'eod') = 'eod' ORDER BY price_date DESC LIMIT 2",
            ("SCHD", "2025-10-14"),
        ).fetchall()
        plan_txt = " | ".join(str(dict(r)) for r in plan_rows)
        assert "sqlite_autoindex_market_prices_1" in plan_txt
        assert "USE TEMP B-TREE" not in plan_txt.upper()

    px = get_latest_and_prev_ticker_prices(tickers=["SCHD"], as_of_date="2025-10-14", db_path=db_path)
    assert px["SCHD"]["last_price"] == pytest.approx(105.0)
    assert px["SCHD"]["prev_close"] == pytest.approx(104.0)

    brok = create_account("Taxable", "taxable", db_path=db_path)
    create_transaction(
        brok["id"], "2025-10-01", "Buy SCHD", -10_500.0,
        tx_type="buy", ticker="SCHD", shares_delta=100.0, price_per_share=105.0, db_path=db_path,
    )
    ledger_row = compute_account_ledgers(as_of_date="2025-10-14", db_path=db_path)["accounts_by_id"][brok["id"]]
    assert ledger_row["invested_value"] == pytest.approx(10_500.0)
    prev = preview_account_reconcile(brok["id"], as_of_date="2025-10-14", db_path=db_path)
    schd_pos = next(p for p in prev["positions"] if p["ticker"] == "SCHD")
    assert schd_pos["latest_price"] == pytest.approx(105.0)
    assert schd_pos["market_value"] == pytest.approx(10_500.0)

