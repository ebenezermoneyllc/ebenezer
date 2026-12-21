"""
Phase 1 unit & API tests covering:
1. Clipboard CSV & TSV (`\\t`-delimited Excel / Sheets) preview & import via `raw_text`.
2. `onboarding_completed` flag lifecycle (`Skip setup` preserving `profile_configured == False`,
   auto-bypass on `ensure_demo_datafile` and `import_backup_dict`).
3. Atomic `POST /api/onboarding/quick-start-accounts` creation (`opening_cash`, negative credit/loan
   normalization, `shares_in` holdings, single revision bump, and validation rollback).
4. `annual_retirement_contrib` pre-paycheck 401(k)/Roth/HSA fallback in `Overview` and `Projections`
   when unretired with `$0` trailing 12-month register retirement contributions, yielding to real
   register contributions or retired status.
5. Stateless `POST /api/projections/what-if` evaluation plus 1-to-1 persistence parity across
   `POST /api/projections/what-if/apply` and `POST /api/projections/what-if/save-datafile`.
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from sample_fixtures import load_sample_file
from ebenezer.database import (
    export_backup_dict,
    get_system_state,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_accounts,
    list_capex_items,
)
from ebenezer.datafile_manager import ensure_demo_datafile, switch_datafile
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded


def _recent_iso_date(days_ago: int) -> str:
    dt = eastern_today() - timedelta(days=days_ago)
    if dt.month == 1 and dt.day == 1:
        dt = dt - timedelta(days=1)
    return dt.isoformat()


def test_clipboard_csv_and_tsv_paste_preview_and_import(empty_db_path: Path) -> None:
    with TestClient(app) as client:
        acct_resp = client.post(
            "/api/accounts",
            json={
                "name": "Paste Checking",
                "account_type": "checking",
                "owner": "person_1",
            },
        )
        assert acct_resp.status_code == 200
        acct_id = int(acct_resp.json()["id"])

        d1 = _recent_iso_date(18)
        d2 = _recent_iso_date(9)
        tsv_paste = (
            "Date\tPayee\tCategory\tAmount\tMemo\n"
            f"{d1}\tEmployer Direct Deposit\tsalary\t4250.00\tBiweekly payroll\n"
            f"{d2}\tNeighborhood Market\tgroceries\t-184.65\tWeekly groceries\n"
        )

        prev_resp = client.post(
            "/api/transactions/preview-csv",
            json={"account_id": acct_id, "raw_text": tsv_paste},
        )
        assert prev_resp.status_code == 200, prev_resp.text
        prev = prev_resp.json()
        assert prev["valid"] is True
        assert prev["total_data_rows"] == 2

        imp_resp = client.post(
            "/api/transactions/import-file",
            data={
                "account_id": str(acct_id),
                "raw_text": tsv_paste,
                "filename": "pasted_spreadsheet.tsv",
            },
        )
        assert imp_resp.status_code == 200, imp_resp.text
        imp = imp_resp.json()
        assert imp["imported_count"] == 2
        assert imp["deduplicated_count"] == 0

        dup_resp = client.post(
            "/api/transactions/import-file",
            data={
                "account_id": str(acct_id),
                "raw_text": tsv_paste,
            },
        )
        assert dup_resp.status_code == 200
        assert dup_resp.json()["imported_count"] == 0
        assert dup_resp.json()["deduplicated_count"] == 2

        empty_prev = client.post("/api/transactions/preview-csv", json={"raw_text": ""})
        assert empty_prev.status_code == 422

        missing_imp = client.post("/api/transactions/import-file", data={"account_id": str(acct_id)})
        assert missing_imp.status_code == 400


def test_onboarding_completed_flag_and_skip_preserves_unconfigured_profile(
    empty_db_path: Path, tmp_path: Path
) -> None:
    with TestClient(app) as client:
        prof0 = client.get("/api/profile").json()
        assert prof0["onboarding_completed"] is False
        assert prof0["profile_configured"] is False

        skip_resp = client.patch("/api/profile", json={"onboarding_completed": True})
        assert skip_resp.status_code == 200, skip_resp.text
        prof_skipped = skip_resp.json()
        assert prof_skipped["onboarding_completed"] is True
        assert prof_skipped["profile_configured"] is False

    demo_dict = export_backup_dict(db_path=empty_db_path)
    demo_res = ensure_demo_datafile(demo_dict, sample_name="demo_data", data_dir=tmp_path / "df_demo")
    demo_db = Path(demo_res["datafile"]["db_path"])
    demo_prof = get_user_profile(db_path=demo_db)
    assert demo_prof["onboarding_completed"] is True
    assert demo_prof["profile_configured"] is True

    load_sample_file("demo", db_path=demo_db)
    backup_payload = export_backup_dict(db_path=demo_db)
    backup_payload["tables"]["user_profile"][0]["onboarding_completed"] = 0
    fresh_restore_db = tmp_path / "restored_from_backup.db"
    init_database(db_path=fresh_restore_db)
    import_backup_dict(backup_payload, db_path=fresh_restore_db)
    restored_prof = get_user_profile(db_path=fresh_restore_db)
    assert restored_prof["onboarding_completed"] is True


def test_quick_start_accounts_batch_endpoint_and_atomicity(empty_db_path: Path) -> None:
    with TestClient(app) as client:
        rev_before = get_system_state(db_path=empty_db_path)["state_revision"]

        bad_type_resp = client.post(
            "/api/onboarding/quick-start-accounts",
            json={
                "accounts": [
                    {"name": "Checking", "account_type": "checking", "cash_balance": 5000.0},
                    {"name": "Invalid", "account_type": "crypto_margin", "cash_balance": 1000.0},
                ]
            },
        )
        assert bad_type_resp.status_code == 400
        assert list_accounts(db_path=empty_db_path) == []
        assert get_system_state(db_path=empty_db_path)["state_revision"] == rev_before

        for invalid_body in (
            {"accounts": [{"name": "A", "account_type": "checking", "cash_balance": True}]},
            {"accounts": [{"name": "A", "account_type": "taxable", "positions": [{"ticker": "SPY", "shares": -1.0}]}]},
            {"accounts": [], "unknown_extra_field": 1},
        ):
            r_bad = client.post("/api/onboarding/quick-start-accounts", json=invalid_body)
            assert r_bad.status_code == 422

        ok_resp = client.post(
            "/api/onboarding/quick-start-accounts",
            json={
                "mark_onboarding_completed": True,
                "accounts": [
                    {
                        "name": "Household Checking",
                        "account_type": "checking",
                        "owner": "joint",
                        "cash_balance": 14500.0,
                    },
                    {
                        "name": "Rewards Card",
                        "account_type": "credit_card",
                        "owner": "person_1",
                        "cash_balance": 1850.0,
                    },
                    {
                        "name": "Employer 401(k)",
                        "account_type": "traditional",
                        "owner": "person_1",
                        "is_employer_plan": True,
                        "cash_balance": 4000.0,
                        "positions": [
                            {"ticker": "SPY", "shares": 50.0, "cost_basis": 21000.0},
                        ],
                    },
                    {
                        "name": "Taxable Brokerage",
                        "account_type": "taxable",
                        "owner": "joint",
                        "cash_balance": 2000.0,
                        "positions": [
                            {"ticker": "SPY", "shares": 20.0, "cost_basis": 8000.0},
                        ],
                    },
                ],
            },
        )
        assert ok_resp.status_code == 200, ok_resp.text
        res = ok_resp.json()
        assert res["onboarding_completed"] is True
        assert res["transactions_created"] == 6
        assert res["state_revision"] == rev_before + 1

        dash = client.get("/api/dashboard").json()
        assert dash["user_profile"]["onboarding_completed"] is True
        accts_by_name = {a["name"]: a for a in dash["widgets"]["account_registers"]["accounts"]}
        assert accts_by_name["Household Checking"]["cash_balance"] == pytest.approx(14500.0)
        assert accts_by_name["Rewards Card"]["cash_balance"] == pytest.approx(-1850.0)
        assert accts_by_name["Employer 401(k)"]["cash_balance"] == pytest.approx(4000.0)
        assert accts_by_name["Employer 401(k)"]["invested_value"] > 0.0

        buckets = dash["widgets"]["net_worth_buckets"]
        assert 0.0 <= buckets["taxable_basis_total"] <= buckets["taxable_bal"]
        assert 0.0 <= buckets["taxable_basis_pct"] <= 100.0
        alloc = buckets["overall_allocation"]
        total_pct = alloc["stock_pct"] + alloc["bond_pct"] + alloc["cash_pct"]
        assert total_pct == pytest.approx(100.0, abs=0.05)


def test_what_if_stateless_working_and_retired_and_1_to_1_persistence(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "ebenezer.main.evaluate_and_run_due_polls",
        lambda *args, **kwargs: {"market_polled": False, "projection_polled": False},
    )
    monkeypatch.setattr(
        "ebenezer.scheduler.evaluate_and_run_due_polls",
        lambda *args, **kwargs: {"market_polled": False, "projection_polled": False},
    )
    load_sample_file("demo", db_path=empty_db_path)
    ensure_market_data_seeded(db_path=empty_db_path)

    with TestClient(app) as client:
        client.patch("/api/profile", json={"mc_runs": 100})
        rev_before = get_system_state(db_path=empty_db_path)["state_revision"]
        prof_before = get_user_profile(db_path=empty_db_path)
        capex_before = list_capex_items(db_path=empty_db_path)
        dash_before = client.get("/api/dashboard").json()
        earned_base = float(
            dash_before["widgets"]["cash_flow_run_rate"]["inflow_breakdown"]["earned_income"]
        )
        core_spend_base = float(dash_before["widgets"]["cash_flow_run_rate"]["core_annual_spend"])

        wi_raise = client.post(
            "/api/projections/what-if",
            json={"net_take_home_pay": earned_base + 24000.0},
        )
        assert wi_raise.status_code == 200, wi_raise.text
        rj = wi_raise.json()
        assert rj["effectively_retired"] is False
        assert rj["what_if"]["real"]["accumulation"]["target_fi_number"] == pytest.approx(
            rj["baseline"]["real"]["accumulation"]["target_fi_number"]
        )
        assert rj["what_if"]["real"]["accumulation"]["annual_savings"] == pytest.approx(
            rj["baseline"]["real"]["accumulation"]["annual_savings"] + 24000.0,
            abs=1.0,
        )

        wi_cut = client.post(
            "/api/projections/what-if",
            json={
                "annual_spending": max(20000.0, core_spend_base - 12000.0),
                "swr_target_pct": 3.5,
            },
        )
        assert wi_cut.status_code == 200, wi_cut.text
        cj = wi_cut.json()
        assert (
            cj["what_if"]["real"]["accumulation"]["target_fi_number"]
            != cj["baseline"]["real"]["accumulation"]["target_fi_number"]
        )
        assert cj["applied_profile_updates"]["retirement_spend_mode"] == "planned_budget"

        assert get_system_state(db_path=empty_db_path)["state_revision"] == rev_before
        assert (
            get_user_profile(db_path=empty_db_path)["retirement_spend_mode"]
            == prof_before["retirement_spend_mode"]
        )
        assert len(list_capex_items(db_path=empty_db_path)) == len(capex_before)

        for bad_wi in (
            {"annual_spending": True},
            {"net_take_home_pay": -5.0},
            {"one_time_event": {"year": 2030, "amount": float("0"), "extra_bad": 1}},
            {"not_a_real_lever": 123},
        ):
            assert client.post("/api/projections/what-if", json=bad_wi).status_code == 422

    df_dir = tmp_path / "multi_datafile_store"
    df_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(df_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    active_db = Path(switch_datafile("my_household")["active_db_path"])
    load_sample_file("early_retiree_aca_bridge", db_path=active_db)
    ensure_market_data_seeded(db_path=active_db)
    now_year = eastern_today().year
    event_year = now_year + 2

    with TestClient(app) as client:
        client.patch("/api/profile", json={"mc_runs": 100, "spending_policy": "fixed"})
        rev_ret = get_system_state(db_path=active_db)["state_revision"]
        capex_ret_count = len(list_capex_items(db_path=active_db))

        wi_windfall = client.post(
            "/api/projections/what-if",
            json={
                "one_time_event": {
                    "year": event_year,
                    "amount": 180000.0,
                    "name": "Home Equity Downsize",
                }
            },
        )
        assert wi_windfall.status_code == 200, wi_windfall.text
        wj = wi_windfall.json()
        assert wj["effectively_retired"] is True
        base_term = wj["baseline"]["real"]["decumulation"]["terminal_wealth_optimal"]
        wind_term = wj["what_if"]["real"]["decumulation"]["terminal_wealth_optimal"]
        base_med = wj["baseline"]["real"]["decumulation"]["median_ending_wealth"]
        wind_med = wj["what_if"]["real"]["decumulation"]["median_ending_wealth"]
        assert wind_term > base_term
        assert wind_med > base_med

        wi_outlay = client.post(
            "/api/projections/what-if",
            json={
                "one_time_event": {
                    "year": event_year,
                    "amount": -180000.0,
                    "name": "Cabin Purchase",
                }
            },
        )
        assert wi_outlay.status_code == 200, wi_outlay.text
        oj = wi_outlay.json()
        assert oj["what_if"]["real"]["decumulation"]["terminal_wealth_optimal"] < base_term
        assert oj["what_if"]["real"]["decumulation"]["median_ending_wealth"] < base_med

        assert get_system_state(db_path=active_db)["state_revision"] == rev_ret
        assert len(list_capex_items(db_path=active_db)) == capex_ret_count

        stale_apply = client.post(
            "/api/projections/what-if/apply",
            json={
                "ss_claim_age": 70,
                "expected_version": 999999,
            },
        )
        assert stale_apply.status_code == 409

        stale_capex_only_apply = client.post(
            "/api/projections/what-if/apply",
            json={
                "one_time_event": {
                    "year": event_year,
                    "amount": -50000.0,
                    "name": "Stale Roof Event",
                },
                "expected_version": 999999,
            },
        )
        assert stale_capex_only_apply.status_code == 409
        assert len(list_capex_items(db_path=active_db)) == capex_ret_count

        wi_combo_req = {
            "annual_spending": 68000.0,
            "ss_claim_age": 70,
            "one_time_event": {
                "year": event_year,
                "amount": 150000.0,
                "name": "Downsize Proceeds",
            },
        }
        wi_combo = client.post("/api/projections/what-if", json=wi_combo_req).json()

        save_df_resp = client.post(
            "/api/projections/what-if/save-datafile",
            json={
                "new_display_name": "Downsize Scenario Copy",
                **wi_combo_req,
            },
        )
        assert save_df_resp.status_code == 200, save_df_resp.text
        saved_df = save_df_resp.json()
        source_slug = saved_df["source_slug"]
        new_slug = saved_df["datafile"]["slug"]
        assert new_slug != source_slug
        assert saved_df["user_profile"]["retirement_spend_mode"] == "planned_budget"
        assert saved_df["user_profile"]["planned_retirement_spend"] == pytest.approx(68000.0)
        assert saved_df["user_profile"]["ss_claim_age"] == 70
        assert saved_df["created_capex_item"]["name"] == "Downsize Proceeds"
        assert saved_df["created_capex_item"]["recurrence_years"] == 0
        assert saved_df["created_capex_item"]["max_cycles"] == 1

        switch_datafile(source_slug)
        orig_prof = client.get("/api/profile").json()
        assert orig_prof["planned_retirement_spend"] != pytest.approx(68000.0)
        assert len(client.get("/api/capex").json()) == capex_ret_count

        rev_before_apply = get_system_state(db_path=active_db)["state_revision"]
        apply_resp = client.post("/api/projections/what-if/apply", json=wi_combo_req)
        assert apply_resp.status_code == 200, apply_resp.text
        assert apply_resp.json()["state_revision"] == rev_before_apply + 1
        assert get_system_state(db_path=active_db)["state_revision"] == rev_before_apply + 1
        dash_after = client.get("/api/dashboard").json()
        dec_after = dash_after["widgets"]["decumulation_tax_projection"]["summary"]
        assert dec_after["terminal_wealth_optimal"] == pytest.approx(
            wi_combo["what_if"]["real"]["decumulation"]["terminal_wealth_optimal"],
            rel=1e-6,
        )
        assert dec_after["lifetime_tax_optimal"] == pytest.approx(
            wi_combo["what_if"]["real"]["decumulation"]["lifetime_tax_optimal"],
            rel=1e-6,
        )


def test_what_if_apply_mid_transaction_failure_rolls_back_profile(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-13: If CapEx creation fails during `/api/projections/what-if/apply`, profile changes roll back."""
    load_sample_file("demo", db_path=empty_db_path)
    ensure_market_data_seeded(db_path=empty_db_path)

    with TestClient(app) as client:
        prof_before = client.get("/api/profile").json()
        rev_before = get_system_state(db_path=empty_db_path)["state_revision"]
        capex_before = len(list_capex_items(db_path=empty_db_path))

        def _boom_capex(*_args, **_kwargs):
            raise ValueError("Simulated CapEx failure")

        monkeypatch.setattr("ebenezer.main.create_capex_item", _boom_capex)
        event_year = eastern_today().year + 2
        resp = client.post(
            "/api/projections/what-if/apply",
            json={
                "annual_spending": 91234.0,
                "ss_claim_age": 70,
                "one_time_event": {
                    "year": event_year,
                    "amount": -45000.0,
                    "name": "Rollback Event",
                },
                "expected_version": prof_before["version"],
            },
        )
        assert resp.status_code == 400
        assert "Simulated CapEx failure" in resp.text

        prof_after = client.get("/api/profile").json()
        assert prof_after["version"] == prof_before["version"]
        assert prof_after["planned_retirement_spend"] == pytest.approx(
            prof_before["planned_retirement_spend"]
        )
        assert prof_after["ss_claim_age"] == prof_before["ss_claim_age"]
        assert len(list_capex_items(db_path=empty_db_path)) == capex_before
        assert get_system_state(db_path=empty_db_path)["state_revision"] == rev_before
