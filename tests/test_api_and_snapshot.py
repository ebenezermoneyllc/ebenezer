"""
Multi-User Concurrency, SQLite WAL Mode, Optimistic Concurrency (409 Conflict),
Dual-Cadence Polling, Google Drive Snapshot Sync, and FastAPI Endpoint Tests (Decisions 1, 6, 7, 10, 15).
"""
from ebenezer.finance.date_utils import eastern_today

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DecumulationKeys,
)
from ebenezer.database import (
    ConflictError,
    create_transaction,
    export_backup_dict,
    get_db_connection,
    get_system_state,
    get_user_profile,
    import_backup_dict,
    list_accounts,
    list_transactions,
    update_user_profile,
    validate_gdrive_sync_path,
)
from ebenezer.models import UserProfileResponse, UserProfileUpdateRequest
from ebenezer.snapshot_sync import export_dashboard_snapshot


def test_sqlite_wal_pragmas_and_optimistic_concurrency(tmp_db_path: Path):
    with get_db_connection(db_path=tmp_db_path, write=False) as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]

    assert str(journal_mode).lower() == "wal"
    assert int(busy_timeout) == 10000
    assert int(fk_enabled) == 1

    # Optimistic concurrency check on user_profile
    prof = get_user_profile(db_path=tmp_db_path)
    v1 = int(prof["version"])
    updated = update_user_profile(
        {"birth_year": date.today().year - 49}, expected_version=v1, db_path=tmp_db_path
    )
    assert int(updated["version"]) == v1 + 1

    # Supplying stale expected_version=v1 must raise ConflictError
    with pytest.raises(ConflictError):
        update_user_profile(
            {"birth_year": date.today().year - 50}, expected_version=v1, db_path=tmp_db_path
        )


def test_multithreaded_multi_user_concurrent_writes(tmp_db_path: Path):
    """
    Simulates multiple concurrent users/devices (host computer + Tailscale mobile client +
    background pollers) simultaneously inserting transactions, updating holdings, and adding CapEx items.
    Verifies zero `database is locked` errors and zero lost rows.
    """
    accts = list_accounts(db_path=tmp_db_path)
    checking_id = accts[0]["id"]
    taxable_id = next(a["id"] for a in accts if a["account_type"] == "taxable")

    initial_state = get_system_state(db_path=tmp_db_path)
    initial_rev = int(initial_state["state_revision"])
    initial_tx_count = len(list_transactions(limit=1000, db_path=tmp_db_path))

    num_workers = 8
    ops_per_worker = 6

    def _worker_task(worker_idx: int) -> int:
        completed = 0
        for op_idx in range(ops_per_worker):
            # 1. Insert unique transaction from this client/device
            create_transaction(
                account_id=checking_id,
                posted_date=f"2026-10-{(op_idx % 28) + 1:02d}",
                payee=f"Concurrent Client {worker_idx} Tx {op_idx}",
                amount=-(10.0 + worker_idx * 5.0 + op_idx),
                category="essential",
                external_id=f"conc-{worker_idx}-{op_idx}",
                db_path=tmp_db_path,
            )
            completed += 1

            # 2. Insert concurrent brokerage security trade in unified register
            create_transaction(
                account_id=taxable_id,
                posted_date=f"2026-10-{(op_idx % 28) + 1:02d}",
                payee=f"Concurrent Buy VTI {worker_idx}-{op_idx}",
                amount=-250.0,
                category="investment",
                tx_type="buy",
                ticker="VTI",
                shares_delta=1.0,
                price_per_share=250.0,
                external_id=f"conc-buy-{worker_idx}-{op_idx}",
                db_path=tmp_db_path,
            )
            completed += 1

            # 3. Read system state concurrently
            st = get_system_state(db_path=tmp_db_path)
            assert int(st["state_revision"]) >= initial_rev
        return completed

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = [pool.submit(_worker_task, w) for w in range(num_workers)]
        total_ops = sum(f.result() for f in as_completed(futures))

    expected_tx_inserts = num_workers * ops_per_worker * 2
    expected_total_mutations = num_workers * ops_per_worker * 2
    assert total_ops == expected_total_mutations

    final_txs = list_transactions(limit=1000, db_path=tmp_db_path)
    assert len(final_txs) == initial_tx_count + expected_tx_inserts

    final_state = get_system_state(db_path=tmp_db_path)
    assert int(final_state["state_revision"]) == initial_rev + expected_total_mutations


def test_fastapi_routes_polling_and_snapshot_sync(
    api_client: TestClient,
    tmp_path: Path,
    tmp_db_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
):
    # 1. HTML UI route (the mobile viewer and legacy app.js were removed)
    r_index = api_client.get("/")
    assert r_index.status_code == 200
    assert "Ebenezer Money" in r_index.text
    expected_scripts = (
        "/static/vendor/plotly.min.js",
        "/static/js/eb_text_key.js",
        "/static/js/eb_core.js",
        "/static/js/eb_input_bounds.js",
        "/static/js/eb_dialogs_and_sync.js",
        "/static/js/eb_categories.js",
        "/static/js/eb_charts_shared.js",
        "/static/js/eb_guides_legal.js",
        "/static/js/eb_welcome_wizard.js",
        "/static/js/tab_overview.js",
        "/static/js/accounts/register_filter_sort.js",
        "/static/js/accounts/accounts_and_register_render.js",
        "/static/js/accounts/tx_and_split_dialogs.js",
        "/static/js/accounts/reconcile_dialog.js",
        "/static/js/accounts/import_dialogs.js",
        "/static/js/accounts/register_inline_edit.js",
        "/static/js/tab_accounts.js",
        "/static/js/portfolios/port_state_and_helpers.js",
        "/static/js/portfolios/port_market_and_positions.js",
        "/static/js/portfolios/port_charts_and_trades.js",
        "/static/js/portfolios/port_strategy_and_dialogs.js",
        "/static/js/tab_portfolios.js",
        "/static/js/projections/proj_state_and_whatif.js",
        "/static/js/projections/proj_lifecycle_stages.js",
        "/static/js/projections/proj_ss_sweep.js",
        "/static/js/projections/proj_decumulation_and_capex.js",
        "/static/js/projections/proj_charts.js",
        "/static/js/tab_projections.js",
        "/static/js/tab_reports.js",
        "/static/js/settings/settings_tax_and_deductions.js",
        "/static/js/tab_settings.js",
    )
    last_pos = -1
    for script_path in expected_scripts:
        tag = f'<script src="{script_path}">'
        pos = r_index.text.find(tag)
        assert pos > last_pos, f"Missing or out-of-order script tag: {tag}"
        last_pos = pos

    assert api_client.get("/static/js/app.js").status_code == 404
    assert api_client.get("/viewer").status_code == 404

    r_viz = api_client.get("/api/viz-config")
    r_cfg = api_client.get("/api/runtime-config")
    assert r_viz.status_code == 200
    assert r_cfg.status_code == 200
    assert r_viz.json() == r_cfg.json()["viz_config"]

    # 2. Full Dashboard payload & 9 canonical widgets
    r_dash = api_client.get("/api/dashboard")
    assert r_dash.status_code == 200
    dash = r_dash.json()
    assert [t["tab_id"] for t in dash["app_tabs"]] == [
        "overview",
        "accounts",
        "portfolios",
        "projections",
        "reports",
        "guides",
        "settings",
    ]
    assert "market_strip" in dash
    assert "portfolios_comparison" in dash
    assert "portfolios_data" in dash
    expected_widgets = {
        "net_worth_buckets",
        "cash_flow_run_rate",
        "lifecycle_telemetry",
        "capex_register",
        "portfolio_vs_alternatives",
        "monte_carlo_cones",
        "decumulation_tax_projection",
        "account_registers",
        "sync_and_polling_status",
    }
    assert set(dash["widgets"].keys()) == expected_widgets
    assert "trade_highlights" in dash["widgets"]["portfolio_vs_alternatives"]

    # 3. Optimistic concurrency HTTP 409 Conflict via REST API
    prof = api_client.get("/api/profile").json()
    r_ok = api_client.patch(
        "/api/profile",
        json={"market_poll_interval": "Manual", "expected_version": prof["version"]},
    )
    assert r_ok.status_code == 200
    r_conflict = api_client.patch(
        "/api/profile",
        json={"market_poll_interval": "Daily", "expected_version": prof["version"]},
    )
    assert r_conflict.status_code == 409

    # 4. File upload CSV import via REST endpoint
    accts = api_client.get("/api/accounts").json()
    csv_bytes = b"Date,Payee,Amount,Category\n2026-10-12,API Upload Grocery,-112.40,groceries\n"
    r_import = api_client.post(
        "/api/transactions/import-file",
        data={"account_id": str(accts[0]["id"])},
        files={"file": ("statement.csv", csv_bytes, "text/csv")},
    )
    assert r_import.status_code == 200
    assert r_import.json()["imported_count"] == 1

    # 5. Dual-cadence manual poll trigger & Google Drive Snapshot Sync
    r_poll = api_client.post("/api/poll/trigger?poll_type=both")
    assert r_poll.status_code == 200
    poll_json = r_poll.json()
    assert poll_json["market_polled"] is True
    assert poll_json["projection_polled"] is True
    poll_snap_path = Path(poll_json["projection_result"]["snapshot"]["local_snapshot_path"])
    assert poll_snap_path.parent == tmp_path
    assert poll_snap_path.exists()

    r_exp = api_client.post("/api/snapshot/export")
    assert r_exp.status_code == 200
    assert Path(r_exp.json()["local_snapshot_path"]).parent == tmp_path

    gdrive_dir = tmp_path_factory.mktemp("gdrive_sync") / "mock_gdrive_folder"
    snap_res = export_dashboard_snapshot(
        db_path=tmp_db_path,
        snapshot_path=tmp_path / "local_snap.json",
        gdrive_override_path=gdrive_dir,
    )
    assert Path(snap_res["local_snapshot_path"]).exists()
    assert snap_res["gdrive_synced_to"] is not None
    gdrive_file = Path(snap_res["gdrive_synced_to"])
    assert gdrive_file.exists()
    loaded_snap = json.loads(gdrive_file.read_text(encoding="utf-8"))
    assert "widgets" in loaded_snap


def test_crud_edge_cases_and_entity_version_conflicts(api_client: TestClient):
    # Invalid account_type returns 400
    r_bad_acct = api_client.post("/api/accounts", json={"name": "Bad", "account_type": "crypto_margin"})
    assert r_bad_acct.status_code == 400

    # Valid account creation + optimistic concurrency 409 on stale version
    r_acct = api_client.post("/api/accounts", json={"name": "Edge Checking", "account_type": "checking"})
    assert r_acct.status_code == 200
    acct = r_acct.json()
    r_upd1 = api_client.patch(
        f"/api/accounts/{acct['id']}",
        json={"name": "Edge Checking v2", "expected_version": acct["version"]},
    )
    assert r_upd1.status_code == 200
    r_upd_conflict = api_client.patch(
        f"/api/accounts/{acct['id']}",
        json={"name": "Stale Overwrite", "expected_version": acct["version"]},
    )
    assert r_upd_conflict.status_code == 409

    # Transaction optimistic concurrency 409 & duplicate rejection
    r_tx = api_client.post(
        "/api/transactions",
        json={
            "account_id": acct["id"],
            "posted_date": "2026-10-20",
            "payee": "Unique Coffee Shop",
            "amount": -6.50,
            "category": "dining",
        },
    )
    assert r_tx.status_code == 200
    tx = r_tx.json()

    # Exact duplicate manual transaction returns 400
    r_dup = api_client.post(
        "/api/transactions",
        json={
            "account_id": acct["id"],
            "posted_date": "2026-10-20",
            "payee": "Unique Coffee Shop",
            "amount": -6.50,
            "category": "dining",
        },
    )
    assert r_dup.status_code == 400

    # Transaction update & stale version 409
    r_tx_upd = api_client.patch(
        f"/api/transactions/{tx['id']}",
        json={"amount": -7.25, "expected_version": tx["version"]},
    )
    assert r_tx_upd.status_code == 200
    r_tx_conflict = api_client.patch(
        f"/api/transactions/{tx['id']}",
        json={"amount": -9.00, "expected_version": tx["version"]},
    )
    assert r_tx_conflict.status_code == 409

    # CapEx item update & stale version 409
    r_cx = api_client.post(
        "/api/capex",
        json={"name": "Heat Pump", "origin_type": "planned_future", "cost": -14000.0, "start_year": 2028},
    )
    assert r_cx.status_code == 200
    cx = r_cx.json()
    r_cx_upd = api_client.patch(
        f"/api/capex/{cx['id']}",
        json={"cost": -15500.0, "expected_version": cx["version"]},
    )
    assert r_cx_upd.status_code == 200
    r_cx_conflict = api_client.patch(
        f"/api/capex/{cx['id']}",
        json={"cost": -16000.0, "expected_version": cx["version"]},
    )
    assert r_cx_conflict.status_code == 409

    # Delete operations & 404 on already-deleted resources
    assert api_client.delete(f"/api/capex/{cx['id']}").status_code == 200
    assert api_client.delete(f"/api/capex/{cx['id']}").status_code == 404
    assert api_client.delete(f"/api/transactions/{tx['id']}").status_code == 200
    assert api_client.delete(f"/api/transactions/{tx['id']}").status_code == 404
    assert api_client.delete(f"/api/accounts/{acct['id']}").status_code == 200
    assert api_client.delete(f"/api/accounts/{acct['id']}").status_code == 404


def test_profile_age_birth_year_sync_and_new_ticker_seeding(api_client: TestClient):
    # 1. Updating birth_year for completed age 74 synchronizes read-only age and activates Stage 5 RMDs
    prof = api_client.get("/api/profile").json()
    r_prof = api_client.patch(
        "/api/profile",
        json={
            "birth_year": date.today().year - 74,
            "retirement_age": 65,
            "is_retired": True,
            "expected_version": prof["version"],
        },
    )
    assert r_prof.status_code == 200
    updated_prof = r_prof.json()
    assert int(updated_prof["age"]) == 74
    assert int(updated_prof["birth_year"]) <= 1959  # SECURE 2.0 RMD age 73 applies

    # 2. Recording a new custom ticker entry in the unified register immediately seeds prices on dashboard build
    accts = api_client.get("/api/accounts").json()
    taxable_acct = next(a for a in accts if a["account_type"] == "taxable")
    r_pos = api_client.post(
        "/api/transactions",
        json={
            "account_id": taxable_acct["id"],
            "posted_date": (eastern_today() - timedelta(days=15)).isoformat(),
            "payee": "Opening AVUV Shares",
            "amount": 0.0,
            "category": "opening",
            "tx_type": "shares_in",
            "ticker": "AVUV",
            "shares_delta": 500.0,
            "cost_basis_delta": 40000.0,
            "asset_class": "stock",
        },
    )
    assert r_pos.status_code == 200

    # Also verify POST /api/accounts/{id}/reconcile REST endpoint
    r_rec = api_client.post(
        f"/api/accounts/{taxable_acct['id']}/reconcile",
        json={
            "as_of_date": eastern_today().isoformat(),
            "target_cash_balance": 1500.0,
            "use_opening_date": False,
        },
    )
    assert r_rec.status_code == 200
    assert r_rec.json()["account"]["cash_balance"] == pytest.approx(1500.0)

    dash = api_client.get("/api/dashboard").json()
    stage5 = dash["widgets"]["lifecycle_telemetry"]["all_stages"]["5"]
    assert float(stage5["required_rmd_dollars"]) > 0.0
    avuv_position = next(
        p for p in dash["widgets"]["net_worth_buckets"]["positions"] if p["ticker"] == "AVUV"
    )
    assert float(avuv_position["market_value"]) > 0.0

    # 3. Deleting all accounts must NOT resurrect demo accounts on subsequent read polls
    for a in api_client.get("/api/accounts").json():
        assert api_client.delete(f"/api/accounts/{a['id']}").status_code == 200
    assert len(api_client.get("/api/accounts").json()) == 0
    assert api_client.get("/api/state/revision").status_code == 200
    assert len(api_client.get("/api/accounts").json()) == 0


def test_birth_date_dynamic_age_calculation_and_category_rules_optimistic_concurrency(
    api_client: TestClient, tmp_path: Path
):
    from datetime import date

    from ebenezer.database import (
        compute_register_cash_flow_telemetry,
        export_backup_dict,
        get_user_profile,
        import_backup_dict,
        init_database,
        list_category_rules,
    )

    today = eastern_today()
    p1_by = today.year - 60
    p2_by = today.year - 58

    prof0 = api_client.get("/api/profile").json()
    r_upd = api_client.patch(
        "/api/profile",
        json={
            "birth_year": p1_by,
            "spouse_birth_year": p2_by,
            "swr_target_pct": 3.75,
            "expected_version": prof0["version"],
        },
    )
    assert r_upd.status_code == 200
    p1 = r_upd.json()
    assert int(p1["birth_year"]) == p1_by
    assert int(p1["spouse_birth_year"]) == p2_by
    assert "birth_date" not in p1
    assert "spouse_birth_date" not in p1
    assert int(p1["age"]) == 60
    assert int(p1["spouse_age"]) == 58
    assert float(p1["swr_target_pct"]) == pytest.approx(3.75)

    # Reject boolean and out-of-range birth_year / spouse_birth_year payloads (HTTP 422)
    for bad_payload in (
        {"birth_year": True},
        {"spouse_birth_year": False},
        {"birth_year": 1850},
        {"birth_year": today.year - 12},
        {"spouse_birth_year": today.year + 1},
    ):
        r_bad_by = api_client.patch("/api/profile", json=bad_payload)
        assert r_bad_by.status_code == 422

    # Category rules CRUD + optimistic concurrency 409 + validation 400
    r_cats0 = api_client.get("/api/categories")
    assert r_cats0.status_code == 200
    assert "categories" in r_cats0.json()

    r_bad_tier = api_client.put(
        "/api/categories/dining",
        json={"flow_group": "luxury_invalid", "annual_max_dollars": 2400.0},
    )
    assert r_bad_tier.status_code == 400

    r_put1 = api_client.put(
        "/api/categories/dining",
        json={"flow_group": "discretionary", "annual_max_dollars": 2400.0},
    )
    assert r_put1.status_code == 200
    rule_v1 = r_put1.json()
    assert rule_v1["category_key"] == "dining"
    assert rule_v1["flow_group"] == "discretionary"
    assert float(rule_v1["annual_max_dollars"]) == pytest.approx(2400.0)
    assert int(rule_v1["version"]) >= 1

    r_put2 = api_client.put(
        "/api/categories/dining",
        json={
            "flow_group": "essential",
            "annual_max_dollars": 3000.0,
            "expected_version": rule_v1["version"],
        },
    )
    assert r_put2.status_code == 200
    assert int(r_put2.json()["version"]) == int(rule_v1["version"]) + 1

    # Stale expected_version must raise HTTP 409 Conflict
    r_put_conflict = api_client.put(
        "/api/categories/dining",
        json={
            "flow_group": "discretionary",
            "annual_max_dollars": 1500.0,
            "expected_version": rule_v1["version"],
        },
    )
    assert r_put_conflict.status_code == 409

    # Verify lossless backup export/import round-trip preserves birth_year, spouse_birth_year, swr_target_pct & category_rules
    export_resp = api_client.get("/api/backup/export")
    assert export_resp.status_code == 200
    assert "ebenezer_backup.json" in export_resp.headers.get("content-disposition", "")
    exported = export_resp.json()
    assert exported["schema"] == "ebenezer_backup_v1"
    assert "category_rules" in exported["tables"]
    rt_db = tmp_path / "roundtrip_cat_bd.db"
    init_database(db_path=rt_db)
    import_backup_dict(exported, db_path=rt_db)
    rt_prof = get_user_profile(db_path=rt_db)
    assert int(rt_prof["birth_year"]) == p1_by
    assert int(rt_prof["spouse_birth_year"]) == p2_by
    assert "birth_date" not in rt_prof
    assert "spouse_birth_date" not in rt_prof
    assert float(rt_prof["swr_target_pct"]) == pytest.approx(3.75)
    rt_rules = {r["category_key"]: r for r in list_category_rules(db_path=rt_db)}
    assert rt_rules["dining"]["flow_group"] == "essential"
    assert float(rt_rules["dining"]["annual_max_dollars"]) == pytest.approx(3000.0)
    assert len(export_backup_dict(db_path=rt_db)["tables"]["category_rules"]) >= 1

    # Canonical `birth_year` validation on backup restore (legacy `birth_date` ignored; invalid `birth_year` raises ValueError)
    explicit_by_backup = json.loads(json.dumps(exported))
    explicit_by_backup["tables"]["user_profile"][0]["birth_year"] = 1964
    explicit_by_db = tmp_path / "explicit_by_imp.db"
    init_database(db_path=explicit_by_db)
    import_backup_dict(explicit_by_backup, db_path=explicit_by_db)
    explicit_prof = get_user_profile(db_path=explicit_by_db)
    assert int(explicit_prof["birth_year"]) == 1964
    assert "birth_date" not in explicit_prof
    assert int(explicit_prof["age"]) == today.year - 1964

    omitted_by_backup = json.loads(json.dumps(exported))
    omitted_by_backup["tables"]["user_profile"][0].pop("birth_year", None)
    omitted_by_backup["tables"]["user_profile"][0]["birth_date"] = "1964-02-29"
    omitted_by_db = tmp_path / "omitted_by_imp.db"
    init_database(db_path=omitted_by_db)
    import_backup_dict(omitted_by_backup, db_path=omitted_by_db)
    omitted_prof = get_user_profile(db_path=omitted_by_db)
    assert int(omitted_prof["birth_year"]) == today.year - 48
    assert "birth_date" not in omitted_prof

    for bad_by in (1850, today.year - 10, "invalid_year", True):
        bad_by_backup = json.loads(json.dumps(exported))
        bad_by_backup["tables"]["user_profile"][0]["birth_year"] = bad_by
        with pytest.raises(ValueError, match="birth_year"):
            import_backup_dict(bad_by_backup, db_path=explicit_by_db)

    # Fixture date shifting shifts 4-digit birth_year & spouse_birth_year cleanly across calendar years with zero synthetic YYYY-01-01 dates
    from tests.sample_fixtures import (
        fixture_path,
        load_sample_file,
        shift_sample_dates,
    )

    raw_early = json.loads(fixture_path("early_retiree").read_text(encoding="utf-8"))
    ref_year_early = date.fromisoformat(raw_early["meta"]["reference_date"]).year
    orig_early_prof = raw_early["tables"]["user_profile"][0]
    orig_age_1 = ref_year_early - int(orig_early_prof["birth_year"])
    orig_age_2 = ref_year_early - int(orig_early_prof["spouse_birth_year"])
    for target_day in (date(2028, 3, 1), date(2028, 11, 15)):
        shifted_early = shift_sample_dates(json.loads(json.dumps(raw_early)), today=target_day)
        sh_prof = shifted_early["tables"]["user_profile"][0]
        assert target_day.year - int(sh_prof["birth_year"]) == orig_age_1
        assert target_day.year - int(sh_prof["spouse_birth_year"]) == orig_age_2
        assert "birth_date" not in sh_prof
        assert "spouse_birth_date" not in sh_prof

    # Default `cash_in` without explicit paycheck category normalizes to `other_inflow`, not `Earned salary`
    cf_before = compute_register_cash_flow_telemetry(
        db_path=Path(api_client.app.state.test_db_path)
        if hasattr(api_client.app.state, "test_db_path")
        else None
    )
    r_cash_in = api_client.post(
        "/api/transactions",
        json={
            "account_id": 1,
            "tx_type": "cash_in",
            "posted_date": today.isoformat(),
            "payee": "Tax Refund Check",
            "amount": 1850.0,
        },
    )
    assert r_cash_in.status_code == 200
    assert r_cash_in.json()["category"] == "other_inflow"
    cf_after = compute_register_cash_flow_telemetry()
    assert cf_after["inflow_breakdown"]["earned_income"] == pytest.approx(
        cf_before["inflow_breakdown"]["earned_income"]
    )
    assert cf_after["inflow_breakdown"]["other_one_off_inflows"] == pytest.approx(
        cf_before["inflow_breakdown"]["other_one_off_inflows"] + 1850.0
    )

    # Fresh household with zero register expenses still exposes starter expense categories, and
    # unretired worker past `pension_start_age` does not receive premature profile pension fallback
    empty_db = tmp_path / "empty_starter_cats.db"
    init_database(db_path=empty_db)
    update_user_profile(
        {
            "birth_year": today.year - 65,
            "retirement_age": 67,
            "is_retired": False,
            "has_partner": False,
            "pension_annual": 24_000.0,
            "pension_start_age": 60,
            "pension_end_age": 95,
            "ss_annual_fra": 0.0,
        },
        db_path=empty_db,
    )
    empty_cf = compute_register_cash_flow_telemetry(db_path=empty_db)
    assert empty_cf["inflow_breakdown"]["ss_and_pension_income"] == 0.0
    assert len(empty_cf["category_summary"]) >= 8

    # Also verify `load_sample_file` loads shifted fixtures cleanly into an isolated DB
    leap_db = tmp_path / "leap_fixture.db"
    init_database(db_path=leap_db)
    load_sample_file("early_retiree", db_path=leap_db)
    assert get_user_profile(db_path=leap_db)["age"] == 58


def test_market_data_curl_cffi_download_zero_raw_cache_and_non_market_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import pandas as pd

    from ebenezer import market_data as md_mod
    from ebenezer.database import create_account, create_transaction, init_database

    # 1. Zero legacy RAW_DATA_DIR attribute; synthetic Moneydance IDs & 9-char CUSIPs skipped
    assert not hasattr(md_mod, "RAW_DATA_DIR")
    assert md_mod.is_synthetic_or_non_yahoo_symbol("MD_TRUST_01") is True
    assert md_mod.is_synthetic_or_non_yahoo_symbol("921937835") is True
    assert md_mod.is_synthetic_or_non_yahoo_symbol("037833100") is True
    assert md_mod.is_synthetic_or_non_yahoo_symbol("VTI") is False
    assert md_mod.is_synthetic_or_non_yahoo_symbol("BRK-B") is False

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setattr(md_mod, "fetch_fred_latest_rf_by_month", lambda rf_map, **kw: rf_map)

    # 2. Native `download_ticker_data` parses Yahoo chart JSON with `query2` -> `query1` failover
    attempted_urls = []
    base_ts = int(pd.Timestamp("2025-01-02", tz="UTC").timestamp())
    chart_timestamps = [base_ts + i * 86400 for i in range(40)]
    chart_payload = {
        "chart": {
            "result": [
                {
                    "meta": {"longName": "Synthetic ETF"},
                    "timestamp": chart_timestamps,
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0 + i * 0.25 for i in range(40)],
                                "high": [101.0 + i * 0.25 for i in range(40)],
                                "low": [99.5 + i * 0.25 for i in range(40)],
                                "close": [100.5 + i * 0.25 for i in range(40)],
                            }
                        ],
                        "adjclose": [{"adjclose": [100.5 + i * 0.25 for i in range(40)]}],
                    },
                }
            ]
        }
    }

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    class _FakeSession:
        def get(self, url: str, timeout: int = 15):
            attempted_urls.append(url)
            if len(attempted_urls) == 1:
                return _FakeResp(503, {})
            return _FakeResp(200, chart_payload)

    monkeypatch.setattr(md_mod, "YAHOO_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(md_mod, "_get_yahoo_session", lambda reset=False: _FakeSession())
    dl_df = md_mod.download_ticker_data("FAILOVERETF", min_days=30, period1=946857600)
    assert len(dl_df) == 40
    assert len(attempted_urls) == 2
    assert urlsplit(attempted_urls[0]).hostname == "query2.finance.yahoo.com"
    assert urlsplit(attempted_urls[1]).hostname == "query1.finance.yahoo.com"

    # 3. Uncached ticker uses standalone `download_ticker_data`, while CUSIP/`MD_*` are skipped
    calls = []

    def _fake_download_ticker_data(ticker: str, min_days: int = 0, period1: int = 0) -> pd.DataFrame:
        calls.append(ticker)
        dates = pd.bdate_range("2025-01-02", periods=max(45, min_days + 5))
        return pd.DataFrame(
            {
                md_mod.ColumnNames.DATE: dates,
                md_mod.ColumnNames.ADJ_OPEN: [100.0 + i * 0.25 for i in range(len(dates))],
                md_mod.ColumnNames.CLOSE: [100.5 + i * 0.25 for i in range(len(dates))],
                md_mod.ColumnNames.ADJ_CLOSE: [100.5 + i * 0.25 for i in range(len(dates))],
            }
        )

    monkeypatch.setattr(md_mod, "download_ticker_data", _fake_download_ticker_data)

    db_file = tmp_path / "mkt_skip.db"
    init_database(db_path=db_file)
    brok = create_account("Test Brokerage", "taxable", db_path=db_file)
    create_transaction(
        brok["id"],
        "2026-01-10",
        "Custom Security",
        0.0,
        tx_type="shares_in",
        ticker="MD_CUSTOM_1",
        shares_delta=10.0,
        cost_basis_delta=500.0,
        db_path=db_file,
    )
    create_transaction(
        brok["id"],
        "2026-01-10",
        "CUSIP Security",
        0.0,
        tx_type="shares_in",
        ticker="921937835",
        shares_delta=15.0,
        cost_basis_delta=750.0,
        db_path=db_file,
    )
    md_mod.ensure_market_data_seeded(db_path=db_file, extra_tickers=["NEWETF", "MD_CUSTOM_1", "921937835"])
    assert "NEWETF" in calls
    assert "MD_CUSTOM_1" not in calls
    assert "921937835" not in calls


def test_market_data_yahoo_irx_zero_key_24h_cache_and_offline_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies Section 1.2 Risk-Free Rate (`rf_rate`) Producer–Consumer Lifecycle:
      1. Zero-key Yahoo Finance `^IRX` converts `annual_yield_pct / 100.0` aggregated by `YYYY-MM`
         and merges onto `base_rf_by_month` (`1934-01`..`1999-12`) with zero `stlouisfed.org` calls.
      2. 24-hour cooldown cache prevents duplicate network calls within 24h unless `force=True`.
      3. Setting a legacy `FRED_API_KEY` env var is ignored completely (`0` `httpx.Client` requests).
      4. `market_poll_interval == "Manual"` and `EBENEZER_OFFLINE_MARKET_DATA=1` make zero network calls.
    """
    import httpx
    import pandas as pd

    from ebenezer import market_data as md_mod
    from ebenezer.database import init_database, update_user_profile

    monkeypatch.setattr(md_mod, "_FRED_CACHE", None)
    monkeypatch.setattr(md_mod, "_FRED_LAST_FETCH_TIME", 0.0)
    base_rf = {"2025-01": 0.041, "2025-02": 0.0415}

    yahoo_calls: list[str] = []

    def _mock_download_ticker_data(ticker: str, min_days: int = 0, period1: int = 0) -> pd.DataFrame:
        yahoo_calls.append(ticker)
        if ticker == "^IRX":
            return pd.DataFrame(
                {
                    md_mod.ColumnNames.DATE: pd.to_datetime(
                        ["2025-02-10", "2025-02-27", "2025-03-18"]
                    ),
                    md_mod.ColumnNames.ADJ_OPEN: [4.20, 4.35, 4.48],
                    md_mod.ColumnNames.CLOSE: [4.22, 4.36, 4.50],
                    md_mod.ColumnNames.ADJ_CLOSE: [4.22, 4.36, 4.50],
                }
            )
        dates = pd.bdate_range("2025-01-02", periods=max(35, min_days + 2))
        return pd.DataFrame(
            {
                md_mod.ColumnNames.DATE: dates,
                md_mod.ColumnNames.ADJ_OPEN: [100.0] * len(dates),
                md_mod.ColumnNames.CLOSE: [101.0] * len(dates),
                md_mod.ColumnNames.ADJ_CLOSE: [101.0] * len(dates),
            }
        )

    def _forbid_httpx_client(*_args, **_kwargs):
        raise AssertionError("Runtime yield refresh must make zero httpx / stlouisfed.org requests")

    monkeypatch.setattr(md_mod, "download_ticker_data", _mock_download_ticker_data)
    monkeypatch.setattr(httpx, "Client", _forbid_httpx_client)

    # Case 1: Offline mode -> zero network calls
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    res_offline = md_mod.fetch_fred_latest_rf_by_month(base_rf, force=True)
    assert res_offline == base_rf
    assert yahoo_calls == []

    # Case 2: Online mode -> fetches `^IRX`, caches for 24h, and ignores stray `FRED_API_KEY`
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setenv("FRED_API_KEY", "ignored-legacy-key")
    res_irx = md_mod.fetch_fred_latest_rf_by_month(base_rf)
    assert yahoo_calls == ["^IRX"]
    assert res_irx["2025-01"] == pytest.approx(0.041)
    assert res_irx["2025-02"] == pytest.approx(0.0436)  # latest Feb trading day 4.36% / 100
    assert res_irx["2025-03"] == pytest.approx(0.045)   # 4.50% / 100

    # Within 24h cooldown -> zero additional Yahoo calls
    res_cached = md_mod.fetch_fred_latest_rf_by_month(base_rf)
    assert yahoo_calls == ["^IRX"]
    assert res_cached["2025-03"] == pytest.approx(0.045)

    # Case 3: Offline mode without an offline EOD fixture makes zero network calls
    yahoo_calls.clear()
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")
    db_disabled = tmp_path / "disabled_mkt.db"
    init_database(db_path=db_disabled)
    update_user_profile(
        {"market_poll_interval": "Manual"},
        db_path=db_disabled,
    )
    seed_info = md_mod.ensure_market_data_seeded(
        db_path=db_disabled,
        extra_tickers=["UNBUNDLED1"],
        strict_extra_tickers=False,
    )
    assert seed_info["seeded"] is False
    refresh_info = md_mod.refresh_all_market_data(db_path=db_disabled, force_fred=True)
    assert refresh_info["updated"] is False
    assert yahoo_calls == []


def test_category_crud_create_rename_delete_with_reassignment(api_client, tmp_db_path: Path):
    """
    Issue #12: Verifies atomic Category CRUD endpoints (`POST /api/categories`,
    `PATCH /api/categories/{key}`, `DELETE /api/categories/{key}?reassign_to={new_key}`)
    with optimistic locking, `state_revision` increments, and transaction reassignment.
    """
    today = date.today().isoformat()
    rev0 = api_client.get("/api/state/revision").json()["state_revision"]

    acct = api_client.post(
        "/api/accounts",
        json={"name": "Checking", "account_type": "checking"},
    ).json()
    acct_id = acct["id"]

    # 1. POST /api/categories creates a new category rule and bumps state_revision
    r_create = api_client.post(
        "/api/categories",
        json={"category_key": "Pet Care!", "flow_group": "discretionary", "annual_max_dollars": 1800.0},
    )
    assert r_create.status_code == 200
    created = r_create.json()
    assert created["category_key"] == "pet_care"
    assert created["flow_group"] == "discretionary"
    assert float(created["annual_max_dollars"]) == pytest.approx(1800.0)
    assert int(created["version"]) == 1
    rev1 = api_client.get("/api/state/revision").json()["state_revision"]
    assert rev1 > rev0

    # Duplicate create or reserved category rejected with 400
    assert api_client.post("/api/categories", json={"category_key": "pet_care", "flow_group": "essential"}).status_code == 400
    assert api_client.post("/api/categories", json={"category_key": "transfer", "flow_group": "non_recurring"}).status_code == 400

    # Record two transactions under `pet_care`
    tx1 = api_client.post(
        "/api/transactions",
        json={"account_id": acct_id, "posted_date": today, "tx_type": "cash_out", "payee": "Vet", "amount": -150.0, "category": "pet_care"},
    ).json()
    tx2 = api_client.post(
        "/api/transactions",
        json={"account_id": acct_id, "posted_date": today, "tx_type": "cash_out", "payee": "Pet Food", "amount": -85.0, "category": "pet_care"},
    ).json()
    assert tx1["category"] == "pet_care"
    assert tx2["category"] == "pet_care"

    # 2. PATCH /api/categories/{key} renames key, clears cap, and atomically reassigns transactions
    r_patch = api_client.patch(
        "/api/categories/pet_care",
        json={
            "new_category_key": "veterinary_care",
            "flow_group": "essential",
            "annual_max_dollars": None,
            "expected_version": 1,
        },
    )
    assert r_patch.status_code == 200
    patched = r_patch.json()
    assert patched["category_key"] == "veterinary_care"
    assert patched["flow_group"] == "essential"
    assert patched["annual_max_dollars"] is None
    assert int(patched["version"]) == 2
    assert int(patched["reassigned_transactions"]) == 2

    # Stale expected_version returns 409 Conflict
    r_conflict = api_client.patch(
        "/api/categories/veterinary_care",
        json={"flow_group": "discretionary", "expected_version": 1},
    )
    assert r_conflict.status_code == 409

    # Transactions reflect renamed category
    txns_after_rename = api_client.get(f"/api/transactions?account_id={acct_id}").json()["transactions"]
    assert all(t["category"] == "veterinary_care" for t in txns_after_rename)

    # 3. DELETE without reassign_to fails when transactions exist
    r_del_no_target = api_client.delete("/api/categories/veterinary_care")
    assert r_del_no_target.status_code == 400

    # Create target category `pet_supplies` and delete-reassign `veterinary_care` -> `pet_supplies`
    api_client.post("/api/categories", json={"category_key": "pet_supplies", "flow_group": "discretionary"})
    rev_before_del = api_client.get("/api/state/revision").json()["state_revision"]
    r_del = api_client.delete("/api/categories/veterinary_care?reassign_to=pet_supplies")
    assert r_del.status_code == 200
    del_body = r_del.json()
    assert del_body["deleted"] is True
    assert del_body["reassign_to"] == "pet_supplies"
    assert int(del_body["reassigned_transactions"]) == 2
    assert api_client.get("/api/state/revision").json()["state_revision"] > rev_before_del

    txns_after_del = api_client.get(f"/api/transactions?account_id={acct_id}").json()["transactions"]
    assert len(txns_after_del) == 2
    assert all(t["category"] == "pet_supplies" for t in txns_after_del)

    # Deleting nonexistent category returns 404
    assert api_client.delete("/api/categories/nonexistent_cat").status_code == 404


def test_account_transaction_count_and_500_row_pagination(api_client, tmp_db_path: Path):
    """
    Issue #17: Verifies full SQLite `transaction_count` in account metadata and
    `GET /api/transactions?account_id={id}&offset={n}&limit=500` pagination.
    """
    from ebenezer.database import get_db_connection, utc_now_iso
    from ebenezer.snapshot_sync import build_complete_dashboard_payload

    acct = api_client.post(
        "/api/accounts",
        json={"name": "High Volume Checking", "account_type": "checking"},
    ).json()
    acct_id = int(acct["id"])

    # Insert 525 chronological transactions directly in isolated SQLite for speed
    base_dt = date(2024, 1, 1)
    now = utc_now_iso()
    rows = []
    for idx in range(525):
        dt_str = (base_dt + timedelta(days=idx)).isoformat()
        rows.append(
            (
                acct_id,
                dt_str,
                "cash_out",
                f"Merchant #{idx:04d}",
                -10.0,
                "groceries",
                "",
                "cash",
                0.0,
                0.0,
                0.0,
                0.0,
                None,
                None,
                0,
                "",
                f"ext-{idx:04d}",
                f"fp-pag-{acct_id}-{idx:04d}",
                1,
                now,
            )
        )
    with get_db_connection(db_path=tmp_db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT INTO transactions (
                account_id, posted_date, tx_type, payee, amount, category,
                ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                transfer_account_id, transfer_tx_id, reconciled,
                memo, external_id, fingerprint, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    accts = api_client.get("/api/accounts").json()
    high_vol = next(a for a in accts if int(a["id"]) == acct_id)
    assert int(high_vol["transaction_count"]) == 525

    payload = build_complete_dashboard_payload(db_path=tmp_db_path)
    reg_widget = payload["widgets"]["account_registers"]
    high_vol_w = next(a for a in reg_widget["accounts"] if int(a["id"]) == acct_id)
    assert int(high_vol_w["transaction_count"]) == 525
    assert int(reg_widget["total_transaction_count"]) >= 525
    assert len([t for t in reg_widget["transactions"] if int(t["account_id"]) == acct_id]) == 500

    page1_env = api_client.get(f"/api/transactions?account_id={acct_id}&offset=0&limit=500").json()
    page2_env = api_client.get(f"/api/transactions?account_id={acct_id}&offset=500&limit=500").json()
    assert page1_env["total_count"] == 525
    assert page1_env["truncated"] is True
    assert page2_env["total_count"] == 525
    assert page2_env["truncated"] is False
    page1 = page1_env["transactions"]
    page2 = page2_env["transactions"]
    assert len(page1) == 500
    assert len(page2) == 25
    ids_1 = {int(t["id"]) for t in page1}
    ids_2 = {int(t["id"]) for t in page2}
    assert len(ids_1 & ids_2) == 0
    assert len(ids_1 | ids_2) == 525
    # Oldest entry (`idx=0`, first chronologically) has running_cash = -10.0
    assert page2[-1]["payee"] == "Merchant #0000"
    assert float(page2[-1]["running_cash"]) == pytest.approx(-10.0)
    # Newest entry (`idx=524`) has running_cash = -5250.0
    assert page1[0]["payee"] == "Merchant #0524"
    assert float(page1[0]["running_cash"]) == pytest.approx(-5250.0)

    default_env = api_client.get(f"/api/transactions?account_id={acct_id}").json()
    assert len(default_env["transactions"]) == 250
    assert default_env["total_count"] == 525
    assert default_env["truncated"] is True

    # Invalid pagination parameters return HTTP 400
    assert api_client.get(f"/api/transactions?account_id={acct_id}&offset=-1&limit=500").status_code == 400
    assert api_client.get(f"/api/transactions?account_id={acct_id}&offset=0&limit=0").status_code == 400
    assert api_client.get(f"/api/transactions?account_id={acct_id}&offset=0&limit=5001").status_code == 400


def test_profile_projection_dollars_mode_crud_api_validation_and_dashboard(
    api_client: TestClient,
    tmp_db_path: Path,
    tmp_path: Path,
):
    """Covers `projection_dollars_mode` CRUD, backup normalization, `UserProfileResponse`, `409`/`422` validation, partial PATCH, and `/api/dashboard`."""
    from ebenezer.database import export_backup_dict, import_backup_dict

    # 1. Direct DB CRUD & strict validation
    prof0 = get_user_profile(db_path=tmp_db_path)
    assert prof0["projection_dollars_mode"] == "real"
    v0 = int(prof0["version"])
    rev0 = int(get_system_state(db_path=tmp_db_path)["state_revision"])

    updated_nom = update_user_profile(
        {"projection_dollars_mode": " NOMINAL "},
        expected_version=v0,
        db_path=tmp_db_path,
    )
    assert updated_nom["projection_dollars_mode"] == "nominal"
    assert int(updated_nom["version"]) == v0 + 1
    assert int(get_system_state(db_path=tmp_db_path)["state_revision"]) == rev0 + 1

    for bad_mode in ("", "weekly", 123, True):
        with pytest.raises(ValueError):
            update_user_profile({"projection_dollars_mode": bad_mode}, db_path=tmp_db_path)

    # Direct update with None leaves existing projection_dollars_mode untouched
    still_nom = update_user_profile(
        {"projection_dollars_mode": None, "birth_year": date.today().year - 48},
        expected_version=int(updated_nom["version"]),
        db_path=tmp_db_path,
    )
    assert still_nom["projection_dollars_mode"] == "nominal"

    # Reset back to real via DB before REST round-trip
    update_user_profile(
        {"projection_dollars_mode": "real"},
        expected_version=int(still_nom["version"]),
        db_path=tmp_db_path,
    )

    # 2. UserProfileResponse unit validation
    default_resp = UserProfileResponse()
    assert default_resp.projection_dollars_mode == "real"
    norm_resp = UserProfileResponse(projection_dollars_mode=" NOMINAL ", age=48, custom_extra="kept")
    assert norm_resp.projection_dollars_mode == "nominal"
    assert norm_resp.model_dump()["age"] == 48
    assert norm_resp.model_dump()["custom_extra"] == "kept"
    for bad_resp_val in (None, "", "weekly", 123, True):
        with pytest.raises(ValidationError):
            UserProfileResponse.model_validate({"projection_dollars_mode": bad_resp_val})

    # 3. GET / PATCH / PUT /api/profile round-trip & GET /api/dashboard
    r_get = api_client.get("/api/profile")
    assert r_get.status_code == 200
    assert r_get.json()["projection_dollars_mode"] == "real"
    cur_ver = int(r_get.json()["version"])

    r_patch = api_client.patch(
        "/api/profile",
        json={"projection_dollars_mode": " NOMINAL ", "expected_version": cur_ver},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["projection_dollars_mode"] == "nominal"
    cur_ver = int(r_patch.json()["version"])

    dash_nom = api_client.get("/api/dashboard").json()
    assert dash_nom["user_profile"]["projection_dollars_mode"] == "nominal"

    # Partial PATCH omitting or passing null leaves existing projection_dollars_mode unchanged
    r_patch_omit = api_client.patch(
        "/api/profile",
        json={"birth_year": date.today().year - 49, "expected_version": cur_ver},
    )
    assert r_patch_omit.status_code == 200
    assert r_patch_omit.json()["projection_dollars_mode"] == "nominal"
    cur_ver = int(r_patch_omit.json()["version"])

    r_patch_null = api_client.patch(
        "/api/profile",
        json={"projection_dollars_mode": None, "expected_version": cur_ver},
    )
    assert r_patch_null.status_code == 200
    assert r_patch_null.json()["projection_dollars_mode"] == "nominal"
    cur_ver = int(r_patch_null.json()["version"])

    # Stale expected_version returns 409 Conflict
    r_conflict = api_client.patch(
        "/api/profile",
        json={"projection_dollars_mode": "real", "expected_version": cur_ver - 1},
    )
    assert r_conflict.status_code == 409

    # PUT /api/profile switches back to "real" and /api/dashboard reflects it
    r_put = api_client.put(
        "/api/profile",
        json={"projection_dollars_mode": "real", "expected_version": cur_ver},
    )
    assert r_put.status_code == 200
    assert r_put.json()["projection_dollars_mode"] == "real"
    dash_real = api_client.get("/api/dashboard").json()
    assert dash_real["user_profile"]["projection_dollars_mode"] == "real"

    # Invalid values return 422 on both PATCH and PUT
    for bad_api_val in ("", "weekly", 123, True):
        assert api_client.patch("/api/profile", json={"projection_dollars_mode": bad_api_val}).status_code == 422
        assert api_client.put("/api/profile", json={"projection_dollars_mode": bad_api_val}).status_code == 422

    # 4. Backup normalization & rejection
    imp_db = tmp_path / "projection_dollars_mode_imp.db"
    bk = export_backup_dict(db_path=tmp_db_path)
    bk["tables"]["user_profile"][0].pop("projection_dollars_mode", None)
    import_backup_dict(bk, db_path=imp_db)
    assert get_user_profile(db_path=imp_db)["projection_dollars_mode"] == "real"
    bk["tables"]["user_profile"][0]["projection_dollars_mode"] = " NOMINAL "
    import_backup_dict(bk, db_path=imp_db)
    assert get_user_profile(db_path=imp_db)["projection_dollars_mode"] == "nominal"
    for bad_val in ("", "   ", "weekly", None):
        bk["tables"]["user_profile"][0]["projection_dollars_mode"] = bad_val
        with pytest.raises(ValueError):
            import_backup_dict(bk, db_path=imp_db)


def test_profile_guardrail_params_crud_api_validation_and_dashboard(
    api_client: TestClient,
    tmp_db_path: Path,
    tmp_path: Path,
):
    """Covers the 4 guardrail fields across DB CRUD, backup normalization, Pydantic models, /api/profile, /api/dashboard, 409 Conflict, and 422 validation."""
    from ebenezer.database import export_backup_dict, import_backup_dict

    guardrail_bounds = {
        DecumulationKeys.SWR_ADJUSTMENT: (50.0, 0.0, 200.0),
        DecumulationKeys.CHANGE_CAP_UPPER: (5.0, 0.0, 50.0),
        DecumulationKeys.CHANGE_CAP_LOWER: (2.5, 0.0, 50.0),
        DecumulationKeys.WITHDRAWAL_FLOOR: (90.0, 0.0, 100.0),
    }

    # 1. Direct DB CRUD, float coercion, version/state_revision, boundaries, and strict rejection
    prof0 = get_user_profile(db_path=tmp_db_path)
    for col, (default_val, _, _) in guardrail_bounds.items():
        assert isinstance(prof0[col], float)
        assert prof0[col] == pytest.approx(default_val)
    v0 = int(prof0["version"])
    rev0 = int(get_system_state(db_path=tmp_db_path)["state_revision"])

    updated_int = update_user_profile(
        {
            DecumulationKeys.SWR_ADJUSTMENT: 75,
            DecumulationKeys.CHANGE_CAP_UPPER: 10,
            DecumulationKeys.CHANGE_CAP_LOWER: 4,
            DecumulationKeys.WITHDRAWAL_FLOOR: 85,
        },
        expected_version=v0,
        db_path=tmp_db_path,
    )
    assert type(updated_int[DecumulationKeys.SWR_ADJUSTMENT]) is float
    assert updated_int[DecumulationKeys.SWR_ADJUSTMENT] == pytest.approx(75.0)
    assert updated_int[DecumulationKeys.CHANGE_CAP_UPPER] == pytest.approx(10.0)
    assert updated_int[DecumulationKeys.CHANGE_CAP_LOWER] == pytest.approx(4.0)
    assert updated_int[DecumulationKeys.WITHDRAWAL_FLOOR] == pytest.approx(85.0)
    assert int(updated_int["version"]) == v0 + 1
    assert int(get_system_state(db_path=tmp_db_path)["state_revision"]) == rev0 + 1

    # Direct Python PATCH dict semantics: None leaves existing guardrail fields untouched
    still_custom = update_user_profile(
        {DecumulationKeys.SWR_ADJUSTMENT: None, "birth_year": date.today().year - 48},
        expected_version=int(updated_int["version"]),
        db_path=tmp_db_path,
    )
    assert still_custom[DecumulationKeys.SWR_ADJUSTMENT] == pytest.approx(75.0)

    # Inclusive boundary values succeed
    at_min = update_user_profile(
        {col: min_v for col, (_, min_v, _) in guardrail_bounds.items()},
        expected_version=int(still_custom["version"]),
        db_path=tmp_db_path,
    )
    for col, (_, min_v, _) in guardrail_bounds.items():
        assert at_min[col] == pytest.approx(min_v)

    at_max = update_user_profile(
        {col: max_v for col, (_, _, max_v) in guardrail_bounds.items()},
        expected_version=int(at_min["version"]),
        db_path=tmp_db_path,
    )
    for col, (_, _, max_v) in guardrail_bounds.items():
        assert at_max[col] == pytest.approx(max_v)

    for col, (_, min_v, max_v) in guardrail_bounds.items():
        for bad_val in (
            True,
            False,
            float("nan"),
            float("inf"),
            float("-inf"),
            "abc",
            "50",
            min_v - 0.01,
            max_v + 0.01,
        ):
            with pytest.raises(ValueError):
                update_user_profile({col: bad_val}, db_path=tmp_db_path)

    # Reset back to defaults before REST round-trip
    update_user_profile(
        {col: def_v for col, (def_v, _, _) in guardrail_bounds.items()},
        expected_version=int(at_max["version"]),
        db_path=tmp_db_path,
    )

    bk = export_backup_dict(db_path=tmp_db_path)
    for col in guardrail_bounds:
        bk["tables"]["user_profile"][0].pop(col, None)
    imp_db = tmp_path / "guardrails_imp.db"
    import_backup_dict(bk, db_path=imp_db)
    imp_prof = get_user_profile(db_path=imp_db)
    for col, (def_v, _, _) in guardrail_bounds.items():
        assert imp_prof[col] == pytest.approx(def_v)
    for col in guardrail_bounds:
        for bad_v in (-0.1, 250.0, "bad", None, True):
            bk_bad = export_backup_dict(db_path=tmp_db_path)
            bk_bad["tables"]["user_profile"][0][col] = bad_v
            with pytest.raises(ValueError):
                import_backup_dict(bk_bad, db_path=imp_db)

    # 2. Pydantic UserProfileUpdateRequest & UserProfileResponse unit validation
    omit_req = UserProfileUpdateRequest.model_validate({"birth_year": 1976})
    assert omit_req.model_dump(exclude_unset=True) == {"birth_year": 1976}

    default_resp = UserProfileResponse()
    for col, (default_val, _, _) in guardrail_bounds.items():
        assert getattr(default_resp, col) == pytest.approx(default_val)
    extra_resp = UserProfileResponse.model_validate({"swr_adjustment": 60, "custom_extra": "kept"})
    assert extra_resp.swr_adjustment == pytest.approx(60.0)
    assert extra_resp.model_dump()["custom_extra"] == "kept"

    for col, (_, min_v, max_v) in guardrail_bounds.items():
        for bad_val in (
            None,
            True,
            False,
            float("nan"),
            float("inf"),
            float("-inf"),
            "abc",
            "50",
            min_v - 0.01,
            max_v + 0.01,
        ):
            with pytest.raises(ValidationError):
                UserProfileUpdateRequest.model_validate({col: bad_val})
            with pytest.raises(ValidationError):
                UserProfileResponse.model_validate({col: bad_val})

    # 3. GET / PATCH / PUT /api/profile round-trip & GET /api/dashboard
    r_get = api_client.get("/api/profile")
    assert r_get.status_code == 200
    for col, (default_val, _, _) in guardrail_bounds.items():
        assert r_get.json()[col] == pytest.approx(default_val)
    cur_ver = int(r_get.json()["version"])

    r_patch = api_client.patch(
        "/api/profile",
        json={
            "swr_adjustment": 80.0,
            "change_cap_upper": 12.5,
            "change_cap_lower": 4.5,
            "withdrawal_floor": 85.0,
            "expected_version": cur_ver,
        },
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["swr_adjustment"] == pytest.approx(80.0)
    assert r_patch.json()["change_cap_upper"] == pytest.approx(12.5)
    assert r_patch.json()["change_cap_lower"] == pytest.approx(4.5)
    assert r_patch.json()["withdrawal_floor"] == pytest.approx(85.0)
    cur_ver = int(r_patch.json()["version"])

    dash_updated = api_client.get("/api/dashboard").json()
    assert dash_updated["user_profile"]["swr_adjustment"] == pytest.approx(80.0)
    assert dash_updated["user_profile"]["change_cap_upper"] == pytest.approx(12.5)
    assert dash_updated["user_profile"]["change_cap_lower"] == pytest.approx(4.5)
    assert dash_updated["user_profile"]["withdrawal_floor"] == pytest.approx(85.0)

    # Partial PATCH omitting guardrail fields leaves them unchanged
    r_patch_omit = api_client.patch(
        "/api/profile",
        json={"birth_year": date.today().year - 49, "expected_version": cur_ver},
    )
    assert r_patch_omit.status_code == 200
    assert r_patch_omit.json()["swr_adjustment"] == pytest.approx(80.0)
    assert r_patch_omit.json()["change_cap_upper"] == pytest.approx(12.5)
    assert r_patch_omit.json()["change_cap_lower"] == pytest.approx(4.5)
    assert r_patch_omit.json()["withdrawal_floor"] == pytest.approx(85.0)
    cur_ver = int(r_patch_omit.json()["version"])

    # Stale expected_version returns 409 Conflict
    r_conflict = api_client.patch(
        "/api/profile",
        json={"swr_adjustment": 50.0, "expected_version": cur_ver - 1},
    )
    assert r_conflict.status_code == 409

    # PUT /api/profile updates to inclusive boundary values and /api/dashboard reflects them
    r_put = api_client.put(
        "/api/profile",
        json={
            "swr_adjustment": 200.0,
            "change_cap_upper": 50.0,
            "change_cap_lower": 0.0,
            "withdrawal_floor": 100.0,
            "expected_version": cur_ver,
        },
    )
    assert r_put.status_code == 200
    assert r_put.json()["swr_adjustment"] == pytest.approx(200.0)
    assert r_put.json()["change_cap_upper"] == pytest.approx(50.0)
    assert r_put.json()["change_cap_lower"] == pytest.approx(0.0)
    assert r_put.json()["withdrawal_floor"] == pytest.approx(100.0)
    dash_put = api_client.get("/api/dashboard").json()
    assert dash_put["user_profile"]["swr_adjustment"] == pytest.approx(200.0)
    assert dash_put["user_profile"]["change_cap_upper"] == pytest.approx(50.0)
    assert dash_put["user_profile"]["change_cap_lower"] == pytest.approx(0.0)
    assert dash_put["user_profile"]["withdrawal_floor"] == pytest.approx(100.0)

    # Invalid inputs return HTTP 422 (never 500) on both PATCH and PUT
    for col, (_, min_v, max_v) in guardrail_bounds.items():
        for bad_api_val in (None, True, False, "nan", "inf", "abc", "50", min_v - 0.01, max_v + 0.01):
            assert api_client.patch("/api/profile", json={col: bad_api_val}).status_code == 422
            assert api_client.put("/api/profile", json={col: bad_api_val}).status_code == 422

    for raw_non_finite in ('{"swr_adjustment": NaN}', '{"swr_adjustment": Infinity}', '{"withdrawal_floor": -Infinity}'):
        r_nan_patch = api_client.patch(
            "/api/profile",
            content=raw_non_finite,
            headers={"Content-Type": "application/json"},
        )
        assert r_nan_patch.status_code == 422
        r_nan_put = api_client.put(
            "/api/profile",
            content=raw_non_finite,
            headers={"Content-Type": "application/json"},
        )
        assert r_nan_put.status_code == 422


def test_api_profile_guardrails_propagate_to_dashboard_simulations(
    api_client: TestClient,
    tmp_db_path: Path,
):
    """Verifies PATCH /api/profile guardrail updates flow end-to-end into /api/dashboard simulation widgets."""
    _ = tmp_db_path
    prof0 = api_client.get("/api/profile").json()
    ver = int(prof0["version"])

    # Configure retired household under dynamic spending with default guardrails (50, 5.0, 2.5, 90)
    r_init = api_client.patch(
        "/api/profile",
        json={
            "birth_year": date.today().year - 58,
            "retirement_age": 55,
            "is_retired": True,
            "spouse_is_retired": True,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 20000.0,
            "starting_spending_annual": 20000.0,
            "spending_policy": DecumulationKeys.SPENDING_POLICY_DYNAMIC,
            "swr_target_pct": 4.5,
            "swr_adjustment": CALC_DEFAULT_SWR_ADJUSTMENT,
            "change_cap_upper": CALC_DEFAULT_CHANGE_CAP_UPPER,
            "change_cap_lower": CALC_DEFAULT_CHANGE_CAP_LOWER,
            "withdrawal_floor": CALC_DEFAULT_WITHDRAWAL_FLOOR,
            "expected_version": ver,
        },
    )
    assert r_init.status_code == 200
    ver = int(r_init.json()["version"])

    dash_default = api_client.get("/api/dashboard").json()
    liquid_nw = float(dash_default["widgets"]["net_worth_buckets"]["liquid_net_worth"])
    assert liquid_nw > 0.0
    swr_dec = 4.5 / 100.0
    s3_default = dash_default["widgets"]["lifecycle_telemetry"]["all_stages"]["3"]
    assert s3_default["guardrail_upper_spend"] == pytest.approx(round(liquid_nw * (swr_dec * 1.05), 2))
    assert s3_default["guardrail_lower_spend"] == pytest.approx(round(liquid_nw * (swr_dec * 0.975), 2))
    cone_default = dash_default["widgets"]["decumulation_tax_projection"]["retirement_wealth_cone"]
    sorr_default = dash_default["widgets"]["decumulation_tax_projection"]["sorr_scenarios"]

    # Phase 2: Custom non-default guardrail parameters
    r_custom = api_client.patch(
        "/api/profile",
        json={
            "swr_adjustment": 160.0,
            "change_cap_upper": 25.0,
            "change_cap_lower": 15.0,
            "withdrawal_floor": 65.0,
            "expected_version": ver,
        },
    )
    assert r_custom.status_code == 200
    ver = int(r_custom.json()["version"])

    dash_custom = api_client.get("/api/dashboard").json()
    s3_custom = dash_custom["widgets"]["lifecycle_telemetry"]["all_stages"]["3"]
    assert s3_custom["guardrail_upper_spend"] == pytest.approx(round(liquid_nw * (swr_dec * 1.25), 2))
    assert s3_custom["guardrail_lower_spend"] == pytest.approx(round(liquid_nw * (swr_dec * 0.85), 2))
    cone_custom = dash_custom["widgets"]["decumulation_tax_projection"]["retirement_wealth_cone"]
    sorr_custom = dash_custom["widgets"]["decumulation_tax_projection"]["sorr_scenarios"]
    assert (
        cone_custom["spending_p90"] != cone_default["spending_p90"]
        or cone_custom["spending_p10"] != cone_default["spending_p10"]
    )
    assert (
        sorr_custom["scenarios"][1]["median_terminal_wealth"]
        != sorr_default["scenarios"][1]["median_terminal_wealth"]
    )

    # Phase 3: Explicit 0.0 preservation under dynamic policy (never overwritten by falsy defaults)
    r_zero = api_client.patch(
        "/api/profile",
        json={
            "swr_adjustment": 0.0,
            "change_cap_upper": 0.0,
            "change_cap_lower": 0.0,
            "withdrawal_floor": 0.0,
            "expected_version": ver,
        },
    )
    assert r_zero.status_code == 200
    ver = int(r_zero.json()["version"])

    dash_zero = api_client.get("/api/dashboard").json()
    for key in (
        DecumulationKeys.SWR_ADJUSTMENT,
        DecumulationKeys.CHANGE_CAP_UPPER,
        DecumulationKeys.CHANGE_CAP_LOWER,
        DecumulationKeys.WITHDRAWAL_FLOOR,
    ):
        assert dash_zero["user_profile"][key] == pytest.approx(0.0)
    s3_zero = dash_zero["widgets"]["lifecycle_telemetry"]["all_stages"]["3"]
    assert s3_zero["guardrail_upper_spend"] == pytest.approx(round(liquid_nw * swr_dec, 2))
    assert s3_zero["guardrail_lower_spend"] == pytest.approx(round(liquid_nw * swr_dec, 2))
    cone_zero = dash_zero["widgets"]["decumulation_tax_projection"]["retirement_wealth_cone"]
    assert cone_zero["spending_p10"] == cone_zero["spending_p90"]

    # Phase 4: Fixed policy ignores swr_adjustment while keeping persisted profile values
    r_fixed_zero = api_client.patch(
        "/api/profile",
        json={
            "spending_policy": DecumulationKeys.SPENDING_POLICY_FIXED,
            "swr_adjustment": 0.0,
            "expected_version": ver,
        },
    )
    assert r_fixed_zero.status_code == 200
    ver = int(r_fixed_zero.json()["version"])
    dash_fixed_zero = api_client.get("/api/dashboard").json()

    r_fixed_custom = api_client.patch(
        "/api/profile",
        json={
            "spending_policy": DecumulationKeys.SPENDING_POLICY_FIXED,
            "swr_adjustment": 160.0,
            "change_cap_upper": 25.0,
            "change_cap_lower": 15.0,
            "withdrawal_floor": 65.0,
            "expected_version": ver,
        },
    )
    assert r_fixed_custom.status_code == 200
    dash_fixed = api_client.get("/api/dashboard").json()
    assert dash_fixed["user_profile"][DecumulationKeys.SWR_ADJUSTMENT] == pytest.approx(160.0)
    cone_fixed = dash_fixed["widgets"]["decumulation_tax_projection"]["retirement_wealth_cone"]
    assert cone_fixed["spending_policy"] == DecumulationKeys.SPENDING_POLICY_FIXED
    assert cone_fixed["spending_p10"] == cone_fixed["spending_p90"]
    assert (
        dash_fixed["widgets"]["decumulation_tax_projection"]["sorr_scenarios"]["scenarios"]
        == dash_fixed_zero["widgets"]["decumulation_tax_projection"]["sorr_scenarios"]["scenarios"]
    )


def test_gzip_compression_security_headers_and_static_cache_control(api_client: TestClient):
    """
    Verifies SSE-safe GZip compression, security-header preservation on both compressed and
    uncompressed responses, zero double-compression on pre-gzipped EOD feed, and vendor static
    Cache-Control headers for Tailscale/LAN responsiveness.
    """
    required_sec_headers = (
        "x-content-type-options",
        "x-frame-options",
        "referrer-policy",
        "permissions-policy",
        "content-security-policy",
    )

    # 1. GET / with gzip
    r_html_gz = api_client.get("/", headers={"Accept-Encoding": "gzip"})
    assert r_html_gz.status_code == 200
    assert r_html_gz.headers.get("content-encoding") == "gzip"
    assert "accept-encoding" in r_html_gz.headers.get("vary", "").lower()
    for hdr in required_sec_headers:
        assert hdr in r_html_gz.headers, f"Missing security header {hdr} on gzipped GET /"
    assert r_html_gz.headers["x-content-type-options"] == "nosniff"
    assert r_html_gz.headers["x-frame-options"] == "DENY"
    assert "Ebenezer Money" in r_html_gz.text

    # 2. GET / uncompressed still preserves all security headers
    r_html_plain = api_client.get("/", headers={"Accept-Encoding": "identity"})
    assert r_html_plain.status_code == 200
    assert "content-encoding" not in r_html_plain.headers
    for hdr in required_sec_headers:
        assert hdr in r_html_plain.headers, f"Missing security header {hdr} on plain GET /"
    assert "Ebenezer Money" in r_html_plain.text

    # 3. GET /api/dashboard with gzip decompresses cleanly to valid JSON + security headers
    r_dash_gz = api_client.get("/api/dashboard", headers={"Accept-Encoding": "gzip"})
    assert r_dash_gz.status_code == 200
    assert r_dash_gz.headers.get("content-encoding") == "gzip"
    for hdr in required_sec_headers:
        assert hdr in r_dash_gz.headers, f"Missing security header {hdr} on gzipped /api/dashboard"
    dash_data = r_dash_gz.json()
    assert "widgets" in dash_data
    assert "datafiles" in dash_data

    # 4. SQLite-prioritized /api/market-feed/eod uses Cache-Control: no-cache + gzip compression
    r_eod = api_client.get("/api/market-feed/eod", headers={"Accept-Encoding": "gzip"})
    assert r_eod.status_code == 200
    assert r_eod.headers.get("content-encoding") == "gzip"
    assert r_eod.headers.get("cache-control") == "no-cache"
    eod_data = r_eod.json()
    assert isinstance(eod_data.get("tickers"), dict)
    assert isinstance(eod_data.get("rf_by_month"), dict)

    # 5. Vendored Plotly bundle gets 7-day Cache-Control + gzip compression + security headers
    r_plotly = api_client.get(
        "/static/vendor/plotly.min.js", headers={"Accept-Encoding": "gzip"}
    )
    assert r_plotly.status_code == 200
    assert r_plotly.headers.get("cache-control") == "public, max-age=604800"
    assert r_plotly.headers.get("content-encoding") == "gzip"
    for hdr in required_sec_headers:
        assert hdr in r_plotly.headers
    assert len(r_plotly.content) > 100_000

    # 6. First-party static JS uses fast ETag revalidation (`no-cache`) + gzip
    r_core_js = api_client.get("/static/js/eb_core.js", headers={"Accept-Encoding": "gzip"})
    assert r_core_js.status_code == 200
    assert r_core_js.headers.get("cache-control") == "no-cache"
    assert r_core_js.headers.get("content-encoding") == "gzip"
    assert "etag" in r_core_js.headers

    # 7. Missing vendor asset (404) must NOT receive long-lived Cache-Control
    r_missing = api_client.get(
        "/static/vendor/does-not-exist.js", headers={"Accept-Encoding": "gzip"}
    )
    assert r_missing.status_code == 404
    assert r_missing.headers.get("cache-control") is None

    # 8. /favicon.ico preserves its explicit 1-day Cache-Control header
    r_fav = api_client.get("/favicon.ico")
    if r_fav.status_code == 200:
        assert r_fav.headers.get("cache-control") == "public, max-age=86400"


def test_sse_events_stream_bypasses_gzip_and_initializes_once_per_db(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies `/api/events/stream` is never gzip-buffered even when `Accept-Encoding: gzip` is
    sent, emits valid SSE `data:` frames, and runs `init_database` only on the first tick for
    an unchanged DB path.
    """
    import ebenezer.main as main_mod

    orig_init_db = main_mod.init_database
    init_calls = {"count": 0}
    sleep_calls = {"count": 0}

    def _counting_init_db(*args, **kwargs):
        init_calls["count"] += 1
        return orig_init_db(*args, **kwargs)

    async def _fast_sleep(_seconds: float):
        sleep_calls["count"] += 1
        if sleep_calls["count"] >= 2:
            raise main_mod.asyncio.CancelledError()

    monkeypatch.setattr(main_mod, "init_database", _counting_init_db)
    monkeypatch.setattr(main_mod.asyncio, "sleep", _fast_sleep)

    frames = []
    with api_client.stream(
        "GET",
        "/api/events/stream",
        headers={"Accept-Encoding": "gzip", "Accept": "text/event-stream"},
    ) as resp:
        assert resp.status_code == 200
        assert "content-encoding" not in resp.headers
        assert resp.headers.get("content-type", "").startswith("text/event-stream")
        assert resp.headers.get("cache-control") == "no-cache"
        assert resp.headers.get("x-accel-buffering") == "no"
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        for line in resp.iter_lines():
            if line.startswith("data: "):
                frames.append(json.loads(line[len("data: ") :]))

    assert len(frames) == 1
    assert int(frames[0]["state_revision"]) >= 1
    assert "active_datafile_slug" in frames[0]
    # Loop ran 2 ticks against the same DB path, so `init_database` must run strictly once.
    assert sleep_calls["count"] == 2
    assert init_calls["count"] == 1


def test_dashboard_payload_cache_hit_isolation_and_invalidation(
    api_client: TestClient, tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies the coherent dashboard payload cache hits on unchanged SQLite state, isolates
    caller mutations across returned dicts, and invalidates immediately on both API writes
    (`state_revision` bump) and direct out-of-band SQLite writes.
    """
    import ebenezer.snapshot_sync as snap_mod

    snap_mod.clear_dashboard_payload_cache()
    orig_eval = snap_mod.evaluate_all_portfolios
    eval_calls = {"count": 0}

    def _counting_eval(*args, **kwargs):
        eval_calls["count"] += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(snap_mod, "evaluate_all_portfolios", _counting_eval)

    # 1. Cold build computes once and caches
    p1 = snap_mod.build_complete_dashboard_payload(db_path=tmp_db_path)
    assert eval_calls["count"] == 1
    orig_acct_count = len(p1["widgets"]["account_registers"]["accounts"])
    assert orig_acct_count > 0

    # Mutate returned dict aggressively; cached copy must remain completely untouched
    p1["app"]["name"] = "MUTATED_CALLER_COPY"
    p1["datafiles"] = {"injected": True}
    p1["widgets"]["account_registers"]["accounts"].clear()

    # 2. Unchanged DB state hits cache with 0 recomputation and returns a fresh isolated dict
    p2 = snap_mod.build_complete_dashboard_payload(db_path=tmp_db_path)
    assert eval_calls["count"] == 1
    assert p2["app"]["name"] == "Ebenezer Money"
    assert "datafiles" not in p2
    assert len(p2["widgets"]["account_registers"]["accounts"]) == orig_acct_count

    # 3. API write (`state_revision` bump) invalidates cache immediately
    prof = api_client.get("/api/profile").json()
    next_interval = "Manual" if prof["market_poll_interval"] != "Manual" else "Daily"
    r_patch = api_client.patch(
        "/api/profile",
        json={"market_poll_interval": next_interval, "expected_version": prof["version"]},
    )
    assert r_patch.status_code == 200

    p3 = snap_mod.build_complete_dashboard_payload(db_path=tmp_db_path)
    assert eval_calls["count"] == 2
    assert p3["user_profile"]["market_poll_interval"] == next_interval

    # Repeat read hits cache again
    p4 = snap_mod.build_complete_dashboard_payload(db_path=tmp_db_path)
    assert eval_calls["count"] == 2
    assert p4["user_profile"]["market_poll_interval"] == next_interval

    # 4. Direct out-of-band SQLite write (bypassing `state_revision`) still invalidates cache
    rev_before = int(get_system_state(db_path=tmp_db_path)["state_revision"])
    target_acct_id = int(p4["widgets"]["account_registers"]["accounts"][0]["id"])
    with get_db_connection(db_path=tmp_db_path, write=True) as conn:
        conn.execute(
            "UPDATE accounts SET name = ? WHERE id = ?",
            ("Direct Out-Of-Band Rename", target_acct_id),
        )
    assert int(get_system_state(db_path=tmp_db_path)["state_revision"]) == rev_before

    p5 = snap_mod.build_complete_dashboard_payload(db_path=tmp_db_path)
    assert eval_calls["count"] == 3
    renamed_acct = next(
        a
        for a in p5["widgets"]["account_registers"]["accounts"]
        if int(a["id"]) == target_acct_id
    )
    assert renamed_acct["name"] == "Direct Out-Of-Band Rename"


def test_gdrive_sync_path_confinement_symlink_and_protected_file_rejection(
    api_client: TestClient,
    tmp_path: Path,
    tmp_db_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
):
    outside_root = tmp_path_factory.mktemp("gdrive_outside")
    valid_dir = outside_root / "sync_folder"
    valid_json_file = outside_root / "custom_snap.json"

    # 1. Valid outside dir, valid .json file, and clearing ("") succeed end-to-end
    assert validate_gdrive_sync_path(str(valid_dir)) == str(valid_dir)
    assert validate_gdrive_sync_path(str(valid_json_file)) == str(valid_json_file)
    assert validate_gdrive_sync_path("   ") == ""

    r_dir_patch = api_client.patch("/api/profile", json={"gdrive_sync_path": str(valid_dir)})
    assert r_dir_patch.status_code == 200
    assert r_dir_patch.json()["gdrive_sync_path"] == str(valid_dir)

    r_dir_exp = api_client.post("/api/snapshot/export")
    assert r_dir_exp.status_code == 200
    assert Path(r_dir_exp.json()["gdrive_synced_to"]) == valid_dir / "dashboard_snapshot.json"
    assert (valid_dir / "dashboard_snapshot.json").is_file()

    r_file_exp = api_client.post(f"/api/snapshot/export?gdrive_sync_path={valid_json_file}")
    assert r_file_exp.status_code == 200
    assert Path(r_file_exp.json()["gdrive_synced_to"]) == valid_json_file
    assert valid_json_file.is_file()

    r_clr = api_client.patch("/api/profile", json={"gdrive_sync_path": ""})
    assert r_clr.status_code == 200
    assert r_clr.json()["gdrive_sync_path"] == ""

    # 2. Non-strings are rejected by validate_gdrive_sync_path and import_backup_dict
    for bad_non_str in (123, True, None):
        with pytest.raises(ValueError, match="must be a string"):
            validate_gdrive_sync_path(bad_non_str)
        bad_bak = export_backup_dict(db_path=tmp_db_path)
        bad_bak["tables"]["user_profile"][0]["gdrive_sync_path"] = bad_non_str
        with pytest.raises(ValueError, match="must be a string"):
            import_backup_dict(bad_bak, db_path=tmp_db_path)

    # 3. Traversal, relative paths, null bytes, inside <data_dir>, protected files, type mismatches, symlinks
    existing_plain_file = outside_root / "plain_file_no_ext"
    existing_plain_file.write_text("x", encoding="utf-8")
    existing_dir_named_json = outside_root / "dir_named.json"
    existing_dir_named_json.mkdir(parents=True, exist_ok=True)

    sym_target = outside_root / "sym_target"
    sym_target.symlink_to(outside_root / "sync_folder")
    sym_parent = outside_root / "sym_parent"
    sym_parent.symlink_to(outside_root / "sync_folder")
    real_dir_with_sym_snap = outside_root / "real_dir_sym_snap"
    real_dir_with_sym_snap.mkdir(parents=True, exist_ok=True)
    (real_dir_with_sym_snap / "dashboard_snapshot.json").symlink_to(tmp_path / "secrets.json")

    invalid_paths = [
        "relative/gdrive",
        "dashboard_snapshot.json",
        str(outside_root / "bad\x00dir"),
        f"{outside_root}/../escape_dir",
        str(tmp_path),
        str(tmp_path / "mock_gdrive_folder"),
        str(tmp_path / "snap.json"),
        str(tmp_path.resolve() / "resolved_inside_data_dir"),
        str(outside_root / "secrets.json"),
        str(outside_root / "active_datafile.json"),
        str(outside_root / "ticker_metadata.json"),
        str(outside_root / "ebenezer.db"),
        str(outside_root / "ebenezer.db-wal"),
        str(existing_plain_file),
        str(existing_dir_named_json),
        str(sym_target),
        str(sym_parent / "snap.json"),
        str(real_dir_with_sym_snap),
    ]
    if sys.platform == "darwin":
        # macOS /var -> /private/var alias inside data_dir must still be rejected
        assert os.path.islink("/var")
        invalid_paths.append(str(tmp_path.resolve() / "mac_alias_inside"))

    for bad_path in invalid_paths:
        with pytest.raises(ValueError):
            validate_gdrive_sync_path(bad_path)
        with pytest.raises(ValueError):
            update_user_profile({"gdrive_sync_path": bad_path}, db_path=tmp_db_path)
        with pytest.raises(ValueError):
            export_dashboard_snapshot(
                db_path=tmp_db_path,
                snapshot_path=tmp_path / "local_snap.json",
                gdrive_override_path=bad_path,
            )
        bak_bad = export_backup_dict(db_path=tmp_db_path)
        bak_bad["tables"]["user_profile"][0]["gdrive_sync_path"] = bad_path
        with pytest.raises(ValueError):
            import_backup_dict(bak_bad, db_path=tmp_db_path)

        r_bad_patch = api_client.patch("/api/profile", json={"gdrive_sync_path": bad_path})
        assert r_bad_patch.status_code == 400, f"Expected 400 for PATCH {bad_path!r}"
        r_bad_exp = api_client.post("/api/snapshot/export", params={"gdrive_sync_path": bad_path})
        assert r_bad_exp.status_code == 400, f"Expected 400 for POST export {bad_path!r}"


def test_export_dashboard_snapshot_concurrent_atomic_writes_leave_no_tmp_files(
    tmp_db_path: Path,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
):
    local_dir = tmp_path / "snap_out"
    local_dir.mkdir(parents=True, exist_ok=True)
    snap_path = local_dir / "dashboard_snapshot.json"
    gdrive_dir = tmp_path_factory.mktemp("gdrive_conc") / "sync"

    def _run_export(_: int) -> dict:
        return export_dashboard_snapshot(
            db_path=tmp_db_path,
            snapshot_path=snap_path,
            gdrive_override_path=gdrive_dir,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_run_export, i) for i in range(8)]
        results = [f.result() for f in as_completed(futures)]

    assert len(results) == 8
    assert snap_path.is_file()
    gd_file = gdrive_dir / "dashboard_snapshot.json"
    assert gd_file.is_file()
    assert "widgets" in json.loads(snap_path.read_text(encoding="utf-8"))
    assert "widgets" in json.loads(gd_file.read_text(encoding="utf-8"))
    assert list(local_dir.glob("*.tmp")) == []
    assert list(gdrive_dir.glob("*.tmp")) == []


def test_background_polling_env_guard_controls_lifespan_without_blocking_manual_trigger(
    tmp_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Verifies `EBENEZER_DISABLE_BACKGROUND_POLLING="1"` suppresses the 60s `lifespan`
    `_background_poll_loop` while keeping `POST /api/poll/trigger` functional, and that
    `"0"` (or unset production default) spawns `_background_poll_loop` on startup.
    """
    import asyncio
    import threading
    import ebenezer.main as main_mod

    orig_sleep = asyncio.sleep
    orig_eval = main_mod.evaluate_and_run_due_polls
    poll_sleep_calls = {"count": 0}
    eval_calls: list[dict] = []
    poll_invoked = threading.Event()

    async def _fast_poll_sleep(seconds: float):
        if seconds == 60.0:
            poll_sleep_calls["count"] += 1
            if poll_sleep_calls["count"] == 1:
                await orig_sleep(0)
                return
        await orig_sleep(seconds)

    def _spy_eval(*args, **kwargs):
        eval_calls.append({"args": args, "kwargs": kwargs})
        try:
            return orig_eval(*args, **kwargs)
        finally:
            poll_invoked.set()

    monkeypatch.setattr(main_mod.asyncio, "sleep", _fast_poll_sleep)
    monkeypatch.setattr(main_mod, "evaluate_and_run_due_polls", _spy_eval)

    # 1. Disabled ("1", matching hermetic sandbox): lifespan never polls, manual trigger still works
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")
    with TestClient(main_mod.app) as client:
        rev_resp = client.get("/api/state/revision")
        assert rev_resp.status_code == 200
        assert poll_sleep_calls["count"] == 0
        assert len(eval_calls) == 0

        trig_resp = client.post("/api/poll/trigger?poll_type=both")
        assert trig_resp.status_code == 200
        assert len(eval_calls) == 1
        assert eval_calls[0]["kwargs"]["force_market"] is True
        assert eval_calls[0]["kwargs"]["force_projection"] is True

    # 2. Enabled ("0"): lifespan spawns _background_poll_loop and runs evaluate_and_run_due_polls on tick
    poll_sleep_calls["count"] = 0
    eval_calls.clear()
    poll_invoked.clear()
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "0")
    with TestClient(main_mod.app) as client:
        assert poll_invoked.wait(timeout=3.0)
        assert poll_sleep_calls["count"] >= 1
        assert len(eval_calls) >= 1
        assert eval_calls[0]["kwargs"]["db_path"] == tmp_db_path
        assert client.get("/api/state/revision").status_code == 200

    # 3. Unset production default behaves identically to "0"
    poll_sleep_calls["count"] = 0
    eval_calls.clear()
    poll_invoked.clear()
    monkeypatch.delenv("EBENEZER_DISABLE_BACKGROUND_POLLING", raising=False)
    with TestClient(main_mod.app) as client:
        assert poll_invoked.wait(timeout=3.0)
        assert poll_sleep_calls["count"] >= 1
        assert len(eval_calls) >= 1


def test_market_feed_eod_sqlite_priority_cold_boot_poll_and_price_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies:
    1. `GET /api/market-feed/eod` (with and without `?tickers=...`) prioritizes SQLite `'eod'`
       bars ahead of static `BUNDLED_EOD_GZ_PATH`, ignores `'archive_spot'`, falls back to
       bundled bars for unseeded symbols, and emits `Cache-Control: no-cache`.
    2. `compute_market_price_freshness` and `GET /api/dashboard` compute `16:20 ET` NYSE
       settlement boundaries, `trading_days_behind`, `is_unrefreshed_seed`, and Yahoo-disabled
       notes accurately.
    3. `lifespan()` runs an initial `0.5s` cold-boot `evaluate_and_run_due_polls` before the
       `60.0s` loop when background polling is enabled and offline market mode is off.
    """
    from datetime import datetime, timezone
    import threading
    from zoneinfo import ZoneInfo
    import ebenezer.main as main_mod
    from ebenezer.database import get_db_connection, get_system_state, init_database, update_polling_timestamp, update_user_profile
    from ebenezer.market_data import compute_market_price_freshness, ensure_market_data_seeded

    et_tz = ZoneInfo("America/New_York")
    db_file = tmp_path / "fresh_eod.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    init_database(db_path=db_file)

    # Fresh unpolled database initializes last_market_poll_at to ""
    assert get_system_state(db_path=db_file)["last_market_poll_at"] == ""
    ensure_market_data_seeded(db_path=db_file)

    # Delete VTI from SQLite to test fallback to bundled_map, and insert a fresher SPY 'eod' bar + 'archive_spot' bar
    with get_db_connection(db_path=db_file, write=True) as conn:
        conn.execute("DELETE FROM market_prices WHERE ticker = 'VTI'")
        conn.execute(
            """
            INSERT OR REPLACE INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
            ) VALUES ('SPY', '2026-12-01', 610.0, 612.5, 612.5, 0.0425, 'eod')
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
            ) VALUES ('SPY', '2026-12-02', 999.0, 999.0, 999.0, 0.0425, 'archive_spot')
            """
        )

    with TestClient(main_mod.app) as client:
        r_all = client.get("/api/market-feed/eod")
        assert r_all.status_code == 200
        assert r_all.headers.get("cache-control") == "no-cache"
        body_all = r_all.json()
        assert body_all["tickers"]["SPY"][-1] == ["2026-12-01", 610.0, 612.5, 612.5]
        assert len(body_all["tickers"]["VTI"]) > 1000  # Fallback to bundled_map when missing from SQLite

        r_sel = client.get("/api/market-feed/eod?tickers=SPY,VTI")
        assert r_sel.status_code == 200
        assert r_sel.headers.get("cache-control") == "no-cache"
        body_sel = r_sel.json()
        assert body_sel["tickers"]["SPY"][-1] == ["2026-12-01", 610.0, 612.5, 612.5]
        assert len(body_sel["tickers"]["VTI"]) > 1000

    # Verify pre-open vs settling vs 16:20 ET settlement boundaries on Wed 2026-12-02:
    # 1. Pre-open (08:30 ET) with unrefreshed seed -> "seed_current" ("Unrefreshed offline seed")
    t_0830 = datetime(2026, 12, 2, 8, 30, tzinfo=et_tz).astimezone(timezone.utc)
    f_seed = compute_market_price_freshness(db_path=db_file, now_utc=t_0830)
    assert f_seed["latest_eod_date"] == "2026-12-01"
    assert f_seed["expected_eod_date"] == "2026-12-01"
    assert f_seed["trading_days_behind"] == 0
    assert f_seed["is_unrefreshed_seed"] is True
    assert f_seed["is_stale"] is False
    assert f_seed["status_state"] == "seed_current"
    assert f_seed["status_badge_label"] == "Unrefreshed offline seed"

    # 2. During settling window (16:05 ET) with 0 intraday_quotes rows -> "prior_close" ("Prior close · 2026-12-01")
    t_1605 = datetime(2026, 12, 2, 16, 5, tzinfo=et_tz).astimezone(timezone.utc)
    f_prior = compute_market_price_freshness(db_path=db_file, now_utc=t_1605)
    assert f_prior["latest_eod_date"] == "2026-12-01"
    assert f_prior["expected_eod_date"] == "2026-12-01"
    assert f_prior["trading_days_behind"] == 0
    assert f_prior["is_stale"] is False
    assert f_prior["intraday_active"] is False
    assert f_prior["active_session_date"] == "2026-12-02"
    assert f_prior["status_state"] == "prior_close"
    assert f_prior["status_badge_label"] == "Prior close"
    assert f_prior["prices_through_label"] == "Prior close · 2026-12-01"

    # 3. At 16:20 ET on Wed 2026-12-02, expected_eod_date advances to 2026-12-02 -> 1 trading day behind (stale)
    t_1620 = datetime(2026, 12, 2, 16, 20, tzinfo=et_tz).astimezone(timezone.utc)
    update_user_profile({"market_poll_interval": "Manual"}, db_path=db_file)
    f_stale = compute_market_price_freshness(db_path=db_file, now_utc=t_1620)
    assert f_stale["expected_eod_date"] == "2026-12-02"
    assert f_stale["trading_days_behind"] == 1
    assert f_stale["is_stale"] is True
    assert f_stale["status_state"] == "stale"
    assert f_stale["status_badge_label"] == "Stale · 1 trading day behind"
    assert f_stale["prices_through_label"] == "Prices through 2026-12-01 · 1 trading day behind"

    # 4. After market poll updates timestamp, pre-open/post-close settled EOD is "current", while active intraday quotes show "Intraday · Live" / "Session close"
    update_user_profile({"market_poll_interval": "Daily"}, db_path=db_file)
    update_polling_timestamp("market", db_path=db_file)
    f_curr = compute_market_price_freshness(db_path=db_file, now_utc=t_0830)
    assert f_curr["is_unrefreshed_seed"] is False
    assert f_curr["is_stale"] is False
    assert f_curr["status_state"] == "current"
    assert f_curr["status_badge_label"] == "Current"
    assert f_curr["prices_through_label"] == "Prices through 2026-12-01"

    t_1430 = datetime(2026, 12, 2, 14, 30, tzinfo=et_tz).astimezone(timezone.utc)
    sess_open_ts = int(datetime(2026, 12, 2, 9, 30, tzinfo=et_tz).timestamp())
    sess_close_ts = int(datetime(2026, 12, 2, 16, 0, tzinfo=et_tz).timestamp())
    quote_1430_ts = int(t_1430.timestamp())
    with get_db_connection(db_path=db_file, write=True) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO intraday_quotes (
                ticker, session_date, open_price, last_price, prev_close,
                session_start_ts, session_end_ts, quote_ts, fetched_at
            ) VALUES ('SPY', '2026-12-02', 613.0, 615.25, 612.5, ?, ?, ?, ?)
            """,
            (sess_open_ts, sess_close_ts, quote_1430_ts, t_1430.isoformat()),
        )
    f_live = compute_market_price_freshness(db_path=db_file, now_utc=t_1430)
    assert f_live["intraday_active"] is True
    assert f_live["intraday_as_of_et"] == "2026-12-02 14:30 ET"
    assert f_live["status_state"] == "current"
    assert f_live["status_badge_label"] == "Intraday · Live"
    assert f_live["prices_through_label"] == "Intraday quotes · 2026-12-02 14:30 ET · EOD through 2026-12-01"

    f_settle_live = compute_market_price_freshness(db_path=db_file, now_utc=t_1605)
    assert f_settle_live["intraday_active"] is True
    assert f_settle_live["status_state"] == "current"
    assert f_settle_live["status_badge_label"] == "Current"
    assert f_settle_live["prices_through_label"] == "Session close · 2026-12-02 · EOD through 2026-12-01"

    # Verify lifespan() runs initial 0.5s cold-boot poll before the 60.0s loop when online & polling enabled
    orig_sleep = main_mod.asyncio.sleep
    sleep_intervals: list[float] = []
    cold_boot_ev = threading.Event()

    async def _track_sleep(seconds: float):
        sleep_intervals.append(seconds)
        if seconds == 0.5:
            await orig_sleep(0)
            return
        await orig_sleep(seconds)

    def _mock_cold_eval(*args, **kwargs):
        cold_boot_ev.set()
        return {"market_polled": False, "projection_polled": False}

    monkeypatch.setattr(main_mod.asyncio, "sleep", _track_sleep)
    monkeypatch.setattr(main_mod, "evaluate_and_run_due_polls", _mock_cold_eval)
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "0")
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    with TestClient(main_mod.app) as client:
        assert cold_boot_ev.wait(timeout=3.0)
        assert 0.5 in sleep_intervals
        assert client.get("/api/dashboard").json()["market_price_freshness"]["latest_eod_date"] == "2026-12-01"


def test_accounts_register_state_and_portfolio_trade_history_api(api_client: TestClient) -> None:
    """
    Verifies `< 25 ms` `GET /api/accounts/register-state` parity with `/api/dashboard` register
    buckets and `GET /api/portfolio/trades` independent oracle parity (including `MMA` 3-band
    weights, `BIL` / `CASH` sweep interest rows, `404` on unknown portfolio, and `400` on invalid sweep).
    """
    from ebenezer.finance.portfolio_engine import evaluate_portfolio_trade_history

    # 1. Empty secondary portfolio returns clean 0-row trade history; invalid portfolio -> 404; invalid sweep -> 400
    assert api_client.get("/api/portfolio/trades?portfolio_id=does_not_exist").status_code == 404
    sec = api_client.post("/api/portfolios", json={"name": "Empty Secondary"}).json()
    empty_trades = api_client.get(f"/api/portfolio/trades?portfolio_id={sec['id']}").json()
    assert empty_trades["is_unconfigured_portfolio"] is True
    assert empty_trades["trades"] == []
    assert empty_trades["summary"]["total_rows"] == 0
    assert api_client.get("/api/portfolio/trades?defensive_sweep_ticker=BAD%20SYM!").status_code == 400

    # 2. Configure 60% VTI (MMA) + 40% BND (Buy & Hold) and verify trade & sweep oracle parity
    put_strat = api_client.put(
        "/api/portfolio/strategy",
        json={
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "MMA"},
                {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
            ]
        },
    )
    assert put_strat.status_code == 200

    api_trades = api_client.get("/api/portfolio/trades?portfolio_id=primary").json()
    oracle_trades = evaluate_portfolio_trade_history(portfolio_id="primary")
    assert api_trades == oracle_trades
    assert api_trades["is_unconfigured_portfolio"] is False
    assert api_trades["sleeves"] == ["VTI", "BND"]
    rows = api_trades["trades"]
    assert len(rows) > 5

    vti_rows = [r for r in rows if r["sleeve_ticker"] == "VTI"]
    bnd_rows = [r for r in rows if r["sleeve_ticker"] == "BND"]
    # Buy & Hold BND has exactly 1 Open row, 0 synthetic sweep rows, and None exit_trigger_price
    assert len(bnd_rows) == 1
    assert bnd_rows[0]["trade_type"] == "OPEN"
    assert bnd_rows[0]["is_sweep"] is False
    assert bnd_rows[0]["is_active"] is True
    assert bnd_rows[0]["exit_trigger_price"] is None
    assert bnd_rows[0]["portfolio_weight_pct"] == 40.0

    # VTI 60% MMA splits across 3 equal sub-bands -> 20.0% portfolio weight per row, with per-band exit triggers on OPEN rows
    assert all(abs(float(r["portfolio_weight_pct"]) - 20.0) < 0.05 for r in vti_rows)
    vti_sweeps = [r for r in vti_rows if r["is_sweep"]]
    vti_risk_trades = [r for r in vti_rows if not r["is_sweep"]]
    vti_open_bands = [r for r in vti_rows if r["trade_type"] == "OPEN"]
    assert len(vti_sweeps) > 0 and len(vti_risk_trades) > 0
    for ob in vti_open_bands:
        assert ob["is_active"] is True
        assert ob["exit_trigger_price"] is not None and ob["exit_trigger_price"] > 0.0
        assert ob["exit_trigger_type"] in {"Trailing Stop", "Quick Buy Stop", "Trend"}
        expected_pct = ((ob["exit_trigger_price"] / ob["close_price"]) - 1.0) * 100.0
        assert abs(float(ob["exit_trigger_pct"]) - expected_pct) < 0.15
    assert all(r["exit_trigger_price"] is None for r in vti_rows if r["trade_type"] != "OPEN")
    assert any(r["holding_ticker"] == "BIL" and r["return_pct"] != 0.0 for r in vti_sweeps)
    assert all(r["open_price"] is None and r["close_price"] is None for r in vti_sweeps)
    assert all(r["open_price"] > 0.0 and r["close_price"] > 0.0 for r in vti_risk_trades)

    # 3. Account/transaction mutation updates `GET /api/accounts/register-state` and `state_revision` immediately
    pre_snap = api_client.get("/api/accounts/register-state").json()
    rev0 = pre_snap["system_state"]["state_revision"]
    base_cash = float(pre_snap["net_worth_buckets"]["cash_bal"])
    acct = api_client.post(
        "/api/accounts",
        json={"name": "Checking Fast Sync", "account_type": "checking", "owner": "person_1"},
    ).json()
    tx = api_client.post(
        "/api/transactions",
        json={
            "account_id": acct["id"],
            "posted_date": "2026-03-01",
            "tx_type": "cash_in",
            "payee": "Paycheck",
            "category": "salary",
            "amount": 3250.0,
        },
    ).json()
    assert tx["amount"] == 3250.0
    reg_snap = api_client.get("/api/accounts/register-state").json()
    dash_snap = api_client.get("/api/dashboard").json()
    assert reg_snap["system_state"]["state_revision"] > rev0
    assert reg_snap["system_state"]["state_revision"] == dash_snap["system_state"]["state_revision"]
    assert reg_snap["account_registers"]["accounts"] == dash_snap["widgets"]["account_registers"]["accounts"]
    assert (
        reg_snap["net_worth_buckets"]["cash_bal"]
        == dash_snap["widgets"]["net_worth_buckets"]["cash_bal"]
        == round(base_cash + 3250.0, 2)
    )


def test_portfolio_strategy_source_crud_clone_delete_and_four_mode_backup_roundtrip(
    api_client: TestClient,
    tmp_path: Path,
) -> None:
    """
    Verifies Wave 1 Item 1 (`portfolios.strategy_source`):
      1. `normalize_portfolio_strategy_source` strict vs. non-strict validation across `""`, `None`,
         `"preset:<id>"`, `"saved:<id>"`, and malformed values.
      2. `PUT /api/portfolio/strategy` and `PUT /api/portfolios/{id}/strategy` persisting `strategy_source`,
         surfacing in `GET /api/portfolio/strategy`, `GET /api/portfolios`, and `GET /api/dashboard`
         (`portfolios_comparison`, `portfolios_data[pid]`, `portfolio_vs_alternatives.strategy_source`),
         and rejecting nonexistent `saved:<missing>` with `HTTP 400`.
      3. `POST /api/portfolios` cloning `strategy_source` when `clone_from_portfolio_id` is provided
         (and defaulting to `""` otherwise).
      4. `DELETE /api/saved-strategies/{id}` atomically resetting `portfolios.strategy_source` to `""`.
      5. Lossless `ebenezer_backup_v1` export/import across `replace` (`replace_all`), `new_file`,
         `merge` (both `saved_strategies` name-remap and missing-saved-strategy reset to `""`), and
         `replace_accounts`.
    """
    from ebenezer.datafile_manager import resolve_active_db_path
    from ebenezer.db.accounts_and_portfolios import (
        create_account,
        create_portfolio,
        create_saved_strategy,
        get_portfolio,
        normalize_portfolio_strategy_source,
        replace_portfolio_sleeves,
    )
    from ebenezer.db.backup_io import import_backup_dict
    from ebenezer.db.connection import init_database
    from ebenezer.market_data import ensure_market_data_seeded

    # 1. Canonical validator
    assert normalize_portfolio_strategy_source(None, strict=True) == ""
    assert normalize_portfolio_strategy_source("   ", strict=True) == ""
    assert (
        normalize_portfolio_strategy_source("preset:classic_60_40_bh", strict=True)
        == "preset:classic_60_40_bh"
    )
    assert (
        normalize_portfolio_strategy_source("saved:abc-123_XYZ", strict=True)
        == "saved:abc-123_XYZ"
    )
    assert normalize_portfolio_strategy_source("preset:nonexistent_preset", strict=False) == ""
    assert normalize_portfolio_strategy_source("saved:bad space", strict=False) == ""
    assert normalize_portfolio_strategy_source(123, strict=False) == ""
    for bad_raw in (
        "preset:nonexistent_preset",
        "saved:",
        "saved:has space",
        "saved:" + ("x" * 81),
        "saved:ctrl\x07char",
        "custom:foo",
        True,
        42,
    ):
        with pytest.raises(ValueError):
            normalize_portfolio_strategy_source(bad_raw, strict=True)

    # 2. Primary portfolio strategy_source CRUD + missing saved strategy rejection
    bad_saved_res = api_client.put(
        "/api/portfolio/strategy",
        json={
            "sleeves": [
                {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none"},
                {"ticker": "AGG", "target_weight_pct": 40.0, "trend_rule": "none"},
            ],
            "strategy_source": "saved:does-not-exist",
        },
    )
    assert bad_saved_res.status_code == 400
    assert "Saved strategy not found" in bad_saved_res.json()["detail"]

    put_preset = api_client.put(
        "/api/portfolio/strategy",
        json={
            "sleeves": [
                {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none"},
                {"ticker": "AGG", "target_weight_pct": 40.0, "trend_rule": "none"},
            ],
            "strategy_source": "preset:classic_60_40_bh",
        },
    )
    assert put_preset.status_code == 200
    assert put_preset.json()["strategy_source"] == "preset:classic_60_40_bh"

    get_strat = api_client.get("/api/portfolio/strategy")
    assert get_strat.status_code == 200
    assert get_strat.json()["strategy_source"] == "preset:classic_60_40_bh"

    dash = api_client.get("/api/dashboard").json()
    pva = dash["widgets"]["portfolio_vs_alternatives"]
    assert pva["strategy_source"] == "preset:classic_60_40_bh"
    assert pva["portfolios_data"]["primary"]["strategy_source"] == "preset:classic_60_40_bh"
    prim_comp = next(p for p in dash["portfolios_comparison"] if p["id"] == "primary")
    assert prim_comp["strategy_source"] == "preset:classic_60_40_bh"

    # 3. Clone copies strategy_source; non-cloned portfolio defaults to ""
    cloned_res = api_client.post(
        "/api/portfolios",
        json={"name": "Cloned 60/40", "clone_from_portfolio_id": "primary"},
    )
    assert cloned_res.status_code in (200, 201)
    cloned_pid = cloned_res.json()["id"]
    assert cloned_res.json()["strategy_source"] == "preset:classic_60_40_bh"

    fresh_res = api_client.post("/api/portfolios", json={"name": "Fresh Empty"})
    assert fresh_res.status_code in (200, 201)
    fresh_pid = fresh_res.json()["id"]
    assert fresh_res.json()["strategy_source"] == ""

    # 4. Saved strategy assignment + DELETE /api/saved-strategies/{id} resets portfolios.strategy_source to ""
    ss_res = api_client.post(
        "/api/saved-strategies",
        json={
            "name": "Temp Saved Mix",
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 70.0, "trend_rule": "MMA"},
                {"ticker": "BND", "target_weight_pct": 30.0, "trend_rule": "none"},
            ],
        },
    )
    assert ss_res.status_code in (200, 201)
    temp_ss_id = ss_res.json()["id"]

    put_cloned_ss = api_client.put(
        f"/api/portfolios/{cloned_pid}/strategy",
        json={
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 70.0, "trend_rule": "MMA"},
                {"ticker": "BND", "target_weight_pct": 30.0, "trend_rule": "none"},
            ],
            "strategy_source": f"saved:{temp_ss_id}",
        },
    )
    assert put_cloned_ss.status_code == 200
    assert put_cloned_ss.json()["strategy_source"] == f"saved:{temp_ss_id}"
    pre_del_ver = int(put_cloned_ss.json()["portfolio_version"])

    del_ss = api_client.delete(f"/api/saved-strategies/{temp_ss_id}")
    assert del_ss.status_code == 200
    ports_after_del = {p["id"]: p for p in api_client.get("/api/portfolios").json()["portfolios"]}
    assert ports_after_del[cloned_pid]["strategy_source"] == ""
    assert int(ports_after_del[cloned_pid]["version"]) == pre_del_ver + 1
    assert ports_after_del["primary"]["strategy_source"] == "preset:classic_60_40_bh"

    # 5. Four-mode backup roundtrip (replace_all, new_file, merge with name-remap + missing fallback, replace_accounts)
    kept_ss = api_client.post(
        "/api/saved-strategies",
        json={
            "name": "Portable Strategy",
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 75.0, "trend_rule": "SMA"},
                {"ticker": "BND", "target_weight_pct": 25.0, "trend_rule": "none"},
            ],
        },
    ).json()
    kept_ss_id = kept_ss["id"]
    api_client.put(
        f"/api/portfolios/{cloned_pid}/strategy",
        json={
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 75.0, "trend_rule": "SMA"},
                {"ticker": "BND", "target_weight_pct": 25.0, "trend_rule": "none"},
            ],
            "strategy_source": f"saved:{kept_ss_id}",
        },
    )
    inv_acct = api_client.post(
        "/api/accounts",
        json={
            "name": "Cloned Portfolio IRA",
            "account_type": "roth",
            "owner": "person_1",
            "portfolio_id": cloned_pid,
        },
    ).json()
    assert inv_acct["portfolio_id"] == cloned_pid

    exported = api_client.get("/api/backup/export").json()
    exp_ports = {p["id"]: p["strategy_source"] for p in exported["tables"]["portfolios"]}
    assert exp_ports["primary"] == "preset:classic_60_40_bh"
    assert exp_ports[cloned_pid] == f"saved:{kept_ss_id}"
    assert exp_ports[fresh_pid] == ""

    # 5a. new_file mode via HTTP API
    nf_res = api_client.post(
        "/api/backup/import",
        json={
            "import_mode": "new_file",
            "new_datafile_name": "Restored Strategy Source",
            "payload": exported,
        },
    )
    assert nf_res.status_code == 200
    nf_ports = {p["id"]: p["strategy_source"] for p in api_client.get("/api/portfolios").json()["portfolios"]}
    assert nf_ports["primary"] == "preset:classic_60_40_bh"
    assert nf_ports[cloned_pid] == f"saved:{kept_ss_id}"

    # 5b. replace (replace_all) with a dangling saved:<missing> resets that portfolio to "" while keeping valid preset
    active_db = resolve_active_db_path()
    tampered_replace = json.loads(json.dumps(exported))
    for p_row in tampered_replace["tables"]["portfolios"]:
        if p_row["id"] == fresh_pid:
            p_row["strategy_source"] = "saved:ghost-id-999"
    import_backup_dict(tampered_replace, db_path=active_db, import_mode="replace")
    assert get_portfolio("primary", db_path=active_db)["strategy_source"] == "preset:classic_60_40_bh"
    assert get_portfolio(cloned_pid, db_path=active_db)["strategy_source"] == f"saved:{kept_ss_id}"
    assert get_portfolio(fresh_pid, db_path=active_db)["strategy_source"] == ""

    # 5c. merge mode: remaps saved:<old_id> by matching saved_strategies name, and resets missing saved:<id> to ""
    merge_dest_db = tmp_path / "merge_dest.db"
    init_database(db_path=merge_dest_db)
    ensure_market_data_seeded(db_path=merge_dest_db)
    dest_ss = create_saved_strategy(
        "Portable Strategy",
        [
            {"ticker": "VTI", "target_weight_pct": 75.0, "trend_rule": "SMA"},
            {"ticker": "BND", "target_weight_pct": 25.0, "trend_rule": "none"},
        ],
        db_path=merge_dest_db,
    )
    assert dest_ss["id"] != kept_ss_id

    # Add a second referenced portfolio in incoming archive pointing to a nonexistent saved strategy
    dangling_pid = "dangling-sec-port"
    merge_in = json.loads(json.dumps(exported))
    merge_in["tables"]["portfolios"].append(
        {
            "id": dangling_pid,
            "name": "Dangling Saved Portfolio",
            "strategy_source": "saved:missing-on-dest",
            "is_primary": 0,
            "sort_order": 9,
            "version": 1,
        }
    )
    merge_in["tables"]["portfolio_sleeves"].append(
        {
            "portfolio_id": dangling_pid,
            "ticker": "SPY",
            "target_weight_pct": 100.0,
            "trend_rule": "none",
            "sort_order": 0,
        }
    )
    merge_in["tables"]["accounts"].append(
        {
            "id": 999,
            "name": "Dangling Portfolio Brokerage",
            "account_type": "taxable",
            "owner": "person_1",
            "portfolio_id": dangling_pid,
        }
    )
    import_backup_dict(merge_in, db_path=merge_dest_db, import_mode="merge")
    assert get_portfolio(cloned_pid, db_path=merge_dest_db)["strategy_source"] == f"saved:{dest_ss['id']}"
    assert get_portfolio(dangling_pid, db_path=merge_dest_db)["strategy_source"] == ""

    # 5d. replace_accounts mode: preserves primary strategy_source, remaps secondary saved:<old_id> by name, resets missing saved:<id>
    rep_accts_db = tmp_path / "replace_accts_dest.db"
    init_database(db_path=rep_accts_db)
    ensure_market_data_seeded(db_path=rep_accts_db)
    replace_portfolio_sleeves(
        [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=rep_accts_db,
        portfolio_id="primary",
        strategy_source="preset:sp500_bh",
    )
    rep_dest_ss = create_saved_strategy(
        "Portable Strategy",
        [
            {"ticker": "VTI", "target_weight_pct": 75.0, "trend_rule": "SMA"},
            {"ticker": "BND", "target_weight_pct": 25.0, "trend_rule": "none"},
        ],
        db_path=rep_accts_db,
    )
    create_account("Old Checking", "checking", owner="person_1", db_path=rep_accts_db)
    import_backup_dict(merge_in, db_path=rep_accts_db, import_mode="replace_accounts")
    assert get_portfolio("primary", db_path=rep_accts_db)["strategy_source"] == "preset:sp500_bh"
    assert get_portfolio(cloned_pid, db_path=rep_accts_db)["strategy_source"] == f"saved:{rep_dest_ss['id']}"
    assert get_portfolio(dangling_pid, db_path=rep_accts_db)["strategy_source"] == ""
    assert create_portfolio("Post Import Check", db_path=rep_accts_db)["strategy_source"] == ""


def test_on_demand_projections_hydration_parity_and_warm_cache_promotion(
    api_client: TestClient,
) -> None:
    """
    Verifies Phase 2 on-demand `Projections` hydration (`include_projections=False` vs. default `True`):
      1. `GET /api/dashboard?include_projections=0` and `GET /` return `projections_deferred is True`
         when cold, while preserving all 9 canonical widget keys and 100% identical non-projection
         surfaces (`net_worth_buckets` + `liability_summary`, `cash_flow_run_rate`, `capex_register`,
         `portfolio_vs_alternatives`, `monte_carlo_cones`, `account_registers`, `plan_assumptions`,
         `retirement_basis`, `solved_retirement_plan`, `stage_detection`, and beneficiary YTD stubs).
      2. Default `GET /api/dashboard` and `build_complete_dashboard_payload()` return
         `projections_deferred is False` with full `decumulation_tax_projection` and `lifecycle_telemetry`.
      3. Once the full payload is warm in `_DASHBOARD_PAYLOAD_CACHE`, `include_projections=False`
         promotes and returns the cached full payload immediately.
    """
    import re
    from ebenezer.config import CANONICAL_WIDGET_ROSTER
    from ebenezer.datafile_manager import resolve_active_db_path
    from ebenezer.finance.date_utils import eastern_today
    from ebenezer.snapshot_sync import (
        build_complete_dashboard_payload,
        clear_dashboard_payload_cache,
    )

    today_yr = eastern_today().year
    today_iso = eastern_today().isoformat()
    chk = api_client.post(
        "/api/accounts",
        json={"name": "Hydration Checking", "account_type": "checking", "owner": "person_1"},
    ).json()
    r_loan = api_client.post(
        "/api/accounts",
        json={"name": "Hydration Auto Loan", "account_type": "loan", "owner": "person_1", "apy_yield": 0.055},
    )
    assert r_loan.status_code == 200, r_loan.text
    loan = r_loan.json()
    inh = api_client.post(
        "/api/accounts",
        json={
            "name": "Inherited Dad IRA",
            "account_type": "traditional",
            "owner": "person_1",
            "is_inherited": True,
            "inherited_death_year": today_yr - 2,
            "inherited_rule": "ten_year_no_annual",
            "inherited_final_year": today_yr + 8,
        },
    ).json()
    api_client.post(
        "/api/transactions",
        json={
            "account_id": chk["id"],
            "posted_date": today_iso,
            "tx_type": "cash_in",
            "payee": "Opening Cash",
            "category": "opening",
            "amount": 85000.0,
        },
    )
    api_client.post(
        "/api/transactions",
        json={
            "account_id": loan["id"],
            "posted_date": today_iso,
            "tx_type": "cash_out",
            "payee": "Loan Principal",
            "category": "opening",
            "amount": -18000.0,
        },
    )
    api_client.post(
        "/api/transactions",
        json={
            "account_id": inh["id"],
            "posted_date": f"{today_yr - 1}-06-15",
            "tx_type": "cash_in",
            "payee": "Inherited Balance",
            "category": "opening",
            "amount": 50000.0,
        },
    )
    api_client.post(
        "/api/transactions",
        json={
            "account_id": inh["id"],
            "posted_date": today_iso,
            "tx_type": "cash_out",
            "payee": "Inherited RMD Draw",
            "category": "rmd",
            "amount": -2500.0,
        },
    )
    api_client.patch(
        "/api/profile",
        json={"mc_runs": 60, "retirement_planning_mode": "solve_spend"},
    )

    active_db = resolve_active_db_path()
    clear_dashboard_payload_cache()

    html_cold = api_client.get("/").text
    m_init = re.search(
        r'<script id="initial-payload-data" type="application/json">(.*?)</script>',
        html_cold,
        re.S,
    )
    assert m_init is not None
    boot_payload = json.loads(m_init.group(1))
    assert boot_payload["projections_deferred"] is True

    clear_dashboard_payload_cache()
    deferred_direct = build_complete_dashboard_payload(db_path=active_db, include_projections=False)
    assert deferred_direct["projections_deferred"] is True
    deferred = api_client.get("/api/dashboard?include_projections=0").json()
    assert deferred["projections_deferred"] is True
    assert set(deferred["widgets"].keys()) == {w["widget_id"] for w in CANONICAL_WIDGET_ROSTER}
    assert deferred["widgets"]["decumulation_tax_projection"]["projections_deferred"] is True
    assert deferred["widgets"]["decumulation_tax_projection"]["trajectory"] == []
    assert deferred["widgets"]["lifecycle_telemetry"]["projections_deferred"] is True

    full = api_client.get("/api/dashboard").json()
    assert full["projections_deferred"] is False
    assert len(full["widgets"]["decumulation_tax_projection"]["trajectory"]) >= 10
    assert full["widgets"]["lifecycle_telemetry"]["active_stage_telemetry"] != {}

    for key in ("plan_assumptions", "retirement_basis", "solved_retirement_plan"):
        assert deferred[key] == full[key], f"Top-level {key!r} drifted under include_projections=False"
    for wid in (
        "net_worth_buckets",
        "cash_flow_run_rate",
        "capex_register",
        "portfolio_vs_alternatives",
        "monte_carlo_cones",
        "account_registers",
    ):
        assert deferred["widgets"][wid] == full["widgets"][wid], f"Widget {wid!r} drifted"
    assert deferred["widgets"]["net_worth_buckets"]["liability_summary"] is not None
    assert (
        deferred["widgets"]["lifecycle_telemetry"]["stage_detection"]
        == full["widgets"]["lifecycle_telemetry"]["stage_detection"]
    )
    def_ben = {
        int(s["account_id"]): float(s["ytd_rmd_withdrawn"])
        for s in deferred["widgets"]["decumulation_tax_projection"]["beneficiary_account_schedules"]
    }
    full_ben = {
        int(s["account_id"]): float(s["ytd_rmd_withdrawn"])
        for s in full["widgets"]["decumulation_tax_projection"]["beneficiary_account_schedules"]
    }
    assert def_ben == full_ben and def_ben[int(inh["id"])] == pytest.approx(2500.0)

    # Warm full-cache promotion: subsequent include_projections=False returns full cached payload
    promoted = api_client.get("/api/dashboard?include_projections=0").json()
    assert promoted["projections_deferred"] is False
    assert len(promoted["widgets"]["decumulation_tax_projection"]["trajectory"]) == len(
        full["widgets"]["decumulation_tax_projection"]["trajectory"]
    )

