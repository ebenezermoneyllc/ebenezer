"""
Standalone M2a Verification Suite:
  1. Multiple Named Tracked Portfolios (SQLite migrations, UNIQUE(ticker) removal, CRUD, 409 concurrency,
     account portfolio_id validation, per-portfolio strategy isolation, backup roundtrip & legacy upgrade).
  2. Market Data Strip, Real `^IRX`/`^TNX` Empirical EOD Seed, Yield-Index Safety,
     `tracked_market_tickers` Normalization/Validation, and Position/Bucket Day-Change & `by_portfolio` Metrics.
  3. Overview Cash-Flow Sankey Date-Window Endpoint (`GET /api/overview/sankey`) and Filtered Register
     (`GET /api/transactions` with date, category/split, escaped search, superseded, and limit bounds).
"""

from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from ebenezer.config import (
    DEFAULT_TRACKED_MARKET_TICKERS,
    PRIMARY_PORTFOLIO_ID,
    PRIMARY_PORTFOLIO_NAME,
    ColumnNames,
)
from ebenezer.database import (
    compute_account_ledgers,
    compute_portfolio_buckets,
    create_account,
    create_portfolio,
    create_transaction,
    export_backup_dict,
    get_db_connection,
    get_market_strip_quotes,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_portfolio_sleeves,
    list_portfolios,
    list_transactions,
    replace_portfolio_sleeves,
    update_user_profile,
)
from tests.eod_test_fixture import OFFLINE_EOD_FIXTURE_PATH, load_offline_eod_fixture
import ebenezer.market_data as market_data
from ebenezer.market_data import (
    download_yahoo_eod_bars,
    ensure_market_data_seeded,
    load_aligned_price_matrix,
    refresh_all_market_data,
)
from ebenezer.ticker_metadata import (
    BUNDLED_METADATA_PATH,
    CLASS_YIELD_INDEX,
    compute_ticker_quantitative_profile,
    derive_asset_class,
    generate_or_refresh_ticker_metadata,
)


def _rel_iso(days_offset: int) -> str:
    return (date.today() + timedelta(days=days_offset)).isoformat()


# ---------------------------------------------------------------------------
# 1. Multi-Portfolio SQLite Schema, Legacy Migration & REST CRUD
# ---------------------------------------------------------------------------
def test_fresh_db_seeds_primary_portfolio_and_default_tracked_tickers(empty_db_path: Path):
    portfolios = list_portfolios(db_path=empty_db_path)
    assert len(portfolios) == 1
    prim = portfolios[0]
    assert prim["id"] == PRIMARY_PORTFOLIO_ID
    assert prim["name"] == PRIMARY_PORTFOLIO_NAME
    assert prim["is_primary"] is True
    assert prim["sort_order"] == 0
    assert prim["version"] == 1

    prof = get_user_profile(db_path=empty_db_path)
    assert prof["tracked_market_tickers"] == DEFAULT_TRACKED_MARKET_TICKERS


def test_legacy_sqlite_migration_drops_single_ticker_unique_and_assigns_portfolios(tmp_path: Path):
    from ebenezer.database import export_backup_dict, import_backup_dict

    clean_db = tmp_path / "clean_m2a.db"
    init_database(db_path=clean_db)
    ensure_market_data_seeded(db_path=clean_db)

    base_bk = export_backup_dict(db_path=clean_db)
    now = base_bk["exported_at"]
    legacy_bk = {
        "schema": "ebenezer_backup_v1",
        "exported_at": now,
        "tables": {
            "user_profile": base_bk["tables"]["user_profile"],
            "accounts": [
                {"id": 1, "name": "Checking", "account_type": "checking", "updated_at": now},
                {"id": 2, "name": "Taxable Brokerage", "account_type": "taxable", "updated_at": now},
                {"id": 3, "name": "Roth IRA", "account_type": "roth", "updated_at": now},
            ],
            "transactions": [],
            "portfolio_sleeves": [
                {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "none", "sort_order": 0},
                {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none", "sort_order": 1},
            ],
            "category_rules": [],
        },
    }
    import_backup_dict(legacy_bk, db_path=clean_db)

    with get_db_connection(db_path=clean_db, write=False) as check_conn:
        fk_errors = check_conn.execute("PRAGMA foreign_key_check").fetchall()
        assert fk_errors == []

    accts = {a["name"]: a for a in compute_account_ledgers(db_path=clean_db)["accounts"]}
    assert accts["Checking"]["portfolio_id"] is None
    assert accts["Taxable Brokerage"]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert accts["Roth IRA"]["portfolio_id"] == PRIMARY_PORTFOLIO_ID

    prim_sleeves = list_portfolio_sleeves(db_path=clean_db)
    assert len(prim_sleeves) == 2
    assert all(s["portfolio_id"] == PRIMARY_PORTFOLIO_ID for s in prim_sleeves)

    # Multi-rule split on same ticker inside primary portfolio must succeed (no UNIQUE(portfolio_id, ticker))
    split_saved = replace_portfolio_sleeves(
        [
            {"ticker": "VTI", "target_weight_pct": 50.0, "trend_rule": "MMA"},
            {"ticker": "VTI", "target_weight_pct": 50.0, "trend_rule": "none"},
        ],
        db_path=clean_db,
        portfolio_id=PRIMARY_PORTFOLIO_ID,
    )
    assert len(split_saved) == 2

    # Second portfolio can also hold VTI without colliding
    sec = create_portfolio("Secondary Growth", db_path=clean_db)
    sec_saved = replace_portfolio_sleeves(
        [{"ticker": "VTI", "target_weight_pct": 100.0, "trend_rule": "SMA"}],
        db_path=clean_db,
        portfolio_id=sec["id"],
    )
    assert len(sec_saved) == 1
    assert sec_saved[0]["portfolio_id"] == sec["id"]


def test_portfolios_rest_crud_concurrency_and_account_assignment(api_client: TestClient, tmp_db_path: Path):
    rev0 = api_client.get("/api/state/revision").json()["state_revision"]

    # Reject empty, whitespace, and case-insensitive duplicate names
    for bad_name in ("", "   ", "primary portfolio", "PRIMARY PORTFOLIO"):
        bad_resp = api_client.post("/api/portfolios", json={"name": bad_name})
        assert bad_resp.status_code in (400, 422)

    # Create secondary portfolio cloning primary sleeves
    api_client.put(
        "/api/portfolio/strategy",
        json={
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "none"},
                {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
            ]
        },
    )
    rev_before_create = api_client.get("/api/state/revision").json()["state_revision"]
    create_resp = api_client.post(
        "/api/portfolios",
        json={"name": "  Income   Sleeve  ", "clone_from_portfolio_id": "primary"},
    )
    assert create_resp.status_code == 201
    sec = create_resp.json()
    assert sec["name"] == "Income Sleeve"
    assert sec["is_primary"] is False
    assert sec["version"] == 1
    assert len(sec["sleeves"]) == 2
    assert api_client.get("/api/state/revision").json()["state_revision"] > rev_before_create
    assert rev_before_create > rev0

    # Replace secondary strategy without mutating primary
    put_sec = api_client.put(
        f"/api/portfolios/{sec['id']}/strategy",
        json={"sleeves": [{"ticker": "TLT", "target_weight_pct": 100.0, "trend_rule": "SMA"}]},
    )
    assert put_sec.status_code == 200
    sec_ver_after_strategy = put_sec.json()["portfolio_version"]
    assert sec_ver_after_strategy == sec["version"] + 1
    assert [s["ticker"] for s in api_client.get("/api/portfolio/strategy").json()["sleeves"]] == ["VTI", "BND"]
    assert [
        s["ticker"]
        for s in api_client.get("/api/portfolio/strategy", params={"portfolio_id": sec["id"]}).json()["sleeves"]
    ] == ["TLT"]
    assert api_client.get("/api/portfolio/strategy", params={"portfolio_id": "missing_pid"}).status_code == 404

    # PATCH optimistic concurrency (200 -> version+1, stale -> 409, unknown -> 404)
    upd_ok = api_client.patch(
        f"/api/portfolios/{sec['id']}",
        json={"name": "Treasury Trend", "expected_version": sec_ver_after_strategy},
    )
    assert upd_ok.status_code == 200
    assert upd_ok.json()["name"] == "Treasury Trend"
    assert upd_ok.json()["version"] == sec_ver_after_strategy + 1

    upd_stale = api_client.patch(
        f"/api/portfolios/{sec['id']}",
        json={"name": "Stale Overwrite", "expected_version": sec_ver_after_strategy},
    )
    assert upd_stale.status_code == 409
    assert api_client.patch("/api/portfolios/nonexistent", json={"name": "X"}).status_code == 404

    # Account assignment validation: investment defaults to primary & accepts secondary; checking rejects portfolio_id
    chk = api_client.post("/api/accounts", json={"name": "Checking", "account_type": "checking"}).json()
    assert chk["portfolio_id"] is None
    bad_chk = api_client.post(
        "/api/accounts",
        json={"name": "Bad Checking", "account_type": "checking", "portfolio_id": sec["id"]},
    )
    assert bad_chk.status_code == 400

    roth = api_client.post(
        "/api/accounts",
        json={"name": "Roth", "account_type": "roth", "portfolio_id": sec["id"]},
    )
    assert roth.status_code == 200
    assert roth.json()["portfolio_id"] == sec["id"]

    # Type transition investment -> checking clears portfolio_id; checking -> taxable sets primary
    chk_to_tax = api_client.patch(
        f"/api/accounts/{chk['id']}",
        json={"account_type": "taxable", "expected_version": chk["version"]},
    )
    assert chk_to_tax.status_code == 200
    assert chk_to_tax.json()["portfolio_id"] == PRIMARY_PORTFOLIO_ID

    tax_back_chk = api_client.patch(
        f"/api/accounts/{chk['id']}",
        json={"account_type": "checking", "expected_version": chk_to_tax.json()["version"]},
    )
    assert tax_back_chk.status_code == 200
    assert tax_back_chk.json()["portfolio_id"] is None

    # DELETE primary -> 400; nonexistent -> 404; stale version -> 409; valid delete -> 200 & reassigns roth back to primary
    assert api_client.delete("/api/portfolios/primary").status_code == 400
    assert api_client.delete("/api/portfolios/nonexistent").status_code == 404
    assert api_client.delete(f"/api/portfolios/{sec['id']}", params={"expected_version": 1}).status_code == 409
    del_ok = api_client.delete(
        f"/api/portfolios/{sec['id']}",
        params={"expected_version": upd_ok.json()["version"]},
    )
    assert del_ok.status_code == 200

    # DELETE without expected_version -> 200
    temp_port = api_client.post("/api/portfolios", json={"name": "Temp Portfolio"}).json()
    assert api_client.delete(f"/api/portfolios/{temp_port['id']}").status_code == 200

    roth_after = next(a for a in api_client.get("/api/accounts").json() if a["id"] == roth.json()["id"])
    assert roth_after["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    with get_db_connection(db_path=tmp_db_path, write=False) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_portfolio_create_and_update_account_ids_atomicity_and_primary_rules(
    api_client: TestClient, tmp_db_path: Path
):
    """
    Verifies Step 0 backend `account_ids` support:
      1. POST /api/portfolios with duplicate/valid `account_ids` deduplicates, moves accounts,
         increments `accounts.version`, updates dashboard comparison, and bumps `state_revision` once.
      2. POST /api/portfolios with `account_ids=[]` creates an empty secondary portfolio cleanly.
      3. PATCH /api/portfolios/{sec_id} assigns added IDs, moves unchecked IDs back to `primary`,
         and retains/detaches closed secondary accounts while keeping read `account_ids` open-only.
      4. PATCH /api/portfolios/primary pulls specified secondary accounts into `primary` without
         detaching existing open or closed `primary` accounts.
      5. Invalid IDs (`checking`, `999999`, `0`, `-1`) -> 400 with zero partial writes;
         `True`/`False`/`1.5` -> 422; stale `expected_version` -> 409; no-op PATCH -> 200 with
         unchanged `portfolios.version`, `accounts.version`, and `state_revision`.
    """
    taxable = api_client.post("/api/accounts", json={"name": "Taxable A", "account_type": "taxable"}).json()
    roth = api_client.post("/api/accounts", json={"name": "Roth B", "account_type": "roth"}).json()
    trad_prim = api_client.post("/api/accounts", json={"name": "Trad Primary", "account_type": "traditional"}).json()
    closed_prim = api_client.post(
        "/api/accounts",
        json={"name": "Closed Primary HSA", "account_type": "hsa", "is_closed": True},
    ).json()
    checking = api_client.post("/api/accounts", json={"name": "Checking", "account_type": "checking"}).json()

    # Empty account_ids create
    empty_resp = api_client.post("/api/portfolios", json={"name": "Empty Bucket", "account_ids": []})
    assert empty_resp.status_code == 201
    assert empty_resp.json()["account_ids"] == []

    # Create with duplicate valid account_ids -> single revision bump, accounts moved & versioned
    rev_before_create = api_client.get("/api/state/revision").json()["state_revision"]
    create_resp = api_client.post(
        "/api/portfolios",
        json={"name": "Growth Bucket", "account_ids": [taxable["id"], roth["id"], taxable["id"]]},
    )
    assert create_resp.status_code == 201
    sec = create_resp.json()
    sec_id = sec["id"]
    assert sec["account_ids"] == sorted([taxable["id"], roth["id"]])
    assert api_client.get("/api/state/revision").json()["state_revision"] == rev_before_create + 1

    accts_by_id = {a["id"]: a for a in api_client.get("/api/accounts").json()}
    assert accts_by_id[taxable["id"]]["portfolio_id"] == sec_id
    assert accts_by_id[taxable["id"]]["version"] == taxable["version"] + 1
    assert accts_by_id[roth["id"]]["portfolio_id"] == sec_id
    assert accts_by_id[roth["id"]]["version"] == roth["version"] + 1

    dash = api_client.get("/api/dashboard").json()
    comp_sec = next(p for p in dash["portfolios_comparison"] if p["id"] == sec_id)
    assert comp_sec["account_ids"] == sorted([taxable["id"], roth["id"]])

    # Validation & atomic rollback on POST & PATCH
    rev_before_bad = api_client.get("/api/state/revision").json()["state_revision"]
    port_count_before = len(api_client.get("/api/portfolios").json()["portfolios"])
    for bad_ids in ([trad_prim["id"], checking["id"]], [trad_prim["id"], 999999], [0], [-1]):
        r_post = api_client.post("/api/portfolios", json={"name": "Should Fail", "account_ids": bad_ids})
        assert r_post.status_code == 400
        r_patch = api_client.patch(
            f"/api/portfolios/{sec_id}",
            json={"account_ids": bad_ids, "expected_version": sec["version"]},
        )
        assert r_patch.status_code == 400
    for bad_types in ([True], [False], [1.5]):
        assert api_client.post("/api/portfolios", json={"name": "Bad Type", "account_ids": bad_types}).status_code == 422
        assert api_client.patch(f"/api/portfolios/{sec_id}", json={"account_ids": bad_types}).status_code == 422

    assert len(api_client.get("/api/portfolios").json()["portfolios"]) == port_count_before
    assert api_client.get("/api/state/revision").json()["state_revision"] == rev_before_bad
    accts_after_bad = {a["id"]: a for a in api_client.get("/api/accounts").json()}
    assert accts_after_bad[trad_prim["id"]]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert accts_after_bad[trad_prim["id"]]["version"] == trad_prim["version"]

    # Stale expected_version -> 409 with zero account mutations
    stale_resp = api_client.patch(
        f"/api/portfolios/{sec_id}",
        json={"name": "Stale", "account_ids": [trad_prim["id"]], "expected_version": 999},
    )
    assert stale_resp.status_code == 409
    assert api_client.get("/api/state/revision").json()["state_revision"] == rev_before_bad

    # No-op PATCH (`{}` and identical `name` + exact same `account_ids`) -> 200, zero bumps
    noop1 = api_client.patch(f"/api/portfolios/{sec_id}", json={"expected_version": sec["version"]})
    assert noop1.status_code == 200
    assert noop1.json()["version"] == sec["version"]
    noop2 = api_client.patch(
        f"/api/portfolios/{sec_id}",
        json={"name": "Growth Bucket", "account_ids": [roth["id"], taxable["id"]], "expected_version": sec["version"]},
    )
    assert noop2.status_code == 200
    assert noop2.json()["version"] == sec["version"]
    assert api_client.get("/api/state/revision").json()["state_revision"] == rev_before_bad

    # Omitting account_ids preserves existing assigned accounts
    rename_only = api_client.patch(
        f"/api/portfolios/{sec_id}",
        json={"name": "Growth Renamed", "expected_version": sec["version"]},
    )
    assert rename_only.status_code == 200
    assert rename_only.json()["version"] == sec["version"] + 1
    assert rename_only.json()["account_ids"] == sorted([taxable["id"], roth["id"]])

    # Closed investment account on secondary portfolio: retained when included, detached when omitted
    closed_sec = api_client.post(
        "/api/accounts",
        json={"name": "Closed Sec", "account_type": "taxable", "portfolio_id": sec_id, "is_closed": True},
    ).json()
    rev_before_sec_edit = api_client.get("/api/state/revision").json()["state_revision"]
    # Uncheck roth, keep taxable & closed_sec
    edit_sec = api_client.patch(
        f"/api/portfolios/{sec_id}",
        json={"account_ids": [taxable["id"], closed_sec["id"]], "expected_version": rename_only.json()["version"]},
    )
    assert edit_sec.status_code == 200
    assert edit_sec.json()["account_ids"] == [taxable["id"]]  # open-only
    assert edit_sec.json()["version"] == rename_only.json()["version"] + 1
    assert api_client.get("/api/state/revision").json()["state_revision"] == rev_before_sec_edit + 1
    accts_mid = {a["id"]: a for a in api_client.get("/api/accounts").json()}
    assert accts_mid[roth["id"]]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert accts_mid[roth["id"]]["version"] == roth["version"] + 2
    assert accts_mid[closed_sec["id"]]["portfolio_id"] == sec_id
    assert accts_mid[closed_sec["id"]]["version"] == closed_sec["version"]

    # Uncheck closed_sec (omit it) while keeping taxable -> closed_sec moves back to primary
    detach_closed = api_client.patch(
        f"/api/portfolios/{sec_id}",
        json={"account_ids": [taxable["id"]], "expected_version": edit_sec.json()["version"]},
    )
    assert detach_closed.status_code == 200
    accts_after_detach = {a["id"]: a for a in api_client.get("/api/accounts").json()}
    assert accts_after_detach[closed_sec["id"]]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert accts_after_detach[closed_sec["id"]]["version"] == closed_sec["version"] + 1

    # Edit PRIMARY_PORTFOLIO_ID: pulls taxable into primary without detaching existing open or closed primary accounts
    prim_before = next(p for p in api_client.get("/api/portfolios").json()["portfolios"] if p["id"] == PRIMARY_PORTFOLIO_ID)
    rev_before_prim = api_client.get("/api/state/revision").json()["state_revision"]
    edit_prim = api_client.patch(
        f"/api/portfolios/{PRIMARY_PORTFOLIO_ID}",
        json={"account_ids": [taxable["id"]], "expected_version": prim_before["version"]},
    )
    assert edit_prim.status_code == 200
    assert edit_prim.json()["version"] == prim_before["version"] + 1
    assert api_client.get("/api/state/revision").json()["state_revision"] == rev_before_prim + 1
    accts_final = {a["id"]: a for a in api_client.get("/api/accounts").json()}
    assert accts_final[taxable["id"]]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert accts_final[trad_prim["id"]]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert accts_final[closed_prim["id"]]["portfolio_id"] == PRIMARY_PORTFOLIO_ID

    with get_db_connection(db_path=tmp_db_path, write=False) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_backup_roundtrip_legacy_upgrade_and_moneydance_preservation(tmp_path: Path):
    db_a = tmp_path / "db_a.db"
    init_database(db_path=db_a)
    ensure_market_data_seeded(db_path=db_a)

    sec = create_portfolio("Dividend Bucket", db_path=db_a)
    replace_portfolio_sleeves(
        [{"ticker": "SCHD", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=db_a,
        portfolio_id=sec["id"],
    )
    tax_acct = create_account("Taxable", "taxable", portfolio_id=sec["id"], db_path=db_a)
    chk_acct = create_account("Checking", "checking", db_path=db_a)
    update_user_profile({"tracked_market_tickers": "SPY, QQQ, ^TNX"}, db_path=db_a)

    backup = export_backup_dict(db_path=db_a)
    assert "portfolios" in backup["tables"]
    assert any(p["id"] == sec["id"] for p in backup["tables"]["portfolios"])
    assert any(a["id"] == tax_acct["id"] and a["portfolio_id"] == sec["id"] for a in backup["tables"]["accounts"])
    assert any(a["id"] == chk_acct["id"] and a["portfolio_id"] is None for a in backup["tables"]["accounts"])

    # Restore into fresh DB
    db_b = tmp_path / "db_b.db"
    init_database(db_path=db_b)
    import_backup_dict(backup, db_path=db_b)
    assert len(list_portfolios(db_path=db_b)) == 2
    assert get_user_profile(db_path=db_b)["tracked_market_tickers"] == "SPY, QQQ, ^TNX"
    assert list_portfolio_sleeves(portfolio_id=sec["id"], db_path=db_b)[0]["ticker"] == "SCHD"

    # Legacy backup lacking `portfolios` and `portfolio_id` upgrades cleanly
    legacy = json.loads(json.dumps(backup))
    legacy["tables"].pop("portfolios", None)
    for acct_row in legacy["tables"]["accounts"]:
        acct_row.pop("portfolio_id", None)
    for sl_row in legacy["tables"]["portfolio_sleeves"]:
        sl_row.pop("portfolio_id", None)
    legacy["tables"]["portfolio_sleeves"] = [
        {**legacy["tables"]["portfolio_sleeves"][0], "ticker": "VTI"}
    ]
    db_c = tmp_path / "db_c.db"
    init_database(db_path=db_c)
    import_backup_dict(legacy, db_path=db_c)
    c_ports = list_portfolios(db_path=db_c)
    assert [p["id"] for p in c_ports] == [PRIMARY_PORTFOLIO_ID]
    c_accts = {a["name"]: a for a in compute_account_ledgers(db_path=db_c)["accounts"]}
    assert c_accts["Taxable"]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert c_accts["Checking"]["portfolio_id"] is None

    # Moneydance-style backup without `portfolios` preserves existing secondary portfolios in target DB
    md_like_backup = {
        "schema": "ebenezer_backup_v1",
        "source_format": "moneydance_json",
        "tables": {
            "accounts": [
                {"id": 10, "name": "Imported Brokerage", "account_type": "taxable"},
                {"id": 11, "name": "Imported Checking", "account_type": "checking"},
            ],
            "transactions": [],
        },
    }
    import_backup_dict(md_like_backup, db_path=db_b)
    b_ports = {p["id"]: p for p in list_portfolios(db_path=db_b)}
    assert sec["id"] in b_ports
    assert list_portfolio_sleeves(portfolio_id=sec["id"], db_path=db_b)[0]["ticker"] == "SCHD"
    b_accts = {a["name"]: a for a in compute_account_ledgers(db_path=db_b)["accounts"]}
    assert b_accts["Imported Brokerage"]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert b_accts["Imported Checking"]["portfolio_id"] is None


def test_backup_import_canonical_primary_and_atomic_ticker_validation(
    api_client: TestClient,
    tmp_db_path: Path,
):
    # Record prior DB state to verify atomic preservation on 400 rejections
    prior_accounts = api_client.get("/api/accounts").json()
    prior_profile = api_client.get("/api/profile").json()
    prior_portfolios = api_client.get("/api/portfolios").json()["portfolios"]
    assert len(prior_accounts) >= 1

    def _assert_prior_db_preserved():
        assert api_client.get("/api/accounts").json() == prior_accounts
        assert api_client.get("/api/profile").json()["tracked_market_tickers"] == prior_profile["tracked_market_tickers"]
        assert api_client.get("/api/portfolios").json()["portfolios"] == prior_portfolios

    def _base_payload():
        return {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "user_profile": [
                    {
                        "id": 1,
                        "market_poll_interval": "Daily",
                        "tracked_market_tickers": "DIA, SPY, QQQ, ^IRX, ^TNX",
                    }
                ],
                "portfolios": [
                    {
                        "id": "primary",
                        "name": "Primary Portfolio",
                        "is_primary": 1,
                        "sort_order": 0,
                        "version": 1,
                    }
                ],
                "accounts": [
                    {
                        "id": 1,
                        "name": "Replacement Checking",
                        "account_type": "checking",
                    }
                ],
                "portfolio_sleeves": [
                    {
                        "portfolio_id": "primary",
                        "ticker": "VTI",
                        "target_weight_pct": 100.0,
                        "trend_rule": "none",
                        "defensive_ticker": "CASH",
                        "sort_order": 0,
                    }
                ],
            },
        }

    # 1. Canonical primary rejections on POST /api/backup/import
    bad_portfolios_cases = [
        [{"id": "custom-p1", "name": "Custom Primary", "is_primary": 1}],
        [
            {"id": "primary", "name": "A", "is_primary": 1},
            {"id": "sec-prim", "name": "B", "is_primary": 1},
        ],
        [{"id": "primary", "name": "Primary Demoted", "is_primary": 0}],
        [
            {"id": "primary", "name": "A", "is_primary": 1},
            {"id": "primary", "name": "B", "is_primary": 1},
        ],
        [
            {"id": "primary", "name": "Core", "is_primary": 1},
            {"id": "sec-1", "name": "core", "is_primary": 0},
        ],
        [{"id": "primary", "name": "   ", "is_primary": 1}],
        [{"id": "primary", "name": "P" * 81, "is_primary": 1}],
        [{"id": "primary", "name": "Bad Flag", "is_primary": 2}],
    ]
    for bad_ports in bad_portfolios_cases:
        p = _base_payload()
        p["tables"]["portfolios"] = bad_ports
        resp = api_client.post("/api/backup/import", json=p)
        assert resp.status_code == 400, f"Expected 400 for portfolios={bad_ports}, got {resp.status_code}"
        _assert_prior_db_preserved()

    # 2. Atomic tracked_market_tickers and sleeve ticker rejection under both "Daily" and "Manual"
    for poll_mode in ("Daily", "Manual"):
        bad_tracked = _base_payload()
        bad_tracked["tables"]["user_profile"][0]["market_poll_interval"] = poll_mode
        bad_tracked["tables"]["user_profile"][0]["tracked_market_tickers"] = "ZZZZFAKE"
        r_tt = api_client.post("/api/backup/import", json=bad_tracked)
        assert r_tt.status_code == 400
        _assert_prior_db_preserved()

        bad_sleeve = _base_payload()
        bad_sleeve["tables"]["user_profile"][0]["market_poll_interval"] = poll_mode
        bad_sleeve["tables"]["portfolio_sleeves"] = [
            {
                "portfolio_id": "primary",
                "ticker": "ZZZZFAKE",
                "target_weight_pct": 100.0,
                "trend_rule": "none",
                "defensive_ticker": "CASH",
                "sort_order": 0,
            }
        ]
        r_sl = api_client.post("/api/backup/import", json=bad_sleeve)
        assert r_sl.status_code == 400
        _assert_prior_db_preserved()

        # Open holding with unknown ticker & ZERO price/basis/spot_prices must fail atomically before SQLite writes
        bad_holding = _base_payload()
        bad_holding["tables"]["user_profile"][0]["market_poll_interval"] = poll_mode
        bad_holding["tables"]["accounts"] = [
            {
                "id": 1,
                "name": "Replacement Brokerage",
                "account_type": "taxable",
                "portfolio_id": "primary",
            }
        ]
        bad_holding["tables"]["transactions"] = [
            {
                "id": 1,
                "account_id": 1,
                "posted_date": "2026-11-01",
                "tx_type": "shares_in",
                "payee": "Unpriced Shares In",
                "amount": 0.0,
                "category": "investment",
                "ticker": "ZZZZFAKE",
                "shares_delta": 10.0,
                "price_per_share": 0.0,
                "cost_basis_delta": 0.0,
            }
        ]
        r_hold = api_client.post("/api/backup/import", json=bad_holding)
        assert r_hold.status_code == 400
        _assert_prior_db_preserved()

        # 1-day spot_prices entry cannot satisfy portfolio_sleeves (>= 30 daily bars required)
        bad_spot_sleeve = _base_payload()
        bad_spot_sleeve["tables"]["user_profile"][0]["market_poll_interval"] = poll_mode
        bad_spot_sleeve["spot_prices"] = [["CUSTOMSPOT", "2026-11-11", 100.0]]
        bad_spot_sleeve["tables"]["portfolio_sleeves"] = [
            {
                "portfolio_id": "primary",
                "ticker": "CUSTOMSPOT",
                "target_weight_pct": 100.0,
                "trend_rule": "none",
                "defensive_ticker": "CASH",
                "sort_order": 0,
            }
        ]
        r_sp_sl = api_client.post("/api/backup/import", json=bad_spot_sleeve)
        assert r_sp_sl.status_code == 400
        _assert_prior_db_preserved()

    # 3. Unknown portfolio_id in portfolio_sleeves rejected (ValueError / 400) for standard & Moneydance dicts
    bad_pid_sleeve = _base_payload()
    bad_pid_sleeve["tables"]["portfolio_sleeves"][0]["portfolio_id"] = "ghost_portfolio"
    with pytest.raises(ValueError, match="unknown portfolio_id"):
        import_backup_dict(bad_pid_sleeve, db_path=tmp_db_path)
    _assert_prior_db_preserved()

    md_bad_pid = {
        "schema": "ebenezer_backup_v1",
        "source_format": "moneydance_json",
        "tables": {
            "accounts": [{"id": 10, "name": "MD Acct", "account_type": "taxable"}],
            "portfolio_sleeves": [
                {
                    "portfolio_id": "ghost_portfolio",
                    "ticker": "VTI",
                    "target_weight_pct": 100.0,
                    "trend_rule": "none",
                }
            ],
            "transactions": [],
        },
    }
    with pytest.raises(ValueError, match="unknown portfolio_id"):
        import_backup_dict(md_bad_pid, db_path=tmp_db_path)
    _assert_prior_db_preserved()

    # 4. Secondary-only portfolios upgrade to canonical "primary" + CRUD & FK check
    sec_only = _base_payload()
    sec_only["tables"]["portfolios"] = [
        {"id": "sec-growth", "name": "Growth Bucket", "is_primary": 0, "sort_order": 1}
    ]
    sec_only["tables"]["portfolio_sleeves"] = [
        {
            "portfolio_id": "sec-growth",
            "ticker": "QQQ",
            "target_weight_pct": 100.0,
            "trend_rule": "none",
            "defensive_ticker": "CASH",
            "sort_order": 0,
        }
    ]
    up_resp = api_client.post("/api/backup/import", json=sec_only)
    assert up_resp.status_code == 200
    ports_after = api_client.get("/api/portfolios").json()["portfolios"]
    assert ports_after[0]["id"] == PRIMARY_PORTFOLIO_ID
    assert ports_after[0]["is_primary"] is True
    assert any(p["id"] == "sec-growth" and p["is_primary"] is False for p in ports_after)

    new_chk = api_client.post("/api/accounts", json={"name": "New Checking", "account_type": "checking"}).json()
    to_tax = api_client.patch(
        f"/api/accounts/{new_chk['id']}",
        json={"account_type": "taxable", "expected_version": new_chk["version"]},
    )
    assert to_tax.status_code == 200
    assert to_tax.json()["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert api_client.delete("/api/portfolios/sec-growth").status_code == 200
    with get_db_connection(db_path=tmp_db_path, write=False) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

    # 5. spot_prices custom ticker preserved across restore (with lowercase normalization & Manual mode)
    spot_backup = _base_payload()
    spot_backup["tables"]["user_profile"][0]["market_poll_interval"] = "Daily"
    spot_backup["tables"]["user_profile"][0]["tracked_market_tickers"] = "SPY, customspot"
    spot_backup["spot_prices"] = [["  customspot ", "2026-11-11", 123.45]]
    spot_resp = api_client.post("/api/backup/import", json=spot_backup)
    assert spot_resp.status_code == 200
    strip = get_market_strip_quotes("SPY, CUSTOMSPOT", db_path=tmp_db_path)
    custom_q = next(q for q in strip if q["ticker"] == "CUSTOMSPOT")
    assert custom_q["last_price"] == pytest.approx(123.45)
    assert custom_q["as_of_date"] == "2026-11-11"

    # Also verify direct import_backup_dict preserves spot_prices custom ticker under Manual mode
    spot_db_direct = tmp_db_path.parent / "spot_direct.db"
    spot_backup_disabled = json.loads(json.dumps(spot_backup))
    spot_backup_disabled["tables"]["user_profile"][0]["market_poll_interval"] = "Manual"
    import_backup_dict(spot_backup_disabled, db_path=spot_db_direct)
    ensure_market_data_seeded(db_path=spot_db_direct)
    strip_direct = get_market_strip_quotes("SPY, CUSTOMSPOT", db_path=spot_db_direct)
    assert next(q for q in strip_direct if q["ticker"] == "CUSTOMSPOT")["last_price"] == pytest.approx(123.45)

    # Existing 1-bar CUSTOMSPOT in market_prices still cannot be imported into portfolio_sleeves
    preexisting_spot_sleeve = _base_payload()
    preexisting_spot_sleeve["tables"]["user_profile"][0]["market_poll_interval"] = "Daily"
    preexisting_spot_sleeve["tables"]["accounts"] = [{"id": 1, "name": "Should Not Commit", "account_type": "checking"}]
    preexisting_spot_sleeve["tables"]["portfolio_sleeves"] = [
        {
            "portfolio_id": "primary",
            "ticker": "CUSTOMSPOT",
            "target_weight_pct": 100.0,
            "trend_rule": "none",
            "defensive_ticker": "CASH",
            "sort_order": 0,
        }
    ]
    assert api_client.post("/api/backup/import", json=preexisting_spot_sleeve).status_code == 400
    assert [a["name"] for a in api_client.get("/api/accounts").json()] == ["Replacement Checking"]

    # Bundled ETF listed in both spot_prices and portfolio_sleeves still seeds full history (>= 30 bars) on fresh DB
    bundled_spot_db = tmp_db_path.parent / "bundled_spot_sleeve.db"
    bundled_spot = _base_payload()
    bundled_spot["tables"]["user_profile"][0]["market_poll_interval"] = "Manual"
    bundled_spot["spot_prices"] = [["SCHD", "2026-11-11", 80.0]]
    bundled_spot["tables"]["portfolio_sleeves"] = [
        {
            "portfolio_id": "primary",
            "ticker": "SCHD",
            "target_weight_pct": 100.0,
            "trend_rule": "none",
            "defensive_ticker": "CASH",
            "sort_order": 0,
        }
    ]
    import_backup_dict(bundled_spot, db_path=bundled_spot_db)
    assert list_portfolio_sleeves(portfolio_id=PRIMARY_PORTFOLIO_ID, db_path=bundled_spot_db)[0]["ticker"] == "SCHD"

    # Closed historical holding (net 0 shares) without spot_prices succeeds under Manual mode
    closed_db = tmp_db_path.parent / "closed_holding.db"
    closed_payload = _base_payload()
    closed_payload["tables"]["user_profile"][0]["market_poll_interval"] = "Manual"
    closed_payload["tables"]["accounts"] = [
        {"id": 1, "name": "Old Brokerage", "account_type": "taxable", "portfolio_id": "primary"}
    ]
    closed_payload["tables"]["transactions"] = [
        {
            "id": 1,
            "account_id": 1,
            "posted_date": "1999-03-01",
            "tx_type": "buy",
            "payee": "Buy ZZZZFAKE",
            "amount": -1000.0,
            "category": "investment",
            "ticker": "ZZZZFAKE",
            "shares_delta": 10.0,
            "price_per_share": 100.0,
        },
        {
            "id": 2,
            "account_id": 1,
            "posted_date": "1999-11-01",
            "tx_type": "sell",
            "payee": "Sell ZZZZFAKE",
            "amount": 1200.0,
            "category": "investment",
            "ticker": "ZZZZFAKE",
            "shares_delta": -10.0,
            "price_per_share": 120.0,
        },
    ]
    import_backup_dict(closed_payload, db_path=closed_db)
    assert compute_account_ledgers(db_path=closed_db)["accounts"][0]["cash_balance"] == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# 2. ^IRX/^TNX Seed, Yield-Index Handling, Market Strip & Position/Bucket Metrics
# ---------------------------------------------------------------------------
def test_bundled_eod_and_metadata_include_yield_indices_and_strip_defaults():
    eod = load_offline_eod_fixture()
    meta = json.loads(BUNDLED_METADATA_PATH.read_text(encoding="utf-8"))

    for sym in ("DIA", "SPY", "QQQ", "^IRX", "^TNX"):
        assert sym in eod["tickers"]
        bars = eod["tickers"][sym]
        assert len(bars) >= 6000
        assert bars[-1][0] == eod["max_end_date"]
        assert sym in meta and meta[sym]["name"]

    assert meta["^IRX"]["class"] == CLASS_YIELD_INDEX
    assert meta["^TNX"]["class"] == CLASS_YIELD_INDEX
    assert derive_asset_class("^IRX") == CLASS_YIELD_INDEX
    assert any(float(b[3]) < 0.0 for b in eod["tickers"]["^IRX"])


def test_download_bars_yield_index_retains_nonpositive_while_equity_matrix_enforces_positive(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dates = pd.date_range("2020-02-01", periods=35, freq="B")
    irx_df = pd.DataFrame(
        {
            ColumnNames.DATE: dates,
            ColumnNames.ADJ_OPEN: [0.5] * 30 + [0.0, -0.05, -0.08, 0.0, 0.02],
            ColumnNames.CLOSE: [0.5] * 30 + [0.0, -0.05, -0.08, 0.0, 0.02],
            ColumnNames.ADJ_CLOSE: [0.5] * 30 + [0.0, -0.05, -0.08, 0.0, 0.02],
        }
    )
    spy_df = pd.DataFrame(
        {
            ColumnNames.DATE: dates,
            ColumnNames.ADJ_OPEN: [300.0] * 33 + [0.0, -1.0],
            ColumnNames.CLOSE: [300.0] * 33 + [0.0, -1.0],
            ColumnNames.ADJ_CLOSE: [300.0] * 33 + [0.0, -1.0],
        }
    )

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    with patch.object(market_data, "download_ticker_data", return_value=irx_df):
        irx_bars = download_yahoo_eod_bars("^IRX", {"2020-02": 0.015}, min_days=30)
        assert len(irx_bars) == 35
        assert any(b[4] < 0.0 for b in irx_bars)
        assert any(b[4] == 0.0 for b in irx_bars)

    with patch.object(market_data, "download_ticker_data", return_value=spy_df):
        spy_bars = download_yahoo_eod_bars("SPY", {"2020-02": 0.015}, min_days=30)
        assert len(spy_bars) == 33
        assert all(b[4] > 0.0 for b in spy_bars)

    # load_aligned_price_matrix must still reject SPY if SQLite contains <= 0.0 rows
    ensure_market_data_seeded(db_path=tmp_db_path)
    with get_db_connection(db_path=tmp_db_path, write=True) as conn:
        conn.execute("UPDATE market_prices SET open_price = 0.0, close_price = 0.0, adj_close = 0.0 WHERE ticker = 'SPY'")
    with pytest.raises(ValueError):
        load_aligned_price_matrix(["SPY"], db_path=tmp_db_path)


def test_metadata_refresh_and_market_strip_quotes_handle_zero_prev_and_tracked_union(
    empty_db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ensure_market_data_seeded(db_path=empty_db_path)

    # Refresh & seeding automatically union tracked_market_tickers
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute("UPDATE user_profile SET tracked_market_tickers = 'DIA, IWM, ^IRX' WHERE id = 1")
    ref_res = refresh_all_market_data(db_path=empty_db_path)
    assert "IWM" in ref_res["refreshed_tickers"]

    # Zero & negative bars on ^IRX must return "N/A" risk metrics (no inf/NaN) and 0.0 change_pct on current session
    from ebenezer.finance.date_utils import get_latest_settled_trading_date

    settled_dt = get_latest_settled_trading_date()
    prev_dt = get_latest_settled_trading_date(
        datetime.combine(settled_dt - timedelta(days=1), datetime.max.time(), tzinfo=timezone.utc)
    )
    settled_iso = settled_dt.isoformat()
    prev_iso = prev_dt.isoformat()
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        for dt_s in (prev_iso, settled_iso):
            conn.execute(
                "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate) VALUES ('^IRX', ?, 0.0, 0.0, 0.0, 0.0)",
                (dt_s,),
            )
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate) VALUES ('ONEBAR', ?, 42.5, 42.5, 42.5, 0.04)",
            (settled_iso,),
        )

    prof = compute_ticker_quantitative_profile("^IRX", db_path=empty_db_path)
    assert prof["vol"] == "N/A" and prof["beta"] == "N/A" and prof["max_dd"] == "N/A"

    meta_out = tmp_path / "runtime_meta.json"
    update_user_profile({"tracked_market_tickers": "DIA, SPY, QQQ, ^IRX, ^TNX"}, db_path=empty_db_path)
    refreshed_meta = generate_or_refresh_ticker_metadata(db_path=empty_db_path, metadata_path=meta_out)
    assert refreshed_meta["^IRX"]["vol"] == "N/A"
    # Must serialize as valid strict JSON (allow_nan=False rejects NaN/Infinity)
    json.dumps(refreshed_meta, allow_nan=False)

    from datetime import time
    from ebenezer.finance.date_utils import NYSE_TZ

    settled_post_close_utc = datetime.combine(settled_dt, time(20, 0), tzinfo=NYSE_TZ).astimezone(timezone.utc)
    quotes = get_market_strip_quotes(
        "SPY, ^IRX, ONEBAR, MISSING_SYM",
        db_path=empty_db_path,
        now_utc=settled_post_close_utc,
    )
    assert [q["ticker"] for q in quotes] == ["SPY", "^IRX", "ONEBAR", "MISSING_SYM"]
    q_spy, q_irx, q_one, q_miss = quotes
    assert q_spy["sparkline_source"] == "eod_ohlc"
    assert q_spy["sparkline_closes"] == [q_spy["prev_close"], q_spy["open_price"], q_spy["last_price"]]
    assert q_spy["is_yield_index"] is False
    # SPY ends on 2026-11-11 (< settled_iso) -> stale quote suppresses change_dollars / change_pct to None
    if q_spy["as_of_date"] < settled_iso:
        assert q_spy["change_dollars"] is None and q_spy["change_pct"] is None
    assert q_irx["is_yield_index"] is True
    assert q_irx["last_price"] == 0.0 and q_irx["change_pct"] == 0.0
    assert (
        q_one["last_price"] == 42.5
        and q_one["prev_close"] == 42.5
        and q_one["change_dollars"] is None
        and q_one["change_pct"] is None
        and q_one["sparkline_source"] == "eod_ohlc"
    )
    assert (
        q_miss["last_price"] is None
        and q_miss["open_price"] is None
        and q_miss["sparkline_closes"] == []
        and q_miss["sparkline_source"] == "none"
    )

    # Enriched 5-minute session curve (`intraday_by_ticker`) + in-memory Yahoo 5m fetcher
    quotes_intra = get_market_strip_quotes(
        "SPY, ^IRX",
        db_path=empty_db_path,
        intraday_by_ticker={
            ("SPY", q_spy["as_of_date"]): [q_spy["prev_close"] - 4.5, q_spy["prev_close"] + 1.2, q_spy["last_price"]],
            ("^IRX", q_irx["as_of_date"]): [0.01, 0.02, 0.005],
        },
        now_utc=settled_post_close_utc,
    )
    q_spy_i, q_irx_i = quotes_intra
    assert q_spy_i["sparkline_source"] == "intraday_5m"
    assert q_spy_i["sparkline_closes"][-1] == q_spy["last_price"]
    assert len(q_spy_i["sparkline_closes"]) == 3
    assert q_irx_i["sparkline_source"] == "intraday_5m"
    assert q_irx_i["sparkline_closes"][-1] == q_irx["last_price"]

    from ebenezer import market_data as wc_md

    wc_md.clear_intraday_session_cache()
    # Offline mode makes zero network calls
    assert wc_md.fetch_intraday_session_sparklines([("SPY", settled_iso)]) == {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
        calls: list[str] = []

        def _fake_5d_5m(sym: str):
            calls.append(sym)
            return {settled_iso: [500.1, 498.4, 502.8]}

        mp.setattr(wc_md, "_fetch_yahoo_5d_5m_sessions", _fake_5d_5m)
        # Non-blocking dashboard read path (`allow_network=False`) makes 0 network calls on cold cache
        assert wc_md.fetch_intraday_session_sparklines([("SPY", settled_iso)], allow_network=False) == {}
        assert calls == []
        hit1 = wc_md.fetch_intraday_session_sparklines([("SPY", settled_iso)], allow_network=True)
        hit2 = wc_md.fetch_intraday_session_sparklines([("SPY", settled_iso)], allow_network=False)
        assert hit1 == {("SPY", settled_iso): [500.1, 498.4, 502.8]}
        assert hit2 == hit1
        assert calls == ["SPY"]
    wc_md.clear_intraday_session_cache()


def test_profile_tracked_market_tickers_api_normalization_and_disabled_rejection(api_client: TestClient):
    prof = api_client.get("/api/profile").json()
    ok = api_client.patch(
        "/api/profile",
        json={"tracked_market_tickers": " spy , qqq , SPY , ^irx ", "expected_version": prof["version"]},
    )
    assert ok.status_code == 200
    assert ok.json()["tracked_market_tickers"] == "SPY, QQQ, ^IRX"

    # Empty string rejected
    assert (
        api_client.patch(
            "/api/profile",
            json={"tracked_market_tickers": "   ", "expected_version": ok.json()["version"]},
        ).status_code
        == 400
    )

    # Unknown ticker rejected in Manual offline mode with HTTP 400
    dis = api_client.patch(
        "/api/profile",
        json={"market_poll_interval": "Manual", "expected_version": ok.json()["version"]},
    ).json()
    bad = api_client.patch(
        "/api/profile",
        json={"tracked_market_tickers": "ZZZZFAKE", "expected_version": dis["version"]},
    )
    assert bad.status_code == 400
    assert "ZZZZFAKE" in bad.json()["detail"]


def test_ledger_and_buckets_day_change_unrealized_and_by_portfolio(empty_db_path: Path):
    from ebenezer.finance.date_utils import get_latest_settled_trading_date

    ensure_market_data_seeded(db_path=empty_db_path)

    # Empty DB returns 0.0 deltas and empty primary by_portfolio
    empty_b = compute_portfolio_buckets(db_path=empty_db_path)
    assert empty_b["today_change_dollars"] == 0.0
    assert empty_b["today_change_pct"] == 0.0
    assert empty_b["total_unrealized_gain"] == 0.0
    assert empty_b["total_unrealized_gain_pct"] == 0.0
    assert PRIMARY_PORTFOLIO_ID in empty_b["by_portfolio"]

    # Deterministic last-2-bar prices for SPY and TLT aligned to latest settled NYSE trading session
    settled_dt = get_latest_settled_trading_date()
    prev_dt = get_latest_settled_trading_date(
        datetime.combine(settled_dt - timedelta(days=1), datetime.max.time(), tzinfo=timezone.utc)
    )
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            "DELETE FROM market_prices WHERE ticker IN ('SPY', 'TLT') AND price_date >= ?",
            (prev_dt.isoformat(),),
        )
        conn.executemany(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate) VALUES (?, ?, ?, ?, ?, 0.04)",
            [
                ("SPY", prev_dt.isoformat(), 100.0, 100.0, 100.0),
                ("SPY", settled_dt.isoformat(), 105.0, 105.0, 105.0),
                ("TLT", prev_dt.isoformat(), 50.0, 50.0, 50.0),
                ("TLT", settled_dt.isoformat(), 48.0, 48.0, 48.0),
            ],
        )

    sec = create_portfolio("Bond Bucket", db_path=empty_db_path)
    a_prim = create_account("Primary Taxable", "taxable", db_path=empty_db_path)
    a_sec = create_account("Secondary Roth", "roth", portfolio_id=sec["id"], db_path=empty_db_path)

    create_transaction(a_prim["id"], _rel_iso(-10), tx_type="opening_cash", amount=2000.0, db_path=empty_db_path)
    create_transaction(
        a_prim["id"],
        _rel_iso(-5),
        tx_type="buy",
        ticker="SPY",
        shares_delta=10.0,
        price_per_share=90.0,
        db_path=empty_db_path,
    )
    # Zero-basis shares_in in secondary Roth -> unrealized_gain_pct == 0.0 safely
    create_transaction(
        a_sec["id"],
        _rel_iso(-5),
        tx_type="shares_in",
        ticker="TLT",
        shares_delta=5.0,
        price_per_share=0.0,
        db_path=empty_db_path,
    )

    from datetime import time
    from ebenezer.finance.date_utils import NYSE_TZ, get_next_trading_day

    settled_post_close_utc = datetime.combine(settled_dt, time(20, 0), tzinfo=NYSE_TZ).astimezone(timezone.utc)
    ledgers = compute_account_ledgers(db_path=empty_db_path, now_utc=settled_post_close_utc)
    pos_by_sym = {p["ticker"]: p for p in ledgers["positions"]}
    assert pos_by_sym["SPY"]["prev_close"] == 100.0
    assert pos_by_sym["SPY"]["day_change_dollars"] == pytest.approx(50.0)
    assert pos_by_sym["SPY"]["day_change_pct"] == pytest.approx(5.0)
    assert pos_by_sym["SPY"]["unrealized_gain"] == pytest.approx(150.0)
    assert pos_by_sym["SPY"]["unrealized_gain_pct"] == pytest.approx((150.0 / 900.0) * 100.0, abs=0.02)

    assert pos_by_sym["TLT"]["prev_close"] == 50.0
    assert pos_by_sym["TLT"]["day_change_dollars"] == pytest.approx(-10.0)
    assert pos_by_sym["TLT"]["day_change_pct"] == pytest.approx(-4.0)
    assert pos_by_sym["TLT"]["unrealized_gain_pct"] == 0.0

    buckets = compute_portfolio_buckets(db_path=empty_db_path, now_utc=settled_post_close_utc)
    assert buckets["today_change_dollars"] == pytest.approx(40.0)
    assert buckets["total_unrealized_gain"] == pytest.approx(390.0)
    assert buckets["total_unrealized_gain_pct"] == pytest.approx((390.0 / 900.0) * 100.0, abs=0.02)
    # prev_inv_value = 10*100 + 1100 cash + 5*50 = 2350 -> 40 / 2350 * 100 = 1.70%
    assert buckets["today_change_pct"] == pytest.approx((40.0 / 2350.0) * 100.0, abs=0.02)

    bp_prim = buckets["by_portfolio"][PRIMARY_PORTFOLIO_ID]
    bp_sec = buckets["by_portfolio"][sec["id"]]
    assert bp_prim["today_change_dollars"] == pytest.approx(50.0)
    assert bp_prim["liquid_balance"] == pytest.approx(2150.0)
    assert bp_sec["today_change_dollars"] == pytest.approx(-10.0)
    assert bp_sec["liquid_balance"] == pytest.approx(240.0)
    assert bp_prim["today_change_dollars"] + bp_sec["today_change_dollars"] == pytest.approx(
        buckets["today_change_dollars"]
    )

    # During the next trading session's open hours, unrefreshed prior-session EOD suppresses day_change_dollars to None
    next_td = get_next_trading_day(settled_dt)
    open_midday_utc = datetime.combine(next_td, time(12, 0), tzinfo=NYSE_TZ).astimezone(timezone.utc)
    ledgers_prior = compute_account_ledgers(db_path=empty_db_path, now_utc=open_midday_utc)
    pos_prior = {p["ticker"]: p for p in ledgers_prior["positions"]}
    assert pos_prior["SPY"]["day_change_dollars"] is None and pos_prior["SPY"]["day_change_pct"] is None
    buckets_prior = compute_portfolio_buckets(db_path=empty_db_path, now_utc=open_midday_utc)
    assert buckets_prior["today_change_dollars"] is None and buckets_prior["today_change_pct"] is None


# ---------------------------------------------------------------------------
# 3. Overview Sankey Window & Filtered Register
# ---------------------------------------------------------------------------
def test_overview_sankey_window_and_validation(empty_db_path: Path):
    from ebenezer.main import app

    with TestClient(app) as client:
        # Empty DB returns 200 with empty categories & zeros
        empty_resp = client.get("/api/overview/sankey")
        assert empty_resp.status_code == 200
        sk_empty = empty_resp.json()
        assert sk_empty["sources"] == []
        assert sk_empty["categories"] == []
        assert sk_empty["taxes_paid"] == 0
        assert sk_empty["net_savings"] == 0
        assert sk_empty["principal_draw"] == 0

        chk = client.post("/api/accounts", json={"name": "Checking", "account_type": "checking"}).json()
        sav = client.post("/api/accounts", json={"name": "Savings", "account_type": "savings"}).json()

        # In-window vs out-of-window vs CapEx vs transfer
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-15),
                "tx_type": "cash_in",
                "payee": "Employer",
                "amount": 5000.0,
                "category": "salary",
            },
        )
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-10),
                "tx_type": "cash_out",
                "payee": "Supermarket",
                "amount": -400.0,
                "category": "groceries",
            },
        )
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-8),
                "tx_type": "cash_out",
                "payee": "IRS",
                "amount": -600.0,
                "category": "taxes",
            },
        )
        # Linked CapEx must be excluded from Sankey
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-6),
                "tx_type": "cash_out",
                "payee": "Roofing",
                "amount": -9000.0,
                "category": "capex",
            },
        )
        # Transfer must be excluded
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-5),
                "tx_type": "transfer",
                "payee": "Move to savings",
                "amount": -1000.0,
                "transfer_account_id": sav["id"],
            },
        )
        # Old out-of-window expense
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-400),
                "tx_type": "cash_out",
                "payee": "Old Flight",
                "amount": -1200.0,
                "category": "travel",
            },
        )

        win_resp = client.get(
            "/api/overview/sankey",
            params={"start_date": _rel_iso(-30), "end_date": _rel_iso(0)},
        )
        assert win_resp.status_code == 200
        sk = win_resp.json()
        assert [c["category_key"] for c in sk["categories"]] == ["groceries"]
        assert sk["categories"][0]["amount"] == pytest.approx(400.0)
        assert sk["taxes_paid"] == pytest.approx(600.0)
        assert sk["net_savings"] == pytest.approx(4000.0)
        assert sk["principal_draw"] == 0.0
        assert any(s["key"] == "earned_salary" and s["amount"] == pytest.approx(5000.0) for s in sk["sources"])

        # Future-dated transaction excluded on default window and included on explicit end_date
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(10),
                "tx_type": "cash_out",
                "payee": "Future Reservation",
                "amount": -250.0,
                "category": "dining",
            },
        )
        default_sk = client.get("/api/overview/sankey").json()
        assert all(c["category_key"] != "dining" for c in default_sk["categories"])

        future_sk = client.get(
            "/api/overview/sankey",
            params={"start_date": _rel_iso(-30), "end_date": _rel_iso(15)},
        ).json()
        dining_cat = next(c for c in future_sk["categories"] if c["category_key"] == "dining")
        assert dining_cat["amount"] == pytest.approx(250.0)

        # Invalid & reversed dates -> 400
        assert client.get("/api/overview/sankey", params={"start_date": "bad-date"}).status_code == 400
        assert (
            client.get(
                "/api/overview/sankey",
                params={"start_date": _rel_iso(0), "end_date": _rel_iso(-5)},
            ).status_code
            == 400
        )


def test_filtered_transactions_endpoint_and_list_transactions_compat(empty_db_path: Path):
    from ebenezer.main import app

    with TestClient(app) as client:
        chk = client.post("/api/accounts", json={"name": "Checking", "account_type": "checking"}).json()
        bro = client.post("/api/accounts", json={"name": "Brokerage", "account_type": "taxable"}).json()

        # Create standalone, split, trade, and superseded rows
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-20),
                "tx_type": "cash_out",
                "payee": "100% Organic_Market",
                "amount": -75.0,
                "category": "groceries",
                "memo": "weekly produce",
            },
        )
        client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-5),
                "tx_type": "cash_out",
                "payee": "Corner Combo",
                "amount": -110.0,
                "splits": [
                    {"amount": -70.0, "category": "groceries", "memo": "pantry"},
                    {"amount": -40.0, "category": "dining", "memo": "coffee bar"},
                ],
            },
        )
        client.post(
            "/api/transactions",
            json={
                "account_id": bro["id"],
                "posted_date": _rel_iso(-3),
                "tx_type": "buy",
                "payee": "Buy VTI",
                "ticker": "VTI",
                "shares_delta": 2.0,
                "price_per_share": 250.0,
            },
        )
        sup_tx = client.post(
            "/api/transactions",
            json={
                "account_id": chk["id"],
                "posted_date": _rel_iso(-2),
                "tx_type": "cash_out",
                "payee": "Pending Estimate",
                "amount": -22.0,
                "category": "dining",
            },
        ).json()
        with get_db_connection(db_path=empty_db_path, write=True) as conn:
            conn.execute(
                "UPDATE transactions SET reconcile_status = 'superseded' WHERE id = ?",
                (sup_tx["id"],),
            )

        # 1. Default excludes superseded and returns envelope
        all_active = client.get("/api/transactions").json()
        assert all_active["total_count"] == 3
        assert all_active["truncated"] is False
        assert all(t["id"] != sup_tx["id"] for t in all_active["transactions"])

        # 2. include_superseded=true includes superseded row
        with_sup = client.get("/api/transactions", params={"include_superseded": "true"}).json()
        assert with_sup["total_count"] == 4

        # 3. Category filter matches split leg
        dining = client.get("/api/transactions", params={"category": "dining"}).json()
        assert dining["total_count"] == 1
        assert dining["transactions"][0]["payee"] == "Corner Combo"

        # 4. Escaped LIKE search (`%` and `_` match literally, not as wildcards; matches split memo & ticker)
        pct_match = client.get("/api/transactions", params={"search": "100%"}).json()
        assert pct_match["total_count"] == 1
        assert pct_match["transactions"][0]["payee"] == "100% Organic_Market"

        under_nomatch = client.get("/api/transactions", params={"search": "Corner_Combo"}).json()
        assert under_nomatch["total_count"] == 0

        split_memo = client.get("/api/transactions", params={"search": "COFFEE"}).json()
        assert split_memo["total_count"] == 1
        assert split_memo["transactions"][0]["payee"] == "Corner Combo"

        ticker_search = client.get("/api/transactions", params={"account_id": bro["id"], "search": "vti"}).json()
        assert ticker_search["total_count"] == 1

        # 5. Date window + limit/truncation + offset boundaries + 400 bounds
        win = client.get(
            "/api/transactions",
            params={"start_date": _rel_iso(-10), "end_date": _rel_iso(0), "limit": 1},
        ).json()
        assert win["total_count"] == 2
        assert len(win["transactions"]) == 1
        assert win["truncated"] is True

        win_exact_end = client.get(
            "/api/transactions",
            params={"start_date": _rel_iso(-10), "end_date": _rel_iso(0), "offset": 1, "limit": 1},
        ).json()
        assert win_exact_end["total_count"] == 2
        assert len(win_exact_end["transactions"]) == 1
        assert win_exact_end["truncated"] is False
        assert win_exact_end["transactions"][0]["id"] != win["transactions"][0]["id"]

        win_past_end = client.get(
            "/api/transactions",
            params={"start_date": _rel_iso(-10), "end_date": _rel_iso(0), "offset": 5, "limit": 10},
        ).json()
        assert win_past_end["total_count"] == 2
        assert win_past_end["transactions"] == []
        assert win_past_end["truncated"] is False

        assert client.get("/api/transactions", params={"limit": 0}).status_code == 400
        assert client.get("/api/transactions", params={"limit": 5001}).status_code == 400
        assert client.get("/api/transactions", params={"offset": -1}).status_code == 400
        assert client.get("/api/transactions", params={"start_date": "bad"}).status_code == 400
        assert (
            client.get(
                "/api/transactions",
                params={"start_date": _rel_iso(0), "end_date": _rel_iso(-10)},
            ).status_code
            == 400
        )

        # 6. Direct Python `list_transactions` remains backward-compatible (returns list, no 5000 cap, includes superseded)
        py_list = list_transactions(limit=8000, db_path=empty_db_path)
        assert isinstance(py_list, list)
        assert len(py_list) == 4


# ---------------------------------------------------------------------------
# 4. M2b Portfolio Engine, Zoom Backtest, Multi-Portfolio & Nominal Projections
# ---------------------------------------------------------------------------
def _seed_latest_bar_flip_local(
    db_path: Path,
    *,
    ticker: str = "SPY",
    rule: str = "MA",
    target_partial_mma: bool = False,
) -> tuple[float, float]:
    """
    Mutates tail bars of `ticker` inside an isolated sandbox `market_prices` table so bar `n - 1`
    produces a deterministic `t + 1` signal change under `MA`, `SMA`, or partial `MMA`.
    """
    from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives

    ensure_market_data_seeded(db_path=db_path, extra_tickers=[ticker])
    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            """
            SELECT price_date, adj_close
            FROM market_prices
            WHERE ticker = ?
            ORDER BY price_date ASC
            """,
            (ticker,),
        ).fetchall()
    assert len(rows) >= 260

    recent_anchor = float(rows[-35]["adj_close"])
    with get_db_connection(db_path=db_path, write=True) as conn:
        for offset, r in enumerate(rows[-31:-1], start=1):
            p = round(recent_anchor * (1.0 + 0.004 * offset), 4)
            conn.execute(
                "UPDATE market_prices SET open_price=?, close_price=?, adj_close=? WHERE ticker=? AND price_date=?",
                (p, p, p, ticker, r["price_date"]),
            )
    peak_p = recent_anchor * (1.0 + 0.004 * 30)
    last_dt = rows[-1]["price_date"]
    if target_partial_mma and rule.upper() == "MMA":
        chosen = False
        for factor in (0.95, 0.92, 0.89, 0.86, 0.83, 0.80, 0.75):
            drop_p = round(peak_p * factor, 4)
            with get_db_connection(db_path=db_path, write=True) as conn:
                conn.execute(
                    "UPDATE market_prices SET open_price=?, close_price=?, adj_close=? WHERE ticker=? AND price_date=?",
                    (round(peak_p * 0.999, 4), drop_p, drop_p, ticker, last_dt),
                )
            probe = evaluate_portfolio_vs_alternatives(
                actual_weights={ticker: 1.0},
                trend_rule=rule,
                target_sleeves=[{"ticker": ticker, "target_weight_pct": 100.0, "trend_rule": rule}],
                db_path=db_path,
            )
            ls = float(probe["allocation_drift"]["rows"][0]["latest_signal"])
            if 0.0 < ls < 0.99:
                chosen = True
                break
        if not chosen:
            drop_p = round(peak_p * 0.50, 4)
            with get_db_connection(db_path=db_path, write=True) as conn:
                conn.execute(
                    "UPDATE market_prices SET open_price=?, close_price=?, adj_close=? WHERE ticker=? AND price_date=?",
                    (round(peak_p * 0.999, 4), drop_p, drop_p, ticker, last_dt),
                )
    else:
        drop_p = round(peak_p * 0.50, 4)
        with get_db_connection(db_path=db_path, write=True) as conn:
            conn.execute(
                "UPDATE market_prices SET open_price=?, close_price=?, adj_close=? WHERE ticker=? AND price_date=?",
                (round(peak_p * 0.999, 4), drop_p, drop_p, ticker, last_dt),
            )

    comp = evaluate_portfolio_vs_alternatives(
        actual_weights={ticker: 1.0},
        trend_rule=rule,
        target_sleeves=[{"ticker": ticker, "target_weight_pct": 100.0, "trend_rule": rule}],
        db_path=db_path,
    )
    row = comp["allocation_drift"]["rows"][0]
    return float(row["prev_signal"]), float(row["latest_signal"])


def test_trade_highlights_signal_transitions_ma_sma_mma_and_negative_controls(tmp_db_path: Path):
    from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives

    # 1. Negative controls: pure Buy & Hold (none / BIL / CASH) never trigger highlights
    bh_res = evaluate_portfolio_vs_alternatives(
        target_sleeves=[
            {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none"},
            {"ticker": "BIL", "target_weight_pct": 20.0, "trend_rule": "none"},
            {"ticker": "CASH", "target_weight_pct": 20.0, "trend_rule": "none"},
        ],
        actual_register_weights={"SPY": 0.50, "BIL": 0.20, "QQQ": 0.10, "CASH": 0.20},
        ticker_dollars={"SPY": 50000.0, "BIL": 20000.0, "QQQ": 10000.0, "CASH": 20000.0},
        liquid_net_worth=100000.0,
        db_path=tmp_db_path,
    )
    assert bh_res["trade_highlights"] == []
    for row in bh_res["allocation_drift"]["rows"]:
        for key in (
            "prev_signal",
            "prev_signal_pct",
            "latest_signal",
            "latest_signal_pct",
            "signal_changed_today",
            "delta_exposure_pct",
            "defensive_ticker",
        ):
            assert key in row
        assert row["signal_changed_today"] is False
        assert row["delta_exposure_pct"] == 0.0

    # 2. MA latest-bar exit mixed with steady BND none + unmapped QQQ + CASH reserve + defensive_ticker
    prev_ma, latest_ma = _seed_latest_bar_flip_local(tmp_db_path, ticker="SPY", rule="MA")
    assert prev_ma == pytest.approx(1.0)
    assert latest_ma == pytest.approx(0.0)

    ma_mix = evaluate_portfolio_vs_alternatives(
        target_sleeves=[
            {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "MA", "defensive_ticker": "SHY"},
            {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none", "defensive_ticker": "CASH"},
        ],
        actual_register_weights={"SPY": 0.50, "BND": 0.30, "QQQ": 0.10, "CASH": 0.10},
        ticker_dollars={"SPY": 50000.0, "BND": 30000.0, "QQQ": 10000.0, "CASH": 10000.0},
        liquid_net_worth=100000.0,
        db_path=tmp_db_path,
    )
    assert [h["ticker"] for h in ma_mix["trade_highlights"]] == ["SPY"]
    hl_spy = ma_mix["trade_highlights"][0]
    assert hl_spy["signal_changed_today"] is True
    assert hl_spy["prev_signal"] == pytest.approx(1.0)
    assert hl_spy["latest_signal"] == pytest.approx(0.0)
    assert hl_spy["delta_exposure_pct"] == pytest.approx(-100.0)
    assert hl_spy["delta_target_dollars"] == pytest.approx(-60000.0, abs=0.05)
    assert hl_spy["action"] == "SELL"
    assert hl_spy["defensive_ticker"] == "SHY"

    rows_by_sym = {r["ticker"]: r for r in ma_mix["allocation_drift"]["rows"]}
    assert set(rows_by_sym.keys()) == {"SPY", "SHY", "BND", "CASH", "QQQ"}
    assert rows_by_sym["SPY"]["signal_changed_today"] is True
    assert rows_by_sym["SPY"]["defensive_ticker"] == "SHY"
    assert rows_by_sym["BND"]["signal_changed_today"] is False
    assert rows_by_sym["CASH"]["signal_changed_today"] is False
    assert rows_by_sym["QQQ"]["signal_changed_today"] is False

    # 3. Multi-rule split on the same ticker (50% VTI MMA + 50% VTI none): never double-counts actual_dollars
    prev_vti, latest_vti = _seed_latest_bar_flip_local(tmp_db_path, ticker="VTI", rule="MMA")
    assert prev_vti == pytest.approx(1.0)
    assert latest_vti < 1.0
    split_res = evaluate_portfolio_vs_alternatives(
        target_sleeves=[
            {"ticker": "VTI", "target_weight_pct": 50.0, "trend_rule": "MMA", "defensive_ticker": "BIL"},
            {"ticker": "VTI", "target_weight_pct": 50.0, "trend_rule": "none", "defensive_ticker": "CASH"},
        ],
        actual_register_weights={"VTI": 1.0},
        ticker_dollars={"VTI": 100000.0},
        liquid_net_worth=100000.0,
        db_path=tmp_db_path,
    )
    vti_row = next(r for r in split_res["allocation_drift"]["rows"] if r["ticker"] == "VTI")
    assert vti_row["actual_dollars"] == pytest.approx(100000.0)
    assert vti_row["signal_changed_today"] is True
    expected_blended_sig = 0.5 * latest_vti + 0.5 * 1.0
    assert vti_row["latest_signal"] == pytest.approx(expected_blended_sig, abs=1e-3)
    assert len(split_res["trade_highlights"]) == 1
    assert split_res["trade_highlights"][0]["delta_exposure_pct"] == pytest.approx(
        round((expected_blended_sig - 1.0) * 100.0, 2), abs=0.1
    )

    # 4. SMA and partial MMA transitions
    prev_sma, latest_sma = _seed_latest_bar_flip_local(tmp_db_path, ticker="QQQ", rule="SMA")
    assert prev_sma == pytest.approx(1.0) and latest_sma < 1.0
    sma_res = evaluate_portfolio_vs_alternatives(
        target_sleeves=[{"ticker": "QQQ", "target_weight_pct": 100.0, "trend_rule": "SMA"}],
        db_path=tmp_db_path,
    )
    assert [h["ticker"] for h in sma_res["trade_highlights"]] == ["QQQ"]

    prev_part, latest_part = _seed_latest_bar_flip_local(
        tmp_db_path, ticker="IWN", rule="MMA", target_partial_mma=True
    )
    assert abs(latest_part - prev_part) > 1e-4
    part_res = evaluate_portfolio_vs_alternatives(
        target_sleeves=[{"ticker": "IWN", "target_weight_pct": 100.0, "trend_rule": "MMA"}],
        db_path=tmp_db_path,
    )
    assert len(part_res["trade_highlights"]) == 1
    assert part_res["trade_highlights"][0]["signal_changed_today"] is True
    if 0.0 < latest_part < 1.0:
        assert -100.0 < float(part_res["trade_highlights"][0]["delta_exposure_pct"]) < 0.0


def test_portfolio_backtest_window_high_res_curves_core_parity_and_errors(
    api_client: TestClient, tmp_db_path: Path
):
    import numpy as np
    from ebenezer.finance.core import (
        calculate_annualized_volatility,
        calculate_cagr,
        calculate_max_drawdown,
        calculate_sharpe_ratio,
        calculate_sortino_ratio,
        calculate_time_in_market,
    )
    from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives

    # 1. evaluate_portfolio_vs_alternatives keeps base-100.0 equity_curve & emits high-res exposure_curve / growth_of_10000
    eval_res = evaluate_portfolio_vs_alternatives(
        target_sleeves=[{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "MMA"}],
        db_path=tmp_db_path,
    )
    tgt_p = eval_res["portfolios"][0]
    assert len(tgt_p["sampled_dates"]) >= 400
    assert tgt_p["equity_curve"][0] == pytest.approx(100.0, abs=0.01)
    assert tgt_p["growth_of_10000"][0] == pytest.approx(10000.0, abs=0.01)
    assert len(tgt_p["exposure_curve"]) == len(tgt_p["sampled_dates"])
    assert all(0.0 <= e <= 100.0 for e in tgt_p["exposure_curve"])

    # 2. Full-window GET /api/portfolio/backtest
    r_full = api_client.get("/api/portfolio/backtest", params={"portfolio_id": PRIMARY_PORTFOLIO_ID})
    assert r_full.status_code == 200
    assert r_full.headers.get("cache-control") == "no-store"
    full_data = r_full.json()
    all_dates = full_data["dates"]
    assert len(all_dates) >= 500
    s0 = full_data["series"][0]
    assert s0["is_target"] is True
    assert s0["growth_of_10000"][0] == pytest.approx(10000.0, abs=0.01)
    assert s0["drawdown_pct"][0] == pytest.approx(0.0, abs=0.01)
    assert len(s0["growth_of_10000"]) == len(s0["drawdown_pct"]) == len(s0["exposure_pct"]) == len(all_dates)

    # Exposure-weighted time_in_market strictly differs from binary (>0) on partial MMA windows
    exp_arr_full = np.asarray(s0["exposure_pct"], dtype=float) / 100.0
    assert s0["metrics"]["time_in_market"] == pytest.approx(calculate_time_in_market(exp_arr_full), abs=0.1)
    if np.any((exp_arr_full > 0.05) & (exp_arr_full < 0.95)):
        binary_tim = float(np.mean(exp_arr_full > 0.0)) * 100.0
        assert abs(s0["metrics"]["time_in_market"] - binary_tim) > 0.5

    # 3. Sub-windows (3Y and narrow 45-bar slice) rebase cleanly and match core.py on calendar days
    for lookback in (756, 45):
        s_dt = all_dates[max(0, len(all_dates) - lookback)]
        e_dt = all_dates[-1]
        r_win = api_client.get(
            "/api/portfolio/backtest",
            params={"portfolio_id": PRIMARY_PORTFOLIO_ID, "start": s_dt, "end": e_dt},
        )
        assert r_win.status_code == 200
        w_data = r_win.json()
        assert w_data["dates"][0] >= s_dt
        assert w_data["dates"][-1] <= e_dt
        assert len(w_data["dates"]) >= 30

        w_tgt = w_data["series"][0]
        eq = np.asarray(w_tgt["growth_of_10000"], dtype=float)
        dd = np.asarray(w_tgt["drawdown_pct"], dtype=float)
        exp_frac = np.asarray(w_tgt["exposure_pct"], dtype=float) / 100.0
        assert eq[0] == pytest.approx(10000.0, abs=0.01)
        assert dd[0] == pytest.approx(0.0, abs=0.01)

        cal_years = (
            date.fromisoformat(w_data["dates"][-1]) - date.fromisoformat(w_data["dates"][0])
        ).days / 365.25
        assert w_tgt["metrics"]["cagr"] == pytest.approx(
            calculate_cagr(float(eq[-1]), float(eq[0]), cal_years) * 100.0, abs=0.15
        )
        assert w_tgt["metrics"]["volatility_sigma"] == pytest.approx(
            calculate_annualized_volatility(eq, 252), abs=0.15
        )
        assert w_tgt["metrics"]["max_drawdown"] == pytest.approx(
            calculate_max_drawdown(eq) * 100.0, abs=0.15
        )
        assert w_tgt["metrics"]["time_in_market"] == pytest.approx(
            calculate_time_in_market(exp_frac), abs=0.15
        )
        # Verify Sharpe/Sortino finiteness & exact target-zero Sortino oracle against core.py helpers
        simple_rets = np.diff(eq) / eq[:-1]
        assert math.isfinite(calculate_sharpe_ratio(simple_rets, 0.0, 252))
        downside_diff = np.minimum(simple_rets, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside_diff * downside_diff)))
        expected_sortino = (
            0.0
            if math.isclose(downside_dev, 0.0, abs_tol=1e-12)
            else float((np.mean(simple_rets) / downside_dev) * math.sqrt(252))
        )
        computed_sortino = calculate_sortino_ratio(simple_rets, 0.0, 252)
        assert math.isfinite(computed_sortino)
        assert computed_sortino == pytest.approx(expected_sortino, rel=1e-9, abs=1e-9)
        assert math.isfinite(float(w_tgt["metrics"]["sortino_ratio"]))

    # 4. Secondary portfolio isolation
    sec = api_client.post("/api/portfolios", json={"name": "Bond Sleeve"}).json()
    api_client.put(
        f"/api/portfolios/{sec['id']}/strategy",
        json={"sleeves": [{"ticker": "TLT", "target_weight_pct": 100.0, "trend_rule": "none"}]},
    )
    r_sec = api_client.get("/api/portfolio/backtest", params={"portfolio_id": sec["id"]})
    assert r_sec.status_code == 200
    assert r_sec.json()["series"][0]["metrics"]["cagr"] != s0["metrics"]["cagr"]

    # 5. Error handling: 404 unknown portfolio, 400 invalid/reversed/<30 bar window
    assert api_client.get("/api/portfolio/backtest", params={"portfolio_id": "missing_pid"}).status_code == 404
    assert api_client.get("/api/portfolio/backtest", params={"start": "not-a-date"}).status_code == 400
    assert (
        api_client.get(
            "/api/portfolio/backtest",
            params={"start": all_dates[-1], "end": all_dates[-60]},
        ).status_code
        == 400
    )
    assert (
        api_client.get(
            "/api/portfolio/backtest",
            params={"start": all_dates[-10], "end": all_dates[-1]},
        ).status_code
        == 400
    )


def test_dashboard_and_snapshot_multi_portfolio_comparison_and_market_strip(
    empty_db_path: Path, sample_loader, tmp_path: Path
):
    from ebenezer.main import app
    from ebenezer.snapshot_sync import export_dashboard_snapshot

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

    with TestClient(app) as client:
        # 1. Empty DB baseline: 5 default tickers in market_strip, $0 primary portfolio, empty highlights
        dash_empty = client.get("/api/dashboard").json()
        assert set(dash_empty["widgets"].keys()) == expected_widgets
        assert [row["ticker"] for row in dash_empty["market_strip"]] == ["DIA", "SPY", "QQQ", "^IRX", "^TNX"]
        assert len(dash_empty["portfolios_comparison"]) == 1
        assert dash_empty["portfolios_comparison"][0]["liquid_balance"] == 0.0
        assert dash_empty["widgets"]["portfolio_vs_alternatives"]["trade_highlights"] == []
        assert len(dash_empty["widgets"]["portfolio_vs_alternatives"]["tracked_portfolios"]) == 1

        # 2. Load demo, create secondary portfolio (initially empty -> actual_register_weights == {}),
        #    verify no fabricated 100% actual weights, then assign Roth IRA and custom strategy
        sample_loader("demo")
        sec = client.post("/api/portfolios", json={"name": "Income Sleeve"}).json()
        sec_id = sec["id"]
        assert (
            client.put(
                f"/api/portfolios/{sec_id}/strategy",
                json={
                    "sleeves": [
                        {"ticker": "SPY", "target_weight_pct": 70.0, "trend_rule": "MMA"},
                        {"ticker": "TLT", "target_weight_pct": 30.0, "trend_rule": "none"},
                    ]
                },
            ).status_code
            == 200
        )

        dash_empty_sec = client.get("/api/dashboard").json()
        sec_drift_rows = dash_empty_sec["portfolios_data"][sec_id]["allocation_drift"]["rows"]
        assert all(float(r["actual_dollars"]) == 0.0 for r in sec_drift_rows)

        accts = client.get("/api/accounts").json()
        roth = next(a for a in accts if a["account_type"] == "roth")
        assert (
            client.patch(
                f"/api/accounts/{roth['id']}",
                json={"portfolio_id": sec_id, "expected_version": roth["version"]},
            ).status_code
            == 200
        )

        prof = client.get("/api/profile").json()
        assert (
            client.patch(
                "/api/profile",
                json={"tracked_market_tickers": "SPY, IWM, ^TNX", "expected_version": prof["version"]},
            ).status_code
            == 200
        )

        dash = client.get("/api/dashboard").json()
        assert set(dash["widgets"].keys()) == expected_widgets
        assert [row["ticker"] for row in dash["market_strip"]] == ["SPY", "IWM", "^TNX"]
        from ebenezer.finance.date_utils import get_nyse_display_session_info

        disp_now = get_nyse_display_session_info()
        strip_is_stale = bool(dash["market_price_freshness"]["is_stale"])
        strip_intraday_active = bool(dash["market_price_freshness"].get("intraday_active"))
        for item in dash["market_strip"]:
            assert item["is_yield_index"] is item["ticker"].startswith("^")
            if disp_now["is_open_or_settling"] and not strip_intraday_active:
                assert item["sparkline_source"] == "none"
                assert item["sparkline_closes"] == []
                assert item["change_dollars"] is None
                assert item["change_pct"] is None
            else:
                assert item["sparkline_source"] in ("eod_ohlc", "intraday_open_last", "intraday_5m")
                if item["sparkline_source"] == "eod_ohlc":
                    assert item["sparkline_closes"] == [
                        item["prev_close"],
                        item["open_price"],
                        item["last_price"],
                    ]
                if strip_is_stale:
                    assert item["change_dollars"] is None
                    assert item["change_pct"] is None
                else:
                    assert float(item["change_dollars"]) == pytest.approx(
                        float(item["last_price"]) - float(item["prev_close"]), abs=1e-4
                    )

        gt_buckets = compute_portfolio_buckets(db_path=empty_db_path)
        by_port = gt_buckets["by_portfolio"]
        expected_pids = set(by_port.keys())
        assert PRIMARY_PORTFOLIO_ID in expected_pids and sec_id in expected_pids
        assert len(expected_pids) == 3
        comp_by_id = {p["id"]: p for p in dash["portfolios_comparison"]}
        tracked_by_id = {
            p["id"]: p for p in dash["widgets"]["portfolio_vs_alternatives"]["tracked_portfolios"]
        }
        assert set(comp_by_id.keys()) == expected_pids
        assert set(tracked_by_id.keys()) == expected_pids
        assert set(dash["portfolios_data"].keys()) == expected_pids

        for pid in expected_pids:
            assert comp_by_id[pid]["liquid_balance"] == pytest.approx(by_port[pid]["liquid_balance"], abs=0.02)
            if by_port[pid]["today_change_dollars"] is None:
                assert comp_by_id[pid]["today_change_dollars"] is None
            else:
                assert comp_by_id[pid]["today_change_dollars"] == pytest.approx(
                    by_port[pid]["today_change_dollars"], abs=0.02
                )
            assert comp_by_id[pid]["total_unrealized_gain"] == pytest.approx(
                by_port[pid]["total_unrealized_gain"], abs=0.02
            )

        sum_liq = sum(p["liquid_balance"] for p in dash["portfolios_comparison"])
        expected_inv_liq = float(gt_buckets["trad_bal"] + gt_buckets["roth_bal"] + gt_buckets["taxable_bal"])
        assert sum_liq == pytest.approx(expected_inv_liq, abs=0.05)
        if gt_buckets["today_change_dollars"] is None:
            assert all(
                p["today_change_dollars"] in (None, 0.0)
                for p in dash["portfolios_comparison"]
            )
        else:
            sum_day = sum(float(p["today_change_dollars"] or 0.0) for p in dash["portfolios_comparison"])
            assert sum_day == pytest.approx(float(gt_buckets["today_change_dollars"]), abs=0.05)

        snap_file = tmp_path / "m2b_snapshot.json"
        export_dashboard_snapshot(db_path=empty_db_path, snapshot_path=snap_file)
        saved_snap = json.loads(snap_file.read_text(encoding="utf-8"))
        assert set(saved_snap["widgets"].keys()) == expected_widgets
        assert [r["ticker"] for r in saved_snap["market_strip"]] == ["SPY", "IWM", "^TNX"]
        assert set(saved_snap["portfolios_data"].keys()) == expected_pids


def test_decumulation_nominal_projections_inflation_scaling_and_zero_boundary(
    empty_db_path: Path, sample_loader
):
    from ebenezer.config import CALC_DEFAULT_INFLATION_RATE, DecumulationKeys
    from ebenezer.finance.decumulation import simulate_retirement_decumulation

    # 1. Stage 1 unretired (cone_years[0] > base_year) and Stage 3 retired at inflation_rate = 0.03
    for fixture_name in ("young_accumulator", "early_retiree"):
        sample_loader(fixture_name)
        prof = {**get_user_profile(db_path=empty_db_path), DecumulationKeys.INFLATION_RATE: 0.03}
        buckets = compute_portfolio_buckets(db_path=empty_db_path)
        res = simulate_retirement_decumulation(
            profile=prof,
            buckets=buckets,
            base_annual_spend=60000.0,
            capex_schedule=[],
            real_return=0.05,
            volatility=0.12,
            mc_runs=40,
        )
        assert res[DecumulationKeys.INFLATION_RATE] == pytest.approx(0.03)
        real_traj = res[DecumulationKeys.TRAJECTORY]
        nom_traj = res["nominal_trajectory"]
        assert len(nom_traj) == len(real_traj) and len(real_traj) >= 5
        base_year = int(real_traj[0][DecumulationKeys.YEAR])

        # t = 0 exact parity, t = 5 compounding, and unscaled non-dollar fields
        for idx, (r_row, n_row) in enumerate(zip(real_traj, nom_traj)):
            yr = int(r_row[DecumulationKeys.YEAR])
            factor = 1.03 ** max(0, yr - base_year)
            for non_dollar in (
                DecumulationKeys.YEAR,
                DecumulationKeys.AGE,
                DecumulationKeys.SPOUSE_AGE,
                DecumulationKeys.DEPLETED,
                DecumulationKeys.IRMAA_TIER,
                DecumulationKeys.MARGINAL_RATE,
            ):
                assert n_row[non_dollar] == r_row[non_dollar]
            for dollar_key in (
                DecumulationKeys.TRAD_BAL,
                DecumulationKeys.ROTH_BAL,
                DecumulationKeys.TAXABLE_BAL,
                DecumulationKeys.TOTAL_BAL,
                DecumulationKeys.TARGET_SPEND,
                DecumulationKeys.TOTAL_TAX,
            ):
                assert n_row[dollar_key] == pytest.approx(float(r_row[dollar_key]) * factor, abs=0.05)

        real_cone = res[DecumulationKeys.RETIREMENT_WEALTH_CONE]
        nom_cone = res["nominal_retirement_wealth_cone"]
        cone_years = real_cone[DecumulationKeys.YEARS]
        if fixture_name == "young_accumulator":
            assert cone_years[0] > base_year
        for idx, cyr in enumerate(cone_years):
            cfac = 1.03 ** max(0, int(cyr) - base_year)
            for b_key in (DecumulationKeys.P10, DecumulationKeys.P50, DecumulationKeys.P90):
                assert nom_cone[b_key][idx] == pytest.approx(float(real_cone[b_key][idx]) * cfac, abs=0.1)
        assert nom_cone[DecumulationKeys.SURVIVAL_RATE_PCT] == real_cone[DecumulationKeys.SURVIVAL_RATE_PCT]
        assert nom_cone[DecumulationKeys.MEDIAN_TERMINAL_WEALTH] == pytest.approx(nom_cone[DecumulationKeys.P50][-1], abs=0.02)

        # Summary & SORR nominal payloads
        last_fac = 1.03 ** max(0, int(real_traj[-1][DecumulationKeys.YEAR]) - base_year)
        assert res["nominal_summary"][DecumulationKeys.TERMINAL_WEALTH_OPTIMAL] == pytest.approx(
            float(res[DecumulationKeys.SUMMARY][DecumulationKeys.TERMINAL_WEALTH_OPTIMAL]) * last_fac,
            abs=0.1,
        )
        assert res["nominal_summary"][DecumulationKeys.SOLVENCY_PASSED] == res[DecumulationKeys.SUMMARY][DecumulationKeys.SOLVENCY_PASSED]
        real_sorr = res["sorr_scenarios"]["scenarios"][0]
        nom_sorr = res["nominal_sorr_scenarios"]["scenarios"][0]
        s_fac_0 = 1.03 ** max(0, int(real_sorr["years"][0]) - base_year)
        assert nom_sorr["p50"][0] == pytest.approx(float(real_sorr["p50"][0]) * s_fac_0, abs=0.1)
        assert nom_sorr["survival_rate_pct"] == real_sorr["survival_rate_pct"]

    # 2. Boundary: 0.0 inflation, negative inflation clamped to 0.0 (matching DP solver), and None fallback
    sample_loader("early_retiree")
    buckets_er = compute_portfolio_buckets(db_path=empty_db_path)
    base_prof = get_user_profile(db_path=empty_db_path)

    res_zero = simulate_retirement_decumulation(
        profile={**base_prof, DecumulationKeys.INFLATION_RATE: 0.0},
        buckets=buckets_er,
        base_annual_spend=60000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.12,
        mc_runs=30,
    )
    assert res_zero[DecumulationKeys.INFLATION_RATE] == 0.0
    for r_row, n_row in zip(res_zero[DecumulationKeys.TRAJECTORY], res_zero["nominal_trajectory"]):
        assert n_row[DecumulationKeys.TOTAL_BAL] == pytest.approx(r_row[DecumulationKeys.TOTAL_BAL], abs=0.01)

    res_neg = simulate_retirement_decumulation(
        profile={**base_prof, DecumulationKeys.INFLATION_RATE: -0.02},
        buckets=buckets_er,
        base_annual_spend=60000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.12,
        mc_runs=30,
    )
    assert res_neg[DecumulationKeys.INFLATION_RATE] == 0.0
    for r_row, n_row in zip(res_neg[DecumulationKeys.TRAJECTORY], res_neg["nominal_trajectory"]):
        assert n_row[DecumulationKeys.TOTAL_BAL] == pytest.approx(r_row[DecumulationKeys.TOTAL_BAL], abs=0.01)

    res_none = simulate_retirement_decumulation(
        profile={**base_prof, DecumulationKeys.INFLATION_RATE: None},
        buckets=buckets_er,
        base_annual_spend=60000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.12,
        mc_runs=30,
    )
    assert res_none[DecumulationKeys.INFLATION_RATE] == pytest.approx(CALC_DEFAULT_INFLATION_RATE)


def test_multi_portfolio_unsaved_sleeves_retirement_badge_and_cones_consistent(empty_db_path: Path):
    """
    Regression test for multi-portfolio dashboard assembly when Primary Portfolio has no saved
    `portfolio_sleeves` and holds different assets (100% BND) from a secondary portfolio (100% QQQ).
    Household `decumulation`, `lifecycle`, and `monte_carlo_cones` must stay mutually consistent
    with household holdings (QQQ + BND), while `portfolio_vs_alternatives` and `portfolios_data`
    remain scoped per portfolio.
    """
    from ebenezer.finance.portfolio_engine import (
        build_allocation_drift_table,
        evaluate_retirement_return_basis,
    )
    from ebenezer.snapshot_sync import build_complete_dashboard_payload

    ensure_market_data_seeded(db_path=empty_db_path)
    today = date.today()
    birth_60 = date(today.year - 60, today.month, min(today.day, 28)).isoformat()
    prof = get_user_profile(db_path=empty_db_path)
    update_user_profile(
        {
            "filing_status": "single",
            "has_partner": False,
            "birth_year": today.year - 60,
            "retirement_age": 58,
            "is_retired": True,
            "retirement_return_basis": "auto",
            "expected_version": prof["version"],
        },
        db_path=empty_db_path,
    )
    assert list_portfolio_sleeves(PRIMARY_PORTFOLIO_ID, db_path=empty_db_path) == []

    sec = create_portfolio("QQQ Growth", db_path=empty_db_path)
    a_prim = create_account("Primary Bond IRA", "traditional", portfolio_id=PRIMARY_PORTFOLIO_ID, db_path=empty_db_path)
    a_sec = create_account("Secondary QQQ Roth", "roth", portfolio_id=sec["id"], db_path=empty_db_path)

    create_transaction(
        a_prim["id"],
        _rel_iso(-30),
        tx_type="shares_in",
        ticker="BND",
        shares_delta=5000.0,
        price_per_share=70.0,
        db_path=empty_db_path,
    )
    create_transaction(
        a_sec["id"],
        _rel_iso(-30),
        tx_type="shares_in",
        ticker="QQQ",
        shares_delta=1000.0,
        price_per_share=450.0,
        db_path=empty_db_path,
    )

    dash = build_complete_dashboard_payload(db_path=empty_db_path)

    dec_badge = dash["widgets"]["decumulation_tax_projection"]["sample_basis_badge"]
    assert {s["ticker"] for s in dec_badge["sleeves"]} == {"QQQ", "BND"}
    assert dec_badge["allocation"]["stock_pct"] > 0.0
    assert dec_badge["allocation"]["bond_pct"] > 0.0

    gt_hh_basis = evaluate_retirement_return_basis(
        retirement_return_basis="target_strategy",
        effectively_retired=True,
        target_sleeves=dec_badge["sleeves"],
        db_path=empty_db_path,
    )
    assert dec_badge["effective_projection_cagr_pct"] == pytest.approx(gt_hh_basis["effective_projection_cagr_pct"])
    assert dec_badge["historical_volatility_sigma_pct"] == pytest.approx(
        gt_hh_basis["historical_volatility_sigma_pct"]
    )

    mc_widget = dash["widgets"]["monte_carlo_cones"]
    mc_badge = mc_widget["sample_basis_badge"]
    assert mc_badge["allocation"]["stock_pct"] == pytest.approx(dec_badge["allocation"]["stock_pct"])
    assert mc_badge["effective_projection_cagr_pct"] == pytest.approx(dec_badge["effective_projection_cagr_pct"])
    assert mc_badge["historical_volatility_sigma_pct"] == pytest.approx(
        dec_badge["historical_volatility_sigma_pct"]
    )

    lc_widget = dash["widgets"]["lifecycle_telemetry"]
    assert lc_widget["sample_basis_badge"]["effective_projection_cagr_pct"] == pytest.approx(
        dec_badge["effective_projection_cagr_pct"]
    )
    assert lc_widget["accumulation_basis_badge"]["effective_projection_cagr_pct"] == pytest.approx(
        mc_badge["effective_projection_cagr_pct"]
    )

    pva = dash["widgets"]["portfolio_vs_alternatives"]
    assert [s["ticker"] for s in pva["target_sleeves"]] == ["BND"]
    assert pva["sample_basis_badge"]["allocation"]["stock_pct"] == 0.0
    assert pva["sample_basis_badge"]["allocation"]["bond_pct"] == 100.0
    assert dec_badge["effective_projection_cagr_pct"] != pva["sample_basis_badge"]["effective_projection_cagr_pct"]
    assert [r["ticker"] for r in pva["allocation_drift"]["rows"]] == ["BND"]
    assert [s["ticker"] for s in dash["portfolios_data"][PRIMARY_PORTFOLIO_ID]["target_sleeves"]] == ["BND"]
    assert [s["ticker"] for s in dash["portfolios_data"][sec["id"]]["target_sleeves"]] == ["QQQ"]

    # Verify build_allocation_drift_table handles both 0..1 fractions and 0..100 percentages when ticker_dollars={}
    drift_pct = build_allocation_drift_table(
        sleeves=[{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        latest_signals={("SPY", "none"): 1.0},
        rule_details_map={("SPY", "none"): "Buy & Hold"},
        actual_register_weights={"SPY": 65.51, "CASH": 34.49},
        ticker_dollars={},
        liquid_net_worth=100000.0,
        is_user_defined=True,
    )
    rows_pct = {r["ticker"]: r for r in drift_pct["rows"]}
    assert rows_pct["SPY"]["actual_weight_pct"] == pytest.approx(65.51, abs=0.01)
    assert rows_pct["CASH"]["actual_weight_pct"] == pytest.approx(34.49, abs=0.01)


def test_explicit_cash_target_sleeve_preserves_actual_cash_and_drift(empty_db_path: Path):
    """
    Regression test ensuring an explicit `"CASH"` target sleeve (e.g., 80% SPY / 20% CASH or 100% CASH)
    retains actual cash dollars, actual weight %, and exact drift % across:
      1. `build_allocation_drift_table` with `ticker_dollars={}` and `0..100` `actual_register_weights`,
      2. `build_allocation_drift_table` with `ticker_dollars={}` and `0..1` `actual_register_weights`,
      3. `build_allocation_drift_table` with explicit `ticker_dollars` (including 100% CASH & 80% SPY / 20% BIL controls),
      4. Live SQLite `compute_portfolio_buckets` + `evaluate_all_portfolios` with `$50,000` uninvested cash.
    """
    from ebenezer.finance.portfolio_engine import (
        build_allocation_drift_table,
        evaluate_all_portfolios,
    )

    sleeves_80_20 = [
        {"ticker": "SPY", "target_weight_pct": 80.0, "trend_rule": "none"},
        {"ticker": "CASH", "target_weight_pct": 20.0, "trend_rule": "none"},
    ]
    sleeves_100_cash = [
        {"ticker": "CASH", "target_weight_pct": 100.0, "trend_rule": "none"},
    ]

    # 1. 80% SPY / 20% CASH with ticker_dollars={} and 0..100 actual_register_weights
    drift_100 = build_allocation_drift_table(
        sleeves=sleeves_80_20,
        latest_signals={("SPY", "none"): 1.0},
        rule_details_map={("SPY", "none"): "Always Invested"},
        actual_register_weights={"CASH": 34.49, "SPY": 65.51},
        ticker_dollars={},
        liquid_net_worth=100000.0,
        is_user_defined=True,
    )
    assert len(drift_100["rows"]) == 2
    rows_100 = {r["ticker"]: r for r in drift_100["rows"]}
    assert rows_100["CASH"]["is_cash_reserve"] is True
    assert rows_100["CASH"]["target_weight_pct"] == pytest.approx(20.0)
    assert rows_100["CASH"]["signal_adjusted_weight_pct"] == pytest.approx(20.0)
    assert rows_100["CASH"]["actual_weight_pct"] == pytest.approx(34.49)
    assert rows_100["CASH"]["actual_dollars"] == pytest.approx(34490.0)
    assert rows_100["CASH"]["drift_pct"] == pytest.approx(14.49)
    assert rows_100["CASH"]["drift_dollars"] == pytest.approx(14490.0)
    assert rows_100["SPY"]["actual_weight_pct"] == pytest.approx(65.51)
    assert rows_100["SPY"]["drift_pct"] == pytest.approx(-14.49)

    # 2. 80% SPY / 20% CASH with ticker_dollars={} and 0..1 fractional actual_register_weights
    drift_frac = build_allocation_drift_table(
        sleeves=sleeves_80_20,
        latest_signals={("SPY", "none"): 1.0},
        rule_details_map={},
        actual_register_weights={"CASH": 0.35, "SPY": 0.65},
        ticker_dollars={},
        liquid_net_worth=100000.0,
        is_user_defined=True,
    )
    rows_frac = {r["ticker"]: r for r in drift_frac["rows"]}
    assert rows_frac["CASH"]["actual_weight_pct"] == pytest.approx(35.0)
    assert rows_frac["CASH"]["actual_dollars"] == pytest.approx(35000.0)
    assert rows_frac["CASH"]["drift_pct"] == pytest.approx(15.0)

    # 3. 100% CASH target with both ticker_dollars={} and live ticker_dollars (no double-counting into unmapped)
    drift_only_cash = build_allocation_drift_table(
        sleeves=sleeves_100_cash,
        latest_signals={},
        rule_details_map={},
        actual_register_weights={"CASH": 34.49, "SPY": 65.51},
        ticker_dollars={},
        liquid_net_worth=100000.0,
        is_user_defined=True,
    )
    assert len(drift_only_cash["rows"]) == 2
    rows_only_cash = {r["ticker"]: r for r in drift_only_cash["rows"]}
    assert rows_only_cash["CASH"]["is_cash_reserve"] is True
    assert rows_only_cash["CASH"]["target_weight_pct"] == pytest.approx(100.0)
    assert rows_only_cash["CASH"]["actual_weight_pct"] == pytest.approx(34.49)
    assert rows_only_cash["CASH"]["actual_dollars"] == pytest.approx(34490.0)
    assert rows_only_cash["CASH"]["drift_pct"] == pytest.approx(-65.51)
    assert rows_only_cash["SPY"]["is_unmapped_holding"] is True
    assert rows_only_cash["SPY"]["actual_weight_pct"] == pytest.approx(65.51)
    assert sum(r["actual_weight_pct"] for r in drift_only_cash["rows"]) == pytest.approx(100.0)

    drift_100_cash_live = build_allocation_drift_table(
        sleeves=sleeves_100_cash,
        latest_signals={},
        rule_details_map={},
        actual_register_weights={"CASH": 100.0},
        ticker_dollars={"CASH": 50000.0},
        liquid_net_worth=50000.0,
        is_user_defined=True,
    )
    assert len(drift_100_cash_live["rows"]) == 1
    assert drift_100_cash_live["rows"][0]["ticker"] == "CASH"
    assert drift_100_cash_live["rows"][0]["actual_dollars"] == pytest.approx(50000.0)
    assert drift_100_cash_live["rows"][0]["actual_weight_pct"] == pytest.approx(100.0)
    assert drift_100_cash_live["rows"][0]["drift_pct"] == pytest.approx(0.0)

    # Control: 80% SPY / 20% BIL with separate register CASH (no double-counting)
    drift_bil = build_allocation_drift_table(
        sleeves=[
            {"ticker": "SPY", "target_weight_pct": 80.0, "trend_rule": "none"},
            {"ticker": "BIL", "target_weight_pct": 20.0, "trend_rule": "none"},
        ],
        latest_signals={("SPY", "none"): 1.0, ("BIL", "none"): 1.0},
        rule_details_map={},
        actual_register_weights={"SPY": 70.0, "BIL": 20.0, "CASH": 10.0},
        ticker_dollars={"SPY": 70000.0, "BIL": 20000.0, "CASH": 10000.0},
        liquid_net_worth=100000.0,
        is_user_defined=True,
    )
    rows_bil = {r["ticker"]: r for r in drift_bil["rows"]}
    assert set(rows_bil.keys()) == {"SPY", "BIL", "CASH"}
    assert rows_bil["BIL"]["is_cash_reserve"] is False
    assert rows_bil["BIL"]["actual_dollars"] == pytest.approx(20000.0)
    assert rows_bil["CASH"]["is_cash_reserve"] is True
    assert rows_bil["CASH"]["target_weight_pct"] == pytest.approx(0.0)
    assert rows_bil["CASH"]["actual_dollars"] == pytest.approx(10000.0)
    assert rows_bil["CASH"]["actual_weight_pct"] == pytest.approx(10.0)
    assert sum(r["actual_weight_pct"] for r in drift_bil["rows"]) == pytest.approx(100.0)

    # 4. Live SQLite compute_portfolio_buckets + evaluate_all_portfolios with $50,000 uninvested cash + SPY
    ensure_market_data_seeded(db_path=empty_db_path)
    acct = create_account("Cash & SPY Taxable", "taxable", portfolio_id=PRIMARY_PORTFOLIO_ID, db_path=empty_db_path)
    create_transaction(acct["id"], _rel_iso(-30), tx_type="opening_cash", amount=50000.0, db_path=empty_db_path)
    create_transaction(
        acct["id"],
        _rel_iso(-30),
        tx_type="shares_in",
        ticker="SPY",
        shares_delta=100.0,
        price_per_share=500.0,
        db_path=empty_db_path,
    )
    replace_portfolio_sleeves(sleeves_80_20, portfolio_id=PRIMARY_PORTFOLIO_ID, db_path=empty_db_path)

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    bp = buckets["by_portfolio"][PRIMARY_PORTFOLIO_ID]
    assert bp["cash_bal"] == pytest.approx(50000.0)
    assert bp["ticker_dollars"]["CASH"] == pytest.approx(50000.0)

    eval_all = evaluate_all_portfolios(
        portfolios=list_portfolios(db_path=empty_db_path),
        buckets=buckets,
        db_path=empty_db_path,
    )
    prim_drift = eval_all["primary_evaluation"]["allocation_drift"]
    prim_rows = {r["ticker"]: r for r in prim_drift["rows"]}
    assert set(prim_rows.keys()) == {"SPY", "CASH"}

    liq = float(bp["liquid_balance"])
    exp_cash_pct = (50000.0 / liq) * 100.0
    exp_drift_pct = exp_cash_pct - 20.0
    exp_drift_dollars = 50000.0 - 0.20 * liq

    cash_row = prim_rows["CASH"]
    assert cash_row["is_cash_reserve"] is True
    assert cash_row["target_weight_pct"] == pytest.approx(20.0)
    assert cash_row["actual_dollars"] == pytest.approx(50000.0)
    assert cash_row["actual_weight_pct"] > 0.0
    assert cash_row["actual_weight_pct"] == pytest.approx(exp_cash_pct, abs=0.02)
    assert cash_row["drift_pct"] == pytest.approx(exp_drift_pct, abs=0.02)
    assert cash_row["drift_dollars"] == pytest.approx(exp_drift_dollars, abs=0.05)

    sec_rows = {r["ticker"]: r for r in eval_all["portfolios_data"][PRIMARY_PORTFOLIO_ID]["allocation_drift"]["rows"]}
    assert sec_rows["CASH"]["actual_dollars"] == pytest.approx(50000.0)
    assert sec_rows["CASH"]["drift_pct"] == pytest.approx(exp_drift_pct, abs=0.02)


def test_closed_investment_account_excluded_from_portfolio_account_ids_and_put_category_rejects_reserved(
    api_client: TestClient,
    tmp_db_path: Path,
):
    """
    Tier 5 unit regression:
      1. Closed investment accounts (`is_closed=True`) must be excluded from `account_ids` in
         `list_portfolios()` (`GET /api/portfolios`), `compute_portfolio_buckets()`, and
         `evaluate_all_portfolios()` (`portfolios_comparison` & `portfolios_data` / `GET /api/dashboard`),
         both when a portfolio has only closed accounts and when mixed with open accounts.
      2. `PUT /api/categories/{key}` (`upsert_category_rule`) must reject reserved `NON_SPEND_CATEGORIES`
         (`income`, `transfer`, `capex`, `split`) with HTTP 400 consistently with `POST`/`PATCH`/`DELETE`.
    """
    from ebenezer.finance.portfolio_engine import evaluate_all_portfolios

    ensure_market_data_seeded(db_path=tmp_db_path)
    sec_port = create_portfolio(name="Closed Exclusion Portfolio", db_path=tmp_db_path)
    sec_pid = sec_port["id"]

    closed_acct = create_account(
        name="Closed Roth",
        account_type="roth",
        portfolio_id=sec_pid,
        is_closed=True,
        db_path=tmp_db_path,
    )
    create_transaction(
        closed_acct["id"],
        _rel_iso(-15),
        tx_type="shares_in",
        ticker="SPY",
        shares_delta=20.0,
        price_per_share=500.0,
        db_path=tmp_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    bp = buckets["by_portfolio"][sec_pid]
    assert bp["account_ids"] == []
    assert bp["liquid_balance"] == 0.0

    api_ports = api_client.get("/api/portfolios").json()["portfolios"]
    api_sec = next(p for p in api_ports if p["id"] == sec_pid)
    assert api_sec["account_ids"] == []

    eval_all = evaluate_all_portfolios(
        portfolios=list_portfolios(db_path=tmp_db_path),
        buckets=buckets,
        db_path=tmp_db_path,
    )
    comp_sec = next(c for c in eval_all["portfolios_comparison"] if c["id"] == sec_pid)
    assert comp_sec["account_ids"] == []
    assert comp_sec["liquid_balance"] == 0.0
    assert eval_all["portfolios_data"][sec_pid]["account_ids"] == []
    assert eval_all["portfolios_data"][sec_pid]["positions"] == []

    # Mixed open + closed portfolio: only open account ID and balance appear across API endpoints
    open_acct = create_account(
        name="Open Traditional",
        account_type="traditional",
        portfolio_id=sec_pid,
        is_closed=False,
        db_path=tmp_db_path,
    )
    create_transaction(
        open_acct["id"],
        _rel_iso(-10),
        tx_type="opening_cash",
        amount=5000.0,
        db_path=tmp_db_path,
    )

    mixed_api_ports = api_client.get("/api/portfolios").json()["portfolios"]
    mixed_api_sec = next(p for p in mixed_api_ports if p["id"] == sec_pid)
    assert mixed_api_sec["account_ids"] == [open_acct["id"]]

    dash = api_client.get("/api/dashboard").json()
    dash_comp = next(c for c in dash["portfolios_comparison"] if c["id"] == sec_pid)
    assert dash_comp["account_ids"] == [open_acct["id"]]
    assert dash_comp["liquid_balance"] == pytest.approx(5000.0)
    dash_pdata = dash["portfolios_data"][sec_pid]
    assert dash_pdata["account_ids"] == [open_acct["id"]]
    assert dash_pdata["liquid_balance"] == pytest.approx(5000.0)
    assert all(pos["account_id"] != closed_acct["id"] for pos in dash_pdata["positions"])
    pva = dash["widgets"]["portfolio_vs_alternatives"]
    pva_comp = next(c for c in pva["tracked_portfolios"] if c["id"] == sec_pid)
    assert pva_comp["account_ids"] == [open_acct["id"]]
    assert pva["portfolios_data"][sec_pid]["account_ids"] == [open_acct["id"]]

    for reserved in ("income", "dividend", "contribution", "transfer", "capex", "split"):
        resp = api_client.put(f"/api/categories/{reserved}", json={"flow_group": "essential"})
        assert resp.status_code == 400


def test_single_flight_lru_cache_coalesces_concurrent_failures_and_allows_retry(monkeypatch):
    """
    Verify `_single_flight_lru_cache`:
      1. Coalesces N concurrent failing callers to a single fn execution (`call_count == 1`) and propagates
         the exception to every waiter without an O(N^2) retry stampede.
      2. Allows clean retry on subsequent calls once the failing flight completes and caches the later success.
      3. Coalesces concurrent positional/keyword equivalent successes and handles `None` return values.
    """
    import threading
    import ebenezer.finance.decumulation_cache as decumulation_cache
    from ebenezer.finance.decumulation_cache import single_flight_lru_cache

    count_lock = threading.Lock()
    state = {"calls": 0, "fail": True, "waiters": 0}
    orig_event_cls = threading.Event
    leader_entered = orig_event_cls()
    all_waiters_blocked = orig_event_cls()
    release_leader = orig_event_cls()

    class _TrackedEvent(orig_event_cls):
        def wait(self, timeout=None):
            with count_lock:
                state["waiters"] += 1
                if state["waiters"] == 5:
                    all_waiters_blocked.set()
            return super().wait(timeout=timeout)

    monkeypatch.setattr(decumulation_cache.threading, "Event", _TrackedEvent)

    @single_flight_lru_cache(maxsize=4)
    def _probe(x: int, y: int = 10):
        with count_lock:
            state["calls"] += 1
        if state["fail"] and x < 0:
            leader_entered.set()
            assert release_leader.wait(timeout=5.0)
            raise ValueError(f"bad x={x}")
        if x == 0:
            return None
        return x + y

    # 1. N=6 concurrent failing threads execute _probe(-1) exactly once
    results: list[str] = []
    res_lock = threading.Lock()

    def _run_fail():
        try:
            _probe(-1)
        except ValueError as exc:
            with res_lock:
                results.append(str(exc))

    leader = threading.Thread(target=_run_fail)
    leader.start()
    assert leader_entered.wait(timeout=5.0)

    waiters = [threading.Thread(target=_run_fail) for _ in range(5)]
    for t in waiters:
        t.start()
    assert all_waiters_blocked.wait(timeout=5.0)
    release_leader.set()

    leader.join(timeout=5.0)
    for t in waiters:
        t.join(timeout=5.0)

    assert len(results) == 6
    assert all(r == "bad x=-1" for r in results)
    assert state["calls"] == 1
    monkeypatch.undo()

    # 2. Subsequent call after failure retries cleanly and populates the LRU cache
    state["fail"] = False
    assert _probe(-1) == 9
    assert state["calls"] == 2
    assert _probe(-1, y=10) == 9
    assert state["calls"] == 2

    # 3. `None` return value is preserved via `has_value`
    assert _probe(0) is None
    assert state["calls"] == 3
    assert _probe(0, y=10) is None
    assert state["calls"] == 3

    # 4. Concurrent positional/keyword success coalescing
    state["calls"] = 0
    _probe.cache_clear()
    barrier = threading.Barrier(8)
    ok_vals: list[int] = []

    def _run_ok(idx: int):
        barrier.wait(timeout=5.0)
        val = _probe(5) if idx % 2 == 0 else _probe(5, y=10)
        with res_lock:
            ok_vals.append(val)

    ok_threads = [threading.Thread(target=_run_ok, args=(i,)) for i in range(8)]
    for t in ok_threads:
        t.start()
    for t in ok_threads:
        t.join(timeout=5.0)

    assert ok_vals == [15] * 8
    assert state["calls"] == 1


def test_allocation_drift_by_tax_bucket_conservation_and_portfolio_isolation(empty_db_path: Path):
    """
    Verifies cent-exact `Taxable + Traditional + Roth + HSA == Actual Total` conservation across:
      1. Multi-rule same-ticker sleeves (`VTI` MMA + `VTI` Buy & Hold) and standard sleeves (`BND`),
      2. Personal and Inherited (`is_inherited=True`) `Traditional` and `Roth` accounts plus `HSA`,
      3. Unconfigured cash ETFs (`BIL`) aggregated with uninvested register `CASH`,
      4. Unmapped register holdings (`QQQ` outside target sleeves),
      5. Strict Named Portfolio isolation (secondary portfolio holdings and closed rollover accounts excluded),
      6. Direct `build_allocation_drift_table(..., ticker_dollars_by_bucket=None)` and `$0` unfunded states.
    """
    from ebenezer.database import update_account
    from ebenezer.finance.portfolio_engine import (
        build_allocation_drift_table,
        evaluate_all_portfolios,
    )

    ensure_market_data_seeded(db_path=empty_db_path, extra_tickers=["VTI", "BND", "BIL", "QQQ", "SPY"])
    d_open = _rel_iso(-45)
    cur_yr = date.today().year

    sec_port = create_portfolio("Satellite Growth", db_path=empty_db_path)

    tax_acct = create_account("Joint Taxable", "taxable", owner="joint", db_path=empty_db_path)
    trad_acct = create_account("Person 1 401k", "traditional", owner="person_1", db_path=empty_db_path)
    inh_trad = create_account(
        "Inherited Trad IRA",
        "traditional",
        owner="person_2",
        is_inherited=True,
        inherited_rule="ten_year_no_annual",
        inherited_final_year=cur_yr + 6,
        db_path=empty_db_path,
    )
    roth_acct = create_account("Person 1 Roth", "roth", owner="person_1", db_path=empty_db_path)
    inh_roth = create_account(
        "Inherited Roth IRA",
        "roth",
        owner="person_2",
        is_inherited=True,
        inherited_rule="ten_year_no_annual",
        inherited_final_year=cur_yr + 8,
        db_path=empty_db_path,
    )
    hsa_acct = create_account("Family HSA", "hsa", owner="person_1", db_path=empty_db_path)
    closed_trad = create_account("Closed Old IRA", "traditional", owner="person_1", db_path=empty_db_path)
    sec_roth = create_account(
        "Satellite Roth",
        "roth",
        owner="person_1",
        portfolio_id=sec_port["id"],
        db_path=empty_db_path,
    )

    # Seed shares & uninvested cash across all 4 tax buckets in Primary Portfolio
    # Taxable: 50 VTI, 20 BIL (unconfigured cash ETF), 10 QQQ (unmapped), +$2,500.37 cash
    create_transaction(tax_acct["id"], d_open, "Open Cash", 2_500.37, tx_type="opening_cash", db_path=empty_db_path)
    create_transaction(
        tax_acct["id"], d_open, "Seed VTI", 0.0, tx_type="shares_in",
        ticker="VTI", shares_delta=50.0, price_per_share=200.0, db_path=empty_db_path,
    )
    create_transaction(
        tax_acct["id"], d_open, "Seed BIL", 0.0, tx_type="shares_in",
        ticker="BIL", shares_delta=20.0, price_per_share=91.5, db_path=empty_db_path,
    )
    create_transaction(
        tax_acct["id"], d_open, "Seed QQQ", 0.0, tx_type="shares_in",
        ticker="QQQ", shares_delta=10.0, price_per_share=400.0, db_path=empty_db_path,
    )

    # Traditional (personal + inherited): 30 VTI + 100 BND + $1,200.00 cash
    create_transaction(
        trad_acct["id"], d_open, "Seed BND", 0.0, tx_type="shares_in",
        ticker="BND", shares_delta=100.0, price_per_share=72.0, db_path=empty_db_path,
    )
    create_transaction(trad_acct["id"], d_open, "Trad Cash", 1_200.0, tx_type="opening_cash", db_path=empty_db_path)
    create_transaction(
        inh_trad["id"], d_open, "Seed Inh VTI", 0.0, tx_type="shares_in",
        ticker="VTI", shares_delta=30.0, price_per_share=190.0, db_path=empty_db_path,
    )

    # Roth (personal + inherited): 40 VTI + $800.00 cash
    create_transaction(
        roth_acct["id"], d_open, "Seed Roth VTI", 0.0, tx_type="shares_in",
        ticker="VTI", shares_delta=25.0, price_per_share=210.0, db_path=empty_db_path,
    )
    create_transaction(
        inh_roth["id"], d_open, "Seed Inh Roth VTI", 0.0, tx_type="shares_in",
        ticker="VTI", shares_delta=15.0, price_per_share=205.0, db_path=empty_db_path,
    )
    create_transaction(roth_acct["id"], d_open, "Roth Cash", 800.0, tx_type="opening_cash", db_path=empty_db_path)

    # HSA: 40 BND + $650.25 cash
    create_transaction(
        hsa_acct["id"], d_open, "Seed HSA BND", 0.0, tx_type="shares_in",
        ticker="BND", shares_delta=40.0, price_per_share=73.0, db_path=empty_db_path,
    )
    create_transaction(hsa_acct["id"], d_open, "HSA Cash", 650.25, tx_type="opening_cash", db_path=empty_db_path)

    # Closed Traditional account: MUST contribute $0.00 to live buckets & drift
    create_transaction(closed_trad["id"], d_open, "Old Cash", 50_000.0, tx_type="opening_cash", db_path=empty_db_path)
    update_account(closed_trad["id"], {"is_closed": True}, db_path=empty_db_path)

    # Secondary portfolio: 25 SPY in Satellite Roth (must not leak into Primary Portfolio)
    create_transaction(
        sec_roth["id"], d_open, "Seed Sec SPY", 0.0, tx_type="shares_in",
        ticker="SPY", shares_delta=25.0, price_per_share=500.0, db_path=empty_db_path,
    )

    # Multi-rule split on VTI (30% MMA + 30% Buy & Hold) + 40% BND Buy & Hold
    replace_portfolio_sleeves(
        [
            {"ticker": "VTI", "target_weight_pct": 30.0, "trend_rule": "MMA"},
            {"ticker": "VTI", "target_weight_pct": 30.0, "trend_rule": "none"},
            {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
        ],
        db_path=empty_db_path,
        portfolio_id=PRIMARY_PORTFOLIO_ID,
    )
    replace_portfolio_sleeves(
        [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=empty_db_path,
        portfolio_id=sec_port["id"],
    )

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    assert buckets["roth_only_bal"] + buckets["hsa_bal"] == pytest.approx(buckets["roth_bal"], abs=0.0)

    prim_b = buckets["by_portfolio"][PRIMARY_PORTFOLIO_ID]
    assert "SPY" not in prim_b["ticker_dollars"]
    assert prim_b["roth_only_bal"] + prim_b["hsa_bal"] == pytest.approx(prim_b["roth_bal"], abs=0.0)

    portfolios = list_portfolios(db_path=empty_db_path)
    eval_all = evaluate_all_portfolios(portfolios=portfolios, buckets=buckets, db_path=empty_db_path)
    prim_drift = eval_all["portfolios_data"][PRIMARY_PORTFOLIO_ID]["allocation_drift"]
    bt = prim_drift["bucket_totals"]
    assert bt["has_bucket_breakdown"] is True

    rows_by_sym = {r["ticker"]: r for r in prim_drift["rows"]}
    assert set(rows_by_sym.keys()) == {"VTI", "BND", "CASH", "QQQ"}

    # Every row's 4 disjoint tax buckets must sum cent-for-cent to `actual_dollars`
    for sym_k, r_item in rows_by_sym.items():
        row_b_sum = round(
            r_item["taxable_dollars"]
            + r_item["traditional_dollars"]
            + r_item["roth_dollars"]
            + r_item["hsa_dollars"],
            2,
        )
        assert row_b_sum == pytest.approx(r_item["actual_dollars"], abs=0.0), (
            f"Cent mismatch on {sym_k}: {row_b_sum} != {r_item['actual_dollars']}"
        )

    # VTI is held across Taxable (50 sh), Inherited Trad (30 sh), and Roth + Inherited Roth (40 sh), $0 HSA
    vti_r = rows_by_sym["VTI"]
    assert vti_r["target_weight_pct"] == pytest.approx(60.0, abs=0.01)
    assert vti_r["taxable_dollars"] > 0.0
    assert vti_r["traditional_dollars"] > 0.0
    assert vti_r["roth_dollars"] > 0.0
    assert vti_r["hsa_dollars"] == 0.0

    # BND is held across Traditional (100 sh) and HSA (40 sh), $0 Taxable / Roth
    bnd_r = rows_by_sym["BND"]
    assert bnd_r["taxable_dollars"] == 0.0
    assert bnd_r["roth_dollars"] == 0.0
    assert bnd_r["traditional_dollars"] > bnd_r["hsa_dollars"] > 0.0

    # CASH row aggregates Taxable ($2,500.37 + 20 sh BIL), Traditional ($1,200), Roth ($800), and HSA ($650.25)
    cash_r = rows_by_sym["CASH"]
    assert cash_r["traditional_dollars"] == pytest.approx(1_200.00, abs=0.01)
    assert cash_r["roth_dollars"] == pytest.approx(800.00, abs=0.01)
    assert cash_r["hsa_dollars"] == pytest.approx(650.25, abs=0.01)
    assert cash_r["taxable_dollars"] > 2_500.37

    # Unmapped QQQ sits 100% in Taxable
    qqq_r = rows_by_sym["QQQ"]
    assert qqq_r["is_unmapped_holding"] is True
    assert qqq_r["taxable_dollars"] == pytest.approx(qqq_r["actual_dollars"], abs=0.0)
    assert qqq_r["traditional_dollars"] == 0.0
    assert qqq_r["roth_dollars"] == 0.0
    assert qqq_r["hsa_dollars"] == 0.0

    # Portfolio Total reconciles to Primary Portfolio's disjoint tax-bucket balances
    assert bt["taxable_dollars"] == pytest.approx(prim_b["taxable_bal"], abs=0.02)
    assert bt["traditional_dollars"] == pytest.approx(prim_b["trad_bal"], abs=0.02)
    assert bt["roth_dollars"] == pytest.approx(prim_b["roth_only_bal"], abs=0.02)
    assert bt["hsa_dollars"] == pytest.approx(prim_b["hsa_bal"], abs=0.02)
    assert round(
        bt["taxable_dollars"] + bt["traditional_dollars"] + bt["roth_dollars"] + bt["hsa_dollars"],
        2,
    ) == pytest.approx(bt["actual_total_dollars"], abs=0.0)

    # Asset-class rollup (`Stocks`, `Bonds`, `Cash`) reconciles to `bucket_totals`
    cls_rows = prim_drift["by_asset_class"]
    assert [c["asset_class"] for c in cls_rows] == ["stock", "bond", "cash"]
    assert sum(c["actual_dollars"] for c in cls_rows) == pytest.approx(bt["actual_total_dollars"], abs=0.02)
    assert sum(c["hsa_dollars"] for c in cls_rows) == pytest.approx(bt["hsa_dollars"], abs=0.02)

    # Secondary portfolio holds 100% SPY in Satellite Roth with $0 leakage from Primary
    sec_drift = eval_all["portfolios_data"][sec_port["id"]]["allocation_drift"]
    assert len(sec_drift["rows"]) == 1
    assert sec_drift["rows"][0]["ticker"] == "SPY"
    assert sec_drift["rows"][0]["roth_dollars"] == pytest.approx(sec_drift["rows"][0]["actual_dollars"], abs=0.0)
    assert sec_drift["rows"][0]["taxable_dollars"] == 0.0

    # Direct caller omitting `ticker_dollars_by_bucket` emits `has_bucket_breakdown=False` and $0.0 buckets
    no_b_drift = build_allocation_drift_table(
        sleeves=[{"ticker": "VTI", "target_weight_pct": 100.0, "trend_rule": "none"}],
        latest_signals={("VTI", "none"): 1.0},
        rule_details_map={("VTI", "none"): "100% invested"},
        actual_register_weights={"VTI": 100.0},
        ticker_dollars={"VTI": 10_000.0},
        liquid_net_worth=10_000.0,
        is_user_defined=True,
    )
    assert no_b_drift["bucket_totals"]["has_bucket_breakdown"] is False
    assert no_b_drift["rows"][0]["taxable_dollars"] == 0.0
    assert no_b_drift["rows"][0]["actual_dollars"] == 10_000.0


def test_a3_replace_accounts_upserts_missing_secondary_portfolios_and_sleeves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))

    # Build source backup with Primary (100% SPY) + Trust Portfolio (100% SCHD) + accounts
    src_db = tmp_path / "a3_src.db"
    init_database(db_path=src_db)
    ensure_market_data_seeded(db_path=src_db, extra_tickers=["SCHD", "VTI", "SPY"])
    trust_p = create_portfolio("Trust Portfolio", db_path=src_db)
    replace_portfolio_sleeves(
        [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=src_db,
        portfolio_id=PRIMARY_PORTFOLIO_ID,
    )
    replace_portfolio_sleeves(
        [{"ticker": "SCHD", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=src_db,
        portfolio_id=trust_p["id"],
    )
    src_prim_acct = create_account("Src Primary Tax", "taxable", portfolio_id=PRIMARY_PORTFOLIO_ID, db_path=src_db)
    src_trust_acct = create_account("Src Trust IRA", "traditional", portfolio_id=trust_p["id"], db_path=src_db)
    create_transaction(src_prim_acct["id"], _rel_iso(-30), "Prim Cash", 10_000.0, tx_type="opening_cash", db_path=src_db)
    create_transaction(src_trust_acct["id"], _rel_iso(-30), "Trust Cash", 50_000.0, tx_type="opening_cash", db_path=src_db)
    src_backup = export_backup_dict(db_path=src_db)

    # 1. Destination DB keeps Primary sleeves (100% VTI) + profile, while upserting Trust Portfolio + SCHD sleeve
    dst_db = tmp_path / "a3_dst.db"
    init_database(db_path=dst_db)
    ensure_market_data_seeded(db_path=dst_db, extra_tickers=["VTI", "SCHD"])
    update_user_profile({"household_size": 3, "filing_status": "married_filing_jointly"}, db_path=dst_db)
    replace_portfolio_sleeves(
        [{"ticker": "VTI", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=dst_db,
        portfolio_id=PRIMARY_PORTFOLIO_ID,
    )
    import_backup_dict(src_backup, db_path=dst_db, import_mode="replace_accounts")

    assert get_user_profile(db_path=dst_db)["household_size"] == 3
    dst_ports = {p["id"]: p for p in list_portfolios(db_path=dst_db)}
    assert set(dst_ports.keys()) == {PRIMARY_PORTFOLIO_ID, trust_p["id"]}
    assert [s["ticker"] for s in list_portfolio_sleeves(db_path=dst_db, portfolio_id=PRIMARY_PORTFOLIO_ID)] == ["VTI"]
    assert [s["ticker"] for s in list_portfolio_sleeves(db_path=dst_db, portfolio_id=trust_p["id"])] == ["SCHD"]
    dst_accts = {a["name"]: a for a in compute_account_ledgers(db_path=dst_db)["accounts"]}
    assert dst_accts["Src Primary Tax"]["portfolio_id"] == PRIMARY_PORTFOLIO_ID
    assert dst_accts["Src Trust IRA"]["portfolio_id"] == trust_p["id"]
    with get_db_connection(db_path=dst_db, write=False) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

    # 2. Case-insensitive name collision with an existing secondary portfolio maps to existing ID cleanly
    col_sec_db = tmp_path / "a3_col_sec.db"
    init_database(db_path=col_sec_db)
    ensure_market_data_seeded(db_path=col_sec_db, extra_tickers=["BND", "SCHD"])
    existing_trust = create_portfolio("trust portfolio", db_path=col_sec_db)
    replace_portfolio_sleeves(
        [{"ticker": "BND", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=col_sec_db,
        portfolio_id=existing_trust["id"],
    )
    import_backup_dict(src_backup, db_path=col_sec_db, import_mode="replace_accounts")
    col_accts = {a["name"]: a for a in compute_account_ledgers(db_path=col_sec_db)["accounts"]}
    assert col_accts["Src Trust IRA"]["portfolio_id"] == existing_trust["id"]
    assert [s["ticker"] for s in list_portfolio_sleeves(db_path=col_sec_db, portfolio_id=existing_trust["id"])] == ["BND"]

    # 3. Case-insensitive name collision with renamed Primary disambiguates cleanly
    col_prim_db = tmp_path / "a3_col_prim.db"
    init_database(db_path=col_prim_db)
    ensure_market_data_seeded(db_path=col_prim_db, extra_tickers=["VTI", "SCHD"])
    with get_db_connection(db_path=col_prim_db, write=True) as conn:
        conn.execute("UPDATE portfolios SET name = 'Trust Portfolio' WHERE id = ?", (PRIMARY_PORTFOLIO_ID,))
    import_backup_dict(src_backup, db_path=col_prim_db, import_mode="replace_accounts")
    prim_ports = {p["id"]: p for p in list_portfolios(db_path=col_prim_db)}
    assert prim_ports[PRIMARY_PORTFOLIO_ID]["name"] == "Trust Portfolio"
    assert prim_ports[trust_p["id"]]["name"] == "Trust Portfolio (2)"

    # 4. Invalid sleeve ticker on newly added secondary portfolio fails pre-write without mutating DB
    bad_dst_db = tmp_path / "a3_bad_dst.db"
    init_database(db_path=bad_dst_db)
    ensure_market_data_seeded(db_path=bad_dst_db, extra_tickers=["VTI"])
    bad_existing_acct = create_account("Keep Me", "checking", db_path=bad_dst_db)
    bad_ticker_bk = json.loads(json.dumps(src_backup))
    for sl in bad_ticker_bk["tables"]["portfolio_sleeves"]:
        if sl["portfolio_id"] == trust_p["id"]:
            sl["ticker"] = "ZZZZFAKE"
    with pytest.raises(ValueError, match="ZZZZFAKE"):
        import_backup_dict(bad_ticker_bk, db_path=bad_dst_db, import_mode="replace_accounts")
    # Existing DB accounts remain untouched
    assert {a["name"] for a in compute_account_ledgers(db_path=bad_dst_db)["accounts"]} == {bad_existing_acct["name"]}

    # 5. selected_account_ids filtering out Trust account skips importing Trust portfolio & bad Trust sleeves
    sel_db = tmp_path / "a3_sel.db"
    init_database(db_path=sel_db)
    ensure_market_data_seeded(db_path=sel_db, extra_tickers=["VTI"])
    import_backup_dict(
        bad_ticker_bk,
        db_path=sel_db,
        selected_account_ids=[str(src_prim_acct["id"])],
        import_mode="replace_accounts",
    )
    assert [p["id"] for p in list_portfolios(db_path=sel_db)] == [PRIMARY_PORTFOLIO_ID]

    # 6. Unknown portfolio_id absent from both incoming tables.portfolios and DB raises ValueError
    unk_bk = json.loads(json.dumps(src_backup))
    unk_bk["tables"]["portfolios"] = [p for p in unk_bk["tables"]["portfolios"] if p["id"] == PRIMARY_PORTFOLIO_ID]
    with pytest.raises(ValueError, match="unknown portfolio_id"):
        import_backup_dict(unk_bk, db_path=sel_db, import_mode="replace_accounts")


def test_part_c10_calendar_sample_years_and_cagr_cross_view_parity(tmp_db_path: Path):
    """
    Verifies B-2 (Part C #10):
      1. `evaluate_portfolio_vs_alternatives`, `evaluate_retirement_return_basis`,
         `evaluate_portfolio_backtest_window`, and `calculate_backtest_metrics` all use
         calendar `(end_d - start_d).days / 365.25` for `sample_years` and `cagr`.
      2. Identical `[start_date .. end_date]` windows across Portfolios Backtest, Strategy Comparison,
         and Retirement Sample Basis report identical `sample_years` and `cagr` to `0.01`.
      3. Single-day `end_d == start_d` boundary clamps cleanly to `1.0 / 365.25`.
    """
    import numpy as np

    from ebenezer.finance.core import calculate_backtest_metrics, calculate_cagr
    from ebenezer.finance.portfolio_comparison import (
        build_backtest_window_series,
        compute_calendar_years_elapsed,
        finalize_portfolio_comparison_stats,
    )
    from ebenezer.finance.portfolio_engine import (
        evaluate_portfolio_backtest_window,
        evaluate_portfolio_vs_alternatives,
        evaluate_retirement_return_basis,
    )

    sleeves = [
        {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none"},
        {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
    ]
    replace_portfolio_sleeves(sleeves, db_path=tmp_db_path, portfolio_id=PRIMARY_PORTFOLIO_ID)

    # 1. Cross-view parity on exact full common overlap `[start_date .. end_date]`
    comp = evaluate_portfolio_vs_alternatives(
        target_sleeves=sleeves,
        actual_register_weights={"SPY": 0.60, "BND": 0.40},
        ticker_dollars={"SPY": 60_000.0, "BND": 40_000.0},
        liquid_net_worth=100_000.0,
        db_path=tmp_db_path,
    )
    tgt = next(p for p in comp["portfolios"] if p["name"] == "Your Target Strategy")
    badge = comp["sample_basis_badge"]

    ret_basis = evaluate_retirement_return_basis(
        retirement_return_basis="target_strategy",
        target_sleeves=sleeves,
        db_path=tmp_db_path,
        inflation_rate=0.025,
        return_haircut_label="0%",
    )
    win = evaluate_portfolio_backtest_window(
        portfolio_id=PRIMARY_PORTFOLIO_ID,
        start_date=badge["start_date"],
        end_date=badge["end_date"],
        db_path=tmp_db_path,
    )
    win_tgt = win["series"][0]

    expected_cal_years = (
        date.fromisoformat(badge["end_date"]) - date.fromisoformat(badge["start_date"])
    ).days / 365.25
    assert tgt["window_start"] == badge["start_date"] == ret_basis["start_date"] == win["dates"][0]
    assert tgt["window_end"] == badge["end_date"] == ret_basis["end_date"] == win["dates"][-1]
    assert tgt["sample_years"] == pytest.approx(round(expected_cal_years, 2), abs=0.01)
    assert badge["sample_years"] == tgt["sample_years"]
    assert ret_basis["sample_years"] == tgt["sample_years"]
    assert win_tgt["sample_years"] == tgt["sample_years"]

    assert ret_basis["historical_cagr_pct"] == pytest.approx(tgt["cagr"], abs=0.01)
    assert win_tgt["metrics"]["cagr"] == pytest.approx(tgt["cagr"], abs=0.01)

    eq_arr = np.asarray(win_tgt["growth_of_10000"], dtype=float)
    core_metrics = calculate_backtest_metrics(
        eq_arr,
        np.asarray(win["dates"], dtype=object),
        [],
        np.ones(len(eq_arr), dtype=float),
        0,
    )
    assert core_metrics.cagr == pytest.approx(tgt["cagr"], abs=0.02)
    assert compute_calendar_years_elapsed(win["dates"]) == pytest.approx(expected_cal_years, rel=1e-9)

    # 2. 1-day `end_d == start_d` boundary unit check
    single_day = ["2026-06-15"]
    one_day_yrs = 1.0 / 365.25
    assert compute_calendar_years_elapsed(single_day) == pytest.approx(one_day_yrs, rel=1e-9)
    stats_1d = finalize_portfolio_comparison_stats(
        name="1d",
        weights_out={"SPY": 100.0},
        summary_rule_label="Buy & Hold",
        eval_dates=single_day,
        eval_ret=np.array([0.0], dtype=float),
        eval_exp=np.array([1.0], dtype=float),
        eval_rf_mean=0.0,
        limiting_sym="SPY",
        target_start_date="2026-06-15",
        target_end_date="2026-06-15",
        target_idx_slice=[0],
        target_sampled_dates=single_day,
        is_target=True,
    )
    series_1d = build_backtest_window_series(
        name="1d",
        is_target=True,
        weights_out={"SPY": 100.0},
        summary_rule_label="Buy & Hold",
        eval_dates=single_day,
        eval_ret=np.array([0.0], dtype=float),
        eval_exp=np.array([1.0], dtype=float),
        eval_rf_mean=0.0,
        limiting_sym="SPY",
        target_start_date="2026-06-15",
        target_end_date="2026-06-15",
    )
    assert stats_1d["sample_years"] == round(one_day_yrs, 2)
    assert series_1d["sample_years"] == round(one_day_yrs, 2)
    assert stats_1d["cagr"] == round(calculate_cagr(100.0, 100.0, one_day_yrs) * 100.0, 2)
    assert series_1d["metrics"]["cagr"] == stats_1d["cagr"]


def test_sleeve_backtest_and_group_fvi_content_addressed_caches(tmp_db_path: Path) -> None:
    """
    Verifies Phase 2 content-addressed `_SLEEVE_BACKTEST_CACHE` and `_GROUP_FVI_CACHE`:
      1. Bit-for-bit parity vs. cold cache across `MMA`, `SMA`, `_TaggedDict` sweep maps, and plain `dict` sweep maps.
      2. Returned NumPy arrays (`rets`, `sigs`) are `.copy()`-isolated from in-place caller mutation.
      3. Changing a single `market_prices` bar by `$0.01` immediately invalidates both caches by content hash.
    """
    import numpy as np
    import ebenezer.finance.portfolio_engine as pe
    from ebenezer.db.connection import get_db_connection
    from ebenezer.market_data import load_aligned_price_matrix, seed_offline_market_data_if_available

    seed_offline_market_data_if_available(db_path=tmp_db_path, extra_tickers=["SPY", "AGG", "BIL"])
    pe.clear_portfolio_simulation_caches()
    assert len(pe._SLEEVE_BACKTEST_CACHE) == 0
    assert len(pe._GROUP_FVI_CACHE) == 0

    dates, close_map, open_map, rf_vec, _ = load_aligned_price_matrix(
        ["SPY", "AGG"], db_path=tmp_db_path
    )
    ca_rets, ca_hlds, ca_o2c, ca_c2o = pe._build_defensive_sweep_maps(
        "BIL", dates, db_path=tmp_db_path
    )
    for tagged_map in (ca_rets, ca_hlds, ca_o2c, ca_c2o):
        assert isinstance(tagged_map, pe._TaggedDict)
        assert isinstance(tagged_map._wc_digest, bytes) and len(tagged_map._wc_digest) > 16

    pairs = {("SPY", "MMA"), ("AGG", "SMA")}
    fvi_cold = pe._compute_group_shared_fvi(pairs, dates, close_map, open_map, rf_vec)
    assert len(pe._GROUP_FVI_CACHE) == 1
    fvi_warm = pe._compute_group_shared_fvi(pairs, dates, close_map, open_map, rf_vec)
    assert fvi_warm == fvi_cold
    assert len(pe._GROUP_FVI_CACHE) == 1

    rets_cold, sigs_cold, lat_cold, prev_cold, det_cold = pe.simulate_sleeve_via_trade_engine(
        ticker="SPY",
        dates_list=dates,
        closes=close_map["SPY"],
        opens=open_map["SPY"],
        rf_array=rf_vec,
        trend_rule="MMA",
        force_fvi=fvi_cold,
        ca_returns=ca_rets,
        ca_holdings=ca_hlds,
        ca_open_to_close_returns=ca_o2c,
        ca_close_to_open_returns=ca_c2o,
    )
    orig_rets = rets_cold.copy()
    orig_sigs = sigs_cold.copy()
    assert len(pe._SLEEVE_BACKTEST_CACHE) == 1

    # Mutate caller arrays in place and confirm warm cache hit remains unpoisoned
    rets_cold[:] = 999.0
    sigs_cold[:] = -42.0
    rets_warm, sigs_warm, lat_warm, prev_warm, det_warm = pe.simulate_sleeve_via_trade_engine(
        ticker="SPY",
        dates_list=dates,
        closes=close_map["SPY"],
        opens=open_map["SPY"],
        rf_array=rf_vec,
        trend_rule="MMA",
        force_fvi=fvi_cold,
        ca_returns=ca_rets,
        ca_holdings=ca_hlds,
        ca_open_to_close_returns=ca_o2c,
        ca_close_to_open_returns=ca_c2o,
    )
    assert len(pe._SLEEVE_BACKTEST_CACHE) == 1
    assert np.array_equal(rets_warm, orig_rets)
    assert np.array_equal(sigs_warm, orig_sigs)
    assert (lat_warm, prev_warm, det_warm) == (lat_cold, prev_cold, det_cold)

    # Plain `dict` fallback produces identical simulation outputs under a distinct fallback digest path
    rets_plain, sigs_plain, lat_plain, prev_plain, det_plain = pe.simulate_sleeve_via_trade_engine(
        ticker="SPY",
        dates_list=dates,
        closes=close_map["SPY"],
        opens=open_map["SPY"],
        rf_array=rf_vec,
        trend_rule="MMA",
        force_fvi=fvi_cold,
        ca_returns=dict(ca_rets),
        ca_holdings=dict(ca_hlds),
        ca_open_to_close_returns=dict(ca_o2c),
        ca_close_to_open_returns=dict(ca_c2o),
    )
    assert np.array_equal(rets_plain, orig_rets)
    assert np.array_equal(sigs_plain, orig_sigs)
    assert (lat_plain, prev_plain, det_plain) == (lat_cold, prev_cold, det_cold)

    # Mutate a single SPY market_prices row by +$0.01 and verify immediate cache invalidation
    sleeve_count_before = len(pe._SLEEVE_BACKTEST_CACHE)
    fvi_count_before = len(pe._GROUP_FVI_CACHE)
    target_dt = str(dates[-1])[:10]
    with get_db_connection(db_path=tmp_db_path, write=True) as conn:
        conn.execute(
            """
            UPDATE market_prices
            SET adj_close = adj_close + 0.01, close_price = close_price + 0.01
            WHERE ticker = 'SPY' AND price_date = ?
            """,
            (target_dt,),
        )
    dates_mut, close_mut, open_mut, rf_mut, _ = load_aligned_price_matrix(
        ["SPY", "AGG"], db_path=tmp_db_path
    )
    fvi_mut = pe._compute_group_shared_fvi(pairs, dates_mut, close_mut, open_mut, rf_mut)
    rets_mut, sigs_mut, lat_mut, prev_mut, det_mut = pe.simulate_sleeve_via_trade_engine(
        ticker="SPY",
        dates_list=dates_mut,
        closes=close_mut["SPY"],
        opens=open_mut["SPY"],
        rf_array=rf_mut,
        trend_rule="MMA",
        force_fvi=fvi_mut,
        ca_returns=ca_rets,
        ca_holdings=ca_hlds,
        ca_open_to_close_returns=ca_o2c,
        ca_close_to_open_returns=ca_c2o,
    )
    assert len(pe._GROUP_FVI_CACHE) == fvi_count_before + 1
    assert len(pe._SLEEVE_BACKTEST_CACHE) == sleeve_count_before + 1
    assert not np.array_equal(rets_mut, orig_rets)

    pe.clear_portfolio_simulation_caches()
    assert len(pe._SLEEVE_BACKTEST_CACHE) == 0
    assert len(pe._GROUP_FVI_CACHE) == 0
    rets_cold_mut, sigs_cold_mut, lat_cm, prev_cm, det_cm = pe.simulate_sleeve_via_trade_engine(
        ticker="SPY",
        dates_list=dates_mut,
        closes=close_mut["SPY"],
        opens=open_mut["SPY"],
        rf_array=rf_mut,
        trend_rule="MMA",
        force_fvi=fvi_mut,
        ca_returns=ca_rets,
        ca_holdings=ca_hlds,
        ca_open_to_close_returns=ca_o2c,
        ca_close_to_open_returns=ca_c2o,
    )
    assert np.array_equal(rets_mut, rets_cold_mut)
    assert np.array_equal(sigs_mut, sigs_cold_mut)
    assert (lat_mut, prev_mut, det_mut) == (lat_cm, prev_cm, det_cm)

    # 4. `query_eod_coverage_by_ticker` & `get_valid_eod_tickers_set` mixed-case/whitespace & archive_spot parity
    import sqlite3
    import ebenezer.market_data as md

    raw_conn = sqlite3.connect(str(tmp_db_path))
    try:
        for i in range(15):
            raw_conn.execute(
                "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
                "VALUES (?, ?, 100.0, 101.0, 101.0, 0.04, 'eod')",
                (" mix_sym ", f"2025-01-{i + 1:02d}"),
            )
            raw_conn.execute(
                "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
                "VALUES (?, ?, 102.0, 103.0, 103.0, 0.04, 'eod')",
                ("MIX_SYM", f"2025-02-{i + 1:02d}"),
            )
        raw_conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
            "VALUES ('SPOT_ONLY', '2025-03-01', 50.0, 50.0, 50.0, 0.04, 'archive_spot')"
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    with get_db_connection(db_path=tmp_db_path, write=False) as conn:
        cov_all = md.query_eod_coverage_by_ticker(conn)
        cov_sub = md.query_eod_coverage_by_ticker(conn, ["mix_sym", "SPOT_ONLY", "SPY"])
    assert cov_all["MIX_SYM"] == (30, "2025-01-01", "2025-02-15")
    assert "SPOT_ONLY" not in cov_all
    assert cov_sub["MIX_SYM"] == (30, "2025-01-01", "2025-02-15")
    assert "SPOT_ONLY" not in cov_sub
    assert cov_sub["SPY"] == cov_all["SPY"]
    valid_after_mix = pe.get_valid_eod_tickers_set(db_path=tmp_db_path)
    assert "MIX_SYM" in valid_after_mix and "SPOT_ONLY" not in valid_after_mix

    # 5. `load_aligned_price_matrix` cold vs. warm parity, mutation isolation & raw `sqlite3.connect` WAL invalidation
    md.clear_market_data_caches()
    d_c, cl_c, op_c, rf_c, meta_c = load_aligned_price_matrix(["SPY", "AGG"], db_path=tmp_db_path)
    orig_spy_cl = cl_c["SPY"].copy()
    orig_rf_c = rf_c.copy()
    orig_meta_start = meta_c["start_date"]

    # Mutate returned arrays/meta in place and verify warm cache hit is untouched
    cl_c["SPY"][:] = -123.0
    rf_c[:] = -9.0
    meta_c["start_date"] = "1900-01-01"
    d_w, cl_w, op_w, rf_w, meta_w = load_aligned_price_matrix(["SPY", "AGG"], db_path=tmp_db_path)
    assert d_w == d_c
    assert np.array_equal(cl_w["SPY"], orig_spy_cl)
    assert np.array_equal(rf_w, orig_rf_c)
    assert meta_w["start_date"] == orig_meta_start

    # Raw `sqlite3.connect` +$0.01 update without calling `clear_market_data_caches()` invalidates automatically
    last_dt = str(d_w[-1])[:10]
    ext_conn = sqlite3.connect(str(tmp_db_path))
    try:
        ext_conn.execute(
            "UPDATE market_prices SET adj_close = adj_close + 0.01, close_price = close_price + 0.01 "
            "WHERE ticker = 'SPY' AND price_date = ?",
            (last_dt,),
        )
        ext_conn.commit()
    finally:
        ext_conn.close()

    d_ext, cl_ext, _op_ext, _rf_ext, _meta_ext = load_aligned_price_matrix(
        ["SPY", "AGG"], db_path=tmp_db_path
    )
    assert d_ext == d_w
    assert cl_ext["SPY"][-1] == pytest.approx(orig_spy_cl[-1] + 0.01, abs=1e-9)


