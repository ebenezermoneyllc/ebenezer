"""
Sequential `ebenezer_backup_v1` Forward Schema Migrators & Golden Compatibility Gate.

Verifies:
  1. Single-owner `BACKUP_SCHEMA_VERSION`, `CURRENT_BACKUP_SCHEMA_REVISION`,
     `BACKUP_SCHEMA_MIGRATORS`, and `migrate_backup_dict` definitions & public re-exports.
  2. `export_backup_dict()`, `GET /api/backup/export`, `convert_moneydance_to_backup_dict()`,
     and `convert_quicken_to_backup_dict()` stamp `"backup_schema_revision": 1`.
  3. Golden fixture `tests/fixtures/backups/v0100_clean_household.json` covers all 11 mutable
     tables, all 10 account types (including closed, employer-plan, and Inherited IRA metadata),
     regular/split/paired-transfer/reconciled/superseded transactions, `capex_items`,
     `portfolio_sleeves`, `saved_strategies`, `category_rules`, `payee_rules`, and `spot_prices`,
     and restores losslessly across all 4 modes (`replace`, `new_file`, `merge`, `replace_accounts`)
     with exact `preview_backup_import_dict()` parity.
  4. Omitted `"backup_schema_revision"` defaults cleanly to `1` without mutating caller dicts.
  5. Invalid (`0`, `-1`, `True`, `False`, `"1"`, `1.5`, `None`, `[1]`), future (`2`, `99`), and
     unknown-schema payloads fail fast with `ValueError` and `HTTP 400` on both
     `/api/backup/preview-import` and `/api/backup/import` with zero SQLite mutation.
  6. Sequential forward migration (`rev 1 -> 2 -> 3`), partial-chain entry (`rev 2 -> 3`),
     deep-copy input immutability, and fail-fast rejection of non-contiguous or corrupt migrator chains.
"""

import base64
import copy
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import pytest

import ebenezer.database as wc_database
from ebenezer.config import VALID_ACCOUNT_TYPES
import ebenezer.db.backup_io as wc_backup_io
import ebenezer.db.backup_validators as wc_backup_validators
from ebenezer.db.backup_io import BACKUP_EXPORT_TABLES, export_backup_dict, import_backup_dict
from ebenezer.db.backup_validators import (
    BACKUP_SCHEMA_MIGRATORS,
    BACKUP_SCHEMA_VERSION,
    CURRENT_BACKUP_SCHEMA_REVISION,
    migrate_backup_dict,
)
from ebenezer.database import (
    compute_account_ledgers,
    create_account,
    create_category_rule,
    create_transaction,
    get_system_state,
    get_user_profile,
    init_database,
    list_capex_items,
    list_category_rules,
    list_payee_rules,
    list_portfolios,
    list_saved_strategies,
    list_transactions,
    update_user_profile,
    upsert_payee_rule,
)
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded
from ebenezer.moneydance_import import (
    convert_moneydance_to_backup_dict,
    preview_backup_import_dict,
)
from ebenezer.quicken_import import convert_quicken_to_backup_dict

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_V0100_BACKUP_PATH = REPO_ROOT / "tests" / "fixtures" / "backups" / "v0100_clean_household.json"


def _load_golden_v0100_backup() -> Dict[str, Any]:
    assert GOLDEN_V0100_BACKUP_PATH.is_file(), f"Missing golden fixture: {GOLDEN_V0100_BACKUP_PATH}"
    return json.loads(GOLDEN_V0100_BACKUP_PATH.read_text(encoding="utf-8"))


def test_single_owner_exports_and_export_revision_stamping(tmp_path: Path) -> None:
    assert BACKUP_SCHEMA_VERSION == "ebenezer_backup_v1"
    assert CURRENT_BACKUP_SCHEMA_REVISION == 1
    assert BACKUP_SCHEMA_MIGRATORS == ()

    # Public facade re-export identity parity
    for mod in (wc_backup_validators, wc_backup_io, wc_database):
        assert mod.BACKUP_SCHEMA_VERSION == "ebenezer_backup_v1"
        assert mod.CURRENT_BACKUP_SCHEMA_REVISION == 1
        assert mod.BACKUP_SCHEMA_MIGRATORS == ()
        assert mod.migrate_backup_dict is migrate_backup_dict

    db_path = tmp_path / "stamp.db"
    init_database(db_path=db_path)
    acct = create_account(name="Stamp Checking", account_type="checking", db_path=db_path)
    create_transaction(
        account_id=acct["id"],
        posted_date="2026-05-10",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=1500.0,
        category="opening",
        reconciled=True,
        db_path=db_path,
    )
    exported = export_backup_dict(db_path=db_path)
    assert exported["schema"] == "ebenezer_backup_v1"
    assert exported["backup_schema_revision"] == 1
    assert isinstance(exported["backup_schema_revision"], int)
    assert not isinstance(exported["backup_schema_revision"], bool)

    # Archive converters also stamp canonical schema & revision 1
    md_converted = convert_moneydance_to_backup_dict(
        {
            "all_items": [
                {"obj_type": "curr", "id": "usd", "currid": "USD", "type": "c", "dec": "2"},
                {"obj_type": "acct", "id": "b1", "type": "b", "name": "MD Checking", "currid": "usd", "sbal": "10000"},
            ]
        }
    )
    assert md_converted["schema"] == "ebenezer_backup_v1"
    assert md_converted["backup_schema_revision"] == 1

    qk_converted = convert_quicken_to_backup_dict(
        "Date,Account,Account_Type,Payee,Category,Amount\n2026-05-01,QK Checking,checking,Opening,opening,500.00\n"
    )
    assert qk_converted["schema"] == "ebenezer_backup_v1"
    assert qk_converted["backup_schema_revision"] == 1

    with TestClient(app) as client:
        api_exp = client.get("/api/backup/export")
        assert api_exp.status_code == 200
        api_doc = api_exp.json()
        assert api_doc["schema"] == "ebenezer_backup_v1"
        assert api_doc["backup_schema_revision"] == 1


def test_golden_v0100_fixture_completeness_and_zero_legacy_shims() -> None:
    backups_dir = GOLDEN_V0100_BACKUP_PATH.parent
    fixture_files = sorted(p.name for p in backups_dir.glob("*.json"))
    assert fixture_files == ["v0100_clean_household.json"], (
        f"Expected strictly clean v0.10.0 golden fixture (zero pre-0.10.0 legacy fixtures): {fixture_files}"
    )

    raw_text = GOLDEN_V0100_BACKUP_PATH.read_text(encoding="utf-8")
    for secret_tok in ("simplefin.org", "https://", "http://", "access_url", "passcode", "WC1-"):
        assert secret_tok not in raw_text

    doc = _load_golden_v0100_backup()
    assert doc["schema"] == "ebenezer_backup_v1"
    assert doc["backup_schema_revision"] == 1
    assert doc["app_version"] == "0.10.0"
    assert doc["spot_prices"] == [["MD_PRIV_REIT", "2026-06-12", 52.4]]

    tables = doc["tables"]
    assert len(BACKUP_EXPORT_TABLES) == 12
    assert BACKUP_EXPORT_TABLES[-1] == "report_configs"
    v0100_tables = tuple(
        tbl for tbl in BACKUP_EXPORT_TABLES if tbl != "report_configs"
    )
    assert set(tables.keys()) == set(v0100_tables)
    for tbl in v0100_tables:
        assert isinstance(tables[tbl], list) and len(tables[tbl]) >= 1, f"Table {tbl} must be non-empty"

    # Primary + secondary portfolios
    port_ids = {p["id"] for p in tables["portfolios"]}
    assert "primary" in port_ids and len(port_ids) == 2
    prim_port = next(p for p in tables["portfolios"] if p["id"] == "primary")
    assert prim_port["strategy_source"].startswith("saved:")

    # All 10 canonical account types + closed + employer plan + Inherited IRA metadata
    accts = tables["accounts"]
    observed_types = {a["account_type"] for a in accts}
    assert observed_types == set(VALID_ACCOUNT_TYPES)
    assert any(a["is_closed"] == 1 for a in accts)
    assert any(a["is_employer_plan"] == 1 for a in accts)
    inh_accts = [a for a in accts if a["is_inherited"] == 1]
    assert len(inh_accts) == 1
    assert inh_accts[0]["inherited_rule"] == "ten_year_annual_rmd"
    assert inh_accts[0]["inherited_death_year"] == 2023
    assert inh_accts[0]["inherited_final_year"] == 2033
    assert inh_accts[0]["inherited_initial_divisor"] == pytest.approx(29.6)

    # Regular, split, paired-transfer, reconciled, downloaded, and superseded transactions
    txs = tables["transactions"]
    assert any(t["tx_type"] == "cash_in" and t["category"] == "salary" for t in txs)
    assert any(t["is_split"] == 1 and t["category"] == "split" for t in txs)
    assert any(t["tx_type"] == "transfer" and t["transfer_tx_id"] is not None for t in txs)
    assert any(t["reconciled"] == 1 for t in txs)
    assert any(t["entry_source"] == "downloaded" and t["raw_statement_fingerprint"] for t in txs)
    assert any(
        t["reconcile_status"] == "superseded" and t["superseded_by_tx_id"] is not None for t in txs
    )
    assert len(tables["transaction_splits"]) == 3
    assert any(sp["transfer_account_id"] is not None and sp["transfer_tx_id"] is not None for sp in tables["transaction_splits"])

    # CapEx covers register_linked, standard with funding_account_id, and future QCD
    capex_rows = tables["capex_items"]
    assert any(c["origin_type"] == "register_linked" and c["linked_transaction_id"] is not None for c in capex_rows)
    assert any(c["funding_source"] == "standard" and c["funding_account_id"] is not None for c in capex_rows)
    assert any(c["funding_source"] == "qcd" and c["cost"] == pytest.approx(-6000.0) for c in capex_rows)


def test_golden_v0100_four_mode_lossless_restore_and_preview_parity(tmp_path: Path) -> None:
    golden = _load_golden_v0100_backup()
    golden_snapshot = copy.deepcopy(golden)

    # 1. Preview parity (`preview_backup_import_dict` + `POST /api/backup/preview-import`)
    preview = preview_backup_import_dict(golden)
    assert golden == golden_snapshot, "preview_backup_import_dict must not mutate input dict"
    assert preview["source_format"] == "ebenezer_json"
    assert preview["requires_account_selection"] is False
    assert preview["total_account_count"] == 13
    assert preview["active_account_count"] == 12
    assert preview["inactive_or_hidden_count"] == 1
    preview_by_name = {a["name"]: a for a in preview["accounts"]}

    # 2. Mode 1: `replace` restore + ledger & dashboard parity
    replace_db = tmp_path / "replace.db"
    init_database(db_path=replace_db)
    ensure_market_data_seeded(db_path=replace_db)
    rep_counts = import_backup_dict(golden, db_path=replace_db, import_mode="replace")
    assert golden == golden_snapshot, "import_backup_dict must not mutate caller dict"
    assert rep_counts["accounts"] == 13
    assert rep_counts["transactions"] == len(golden["tables"]["transactions"])
    assert rep_counts["transaction_splits"] == 3
    assert rep_counts["capex_items"] == 3
    assert rep_counts["portfolios"] == 2
    assert rep_counts["portfolio_sleeves"] == 4
    assert rep_counts["saved_strategies"] == 1
    assert rep_counts["category_rules"] == 4
    assert rep_counts["payee_rules"] == len(golden["tables"]["payee_rules"]) == 3

    ledgers_rep = compute_account_ledgers(db_path=replace_db)
    ledger_by_name = {a["name"]: a for a in ledgers_rep["accounts"]}
    assert ledger_by_name["Household Operating Checking"]["superseded_transaction_count"] == 1
    assert set(ledger_by_name.keys()) == set(preview_by_name.keys())
    for acct_name, prev_acct in preview_by_name.items():
        led_acct = ledger_by_name[acct_name]
        assert led_acct["cash_balance"] == pytest.approx(prev_acct["cash_balance"], abs=0.01)
        assert len(led_acct["positions"]) == prev_acct["security_count"]
        assert bool(led_acct["is_closed"]) is bool(prev_acct["default_is_closed"])

    # Archive spot price for MD_PRIV_REIT ($52.40 * 150 shares = $7,860.00) valued accurately
    sat_positions = {p["ticker"]: p for p in ledger_by_name["Satellite Education Brokerage"]["positions"]}
    assert sat_positions["MD_PRIV_REIT"]["shares"] == pytest.approx(150.0)
    assert sat_positions["MD_PRIV_REIT"]["live_price"] == pytest.approx(52.40)
    assert sat_positions["MD_PRIV_REIT"]["market_value"] == pytest.approx(150.0 * 52.40)

    prof_rep = get_user_profile(db_path=replace_db)
    assert prof_rep["person_1_name"] == "Elena"
    assert prof_rep["person_2_name"] == "Marcus"
    assert prof_rep["user_timezone"] == "America/Denver"
    assert prof_rep["state_tax_rate"] == pytest.approx(4.4)

    # Re-export from restored DB preserves backup_schema_revision == 1 and identical balances
    re_exported = export_backup_dict(db_path=replace_db)
    assert re_exported["schema"] == "ebenezer_backup_v1"
    assert re_exported["backup_schema_revision"] == 1
    assert len(re_exported["tables"]["accounts"]) == 13
    assert len(re_exported["tables"]["transactions"]) == len(golden["tables"]["transactions"])
    assert len(re_exported["tables"]["transaction_splits"]) == 3

    # 3. Mode 2: `new_file` restore via FastAPI `POST /api/backup/import` (+ `POST /api/backup/preview-import`)
    with TestClient(app) as client:
        api_prev = client.post("/api/backup/preview-import", json=golden)
        assert api_prev.status_code == 200
        assert api_prev.json() == preview

        nf_resp = client.post(
            "/api/backup/import",
            json={
                "import_mode": "new_file",
                "new_datafile_name": "Golden New File",
                "payload": golden,
            },
        )
        assert nf_resp.status_code == 200, nf_resp.text
        nf_body = nf_resp.json()
        assert nf_body["imported"] is True
        assert nf_body["import_mode"] == "new_file"
        assert nf_body["row_counts"]["accounts"] == 13
        assert nf_body["datafile"]["display_name"] == "Golden New File"

        dash_resp = client.get("/api/dashboard")
        assert dash_resp.status_code == 200
        dash = dash_resp.json()
        assert dash["user_profile"]["person_1_name"] == "Elena"
        assert len(dash["widgets"]["account_registers"]["accounts"]) == 13

    # 4. Mode 3: `merge` into an existing non-empty household (plus idempotent second merge)
    merge_db = tmp_path / "merge.db"
    init_database(db_path=merge_db)
    ensure_market_data_seeded(db_path=merge_db)
    update_user_profile(
        {"person_1_name": "Existing Owner", "state": "TX", "state_tax_rate": 0.0},
        db_path=merge_db,
    )
    local_acct = create_account(name="Local Pre-Existing Checking", account_type="checking", db_path=merge_db)
    create_transaction(
        account_id=local_acct["id"],
        posted_date="2026-02-01",
        tx_type="opening_cash",
        payee="Local Opening",
        amount=5000.0,
        category="opening",
        reconciled=True,
        db_path=merge_db,
    )
    m1 = import_backup_dict(golden, db_path=merge_db, import_mode="merge")
    assert m1["accounts"] == 13
    assert m1["transactions"] == len(golden["tables"]["transactions"])
    assert m1["transaction_splits"] == 3
    assert m1["capex_items"] == 3
    assert m1["skipped_duplicates"] == 0
    # Existing profile preserved on merge
    assert get_user_profile(db_path=merge_db)["person_1_name"] == "Existing Owner"
    assert len(list_portfolios(db_path=merge_db)) == 2
    assert len(list_saved_strategies(db_path=merge_db)) == 1

    ledgers_m1 = {a["name"]: a for a in compute_account_ledgers(db_path=merge_db)["accounts"]}
    assert len(ledgers_m1) == 14
    assert ledgers_m1["Local Pre-Existing Checking"]["cash_balance"] == pytest.approx(5000.0)
    for acct_name, prev_acct in preview_by_name.items():
        assert ledgers_m1[acct_name]["cash_balance"] == pytest.approx(prev_acct["cash_balance"], abs=0.01)

    # Second merge is 100% idempotent via SHA-256 fingerprint deduplication
    m2 = import_backup_dict(golden, db_path=merge_db, import_mode="merge")
    assert m2["accounts"] == 0
    assert m2["transactions"] == 0
    assert m2["transaction_splits"] == 0
    assert m2["capex_items"] == 0
    assert m2["skipped_duplicates"] == len(golden["tables"]["transactions"])

    # 5. Mode 4: `replace_accounts` (both preserve_category_rules=False and preserve_category_rules=True)
    ra_db = tmp_path / "replace_accounts.db"
    init_database(db_path=ra_db)
    ensure_market_data_seeded(db_path=ra_db)
    update_user_profile({"person_1_name": "Kept Profile Name"}, db_path=ra_db)
    old_a = create_account(name="Wiped Old Account", account_type="checking", db_path=ra_db)
    old_tx = create_transaction(
        account_id=old_a["id"],
        posted_date="2026-01-10",
        tx_type="cash_out",
        payee="Old Roof Tx",
        amount=-9000.0,
        category="capex",
        reconciled=True,
        db_path=ra_db,
    )
    assert any(c["linked_transaction_id"] == old_tx["id"] for c in list_capex_items(db_path=ra_db))
    create_category_rule("custom_kept_cat", "discretionary", annual_max_dollars=1200.0, db_path=ra_db)
    upsert_payee_rule(match_pattern="kept merchant", category="groceries", db_path=ra_db)

    # With preserve_category_rules=True, custom_kept_cat and kept merchant survive alongside golden rules
    ra_kept = import_backup_dict(
        golden,
        db_path=ra_db,
        import_mode="replace_accounts",
        preserve_category_rules=True,
    )
    assert ra_kept["accounts"] == 13
    assert get_user_profile(db_path=ra_db)["person_1_name"] == "Kept Profile Name"
    cat_keys_kept = {r["category_key"] for r in list_category_rules(db_path=ra_db)}
    assert "custom_kept_cat" in cat_keys_kept and "groceries" in cat_keys_kept
    payee_pats_kept = {r["match_pattern"] for r in list_payee_rules(db_path=ra_db)}
    assert "kept merchant" in payee_pats_kept and "valley market" in payee_pats_kept
    # Pre-existing register_linked CapEx detached cleanly to pre_existing_asset
    detached_cx = list_capex_items(db_path=ra_db)
    assert len(detached_cx) == 1
    assert detached_cx[0]["origin_type"] == "pre_existing_asset"
    assert detached_cx[0]["linked_transaction_id"] is None

    # With preserve_category_rules=False, stale category_rules and payee_rules are replaced cleanly
    import_backup_dict(
        golden,
        db_path=ra_db,
        import_mode="replace_accounts",
        preserve_category_rules=False,
    )
    cat_keys_wiped = {r["category_key"] for r in list_category_rules(db_path=ra_db)}
    assert "custom_kept_cat" not in cat_keys_wiped and "groceries" in cat_keys_wiped
    payee_pats_wiped = {r["match_pattern"] for r in list_payee_rules(db_path=ra_db)}
    assert "kept merchant" not in payee_pats_wiped and "valley market" in payee_pats_wiped


def test_omitted_revision_defaults_to_1_without_mutating_input(tmp_path: Path) -> None:
    golden_no_rev = _load_golden_v0100_backup()
    del golden_no_rev["backup_schema_revision"]
    caller_copy = copy.deepcopy(golden_no_rev)

    migrated = migrate_backup_dict(golden_no_rev)
    assert "backup_schema_revision" not in golden_no_rev
    assert golden_no_rev == caller_copy
    assert migrated["backup_schema_revision"] == 1

    prev = preview_backup_import_dict(golden_no_rev)
    assert prev["total_account_count"] == 13
    assert "backup_schema_revision" not in golden_no_rev

    db_path = tmp_path / "omitted_rev.db"
    init_database(db_path=db_path)
    ensure_market_data_seeded(db_path=db_path)
    counts = import_backup_dict(golden_no_rev, db_path=db_path, import_mode="replace")
    assert counts["accounts"] == 13
    assert "backup_schema_revision" not in golden_no_rev

    with TestClient(app) as client:
        r_prev = client.post("/api/backup/preview-import", json=golden_no_rev)
        assert r_prev.status_code == 200
        assert r_prev.json()["total_account_count"] == 13

        r_imp = client.post("/api/backup/import", json=golden_no_rev)
        assert r_imp.status_code == 200
        assert r_imp.json()["row_counts"]["accounts"] == 13


@pytest.mark.parametrize(
    "bad_revision",
    [0, -1, -42, True, False, "1", "v1", 1.0, 1.5, None, [1], {"rev": 1}],
)
def test_invalid_revisions_rejected_across_python_and_http_400_zero_mutation(
    bad_revision: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "invalid_rev_guard.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    init_database(db_path=db_file)
    sentinel_acct = create_account(name="Untouched Sentinel", account_type="checking", db_path=db_file)
    create_transaction(
        account_id=sentinel_acct["id"],
        posted_date="2026-05-01",
        tx_type="opening_cash",
        payee="Sentinel Balance",
        amount=777.77,
        category="opening",
        reconciled=True,
        db_path=db_file,
    )
    rev_before = int(get_system_state(db_path=db_file)["state_revision"])

    bad_payload: Dict[str, Any] = {
        "schema": "ebenezer_backup_v1",
        "backup_schema_revision": bad_revision,
        "tables": {"accounts": [], "transactions": []},
    }

    with pytest.raises(ValueError, match="backup_schema_revision"):
        migrate_backup_dict(bad_payload)
    with pytest.raises(ValueError, match="backup_schema_revision"):
        preview_backup_import_dict(bad_payload)
    with pytest.raises(ValueError, match="backup_schema_revision"):
        import_backup_dict(bad_payload, db_path=db_file, import_mode="replace")

    with TestClient(app) as client:
        df_before = client.get("/api/datafiles").json()

        r_prev = client.post("/api/backup/preview-import", json=bad_payload)
        assert r_prev.status_code == 400
        assert "backup_schema_revision" in r_prev.json()["detail"]

        for mode in ("replace", "merge", "replace_accounts", "new_file"):
            r_imp = client.post(
                "/api/backup/import",
                json={
                    "import_mode": mode,
                    "new_datafile_name": "Should Roll Back",
                    "payload": bad_payload,
                },
            )
            assert r_imp.status_code == 400
            assert "backup_schema_revision" in r_imp.json()["detail"]

        df_after = client.get("/api/datafiles").json()
        assert df_after["active_slug"] == df_before["active_slug"]
        assert [f["slug"] for f in df_after["files"]] == [f["slug"] for f in df_before["files"]]

    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev_before
    accts_after = compute_account_ledgers(db_path=db_file)["accounts"]
    assert len(accts_after) == 1
    assert accts_after[0]["name"] == "Untouched Sentinel"
    assert accts_after[0]["cash_balance"] == pytest.approx(777.77)


@pytest.mark.parametrize("future_rev", [2, 99])
def test_future_revision_and_unknown_schema_rejected_with_upgrade_guidance_and_zero_mutation(
    future_rev: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "future_rev_guard.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    init_database(db_path=db_file)
    sentinel_acct = create_account(name="Future Guard Checking", account_type="checking", db_path=db_file)
    create_transaction(
        account_id=sentinel_acct["id"],
        posted_date="2026-05-02",
        tx_type="opening_cash",
        payee="Opening",
        amount=1234.56,
        category="opening",
        reconciled=True,
        db_path=db_file,
    )
    rev_before = int(get_system_state(db_path=db_file)["state_revision"])

    future_payload = {
        "schema": "ebenezer_backup_v1",
        "backup_schema_revision": future_rev,
        "tables": {"accounts": [], "transactions": []},
    }
    unknown_schema_payload = {
        "schema": "ebenezer_backup_v2",
        "backup_schema_revision": 1,
        "tables": {"accounts": [], "transactions": []},
    }

    with pytest.raises(ValueError) as exc_info:
        migrate_backup_dict(future_payload)
    err_msg = str(exc_info.value)
    assert str(future_rev) in err_msg
    assert str(CURRENT_BACKUP_SCHEMA_REVISION) in err_msg
    assert "Upgrade Ebenezer Money" in err_msg

    with pytest.raises(ValueError, match="Unsupported backup schema 'ebenezer_backup_v2'"):
        migrate_backup_dict(unknown_schema_payload)

    raw_future_bytes = json.dumps(future_payload).encode("utf-8")
    b64_future = base64.b64encode(raw_future_bytes).decode("ascii")

    with TestClient(app) as client:
        for candidate, expected_substr in (
            (future_payload, "Upgrade Ebenezer Money"),
            (unknown_schema_payload, "ebenezer_backup_v2"),
        ):
            p_res = client.post("/api/backup/preview-import", json=candidate)
            assert p_res.status_code == 400
            assert expected_substr in p_res.json()["detail"]
            assert "backup_schema_revision" in p_res.json()["diagnostic_report"]

            i_res = client.post("/api/backup/import", json=candidate)
            assert i_res.status_code == 400
            assert expected_substr in i_res.json()["detail"]

        # Multipart upload and base64 channels share the exact same HTTP 400 boundary
        mp_prev = client.post(
            "/api/backup/preview-import",
            files={"file": ("future_backup.json", raw_future_bytes, "application/json")},
        )
        assert mp_prev.status_code == 400
        assert "Upgrade Ebenezer Money" in mp_prev.json()["detail"]

        b64_imp = client.post(
            "/api/backup/import",
            json={"filename": "future_backup.json", "raw_bytes_b64": b64_future},
        )
        assert b64_imp.status_code == 400
        assert "Upgrade Ebenezer Money" in b64_imp.json()["detail"]

    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev_before
    assert len(list_transactions(db_path=db_file)) == 1


def test_sequential_forward_migration_chain_immutability_and_broken_chain_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    execution_order: List[str] = []

    def _mig_1_to_2(doc: Dict[str, Any]) -> Dict[str, Any]:
        assert doc.get("backup_schema_revision", 1) == 1
        execution_order.append("1->2")
        for acct in doc["tables"].get("accounts", []):
            acct["notes"] = f"{acct.get('notes') or ''}[mig2]".strip()
        return doc

    def _mig_2_to_3(doc: Dict[str, Any]) -> Dict[str, Any]:
        assert doc["backup_schema_revision"] == 2
        execution_order.append("2->3")
        for acct in doc["tables"].get("accounts", []):
            acct["institution"] = f"{acct.get('institution') or 'Bank'} (v3)"
        return doc

    chain_1_to_3 = (
        (1, 2, _mig_1_to_2),
        (2, 3, _mig_2_to_3),
    )

    rev1_input = {
        "schema": "ebenezer_backup_v1",
        "backup_schema_revision": 1,
        "tables": {
            "accounts": [
                {
                    "id": 1,
                    "name": "Migrated Checking",
                    "account_type": "checking",
                    "owner": "person_1",
                    "institution": "Credit Union",
                    "notes": "orig",
                }
            ],
            "transactions": [
                {
                    "id": 1,
                    "account_id": 1,
                    "posted_date": "2026-04-01",
                    "tx_type": "opening_cash",
                    "payee": "Opening",
                    "amount": 2500.0,
                    "category": "opening",
                    "reconciled": 1,
                }
            ],
        },
    }
    rev1_caller_snapshot = copy.deepcopy(rev1_input)

    # 1. Full chain 1 -> 2 -> 3
    out_v3 = migrate_backup_dict(rev1_input, migrators=chain_1_to_3, current_revision=3)
    assert execution_order == ["1->2", "2->3"]
    assert out_v3["backup_schema_revision"] == 3
    assert out_v3["tables"]["accounts"][0]["notes"] == "orig[mig2]"
    assert out_v3["tables"]["accounts"][0]["institution"] == "Credit Union (v3)"
    # Caller's nested dict was never mutated
    assert rev1_input == rev1_caller_snapshot

    # 2. Omitted revision defaults to 1 and runs full chain 1 -> 2 -> 3
    execution_order.clear()
    omitted_rev_input = copy.deepcopy(rev1_input)
    del omitted_rev_input["backup_schema_revision"]
    out_from_omitted = migrate_backup_dict(
        omitted_rev_input, migrators=chain_1_to_3, current_revision=3
    )
    assert execution_order == ["1->2", "2->3"]
    assert out_from_omitted["backup_schema_revision"] == 3
    assert "backup_schema_revision" not in omitted_rev_input

    # 3. Mid-chain archive already at rev 2 skips 1->2 and runs only 2->3
    execution_order.clear()
    rev2_input = copy.deepcopy(rev1_input)
    rev2_input["backup_schema_revision"] = 2
    out_from_v2 = migrate_backup_dict(rev2_input, migrators=chain_1_to_3, current_revision=3)
    assert execution_order == ["2->3"]
    assert out_from_v2["backup_schema_revision"] == 3
    assert out_from_v2["tables"]["accounts"][0]["notes"] == "orig"
    assert out_from_v2["tables"]["accounts"][0]["institution"] == "Credit Union (v3)"

    # 4. Current-revision archive (rev 3) runs 0 migrators and still returns an isolated deep copy
    execution_order.clear()
    rev3_input = copy.deepcopy(out_v3)
    out_from_v3 = migrate_backup_dict(rev3_input, migrators=chain_1_to_3, current_revision=3)
    assert execution_order == []
    assert out_from_v3 == rev3_input
    assert out_from_v3 is not rev3_input
    assert out_from_v3["tables"]["accounts"] is not rev3_input["tables"]["accounts"]

    # 5. End-to-end preview + SQLite restore when simulated future app runs rev 3
    def _patched_migrate(state_dict: Any) -> Dict[str, Any]:
        return migrate_backup_dict(state_dict, migrators=chain_1_to_3, current_revision=3)

    monkeypatch.setattr(wc_backup_io, "migrate_backup_dict", _patched_migrate)
    monkeypatch.setattr("ebenezer.moneydance_import.migrate_backup_dict", _patched_migrate)

    prev_mig = preview_backup_import_dict(rev1_input)
    assert prev_mig["accounts"][0]["institution"] == "Credit Union (v3)"
    assert rev1_input == rev1_caller_snapshot

    mig_db = tmp_path / "migrated_v3.db"
    init_database(db_path=mig_db)
    import_backup_dict(rev1_input, db_path=mig_db, import_mode="replace")
    restored_acct = compute_account_ledgers(db_path=mig_db)["accounts"][0]
    assert restored_acct["notes"] == "orig[mig2]"
    assert restored_acct["institution"] == "Credit Union (v3)"
    assert restored_acct["cash_balance"] == pytest.approx(2500.0)

    # 6. Fail-fast rejection on non-contiguous, duplicate, pre-v1 (rev 0), or corrupt migrator chains
    with pytest.raises(ValueError, match="missing migrator for revision 2 -> 3"):
        migrate_backup_dict(rev1_input, migrators=((1, 2, _mig_1_to_2),), current_revision=3)

    with pytest.raises(ValueError, match=r"Non-contiguous backup migrator \(1 -> 3\)"):
        migrate_backup_dict(rev1_input, migrators=((1, 3, _mig_1_to_2),), current_revision=3)

    with pytest.raises(ValueError, match="expected positive integers >= 1"):
        migrate_backup_dict(rev1_input, migrators=((0, 1, _mig_1_to_2),), current_revision=1)

    with pytest.raises(ValueError, match=r"Non-contiguous backup migrator \(2 -> 1\)"):
        migrate_backup_dict(rev1_input, migrators=((2, 1, _mig_1_to_2),), current_revision=2)

    with pytest.raises(ValueError, match="Duplicate backup migrator registered for revision 1 -> 2"):
        migrate_backup_dict(
            rev1_input,
            migrators=((1, 2, _mig_1_to_2), (1, 2, _mig_1_to_2)),
            current_revision=2,
        )

    with pytest.raises(ValueError, match="returned an invalid payload"):
        migrate_backup_dict(
            rev1_input,
            migrators=((1, 2, lambda _d: {"schema": "ebenezer_backup_v1"}),),
            current_revision=2,
        )

    with pytest.raises(ValueError, match="altered 'schema'"):
        migrate_backup_dict(
            rev1_input,
            migrators=((1, 2, lambda _d: {"schema": "tampered", "tables": {}}),),
            current_revision=2,
        )
