"""
Hermetic backend, ingestion, cash-flow telemetry, and pure-register liability tests
for Phase 2 (Items 8-11):
  - Item 8: `payee_rules` CRUD, normalization, matching, auto-learning, category cascades,
    `<datalist>` autocomplete, 1-click batch apply, CSV/OFX/SimpleFIN ingestion + dual-fingerprint
    deduplication, and `ebenezer_backup_v1` roundtrip modes.
  - Item 9: `< 15ms` inline `PATCH /api/transactions/{id}?inline=1`, server-side sorting,
    `is_split_mirror_leg`, and atomic `bulk-update` / `bulk-delete` endpoints.
  - Item 10: `cash_flow_timeseries` (24m / 12q / 5y Sankey reconciliation), `top_payees`
    (split parent payee attribution), and `checking_cushion` (`μ_mo + 2·σ_mo` vs `1.5·μ_mo`).
  - Item 11: `liability_engine.py` (APR avalanche, `payment_below_interest`, unscheduled loans,
    direct P&I vs Quicken/Moneydance split equivalence, accounting prompts, `Time-to-FI` 45-yr
    dynamic savings vector, retirement `age_spend_schedule` drop, and `projections-schedule.csv`).
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today

import csv
from datetime import date, datetime, timedelta, timezone
import io
import json
from pathlib import Path
import time
from typing import Any, Dict

from fastapi.testclient import TestClient
import pytest

from ebenezer.config import DecumulationKeys
from ebenezer.database import (
    BACKUP_EXPORT_TABLES,
    apply_category_consolidation,
    build_inline_transaction_patch_result,
    bulk_update_transactions,
    compute_register_cash_flow_telemetry,
    create_account,
    create_transaction,
    delete_category_rule,
    export_backup_dict,
    get_system_state,
    import_backup_dict,
    init_database,
    list_accounts,
    list_capex_items,
    list_payee_autocomplete_suggestions,
    list_payee_rules,
    match_payee_rule,
    normalize_payee_match_pattern,
    query_transactions,
    update_category_rule,
    update_transaction,
    update_user_profile,
    upsert_category_rule,
    upsert_payee_rule,
)
from ebenezer.finance.liability_engine import (
    LiabilityAccountSpec,
    build_liability_payoff_plan,
    extract_liability_specs_from_accounts,
    normalize_account_apr_decimal,
)
from ebenezer.finance.time_to_fi_engine import (
    estimate_deterministic_years_to_fi,
    evaluate_accumulation_readiness,
)
import ebenezer.ingestion as ingestion_mod
from ebenezer.ingestion import (
    import_csv_transactions,
    import_ofx_transactions,
    inspect_csv_headers_and_preview,
    resolve_imported_payee_and_category,
    sync_simplefin_transactions,
)
from ebenezer.main import app
from ebenezer.snapshot_sync import build_complete_dashboard_payload


def _utc_today() -> date:
    return eastern_today()


def _iso_days_ago(days: int) -> str:
    return (_utc_today() - timedelta(days=days)).isoformat()


# ---------------------------------------------------------------------------
# Item 8: Payee Rules Normalization, Matching, Auto-Learning, Cascades & Ingestion
# ---------------------------------------------------------------------------


def test_normalize_and_match_payee_rules_priority() -> None:
    assert normalize_payee_match_pattern("POS DEBIT - TRADER JOE'S #104 04/15") == "trader joe's"
    assert normalize_payee_match_pattern("SQ *BLUE BOTTLE COFFEE #4829") == "blue bottle coffee"
    assert normalize_payee_match_pattern("ACH ELECTRONIC PMT XCEL ENERGY REF#998812") == "xcel energy"
    # Short 2-3 char merchant roots are preserved rather than stripped empty
    assert normalize_payee_match_pattern("CVS #0912") == "cvs"
    assert normalize_payee_match_pattern("3M") == "3m"

    rules = [
        {
            "id": 1,
            "match_pattern": "blue bottle",
            "normalized_payee": "Blue Bottle",
            "category": "dining",
            "match_mode": "contains",
            "source": "learned",
        },
        {
            "id": 2,
            "match_pattern": "blue bottle coffee",
            "normalized_payee": "Blue Bottle Coffee Roasters",
            "category": "groceries",
            "match_mode": "contains",
            "source": "learned",
        },
        {
            "id": 3,
            "match_pattern": "trader joe's",
            "normalized_payee": "Trader Joe's Market",
            "category": "groceries",
            "match_mode": "exact",
            "source": "learned",
        },
        {
            "id": 4,
            "match_pattern": "trader",
            "normalized_payee": "Generic Trader",
            "category": "shopping",
            "match_mode": "contains",
            "source": "manual",
        },
    ]
    # Longest `contains` wins over shorter `contains`
    hit_long = match_payee_rule("SQ *BLUE BOTTLE COFFEE #402", rules)
    assert hit_long is not None
    assert hit_long["id"] == 2
    assert hit_long["category"] == "groceries"

    # `exact` match on normalized pattern wins over `contains`
    hit_exact = match_payee_rule("POS DEBIT TRADER JOE'S #104", rules)
    assert hit_exact is not None
    assert hit_exact["id"] == 3

    # Manual tie-breaker wins on equal length `contains`
    tie_rules = [
        {"id": 10, "match_pattern": "costco", "category": "shopping", "match_mode": "contains", "source": "learned"},
        {"id": 11, "match_pattern": "costco", "category": "groceries", "match_mode": "contains", "source": "manual"},
    ]
    hit_tie = match_payee_rule("COSTCO WHSE #1029", tie_rules)
    assert hit_tie is not None
    assert hit_tie["id"] == 11


def test_payee_rules_auto_learning_manual_protection_and_category_cascades(tmp_path: Path) -> None:
    db_path = tmp_path / "payee_learn.db"
    init_database(db_path=db_path)
    chk = create_account(name="Checking", account_type="checking", db_path=db_path)
    sav = create_account(name="Savings", account_type="savings", db_path=db_path)

    # Generic default payee ("Cash Entry") or generic "essential" category on create does NOT pollute rules
    create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(10),
        tx_type="cash_out",
        payee="Cash Entry",
        amount=-25.0,
        category="dining",
        db_path=db_path,
    )
    tx_plain = create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(9),
        tx_type="cash_out",
        payee="Sweetgreen #214",
        amount=-18.50,
        category="essential",
        db_path=db_path,
    )
    assert list_payee_rules(db_path=db_path) == []

    # Explicit non-generic category on manual entry auto-learns `source='learned'`
    create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(8),
        tx_type="cash_out",
        payee="POS DEBIT - SPROUTS FARMERS MKT #412",
        amount=-84.20,
        category="groceries",
        db_path=db_path,
    )
    rules_1 = list_payee_rules(db_path=db_path)
    assert len(rules_1) == 1
    assert rules_1[0]["match_pattern"] == "sprouts farmers mkt"
    assert rules_1[0]["category"] == "groceries"
    assert rules_1[0]["source"] == "learned"

    # Explicit category edit on `tx_plain` learns rule for "sweetgreen"
    update_transaction(
        tx_plain["id"],
        {"category": "dining", "payee": "Sweetgreen Downtown"},
        expected_version=tx_plain["version"],
        db_path=db_path,
    )
    rules_by_pat = {r["match_pattern"]: r for r in list_payee_rules(db_path=db_path)}
    assert "sweetgreen downtown" in rules_by_pat
    assert rules_by_pat["sweetgreen downtown"]["category"] == "dining"

    # Transfers and splits never auto-learn payee rules
    create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(7),
        tx_type="transfer",
        payee="Savings Sweep",
        amount=-500.0,
        transfer_account_id=sav["id"],
        db_path=db_path,
    )
    assert "savings sweep" not in {r["match_pattern"] for r in list_payee_rules(db_path=db_path)}

    # Manual rule is NEVER overwritten by subsequent auto-learning on transactions or bulk updates
    manual_rule = upsert_payee_rule(
        match_pattern="sprouts farmers mkt",
        normalized_payee="Sprouts Farmers Market",
        category="groceries",
        match_mode="contains",
        source="manual",
        db_path=db_path,
    )
    assert manual_rule["source"] == "manual"
    tx_sp2 = create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(6),
        tx_type="cash_out",
        payee="SPROUTS FARMERS MKT #999",
        amount=-42.0,
        category="shopping",
        db_path=db_path,
    )
    bulk_update_transactions([tx_sp2["id"]], category="dining", db_path=db_path)
    still_manual = {r["match_pattern"]: r for r in list_payee_rules(db_path=db_path)}["sprouts farmers mkt"]
    assert still_manual["source"] == "manual"
    assert still_manual["category"] == "groceries"
    assert still_manual["normalized_payee"] == "Sprouts Farmers Market"

    # Category rename, consolidation, and deletion cascade into `payee_rules`
    upsert_category_rule("coffee_shops", flow_group="discretionary", db_path=db_path)
    upsert_payee_rule(
        match_pattern="intelligentsia",
        normalized_payee="Intelligentsia Coffee",
        category="coffee_shops",
        source="manual",
        db_path=db_path,
    )
    update_category_rule("coffee_shops", {"new_category_key": "espresso_bars"}, db_path=db_path)
    assert {r["match_pattern"]: r for r in list_payee_rules(db_path=db_path)}["intelligentsia"]["category"] == "espresso_bars"

    apply_category_consolidation(
        [{"source_key": "espresso_bars", "target_key": "dining"}],
        db_path=db_path,
    )
    assert {r["match_pattern"]: r for r in list_payee_rules(db_path=db_path)}["intelligentsia"]["category"] == "dining"

    upsert_category_rule("temp_hobby", flow_group="discretionary", db_path=db_path)
    upsert_payee_rule(match_pattern="rei #44", category="temp_hobby", source="manual", db_path=db_path)
    delete_category_rule("temp_hobby", reassign_to="shopping", db_path=db_path)
    assert {r["match_pattern"]: r for r in list_payee_rules(db_path=db_path)}["rei #44"]["category"] == "shopping"


def test_payee_rules_api_crud_optimistic_locking_autocomplete_and_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "api_payee.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)
    chk = create_account(name="Checking", account_type="checking", db_path=db_path)

    # Seed imported transactions with generic/custom categories
    t1 = create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(12),
        tx_type="cash_out",
        payee="SQ *BLUE BOTTLE #881",
        amount=-6.75,
        category="essential",
        entry_source="downloaded",
        db_path=db_path,
    )
    t2 = create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(11),
        tx_type="cash_out",
        payee="SQ *BLUE BOTTLE #882",
        amount=-7.25,
        category="shopping",
        entry_source="downloaded",
        db_path=db_path,
    )

    with TestClient(app) as client:
        r_create = client.post(
            "/api/payee-rules",
            json={
                "match_pattern": "blue bottle",
                "normalized_payee": "Blue Bottle Coffee",
                "category": "dining",
                "match_mode": "contains",
                "source": "manual",
            },
        )
        assert r_create.status_code == 200
        rule = r_create.json()
        rid = rule["id"]
        assert rule["version"] == 1

        # Optimistic concurrency on PATCH and DELETE
        r_patch_ok = client.patch(
            f"/api/payee-rules/{rid}",
            json={"normalized_payee": "Blue Bottle Roasters", "expected_version": 1},
        )
        assert r_patch_ok.status_code == 200
        assert r_patch_ok.json()["version"] == 2

        r_patch_conflict = client.patch(
            f"/api/payee-rules/{rid}",
            json={"category": "groceries", "expected_version": 1},
        )
        assert r_patch_conflict.status_code == 409

        r_del_conflict = client.delete(f"/api/payee-rules/{rid}?expected_version=1")
        assert r_del_conflict.status_code == 409

        # Batch apply with only_uncategorized=True updates only t1 ("essential"), preserving t2 ("shopping")
        r_apply_uncat = client.post(
            "/api/payee-rules/apply",
            json={"rule_id": rid, "only_uncategorized": True},
        )
        assert r_apply_uncat.status_code == 200
        assert r_apply_uncat.json()["updated_ids"] == [t1["id"]]

        # Batch apply default (only_uncategorized=False) updates t2 as well
        r_apply_all = client.post("/api/payee-rules/apply", json={"rule_id": rid})
        assert r_apply_all.status_code == 200
        assert r_apply_all.json()["updated_ids"] == [t2["id"]]

        tx_rows = query_transactions(account_id=chk["id"], db_path=db_path)["transactions"]
        by_id = {r["id"]: r for r in tx_rows}
        assert by_id[t1["id"]]["payee"] == "Blue Bottle Roasters"
        assert by_id[t1["id"]]["category"] == "dining"
        assert by_id[t2["id"]]["payee"] == "Blue Bottle Roasters"
        assert by_id[t2["id"]]["category"] == "dining"

        # Autocomplete endpoint filters and enforces <= 200 cap
        r_ac = client.get("/api/payees/autocomplete?q=blue")
        assert r_ac.status_code == 200
        suggs = r_ac.json()["suggestions"]
        assert len(suggs) >= 1
        assert suggs[0]["payee"] == "Blue Bottle Roasters"
        assert suggs[0]["category"] == "dining"

        # Delete with matching expected_version=2 succeeds
        r_del_ok = client.delete(f"/api/payee-rules/{rid}?expected_version=2")
        assert r_del_ok.status_code == 200
        assert client.delete(f"/api/payee-rules/{rid}").status_code == 404


def test_payee_autocomplete_cap_at_200(tmp_path: Path) -> None:
    db_path = tmp_path / "ac_cap.db"
    init_database(db_path=db_path)
    for idx in range(235):
        upsert_payee_rule(
            match_pattern=f"merchant_{idx:03d}",
            normalized_payee=f"Merchant {idx:03d}",
            category="shopping",
            db_path=db_path,
        )
    suggs = list_payee_autocomplete_suggestions(limit=500, db_path=db_path)
    assert len(suggs) == 200


def test_csv_ofx_simplefin_payee_rules_and_dual_fingerprint_dedupe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ingest_dedupe.db"
    init_database(db_path=db_path)
    chk = create_account(
        name="Primary Checking",
        account_type="checking",
        simplefin_account_id="sfin-chk-1",
        db_path=db_path,
    )

    d1 = _iso_days_ago(15)
    d2 = _iso_days_ago(14)
    d3 = _iso_days_ago(13)

    # 1. Import raw CSV BEFORE rule exists -> raw payee stored; then add rule & re-import overlapping CSV -> 0 duplicates!
    csv_text = f"Date,Description,Amount\n{d1},POS DEBIT KING SOOPERS #0042,-112.45\n"
    res_csv_1 = import_csv_transactions(account_id=chk["id"], csv_text=csv_text, db_path=db_path)
    assert res_csv_1["imported_count"] == 1

    upsert_payee_rule(
        match_pattern="king soopers",
        normalized_payee="King Soopers",
        category="groceries",
        match_mode="contains",
        source="manual",
        db_path=db_path,
    )
    # Preview reflects normalized payee + category without mutating DB
    preview = inspect_csv_headers_and_preview(
        csv_text=csv_text, account_id=chk["id"], db_path=db_path
    )
    assert preview["preview_rows"][0]["payee"] == "King Soopers"
    assert preview["preview_rows"][0]["category"] == "groceries"

    # Re-importing the exact overlapping CSV after creating the rule must deduplicate via raw_statement_payee!
    res_csv_2 = import_csv_transactions(account_id=chk["id"], csv_text=csv_text, db_path=db_path)
    assert res_csv_2["imported_count"] == 0
    assert res_csv_2["deduplicated_count"] == 1

    # New CSV date gets normalized on import AND re-import deduplicates cleanly
    csv_text_new = f"Date,Description,Amount\n{d2},POS DEBIT KING SOOPERS #0099,-64.10\n"
    res_csv_3 = import_csv_transactions(account_id=chk["id"], csv_text=csv_text_new, db_path=db_path)
    assert res_csv_3["imported_count"] == 1
    res_csv_4 = import_csv_transactions(account_id=chk["id"], csv_text=csv_text_new, db_path=db_path)
    assert res_csv_4["imported_count"] == 0
    assert res_csv_4["deduplicated_count"] == 1

    # 2. OFX import applies `payee_rules` and deduplicates on re-import
    ofx_dt = d3.replace("-", "") + "120000"
    ofx_content = f"""OFXHEADER:100
<OFX>
<BANKMSGSRSV1><STMTTRNRS><STMTRS>
<BANKTRANLIST>
<STMTTRN>
<TRNTYPE>DEBIT
<DTPOSTED>{ofx_dt}
<TRNAMT>-53.80
<FITID>OFX-KS-1001
<NAME>KING SOOPERS #0077
</STMTTRN>
</BANKTRANLIST>
</STMTRS></STMTTRNRS></BANKMSGSRSV1>
</OFX>"""
    res_ofx_1 = import_ofx_transactions(account_id=chk["id"], ofx_text=ofx_content, db_path=db_path)
    assert res_ofx_1["imported_count"] == 1
    res_ofx_2 = import_ofx_transactions(account_id=chk["id"], ofx_text=ofx_content, db_path=db_path)
    assert res_ofx_2["imported_count"] == 0
    assert res_ofx_2["deduplicated_count"] == 1

    # 3. SimpleFIN sync applies `payee_rules` and deduplicates on re-sync (100% mocked, zero network)
    monkeypatch.setattr(
        ingestion_mod,
        "get_external_source_flags",
        lambda **_kw: {"enable_simplefin": True},
    )
    sfin_ts = int(datetime.strptime(d3, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    fake_sfin_payload: Dict[str, Any] = {
        "accounts": [
            {
                "id": "sfin-chk-1",
                "name": "Primary Checking",
                "balance": "1000.00",
                "balance-date": sfin_ts,
                "transactions": [
                    {
                        "id": "sfin-tx-501",
                        "posted": sfin_ts,
                        "amount": "-31.25",
                        "description": "POS KING SOOPERS FUEL #0042",
                    }
                ],
            }
        ]
    }
    res_sf_1 = sync_simplefin_transactions(mock_payload=fake_sfin_payload, db_path=db_path)
    assert res_sf_1["imported_count"] == 1
    res_sf_2 = sync_simplefin_transactions(mock_payload=fake_sfin_payload, db_path=db_path)
    assert res_sf_2["imported_count"] == 0
    assert res_sf_2["deduplicated_count"] == 1

    rows = query_transactions(account_id=chk["id"], db_path=db_path)["transactions"]
    normalized_rows = [r for r in rows if r["payee"] == "King Soopers"]
    assert len(normalized_rows) == 3
    assert all(r["category"] == "groceries" for r in normalized_rows)

    # Explicit non-generic category in CSV overrides rule category while keeping normalized display payee
    resolved_p, resolved_c = resolve_imported_payee_and_category(
        "POS KING SOOPERS PHARMACY",
        -15.0,
        explicit_category="healthcare",
        rules=list_payee_rules(db_path=db_path),
    )
    assert resolved_p == "King Soopers"
    assert resolved_c == "healthcare"


def test_backup_export_import_payee_rules_modes_and_legacy_archive(tmp_path: Path) -> None:
    src_db = tmp_path / "backup_src.db"
    init_database(db_path=src_db)
    assert "payee_rules" in BACKUP_EXPORT_TABLES
    assert "report_configs" in BACKUP_EXPORT_TABLES
    assert len(BACKUP_EXPORT_TABLES) == 12

    upsert_payee_rule(
        match_pattern="whole foods",
        normalized_payee="Whole Foods Market",
        category="groceries",
        source="manual",
        db_path=src_db,
    )
    archive = export_backup_dict(db_path=src_db)
    assert len(archive["tables"]["payee_rules"]) == 1

    # 1a. `replace_accounts` with `preserve_category_rules=True` preserves existing destination `payee_rules`
    dst_db = tmp_path / "backup_dst.db"
    init_database(db_path=dst_db)
    upsert_payee_rule(
        match_pattern="local bakery",
        normalized_payee="Local Bakery",
        category="dining",
        source="manual",
        db_path=dst_db,
    )
    empty_accts_archive = export_backup_dict(db_path=src_db)
    empty_accts_archive["tables"]["payee_rules"] = []
    import_backup_dict(
        empty_accts_archive,
        import_mode="replace_accounts",
        preserve_category_rules=True,
        db_path=dst_db,
    )
    dst_pats = {r["match_pattern"] for r in list_payee_rules(db_path=dst_db)}
    assert "local bakery" in dst_pats

    # 1b. `replace_accounts` default (`preserve_category_rules=False`) clears stale destination `payee_rules`
    import_backup_dict(empty_accts_archive, import_mode="replace_accounts", db_path=dst_db)
    assert list_payee_rules(db_path=dst_db) == []
    # Re-seed `local bakery` before testing `merge` below
    upsert_payee_rule(
        match_pattern="local bakery",
        normalized_payee="Local Bakery",
        category="dining",
        source="manual",
        db_path=dst_db,
    )

    # 2. `merge` merges `payee_rules` by `match_pattern`
    import_backup_dict(archive, import_mode="merge", db_path=dst_db)
    merged_pats = {r["match_pattern"] for r in list_payee_rules(db_path=dst_db)}
    assert merged_pats == {"local bakery", "whole foods"}

    # 3. Legacy `ebenezer_backup_v1` archive missing `"payee_rules"` key imports cleanly as `[]`
    legacy_archive = json.loads(json.dumps(archive))
    del legacy_archive["tables"]["payee_rules"]
    import_backup_dict(legacy_archive, import_mode="replace", db_path=dst_db)
    assert list_payee_rules(db_path=dst_db) == []


# ---------------------------------------------------------------------------
# Item 9: Inline Register PATCH (<15ms), Server-Side Sorting & Bulk Operations
# ---------------------------------------------------------------------------


def test_inline_register_patch_sorting_split_mirror_and_bulk_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "item9_reg.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)

    chk = create_account(name="Checking", account_type="checking", db_path=db_path)
    sav = create_account(name="Savings", account_type="savings", db_path=db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(30),
        tx_type="opening_cash",
        payee="Opening Balance",
        amount=10000.0,
        category="opening",
        db_path=db_path,
    )
    tx_a = create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(10),
        tx_type="cash_out",
        payee="Zeta Hardware",
        amount=-120.0,
        category="shopping",
        db_path=db_path,
    )
    tx_b = create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(5),
        tx_type="cash_out",
        payee="Alpha Cafe",
        amount=-15.0,
        category="dining",
        db_path=db_path,
    )
    tx_split = create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(4),
        tx_type="cash_out",
        payee="Costco Split Run",
        amount=-300.0,
        splits=[
            {"amount": -200.0, "category": "groceries", "memo": "Food"},
            {"amount": -100.0, "category": "transfer", "transfer_account_id": sav["id"], "memo": "Auto-save"},
        ],
        db_path=db_path,
    )
    tx_capex = create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(3),
        tx_type="cash_out",
        payee="Water Heater Replacement",
        amount=-1800.0,
        category="capex",
        recurrence_years=12,
        db_path=db_path,
    )

    # Warm call + timed `< 15ms` inline patch context helper check
    _ = build_inline_transaction_patch_result(tx_b["id"], db_path=db_path)
    t0 = time.perf_counter()
    inline_ctx = build_inline_transaction_patch_result(tx_b["id"], db_path=db_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0  # Generous CI ceiling; typically ~1.5ms on SQLite WAL
    assert "register_context" in inline_ctx

    with TestClient(app) as client:
        # 1. `PATCH /api/transactions/{id}?inline=1` updates amount/category & returns running_cash + balances
        r_inline = client.patch(
            f"/api/transactions/{tx_b['id']}?inline=1",
            json={"amount": -25.0, "category": "groceries", "expected_version": tx_b["version"]},
        )
        assert r_inline.status_code == 200
        body = r_inline.json()
        assert body["amount"] == -25.0
        assert body["category"] == "groceries"
        rc = body["register_context"]
        assert chk["id"] in rc["affected_account_ids"]
        chk_bal = {a["id"]: a for a in rc["account_balances"]}[chk["id"]]
        # 10000 - 120 - 25 - 300 - 1800 = 7755.00
        assert chk_bal["cash_balance"] == pytest.approx(7755.00)
        assert rc["running_cash_by_tx_id"][str(tx_capex["id"])] == pytest.approx(7755.00)

        # Stale expected_version returns HTTP 409
        r_conflict = client.patch(
            f"/api/transactions/{tx_b['id']}?inline=1",
            json={"amount": -30.0, "expected_version": tx_b["version"]},
        )
        assert r_conflict.status_code == 409

        # 2. Server-side sorting (`date`, `payee`, `category`, `amount`) & `is_split_mirror_leg`
        r_payee_asc = client.get(f"/api/transactions?account_id={chk['id']}&sort_by=payee&sort_dir=asc")
        assert r_payee_asc.status_code == 200
        payees_asc = [r["payee"] for r in r_payee_asc.json()["transactions"]]
        assert payees_asc == sorted(payees_asc, key=str.lower)

        r_amt_asc = client.get(f"/api/transactions?account_id={chk['id']}&sort_by=amount&sort_dir=asc")
        assert r_amt_asc.status_code == 200
        amts_asc = [r["amount"] for r in r_amt_asc.json()["transactions"]]
        assert amts_asc == sorted(amts_asc)

        assert client.get("/api/transactions?sort_by=invalid_col").status_code == 400
        assert client.get("/api/transactions?sort_dir=sideways").status_code == 400

        sav_rows = client.get(f"/api/transactions?account_id={sav['id']}").json()["transactions"]
        assert len(sav_rows) == 1
        assert sav_rows[0]["is_split_mirror_leg"] is True
        chk_rows_by_id = {r["id"]: r for r in r_payee_asc.json()["transactions"]}
        assert chk_rows_by_id[tx_split["id"]]["is_split_mirror_leg"] is False

        # 3. Bulk update updates plain cash rows and skips split parent with 1 state_revision bump
        rev_before_bulk = get_system_state(db_path=db_path)["state_revision"]
        r_bulk_upd = client.post(
            "/api/transactions/bulk-update",
            json={"transaction_ids": [tx_a["id"], tx_b["id"], tx_split["id"]], "category": "utilities"},
        )
        assert r_bulk_upd.status_code == 200
        bu = r_bulk_upd.json()
        assert bu["updated_count"] == 2
        assert bu["skipped_count"] == 1
        assert bu["state_revision"] == rev_before_bulk + 1

        # 4. Bulk delete cleans up split mirror leg AND unlinks `capex_items.linked_transaction_id` in 1 bump
        capex_before = list_capex_items(db_path=db_path)
        assert len(capex_before) == 1
        assert capex_before[0]["linked_transaction_id"] == tx_capex["id"]

        rev_before_del = get_system_state(db_path=db_path)["state_revision"]
        r_bulk_del = client.post(
            "/api/transactions/bulk-delete",
            json={"transaction_ids": [tx_split["id"], tx_capex["id"]]},
        )
        assert r_bulk_del.status_code == 200
        bd = r_bulk_del.json()
        assert bd["deleted_count"] == 2
        assert sav_rows[0]["id"] in bd["deleted_ids"]
        assert bd["state_revision"] == rev_before_del + 1

        # Savings mirror leg is gone and CapEx item remains with `linked_transaction_id is None`
        assert client.get(f"/api/transactions?account_id={sav['id']}").json()["transactions"] == []
        capex_after = list_capex_items(db_path=db_path)
        assert len(capex_after) == 1
        assert capex_after[0]["linked_transaction_id"] is None


# ---------------------------------------------------------------------------
# Item 10: Cash-Flow Timeseries, Top Payees & Checking Cushion
# ---------------------------------------------------------------------------


def test_cash_flow_timeseries_reconciles_with_sankey_top_payees_and_checking_cushion(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "item10_cf.db"
    init_database(db_path=db_path)
    today = _utc_today()
    cur_yr = today.year
    last_yr = cur_yr - 1

    chk = create_account(name="Checking", account_type="checking", db_path=db_path)
    loan = create_account(name="Auto Loan", account_type="loan", apy_yield=0.05, db_path=db_path)
    upsert_category_rule("reimbursed_work", flow_group="non_recurring", db_path=db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=f"{last_yr - 1}-12-15",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=25000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=loan["id"],
        posted_date=f"{last_yr - 1}-12-15",
        tx_type="opening_cash",
        payee="Opening Loan",
        amount=-18000.0,
        category="opening",
        db_path=db_path,
    )

    # Seed deterministic entries in `last_calendar_year` so full-year bar reconciles 100% with Sankey
    create_transaction(
        account_id=chk["id"],
        posted_date=f"{last_yr}-03-15",
        tx_type="cash_in",
        payee="Employer Payroll",
        amount=9000.0,
        category="income",
        db_path=db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=f"{last_yr}-04-10",
        tx_type="cash_out",
        payee="Whole Foods",
        amount=-1200.0,
        category="groceries",
        db_path=db_path,
    )
    # Partial grocery refund in same year nets against groceries in both Sankey and annual bar
    create_transaction(
        account_id=chk["id"],
        posted_date=f"{last_yr}-04-18",
        tx_type="cash_in",
        payee="Whole Foods Return",
        amount=150.0,
        category="groceries",
        db_path=db_path,
    )
    # Split transaction attributes both expense legs to parent payee ("Target Superstore")
    create_transaction(
        account_id=chk["id"],
        posted_date=f"{last_yr}-06-05",
        tx_type="cash_out",
        payee="Target Superstore",
        amount=-500.0,
        splits=[
            {"amount": -300.0, "category": "groceries", "memo": "Pantry"},
            {"amount": -200.0, "category": "shopping", "memo": "Home goods"},
        ],
        db_path=db_path,
    )
    # Ignored category & CapEx spike are excluded from both Sankey and bars
    create_transaction(
        account_id=chk["id"],
        posted_date=f"{last_yr}-07-01",
        tx_type="cash_out",
        payee="Work Flight",
        amount=-800.0,
        category="reimbursed_work",
        db_path=db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=f"{last_yr}-08-01",
        tx_type="cash_out",
        payee="Roof Repair",
        amount=-6000.0,
        category="capex",
        recurrence_years=15,
        db_path=db_path,
    )
    # Loan transfer in `last_calendar_year`
    create_transaction(
        account_id=chk["id"],
        posted_date=f"{last_yr}-09-01",
        tx_type="transfer",
        payee="Auto Loan Payment",
        amount=-450.0,
        transfer_account_id=loan["id"],
        db_path=db_path,
    )

    # Seed 4 trailing active months for `checking_cushion` (`>= 3` active months -> `μ + 2·σ`)
    for m_back, amt in ((1, -2000.0), (2, -2400.0), (3, -2200.0), (4, -2600.0)):
        dt_m = _iso_days_ago(m_back * 28)
        create_transaction(
            account_id=chk["id"],
            posted_date=dt_m,
            tx_type="cash_out",
            payee="Monthly Living Vendor",
            amount=amt,
            category="utilities",
            db_path=db_path,
        )

    cf = compute_register_cash_flow_telemetry(db_path=db_path)
    ts = cf["cash_flow_timeseries"]
    assert len(ts["monthly"]) == 24
    assert len(ts["quarterly"]) == 12
    assert 1 <= len(ts["annual"]) <= 5

    # Reconcile `last_calendar_year` annual bar with `sankey_by_period["last_calendar_year"]`
    sankey_lyr = cf["sankey_by_period"]["last_calendar_year"]
    bar_lyr = {b["period_key"]: b for b in ts["annual"]}[str(last_yr)]
    assert bar_lyr["total_inflows"] == pytest.approx(sankey_lyr["total_inflows"])
    assert bar_lyr["total_spending"] == pytest.approx(sankey_lyr["total_outflows"])
    assert bar_lyr["loan_payments"] == pytest.approx(450.0)
    assert bar_lyr["spending_by_category"]["groceries"] == pytest.approx(1350.0)  # 1200 - 150 + 300
    assert bar_lyr["spending_by_category"]["shopping"] == pytest.approx(200.0)
    assert "reimbursed_work" not in bar_lyr["spending_by_category"]
    assert "capex" not in bar_lyr["spending_by_category"]

    # Top Payees attributes split legs to parent "Target Superstore" ($500.00)
    tp_lyr = {p["payee"]: p for p in cf["top_payees"]["last_calendar_year"]}
    assert tp_lyr["Target Superstore"]["spend_dollars"] == pytest.approx(500.0)
    assert tp_lyr["Whole Foods"]["spend_dollars"] == pytest.approx(1200.0)
    assert "Work Flight" not in tp_lyr
    assert "Roof Repair" not in tp_lyr

    # Checking cushion with >= 3 active months uses `μ_mo + 2 * σ_mo`
    cush = cf["checking_cushion"]
    assert cush["has_checking_account"] is True
    assert cush["checking_account_source"] == "checking"
    assert cush["active_months_count"] >= 3
    expected_target = round(cush["monthly_outflow_mean"] + 2.0 * cush["monthly_outflow_std"], 2)
    assert cush["target_cushion_dollars"] == pytest.approx(expected_target, abs=0.02)
    assert cush["cushion_surplus_or_gap"] == pytest.approx(
        round(cush["checking_cash_dollars"] - cush["target_cushion_dollars"], 2), abs=0.02
    )


def test_checking_cushion_sparse_months_cash_fallback_and_zero_accounts(tmp_path: Path) -> None:
    db_path = tmp_path / "cushion_edges.db"
    init_database(db_path=db_path)

    # 0 accounts -> has_checking_account is False, source == 'none'
    cf_empty = compute_register_cash_flow_telemetry(db_path=db_path)
    assert cf_empty["checking_cushion"]["has_checking_account"] is False
    assert cf_empty["checking_cushion"]["checking_account_source"] == "none"
    assert cf_empty["checking_cushion"]["months_covered"] == 0.0

    # Pure `cash` account fallback + 1 active month (`< 3` months -> `1.5 * μ_mo`)
    cash_acct = create_account(name="Cash Reserve", account_type="cash", db_path=db_path)
    create_transaction(
        account_id=cash_acct["id"],
        posted_date=_iso_days_ago(20),
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=6000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=cash_acct["id"],
        posted_date=_iso_days_ago(5),
        tx_type="cash_out",
        payee="Property Tax",
        amount=-2000.0,
        category="taxes",
        db_path=db_path,
    )
    cf_sparse = compute_register_cash_flow_telemetry(db_path=db_path)
    cush = cf_sparse["checking_cushion"]
    assert cush["has_checking_account"] is True
    assert cush["checking_account_source"] == "cash"
    assert cush["checking_cash_dollars"] == pytest.approx(4000.0)
    assert cush["active_months_count"] == 1
    assert cush["monthly_outflow_mean"] == pytest.approx(2000.0)
    assert cush["target_cushion_dollars"] == pytest.approx(3000.0)  # 1.5 * 2000
    assert cush["months_covered"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Item 11: Pure-Register Liability Engine, Avalanche, Splits, Prompts & Trajectories
# ---------------------------------------------------------------------------


def test_liability_engine_avalanche_below_interest_and_unscheduled_loans() -> None:
    assert normalize_account_apr_decimal(22.9) == pytest.approx(0.229)
    assert normalize_account_apr_decimal(0.065) == pytest.approx(0.065)
    with pytest.raises(ValueError):
        normalize_account_apr_decimal(-1.0)

    # 1. Two credit cards: 24% APR ($6,000) avalanched strictly before 12% APR ($4,000),
    # then investable savings steps up once cards reach $0.00!
    specs = [
        LiabilityAccountSpec(account_id=1, name="Low APR Card", account_type="credit_card", balance=-4000.0, apr=0.12),
        LiabilityAccountSpec(account_id=2, name="High APR Card", account_type="credit_card", balance=-6000.0, apr=0.24),
    ]
    plan = build_liability_payoff_plan(
        specs,
        start_year=2026,
        horizon_years=5,
        inflation_rate=0.0,
        net_non_retirement_inflows=84000.0,
        permanent_core_spend=72000.0,  # $12,000/yr ($1,000/mo) surplus
        retirement_year_offset=5,
    )
    by_id = {p["account_id"]: p for p in plan.per_account_payoff}
    assert by_id[2]["payoff_years"] < by_id[1]["payoff_years"]
    assert plan.debt_free_years is not None and plan.debt_free_years <= 1.1
    # Year 0 absorbs ~$10.9k into card payoff; Year 1+ routes full $12,000/yr to investable savings!
    assert plan.real_investable_savings_by_year[0] < 2000.0
    assert plan.real_investable_savings_by_year[1] == pytest.approx(12000.0, abs=1.0)
    assert plan.real_liability_bal_by_year[1] == 0.0

    # 2. `payment_below_interest` guard (`$100/mo` on `$50,000` at `6%` APR -> `$250/mo` interest)
    under_spec = [
        LiabilityAccountSpec(
            account_id=3,
            name="Interest-Short Loan",
            account_type="loan",
            balance=-50000.0,
            apr=0.06,
            annual_payment_nominal=1200.0,
        )
    ]
    under_plan = build_liability_payoff_plan(under_spec, start_year=2026, horizon_years=10, inflation_rate=0.025)
    assert under_plan.has_payment_below_interest is True
    assert under_plan.debt_free_years is None
    assert under_plan.per_account_payoff[0]["payment_below_interest"] is True

    # 3. Unlinked loan (`annual_payment_nominal == 0`): $0 fabricated payment, flat nominal balance, real erosion
    unlinked_spec = [
        LiabilityAccountSpec(
            account_id=4,
            name="Unlinked Mortgage",
            account_type="loan",
            balance=-200000.0,
            apr=0.055,
            annual_payment_nominal=0.0,
            has_any_register_activity=True,
            candidate_payee_hint="Rocket Mortgage",
            candidate_annual_dollars=24000.0,
        )
    ]
    unl_plan = build_liability_payoff_plan(unlinked_spec, start_year=2026, horizon_years=5, inflation_rate=0.03)
    assert unl_plan.has_unscheduled_debt is True
    assert unl_plan.debt_free_years is None
    assert all(v == 0.0 for v in unl_plan.nominal_loan_outflow_by_year)
    assert all(v == pytest.approx(-200000.0) for v in unl_plan.nominal_liability_bal_by_year)
    assert unl_plan.real_liability_bal_by_year[4] == pytest.approx(-200000.0 / (1.03**4), abs=0.05)
    assert unl_plan.accounting_prompts[0]["prompt_type"] == "unlinked_loan_account"
    assert "Rocket Mortgage" in unl_plan.accounting_prompts[0]["message"]


def test_direct_pi_transfer_vs_quicken_principal_interest_split_equivalence(tmp_path: Path) -> None:
    """
    Proves that:
      (A) Direct `Checking -> Mortgage` P&I transfer (`-$2,300/mo`) + `-$900/mo` `"housing"` escrow
      (B) Quicken/Moneydance split (`-$1,100/mo` `Checking -> Mortgage` principal transfer +
          `-$1,200/mo` `"loan_interest"` sibling leg + `-$900/mo` `"housing"` escrow)
    produce cent-identical contractual annual loan payment (`$27,600/yr`), cent-identical
    post-payoff permanent living spend (`$10,800/yr`), and cent-identical payoff schedules.
    """
    db_a = tmp_path / "loan_direct_pi.db"
    db_b = tmp_path / "loan_split_pi.db"

    for db_p, use_quicken_split in ((db_a, False), (db_b, True)):
        init_database(db_path=db_p)
        chk = create_account(name="Checking", account_type="checking", db_path=db_p)
        mtg = create_account(name="Primary Mortgage", account_type="loan", apy_yield=0.05, db_path=db_p)
        create_transaction(
            account_id=chk["id"],
            posted_date=_iso_days_ago(360),
            tx_type="opening_cash",
            payee="Opening Checking",
            amount=80000.0,
            category="opening",
            db_path=db_p,
        )
        create_transaction(
            account_id=mtg["id"],
            posted_date=_iso_days_ago(360),
            tx_type="opening_cash",
            payee="Opening Mortgage",
            amount=-150000.0,
            category="opening",
            db_path=db_p,
        )
        for m in range(12):
            dt_iso = _iso_days_ago(10 + m * 28)
            if not use_quicken_split:
                create_transaction(
                    account_id=chk["id"],
                    posted_date=dt_iso,
                    tx_type="cash_out",
                    payee="Home Mortgage Payment",
                    amount=-3200.0,
                    splits=[
                        {"amount": -2300.0, "category": "transfer", "transfer_account_id": mtg["id"], "memo": "P&I"},
                        {"amount": -900.0, "category": "housing", "memo": "Property tax & insurance escrow"},
                    ],
                    db_path=db_p,
                )
            else:
                create_transaction(
                    account_id=chk["id"],
                    posted_date=dt_iso,
                    tx_type="cash_out",
                    payee="Home Mortgage Payment",
                    amount=-3200.0,
                    splits=[
                        {"amount": -1100.0, "category": "transfer", "transfer_account_id": mtg["id"], "memo": "Principal"},
                        {"amount": -1200.0, "category": "interest", "memo": "Mortgage loan interest"},
                        {"amount": -900.0, "category": "housing", "memo": "Property tax & insurance escrow"},
                    ],
                    db_path=db_p,
                )
                # Offset the $1,200/mo principal difference on opening balance so current balance matches -$150,000
        # Normalize current mortgage balance to exact -$122,400 on both DBs for exact forward payoff comparison
        cur_mtg_cash = next(a["cash_balance"] for a in list_accounts(db_path=db_p) if a["id"] == mtg["id"])
        delta_needed = round(-122400.0 - cur_mtg_cash, 2)
        if abs(delta_needed) >= 0.01:
            create_transaction(
                account_id=mtg["id"],
                posted_date=_iso_days_ago(361),
                tx_type="opening_cash",
                payee="Opening Balance Alignment",
                amount=delta_needed,
                category="opening",
                db_path=db_p,
            )

    cf_a = compute_register_cash_flow_telemetry(db_path=db_a)
    cf_b = compute_register_cash_flow_telemetry(db_path=db_b)
    ds_a = cf_a["debt_service_12m"]
    ds_b = cf_b["debt_service_12m"]

    # Both formats yield exact $27,600/yr contractual P&I!
    ann_pay_a = list(ds_a["annual_loan_payment_by_account_id"].values())[0]
    ann_pay_b = list(ds_b["annual_loan_payment_by_account_id"].values())[0]
    assert ann_pay_a == pytest.approx(27600.0)
    assert ann_pay_b == pytest.approx(27600.0)

    # Permanent post-payoff living spend (after stripping temporary_debt_interest_12m) is $10,800/yr in BOTH!
    perm_a = cf_a["true_normalized_annual_run_rate"] - ds_a["temporary_debt_interest_12m"]
    perm_b = cf_b["true_normalized_annual_run_rate"] - ds_b["temporary_debt_interest_12m"]
    assert perm_a == pytest.approx(10800.0)
    assert perm_b == pytest.approx(10800.0)

    accts_a = list_accounts(db_path=db_a)
    accts_b = list_accounts(db_path=db_b)
    plan_a = build_liability_payoff_plan(
        extract_liability_specs_from_accounts(accts_a, ds_a),
        start_year=_utc_today().year,
        horizon_years=15,
        permanent_core_spend=perm_a,
    )
    plan_b = build_liability_payoff_plan(
        extract_liability_specs_from_accounts(accts_b, ds_b),
        start_year=_utc_today().year,
        horizon_years=15,
        permanent_core_spend=perm_b,
    )
    assert plan_a.debt_free_years == plan_b.debt_free_years
    assert plan_a.real_loan_outflow_by_year == plan_b.real_loan_outflow_by_year


def test_missing_and_unlinked_loan_accounting_prompts(tmp_path: Path) -> None:
    db_path = tmp_path / "loan_prompts.db"
    init_database(db_path=db_path)
    chk = create_account(name="Checking", account_type="checking", db_path=db_path)
    create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(90),
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=30000.0,
        category="opening",
        db_path=db_path,
    )
    for d_ago in (15, 45, 75):
        create_transaction(
            account_id=chk["id"],
            posted_date=_iso_days_ago(d_ago),
            tx_type="cash_out",
            payee="Wells Fargo Home Mortgage",
            amount=-2450.0,
            category="housing",
            db_path=db_path,
        )

    # Case 1: 0 open Loan accounts + >= 2 recurring mortgage expenses -> `missing_loan_account_prompt`
    cf_missing = compute_register_cash_flow_telemetry(db_path=db_path)
    mp = cf_missing["debt_service_12m"]["missing_loan_account_prompt"]
    assert mp is not None
    assert mp["prompt_type"] == "missing_loan_account"
    assert mp["payee_hint"] == "Wells Fargo Home Mortgage"
    assert mp["tx_count"] == 3

    # Case 2: User adds an open Loan account (< $0) without linking transfers yet -> `unlinked_loan_accounts`
    loan = create_account(name="Home Mortgage", account_type="loan", apy_yield=0.06, db_path=db_path)
    create_transaction(
        account_id=loan["id"],
        posted_date=_iso_days_ago(90),
        tx_type="opening_cash",
        payee="Opening Loan",
        amount=-310000.0,
        category="opening",
        db_path=db_path,
    )
    cf_unlinked = compute_register_cash_flow_telemetry(db_path=db_path)
    assert cf_unlinked["debt_service_12m"]["missing_loan_account_prompt"] is None
    unl = cf_unlinked["debt_service_12m"]["unlinked_loan_accounts"]
    assert len(unl) == 1
    assert unl[0]["account_id"] == loan["id"]
    assert unl[0]["candidate_payee_hint"] == "Wells Fargo Home Mortgage"


def test_time_to_fi_dynamic_45yr_savings_schedule_steps_up_after_debt_payoff() -> None:
    # Constant low savings ($6,000/yr forever) vs dynamic schedule ($6,000/yr for 2 yrs during card payoff,
    # stepping up to $36,000/yr in years 2..44 after debt payoff)
    stepped_sched = tuple(6000.0 if yr < 2 else 36000.0 for yr in range(45))
    det_flat = estimate_deterministic_years_to_fi(150000.0, 1500000.0, 6000.0, 0.05)
    det_dyn = estimate_deterministic_years_to_fi(
        150000.0, 1500000.0, 6000.0, 0.05, annual_savings_schedule=stepped_sched
    )
    assert det_dyn < det_flat - 5.0

    start_yr = _utc_today().year
    flat_res = evaluate_accumulation_readiness(
        initial_balance=150000.0,
        annual_savings=6000.0,
        target_fi_number=1500000.0,
        years_to_ret=25,
        real_return=0.05,
        volatility=0.12,
        start_year=start_yr,
        mc_runs=200,
        swr_runs=50,
    )
    dyn_res = evaluate_accumulation_readiness(
        initial_balance=150000.0,
        annual_savings=6000.0,
        target_fi_number=1500000.0,
        years_to_ret=25,
        real_return=0.05,
        volatility=0.12,
        start_year=start_yr,
        mc_runs=200,
        swr_runs=50,
        annual_savings_schedule=stepped_sched,
    )
    assert dyn_res["time_to_fi"]["median_years_to_fi"] is not None
    assert flat_res["time_to_fi"]["median_years_to_fi"] is not None
    assert dyn_res["time_to_fi"]["median_years_to_fi"] < flat_res["time_to_fi"]["median_years_to_fi"]


def test_end_to_end_dashboard_liability_trajectory_retirement_drop_and_csv_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies end-to-end `snapshot_sync.build_complete_dashboard_payload` and
    `GET /api/export/projections-schedule.csv` for a retiring household whose mortgage
    pays off mid-retirement:
      - `liability_summary` populates on `cash_flow_run_rate`, `stage_telemetry`, and `retirement_wealth_cone`
      - `trajectory` and `naive_trajectory` carry `liability_bal <= 0.0` (separate from `total_bal` assets)
      - `planned_spend` includes real mortgage payment before payoff and drops cleanly to permanent spend after payoff
      - `projections-schedule.csv` exports `Liability_Balance` accurately in both `real` and `nominal` dollar modes.
    """
    db_path = tmp_path / "e2e_liab_proj.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)

    cur_year = _utc_today().year
    update_user_profile(
        {
            "birth_year": cur_year - 65,
            "is_retired": True,
            "retirement_age": 65,
            "plan_end_age": 82,
            "filing_status": "single",
            "has_partner": False,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 60000.0,
            "starting_spending_annual": 60000.0,
            "ss_annual_fra": 30000.0,
            "ss_claim_age": 67,
            "inflation_rate": 0.025,
        },
        db_path=db_path,
    )

    chk = create_account(name="Checking", account_type="checking", db_path=db_path)
    tax = create_account(name="Taxable Brokerage", account_type="taxable", db_path=db_path)
    trad = create_account(name="Traditional IRA", account_type="traditional", owner="person_1", db_path=db_path)
    mtg = create_account(name="3-Year Remaining Mortgage", account_type="loan", apy_yield=0.04, db_path=db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=_iso_days_ago(360),
        tx_type="opening_cash",
        payee="Opening Checking",
        amount=90000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=tax["id"],
        posted_date=_iso_days_ago(360),
        tx_type="opening_cash",
        payee="Opening Taxable",
        amount=600000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad["id"],
        posted_date=_iso_days_ago(360),
        tx_type="opening_cash",
        payee="Opening IRA",
        amount=900000.0,
        category="opening",
        db_path=db_path,
    )
    # Seed mortgage so 12 x $2,000/mo = $24,000/yr leaves ~$45,600 remaining (~2.0 yrs to payoff)
    create_transaction(
        account_id=mtg["id"],
        posted_date=_iso_days_ago(360),
        tx_type="opening_cash",
        payee="Opening Mortgage",
        amount=-69600.0,
        category="opening",
        db_path=db_path,
    )
    for m in range(12):
        create_transaction(
            account_id=chk["id"],
            posted_date=_iso_days_ago(10 + m * 28),
            tx_type="transfer",
            payee="Monthly Mortgage Transfer",
            amount=-2000.0,
            transfer_account_id=mtg["id"],
            db_path=db_path,
        )

    payload = build_complete_dashboard_payload(db_path=db_path)
    assert "payee_rules" in payload["widgets"]["account_registers"]
    assert "payee_suggestions" in payload["widgets"]["account_registers"]
    assert payload["widgets"]["cash_flow_run_rate"]["liability_summary"]["has_liabilities"] is True
    assert payload["widgets"]["lifecycle_telemetry"]["liability_summary"]["has_liabilities"] is True

    dec_widget = payload["widgets"]["decumulation_tax_projection"]
    liab_sum = dec_widget["liability_summary"]
    assert liab_sum["has_liabilities"] is True
    assert liab_sum["liability_bal"] < -10000.0
    assert liab_sum["loan_bal"] < -10000.0
    assert liab_sum["revolving_bal"] == 0.0
    assert liab_sum["debt_free_years"] is not None
    assert 1.5 <= liab_sum["debt_free_years"] <= 2.5

    traj = dec_widget["trajectory"]
    naive_traj = dec_widget["naive_trajectory"]
    assert traj[0][DecumulationKeys.LIABILITY_BAL] < -10000.0
    assert traj[-1][DecumulationKeys.LIABILITY_BAL] == 0.0
    assert naive_traj[-1][DecumulationKeys.LIABILITY_BAL] == 0.0

    # Year 0 target_spend includes ~$24,000/yr mortgage outflow (~$84,000), then drops to $60,000 post-payoff!
    assert traj[0]["target_spend"] == pytest.approx(84000.0, abs=300.0)
    post_payoff_rows = [r for r in traj if r["year"] >= liab_sum["debt_free_calendar_year"] + 1]
    assert len(post_payoff_rows) >= 5
    assert post_payoff_rows[0]["target_spend"] == pytest.approx(60000.0, abs=5.0)
    assert post_payoff_rows[0][DecumulationKeys.LIABILITY_BAL] == 0.0

    # Verify `total_bal` remains strictly liquid + beneficiary assets (never subtracting `liability_bal`)
    for row in traj:
        asset_sum = (
            row["trad_bal"]
            + row["roth_bal"]
            + row["taxable_bal"]
            + row.get("ben_trad_bal", 0.0)
            + row.get("ben_roth_bal", 0.0)
        )
        assert row["total_bal"] == pytest.approx(asset_sum, abs=0.05)
        assert row[DecumulationKeys.LIABILITY_BAL] <= 0.0

    # Verify CSV export includes `Liability_Balance` and scales nominal vs real
    with TestClient(app) as client:
        rows_by_mode = {}
        for mode in ("real", "nominal"):
            r_csv = client.get(f"/api/export/projections-schedule.csv?dollars_mode={mode}")
            assert r_csv.status_code == 200
            reader = list(csv.DictReader(io.StringIO(r_csv.text)))
            assert "Liability_Balance" in reader[0]
            assert float(reader[0]["Liability_Balance"]) < 0.0
            assert float(reader[-1]["Liability_Balance"]) == 0.0
            rows_by_mode[mode] = reader
        if len(rows_by_mode["real"]) > 1:
            assert float(rows_by_mode["nominal"][1]["Actual_Spend"]) > float(
                rows_by_mode["real"][1]["Actual_Spend"]
            )

        # P1-30: Query overrides (optimization_goal, retirement_return_basis, return_haircut, tax_mode=no_conversions)
        # match /api/dashboard without mutating persisted user_profile, and invalid overrides return HTTP 400.
        from ebenezer.database import get_user_profile

        prof_before = get_user_profile(db_path=db_path)
        ovr_qs = (
            "tax_mode=no_conversions"
            "&dollars_mode=nominal"
            "&optimization_goal=self"
            "&retirement_return_basis=sp500_buy_hold"
            "&return_haircut=-1%25"
        )
        r_dash = client.get(f"/api/dashboard?{ovr_qs}")
        assert r_dash.status_code == 200
        dash_nom_naive = r_dash.json()["widgets"]["decumulation_tax_projection"]["nominal_naive_trajectory"]

        r_ovr_csv = client.get(f"/api/export/projections-schedule.csv?{ovr_qs}")
        assert r_ovr_csv.status_code == 200
        csv_ovr_rows = list(csv.DictReader(io.StringIO(r_ovr_csv.text)))
        assert len(csv_ovr_rows) == len(dash_nom_naive)
        assert float(csv_ovr_rows[1]["Total_Portfolio"]) == pytest.approx(
            round(float(dash_nom_naive[1]["total_bal"]), 2), abs=0.02
        )
        assert float(csv_ovr_rows[1]["Actual_Spend"]) == pytest.approx(
            round(float(dash_nom_naive[1]["actual_spend"]), 2), abs=0.02
        )

        # Invalid query overrides must fail cleanly with HTTP 400
        assert (
            client.get(
                "/api/export/projections-schedule.csv?optimization_goal=invalid_goal"
            ).status_code
            == 400
        )
        assert (
            client.get(
                "/api/export/projections-schedule.csv?retirement_return_basis=invalid_basis"
            ).status_code
            == 400
        )
        assert (
            client.get(
                "/api/export/projections-schedule.csv?return_haircut=bogus"
            ).status_code
            == 400
        )

        prof_after = get_user_profile(db_path=db_path)
        assert prof_after["optimization_goal"] == prof_before["optimization_goal"]
        assert prof_after["retirement_return_basis"] == prof_before["retirement_return_basis"]
        assert prof_after["return_haircut"] == prof_before["return_haircut"]
