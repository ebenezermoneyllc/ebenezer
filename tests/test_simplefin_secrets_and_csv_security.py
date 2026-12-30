"""
SimpleFIN Bridge Credentials, `<data_dir>/secrets.json`, CSV Exports & Origin Security Suite.

Covers:
1. Cross-platform `<data_dir>/secrets.json` credential store (`ebenezer/secrets_store.py`):
   - `0o600` atomic POSIX writes, symlink rejection, and multi-slug isolation
   - Mocked Win32 `CryptProtectData` / `CryptUnprotectData` (`DATA_BLOB` + `LocalFree`) round-trip
   - Automatic credential cleanup on `delete_datafile`
   - Legacy SQLite `user_profile.simplefin_access_url` & `ebenezer_backup_v1` migration + scrub
   - Zero credential exposure across `get_user_profile()`, `GET /api/dashboard`,
     `dashboard_snapshot.json`, and `export_backup_dict()`
2. SimpleFIN setup-token persistence on `POST /api/transactions/preview-simplefin`,
   multi-account `account_mappings` routing on `POST /api/transactions/import-simplefin`,
   `accounts.simplefin_account_id` persistence, reconcile statement watermarks,
   background/manual poll sync via saved credentials, and `DELETE /api/transactions/simplefin-credentials`.
3. `accounts.is_employer_plan` normalization & auto-derived active 401(k)/403(b) working RMD exemption.
4. Sub-year `ytd` and custom-window Sankey `annual_max_dollars` cap proration (`win_days / 365.25`).
5. Three read-only CSV export routes (`transactions.csv`, `positions.csv`, `projections-schedule.csv`)
   and formula-injection neutralization (`=`, `+`, `-`, `@`, `\t`, `\r` on string cells while keeping
   negative numeric cells unquoted numbers).
6. `Origin` & `Sec-Fetch-Site` CSRF / DNS-rebinding middleware (`HTTP 403` + `Vary` + `logger.warning`).
"""

from __future__ import annotations
from ebenezer.finance.date_utils import NYSE_TZ, eastern_today, user_today

import ast
import base64
import csv
import ctypes
from datetime import date, datetime, timedelta, timezone
import io
import json
import logging
import os
from pathlib import Path
import re
import socket
import sqlite3
import sys
import tokenize
from typing import Any, Dict, List, Tuple

from fastapi.testclient import TestClient
import pytest

from ebenezer import (
    config,
    database,
    datafile_manager,
    ingestion,
    scheduler,
    secrets_store,
    simplefin_sync,
    snapshot_sync,
    ticker_metadata,
)
from ebenezer.db.connection import create_pre_migration_backup
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.tax_engine import get_rmd_factor
from ebenezer.main import app


# ---------------------------------------------------------------------------
# 1. `ebenezer/secrets_store.py` & Legacy Credential Scrub
# ---------------------------------------------------------------------------


def test_secrets_store_posix_0600_symlink_guard_and_datafile_delete_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "wc_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setattr(secrets_store, "use_windows_dpapi", lambda: False)

    url_a = "https://user_a:secret_token_alpha@beta-bridge.simplefin.org/simplefin"
    url_b = "https://user_b:secret_token_bravo@beta-bridge.simplefin.org/simplefin"

    assert secrets_store.has_simplefin_access_url("my_household", data_dir=data_dir) is False
    secrets_store.set_simplefin_access_url("my_household", url_a, data_dir=data_dir)
    secrets_store.set_simplefin_access_url("parents_plan", url_b, data_dir=data_dir)

    s_path = data_dir / "secrets.json"
    assert s_path.exists()
    if os.name != "nt":
        assert (s_path.stat().st_mode & 0o777) == 0o600

    # Even if external chmod widens permissions, next write restores 0o600 atomically
    if os.name != "nt":
        os.chmod(s_path, 0o644)
    secrets_store.set_simplefin_access_url("my_household", url_a, data_dir=data_dir)
    if os.name != "nt":
        assert (s_path.stat().st_mode & 0o777) == 0o600

    assert secrets_store.has_simplefin_access_url("my_household", data_dir=data_dir) is True
    assert secrets_store.get_simplefin_access_url("my_household", data_dir=data_dir) == url_a
    assert secrets_store.get_simplefin_access_url("parents_plan", data_dir=data_dir) == url_b

    # Deleting a secondary datafile removes its saved SimpleFIN credentials automatically
    datafile_manager.create_datafile("My Household")
    df2 = datafile_manager.create_datafile("Parents Plan")
    assert df2["datafile"]["slug"] == "parents_plan"
    datafile_manager.delete_datafile("parents_plan")
    assert secrets_store.has_simplefin_access_url("parents_plan", data_dir=data_dir) is False
    assert secrets_store.get_simplefin_access_url("my_household", data_dir=data_dir) == url_a

    # Symlink attack on secrets.json is rejected immediately
    s_path.unlink()
    decoy = tmp_path / "outside_target.json"
    decoy.write_text("{}", encoding="utf-8")
    s_path.symlink_to(decoy)
    with pytest.raises((RuntimeError, ValueError), match="symlink"):
        secrets_store.get_simplefin_access_url("my_household", data_dir=data_dir)
    with pytest.raises((RuntimeError, ValueError), match="symlink"):
        secrets_store.set_simplefin_access_url("my_household", url_a, data_dir=data_dir)


def test_secrets_store_mocked_win32_dpapi_round_trip_and_localfree_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercises `dpapi_protect_bytes` / `dpapi_unprotect_bytes` (`DATA_BLOB` + `LocalFree`) on POSIX."""
    allocations: Dict[int, ctypes.Array[ctypes.c_char]] = {}
    freed_ptrs: List[int] = []
    seen_flags: List[int] = []

    class _FakeCrypt32:
        def CryptProtectData(
            self, p_in: Any, descr: Any, entropy: Any, reserved: Any, prompt: Any, flags: int, p_out: Any
        ) -> int:
            seen_flags.append(int(flags))
            in_blob = p_in._obj
            raw = ctypes.string_at(in_blob.pbData, in_blob.cbData)
            masked = bytes(b ^ 0x5A for b in raw)
            buf = ctypes.create_string_buffer(masked, len(masked))
            ptr = ctypes.addressof(buf)
            allocations[ptr] = buf
            out_blob = p_out._obj
            out_blob.cbData = len(masked)
            out_blob.pbData = ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))
            return 1

        def CryptUnprotectData(
            self, p_in: Any, descr: Any, entropy: Any, reserved: Any, prompt: Any, flags: int, p_out: Any
        ) -> int:
            seen_flags.append(int(flags))
            in_blob = p_in._obj
            enc = ctypes.string_at(in_blob.pbData, in_blob.cbData)
            unmasked = bytes(b ^ 0x5A for b in enc)
            buf = ctypes.create_string_buffer(unmasked, len(unmasked))
            ptr = ctypes.addressof(buf)
            allocations[ptr] = buf
            out_blob = p_out._obj
            out_blob.cbData = len(unmasked)
            out_blob.pbData = ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))
            return 1

    class _FakeKernel32:
        def LocalFree(self, ptr: Any) -> int:
            addr = int(ctypes.cast(ptr, ctypes.c_void_p).value or 0)
            freed_ptrs.append(addr)
            return 0

    fake_c32 = _FakeCrypt32()
    fake_k32 = _FakeKernel32()

    orig_protect = secrets_store.dpapi_protect_bytes
    orig_unprotect = secrets_store.dpapi_unprotect_bytes
    monkeypatch.setattr(secrets_store, "use_windows_dpapi", lambda: True)
    monkeypatch.setattr(
        secrets_store,
        "dpapi_protect_bytes",
        lambda b: orig_protect(b, crypt32=fake_c32, kernel32=fake_k32),
    )
    monkeypatch.setattr(
        secrets_store,
        "dpapi_unprotect_bytes",
        lambda b: orig_unprotect(b, crypt32=fake_c32, kernel32=fake_k32),
    )

    secret_url = "https://win_user:super_secret_dpapi_pw@beta-bridge.simplefin.org/simplefin"
    secrets_store.set_simplefin_access_url("win_household", secret_url, data_dir=tmp_path)

    raw_disk = (tmp_path / "secrets.json").read_text(encoding="utf-8")
    assert "super_secret_dpapi_pw" not in raw_disk
    assert "win_household" not in raw_disk
    parsed_disk = json.loads(raw_disk)
    assert parsed_disk["format"] == "win32_dpapi_v1"
    assert isinstance(parsed_disk["payload_b64"], str) and len(parsed_disk["payload_b64"]) > 0

    recovered = secrets_store.get_simplefin_access_url("win_household", data_dir=tmp_path)
    assert recovered == secret_url
    assert seen_flags == [
        secrets_store.CRYPTPROTECT_UI_FORBIDDEN,
        secrets_store.CRYPTPROTECT_UI_FORBIDDEN,
    ]
    assert len(freed_ptrs) == 2
    assert all(p in allocations for p in freed_ptrs)


def test_legacy_sqlite_and_backup_simplefin_url_migrated_and_never_exposed(
    tmp_db_path: Path, tmp_path: Path
) -> None:
    raw_secret = "https://legacy_u:ULTRA_SECRET_SFIN_999@beta-bridge.simplefin.org/simplefin"
    database.init_database(tmp_db_path)

    # 0.3.0 schema omits plaintext simplefin_access_url column from user_profile entirely
    with database.get_db_connection(tmp_db_path) as conn:
        prof_cols = {
            str(r["name"]) for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()
        }
    assert "simplefin_access_url" not in prof_cols

    slug = secrets_store.resolve_datafile_slug_for_db_path(tmp_db_path)
    secrets_store.set_simplefin_access_url(slug, raw_secret)
    assert secrets_store.get_simplefin_access_url(slug) == raw_secret

    prof = database.get_user_profile(tmp_db_path)
    assert "simplefin_access_url" not in prof
    assert prof["has_simplefin_credentials"] is True
    assert "ULTRA_SECRET_SFIN_999" not in json.dumps(prof)

    snap_path = tmp_path / "snap_check.json"
    snapshot_sync.export_dashboard_snapshot(db_path=tmp_db_path, snapshot_path=snap_path)
    dash = snapshot_sync.build_complete_dashboard_payload(db_path=tmp_db_path)
    assert "ULTRA_SECRET_SFIN_999" not in json.dumps(dash)
    assert "ULTRA_SECRET_SFIN_999" not in snap_path.read_text(encoding="utf-8")

    backup = database.export_backup_dict(tmp_db_path)
    assert "simplefin_access_url" not in backup["tables"]["user_profile"][0]
    assert "ULTRA_SECRET_SFIN_999" not in json.dumps(backup)

    # Importing a ebenezer_backup_v1 containing inline simplefin_access_url ignores it completely (never written to secrets.json)
    secrets_store.clear_simplefin_access_url(slug)
    assert database.get_user_profile(tmp_db_path)["has_simplefin_credentials"] is False
    legacy_backup = json.loads(json.dumps(backup))
    legacy_secret_2 = "https://legacy_b:BACKUP_SECRET_777@beta-bridge.simplefin.org/simplefin"
    legacy_backup["tables"]["user_profile"][0]["simplefin_access_url"] = legacy_secret_2
    database.import_backup_dict(legacy_backup, db_path=tmp_db_path)

    assert secrets_store.get_simplefin_access_url(slug) == ""
    assert database.get_user_profile(tmp_db_path)["has_simplefin_credentials"] is False
    assert "BACKUP_SECRET_777" not in json.dumps(database.export_backup_dict(tmp_db_path))


# ---------------------------------------------------------------------------
# 2. SimpleFIN Preview Token Persistence, Multi-Account Mapping & Reconcile
# ---------------------------------------------------------------------------


def test_simplefin_preview_persists_one_time_token_maps_accounts_and_syncs_watermarks(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(tmp_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=tmp_db_path)

    chk = database.create_account(
        name="Household Checking", account_type="checking", owner="joint", db_path=tmp_db_path
    )
    sav = database.create_account(
        name="High-Yield Savings", account_type="savings", owner="joint", db_path=tmp_db_path
    )

    claim_calls: List[str] = []
    fetch_calls: List[str] = []
    claimed_access_url = "https://claimed_u:CLAIMED_TOKEN_XYZ@beta-bridge.simplefin.org/simplefin"
    now_ts = int(datetime.now(timezone.utc).timestamp())
    bal_iso = datetime.fromtimestamp(now_ts, tz=NYSE_TZ).strftime("%Y-%m-%d")

    sample_sfin_feed = {
        "accounts": [
            {
                "id": "sfin-acct-chk",
                "name": "Premier Checking",
                "org": {"name": "First National"},
                "currency": "USD",
                "balance": "4250.75",
                "balance-date": now_ts,
                "transactions": [
                    {
                        "id": "tx-chk-1",
                        "posted": now_ts - 86400,
                        "amount": "-85.25",
                        "description": "GROCERY MARKET",
                    }
                ],
            },
            {
                "id": "sfin-acct-sav",
                "name": "Online Savings",
                "org": {"name": "First National"},
                "currency": "USD",
                "balance": "18500.00",
                "balance-date": now_ts,
                "transactions": [
                    {
                        "id": "tx-sav-1",
                        "posted": now_ts - 86400,
                        "amount": "62.40",
                        "description": "MONTHLY INTEREST CREDIT",
                    }
                ],
            },
            {
                "id": "sfin-acct-cc-skip",
                "name": "External Travel Card",
                "org": {"name": "CardBank"},
                "currency": "USD",
                "balance": "-310.00",
                "balance-date": now_ts,
                "transactions": [
                    {
                        "id": "tx-skip-1",
                        "posted": now_ts - 86400,
                        "amount": "-310.00",
                        "description": "SHOULD BE SKIPPED",
                    }
                ],
            },
        ]
    }

    def _fake_claim(setup_token: str, db_path: Any = None) -> str:
        claim_calls.append(setup_token)
        if len(claim_calls) > 1:
            raise ValueError("One-time SimpleFIN setup token was already claimed!")
        return claimed_access_url

    class _FakeSfinResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Dict[str, Any]:
            return sample_sfin_feed

    class _FakeHttpxClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeHttpxClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def get(self, url: str, *args: Any, **kwargs: Any) -> _FakeSfinResponse:
            assert url == claimed_access_url.rstrip("/") + "/accounts"
            fetch_calls.append(url)
            return _FakeSfinResponse()

    import httpx

    monkeypatch.setattr(ingestion, "exchange_simplefin_setup_token", _fake_claim)
    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))
        ],
    )

    one_time_b64 = base64.b64encode(b"https://beta-bridge.simplefin.org/claim/once").decode("ascii")

    with TestClient(app) as client:
        # 1. Preview exchanges setup_token ONCE and saves resolved access_url immediately
        prev_res = client.post(
            "/api/transactions/preview-simplefin",
            json={"setup_token": one_time_b64},
        )
        assert prev_res.status_code == 200, prev_res.text
        prev_json = prev_res.json()
        assert claim_calls == [one_time_b64]
        assert prev_json["has_simplefin_credentials"] is True
        assert len(prev_json["accounts"]) == 3
        assert prev_json["accounts"][0]["sfin_id"] == "sfin-acct-chk"
        assert prev_json["accounts"][0]["balance"] == pytest.approx(4250.75)
        assert prev_json["accounts"][0]["balance_date"] == bal_iso

        # 2. Import using saved credentials (NO setup_token re-sent!) + multi-account mappings
        imp_res = client.post(
            "/api/transactions/import-simplefin",
            json={
                "account_mappings": {
                    "sfin-acct-chk": chk["id"],
                    "sfin-acct-sav": sav["id"],
                    "sfin-acct-cc-skip": 0,
                }
            },
        )
        assert imp_res.status_code == 200, imp_res.text
        imp_json = imp_res.json()
        assert len(claim_calls) == 1  # Never re-claimed!
        assert imp_json["imported_count"] == 2
        assert set(imp_json["synced_account_ids"]) == {chk["id"], sav["id"]}

        # Verify simplefin_account_id & download balance watermarks persisted for 1-click Reconcile
        accts_list = {a["id"]: a for a in database.list_accounts(db_path=tmp_db_path)}
        assert accts_list[chk["id"]]["simplefin_account_id"] == "sfin-acct-chk"
        assert accts_list[chk["id"]]["last_download_ledger_bal"] == pytest.approx(4250.75)
        assert accts_list[chk["id"]]["last_download_as_of"] == bal_iso
        assert accts_list[sav["id"]]["simplefin_account_id"] == "sfin-acct-sav"
        assert accts_list[sav["id"]]["last_download_ledger_bal"] == pytest.approx(18500.0)

        rec_prev = database.preview_account_reconcile(chk["id"], db_path=tmp_db_path)
        assert rec_prev["suggested_statement_ending_balance"] == pytest.approx(4250.75)

        # 3. Scheduled background poll syncs mapped accounts automatically via secrets_store
        sample_sfin_feed["accounts"][0]["transactions"].append(
            {
                "id": "tx-chk-2",
                "posted": now_ts,
                "amount": "-42.00",
                "description": "ELECTRIC UTILITY",
            }
        )
        monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
        poll_out = scheduler.evaluate_and_run_due_polls(
            force_market=True, force_projection=False, db_path=tmp_db_path
        )
        assert "simplefin" in poll_out["refreshed_sources"]
        assert poll_out["simplefin_result"]["imported_count"] == 1
        chk_txs = database.list_transactions(account_id=chk["id"], db_path=tmp_db_path)
        assert any(t["payee"] == "ELECTRIC UTILITY" for t in chk_txs)

        # 4. Disconnect clears saved credentials cleanly
        del_res = client.delete("/api/transactions/simplefin-credentials")
        assert del_res.status_code == 200
        assert del_res.json()["has_simplefin_credentials"] is False
        assert database.get_user_profile(tmp_db_path)["has_simplefin_credentials"] is False


# ---------------------------------------------------------------------------
# 3. `accounts.is_employer_plan` & Auto-Derived Working RMD Exemption
# ---------------------------------------------------------------------------


def test_employer_plan_account_flag_normalization_and_working_rmd_exemption(
    empty_db_path: Path,
) -> None:
    database.init_database(empty_db_path)
    cur_yr = eastern_today().year
    prior_dec = f"{cur_yr - 1}-12-15"

    database.update_user_profile(
        {
            "birth_year": cur_yr - 75,
            "retirement_age": 78,
            "is_retired": False,
            "starting_net_pay_annual": 120000.0,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
        },
        db_path=empty_db_path,
    )

    emp_401k = database.create_account(
        name="Active Employer 401(k)",
        account_type="traditional",
        owner="person_1",
        is_employer_plan=True,
        db_path=empty_db_path,
    )
    rollover_ira = database.create_account(
        name="Rollover Traditional IRA",
        account_type="traditional",
        owner="person_1",
        is_employer_plan=False,
        db_path=empty_db_path,
    )
    # Non-retirement accounts and inherited IRAs normalize is_employer_plan -> False
    chk = database.create_account(
        name="Checking",
        account_type="checking",
        owner="person_1",
        is_employer_plan=True,
        db_path=empty_db_path,
    )
    inh_ira = database.create_account(
        name="Inherited IRA",
        account_type="traditional",
        owner="person_1",
        is_employer_plan=True,
        is_inherited=True,
        inherited_rule="ten_year_no_annual",
        inherited_final_year=cur_yr + 8,
        db_path=empty_db_path,
    )
    assert emp_401k["is_employer_plan"] is True
    assert rollover_ira["is_employer_plan"] is False
    assert chk["is_employer_plan"] is False
    assert inh_ira["is_employer_plan"] is False
    assert "employer_plan_bal" not in database.get_user_profile(empty_db_path)

    # Fund $500k in Active Employer 401(k) and $200k in Rollover IRA as of prior Dec-31
    database.create_transaction(
        account_id=emp_401k["id"],
        posted_date=prior_dec,
        tx_type="opening_cash",
        amount=500000.0,
        payee="401k Opening",
        db_path=empty_db_path,
    )
    database.create_transaction(
        account_id=rollover_ira["id"],
        posted_date=prior_dec,
        tx_type="opening_cash",
        amount=200000.0,
        payee="IRA Opening",
        db_path=empty_db_path,
    )

    # While working at age 75: ONLY the $200,000 Rollover IRA is subject to RMDs
    lc_working = compute_lifecycle_telemetry(
        database.get_user_profile(empty_db_path),
        database.compute_portfolio_buckets(db_path=empty_db_path),
        database.compute_register_cash_flow_telemetry(db_path=empty_db_path),
    )
    s5_working = lc_working["all_stages"]["5"]
    expected_working_rmd = round(200000.0 / get_rmd_factor(75), 2)
    assert s5_working["person_1_rmd_dollars"] == pytest.approx(expected_working_rmd, abs=0.02)

    # Once retired at age 75: BOTH accounts ($700,000 total) are subject to RMDs
    database.update_user_profile({"is_retired": True, "retirement_age": 75}, db_path=empty_db_path)
    lc_retired = compute_lifecycle_telemetry(
        database.get_user_profile(empty_db_path),
        database.compute_portfolio_buckets(db_path=empty_db_path),
        database.compute_register_cash_flow_telemetry(db_path=empty_db_path),
    )
    s5_retired = lc_retired["all_stages"]["5"]
    expected_retired_rmd = round(700000.0 / get_rmd_factor(75), 2)
    assert s5_retired["person_1_rmd_dollars"] == pytest.approx(expected_retired_rmd, abs=0.02)


# ---------------------------------------------------------------------------
# 4. Sub-Year `ytd` & Custom-Window Sankey `annual_max_dollars` Cap Proration
# ---------------------------------------------------------------------------


def test_sub_year_custom_window_and_ytd_sankey_prorate_annual_max_caps(
    empty_db_path: Path,
) -> None:
    database.init_database(empty_db_path)
    chk = database.create_account(
        name="Primary Checking", account_type="checking", owner="person_1", db_path=empty_db_path
    )
    database.upsert_category_rule(
        category_key="dining",
        flow_group="discretionary",
        annual_max_dollars=12000.0,
        db_path=empty_db_path,
    )

    cur_yr = eastern_today().year
    start_dt = date(cur_yr, 6, 1)
    end_dt = start_dt + timedelta(days=59)  # Exactly 60 inclusive calendar days (Jun 1 .. Jul 30)
    tx_dt = (start_dt + timedelta(days=10)).isoformat()

    database.create_transaction(
        account_id=chk["id"],
        posted_date=tx_dt,
        tx_type="cash_out",
        amount=-4000.0,
        payee="Bistro Dinner",
        category="dining",
        db_path=empty_db_path,
    )

    # Over a 60-day custom window, prorated cap is 12000 * (60 / 365.25) = $1,971.25 < $4,000 -> is_over_max=True!
    custom_sankey = database.compute_overview_sankey(
        start_date=start_dt.isoformat(),
        end_date=end_dt.isoformat(),
        db_path=empty_db_path,
    )
    dining_custom = next(c for c in custom_sankey["categories"] if c["category_key"] == "dining")
    expected_60d_cap = round(12000.0 * (60.0 / 365.25), 2)
    assert dining_custom["annual_max_dollars"] == pytest.approx(12000.0, abs=0.01)
    assert dining_custom["period_max_dollars"] == pytest.approx(expected_60d_cap, abs=0.01)
    assert dining_custom["is_over_max"] is True
    assert dining_custom["over_max_dollars"] == pytest.approx(4000.0 - expected_60d_cap, abs=0.02)

    # Over full last_12m, cap is unprorated $12,000 >= $4,000 -> is_over_max=False!
    cf = database.compute_register_cash_flow_telemetry(
        reference_date=end_dt.isoformat(), db_path=empty_db_path
    )
    dining_12m = next(
        c for c in cf["sankey_by_period"]["last_12m"]["categories"] if c["category_key"] == "dining"
    )
    assert dining_12m["period_max_dollars"] == pytest.approx(12000.0, abs=0.01)
    assert dining_12m["is_over_max"] is False

    # Verify YTD proration matches min(1.0, ytd_days / 365.25)
    mid_apr = date(cur_yr, 4, 15)
    database.create_transaction(
        account_id=chk["id"],
        posted_date=f"{cur_yr}-02-10",
        tx_type="cash_out",
        amount=-5000.0,
        payee="Spring Catering",
        category="dining",
        db_path=empty_db_path,
    )
    cf_ytd = database.compute_register_cash_flow_telemetry(
        reference_date=mid_apr.isoformat(), db_path=empty_db_path
    )
    ytd_days = (mid_apr - date(cur_yr, 1, 1)).days + 1
    expected_ytd_cap = round(12000.0 * min(1.0, ytd_days / 365.25), 2)
    dining_ytd = next(
        c for c in cf_ytd["sankey_by_period"]["ytd"]["categories"] if c["category_key"] == "dining"
    )
    assert dining_ytd["period_max_dollars"] == pytest.approx(expected_ytd_cap, abs=0.01)
    assert dining_ytd["is_over_max"] is True


# ---------------------------------------------------------------------------
# 5. Three Read-Only CSV Exports & Formula-Injection Neutralization
# ---------------------------------------------------------------------------


def test_three_csv_export_routes_and_formula_injection_neutralization(
    empty_db_path: Path,
) -> None:
    database.init_database(empty_db_path)
    today_iso = eastern_today().isoformat()

    chk = database.create_account(
        name="=EvilAcctName",
        account_type="checking",
        owner="person_1",
        db_path=empty_db_path,
    )
    brok = database.create_account(
        name="Core Taxable",
        account_type="taxable",
        owner="person_1",
        db_path=empty_db_path,
    )

    dangerous_payloads = [
        ("=CMD|' /C calc'!A0", "+SUM(1,2)"),
        ("-2+3", "@SUM(A1:A2)"),
        ("  =HYPERLINK(\"http://evil\")", "\t=1+1"),
    ]
    for idx, (bad_payee, bad_memo) in enumerate(dangerous_payloads):
        database.create_transaction(
            account_id=chk["id"],
            posted_date=today_iso,
            tx_type="cash_out",
            amount=-125.50 - idx,
            payee=bad_payee,
            memo=bad_memo,
            category="essential",
            db_path=empty_db_path,
        )

    database.create_transaction(
        account_id=brok["id"],
        posted_date="2024-06-14",
        tx_type="buy",
        ticker="SPY",
        shares_delta=10.0,
        price_per_share=500.0,
        amount=-5000.0,
        payee="Buy SPY",
        db_path=empty_db_path,
    )

    with TestClient(app) as client:
        # 1. Transactions CSV (18-column header + formula-injection neutralization)
        expected_tx_header = [
            "Date", "Account", "Account_Type", "Type", "Payee", "Category",
            "Transfer_Account", "Split", "Ticker", "Shares", "Price", "Fee",
            "Amount", "Running_Cash", "Reconciled", "Status", "Memo", "External_ID",
        ]
        r_tx = client.get(f"/api/export/transactions.csv?account_id={chk['id']}")
        assert r_tx.status_code == 200
        assert "text/csv" in r_tx.headers["content-type"]
        assert "attachment" in r_tx.headers["content-disposition"]
        tx_reader = csv.DictReader(io.StringIO(r_tx.text))
        assert tx_reader.fieldnames == expected_tx_header
        tx_rows = list(tx_reader)
        assert len(tx_rows) == 3
        for row in tx_rows:
            assert row["Account"].startswith("'=")
            assert row["Account_Type"] == "checking"
            assert row["Transfer_Account"] == ""
            assert row["Split"] == ""
            assert row["Payee"].startswith("'")
            assert row["Memo"].startswith("'")
            # Numeric Amount column remains a genuine negative number (NOT prefixed with ')
            assert not row["Amount"].startswith("'")
            assert float(row["Amount"]) < -125.0

        # 1b. Multi-leg split expansion (3 legs incl. paired split transfer, zero double-counting)
        sav = database.create_account(
            name="Emergency Savings",
            account_type="savings",
            owner="person_1",
            db_path=empty_db_path,
        )
        database.create_transaction(
            account_id=chk["id"],
            posted_date=today_iso,
            tx_type="cash_in",
            amount=1000.00,
            payee="Opening Paycheck",
            category="income",
            db_path=empty_db_path,
        )
        database.create_transaction(
            account_id=chk["id"],
            posted_date=today_iso,
            tx_type="cash_out",
            amount=-320.50,
            payee="Warehouse Club Checkout",
            memo="Saturday run",
            splits=[
                {"category": "groceries", "amount": -145.20, "memo": "Produce & pantry"},
                {"category": "household", "amount": -75.30, "memo": "=EvilFormulaLeg"},
                {
                    "category": "transfer",
                    "amount": -100.00,
                    "memo": "Savings sweep",
                    "transfer_account_id": sav["id"],
                },
            ],
            db_path=empty_db_path,
        )
        r_tx_split = client.get(f"/api/export/transactions.csv?account_id={chk['id']}")
        assert r_tx_split.status_code == 200
        chk_rows = list(csv.DictReader(io.StringIO(r_tx_split.text)))
        # 3 initial rows + 1 deposit + 3 expanded split legs (ZERO parent summary row) = 7 rows
        assert len(chk_rows) == 7
        split_legs = [r for r in chk_rows if r["Payee"] == "Warehouse Club Checkout"]
        assert [r["Split"] for r in split_legs] == ["1/3", "2/3", "3/3"]
        assert all(r["Account"].startswith("'=EvilAcctName") for r in split_legs)
        assert [r["Category"] for r in split_legs] == ["groceries", "household", "transfer"]
        assert [r["Type"] for r in split_legs] == ["cash_out", "cash_out", "transfer"]
        assert [r["Transfer_Account"] for r in split_legs] == ["", "", "Emergency Savings"]
        assert [float(r["Amount"]) for r in split_legs] == pytest.approx([-145.20, -75.30, -100.00])
        assert split_legs[0]["Running_Cash"] == ""
        assert split_legs[1]["Running_Cash"] == ""
        assert split_legs[2]["Running_Cash"] != ""
        assert split_legs[0]["Memo"] == "Saturday run — Produce & pantry"
        # Combined memo doesn't start with '=', while standalone dangerous leg memo also stays sanitized:
        assert split_legs[1]["Memo"] == "Saturday run — =EvilFormulaLeg"
        assert split_legs[2]["Memo"] == "Saturday run — Savings sweep"

        expected_chk_cash = round((-125.50 - 126.50 - 127.50) + 1000.00 - 320.50, 2)
        assert round(sum(float(r["Amount"]) for r in chk_rows), 2) == pytest.approx(expected_chk_cash)
        assert float(split_legs[2]["Running_Cash"]) == pytest.approx(expected_chk_cash)

        # Mirror transfer row in Emergency Savings populates Transfer_Account back to checking
        r_sav = client.get(f"/api/export/transactions.csv?account_id={sav['id']}")
        sav_rows = list(csv.DictReader(io.StringIO(r_sav.text)))
        assert len(sav_rows) == 1
        assert sav_rows[0]["Account_Type"] == "savings"
        assert sav_rows[0]["Type"] == "transfer"
        assert sav_rows[0]["Transfer_Account"].startswith("'=EvilAcctName")
        assert float(sav_rows[0]["Amount"]) == pytest.approx(100.00)

        # 1c. Mixed-sign split (paycheck: +$5,000 salary, -$1,200 taxes, -$300 savings transfer -> net +$3,500)
        #     stamps per-leg cash direction (`cash_in` vs `cash_out` vs `transfer`) so CSV re-import with
        #     `tx_type_col="Type"` preserves exact -$1,200 outflow sign and $0.01 ending cash balance.
        pay_chk = database.create_account(
            name="Payroll Checking",
            account_type="checking",
            owner="person_1",
            db_path=empty_db_path,
        )
        database.create_transaction(
            account_id=pay_chk["id"],
            posted_date=today_iso,
            tx_type="cash_in",
            amount=3500.00,
            payee="Acme Corp Payroll",
            memo="Biweekly payroll",
            splits=[
                {"category": "salary", "amount": 5000.00, "memo": "Gross wages"},
                {"category": "taxes", "amount": -1200.00, "memo": "Federal & FICA withholding"},
                {
                    "category": "transfer",
                    "amount": -300.00,
                    "memo": "Auto-save",
                    "transfer_account_id": sav["id"],
                },
            ],
            db_path=empty_db_path,
        )
        r_pay_csv = client.get(f"/api/export/transactions.csv?account_id={pay_chk['id']}")
        assert r_pay_csv.status_code == 200
        pay_rows = list(csv.DictReader(io.StringIO(r_pay_csv.text)))
        assert len(pay_rows) == 3
        assert [r["Split"] for r in pay_rows] == ["1/3", "2/3", "3/3"]
        assert [r["Type"] for r in pay_rows] == ["cash_in", "cash_out", "transfer"]
        assert [float(r["Amount"]) for r in pay_rows] == pytest.approx([5000.00, -1200.00, -300.00])
        assert round(sum(float(r["Amount"]) for r in pay_rows), 2) == pytest.approx(3500.00)

        from ebenezer.ingestion import import_csv_transactions

        rt_chk = database.create_account(
            name="Roundtrip Payroll Checking",
            account_type="checking",
            owner="person_1",
            db_path=empty_db_path,
        )
        import_csv_transactions(
            account_id=rt_chk["id"],
            csv_text=r_pay_csv.text,
            column_mapping={
                "date_col": "Date",
                "tx_type_col": "Type",
                "payee_col": "Payee",
                "amount_col": "Amount",
                "category_col": "Category",
                "memo_col": "Memo",
            },
            db_path=empty_db_path,
        )
        ledgers_after = database.compute_account_ledgers(db_path=empty_db_path)
        rt_acct_summary = next(
            a for a in ledgers_after["accounts"] if int(a["id"]) == int(rt_chk["id"])
        )
        assert float(rt_acct_summary["cash_balance"]) == pytest.approx(3500.00, abs=0.01)

        # 2. Positions CSV
        r_pos = client.get("/api/export/positions.csv?portfolio_id=primary")
        assert r_pos.status_code == 200
        pos_rows = list(csv.DictReader(io.StringIO(r_pos.text)))
        assert len(pos_rows) == 1
        assert pos_rows[0]["Ticker"] == "SPY"
        assert float(pos_rows[0]["Shares"]) == pytest.approx(10.0)
        assert float(pos_rows[0]["Cost_Basis"]) == pytest.approx(5000.0)
        assert float(pos_rows[0]["Market_Value"]) == pytest.approx(
            10.0 * float(pos_rows[0]["Last_Price"]), abs=0.05
        )

        # 3. Projections Schedule CSV (optimal vs no_conversions, real vs nominal)
        dash = client.get("/api/dashboard").json()
        dec = dash["widgets"]["decumulation_tax_projection"]
        for tax_mode, traj_key in (("optimal", "trajectory"), ("no_conversions", "naive_trajectory")):
            r_proj = client.get(
                f"/api/export/projections-schedule.csv?tax_mode={tax_mode}&dollars_mode=real"
            )
            assert r_proj.status_code == 200
            proj_rows = list(csv.DictReader(io.StringIO(r_proj.text)))
            expected_traj = dec[traj_key]
            assert len(proj_rows) == len(expected_traj)
            assert int(proj_rows[0]["Year"]) == int(expected_traj[0]["year"])
            assert float(proj_rows[0]["Total_Portfolio"]) == pytest.approx(
                float(expected_traj[0]["total_bal"]), abs=0.05
            )

        r_nom = client.get(
            "/api/export/projections-schedule.csv?tax_mode=optimal&dollars_mode=nominal"
        )
        assert r_nom.status_code == 200
        nom_rows = list(csv.DictReader(io.StringIO(r_nom.text)))
        expected_nom_traj = dec["nominal_trajectory"]
        assert len(nom_rows) == len(expected_nom_traj)
        assert float(nom_rows[-1]["Total_Portfolio"]) == pytest.approx(
            float(expected_nom_traj[-1]["total_bal"]), abs=0.05
        )


# ---------------------------------------------------------------------------
# 6. `Origin` & `Sec-Fetch-Site` State-Mutating Guard Middleware
# ---------------------------------------------------------------------------


def test_origin_and_sec_fetch_site_middleware_blocks_cross_origin_mutations(
    tmp_db_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(tmp_db_path)

    with TestClient(app) as client:
        rev_before = client.get("/api/state/revision").json()["state_revision"]

        blocked_header_cases = [
            {"Sec-Fetch-Site": "cross-site"},
            {"Origin": "null", "Host": "127.0.0.1:8080"},
            {"Origin": "https://evil-attacker.example", "Host": "127.0.0.1:8080"},
            {"Origin": "http://127.0.0.1:9999", "Host": "127.0.0.1:8080"},
            {"Origin": "https://ebenezer.local:443", "Host": "ebenezer.local"},
            {"Origin": "https://ebenezer.local:443", "Host": "ebenezer.local", "X-Forwarded-Proto": "https", "Sec-Fetch-Site": "none"},
            {"Origin": "https://127.0.0.1:8080", "Host": "127.0.0.1:8080"},
            {"Origin": "http://127.0.0.1:8080", "Host": "evil@127.0.0.1:8080"},
            {"Origin": "http://u:p@127.0.0.1:8080", "Host": "127.0.0.1:8080"},
        ]

        monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="ebenezer.main"):
            for bad_headers in blocked_header_cases:
                resp = client.patch(
                    "/api/profile",
                    json={"person_1_name": "ShouldBeBlocked"},
                    headers=bad_headers,
                )
                assert resp.status_code == 403, f"Expected 403 for headers {bad_headers}"
                assert resp.json() == {"detail": "Cross-origin state-mutating request blocked."}
                vary_hdr = resp.headers.get("vary", "")
                assert "Origin" in vary_hdr and "Sec-Fetch-Site" in vary_hdr

        assert any(r.levelno == logging.WARNING for r in caplog.records)
        assert not any(r.levelno >= logging.ERROR for r in caplog.records)
        assert client.get("/api/state/revision").json()["state_revision"] == rev_before
        assert database.get_user_profile(tmp_db_path)["person_1_name"] != "ShouldBeBlocked"

        # Read-only GET requests pass through even with cross-site headers
        get_resp = client.get("/api/dashboard", headers={"Sec-Fetch-Site": "cross-site"})
        assert get_resp.status_code == 200

        # Same-origin (including default :80/:443 normalization), Sec-Fetch-Site: same-origin / none,
        # and headerless CLI requests all succeed cleanly
        ok_cases = [
            {"Origin": "http://127.0.0.1:8080", "Host": "127.0.0.1:8080", "Sec-Fetch-Site": "same-origin"},
            {"Origin": "http://ebenezer.local:80", "Host": "ebenezer.local"},
            {},
        ]
        for idx, ok_headers in enumerate(ok_cases):
            ok_resp = client.patch(
                "/api/profile",
                json={"person_1_name": f"AllowedName{idx}"},
                headers=ok_headers,
            )
            assert ok_resp.status_code == 200, f"Expected 200 for {ok_headers}: {ok_resp.text}"

        # Trusted reverse-proxy mode honors X-Forwarded-Proto=https when EBENEZER_TRUST_PROXY_HEADERS=1
        # and enforces non-loopback passcode session authentication before allowing API mutations.
        monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
        proxied_unauth = client.patch(
            "/api/profile",
            json={"person_1_name": "BlockedWithoutPasscode"},
            headers={
                "Origin": "https://ebenezer.local:443",
                "Host": "ebenezer.local",
                "X-Forwarded-Proto": "https",
                "Sec-Fetch-Site": "none",
            },
        )
        assert proxied_unauth.status_code == 401
        passcode, _, _ = secrets_store.get_network_access_credentials_record()
        unlock_resp = client.post(
            "/api/auth/unlock",
            json={"passcode": passcode},
            headers={
                "Origin": "https://ebenezer.local:443",
                "Host": "ebenezer.local",
                "X-Forwarded-Proto": "https",
            },
        )
        assert unlock_resp.status_code == 200
        assert "Secure" in unlock_resp.headers.get("set-cookie", "")
        proxied_tok = unlock_resp.cookies.get("eb_access_session")
        assert proxied_tok
        client.headers["Cookie"] = f"eb_access_session={proxied_tok}"
        proxied_ok = client.patch(
            "/api/profile",
            json={"person_1_name": "AllowedProxied"},
            headers={
                "Origin": "https://ebenezer.local:443",
                "Host": "ebenezer.local",
                "X-Forwarded-Proto": "https",
                "Sec-Fetch-Site": "none",
            },
        )
        assert proxied_ok.status_code == 200, proxied_ok.text


# ---------------------------------------------------------------------------
# 7. Milestone B Adversarial Audit Regressions (Win64 Prototypes, URL Scrub & Closed Accounts)
# ---------------------------------------------------------------------------


def test_win32_dpapi_configure_prototypes_sets_64bit_safe_argtypes_and_restypes() -> None:
    class _FnStub:
        def __call__(self, *args: Any) -> int:
            return 0

    class _StubCrypt32:
        def __init__(self) -> None:
            self.CryptProtectData = _FnStub()
            self.CryptUnprotectData = _FnStub()

    class _StubKernel32:
        def __init__(self) -> None:
            self.LocalFree = _FnStub()

    c32 = _StubCrypt32()
    k32 = _StubKernel32()
    secrets_store._configure_win32_dpapi_prototypes(c32, k32)

    assert c32.CryptProtectData.argtypes == [
        ctypes.POINTER(secrets_store.DATA_BLOB),
        ctypes.c_wchar_p,
        ctypes.POINTER(secrets_store.DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(secrets_store.DATA_BLOB),
    ]
    assert c32.CryptProtectData.restype == ctypes.c_int

    assert c32.CryptUnprotectData.argtypes == [
        ctypes.POINTER(secrets_store.DATA_BLOB),
        ctypes.c_void_p,
        ctypes.POINTER(secrets_store.DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(secrets_store.DATA_BLOB),
    ]
    assert c32.CryptUnprotectData.restype == ctypes.c_int

    assert k32.LocalFree.argtypes == [ctypes.c_void_p]
    assert k32.LocalFree.restype == ctypes.c_void_p


def test_simplefin_httpx_errors_scrub_url_credentials_and_return_http_400(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    database.init_database(empty_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=empty_db_path)
    chk = database.create_account(
        name="Checking", account_type="checking", owner="person_1", db_path=empty_db_path
    )

    secret_url = "https://secret_u:secret_pw@beta-bridge.simplefin.org/simplefin"
    secret_claim = "https://beta-bridge.simplefin.org/simplefin/claim/SUPER_SECRET_CLAIM_999"
    claim_b64 = base64.b64encode(secret_claim.encode("utf-8")).decode("ascii")
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))
        ],
    )

    class _FailingHttpxClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FailingHttpxClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def post(self, url: str, *args: Any, **kwargs: Any) -> Any:
            req = httpx.Request("POST", url)
            raise httpx.ConnectError(f"Failed connecting to {url}", request=req)

        def get(self, url: str, *args: Any, **kwargs: Any) -> Any:
            req = httpx.Request("GET", url)
            resp = httpx.Response(502, request=req)
            raise httpx.HTTPStatusError(
                f"502 Bad Gateway for url '{url}'", request=req, response=resp
            )

    monkeypatch.setattr(httpx, "Client", _FailingHttpxClient)

    with pytest.raises(ValueError, match="SimpleFIN request failed") as exc_claim:
        ingestion.exchange_simplefin_setup_token(claim_b64, db_path=empty_db_path)
    assert "SUPER_SECRET_CLAIM_999" not in str(exc_claim.value)

    with TestClient(app) as client:
        r_prev = client.post(
            "/api/transactions/preview-simplefin",
            json={"setup_token": secret_url},
        )
        assert r_prev.status_code == 400
        assert "secret_u" not in r_prev.text
        assert "secret_pw" not in r_prev.text
        assert "***:***" in r_prev.text

        r_imp = client.post(
            "/api/transactions/import-simplefin",
            json={"account_id": chk["id"], "access_url": secret_url},
        )
        assert r_imp.status_code == 400
        assert "secret_u" not in r_imp.text
        assert "secret_pw" not in r_imp.text
        assert "***:***" in r_imp.text


def test_simplefin_sync_rejects_explicit_closed_accounts_and_skips_closed_in_background_poll(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(empty_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=empty_db_path)

    open_acct = database.create_account(
        name="Active Checking", account_type="checking", owner="person_1", db_path=empty_db_path
    )
    closed_acct = database.create_account(
        name="Old Closed Checking", account_type="checking", owner="person_1", db_path=empty_db_path
    )

    now_ts = int(datetime.now(timezone.utc).timestamp())
    sfin_feed = {
        "accounts": [
            {
                "id": "sf-open",
                "name": "Active Checking",
                "balance": "500.00",
                "balance-date": now_ts,
                "transactions": [
                    {
                        "id": "tx-open-1",
                        "posted": now_ts,
                        "amount": "-12.00",
                        "description": "OPEN ACCT TX",
                    }
                ],
            },
            {
                "id": "sf-closed",
                "name": "Old Checking",
                "balance": "0.00",
                "balance-date": now_ts,
                "transactions": [
                    {
                        "id": "tx-closed-1",
                        "posted": now_ts,
                        "amount": "-99.00",
                        "description": "CLOSED ACCT TX",
                    }
                ],
            },
        ]
    }

    # Map both accounts while open, then close `closed_acct`
    database.update_account(open_acct["id"], {"simplefin_account_id": "sf-open"}, db_path=empty_db_path)
    database.update_account(
        closed_acct["id"],
        {"simplefin_account_id": "sf-closed", "is_closed": True},
        db_path=empty_db_path,
    )

    with TestClient(app) as client:
        # Explicit account_mappings targeting closed_acct -> HTTP 400
        r_map_closed = client.post(
            "/api/transactions/import-simplefin",
            json={
                "account_mappings": {"sf-closed": closed_acct["id"]},
                "mock_payload": sfin_feed,
            },
        )
        assert r_map_closed.status_code == 400
        assert "closed" in r_map_closed.json()["detail"].lower()

        # Explicit account_id targeting closed_acct -> HTTP 400
        r_aid_closed = client.post(
            "/api/transactions/import-simplefin",
            json={
                "account_id": closed_acct["id"],
                "mock_payload": {"accounts": [sfin_feed["accounts"][1]]},
            },
        )
        assert r_aid_closed.status_code == 400
        assert "closed" in r_aid_closed.json()["detail"].lower()

    # Background / refresh-all sync (account_mappings=None, account_id=None) skips closed account cleanly
    bg_res = ingestion.sync_simplefin_transactions(
        mock_payload=sfin_feed, db_path=empty_db_path
    )
    assert bg_res["synced_account_ids"] == [open_acct["id"]]
    assert bg_res["imported_count"] == 1
    assert database.list_transactions(account_id=closed_acct["id"], db_path=empty_db_path) == []


def test_simplefin_ssrf_https_only_dns_rebinding_and_redirect_blocking(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    database.init_database(empty_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=empty_db_path)
    chk = database.create_account(
        name="Checking", account_type="checking", owner="person_1", db_path=empty_db_path
    )

    httpx_calls: List[str] = []

    class _RecordingHttpxClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            httpx_calls.append(f"init:{kwargs.get('follow_redirects')}")
            assert kwargs.get("follow_redirects") is False

        def __enter__(self) -> "_RecordingHttpxClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def post(self, url: str, *args: Any, **kwargs: Any) -> Any:
            httpx_calls.append(f"post:{url}")
            req = httpx.Request("POST", url)
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data"},
                request=req,
            )

        def get(self, url: str, *args: Any, **kwargs: Any) -> Any:
            httpx_calls.append(f"get:{url}")

            class _Fake302:
                status_code = 302
                is_redirect = True

                def raise_for_status(self) -> None:
                    return None

            return _Fake302()

    monkeypatch.setattr(httpx, "Client", _RecordingHttpxClient)

    # 1. http:// and non-public IP literals / hostnames rejected before any httpx.Client instantiation
    ssrf_urls = [
        "http://beta-bridge.simplefin.org/simplefin",
        "HTTP://beta-bridge.simplefin.org/simplefin",
        "https://127.0.0.1/simplefin",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.1/simplefin",
        "https://172.16.0.1/simplefin",
        "https://192.168.1.1/simplefin",
        "https://224.0.0.1/simplefin",
        "https://0.0.0.0/simplefin",
        "https://100.64.0.1/simplefin",
        "https://[::1]/simplefin",
        "https://[::ffff:127.0.0.1]/simplefin",
        "https://[fe80::1]/simplefin",
        "https://[fc00::1]/simplefin",
        "https://[2002:7f00:0001::1]/simplefin",
        "https://2130706433/simplefin",
        "https://0x7f000001/simplefin",
        "https://0177.0.0.1/simplefin",
        "https://localhost/simplefin",
        "https://sub.localhost/simplefin",
        "https://nas.local/simplefin",
        "https://svc.internal/simplefin",
        "https://metadata/latest",
    ]
    slug = secrets_store.resolve_datafile_slug_for_db_path(empty_db_path)
    for bad_url in ssrf_urls:
        with pytest.raises(ValueError):
            secrets_store.validate_simplefin_https_url(bad_url, resolve_dns=False)
        with pytest.raises(ValueError):
            secrets_store.set_simplefin_access_url(slug, bad_url)
        with pytest.raises(ValueError):
            database.update_user_profile({"simplefin_access_url": bad_url}, db_path=empty_db_path)
        bad_b64 = base64.b64encode(bad_url.encode("utf-8")).decode("ascii")
        with pytest.raises(ValueError):
            ingestion.exchange_simplefin_setup_token(bad_b64, db_path=empty_db_path)
        with pytest.raises(ValueError):
            ingestion.preview_simplefin_accounts(setup_token=bad_url, db_path=empty_db_path)
        with pytest.raises(ValueError):
            ingestion.sync_simplefin_transactions(
                account_id=chk["id"], access_url=bad_url, db_path=empty_db_path
            )
    assert httpx_calls == []

    # 2. DNS-rebinding host resolving to private or mixed (public + private) IPs is blocked on outbound calls
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443)),
        ],
    )
    rebind_url = "https://u:pw@rebind.simplefin.org/simplefin"
    rebind_b64 = base64.b64encode(rebind_url.encode("utf-8")).decode("ascii")
    with pytest.raises(ValueError, match="non-public IP"):
        ingestion.exchange_simplefin_setup_token(rebind_b64, db_path=empty_db_path)
    with pytest.raises(ValueError, match="non-public IP"):
        ingestion.preview_simplefin_accounts(setup_token=rebind_url, db_path=empty_db_path)
    with pytest.raises(ValueError, match="non-public IP"):
        ingestion.sync_simplefin_transactions(
            account_id=chk["id"], access_url=rebind_url, db_path=empty_db_path
        )
    assert httpx_calls == []

    # 3. Valid public DNS passes preflight, enforces follow_redirects=False, and blocks 302 redirects without leaking Location
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    pub_claim_b64 = base64.b64encode(
        b"https://beta-bridge.simplefin.org/simplefin/claim/TOKEN123"
    ).decode("ascii")
    with pytest.raises(ValueError, match="redirects are not permitted") as exc_post:
        ingestion.exchange_simplefin_setup_token(pub_claim_b64, db_path=empty_db_path)
    assert "169.254.169.254" not in str(exc_post.value)

    with TestClient(app) as client:
        r_prev = client.post(
            "/api/transactions/preview-simplefin",
            json={"setup_token": "https://u:pw@beta-bridge.simplefin.org/simplefin"},
        )
        assert r_prev.status_code == 400
        assert "redirects are not permitted" in r_prev.json()["detail"]

        r_imp = client.post(
            "/api/transactions/import-simplefin",
            json={
                "account_id": chk["id"],
                "access_url": "https://u:pw@beta-bridge.simplefin.org/simplefin",
            },
        )
        assert r_imp.status_code == 400
        assert "redirects are not permitted" in r_imp.json()["detail"]


def test_simplefin_url_and_claim_token_scrubbing_edge_cases(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    assert (
        secrets_store.scrub_url_credentials("Err at HTTPS://ONLY_TOKEN@beta-bridge.simplefin.org/s?email=a@b.com")
        == "Err at HTTPS://***@beta-bridge.simplefin.org/s?email=a@b.com"
    )
    assert (
        secrets_store.scrub_url_credentials("Err at https://usr:pwd@beta-bridge.simplefin.org/s")
        == "Err at https://***:***@beta-bridge.simplefin.org/s"
    )

    mixed_claim = "HTTPS://Beta-Bridge.SimpleFIN.org:443/SimpleFIN/CLAIM/MixedSecret999"
    scrubbed = simplefin_sync.scrub_claim_url(
        "Failed POST https://beta-bridge.simplefin.org/simplefin/claim/MixedSecret999",
        mixed_claim,
    )
    assert "MixedSecret999" not in scrubbed

    database.init_database(empty_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=empty_db_path)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )

    class _ErrClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_ErrClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def post(self, url: str, *args: Any, **kwargs: Any) -> Any:
            req = httpx.Request("POST", url)
            raise httpx.ConnectError(f"Connect failed for {req.url}", request=req)

    monkeypatch.setattr(httpx, "Client", _ErrClient)
    claim_b64 = base64.b64encode(mixed_claim.encode("utf-8")).decode("ascii")
    with pytest.raises(ValueError, match="SimpleFIN request failed") as exc_info:
        ingestion.exchange_simplefin_setup_token(claim_b64, db_path=empty_db_path)
    assert "MixedSecret999" not in str(exc_info.value)


def test_secrets_json_corrupt_and_cross_os_dpapi_resilience(
    tmp_db_path: Path, tmp_path: Path
) -> None:
    database.init_database(tmp_db_path)
    secrets_path = tmp_path / "secrets.json"
    slug = secrets_store.resolve_datafile_slug_for_db_path(tmp_db_path)

    for bad_payload in (
        "{not valid json",
        json.dumps(
            {
                "version": 1,
                "format": "win32_dpapi_v1",
                "payload_b64": base64.b64encode(b"windows-dpapi-ciphertext").decode("ascii"),
            }
        ),
        json.dumps({"version": 1, "format": "win32_dpapi_v1", "payload_b64": "!!!not-base64!!!"}),
    ):
        secrets_path.write_text(bad_payload, encoding="utf-8")
        assert secrets_store.has_simplefin_access_url(slug, data_dir=tmp_path) is False
        with TestClient(app) as client:
            assert client.get("/").status_code == 200
            r_dash = client.get("/api/dashboard")
            assert r_dash.status_code == 200
            assert r_dash.json()["user_profile"]["has_simplefin_credentials"] is False
            r_prof = client.get("/api/profile")
            assert r_prof.status_code == 200
            assert r_prof.json()["has_simplefin_credentials"] is False
            r_del = client.delete("/api/transactions/simplefin-credentials")
            assert r_del.status_code == 200
            assert r_del.json()["has_simplefin_credentials"] is False

    # Symlink attack on secrets.json (including broken symlink) still raises RuntimeError
    if secrets_path.exists():
        secrets_path.unlink()
    secrets_path.symlink_to(tmp_path / "nonexistent_target.json")
    with pytest.raises(RuntimeError, match="symlink"):
        secrets_store.has_simplefin_access_url(slug, data_dir=tmp_path)
    with pytest.raises(RuntimeError, match="symlink"):
        secrets_store.clear_simplefin_access_url(slug, data_dir=tmp_path)


def test_loopback_host_header_dns_rebinding_guard(
    tmp_db_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from starlette.requests import Request
    from starlette.responses import Response
    from ebenezer.main import apply_security_headers

    database.init_database(tmp_db_path)

    # 1. TestClient bound to loopback ("127.0.0.1", 8080) blocks untrusted Host across ALL methods
    with TestClient(app, base_url="http://127.0.0.1:8080") as client:
        for bad_host in (
            "evil.example",
            "evil.example:8080",
            "127.0.0.1.evil.com",
            "0.0.0.0.evil.com:8080",
            "localhost.evil.com",
            "evil@127.0.0.1:8080",
            "evil@0.0.0.0:8080",
            "192.168.1.50:8080",
            "",
        ):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="ebenezer.main"):
                for method, path in (
                    ("GET", "/"),
                    ("GET", "/api/profile"),
                    ("POST", "/api/snapshot/export"),
                    ("PATCH", "/api/profile"),
                    ("DELETE", "/api/transactions/simplefin-credentials"),
                ):
                    resp = client.request(method, path, headers={"Host": bad_host})
                    assert resp.status_code == 403, f"Expected 403 for {method} {path} Host={bad_host!r}"
                    assert resp.json() == {"detail": "Untrusted Host header blocked on loopback listener."}
            assert any(r.levelno == logging.WARNING for r in caplog.records)

        for ok_host in (
            "localhost",
            "localhost:8080",
            "sub.localhost:8080",
            "127.0.0.1:8080",
            "127.0.1.1:8080",
            "0.0.0.0:8080",
            "0.0.0.0",
            "[::1]:8080",
            "::1",
            "[::]:8080",
            "::",
        ):
            ok_resp = client.get("/api/state/revision", headers={"Host": ok_host})
            assert ok_resp.status_code == 200, f"Expected 200 for Host={ok_host!r}: {ok_resp.text}"

        # Navigating locally to http://0.0.0.0:8080 works for GET / and same-origin POSTs,
        # while still blocking cross-origin POSTs to 0.0.0.0:8080.
        r_root_zero = client.get("/", headers={"Host": "0.0.0.0:8080"})
        assert r_root_zero.status_code == 200
        r_same_orig_zero = client.post(
            "/api/snapshot/export",
            headers={
                "Host": "0.0.0.0:8080",
                "Origin": "http://0.0.0.0:8080",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        assert r_same_orig_zero.status_code == 200
        r_cross_orig_zero = client.post(
            "/api/snapshot/export",
            headers={
                "Host": "0.0.0.0:8080",
                "Origin": "http://evil.example:8080",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        assert r_cross_orig_zero.status_code == 403
        assert r_cross_orig_zero.json() == {"detail": "Cross-origin state-mutating request blocked."}

    # 2. Direct ASGI scope check for IPv6 loopback listener & LAN interface listener
    import asyncio

    async def _run_scope_checks() -> None:
        async def _ok_next(_: Request) -> Response:
            return Response(content="ok", media_type="text/plain")

        v6_bad = Request(
            {
                "type": "http",
                "method": "GET",
                "scheme": "http",
                "path": "/api/profile",
                "server": ("::1", 8080),
                "headers": [(b"host", b"rebind.attacker.example:8080")],
            }
        )
        r_v6_bad = await apply_security_headers(v6_bad, _ok_next)
        assert r_v6_bad.status_code == 403

        lan_ok = Request(
            {
                "type": "http",
                "method": "GET",
                "scheme": "http",
                "path": "/api/profile",
                "server": ("192.168.1.50", 8080),
                "headers": [(b"host", b"192.168.1.50:8080")],
            }
        )
        r_lan_ok = await apply_security_headers(lan_ok, _ok_next)
        assert r_lan_ok.status_code == 200

    asyncio.run(_run_scope_checks())


# ---------------------------------------------------------------------------
# 8. Single-Owner POSIX `0o700` / `0o600` Storage Hardening & AST Gate
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX directory/file mode bits apply only on non-Windows platforms.",
)
def test_posix_0700_0600_local_storage_hardening_across_all_persistence_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "fresh_wc_data"
    snap_path = data_dir / "dashboard_snapshot.json"
    meta_json_path = data_dir / "ticker_metadata.json"
    existing_gdrive_dir = tmp_path / "existing_gdrive_sync"
    new_gdrive_dir = tmp_path / "new_gdrive_sync"

    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(snap_path))
    monkeypatch.setenv("EBENEZER_TICKER_METADATA_PATH", str(meta_json_path))
    monkeypatch.setattr(secrets_store, "use_windows_dpapi", lambda: False)

    prev_umask = os.umask(0o022)
    try:
        existing_gdrive_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(existing_gdrive_dir, 0o755)
        assert (existing_gdrive_dir.lstat().st_mode & 0o777) == 0o755

        # 1. Multi-file initialization, fast market-price copy (`create_datafile`), & hot backup (`duplicate_datafile`)
        init_listing = datafile_manager.list_datafiles(data_dir=data_dir)
        my_db = Path(init_listing["active_db_path"])
        with database.get_db_connection(db_path=my_db, write=True) as conn:
            conn.execute(
                """
                INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source)
                VALUES ('SPY', '2025-12-31', 590.0, 595.0, 595.0, 0.043, 'eod')
                """
            )
            wal_my = Path(f"{my_db}-wal")
            shm_my = Path(f"{my_db}-shm")
            assert wal_my.exists() and (wal_my.lstat().st_mode & 0o777) == 0o600
            assert shm_my.exists() and (shm_my.lstat().st_mode & 0o777) == 0o600

        created = datafile_manager.create_datafile(
            "Secondary Plan",
            data_dir=data_dir,
            switch_to=True,
            seed_market_from_db=my_db,
        )
        sec_db = Path(created["active_db_path"])
        acct = database.create_account(
            name="Private Checking",
            account_type="checking",
            owner="person_1",
            db_path=sec_db,
        )
        with database.get_db_connection(db_path=sec_db, write=True) as conn:
            conn.execute(
                "UPDATE accounts SET notes = 'wal sidecar active check' WHERE id = ?",
                (acct["id"],),
            )
            for sidecar in (sec_db, Path(f"{sec_db}-wal"), Path(f"{sec_db}-shm")):
                assert sidecar.exists(), f"Expected SQLite file/sidecar {sidecar}"
                assert (sidecar.lstat().st_mode & 0o777) == 0o600

        duplicated = datafile_manager.duplicate_datafile(
            "secondary_plan",
            "Duplicated Plan",
            data_dir=data_dir,
            switch_to=True,
        )
        dup_db = Path(duplicated["active_db_path"])
        assert (dup_db.lstat().st_mode & 0o777) == 0o600

        # 2. Pre-migration `.bak.<version>` backup
        bak_path = create_pre_migration_backup(sec_db, "0.9.0")
        assert bak_path.is_file()
        assert (bak_path.lstat().st_mode & 0o777) == 0o600

        # 3. SimpleFIN credentials (`secrets.json`)
        secrets_store.set_simplefin_access_url(
            "secondary_plan",
            "https://u:pw@beta-bridge.simplefin.org/simplefin",
            data_dir=data_dir,
        )
        secrets_file = data_dir / "secrets.json"
        assert secrets_file.is_file()
        assert (secrets_file.lstat().st_mode & 0o777) == 0o600

        # 4. Snapshot export to `<data_dir>/dashboard_snapshot.json`, pre-existing `0o755` external folder,
        #    and newly created external sync folder
        snap_res = snapshot_sync.export_dashboard_snapshot(
            db_path=sec_db,
            snapshot_path=snap_path,
            gdrive_override_path=existing_gdrive_dir,
        )
        assert snap_path.is_file()
        assert (snap_path.lstat().st_mode & 0o777) == 0o600
        ext_snap_file = Path(str(snap_res["gdrive_synced_to"]))
        assert ext_snap_file == existing_gdrive_dir / "dashboard_snapshot.json"
        assert ext_snap_file.is_file()
        assert (existing_gdrive_dir.lstat().st_mode & 0o777) == 0o755
        assert (ext_snap_file.lstat().st_mode & 0o777) == 0o600

        new_snap_res = snapshot_sync.export_dashboard_snapshot(
            db_path=sec_db,
            snapshot_path=snap_path,
            gdrive_override_path=new_gdrive_dir,
        )
        new_ext_snap_file = Path(str(new_snap_res["gdrive_synced_to"]))
        assert (new_gdrive_dir.lstat().st_mode & 0o777) == 0o700
        assert (new_ext_snap_file.lstat().st_mode & 0o777) == 0o600

        # 5. Runtime `ticker_metadata.json` seed & explicit save
        ticker_metadata.load_ticker_metadata(metadata_path=meta_json_path)
        assert meta_json_path.is_file()
        assert (meta_json_path.lstat().st_mode & 0o777) == 0o600
        os.chmod(meta_json_path, 0o644)
        ticker_metadata.save_ticker_metadata(
            {"SPY": {"name": "S&P 500", "class": "Equity"}},
            metadata_path=meta_json_path,
        )
        assert (meta_json_path.lstat().st_mode & 0o777) == 0o600

        # 6. Directory and exhaustive file mode check across `<data_dir>` and `<data_dir>/files`
        files_dir = data_dir / "files"
        assert (data_dir.lstat().st_mode & 0o777) == 0o700
        assert (files_dir.lstat().st_mode & 0o777) == 0o700
        active_meta = data_dir / "active_datafile.json"
        assert active_meta.is_file()
        assert (active_meta.lstat().st_mode & 0o777) == 0o600

        for child in list(data_dir.iterdir()) + list(files_dir.iterdir()):
            if child.is_file():
                assert (child.lstat().st_mode & 0o777) == 0o600, (
                    f"Expected 0o600 on {child}, got {oct(child.lstat().st_mode & 0o777)}"
                )
    finally:
        os.umask(prev_umask)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX directory/file mode bits apply only on non-Windows platforms.",
)
def test_posix_legacy_0755_0644_storage_tightened_on_startup_and_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "legacy_wc_data"
    files_dir = data_dir / "files"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)

    prev_umask = os.umask(0o022)
    raw_holder: sqlite3.Connection | None = None
    try:
        listing = datafile_manager.list_datafiles(data_dir=data_dir)
        db_path = Path(listing["active_db_path"])
        meta_path = data_dir / "active_datafile.json"
        wal_path = Path(f"{db_path}-wal")
        shm_path = Path(f"{db_path}-shm")

        # Hold an open connection so SQLite keeps `-wal` and `-shm` materialized on disk while widening modes
        raw_holder = sqlite3.connect(str(db_path))
        raw_holder.execute("PRAGMA journal_mode=WAL;")
        raw_holder.execute(
            "UPDATE system_state SET last_mutation_type = 'legacy_mode_seed' WHERE id = 1"
        )
        raw_holder.commit()
        assert wal_path.is_file() and shm_path.is_file()

        legacy_top_meta = data_dir / "ticker_metadata.json"
        legacy_top_snap = data_dir / "dashboard_snapshot.json"
        legacy_top_secrets = data_dir / "secrets.json"
        legacy_top_meta.write_text('{"SPY": {"name": "S&P 500", "class": "Equity"}}', encoding="utf-8")
        legacy_top_snap.write_text("{}", encoding="utf-8")
        legacy_top_secrets.write_text(
            '{"version": 1, "format": "posix_0600_v1", "simplefin": {}}',
            encoding="utf-8",
        )

        os.chmod(data_dir, 0o755)
        os.chmod(files_dir, 0o755)
        all_legacy_files = (
            db_path,
            wal_path,
            shm_path,
            meta_path,
            legacy_top_meta,
            legacy_top_snap,
            legacy_top_secrets,
        )
        for f_target in all_legacy_files:
            os.chmod(f_target, 0o644)
            assert (f_target.lstat().st_mode & 0o777) == 0o644

        assert (data_dir.lstat().st_mode & 0o777) == 0o755
        assert (files_dir.lstat().st_mode & 0o777) == 0o755

        datafile_manager.list_datafiles(data_dir=data_dir)
        with database.get_db_connection(db_path=db_path, write=False) as conn:
            assert conn.execute("SELECT id FROM system_state WHERE id = 1").fetchone() is not None

        assert (data_dir.lstat().st_mode & 0o777) == 0o700
        assert (files_dir.lstat().st_mode & 0o777) == 0o700
        for f_target in all_legacy_files:
            assert f_target.is_file()
            assert (f_target.lstat().st_mode & 0o777) == 0o600

        # Direct read calls on `load_ticker_metadata` and `get_simplefin_access_url` also tighten `0o644` -> `0o600`
        os.chmod(legacy_top_meta, 0o644)
        os.chmod(legacy_top_secrets, 0o644)
        assert "SPY" in ticker_metadata.load_ticker_metadata(metadata_path=legacy_top_meta)
        assert secrets_store.get_simplefin_access_url("my_household", data_dir=data_dir) == ""
        assert (legacy_top_meta.lstat().st_mode & 0o777) == 0o600
        assert (legacy_top_secrets.lstat().st_mode & 0o777) == 0o600

        # Direct `get_db_connection` on `<data_dir>/files/<slug>.db` also tightens pre-existing `0o755` `<data_dir>`
        direct_dir = tmp_path / "direct_wc_data"
        direct_files = direct_dir / "files"
        direct_files.mkdir(parents=True, exist_ok=True)
        os.chmod(direct_dir, 0o755)
        os.chmod(direct_files, 0o755)
        monkeypatch.setenv("EBENEZER_DATA_DIR", str(direct_dir))
        with database.get_db_connection(db_path=direct_files / "my_household.db", write=True) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS t_check (id INTEGER PRIMARY KEY)")
        assert (direct_dir.lstat().st_mode & 0o777) == 0o700
        assert (direct_files.lstat().st_mode & 0o777) == 0o700
    finally:
        if raw_holder is not None:
            raw_holder.close()
        os.umask(prev_umask)


def test_private_permission_helpers_symlink_safety_docker_uid_and_win32_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_target = tmp_path / "outside_target.txt"
    real_target.write_text("keep-0644", encoding="utf-8")
    if sys.platform != "win32":
        os.chmod(real_target, 0o644)

    sym_file = tmp_path / "symlink_to_target.txt"
    sym_file.symlink_to(real_target)

    # 1. `harden_private_file_permissions` never traverses symlinks or touches directories/special targets
    secrets_store.harden_private_file_permissions(sym_file)
    if sys.platform != "win32":
        assert (real_target.lstat().st_mode & 0o777) == 0o644
    secrets_store.harden_private_file_permissions(":memory:")
    secrets_store.harden_private_file_permissions("file:memdb1?mode=memory")
    secrets_store.harden_private_file_permissions(tmp_path / "does_not_exist.json")

    real_dir = secrets_store.ensure_private_directory(tmp_path / "real_priv_dir")
    secrets_store.harden_private_file_permissions(real_dir)
    if sys.platform != "win32":
        assert (real_dir.lstat().st_mode & 0o777) == 0o700

    sym_dir = tmp_path / "symlink_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(RuntimeError, match="custom symlink dir msg"):
        secrets_store.ensure_private_directory(
            sym_dir,
            symlink_error_cls=RuntimeError,
            symlink_message="custom symlink dir msg",
        )

    # 1b. Symlinked `EBENEZER_DATA_DIR` is rejected even when targeting `<sym_data_dir>/files/my_household.db`
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(sym_dir))
    with pytest.raises(ValueError, match="symbolic link"):
        secrets_store.ensure_parent_directory_for_private_file(
            sym_dir / "files" / "my_household.db"
        )
    with pytest.raises(ValueError, match="symbolic link"):
        with database.get_db_connection(db_path=sym_dir / "files" / "my_household.db"):
            pass
    assert not (real_dir / "files" / "my_household.db").exists()

    # 1c. Symlinked `ticker_metadata.json` is rejected on both `load_ticker_metadata` and `save_ticker_metadata`
    normal_data_dir = secrets_store.ensure_private_directory(tmp_path / "normal_meta_dir")
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(normal_data_dir))
    outside_json = tmp_path / "outside_meta_decoy.json"
    outside_json.write_text('{"DECOY": {"name": "Decoy", "class": "Equity"}}', encoding="utf-8")
    if sys.platform != "win32":
        os.chmod(outside_json, 0o644)
    sym_meta = normal_data_dir / "ticker_metadata.json"
    sym_meta.symlink_to(outside_json)
    with pytest.raises(ValueError, match="symlinked ticker metadata"):
        ticker_metadata.load_ticker_metadata(metadata_path=sym_meta)
    with pytest.raises(ValueError, match="symlinked ticker metadata"):
        ticker_metadata.save_ticker_metadata(
            {"SPY": {"name": "S&P 500", "class": "Equity"}},
            metadata_path=sym_meta,
        )
    assert json.loads(outside_json.read_text(encoding="utf-8")) == {
        "DECOY": {"name": "Decoy", "class": "Equity"}
    }
    if sys.platform != "win32":
        assert (outside_json.lstat().st_mode & 0o777) == 0o644

    # 2. Foreign-UID root bind-mount `PermissionError` is tolerated on both directories and files,
    #    whereas same-UID `PermissionError` re-raises
    if sys.platform != "win32" and hasattr(os, "geteuid"):
        bind_dir = tmp_path / "foreign_bind_mount"
        bind_dir.mkdir()
        os.chmod(bind_dir, 0o755)
        bind_db = bind_dir / "mounted.db"
        bind_db.write_bytes(b"sqlite")
        os.chmod(bind_db, 0o644)
        orig_lstat = Path.lstat
        orig_chmod = os.chmod
        my_uid = os.geteuid()

        class _ForeignDirStat:
            st_mode = 0o040755
            st_uid = my_uid + 1000

        class _ForeignFileStat:
            st_mode = 0o100644
            st_uid = my_uid + 1000

        def _fake_foreign_lstat(self: Path) -> Any:
            if self == bind_dir:
                return _ForeignDirStat()
            if self == bind_db:
                return _ForeignFileStat()
            return orig_lstat(self)

        monkeypatch.setattr(Path, "lstat", _fake_foreign_lstat)
        monkeypatch.setattr(
            secrets_store.os,
            "chmod",
            lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("foreign bind mount")),
        )
        assert secrets_store.ensure_private_directory(bind_dir) == bind_dir
        secrets_store.harden_private_file_permissions(bind_db)
        secrets_store.harden_sqlite_file_permissions(bind_db)

        class _SameUidDirStat:
            st_mode = 0o040755
            st_uid = my_uid

        class _SameUidFileStat:
            st_mode = 0o100644
            st_uid = my_uid

        def _fake_same_uid_lstat(self: Path) -> Any:
            if self == bind_dir:
                return _SameUidDirStat()
            if self == bind_db:
                return _SameUidFileStat()
            return orig_lstat(self)

        monkeypatch.setattr(Path, "lstat", _fake_same_uid_lstat)
        with pytest.raises(PermissionError, match="foreign bind mount"):
            secrets_store.ensure_private_directory(bind_dir)
        with pytest.raises(PermissionError, match="foreign bind mount"):
            secrets_store.harden_private_file_permissions(bind_db)
        with pytest.raises(PermissionError, match="foreign bind mount"):
            secrets_store.harden_sqlite_file_permissions(bind_db)

        monkeypatch.setattr(Path, "lstat", orig_lstat)
        monkeypatch.setattr(secrets_store.os, "chmod", orig_chmod)

    # 3. Monkeypatching `sys.platform = "win32"` makes `chmod` steps a complete no-op (`0` `os.chmod` calls)
    chmod_calls: List[Any] = []
    monkeypatch.setattr(secrets_store.sys, "platform", "win32")
    monkeypatch.setattr(
        secrets_store.os,
        "chmod",
        lambda *args, **kwargs: chmod_calls.append((args, kwargs)),
    )
    win_dir = tmp_path / "win32_sim_dir"
    win_dir.mkdir(parents=True, exist_ok=True)
    assert secrets_store.ensure_private_directory(win_dir) == win_dir
    secrets_store.harden_private_file_permissions(real_target)
    secrets_store.harden_sqlite_file_permissions(real_target)
    assert chmod_calls == []


def test_ast_single_owner_chmod_gate_in_secrets_store() -> None:
    """
    Rule 5 & Rule 16 AST/token gate:
      1. `POSIX_PRIVATE_DIR_MODE` and `POSIX_PRIVATE_FILE_MODE` are defined solely in `ebenezer/config.py`
         (and re-imported by `ebenezer/secrets_store.py`), with zero raw `0o700` / `0o600` octal literals
         anywhere else in `ebenezer/**/*.py`.
      2. `chmod` / `fchmod` / `lchmod` calls exist solely in `ebenezer/secrets_store.py`.
    """
    assert config.POSIX_PRIVATE_DIR_MODE == 0o700
    assert config.POSIX_PRIVATE_FILE_MODE == 0o600
    assert secrets_store.POSIX_PRIVATE_DIR_MODE == config.POSIX_PRIVATE_DIR_MODE
    assert secrets_store.POSIX_PRIVATE_FILE_MODE == config.POSIX_PRIVATE_FILE_MODE

    repo_root = Path(__file__).resolve().parent.parent
    chmod_sites: List[Tuple[str, str]] = []
    tempfile_sites: List[Tuple[str, str, str]] = []
    mode_const_defs: Dict[str, List[str]] = {
        "POSIX_PRIVATE_DIR_MODE": [],
        "POSIX_PRIVATE_FILE_MODE": [],
    }
    raw_octal_mode_sites: List[Tuple[str, int, str]] = []
    octal_mode_re = re.compile(r"0[oO]0*(?:700|600)")

    for py_path in sorted((repo_root / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(repo_root).as_posix()
        src_text = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=rel)

        for tok in tokenize.generate_tokens(io.StringIO(src_text).readline):
            if tok.type == tokenize.NUMBER and octal_mode_re.fullmatch(tok.string):
                raw_octal_mode_sites.append((rel, tok.start[0], tok.string))

        def _walk(node: ast.AST, enclosing_fn: str) -> None:
            for child in ast.iter_child_nodes(node):
                next_fn = (
                    child.name
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else enclosing_fn
                )
                if isinstance(child, ast.Assign):
                    for tgt in child.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in mode_const_defs:
                            mode_const_defs[tgt.id].append(rel)
                elif isinstance(child, ast.AnnAssign):
                    if isinstance(child.target, ast.Name) and child.target.id in mode_const_defs:
                        mode_const_defs[child.target.id].append(rel)
                elif isinstance(child, ast.Call):
                    fn_name = ""
                    if isinstance(child.func, ast.Attribute):
                        fn_name = child.func.attr
                    elif isinstance(child.func, ast.Name):
                        fn_name = child.func.id
                    if fn_name in ("chmod", "fchmod", "lchmod"):
                        chmod_sites.append((rel, next_fn or "<module>"))
                    elif fn_name in ("mkstemp", "NamedTemporaryFile"):
                        tempfile_sites.append((rel, next_fn or "<module>", fn_name))
                _walk(child, next_fn)

        _walk(tree, "")

    assert mode_const_defs == {
        "POSIX_PRIVATE_DIR_MODE": ["ebenezer/config.py"],
        "POSIX_PRIVATE_FILE_MODE": ["ebenezer/config.py"],
    }, f"Expected POSIX mode constants defined solely in ebenezer/config.py, found: {mode_const_defs}"
    non_config_octals = [site for site in raw_octal_mode_sites if site[0] != "ebenezer/config.py"]
    assert non_config_octals == [], (
        f"Raw 0o700/0o600 literals outside ebenezer/config.py are forbidden: {non_config_octals}"
    )
    assert len(raw_octal_mode_sites) == 2

    assert set(chmod_sites) == {
        ("ebenezer/secrets_store.py", "ensure_private_directory"),
        ("ebenezer/secrets_store.py", "harden_private_file_permissions"),
    }, f"Expected chmod calls solely in secrets_store.py helpers, found: {chmod_sites}"
    assert tempfile_sites == [
        ("ebenezer/secrets_store.py", "atomic_write_private_bytes", "mkstemp"),
    ], (
        "Expected atomic temp-file creation consolidated solely in "
        f"secrets_store.atomic_write_private_bytes, found: {tempfile_sites}"
    )


def _iso_to_utc_epoch_str(iso_ymd: str) -> str:
    return str(int(datetime.strptime(iso_ymd, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()))


def test_simplefin_incremental_start_date_watermark_lookback_and_overrides(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies SimpleFIN automatic `start-date` watermark resolution:
      1. Fresh unmapped / un-downloaded account requests `today - 43 days` in both preview & sync.
      2. Downloaded account (`last_download_end = today - 5d`) requests `today - 19d` (`-14d` overlap),
         and clamps `> 45d` old `last_download_end` to `today - 43d`.
      3. Multi-account sync (Account A downloaded yesterday, Account B never downloaded) uses `min`
         (`today - 43d`) so Account B receives full history while Account A's overlap rows deduplicate.
      4. Reconciled-only account (`last_download_end == ""`, `last_reconciled_date = today - 20d`)
         uses `last_reconciled_date`.
      5. Explicit `start_date` override on `POST /api/transactions/import-simplefin` takes precedence
         in `params["start-date"]` and locally filters rows `< start_date`.
    """
    import httpx

    assert simplefin_sync.SIMPLEFIN_MAX_LOOKBACK_DAYS == 43
    database.init_database(tmp_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=tmp_db_path)
    today_dt = user_today(database.get_active_user_timezone(db_path=tmp_db_path))
    floor_iso = (today_dt - timedelta(days=simplefin_sync.SIMPLEFIN_MAX_LOOKBACK_DAYS)).isoformat()

    acct_a = database.create_account("Checking A", "checking", owner="person_1", db_path=tmp_db_path)
    acct_b = database.create_account("Savings B", "savings", owner="person_1", db_path=tmp_db_path)
    acct_rec = database.create_account("Migrated Checking", "checking", owner="person_1", db_path=tmp_db_path)

    access_url = "https://wm_user:wm_secret@beta-bridge.simplefin.org/simplefin"
    seen_params: List[Dict[str, Any]] = []
    feed_Holder: Dict[str, Any] = {
        "accounts": [
            {
                "id": "sf-a",
                "name": "Checking A",
                "balance": "1000.00",
                "balance-date": _iso_to_utc_epoch_str(today_dt.isoformat()),
                "transactions": [
                    {
                        "id": "tx-a-old",
                        "posted": _iso_to_utc_epoch_str((today_dt - timedelta(days=10)).isoformat()),
                        "amount": "-25.00",
                        "description": "COFFEE SHOP",
                    },
                    {
                        "id": "tx-a-recent",
                        "posted": _iso_to_utc_epoch_str((today_dt - timedelta(days=5)).isoformat()),
                        "amount": "-40.00",
                        "description": "GROCERY STORE",
                    },
                ],
            },
            {
                "id": "sf-b",
                "name": "Savings B",
                "balance": "5000.00",
                "balance-date": _iso_to_utc_epoch_str(today_dt.isoformat()),
                "transactions": [
                    {
                        "id": "tx-b-init",
                        "posted": _iso_to_utc_epoch_str((today_dt - timedelta(days=30)).isoformat()),
                        "amount": "250.00",
                        "description": "INITIAL SAVINGS DEPOSIT",
                    }
                ],
            },
        ]
    }

    class _FakeResp:
        status_code = 200
        is_redirect = False

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Dict[str, Any]:
            return feed_Holder

    class _RecordingClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_RecordingClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def get(self, url: str, *args: Any, **kwargs: Any) -> _FakeResp:
            assert url == access_url.rstrip("/") + "/accounts"
            seen_params.append(dict(kwargs.get("params") or {}))
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _RecordingClient)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))
        ],
    )

    with TestClient(app) as client:
        # 1. Fresh preview & fresh sync both request `today - 43 days`
        r_prev = client.post("/api/transactions/preview-simplefin", json={"setup_token": access_url})
        assert r_prev.status_code == 200
        assert seen_params[-1] == {"start-date": _iso_to_utc_epoch_str(floor_iso)}

        r_sync_1 = client.post(
            "/api/transactions/import-simplefin",
            json={"account_mappings": {"sf-a": acct_a["id"]}},
        )
        assert r_sync_1.status_code == 200
        assert seen_params[-1] == {"start-date": _iso_to_utc_epoch_str(floor_iso)}
        assert r_sync_1.json()["imported_count"] == 2

        # 2. `acct_a` now has `last_download_end = today - 5d` -> next sync requests `today - 19d`
        expected_19d = (today_dt - timedelta(days=5 + simplefin_sync.SIMPLEFIN_WATERMARK_OVERLAP_DAYS)).isoformat()
        r_sync_2 = client.post("/api/transactions/import-simplefin", json={})
        assert r_sync_2.status_code == 200
        assert seen_params[-1] == {"start-date": _iso_to_utc_epoch_str(expected_19d)}
        assert r_sync_2.json()["imported_count"] == 0
        assert r_sync_2.json()["deduplicated_count"] == 2

        # Clamp `> 45d` old `last_download_end` to `today - 43d`
        stale_dl_iso = (today_dt - timedelta(days=65)).isoformat()
        with database.get_db_connection(tmp_db_path, write=True) as conn:
            conn.execute(
                "UPDATE accounts SET last_download_end = ? WHERE id = ?",
                (stale_dl_iso, acct_a["id"]),
            )
        r_sync_clamped = client.post("/api/transactions/import-simplefin", json={})
        assert r_sync_clamped.status_code == 200
        assert seen_params[-1] == {"start-date": _iso_to_utc_epoch_str(floor_iso)}

        # 3. Multi-account sync: Account A downloaded yesterday (`today - 1d`), newly mapped Account B never downloaded -> `min` (`today - 43d`)
        with database.get_db_connection(tmp_db_path, write=True) as conn:
            conn.execute(
                "UPDATE accounts SET last_download_end = ? WHERE id = ?",
                ((today_dt - timedelta(days=1)).isoformat(), acct_a["id"]),
            )
        r_multi = client.post(
            "/api/transactions/import-simplefin",
            json={"account_mappings": {"sf-a": acct_a["id"], "sf-b": acct_b["id"]}},
        )
        assert r_multi.status_code == 200
        assert seen_params[-1] == {"start-date": _iso_to_utc_epoch_str(floor_iso)}
        assert r_multi.json()["imported_count"] == 1  # Only Account B's initial row
        assert r_multi.json()["deduplicated_count"] == 2  # Account A's 2 overlap rows deduplicated cleanly
        assert len(database.list_transactions(account_id=acct_a["id"], db_path=tmp_db_path)) == 2
        assert len(database.list_transactions(account_id=acct_b["id"], db_path=tmp_db_path)) == 1

        # 4. Reconciled-only account (`last_download_end == ""` and `last_reconciled_date = today - 20d`)
        rec_iso = (today_dt - timedelta(days=20)).isoformat()
        with database.get_db_connection(tmp_db_path, write=True) as conn:
            conn.execute(
                "UPDATE accounts SET last_download_end = '', last_reconciled_date = ? WHERE id = ?",
                (rec_iso, acct_rec["id"]),
            )
        r_rec = client.post(
            "/api/transactions/import-simplefin",
            json={"account_id": acct_rec["id"]},
        )
        assert r_rec.status_code == 200
        assert seen_params[-1] == {"start-date": _iso_to_utc_epoch_str(rec_iso)}

        # 5. Explicit `start_date` override takes precedence and locally filters rows `< start_date`
        acct_ovr = database.create_account("Override Checking", "checking", owner="person_1", db_path=tmp_db_path)
        explicit_iso = (today_dt - timedelta(days=7)).isoformat()
        r_ovr = client.post(
            "/api/transactions/import-simplefin",
            json={
                "account_mappings": {"sf-a": acct_ovr["id"]},
                "start_date": explicit_iso,
            },
        )
        assert r_ovr.status_code == 200
        assert seen_params[-1] == {"start-date": _iso_to_utc_epoch_str(explicit_iso)}
        assert r_ovr.json()["imported_count"] == 1  # `today - 10d` filtered out; `today - 5d` imported


def test_simplefin_v1_errors_v2_errlist_connections_and_credential_scrubbing(
    tmp_db_path: Path,
) -> None:
    database.init_database(tmp_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=tmp_db_path)
    chk = database.create_account("V2 Checking", "checking", owner="person_1", db_path=tmp_db_path)
    today_dt = user_today(database.get_active_user_timezone(db_path=tmp_db_path))
    now_ts = int(datetime.strptime(today_dt.isoformat(), "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

    long_tail = "x" * 300
    v2_payload = {
        "errors": [
            "Feed delayed at https://leak_user:ULTRA_SECRET_99@beta-bridge.simplefin.org/simplefin/accounts",
            "<b>Action needed</b>\n\x07at https://beta-bridge.simplefin.org/simplefin/claim/CLAIM_TOK_888",
            "Action needed at https://beta-bridge.simplefin.org/simplefin/claim/CLAIM_TOK_888",
            f"Institution notice {long_tail}",
        ],
        "errlist": [
            {
                "code": "urn:sfin:err:auth",
                "msg": "Re-authenticate at <https://tok_only_secret@bridge.simplefin.org/v2>",
            }
        ],
        "connections": [
            {"conn_id": "conn-ally-v2", "org_name": "Ally Bank V2"},
        ],
        "accounts": [
            {
                "id": "sf-v2-chk",
                "conn_id": "conn-ally-v2",
                "name": "Interest Checking",
                "balance": "3210.45",
                "balance-date": now_ts,
                "transactions": [
                    {
                        "id": "tx-v2-1",
                        "posted": now_ts,
                        "amount": "-15.50",
                        "description": "BAKERY CAFE",
                    }
                ],
            }
        ],
    }

    with TestClient(app) as client:
        r_prev = client.post("/api/transactions/preview-simplefin", json={"mock_payload": v2_payload})
        assert r_prev.status_code == 200, r_prev.text
        prev_data = r_prev.json()
        assert prev_data["accounts"][0]["org_name"] == "Ally Bank V2"

        r_imp = client.post(
            "/api/transactions/import-simplefin",
            json={"account_mappings": {"sf-v2-chk": chk["id"]}, "mock_payload": v2_payload},
        )
        assert r_imp.status_code == 200, r_imp.text
        imp_data = r_imp.json()

        for payload_out in (prev_data, imp_data):
            warns = payload_out["warnings"]
            assert len(warns) == 4  # Duplicate HTML/non-HTML claim warning collapsed to 1
            assert all(len(w) <= 240 for w in warns)
            assert any("[urn:sfin:err:auth]" in w for w in warns)
            dumped = json.dumps(payload_out)
            for secret in ("leak_user", "ULTRA_SECRET_99", "CLAIM_TOK_888", "tok_only_secret", "<b>", "\x07"):
                assert secret not in dumped


def test_simplefin_holdings_implied_cash_and_investment_positions_watermark(
    tmp_db_path: Path,
) -> None:
    """
    Verifies SimpleFIN demo-style payload with `holdings`, `"00.01"` leading-zero amounts,
    `mcc: null`, and an empty third account separates implied cash (`$7,820.72` =
    `$113,705.52 - $105,884.80`) for `last_download_ledger_bal` and records
    `last_download_positions` (`550` shares `AAPL`) strictly on investment accounts.
    """
    database.init_database(tmp_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=tmp_db_path)
    today_dt = user_today(database.get_active_user_timezone(db_path=tmp_db_path))
    now_ts = int(datetime.strptime(today_dt.isoformat(), "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

    tax_acct = database.create_account("Brokerage Taxable", "taxable", owner="person_1", db_path=tmp_db_path)
    chk_acct = database.create_account("Everyday Checking", "checking", owner="person_1", db_path=tmp_db_path)
    sav_acct = database.create_account("Cash Savings", "savings", owner="person_1", db_path=tmp_db_path)

    demo_payload = {
        "errors": [],
        "accounts": [
            {
                "id": "ACT-investment",
                "name": "SimpleFIN Brokerage",
                "currency": "USD",
                "balance": "113705.52",
                "balance-date": now_ts,
                "transactions": [
                    {
                        "id": "TXN-lead-zero",
                        "posted": now_ts,
                        "amount": "00.01",
                        "description": "FRACTIONAL INTEREST",
                        "mcc": None,
                    }
                ],
                "holdings": [
                    {
                        "id": "HOL-aapl",
                        "created": now_ts,
                        "currency": "USD",
                        "cost_basis": "82500.00",
                        "description": "Apple Inc.",
                        "market_value": "105884.8",
                        "purchase_price": "150.00",
                        "shares": "550.0",
                        "symbol": "AAPL",
                    }
                ],
            },
            {
                "id": "ACT-checking",
                "name": "SimpleFIN Checking",
                "currency": "USD",
                "balance": "2450.10",
                "balance-date": now_ts,
                "transactions": [
                    {
                        "id": "TXN-chk-zero",
                        "posted": now_ts,
                        "amount": "-00.01",
                        "description": "MICRO TEST DEBIT",
                        "mcc": None,
                    }
                ],
                "holdings": [],
            },
            {
                "id": "ACT-empty",
                "name": "Empty Third Account",
                "currency": "USD",
                "transactions": [],
            },
        ],
    }

    res_1 = ingestion.sync_simplefin_transactions(
        mock_payload=demo_payload,
        account_mappings={
            "ACT-investment": tax_acct["id"],
            "ACT-checking": chk_acct["id"],
            "ACT-empty": 0,
        },
        db_path=tmp_db_path,
    )
    assert res_1["imported_count"] == 2
    accts_by_id = {a["id"]: a for a in database.list_accounts(db_path=tmp_db_path)}
    assert accts_by_id[tax_acct["id"]]["last_download_ledger_bal"] == pytest.approx(7820.72)
    assert accts_by_id[tax_acct["id"]]["last_download_positions"] == [
        {"ticker": "AAPL", "shares": 550.0}
    ]
    assert accts_by_id[chk_acct["id"]]["last_download_ledger_bal"] == pytest.approx(2450.10)
    assert accts_by_id[chk_acct["id"]]["last_download_positions"] == []
    tax_txs = database.list_transactions(account_id=tax_acct["id"], db_path=tmp_db_path)
    assert len(tax_txs) == 1 and tax_txs[0]["amount"] == pytest.approx(0.01)

    # Mapping the same holdings-bearing feed to a `savings` account separates implied cash ($7,820.72)
    # while omitting `last_download_positions` on non-investment accounts
    res_sav = ingestion.sync_simplefin_transactions(
        mock_payload={"accounts": [demo_payload["accounts"][0]]},
        account_mappings={"ACT-investment": sav_acct["id"]},
        db_path=tmp_db_path,
    )
    assert res_sav["imported_count"] == 1
    sav_hydrated = {a["id"]: a for a in database.list_accounts(db_path=tmp_db_path)}[sav_acct["id"]]
    assert sav_hydrated["last_download_ledger_bal"] == pytest.approx(7820.72)
    assert sav_hydrated["last_download_positions"] == []

    # Missing `market_value` on holdings sets `last_download_ledger_bal = None` (never total equity)
    # while still recording share positions on investment accounts
    no_mv_acct = database.create_account("No MV Taxable", "taxable", owner="person_1", db_path=tmp_db_path)
    no_mv_feed = json.loads(json.dumps({"accounts": [demo_payload["accounts"][0]]}))
    del no_mv_feed["accounts"][0]["holdings"][0]["market_value"]
    ingestion.sync_simplefin_transactions(
        mock_payload=no_mv_feed,
        account_mappings={"ACT-investment": no_mv_acct["id"]},
        db_path=tmp_db_path,
    )
    no_mv_hydrated = {a["id"]: a for a in database.list_accounts(db_path=tmp_db_path)}[no_mv_acct["id"]]
    assert no_mv_hydrated["last_download_ledger_bal"] is None
    assert no_mv_hydrated["last_download_positions"] == [{"ticker": "AAPL", "shares": 550.0}]

    # Explicit `"CASH"` symbols inside `holdings` (with or without `market_value`) must NOT be
    # subtracted from `last_download_ledger_bal` or invalidate `all_mv_finite` (`$25k - $20k = $5k`)
    cash_sym_acct = database.create_account("Cash Holding Taxable", "taxable", owner="person_1", db_path=tmp_db_path)
    cash_sym_feed = {
        "accounts": [
            {
                "id": "ACT-cash-holding",
                "name": "Brokerage With Cash Holding",
                "currency": "USD",
                "balance": "25000.00",
                "balance-date": now_ts,
                "transactions": [],
                "holdings": [
                    {"symbol": "AAPL", "shares": "100", "market_value": "20000.00"},
                    {"symbol": "CASH", "shares": "5000.00", "market_value": "5000.00"},
                    {"ticker": "cash", "shares": "0"},
                ],
            }
        ]
    }
    ingestion.sync_simplefin_transactions(
        mock_payload=cash_sym_feed,
        account_mappings={"ACT-cash-holding": cash_sym_acct["id"]},
        db_path=tmp_db_path,
    )
    cash_sym_hydrated = {a["id"]: a for a in database.list_accounts(db_path=tmp_db_path)}[cash_sym_acct["id"]]
    assert cash_sym_hydrated["last_download_ledger_bal"] == pytest.approx(5000.0)
    assert cash_sym_hydrated["last_download_positions"] == [{"ticker": "AAPL", "shares": 100.0}]


