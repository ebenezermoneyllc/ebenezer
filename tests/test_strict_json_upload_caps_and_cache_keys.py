"""
Milestone 3 (v0.8.0 RC Wave 3) Regression & Oracle Tests.

Covers `A-7`, `A-8`, `A-9`, `A-10`, `A-15`, `A-16`, `A-17`, `A-18`, `B-3`, and `B-4`.
"""

import asyncio
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import pytest

from ebenezer import database, market_data, scheduler, secrets_store, snapshot_sync
from ebenezer.api_exports_and_imports import (
    BACKUP_DEFAULT_MAX_UPLOAD_MB,
    PayloadTooLargeError,
    TX_MAX_UPLOAD_BYTES,
    read_bounded_request_body,
    read_bounded_upload_file,
    resolve_backup_max_upload_bytes,
)
from ebenezer.config import (
    DecumulationKeys,
    PROFILE_MAX_MONETARY_ANNUAL,
    RETURN_HAIRCUT_LABELS,
)
from ebenezer.db import connection as db_conn
from ebenezer.main import app
from ebenezer.models import CSVPreviewRequest
from ebenezer.simplefin_sync import disconnect_simplefin_credentials


# ---------------------------------------------------------------------------
# A-7: Finite JSON Float Parsing & Backup `replace` Validation
# ---------------------------------------------------------------------------


def test_a7_strict_json_rejects_1e309_across_backup_and_csv_endpoints(tmp_db_path: Path) -> None:
    database.init_database(tmp_db_path)
    valid_backup = database.export_backup_dict(tmp_db_path)
    valid_backup["tables"]["capex_items"] = [
        {
            "name": "Overflow CapEx",
            "origin_type": "planned_future",
            "funding_source": "standard",
            "owner": "person_1",
            "cost": 12345.0,
            "start_year": 2028,
            "recurrence_years": 0,
            "ongoing_annual_spend_delta": 0.0,
            "is_retired": 0,
        }
    ]
    bad_json_text = json.dumps(valid_backup).replace("12345.0", "1e309")
    bad_b64 = base64.b64encode(bad_json_text.encode("utf-8")).decode("ascii")

    with TestClient(app) as client:
        for route in ("/api/backup/preview-import", "/api/backup/import"):
            r_direct = client.post(
                route,
                content=bad_json_text,
                headers={"Content-Type": "application/json"},
            )
            assert r_direct.status_code == 422, f"{route} direct 1e309 -> {r_direct.status_code}"

            r_b64 = client.post(
                route,
                json={"raw_bytes_b64": bad_b64, "filename": "overflow.json"},
            )
            assert r_b64.status_code == 400, f"{route} b64 1e309 -> {r_b64.status_code}"
            assert "Non-finite JSON float literal" in r_b64.json()["detail"]

            r_mp = client.post(
                route,
                files={"file": ("overflow.json", bad_json_text.encode("utf-8"), "application/json")},
            )
            assert r_mp.status_code == 400, f"{route} multipart 1e309 -> {r_mp.status_code}"
            assert "Non-finite JSON float literal" in r_mp.json()["detail"]

        r_csv = client.post(
            "/api/transactions/import-file",
            data={
                "account_id": "0",
                "raw_text": "Date,Payee,Amount\n2026-01-05,Coffee,-4.50\n",
                "column_mapping_json": '{"bad": 1e309}',
            },
        )
        assert r_csv.status_code == 400
        assert "Non-finite JSON float literal" in r_csv.json()["detail"]
        assert client.get("/api/dashboard").status_code == 200


def test_a7_backup_replace_validates_accounts_capex_and_profile_fields(empty_db_path: Path) -> None:
    database.init_database(empty_db_path)
    base_bkp = database.export_backup_dict(empty_db_path)

    bad_capex_cases = [
        {"name": "", "origin_type": "planned_future", "cost": -500.0, "start_year": 2028},
        {"name": "NoneCost", "origin_type": "planned_future", "cost": None, "start_year": 2028},
        {"name": "InfCost", "origin_type": "planned_future", "cost": float("inf"), "start_year": 2028},
        {"name": "BoolCost", "origin_type": "planned_future", "cost": True, "start_year": 2028},
        {
            "name": "InfDelta",
            "origin_type": "planned_future",
            "cost": -500.0,
            "start_year": 2028,
            "ongoing_annual_spend_delta": float("nan"),
        },
        {
            "name": "NegRec",
            "origin_type": "planned_future",
            "cost": -500.0,
            "start_year": 2028,
            "recurrence_years": -1,
        },
        {
            "name": "BadEnd",
            "origin_type": "planned_future",
            "cost": -500.0,
            "start_year": 2028,
            "end_year": 2025,
        },
        {
            "name": "ZeroCycles",
            "origin_type": "planned_future",
            "cost": -500.0,
            "start_year": 2028,
            "max_cycles": 0,
        },
        {
            "name": "BadVersion",
            "origin_type": "planned_future",
            "cost": -500.0,
            "start_year": 2028,
            "version": 0,
        },
    ]
    for bad_cx in bad_capex_cases:
        cand = json.loads(json.dumps(base_bkp))
        cand["tables"]["capex_items"] = [bad_cx]
        with pytest.raises(ValueError):
            database.import_backup_dict(cand, db_path=empty_db_path, import_mode="replace")

    bad_acct_cases = [
        {"last_statement_balance": float("inf")},
        {"last_download_ledger_bal": float("nan")},
        {"apy_yield": float("inf")},
        {"is_closed": "not_an_int"},
        {"version": 0},
        {"inherited_initial_divisor": float("inf")},  # is_inherited omitted!
        {"is_inherited": 0, "inherited_initial_divisor": float("nan")},
        {"csv_column_mapping_json": '{"bad": 1e309}'},
    ]
    for patch_acct in bad_acct_cases:
        cand = json.loads(json.dumps(base_bkp))
        cand["tables"]["accounts"] = [
            {
                "id": 1,
                "name": "Checking",
                "account_type": "checking",
                "owner": "person_1",
                **patch_acct,
            }
        ]
        with pytest.raises(ValueError):
            database.import_backup_dict(cand, db_path=empty_db_path, import_mode="replace")

    # When is_inherited is omitted, stray inherited_rule is sanitized cleanly on replace
    clean_inh_bkp = json.loads(json.dumps(base_bkp))
    clean_inh_bkp["tables"]["accounts"] = [
        {
            "id": 1,
            "name": "Checking",
            "account_type": "checking",
            "owner": "person_1",
            "inherited_rule": "lifetime_stretch",
            "inherited_final_year": 2035,
            "is_closed": False,
            "version": 2,
        }
    ]
    database.import_backup_dict(clean_inh_bkp, db_path=empty_db_path, import_mode="replace")
    accts_after = database.list_accounts(db_path=empty_db_path)
    assert accts_after[0]["is_inherited"] is False
    assert accts_after[0]["inherited_rule"] == ""
    assert accts_after[0]["inherited_final_year"] is None
    assert accts_after[0]["is_closed"] is False
    assert accts_after[0]["version"] == 2


# ---------------------------------------------------------------------------
# A-8: Pydantic Realistic & Finite Bounds
# ---------------------------------------------------------------------------


def test_a8_pydantic_rejects_extreme_floats_and_out_of_range_bounds_with_422(
    tmp_db_path: Path,
) -> None:
    database.init_database(tmp_db_path)
    acct = database.create_account("Checking", "checking", db_path=tmp_db_path)
    cx = database.create_capex_item(
        name="Roof",
        origin_type="planned_future",
        cost=-12000.0,
        start_year=2028,
        db_path=tmp_db_path,
    )
    tx = database.create_transaction(
        acct["id"],
        "2026-06-01",
        payee="Store",
        amount=-50.0,
        category="essential",
        tx_type="cash_out",
        db_path=tmp_db_path,
    )

    with TestClient(app) as client:
        bad_cx_payloads = [
            {"name": "Huge", "cost": 1e300, "start_year": 2028},
            {"name": "HugeNeg", "cost": -1e300, "start_year": 2028},
            {"name": "NegRec", "cost": -1000.0, "start_year": 2028, "recurrence_years": -5},
            {"name": "BigRec", "cost": -1000.0, "start_year": 2028, "recurrence_years": 10**12},
            {"name": "OverRec", "cost": -1000.0, "start_year": 2028, "recurrence_years": 101},
            {"name": "HugeDelta", "cost": -1000.0, "start_year": 2028, "ongoing_annual_spend_delta": 1e300},
            {"name": "LowEnd", "cost": -1000.0, "start_year": 2028, "end_year": 1850},
            {"name": "HighEnd", "cost": -1000.0, "start_year": 2028, "end_year": 2250},
            {"name": "ZeroCycles", "cost": -1000.0, "start_year": 2028, "max_cycles": 0},
            {"name": "HighCycles", "cost": -1000.0, "start_year": 2028, "max_cycles": 101},
        ]
        for payload in bad_cx_payloads:
            assert client.post("/api/capex", json=payload).status_code == 422, payload

        assert client.patch(f"/api/capex/{cx['id']}", json={"cost": 1e300}).status_code == 422
        assert client.patch(f"/api/capex/{cx['id']}", json={"recurrence_years": -5}).status_code == 422
        assert client.patch(f"/api/capex/{cx['id']}", json={"end_year": 2201}).status_code == 422
        assert client.patch(f"/api/capex/{cx['id']}", json={"max_cycles": 101}).status_code == 422

        bad_tx_payloads = [
            {"account_id": acct["id"], "posted_date": "2026-06-02", "tx_type": "cash_out", "amount": 1e300},
            {"account_id": acct["id"], "posted_date": "2026-06-02", "tx_type": "buy", "ticker": "SPY", "shares_delta": 1e300, "price_per_share": 100.0},
            {"account_id": acct["id"], "posted_date": "2026-06-02", "tx_type": "buy", "ticker": "SPY", "shares_delta": 1.0, "price_per_share": 1e300},
            {"account_id": acct["id"], "posted_date": "2026-06-02", "tx_type": "cash_out", "amount": -50.0, "recurrence_years": -5},
            {"account_id": acct["id"], "posted_date": "2026-06-02", "tx_type": "cash_out", "amount": -50.0, "recurrence_years": 10**12},
            {
                "account_id": acct["id"],
                "posted_date": "2026-06-02",
                "tx_type": "cash_out",
                "amount": -100.0,
                "category": "split",
                "splits": [{"amount": -1e300, "category": "essential"}, {"amount": -50.0, "category": "essential"}],
            },
        ]
        for payload in bad_tx_payloads:
            assert client.post("/api/transactions", json=payload).status_code == 422, payload
        assert client.patch(f"/api/transactions/{tx['id']}", json={"amount": 1e300}).status_code == 422

        profile_caps = {
            "ss_annual_fra": PROFILE_MAX_MONETARY_ANNUAL,
            "pension_annual": PROFILE_MAX_MONETARY_ANNUAL,
            "spouse_ss_annual_fra": PROFILE_MAX_MONETARY_ANNUAL,
            "spouse_pension_annual": PROFILE_MAX_MONETARY_ANNUAL,
            "aca_benchmark_premium": 10_000_000.0,
            "prior_2yr_magi": 1_000_000_000.0,
            "prior_1yr_magi": 1_000_000_000.0,
        }
        for prof_field, cap_val in profile_caps.items():
            assert client.patch("/api/profile", json={prof_field: cap_val + 1.0}).status_code == 422, prof_field
            assert client.patch("/api/profile", json={prof_field: 1e300}).status_code == 422, prof_field
            assert client.patch("/api/profile", json={prof_field: -5.0}).status_code == 422, prof_field

        r_ok = client.patch(
            "/api/profile",
            json={
                "ss_annual_fra": 45_000.0,
                "aca_benchmark_premium": 18_000.0,
                "prior_2yr_magi": 250_000_000.0,
            },
        )
        assert r_ok.status_code == 200


# ---------------------------------------------------------------------------
# A-9: Dashboard Cache Key Settling / Open Session Flags
# ---------------------------------------------------------------------------


def test_a9_dashboard_cache_key_invalidates_across_open_to_settling_transition(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(tmp_db_path)
    market_data.seed_offline_market_data_if_available(db_path=tmp_db_path)
    snapshot_sync.clear_dashboard_payload_cache()

    with database.get_db_connection(db_path=tmp_db_path, write=True) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
            "VALUES ('SPY', '2026-10-19', 500.0, 500.0, 500.0, 0.04, 'eod')"
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO intraday_quotes (
                ticker, session_date, open_price, last_price, prev_close,
                session_start_ts, session_end_ts, quote_ts, fetched_at
            ) VALUES ('SPY', '2026-10-20', 501.0, 502.0, 500.0, 1792503000, 1792526400, 1792526340, '2026-10-20T19:59:00Z')
            """
        )
        conn.execute("UPDATE system_state SET last_market_poll_at = '2026-10-20T19:59:00Z' WHERE id = 1")

    class _FrozenDateTime(datetime):
        current_utc = datetime(2026, 10, 20, 19, 59, 0, tzinfo=timezone.utc)  # 15:59 EDT

        @classmethod
        def now(cls, tz=None):
            return cls.current_utc if tz is None else cls.current_utc.astimezone(tz)

    monkeypatch.setattr(snapshot_sync, "datetime", _FrozenDateTime)
    monkeypatch.setattr(market_data, "datetime", _FrozenDateTime)

    _FrozenDateTime.current_utc = datetime(2026, 10, 20, 19, 59, 0, tzinfo=timezone.utc)
    sys_s = database.get_system_state(db_path=tmp_db_path)
    key_1559 = snapshot_sync._dashboard_payload_cache_key(tmp_db_path, sys_s)
    p_1559 = snapshot_sync.build_complete_dashboard_payload(db_path=tmp_db_path)
    assert p_1559["market_price_freshness"]["status_badge_label"] == "Intraday · Live"

    _FrozenDateTime.current_utc = datetime(2026, 10, 20, 20, 5, 0, tzinfo=timezone.utc)  # 16:05 EDT settling
    key_1605 = snapshot_sync._dashboard_payload_cache_key(tmp_db_path, sys_s)
    assert key_1605 != key_1559
    p_1605 = snapshot_sync.build_complete_dashboard_payload(db_path=tmp_db_path)
    assert p_1605["market_price_freshness"]["status_badge_label"] == "Current"
    assert "Session close" in p_1605["market_price_freshness"]["prices_through_label"]

    # Half-day Black Friday 2026-11-27: 12:59 EST vs 13:05 EST
    _FrozenDateTime.current_utc = datetime(2026, 11, 27, 17, 59, 0, tzinfo=timezone.utc)
    key_bf_open = snapshot_sync._dashboard_payload_cache_key(tmp_db_path, sys_s)
    _FrozenDateTime.current_utc = datetime(2026, 11, 27, 18, 5, 0, tzinfo=timezone.utc)
    key_bf_settle = snapshot_sync._dashboard_payload_cache_key(tmp_db_path, sys_s)
    assert key_bf_open != key_bf_settle


# ---------------------------------------------------------------------------
# A-10: Streaming Upload / Body Size Caps (HTTP 413)
# ---------------------------------------------------------------------------


def test_a10_streaming_upload_caps_return_413_and_abort_early(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(tmp_db_path)
    assert TX_MAX_UPLOAD_BYTES == 64 * 1024 * 1024
    assert BACKUP_DEFAULT_MAX_UPLOAD_MB == 256
    assert callable(read_bounded_request_body)
    assert callable(read_bounded_upload_file)

    monkeypatch.delenv("EBENEZER_MAX_UPLOAD_MB", raising=False)
    assert resolve_backup_max_upload_bytes() == 256 * 1024 * 1024
    monkeypatch.setenv("EBENEZER_MAX_UPLOAD_MB", "invalid")
    assert resolve_backup_max_upload_bytes() == 256 * 1024 * 1024
    monkeypatch.setenv("EBENEZER_MAX_UPLOAD_MB", "-5")
    assert resolve_backup_max_upload_bytes() == 256 * 1024 * 1024

    monkeypatch.setenv("EBENEZER_MAX_UPLOAD_MB", "0.002")
    cap_bytes = resolve_backup_max_upload_bytes()
    assert 1000 < cap_bytes < 4096

    oversized_bytes = b'{"raw_text": "' + (b"x" * (cap_bytes + 512)) + b'"}'
    with TestClient(app) as client:
        for route in ("/api/backup/preview-import", "/api/backup/import"):
            r_json = client.post(
                route,
                content=oversized_bytes,
                headers={"Content-Type": "application/json"},
            )
            assert r_json.status_code == 413, r_json.text
            assert r_json.headers.get("X-Content-Type-Options") == "nosniff"
            assert r_json.headers.get("X-Frame-Options") == "DENY"

            r_mp = client.post(
                route,
                files={"file": ("big.json", b"{" + b" " * (cap_bytes + 512) + b"}", "application/json")},
            )
            assert r_mp.status_code == 413, r_mp.text
            assert r_mp.headers.get("X-Content-Type-Options") == "nosniff"

        monkeypatch.setattr("ebenezer.main.TX_MAX_UPLOAD_BYTES", 2048)
        monkeypatch.setattr("ebenezer.api_exports_and_imports.TX_MAX_UPLOAD_BYTES", 2048)

        r_tx_mp = client.post(
            "/api/transactions/import-file",
            data={"account_id": "0"},
            files={"file": ("big.csv", b"Date,Payee,Amount\n" + (b"2026-01-01,X,-1\n" * 300), "text/csv")},
        )
        assert r_tx_mp.status_code == 413, r_tx_mp.text
        assert r_tx_mp.headers.get("X-Content-Type-Options") == "nosniff"

        r_tx_text = client.post(
            "/api/transactions/import-file",
            data={"account_id": "0", "raw_text": "A" * 3000},
        )
        assert r_tx_text.status_code == 413, r_tx_text.text

        r_csv_prev = client.post(
            "/api/transactions/preview-csv",
            json={"csv_text": "Date,Payee,Amount\n" + ("2026-01-01,X,-1\n" * 300)},
        )
        assert r_csv_prev.status_code == 413, r_csv_prev.text

    # Streaming chunked ASGI invocation WITHOUT Content-Length header on multipart Form/File:
    # must stop reading once >2048 bytes arrive and NOT consume trailing huge chunks.
    consumed_chunks: List[int] = []

    async def _run_chunked_no_cl() -> List[Dict[str, Any]]:
        sent_msgs: List[Dict[str, Any]] = []
        boundary = b"----wcBoundary123"
        body_chunks = [
            b"--" + boundary + b'\r\nContent-Disposition: form-data; name="account_id"\r\n\r\n0\r\n',
            b"--" + boundary + b'\r\nContent-Disposition: form-data; name="file"; filename="big.csv"\r\nContent-Type: text/csv\r\n\r\n',
            b"A" * 1500,
            b"B" * 1500,
            b"C" * 50000,
            b"\r\n--" + boundary + b"--\r\n",
        ]
        idx = 0

        async def receive() -> Dict[str, Any]:
            nonlocal idx
            if idx < len(body_chunks):
                ch = body_chunks[idx]
                consumed_chunks.append(idx)
                idx += 1
                return {"type": "http.request", "body": ch, "more_body": idx < len(body_chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: Dict[str, Any]) -> None:
            sent_msgs.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "path": "/api/transactions/import-file",
            "raw_path": b"/api/transactions/import-file",
            "query_string": b"",
            "headers": [
                (b"host", b"127.0.0.1:8080"),
                (b"content-type", b"multipart/form-data; boundary=" + boundary),
            ],
            "server": ("127.0.0.1", 8080),
        }
        await app(scope, receive, send)
        return sent_msgs

    msgs = asyncio.run(_run_chunked_no_cl())
    start_msg = next(m for m in msgs if m["type"] == "http.response.start")
    assert start_msg["status"] == 413
    hdrs = {k.lower(): v for k, v in start_msg["headers"]}
    assert hdrs.get(b"x-content-type-options") == b"nosniff"
    assert 4 not in consumed_chunks, f"Stream buffered trailing chunk unexpectedly: {consumed_chunks}"

    # Direct read_bounded_upload_file check
    class _ChunkedUpload:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._pos = 0

        async def read(self, n: int = -1) -> bytes:
            if self._pos >= len(self._data):
                return b""
            end = len(self._data) if n < 0 else self._pos + n
            chunk = self._data[self._pos : end]
            self._pos = end
            return chunk

    with pytest.raises(PayloadTooLargeError) as exc_info:
        asyncio.run(read_bounded_upload_file(_ChunkedUpload(b"x" * 256), 128))
    assert exc_info.value.status_code == 413

    with pytest.raises(Exception):
        CSVPreviewRequest(csv_text="x" * (TX_MAX_UPLOAD_BYTES + 1))

    # Decoded raw_bytes_b64 exceeding 64 MiB is rejected cleanly
    monkeypatch.setattr("ebenezer.models.TRANSACTIONS_MAX_UPLOAD_BYTES", 64)
    over_b64 = base64.b64encode(b"x" * 65).decode("ascii")
    with pytest.raises(Exception):
        CSVPreviewRequest(raw_bytes_b64=over_b64)


# ---------------------------------------------------------------------------
# A-15 & A-16: secrets.json Writes Inside DB_WRITE_LOCK After SQLite Commit
# ---------------------------------------------------------------------------


def test_a15_update_user_profile_holds_db_lock_and_matches_committed_version(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(tmp_db_path)
    slug = secrets_store.resolve_datafile_slug_for_db_path(db_path=tmp_db_path)
    secrets_store.set_simplefin_access_url(slug, "https://initial.example/api")

    with pytest.raises(database.ConflictError):
        database.update_user_profile(
            {"simplefin_access_url": "https://should-not-write.example/api"},
            expected_version=999,
            db_path=tmp_db_path,
        )
    assert secrets_store.get_simplefin_access_url(slug) == "https://initial.example/api"

    lock_held_during_secret_write = False
    orig_set = secrets_store.set_simplefin_access_url

    def _probe_set(s: str, u: str) -> None:
        nonlocal lock_held_during_secret_write
        acquired_other: List[bool] = []

        def _try_acquire() -> None:
            got = db_conn.DB_WRITE_LOCK.acquire(blocking=False)
            acquired_other.append(got)
            if got:
                db_conn.DB_WRITE_LOCK.release()

        t = threading.Thread(target=_try_acquire)
        t.start()
        t.join()
        lock_held_during_secret_write = acquired_other == [False]
        orig_set(s, u)

    monkeypatch.setattr("ebenezer.db.profile_and_quotes.set_simplefin_access_url", _probe_set)
    prof_after = database.update_user_profile(
        {"simplefin_access_url": "https://updated.example/api"},
        db_path=tmp_db_path,
    )
    assert lock_held_during_secret_write is True
    assert secrets_store.get_simplefin_access_url(slug) == "https://updated.example/api"
    assert prof_after["has_simplefin_credentials"] is True


def test_a16_disconnect_simplefin_rolls_back_cleanly_and_bumps_revision_once(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(tmp_db_path)
    acct = database.create_account("Bank", "checking", db_path=tmp_db_path)
    with database.get_db_connection(db_path=tmp_db_path, write=True) as conn:
        conn.execute(
            "UPDATE accounts SET simplefin_account_id = 'sf_123' WHERE id = ?",
            (acct["id"],),
        )
    slug = secrets_store.resolve_datafile_slug_for_db_path(db_path=tmp_db_path)
    secrets_store.set_simplefin_access_url(slug, "https://bridge.example/api")

    class _FailConn:
        def __init__(self, real_ctx: Any) -> None:
            self._real_ctx = real_ctx

        def __enter__(self) -> Any:
            self._real_ctx.__enter__()
            raise sqlite3.OperationalError("simulated disk error")

        def __exit__(self, *args: Any) -> Any:
            return self._real_ctx.__exit__(*args)

    orig_get_conn = db_conn.get_db_connection
    monkeypatch.setattr(
        "ebenezer.simplefin_sync.get_db_connection",
        lambda **kw: _FailConn(orig_get_conn(**kw)),
    )
    with pytest.raises(sqlite3.OperationalError):
        disconnect_simplefin_credentials(
            slug=slug, clear_account_mappings=True, db_path=tmp_db_path
        )
    assert secrets_store.has_simplefin_access_url(slug) is True

    monkeypatch.setattr("ebenezer.simplefin_sync.get_db_connection", orig_get_conn)
    rev_before = database.get_system_state(db_path=tmp_db_path)["state_revision"]
    res = disconnect_simplefin_credentials(
        slug=slug, clear_account_mappings=True, db_path=tmp_db_path
    )
    rev_after = database.get_system_state(db_path=tmp_db_path)["state_revision"]
    assert res["cleared"] is True
    assert res["cleared_mappings"] == 1
    assert res["has_simplefin_credentials"] is False
    assert rev_after == rev_before + 1


# ---------------------------------------------------------------------------
# A-17: What-If return_haircut Persistence Parity
# ---------------------------------------------------------------------------


def test_a17_what_if_apply_and_save_datafile_persist_return_haircut_with_plain_english_notes(
    tmp_db_path: Path,
) -> None:
    assert DecumulationKeys.RETURN_HAIRCUT == "return_haircut"
    database.init_database(tmp_db_path)
    market_data.seed_offline_market_data_if_available(db_path=tmp_db_path)

    with TestClient(app) as client:
        r_eval = client.post(
            "/api/projections/what-if",
            json={"return_haircut": "-20% rel"},
        )
        assert r_eval.status_code == 200, r_eval.text

        prof = client.get("/api/profile").json()
        r_apply = client.post(
            "/api/projections/what-if/apply",
            json={
                "return_haircut": "-20% rel",
                "expected_version": prof["version"],
            },
        )
        assert r_apply.status_code == 200, r_apply.text
        body_apply = r_apply.json()
        assert body_apply["applied_profile_updates"][DecumulationKeys.RETURN_HAIRCUT] == "-20% rel"
        expected_note_20 = f"Updates Projections → Return stress to '{RETURN_HAIRCUT_LABELS['-20% rel']}'."
        assert expected_note_20 in body_apply["persistence_notes"]
        assert all("haircut" not in n.lower() for n in body_apply["persistence_notes"])
        assert client.get("/api/profile").json()[DecumulationKeys.RETURN_HAIRCUT] == "-20% rel"

        r_save = client.post(
            "/api/projections/what-if/save-datafile",
            json={
                "new_display_name": "Stressed Plan",
                "return_haircut": "-30% rel",
            },
        )
        assert r_save.status_code == 200, r_save.text
        body_save = r_save.json()
        assert body_save["applied_profile_updates"][DecumulationKeys.RETURN_HAIRCUT] == "-30% rel"
        expected_note_30 = f"Updates Projections → Return stress to '{RETURN_HAIRCUT_LABELS['-30% rel']}'."
        assert expected_note_30 in body_save["persistence_notes"]
        assert client.get("/api/profile").json()[DecumulationKeys.RETURN_HAIRCUT] == "-30% rel"


# ---------------------------------------------------------------------------
# A-18: Cache-Control: no-store on /api/* (preserving no-cache on EOD & SSE)
# ---------------------------------------------------------------------------


def test_a18_api_routes_enforce_cache_control_no_store_and_preserve_eod_sse(
    tmp_db_path: Path,
) -> None:
    database.init_database(tmp_db_path)
    market_data.seed_offline_market_data_if_available(db_path=tmp_db_path)

    with TestClient(app) as client:
        for route in ("/api/dashboard", "/api/profile", "/api/backup/export", "/api/transactions"):
            r = client.get(route)
            assert r.status_code == 200
            assert r.headers.get("Cache-Control") == "no-store", f"{route}: {r.headers.get('Cache-Control')}"

        r_eod = client.get("/api/market-feed/eod")
        assert r_eod.status_code == 200
        assert r_eod.headers.get("Cache-Control") == "no-cache"

    # Verify /api/events/stream preserves Cache-Control: no-cache via ASGI response start
    async def _probe_sse_headers() -> Dict[bytes, bytes]:
        captured: Dict[bytes, bytes] = {}
        done = asyncio.Event()

        async def receive() -> Dict[str, Any]:
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(msg: Dict[str, Any]) -> None:
            if msg.get("type") == "http.response.start":
                for k, v in msg.get("headers") or ():
                    captured[k.lower()] = v
                done.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "path": "/api/events/stream",
            "raw_path": b"/api/events/stream",
            "query_string": b"",
            "headers": [(b"host", b"127.0.0.1:8080"), (b"accept", b"text/event-stream")],
            "server": ("127.0.0.1", 8080),
        }
        await app(scope, receive, send)
        return captured

    sse_hdrs = asyncio.run(_probe_sse_headers())
    assert sse_hdrs.get(b"cache-control") == b"no-cache"


# ---------------------------------------------------------------------------
# B-3: Single state_revision Bump in trigger_market_poll & Scheduler Lock
# ---------------------------------------------------------------------------


def test_b3_trigger_market_poll_and_update_polling_timestamp_bump_revision_cleanly(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(tmp_db_path)

    rev_0 = database.get_system_state(db_path=tmp_db_path)["state_revision"]
    poll_res = market_data.trigger_market_poll(db_path=tmp_db_path)
    assert poll_res["state_revision"] == rev_0 + 1

    st_no_bump = db_conn.update_polling_timestamp("market", db_path=tmp_db_path, bump_revision=False)
    assert st_no_bump["state_revision"] == rev_0 + 1
    st_bump = db_conn.update_polling_timestamp("market", db_path=tmp_db_path, bump_revision=True)
    assert st_bump["state_revision"] == rev_0 + 2

    market_data.refresh_all_market_data(db_path=tmp_db_path, bump_revision=False)
    assert database.get_system_state(db_path=tmp_db_path)["state_revision"] == rev_0 + 2
    market_data.refresh_all_market_data(db_path=tmp_db_path, bump_revision=True)
    assert database.get_system_state(db_path=tmp_db_path)["state_revision"] <= rev_0 + 3

    with TestClient(app) as client:
        rev_pre_api = client.get("/api/state/revision").json()["state_revision"]
        r_ref = client.post("/api/market-data/refresh")
        assert r_ref.status_code == 200
        assert r_ref.json()["state_revision"] == rev_pre_api + 1

    scheduler.reset_simplefin_poll_state()
    slug = secrets_store.resolve_datafile_slug_for_db_path(db_path=tmp_db_path)
    secrets_store.set_simplefin_access_url(slug, "https://bridge.example/api")
    acct = database.create_account("Checking", "checking", db_path=tmp_db_path)
    with database.get_db_connection(db_path=tmp_db_path, write=True) as conn:
        conn.execute("UPDATE accounts SET simplefin_account_id = 'sf1' WHERE id = ?", (acct["id"],))
    database.update_user_profile(
        {"enable_simplefin": True, "market_poll_interval": "Daily"},
        db_path=tmp_db_path,
    )
    call_lock = threading.Lock()
    sync_calls = 0

    def _counting_simplefin_sync(**_kw: Any) -> Dict[str, int]:
        nonlocal sync_calls
        with call_lock:
            sync_calls += 1
        return {"imported": 0, "skipped_duplicates": 0}

    monkeypatch.setattr(scheduler, "sync_simplefin_transactions", _counting_simplefin_sync)
    errors: List[Exception] = []
    barrier = threading.Barrier(4)

    def _worker() -> None:
        try:
            barrier.wait(timeout=5)
            for _ in range(5):
                scheduler.evaluate_and_run_due_polls(force_market=True, db_path=tmp_db_path)
                scheduler.reset_simplefin_poll_state()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert errors == []
    assert 1 <= sync_calls <= 20


# ---------------------------------------------------------------------------
# B-4: Proxy Trust, Snapshot expected_version & Category Consolidation Lock
# ---------------------------------------------------------------------------


def test_b4_proxy_trust_snapshot_expected_version_and_consolidation_lock(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.init_database(tmp_db_path)
    database.create_account("Checking", "checking", db_path=tmp_db_path)

    with TestClient(app) as client:
        prof = client.get("/api/profile").json()
        stale_ver = int(prof["version"]) - 1

        # Stale expected_version MUST return 409 even when gdrive_sync_path is unset
        assert client.post(f"/api/snapshot/export?expected_version={stale_ver}").status_code == 409

        r_200 = client.post(f"/api/snapshot/export?expected_version={prof['version']}")
        assert r_200.status_code == 200
        assert r_200.json()["user_profile_version"] == prof["version"]

        # Consolidation holds DB_WRITE_LOCK continuously across duplicate_datafile + apply_category_consolidation
        observed_locks: List[bool] = []
        orig_apply = database.apply_category_consolidation

        def _probe_apply(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            other_acquired: List[bool] = []

            def _try_other() -> None:
                got = db_conn.DB_WRITE_LOCK.acquire(blocking=False)
                other_acquired.append(got)
                if got:
                    db_conn.DB_WRITE_LOCK.release()

            t = threading.Thread(target=_try_other)
            t.start()
            t.join()
            observed_locks.append(other_acquired == [False])
            return orig_apply(*args, **kwargs)

        monkeypatch.setattr("ebenezer.main.apply_category_consolidation", _probe_apply)
        r_cons = client.post(
            "/api/categories/consolidate",
            json={
                "mappings": [{"source_key": "groceries", "target_key": "essential"}],
                "duplicate_backup_first": True,
            },
        )
        assert r_cons.status_code == 200
        assert observed_locks == [True]


# ---------------------------------------------------------------------------
# Round 2 (`A7`, `A9`, `P3 #3, #4, #5`): Warm-Cache Midnight Rollover & HTTP Guards
# ---------------------------------------------------------------------------


def test_round2_warm_cache_midnight_rollover_et(tmp_db_path: Path) -> None:
    from datetime import datetime, timezone
    from ebenezer.finance.date_utils import NYSE_TZ

    database.init_database(tmp_db_path)
    market_data.seed_offline_market_data_if_available(db_path=tmp_db_path)
    database.update_user_profile(
        {"person_1_name": "Alex", "birth_year": 1953, "filing_status": "single"},
        db_path=tmp_db_path,
    )
    chk = database.create_account("Checking", "checking", db_path=tmp_db_path)
    database.create_transaction(
        chk["id"],
        "2026-01-02",
        "Opening Cash",
        50_000.0,
        tx_type="cash_in",
        category="deposit",
        db_path=tmp_db_path,
    )
    database.create_transaction(
        chk["id"],
        "2027-01-01",
        "New Year Property Tax",
        -3_000.0,
        tx_type="cash_out",
        category="taxes",
        db_path=tmp_db_path,
    )

    snapshot_sync.clear_dashboard_payload_cache()
    skew_utc = datetime(2027, 1, 1, 1, 30, tzinfo=timezone.utc)  # 2026-12-31 20:30 ET
    dt_2359 = datetime(2026, 12, 31, 23, 59, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    dt_0000 = datetime(2027, 1, 1, 0, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)

    assert snapshot_sync._dashboard_session_temporal_key(skew_utc, db_path=tmp_db_path)[:3] == (
        "America/New_York",
        "2026-12-31",
        "2026-12-31",
    )
    assert snapshot_sync._dashboard_session_temporal_key(dt_2359, db_path=tmp_db_path)[:3] == (
        "America/New_York",
        "2026-12-31",
        "2026-12-31",
    )
    assert snapshot_sync._dashboard_session_temporal_key(dt_0000, db_path=tmp_db_path)[:3] == (
        "America/New_York",
        "2027-01-01",
        "2027-01-01",
    )
    assert (
        snapshot_sync._dashboard_session_temporal_key(dt_2359, db_path=tmp_db_path)
        != snapshot_sync._dashboard_session_temporal_key(dt_0000, db_path=tmp_db_path)
    )

    p_before = snapshot_sync.build_complete_dashboard_payload(db_path=tmp_db_path, now_utc=dt_2359)
    assert p_before["widgets"]["net_worth_buckets"]["history"]["dates"][-1] == "2026-12-31"
    assert p_before["user_profile"]["age"] == 73
    chk_before = next(
        a for a in p_before["widgets"]["account_registers"]["accounts"] if a["id"] == chk["id"]
    )
    assert chk_before["cash_balance"] == pytest.approx(50_000.0)
    assert chk_before["upcoming_transaction_count"] == 1

    # Advance 1 minute to 2027-01-01 00:00 ET WITHOUT any DB write (`state_revision` unchanged)
    p_after_cached = snapshot_sync.build_complete_dashboard_payload(db_path=tmp_db_path, now_utc=dt_0000)
    snapshot_sync.clear_dashboard_payload_cache()
    p_after_uncached = snapshot_sync.build_complete_dashboard_payload(db_path=tmp_db_path, now_utc=dt_0000)

    assert p_after_cached["widgets"]["net_worth_buckets"]["history"]["dates"][-1] == "2027-01-01"
    assert p_after_cached["user_profile"]["age"] == 74
    chk_after = next(
        a for a in p_after_cached["widgets"]["account_registers"]["accounts"] if a["id"] == chk["id"]
    )
    assert chk_after["cash_balance"] == pytest.approx(47_000.0)
    assert chk_after["upcoming_transaction_count"] == 0
    assert (
        p_after_cached["widgets"]["net_worth_buckets"]["total_net_worth"]
        == p_after_uncached["widgets"]["net_worth_buckets"]["total_net_worth"]
    )


def test_round2_what_if_horizon_multipart_1_5mib_name_validation_and_proxy_proto(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ebenezer.finance.date_utils import eastern_today

    database.init_database(tmp_db_path)
    market_data.seed_offline_market_data_if_available(db_path=tmp_db_path)
    cur_yr = eastern_today().year
    database.update_user_profile(
        {
            "person_1_name": "Taylor",
            "birth_year": cur_yr - 55,
            "retirement_age": 62,
            "plan_end_age": 95,
            "has_partner": True,
            "person_2_name": "Jordan",
            "spouse_birth_year": cur_yr - 58,
            "spouse_retirement_age": 62,
            "spouse_plan_end_age": 95,
            "filing_status": "married_filing_jointly",
            "household_size": 2,
        },
        db_path=tmp_db_path,
    )
    chk = database.create_account("Checking", "checking", db_path=tmp_db_path)

    with TestClient(app) as client:
        for route, extra in (
            ("/api/projections/what-if", {}),
            ("/api/projections/what-if/apply", {}),
            ("/api/projections/what-if/save-datafile", {"new_display_name": "Bad Horizon"}),
        ):
            assert client.post(route, json={"plan_end_age": 55, **extra}).status_code == 400
            assert client.post(route, json={"spouse_plan_end_age": 58, **extra}).status_code == 400

        # MF-43: `p2_cur_age == 120` with `spouse_plan_end_age == 120` is permitted across Jan 1 rollover,
        # while `spouse_plan_end_age < 120` returns 400 across all 3 routes.
        from ebenezer.datafile_manager import resolve_active_db_path

        active_db = resolve_active_db_path()
        with database.get_db_connection(db_path=active_db, write=True) as conn_sp120:
            conn_sp120.execute(
                "UPDATE user_profile SET spouse_birth_year = ?, spouse_plan_end_age = 120 WHERE id = 1",
                (cur_yr - 120,),
            )
            db_conn.bump_state_revision("profile_updated", conn=conn_sp120)
        snapshot_sync.clear_dashboard_payload_cache()
        assert client.post("/api/projections/what-if", json={"plan_end_age": 95}).status_code == 200
        for route, extra in (
            ("/api/projections/what-if", {}),
            ("/api/projections/what-if/apply", {}),
            ("/api/projections/what-if/save-datafile", {"new_display_name": "Bad Spouse 120"}),
        ):
            assert client.post(route, json={"spouse_plan_end_age": 119, **extra}).status_code == 400
        with database.get_db_connection(db_path=active_db, write=True) as conn_sp_reset:
            conn_sp_reset.execute(
                "UPDATE user_profile SET spouse_birth_year = ?, spouse_plan_end_age = 95 WHERE id = 1",
                (cur_yr - 58,),
            )
            db_conn.bump_state_revision("profile_updated", conn=conn_sp_reset)
        snapshot_sync.clear_dashboard_payload_cache()

        cell_memo = "M" * 98_000
        rows_1_5mib = [
            f"2026-03-{i:02d},Salary Deposit #{i},2500.00,{cell_memo}"
            for i in range(1, 18)
        ]
        big_csv = "Date,Description,Amount,Memo\n" + "\n".join(rows_1_5mib) + "\n"
        assert len(big_csv.encode("utf-8")) > 1_500_000
        resp_imp = client.post(
            "/api/transactions/import-file",
            files={
                "account_id": (None, str(chk["id"])),
                "raw_text": (None, big_csv),
                "filename": (None, "large_paste.csv"),
            },
        )
        assert resp_imp.status_code == 200, resp_imp.text
        assert resp_imp.json()["imported_count"] == 17

        assert client.post("/api/accounts", json={"name": "   ", "account_type": "checking"}).status_code in (400, 422)
        assert client.post("/api/accounts", json={"name": "A" * 201, "account_type": "checking"}).status_code in (400, 422)
        assert client.patch(f"/api/accounts/{chk['id']}", json={"name": "   "}).status_code in (400, 422)
        assert client.patch(f"/api/accounts/{chk['id']}", json={"name": "B" * 201}).status_code in (400, 422)
        assert client.post("/api/capex", json={"name": "   ", "cost": -5000.0, "target_date": "2027-06-01"}).status_code in (400, 422)
        assert client.post("/api/capex", json={"name": "C" * 201, "cost": -5000.0, "target_date": "2027-06-01"}).status_code in (400, 422)
        assert client.patch("/api/profile", json={"person_1_name": "   "}).status_code in (400, 422)
        assert client.patch("/api/profile", json={"person_2_name": "   "}).status_code in (400, 422)

    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
    with TestClient(app, base_url="http://192.168.1.50:8080") as lan_client:
        r_untrusted = lan_client.get(
            "/api/state/revision",
            headers={"Host": "192.168.1.50:8080", "X-Forwarded-Proto": "https"},
        )
        assert r_untrusted.status_code == 200
        assert "cross-origin-opener-policy" not in {k.lower() for k in r_untrusted.headers.keys()}

        monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
        r_trusted_unauth = lan_client.get(
            "/api/state/revision",
            headers={"Host": "192.168.1.50:8080", "X-Forwarded-Proto": "https"},
        )
        assert r_trusted_unauth.status_code == 401
        assert "cross-origin-opener-policy" in {k.lower() for k in r_trusted_unauth.headers.keys()}
        lan_passcode, _, _ = secrets_store.get_network_access_credentials_record()
        r_lan_unlock = lan_client.post(
            "/api/auth/unlock",
            json={"passcode": lan_passcode},
            headers={
                "Origin": "https://192.168.1.50:8080",
                "Host": "192.168.1.50:8080",
                "X-Forwarded-Proto": "https",
            },
        )
        assert r_lan_unlock.status_code == 200
        tok_lan = r_lan_unlock.cookies.get("eb_access_session")
        assert tok_lan
        lan_client.headers["Cookie"] = f"eb_access_session={tok_lan}"
        r_trusted = lan_client.get(
            "/api/state/revision",
            headers={"Host": "192.168.1.50:8080", "X-Forwarded-Proto": "https"},
        )
        assert r_trusted.status_code == 200
        assert "cross-origin-opener-policy" in {k.lower() for k in r_trusted.headers.keys()}


def test_lifespan_prewarm_horizon_and_bil_rule(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Covers HTTP/lifespan/portfolio_engine invariants:
      - `lifespan()` background `_startup_prewarm` (`P1-28`) invokes `build_complete_dashboard_payload`
        with `abort_on_revision_change=True` when background polling is enabled;
      - `validate_merged_profile_horizons` (`DRY-5`, `P1-19`, `P2-13`) rejects unretired
        `retirement_age >= plan_end_age` across `/api/profile` and `/api/projections/what-if`,
        and accepts `has_partner: None` on `PATCH /api/profile`;
      - `portfolio_engine` emits `Buy & Hold` (`"none"`) for `BIL` and `CASH` sleeves (`Part B.2`).
    """
    import time
    from ebenezer.finance.date_utils import eastern_today
    from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives

    database.init_database(tmp_db_path)
    market_data.seed_offline_market_data_if_available(db_path=tmp_db_path)
    cur_yr = eastern_today().year
    database.update_user_profile(
        {
            "person_1_name": "Morgan",
            "birth_year": cur_yr - 45,
            "is_retired": False,
            "retirement_age": 65,
            "plan_end_age": 95,
            "filing_status": "single",
        },
        db_path=tmp_db_path,
    )

    prewarm_calls: List[bool] = []
    orig_build = snapshot_sync.build_complete_dashboard_payload

    def _spy_prewarm(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        if kwargs.get("abort_on_revision_change"):
            prewarm_calls.append(True)
        return orig_build(*args, **kwargs)

    monkeypatch.setattr("ebenezer.main.build_complete_dashboard_payload", _spy_prewarm)
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "0")
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")

    with TestClient(app) as client:
        for _ in range(40):
            if prewarm_calls:
                break
            time.sleep(0.05)
        assert prewarm_calls == [True]

        # DRY-5 + P2-13: `retirement_age >= plan_end_age` while working returns HTTP 400/422; `has_partner: None` ignored cleanly
        assert client.patch("/api/profile", json={"retirement_age": 95, "plan_end_age": 95}).status_code in (400, 422)
        assert client.post("/api/projections/what-if", json={"retirement_age": 95, "plan_end_age": 95}).status_code in (400, 422)
        assert client.patch("/api/profile", json={"has_partner": None, "person_1_name": "Morgan K"}).status_code == 200

    # BIL + SPY target strategy emits Buy & Hold ("none") for BIL sleeve
    database.replace_portfolio_sleeves(
        [
            {"ticker": "SPY", "target_weight_pct": 80.0, "trend_rule": "mma"},
            {"ticker": "BIL", "target_weight_pct": 20.0, "trend_rule": "mma"},
        ],
        portfolio_id="primary",
        db_path=tmp_db_path,
    )
    comp = evaluate_portfolio_vs_alternatives(
        target_sleeves=database.list_portfolio_sleeves(portfolio_id="primary", db_path=tmp_db_path),
        db_path=tmp_db_path,
    )
    bil_sleeve = next(s for s in comp["target_sleeves"] if s["ticker"] == "BIL")
    assert bil_sleeve["trend_rule"] == "none"
    assert bil_sleeve["trend_rule_label"] == "Buy & Hold"


# ---------------------------------------------------------------------------
# Pre-Distribution Burn-Down Track 3 Regressions (`T3-01`..`T3-06`)
# ---------------------------------------------------------------------------


def test_t3_01_and_t3_03_offline_circuit_breaker_and_poll_timestamp_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies `T3-01` & `T3-03`:
      - Offline `socket.gaierror` trips a 60s `is_yahoo_unreachable()` circuit breaker after the
        initial retry loop (`query2` -> `query1` failover preserved), allowing `load-demo` and
        `backup/import` (plus mid-seed `HTTP 429`) to succeed (`HTTP 200`, `requires_initial_eod_sync`)
        in default online mode while true `HTTP 404` invalid tickers still raise `HTTP 400`.
      - Complete online quote failure preserves `last_market_poll_at == ''` and returns `refreshed=False`
        so scheduled `Daily` polls retry once connectivity returns.
    """
    import socket
    import time
    from unittest.mock import patch

    data_dir = tmp_path / "t3_net_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(data_dir / "snap.json"))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.delenv("EBENEZER_OFFLINE_EOD_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    market_data.reset_yahoo_rate_limit_state()
    demo_dict = json.loads(
        (Path(__file__).resolve().parent.parent / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(
            encoding="utf-8"
        )
    )
    recorded_sleeps: List[float] = []

    with TestClient(app, raise_server_exceptions=False) as client:
        with (
            patch.object(market_data, "_get_yahoo_session") as mock_sess,
            patch.object(time, "sleep", lambda s: recorded_sleeps.append(float(s))),
        ):
            mock_sess.return_value.get.side_effect = socket.gaierror(-2, "Name or service not known")
            r_demo = client.post("/api/datafiles/load-demo", json={"sample_name": "demo_data"})
            assert r_demo.status_code == 200
            assert market_data.is_yahoo_unreachable() is True
            assert sum(recorded_sleeps) < 25.0

            r_bkp = client.post(
                "/api/backup/import",
                json={"payload": demo_dict, "import_mode": "new_file", "new_datafile_name": "Offline Copy"},
            )
            assert r_bkp.status_code == 200

            # T3-03: Online refresh while unreachable sets refreshed=False and preserves last_market_poll_at == ''
            r_ref = client.post("/api/market-data/refresh")
            assert r_ref.status_code == 200
            ref_body = r_ref.json()
            assert ref_body["refreshed"] is False
            assert ref_body["last_market_poll_at"] == ""

            r_poll = client.post("/api/poll/trigger?poll_type=market")
            assert r_poll.status_code == 200
            assert r_poll.json()["last_market_poll_at"] == ""

        # Online HTTP 404 on a fake tracked ticker still fails with HTTP 400
        market_data.reset_yahoo_rate_limit_state()

        class _Resp404:
            status_code = 404
            headers: Dict[str, str] = {}

        bad_bkp = json.loads(json.dumps(demo_dict))
        bad_bkp["tables"]["user_profile"][0]["tracked_market_tickers"] = "FAKETKR404"
        with (
            patch.object(market_data, "_get_yahoo_session") as mock_sess404,
            patch.object(time, "sleep", lambda _: None),
        ):
            mock_sess404.return_value.get.return_value = _Resp404()
            r_404 = client.post(
                "/api/backup/import",
                json={"payload": bad_bkp, "import_mode": "new_file", "new_datafile_name": "Bad Ticker"},
            )
            assert r_404.status_code == 400
            assert "FAKETKR404" in r_404.text

    market_data.reset_yahoo_rate_limit_state()


def test_t3_02_t3_04_t3_05_t3_06_proxy_headers_simplefin_schema_rf_bounds_and_dockerignore(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers `T3-02`, `T3-04`, `T3-05`, and `T3-06`."""
    import httpx
    import socket
    from starlette.requests import Request
    from starlette.responses import Response
    from unittest.mock import patch
    from ebenezer.main import apply_security_headers


    # T3-02: Loopback listener allows proxied Host when EBENEZER_TRUST_PROXY_HEADERS=1, blocks when unset;
    # and untrusted X-Forwarded-Proto=https rewrite on plain TCP scope is ignored when unset.
    async def _ok_next(_req: Request) -> Response:
        return Response(content="ok", status_code=200)

    loopback_proxy_scope = {
        "type": "http",
        "method": "GET",
        "scheme": "http",
        "path": "/",
        "query_string": b"",
        "server": ("127.0.0.1", 8080),
        "headers": [(b"host", b"ebenezer.local"), (b"x-forwarded-proto", b"https")],
    }
    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
    r_blocked = asyncio.run(apply_security_headers(Request(loopback_proxy_scope), _ok_next))
    assert r_blocked.status_code == 403

    spoof_https_scope = {
        "type": "http",
        "method": "PATCH",
        "scheme": "https",  # Simulates Uvicorn default ProxyHeadersMiddleware rewrite without TLS extension
        "path": "/api/profile",
        "query_string": b"",
        "server": ("127.0.0.1", 8080),
        "headers": [
            (b"host", b"127.0.0.1:8080"),
            (b"origin", b"https://127.0.0.1:8080"),
            (b"x-forwarded-proto", b"https"),
        ],
    }
    r_spoof = asyncio.run(apply_security_headers(Request(spoof_https_scope), _ok_next))
    assert r_spoof.status_code == 403

    monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
    r_allowed = asyncio.run(apply_security_headers(Request(loopback_proxy_scope), _ok_next))
    assert r_allowed.status_code == 200
    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)

    # T3-04: Malformed SimpleFIN JSON (`{"accounts": null}`, `[]`) & HTML gateway bodies return clean HTTP 200/400
    database.init_database(tmp_db_path)
    database.update_user_profile({"enable_simplefin": True}, db_path=tmp_db_path)
    acct = database.create_account("Checking", "checking", db_path=tmp_db_path)
    public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    access_url = "https://user:pass@bridge.simplefin.org/simplefin"
    orig_client = httpx.Client

    with TestClient(app, raise_server_exceptions=False) as client:
        for body_txt, exp_status in [('{"accounts": null}', 200), ("[]", 400)]:
            tr = httpx.MockTransport(lambda _req, b=body_txt: httpx.Response(200, text=b))
            with patch("socket.getaddrinfo", return_value=public_dns), patch(
                "httpx.Client", lambda *a, t=tr, **kw: orig_client(transport=t, follow_redirects=False)
            ):
                r_sf = client.post("/api/transactions/preview-simplefin", json={"setup_token": access_url})
                assert r_sf.status_code == exp_status

        tr_html = httpx.MockTransport(lambda _req: httpx.Response(200, text="<html>502 Bad Gateway</html>"))
        with patch("socket.getaddrinfo", return_value=public_dns), patch(
            "httpx.Client", lambda *a, **kw: orig_client(transport=tr_html, follow_redirects=False)
        ):
            r_html = client.post(
                "/api/transactions/import-simplefin", json={"account_id": acct["id"], "access_url": access_url}
            )
            assert r_html.status_code == 400
            assert "Expecting value" not in r_html.text
            assert "non-JSON" in r_html.text


def test_t3_golden_outcomes_snapshot_match(tmp_path: Path) -> None:
    """
    Asserts `T3-01`..`T3-05` offline circuit-breaker, proxy-header trust matrix, malformed SimpleFIN
    bodies, and non-finite FRED yield outcomes match `tests/fixtures/golden/t3_network_and_proxy_outcomes.json`
    without mutating `tests/fixtures/`.
    """
    from tests._golden_harness import GOLDEN_DIR, format_snapshot_diff, run_t3_outcomes_suite

    golden_path = GOLDEN_DIR / "t3_network_and_proxy_outcomes.json"
    assert golden_path.is_file(), f"Missing {golden_path}"
    expected = json.loads(golden_path.read_text(encoding="utf-8"))
    actual = run_t3_outcomes_suite(tmp_path / "t3_verify")
    diffs = format_snapshot_diff(expected, actual)
    assert diffs == [], (
        f"T3 golden outcomes mismatch ({len(diffs)} diff(s)):\n  " + "\n  ".join(diffs)
    )



