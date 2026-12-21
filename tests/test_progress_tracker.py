"""
Hermetic unit, concurrency, and integration tests for `ebenezer.progress_tracker`,
`GET /api/progress` non-blocking responsiveness under `DB_WRITE_LOCK`, and live operation
progress instrumentation across archive/statement imports, market price/metadata downloads,
and uncached dashboard projection rebuilds.
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import httpx
import pytest

from tests._gui_dom_harness import FORBIDDEN_UI_JARGON_RE
from ebenezer.database import (
    DB_WRITE_LOCK,
    create_account,
    create_transaction,
    export_backup_dict,
    import_backup_dict,
    init_database,
    update_user_profile,
)
from ebenezer.ingestion import (
    import_csv_transactions,
    import_ofx_transactions,
    sync_simplefin_transactions,
)
import ebenezer.main as main_mod
from ebenezer.main import app
import ebenezer.market_data as market_data_mod
from ebenezer.market_data import (
    backfill_historical_register_prices,
    refresh_all_market_data,
)
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict
import ebenezer.progress_tracker as progress_tracker_mod
from ebenezer.progress_tracker import (
    OperationCancelledError,
    ProgressThrottler,
    check_progress_cancelled,
    get_progress_snapshot,
    progress_scope,
    request_progress_cancel,
    reset_progress_tracker,
    update_progress,
)
from ebenezer.quicken_import import convert_quicken_to_backup_dict
from ebenezer.snapshot_sync import (
    DashboardPrewarmSupersededError,
    build_complete_dashboard_payload,
    clear_dashboard_payload_cache,
)
from ebenezer.ticker_metadata import generate_or_refresh_ticker_metadata


def _install_progress_recorder(
    monkeypatch: pytest.MonkeyPatch, captured: List[Dict[str, Any]]
) -> None:
    real_update = progress_tracker_mod.update_progress
    real_scope = progress_tracker_mod.progress_scope

    def _recording_update(*args: Any, **kwargs: Any) -> None:
        real_update(*args, **kwargs)
        snap = get_progress_snapshot()
        if snap["active"]:
            captured.append(snap)

    @contextmanager
    def _recording_scope(*args: Any, **kwargs: Any) -> Any:
        with real_scope(*args, **kwargs) as scope_id:
            snap = get_progress_snapshot()
            if snap["active"]:
                captured.append(snap)
            yield scope_id

    for mod_name, target_mod in list(sys.modules.items()):
        if target_mod is None or not mod_name.startswith("ebenezer"):
            continue
        if getattr(target_mod, "update_progress", None) is real_update:
            monkeypatch.setattr(target_mod, "update_progress", _recording_update)
        if getattr(target_mod, "progress_scope", None) is real_scope:
            monkeypatch.setattr(target_mod, "progress_scope", _recording_scope)


def test_progress_scope_nesting_clamping_throttler_and_thread_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_progress_tracker()
    idle = get_progress_snapshot()
    assert idle["active"] is False
    assert idle["indeterminate"] is True
    assert idle["percent"] is None
    assert idle["current"] is None
    assert idle["total"] is None
    assert idle["phase"] == ""
    assert idle["message"] == ""
    assert idle["cancellable"] is False
    assert idle["cancel_requested"] is False
    assert issubclass(DashboardPrewarmSupersededError, OperationCancelledError)

    with progress_scope("cancellable_op", "Refining plan…", cancellable=True):
        assert get_progress_snapshot()["cancellable"] is True
        assert request_progress_cancel() is True
        assert get_progress_snapshot()["cancel_requested"] is True
        with pytest.raises(OperationCancelledError):
            check_progress_cancelled()
    assert get_progress_snapshot()["active"] is False

    # Updating outside an active scope is a safe no-op
    update_progress("Orphan update", current=5, total=10, phase="orphan")
    assert get_progress_snapshot()["active"] is False

    with progress_scope("outer_phase", "Preparing archive…") as outer_id:
        snap_outer = get_progress_snapshot()
        assert snap_outer["active"] is True
        assert snap_outer["phase"] == "outer_phase"
        assert snap_outer["message"] == "Preparing archive…"
        assert snap_outer["indeterminate"] is True
        assert snap_outer["percent"] is None
        outer_started = snap_outer["started_at"]
        assert outer_id >= 1

        with progress_scope("inner_phase", "Importing rows…", current=2, total=4):
            snap_inner = get_progress_snapshot()
            assert snap_inner["active"] is True
            assert snap_inner["phase"] == "inner_phase"
            assert snap_inner["current"] == 2
            assert snap_inner["total"] == 4
            assert snap_inner["percent"] == pytest.approx(50.0)
            assert snap_inner["indeterminate"] is False
            assert snap_inner["started_at"] == outer_started
            assert snap_inner["seq"] > snap_outer["seq"]

            # Clamping edge cases: negative current -> 0%, overflow -> 100%, bool/zero total -> indeterminate
            update_progress("Clamped low", current=-7, total=10)
            low_snap = get_progress_snapshot()
            assert low_snap["current"] == 0
            assert low_snap["percent"] == pytest.approx(0.0)
            assert low_snap["indeterminate"] is False

            update_progress("Clamped high", current=99, total=10)
            high_snap = get_progress_snapshot()
            assert high_snap["current"] == 10
            assert high_snap["percent"] == pytest.approx(100.0)

            update_progress("Zero total", current=1, total=0)
            zero_snap = get_progress_snapshot()
            assert zero_snap["indeterminate"] is True
            assert zero_snap["percent"] is None

            update_progress("Bool guard", current=True, total=True)  # type: ignore[arg-type]
            bool_snap = get_progress_snapshot()
            assert bool_snap["indeterminate"] is True
            assert bool_snap["percent"] is None

            update_progress("Explicit indeterminate", indeterminate=True)
            assert get_progress_snapshot()["indeterminate"] is True

        # Exiting inner scope restores outer scope cleanly
        restored = get_progress_snapshot()
        assert restored["active"] is True
        assert restored["phase"] == "outer_phase"
        assert restored["message"] == "Preparing archive…"

    assert get_progress_snapshot()["active"] is False

    # Exception inside progress_scope unwinds cleanly without leaking active state
    with pytest.raises(RuntimeError, match="boom"):
        with progress_scope("failing_op", "Running failing step…", current=1, total=3):
            assert get_progress_snapshot()["active"] is True
            raise RuntimeError("boom")
    assert get_progress_snapshot()["active"] is False

    # ProgressThrottler(every_n=250) over 605 items emits strictly at 1, 250, 500, 605
    emitted: List[Dict[str, Any]] = []
    _install_progress_recorder(monkeypatch, emitted)
    with progress_scope("batch_test", "Starting batch…"):
        emitted.clear()
        throttler = ProgressThrottler(every_n=250)
        for idx in range(1, 606):
            throttler.tick(idx, 605, lambda c, t: f"Row {c} of {t}", phase="batch_test")
    assert [s["current"] for s in emitted] == [1, 250, 500, 605]
    assert emitted[-1]["percent"] == pytest.approx(100.0)

    # Multi-threaded reader/writer stress safety
    reset_progress_tracker()
    stop_flag = threading.Event()
    reader_errors: List[Exception] = []

    def _reader_worker() -> None:
        last_seq = -1
        while not stop_flag.is_set():
            try:
                snap = get_progress_snapshot()
                assert snap["seq"] >= last_seq
                last_seq = snap["seq"]
                if not snap["indeterminate"]:
                    assert 0.0 <= float(snap["percent"]) <= 100.0
            except Exception as exc:  # pragma: no cover
                reader_errors.append(exc)
                return

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_reader_worker) for _ in range(4)]
        with progress_scope("mt_writer", "Concurrent updates…"):
            mt_throttler = ProgressThrottler(every_n=10)
            for idx in range(1, 201):
                mt_throttler.tick(idx, 200, lambda c, t: f"Item {c}/{t}")
        stop_flag.set()
        for f in futs:
            f.result(timeout=5.0)
    assert reader_errors == []
    assert get_progress_snapshot()["active"] is False


def test_api_progress_headers_log_filter_and_nonblocking_async_upload(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app) as client:
        resp = client.get("/api/progress")
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-store"
        body = resp.json()
        assert body["active"] is False
        assert body["indeterminate"] is True

    # Prove async def GET /api/progress responds immediately on the single asyncio loop
    # even while async def POST /api/transactions/import-file holds DB_WRITE_LOCK on a worker thread!
    acct = create_account("Checking", "checking", db_path=empty_db_path)
    in_lock_evt = threading.Event()
    release_evt = threading.Event()

    def _blocking_csv_import(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        with DB_WRITE_LOCK:
            with progress_scope(
                "csv_import",
                "Importing transactions (250 of 500 rows)…",
                current=250,
                total=500,
            ):
                in_lock_evt.set()
                assert release_evt.wait(timeout=3.0)
                return {
                    "source": "csv",
                    "imported_count": 1,
                    "deduplicated_count": 0,
                    "matched_transfers": 0,
                    "accounts_created": [],
                    "warnings": [],
                }

    monkeypatch.setattr(main_mod, "import_csv_transactions", _blocking_csv_import)

    async def _exercise_concurrent_poll() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            upload_task = asyncio.create_task(
                aclient.post(
                    "/api/transactions/import-file",
                    data={"account_id": str(acct["id"])},
                    files={"file": ("stmt.csv", b"Date,Payee,Amount\n2026-06-01,Test,-10.00\n", "text/csv")},
                )
            )
            entered = await asyncio.to_thread(in_lock_evt.wait, 3.0)
            assert entered is True

            t0 = time.perf_counter()
            prog_resp = await aclient.get("/api/progress")
            elapsed = time.perf_counter() - t0
            assert prog_resp.status_code == 200
            assert elapsed < 0.5
            snap = prog_resp.json()
            assert snap["active"] is True
            assert snap["phase"] == "csv_import"
            assert snap["message"] == "Importing transactions (250 of 500 rows)…"
            assert snap["current"] == 250
            assert snap["total"] == 500
            assert snap["percent"] == pytest.approx(50.0)
            assert snap["indeterminate"] is False

            release_evt.set()
            up_resp = await upload_task
            assert up_resp.status_code == 200

            idle_after = (await aclient.get("/api/progress")).json()
            assert idle_after["active"] is False

    asyncio.run(_exercise_concurrent_poll())


def test_archive_and_statement_imports_emit_progress_and_pass_jargon_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = eastern_today()
    base_dt = today - timedelta(days=400)

    captured: List[Dict[str, Any]] = []
    _install_progress_recorder(monkeypatch, captured)

    # 1. Moneydance archive (>300 entries to exercise 250-row throttler)
    md_items: List[Dict[str, Any]] = [
        {"obj_type": "acct", "id": "root", "type": "r", "name": "Root"},
        {"obj_type": "acct", "id": "chk1", "type": "b", "parentid": "root", "name": "MD Checking", "sbal": "100000"},
        {"obj_type": "acct", "id": "exp1", "type": "e", "parentid": "root", "name": "Groceries"},
    ]
    for i in range(1, 306):
        dt_s = (base_dt + timedelta(days=i % 360)).strftime("%Y%m%d")
        md_items.append(
            {
                "obj_type": "txn",
                "id": f"md_tx_{i}",
                "dt": dt_s,
                "acctid": "chk1",
                "desc": f"Market Run {i}",
                "0.acctid": "exp1",
                "0.pamt": f"-{1000 + i}",
                "0.samt": f"{1000 + i}",
            }
        )
    captured.clear()
    md_backup = convert_moneydance_to_backup_dict({"all_items": md_items})
    assert len(md_backup["tables"]["transactions"]) >= 305
    assert any(s["phase"] == "moneydance_convert" and s["current"] == 250 for s in captured)
    assert any(s["phase"] == "moneydance_convert" and s["percent"] == pytest.approx(100.0) for s in captured)
    assert get_progress_snapshot()["active"] is False

    # 2. Quicken CSV (>300 rows)
    q_lines = ["Account,Date,Payee,Category,Amount"]
    for i in range(1, 306):
        dt_iso = (base_dt + timedelta(days=i % 360)).isoformat()
        q_lines.append(f"Quicken Checking,{dt_iso},Vendor {i},Groceries,-{12.50 + (i * 0.01):.2f}")
    captured.clear()
    q_backup = convert_quicken_to_backup_dict("\n".join(q_lines))
    assert len(q_backup["tables"]["transactions"]) == 305
    assert any(s["phase"] == "quicken_parse" and s["current"] == 250 for s in captured)
    assert any(s["phase"] == "quicken_convert" and s["current"] == 250 for s in captured)
    assert get_progress_snapshot()["active"] is False

    # 3. Backup import (`replace` and `merge` modes)
    bk_db = tmp_path / "backup_prog.db"
    init_database(db_path=bk_db)
    captured.clear()
    rep_res = import_backup_dict(q_backup, import_mode="replace", db_path=bk_db)
    assert rep_res["transactions"] == 305
    assert any(s["phase"] == "backup_import" and s["current"] == 250 for s in captured)
    assert any("Saving" in s["message"] for s in captured)
    assert get_progress_snapshot()["active"] is False

    exp_dict = export_backup_dict(db_path=bk_db)
    merge_db = tmp_path / "backup_merge_prog.db"
    init_database(db_path=merge_db)
    captured.clear()
    mrg_res = import_backup_dict(exp_dict, import_mode="merge", db_path=merge_db)
    assert mrg_res["transactions"] == 305
    assert any(s["phase"] == "backup_merge" and s["current"] == 250 for s in captured)
    assert get_progress_snapshot()["active"] is False

    # 4. CSV, OFX & SimpleFIN statement imports
    stmt_db = tmp_path / "stmt_prog.db"
    init_database(db_path=stmt_db)
    update_user_profile({"enable_simplefin": True}, db_path=stmt_db)
    chk_acct = create_account("Statement Checking", "checking", db_path=stmt_db)

    csv_lines = ["Date,Payee,Amount"]
    for i in range(1, 261):
        dt_iso = (base_dt + timedelta(days=i % 300)).isoformat()
        csv_lines.append(f"{dt_iso},Coffee Shop {i},-{4.25 + (i * 0.01):.2f}")
    captured.clear()
    csv_res = import_csv_transactions(
        account_id=chk_acct["id"],
        csv_text="\n".join(csv_lines),
        db_path=stmt_db,
    )
    assert csv_res["imported_count"] == 260
    assert any(s["phase"] == "csv_import" and s["current"] == 250 for s in captured)
    assert get_progress_snapshot()["active"] is False

    ofx_dt = (today - timedelta(days=10)).strftime("%Y%m%d")
    ofx_payload = f"""OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<BANKMSGSRSV1><STMTTRNRS><STMTRS>
<BANKACCTFROM><BANKID>111000025<ACCTID>9991<ACCTTYPE>CHECKING</BANKACCTFROM>
<BANKTRANLIST>
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{ofx_dt}<TRNAMT>-42.10<FITID>OFXFIT1<NAME>Corner Bakery</STMTTRN>
</BANKTRANLIST>
</STMTRS></STMTTRNRS></BANKMSGSRSV1>
</OFX>"""
    captured.clear()
    ofx_res = import_ofx_transactions(account_id=chk_acct["id"], ofx_text=ofx_payload, db_path=stmt_db)
    assert ofx_res["imported_count"] == 1
    assert any(s["phase"] == "ofx_import" and s["current"] == 1 for s in captured)
    assert get_progress_snapshot()["active"] is False

    sfin_ts = int(datetime.now(timezone.utc).timestamp()) - 86400
    captured.clear()
    sfin_res = sync_simplefin_transactions(
        account_id=chk_acct["id"],
        mock_payload={
            "accounts": [
                {
                    "id": "ACT-SFIN-1",
                    "name": "Statement Checking",
                    "balance": "1200.00",
                    "balance-date": sfin_ts,
                    "transactions": [
                        {
                            "id": "SFIN-TX-1",
                            "posted": sfin_ts,
                            "amount": "-19.95",
                            "description": "Hardware Store",
                        }
                    ],
                }
            ]
        },
        db_path=stmt_db,
    )
    assert sfin_res["imported_count"] == 1
    assert any(s["phase"] == "simplefin_sync" and s["current"] == 1 for s in captured)
    assert get_progress_snapshot()["active"] is False

    # Plain-language jargon guard across every emitted message
    for snap in captured:
        assert FORBIDDEN_UI_JARGON_RE.search(snap["message"]) is None, f"Jargon in progress: {snap['message']!r}"


def test_market_quotes_metadata_and_dashboard_rebuild_emit_progress(
    tmp_db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: List[Dict[str, Any]] = []
    _install_progress_recorder(monkeypatch, captured)

    # 1. Ticker metadata refresh against tmp_db_path (offline EOD already seeded)
    meta_file = tmp_path / "ticker_metadata.json"
    captured.clear()
    meta_out = generate_or_refresh_ticker_metadata(
        db_path=tmp_db_path,
        metadata_path=meta_file,
        extra_tickers=["SPY"],
    )
    assert "SPY" in meta_out
    assert any(
        s["phase"] == "ticker_metadata" and "Updating security profiles" in s["message"] and "·" in s["message"]
        for s in captured
    )
    assert get_progress_snapshot()["active"] is False

    # 2. Online market refresh & historical register backfill (hermetically mocked Yahoo downloader)
    today = eastern_today()

    def _fake_download_bars(
        ticker: str,
        rf_by_month: Dict[str, float],
        min_days: int = 30,
        period1: int = 0,
        now_utc: Any = None,
    ) -> List[tuple[str, str, float, float, float, float]]:
        rows = []
        for offset in range(120, 0, -1):
            d_iso = (today - timedelta(days=offset)).isoformat()
            px = round(100.0 + (120 - offset) * 0.25, 4)
            rows.append((ticker, d_iso, px, px, px, 0.045))
        return rows

    online_db = tmp_path / "online_mkt_prog.db"
    init_database(db_path=online_db)
    brok = create_account("Taxable Brokerage", "taxable", db_path=online_db)
    buy_dt = (today - timedelta(days=90)).isoformat()
    # Create register row before enabling online mode, then clear any offline fixture seed rows so
    # `backfill_historical_register_prices` and `refresh_all_market_data` exercise live download paths.
    create_transaction(
        account_id=brok["id"],
        posted_date=buy_dt,
        tx_type="buy",
        payee="Buy VXUS",
        amount=-6000.0,
        ticker="VXUS",
        shares_delta=100.0,
        price_per_share=60.0,
        db_path=online_db,
    )
    from ebenezer.database import get_db_connection as _get_conn

    with _get_conn(db_path=online_db, write=True) as wconn:
        wconn.execute("DELETE FROM market_prices")
        wconn.execute("DELETE FROM market_ticker_backfill_status")

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setattr(market_data_mod, "download_yahoo_eod_bars", _fake_download_bars)
    monkeypatch.setattr(
        market_data_mod,
        "fetch_fred_latest_rf_by_month",
        lambda base_rf, force=False, now_utc=None: dict(base_rf) or {"2026-01": 0.045},
    )

    captured.clear()
    bf_res = backfill_historical_register_prices(db_path=online_db)
    assert "VXUS" in bf_res["backfilled_tickers"]
    assert any(
        s["phase"] == "market_backfill" and "VXUS" in s["message"] and not s["indeterminate"]
        for s in captured
    )
    assert get_progress_snapshot()["active"] is False

    captured.clear()
    ref_res = refresh_all_market_data(db_path=online_db, extra_tickers=["VXUS"])
    assert ref_res["row_count"] > 0
    assert any(
        s["phase"] == "market_download"
        and "Downloading closing prices" in s["message"]
        and "VXUS" in s["message"]
        and not s["indeterminate"]
        for s in captured
    )
    assert get_progress_snapshot()["active"] is False

    # Restore offline mode before testing uncached vs. cached dashboard projection rebuilds
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    clear_dashboard_payload_cache()
    captured.clear()
    payload_1 = build_complete_dashboard_payload(db_path=tmp_db_path)
    assert "widgets" in payload_1
    stage_messages = [s["message"] for s in captured]
    stage_percents = [s["percent"] for s in captured]
    assert "Computing account ledgers & net worth history…" in stage_messages
    assert "Evaluating portfolio backtests & Monte Carlo cones…" in stage_messages
    assert "Solving multi-year tax & withdrawal projections…" in stage_messages
    assert "Finalizing dashboard charts & summaries…" in stage_messages
    assert stage_percents == [
        pytest.approx(25.0),
        pytest.approx(50.0),
        pytest.approx(75.0),
        pytest.approx(100.0),
    ]
    assert get_progress_snapshot()["active"] is False

    # Immediate second call hits the dashboard revision cache with zero progress activation
    captured.clear()
    payload_2 = build_complete_dashboard_payload(db_path=tmp_db_path)
    assert payload_2["system_state"]["state_revision"] == payload_1["system_state"]["state_revision"]
    assert captured == []

    for snap in stage_messages:
        assert FORBIDDEN_UI_JARGON_RE.search(snap) is None, f"Jargon in dashboard stage: {snap!r}"
