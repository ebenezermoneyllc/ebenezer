"""
Hermetic unit tests for Yahoo Finance polling safeguards (R1–R4):
  R1: NYSE market-hours gating and post-close settlement catch-up in `scheduler.py`
  R2: ~14d incremental delta fetch, overlap split/dividend fallback, online failure preservation,
      and `needed_tickers` completeness across `market_data.py` and `ticker_metadata.py`
  R3: Thread-safe jittered monotonic inter-ticker pacing in `download_ticker_data`
  R4: Immediate HTTP 429 circuit breaker, session reset, Retry-After clamping, and cooldown guards
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
from typing import Dict, List
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from ebenezer.database import (
    create_account,
    create_portfolio,
    create_saved_strategy,
    create_transaction,
    get_db_connection,
    get_system_state,
    init_database,
    replace_portfolio_sleeves,
    update_user_profile,
)
from ebenezer.main import app
from tests.eod_test_fixture import load_offline_eod_fixture
import ebenezer.market_data as md_mod
from ebenezer.market_data import (
    CORE_BENCHMARK_TICKERS,
    YAHOO_INTER_TICKER_DELAY_S,
    YAHOO_INTER_TICKER_JITTER_S,
    YAHOO_RATE_LIMIT_COOLDOWN_S,
    YahooRateLimitError,
    backfill_historical_register_prices,
    fetch_fred_latest_rf_by_month,
    collect_needed_market_tickers,
    download_ticker_data,
    download_yahoo_eod_bars,
    ensure_market_data_seeded,
    get_historical_tb3ms_rf_by_month,
    is_yahoo_rate_limited,
    lookup_rf_rate,
    refresh_all_market_data,
    reset_yahoo_rate_limit_state,
    trigger_market_poll,
)
from ebenezer.scheduler import evaluate_and_run_due_polls
from ebenezer.ticker_metadata import generate_or_refresh_ticker_metadata

ET_TZ = ZoneInfo("America/New_York")


@pytest.fixture(autouse=True)
def _reset_rate_limit_and_pacing():
    reset_yahoo_rate_limit_state()
    yield
    reset_yahoo_rate_limit_state()


def _set_last_market_poll_at(db_path: Path, iso_ts: str) -> None:
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            "UPDATE system_state SET last_market_poll_at = ? WHERE id = 1",
            (iso_ts,),
        )


def _seed_ticker_bars(
    db_path: Path,
    ticker: str,
    dates: List[str],
    adj_close: float = 100.0,
) -> None:
    rows = [(ticker, dt, adj_close, adj_close, adj_close, 0.04) for dt in dates]
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def _make_chart_response(status_code: int = 200, headers: Dict[str, str] | None = None, dates: List[str] | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    if status_code == 200:
        bar_dates = dates or ["2026-06-01", "2026-06-02", "2026-06-03"]
        timestamps = [int(pd.Timestamp(d, tz="America/New_York").timestamp()) + 16 * 3600 for d in bar_dates]
        closes = [100.0 + i for i in range(len(bar_dates))]
        resp.json.return_value = {
            "chart": {
                "result": [
                    {
                        "meta": {"longName": "Test Security"},
                        "timestamp": timestamps,
                        "indicators": {
                            "quote": [{"open": closes, "high": closes, "low": closes, "close": closes}],
                            "adjclose": [{"adjclose": closes}],
                        },
                    }
                ]
            }
        }
    return resp


# ---------------------------------------------------------------------------
# R1: Scheduler Daily Settled-Close & Cold-Boot Gating (v0.6.0)
# ---------------------------------------------------------------------------
def test_scheduler_daily_settled_close_and_cold_boot_gating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    db_path = tmp_path / "r1_daily.db"
    snap_path = tmp_path / "snap.json"
    init_database(db_path=db_path)

    update_user_profile(
        {"market_poll_interval": "Daily", "daily_update_time": "16:30", "projection_poll_interval": "Manual"},
        db_path=db_path,
    )

    # 1. Cold-boot database (0 EOD rows) polls immediately on first Daily tick
    now_cold = datetime(2026, 6, 8, 10, 0, tzinfo=ET_TZ).astimezone(timezone.utc)
    res_cold = evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=now_cold)
    assert res_cold["market_polled"] is True

    # 2. Once seeded through 2026-12-07, ticks BEFORE 2026-12-08 16:20 ET or BEFORE daily_update_time skip
    with get_db_connection(db_path=db_path, write=True) as conn:
        core_syms = [
            str(r["ticker"]).upper()
            for r in conn.execute("SELECT DISTINCT ticker FROM market_prices").fetchall()
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES (?, '2026-12-07', 100.0, 100.0, 100.0, 0.04, 'eod')",
            [(sym,) for sym in core_syms],
        )
    pre_settled_dec = datetime(2026, 12, 8, 16, 15, tzinfo=ET_TZ).astimezone(timezone.utc)
    _set_last_market_poll_at(db_path, datetime(2026, 12, 7, 22, 0, tzinfo=timezone.utc).isoformat())
    # Before household daily_update_time ("16:30" America/New_York) on 2026-12-08 -> skipped
    local_morning = datetime(2026, 12, 8, 10, 0, tzinfo=ET_TZ).astimezone(timezone.utc)
    assert evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=local_morning)["market_polled"] is False
    assert evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=pre_settled_dec)["market_polled"] is False

    # 3. After settled 16:20 ET AND household daily_update_time ("16:30" ET) on 2026-12-08 -> polls once
    local_evening = datetime(2026, 12, 8, 16, 35, tzinfo=ET_TZ).astimezone(timezone.utc)
    res_due = evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=local_evening)
    assert res_due["market_polled"] is True
    assert pre_settled_dec < local_evening

    # 4. Immediate +5m tick after polling does not repeat within the same hour
    _set_last_market_poll_at(db_path, local_evening.isoformat())
    res_repeat = evaluate_and_run_due_polls(
        db_path=db_path,
        snapshot_path=snap_path,
        now_utc=local_evening + timedelta(minutes=5),
    )
    assert res_repeat["market_polled"] is False


def test_scheduler_preserves_force_daily_and_manual(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    db_path = tmp_path / "r1_modes.db"
    snap_path = tmp_path / "snap.json"
    init_database(db_path=db_path)

    # force_market=True succeeds on Saturday when cadence is Daily or Manual
    sat_noon = datetime(2026, 6, 6, 12, 0, tzinfo=ET_TZ)
    update_user_profile({"market_poll_interval": "Daily", "projection_poll_interval": "Manual"}, db_path=db_path)
    _set_last_market_poll_at(db_path, sat_noon.astimezone(timezone.utc).isoformat())
    assert evaluate_and_run_due_polls(force_market=True, db_path=db_path, snapshot_path=snap_path, now_utc=sat_noon)["market_polled"] is True

    # Manual skips automatic background polls even when quotes are stale, honors force_market=True
    dec_evening = datetime(2026, 12, 8, 18, 0, tzinfo=ET_TZ)
    update_user_profile({"market_poll_interval": "Manual"}, db_path=db_path)
    _set_last_market_poll_at(db_path, datetime(2026, 12, 5, 12, 0, tzinfo=ET_TZ).astimezone(timezone.utc).isoformat())
    assert evaluate_and_run_due_polls(force_market=False, db_path=db_path, snapshot_path=snap_path, now_utc=dec_evening)["market_polled"] is False
    assert evaluate_and_run_due_polls(force_market=True, db_path=db_path, snapshot_path=snap_path, now_utc=dec_evening)["market_polled"] is True

    # Daily fires at daily_update_time when latest_eod_date < expected_eod_date
    local_1635 = datetime(2026, 12, 8, 16, 35, tzinfo=ET_TZ)
    local_1500 = datetime(2026, 12, 8, 15, 0, tzinfo=ET_TZ)
    update_user_profile(
        {
            "market_poll_interval": "Daily",
            "projection_poll_interval": "Daily",
            "daily_update_time": "16:30",
        },
        db_path=db_path,
    )
    _set_last_market_poll_at(db_path, local_1500.astimezone(timezone.utc).isoformat())
    res_daily = evaluate_and_run_due_polls(
        force_market=False,
        db_path=db_path,
        snapshot_path=snap_path,
        now_utc=local_1635.astimezone(timezone.utc),
    )
    assert res_daily["market_polled"] is True
    assert res_daily["projection_polled"] is True


def test_scheduler_rate_limit_skips_auto_poll_and_with_market_poll_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    db_path = tmp_path / "r1_r4_gate.db"
    snap_path = tmp_path / "snap.json"
    init_database(db_path=db_path)

    update_user_profile(
        {"market_poll_interval": "Daily", "projection_poll_interval": "With Market Poll"},
        db_path=db_path,
    )
    mon_noon = datetime(2026, 6, 8, 12, 0, tzinfo=ET_TZ)
    _set_last_market_poll_at(db_path, (mon_noon - timedelta(minutes=30)).astimezone(timezone.utc).isoformat())

    md_mod._trip_yahoo_rate_limit(900.0)
    with patch("ebenezer.scheduler.trigger_market_poll") as mock_trigger:
        res = evaluate_and_run_due_polls(
            force_market=False,
            db_path=db_path,
            snapshot_path=snap_path,
            now_utc=mon_noon.astimezone(timezone.utc),
        )
    assert res["market_polled"] is False
    assert res["projection_polled"] is False
    assert res["rate_limited"] is True
    mock_trigger.assert_not_called()


# ---------------------------------------------------------------------------
# R2: Incremental Delta Fetch, Split/Dividend Fallback & Ticker Completeness
# ---------------------------------------------------------------------------
def test_incremental_delta_fetch_upserts_without_delete_and_uses_14d_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    db_path = tmp_path / "r2_delta.db"
    init_database(db_path=db_path)

    seed_dates = pd.date_range("2026-03-02", periods=40, freq="B").strftime("%Y-%m-%d").tolist()
    _seed_ticker_bars(db_path, "XYZ", seed_dates, adj_close=100.0)
    last_stored = seed_dates[-1]
    expected_p1 = max(0, int((pd.Timestamp(last_stored, tz="UTC") - pd.Timedelta(days=14)).timestamp()))

    calls: List[tuple] = []

    def _mock_download_bars(
        ticker: str,
        rf_by_month: Dict[str, float],
        min_days: int = 30,
        period1: int = 0,
        now_utc=None,
    ):
        calls.append((ticker, min_days, period1))
        if ticker == "XYZ":
            overlap = [(ticker, d, 100.0, 100.0, 100.005, 0.04) for d in seed_dates[-10:]]
            new_bar = [(ticker, "2026-04-27", 101.0, 101.0, 101.0, 0.04)]
            return overlap + new_bar
        return [(ticker, d, 200.0, 200.0, 200.0, 0.04) for d in seed_dates]

    with (
        patch("ebenezer.market_data.fetch_fred_latest_rf_by_month", side_effect=lambda base, **kw: dict(base)),
        patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_mock_download_bars),
    ):
        res = refresh_all_market_data(db_path=db_path, extra_tickers=["XYZ"], full_refresh=False)

    assert res["updated"] is True
    assert "XYZ" in res["refreshed_tickers"]
    xyz_calls = [c for c in calls if c[0] == "XYZ"]
    assert xyz_calls == [("XYZ", 1, expected_p1)]

    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            "SELECT price_date, adj_close FROM market_prices WHERE ticker = 'XYZ' ORDER BY price_date ASC"
        ).fetchall()
    assert len(rows) == 41
    assert rows[0]["price_date"] == seed_dates[0]
    assert rows[-1]["price_date"] == "2026-04-27"
    assert rows[-1]["adj_close"] == 101.0


def test_delta_overlap_shift_zero_overlap_yield_tol_and_today_bar_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    db_path = tmp_path / "r2_fallback.db"
    init_database(db_path=db_path)

    today_nyse_iso = datetime.now(ET_TZ).date().isoformat()
    seed_dates = pd.date_range("2026-03-02", periods=35, freq="B").strftime("%Y-%m-%d").tolist()
    _seed_ticker_bars(db_path, "SPLIT", seed_dates, adj_close=100.0)
    _seed_ticker_bars(db_path, "NOOVL", seed_dates, adj_close=50.0)
    _seed_ticker_bars(db_path, "^TYX", seed_dates, adj_close=4.50)

    # Also test a ticker whose stored max_date == today_nyse_iso and ONLY today's provisional bar differs
    prov_dates = seed_dates[:-1] + [today_nyse_iso]
    _seed_ticker_bars(db_path, "PROVIS", prov_dates, adj_close=80.0)

    full_seed_dates = pd.date_range("2026-02-02", periods=40, freq="B").strftime("%Y-%m-%d").tolist()
    calls: List[tuple] = []

    def _mock_download_bars(
        ticker: str,
        rf_by_month: Dict[str, float],
        min_days: int = 30,
        period1: int = 0,
        now_utc=None,
    ):
        calls.append((ticker, min_days, period1))
        if period1 > 0:
            if ticker == "SPLIT":
                # 2-for-1 split shifts historical adj_close from 100.0 -> 50.0
                return [(ticker, d, 50.0, 50.0, 50.0, 0.04) for d in seed_dates[-5:]]
            if ticker == "NOOVL":
                # 0 overlapping prior days strictly < seed_dates[-1]
                return [(ticker, "2026-04-20", 51.0, 51.0, 51.0, 0.04)]
            if ticker == "^TYX":
                # 0.004 <= 0.005 yield tolerance -> passes delta without full refresh
                return [(ticker, d, 4.504, 4.504, 4.504, 0.04) for d in seed_dates[-5:]]
            if ticker == "PROVIS":
                # Prior bars match 80.0, only today's bar changed to 83.5 -> no false fallback
                bars = [(ticker, d, 80.0, 80.0, 80.0, 0.04) for d in prov_dates[-5:-1]]
                bars.append((ticker, today_nyse_iso, 80.0, 83.5, 83.5, 0.04))
                return bars
        if ticker == "SPLIT":
            return [(ticker, d, 50.0, 50.0, 50.0, 0.04) for d in full_seed_dates]
        return [(ticker, d, 60.0, 60.0, 60.0, 0.04) for d in full_seed_dates]

    with (
        patch("ebenezer.market_data.fetch_fred_latest_rf_by_month", side_effect=lambda base, **kw: dict(base)),
        patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_mock_download_bars),
    ):
        res = refresh_all_market_data(
            db_path=db_path,
            extra_tickers=["SPLIT", "NOOVL", "^TYX", "PROVIS"],
            full_refresh=False,
        )

    assert res["updated"] is True
    split_calls = [c for c in calls if c[0] == "SPLIT"]
    noovl_calls = [c for c in calls if c[0] == "NOOVL"]
    tyx_calls = [c for c in calls if c[0] == "^TYX"]
    provis_calls = [c for c in calls if c[0] == "PROVIS"]

    # SPLIT and NOOVL fell back to period1=0, min_days=30
    assert len(split_calls) == 2 and split_calls[1] == ("SPLIT", 30, 0)
    assert len(noovl_calls) == 2 and noovl_calls[1] == ("NOOVL", 30, 0)
    # ^TYX and PROVIS stayed on 1-call delta path
    assert len(tyx_calls) == 1 and tyx_calls[0][1] == 1
    assert len(provis_calls) == 1 and provis_calls[0][1] == 1

    with get_db_connection(db_path=db_path, write=False) as conn:
        split_vals = {r["adj_close"] for r in conn.execute("SELECT adj_close FROM market_prices WHERE ticker = 'SPLIT'").fetchall()}
        assert split_vals == {50.0}
        provis_today = conn.execute(
            "SELECT adj_close FROM market_prices WHERE ticker = 'PROVIS' AND price_date = ?",
            (today_nyse_iso,),
        ).fetchone()
        assert provis_today is not None and provis_today["adj_close"] == 83.5


def test_online_failure_preserves_existing_sqlite_and_api_refresh_full_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    db_path = tmp_path / "r2_preserve.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    init_database(db_path=db_path)

    # Seed SPY with 35 custom rows; leave QQQ unseeded (0 rows)
    seed_dates = pd.date_range("2026-03-02", periods=35, freq="B").strftime("%Y-%m-%d").tolist()
    _seed_ticker_bars(db_path, "SPY", seed_dates, adj_close=999.0)

    seen_calls: List[tuple] = []

    def _mock_download_bars(
        ticker: str,
        rf_by_month: Dict[str, float],
        min_days: int = 30,
        period1: int = 0,
        now_utc=None,
    ):
        seen_calls.append((ticker, min_days, period1))
        if ticker == "SPY":
            raise RuntimeError("Simulated Yahoo outage")
        return [(ticker, d, 100.0, 100.0, 100.0, 0.04) for d in seed_dates]

    with (
        patch("ebenezer.market_data.fetch_fred_latest_rf_by_month", side_effect=lambda base, **kw: dict(base)),
        patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_mock_download_bars),
    ):
        res = refresh_all_market_data(db_path=db_path)

    assert "SPY" in res["failed_tickers"]
    # QQQ had 0 stored rows -> fell back to bundled_tickers cleanly
    assert "QQQ" in res["refreshed_tickers"]

    with get_db_connection(db_path=db_path, write=False) as conn:
        spy_rows = conn.execute("SELECT adj_close FROM market_prices WHERE ticker = 'SPY'").fetchall()
        assert len(spy_rows) == 35
        assert all(r["adj_close"] == 999.0 for r in spy_rows)

    # POST /api/market-data/refresh passes full_refresh=True and advances last_market_poll_at
    seen_calls.clear()
    _set_last_market_poll_at(db_path, "2020-01-01T00:00:00+00:00")
    client = TestClient(app)
    with (
        patch("ebenezer.market_data.fetch_fred_latest_rf_by_month", side_effect=lambda base, **kw: dict(base)),
        patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_mock_download_bars),
    ):
        resp = client.post("/api/market-data/refresh")
    assert resp.status_code == 200
    body = resp.json()
    assert body["refreshed"] is True
    assert body["rate_limited"] is False
    assert body["last_market_poll_at"] != "2020-01-01T00:00:00+00:00"
    spy_api_calls = [c for c in seen_calls if c[0] == "SPY"]
    assert spy_api_calls == [("SPY", 30, 0)]


def test_needed_tickers_completeness_across_all_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    db_path = tmp_path / "r2_tickers.db"
    meta_path = tmp_path / "ticker_metadata.json"
    init_database(db_path=db_path)

    seed_dates = pd.date_range("2026-03-02", periods=35, freq="B").strftime("%Y-%m-%d").tolist()
    custom_syms = ["ACTIVE1", "SUP1", "PRI1", "PDEF1", "SEC1", "SDEF1", "SAV1", "SAVDEF1", "TRK1"]
    for sym in custom_syms:
        _seed_ticker_bars(db_path, sym, seed_dates, adj_close=100.0)

    acct = create_account("Brokerage", "taxable", owner="person_1", db_path=db_path)
    create_transaction(
        acct["id"],
        "2026-01-10",
        tx_type="buy",
        ticker="ACTIVE1",
        shares_delta=10.0,
        price_per_share=100.0,
        amount=-1000.0,
        db_path=db_path,
    )
    sup_tx = create_transaction(
        acct["id"],
        "2026-01-11",
        tx_type="buy",
        ticker="SUP1",
        shares_delta=5.0,
        price_per_share=100.0,
        amount=-500.0,
        db_path=db_path,
    )
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute("UPDATE transactions SET reconcile_status = 'superseded' WHERE id = ?", (sup_tx["id"],))
        conn.execute("DELETE FROM market_prices WHERE ticker = 'SUP1'")
    for syn_sym in ("MD_FAKE", "921937835"):
        create_transaction(
            acct["id"],
            "2026-01-12",
            tx_type="buy",
            ticker=syn_sym,
            shares_delta=1.0,
            price_per_share=10.0,
            amount=-10.0,
            db_path=db_path,
        )

    sec_port = create_portfolio("Growth Alt", db_path=db_path)
    replace_portfolio_sleeves(
        [{"ticker": "PRI1", "target_weight_pct": 100.0, "trend_rule": "SMA", "defensive_ticker": "PDEF1"}],
        portfolio_id="primary",
        db_path=db_path,
    )
    replace_portfolio_sleeves(
        [{"ticker": "SEC1", "target_weight_pct": 100.0, "trend_rule": "MMA", "defensive_ticker": "SDEF1"}],
        portfolio_id=sec_port["id"],
        db_path=db_path,
    )
    create_saved_strategy(
        "Saved Strategy",
        [{"ticker": "SAV1", "target_weight_pct": 100.0, "trend_rule": "SMA", "defensive_ticker": "SAVDEF1"}],
        db_path=db_path,
    )
    update_user_profile({"tracked_market_tickers": "TRK1"}, db_path=db_path)

    with get_db_connection(db_path=db_path, write=False) as conn:
        collected = collect_needed_market_tickers(conn, extra_tickers=["MD_FAKE", "921937835"])

    expected_present = {"ACTIVE1", "PRI1", "PDEF1", "SEC1", "SDEF1", "SAV1", "SAVDEF1", "TRK1"} | set(CORE_BENCHMARK_TICKERS)
    assert expected_present.issubset(collected)
    assert "SUP1" not in collected
    assert "MD_FAKE" not in collected
    assert "921937835" not in collected

    # Verify ensure_market_data_seeded, refresh_all_market_data, and ticker_metadata share the exact set
    ref_res = refresh_all_market_data(db_path=db_path)
    assert expected_present.issubset(set(ref_res["tickers"]))
    assert "SUP1" not in ref_res["tickers"]

    seed_res = ensure_market_data_seeded(db_path=db_path)
    assert "SUP1" not in seed_res["tickers"]

    meta = generate_or_refresh_ticker_metadata(db_path=db_path, metadata_path=meta_path)
    assert expected_present.issubset(set(meta.keys()))
    assert "SUP1" not in meta
    assert "MD_FAKE" not in meta
    assert "921937835" not in meta


# ---------------------------------------------------------------------------
# R3: Jittered Monotonic Inter-Ticker Pacing
# ---------------------------------------------------------------------------
def test_yahoo_inter_ticker_pacing_delays_sequential_live_calls_only(monkeypatch: pytest.MonkeyPatch):
    assert YAHOO_INTER_TICKER_DELAY_S == 0.15
    assert YAHOO_INTER_TICKER_JITTER_S == 0.10
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")

    fake_session = MagicMock()
    fake_session.get.return_value = _make_chart_response(status_code=200)
    sleep_calls: List[float] = []
    fake_clock = [1000.0]

    def _fake_sleep(sec: float) -> None:
        val = float(sec)
        sleep_calls.append(val)
        fake_clock[0] += val

    with (
        patch("ebenezer.market_data._get_yahoo_session", return_value=fake_session),
        patch("ebenezer.market_data.time.monotonic", side_effect=lambda: fake_clock[0]),
        patch("ebenezer.market_data.time.sleep", side_effect=_fake_sleep),
    ):
        # 1st call has 0ms wait
        df1 = download_ticker_data("SPY", min_days=1)
        assert not df1.empty
        assert sleep_calls == []

        # 2nd and 3rd calls are paced by [DELAY, DELAY + JITTER]
        download_ticker_data("QQQ", min_days=1)
        download_ticker_data("VTI", min_days=1)

    assert len(sleep_calls) == 2
    for waited in sleep_calls:
        assert YAHOO_INTER_TICKER_DELAY_S <= waited <= YAHOO_INTER_TICKER_DELAY_S + YAHOO_INTER_TICKER_JITTER_S

    # Concurrent threads reserve non-overlapping monotonic timestamps
    reset_yahoo_rate_limit_state()
    reserved: List[float] = []
    lock = threading.Lock()
    orig_pace = md_mod._pace_yahoo_request

    def _capture_pace():
        orig_pace()
        with lock:
            if md_mod._YAHOO_LAST_REQUEST_MONOTONIC is not None:
                reserved.append(md_mod._YAHOO_LAST_REQUEST_MONOTONIC)

    with (
        patch("ebenezer.market_data._get_yahoo_session", return_value=fake_session),
        patch("ebenezer.market_data.time.sleep"),
        patch("ebenezer.market_data._pace_yahoo_request", side_effect=_capture_pace),
    ):
        threads = [threading.Thread(target=download_ticker_data, args=(sym,), kwargs={"min_days": 1}) for sym in ("DIA", "IWN", "TLT")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert len(reserved) == 3
    sorted_res = sorted(reserved)
    assert sorted_res[1] - sorted_res[0] >= YAHOO_INTER_TICKER_DELAY_S - 1e-6
    assert sorted_res[2] - sorted_res[1] >= YAHOO_INTER_TICKER_DELAY_S - 1e-6


# ---------------------------------------------------------------------------
# R4: Immediate HTTP 429 Circuit Breaker & Cooldown Guards
# ---------------------------------------------------------------------------
def test_http_429_trips_circuit_breaker_without_retry_and_respects_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert YAHOO_RATE_LIMIT_COOLDOWN_S == 900.0
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setattr(md_mod, "YAHOO_INTER_TICKER_DELAY_S", 0.0)
    monkeypatch.setattr(md_mod, "YAHOO_INTER_TICKER_JITTER_S", 0.0)

    fake_session = MagicMock()
    fake_session.get.return_value = _make_chart_response(status_code=429, headers={"Retry-After": "120"})

    with patch("ebenezer.market_data._get_yahoo_session", return_value=fake_session) as mock_get_sess:
        with pytest.raises(YahooRateLimitError):
            download_ticker_data("SPY", min_days=1)

    # Failed immediately on 1st attempt without retrying 4x, and reset session
    assert fake_session.get.call_count == 1
    assert any(call.kwargs.get("reset") is True for call in mock_get_sess.call_args_list)
    assert is_yahoo_rate_limited() is True

    # Subsequent calls raise YahooRateLimitError with zero network traffic
    with patch("ebenezer.market_data._get_yahoo_session") as mock_sess_blocked:
        with pytest.raises(YahooRateLimitError):
            download_ticker_data("QQQ", min_days=1)
    mock_sess_blocked.assert_not_called()

    # Retry-After clamping [60, 3600] and non-numeric fallback to 900.0
    assert md_mod._parse_retry_after_seconds(_make_chart_response(429, {"Retry-After": "5"})) == 60.0
    assert md_mod._parse_retry_after_seconds(_make_chart_response(429, {"retry-after": "99999"})) == 3600.0
    assert md_mod._parse_retry_after_seconds(_make_chart_response(429, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})) == 900.0

    # GET /api/market-feed/eod surfaces HTTP 429 on unbundled ticker during cooldown
    db_path = tmp_path / "r4_api_eod.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    init_database(db_path=db_path)
    client = TestClient(app)
    resp = client.get("/api/market-feed/eod?tickers=UNBUNDLED429")
    assert resp.status_code == 429


def test_rate_limit_cooldown_preserves_data_and_poll_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setattr(md_mod, "YAHOO_INTER_TICKER_DELAY_S", 0.0)
    monkeypatch.setattr(md_mod, "YAHOO_INTER_TICKER_JITTER_S", 0.0)

    db_path = tmp_path / "r4_cooldown.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    init_database(db_path=db_path)

    bundled_spy = load_offline_eod_fixture()["tickers"]["SPY"]
    seed_dates = sorted(
        {
            str(bundled_spy[0][0]),
            *pd.date_range("2026-03-02", periods=35, freq="B").strftime("%Y-%m-%d").tolist(),
            str(bundled_spy[-1][0]),
        }
    )
    _seed_ticker_bars(db_path, "SPY", seed_dates, adj_close=555.0)
    old_poll_ts = "2020-01-01T00:00:00+00:00"
    _set_last_market_poll_at(db_path, old_poll_ts)

    # 1. Activate cooldown -> fetch_fred_latest_rf_by_month skips ^IRX with 0 network calls
    md_mod._trip_yahoo_rate_limit(900.0)
    orig_fred_cache = md_mod._FRED_CACHE
    try:
        md_mod._FRED_CACHE = None
        with patch("ebenezer.market_data._fetch_yahoo_irx_rf_by_month") as mock_irx:
            rf = fetch_fred_latest_rf_by_month({"2026-01": 0.04})
        assert rf == {"2026-01": 0.04}
        mock_irx.assert_not_called()
    finally:
        md_mod._FRED_CACHE = orig_fred_cache

    # 2. refresh_all_market_data returns rate_limited=True, zero network calls, preserves SQLite
    with patch("ebenezer.market_data.download_ticker_data") as mock_dl:
        ref = refresh_all_market_data(db_path=db_path)
    assert ref["rate_limited"] is True
    assert ref["updated"] is False
    assert ref["refreshed_tickers"] == []
    mock_dl.assert_not_called()

    # 3. trigger_market_poll does NOT advance last_market_poll_at when 0 tickers refreshed due to 429
    poll_res = trigger_market_poll(db_path=db_path)
    assert poll_res["rate_limited"] is True
    assert get_system_state(db_path=db_path)["last_market_poll_at"] == old_poll_ts

    # 4. ensure_market_data_seeded preserves existing tickers without crashing startup
    seed_res = ensure_market_data_seeded(db_path=db_path, extra_tickers=["UNBUNDLED_XYZ"])
    assert seed_res["rate_limited"] is True
    with get_db_connection(db_path=db_path, write=False) as conn:
        spy_vals = {r["adj_close"] for r in conn.execute("SELECT adj_close FROM market_prices WHERE ticker = 'SPY'").fetchall()}
        assert spy_vals == {555.0}

    # 5. POST /api/market-data/refresh returns refreshed=False, rate_limited=True, preserves timestamp
    client = TestClient(app)
    api_resp = client.post("/api/market-data/refresh")
    assert api_resp.status_code == 200
    api_body = api_resp.json()
    assert api_body["refreshed"] is False
    assert api_body["rate_limited"] is True
    assert api_body["last_market_poll_at"] == old_poll_ts

    # 6. If 1st ticker succeeds and 2nd trips 429 mid-refresh, 1st ticker saves and timestamp advances
    reset_yahoo_rate_limit_state()
    _seed_ticker_bars(db_path, "AAANEW", seed_dates, adj_close=10.0)
    update_user_profile({"tracked_market_tickers": "AAANEW, SPY"}, db_path=db_path)
    with (
        patch("ebenezer.market_data.fetch_fred_latest_rf_by_month", side_effect=lambda base, **kw: dict(base)),
        patch(
            "ebenezer.market_data.download_yahoo_eod_bars",
            side_effect=lambda ticker, rf, min_days=30, period1=0, now_utc=None: (
                [(ticker, d, 25.0, 25.0, 25.0, 0.04) for d in seed_dates]
                if ticker == "AAANEW"
                else (_ for _ in ()).throw(YahooRateLimitError("429 mid-batch"))
            ),
        ),
    ):
        partial_poll = trigger_market_poll(db_path=db_path)
    assert partial_poll["rate_limited"] is True
    assert "AAANEW" in partial_poll["refreshed_tickers"]
    assert get_system_state(db_path=db_path)["last_market_poll_at"] != old_poll_ts


# ---------------------------------------------------------------------------
# R5: Pre-2000 Empirical TB3MS Yields, period1=0 Default & One-Time Backfill
# ---------------------------------------------------------------------------
def test_pre2000_tb3ms_rf_rate_resolution_and_period1_zero_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    tb3ms = get_historical_tb3ms_rf_by_month()
    assert "1934-01" in tb3ms
    assert tb3ms["1981-05"] == pytest.approx(0.163, abs=1e-6)
    assert tb3ms["1987-10"] == pytest.approx(0.0613, abs=1e-6)
    assert tb3ms["1997-06"] == pytest.approx(0.0493, abs=1e-6)
    assert tb3ms["1999-12"] == pytest.approx(0.052, abs=1e-6)

    bundle = load_offline_eod_fixture()
    rf_map = bundle["rf_by_month"]
    # 1980s/1990s dates resolve authentic TB3MS yields rather than 2026 fallback_rf (0.0394)
    assert lookup_rf_rate("1981-05-18", rf_map, 0.0394) == pytest.approx(0.163, abs=1e-6)
    assert lookup_rf_rate("1987-10-19", rf_map, 0.0394) == pytest.approx(0.0613, abs=1e-6)
    assert lookup_rf_rate("1997-06-15", rf_map, 0.0394) == pytest.approx(0.0493, abs=1e-6)
    assert lookup_rf_rate("1999-12-31", rf_map, 0.0394) == pytest.approx(0.052, abs=1e-6)

    # Even when a caller passes a 2000-01+-only dict, pre-2000 dates still resolve TB3MS rather than fallback_rf
    post_2000_only = {"2000-01": 0.0555, "2026-01": 0.0360}
    assert lookup_rf_rate("1994-11-10", post_2000_only, 0.0360) == pytest.approx(0.0529, abs=1e-6)
    # While 2000-01+ bundled/live overrides take precedence over TB3MS baseline
    assert lookup_rf_rate("2000-01-15", post_2000_only, 0.0360) == pytest.approx(0.0555, abs=1e-6)

    # Verify download_yahoo_eod_bars defaults to period1=0 and assigns pre-2000 TB3MS rf_rate
    captured_p1: List[int] = []

    def _fake_dl_df(ticker: str, min_days: int = 0, period1: int = 0) -> pd.DataFrame:
        captured_p1.append(period1)
        return pd.DataFrame(
            {
                md_mod.ColumnNames.DATE: pd.to_datetime(["1987-10-19", "1997-06-16"]),
                md_mod.ColumnNames.OPEN: [28.0, 88.0],
                md_mod.ColumnNames.HIGH: [29.0, 89.0],
                md_mod.ColumnNames.LOW: [22.0, 87.0],
                md_mod.ColumnNames.CLOSE: [22.5, 88.5],
                md_mod.ColumnNames.ADJ_CLOSE: [11.25, 62.0],
                md_mod.ColumnNames.ADJ_OPEN: [14.0, 61.65],
                md_mod.ColumnNames.ADJ_LOW: [11.0, 60.95],
                md_mod.ColumnNames.ADJ_HIGH: [14.5, 62.35],
            }
        )

    with patch("ebenezer.market_data.download_ticker_data", side_effect=_fake_dl_df):
        bars = download_yahoo_eod_bars("SPY", rf_map, min_days=2)

    assert captured_p1 == [0]
    assert bars[0][1] == "1987-10-19" and bars[0][5] == pytest.approx(0.0613, abs=1e-5)
    assert bars[1][1] == "1997-06-16" and bars[1][5] == pytest.approx(0.0493, abs=1e-5)


def test_backfill_historical_register_prices_endpoint_delisted_caching_and_429_partial_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "r5_backfill.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    init_database(db_path=db_path)

    # Seed SPY starting at 2000-01-03 (>= 30 rows, mimicking bundled seed) + pre-inception spot on CPQ & INTC
    spy_post2000 = pd.date_range("2000-01-03", periods=40, freq="B").strftime("%Y-%m-%d").tolist()
    _seed_ticker_bars(db_path, "SPY", spy_post2000, adj_close=100.0)
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate) VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("CPQ", "1998-06-30", 28.5, 28.5, 28.5, 0.0498),
                ("INTC", "1979-12-31", 1.25, 1.25, 1.25, 0.1204),
            ],
        )

    acct = create_account("Legacy Brokerage", "taxable", owner="joint", db_path=db_path)
    # SPY held in 1997 (earlier than 2000-01-03 seeded bars)
    create_transaction(
        acct["id"],
        "1997-06-16",
        tx_type="buy",
        ticker="SPY",
        shares_delta=50.0,
        price_per_share=88.5,
        amount=-4425.0,
        db_path=db_path,
    )
    # Delisted CPQ bought in 1998 and sold in 2001
    create_transaction(
        acct["id"],
        "1998-03-10",
        tx_type="buy",
        ticker="CPQ",
        shares_delta=100.0,
        price_per_share=26.0,
        amount=-2600.0,
        db_path=db_path,
    )
    create_transaction(
        acct["id"],
        "2001-09-04",
        tx_type="sell",
        ticker="CPQ",
        shares_delta=-100.0,
        price_per_share=12.0,
        amount=1200.0,
        db_path=db_path,
    )
    # INTC (< 30 rows, with pre-1980 archive spot on 1979-12-31)
    create_transaction(
        acct["id"],
        "1996-04-15",
        tx_type="buy",
        ticker="INTC",
        shares_delta=40.0,
        price_per_share=16.5,
        amount=-660.0,
        db_path=db_path,
    )
    # ZZZRATE will hit HTTP 429 on first run
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate) VALUES ('ZZZRATE', '1999-05-03', 20.0, 20.0, 20.0, 0.045)"
        )
    create_transaction(
        acct["id"],
        "1999-05-03",
        tx_type="buy",
        ticker="ZZZRATE",
        shares_delta=10.0,
        price_per_share=20.0,
        amount=-200.0,
        db_path=db_path,
    )
    # Private MD_* synthetic identifier must never trigger Yahoo requests
    create_transaction(
        acct["id"],
        "1999-01-15",
        tx_type="shares_in",
        ticker="MD_401K_POOL",
        shares_delta=25.0,
        price_per_share=10.0,
        db_path=db_path,
    )

    client = TestClient(app)

    # 1. Offline mode rejects historical backfill with HTTP 400
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    disabled_resp = client.post("/api/market-data/backfill-historical")
    assert disabled_resp.status_code == 400
    assert "offline" in disabled_resp.json()["detail"].lower()

    # 2. Switch to online mode; run backfill where CPQ -> 404 ValueError, INTC & SPY -> succeed, ZZZRATE -> HTTP 429
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    seen_backfill_calls: List[tuple] = []

    def _mock_backfill_dl(ticker: str, rf_by_month: Dict[str, float], min_days: int = 1, period1: int = 0, now_utc=None):
        seen_backfill_calls.append((ticker, min_days, period1))
        if ticker == "CPQ":
            raise ValueError("Ticker 'CPQ' not found on Yahoo Finance (HTTP 404).")
        if ticker == "INTC":
            return [
                ("INTC", "1980-03-17", 0.32, 10.5, 0.32, 0.152),
                ("INTC", "1996-04-15", 8.10, 16.5, 8.10, 0.0495),
            ]
        if ticker == "SPY":
            return [
                ("SPY", "1993-01-29", 24.6, 43.94, 24.6, 0.03),
                ("SPY", "1997-06-16", 61.6, 88.5, 62.0, 0.0493),
            ] + [("SPY", d, 100.0, 100.0, 100.0, 0.055) for d in spy_post2000]
        if ticker == "ZZZRATE":
            raise YahooRateLimitError("HTTP 429 on ZZZRATE")
        raise AssertionError(f"Unexpected ticker requested: {ticker}")

    rev_before = get_system_state(db_path=db_path)["state_revision"]
    with patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_mock_backfill_dl):
        r1 = client.post("/api/market-data/backfill-historical")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["backfilled_tickers"] == ["INTC", "SPY"]
    assert b1["unavailable_tickers"] == ["CPQ"]
    assert b1["remaining_tickers"] == ["ZZZRATE"]
    assert b1["rate_limited"] is True
    assert b1["state_revision"] > rev_before
    assert all(c[1] == 1 and c[2] == 0 for c in seen_backfill_calls)
    assert all(c[0] != "MD_401K_POOL" for c in seen_backfill_calls)

    # Verify CPQ spot row AND INTC pre-inception 1979-12-31 spot row survived untouched!
    with get_db_connection(db_path=db_path, write=False) as conn:
        cpq_spot = conn.execute(
            "SELECT close_price FROM market_prices WHERE ticker = 'CPQ' AND price_date = '1998-06-30'"
        ).fetchone()
        assert cpq_spot is not None and cpq_spot["close_price"] == pytest.approx(28.5)
        intc_pre_ipo = conn.execute(
            "SELECT close_price FROM market_prices WHERE ticker = 'INTC' AND price_date = '1979-12-31'"
        ).fetchone()
        assert intc_pre_ipo is not None and intc_pre_ipo["close_price"] == pytest.approx(1.25)

    # 3. Second run after cooldown clears: CPQ, INTC, SPY are skipped; only ZZZRATE is queried!
    reset_yahoo_rate_limit_state()
    seen_backfill_calls.clear()

    def _mock_backfill_dl_pass2(
        ticker: str,
        rf_by_month: Dict[str, float],
        min_days: int = 1,
        period1: int = 0,
        now_utc=None,
    ):
        seen_backfill_calls.append((ticker, min_days, period1))
        return [("ZZZRATE", "1999-05-03", 20.0, 20.0, 20.0, 0.045)]

    with patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_mock_backfill_dl_pass2):
        b2 = backfill_historical_register_prices(db_path=db_path)
    assert seen_backfill_calls == [("ZZZRATE", 1, 0)]
    assert b2["backfilled_tickers"] == ["ZZZRATE"]
    assert b2["skipped_already_checked"] == ["CPQ", "INTC", "SPY"]
    assert b2["remaining_tickers"] == []
    assert b2["rate_limited"] is False


# ---------------------------------------------------------------------------
# R6: Live Intraday Quotes, Dedicated SQLite Tables, Session Lifecycle & Scheduler
# ---------------------------------------------------------------------------
def test_intraday_schema_migration_backup_isolation_and_patch_rollback(tmp_path: Path):
    import contextlib
    import json
    import sqlite3

    from ebenezer.database import (
        export_backup_dict,
        get_user_profile,
        import_backup_dict,
    )

    # 1. Fresh 0.10.0 database seeds intraday_quotes, intraday_session_bars, intraday_poll_interval == '1h', and user_timezone == 'America/New_York'
    pretag_db = tmp_path / "fresh_0100.db"
    init_database(db_path=pretag_db)
    with get_db_connection(db_path=pretag_db, write=False) as conn:
        tables = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "intraday_quotes" in tables
        assert "intraday_session_bars" in tables
    assert get_user_profile(db_path=pretag_db)["intraday_poll_interval"] == "1h"
    assert get_user_profile(db_path=pretag_db)["user_timezone"] == "America/New_York"

    # 3. 0.10.2 -> 0.10.0 patch_rollback guard creates ZERO .bak.* files
    rollback_db = tmp_path / "rollback_0102.db"
    init_database(db_path=rollback_db)
    with contextlib.closing(sqlite3.connect(str(rollback_db))) as raw:
        raw.execute("UPDATE system_state SET app_version = '0.10.2' WHERE id = 1")
        raw.commit()
    with patch("ebenezer.db.connection.APP_VERSION", "0.10.0"):
        init_database(db_path=rollback_db)
    assert list(tmp_path.glob("rollback_0102.db.bak.*")) == []

    # 4. export_backup_dict excludes intraday tables while preserving intraday_poll_interval, and 0.7.0 backups default to '1h'
    update_user_profile({"intraday_poll_interval": "15m"}, db_path=pretag_db)
    with get_db_connection(db_path=pretag_db, write=True) as conn:
        conn.execute(
            """
            INSERT INTO intraday_quotes (
                ticker, session_date, open_price, last_price, prev_close,
                session_start_ts, session_end_ts, quote_ts, fetched_at
            ) VALUES ('SPY', '2026-11-30', 601.0, 603.5, 600.0, 1000, 2000, 1500, '2026-11-30T16:00:00Z')
            """
        )
    exported = export_backup_dict(db_path=pretag_db)
    assert "intraday_quotes" not in exported["tables"]
    assert "intraday_session_bars" not in exported["tables"]
    assert exported["tables"]["user_profile"][0]["intraday_poll_interval"] == "15m"

    legacy_payload = json.loads(json.dumps(exported))
    legacy_payload["app_version"] = "0.7.0"
    legacy_payload["tables"]["user_profile"][0].pop("intraday_poll_interval", None)
    restored_db = tmp_path / "restored_from_070.db"
    import_backup_dict(legacy_payload, db_path=restored_db)
    assert get_user_profile(db_path=restored_db)["intraday_poll_interval"] == "1h"


def test_yahoo_5d_5m_parser_cboe_bounds_and_previous_close_accuracy():
    from ebenezer.market_data import parse_yahoo_5d_5m_chart_payload

    # 1. NYSE regular session (09:30–16:00 ET) uses meta.previousClose (495.0), NEVER 5-day chartPreviousClose (480.0)
    reg_open_ts = int(datetime(2026, 11, 30, 9, 30, tzinfo=ET_TZ).timestamp())
    reg_close_ts = int(datetime(2026, 11, 30, 16, 0, tzinfo=ET_TZ).timestamp())
    mid_ts = reg_open_ts + int(0.25 * (reg_close_ts - reg_open_ts))
    quote_ts = reg_open_ts + int(0.50 * (reg_close_ts - reg_open_ts))
    spy_payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "regularMarketPrice": 502.5,
                        "regularMarketTime": quote_ts,
                        "previousClose": 495.0,
                        "chartPreviousClose": 480.0,
                        "currentTradingPeriod": {
                            "regular": {"start": reg_open_ts, "end": reg_close_ts}
                        },
                    },
                    "timestamp": [mid_ts],
                    "indicators": {
                        "quote": [{"open": [498.0], "close": [500.0]}]
                    },
                }
            ]
        }
    }
    parsed_spy = parse_yahoo_5d_5m_chart_payload("SPY", spy_payload)
    spy_quote = parsed_spy.quotes_by_date["2026-11-30"]
    assert spy_quote["prev_close"] == pytest.approx(495.0)
    assert spy_quote["open_price"] == pytest.approx(498.0)
    assert spy_quote["last_price"] == pytest.approx(502.5)
    spy_bars = parsed_spy.bars_by_date["2026-11-30"]
    # Prepended (reg_start, 0.0, 498.0), mid bar (mid_ts, 0.25, 500.0), anchored final (quote_ts, 0.50, 502.5)
    assert [round(b[1], 4) for b in spy_bars] == [0.0, 0.25, 0.5]
    assert spy_bars[-1][2] == pytest.approx(502.5)

    # 2. CBOE yield index (^TNX, 08:20–15:00 ET regular session) scales x_frac over [08:20, 15:00]
    cboe_open_ts = int(datetime(2026, 11, 30, 8, 20, tzinfo=ET_TZ).timestamp())
    cboe_close_ts = int(datetime(2026, 11, 30, 15, 0, tzinfo=ET_TZ).timestamp())
    cboe_half_ts = cboe_open_ts + (cboe_close_ts - cboe_open_ts) // 2
    tnx_payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "regularMarketPrice": 4.24,
                        "regularMarketTime": cboe_half_ts,
                        "previousClose": 4.18,
                        "chartPreviousClose": 4.05,
                        "currentTradingPeriod": {
                            "regular": {"start": cboe_open_ts, "end": cboe_close_ts}
                        },
                    },
                    "timestamp": [cboe_open_ts, cboe_half_ts],
                    "indicators": {
                        "quote": [{"open": [4.20, 4.22], "close": [4.20, 4.23]}]
                    },
                }
            ]
        }
    }
    parsed_tnx = parse_yahoo_5d_5m_chart_payload("^TNX", tnx_payload)
    assert parsed_tnx.quotes_by_date["2026-11-30"]["prev_close"] == pytest.approx(4.18)
    tnx_bars = parsed_tnx.bars_by_date["2026-11-30"]
    assert tnx_bars[0][1] == pytest.approx(0.0)
    assert tnx_bars[-1][1] == pytest.approx(0.5)
    assert tnx_bars[-1][2] == pytest.approx(4.24)


def test_intraday_session_lifecycle_zero_extra_call_refresh_reconcile_isolation_and_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from ebenezer.database import (
        compute_account_ledgers,
        compute_portfolio_buckets,
        get_market_strip_quotes,
        preview_account_reconcile,
    )
    from ebenezer.market_data import (
        compute_market_price_freshness,
        upsert_intraday_session_data,
    )

    db_path = tmp_path / "intraday_lifecycle.db"
    snap_path = tmp_path / "intraday_snap.json"
    init_database(db_path=db_path)
    ensure_market_data_seeded(db_path=db_path)

    # Seed settled EOD through Friday 2026-11-27 (Black Friday early close) and Wednesday 2026-11-25
    with get_db_connection(db_path=db_path, write=True) as conn:
        syms = [
            str(r["ticker"]).upper()
            for r in conn.execute("SELECT DISTINCT ticker FROM market_prices").fetchall()
        ]
        for sym in syms:
            conn.executemany(
                "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES (?, ?, 100.0, 100.0, 100.0, 0.04, 'eod')",
                [(sym, "2026-11-25"), (sym, "2026-11-27")],
            )
        conn.executemany(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES (?, ?, ?, ?, ?, 0.04, 'eod')",
            [
                ("SPY", "2026-11-25", 595.0, 595.0, 595.0),
                ("SPY", "2026-11-27", 598.0, 600.0, 600.0),
                ("VTI", "2026-11-25", 290.0, 290.0, 290.0),
                ("VTI", "2026-11-27", 294.0, 295.0, 295.0),
            ],
        )

    brok = create_account("Taxable Brokerage", "taxable", db_path=db_path)
    create_transaction(brok["id"], "2026-11-20", tx_type="opening_cash", amount=50000.0, db_path=db_path)
    create_transaction(
        brok["id"],
        "2026-11-24",
        tx_type="buy",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=280.0,
        db_path=db_path,
    )

    # 1. Black Friday 13:05 ET settling window vs Monday 09:35 ET opening bell (unrefreshed -> prior_close)
    t_bf_1305 = datetime(2026, 11, 27, 13, 5, tzinfo=ET_TZ).astimezone(timezone.utc)
    f_bf_settle = compute_market_price_freshness(db_path=db_path, now_utc=t_bf_1305)
    # On 2026-11-27 13:05 ET, market_prices already has 2026-11-27 EOD above, and active_display_session_iso is 2026-11-27
    assert f_bf_settle["active_session_date"] == "2026-11-27"

    t_mon_0935 = datetime(2026, 11, 30, 9, 35, tzinfo=ET_TZ).astimezone(timezone.utc)
    f_unrefr = compute_market_price_freshness(db_path=db_path, now_utc=t_mon_0935)
    assert f_unrefr["status_state"] == "prior_close"
    assert f_unrefr["status_badge_label"] == "Prior close"
    strip_unrefr = get_market_strip_quotes("SPY", db_path=db_path, now_utc=t_mon_0935)[0]
    assert strip_unrefr["change_dollars"] is None
    assert strip_unrefr["sparkline_closes"] == []
    assert strip_unrefr["sparkline_source"] == "none"

    # 2. Zero-extra-HTTP-call refresh_all_market_data at Monday 12:45 ET captures active-session quote into intraday_quotes
    #    while keeping SQLite market_prices strictly <= 2026-11-27 (0 rows for 2026-11-30!)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    t_mon_1245 = datetime(2026, 11, 30, 12, 45, tzinfo=ET_TZ).astimezone(timezone.utc)
    mon_open_ts = int(datetime(2026, 11, 30, 9, 30, tzinfo=ET_TZ).timestamp())
    mon_close_ts = int(datetime(2026, 11, 30, 16, 0, tzinfo=ET_TZ).timestamp())
    mon_1245_ts = int(t_mon_1245.timestamp())

    from urllib.parse import unquote

    http_urls: List[str] = []

    def _mock_yahoo_get(url: str, timeout=None, **kwargs):
        http_urls.append(url)
        sym = unquote(url.split("?", 1)[0].rsplit("/", 1)[-1]).upper()
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {}
        if "interval=5m" in url:
            px = 606.0 if sym == "SPY" else 101.0
            prev = 600.0 if sym == "SPY" else 100.0
            resp.json.return_value = {
                "chart": {
                    "result": [
                        {
                            "meta": {
                                "regularMarketPrice": px,
                                "regularMarketTime": mon_1245_ts,
                                "previousClose": prev,
                                "chartPreviousClose": prev - 10.0,
                                "currentTradingPeriod": {
                                    "regular": {"start": mon_open_ts, "end": mon_close_ts}
                                },
                            },
                            "timestamp": [mon_open_ts, mon_1245_ts],
                            "indicators": {
                                "quote": [{"open": [prev + 1.0, px - 0.5], "close": [prev + 1.0, px]}]
                            },
                        }
                    ]
                }
            }
            return resp
        # 1d chart includes settled 2026-11-27 AND active unsettled 2026-11-30 bar + meta
        ts_nov27 = int(datetime(2026, 11, 27, 13, 0, tzinfo=ET_TZ).timestamp())
        if sym == "VTI":
            closes = [295.0, 301.0]
            opens = [294.0, 297.0]
            prev_c = 295.0
            reg_px = 301.0
        elif sym == "SPY":
            closes = [600.0, 606.0]
            opens = [598.0, 601.0]
            prev_c = 600.0
            reg_px = 606.0
        else:
            closes = [100.0, 102.0]
            opens = [100.0, 101.0]
            prev_c = 100.0
            reg_px = 102.0
        resp.json.return_value = {
            "chart": {
                "result": [
                    {
                        "meta": {
                            "longName": f"{sym} Fund",
                            "regularMarketPrice": reg_px,
                            "regularMarketTime": mon_1245_ts,
                            "previousClose": prev_c,
                            "currentTradingPeriod": {
                                "regular": {"start": mon_open_ts, "end": mon_close_ts}
                            },
                        },
                        "timestamp": [ts_nov27, mon_1245_ts],
                        "indicators": {
                            "quote": [{"open": opens, "high": closes, "low": opens, "close": closes}],
                            "adjclose": [{"adjclose": closes}],
                        },
                    }
                ]
            }
        }
        return resp

    mock_session = MagicMock()
    mock_session.get.side_effect = _mock_yahoo_get
    with (
        patch.object(md_mod, "_pace_yahoo_request", side_effect=lambda: None),
        patch.object(md_mod, "fetch_fred_latest_rf_by_month", side_effect=lambda base, **_kw: dict(base)),
        patch.object(md_mod, "_get_yahoo_session", return_value=mock_session),
    ):
        refresh_all_market_data(db_path=db_path, now_utc=t_mon_1245)

    # Held ticker VTI NEVER needed a 5m call — its intraday quote came with 0 extra HTTP calls from the 1d response!
    assert not any("/VTI?" in u and "interval=5m" in u for u in http_urls)

    with get_db_connection(db_path=db_path, write=False) as conn:
        mp_today = conn.execute(
            "SELECT COUNT(*) AS cnt FROM market_prices WHERE price_date = '2026-11-30'"
        ).fetchone()["cnt"]
        iq_vti = conn.execute(
            "SELECT open_price, last_price, prev_close FROM intraday_quotes WHERE ticker = 'VTI' AND session_date = '2026-11-30'"
        ).fetchone()
    assert mp_today == 0
    assert iq_vti is not None
    assert iq_vti["last_price"] == pytest.approx(301.0)
    assert iq_vti["prev_close"] == pytest.approx(295.0)

    # Holdings mark-to-market & Market Strip reflect 12:45 ET intraday quotes
    ledgers_live = compute_account_ledgers(db_path=db_path, now_utc=t_mon_1245)
    vti_pos = next(p for p in ledgers_live["positions"] if p["ticker"] == "VTI")
    assert vti_pos["price_source"] == "intraday_live"
    assert vti_pos["live_price"] == pytest.approx(301.0)
    assert vti_pos["day_change_dollars"] == pytest.approx(10.0 * (301.0 - 295.0))
    buckets_live = compute_portfolio_buckets(db_path=db_path, now_utc=t_mon_1245)
    assert buckets_live["today_change_dollars"] == pytest.approx(60.0)

    spy_strip_live = get_market_strip_quotes("SPY", db_path=db_path, now_utc=t_mon_1245)[0]
    assert spy_strip_live["sparkline_source"] == "intraday_5m"
    assert spy_strip_live["change_dollars"] == pytest.approx(6.0)
    assert spy_strip_live["sparkline_x_fracs"][0] == pytest.approx(0.0)
    assert 0.45 < spy_strip_live["sparkline_x_fracs"][-1] < 0.55

    # Reconcile preview strictly uses settled market_prices (295.0 on 2026-11-27), NEVER intraday_quotes (301.0)!
    rec_prev = preview_account_reconcile(brok["id"], as_of_date="2026-11-30", db_path=db_path)
    rec_vti = next(p for p in rec_prev["positions"] if p["ticker"] == "VTI")
    assert rec_vti["latest_price"] == pytest.approx(295.0)
    assert rec_vti["latest_price_date"] == "2026-11-27"

    # 3. At 16:05 ET settling -> "Current" / "Session close · 2026-11-30 · EOD through 2026-11-27"
    t_mon_1605 = datetime(2026, 11, 30, 16, 5, tzinfo=ET_TZ).astimezone(timezone.utc)
    f_1605 = compute_market_price_freshness(db_path=db_path, now_utc=t_mon_1605)
    assert f_1605["status_badge_label"] == "Current"
    assert f_1605["prices_through_label"] == "Session close · 2026-11-30 · EOD through 2026-11-27"

    # At 16:25 ET without 2026-11-30 EOD -> transitions to stale (1 trading day behind)
    t_mon_1625 = datetime(2026, 11, 30, 16, 25, tzinfo=ET_TZ).astimezone(timezone.utc)
    f_1625 = compute_market_price_freshness(db_path=db_path, now_utc=t_mon_1625)
    assert f_1625["is_stale"] is True
    assert f_1625["trading_days_behind"] == 1

    # 4. Scheduler open-hours cadence enforcement: Manual vs 1h vs 15m (without projection_polled!)
    upsert_intraday_session_data(
        quotes=[
            {
                "ticker": "SPY",
                "session_date": "2026-11-20",
                "open_price": 590.0,
                "last_price": 591.0,
                "prev_close": 589.0,
                "session_start_ts": 100,
                "session_end_ts": 200,
                "quote_ts": 150,
            }
        ],
        bars_by_ticker_date={},
        db_path=db_path,
        now_utc=t_mon_1245,
    )
    with get_db_connection(db_path=db_path, write=False) as conn:
        # 2026-11-20 (< 2026-11-30 - 7 days) was pruned automatically
        assert (
            conn.execute("SELECT COUNT(*) AS cnt FROM intraday_quotes WHERE session_date = '2026-11-20'").fetchone()["cnt"]
            == 0
        )

    intraday_fetched_syms: List[str] = []
    tue_open_ts = int(datetime(2026, 12, 1, 9, 30, tzinfo=ET_TZ).timestamp())
    tue_close_ts = int(datetime(2026, 12, 1, 16, 0, tzinfo=ET_TZ).timestamp())

    def _mock_5d_5m(sym: str):
        intraday_fetched_syms.append(sym)
        return md_mod.parse_yahoo_5d_5m_chart_payload(
            sym,
            {
                "chart": {
                    "result": [
                        {
                            "meta": {
                                "regularMarketPrice": 103.5,
                                "regularMarketTime": tue_open_ts + 1800,
                                "previousClose": 102.0,
                                "currentTradingPeriod": {
                                    "regular": {"start": tue_open_ts, "end": tue_close_ts}
                                },
                            },
                            "timestamp": [tue_open_ts, tue_open_ts + 1800],
                            "indicators": {
                                "quote": [{"open": [102.5, 103.0], "close": [102.5, 103.5]}]
                            },
                        }
                    ]
                }
            },
        )

    with get_db_connection(db_path=db_path, write=True) as conn:
        for sym in syms:
            conn.execute(
                "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES (?, '2026-11-30', 102.0, 102.0, 102.0, 0.04, 'eod')",
                (sym,),
            )

    t_tue_1000 = datetime(2026, 12, 1, 10, 0, tzinfo=ET_TZ).astimezone(timezone.utc)
    t_tue_1020 = datetime(2026, 12, 1, 10, 20, tzinfo=ET_TZ).astimezone(timezone.utc)
    t_tue_1105 = datetime(2026, 12, 1, 11, 5, tzinfo=ET_TZ).astimezone(timezone.utc)
    _set_last_market_poll_at(db_path, datetime(2026, 11, 30, 22, 0, tzinfo=timezone.utc).isoformat())

    with patch.object(md_mod, "_fetch_yahoo_5d_5m_sessions", side_effect=_mock_5d_5m):
        update_user_profile(
            {
                "tracked_market_tickers": "SPY",
                "intraday_poll_interval": "Manual",
                "projection_poll_interval": "1h",
            },
            db_path=db_path,
        )
        r_man = evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=t_tue_1000)
        assert r_man["intraday_polled"] is False
        assert len(intraday_fetched_syms) == 0

        update_user_profile({"intraday_poll_interval": "1h", "projection_poll_interval": "Manual"}, db_path=db_path)
        r_1h_first = evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=t_tue_1000)
        assert r_1h_first["intraday_polled"] is True
        assert r_1h_first["projection_polled"] is False
        assert set(intraday_fetched_syms) == {"SPY", "VTI"}

        # 20 minutes later under "1h" -> skipped; under "15m" -> polls!
        intraday_fetched_syms.clear()
        r_1h_skip = evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=t_tue_1020)
        assert r_1h_skip["intraday_polled"] is False
        assert intraday_fetched_syms == []

        update_user_profile({"intraday_poll_interval": "15m"}, db_path=db_path)
        r_15m_due = evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=t_tue_1020)
        assert r_15m_due["intraday_polled"] is True
        assert set(intraday_fetched_syms) == {"SPY", "VTI"}

        intraday_fetched_syms.clear()
        update_user_profile({"intraday_poll_interval": "1h"}, db_path=db_path)
        r_1h_after = evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=t_tue_1105)
        assert r_1h_after["intraday_polled"] is False
        assert intraday_fetched_syms == []

        t_tue_1125 = datetime(2026, 12, 1, 11, 25, tzinfo=ET_TZ).astimezone(timezone.utc)
        r_1h_due = evaluate_and_run_due_polls(db_path=db_path, snapshot_path=snap_path, now_utc=t_tue_1125)
        assert r_1h_due["intraday_polled"] is True
        assert set(intraday_fetched_syms) == {"SPY", "VTI"}



# ---------------------------------------------------------------------------
# Single Yahoo Live-Request Gate (`yahoo_live_requests_allowed`)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "trip_rate_limit, trip_unreachable, expected_allowed",
    [
        (False, False, True),
        (True, False, False),
        (False, True, False),
        (True, True, False),
    ],
    ids=["neither", "rate_limited", "unreachable", "both"],
)
def test_yahoo_live_request_gate_four_states_with_real_breakers(
    trip_rate_limit: bool,
    trip_unreachable: bool,
    expected_allowed: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    if trip_rate_limit:
        md_mod._trip_yahoo_rate_limit(900.0)
    if trip_unreachable:
        md_mod._trip_yahoo_unreachable(60.0)
    assert md_mod.yahoo_live_requests_allowed() is expected_allowed

    session_calls: List[str] = []
    with patch.object(md_mod, "_get_yahoo_session", side_effect=lambda *a, **k: session_calls.append("x")):
        if expected_allowed:
            return
        expected_exc = YahooRateLimitError if trip_rate_limit else ConnectionError
        with pytest.raises(expected_exc):
            download_ticker_data("VTI")
        with pytest.raises(expected_exc):
            md_mod._fetch_yahoo_5d_5m_sessions("VTI")
    assert session_calls == []


def test_scheduler_skips_auto_poll_while_yahoo_unreachable_but_force_still_polls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    db_path = tmp_path / "w2a_sched.db"
    snap_path = tmp_path / "snap.json"
    init_database(db_path=db_path)
    update_user_profile(
        {"market_poll_interval": "Daily", "projection_poll_interval": "With Market Poll"},
        db_path=db_path,
    )
    mon_noon = datetime(2026, 6, 8, 12, 0, tzinfo=ET_TZ)
    _set_last_market_poll_at(db_path, (mon_noon - timedelta(minutes=30)).astimezone(timezone.utc).isoformat())

    md_mod._trip_yahoo_unreachable(60.0)
    assert md_mod.is_yahoo_rate_limited() is False
    with patch("ebenezer.scheduler.trigger_market_poll") as mock_trigger:
        res = evaluate_and_run_due_polls(
            force_market=False,
            db_path=db_path,
            snapshot_path=snap_path,
            now_utc=mon_noon.astimezone(timezone.utc),
        )
    assert res["market_polled"] is False
    assert res["intraday_polled"] is False
    mock_trigger.assert_not_called()

    with patch(
        "ebenezer.scheduler.trigger_market_poll",
        return_value={"refreshed_sources": []},
    ) as mock_forced:
        forced = evaluate_and_run_due_polls(
            force_market=True,
            db_path=db_path,
            snapshot_path=snap_path,
            now_utc=mon_noon.astimezone(timezone.utc),
        )
    assert forced["market_polled"] is True
    mock_forced.assert_called_once()


def test_scheduler_skips_intraday_quote_poll_while_yahoo_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    db_path = tmp_path / "w2a_intraday.db"
    snap_path = tmp_path / "snap.json"
    init_database(db_path=db_path)
    update_user_profile(
        {
            "market_poll_interval": "Daily",
            "intraday_poll_interval": "15m",
            "projection_poll_interval": "Daily",
        },
        db_path=db_path,
    )
    # Monday 2026-06-08 11:00 ET: NYSE open, latest settled session is Friday 2026-06-05, so 40
    # stored cold-boot bars through Friday mean no cold boot and no settled poll due, and the
    # intraday branch decides.
    mon_open = datetime(2026, 6, 8, 11, 0, tzinfo=ET_TZ)
    warm_dates = pd.bdate_range(end="2026-06-05", periods=40).strftime("%Y-%m-%d").tolist()
    for sym in md_mod.REQUIRED_COLD_BOOT_EOD_TICKERS:
        _seed_ticker_bars(db_path, sym, warm_dates, adj_close=250.0)
    _set_last_market_poll_at(db_path, (mon_open - timedelta(hours=1)).astimezone(timezone.utc).isoformat())

    def _run(mock_intraday: MagicMock) -> Dict:
        with (
            patch("ebenezer.scheduler.trigger_market_poll") as mock_trigger,
            patch("ebenezer.scheduler.refresh_intraday_quotes", mock_intraday),
        ):
            out = evaluate_and_run_due_polls(
                force_market=False,
                db_path=db_path,
                snapshot_path=snap_path,
                now_utc=mon_open.astimezone(timezone.utc),
            )
        mock_trigger.assert_not_called()
        return out

    open_gate_mock = MagicMock(return_value={"updated": False})
    _run(open_gate_mock)
    open_gate_mock.assert_called_once()

    md_mod._trip_yahoo_unreachable(60.0)
    closed_gate_mock = MagicMock(return_value={"updated": False})
    res = _run(closed_gate_mock)
    assert res["intraday_polled"] is False
    closed_gate_mock.assert_not_called()


def test_intraday_sparklines_and_warmup_make_zero_requests_while_yahoo_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "0")
    db_path = tmp_path / "w2a_spark.db"
    init_database(db_path=db_path)
    now_open = datetime(2026, 6, 8, 11, 0, tzinfo=ET_TZ).astimezone(timezone.utc)

    md_mod._trip_yahoo_unreachable(60.0)
    with patch.object(md_mod, "_fetch_yahoo_5d_5m_sessions") as mock_5m:
        out = md_mod.fetch_intraday_session_sparklines(
            [("VTI", "2026-06-08")],
            db_path=db_path,
            now_utc=now_open,
            allow_network=True,
        )
        warmed = md_mod.schedule_intraday_session_warmup(
            [("VTI", "2026-06-08")],
            db_path=db_path,
            now_utc=now_open,
        )
    assert out == {}
    assert warmed is False
    mock_5m.assert_not_called()
    with md_mod._INTRADAY_SESSION_LOCK:
        assert ("VTI", "2026-06-08") not in md_mod._INTRADAY_SESSION_CACHE


def test_intraday_5m_dns_gaierror_trips_yahoo_unreachable_and_200_clears_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies Roadmap Section 4 follow-up #1:
      - `socket.gaierror` on both `_fetch_yahoo_5d_5m_sessions` attempts trips `_trip_yahoo_unreachable()`,
        closing `yahoo_live_requests_allowed()`.
      - Any subsequent successful HTTP `< 500` (`!= 429`) response calls `_clear_yahoo_unreachable()`.
    """
    import socket

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    md_mod.reset_yahoo_rate_limit_state()
    assert md_mod.yahoo_live_requests_allowed() is True

    fail_session = MagicMock()
    fail_session.get.side_effect = socket.gaierror(8, "nodename nor servname provided")

    with (
        patch.object(md_mod, "_pace_yahoo_request"),
        patch.object(md_mod, "_get_yahoo_session", return_value=fail_session),
    ):
        with pytest.raises(socket.gaierror):
            md_mod._fetch_yahoo_5d_5m_sessions("SPY")

    assert fail_session.get.call_count == 2
    assert md_mod.is_yahoo_unreachable() is True
    assert md_mod.yahoo_live_requests_allowed() is False

    # Re-open gate by advancing past cooldown, then verify a 404 (< 500, != 429) clears unreachable state
    md_mod.reset_yahoo_rate_limit_state()
    ok_resp = MagicMock()
    ok_resp.status_code = 404
    ok_session = MagicMock()
    ok_session.get.return_value = ok_resp

    with (
        patch.object(md_mod, "_pace_yahoo_request"),
        patch.object(md_mod, "_get_yahoo_session", return_value=ok_session),
        patch.object(md_mod, "_clear_yahoo_unreachable", wraps=md_mod._clear_yahoo_unreachable) as spy_clear,
    ):
        sessions = md_mod._fetch_yahoo_5d_5m_sessions("SPY")

    assert len(sessions) == 0
    assert spy_clear.call_count == 1
    assert md_mod.is_yahoo_unreachable() is False
    assert md_mod.yahoo_live_requests_allowed() is True


def test_simplefin_only_poll_preserves_last_market_poll_at_so_yahoo_eod_runs_when_gate_reopens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies Roadmap Section 4 follow-up #3:
      - When `yahoo_live_requests_allowed()` is closed and SimpleFIN succeeds alone (`not market_data_due`),
        `system_state.last_market_poll_at` is NOT stamped (while `state_revision` still advances).
      - On the next scheduler tick after the Yahoo gate reopens, `_has_daily_update_time_arrived` still sees
        today's Yahoo EOD poll as due and runs `trigger_market_poll`.
    """
    from ebenezer.scheduler import reset_simplefin_poll_state
    from ebenezer.secrets_store import resolve_datafile_slug_for_db_path, set_simplefin_access_url

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    db_path = tmp_path / "sfin_isolated_eod.db"
    snap_path = tmp_path / "snap_sfin.json"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)
    reset_simplefin_poll_state()
    md_mod.reset_yahoo_rate_limit_state()

    warm_dates = pd.bdate_range(end="2026-12-07", periods=40).strftime("%Y-%m-%d").tolist()
    for sym in md_mod.REQUIRED_COLD_BOOT_EOD_TICKERS:
        _seed_ticker_bars(db_path, sym, warm_dates, adj_close=4.2 if sym.startswith("^") else 200.0)

    chk = create_account("Family Checking", "checking", db_path=db_path)
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            "UPDATE accounts SET simplefin_account_id = 'sf-iso-1' WHERE id = ?",
            (chk["id"],),
        )
    slug = resolve_datafile_slug_for_db_path(db_path=db_path)
    set_simplefin_access_url(slug, "https://example.invalid/sfin-access")
    update_user_profile(
        {
            "enable_simplefin": True,
            "market_poll_interval": "Daily",
            "daily_update_time": "16:30",
            "user_timezone": "America/New_York",
            "projection_poll_interval": "Manual",
        },
        db_path=db_path,
    )

    prior_poll_iso = datetime(2026, 12, 7, 21, 35, tzinfo=timezone.utc).isoformat()
    _set_last_market_poll_at(db_path, prior_poll_iso)
    rev_before = int(get_system_state(db_path=db_path)["state_revision"])

    t_due = datetime(2026, 12, 8, 16, 35, tzinfo=ET_TZ).astimezone(timezone.utc)
    md_mod._trip_yahoo_unreachable(60.0)

    with (
        patch("ebenezer.scheduler.trigger_market_poll") as mock_mkt,
        patch("ebenezer.scheduler.sync_simplefin_transactions", return_value={"inserted": 0}) as mock_sf,
        patch("ebenezer.scheduler.export_dashboard_snapshot", return_value={}),
    ):
        res_sfin_only = evaluate_and_run_due_polls(
            db_path=db_path,
            snapshot_path=snap_path,
            now_utc=t_due,
        )

    mock_mkt.assert_not_called()
    mock_sf.assert_called_once()
    assert "simplefin" in res_sfin_only["refreshed_sources"]
    state_mid = get_system_state(db_path=db_path)
    assert state_mid["last_market_poll_at"] == prior_poll_iso
    assert int(state_mid["state_revision"]) >= rev_before + 1

    # Gate reopens 65s later -> Yahoo EOD poll MUST still fire for 2026-12-08!
    md_mod.reset_yahoo_rate_limit_state()
    with (
        patch(
            "ebenezer.scheduler.trigger_market_poll",
            return_value={"updated": True, "refreshed_sources": ["yahoo_eod"]},
        ) as mock_mkt_open,
        patch("ebenezer.scheduler.generate_or_refresh_ticker_metadata", return_value={}),
        patch("ebenezer.scheduler.sync_simplefin_transactions") as mock_sf_2,
        patch("ebenezer.scheduler.export_dashboard_snapshot", return_value={}),
    ):
        res_yahoo = evaluate_and_run_due_polls(
            db_path=db_path,
            snapshot_path=snap_path,
            now_utc=t_due + timedelta(seconds=65),
        )

    mock_mkt_open.assert_called_once()
    mock_sf_2.assert_not_called()
    assert "yahoo_eod" in res_yahoo["refreshed_sources"]


def test_fastapi_runtime_config_and_yahoo_network_unreachable_routes(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies FastAPI routes (`GET /api/runtime-config`, `GET /`, `GET /api/tax-assumptions`,
    `POST /api/market-data/backfill-historical`, and `POST /api/market-data/refresh`
    `rate_limited` vs. `network_unreachable` flags).
    """
    from ebenezer.config import APP_VERSION, STATUTORY_TAX_MODEL_YEAR

    with TestClient(app) as client:
        rt = client.get("/api/runtime-config").json()
        assert rt["statutory_tax_model_year"] == STATUTORY_TAX_MODEL_YEAR
        assert rt["app_version"] == APP_VERSION

        html_text = client.get("/").text
        assert f'id="brand-tax-year-subtitle">{STATUTORY_TAX_MODEL_YEAR} Tax Rules</span>' in html_text
        assert f'id="freshness-tax-year">{STATUTORY_TAX_MODEL_YEAR} IRS / SSA / CMS</span>' in html_text

        tax_resp = client.get("/api/tax-assumptions")
        assert tax_resp.status_code == 200
        assert tax_resp.json()["tax_year"] == STATUTORY_TAX_MODEL_YEAR

        acct_resp = client.post(
            "/api/accounts",
            json={"name": "Route Brokerage", "account_type": "taxable", "owner": "person_1"},
        )
        assert acct_resp.status_code in (200, 201)
        acct_id = acct_resp.json()["id"]
        tx_resp = client.post(
            "/api/transactions",
            json={
                "account_id": acct_id,
                "tx_type": "buy",
                "posted_date": "2020-01-15",
                "payee": "Buy ZZZZ",
                "ticker": "ZZZZ",
                "shares_delta": 10.0,
                "price_per_share": 58.0,
                "amount": -580.0,
            },
        )
        assert tx_resp.status_code in (200, 201)
        client.patch("/api/profile", json={"market_poll_interval": "Daily"})

        # DNS / offline error -> network_unreachable=True, rate_limited=False (100% hermetic, zero live sockets)
        md_mod.reset_fred_rf_cache()
        monkeypatch.setattr(md_mod, "YAHOO_RETRY_DELAY_S", 0.0)
        monkeypatch.setattr(md_mod, "YAHOO_INTER_TICKER_DELAY_S", 0.0)
        monkeypatch.setattr(md_mod, "YAHOO_INTER_TICKER_JITTER_S", 0.0)

        class _DnsFailingSession:
            def get(self, *args, **kwargs):
                raise ConnectionError("DNS resolution failed for query2.finance.yahoo.com")

            def close(self) -> None:
                return None

        monkeypatch.setattr(md_mod, "_get_yahoo_session", lambda reset=False: _DnsFailingSession())
        monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
        md_mod.reset_yahoo_rate_limit_state()
        bf_json = client.post("/api/market-data/backfill-historical?retry_unavailable=true").json()
        assert bf_json["rate_limited"] is False
        assert bf_json["network_unreachable"] is True

        md_mod.reset_yahoo_rate_limit_state()
        ref_json = client.post("/api/market-data/refresh").json()
        assert ref_json["rate_limited"] is False
        assert ref_json["network_unreachable"] is True
        md_mod.reset_yahoo_rate_limit_state()

        md_mod.reset_yahoo_rate_limit_state()
        poll_res = trigger_market_poll()
        assert poll_res["rate_limited"] is False
        assert poll_res["network_unreachable"] is True

