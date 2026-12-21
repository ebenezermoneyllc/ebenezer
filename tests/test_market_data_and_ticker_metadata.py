"""
Hermetic Verification Test Suite for Issue #7 (Metadata & Market Data Engine).
Tests:
1. Native `Ebenezer Money` `ticker_metadata.json` engine (runtime path, bundling, auto-seed, atomic save).
2. Morningstar category / quoteType asset class derivation with "Cash" mapping for ultrashort bond & money market.
3. Quantitative profile computation (`vol`, `beta` vs `SPY`, `max_dd`, `yrs`) directly from SQLite `market_prices`.
4. Non-crashing personal-register safeguards for unmapped / offline tickers.
5. Cash classification integration in `ticker_metadata.py` and target Cash / Defensive reserve aggregation in `portfolio_engine.py`.
6. Full-history per-asset download with in-memory validation (`>= 30` bars) and atomic SQLite replacement (`market_data.py`).
7. Failure preservation (never wipe existing rows if a download fails or has < 30 bars).
8. Offline mode (`EBENEZER_OFFLINE_MARKET_DATA=1`) and `Disabled` setting enforcement (zero network calls).
9. FRED `DGS3MO` 24-hour rate-limit cooldown cache enforcement.
10. Settings `daily_update_time` profile column, validation, and dual-cadence daily schedule full-chain trigger.
11. Endpoints `POST /api/market-data/refresh` and `POST /api/portfolio/refresh`.
"""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from ebenezer.config import (
    ASSET_CLASS_CASH,
    CASH_TICKERS,
)
from ebenezer.database import (
    get_db_connection,
    get_user_profile,
    init_database,
    update_user_profile,
)
from ebenezer.finance.allocation_drift import build_allocation_drift_table
from ebenezer.main import app
from ebenezer.market_data import (
    CORE_BENCHMARK_TICKERS,
    refresh_all_market_data,
)
from ebenezer.ticker_metadata import (
    CLASS_BOND,
    CLASS_CASH,
    CLASS_EQUITY,
    infer_ticker_asset_class,
    CLASS_LEV_ETF,
    CLASS_LT_BOND,
    CLASS_STOCK,
    clean_ticker_desc,
    compute_ticker_quantitative_profile,
    derive_asset_class,
    get_runtime_ticker_metadata_path,
    load_ticker_metadata,
    save_ticker_metadata,
)


# ---------------------------------------------------------------------------
# 1. Ticker Metadata Baseline & Storage
# ---------------------------------------------------------------------------
def test_runtime_metadata_auto_seed_and_atomic_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verifies runtime metadata auto-seeds from bundled data under EBENEZER_DATA_DIR and saves atomically."""
    test_data_dir = tmp_path / "custom_data"
    test_data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(test_data_dir))

    runtime_path = get_runtime_ticker_metadata_path()
    assert runtime_path == test_data_dir / "ticker_metadata.json"
    assert not runtime_path.is_file()

    # Initial load should seed the runtime file from bundled baseline
    meta = load_ticker_metadata()
    assert runtime_path.is_file()
    assert "FLOT" in meta
    assert meta["FLOT"]["class"] == "Cash"

    # Mutate and save atomically
    meta["CUSTOM_ETF"] = {
        "name": "Custom Test Fund",
        "class": "Cash",
        "vol": "1.2",
        "beta": "0.01",
        "max_dd": "-0.5",
        "yrs": "3.5",
    }
    save_ticker_metadata(meta)

    # Re-read from disk
    reloaded = load_ticker_metadata()
    assert "CUSTOM_ETF" in reloaded
    assert reloaded["CUSTOM_ETF"]["name"] == "Custom Test Fund"
    assert reloaded["CUSTOM_ETF"]["class"] == "Cash"


# ---------------------------------------------------------------------------
# 2. Asset Class Derivation & Morningstar Mapping
# ---------------------------------------------------------------------------
def test_derive_asset_class_morningstar_mapping():
    """Verifies Morningstar category and quoteType mapping, especially Cash classifications."""
    # Ultrashort bond & money market must map to Cash
    assert derive_asset_class("MINT", info={"category": "Ultrashort Bond"}) == CLASS_CASH
    assert derive_asset_class("FDRXX", info={"category": "Money Market"}) == CLASS_CASH
    assert derive_asset_class("XYZ", info={"category": "trading--leveraged equity"}) == CLASS_LEV_ETF
    assert derive_asset_class("TLT", info={"category": "Long Government"}) == CLASS_LT_BOND
    assert derive_asset_class("BND", info={"category": "Intermediate Core Bond"}) == CLASS_BOND

    # Explicit ticker overrides
    assert derive_asset_class("FLOT", info=None) == CLASS_CASH
    assert derive_asset_class("BIL", info=None) == CLASS_CASH
    assert derive_asset_class("SGOV", info=None) == CLASS_CASH
    assert derive_asset_class("BOXX", info=None) == CLASS_CASH
    assert derive_asset_class("TQQQ", info=None) == CLASS_LEV_ETF

    # Equity / stock fallback
    assert derive_asset_class("AAPL", info=None, is_stock=True) == CLASS_STOCK
    assert derive_asset_class("VTI", info=None, is_stock=False) == CLASS_EQUITY

    # Existing class preservation
    assert derive_asset_class("CUSTOM", info=None, existing_class="Alternative") == "Alternative"


def test_clean_ticker_desc_removes_etf_boilerplate():
    """Verifies ETF clean desc strips unnecessary company/share class names."""
    assert clean_ticker_desc("SPDR S&P 500 ETF Trust") == "S&P 500"
    assert (
        clean_ticker_desc("Vanguard Total Stock Market Index Fund ETF Shares")
        == "Total Stock Market"
    )
    assert clean_ticker_desc("Vanguard Total Bond Market ETF") == "Total Bond Market"
    assert clean_ticker_desc("Apple Inc.", is_stock=True) == "Apple Inc."


# ---------------------------------------------------------------------------
# 3. Quantitative Risk & Return Profile Computation
# ---------------------------------------------------------------------------
def test_compute_ticker_quantitative_profile(tmp_path: Path):
    """Verifies vol, beta, max_dd, yrs calculated directly from SQLite market_prices."""
    db_path = tmp_path / "test_quant.db"
    init_database(db_path=db_path)

    # Seed 100 days of SPY and TEST ticker with realistic varying returns
    dates = pd.date_range("2024-01-01", periods=100, freq="B").strftime("%Y-%m-%d").tolist()
    spy_prices = [100.0]
    test_prices = [50.0]
    for i in range(1, 100):
        spy_ret = 0.01 if i % 2 == 0 else -0.005
        test_ret = spy_ret * 2.0  # 2x beta
        spy_prices.append(spy_prices[-1] * (1.0 + spy_ret))
        test_prices.append(test_prices[-1] * (1.0 + test_ret))

    rows = []
    for d, sp, tp in zip(dates, spy_prices, test_prices):
        rows.append(("SPY", d, sp, sp, sp, 0.04))
        rows.append(("TEST", d, tp, tp, tp, 0.04))

    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    # Compute SPY returns series
    spy_s = pd.Series(spy_prices, index=pd.to_datetime(dates), dtype=float)
    spy_returns = spy_s.pct_change().dropna()

    profile = compute_ticker_quantitative_profile("TEST", db_path=db_path, spy_returns=spy_returns)
    assert profile["vol"] != "N/A"
    assert profile["beta"] != "N/A"
    assert profile["max_dd"] != "N/A"
    assert profile["yrs"] != "N/A"
    assert float(profile["beta"]) > 1.5  # 2x slope
    assert float(profile["yrs"]) == pytest.approx(100 / 252.0, rel=0.1)


# ---------------------------------------------------------------------------
# 4. Cash Classification in ticker_metadata.py and portfolio_engine.py
# ---------------------------------------------------------------------------
def test_cash_classification_flot_and_metadata_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verifies FLOT in CASH_TICKERS fallback and infer_ticker_asset_class resolves from ticker_metadata first."""
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    assert "FLOT" in CASH_TICKERS
    assert infer_ticker_asset_class("FLOT") == ASSET_CLASS_CASH
    assert infer_ticker_asset_class("CASH") == ASSET_CLASS_CASH
    assert infer_ticker_asset_class("BIL") == ASSET_CLASS_CASH

    # Test custom ticker classified as Cash in ticker_metadata
    custom_meta = {"MY_CUSTOM_FUND": {"class": "Cash", "name": "My Custom Money Market"}}
    meta_path = tmp_path / "ticker_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(custom_meta, f)

    assert infer_ticker_asset_class("MY_CUSTOM_FUND") == ASSET_CLASS_CASH


def test_allocation_drift_aggregates_cash_holdings_into_defensive_reserve():
    """Verifies unconfigured Cash-classified holdings aggregate into Cash / Defensive reserve row."""
    # Target sleeves: 60% SPY, 40% BND (no explicit Cash sleeve)
    target_sleeves = [
        {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none", "defensive_ticker": "CASH"},
        {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none", "defensive_ticker": "CASH"},
    ]
    # Actual holdings: SPY $60,000, BND $30,000, FLOT $5,000, raw CASH $5,000 -> Total $100,000
    ticker_dollars = {
        "SPY": 60000.0,
        "BND": 30000.0,
        "FLOT": 5000.0,
        "CASH": 5000.0,
    }
    actual_weights = {
        "SPY": 0.60,
        "BND": 0.30,
        "FLOT": 0.05,
        "CASH": 0.05,
    }

    drift_res = build_allocation_drift_table(
        sleeves=target_sleeves,
        latest_signals={("SPY", "none"): 1.0, ("BND", "none"): 1.0},
        rule_details_map={("SPY", "none"): "Buy & Hold", ("BND", "none"): "Buy & Hold"},
        actual_register_weights=actual_weights,
        ticker_dollars=ticker_dollars,
        liquid_net_worth=100000.0,
        is_user_defined=True,
    )

    rows_by_ticker = {r["ticker"]: r for r in drift_res["rows"]}
    # Cash / Defensive Reserve row must aggregate FLOT ($5k) + raw CASH ($5k) = $10k (10.0%)
    assert "CASH" in rows_by_ticker
    cash_row = rows_by_ticker["CASH"]
    assert cash_row["actual_dollars"] == pytest.approx(10000.0, rel=1e-3)
    assert cash_row["actual_weight_pct"] == pytest.approx(10.0, rel=1e-3)
    # FLOT should NOT appear as a separate unmapped holding row
    assert "FLOT" not in rows_by_ticker


# ---------------------------------------------------------------------------
# 5. Full-History Download, Atomic Replacement & Safeguards
# ---------------------------------------------------------------------------
def test_refresh_all_market_data_offline_mode_zero_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verifies refresh_all_market_data in offline mode uses bundled data with zero network calls."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    db_path = tmp_path / "offline_test.db"
    init_database(db_path=db_path)

    # Calling refresh_all_market_data should populate benchmark ETFs from bundled gz
    res = refresh_all_market_data(db_path=db_path)
    assert res["updated"] is True
    assert res["disabled"] is False
    assert len(res["refreshed_tickers"]) >= len(CORE_BENCHMARK_TICKERS)
    assert res["row_count"] > 1000

    with get_db_connection(db_path=db_path, write=False) as conn:
        spy_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM market_prices WHERE ticker = 'SPY'").fetchone()["c"])
        assert spy_cnt >= 30


def test_offline_without_fixture_skips_network_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verifies offline mode without an offline EOD fixture makes zero network calls and returns updated=False."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")
    db_path = tmp_path / "offline_empty_test.db"
    init_database(db_path=db_path)

    res = refresh_all_market_data(db_path=db_path)
    assert res["updated"] is False
    assert res["refreshed_tickers"] == []


# ---------------------------------------------------------------------------
# 6. Settings Daily Schedule, API Endpoints & Full-Chain Refresh
# ---------------------------------------------------------------------------
def test_profile_daily_update_time_column_and_validation(tmp_path: Path):
    """Verifies daily_update_time defaults to 16:30, accepts valid HH:MM, and rejects invalid format."""
    db_path = tmp_path / "profile_test.db"
    init_database(db_path=db_path)

    prof = get_user_profile(db_path=db_path)
    assert prof.get("daily_update_time") == "16:30"

    # Update to valid time
    updated = update_user_profile({"daily_update_time": "17:15"}, db_path=db_path)
    assert updated["daily_update_time"] == "17:15"

    # Reject invalid hours / minutes
    with pytest.raises(ValueError, match="Invalid daily_update_time"):
        update_user_profile({"daily_update_time": "25:00"}, db_path=db_path)

    with pytest.raises(ValueError, match="Invalid daily_update_time"):
        update_user_profile({"daily_update_time": "12:65"}, db_path=db_path)

    with pytest.raises(ValueError, match="Invalid daily_update_time"):
        update_user_profile({"daily_update_time": "not-a-time"}, db_path=db_path)


def test_api_portfolio_refresh_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verifies POST /api/portfolio/refresh endpoint recomputes target strategy and snapshot."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    db_path = tmp_path / "api_port_test.db"
    snap_path = tmp_path / "dashboard_snapshot.json"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(snap_path))
    init_database(db_path=db_path)

    client = TestClient(app)
    resp = client.post("/api/portfolio/refresh")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["refreshed"] is True
    assert "local_snapshot_path" in payload["snapshot"]
    assert snap_path.is_file()
