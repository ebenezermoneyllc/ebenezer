"""
Comprehensive `v0.6.0` Market-Data Persistence, Zero-Bundled-Prices, Settled-Close (`<= 16:20 ET`),
`0`-EOD Cold-Boot, Register Trade Override, Non-Public `401(k)` CIT, and Stale-Quote Invariant Tests.
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today, get_latest_settled_trading_date

import csv
from datetime import datetime, timezone
import io
from pathlib import Path
import tomllib
from unittest.mock import patch
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from tests.eod_test_fixture import OFFLINE_EOD_FIXTURE_PATH
from ebenezer.config import (
    ColumnNames,
    GUIDE_CORE_ETF_UNIVERSE,
    PRIMARY_PORTFOLIO_ID,
)
from ebenezer.database import (
    BACKUP_EXPORT_TABLES,
    compute_account_ledgers,
    compute_net_worth_history,
    compute_portfolio_buckets,
    create_account,
    create_capex_item,
    create_transaction,
    get_db_connection,
    get_market_strip_quotes,
    init_database,
    replace_portfolio_sleeves,
    update_user_profile,
)
from ebenezer.finance.actual_returns_engine import compute_actual_portfolio_returns
from ebenezer.finance.portfolio_engine import resolve_effective_portfolio_sleeves
from ebenezer.main import app
import ebenezer.market_data as market_data
from ebenezer.snapshot_sync import clear_dashboard_payload_cache

REPO_ROOT = Path(__file__).resolve().parent.parent
ET_TZ = ZoneInfo("America/New_York")


def test_zero_bundled_gz_files_in_production_package_and_backup_tables():
    """Verifies zero `.gz` files ship in `ebenezer/data/` or `pyproject.toml`, and `market_prices` is excluded from backups."""
    data_dir = REPO_ROOT / "ebenezer" / "data"
    assert list(data_dir.rglob("*.gz")) == []
    assert OFFLINE_EOD_FIXTURE_PATH.is_file()
    assert (data_dir / "pre2000_tb3ms_yields.json").is_file()
    assert (data_dir / "sp500_historical_top10_constituents.json").is_file()
    assert len(GUIDE_CORE_ETF_UNIVERSE) == 37

    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = pyproj["tool"]["setuptools"]["package-data"]["ebenezer"]
    assert all(".gz" not in pattern for pattern in pkg_data)
    assert "market_prices" not in BACKUP_EXPORT_TABLES


def test_zero_eod_cold_boot_http_200_and_one_click_initial_sync_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies a brand-new 0-EOD database boots at HTTP 200 with zero synchronous network calls:
      - Overview, Accounts, Settings, and capex_register work 100% on register prices.
      - portfolio_vs_alternatives, lifecycle_telemetry, decumulation_tax_projection, and monte_carlo_cones
        expose requires_initial_eod_sync=True with zero fabricated CAGR/volatility numbers.
      - Triggering `/api/poll/trigger?poll_type=both` populates EOD data and transitions cleanly out of cold boot.
    """
    clear_dashboard_payload_cache()
    cold_dir = tmp_path / "cold_boot_env"
    cold_dir.mkdir(parents=True, exist_ok=True)
    cold_db = cold_dir / "cold.db"
    cold_snap = cold_dir / "snap.json"

    monkeypatch.setenv("EBENEZER_DATA_DIR", str(cold_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(cold_db))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(cold_snap))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    def _forbid_network(*args, **kwargs):
        raise AssertionError(f"Dashboard read path attempted synchronous network call: {args}")

    monkeypatch.setattr(market_data, "download_ticker_data", _forbid_network)

    init_database(db_path=cold_db)
    update_user_profile({"market_poll_interval": "Manual"}, db_path=cold_db)

    today_iso = eastern_today().isoformat()
    cur_yr = eastern_today().year
    chk = create_account("Family Checking", "checking", owner="joint", db_path=cold_db)
    brok = create_account("Taxable Brokerage", "taxable", owner="person_1", db_path=cold_db)
    k401 = create_account("Workplace 401k", "traditional", owner="person_1", is_employer_plan=True, db_path=cold_db)
    card = create_account("Rewards Visa", "credit_card", owner="joint", db_path=cold_db)

    create_transaction(chk["id"], today_iso, tx_type="opening_cash", payee="Opening", amount=25000.0, db_path=cold_db)
    create_transaction(brok["id"], today_iso, tx_type="opening_cash", payee="Funding", amount=10000.0, db_path=cold_db)
    create_transaction(
        brok["id"],
        today_iso,
        tx_type="buy",
        payee="Buy SPY",
        ticker="SPY",
        shares_delta=10.0,
        price_per_share=520.0,
        db_path=cold_db,
    )
    create_transaction(
        k401["id"],
        today_iso,
        tx_type="shares_in",
        payee="401k CIT Contribution",
        ticker="CIT_TR_2055",
        shares_delta=100.0,
        price_per_share=45.0,
        db_path=cold_db,
    )
    create_transaction(card["id"], today_iso, tx_type="cash_out", payee="Groceries", amount=-2000.0, category="groceries", db_path=cold_db)
    create_capex_item(
        name="Planned Roof Replacement",
        origin_type="planned_future",
        cost=-20000.0,
        start_year=cur_yr + 2,
        recurrence_years=20,
        db_path=cold_db,
    )

    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200

        r_dash = client.get("/api/dashboard")
        assert r_dash.status_code == 200
        dash = r_dash.json()

        assert dash["market_price_freshness"]["requires_initial_eod_sync"] is True
        assert dash["plan_assumptions"] is None

        # Overview, Accounts, and CapEx register operate 100% on register balances & trade prices
        nw = dash["widgets"]["net_worth_buckets"]
        assert nw["cash_bal"] == pytest.approx(25000.0)
        assert nw["taxable_bal"] == pytest.approx(10000.0)  # 4800 cash + 10 * 520 SPY
        assert nw["trad_bal"] == pytest.approx(4500.0)      # 100 * 45 CIT_TR_2055
        assert nw["liability_bal"] == pytest.approx(-2000.0)
        assert nw["total_net_worth"] == pytest.approx(37500.0)
        assert nw["today_change_dollars"] is None
        assert len(dash["widgets"]["capex_register"]["items"]) == 1

        # Portfolios & Projections return structured cold-boot payloads with zero fabricated return/vol stats
        pva = dash["widgets"]["portfolio_vs_alternatives"]
        lt = dash["widgets"]["lifecycle_telemetry"]
        dtp = dash["widgets"]["decumulation_tax_projection"]
        mcc = dash["widgets"]["monte_carlo_cones"]
        assert pva["requires_initial_eod_sync"] is True
        assert lt["requires_initial_eod_sync"] is True
        assert dtp["requires_initial_eod_sync"] is True
        assert mcc["requires_initial_eod_sync"] is True
        assert pva["sample_basis_badge"]["historical_cagr_pct"] is None
        assert pva["sample_basis_badge"]["historical_volatility_sigma_pct"] is None
        assert dtp["sample_basis_badge"]["historical_cagr_pct"] is None
        assert len(dash["portfolios_data"]["primary"]["positions"]) == 2
        assert len(nw["positions"]) == 2
        assert "stage_detection" in lt
        assert "liability_summary" in dtp

        # What-If returns clean HTTP 400 while initial EOD sync is pending
        r_wi = client.post("/api/projections/what-if", json={"retirement_age": 62})
        assert r_wi.status_code == 400
        assert "Download closing market prices" in r_wi.json()["detail"]

        # Connect offline EOD fixture and trigger 1-click initial sync
        monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
        monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))
        r_sync = client.post("/api/poll/trigger?poll_type=both")
        assert r_sync.status_code == 200
        assert r_sync.json()["market_polled"] is True

        r_after = client.get("/api/dashboard")
        assert r_after.status_code == 200
        dash_after = r_after.json()
        assert dash_after["market_price_freshness"]["requires_initial_eod_sync"] is False
        assert dash_after["plan_assumptions"] is not None
        assert dash_after["widgets"]["portfolio_vs_alternatives"].get("requires_initial_eod_sync") is not True
        assert dash_after["widgets"]["decumulation_tax_projection"].get("requires_initial_eod_sync") is not True
        assert len(dash_after["widgets"]["decumulation_tax_projection"]["trajectory"]) > 0


def test_intraday_1620_et_settled_close_filter_excludes_midday_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies Yahoo bars and ^IRX monthly yields exclude same-day intraday observations before
    16:20 America/New_York (`15:55 ET`) and include them at/after `16:20 ET`.
    """
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    dates = pd.bdate_range("2026-04-15", "2026-06-08")
    fake_spy_df = pd.DataFrame(
        {
            ColumnNames.DATE: dates,
            ColumnNames.ADJ_OPEN: [500.0 + i for i in range(len(dates))],
            ColumnNames.CLOSE: [501.0 + i for i in range(len(dates))],
            ColumnNames.ADJ_CLOSE: [501.0 + i for i in range(len(dates))],
        }
    )
    fake_irx_df = pd.DataFrame(
        {
            ColumnNames.DATE: pd.to_datetime(["2026-05-29", "2026-06-01"]),
            ColumnNames.ADJ_OPEN: [4.25, 4.80],
            ColumnNames.CLOSE: [4.25, 4.80],
            ColumnNames.ADJ_CLOSE: [4.25, 4.80],
        }
    )

    def _mock_dl(ticker: str, min_days: int = 0, period1: int = 0):
        return fake_irx_df if ticker == "^IRX" else fake_spy_df

    monkeypatch.setattr(market_data, "download_ticker_data", _mock_dl)

    # 1. At 15:55 ET on Monday 2026-06-08 -> settled cutoff is Friday 2026-06-05 (2026-06-08 excluded!)
    pre_close_utc = datetime(2026, 6, 8, 15, 55, tzinfo=ET_TZ).astimezone(timezone.utc)
    bars_pre = market_data.download_yahoo_eod_bars("SPY", {"2026-05": 0.0425}, min_days=30, now_utc=pre_close_utc)
    assert bars_pre[-1][1] == "2026-06-05"
    assert all(b[1] <= "2026-06-05" for b in bars_pre)

    # On Monday 2026-06-01 at 15:55 ET (1st trading day of June), June ^IRX bar is unsettled -> excluded!
    june1_midday_utc = datetime(2026, 6, 1, 15, 55, tzinfo=ET_TZ).astimezone(timezone.utc)
    june1_cutoff_iso = get_latest_settled_trading_date(june1_midday_utc).isoformat()
    assert june1_cutoff_iso == "2026-05-29"
    merged_rf_pre: dict[str, float] = {}
    market_data._fetch_yahoo_irx_rf_by_month(
        merged_rf_pre, "2026-05-01", settled_cutoff_iso=june1_cutoff_iso
    )
    assert "2026-05" in merged_rf_pre
    assert "2026-06" not in merged_rf_pre

    # 2. At 16:20 ET on Monday 2026-06-08 -> settled cutoff advances to 2026-06-08 (included!)
    settled_utc = datetime(2026, 6, 8, 16, 20, tzinfo=ET_TZ).astimezone(timezone.utc)
    bars_post = market_data.download_yahoo_eod_bars("SPY", {"2026-05": 0.0425}, min_days=30, now_utc=settled_utc)
    assert bars_post[-1][1] == "2026-06-08"

    # 3. refresh_all_market_data deletes any stray unsettled intraday 'eod' row > settled_cutoff_iso
    db_file = tmp_path / "stray_intraday.db"
    init_database(db_path=db_file)
    with get_db_connection(db_path=db_file, write=True) as conn:
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('SPY', '2026-06-08', 999.0, 999.0, 999.0, 0.04, 'eod')"
        )
    with patch.object(market_data, "fetch_fred_latest_rf_by_month", side_effect=lambda base, **_kw: dict(base)):
        market_data.refresh_all_market_data(db_path=db_file, now_utc=pre_close_utc)
    with get_db_connection(db_path=db_file, write=False) as conn:
        max_spy_dt = conn.execute(
            "SELECT MAX(price_date) AS m FROM market_prices WHERE ticker = 'SPY' AND source = 'eod'"
        ).fetchone()["m"]
    assert max_spy_dt == "2026-06-05"


def test_stale_quotes_newer_register_trade_override_cit_and_benchmark_slicing(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies:
      1. Stale EOD quotes suppress `day_change_dollars`, `today_change_dollars`, market-strip `change_dollars`,
         and `positions.csv` day-change cells (`""`, never `0.00`).
      2. A register trade on `tx_date > max_eod_date` overrides stale EOD price (`price_source == 'register_trade'`)
         across both `compute_account_ledgers` and `compute_net_worth_history`.
      3. Non-public `401(k)` CIT returning HTTP 404 online commits cleanly, records `'unavailable'`,
         and is filtered out of `resolve_effective_portfolio_sleeves` / `backtestable_tickers`.
      4. `compute_actual_portfolio_returns` slices `as_of_date <= max_eod_date` when omitted.
    """
    today_dt = eastern_today()
    today_iso = today_dt.isoformat()

    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        max_eod_spy = str(
            conn.execute(
                "SELECT MAX(price_date) AS m FROM market_prices WHERE ticker = 'SPY' AND COALESCE(source, 'eod') = 'eod'"
            ).fetchone()["m"]
        )
    assert max_eod_spy == "2026-11-11"
    assert today_iso > max_eod_spy

    brok = create_account("Taxable", "taxable", owner="person_1", db_path=empty_db_path)
    k401 = create_account("Employer 401k", "traditional", owner="person_1", is_employer_plan=True, db_path=empty_db_path)
    create_transaction(brok["id"], "2026-10-01", tx_type="opening_cash", payee="Seed", amount=50000.0, db_path=empty_db_path)
    create_transaction(
        brok["id"],
        "2026-10-15",
        tx_type="buy",
        payee="Initial SPY Buy",
        ticker="SPY",
        shares_delta=10.0,
        price_per_share=500.0,
        db_path=empty_db_path,
    )

    # 1. Stale SPY quote (2026-11-11 < expected settled date) -> day_change_dollars & today_change_dollars are None
    stale_ledgers = compute_account_ledgers(db_path=empty_db_path)
    spy_stale_pos = next(p for p in stale_ledgers["positions"] if p["ticker"] == "SPY")
    assert spy_stale_pos["price_source"] == "eod"
    assert spy_stale_pos["price_as_of_date"] == "2026-11-11"
    assert spy_stale_pos["day_change_dollars"] is None
    assert spy_stale_pos["day_change_pct"] is None

    stale_buckets = compute_portfolio_buckets(db_path=empty_db_path)
    assert stale_buckets["today_change_dollars"] is None
    assert stale_buckets["today_change_pct"] is None

    strip_stale = get_market_strip_quotes("SPY", db_path=empty_db_path)
    assert strip_stale[0]["change_dollars"] is None
    assert strip_stale[0]["change_pct"] is None

    # 2. Newer register trade on today_iso (> 2026-11-11) at $640.00 overrides stale 2026-11-11 EOD quote!
    create_transaction(
        brok["id"],
        today_iso,
        tx_type="buy",
        payee="Newer SPY Lot",
        ticker="SPY",
        shares_delta=5.0,
        price_per_share=640.0,
        db_path=empty_db_path,
    )
    override_ledgers = compute_account_ledgers(db_path=empty_db_path)
    spy_ovr_pos = next(p for p in override_ledgers["positions"] if p["ticker"] == "SPY")
    assert spy_ovr_pos["shares"] == pytest.approx(15.0)
    assert spy_ovr_pos["live_price"] == pytest.approx(640.0)
    assert spy_ovr_pos["price_as_of_date"] == today_iso
    assert spy_ovr_pos["price_source"] == "register_trade"
    assert spy_ovr_pos["market_value"] == pytest.approx(15.0 * 640.0)
    assert spy_ovr_pos["day_change_dollars"] is None

    nw_hist = compute_net_worth_history(db_path=empty_db_path)
    ovr_buckets = compute_portfolio_buckets(db_path=empty_db_path)
    assert nw_hist["dates"][-1] == today_iso
    assert nw_hist["taxable_bal"][-1] == pytest.approx(ovr_buckets["taxable_bal"], abs=0.02)

    # 3. Non-public 401(k) CIT online 404 -> commits cleanly, marks 'unavailable', excluded from sleeves
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    cit_yahoo_calls: list[str] = []

    def _mock_404(ticker: str, *args, **kwargs):
        cit_yahoo_calls.append(ticker)
        raise ValueError(f"Ticker '{ticker}' not found on Yahoo Finance (HTTP 404).")

    with (
        patch.object(market_data, "fetch_fred_latest_rf_by_month", side_effect=lambda base, **_kw: dict(base)),
        patch.object(market_data, "download_yahoo_eod_bars", side_effect=_mock_404),
    ):
        create_transaction(
            k401["id"],
            today_iso,
            tx_type="shares_in",
            payee="Vanguard Target 2055 CIT",
            ticker="VANGTR2055",
            shares_delta=200.0,
            price_per_share=50.0,
            db_path=empty_db_path,
        )
        assert cit_yahoo_calls == ["VANGTR2055"]

        # Second trade on same CIT skips Yahoo completely because status == 'unavailable'
        create_transaction(
            k401["id"],
            today_iso,
            tx_type="reinvest_div",
            payee="CIT Dividend Reinvest",
            ticker="VANGTR2055",
            shares_delta=2.0,
            price_per_share=50.0,
            db_path=empty_db_path,
        )
        assert cit_yahoo_calls == ["VANGTR2055"]

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        st_row = conn.execute(
            "SELECT status FROM market_ticker_backfill_status WHERE ticker = 'VANGTR2055'"
        ).fetchone()
    assert st_row is not None and st_row["status"] == "unavailable"

    buckets_with_cit = compute_portfolio_buckets(db_path=empty_db_path)
    assert "SPY" in buckets_with_cit["backtestable_tickers"]
    assert "VANGTR2055" not in buckets_with_cit["backtestable_tickers"]

    # Clear explicit sleeves -> auto-derived sleeves from holdings must include SPY (100%) and exclude VANGTR2055
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute("DELETE FROM portfolio_sleeves WHERE portfolio_id = ?", (PRIMARY_PORTFOLIO_ID,))
    eff_sleeves, is_user_def = resolve_effective_portfolio_sleeves(
        saved_sleeves=[],
        buckets=buckets_with_cit,
        db_path=empty_db_path,
    )
    assert is_user_def is False
    assert [s["ticker"] for s in eff_sleeves] == ["SPY"]
    assert eff_sleeves[0]["target_weight_pct"] == pytest.approx(100.0)
    replace_portfolio_sleeves(
        [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        portfolio_id=PRIMARY_PORTFOLIO_ID,
        db_path=empty_db_path,
    )

    # 4. Benchmark slicing: compute_actual_portfolio_returns caps as_of_date at max_eod_date (2026-11-11)
    actual_ret = compute_actual_portfolio_returns(db_path=empty_db_path, as_of_date=None)
    assert actual_ret["all_accounts"]["has_history"] is True
    assert actual_ret["as_of_date"] == "2026-11-11"

    # 5. positions.csv exports empty string "" (never 0.00) for suppressed stale day_change columns
    with TestClient(app) as client:
        csv_resp = client.get("/api/export/positions.csv")
        assert csv_resp.status_code == 200
        parsed_rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
        assert len(parsed_rows) == 2
        for row in parsed_rows:
            assert row["Day_Change"] == ""
            assert row["Day_Change_Pct"] == ""


def test_custom_defensive_sweep_seeding_cold_boot_gating_and_zirp_yield_index(
    empty_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies RAAP Pass-1 invariants:
      1. `get_valid_eod_tickers_set` accepts `<= 0.0` (`0.0%` ZIRP and negative) settled `'eod'` bars
         on `^`-prefixed yield indices (`^IRX`) while rejecting `<= 0.0` prices on ETFs/stocks.
      2. `PUT /api/portfolio/strategy` and `POST /api/saved-strategies` seed custom `defensive_ticker`
         symbols (e.g., `SHV`, `TFLO`) via `collect_sleeves_required_eod_tickers`.
      3. When `retirement_return_basis` selects a saved strategy referencing an unsynced sweep ticker,
         `GET /` and `GET /api/dashboard` return `HTTP 200` with `requires_initial_eod_sync: True`.
    """
    from ebenezer.finance.portfolio_engine import get_valid_eod_tickers_set

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    init_database(db_path=empty_db_path)

    # 1. ZIRP / negative ^IRX yield bars vs zero-priced ETF
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        for idx in range(35):
            dt_iso = f"2020-03-{(idx % 28) + 1:02d}" if idx < 28 else f"2020-04-{(idx - 27):02d}"
            irx_val = -0.02 if idx % 3 == 0 else 0.0
            conn.execute(
                """
                INSERT OR REPLACE INTO market_prices (
                    ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                ) VALUES ('^IRX', ?, ?, ?, ?, 0.0, 'eod')
                """,
                (dt_iso, irx_val, irx_val, irx_val),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO market_prices (
                    ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                ) VALUES ('ZEROETF', ?, 0.0, 0.0, 0.0, 0.0, 'eod')
                """,
                (dt_iso,),
            )

    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(empty_db_path.parent / "nonexistent_fixture.json.gz"))
    valid_syms = get_valid_eod_tickers_set(db_path=empty_db_path)
    assert "^IRX" in valid_syms
    assert "ZEROETF" not in valid_syms

    # Restore offline test fixture so strategy endpoints can seed SHV & TFLO on demand
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))
    seed_core = ["DIA", "SPY", "QQQ", "AGG", "BND", "BIL", "SHY", "GLD", "^IRX", "^TNX"]
    from ebenezer.market_data import seed_offline_market_data_if_available

    seed_offline_market_data_if_available(db_path=empty_db_path, extra_tickers=seed_core)
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute("DELETE FROM market_prices WHERE ticker IN ('SHV', 'TFLO')")

    with TestClient(app) as client:
        # 2. PUT /api/portfolio/strategy seeds custom defensive_ticker SHV on demand
        put_resp = client.put(
            "/api/portfolio/strategy",
            json={
                "sleeves": [
                    {
                        "ticker": "SPY",
                        "target_weight_pct": 100.0,
                        "trend_rule": "sma",
                        "defensive_ticker": "SHV",
                    }
                ]
            },
        )
        assert put_resp.status_code == 200, put_resp.text

        # POST /api/saved-strategies seeds custom defensive_ticker TFLO on demand
        saved_resp = client.post(
            "/api/saved-strategies",
            json={
                "name": "TFLO Trend Retirement",
                "sleeves": [
                    {
                        "ticker": "SPY",
                        "target_weight_pct": 100.0,
                        "trend_rule": "sma",
                        "defensive_ticker": "TFLO",
                    }
                ],
            },
        )
        assert saved_resp.status_code == 200, saved_resp.text
        saved_id = saved_resp.json()["id"]

        # Switch primary portfolio back to Buy & Hold SPY and remove TFLO EOD bars + disable offline fixture
        client.put(
            "/api/portfolio/strategy",
            json={"sleeves": [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}]},
        )
        with get_db_connection(db_path=empty_db_path, write=True) as conn:
            conn.execute("DELETE FROM market_prices WHERE ticker = 'TFLO'")
        monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(empty_db_path.parent / "nonexistent_fixture.json.gz"))
        clear_dashboard_payload_cache()

        # 3. Querying retirement_return_basis=saved:<id> with unsynced TFLO sweep enters calm setup state (HTTP 200)
        dash_override = client.get(f"/api/dashboard?retirement_return_basis=saved:{saved_id}")
        assert dash_override.status_code == 200, dash_override.text
        payload_ov = dash_override.json()
        assert payload_ov["market_price_freshness"]["requires_initial_eod_sync"] is True
        assert payload_ov["plan_assumptions"] is None

        root_resp = client.get("/")
        assert root_resp.status_code == 200

