"""
Hermetic zero-disk-cache unit and boundary tests for `ebenezer.finance.historical_data`
and `ebenezer.market_data.get_historical_tb3ms_rf_by_month`.
"""

import json
from pathlib import Path
import socket
from unittest.mock import patch

from curl_cffi import requests as cffi_requests
import httpx
import numpy as np
import pandas as pd
import pytest

from tests.historical_mock_fixtures import install_mock_historical_upstream
from ebenezer.config import ColumnNames
import ebenezer.finance.historical_data as historical_data
from ebenezer.finance.historical_data import (
    SP500_TOP10_CONSTITUENTS_PATH,
    calculate_historical_asset_metrics,
    clear_historical_memory_cache,
    get_asset_class_annotations,
    is_completed_macro_month,
    load_fred_public_data,
    load_historical_swr_dataset,
    load_nikkei_raw_data,
    load_nikkei_swr_dataset,
    load_shiller_dataset,
    load_sp500_raw_data,
    load_sp500_top10_constituents,
    update_shiller_monthly_dividends,
)
import ebenezer.market_data as market_data
from ebenezer.market_data import PRE2000_TB3MS_JSON_PATH, get_historical_tb3ms_rf_by_month

REPO_ROOT = Path(__file__).resolve().parent.parent


class ProhibitedSocketError(BaseException):
    """BaseException sentinel ensuring network attempts cannot be swallowed by `except Exception`."""


def test_historical_disk_cache_removed_and_pre2000_tb3ms_strictly_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies `ebenezer/data/historical/` and `scripts/update_historical_data.py` do not exist,
    `sp500_historical_top10_constituents.json` loads cleanly, and `pre2000_tb3ms_yields.json`
    contains strictly `1934-01`..`1999-12` observations while rejecting post-1999 rows.
    """
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()
    assert not (REPO_ROOT / "scripts" / "update_historical_data.py").exists()
    assert SP500_TOP10_CONSTITUENTS_PATH.is_file()
    assert PRE2000_TB3MS_JSON_PATH.is_file()

    top10 = load_sp500_top10_constituents()
    for snap_yr in ("2005", "2010", "2015", "2020"):
        assert snap_yr in top10["snapshots"]
        assert len(top10["snapshots"][snap_yr]["constituents"]) == 10

    raw_tb3 = json.loads(PRE2000_TB3MS_JSON_PATH.read_text(encoding="utf-8"))
    assert len(raw_tb3) == 792
    yms = [str(row["date"])[:7] for row in raw_tb3]
    assert yms[0] == "1934-01"
    assert yms[-1] == "1999-12"
    assert all("1934-01" <= ym <= "1999-12" for ym in yms)

    monkeypatch.setattr(market_data, "_HISTORICAL_TB3MS_RF_CACHE", None)
    parsed_rf = get_historical_tb3ms_rf_by_month()
    assert len(parsed_rf) == 792
    assert max(parsed_rf.keys()) == "1999-12"
    assert all(ym <= "1999-12" for ym in parsed_rf)

    # Injecting a post-1999 observation must raise ValueError immediately
    bad_path = tmp_path / "bad_tb3ms.json"
    bad_path.write_text(
        json.dumps([{"date": "1999-12-01", "value": 5.2}, {"date": "2000-01-01", "value": 5.3}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(market_data, "PRE2000_TB3MS_JSON_PATH", bad_path)
    monkeypatch.setattr(market_data, "_HISTORICAL_TB3MS_RF_CACHE", None)
    with pytest.raises(ValueError, match="strictly <= 1999-12"):
        get_historical_tb3ms_rf_by_month()


def test_in_memory_historical_loaders_zero_disk_writes_and_memoization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies all `historical_data.py` loaders run purely in memory with mocked upstream feeds,
    write zero files to disk, memoize within a process, and honor `clear_historical_memory_cache()`.
    """
    stats = install_mock_historical_upstream(monkeypatch)
    before_data_files = sorted(p.relative_to(REPO_ROOT) for p in (REPO_ROOT / "ebenezer" / "data").rglob("*"))

    def _forbid_network(*args, **kwargs):
        raise ProhibitedSocketError(f"Unexpected network access: {args}")

    with (
        patch.object(socket.socket, "connect", side_effect=_forbid_network),
        patch.object(cffi_requests.Session, "request", side_effect=_forbid_network),
        patch.object(httpx.Client, "get", side_effect=_forbid_network),
    ):
        df_monthly, df_daily = load_historical_swr_dataset()
        assert len(df_monthly) > 1000
        assert len(df_daily) > 20000
        assert "ret_bh_factor" in df_monthly.columns
        assert "ret_er_mma_factor" in df_monthly.columns
        assert "ret_treas_5y_duration_factor" in df_monthly.columns
        assert not df_monthly["ret_bh_factor"].isna().any()

        # Second call reuses in-process memory cache with zero additional upstream fetches
        http_count_after_first = len(stats["http_urls"])
        yahoo_count_after_first = len(stats["yahoo_tickers"])
        df_monthly_2, _ = load_historical_swr_dataset()
        assert len(stats["http_urls"]) == http_count_after_first
        assert len(stats["yahoo_tickers"]) == yahoo_count_after_first
        pd.testing.assert_frame_equal(df_monthly, df_monthly_2)

        df_nk_m, df_nk_d = load_nikkei_swr_dataset()
        assert len(df_nk_m) > 600
        assert len(df_nk_d) > 14000
        assert "port_jp_static_treas_5y_factor" in df_nk_m.columns
        assert "port_jp_dynamic_treas_5y_factor" in df_nk_m.columns

        annotations = get_asset_class_annotations()
        for key in ("S&P500", "5YR U.S. Trs", "bond - HQ", "bond - IG", "Mixed (60/40)"):
            assert key in annotations
            ret_pct, vol_pct, _, _ = annotations[key]
            assert 0.0 < ret_pct < 15.0
            assert 1.0 < vol_pct < 25.0

        metrics = calculate_historical_asset_metrics()
        for key in ("sp500", "treas_5y", "classic_6040", "classic_5050", "dynamic_100", "tbills"):
            assert key in metrics
            assert metrics[key]["years"] > 90.0
            assert -0.05 < metrics[key]["cagr"] < 0.15
            assert 0.0 < metrics[key]["vol"] < 0.30
        assert "Multi-Moving Average (MMA)" in metrics["dynamic_100"]["name"]

        for fred_id in ("GS5", "TB3MS", "BAA", "AAA"):
            df_fred = load_fred_public_data(fred_id)
            assert len(df_fred) > 100
            assert list(df_fred.columns) == ["date", "value"]
            assert df_fred["date"].dt.tz is None

        # Clearing the memory cache forces a fresh upstream fetch on the next call
        clear_historical_memory_cache()
        prev_http = len(stats["http_urls"])
        _ = load_fred_public_data("GS5")
        assert len(stats["http_urls"]) == prev_http + 1

    after_data_files = sorted(p.relative_to(REPO_ROOT) for p in (REPO_ROOT / "ebenezer" / "data").rglob("*"))
    assert after_data_files == before_data_files
    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()
    assert list(tmp_path.glob("*.json*")) == []


def test_offline_mode_blocks_unmocked_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies `EBENEZER_OFFLINE_MARKET_DATA=1` raises `ValueError` with zero network calls when unmocked."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    clear_historical_memory_cache()

    with pytest.raises(ValueError, match=r"Offline market mode.*is enabled"):
        load_fred_public_data("GS5")

    with pytest.raises(ValueError, match=r"Offline market mode.*is enabled"):
        load_shiller_dataset()

    with pytest.raises(ValueError, match=r"Offline market mode.*is enabled"):
        load_sp500_raw_data()

    with pytest.raises(ValueError, match=r"Offline market mode.*is enabled"):
        load_nikkei_raw_data()

    with pytest.raises(ValueError, match=r"Offline market mode.*is enabled"):
        update_shiller_monthly_dividends()


def test_online_producers_and_missing_dividend_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies online-mode FRED, Shiller, dividend, S&P 500, and Nikkei loaders write zero disk files and validate dividend months."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    clear_historical_memory_cache()

    def fake_http_get_text(url: str, timeout: float = 25.0) -> str:
        del timeout
        if "id=" in url:
            sid = url.split("id=")[-1].strip()
            return (
                f"observation_date,{sid}\n"
                "1920-01-01,3.5\n"
                "1953-04-01,2.8\n"
                "2023-01-01,4.1\n"
                "2023-02-01,4.2\n"
                "2023-03-01,4.3\n"
            )
        if "s-and-p-500" in url:
            return (
                "Date,SP500,Dividend,Long Interest Rate\n"
                "1920-01-01,10.0,0.50,4.8\n"
                "1953-01-01,26.0,1.40,2.9\n"
                "2023-01-01,4000.0,68.0,3.8\n"
                "2023-02-01,4050.0,69.0,3.9\n"
            )
        raise AssertionError(f"Unexpected URL: {url}")

    requested_tickers: list[tuple[str, int]] = []

    def fake_download_ticker(ticker: str, min_days: int = 0, period1: int = 0) -> pd.DataFrame:
        del min_days
        requested_tickers.append((ticker, period1))
        dates = pd.date_range("2022-01-03", "2023-02-28", freq="B")
        base = np.linspace(100.0, 115.0, len(dates))
        div_factor = np.linspace(1.0, 1.015, len(dates))
        return pd.DataFrame(
            {
                ColumnNames.DATE: dates,
                ColumnNames.OPEN: base,
                ColumnNames.HIGH: base * 1.01,
                ColumnNames.LOW: base * 0.99,
                ColumnNames.CLOSE: base,
                ColumnNames.ADJ_CLOSE: base * div_factor,
                ColumnNames.ADJ_OPEN: base * div_factor,
                ColumnNames.ADJ_LOW: base * div_factor,
                ColumnNames.ADJ_HIGH: base * 1.01 * div_factor,
            }
        )

    monkeypatch.setattr(historical_data, "_http_get_text", fake_http_get_text)
    monkeypatch.setattr(historical_data, "download_ticker_data", fake_download_ticker)

    try:
        df_gs5 = load_fred_public_data("GS5")
        assert len(df_gs5) == 5

        df_sp = load_sp500_raw_data(force_refresh=True)
        assert len(df_sp) > 260
        assert ("^GSPC", -2208988800) in requested_tickers

        df_nk = load_nikkei_raw_data(force_refresh=True)
        assert len(df_nk) > 260
        assert ("^N225", -157766400) in requested_tickers

        divs = update_shiller_monthly_dividends(force_refresh=True)
        assert divs["1920-01"] == pytest.approx(0.05)
        assert "2023-02" in divs

        df_m, _ = load_historical_swr_dataset(use_monthly_dividends=False, force_refresh=True)
        assert len(df_m) >= 2

        with pytest.raises(ValueError, match="Missing dividend data"):
            load_historical_swr_dataset(
                use_monthly_dividends=True,
                monthly_dividends={"2022-01": 0.015},
                force_refresh=True,
            )
    finally:
        clear_historical_memory_cache()

    assert not (REPO_ROOT / "ebenezer" / "data" / "historical").exists()
    assert list(tmp_path.glob("*.json*")) == []


def test_is_completed_macro_month_boundaries() -> None:
    """Verifies exact calendar, CPI release, and month-end trading day cutoffs."""
    max_cpi = pd.Timestamp("2026-08-01")
    fixed_now = pd.Timestamp("2026-10-04 12:00:00")

    assert (
        is_completed_macro_month(
            year=2026,
            month=7,
            max_group_date=pd.Timestamp("2026-07-31"),
            max_cpi_date=max_cpi,
            current_time=fixed_now,
        )
        is True
    )
    assert (
        is_completed_macro_month(
            year=2026,
            month=8,
            max_group_date=pd.Timestamp("2026-08-31"),
            max_cpi_date=max_cpi,
            current_time=fixed_now,
        )
        is True
    )
    assert (
        is_completed_macro_month(
            year=2026,
            month=9,
            max_group_date=pd.Timestamp("2026-09-30"),
            max_cpi_date=max_cpi,
            current_time=fixed_now,
        )
        is False
    )
    assert (
        is_completed_macro_month(
            year=2026,
            month=10,
            max_group_date=pd.Timestamp("2026-10-02"),
            max_cpi_date=pd.Timestamp("2026-10-01"),
            current_time=fixed_now,
        )
        is False
    )
    assert (
        is_completed_macro_month(
            year=2026,
            month=8,
            max_group_date=pd.Timestamp("2026-08-10"),
            max_cpi_date=max_cpi,
            current_time=fixed_now,
        )
        is False
    )

    with pytest.raises(ValueError, match="Invalid FRED series_id"):
        load_fred_public_data("../BAD")


def test_fred_api_key_json_observations_and_key_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies `FRED_API_KEY` routes FRED fetches through `api.stlouisfed.org` and never leaks the key on errors."""
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setenv("FRED_API_KEY", "unit_test_secret_fred_key")
    clear_historical_memory_cache()
    captured: list[tuple[str, dict]] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "observations": [
                    {"date": "2020-01-01", "value": "257.971"},
                    {"date": "2020-02-01", "value": "."},
                    {"date": "2020-03-01", "value": "258.115"},
                ]
            }

    def _fake_get(self, url: str, params: dict | None = None, **kwargs):
        del self, kwargs
        captured.append((url, dict(params or {})))
        return _FakeResp()

    monkeypatch.setattr(httpx.Client, "get", _fake_get)
    df = load_fred_public_data("CPIAUCNS", force_refresh=True)
    assert captured == [
        (
            "https://api.stlouisfed.org/fred/series/observations",
            {"series_id": "CPIAUCNS", "api_key": "unit_test_secret_fred_key", "file_type": "json"},
        )
    ]
    assert len(df) == 2
    assert df["value"].tolist() == pytest.approx([257.971, 258.115])

    def _failing_get(self, url: str, params: dict | None = None, **kwargs):
        del self, kwargs
        req = httpx.Request("GET", url, params=params)
        resp = httpx.Response(400, request=req)
        raise httpx.HTTPStatusError("Bad request with secret", request=req, response=resp)

    monkeypatch.setattr(httpx.Client, "get", _failing_get)
    with pytest.raises(RuntimeError) as exc_info:
        load_fred_public_data("GS5", force_refresh=True)
    assert "unit_test_secret_fred_key" not in str(exc_info.value)
    clear_historical_memory_cache()
