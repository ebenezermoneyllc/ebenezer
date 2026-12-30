"""
Compact deterministic in-memory upstream fixtures for `ebenezer.finance.historical_data`.

Supplies deterministic FRED observation DataFrames, Shiller S&P 500 CSV responses, and Yahoo
daily OHLC DataFrames (`^GSPC`, `^N225`, `SPY`) strictly in memory so offline `pytest`
(`EBENEZER_OFFLINE_MARKET_DATA=1` / zero network / zero disk cache) exercises 100% of
`historical_data.py`, `decumulation_sweeps.py`, and `scripts/guides/*/generate_charts.py`.
"""

from __future__ import annotations

import io
import threading
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import pytest

from ebenezer.config import ColumnNames
import ebenezer.finance.historical_data as historical_data

_FIXTURE_LOCK = threading.Lock()
_CACHED_CSV_TEXT: Dict[str, str] = {}
_CACHED_YAHOO_DFS: Dict[str, pd.DataFrame] = {}


def _format_csv(dates: pd.DatetimeIndex, col_name: str, values: np.ndarray) -> str:
    dt_strs = dates.strftime("%Y-%m-%d")
    lines = [f"observation_date,{col_name}"]
    lines.extend(f"{d},{v:.6f}" for d, v in zip(dt_strs, values))
    return "\n".join(lines) + "\n"


def _build_monthly_macro_bundle() -> None:
    rng_m = np.random.default_rng(20261125)
    dates = pd.date_range("1925-01-01", "2026-10-01", freq="MS")
    yrs = dates.year.to_numpy(dtype=float) + (dates.month.to_numpy(dtype=float) - 1.0) / 12.0
    n = len(dates)

    # Monthly CPI inflation: mild 1925-1965, stagflation wave 1966-1981, disinflation 1982-2020, 2021-2022 bump
    inf_m = np.full(n, 0.022 / 12.0, dtype=float)
    inf_m[(yrs >= 1929.75) & (yrs < 1933.25)] = -0.022 / 12.0
    inf_m[(yrs >= 1966.0) & (yrs < 1973.0)] = 0.042 / 12.0
    inf_m[(yrs >= 1973.0) & (yrs < 1981.5)] = 0.064 / 12.0
    inf_m[(yrs >= 2021.0) & (yrs < 2023.0)] = 0.055 / 12.0
    cpi_vals = 17.5 * np.cumprod(1.0 + inf_m)

    # Short & long Treasury / corporate yields (%) with realistic monthly yield volatility
    wave_81 = 7.4 * np.exp(-0.5 * ((yrs - 1981.5) / 5.2) ** 2)
    zirp_dip = -2.0 * np.exp(-0.5 * ((yrs - 2015.5) / 4.8) ** 2)
    post_22 = 1.6 * (1.0 / (1.0 + np.exp(-(yrs - 2022.5) * 2.0)))
    cycle = 0.55 * np.sin(2.0 * np.pi * (yrs - 1925.0) / 6.5)
    yield_jitter = rng_m.normal(0.0, 0.24, size=n)

    tb3ms = np.clip(2.4 + 0.90 * wave_81 + zirp_dip + post_22 + cycle, 0.08, 15.5)
    tb3ms[(yrs >= 1933.0) & (yrs < 1947.0)] = 0.35
    tb3ms[(yrs >= 2009.0) & (yrs < 2016.0)] = 0.12
    tb3ms[(yrs >= 2020.25) & (yrs < 2022.1)] = 0.09

    gs1 = np.clip(tb3ms + 0.35 + 0.5 * yield_jitter, 0.15, 15.8)
    gs3 = np.clip(tb3ms + 0.70 + 0.7 * yield_jitter, 0.30, 15.9)
    gs5 = np.clip(3.2 + 0.80 * wave_81 + 0.75 * zirp_dip + 1.15 * post_22 + cycle + yield_jitter, 0.55, 15.2)
    gs10 = np.clip(gs5 + 0.35 + 0.15 * np.cos(2.0 * np.pi * (yrs - 1950.0) / 11.0), 0.75, 15.4)
    gs20 = np.clip(gs10 + 0.30 + 0.12 * rng_m.normal(0.0, 1.0, size=n), 1.05, 15.6)
    aaa = np.clip(gs20 + 0.65 + 0.10 * rng_m.normal(0.0, 1.0, size=n), 1.80, 16.4)
    baa = np.clip(aaa + 0.95 + 0.35 * np.exp(-0.5 * ((yrs - 1932.5) / 2.0) ** 2), 2.50, 17.8)

    _CACHED_CSV_TEXT["CPIAUCNS"] = _format_csv(dates, "CPIAUCNS", cpi_vals)

    m13_mask = dates < pd.Timestamp("1940-01-01")
    _CACHED_CSV_TEXT["M1329AUSM193NNBR"] = _format_csv(
        dates[m13_mask], "M1329AUSM193NNBR", tb3ms[m13_mask]
    )

    tb3_mask = dates >= pd.Timestamp("1934-01-01")
    _CACHED_CSV_TEXT["TB3MS"] = _format_csv(dates[tb3_mask], "TB3MS", tb3ms[tb3_mask])

    gs_mask = dates >= pd.Timestamp("1953-04-01")
    for sid, arr in (
        ("GS1", gs1),
        ("GS3", gs3),
        ("GS5", gs5),
        ("GS10", gs10),
        ("GS20", gs20),
    ):
        _CACHED_CSV_TEXT[sid] = _format_csv(dates[gs_mask], sid, arr[gs_mask])

    _CACHED_CSV_TEXT["AAA"] = _format_csv(dates, "AAA", aaa)
    _CACHED_CSV_TEXT["BAA"] = _format_csv(dates, "BAA", baa)

    # Shiller monthly dataset (through 2026-06-01 so SPY supplements 2026-07..2026-10)
    sh_mask = dates <= pd.Timestamp("2026-06-01")
    sh_dates = dates[sh_mask]
    sh_sp = 14.0 * np.exp(np.linspace(0.0, np.log(5500.0 / 14.0), len(sh_dates)))
    sh_div = sh_sp * 0.024
    sh_long = gs10[sh_mask]
    sh_lines = ["Date,SP500,Dividend,Long Interest Rate"]
    for dt_s, sp_v, dv_v, lr_v in zip(sh_dates.strftime("%Y-%m-%d"), sh_sp, sh_div, sh_long):
        sh_lines.append(f"{dt_s},{sp_v:.4f},{dv_v:.4f},{lr_v:.4f}")
    _CACHED_CSV_TEXT["__SHILLER__"] = "\n".join(sh_lines) + "\n"


def _build_daily_tips_bundle() -> None:
    dates = pd.date_range("2003-01-02", "2026-10-15", freq="B")
    yrs = dates.year.to_numpy(dtype=float) + (dates.day_of_year.to_numpy(dtype=float) - 1.0) / 365.25
    n = len(dates)

    # Real 10Y TIPS base: positive 2003-2009 (with late-2008 spike), negative during 2010-08..2022-04 ZIRP, ~2.05% in 2023-2026
    base_10y = np.full(n, 1.85, dtype=float)
    gfc_mask = (dates >= pd.Timestamp("2008-09-15")) & (dates <= pd.Timestamp("2008-12-31"))
    base_10y[gfc_mask] = 2.95
    zirp_mask = (dates >= pd.Timestamp("2010-08-10")) & (dates <= pd.Timestamp("2022-04-29"))
    base_10y[zirp_mask] = -0.45 - 0.45 * np.exp(-0.5 * ((yrs[zirp_mask] - 2021.0) / 1.1) ** 2)
    modern_mask = dates > pd.Timestamp("2022-04-29")
    base_10y[modern_mask] = 2.05 + 0.12 * np.sin(2.0 * np.pi * (yrs[modern_mask] - 2023.0) / 1.5)
    ripple = 0.08 * np.sin(2.0 * np.pi * (yrs - 2003.0) * 3.0)
    base_10y = base_10y + ripple

    for sid, spread in (
        ("DFII5", -0.22),
        ("DFII7", -0.10),
        ("DFII10", 0.00),
        ("DFII20", 0.18),
        ("DFII30", 0.28),
    ):
        _CACHED_CSV_TEXT[sid] = _format_csv(dates, sid, base_10y + spread)

    be5 = 2.20 - 1.35 * gfc_mask.astype(float) + 0.55 * (dates.year == 2022).astype(float) + 0.10 * np.cos(yrs * 2.0)
    be10 = 2.28 - 0.95 * gfc_mask.astype(float) + 0.35 * (dates.year == 2022).astype(float) + 0.08 * np.cos(yrs * 2.0)
    _CACHED_CSV_TEXT["T5YIE"] = _format_csv(dates, "T5YIE", be5)
    _CACHED_CSV_TEXT["T10YIE"] = _format_csv(dates, "T10YIE", be10)


def _make_ohlc_df(dates: pd.DatetimeIndex, close: np.ndarray, adj_factor: np.ndarray | None = None) -> pd.DataFrame:
    px = np.maximum(close, 0.50)
    open_px = np.empty_like(px)
    open_px[0] = px[0] * 0.999
    open_px[1:] = px[:-1] * 1.0002
    high_px = np.maximum(open_px, px) * 1.004
    low_px = np.minimum(open_px, px) * 0.996
    factor = adj_factor if adj_factor is not None else np.ones_like(px)
    return pd.DataFrame(
        {
            ColumnNames.DATE: dates,
            ColumnNames.OPEN: open_px,
            ColumnNames.HIGH: high_px,
            ColumnNames.LOW: low_px,
            ColumnNames.CLOSE: px,
            ColumnNames.ADJ_CLOSE: px * factor,
            ColumnNames.ADJ_OPEN: open_px * factor,
            ColumnNames.ADJ_LOW: low_px * factor,
            ColumnNames.ADJ_HIGH: high_px * factor,
        }
    )


def _build_yahoo_daily_bundle() -> None:
    rng = np.random.default_rng(20261124)

    # 1. S&P 500 (^GSPC) daily history: 1926-01-02..2026-10-30
    sp_dates = pd.date_range("1926-01-02", "2026-10-30", freq="B")
    sp_yrs = sp_dates.year.to_numpy(dtype=float) + (sp_dates.day_of_year.to_numpy(dtype=float) - 1.0) / 365.25
    n_sp = len(sp_dates)
    drift = np.full(n_sp, 0.088 / 252.0, dtype=float)
    # Historical bear & bull eras so 3% SWR survives 100% while 6% SWR fails in stagflation cohorts
    drift[(sp_yrs >= 1929.70) & (sp_yrs < 1932.50)] = -0.32 / 252.0
    drift[(sp_yrs >= 1932.50) & (sp_yrs < 1936.90)] = 0.24 / 252.0
    drift[(sp_yrs >= 1937.20) & (sp_yrs < 1938.30)] = -0.26 / 252.0
    drift[(sp_yrs >= 1966.00) & (sp_yrs < 1968.90)] = 0.03 / 252.0
    drift[(sp_yrs >= 1968.90) & (sp_yrs < 1970.45)] = -0.14 / 252.0
    drift[(sp_yrs >= 1970.45) & (sp_yrs < 1973.00)] = 0.14 / 252.0
    drift[(sp_yrs >= 1973.00) & (sp_yrs < 1974.80)] = -0.22 / 252.0
    drift[(sp_yrs >= 1974.80) & (sp_yrs < 1980.95)] = 0.145 / 252.0
    drift[(sp_yrs >= 1982.60) & (sp_yrs < 1999.95)] = 0.145 / 252.0
    drift[(sp_yrs >= 2000.05) & (sp_yrs < 2002.80)] = -0.19 / 252.0
    drift[(sp_yrs >= 2007.78) & (sp_yrs < 2009.20)] = -0.34 / 252.0
    drift[(sp_yrs >= 2009.20) & (sp_yrs < 2021.95)] = 0.115 / 252.0
    drift[(sp_yrs >= 2022.00) & (sp_yrs < 2022.85)] = -0.18 / 252.0
    drift[sp_yrs >= 2022.85] = 0.125 / 252.0

    sp_ret = drift + rng.normal(0.0, 0.145 / np.sqrt(252.0), size=n_sp)
    sp_ret[0] = 0.0
    sp_close = 12.5 * np.cumprod(1.0 + np.clip(sp_ret, -0.09, 0.09))
    _CACHED_YAHOO_DFS["^GSPC"] = _make_ohlc_df(sp_dates, sp_close)

    # 2. Nikkei 225 (^N225): 1970-01-05..2026-10-30 with Dec 1989 bubble peak, 1990-2009 collapse, 2024+ recovery
    nk_dates = pd.date_range("1970-01-05", "2026-10-30", freq="B")
    nk_yrs = nk_dates.year.to_numpy(dtype=float) + (nk_dates.day_of_year.to_numpy(dtype=float) - 1.0) / 365.25
    knots_x = np.array([1970.0, 1985.0, 1989.99, 1992.6, 2003.3, 2009.2, 2015.5, 2020.0, 2024.2, 2026.9])
    knots_y = np.log(np.array([2200.0, 11800.0, 38915.0, 15500.0, 7900.0, 7200.0, 18500.0, 22500.0, 39800.0, 41200.0]))
    nk_log_base = np.interp(nk_yrs, knots_x, knots_y)
    nk_noise = np.cumsum(rng.normal(0.0, 0.0035, size=len(nk_dates)))
    nk_noise = nk_noise - np.interp(nk_yrs, knots_x, np.interp(knots_x, nk_yrs, nk_noise))
    nk_close = np.exp(nk_log_base + nk_noise)
    # Guarantee strict Dec 1989 pre-2010 peak and post-2024 nominal recovery >= peak_val
    dec_89_idx = int(np.argmin(np.abs(nk_yrs - 1989.98)))
    nk_close[dec_89_idx] = 38950.0
    pre_2010 = nk_dates <= pd.Timestamp("2010-01-01")
    nk_close[pre_2010 & (np.arange(len(nk_dates)) != dec_89_idx)] = np.minimum(
        nk_close[pre_2010 & (np.arange(len(nk_dates)) != dec_89_idx)], 38500.0
    )
    post_2024 = nk_dates >= pd.Timestamp("2024-03-01")
    nk_close[post_2024] = np.maximum(nk_close[post_2024], 39600.0)
    _CACHED_YAHOO_DFS["^N225"] = _make_ohlc_df(nk_dates, nk_close)

    # 3. SPY daily history for trailing 252d dividend yield supplement
    spy_dates = pd.date_range("2024-01-02", "2026-10-30", freq="B")
    spy_close = np.linspace(472.0, 582.0, len(spy_dates))
    spy_div_factor = np.exp(np.linspace(0.0, 0.0135 * (len(spy_dates) / 252.0), len(spy_dates)))
    _CACHED_YAHOO_DFS["SPY"] = _make_ohlc_df(spy_dates, spy_close, adj_factor=spy_div_factor)


def _ensure_mock_bundles_built() -> None:
    with _FIXTURE_LOCK:
        if not _CACHED_CSV_TEXT:
            _build_monthly_macro_bundle()
            _build_daily_tips_bundle()
            _build_yahoo_daily_bundle()


def mock_fetch_fred_observations(
    series_id: str,
    *,
    fred_api_key: Optional[str] = None,
    timeout: float = 25.0,
) -> pd.DataFrame:
    del fred_api_key, timeout
    _ensure_mock_bundles_built()
    sid = str(series_id).strip().upper()
    if sid not in _CACHED_CSV_TEXT:
        raise AssertionError(f"Unmocked FRED series_id requested in offline test: {sid!r}")
    df_raw = pd.read_csv(io.StringIO(_CACHED_CSV_TEXT[sid]))
    return (
        pd.DataFrame(
            {
                "date": pd.to_datetime(df_raw["observation_date"], errors="coerce").dt.tz_localize(None),
                "value": pd.to_numeric(df_raw[sid], errors="coerce").astype(float),
            }
        )
        .dropna(subset=["date", "value"])[["date", "value"]]
        .sort_values("date")
        .reset_index(drop=True)
    )


def mock_http_get_text(url: str, timeout: float = 25.0) -> str:
    del timeout
    _ensure_mock_bundles_built()
    if "s-and-p-500" in url:
        return _CACHED_CSV_TEXT["__SHILLER__"]
    raise AssertionError(f"Unmocked historical HTTP URL requested in offline test: {url!r}")


def mock_download_historical_yahoo_df(
    ticker: str, *, min_days: int = 0, period1: int = 0
) -> pd.DataFrame:
    del min_days, period1
    _ensure_mock_bundles_built()
    sym = str(ticker).strip().upper()
    if sym in _CACHED_YAHOO_DFS:
        return _CACHED_YAHOO_DFS[sym].copy(deep=True)
    raise AssertionError(f"Unmocked Yahoo historical ticker requested in offline test: {sym!r}")


def install_mock_historical_upstream(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """
    Patches `historical_data` upstream network seams (`_fetch_fred_observations`,
    `_http_get_text`, and `_download_historical_yahoo_df`) with deterministic
    in-memory fixtures while recording call counts so tests can verify in-process
    memory caching.
    """
    _ensure_mock_bundles_built()
    historical_data.clear_historical_memory_cache()
    stats: Dict[str, Any] = {"http_urls": [], "yahoo_tickers": []}

    def _tracked_fred(
        series_id: str,
        *,
        fred_api_key: Optional[str] = None,
        timeout: float = 25.0,
    ) -> pd.DataFrame:
        stats["http_urls"].append(
            f"https://api.stlouisfed.org/fred/series/observations?series_id={series_id}"
        )
        return mock_fetch_fred_observations(
            series_id,
            fred_api_key=fred_api_key,
            timeout=timeout,
        )

    def _tracked_http(url: str, timeout: float = 25.0) -> str:
        stats["http_urls"].append(url)
        return mock_http_get_text(url, timeout=timeout)

    def _tracked_yahoo(ticker: str, *, min_days: int = 0, period1: int = 0) -> pd.DataFrame:
        stats["yahoo_tickers"].append((ticker, min_days, period1))
        return mock_download_historical_yahoo_df(ticker, min_days=min_days, period1=period1)

    monkeypatch.setattr(historical_data, "_fetch_fred_observations", _tracked_fred)
    monkeypatch.setattr(historical_data, "_http_get_text", _tracked_http)
    monkeypatch.setattr(historical_data, "_download_historical_yahoo_df", _tracked_yahoo)
    return stats
