"""
In-memory historical market, yield-curve, inflation, and dividend dataset loaders for Ebenezer Money.

Fetches upstream public series on demand purely in memory (with an optional per-process
memory cache clearable via `clear_historical_memory_cache()`, and zero on-disk `.json` or
`.json.gz` cache reads or writes):
- S&P 500 (`^GSPC`) and Nikkei 225 (`^N225`) daily OHLC histories from Yahoo Finance
- Shiller S&P 500 long-rate and monthly dividend series supplemented by empirical `SPY`
  total-return vs. price-return dividend yields
- Continuous Treasury and corporate bond yield curves (`3m`, Bengen `5y`, `20y`, `AAA`, `BAA`)
- FRED inflation, Treasury, and TIPS real-yield series (`CPIAUCNS`, `TB3MS`,
  `M1329AUSM193NNBR`, `GS1`, `GS3`, `GS5`, `GS10`, `GS20`, `AAA`, `BAA`, `DFII5`,
  `DFII7`, `DFII10`, `DFII20`, `DFII30`, `T5YIE`, `T10YIE`) via `api.stlouisfed.org`
  using an explicit FRED API key (`set_fred_api_key()` / `--fred-api-key`)
- Static S&P Dow Jones historical top-10 constituent snapshots (`2005–2025`, which have no
  public API) from `ebenezer/data/sp500_historical_top10_constituents.json`
"""

import copy
import io
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import httpx
import numpy as np
import pandas as pd

from ebenezer.config import ColumnNames, StrategyID, get_bundle_package_dir
from ebenezer.finance.core import calculate_bond_returns
from ebenezer.finance.date_utils import eastern_today
from ebenezer.finance.trade_engine import simulate_backtest, simulate_ensemble_backtest
from ebenezer.logging_setup import install_credential_redacting_filters
from ebenezer.market_data import download_ticker_data
from ebenezer.models import EnsembleParams, StrategyParams

logger = logging.getLogger(__name__)

PACKAGE_DIR: Path = get_bundle_package_dir()
SP500_TOP10_CONSTITUENTS_PATH: Path = (
    PACKAGE_DIR / "data" / "sp500_historical_top10_constituents.json"
)

SLIPPAGE_RATE: float = 0.0005
BOND_MATURITY_YEARS: float = 5.0
BOND_CORP_MATURITY_YEARS: float = 20.0

_SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_HISTORICAL_MEMORY_CACHE_LOCK = threading.Lock()
_HISTORICAL_MEMORY_CACHE: Dict[Tuple[Any, ...], Any] = {}
_CONFIGURED_FRED_API_KEY: Optional[str] = None

__all__ = [
    "BOND_CORP_MATURITY_YEARS",
    "BOND_MATURITY_YEARS",
    "SLIPPAGE_RATE",
    "SP500_TOP10_CONSTITUENTS_PATH",
    "calculate_bond_returns",
    "calculate_historical_asset_metrics",
    "clear_historical_memory_cache",
    "get_asset_class_annotations",
    "is_completed_macro_month",
    "load_20y_treasury_yield_data",
    "load_aaa_corp_data",
    "load_baa_corp_data",
    "load_bengen_5y_yield_data",
    "load_fred_public_data",
    "load_historical_swr_dataset",
    "load_nikkei_raw_data",
    "load_nikkei_swr_dataset",
    "load_shiller_dataset",
    "load_sp500_raw_data",
    "load_sp500_top10_constituents",
    "load_yield_data",
    "set_fred_api_key",
    "update_shiller_monthly_dividends",
]


def _normalize_fred_api_key(api_key: Any) -> str:
    """Validates that `api_key` is a non-empty, non-whitespace string and returns it stripped."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("fred_api_key must be a non-empty string.")
    return api_key.strip()


def set_fred_api_key(api_key: Optional[str]) -> None:
    """Configures or clears the explicit in-process FRED API key for `api.stlouisfed.org` downloads."""
    global _CONFIGURED_FRED_API_KEY
    if api_key is None:
        with _HISTORICAL_MEMORY_CACHE_LOCK:
            _CONFIGURED_FRED_API_KEY = None
        return
    clean = _normalize_fred_api_key(api_key)
    with _HISTORICAL_MEMORY_CACHE_LOCK:
        _CONFIGURED_FRED_API_KEY = clean


def clear_historical_memory_cache() -> None:
    """Clears the per-process in-memory historical series cache."""
    with _HISTORICAL_MEMORY_CACHE_LOCK:
        _HISTORICAL_MEMORY_CACHE.clear()


def _clone_cached_value(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return value.copy(deep=True)
    if isinstance(value, tuple):
        return tuple(_clone_cached_value(item) for item in value)
    return copy.deepcopy(value)


def _get_memory_cached(key: Tuple[Any, ...], *, force_refresh: bool = False) -> Any:
    if force_refresh:
        return None
    with _HISTORICAL_MEMORY_CACHE_LOCK:
        cached = _HISTORICAL_MEMORY_CACHE.get(key)
        if cached is None:
            return None
        return _clone_cached_value(cached)


def _set_memory_cached(key: Tuple[Any, ...], value: Any) -> None:
    with _HISTORICAL_MEMORY_CACHE_LOCK:
        _HISTORICAL_MEMORY_CACHE[key] = _clone_cached_value(value)


def _is_offline_mode() -> bool:
    """Returns True when offline market-data isolation is enabled."""
    return os.environ.get("EBENEZER_OFFLINE_MARKET_DATA", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _normalize_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("date", "Date", ColumnNames.DATE):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col]).dt.tz_localize(None)
    return out


def _http_get_text(url: str, timeout: float = 25.0) -> str:
    """Downloads text over HTTPS when online mode is active."""
    if _is_offline_mode():
        raise ValueError(
            f"Offline market mode (EBENEZER_OFFLINE_MARKET_DATA=1) is enabled; skipping outbound historical download from '{url}'."
        )
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.text


def _fetch_fred_observations(
    series_id: str,
    *,
    fred_api_key: Optional[str] = None,
    timeout: float = 25.0,
) -> pd.DataFrame:
    """Fetches a FRED series from `api.stlouisfed.org` using an explicit FRED API key."""
    install_credential_redacting_filters()
    if _is_offline_mode():
        raise ValueError(
            f"Offline market mode (EBENEZER_OFFLINE_MARKET_DATA=1) is enabled; skipping outbound FRED API download for '{series_id}'."
        )

    if fred_api_key is not None:
        resolved_key: Optional[str] = _normalize_fred_api_key(fred_api_key)
    else:
        with _HISTORICAL_MEMORY_CACHE_LOCK:
            resolved_key = _CONFIGURED_FRED_API_KEY

    if not resolved_key:
        raise ValueError(
            f"A FRED API key is required to download FRED series '{series_id}' from api.stlouisfed.org. "
            f"Pass --fred-api-key <YOUR_FRED_API_KEY> to scripts/guides/<slug>/generate_charts.py "
            f"(or call set_fred_api_key(...) / pass fred_api_key=...). "
            f"Free keys are available at https://fredaccount.stlouisfed.org/apikeys."
        )

    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = client.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={"series_id": series_id, "api_key": resolved_key, "file_type": "json"},
            )
            resp.raise_for_status()
            try:
                payload = resp.json()
            except ValueError:
                raise ValueError(
                    f"Unexpected non-JSON FRED API response for series '{series_id}'."
                ) from None
    except httpx.HTTPError as exc:
        status = (
            exc.response.status_code
            if getattr(exc, "response", None) is not None
            else "network error"
        )
        raise RuntimeError(
            f"FRED API observations request failed for series '{series_id}' ({status})."
        ) from None

    obs = payload.get("observations") if isinstance(payload, dict) else None
    if not isinstance(obs, list):
        raise ValueError(f"Unexpected FRED API JSON payload for series '{series_id}'.")

    df = pd.DataFrame(
        [
            {"date": row.get("date"), "value": row.get("value")}
            for row in obs
            if isinstance(row, dict) and "date" in row and "value" in row
        ],
        columns=["date", "value"],
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype(float)
    df = (
        df.dropna(subset=["date", "value"])[["date", "value"]]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError(f"Downloaded FRED series '{series_id}' contained 0 valid observations.")
    return df


def _download_historical_yahoo_df(
    ticker: str, *, min_days: int = 0, period1: int = 0
) -> pd.DataFrame:
    """Downloads daily OHLC history from Yahoo Finance when online mode is active."""
    if _is_offline_mode():
        raise ValueError(
            f"Offline market mode (EBENEZER_OFFLINE_MARKET_DATA=1) is enabled; skipping outbound Yahoo historical download for '{ticker}'."
        )
    return _normalize_date_columns(
        download_ticker_data(ticker, min_days=min_days, period1=period1)
    )


def load_fred_public_data(
    series_id: str,
    *,
    force_refresh: bool = False,
    fred_api_key: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetches a FRED series from `api.stlouisfed.org` purely in memory using an explicit
    `fred_api_key` (or process key configured via `set_fred_api_key()`), with optional
    per-process memoization.
    """
    clean_id = (series_id or "").strip().upper()
    if not clean_id or not _SAFE_STEM_RE.match(clean_id):
        raise ValueError(f"Invalid FRED series_id: {series_id!r}")
    normalized_key = _normalize_fred_api_key(fred_api_key) if fred_api_key is not None else None

    cache_key = ("fred", clean_id)
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    logger.info("Downloading FRED series '%s' in memory from api.stlouisfed.org...", clean_id)
    df = _fetch_fred_observations(clean_id, fred_api_key=normalized_key, timeout=25.0)
    _set_memory_cached(cache_key, df)
    return df.copy(deep=True)


def load_sp500_raw_data(
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetches S&P 500 (`^GSPC`) daily OHLC history purely in memory from Yahoo Finance."""
    cache_key = ("yahoo_daily", "^GSPC")
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    logger.info("Downloading S&P 500 (^GSPC) daily history in memory from Yahoo Finance...")
    df = _download_historical_yahoo_df("^GSPC", period1=-2208988800)
    _set_memory_cached(cache_key, df)
    return df.copy(deep=True)


def load_nikkei_raw_data(
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetches Nikkei 225 (`^N225`) daily OHLC history purely in memory from Yahoo Finance."""
    cache_key = ("yahoo_daily", "^N225")
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    logger.info("Downloading Nikkei 225 (^N225) daily history in memory from Yahoo Finance...")
    df = _download_historical_yahoo_df("^N225", period1=-157766400)
    _set_memory_cached(cache_key, df)
    return df.copy(deep=True)


def load_shiller_dataset(
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetches the Shiller S&P 500 long-rate dataset purely in memory from public CSV."""
    cache_key = ("shiller_long_rates",)
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    url = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
    logger.info("Downloading Shiller S&P 500 dataset in memory from public repository...")
    csv_text = _http_get_text(url, timeout=25.0)
    df_raw = pd.read_csv(io.StringIO(csv_text))
    df = (
        pd.DataFrame(
            {
                "date": pd.to_datetime(df_raw["Date"], errors="coerce").dt.tz_localize(None),
                "yield_10y": pd.to_numeric(df_raw["Long Interest Rate"], errors="coerce"),
            }
        )
        .dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError("Downloaded Shiller dataset contained 0 valid yield observations.")
    _set_memory_cached(cache_key, df)
    return df.copy(deep=True)


def update_shiller_monthly_dividends(
    *,
    force_refresh: bool = False,
) -> Dict[str, float]:
    """
    Computes `YYYY-MM -> annual_dividend_yield_decimal` purely in memory from the public
    Shiller CSV (`Dividend / SP500`) supplemented for recent trailing months by empirical
    `SPY` total-return vs. price-return dividend yield from Yahoo Finance.
    """
    cache_key = ("shiller_monthly_dividends",)
    cached_divs = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_divs is not None:
        return cached_divs

    url = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
    csv_text = _http_get_text(url, timeout=25.0)
    df_raw = pd.read_csv(io.StringIO(csv_text))
    dates = pd.to_datetime(df_raw["Date"], errors="coerce")
    sp_vals = pd.to_numeric(df_raw["SP500"], errors="coerce")
    div_vals = pd.to_numeric(df_raw["Dividend"], errors="coerce")

    monthly_divs: Dict[str, float] = {}
    for dt_val, sp_v, div_v in zip(dates, sp_vals, div_vals):
        if pd.isna(dt_val) or pd.isna(sp_v) or pd.isna(div_v) or sp_v <= 0 or div_v < 0:
            continue
        ym = dt_val.strftime("%Y-%m")
        monthly_divs[ym] = round(float(div_v) / float(sp_v), 4)

    # Supplement recent months beyond Shiller publication lag using SPY trailing 252d dividend yield
    spy_df = _download_historical_yahoo_df("SPY", min_days=260, period1=946857600)
    spy_df = spy_df.sort_values(ColumnNames.DATE).reset_index(drop=True)
    tr_ratio = spy_df[ColumnNames.ADJ_CLOSE] / spy_df[ColumnNames.ADJ_CLOSE].shift(252)
    px_ratio = spy_df[ColumnNames.CLOSE] / spy_df[ColumnNames.CLOSE].shift(252)
    implied_div_yield = ((tr_ratio / px_ratio) - 1.0).clip(lower=0.0, upper=0.15)
    spy_df["ym"] = pd.to_datetime(spy_df[ColumnNames.DATE]).dt.strftime("%Y-%m")
    spy_df["div_yield"] = implied_div_yield

    for ym, grp in spy_df.dropna(subset=["div_yield"]).groupby("ym"):
        ym_str = str(ym)
        if ym_str not in monthly_divs:
            monthly_divs[ym_str] = round(float(grp["div_yield"].iloc[-1]), 4)

    ordered = {k: monthly_divs[k] for k in sorted(monthly_divs.keys())}
    _set_memory_cached(cache_key, ordered)
    return dict(ordered)


def load_sp500_top10_constituents(
    json_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Loads static S&P Dow Jones historical top-10 constituent weight snapshots (`2005–2025`)."""
    path = Path(json_path) if json_path is not None else SP500_TOP10_CONSTITUENTS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"S&P 500 top-10 constituents dataset not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "snapshots" not in data:
        raise ValueError(f"Malformed constituent snapshot file at {path}: missing 'snapshots'.")
    return data


def load_bengen_5y_yield_data(
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Computes continuous 5-Year Treasury yields in memory conjoining pre-1953 Shiller rates and FRED GS5."""
    cache_key = ("bengen_5y_yield_continuous",)
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    df_shiller = load_shiller_dataset(force_refresh=force_refresh)
    df_early = df_shiller[df_shiller["date"] < "1953-04-01"].copy()
    df_early["yield_5y"] = df_early["yield_10y"] - 0.60

    df_modern = load_fred_public_data("GS5", force_refresh=force_refresh)
    df_modern = df_modern[df_modern["date"] >= "1953-04-01"].copy().rename(columns={"value": "yield_5y"})

    df_master = (
        pd.concat([df_early[["date", "yield_5y"]], df_modern[["date", "yield_5y"]]], ignore_index=True)
        .sort_values("date")
        .reset_index(drop=True)
    )
    _set_memory_cached(cache_key, df_master)
    return df_master.copy(deep=True)


def load_20y_treasury_yield_data(
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Computes continuous 20-Year Treasury yields in memory conjoining pre-1953 Shiller rates and FRED GS20."""
    cache_key = ("treasury_20y_yield_continuous",)
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    df_shiller = load_shiller_dataset(force_refresh=force_refresh)
    df_early = df_shiller[df_shiller["date"] < "1953-04-01"].copy()
    df_early["yield_20y"] = df_early["yield_10y"]

    df_modern = load_fred_public_data("GS20", force_refresh=force_refresh)
    df_modern = df_modern[df_modern["date"] >= "1953-04-01"].copy().rename(columns={"value": "yield_20y"})

    df_master = (
        pd.concat([df_early[["date", "yield_20y"]], df_modern[["date", "yield_20y"]]], ignore_index=True)
        .sort_values("date")
        .reset_index(drop=True)
    )
    _set_memory_cached(cache_key, df_master)
    return df_master.copy(deep=True)


def load_aaa_corp_data(
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetches Moody's Seasoned AAA Corporate Bond Yield in memory without pre-inception padding."""
    cache_key = ("yield_aaa_corp",)
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    df = load_fred_public_data("AAA", force_refresh=force_refresh).rename(
        columns={"value": "yield_aaa_corp"}
    )
    _set_memory_cached(cache_key, df)
    return df.copy(deep=True)


def load_baa_corp_data(
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetches Moody's Seasoned BAA Corporate Bond Yield in memory without pre-inception padding."""
    cache_key = ("yield_baa_corp",)
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    df = load_fred_public_data("BAA", force_refresh=force_refresh).rename(
        columns={"value": "yield_baa_corp"}
    )
    _set_memory_cached(cache_key, df)
    return df.copy(deep=True)


def load_yield_data(
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Computes continuous 3-Month Treasury yields in memory conjoining NBER M1329AUSM193NNBR and FRED TB3MS."""
    cache_key = ("yield_3m_continuous",)
    cached_df = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_df is not None:
        return cached_df

    df_early = load_fred_public_data("M1329AUSM193NNBR", force_refresh=force_refresh).rename(
        columns={"value": "yield"}
    )
    df_early = df_early[df_early["date"] < "1934-01-01"].copy()

    df_modern = load_fred_public_data("TB3MS", force_refresh=force_refresh).rename(
        columns={"value": "yield"}
    )
    df_modern = df_modern[df_modern["date"] >= "1934-01-01"].copy()

    df_master = pd.concat([df_early, df_modern], ignore_index=True).sort_values("date").reset_index(drop=True)
    _set_memory_cached(cache_key, df_master)
    return df_master.copy(deep=True)


def _build_mma_sleeve_configs() -> Tuple[List[StrategyParams], List[EnsembleParams]]:
    """Constructs the 3-band Multi-Moving Average (MMA) strategy sleeve configuration."""
    sleeve_params_list = [
        StrategyParams(
            strategy_id=StrategyID.EXCESS_RETURN_SMA,
            ma_short=63,
            ma_long=120,
            stop_loss=0.87,
            slippage_rate=SLIPPAGE_RATE,
            interest_rate_ticker="TB3MS",
        ),
        StrategyParams(
            strategy_id=StrategyID.EXCESS_RETURN_SMA,
            ma_short=120,
            ma_long=120,
            stop_loss=0.87,
            slippage_rate=SLIPPAGE_RATE,
            interest_rate_ticker="TB3MS",
        ),
        StrategyParams(
            strategy_id=StrategyID.EXCESS_RETURN_SMA,
            ma_short=250,
            ma_long=120,
            stop_loss=0.84,
            slippage_rate=SLIPPAGE_RATE,
            interest_rate_ticker="TB3MS",
        ),
    ]
    ensemble_configs = [
        EnsembleParams(strategy_id=StrategyID.EXCESS_RETURN_MMA, weight=1.0 / 3.0, params=sleeve_params_list[0]),
        EnsembleParams(strategy_id=StrategyID.EXCESS_RETURN_MMA, weight=1.0 / 3.0, params=sleeve_params_list[1]),
        EnsembleParams(strategy_id=StrategyID.EXCESS_RETURN_MMA, weight=1.0 / 3.0, params=sleeve_params_list[2]),
    ]
    return sleeve_params_list, ensemble_configs


def _compute_monthly_sleeve_exposure(
    df: pd.DataFrame, sleeve_params_list: List[StrategyParams]
) -> pd.DataFrame:
    """Computes average daily trend exposure (`[0.0, 1.0]`) per calendar month across sleeves."""
    sleeve_signals = []
    for params in sleeve_params_list:
        result = simulate_backtest(df, params)
        sleeve_signals.append(pd.Series(result.signals, index=df.index))

    df_temp = df.copy()
    df_temp["yr"] = df_temp["date"].dt.year
    df_temp["mo"] = df_temp["date"].dt.month

    monthly_rows = []
    for (yr, mo), group in df_temp.groupby(["yr", "mo"]):
        idx = group.index
        exps = [float(sc.loc[idx].mean()) for sc in sleeve_signals]
        monthly_rows.append(
            {
                "yr": int(yr),
                "mo": int(mo),
                "date": pd.Timestamp(group["date"].values[0]),
                "equity_exposure": float(np.mean(exps)),
            }
        )
    return pd.DataFrame(monthly_rows)


def is_completed_macro_month(
    year: int,
    month: int,
    max_group_date: pd.Timestamp,
    max_cpi_date: pd.Timestamp,
    current_time: Optional[pd.Timestamp] = None,
) -> bool:
    """
    Validates that a calendar month has fully concluded with official CPI and EOD market data:
    1. Month must not exceed the latest published CPI observation.
    2. Month must precede the active calendar month.
    3. Daily market data must extend within 4 calendar days of month-end.
    """
    cutoff_yr = max_cpi_date.year
    cutoff_mo = max_cpi_date.month
    if (year > cutoff_yr) or (year == cutoff_yr and month > cutoff_mo):
        return False

    now = current_time or pd.Timestamp(eastern_today())
    if (year > now.year) or (year == now.year and month >= now.month):
        return False

    last_day = pd.Period(f"{year}-{month:02d}", freq="M").end_time.day
    if pd.Timestamp(max_group_date).day < (last_day - 4):
        return False

    return True


def _extract_daily_returns(equity_curve: List[float], index: pd.Index) -> pd.Series:
    curve = np.asarray(equity_curve, dtype=float)
    rets = np.zeros(len(curve), dtype=float)
    if len(curve) > 1:
        rets[1:] = (curve[1:] / np.maximum(curve[:-1], 1e-9)) - 1.0
    return pd.Series(rets, index=index)


def load_historical_swr_dataset(
    use_monthly_dividends: bool = True,
    *,
    monthly_dividends: Optional[Mapping[str, float]] = None,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetches and aligns S&P 500 daily prices, Shiller/SPY monthly dividends, Treasury yields,
    corporate bond yields, and CPI inflation purely in memory into `(df_monthly, df_daily)`.
    """
    can_memoize = monthly_dividends is None
    cache_key = ("historical_swr_dataset", bool(use_monthly_dividends))
    if can_memoize:
        cached_pair = _get_memory_cached(cache_key, force_refresh=force_refresh)
        if cached_pair is not None:
            return cached_pair

    df_sp = load_sp500_raw_data(force_refresh=force_refresh)
    df_cpi = load_fred_public_data("CPIAUCNS", force_refresh=force_refresh).rename(
        columns={"value": "cpi"}
    )
    df_yield = load_yield_data(force_refresh=force_refresh)
    df_5y = load_bengen_5y_yield_data(force_refresh=force_refresh)
    df_20y = load_20y_treasury_yield_data(force_refresh=force_refresh)
    df_aaa_corp = load_aaa_corp_data(force_refresh=force_refresh)
    df_baa_corp = load_baa_corp_data(force_refresh=force_refresh)

    df = pd.merge_asof(df_sp.sort_values("date"), df_yield.sort_values("date"), on="date", direction="backward")
    df = pd.merge_asof(df, df_cpi.sort_values("date"), on="date", direction="backward")
    df = pd.merge_asof(df, df_5y.sort_values("date"), on="date", direction="backward")
    df = pd.merge_asof(df, df_20y.sort_values("date"), on="date", direction="backward")
    df = pd.merge_asof(df, df_aaa_corp.sort_values("date"), on="date", direction="backward")
    df = pd.merge_asof(df, df_baa_corp.sort_values("date"), on="date", direction="backward")

    max_cpi_period = df_cpi["date"].max().to_period("M")
    df = df[df["date"].dt.to_period("M") <= max_cpi_period].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError("No aligned S&P 500 daily observations within the published CPI window.")

    for col in ("yield", "yield_5y", "yield_20y", "yield_aaa_corp", "yield_baa_corp", "cpi"):
        df[col] = df[col].ffill()
        if df[col].isnull().any():
            missing_dates = df.loc[df[col].isnull(), "date"]
            raise ValueError(
                f"Data gap detected in aligned daily column '{col}' for dates: "
                f"{missing_dates.dt.strftime('%Y-%m-%d').tolist()[:10]} (showing first 10)"
            )

    df["year"] = df["date"].dt.year

    if use_monthly_dividends:
        resolved_divs: Mapping[str, float] = (
            monthly_dividends
            if monthly_dividends is not None
            else update_shiller_monthly_dividends(force_refresh=force_refresh)
        )
        df["month"] = df["date"].dt.month
        df["key"] = df["year"].astype(str).str.zfill(4) + "-" + df["month"].astype(str).str.zfill(2)
        missing_keys = [k for k in df["key"].unique() if k not in resolved_divs]
        if missing_keys:
            raise ValueError(
                f"Missing dividend data for months: {missing_keys[:10]} (showing first 10)"
            )
        df["div_yield"] = df["key"].map(resolved_divs).astype(float)
    else:
        df["div_yield"] = 0.0

    df["daily_div"] = df["div_yield"] / 252.0
    price_ret = df["adj_close"].pct_change().fillna(0.0)
    total_ret = price_ret + df["daily_div"]
    tr_index = df["adj_close"].iloc[0] * np.cumprod(1.0 + total_ret)
    ratio = tr_index / df["adj_close"]

    df[ColumnNames.DATE] = df["date"]
    df[ColumnNames.ADJ_CLOSE] = tr_index
    df[ColumnNames.ADJ_OPEN] = df["open"] * ratio
    df[ColumnNames.ADJ_LOW] = df["low"] * ratio
    df[ColumnNames.RISK_FREE_INTEREST_RATE] = df["yield"]
    df.attrs["ticker"] = "^GSPC"
    df.attrs["category"] = "Stock ETF"

    params_bh = StrategyParams(strategy_id=StrategyID.BUY_AND_HOLD, slippage_rate=0.0)
    result_bh = simulate_backtest(df, params_bh)

    sleeve_params_list, ensemble_configs = _build_mma_sleeve_configs()
    result_er_mma = simulate_ensemble_backtest(df, ensemble_configs, initial_wealth=1.0)

    df["ret_bh"] = _extract_daily_returns(result_bh.equity_curve, df.index)
    df["ret_er_mma"] = _extract_daily_returns(result_er_mma.equity_curve, df.index)

    # 5-Year Intermediate Treasuries sleeve
    df["ret_aaa_daily"] = calculate_bond_returns(
        df["yield_5y"].values, maturity_years=BOND_MATURITY_YEARS, periods_per_year=252.0
    )
    df["bond_tr_index"] = df["adj_close"].iloc[0] * np.cumprod(1.0 + df["ret_aaa_daily"])

    df_bond = df.copy()
    df_bond[ColumnNames.ADJ_CLOSE] = df["bond_tr_index"]
    df_bond[ColumnNames.ADJ_OPEN] = df["bond_tr_index"]
    df_bond[ColumnNames.ADJ_LOW] = df["bond_tr_index"]
    df_bond["ret_bh"] = df["ret_aaa_daily"]
    df_bond.attrs["ticker"] = "AAA_BOND"
    df_bond.attrs["category"] = "Bond ETF"

    # Moody's AAA Corporate Bond sleeve
    df["ret_aaa_corp_daily"] = calculate_bond_returns(
        df["yield_aaa_corp"].values, maturity_years=BOND_CORP_MATURITY_YEARS, periods_per_year=252.0
    )
    df["aaa_corp_tr_index"] = df["adj_close"].iloc[0] * np.cumprod(1.0 + df["ret_aaa_corp_daily"])

    df_aaa_corp_daily = df.copy()
    df_aaa_corp_daily[ColumnNames.ADJ_CLOSE] = df["aaa_corp_tr_index"]
    df_aaa_corp_daily[ColumnNames.ADJ_OPEN] = df["aaa_corp_tr_index"]
    df_aaa_corp_daily[ColumnNames.ADJ_LOW] = df["aaa_corp_tr_index"]
    df_aaa_corp_daily["ret_bh"] = df["ret_aaa_corp_daily"]
    df_aaa_corp_daily.attrs["ticker"] = "AAA_CORP"
    df_aaa_corp_daily.attrs["category"] = "Bond ETF"

    df_exposure = _compute_monthly_sleeve_exposure(df, sleeve_params_list)
    df_bond_exposure = _compute_monthly_sleeve_exposure(df_bond, sleeve_params_list).rename(
        columns={"equity_exposure": "bond_exposure"}
    )
    df_aaa_corp_exposure = _compute_monthly_sleeve_exposure(df_aaa_corp_daily, sleeve_params_list).rename(
        columns={"equity_exposure": "aaa_corp_exposure"}
    )

    df["yr"] = df["date"].dt.year
    df["mo"] = df["date"].dt.month
    max_cpi_date = df_cpi["date"].max()
    now = pd.Timestamp(eastern_today())

    monthly_data = []
    for (yr, mo), group in df.groupby(["yr", "mo"]):
        if not is_completed_macro_month(int(yr), int(mo), group["date"].max(), max_cpi_date, now):
            continue
        rf_rate = float(group["yield"].values[0]) / 100.0 / 12.0
        aaa_rate = float(group["yield_5y"].values[0]) / 100.0 / 12.0
        monthly_data.append(
            {
                "year": int(yr),
                "month": int(mo),
                "yr": int(yr),
                "mo": int(mo),
                "date": group["date"].values[0],
                "cpi": float(group["cpi"].values[0]),
                "ret_bh_factor": float(np.prod(1.0 + group["ret_bh"].values)),
                "ret_er_mma_factor": float(np.prod(1.0 + group["ret_er_mma"].values)),
                "yield_treas_5y": float(group["yield_5y"].values[0]),
                "yield_treas_20y": float(group["yield_20y"].values[0]),
                "yield_aaa_corp": float(group["yield_aaa_corp"].values[0]),
                "yield_baa_corp": float(group["yield_baa_corp"].values[0]),
                "ret_rf": rf_rate,
                "ret_aaa_static": aaa_rate,
            }
        )

    df_monthly = pd.DataFrame(monthly_data)
    if df_monthly.empty:
        raise ValueError("No completed macro months found in historical data range.")

    for exp_df, col_name in (
        (df_exposure, "equity_exposure"),
        (df_bond_exposure, "bond_exposure"),
        (df_aaa_corp_exposure, "aaa_corp_exposure"),
    ):
        df_monthly = df_monthly.merge(exp_df[["yr", "mo", col_name]], on=["yr", "mo"], how="left")
        if df_monthly[col_name].isnull().any():
            missing_dates = df_monthly.loc[df_monthly[col_name].isnull(), "date"]
            raise ValueError(
                f"Failed to align '{col_name}' for months: {missing_dates.dt.strftime('%Y-%m').tolist()}"
            )

    df_monthly["ret_treas_5y_duration"] = calculate_bond_returns(
        df_monthly["yield_treas_5y"].values, maturity_years=BOND_MATURITY_YEARS, periods_per_year=12.0
    )
    df_monthly["ret_treas_5y_duration_factor"] = 1.0 + df_monthly["ret_treas_5y_duration"]

    df_monthly["ret_aaa_corp_duration"] = calculate_bond_returns(
        df_monthly["yield_aaa_corp"].values, maturity_years=BOND_CORP_MATURITY_YEARS, periods_per_year=12.0
    )
    df_monthly["ret_aaa_corp_trend"] = (
        df_monthly["aaa_corp_exposure"] * df_monthly["ret_aaa_corp_duration"]
        + (1.0 - df_monthly["aaa_corp_exposure"]) * df_monthly["ret_rf"]
    )
    df_monthly["ret_aaa_corp_duration_factor"] = 1.0 + df_monthly["ret_aaa_corp_duration"]
    df_monthly["ret_aaa_corp_trend_factor"] = 1.0 + df_monthly["ret_aaa_corp_trend"]

    df_monthly["port_us_static_treas_5y_factor"] = 1.0 + (
        0.5 * (df_monthly["ret_bh_factor"] - 1.0) + 0.5 * df_monthly["ret_treas_5y_duration"]
    )
    df_monthly["port_us_dynamic_treas_5y_factor"] = 1.0 + (
        0.5 * (df_monthly["ret_er_mma_factor"] - 1.0) + 0.5 * df_monthly["ret_treas_5y_duration"]
    )
    df_monthly["port_us_static_aaa_corp_5y_factor"] = 1.0 + (
        0.5 * (df_monthly["ret_bh_factor"] - 1.0) + 0.5 * df_monthly["ret_aaa_corp_duration"]
    )
    df_monthly["port_us_dynamic_aaa_corp_passive_5y_factor"] = 1.0 + (
        0.5 * (df_monthly["ret_er_mma_factor"] - 1.0) + 0.5 * df_monthly["ret_aaa_corp_duration"]
    )
    df_monthly["port_us_dynamic_aaa_corp_trend_5y_factor"] = 1.0 + (
        0.5 * (df_monthly["ret_er_mma_factor"] - 1.0) + 0.5 * df_monthly["ret_aaa_corp_trend"]
    )

    if can_memoize:
        _set_memory_cached(cache_key, (df_monthly, df))
    return df_monthly.copy(deep=True), df.copy(deep=True)


def load_nikkei_swr_dataset(
    *,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fetches and aligns Nikkei 225 daily prices with yields and CPI purely in memory into `(df_nk_monthly, df_nk)`."""
    cache_key = ("nikkei_swr_dataset",)
    cached_pair = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_pair is not None:
        return cached_pair

    df_nk_raw = load_nikkei_raw_data(force_refresh=force_refresh)
    df_yield = load_yield_data(force_refresh=force_refresh)
    df_cpi = load_fred_public_data("CPIAUCNS", force_refresh=force_refresh).rename(
        columns={"value": "cpi"}
    )
    df_5y = load_bengen_5y_yield_data(force_refresh=force_refresh)

    df_nk = pd.merge_asof(df_nk_raw.sort_values("date"), df_yield.sort_values("date"), on="date", direction="backward")
    df_nk = pd.merge_asof(df_nk, df_cpi.sort_values("date"), on="date", direction="backward")
    df_nk = pd.merge_asof(df_nk, df_5y.sort_values("date"), on="date", direction="backward")

    max_cpi_period = df_cpi["date"].max().to_period("M")
    df_nk = df_nk[df_nk["date"].dt.to_period("M") <= max_cpi_period].copy().reset_index(drop=True)
    if df_nk.empty:
        raise ValueError("No aligned Nikkei 225 daily observations within the published CPI window.")

    for col in ("yield", "yield_5y", "cpi"):
        df_nk[col] = df_nk[col].ffill()
        if df_nk[col].isnull().any():
            missing_dates = df_nk.loc[df_nk[col].isnull(), "date"]
            raise ValueError(
                f"Data gap detected in aligned daily column '{col}' for Nikkei on dates: "
                f"{missing_dates.dt.strftime('%Y-%m-%d').tolist()[:10]} (showing first 10)"
            )

    ratio_nk = df_nk["adj_close"] / df_nk["close"].where(df_nk["close"] != 0, 1.0)
    df_nk[ColumnNames.DATE] = df_nk["date"]
    df_nk[ColumnNames.ADJ_CLOSE] = df_nk["adj_close"]
    df_nk[ColumnNames.ADJ_OPEN] = df_nk["open"] * ratio_nk
    df_nk[ColumnNames.ADJ_LOW] = df_nk["low"] * ratio_nk
    df_nk[ColumnNames.RISK_FREE_INTEREST_RATE] = df_nk["yield"]
    df_nk.attrs["ticker"] = "^N225"
    df_nk.attrs["category"] = "Stock ETF"

    params_bh = StrategyParams(strategy_id=StrategyID.BUY_AND_HOLD, slippage_rate=0.0)
    result_nk_bh = simulate_backtest(df_nk, params_bh)

    sleeve_params_list, ensemble_configs = _build_mma_sleeve_configs()
    result_nk_er_mma = simulate_ensemble_backtest(df_nk, ensemble_configs, initial_wealth=1.0)

    df_nk["ret_bh"] = _extract_daily_returns(result_nk_bh.equity_curve, df_nk.index)
    df_nk["ret_er_mma"] = _extract_daily_returns(result_nk_er_mma.equity_curve, df_nk.index)

    df_nk["ret_aaa_daily"] = calculate_bond_returns(
        df_nk["yield_5y"].values, maturity_years=BOND_MATURITY_YEARS, periods_per_year=252.0
    )
    df_nk["bond_tr_index"] = df_nk["adj_close"].iloc[0] * np.cumprod(1.0 + df_nk["ret_aaa_daily"])

    df_nk_bond = df_nk.copy()
    df_nk_bond[ColumnNames.ADJ_CLOSE] = df_nk["bond_tr_index"]
    df_nk_bond[ColumnNames.ADJ_OPEN] = df_nk["bond_tr_index"]
    df_nk_bond[ColumnNames.ADJ_LOW] = df_nk["bond_tr_index"]
    df_nk_bond["ret_bh"] = df_nk["ret_aaa_daily"]
    df_nk_bond.attrs["ticker"] = "AAA_BOND_NK"
    df_nk_bond.attrs["category"] = "Bond ETF"

    bond_sleeve_signals_nk = [
        pd.Series(simulate_backtest(df_nk_bond, params).signals, index=df_nk_bond.index)
        for params in sleeve_params_list
    ]
    df_nk["sleeve_bond_0"] = bond_sleeve_signals_nk[0]
    df_nk["sleeve_bond_1"] = bond_sleeve_signals_nk[1]
    df_nk["sleeve_bond_2"] = bond_sleeve_signals_nk[2]
    df_nk["bond_exposure"] = (df_nk["sleeve_bond_0"] + df_nk["sleeve_bond_1"] + df_nk["sleeve_bond_2"]) / 3.0

    sleeve_signals_nk = [
        pd.Series(simulate_backtest(df_nk, params).signals, index=df_nk.index)
        for params in sleeve_params_list
    ]
    df_nk["sleeve_0"] = sleeve_signals_nk[0]
    df_nk["sleeve_1"] = sleeve_signals_nk[1]
    df_nk["sleeve_2"] = sleeve_signals_nk[2]
    df_nk["mma_exposure"] = (df_nk["sleeve_0"] + df_nk["sleeve_1"] + df_nk["sleeve_2"]) / 3.0

    df_nk["yr"] = df_nk["date"].dt.year
    df_nk["mo"] = df_nk["date"].dt.month
    max_cpi_date = df_cpi["date"].max()
    now = pd.Timestamp(eastern_today())

    monthly_data_nk = []
    for (yr, mo), group in df_nk.groupby(["yr", "mo"]):
        if not is_completed_macro_month(int(yr), int(mo), group["date"].max(), max_cpi_date, now):
            continue
        rf_rate = float(group["yield"].values[0]) / 100.0 / 12.0
        aaa_rate = float(group["yield_5y"].values[0]) / 100.0 / 12.0
        monthly_data_nk.append(
            {
                "date": group["date"].values[0],
                "cpi": float(group["cpi"].values[0]),
                "ret_bh_factor": float(np.prod(1.0 + group["ret_bh"].values)),
                "ret_er_mma_factor": float(np.prod(1.0 + group["ret_er_mma"].values)),
                "yield_treas_5y": float(group["yield_5y"].values[0]),
                "ret_aaa_static": aaa_rate,
                "ret_rf": rf_rate,
                "equity_exposure": float(group["mma_exposure"].mean()),
                "bond_exposure": float(group["bond_exposure"].mean()),
            }
        )

    df_nk_monthly = pd.DataFrame(monthly_data_nk)
    if df_nk_monthly.empty:
        raise ValueError("No completed macro months found in Nikkei historical data range.")

    df_nk_monthly["ret_treas_5y_duration"] = calculate_bond_returns(
        df_nk_monthly["yield_treas_5y"].values, maturity_years=BOND_MATURITY_YEARS, periods_per_year=12.0
    )
    df_nk_monthly["ret_treas_5y_trend"] = (
        df_nk_monthly["bond_exposure"] * df_nk_monthly["ret_treas_5y_duration"]
        + (1.0 - df_nk_monthly["bond_exposure"]) * df_nk_monthly["ret_rf"]
    )
    df_nk_monthly["ret_treas_5y_duration_factor"] = 1.0 + df_nk_monthly["ret_treas_5y_duration"]
    df_nk_monthly["ret_treas_5y_trend_factor"] = 1.0 + df_nk_monthly["ret_treas_5y_trend"]
    df_nk_monthly["ret_jp_bh_only"] = df_nk_monthly["ret_bh_factor"]
    df_nk_monthly["ret_jp_mma_only"] = df_nk_monthly["ret_er_mma_factor"]
    df_nk_monthly["port_jp_static_treas_5y_factor"] = 1.0 + (
        0.5 * (df_nk_monthly["ret_bh_factor"] - 1.0) + 0.5 * df_nk_monthly["ret_treas_5y_duration"]
    )
    df_nk_monthly["port_jp_dynamic_treas_5y_factor"] = 1.0 + (
        0.5 * (df_nk_monthly["ret_er_mma_factor"] - 1.0) + 0.5 * df_nk_monthly["ret_treas_5y_duration"]
    )

    _set_memory_cached(cache_key, (df_nk_monthly, df_nk))
    return df_nk_monthly.copy(deep=True), df_nk.copy(deep=True)


def get_asset_class_annotations(
    *,
    force_refresh: bool = False,
) -> Dict[str, Tuple[float, float, int, str]]:
    """
    Computes post-1953 historical real return and volatility annotations purely in memory
    for SWR heatmaps (`S&P500`, `5YR U.S. Trs`, `bond - HQ`, `bond - IG`, `Mixed (60/40)`).
    """
    cache_key = ("asset_class_annotations",)
    cached_ann = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_ann is not None:
        return cached_ann

    df_monthly, _ = load_historical_swr_dataset(
        use_monthly_dividends=True,
        force_refresh=force_refresh,
    )
    df_m = df_monthly[df_monthly["date"] >= "1953-04-01"].copy()
    if df_m.empty:
        raise ValueError("No post-1953 monthly observations available to compute asset class annotations.")
    df_m["cpi_rate"] = df_m["cpi"].pct_change().fillna(0.0)
    df_m["ret_baa_corp_duration"] = calculate_bond_returns(
        df_m["yield_baa_corp"].values, maturity_years=20.0, periods_per_year=12.0
    )

    r_sp500 = df_m["ret_bh_factor"] / (1.0 + df_m["cpi_rate"]) - 1.0
    r_5y_treas = (1.0 + df_m["ret_treas_5y_duration"]) / (1.0 + df_m["cpi_rate"]) - 1.0
    nom_6040 = 0.60 * (df_m["ret_bh_factor"] - 1.0) + 0.40 * df_m["ret_treas_5y_duration"]
    r_6040 = (1.0 + nom_6040) / (1.0 + df_m["cpi_rate"]) - 1.0
    r_aaa = (1.0 + df_m["ret_aaa_corp_duration"]) / (1.0 + df_m["cpi_rate"]) - 1.0
    r_baa = (1.0 + df_m["ret_baa_corp_duration"]) / (1.0 + df_m["cpi_rate"]) - 1.0

    def _calc_stats(series: pd.Series) -> Tuple[float, float]:
        mean_ann = ((1.0 + series).prod() ** (12.0 / len(series)) - 1.0) * 100.0
        stdev_ann = series.std() * np.sqrt(12.0) * 100.0
        return round(float(mean_ann), 1), round(float(stdev_ann), 1)

    sp500_ret, sp500_std = _calc_stats(r_sp500)
    treas5y_ret, treas5y_std = _calc_stats(r_5y_treas)
    mix6040_ret, mix6040_std = _calc_stats(r_6040)
    aaa_ret, aaa_std = _calc_stats(r_aaa)
    baa_ret, baa_std = _calc_stats(r_baa)

    annotations: Dict[str, Tuple[float, float, int, str]] = {
        "S&P500": (sp500_ret, sp500_std, 9, "circle,pad=0.3"),
        "5YR U.S. Trs": (treas5y_ret, treas5y_std, 7, "round,pad=0.3"),
        "bond - HQ": (aaa_ret, aaa_std, 7, "round,pad=0.3"),
        "bond - IG": (baa_ret, baa_std, 9, "round,pad=0.3"),
        "Mixed (60/40)": (mix6040_ret, mix6040_std, 9, "round,pad=0.3"),
    }

    _set_memory_cached(cache_key, annotations)
    return copy.deepcopy(annotations)


def calculate_historical_asset_metrics(
    start_date: Optional[str] = None,
    *,
    force_refresh: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes annualized real CAGR and annualized continuous log-return volatility purely in memory
    across core historical asset classes (`sp500`, `treas_5y`, `classic_6040`, `classic_5050`,
    `dynamic_100`, `tbills`).
    """
    cache_key = ("historical_asset_metrics", start_date or "")
    cached_metrics = _get_memory_cached(cache_key, force_refresh=force_refresh)
    if cached_metrics is not None:
        return cached_metrics

    df_m, _ = load_historical_swr_dataset(force_refresh=force_refresh)
    df_m["cpi_rate"] = df_m["cpi"].pct_change().fillna(0.0)
    if start_date:
        df_m = df_m[df_m["date"] >= start_date].copy()
    else:
        if len(df_m) > 1 and df_m.iloc[0]["ret_bh_factor"] == 1.0:
            df_m = df_m.iloc[1:].copy()
        else:
            df_m = df_m.copy()

    if df_m.empty:
        raise ValueError(f"No historical monthly observations available for start_date={start_date!r}.")

    years_hist = len(df_m) / 12.0
    start_year = int(df_m["date"].min().year)
    start_month = int(df_m["date"].min().month)
    end_year = int(df_m["date"].max().year)
    end_month = int(df_m["date"].max().month)
    start_month_name = df_m["date"].min().strftime("%b")
    end_month_name = df_m["date"].max().strftime("%b")
    span_str = f"({start_year}–{end_year})"

    assets = {
        "sp500": {
            "name": f"S&P 500 Equities {span_str}",
            "ret_nominal": df_m["ret_bh_factor"] - 1.0,
        },
        "treas_5y": {
            "name": f"5-Year U.S. Treasuries {span_str}",
            "ret_nominal": df_m["ret_treas_5y_duration"],
        },
        "classic_6040": {
            "name": f"Classic 60/40 Portfolio {span_str}",
            "ret_nominal": 0.60 * (df_m["ret_bh_factor"] - 1.0) + 0.40 * df_m["ret_treas_5y_duration"],
        },
        "classic_5050": {
            "name": f"Classic 50/50 (Bengen) {span_str}",
            "ret_nominal": 0.50 * (df_m["ret_bh_factor"] - 1.0) + 0.50 * df_m["ret_treas_5y_duration"],
        },
        "dynamic_100": {
            "name": f"Dynamic 100% Equity (Multi-Moving Average (MMA)) {span_str}",
            "ret_nominal": df_m["ret_er_mma_factor"] - 1.0,
        },
        "tbills": {
            "name": f"3-Month T-Bills / Cash {span_str}",
            "ret_nominal": df_m["ret_rf"],
        },
    }

    metrics: Dict[str, Dict[str, Any]] = {}
    for key, info in assets.items():
        nom = info["ret_nominal"]
        r_real = (1.0 + nom) / (1.0 + df_m["cpi_rate"]) - 1.0
        cagr = float((np.prod(1.0 + r_real) ** (1.0 / years_hist)) - 1.0)
        vol = float(np.std(np.log(1.0 + r_real)) * np.sqrt(12.0))
        metrics[key] = {
            "name": info["name"],
            "cagr": round(cagr, 4),
            "vol": round(vol, 4),
            "years": round(years_hist, 1),
            "start_year": start_year,
            "start_month": start_month,
            "start_month_name": start_month_name,
            "end_year": end_year,
            "end_month": end_month,
            "end_month_name": end_month_name,
            "timeframe_str": f"{start_month_name} {start_year}–{end_month_name} {end_year} ({years_hist:.1f} Years)",
        }

    _set_memory_cached(cache_key, metrics)
    return copy.deepcopy(metrics)
