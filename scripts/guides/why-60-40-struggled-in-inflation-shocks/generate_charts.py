"""
Standalone Plotly chart generator for the "why-60-40-struggled-in-inflation-shocks" guide.

Computes all figures strictly from bundled local datasets:
1. 73-year FRED/Shiller monthly Treasury & corporate bond correlation matrix (1953–2026)
2. Modern ETF daily 252-day rolling correlation matrix (`BIL`, `SHY`, `VTIP`, `AGG`, `BND`, `BNDX`, `IEF`, `TLT` vs. `SPY`)
3. Inflation-adjusted (real) underwater drawdowns across 60/40 bond sleeve choices (1953–2026)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ebenezer.finance.core import calculate_bond_returns, calculate_drawdown, calculate_max_drawdown
from ebenezer.finance.historical_data import (
    load_fred_public_data,
    load_historical_swr_dataset,
)
from ebenezer.market_data import load_in_memory_eod_dataset
from scripts.guides._chart_helpers import (
    ASSET_CASH,
    COLOR_BORDER_STRONG,
    COLOR_GRID,
    COLOR_GRID_SUBTLE,
    COLOR_SURFACE_MUTED,
    COLOR_ZERO_LINE,
    CONE_SHOCK_MEDIAN,
    CORRELATION_HEATMAP_COLORSCALE,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_TREND_MMA,
    base_layout,
    hex_to_rgba,
    parse_guide_cli_args,
)

SLUG = "why-60-40-struggled-in-inflation-shocks"
CHARTS_OUTPUT_PATH = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"


def _clean_optional_float(val: Any, digits: int = 3) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    fv = float(val)
    if not math.isfinite(fv):
        return None
    return round(fv, digits)


def _slice_monthly_df_to_end_date(df: pd.DataFrame, end_date: Optional[str]) -> pd.DataFrame:
    if end_date is None:
        return df
    cutoff_ts = pd.Timestamp(end_date).normalize()
    month_ends = df["date"].dt.to_period("M").dt.end_time.dt.normalize()
    out = df[month_ends <= cutoff_ts].copy().reset_index(drop=True)
    if out.empty:
        raise ValueError(f"No completed macro months available on or before {end_date!r}.")
    return out


def _build_macro_correlation_data(
    end_date: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Builds the 1953–2026 monthly stock-bond correlation heatmap and real 60/40 return frame."""
    df_monthly, _ = load_historical_swr_dataset(use_monthly_dividends=True)
    df = df_monthly.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = _slice_monthly_df_to_end_date(df, end_date)
    df["yr"] = df["date"].dt.year
    df["mo"] = df["date"].dt.month
    df["ret_sp500"] = df["ret_bh_factor"] - 1.0

    for sid, col_name in (("GS1", "yield_1y"), ("GS3", "yield_3y"), ("GS10", "yield_10y")):
        fred_df = load_fred_public_data(sid)
        fred_df["date"] = pd.to_datetime(fred_df["date"])
        if end_date is not None:
            fred_df = fred_df[fred_df["date"] <= pd.Timestamp(end_date)].copy()
        fred_df["yr"] = fred_df["date"].dt.year
        fred_df["mo"] = fred_df["date"].dt.month
        df = df.merge(
            fred_df[["yr", "mo", "value"]].rename(columns={"value": col_name}),
            on=["yr", "mo"],
            how="left",
        )

    # U.S. Treasury discontinued 20Y constant-maturity series between Jan 1987 and Sep 1993.
    # Mask yields across the discontinuation window before pricing so Oct 1993 resumption does
    # not synthesize a phantom 7-year single-month price jump from forward-filled Dec 1986 yields.
    df_corr_src = df[df["date"] >= "1953-04-01"].sort_values("date").reset_index(drop=True)
    discont_sub = (df_corr_src["date"] >= "1987-01-01") & (df_corr_src["date"] <= "1993-09-30")
    discont_ret_mask = (df_corr_src["date"] >= "1987-01-01") & (df_corr_src["date"] <= "1993-10-31")

    df_corr_src["ret_3m"] = df_corr_src["ret_rf"]
    df_corr_src["ret_1y"] = calculate_bond_returns(
        df_corr_src["yield_1y"].values, maturity_years=1.0, periods_per_year=12.0
    )
    df_corr_src["ret_3y"] = calculate_bond_returns(
        df_corr_src["yield_3y"].values, maturity_years=3.0, periods_per_year=12.0
    )
    df_corr_src["ret_5y"] = calculate_bond_returns(
        df_corr_src["yield_treas_5y"].values, maturity_years=5.0, periods_per_year=12.0
    )
    df_corr_src["ret_10y"] = calculate_bond_returns(
        df_corr_src["yield_10y"].values, maturity_years=10.0, periods_per_year=12.0
    )
    df_corr_src["ret_20y_continuous"] = calculate_bond_returns(
        df_corr_src["yield_treas_20y"].values, maturity_years=20.0, periods_per_year=12.0
    )
    yield_20y_gapped = df_corr_src["yield_treas_20y"].astype(float).copy()
    yield_20y_gapped.loc[discont_sub] = np.nan
    ret_20y_gapped = pd.Series(
        calculate_bond_returns(yield_20y_gapped.values, maturity_years=20.0, periods_per_year=12.0),
        index=df_corr_src.index,
    )
    ret_20y_gapped.loc[discont_ret_mask] = np.nan
    df_corr_src["ret_20y"] = ret_20y_gapped
    df_corr_src["ret_corp_aaa"] = calculate_bond_returns(
        df_corr_src["yield_aaa_corp"].values, maturity_years=20.0, periods_per_year=12.0
    )
    df_corr_src["ret_corp_baa"] = calculate_bond_returns(
        df_corr_src["yield_baa_corp"].values, maturity_years=20.0, periods_per_year=12.0
    )

    macro_assets = [
        {"col": "ret_3m", "label": "3M T-Bills (0.25Y)"},
        {"col": "ret_1y", "label": "1Y Treasury (1.0Y)"},
        {"col": "ret_3y", "label": "3Y Treasury (2.7Y)"},
        {"col": "ret_5y", "label": "5Y Treasury (4.5Y)"},
        {"col": "ret_10y", "label": "10Y Treasury (8.5Y)"},
        {"col": "ret_corp_baa", "label": "Moody's Baa Corp (13Y)"},
        {"col": "ret_corp_aaa", "label": "Moody's Aaa Corp (14Y)"},
        {"col": "ret_20y", "label": "20Y Treasury (16Y)"},
    ]

    dates_str = df_corr_src["date"].dt.strftime("%Y-%m-%d").tolist()
    years_arr = df_corr_src["date"].dt.year.to_numpy()
    y_labels = [a["label"] for a in macro_assets]
    z_matrix: List[List[Optional[float]]] = []
    macro_stats: Dict[str, Dict[str, float]] = {}

    sp_s = df_corr_src["ret_sp500"]
    for asset in macro_assets:
        r_series = df_corr_src[asset["col"]].rolling(window=12, min_periods=6).corr(sp_s)
        z_row = [_clean_optional_float(v, 3) for v in r_series.values]
        z_matrix.append(z_row)

        macro_stats[asset["label"]] = {
            "mean_full": round(float(r_series.mean()), 2),
            "mean_1970s": round(float(r_series[(years_arr >= 1970) & (years_arr <= 1979)].mean()), 2),
            "mean_2008": round(float(r_series[years_arr == 2008].mean()), 2),
            "mean_2022": round(float(r_series[years_arr == 2022].mean()), 2),
        }

    end_year = int(df_corr_src["date"].iloc[-1].year)
    macro_layout = base_layout(
        xaxis={"title": "Date", "gridcolor": COLOR_BORDER_STRONG},
        yaxis={"title": "", "automargin": True},
        hovermode="closest",
        height=420,
        margin={"l": 168, "r": 28, "t": 36, "b": 44},
    )
    macro_layout["plot_bgcolor"] = COLOR_SURFACE_MUTED
    chart_macro = {
        "title": f"Historical Stock-Bond Rolling 12-Month Correlation by Duration (1953–{end_year})",
        "subtitle": "Blue = Negative correlation (bonds cushion stock drops) · Red = Positive correlation (stocks and bonds fall together)",
        "data": [
            {
                "type": "heatmap",
                "x": dates_str,
                "y": y_labels,
                "z": z_matrix,
                "zmin": -1.0,
                "zmax": 1.0,
                "colorscale": CORRELATION_HEATMAP_COLORSCALE,
                "hoverongaps": False,
                "colorbar": {"title": "Corr (r)", "tickvals": [-1.0, -0.5, 0.0, 0.5, 1.0]},
                "hovertemplate": "%{y}<br>%{x}: r = %{z:+.2f}<extra></extra>",
            }
        ],
        "layout": macro_layout,
    }
    return chart_macro, macro_stats, df_corr_src


def _build_etf_correlation_chart(
    end_date: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Builds the 252-trading-day rolling correlation heatmap across fixed-income ETFs vs. SPY."""
    etf_specs = [
        ("BIL", "BIL (1–3M T-Bills, 0.15Y)"),
        ("SHY", "SHY (1–3Y Treasury, 1.9Y)"),
        ("VTIP", "VTIP (0–5Y TIPS, 2.4Y)"),
        ("AGG", "AGG (U.S. Aggregate, 6.0Y)"),
        ("BND", "BND (Total Bond Mkt, 6.1Y)"),
        ("BNDX", "BNDX (Intl Hedged Bond, 7.0Y)"),
        ("IEF", "IEF (7–10Y Treasury, 7.5Y)"),
        ("TLT", "TLT (20Y+ Treasury, 17.5Y)"),
    ]
    bundle = load_in_memory_eod_dataset(["SPY", *(s[0] for s in etf_specs)], end_date=end_date)

    series_map: Dict[str, pd.Series] = {}
    for sym in ["SPY"] + [s[0] for s in etf_specs]:
        bars = bundle["tickers"].get(sym)
        if not bars:
            raise ValueError(f"Required ETF '{sym}' missing from bundled EOD dataset.")
        dts = pd.to_datetime([str(b[0]) for b in bars])
        acls = [float(b[3]) for b in bars]
        series_map[sym] = pd.Series(acls, index=dts).sort_index()

    df_px = pd.DataFrame(series_map).sort_index()
    df_ret = df_px.pct_change()
    first_bond_dt = df_px[[s[0] for s in etf_specs]].dropna(how="all").index.min()
    df_ret = df_ret[df_ret.index >= first_bond_dt].copy()

    spy_ret = df_ret["SPY"]
    daily_corr: Dict[str, pd.Series] = {}
    etf_stats: Dict[str, Dict[str, float]] = {}

    for sym, label in etf_specs:
        c_series = df_ret[sym].rolling(window=252, min_periods=126).corr(spy_ret)
        daily_corr[label] = c_series
        valid = c_series.dropna()
        yrs = c_series.index.year
        recent_slice = c_series[yrs >= 2025].dropna()
        etf_stats[sym] = {
            "label": label,
            "inception_mean": round(float(valid.mean()), 2) if len(valid) > 0 else 0.0,
            "covid_2020_mean": round(float(c_series[yrs == 2020].mean()), 2) if (yrs == 2020).any() else 0.0,
            "shock_2022_mean": round(float(c_series[yrs == 2022].mean()), 2) if (yrs == 2022).any() else 0.0,
            "recent_2025_2026_mean": round(float(recent_slice.mean()), 2) if len(recent_slice) > 0 else 0.0,
        }

    # Sample month-end observations for compact JSON delivery
    corr_df = pd.DataFrame(daily_corr)
    corr_monthly = corr_df.resample("ME").last()
    corr_monthly = corr_monthly.dropna(how="all")

    x_dates = corr_monthly.index.strftime("%Y-%m-%d").tolist()
    y_labels = [s[1] for s in etf_specs]
    z_matrix = [
        [_clean_optional_float(v, 3) for v in corr_monthly[lbl].values]
        for lbl in y_labels
    ]

    # Compute calendar-year 2008 and 2022 total returns for key ETFs
    yr_2022_ret: Dict[str, float] = {}
    for sym in ("SPY", "TLT", "IEF", "BND", "AGG", "VTIP", "SHY", "BIL"):
        s_22 = df_px[sym][(df_px.index >= "2021-12-31") & (df_px.index <= "2022-12-31")].dropna()
        yr_2022_ret[sym] = (
            round((float(s_22.iloc[-1]) / float(s_22.iloc[0]) - 1.0) * 100.0, 2)
            if len(s_22) >= 2
            else 0.0
        )
    s_tlt_08 = df_px["TLT"][(df_px.index >= "2007-12-31") & (df_px.index <= "2008-12-31")].dropna()
    tlt_2008_ret = (
        round((float(s_tlt_08.iloc[-1]) / float(s_tlt_08.iloc[0]) - 1.0) * 100.0, 2)
        if len(s_tlt_08) >= 2
        else 0.0
    )

    end_year = int(corr_monthly.index[-1].year)
    etf_layout = base_layout(
        xaxis={"title": "Date (Gray = Pre-ETF Inception)", "gridcolor": COLOR_BORDER_STRONG},
        yaxis={"title": "", "automargin": True},
        hovermode="closest",
        height=410,
        margin={"l": 195, "r": 28, "t": 36, "b": 44},
    )
    etf_layout["plot_bgcolor"] = COLOR_SURFACE_MUTED
    chart_etf = {
        "title": f"Modern Bond & TIPS ETF Rolling 252-Day Correlation vs. SPY (2003–{end_year})",
        "subtitle": "Daily total-return correlation across T-Bills (BIL), short TIPS (VTIP), aggregate bonds (BND, AGG), and Treasuries (SHY, IEF, TLT)",
        "data": [
            {
                "type": "heatmap",
                "x": x_dates,
                "y": y_labels,
                "z": z_matrix,
                "zmin": -1.0,
                "zmax": 1.0,
                "colorscale": CORRELATION_HEATMAP_COLORSCALE,
                "hoverongaps": False,
                "colorbar": {"title": "Corr (r)", "tickvals": [-1.0, -0.5, 0.0, 0.5, 1.0]},
                "hovertemplate": "%{y}<br>%{x}: r = %{z:+.2f}<extra></extra>",
            }
        ],
        "layout": etf_layout,
    }
    return chart_etf, {"etf_correlations": etf_stats, "returns_2022_pct": yr_2022_ret, "tlt_2008_pct": tlt_2008_ret}


def _build_sixty_forty_real_drawdown_chart(
    df_corr_src: pd.DataFrame,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Builds the inflation-adjusted (real) underwater drawdown chart for 60/40 variants (1953–2026)."""
    df = df_corr_src.copy()
    cpi_rate = df["cpi"].pct_change().fillna(0.0).values

    sp_nom = df["ret_sp500"].values
    sp_mma_nom = df["ret_er_mma_factor"].values - 1.0
    b5_nom = df["ret_5y"].values
    b20_nom = df["ret_20y_continuous"].values
    cash_nom = df["ret_3m"].values
    b5_mma_nom = (
        df["bond_exposure"].values * b5_nom
        + (1.0 - df["bond_exposure"].values) * cash_nom
    )

    port_nom = {
        "60/40 (20Y Long Treasury)": 0.60 * sp_nom + 0.40 * b20_nom,
        "Classic 60/40 (5Y Treasury)": 0.60 * sp_nom + 0.40 * b5_nom,
        "60/40 (3M T-Bill Cash Ballast)": 0.60 * sp_nom + 0.40 * cash_nom,
        "60/40 + Multi-Moving Average (MMA)": 0.60 * sp_mma_nom + 0.40 * b5_mma_nom,
    }

    dates_str = df["date"].dt.strftime("%Y-%m-%d").tolist()
    dd_summary: Dict[str, Dict[str, float]] = {}
    traces: List[Dict[str, Any]] = []
    colors = {
        "60/40 (20Y Long Treasury)": CONE_SHOCK_MEDIAN,
        "Classic 60/40 (5Y Treasury)": STRATEGY_BENCHMARK_BALANCED,
        "60/40 (3M T-Bill Cash Ballast)": ASSET_CASH,
        "60/40 + Multi-Moving Average (MMA)": STRATEGY_TREND_MMA,
    }

    years_span = len(df) / 12.0
    mask_70s = (df["date"] >= "1972-12-01") & (df["date"] <= "1982-12-31")
    mask_22 = (df["date"] >= "2021-12-01") & (df["date"] <= "2023-12-31")

    for name, nom_ret in port_nom.items():
        real_ret = (1.0 + nom_ret) / (1.0 + cpi_rate) - 1.0
        real_eq = np.cumprod(1.0 + real_ret)
        dd_pct = calculate_drawdown(real_eq) * 100.0
        real_cagr = (float(real_eq[-1]) ** (1.0 / years_span) - 1.0) * 100.0

        eq_70s = np.cumprod(1.0 + real_ret[mask_70s.values])
        eq_22 = np.cumprod(1.0 + real_ret[mask_22.values])

        dd_summary[name] = {
            "real_cagr_pct": round(real_cagr, 2),
            "max_real_dd_pct": round(float(np.min(dd_pct)), 2),
            "stagflation_70s_real_dd_pct": round(calculate_max_drawdown(eq_70s) * 100.0, 2),
            "inflation_2022_real_dd_pct": round(calculate_max_drawdown(eq_22) * 100.0, 2),
        }

        trace: Dict[str, Any] = {
            "type": "scatter",
            "mode": "lines",
            "name": name,
            "x": dates_str,
            "y": [round(float(v), 2) for v in dd_pct],
            "line": {
                "color": colors[name],
                "width": 2.3 if "MMA" in name or "Classic" in name else 1.8,
                "dash": "dot" if "Cash" in name else "solid",
            },
            "hovertemplate": f"{name}: %{{y:.1f}}%<extra></extra>",
        }
        if "MMA" in name:
            trace["fill"] = "tozeroy"
            trace["fillcolor"] = hex_to_rgba(STRATEGY_TREND_MMA, 0.14)
        traces.append(trace)

    end_year = int(df["date"].iloc[-1].year)
    chart_dd = {
        "title": f"Real Purchasing-Power Drawdowns of 60/40 Portfolios (1953–{end_year})",
        "subtitle": "Inflation-adjusted (CPI) drawdown comparing passive 20Y/5Y Treasury sleeves, 3M T-Bill ballast, and Multi-Moving Average (MMA)",
        "data": traces,
        "layout": base_layout(
            xaxis={"title": "Date", "gridcolor": COLOR_GRID_SUBTLE},
            yaxis={
                "title": "Real Drawdown from Peak (%)",
                "ticksuffix": "%",
                "range": [-50, 2],
                "zeroline": True,
                "zerolinecolor": COLOR_ZERO_LINE,
                "gridcolor": COLOR_GRID,
            },
            height=390,
            margin={"l": 60, "r": 24, "t": 44, "b": 44},
        ),
    }
    return chart_dd, dd_summary


def compute_guide_metrics(
    end_date: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    chart_macro, macro_stats, df_corr_src = _build_macro_correlation_data(end_date=end_date)
    chart_etf, etf_stats = _build_etf_correlation_chart(end_date=end_date)
    chart_dd, dd_stats = _build_sixty_forty_real_drawdown_chart(df_corr_src)

    charts = {
        "macro_stock_bond_correlation_heatmap": chart_macro,
        "modern_etf_correlation_heatmap": chart_etf,
        "sixty_forty_real_drawdown_shocks": chart_dd,
    }
    summary = {
        "macro_stats": macro_stats,
        "etf_stats": etf_stats,
        "sixty_forty_real_drawdowns": dd_stats,
    }
    return charts, summary


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Returns the validated Plotly chart dictionary for `why-60-40-struggled-in-inflation-shocks`."""
    charts, _ = compute_guide_metrics(end_date=end_date)
    return charts


def main() -> None:
    end_date = parse_guide_cli_args("Generate charts for why-60-40-struggled-in-inflation-shocks.")
    charts, summary = compute_guide_metrics(end_date=end_date)
    CHARTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHARTS_OUTPUT_PATH.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
