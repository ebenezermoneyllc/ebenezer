"""
Standalone Plotly chart generator for the "historical-stock-vs-bond-mean-reversion" guide.

Computes trailing total-return spreads, dispersion collapse, AR(1) half-life,
forward 3-year mean-reversion quintiles, and rolling Sharpe/Sortino spreads
across U.S. Stocks (S&P 500 Total Return) and Bonds (3M Cash, 5Y Treasuries,
20Y Treasuries, Moody's AAA & BAA Corporates) from 1928 through 2026.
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

from ebenezer.finance.core import (
    calculate_bond_returns,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)
from ebenezer.finance.historical_data import load_historical_swr_dataset
from scripts.guides._chart_helpers import (
    ASSET_BOND,
    ASSET_STOCK,
    COLOR_GRID,
    COLOR_GRID_SUBTLE,
    COLOR_ZERO_LINE,
    CONE_ANNOTATION,
    CONE_P10_LINE,
    CONE_TARGET_FI,
    STRATEGY_ALT_MODERATE,
    STRATEGY_ALT_VARIANT,
    STRATEGY_BENCHMARK_BALANCED,
    base_layout,
    parse_guide_cli_args,
)

SLUG = "historical-stock-vs-bond-mean-reversion"
CHARTS_OUTPUT_PATH = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"


def compute_guide_metrics(
    end_date: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    df_m, _ = load_historical_swr_dataset(use_monthly_dividends=True)
    df_m = df_m.copy()
    df_m["date"] = pd.to_datetime(df_m["date"])
    df_m = df_m.sort_values("date").reset_index(drop=True)
    if end_date is not None:
        cutoff_ts = pd.Timestamp(end_date).normalize()
        month_ends = df_m["date"].dt.to_period("M").dt.end_time.dt.normalize()
        df_m = df_m[month_ends <= cutoff_ts].copy().reset_index(drop=True)
        if df_m.empty:
            raise ValueError(f"No completed macro months available on or before {end_date!r}.")

    # Monthly total returns
    df_m["ret_sp500"] = df_m["ret_bh_factor"] - 1.0
    df_m["ret_cash_3m"] = df_m["ret_rf"]
    df_m["ret_treas_5y"] = calculate_bond_returns(
        df_m["yield_treas_5y"].values, maturity_years=5.0, periods_per_year=12.0
    )
    df_m["ret_treas_20y"] = calculate_bond_returns(
        df_m["yield_treas_20y"].values, maturity_years=20.0, periods_per_year=12.0
    )
    df_m["ret_corp_aaa"] = calculate_bond_returns(
        df_m["yield_aaa_corp"].values, maturity_years=20.0, periods_per_year=12.0
    )
    df_m["ret_corp_baa"] = calculate_bond_returns(
        df_m["yield_baa_corp"].values, maturity_years=20.0, periods_per_year=12.0
    )

    assets = {
        "Cash_3M": "ret_cash_3m",
        "Treasury_5Y": "ret_treas_5y",
        "Treasury_20Y": "ret_treas_20y",
        "Corp_AAA": "ret_corp_aaa",
        "Corp_BAA": "ret_corp_baa",
    }

    df_m["idx_sp500"] = np.cumprod(1.0 + df_m["ret_sp500"])
    for name, col in assets.items():
        df_m[f"idx_{name}"] = np.cumprod(1.0 + df_m[col])

    lookbacks: List[Tuple[str, int]] = [
        ("3M", 3),
        ("6M", 6),
        ("1Y", 12),
        ("3Y", 36),
        ("5Y", 60),
        ("10Y", 120),
    ]

    table_offsets: Dict[str, Dict[str, float]] = {a: {} for a in assets}
    table_ratios: Dict[str, Dict[str, float]] = {a: {} for a in assets}
    treas5y_dispersion: List[float] = []
    treas5y_win_rates: List[float] = []
    treas5y_half_lives: Dict[str, float] = {}

    for lb_label, months in lookbacks:
        sp_cagr = (df_m["idx_sp500"] / df_m["idx_sp500"].shift(months)) ** (12.0 / months) - 1.0
        for asset_name in assets:
            b_cagr = (df_m[f"idx_{asset_name}"] / df_m[f"idx_{asset_name}"].shift(months)) ** (12.0 / months) - 1.0
            offset_pct = ((sp_cagr - b_cagr) * 100.0).dropna()
            ratio_s = ((1.0 + sp_cagr) / (1.0 + b_cagr)).dropna()

            table_offsets[asset_name][lb_label] = round(float(offset_pct.median()), 2)
            table_ratios[asset_name][lb_label] = round(float(ratio_s.median()), 3)

            if asset_name == "Treasury_5Y":
                treas5y_dispersion.append(round(float(offset_pct.std()), 2))
                treas5y_win_rates.append(round(float((offset_pct > 0.0).mean() * 100.0), 1))
                y_vals = offset_pct.to_numpy(dtype=float)
                slope = float(np.polyfit(y_vals[:-1], y_vals[1:] - y_vals[:-1], 1)[0])
                hl = -math.log(2.0) / math.log(1.0 + slope) if -1.0 < slope < 0.0 else 0.0
                treas5y_half_lives[lb_label] = round(hl, 1)

    # Chart 1: Historical Trailing Total Return Spread Time Series (3Y, 5Y, 10Y vs. 5Y Treasuries + 5Y vs. 20Y/BAA)
    sp_3y = (df_m["idx_sp500"] / df_m["idx_sp500"].shift(36)) ** (12.0 / 36.0) - 1.0
    b5_3y = (df_m["idx_Treasury_5Y"] / df_m["idx_Treasury_5Y"].shift(36)) ** (12.0 / 36.0) - 1.0
    sp_5y = (df_m["idx_sp500"] / df_m["idx_sp500"].shift(60)) ** (12.0 / 60.0) - 1.0
    b5_5y = (df_m["idx_Treasury_5Y"] / df_m["idx_Treasury_5Y"].shift(60)) ** (12.0 / 60.0) - 1.0
    b20_5y = (df_m["idx_Treasury_20Y"] / df_m["idx_Treasury_20Y"].shift(60)) ** (12.0 / 60.0) - 1.0
    sp_10y = (df_m["idx_sp500"] / df_m["idx_sp500"].shift(120)) ** (12.0 / 120.0) - 1.0
    b5_10y = (df_m["idx_Treasury_5Y"] / df_m["idx_Treasury_5Y"].shift(120)) ** (12.0 / 120.0) - 1.0

    s3 = ((sp_3y - b5_3y) * 100.0).dropna()
    s5 = ((sp_5y - b5_5y) * 100.0).dropna()
    s5_20y = ((sp_5y - b20_5y) * 100.0).dropna()
    s10 = ((sp_10y - b5_10y) * 100.0).dropna()
    eq_10y_median = table_offsets["Treasury_5Y"]["10Y"]

    end_year = int(df_m["date"].iloc[-1].year)
    chart_timeline: Dict[str, Any] = {
        "title": f"Trailing Annualized Total Return Spread: S&P 500 Minus Treasuries (1931–{end_year})",
        "subtitle": f"Rolling 3-year, 5-year, and 10-year excess CAGR (%) with +{eq_10y_median:.2f}%/yr 10-year median equilibrium",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "3Y Spread vs. 5Y Treasuries",
                "x": df_m.loc[s3.index, "date"].dt.strftime("%Y-%m-%d").tolist(),
                "y": [round(float(v), 2) for v in s3.values],
                "line": {"color": CONE_ANNOTATION, "width": 1.3},
                "hovertemplate": "3Y Spread (vs. 5Y Treas): %{y:+.2f}%/yr<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "5Y Spread vs. 5Y Treasuries",
                "x": df_m.loc[s5.index, "date"].dt.strftime("%Y-%m-%d").tolist(),
                "y": [round(float(v), 2) for v in s5.values],
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.1},
                "hovertemplate": "5Y Spread (vs. 5Y Treas): %{y:+.2f}%/yr<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "5Y Spread vs. 20Y Treasuries",
                "x": df_m.loc[s5_20y.index, "date"].dt.strftime("%Y-%m-%d").tolist(),
                "y": [round(float(v), 2) for v in s5_20y.values],
                "line": {"color": CONE_P10_LINE, "width": 1.7, "dash": "dot"},
                "hovertemplate": "5Y Spread (vs. 20Y Treas): %{y:+.2f}%/yr<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "10Y Spread vs. 5Y Treasuries (Long-Term Trend)",
                "x": df_m.loc[s10.index, "date"].dt.strftime("%Y-%m-%d").tolist(),
                "y": [round(float(v), 2) for v in s10.values],
                "line": {"color": ASSET_STOCK, "width": 2.7},
                "hovertemplate": "10Y Spread (vs. 5Y Treas): %{y:+.2f}%/yr<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"10Y Median Equilibrium (+{eq_10y_median:.2f}%/yr)",
                "x": [
                    df_m.loc[s3.index[0], "date"].strftime("%Y-%m-%d"),
                    df_m.loc[s3.index[-1], "date"].strftime("%Y-%m-%d"),
                ],
                "y": [eq_10y_median, eq_10y_median],
                "line": {"color": CONE_TARGET_FI, "width": 1.6, "dash": "dash"},
                "hovertemplate": f"10Y Equilibrium: +{eq_10y_median:.2f}%/yr<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Date", "gridcolor": COLOR_GRID_SUBTLE},
            yaxis={
                "title": "Annualized Return Spread (% CAGR)",
                "ticksuffix": "%",
                "zeroline": True,
                "zerolinecolor": COLOR_ZERO_LINE,
                "gridcolor": COLOR_GRID,
            },
            height=400,
            margin={"l": 60, "r": 24, "t": 44, "b": 44},
        ),
    }

    # Chart 2: Dispersion Collapse & Equity Win Rate by Horizon (3M to 10Y)
    lb_names = [lb[0] for lb in lookbacks]
    disp_drop_pct = round((1.0 - treas5y_dispersion[-1] / treas5y_dispersion[0]) * 100.0, 1)
    disp_layout = base_layout(
        xaxis={"title": "Rolling Holding Horizon", "type": "category", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "Spread Standard Deviation (%)",
            "ticksuffix": "%",
            "range": [0, max(treas5y_dispersion) * 1.18],
            "gridcolor": COLOR_GRID,
        },
        height=380,
        margin={"l": 60, "r": 60, "t": 44, "b": 44},
    )
    disp_layout["yaxis2"] = {
        "title": "Stock Win Rate (%)",
        "ticksuffix": "%",
        "overlaying": "y",
        "side": "right",
        "range": [45, 95],
        "showgrid": False,
    }
    chart_dispersion: Dict[str, Any] = {
        "title": f"Dispersion Collapse (-{disp_drop_pct:.0f}% Volatility) & Stock Win Rate Across Horizons",
        "subtitle": "S&P 500 minus 5-Year Treasury spread standard deviation (%) vs. percentage of windows stocks outperform",
        "data": [
            {
                "type": "bar",
                "name": "Spread Volatility (Std Dev, %)",
                "x": lb_names,
                "y": treas5y_dispersion,
                "yaxis": "y",
                "marker": {"color": STRATEGY_BENCHMARK_BALANCED},
                "text": [f"{v:.1f}%" for v in treas5y_dispersion],
                "textposition": "outside",
                "hovertemplate": "%{x} Spread Std Dev: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers+text",
                "name": "Stock Win Rate vs. 5Y Treasuries (%)",
                "x": lb_names,
                "y": treas5y_win_rates,
                "yaxis": "y2",
                "text": [f"{v:.1f}%" for v in treas5y_win_rates],
                "textposition": "top center",
                "line": {"color": ASSET_STOCK, "width": 2.6},
                "marker": {"size": 8, "color": ASSET_STOCK},
                "hovertemplate": "%{x} Stock Win Rate: %{y:.1f}%<extra></extra>",
            },
        ],
        "layout": disp_layout,
    }

    # Chart 3: Predictive "Rubber Band" Mean Reversion (3Y Trailing Quintile -> 3Y Forward Spread)
    l_pred = 36
    trail_sp = (df_m["idx_sp500"] / df_m["idx_sp500"].shift(l_pred)) ** (12.0 / l_pred) - 1.0
    trail_b5 = (df_m["idx_Treasury_5Y"] / df_m["idx_Treasury_5Y"].shift(l_pred)) ** (12.0 / l_pred) - 1.0
    trailing_3y = (trail_sp - trail_b5) * 100.0

    fwd_sp = (df_m["idx_sp500"].shift(-l_pred) / df_m["idx_sp500"]) ** (12.0 / l_pred) - 1.0
    fwd_b5 = (df_m["idx_Treasury_5Y"].shift(-l_pred) / df_m["idx_Treasury_5Y"]) ** (12.0 / l_pred) - 1.0
    forward_3y = (fwd_sp - fwd_b5) * 100.0

    pred_df = pd.DataFrame({"trailing": trailing_3y, "forward": forward_3y}).dropna()
    q_labels = [
        "Q1: Deep Equity Lag",
        "Q2: Mild Lag",
        "Q3: Near Equilibrium",
        "Q4: Strong Equity Lead",
        "Q5: Extreme Lead",
    ]
    pred_df["quintile"] = pd.qcut(pred_df["trailing"], 5, labels=q_labels)

    q_fwd_medians: List[float] = []
    q_trail_medians: List[float] = []
    q_win_rates: List[float] = []
    quintile_details: Dict[str, Dict[str, Any]] = {}

    for ql in q_labels:
        sub = pred_df[pred_df["quintile"] == ql]
        f_med = round(float(sub["forward"].median()), 2)
        t_med = round(float(sub["trailing"].median()), 2)
        w_pct = round(float((sub["forward"] > 0.0).mean() * 100.0), 1)
        q_fwd_medians.append(f_med)
        q_trail_medians.append(t_med)
        q_win_rates.append(w_pct)
        quintile_details[ql] = {
            "trailing_median_pct": t_med,
            "trailing_min_pct": round(float(sub["trailing"].min()), 1),
            "trailing_max_pct": round(float(sub["trailing"].max()), 1),
            "forward_median_pct": f_med,
            "forward_mean_pct": round(float(sub["forward"].mean()), 2),
            "forward_win_rate_pct": w_pct,
        }

    quint_layout = base_layout(
        xaxis={"title": "Trailing 3-Year Spread Quintile (Stocks Minus 5Y Treasuries)", "type": "category"},
        yaxis={
            "title": "Forward 3Y Median Spread (%/yr)",
            "ticksuffix": "%",
            "range": [0, max(q_fwd_medians) * 1.25],
            "gridcolor": COLOR_GRID,
        },
        height=380,
        margin={"l": 60, "r": 60, "t": 44, "b": 48},
    )
    quint_layout["yaxis2"] = {
        "title": "Forward Win Rate (%)",
        "ticksuffix": "%",
        "overlaying": "y",
        "side": "right",
        "range": [50, 90],
        "showgrid": False,
    }
    chart_quintiles: Dict[str, Any] = {
        "title": "Predictive Mean Reversion: Forward 3-Year Excess Return by Trailing 3-Year Quintile",
        "subtitle": "Subsequent 3-year S&P 500 minus 5Y Treasury annualized spread (%) and forward equity win rate (%)",
        "data": [
            {
                "type": "bar",
                "name": "Median Forward 3Y Spread (%/yr)",
                "x": q_labels,
                "y": q_fwd_medians,
                "yaxis": "y",
                "marker": {
                    "color": [
                        ASSET_STOCK,
                        STRATEGY_BENCHMARK_BALANCED,
                        CONE_ANNOTATION,
                        CONE_P10_LINE,
                        CONE_TARGET_FI,
                    ]
                },
                "customdata": q_trail_medians,
                "text": [f"{v:+.1f}%/yr" for v in q_fwd_medians],
                "textposition": "outside",
                "hovertemplate": "%{x} (Trailing Median %{customdata:+.1f}%/yr)<br>Forward Median Spread: %{y:+.2f}%/yr<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Forward 3Y Stock Win Rate (%)",
                "x": q_labels,
                "y": q_win_rates,
                "yaxis": "y2",
                "line": {"color": STRATEGY_ALT_VARIANT, "width": 2.4, "dash": "dot"},
                "marker": {"size": 8, "color": STRATEGY_ALT_VARIANT},
                "hovertemplate": "%{x}<br>Forward 3Y Win Rate: %{y:.1f}%<extra></extra>",
            },
        ],
        "layout": quint_layout,
    }

    # Chart 4: Risk-Adjusted Parity (Sharpe & Sortino Win Rates + 10Y Spreads across 5Y Treas, 20Y Treas, BAA Corp)
    df_m["ex_sp"] = df_m["ret_sp500"] - df_m["ret_rf"]
    df_m["ex_b5"] = df_m["ret_treas_5y"] - df_m["ret_rf"]
    df_m["ex_b20"] = df_m["ret_treas_20y"] - df_m["ret_rf"]
    df_m["ex_baa"] = df_m["ret_corp_baa"] - df_m["ret_rf"]

    ra_windows = [("1Y", 12), ("3Y", 36), ("5Y", 60), ("10Y", 120)]
    ra_stats: Dict[str, Dict[str, Dict[str, float]]] = {
        "Treasury_5Y": {},
        "Treasury_20Y": {},
        "Corp_BAA": {},
    }

    ex_arrays = {
        "sp": df_m["ex_sp"].to_numpy(dtype=float),
        "Treasury_5Y": df_m["ex_b5"].to_numpy(dtype=float),
        "Treasury_20Y": df_m["ex_b20"].to_numpy(dtype=float),
        "Corp_BAA": df_m["ex_baa"].to_numpy(dtype=float),
    }

    n_rows = len(df_m)
    for w_label, w_len in ra_windows:
        # Evaluate rolling windows [1..w_len] through [n_rows-w_len..n_rows-1], skipping
        # degenerate row 0 (1-day Dec 1927 initial anchor) and including the final month.
        n_win = max(0, n_rows - w_len)
        sp_sh = np.empty(n_win, dtype=float)
        sp_so = np.empty(n_win, dtype=float)
        for idx, end_i in enumerate(range(w_len + 1, n_rows + 1)):
            seg = ex_arrays["sp"][end_i - w_len : end_i]
            sp_sh[idx] = calculate_sharpe_ratio(seg, risk_free_rate=0.0, periods_per_year=12)
            sp_so[idx] = calculate_sortino_ratio(seg, risk_free_rate=0.0, periods_per_year=12)

        for b_key in ("Treasury_5Y", "Treasury_20Y", "Corp_BAA"):
            b_sh = np.empty(n_win, dtype=float)
            b_so = np.empty(n_win, dtype=float)
            for idx, end_i in enumerate(range(w_len + 1, n_rows + 1)):
                seg = ex_arrays[b_key][end_i - w_len : end_i]
                b_sh[idx] = calculate_sharpe_ratio(seg, risk_free_rate=0.0, periods_per_year=12)
                b_so[idx] = calculate_sortino_ratio(seg, risk_free_rate=0.0, periods_per_year=12)

            sh_diff = sp_sh - b_sh
            so_diff = sp_so - b_so
            ra_stats[b_key][w_label] = {
                "sharpe_median_spread": round(float(np.median(sh_diff)), 2),
                "sharpe_win_rate_pct": round(float(np.mean(sh_diff > 0.0) * 100.0), 1),
                "sortino_median_spread": round(float(np.median(so_diff)), 2),
                "sortino_win_rate_pct": round(float(np.mean(so_diff > 0.0) * 100.0), 1),
            }

    ra_win_labels = [w[0] for w in ra_windows]
    chart_risk_adj: Dict[str, Any] = {
        "title": "Risk-Adjusted Parity: Equity Win Rate on Rolling Sharpe & Sortino Ratios",
        "subtitle": "Percentage of rolling windows where S&P 500 beats 5Y Treasuries, 20Y Treasuries, and BAA Corporates (50% = parity)",
        "data": [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Sharpe Win Rate vs. 5Y Treasuries",
                "x": ra_win_labels,
                "y": [ra_stats["Treasury_5Y"][w]["sharpe_win_rate_pct"] for w in ra_win_labels],
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.5},
                "marker": {"size": 8, "color": STRATEGY_BENCHMARK_BALANCED},
                "hovertemplate": "%{x} Sharpe Win Rate vs. 5Y Treas: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Sortino Win Rate vs. 5Y Treasuries",
                "x": ra_win_labels,
                "y": [ra_stats["Treasury_5Y"][w]["sortino_win_rate_pct"] for w in ra_win_labels],
                "line": {"color": ASSET_STOCK, "width": 2.5, "dash": "dot"},
                "marker": {"size": 8, "color": ASSET_STOCK},
                "hovertemplate": "%{x} Sortino Win Rate vs. 5Y Treas: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Sharpe Win Rate vs. 20Y Treasuries",
                "x": ra_win_labels,
                "y": [ra_stats["Treasury_20Y"][w]["sharpe_win_rate_pct"] for w in ra_win_labels],
                "line": {"color": STRATEGY_ALT_MODERATE, "width": 2.3},
                "marker": {"size": 8, "color": STRATEGY_ALT_MODERATE},
                "hovertemplate": "%{x} Sharpe Win Rate vs. 20Y Treas: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Sharpe Win Rate vs. BAA Corporates",
                "x": ra_win_labels,
                "y": [ra_stats["Corp_BAA"][w]["sharpe_win_rate_pct"] for w in ra_win_labels],
                "line": {"color": ASSET_BOND, "width": 2.3},
                "marker": {"size": 8, "color": ASSET_BOND},
                "hovertemplate": "%{x} Sharpe Win Rate vs. BAA Corp: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "50/50 Risk-Adjusted Parity Line",
                "x": [ra_win_labels[0], ra_win_labels[-1]],
                "y": [50.0, 50.0],
                "line": {"color": CONE_ANNOTATION, "width": 1.4, "dash": "dash"},
                "hovertemplate": "Exact Parity: 50.0%<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Rolling Evaluation Window", "type": "category", "gridcolor": COLOR_GRID_SUBTLE},
            yaxis={
                "title": "Periods Stocks Beat Bonds (%)",
                "ticksuffix": "%",
                "range": [35, 70],
                "gridcolor": COLOR_GRID,
            },
            height=380,
            margin={"l": 60, "r": 24, "t": 44, "b": 44},
        ),
    }

    charts = {
        "trailing_return_spread_timeline": chart_timeline,
        "horizon_dispersion_and_win_rate": chart_dispersion,
        "forward_mean_reversion_quintiles": chart_quintiles,
        "risk_adjusted_sharpe_sortino_parity": chart_risk_adj,
    }
    summary = {
        "date_start": df_m["date"].iloc[0].strftime("%Y-%m"),
        "date_end": df_m["date"].iloc[-1].strftime("%Y-%m"),
        "months": len(df_m),
        "median_offsets_pct": table_offsets,
        "median_ratios": table_ratios,
        "treas5y_dispersion_pct": dict(zip(lb_names, treas5y_dispersion)),
        "treas5y_win_rate_pct": dict(zip(lb_names, treas5y_win_rates)),
        "treas5y_half_life_months": treas5y_half_lives,
        "disp_drop_pct": disp_drop_pct,
        "quintile_details": quintile_details,
        "risk_adjusted": ra_stats,
    }
    return charts, summary


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Returns the validated Plotly chart dictionary for `historical-stock-vs-bond-mean-reversion`."""
    charts, _ = compute_guide_metrics(end_date=end_date)
    return charts


def main() -> None:
    end_date = parse_guide_cli_args("Generate charts for historical-stock-vs-bond-mean-reversion.")
    charts, summary = compute_guide_metrics(end_date=end_date)
    CHARTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHARTS_OUTPUT_PATH.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
