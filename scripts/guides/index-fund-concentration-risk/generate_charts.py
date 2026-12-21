"""
Standalone Plotly chart generator for the "index-fund-concentration-risk" guide.

Computes all figures from in-memory EOD and static benchmark datasets:
1. `ebenezer.finance.historical_data.load_sp500_top10_constituents`
2. `ebenezer.market_data.load_in_memory_eod_dataset` (`SPY`, `RSP`, `QQQ`, `XLK`)
3. `ebenezer.finance.trade_engine.simulate_ensemble_backtest` and `ebenezer.finance.core`
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ebenezer.config import ColumnNames, StrategyID, TRADING_DAYS_PER_YEAR
from ebenezer.finance.core import (
    calculate_annualized_volatility,
    calculate_cagr,
    calculate_drawdown,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_time_in_market,
)
from ebenezer.finance.historical_data import SLIPPAGE_RATE, load_sp500_top10_constituents
from ebenezer.finance.trade_engine import simulate_ensemble_backtest
from ebenezer.market_data import load_in_memory_eod_dataset
from ebenezer.models import EnsembleParams, StrategyParams
from scripts.guides._chart_helpers import (
    ASSET_CASH,
    ASSET_OTHER,
    ASSET_STOCK,
    COLOR_GRID,
    COLOR_GRID_SUBTLE,
    COLOR_ZERO_LINE,
    CONE_P50_MEDIAN,
    STRATEGY_ALT_VARIANT,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_TREND_MMA,
    base_layout,
    hex_to_rgba,
    parse_guide_cli_args,
)

SLUG = "index-fund-concentration-risk"
CHARTS_OUTPUT_PATH = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"

TECH_PLATFORM_TICKERS = frozenset(
    {"AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "NVDA", "IBM"}
)


def _load_bundled_ticker_df(
    bundle: Dict[str, Any], ticker: str
) -> pd.DataFrame:
    """Extracts a normalized daily DataFrame for `ticker` from the bundled EOD dataset."""
    bars = bundle["tickers"].get(ticker)
    if not bars:
        raise ValueError(f"Required ticker '{ticker}' missing from bundled EOD dataset.")
    rf_by_month: Dict[str, float] = bundle["rf_by_month"]
    fallback_rf = float(rf_by_month[max(rf_by_month.keys())]) if rf_by_month else 0.04

    dates: List[str] = []
    adj_opens: List[float] = []
    adj_closes: List[float] = []
    rf_pcts: List[float] = []

    sorted_months = sorted(rf_by_month.keys())
    for row in bars:
        dt_str = str(row[0])
        ym = dt_str[:7]
        if ym in rf_by_month:
            rf_dec = float(rf_by_month[ym])
        else:
            prior = [m for m in sorted_months if m <= ym]
            rf_dec = float(rf_by_month[prior[-1]]) if prior else fallback_rf
        dates.append(dt_str)
        adj_opens.append(float(row[1]))
        adj_closes.append(float(row[3]))
        rf_pcts.append(rf_dec * 100.0)

    df = pd.DataFrame(
        {
            ColumnNames.DATE: pd.to_datetime(dates),
            ColumnNames.ADJ_OPEN: adj_opens,
            ColumnNames.ADJ_CLOSE: adj_closes,
            ColumnNames.RISK_FREE_INTEREST_RATE: rf_pcts,
        }
    ).sort_values(ColumnNames.DATE).reset_index(drop=True)
    df.attrs["ticker"] = ticker
    df.attrs["category"] = "stock-etfs"
    return df


def _build_stock_etf_mma_configs() -> List[EnsembleParams]:
    """Builds the 3-band Multi-Moving Average (MMA) configuration for Stock ETFs."""
    sleeves = [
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
    return [
        EnsembleParams(
            strategy_id=StrategyID.EXCESS_RETURN_MMA,
            weight=1.0 / 3.0,
            params=sp,
        )
        for sp in sleeves
    ]


def compute_guide_metrics(
    end_date: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Computes both Plotly chart specs and summary statistics for audit verification."""
    top10_payload = load_sp500_top10_constituents()
    snapshots = top10_payload["snapshots"]
    years_ordered = [
        yr
        for yr in sorted(snapshots.keys())
        if end_date is None or int(yr) <= int(end_date[:4])
    ]
    if not years_ordered:
        raise ValueError(f"No S&P 500 top-10 constituent snapshots available on or before {end_date!r}.")

    top5_weights: List[float] = []
    ranks_6_10_weights: List[float] = []
    top10_totals: List[float] = []
    tech_in_top10: List[float] = []
    largest_labels: List[str] = []

    for yr in years_ordered:
        snap = snapshots[yr]
        constituents = snap["constituents"]
        total_pct = round(float(snap["top10_total_pct"]), 2)
        t5 = round(sum(float(c["weight_pct"]) for c in constituents[:5]), 2)
        rest = round(max(0.0, total_pct - t5), 2)
        tech_sum = round(
            sum(
                float(c["weight_pct"])
                for c in constituents
                if str(c["ticker"]).upper() in TECH_PLATFORM_TICKERS
            ),
            2,
        )
        lead = constituents[0]
        top5_weights.append(t5)
        ranks_6_10_weights.append(rest)
        top10_totals.append(total_pct)
        tech_in_top10.append(tech_sum)
        largest_labels.append(f"{lead['company']} ({lead['ticker']}): {float(lead['weight_pct']):.1f}%")

    conc_layout = base_layout(
        xaxis={
            "title": "S&P Dow Jones Benchmark Snapshot Year",
            "type": "category",
            "gridcolor": COLOR_GRID_SUBTLE,
        },
        yaxis={
            "title": "Share of S&P 500 Market Cap (%)",
            "ticksuffix": "%",
            "range": [0, 35],
            "gridcolor": COLOR_GRID,
        },
        height=380,
        margin={"l": 56, "r": 24, "t": 44, "b": 44},
    )
    conc_layout["barmode"] = "stack"

    chart_concentration: Dict[str, Any] = {
        "title": f"S&P 500 Top-10 Index Concentration & Tech Rotation ({years_ordered[0]}–{years_ordered[-1]} Factsheets)",
        "subtitle": "Benchmark snapshot weights splitting Ranks 1–5 vs. Ranks 6–10 alongside mega-cap tech/platform share",
        "data": [
            {
                "type": "bar",
                "name": "Top 5 Holdings Weight (%)",
                "x": years_ordered,
                "y": top5_weights,
                "marker": {"color": ASSET_STOCK},
                "customdata": largest_labels,
                "hovertemplate": "%{x} Top 5 Weight: %{y:.1f}% (#1: %{customdata})<extra></extra>",
            },
            {
                "type": "bar",
                "name": "Ranks 6–10 Holdings Weight (%)",
                "x": years_ordered,
                "y": ranks_6_10_weights,
                "marker": {"color": ASSET_CASH},
                "hovertemplate": "%{x} Ranks 6–10 Weight: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers+text",
                "name": "Top 10 Total Weight (%)",
                "x": years_ordered,
                "y": top10_totals,
                "text": [f"{v:.1f}%" for v in top10_totals],
                "textposition": "top center",
                "line": {"color": CONE_P50_MEDIAN, "width": 2.6},
                "marker": {"size": 8, "color": CONE_P50_MEDIAN},
                "hovertemplate": "%{x} Top 10 Total: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Tech & Platform Weight Inside Top 10 (%)",
                "x": years_ordered,
                "y": tech_in_top10,
                "line": {"color": ASSET_OTHER, "width": 2.4, "dash": "dot"},
                "marker": {"size": 7, "color": ASSET_OTHER},
                "hovertemplate": "%{x} Tech/Platform Share in Top 10: %{y:.1f}%<extra></extra>",
            },
        ],
        "layout": conc_layout,
    }

    # Load common empirical overlap across SPY, RSP, QQQ, XLK and align at MMA first_valid_index
    tickers = ("SPY", "RSP", "QQQ", "XLK")
    bundle = load_in_memory_eod_dataset(tickers, end_date=end_date)
    raw_dfs = {t: _load_bundled_ticker_df(bundle, t) for t in tickers}

    common_start = max(df[ColumnNames.DATE].min() for df in raw_dfs.values())
    common_end = min(df[ColumnNames.DATE].max() for df in raw_dfs.values())

    rsp_common = (
        raw_dfs["RSP"][
            (raw_dfs["RSP"][ColumnNames.DATE] >= common_start)
            & (raw_dfs["RSP"][ColumnNames.DATE] <= common_end)
        ]
        .copy()
        .reset_index(drop=True)
    )
    mma_configs = _build_stock_etf_mma_configs()
    rsp_mma_res = simulate_ensemble_backtest(rsp_common, mma_configs, initial_wealth=1.0)
    fvi = int(rsp_mma_res.first_valid_index)
    rsp_common["mma_equity"] = np.asarray(rsp_mma_res.equity_curve, dtype=float)
    rsp_common["mma_signal"] = np.asarray(rsp_mma_res.signals, dtype=float)

    aligned = rsp_common.iloc[fvi:][[
        ColumnNames.DATE,
        ColumnNames.ADJ_CLOSE,
        ColumnNames.RISK_FREE_INTEREST_RATE,
        "mma_equity",
        "mma_signal",
    ]].rename(columns={ColumnNames.ADJ_CLOSE: "RSP"})

    for other in ("SPY", "QQQ", "XLK"):
        sub = raw_dfs[other][
            (raw_dfs[other][ColumnNames.DATE] >= aligned[ColumnNames.DATE].iloc[0])
            & (raw_dfs[other][ColumnNames.DATE] <= common_end)
        ][[ColumnNames.DATE, ColumnNames.ADJ_CLOSE]].rename(columns={ColumnNames.ADJ_CLOSE: other})
        aligned = aligned.merge(sub, on=ColumnNames.DATE, how="inner")

    aligned = aligned.sort_values(ColumnNames.DATE).reset_index(drop=True)
    if aligned.empty:
        raise ValueError("Empty common date intersection across SPY, RSP, QQQ, and XLK.")

    years_span = (aligned[ColumnNames.DATE].iloc[-1] - aligned[ColumnNames.DATE].iloc[0]).days / 365.25
    initial_dollars = 10_000.0

    curves: Dict[str, np.ndarray] = {
        "SPY": initial_dollars * (aligned["SPY"].values / float(aligned["SPY"].iloc[0])),
        "RSP": initial_dollars * (aligned["RSP"].values / float(aligned["RSP"].iloc[0])),
        "QQQ": initial_dollars * (aligned["QQQ"].values / float(aligned["QQQ"].iloc[0])),
        "XLK": initial_dollars * (aligned["XLK"].values / float(aligned["XLK"].iloc[0])),
        "RSP_MMA": initial_dollars * (aligned["mma_equity"].values / float(aligned["mma_equity"].iloc[0])),
    }
    drawdowns: Dict[str, np.ndarray] = {
        k: calculate_drawdown(v) * 100.0 for k, v in curves.items()
    }

    mean_rf = float(aligned[ColumnNames.RISK_FREE_INTEREST_RATE].mean()) / 100.0
    stats_summary: Dict[str, Any] = {
        "common_start": aligned[ColumnNames.DATE].iloc[0].strftime("%Y-%m-%d"),
        "common_end": aligned[ColumnNames.DATE].iloc[-1].strftime("%Y-%m-%d"),
        "sample_years": round(years_span, 2),
        "top10_snapshots": {
            yr: {
                "top10_total_pct": top10_totals[i],
                "top5_pct": top5_weights[i],
                "tech_pct": tech_in_top10[i],
            }
            for i, yr in enumerate(years_ordered)
        },
        "series": {},
    }

    for key, eq in curves.items():
        daily_rets = np.diff(eq) / eq[:-1]
        cagr_pct = round(calculate_cagr(float(eq[-1]), float(eq[0]), years_span) * 100.0, 2)
        vol_pct = round(calculate_annualized_volatility(eq, TRADING_DAYS_PER_YEAR), 2)
        mdd_pct = round(calculate_max_drawdown(eq) * 100.0, 2)
        sharpe = round(calculate_sharpe_ratio(daily_rets, mean_rf, TRADING_DAYS_PER_YEAR), 2)

        # 2022 bear market drawdown (peak in 2021-2022 to trough in 2022)
        mask_2022 = (aligned[ColumnNames.DATE] >= "2021-11-01") & (aligned[ColumnNames.DATE] <= "2022-12-31")
        mdd_2022 = round(calculate_max_drawdown(eq[mask_2022.values]) * 100.0, 2)

        stats_summary["series"][key] = {
            "final_10k": round(float(eq[-1]), 0),
            "cagr_pct": cagr_pct,
            "vol_pct": vol_pct,
            "max_dd_pct": mdd_pct,
            "dd_2022_pct": mdd_2022,
            "sharpe": sharpe,
        }
    stats_summary["rsp_mma_time_in_market_pct"] = round(
        calculate_time_in_market(aligned["mma_signal"].values), 1
    )

    # Monthly sampling for compact Plotly JSON while preserving worst monthly drawdown trough
    aligned["ym"] = aligned[ColumnNames.DATE].dt.strftime("%Y-%m")
    month_end_idx = aligned.groupby("ym").tail(1).index.to_numpy()
    if month_end_idx[0] != 0:
        month_end_idx = np.insert(month_end_idx, 0, 0)

    sampled_dates = aligned.loc[month_end_idx, ColumnNames.DATE].dt.strftime("%Y-%m-%d").tolist()

    monthly_dd: Dict[str, List[float]] = {k: [] for k in ("QQQ", "SPY", "RSP", "RSP_MMA")}
    dd_dates: List[str] = []
    for _, grp in aligned.groupby("ym", sort=True):
        dd_dates.append(grp[ColumnNames.DATE].iloc[-1].strftime("%Y-%m-%d"))
        idxs = grp.index.to_numpy()
        for k in monthly_dd:
            monthly_dd[k].append(round(float(np.min(drawdowns[k][idxs])), 2))

    start_lbl = stats_summary["common_start"]
    end_lbl = stats_summary["common_end"]

    chart_growth: Dict[str, Any] = {
        "title": f"Growth of $10,000: Cap-Weighted vs. Equal-Weight Indices ({start_lbl[:4]}–{end_lbl[:4]})",
        "subtitle": f"Common empirical window ({start_lbl} to {end_lbl}, limited by RSP inception) on logarithmic scale",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Nasdaq 100 Cap-Weight (QQQ)",
                "x": sampled_dates,
                "y": [round(float(v), 2) for v in curves["QQQ"][month_end_idx]],
                "line": {"color": STRATEGY_ALT_VARIANT, "width": 2.1},
                "hovertemplate": "QQQ: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "S&P 500 Cap-Weight (SPY)",
                "x": sampled_dates,
                "y": [round(float(v), 2) for v in curves["SPY"][month_end_idx]],
                "line": {"color": STRATEGY_BUY_AND_HOLD, "width": 2.5},
                "hovertemplate": "SPY: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "S&P 500 Equal Weight (RSP)",
                "x": sampled_dates,
                "y": [round(float(v), 2) for v in curves["RSP"][month_end_idx]],
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.3},
                "hovertemplate": "RSP (Buy & Hold): $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "RSP + Multi-Moving Average (MMA)",
                "x": sampled_dates,
                "y": [round(float(v), 2) for v in curves["RSP_MMA"][month_end_idx]],
                "line": {"color": STRATEGY_TREND_MMA, "width": 2.3, "dash": "dot"},
                "hovertemplate": "RSP + MMA: $%{y:,.0f}<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Date", "gridcolor": COLOR_GRID_SUBTLE},
            yaxis={
                "title": "Portfolio Value ($, Log Scale)",
                "type": "log",
                "tickprefix": "$",
                "gridcolor": COLOR_GRID,
            },
            height=400,
            margin={"l": 64, "r": 24, "t": 44, "b": 44},
        ),
    }

    chart_drawdown: Dict[str, Any] = {
        "title": f"Underwater Drawdowns: Mega-Cap Concentration vs. Equal-Weight Breadth ({start_lbl[:4]}–{end_lbl[:4]})",
        "subtitle": "Monthly worst peak-to-trough decline across QQQ, SPY, RSP Buy & Hold, and RSP with Multi-Moving Average (MMA)",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Nasdaq 100 (QQQ)",
                "x": dd_dates,
                "y": monthly_dd["QQQ"],
                "line": {"color": STRATEGY_ALT_VARIANT, "width": 1.8},
                "hovertemplate": "QQQ Drawdown: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "S&P 500 Cap-Weight (SPY)",
                "x": dd_dates,
                "y": monthly_dd["SPY"],
                "line": {"color": STRATEGY_BUY_AND_HOLD, "width": 2.1},
                "hovertemplate": "SPY Drawdown: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "S&P 500 Equal Weight (RSP)",
                "x": dd_dates,
                "y": monthly_dd["RSP"],
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.0},
                "hovertemplate": "RSP Drawdown: %{y:.1f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "RSP + Multi-Moving Average (MMA)",
                "x": dd_dates,
                "y": monthly_dd["RSP_MMA"],
                "fill": "tozeroy",
                "fillcolor": hex_to_rgba(STRATEGY_TREND_MMA, 0.14),
                "line": {"color": STRATEGY_TREND_MMA, "width": 2.3},
                "hovertemplate": "RSP + MMA Drawdown: %{y:.1f}%<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Date", "gridcolor": COLOR_GRID_SUBTLE},
            yaxis={
                "title": "Drawdown from Peak (%)",
                "ticksuffix": "%",
                "range": [-65, 2],
                "zeroline": True,
                "zerolinecolor": COLOR_ZERO_LINE,
                "gridcolor": COLOR_GRID,
            },
            height=360,
            margin={"l": 60, "r": 24, "t": 44, "b": 44},
        ),
    }

    charts = {
        "sp500_top10_concentration": chart_concentration,
        "cap_weight_vs_equal_weight_growth": chart_growth,
        "concentration_drawdown_comparison": chart_drawdown,
    }
    return charts, stats_summary


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Returns the validated Plotly chart dictionary for `index-fund-concentration-risk`."""
    charts, _ = compute_guide_metrics(end_date=end_date)
    return charts


def main() -> None:
    end_date = parse_guide_cli_args("Generate charts for index-fund-concentration-risk.")
    charts, summary = compute_guide_metrics(end_date=end_date)
    CHARTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHARTS_OUTPUT_PATH.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
