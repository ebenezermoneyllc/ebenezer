"""
Standalone Plotly JSON chart producer for guide `why-max-drawdown-dictates-retirement-longevity`.

Computes empirical CPI-indexed retirement withdrawal stress tests (January 2000 S&P 500
and October 2007 Classic 60/40), the non-linear withdrawal break-even rebound curve,
and multi-asset drawdown shield metrics across Ebenezer Money's core ETF universe.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (
    CONE_ANNOTATION,
    CONE_NAIVE_PLAN,
    CONE_P50_MEDIAN,
    CONE_SHOCK_MEDIAN,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_TREND_MMA,
    base_layout,
    parse_guide_cli_args,
)
from ebenezer.config import FALLBACK_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR
from ebenezer.finance.core import (
    calculate_annualized_volatility,
    calculate_cagr,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)
from ebenezer.finance.historical_data import load_historical_swr_dataset
from ebenezer.finance.historical_swr import simulate_empirical_decumulation
from ebenezer.finance.portfolio_engine import (
    resolve_investing_category_and_params,
    simulate_sleeve_via_trade_engine,
)
from ebenezer.finance.trade_engine import calculate_first_valid_index
from ebenezer.market_data import load_in_memory_eod_dataset, lookup_rf_rate

SLUG: str = "why-max-drawdown-dictates-retirement-longevity"
OUTPUT_CHARTS_PATH: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"

STARTING_BALANCE: float = 1_000_000.0
INITIAL_ANNUAL_WITHDRAWAL: float = 40_000.0

BUNDLED_PORTFOLIO_ALLOCATIONS: Tuple[Tuple[str, Dict[str, float]], ...] = (
    ("S&P 500 (100% SPY)", {"SPY": 100.0}),
    ("Classic 60/40 (SPY / AGG)", {"SPY": 60.0, "AGG": 40.0}),
    ("Treasury 60/40 (SPY / IEF)", {"SPY": 60.0, "IEF": 40.0}),
    ("All-Weather (SPY / TLT / IEF / GLD / DBC)", {"SPY": 30.0, "TLT": 40.0, "IEF": 15.0, "GLD": 7.5, "DBC": 7.5}),
    ("Permanent Portfolio (SPY / TLT / GLD / SHY)", {"SPY": 25.0, "TLT": 25.0, "GLD": 25.0, "SHY": 25.0}),
    ("Golden Butterfly (SPY / SLYV / TLT / SHY / GLD)", {"SPY": 20.0, "SLYV": 20.0, "TLT": 20.0, "SHY": 20.0, "GLD": 20.0}),
    ("Global 3-Fund (VTI / VXUS / BND)", {"VTI": 48.0, "VXUS": 12.0, "BND": 40.0}),
)


def _normalize_end_date(end_date: Optional[str]) -> Optional[str]:
    if end_date is None:
        return None
    clean = str(end_date).strip()
    if not clean:
        return None
    try:
        return date.fromisoformat(clean).isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid end_date {end_date!r}; expected YYYY-MM-DD.") from exc


def _align_bundle_price_matrix(
    bundle: Dict[str, Any],
    tickers: Iterable[str],
) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Aligns common empirical trading dates, `adj_open`, `adj_close`, and `rf_rate` purely in memory."""
    clean_tickers = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if not clean_tickers:
        raise ValueError("At least one ticker is required to align an EOD price matrix.")

    tickers_map = bundle.get("tickers", {})
    rf_by_month = bundle.get("rf_by_month", {})
    by_ticker: Dict[str, Dict[str, Tuple[float, float]]] = {}
    fvi_by_ticker: Dict[str, str] = {}

    for sym in clean_tickers:
        if sym not in tickers_map:
            raise ValueError(f"Required ticker {sym!r} missing from in-memory EOD dataset.")
        bar_map: Dict[str, Tuple[float, float]] = {}
        for bar in tickers_map[sym]:
            dt_str = str(bar[0])[:10]
            op_val = float(bar[1])
            acl_val = float(bar[3])
            if op_val > 0.0 and acl_val > 0.0:
                bar_map[dt_str] = (op_val, acl_val)
        if len(bar_map) < 30:
            raise ValueError(
                f"Required ticker {sym!r} has insufficient empirical price history ({len(bar_map)} days; minimum 30)."
            )
        by_ticker[sym] = bar_map
        fvi_by_ticker[sym] = min(bar_map.keys())

    common_start = max(fvi_by_ticker.values())
    common_dates_set = set(by_ticker[clean_tickers[0]].keys())
    for sym in clean_tickers[1:]:
        common_dates_set &= set(by_ticker[sym].keys())

    aligned_dates = sorted(d for d in common_dates_set if d >= common_start)
    if len(aligned_dates) < 30:
        raise ValueError(f"Insufficient overlapping trading sessions across tickers {clean_tickers}.")

    open_by_ticker = {
        sym: np.asarray([by_ticker[sym][d][0] for d in aligned_dates], dtype=float)
        for sym in clean_tickers
    }
    close_by_ticker = {
        sym: np.asarray([by_ticker[sym][d][1] for d in aligned_dates], dtype=float)
        for sym in clean_tickers
    }
    rf_array = np.asarray(
        [lookup_rf_rate(d, rf_by_month, FALLBACK_RISK_FREE_RATE) for d in aligned_dates],
        dtype=float,
    )
    return aligned_dates, close_by_ticker, open_by_ticker, rf_array


def _sample_df_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Samples a daily empirical trajectory DataFrame to month-end rows plus exact start/end/trough dates."""
    work = df.copy()
    work["ym"] = work["date"].dt.to_period("M")
    last_per_month = work.groupby("ym", as_index=False).tail(1)
    keep_idx = sorted(
        set(last_per_month.index.tolist())
        | {
            0,
            len(work) - 1,
            int(work["bal_bh"].idxmin()),
            int(work["bal_tf"].idxmin()),
        }
    )
    return work.iloc[keep_idx].reset_index(drop=True)


def compute_guide_simulation_summary(end_date: Optional[str] = None) -> Dict[str, Any]:
    """Computes both empirical stress tests, break-even curves, and multi-asset drawdown shield metrics."""
    clean_end_date = _normalize_end_date(end_date)

    _, df_daily = load_historical_swr_dataset()
    if clean_end_date is not None:
        df_daily = df_daily[df_daily["date"] <= pd.Timestamp(clean_end_date)].copy().reset_index(drop=True)
        if df_daily.empty:
            raise ValueError(f"No historical S&P 500 daily rows available on or before end_date={clean_end_date!r}.")
    cpi_df = df_daily[["date", "cpi"]].copy()

    # Case 1: S&P 500 retiring Jan 3, 2000 (100% equities with pre-2000 lookback warmup)
    eq_bh_sp = np.cumprod(1.0 + df_daily["ret_bh"].values)
    eq_mma_sp = np.cumprod(1.0 + df_daily["ret_er_mma"].values)
    df_sp_2000 = simulate_empirical_decumulation(
        dates=df_daily["date"].dt.strftime("%Y-%m-%d").tolist(),
        equity_tf=eq_mma_sp.tolist(),
        equity_bh=eq_bh_sp.tolist(),
        start_date="2000-01-03",
        initial_balance=STARTING_BALANCE,
        initial_annual_withdrawal=INITIAL_ANNUAL_WITHDRAWAL,
        df_cpi=cpi_df,
    )

    all_required_etfs = sorted(
        {"SPY", "AGG", *(sym for _, weights in BUNDLED_PORTFOLIO_ALLOCATIONS for sym in weights.keys())}
    )
    eod_bundle = load_in_memory_eod_dataset(all_required_etfs, end_date=clean_end_date)

    # Case 2: Classic 60/40 (60% SPY / 40% AGG) retiring Oct 9, 2007
    dates_6040, close_6040, open_6040, rf_6040 = _align_bundle_price_matrix(
        eod_bundle, ["SPY", "AGG"]
    )
    ret_spy_bh, _, _, _, _ = simulate_sleeve_via_trade_engine(
        "SPY", dates_6040, close_6040["SPY"], open_6040["SPY"], rf_6040, "none", 0
    )
    ret_agg_bh, _, _, _, _ = simulate_sleeve_via_trade_engine(
        "AGG", dates_6040, close_6040["AGG"], open_6040["AGG"], rf_6040, "none", 0
    )
    ret_spy_mma, _, _, _, _ = simulate_sleeve_via_trade_engine(
        "SPY", dates_6040, close_6040["SPY"], open_6040["SPY"], rf_6040, "MMA", 0
    )
    ret_agg_mma, _, _, _, _ = simulate_sleeve_via_trade_engine(
        "AGG", dates_6040, close_6040["AGG"], open_6040["AGG"], rf_6040, "MMA", 0
    )
    eq_6040_bh = np.cumprod(1.0 + (0.60 * ret_spy_bh + 0.40 * ret_agg_bh))
    eq_6040_mma = np.cumprod(1.0 + (0.60 * ret_spy_mma + 0.40 * ret_agg_mma))

    max_cpi_str = cpi_df["date"].max().strftime("%Y-%m-%d")
    valid_cpi_mask = np.asarray([d <= max_cpi_str for d in dates_6040], dtype=bool)
    clipped_dates = [d for d, keep in zip(dates_6040, valid_cpi_mask) if keep]

    df_6040_2007 = simulate_empirical_decumulation(
        dates=clipped_dates,
        equity_tf=eq_6040_mma[valid_cpi_mask].tolist(),
        equity_bh=eq_6040_bh[valid_cpi_mask].tolist(),
        start_date="2007-10-09",
        initial_balance=STARTING_BALANCE,
        initial_annual_withdrawal=INITIAL_ANNUAL_WITHDRAWAL,
        df_cpi=cpi_df,
    )

    # Evaluate Buy & Hold vs. Multi-Moving Average (MMA) on identical post-warmup windows
    allocation_rows: List[Dict[str, Any]] = []
    for label, weights_pct in BUNDLED_PORTFOLIO_ALLOCATIONS:
        tickers = sorted(weights_pct.keys())
        al_dates, al_close, al_open, al_rf = _align_bundle_price_matrix(eod_bundle, tickers)
        post2000_idx = [i for i, d in enumerate(al_dates) if str(d)[:10] >= "2000-01-03"]
        if post2000_idx:
            s0 = post2000_idx[0]
            al_dates = al_dates[s0:]
            al_close = {sym: al_close[sym][s0:] for sym in tickers}
            al_open = {sym: al_open[sym][s0:] for sym in tickers}
            al_rf = al_rf[s0:]
        rf_pct_vec = np.maximum(np.asarray(al_rf, dtype=float) * 100.0, 1e-4)

        shared_fvi = 0
        for sym in tickers:
            df_tmp = pd.DataFrame(
                {
                    "date": al_dates,
                    "adj_open": al_open[sym],
                    "adj_close": al_close[sym],
                    "risk_free_interest_rate": rf_pct_vec,
                }
            )
            _, _, raw_members = resolve_investing_category_and_params(sym, "MMA")
            shared_fvi = max(shared_fvi, calculate_first_valid_index(df_tmp, raw_members))

        n_days = len(al_dates)
        port_ret_bh = np.zeros(n_days, dtype=float)
        port_ret_mma = np.zeros(n_days, dtype=float)

        for sym, w_pct in weights_pct.items():
            w_dec = w_pct / 100.0
            r_bh, _, _, _, _ = simulate_sleeve_via_trade_engine(
                sym, al_dates, al_close[sym], al_open[sym], al_rf, "none", shared_fvi
            )
            r_mma, _, _, _, _ = simulate_sleeve_via_trade_engine(
                sym, al_dates, al_close[sym], al_open[sym], al_rf, "MMA", shared_fvi
            )
            port_ret_bh += w_dec * r_bh
            port_ret_mma += w_dec * r_mma

        act_dates = al_dates[shared_fvi:]
        act_bh = port_ret_bh[shared_fvi:]
        act_mma = port_ret_mma[shared_fvi:]
        rf_mean = float(np.mean(al_rf[shared_fvi:]))
        years_elapsed = len(act_dates) / float(TRADING_DAYS_PER_YEAR)

        eq_bh = np.ones(len(act_dates), dtype=float) * 100.0
        eq_mma = np.ones(len(act_dates), dtype=float) * 100.0
        eq_bh[1:] = 100.0 * np.cumprod(1.0 + act_bh[1:])
        eq_mma[1:] = 100.0 * np.cumprod(1.0 + act_mma[1:])

        bh_mdd = round(calculate_max_drawdown(eq_bh) * 100.0, 2)
        mma_mdd = round(calculate_max_drawdown(eq_mma) * 100.0, 2)
        bh_cagr = round(calculate_cagr(float(eq_bh[-1]), 100.0, years_elapsed) * 100.0, 2)
        mma_cagr = round(calculate_cagr(float(eq_mma[-1]), 100.0, years_elapsed) * 100.0, 2)
        bh_vol = round(calculate_annualized_volatility(eq_bh, TRADING_DAYS_PER_YEAR), 2)
        mma_vol = round(calculate_annualized_volatility(eq_mma, TRADING_DAYS_PER_YEAR), 2)
        bh_sharpe = round(calculate_sharpe_ratio(act_bh[1:], rf_mean, TRADING_DAYS_PER_YEAR), 2)
        mma_sharpe = round(calculate_sharpe_ratio(act_mma[1:], rf_mean, TRADING_DAYS_PER_YEAR), 2)
        bh_sortino = round(calculate_sortino_ratio(act_bh[1:], rf_mean, TRADING_DAYS_PER_YEAR), 2)
        mma_sortino = round(calculate_sortino_ratio(act_mma[1:], rf_mean, TRADING_DAYS_PER_YEAR), 2)
        dd_cut = round(abs(bh_mdd) - abs(mma_mdd), 2)
        dd_cut_pct = round((1.0 - abs(mma_mdd) / abs(bh_mdd)) * 100.0, 1)

        allocation_rows.append(
            {
                "label": label,
                "start_date": act_dates[0],
                "end_date": act_dates[-1],
                "years": round(years_elapsed, 1),
                "bh_cagr": bh_cagr,
                "bh_vol": bh_vol,
                "bh_mdd": bh_mdd,
                "bh_sharpe": bh_sharpe,
                "bh_sortino": bh_sortino,
                "mma_cagr": mma_cagr,
                "mma_vol": mma_vol,
                "mma_mdd": mma_mdd,
                "mma_sharpe": mma_sharpe,
                "mma_sortino": mma_sortino,
                "dd_cut": dd_cut,
                "dd_cut_pct": dd_cut_pct,
            }
        )

    return {
        "end_date": clean_end_date,
        "sp_2000": df_sp_2000,
        "c6040_2007": df_6040_2007,
        "allocation_rows": allocation_rows,
    }


def build_charts(
    end_date: Optional[str] = None,
    *,
    sim: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Builds the standalone Plotly JSON chart dictionary for this guide."""
    clean_end_date = _normalize_end_date(end_date)
    if sim is None:
        sim = compute_guide_simulation_summary(end_date=clean_end_date)
    df_sp = _sample_df_monthly(sim["sp_2000"])
    df_6040 = _sample_df_monthly(sim["c6040_2007"])
    alloc_rows = sim["allocation_rows"]

    # 1. S&P 500 Jan 2000 Empirical Withdrawal Stress Test
    sp_dates = df_sp["date_str"].tolist()
    chart_sp2000: Dict[str, Any] = {
        "title": "S&P 500 Retiree Starting January 2000 ($1,000,000 + CPI-Adjusted $40,000/yr)",
        "subtitle": "Passive Buy & Hold vs. Multi-Moving Average (MMA) Trend Rules Across Dot-Com and 2008 Crashes",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "S&P 500 with Multi-Moving Average (MMA)",
                "x": sp_dates,
                "y": [round(float(v), 0) for v in df_sp["bal_tf"].tolist()],
                "line": {"color": STRATEGY_TREND_MMA, "width": 2.8},
                "hovertemplate": "%{x}<br>MMA Balance: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "S&P 500 Buy & Hold",
                "x": sp_dates,
                "y": [round(float(v), 0) for v in df_sp["bal_bh"].tolist()],
                "line": {"color": STRATEGY_BUY_AND_HOLD, "width": 2.4, "dash": "dash"},
                "hovertemplate": "%{x}<br>Buy & Hold Balance: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Initial $1,000,000 Principal",
                "x": [sp_dates[0], sp_dates[-1]],
                "y": [1_000_000.0, 1_000_000.0],
                "line": {"color": CONE_ANNOTATION, "width": 1.4, "dash": "dot"},
                "hovertemplate": "Initial Principal: $%{y:,.0f}<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis="Date",
            yaxis={
                "title": "Portfolio Balance ($, Log Scale)",
                "type": "log",
                "tickprefix": "$",
            },
            height=400,
            margin={"l": 72, "r": 24, "t": 44, "b": 48},
        ),
    }

    # 2. Classic 60/40 Oct 2007 Empirical Withdrawal Stress Test
    c6040_dates = df_6040["date_str"].tolist()
    chart_6040: Dict[str, Any] = {
        "title": "Classic 60/40 Retiree Starting October 2007 ($1,000,000 + CPI-Adjusted $40,000/yr)",
        "subtitle": "60% SPY / 40% AGG Through the 2008 Credit Crisis and 2022 Rate-Hike Drawdown",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Classic 60/40 with Multi-Moving Average (MMA)",
                "x": c6040_dates,
                "y": [round(float(v), 0) for v in df_6040["bal_tf"].tolist()],
                "line": {"color": STRATEGY_TREND_MMA, "width": 2.8},
                "hovertemplate": "%{x}<br>MMA 60/40 Balance: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Classic 60/40 Buy & Hold",
                "x": c6040_dates,
                "y": [round(float(v), 0) for v in df_6040["bal_bh"].tolist()],
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.4, "dash": "dash"},
                "hovertemplate": "%{x}<br>Buy & Hold 60/40 Balance: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Initial $1,000,000 Principal",
                "x": [c6040_dates[0], c6040_dates[-1]],
                "y": [1_000_000.0, 1_000_000.0],
                "line": {"color": CONE_ANNOTATION, "width": 1.4, "dash": "dot"},
                "hovertemplate": "Initial Principal: $%{y:,.0f}<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis="Date",
            yaxis={
                "title": "Portfolio Balance ($, Log Scale)",
                "type": "log",
                "tickprefix": "$",
            },
            height=390,
            margin={"l": 72, "r": 24, "t": 44, "b": 48},
        ),
    }

    # 3. The Withdrawal Break-Even Trap: Required Rebound vs. Drawdown Depth
    dd_pcts = [round(float(x), 1) for x in np.linspace(5.0, 58.0, 54)]
    r_accum: List[float] = []
    r_1yr: List[float] = []
    r_3yr: List[float] = []

    for d_pct in dd_pcts:
        d_dec = d_pct / 100.0
        r_accum.append(round((d_dec / (1.0 - d_dec)) * 100.0, 2))
        b1 = (1.0 - d_dec) - 0.04
        r_1yr.append(round(((1.04 - b1) / b1) * 100.0, 2))

        r_ann = (1.0 - d_dec) ** (1.0 / 3.0) - 1.0
        bal = 1.0
        for _ in range(3):
            bal = bal * (1.0 + r_ann) - 0.04
        r_3yr.append(round(((1.04 - bal) / bal) * 100.0, 2))

    chart_breakeven: Dict[str, Any] = {
        "title": "The Withdrawal Break-Even Trap: Required Gain to Recover Principal",
        "subtitle": "Required Rebound (%) Across Drawdown Depths With 0% vs. 4.0% Annual Living Withdrawals",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "3-Year Bear Market (4.0% Annual Withdrawal)",
                "x": dd_pcts,
                "y": r_3yr,
                "line": {"color": CONE_SHOCK_MEDIAN, "width": 3.0},
                "hovertemplate": "-%{x:.0f}% Drawdown -> +%{y:.1f}% Rebound Needed (3-Yr Bear)<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "1-Year Crash (4.0% Annual Withdrawal)",
                "x": dd_pcts,
                "y": r_1yr,
                "line": {"color": CONE_P50_MEDIAN, "width": 2.5},
                "hovertemplate": "-%{x:.0f}% Drawdown -> +%{y:.1f}% Rebound Needed (1-Yr Crash)<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Saving Phase (0% Annual Withdrawal)",
                "x": dd_pcts,
                "y": r_accum,
                "line": {"color": CONE_NAIVE_PLAN, "width": 2.2, "dash": "dash"},
                "hovertemplate": "-%{x:.0f}% Drawdown -> +%{y:.1f}% Rebound Needed (0% Spend)<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={
                "title": "Peak-to-Trough Portfolio Drawdown Depth (%)",
                "ticksuffix": "%",
            },
            yaxis={
                "title": "Required Gain to Break Even (%)",
                "ticksuffix": "%",
            },
            height=390,
            margin={"l": 64, "r": 24, "t": 44, "b": 52},
        ),
    }

    # 4. Bundled Core ETF Multi-Asset Drawdown Shield Bar Chart
    short_labels = [row["label"].split(" (")[0] for row in alloc_rows]
    shield_layout = base_layout(
        xaxis="Portfolio Allocation",
        yaxis={
            "title": "Peak-to-Trough Loss Magnitude (%)",
            "ticksuffix": "%",
        },
        hovermode="closest",
        height=400,
        margin={"l": 64, "r": 24, "t": 44, "b": 68},
    )
    shield_layout["barmode"] = "group"

    chart_shield: Dict[str, Any] = {
        "title": "Maximum Historical Drawdown Across Reference Multi-Asset Allocations",
        "subtitle": "Comparing Passive Buy & Hold vs. Multi-Moving Average (MMA) Over Identical Common ETF Windows",
        "data": [
            {
                "type": "bar",
                "name": "Buy & Hold Max Drawdown (%)",
                "x": short_labels,
                "y": [round(abs(float(r["bh_mdd"])), 2) for r in alloc_rows],
                "marker": {"color": STRATEGY_BUY_AND_HOLD},
                "hovertemplate": "%{x}<br>Buy & Hold Max Loss: -%{y:.2f}%<extra></extra>",
            },
            {
                "type": "bar",
                "name": "Multi-Moving Average (MMA) Max Drawdown (%)",
                "x": short_labels,
                "y": [round(abs(float(r["mma_mdd"])), 2) for r in alloc_rows],
                "marker": {"color": STRATEGY_TREND_MMA},
                "hovertemplate": "%{x}<br>MMA Max Loss: -%{y:.2f}%<extra></extra>",
            },
        ],
        "layout": shield_layout,
    }

    return {
        "sp500_dotcom_withdrawal_stress_test": chart_sp2000,
        "classic_60_40_2007_stress_test": chart_6040,
        "withdrawal_breakeven_trap": chart_breakeven,
        "preset_drawdown_shield_comparison": chart_shield,
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for guide why-max-drawdown-dictates-retirement-longevity."
    )
    sim = compute_guide_simulation_summary(end_date=end_date)
    charts = build_charts(end_date=end_date, sim=sim)
    OUTPUT_CHARTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CHARTS_PATH.write_text(
        json.dumps(charts, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    sp = sim["sp_2000"]
    c6 = sim["c6040_2007"]
    print(f"Wrote {OUTPUT_CHARTS_PATH} (end_date={end_date})")
    print(
        f"Case 1 S&P 500 ({sp['date_str'].iloc[0]}..{sp['date_str'].iloc[-1]}, "
        f"CPI {sp['cpi'].iloc[0]:.2f}->{sp['cpi'].iloc[-1]:.2f}): "
        f"BH min=${sp['bal_bh'].min():,.0f} ({sp['dd_bh'].min():.1f}%), final=${sp['bal_bh'].iloc[-1]:,.0f} | "
        f"MMA min=${sp['bal_tf'].min():,.0f} ({sp['dd_tf'].min():.1f}%), final=${sp['bal_tf'].iloc[-1]:,.0f}"
    )
    print(
        f"Case 2 60/40 ({c6['date_str'].iloc[0]}..{c6['date_str'].iloc[-1]}): "
        f"BH min=${c6['bal_bh'].min():,.0f} ({c6['dd_bh'].min():.1f}%), final=${c6['bal_bh'].iloc[-1]:,.0f} | "
        f"MMA min=${c6['bal_tf'].min():,.0f} ({c6['dd_tf'].min():.1f}%), final=${c6['bal_tf'].iloc[-1]:,.0f}"
    )
    for r in sim["allocation_rows"]:
        print(
            f"  {r['label']:45s} | {r['start_date']}..{r['end_date']} ({r['years']}y) | "
            f"BH MDD {r['bh_mdd']:.2f}% Sort {r['bh_sortino']:.2f} Sharpe {r['bh_sharpe']:.2f} CAGR {r['bh_cagr']:.2f}% | "
            f"MMA MDD {r['mma_mdd']:.2f}% Sort {r['mma_sortino']:.2f} Sharpe {r['mma_sharpe']:.2f} CAGR {r['mma_cagr']:.2f}% | "
            f"Cut +{r['dd_cut']:.2f}% ({r['dd_cut_pct']:.1f}%)"
        )


if __name__ == "__main__":
    main()
