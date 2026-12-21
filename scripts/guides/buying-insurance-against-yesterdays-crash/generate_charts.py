"""
Standalone Plotly chart generator for the Ebenezer Money guide:
"Are You Buying Insurance Against Yesterday's Market Crash?".

Evaluates historical market cycles (1968–1982 stagflation prequel and 1995–present
equity/ETF eras) comparing S&P 500 Buy & Hold, S&P 500 Multi-Moving Average (MMA),
Classic 60/40 Buy & Hold, and the Permanent Portfolio using `ebenezer.finance.*`
and `ebenezer.market_data` with zero pre-inception price fabrication.
"""

from __future__ import annotations

from datetime import date
import functools
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (  # noqa: E402
    STRATEGY_ALT_MODERATE,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_TREND_MMA,
    base_layout,
    find_non_viz_config_colors,
    parse_guide_cli_args,
)
from ebenezer.config import ColumnNames, StrategyID  # noqa: E402
from ebenezer.finance.core import (  # noqa: E402
    calculate_cagr,
    calculate_drawdown,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
)
from ebenezer.finance.historical_data import (  # noqa: E402
    load_fred_public_data,
    load_historical_swr_dataset,
    load_sp500_raw_data,
    load_yield_data,
    update_shiller_monthly_dividends,
)
from ebenezer.finance.portfolio_comparison import model_portfolio_sleeves  # noqa: E402
from ebenezer.finance.portfolio_engine import resolve_investing_category_and_params  # noqa: E402
from ebenezer.finance.trade_engine import (  # noqa: E402
    simulate_backtest,
    simulate_ensemble_backtest,
)
from ebenezer.market_data import load_in_memory_eod_dataset  # noqa: E402
from ebenezer.models import StrategyParams  # noqa: E402

SLUG: str = "buying-insurance-against-yesterdays-crash"
OUTPUT_PATH: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"

INITIAL_CAPITAL: float = 100_000.0
STUDY_START: str = "1995-01-20"


def _normalize_optional_end_date(end_date: Optional[str]) -> Optional[str]:
    if end_date is None:
        return None
    clean = str(end_date).strip()
    if not clean:
        return None
    try:
        return date.fromisoformat(clean).isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid end_date {end_date!r}; expected YYYY-MM-DD.") from exc


def _weights_from_model_portfolio(spec_id: str) -> Dict[str, float]:
    sleeves = model_portfolio_sleeves(spec_id)
    return {str(s["ticker"]).strip().upper(): float(s["target_weight_pct"]) / 100.0 for s in sleeves}


def _build_rebalanced_etf_series(
    weights: Dict[str, float],
    bundle: Dict[str, Any],
    effective_end_date: str,
) -> pd.Series:
    """
    Constructs an annually rebalanced Buy & Hold equity curve (starting at 1.0)
    strictly over the common empirical trading-day overlap of `weights` up to `effective_end_date`.
    """
    tickers_map = bundle["tickers"]
    price_maps: Dict[str, Dict[str, float]] = {}

    for sym in weights:
        if sym not in tickers_map:
            raise ValueError(f"Required ETF {sym!r} missing from in-memory EOD dataset.")
        price_maps[sym] = {
            str(bar[0])[:10]: float(bar[3])
            for bar in tickers_map[sym]
            if str(bar[0])[:10] <= effective_end_date and float(bar[3]) > 0.0
        }

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in price_maps.values())))
    if len(common_dates) < 30:
        raise ValueError(f"Insufficient common empirical history for {list(weights.keys())}.")

    syms = list(weights.keys())
    w_arr = np.array([float(weights[s]) for s in syms], dtype=float)
    w_arr = w_arr / np.sum(w_arr)

    prices = np.column_stack([[price_maps[s][d] for d in common_dates] for s in syms])
    rets = np.zeros_like(prices)
    rets[1:, :] = prices[1:, :] / prices[:-1, :] - 1.0

    dt_index = pd.to_datetime(common_dates)
    sleeve_vals = w_arr.copy()
    equity = np.ones(len(common_dates), dtype=float)
    prev_year = dt_index[0].year

    for i in range(1, len(common_dates)):
        yr = dt_index[i].year
        if yr != prev_year:
            total_prev = float(np.sum(sleeve_vals))
            sleeve_vals = total_prev * w_arr
            prev_year = yr
        sleeve_vals = sleeve_vals * (1.0 + rets[i, :])
        equity[i] = float(np.sum(sleeve_vals))

    return pd.Series(equity, index=dt_index)


def _build_sp500_nominal_series_to_end(
    df_sp_raw: pd.DataFrame,
    effective_end_date: str,
) -> Tuple[pd.Series, pd.Series]:
    """
    Builds full-history S&P 500 nominal total-return Buy & Hold and 3-band MMA series
    up to `effective_end_date` without CPI release-lag truncation.
    """
    df_yield = load_yield_data(force_refresh=False)
    resolved_divs = update_shiller_monthly_dividends(force_refresh=False)
    if not resolved_divs:
        raise ValueError("Shiller/SPY monthly dividend series is empty.")
    latest_div_key = max(resolved_divs.keys())
    latest_div_val = float(resolved_divs[latest_div_key])

    df_sp_sliced = (
        df_sp_raw[df_sp_raw["date"] <= pd.Timestamp(effective_end_date)]
        .sort_values("date")
        .reset_index(drop=True)
    )
    df = pd.merge_asof(
        df_sp_sliced,
        df_yield.sort_values("date"),
        on="date",
        direction="backward",
    )
    df["yield"] = df["yield"].ffill()
    if df["yield"].isnull().any():
        raise ValueError("Missing 3-month Treasury yield observations in S&P 500 alignment.")

    ym_keys = df["date"].dt.strftime("%Y-%m")
    div_yield = ym_keys.map(lambda k: float(resolved_divs[k]) if k in resolved_divs else (
        latest_div_val if k > latest_div_key else np.nan
    ))
    if div_yield.isnull().any():
        missing = sorted(set(ym_keys[div_yield.isnull()].tolist()))
        raise ValueError(f"Missing monthly dividend data for {missing[:5]}.")

    daily_div = div_yield.astype(float) / 252.0
    price_ret = df["adj_close"].pct_change().fillna(0.0)
    total_ret = price_ret + daily_div
    tr_index = float(df["adj_close"].iloc[0]) * np.cumprod(1.0 + total_ret.values)
    ratio = tr_index / df["adj_close"].values

    sim_df = pd.DataFrame(
        {
            ColumnNames.DATE: df["date"],
            ColumnNames.ADJ_CLOSE: tr_index,
            ColumnNames.ADJ_OPEN: df["open"].values * ratio,
            ColumnNames.ADJ_LOW: df["low"].values * ratio,
            ColumnNames.RISK_FREE_INTEREST_RATE: df["yield"].values,
        }
    )
    sim_df.attrs["ticker"] = "^GSPC"
    sim_df.attrs["category"] = "stock-etfs"

    params_bh = StrategyParams(strategy_id=StrategyID.BUY_AND_HOLD, slippage_rate=0.0)
    res_bh = simulate_backtest(sim_df, params_bh)

    _, mma_ensemble, _ = resolve_investing_category_and_params("SPY", "MMA")
    if not isinstance(mma_ensemble, list):
        raise RuntimeError("Expected 3-band EnsembleParams list for S&P 500 MMA.")
    res_mma = simulate_ensemble_backtest(sim_df, mma_ensemble, initial_wealth=1.0)

    mask_95 = (sim_df[ColumnNames.DATE] >= pd.Timestamp(STUDY_START)) & (
        sim_df[ColumnNames.DATE] <= pd.Timestamp(effective_end_date)
    )
    dt95 = pd.to_datetime(sim_df.loc[mask_95, ColumnNames.DATE])
    eq_bh = np.asarray(res_bh.equity_curve, dtype=float)[mask_95.values]
    eq_mma = np.asarray(res_mma.equity_curve, dtype=float)[mask_95.values]
    if len(eq_bh) < 30:
        raise ValueError(f"Insufficient S&P 500 observations in {STUDY_START}..{effective_end_date}.")

    s_sp_bh = pd.Series(eq_bh / float(eq_bh[0]), index=dt95)
    s_sp_mma = pd.Series(eq_mma / float(eq_mma[0]), index=dt95)
    return s_sp_bh, s_sp_mma


def _compact_series_preserving_extrema(
    s: pd.Series,
    dd_s: pd.Series,
    stride: int = 8,
) -> List[pd.Timestamp]:
    """Selects compact display timestamps while preserving exact start, end, and crash troughs."""
    n = len(s)
    keep = set(range(0, n, max(1, stride)))
    keep.update({0, n - 1, int(np.argmin(dd_s.values)), int(np.argmax(s.values))})

    crash_windows = (
        ("2000-01-01", "2003-03-31"),
        ("2007-10-01", "2009-06-30"),
        ("2020-02-01", "2020-05-31"),
        ("2022-01-01", "2022-12-31"),
    )
    for w_start, w_end in crash_windows:
        sub = dd_s.loc[w_start:w_end]
        if not sub.empty:
            trough_dt = sub.idxmin()
            pos = int(s.index.get_indexer([trough_dt])[0])
            if pos >= 0:
                keep.add(pos)

    return [s.index[i] for i in sorted(keep)]


@functools.lru_cache(maxsize=8)
def compute_paradigm_metrics(end_date: Optional[str] = None) -> Dict[str, Any]:
    """Computes full-resolution stagflation (1968–1982) and modern cycle (1995–present) metrics."""
    clean_end = _normalize_optional_end_date(end_date)
    _, df_daily = load_historical_swr_dataset(force_refresh=False)
    df_sp_raw = load_sp500_raw_data(force_refresh=False)
    df_cpi = load_fred_public_data("CPIAUCNS", force_refresh=False)

    # 1. 1968-1982 Stagflation Prequel
    cpi_ts = df_cpi.copy()
    cpi_ts["date"] = pd.to_datetime(cpi_ts["date"]).dt.tz_localize(None)
    cpi_ts = cpi_ts.sort_values("date").set_index("date")
    sub_cpi = cpi_ts.loc["1968-01-01":"1982-12-31"].copy()
    sub_cpi["yoy"] = sub_cpi["value"].pct_change(12) * 100.0
    cpi_start = float(sub_cpi["value"].iloc[0])
    cpi_end = float(sub_cpi["value"].iloc[-1])
    cum_cpi_pct = round((cpi_end / cpi_start - 1.0) * 100.0, 1)
    peak_yoy_pct = round(float(sub_cpi["yoy"].max()), 1)
    cash_loss_pct = round((1.0 - cpi_start / cpi_end) * 100.0, 1)

    sp_sub = (
        pd.merge(
            df_sp_raw[["date", "close"]].assign(date=pd.to_datetime(df_sp_raw["date"]).dt.floor("D")),
            df_daily[["date", "cpi", "ret_bh"]].assign(date=pd.to_datetime(df_daily["date"]).dt.floor("D")),
            on="date",
        )
        .sort_values("date")
        .set_index("date")
        .loc["1968-01-01":"1982-12-31"]
    )

    real_price = sp_sub["close"] / sp_sub["cpi"]
    real_price_ret_pct = round(float((real_price.iloc[-1] / real_price.iloc[0] - 1.0) * 100.0), 1)
    cum_tr = np.cumprod(1.0 + sp_sub["ret_bh"].values)
    real_tr = cum_tr / (sp_sub["cpi"].values / float(sp_sub["cpi"].iloc[0]))
    real_tr_max_dd_pct = round(calculate_max_drawdown(real_tr) * 100.0, 2)

    stagflation = {
        "cum_cpi_pct": cum_cpi_pct,
        "peak_yoy_pct": peak_yoy_pct,
        "cash_loss_pct": cash_loss_pct,
        "sp500_real_price_ret_pct": real_price_ret_pct,
        "sp500_real_tr_max_dd_pct": real_tr_max_dd_pct,
    }

    # 2. 1995-Present Daily Series (aligned strictly to common settled end date)
    weights_6040 = _weights_from_model_portfolio("classic_60_40")
    weights_perm = _weights_from_model_portfolio("permanent_portfolio")
    required_etfs = sorted(set(weights_6040.keys()) | set(weights_perm.keys()))
    bundle = load_in_memory_eod_dataset(required_etfs, end_date=clean_end)

    etf_max_iso = min(str(bundle["tickers"][sym][-1][0])[:10] for sym in required_etfs)
    sp_max_iso = pd.Timestamp(df_sp_raw["date"].max()).strftime("%Y-%m-%d")
    effective_end = min(etf_max_iso, sp_max_iso)
    if clean_end is not None:
        effective_end = min(effective_end, clean_end)

    s_sp_bh, s_sp_mma = _build_sp500_nominal_series_to_end(df_sp_raw, effective_end)
    s_6040 = _build_rebalanced_etf_series(weights_6040, bundle, effective_end_date=effective_end)
    s_perm = _build_rebalanced_etf_series(weights_perm, bundle, effective_end_date=effective_end)

    # Normalize each series to $100,000 benchmark path on its exact empirical start date
    norm_sp_bh = s_sp_bh * INITIAL_CAPITAL
    norm_sp_mma = s_sp_mma * INITIAL_CAPITAL

    peg_6040_dt = s_6040.index[0]
    peg_6040_val = float(norm_sp_bh.asof(peg_6040_dt))
    norm_6040 = (s_6040 / float(s_6040.iloc[0])) * peg_6040_val

    peg_perm_dt = s_perm.index[0]
    peg_perm_val = float(norm_sp_bh.asof(peg_perm_dt))
    norm_perm = (s_perm / float(s_perm.iloc[0])) * peg_perm_val

    raw_map = {
        "S&P 500 Buy & Hold": s_sp_bh,
        "S&P 500 Multi-Moving Average (MMA)": s_sp_mma,
        "Classic 60/40 Buy & Hold": s_6040,
        "Permanent Portfolio Buy & Hold": s_perm,
    }
    norm_map = {
        "S&P 500 Buy & Hold": norm_sp_bh,
        "S&P 500 Multi-Moving Average (MMA)": norm_sp_mma,
        "Classic 60/40 Buy & Hold": norm_6040,
        "Permanent Portfolio Buy & Hold": norm_perm,
    }

    end_yr = effective_end[:4]
    rally_key = f"2023–{end_yr} Mega-Cap Rally"
    full_key = f"Full Horizon (1995–{end_yr})"
    windows = (
        ("1995–1999 Index Boom", "1995-01-20", "1999-12-31"),
        ("2000–2009 Lost Decade", "2000-01-01", "2009-12-31"),
        ("Dot-Com Bust (2000–2002)", "2000-01-03", "2002-10-09"),
        ("2008 Financial Crisis", "2007-10-09", "2009-03-09"),
        ("2010–2021 Tech Expansion", "2010-01-01", "2021-12-31"),
        ("2020 COVID-19 Shock", "2020-02-19", "2020-03-23"),
        ("2022 Dual Stock-Bond Crash", "2022-01-01", "2022-12-31"),
        (rally_key, "2023-01-01", effective_end),
        (full_key, STUDY_START, effective_end),
    )

    era_stats: Dict[str, Dict[str, Any]] = {}
    for w_name, w_start, w_end in windows:
        era_stats[w_name] = {"start": w_start, "end": w_end, "strategies": {}}
        for s_name, s_raw in raw_map.items():
            if s_raw.index[0] > pd.Timestamp(w_start) and w_name != full_key:
                continue
            sub = s_raw.loc[w_start:w_end]
            if len(sub) < 10:
                continue
            years = (sub.index[-1] - sub.index[0]).days / 365.25
            tot_ret = (float(sub.iloc[-1]) / float(sub.iloc[0]) - 1.0) * 100.0
            cagr = calculate_cagr(float(sub.iloc[-1]), float(sub.iloc[0]), years) * 100.0
            mdd = calculate_max_drawdown(sub.values) * 100.0
            d_rets = sub.pct_change().dropna().values
            sharpe = calculate_sharpe_ratio(d_rets, 0.0, 252)
            era_stats[w_name]["strategies"][s_name] = {
                "start_date": sub.index[0].strftime("%Y-%m-%d"),
                "end_date": sub.index[-1].strftime("%Y-%m-%d"),
                "years": round(years, 2),
                "total_return_pct": round(tot_ret, 2),
                "cagr_pct": round(cagr, 2),
                "max_drawdown_pct": round(mdd, 2),
                "sharpe": round(sharpe, 2),
            }

    return {
        "effective_end_date": effective_end,
        "rally_key": rally_key,
        "full_key": full_key,
        "stagflation": stagflation,
        "raw_map": raw_map,
        "norm_map": norm_map,
        "peg_6040": {"date": peg_6040_dt.strftime("%Y-%m-%d"), "value": round(peg_6040_val, 0)},
        "peg_perm": {"date": peg_perm_dt.strftime("%Y-%m-%d"), "value": round(peg_perm_val, 0)},
        "era_stats": era_stats,
    }


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds interactive Plotly charts for `buying-insurance-against-yesterdays-crash`."""
    res = compute_paradigm_metrics(end_date=end_date)
    raw_map: Dict[str, pd.Series] = res["raw_map"]
    norm_map: Dict[str, pd.Series] = res["norm_map"]
    era_stats: Dict[str, Dict[str, Any]] = res["era_stats"]
    end_yr = str(res["effective_end_date"])[:4]
    rally_key = str(res["rally_key"])

    style_meta = [
        ("S&P 500 Multi-Moving Average (MMA)", STRATEGY_TREND_MMA, 2.5),
        ("S&P 500 Buy & Hold", STRATEGY_BUY_AND_HOLD, 2.0),
        ("Classic 60/40 Buy & Hold", STRATEGY_BENCHMARK_BALANCED, 1.9),
        ("Permanent Portfolio Buy & Hold", STRATEGY_ALT_MODERATE, 1.9),
    ]

    growth_traces: List[Dict[str, Any]] = []
    drawdown_traces: List[Dict[str, Any]] = []

    for label, color, width in style_meta:
        s_norm = norm_map[label]
        s_raw = raw_map[label]
        dd_series = pd.Series(calculate_drawdown(s_raw.values) * 100.0, index=s_raw.index)
        keep_dts = _compact_series_preserving_extrema(s_norm, dd_series, stride=8)

        x_dates = [dt.strftime("%Y-%m-%d") for dt in keep_dts]
        y_wealth = [round(float(s_norm.loc[dt]), 2) for dt in keep_dts]
        y_dd = [round(float(dd_series.loc[dt]), 2) for dt in keep_dts]

        growth_traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": label,
                "x": x_dates,
                "y": y_wealth,
                "line": {"color": color, "width": width},
                "hovertemplate": f"{label}<br>%{{x}}: $%{{y:,.0f}}<extra></extra>",
            }
        )
        drawdown_traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": label,
                "x": x_dates,
                "y": y_dd,
                "line": {"color": color, "width": width},
                "hovertemplate": f"{label}<br>%{{x}}: %{{y:.1f}}%<extra></extra>",
            }
        )

    chart_growth: Dict[str, Any] = {
        "title": f"Growth of $100,000 Across Portfolio Models (1995–{end_yr})",
        "subtitle": (
            "Log-scale cumulative equity from January 1995; ETF allocations entering in 2003 (60/40) "
            "and 2007 (Permanent Portfolio) start at the S&P 500 dollar level on inception"
        ),
        "data": growth_traces,
        "layout": base_layout(
            xaxis={"title": "Year"},
            yaxis={
                "title": "Portfolio Value ($, Log Scale)",
                "tickprefix": "$",
                "type": "log",
            },
            margin={"t": 36, "r": 20, "b": 54, "l": 64},
        ),
    }

    chart_drawdown: Dict[str, Any] = {
        "title": f"Underwater Drawdown Profiles Across Market Crashes (1995–{end_yr})",
        "subtitle": (
            "Peak-to-trough percentage declines through the Dot-Com Bust, 2008 Financial Crisis, "
            "2020 COVID-19 Shock, and 2022 Dual Stock-Bond Crash"
        ),
        "data": drawdown_traces,
        "layout": base_layout(
            xaxis={"title": "Year"},
            yaxis={"title": "Drawdown from Prior Peak (%)", "ticksuffix": "%"},
            margin={"t": 36, "r": 20, "b": 54, "l": 56},
        ),
    }

    bar_eras = [
        ("1995–1999 Index Boom", "1995–1999 Index Boom"),
        ("2000–2009 Lost Decade", "2000–2009 Lost Decade"),
        ("2010–2021 Tech Expansion", "2010–2021 Tech Expansion"),
        ("2022 Dual Stock-Bond Crash", "2022 Dual Crash"),
        (rally_key, f"2023–{end_yr} Rally"),
    ]
    bar_traces: List[Dict[str, Any]] = []
    for label, color, _ in style_meta:
        xs: List[str] = []
        ys: List[float] = []
        for era_key, era_short in bar_eras:
            st = era_stats[era_key]["strategies"].get(label)
            if st is not None:
                xs.append(era_short)
                ys.append(float(st["cagr_pct"]))
        bar_traces.append(
            {
                "type": "bar",
                "name": label,
                "x": xs,
                "y": ys,
                "marker": {"color": color},
                "hovertemplate": f"{label}<br>%{{x}}: %{{y:.2f}}% CAGR<extra></extra>",
            }
        )

    layout_eras = base_layout(
        xaxis={"title": "Market Cycle"},
        yaxis={"title": "Annualized Return / CAGR (%)", "ticksuffix": "%"},
        margin={"t": 36, "r": 20, "b": 54, "l": 56},
    )
    layout_eras["barmode"] = "group"

    chart_eras: Dict[str, Any] = {
        "title": "Annualized Return (CAGR) Across Five Market Eras",
        "subtitle": (
            "Each era's passive consensus winner struggled when macro conditions rotated in the next cycle"
        ),
        "data": bar_traces,
        "layout": layout_eras,
    }

    return {
        "growth_of_100k_across_eras": chart_growth,
        "drawdowns_across_major_crashes": chart_drawdown,
        "annualized_returns_by_era": chart_eras,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Generates and writes `charts.json` for `buying-insurance-against-yesterdays-crash`."""
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for buying-insurance-against-yesterdays-crash.",
        argv,
    )
    charts = build_charts(end_date=end_date)
    violations = find_non_viz_config_colors(charts)
    if violations:
        raise ValueError(f"Off-palette colors detected in {SLUG}: {violations}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    res = compute_paradigm_metrics(end_date=end_date)
    print(f"Wrote {len(charts)} charts to {OUTPUT_PATH} (effective_end={res['effective_end_date']})")
    print("Stagflation 1968-1982:", res["stagflation"])
    print("Peg 60/40:", res["peg_6040"], "| Peg Perm:", res["peg_perm"])
    for name, s in res["norm_map"].items():
        print(
            f"  Ending wealth {name:<36}: ${s.iloc[-1]:,.0f} "
            f"(from {s.index[0].strftime('%Y-%m-%d')} to {s.index[-1].strftime('%Y-%m-%d')})"
        )
    for w_name, block in res["era_stats"].items():
        print(f"=== {w_name} ({block['start']} .. {block['end']}) ===")
        for s_name, st in block["strategies"].items():
            print(
                f"  {s_name:<36}: CAGR={st['cagr_pct']:>6.2f}% | Tot={st['total_return_pct']:>7.2f}% "
                f"| MaxDD={st['max_drawdown_pct']:>6.2f}% | Sharpe={st['sharpe']:>5.2f} ({st['years']:.2f}y)"
            )


if __name__ == "__main__":
    main()
