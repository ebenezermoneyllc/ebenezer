"""
Standalone Plotly chart generator for the Ebenezer Money guide:
"Defending Your Savings Against Severe Market Downturns".

Evaluates Buy & Hold, 50/200-Day Moving Average (MA), Single Moving Average (SMA),
and Multi-Moving Average (MMA) trend rules across the full stock-ETF universe in
`ebenezer/data/strategies.json` via `ebenezer.market_data` and `ebenezer.finance.trade_engine`.
"""

from __future__ import annotations

from datetime import date
import functools
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (  # noqa: E402
    STATUS_FAIL,
    STRATEGY_ALT_MODERATE,
    STRATEGY_ALT_VARIANT,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_TREND_MMA,
    base_layout,
    find_non_viz_config_colors,
    hex_to_rgba,
    parse_guide_cli_args,
)
from ebenezer.config import (  # noqa: E402
    CASH_TICKERS,
    DEFAULT_SLIPPAGE_RATE,
    STRATEGY_EXCESS_RETURN_MMA,
    STRATEGY_EXCESS_RETURN_SMA,
    STRATEGY_MA,
    StrategyID,
)
from ebenezer.finance.strategy_config import load_strategies  # noqa: E402
from ebenezer.finance.trade_engine import (  # noqa: E402
    calculate_first_valid_index,
    simulate_backtest,
    simulate_ensemble_backtest,
)
from ebenezer.market_data import load_in_memory_eod_dataset, lookup_rf_rate  # noqa: E402
from ebenezer.models import BacktestResult, EnsembleParams, StrategyParams  # noqa: E402

SLUG: str = "defending-savings-against-severe-downturns"
OUTPUT_PATH: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"

INITIAL_QQQ_DOLLARS: float = 10_000.0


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


def _build_params_for_rule(
    cat_block: Dict[str, Any],
    rule: str,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
) -> Union[StrategyParams, List[EnsembleParams]]:
    if rule == "BH":
        return StrategyParams(
            strategy_id=StrategyID.BUY_AND_HOLD,
            ma_short=0,
            ma_long=0,
            stop_loss=0.0,
            slippage_rate=0.0,
        )
    if rule == "MA":
        cfg = (cat_block.get(STRATEGY_MA) or [{"ma_short": 50, "ma_long": 200, "stop_loss": 0.85}])[0]
        return StrategyParams(
            strategy_id=STRATEGY_MA,
            ma_short=int(cfg["ma_short"]),
            ma_long=int(cfg["ma_long"]),
            stop_loss=float(cfg["stop_loss"]),
            slippage_rate=float(slippage_rate),
        )
    if rule == "SMA":
        cfg = (cat_block.get(STRATEGY_EXCESS_RETURN_SMA) or [{"ma_short": 250, "ma_long": 250, "stop_loss": 0.85}])[0]
        return StrategyParams(
            strategy_id=STRATEGY_EXCESS_RETURN_SMA,
            ma_short=int(cfg["ma_short"]),
            ma_long=int(cfg["ma_long"]),
            stop_loss=float(cfg["stop_loss"]),
            slippage_rate=float(slippage_rate),
        )
    if rule == "MMA":
        mma_list = cat_block.get(STRATEGY_EXCESS_RETURN_MMA) or []
        if not mma_list:
            raise ValueError("Missing STRATEGY_EXCESS_RETURN_MMA configuration block.")
        tot_pct = sum(float(item.get("percent_of_portfolio", 100.0 / len(mma_list))) for item in mma_list)
        out: List[EnsembleParams] = []
        for idx, item in enumerate(mma_list):
            w = float(item.get("percent_of_portfolio", 100.0 / len(mma_list))) / tot_pct
            sp = StrategyParams(
                strategy_id=STRATEGY_EXCESS_RETURN_MMA,
                ma_short=int(item["ma_short"]),
                ma_long=int(item["ma_long"]),
                stop_loss=float(item["stop_loss"]),
                slippage_rate=float(slippage_rate),
            )
            out.append(EnsembleParams(strategy_id=f"{STRATEGY_EXCESS_RETURN_MMA}_{idx + 1}", weight=w, params=sp))
        return out
    raise ValueError(f"Unsupported rule: {rule!r}")


def _build_ticker_df(ticker: str, bundle: Dict[str, Any]) -> pd.DataFrame:
    bars = bundle["tickers"][ticker]
    rf_by_month: Dict[str, float] = bundle["rf_by_month"]
    fallback_rf = float(rf_by_month[max(rf_by_month.keys())]) if rf_by_month else 0.04

    dates = [str(b[0])[:10] for b in bars]
    adj_opens = [float(b[1]) for b in bars]
    adj_closes = [float(b[3]) for b in bars]
    rf_pct = [max(lookup_rf_rate(d, rf_by_month, fallback_rf) * 100.0, 1e-4) for d in dates]

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "adj_open": adj_opens,
            "adj_close": adj_closes,
            "risk_free_interest_rate": rf_pct,
        }
    )
    df.attrs["ticker"] = ticker
    return df


def _run_rule_backtest(
    df: pd.DataFrame,
    params_obj: Union[StrategyParams, List[EnsembleParams]],
    force_fvi: int,
) -> BacktestResult:
    if isinstance(params_obj, list):
        return simulate_ensemble_backtest(df, params_obj, initial_wealth=1.0, force_fvi=force_fvi)
    return simulate_backtest(df, params_obj, initial_capital=1.0, force_fvi=force_fvi)


@functools.lru_cache(maxsize=8)
def compute_stock_etf_study(end_date: Optional[str] = None) -> Dict[str, Any]:
    """Evaluates the stock-ETF universe across Buy & Hold, MA, SMA, and MMA (Investing & Trading)."""
    clean_end = _normalize_optional_end_date(end_date)
    strategies_cfg = load_strategies()
    inv_cfg = strategies_cfg["investing"]
    trd_cfg = strategies_cfg["trading"]

    stock_tickers = sorted(
        str(sym).strip().upper()
        for sym in (inv_cfg["stock-etfs"].get("tickers") or [])
        if str(sym).strip() and str(sym).strip().upper() not in CASH_TICKERS
    )
    if not stock_tickers:
        raise ValueError("No stock-etfs tickers configured in strategies.json.")

    bundle = load_in_memory_eod_dataset(stock_tickers, end_date=clean_end)
    loaded_syms = sorted(
        sym for sym in bundle["tickers"].keys() if not sym.startswith("^") and sym not in CASH_TICKERS
    )
    if not loaded_syms:
        raise ValueError("No stock ETF price series loaded from EOD dataset.")

    inv_block = inv_cfg["stock-etfs"]
    trd_block = trd_cfg["stock-etfs"]
    rule_specs: List[Tuple[str, str, Union[StrategyParams, List[EnsembleParams]]]] = [
        ("investing", "BH", _build_params_for_rule(inv_block, "BH")),
        ("investing", "MA", _build_params_for_rule(inv_block, "MA")),
        ("investing", "SMA", _build_params_for_rule(inv_block, "SMA")),
        ("investing", "MMA", _build_params_for_rule(inv_block, "MMA")),
        ("trading", "MMA_TRADING", _build_params_for_rule(trd_block, "MMA")),
    ]
    member_params: List[StrategyParams] = []
    for _, _, p_obj in rule_specs:
        if isinstance(p_obj, list):
            member_params.extend(ep.params for ep in p_obj)
        else:
            member_params.append(p_obj)

    records: List[Dict[str, Any]] = []
    qqq_detail: Dict[str, Any] = {}

    for sym in loaded_syms:
        df = _build_ticker_df(sym, bundle)
        df.attrs["category"] = "stock-etfs"

        common_fvi = calculate_first_valid_index(df, member_params)
        if len(df) <= common_fvi + 1:
            continue

        sym_results: Dict[str, BacktestResult] = {}
        for style_label, rule_key, p_obj in rule_specs:
            bt = _run_rule_backtest(df, p_obj, force_fvi=common_fvi)
            sym_results[rule_key] = bt
            m = bt.metrics
            records.append(
                {
                    "ticker": sym,
                    "category": "stock-etfs",
                    "style": style_label,
                    "rule": rule_key,
                    "fvi_date": pd.Timestamp(df["date"].iloc[common_fvi]).strftime("%Y-%m-%d"),
                    "end_date": pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"),
                    "cagr": float(m.cagr),
                    "max_drawdown": float(m.max_drawdown),
                    "sharpe_ratio": float(m.sharpe_ratio),
                    "sortino_ratio": float(m.sortino_ratio or 0.0),
                    "volatility": float(m.volatility),
                    "time_in_market": float(m.time_in_market),
                    "trades_per_year": float(m.trades_per_year or 0.0),
                }
            )

        if sym == "QQQ":
            dates_slice = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in df["date"].iloc[common_fvi:]]
            prices_slice = df["adj_close"].iloc[common_fvi:].astype(float).values
            bh_eq = np.asarray(sym_results["BH"].equity_curve[common_fvi:], dtype=float)
            ma_eq = np.asarray(sym_results["MA"].equity_curve[common_fvi:], dtype=float)
            sma_eq = np.asarray(sym_results["SMA"].equity_curve[common_fvi:], dtype=float)
            mma_eq = np.asarray(sym_results["MMA"].equity_curve[common_fvi:], dtype=float)
            sma_sig = np.asarray(sym_results["SMA"].signals[common_fvi:], dtype=float)

            qqq_detail = {
                "dates": dates_slice,
                "adj_close": prices_slice.tolist(),
                "bh_wealth": (bh_eq / bh_eq[0] * INITIAL_QQQ_DOLLARS).tolist(),
                "ma_wealth": (ma_eq / ma_eq[0] * INITIAL_QQQ_DOLLARS).tolist(),
                "sma_wealth": (sma_eq / sma_eq[0] * INITIAL_QQQ_DOLLARS).tolist(),
                "mma_wealth": (mma_eq / mma_eq[0] * INITIAL_QQQ_DOLLARS).tolist(),
                "sma_signals": sma_sig.tolist(),
                "metrics": {rk: sym_results[rk].metrics.model_dump() for rk in sym_results},
            }

    if not records or not qqq_detail:
        raise ValueError("Stock-ETF trend study produced empty records or missing QQQ series.")

    df_all = pd.DataFrame(records)
    return {
        "configured_stock_count": len(stock_tickers),
        "stock_etf_count": int(df_all["ticker"].nunique()),
        "df_all": df_all,
        "qqq": qqq_detail,
    }


def _compact_qqq_indices(
    dates: List[str],
    wealth_bh: List[float],
    signals: List[float],
    stride: int = 6,
) -> List[int]:
    n = len(dates)
    keep = set(range(0, n, max(1, stride)))
    keep.update({0, n - 1, int(np.argmin(wealth_bh)), int(np.argmax(wealth_bh))})
    for i in range(1, n):
        if signals[i] != signals[i - 1]:
            keep.add(i - 1)
            keep.add(i)
    return sorted(keep)


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds interactive Plotly chart specs for `defending-savings-against-severe-downturns`."""
    study = compute_stock_etf_study(end_date=end_date)
    stock_df: pd.DataFrame = study["df_all"]
    qqq = study["qqq"]
    n_stock = int(study["stock_etf_count"])

    # Chart 1: QQQ Cumulative Growth ($10,000 Initial, Log Scale)
    keep_idx = _compact_qqq_indices(qqq["dates"], qqq["bh_wealth"], qqq["sma_signals"], stride=6)
    q_dates = [qqq["dates"][i] for i in keep_idx]
    q_bh = [round(float(qqq["bh_wealth"][i]), 2) for i in keep_idx]
    q_ma = [round(float(qqq["ma_wealth"][i]), 2) for i in keep_idx]
    q_sma = [round(float(qqq["sma_wealth"][i]), 2) for i in keep_idx]
    q_mma = [round(float(qqq["mma_wealth"][i]), 2) for i in keep_idx]

    chart_qqq_growth: Dict[str, Any] = {
        "title": f"Growth of $10,000 in QQQ ({q_dates[0][:4]}–{q_dates[-1][:4]}): Buy & Hold vs. Trend Rules",
        "subtitle": (
            "Log-scale cumulative value with Next-Day Open (t + 1) execution, 5 bps transition slippage, "
            "and 3-month Treasury bill interest while in defensive cash"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Multi-Moving Average (MMA)",
                "x": q_dates,
                "y": q_mma,
                "line": {"color": STRATEGY_TREND_MMA, "width": 2.5},
                "hovertemplate": "MMA<br>%{x}: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Single Moving Average (SMA)",
                "x": q_dates,
                "y": q_sma,
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.0},
                "hovertemplate": "SMA<br>%{x}: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "50/200-Day Moving Average (MA)",
                "x": q_dates,
                "y": q_ma,
                "line": {"color": STRATEGY_ALT_MODERATE, "width": 1.8},
                "hovertemplate": "50/200-Day MA<br>%{x}: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Buy & Hold (QQQ)",
                "x": q_dates,
                "y": q_bh,
                "line": {"color": STRATEGY_BUY_AND_HOLD, "width": 1.8},
                "hovertemplate": "Buy & Hold<br>%{x}: $%{y:,.0f}<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Date"},
            yaxis={"title": "Portfolio Value ($, Log Scale)", "tickprefix": "$", "type": "log"},
            margin={"t": 36, "r": 20, "b": 54, "l": 64},
        ),
    }

    # Charts 2, 3 & 4: Maximum Drawdown, CAGR & Sharpe Ratio Boxplots Across Stock ETFs
    rule_order = [
        ("BH", "Buy & Hold", STRATEGY_BUY_AND_HOLD),
        ("SMA", "Single Moving Average (SMA)", STRATEGY_BENCHMARK_BALANCED),
        ("MA", "50/200-Day MA", STRATEGY_ALT_MODERATE),
        ("MMA", "Multi-Moving Average (MMA)", STRATEGY_TREND_MMA),
        ("MMA_TRADING", "MMA (Fast Trading Style)", STRATEGY_ALT_VARIANT),
    ]

    dd_box_traces: List[Dict[str, Any]] = []
    cagr_box_traces: List[Dict[str, Any]] = []
    sharpe_box_traces: List[Dict[str, Any]] = []
    for r_key, r_label, r_color in rule_order:
        sub = stock_df[stock_df["rule"] == r_key].sort_values("ticker")
        tickers_lbl = sub["ticker"].tolist()
        dd_vals = [round(float(v), 2) for v in sub["max_drawdown"].tolist()]
        cagr_vals = [round(float(v), 2) for v in sub["cagr"].tolist()]
        sh_vals = [round(float(v), 2) for v in sub["sharpe_ratio"].tolist()]

        dd_box_traces.append(
            {
                "type": "box",
                "name": r_label,
                "y": dd_vals,
                "text": tickers_lbl,
                "boxpoints": "all",
                "jitter": 0.32,
                "pointpos": -1.5,
                "marker": {"color": r_color, "size": 5},
                "line": {"color": r_color},
                "hovertemplate": f"{r_label}<br>%{{text}}: %{{y:.1f}}%<extra></extra>",
            }
        )
        cagr_box_traces.append(
            {
                "type": "box",
                "name": r_label,
                "y": cagr_vals,
                "text": tickers_lbl,
                "boxpoints": "all",
                "jitter": 0.32,
                "pointpos": -1.5,
                "marker": {"color": r_color, "size": 5},
                "line": {"color": r_color},
                "hovertemplate": f"{r_label}<br>%{{text}}: %{{y:.2f}}% CAGR<extra></extra>",
            }
        )
        sharpe_box_traces.append(
            {
                "type": "box",
                "name": r_label,
                "y": sh_vals,
                "text": tickers_lbl,
                "boxpoints": "all",
                "jitter": 0.32,
                "pointpos": -1.5,
                "marker": {"color": r_color, "size": 5},
                "line": {"color": r_color},
                "hovertemplate": f"{r_label}<br>%{{text}}: %{{y:.2f}}<extra></extra>",
            }
        )

    layout_dd_box = base_layout(
        xaxis={"title": "Trend Rule"},
        yaxis={"title": "Maximum Drawdown (%)", "ticksuffix": "%"},
        hovermode="closest",
        margin={"t": 24, "r": 20, "b": 56, "l": 56},
    )
    layout_dd_box["showlegend"] = False

    chart_dd_box: Dict[str, Any] = {
        "title": f"Maximum Drawdown Across {n_stock} Stock ETFs",
        "subtitle": (
            "Peak-to-trough loss distribution over each ETF's common post-warmup history "
            "(less negative values indicate stronger downside protection)"
        ),
        "data": dd_box_traces,
        "layout": layout_dd_box,
    }

    layout_cagr_box = base_layout(
        xaxis={"title": "Trend Rule"},
        yaxis={"title": "Annualized Return — CAGR (%)", "ticksuffix": "%"},
        hovermode="closest",
        margin={"t": 24, "r": 20, "b": 56, "l": 56},
    )
    layout_cagr_box["showlegend"] = False

    chart_cagr_box: Dict[str, Any] = {
        "title": f"Annualized Return (CAGR) Across {n_stock} Stock ETFs",
        "subtitle": (
            "Compound annual growth rate distribution over each ETF's common post-warmup history "
            "(comparing Investing Style and fast Trading Style trend rules against Buy & Hold)"
        ),
        "data": cagr_box_traces,
        "layout": layout_cagr_box,
    }

    layout_sharpe_box = base_layout(
        xaxis={"title": "Trend Rule"},
        yaxis={"title": "Annualized Sharpe Ratio"},
        hovermode="closest",
        margin={"t": 24, "r": 20, "b": 56, "l": 56},
    )
    layout_sharpe_box["showlegend"] = False

    chart_sharpe_box: Dict[str, Any] = {
        "title": f"Risk-Adjusted Return (Sharpe Ratio) Across {n_stock} Stock ETFs",
        "subtitle": (
            "Comparing long-term Investing Style trend rules and fast Trading Style MMA against Buy & Hold"
        ),
        "data": sharpe_box_traces,
        "layout": layout_sharpe_box,
    }

    # Chart 4: QQQ Price & SMA Defensive Cash Windows
    q_prices = [round(float(qqq["adj_close"][i]), 2) for i in keep_idx]
    full_dates = qqq["dates"]
    full_sigs = qqq["sma_signals"]
    cash_fill = hex_to_rgba(STATUS_FAIL, 0.14)
    cash_shapes: List[Dict[str, Any]] = []
    in_cash = False
    span_start = ""
    for idx_s, sig_val in enumerate(full_sigs):
        is_off = sig_val < 0.5
        if is_off and not in_cash:
            in_cash = True
            span_start = full_dates[idx_s]
        elif not is_off and in_cash:
            in_cash = False
            cash_shapes.append(
                {
                    "type": "rect",
                    "xref": "x",
                    "yref": "paper",
                    "x0": span_start,
                    "x1": full_dates[idx_s],
                    "y0": 0.0,
                    "y1": 1.0,
                    "fillcolor": cash_fill,
                    "line": {"width": 0},
                }
            )
    if in_cash:
        cash_shapes.append(
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": span_start,
                "x1": full_dates[-1],
                "y0": 0.0,
                "y1": 1.0,
                "fillcolor": cash_fill,
                "line": {"width": 0},
            }
        )

    layout_qqq_signals = base_layout(
        xaxis={"title": "Date"},
        yaxis={"title": "QQQ Adjusted Close ($, Log Scale)", "tickprefix": "$", "type": "log"},
        margin={"t": 24, "r": 20, "b": 52, "l": 60},
    )
    layout_qqq_signals["showlegend"] = False
    layout_qqq_signals["shapes"] = cash_shapes

    chart_qqq_signals: Dict[str, Any] = {
        "title": "QQQ Price History with Single Moving Average (SMA) Defensive Cash Windows",
        "subtitle": (
            "Shaded intervals mark periods when QQQ trailed its 250-day Treasury-hurdle trend "
            "or triggered its trailing stop and swept to 3-month Treasury bills"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "QQQ Adjusted Close ($)",
                "x": q_dates,
                "y": q_prices,
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.0},
                "hovertemplate": "QQQ<br>%{x}: $%{y:,.2f}<extra></extra>",
            }
        ],
        "layout": layout_qqq_signals,
    }

    return {
        "qqq_cumulative_growth": chart_qqq_growth,
        "stock_etf_max_drawdown_boxplot": chart_dd_box,
        "stock_etf_cagr_boxplot": chart_cagr_box,
        "stock_etf_sharpe_boxplot": chart_sharpe_box,
        "qqq_sma_defensive_cash_windows": chart_qqq_signals,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Generates and writes `charts.json` for `defending-savings-against-severe-downturns`."""
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for defending-savings-against-severe-downturns.",
        argv,
    )
    charts = build_charts(end_date=end_date)
    violations = find_non_viz_config_colors(charts)
    if violations:
        raise ValueError(f"Off-palette colors detected in {SLUG}: {violations}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    study = compute_stock_etf_study(end_date=end_date)
    df_all: pd.DataFrame = study["df_all"]
    print(f"Wrote {len(charts)} charts to {OUTPUT_PATH}")
    print(
        f"Stock ETF universe: {study['stock_etf_count']} evaluated "
        f"(configured={study['configured_stock_count']})"
    )
    for rk in ("BH", "MA", "SMA", "MMA", "MMA_TRADING"):
        r_sub = df_all[df_all["rule"] == rk]
        print(
            f"  {rk:<12}: MedDD={r_sub['max_drawdown'].median():>6.2f}% "
            f"(Q25={r_sub['max_drawdown'].quantile(0.25):>6.2f}%), "
            f"MedCAGR={r_sub['cagr'].median():>5.2f}%, "
            f"MedSharpe={r_sub['sharpe_ratio'].median():>5.2f}, "
            f"MedTIM={r_sub['time_in_market'].median():>5.1f}%, "
            f"MedTrades/yr={r_sub['trades_per_year'].median():>4.2f}"
        )
    qqq = study["qqq"]
    print("=== QQQ Detail ($10,000 initial) ===")
    for rk, m in qqq["metrics"].items():
        w_key = {"BH": "bh_wealth", "MA": "ma_wealth", "SMA": "sma_wealth", "MMA": "mma_wealth"}.get(rk)
        end_w = f"${qqq[w_key][-1]:,.0f}" if w_key else "N/A"
        print(
            f"  QQQ {rk:<12}: end={end_w}, CAGR={m['cagr']:.2f}%, MaxDD={m['max_drawdown']:.2f}%, "
            f"Sharpe={m['sharpe_ratio']:.2f}, TIM={m['time_in_market']:.1f}%"
        )


if __name__ == "__main__":
    main()
