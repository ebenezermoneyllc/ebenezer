#!/usr/bin/env python3
"""
Standalone Plotly chart generator for Ebenezer Money guide:
"Capital Gains Tax Drag on Trend Rules: Taxable vs. Retirement Accounts"

Evaluates Buy & Hold, 50/200-Day Moving Average (MA), Single Moving Average (SMA),
and Multi-Moving Average (MMA) across Ebenezer Money's bundled Stock and Bond ETFs
under Retirement (0% tax) vs. Taxable (35% short-term / 20% long-term capital gains tax).
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ebenezer.config import (
    DEFAULT_SLIPPAGE_RATE,
    FALLBACK_RISK_FREE_RATE,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_EXCESS_RETURN_MMA,
    STRATEGY_EXCESS_RETURN_SMA,
    STRATEGY_MA,
)
from ebenezer.finance.strategy_config import load_strategies
from ebenezer.finance.trade_engine import (
    calculate_first_valid_index,
    simulate_backtest,
    simulate_ensemble_backtest,
)
from ebenezer.market_data import load_in_memory_eod_dataset, lookup_rf_rate
from ebenezer.models import BacktestResult, EnsembleParams, StrategyParams
from scripts.guides._chart_helpers import (
    BUCKET_TAXABLE,
    BUCKET_TRADITIONAL,
    STRATEGY_BUY_AND_HOLD as COLOR_STRATEGY_BUY_AND_HOLD,
    STRATEGY_TREND_MMA,
    base_layout,
    parse_guide_cli_args,
)

SLUG = "capital-gains-tax-impacts-on-trend-rules"
GUIDE_DATA_DIR = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG

ST_TAX_RATE = 0.35
LT_TAX_RATE = 0.20


def _build_ticker_df(ticker: str, category: str, bars: List[List[Any]], rf_by_month: Dict[str, float]) -> pd.DataFrame:
    dates = [str(b[0]) for b in bars]
    opens = [float(b[1]) for b in bars]
    closes = [float(b[3]) for b in bars]
    rf_pct = [
        max(float(lookup_rf_rate(d, rf_by_month, FALLBACK_RISK_FREE_RATE)) * 100.0, 1e-4)
        for d in dates
    ]
    df = pd.DataFrame(
        {
            "date": dates,
            "adj_open": opens,
            "adj_close": closes,
            "risk_free_interest_rate": rf_pct,
        }
    )
    df.attrs["ticker"] = ticker
    df.attrs["category"] = category
    return df


def _build_rule_params(
    cat_block: Dict[str, Any],
    rule: str,
    st_tax: float,
    lt_tax: float,
) -> Tuple[Union[StrategyParams, List[EnsembleParams]], List[StrategyParams]]:
    if rule == "BH":
        p = StrategyParams(
            strategy_id=STRATEGY_BUY_AND_HOLD,
            ma_short=0,
            ma_long=0,
            stop_loss=0.0,
            slippage_rate=0.0,
            short_term_tax_rate=st_tax,
            long_term_tax_rate=lt_tax,
        )
        return p, [p]

    if rule == "MA":
        ma_list = cat_block.get(STRATEGY_MA)
        if not ma_list:
            raise ValueError(f"Missing required {STRATEGY_MA} configuration block.")
        m_cfg = ma_list[0]
        p = StrategyParams(
            strategy_id=STRATEGY_MA,
            ma_short=int(m_cfg["ma_short"]),
            ma_long=int(m_cfg["ma_long"]),
            stop_loss=float(m_cfg["stop_loss"]),
            slippage_rate=DEFAULT_SLIPPAGE_RATE,
            short_term_tax_rate=st_tax,
            long_term_tax_rate=lt_tax,
        )
        return p, [p]

    if rule == "SMA":
        sma_list = cat_block.get(STRATEGY_EXCESS_RETURN_SMA)
        if not sma_list:
            raise ValueError(f"Missing required {STRATEGY_EXCESS_RETURN_SMA} configuration block.")
        s_cfg = sma_list[0]
        p = StrategyParams(
            strategy_id=STRATEGY_EXCESS_RETURN_SMA,
            ma_short=int(s_cfg["ma_short"]),
            ma_long=int(s_cfg["ma_long"]),
            stop_loss=float(s_cfg["stop_loss"]),
            slippage_rate=DEFAULT_SLIPPAGE_RATE,
            short_term_tax_rate=st_tax,
            long_term_tax_rate=lt_tax,
        )
        return p, [p]

    mma_list = cat_block.get(STRATEGY_EXCESS_RETURN_MMA)
    if not mma_list:
        raise ValueError(f"Missing required {STRATEGY_EXCESS_RETURN_MMA} configuration block.")
    tot_pct = sum(float(item["percent_of_portfolio"]) for item in mma_list)
    if tot_pct <= 0.0:
        raise ValueError(f"Non-positive ensemble weight total in {STRATEGY_EXCESS_RETURN_MMA}.")
    ens: List[EnsembleParams] = []
    members: List[StrategyParams] = []
    for idx, item in enumerate(mma_list):
        w = float(item["percent_of_portfolio"]) / tot_pct
        mp = StrategyParams(
            strategy_id=STRATEGY_EXCESS_RETURN_MMA,
            ma_short=int(item["ma_short"]),
            ma_long=int(item["ma_long"]),
            stop_loss=float(item["stop_loss"]),
            slippage_rate=DEFAULT_SLIPPAGE_RATE,
            short_term_tax_rate=st_tax,
            long_term_tax_rate=lt_tax,
        )
        members.append(mp)
        ens.append(EnsembleParams(strategy_id=f"{STRATEGY_EXCESS_RETURN_MMA}_{idx + 1}", weight=w, params=mp))
    return ens, members


def _run_rule(
    df: pd.DataFrame,
    params_obj: Union[StrategyParams, List[EnsembleParams]],
    force_fvi: int,
    initial_capital: float = 100_000.0,
) -> BacktestResult:
    if isinstance(params_obj, list):
        return simulate_ensemble_backtest(df, params_obj, initial_wealth=initial_capital, force_fvi=force_fvi)
    return simulate_backtest(df, params_obj, initial_capital=initial_capital, force_fvi=force_fvi)


def compute_etf_tax_study(end_date: Optional[str] = None) -> Dict[str, Any]:
    """Runs tax-deferred vs. taxable backtests across the full Stock and Bond ETF universe."""
    investing_cfg = load_strategies().get("investing")
    if not isinstance(investing_cfg, dict):
        raise ValueError("strategies.json is missing required 'investing' configuration block.")

    stock_block = investing_cfg.get("stock-etfs")
    bond_block = investing_cfg.get("bond-etfs")
    if not isinstance(stock_block, dict) or not isinstance(bond_block, dict):
        raise ValueError("strategies.json is missing required 'stock-etfs' or 'bond-etfs' blocks.")

    stock_cfg_tickers = sorted(
        {str(t).strip().upper() for t in (stock_block.get("tickers") or []) if str(t).strip()}
    )
    bond_cfg_tickers = sorted(
        {str(t).strip().upper() for t in (bond_block.get("tickers") or []) if str(t).strip()}
    )
    if not stock_cfg_tickers or not bond_cfg_tickers:
        raise ValueError("Empty stock or bond ETF ticker universe in strategies.json.")

    all_requested = sorted(set(stock_cfg_tickers) | set(bond_cfg_tickers))
    bundle = load_in_memory_eod_dataset(all_requested, end_date=end_date)
    bundled_tickers = bundle["tickers"]
    rf_by_month = bundle.get("rf_by_month")
    if not isinstance(rf_by_month, dict) or not rf_by_month:
        raise ValueError("Risk-free yield map 'rf_by_month' is missing or empty.")

    stock_tickers = [t for t in stock_cfg_tickers if t in bundled_tickers]
    bond_tickers = [t for t in bond_cfg_tickers if t in bundled_tickers]
    if not stock_tickers or not bond_tickers:
        raise ValueError(
            f"Insufficient ETF price series loaded (stocks={len(stock_tickers)}, bonds={len(bond_tickers)})."
        )

    rules = ("BH", "MA", "SMA", "MMA")
    results: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        "stocks_deferred": {r: {"cagr": [], "max_dd": [], "sharpe": []} for r in rules},
        "stocks_taxable": {r: {"cagr": [], "max_dd": [], "sharpe": []} for r in rules},
        "bonds_deferred": {r: {"cagr": [], "max_dd": [], "sharpe": []} for r in rules},
        "bonds_taxable": {r: {"cagr": [], "max_dd": [], "sharpe": []} for r in rules},
    }

    spy_curves: Dict[str, Any] = {}
    bond_ticker_table: Dict[str, Dict[str, float]] = {}

    for group_key, tickers, cat_name, cat_block in (
        ("stocks", stock_tickers, "stock-etfs", stock_block),
        ("bonds", bond_tickers, "bond-etfs", bond_block),
    ):
        for sym in tickers:
            df = _build_ticker_df(sym, cat_name, bundled_tickers[sym], rf_by_month)
            all_members: List[StrategyParams] = []
            for r in rules:
                _, mems = _build_rule_params(cat_block, r, 0.0, 0.0)
                all_members.extend(mems)
            fvi = calculate_first_valid_index(df, all_members)

            for env_suffix, st_rate, lt_rate in (("deferred", 0.0, 0.0), ("taxable", ST_TAX_RATE, LT_TAX_RATE)):
                bucket = results[f"{group_key}_{env_suffix}"]
                for r in rules:
                    p_obj, _ = _build_rule_params(cat_block, r, st_rate, lt_rate)
                    bt = _run_rule(df, p_obj, force_fvi=fvi, initial_capital=100_000.0)
                    bucket[r]["cagr"].append(float(bt.metrics.cagr))
                    bucket[r]["max_dd"].append(float(bt.metrics.max_drawdown))
                    bucket[r]["sharpe"].append(float(bt.metrics.sharpe_ratio))

                    if sym == "SPY" and r in ("BH", "MMA"):
                        # Sample monthly end points from fvi onward for compact responsive Plotly rendering
                        valid_dates = [d.isoformat() for d in bt.dates[fvi:]]
                        valid_eq = [float(v) for v in bt.equity_curve[fvi:]]
                        step_indices = [
                            idx
                            for idx in range(len(valid_dates))
                            if idx == 0 or idx == len(valid_dates) - 1 or valid_dates[idx][:7] != valid_dates[idx - 1][:7]
                        ]
                        spy_curves["dates"] = [valid_dates[i] for i in step_indices]
                        spy_curves[f"{r}_{env_suffix}"] = [round(valid_eq[i], 2) for i in step_indices]
                        spy_curves[f"{r}_{env_suffix}_metrics"] = {
                            "cagr": round(float(bt.metrics.cagr), 2),
                            "max_dd": round(float(bt.metrics.max_drawdown), 2),
                            "sharpe": round(float(bt.metrics.sharpe_ratio), 2),
                        }

                    if group_key == "bonds" and sym in ("BND", "AGG", "IEF", "TLT") and r in ("BH", "MMA"):
                        bond_ticker_table.setdefault(sym, {})[f"{r}_{env_suffix}_cagr"] = round(
                            float(bt.metrics.cagr), 2
                        )
                        bond_ticker_table[sym][f"{r}_{env_suffix}_dd"] = round(
                            float(bt.metrics.max_drawdown), 2
                        )

    return {
        "stock_tickers": stock_tickers,
        "bond_tickers": bond_tickers,
        "results": results,
        "spy_curves": spy_curves,
        "bond_ticker_table": bond_ticker_table,
    }


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds interactive Plotly charts for Guide 5."""
    study = compute_etf_tax_study(end_date=end_date)
    res = study["results"]
    n_stocks = len(study["stock_tickers"])
    n_bonds = len(study["bond_tickers"])

    rule_keys = ["BH", "MA", "SMA", "MMA"]
    rule_labels = [
        "Buy & Hold",
        "50/200-Day MA",
        "Single Moving Average (SMA)",
        "Multi-Moving Average (MMA)",
    ]

    def _build_grouped_boxplot(
        deferred_bucket: str,
        taxable_bucket: str,
        metric: str,
        tickers_list: List[str],
        *,
        title: str,
        subtitle: str,
        xaxis_title: str,
        yaxis_title: str,
        hover_fmt: str,
        ticksuffix: Optional[str] = None,
    ) -> Dict[str, Any]:
        def _flat_series(bucket_name: str) -> Tuple[List[str], List[float], List[str]]:
            xs: List[str] = []
            ys: List[float] = []
            txts: List[str] = []
            for rk, rlabel in zip(rule_keys, rule_labels):
                vals = res[bucket_name][rk][metric]
                for sym_lbl, val in zip(tickers_list, vals):
                    xs.append(rlabel)
                    ys.append(round(float(val), 2))
                    txts.append(sym_lbl)
            return xs, ys, txts

        x_def, y_def, txt_def = _flat_series(deferred_bucket)
        x_tax, y_tax, txt_tax = _flat_series(taxable_bucket)
        yaxis_cfg: Dict[str, Any] = {"title": yaxis_title}
        if ticksuffix:
            yaxis_cfg["ticksuffix"] = ticksuffix

        layout = base_layout(
            xaxis={"title": xaxis_title},
            yaxis=yaxis_cfg,
            hovermode="closest",
            height=410,
        )
        layout["boxmode"] = "group"
        return {
            "title": title,
            "subtitle": subtitle,
            "data": [
                {
                    "type": "box",
                    "name": "Retirement Account (0% Tax)",
                    "x": x_def,
                    "y": y_def,
                    "text": txt_def,
                    "boxpoints": "outliers",
                    "marker": {"color": BUCKET_TRADITIONAL, "size": 4},
                    "line": {"color": BUCKET_TRADITIONAL, "width": 1.6},
                    "hovertemplate": f"%{{x}} · %{{text}}: {hover_fmt}<extra>Retirement (0% Tax)</extra>",
                },
                {
                    "type": "box",
                    "name": "Taxable Account (35% ST / 20% LT Tax)",
                    "x": x_tax,
                    "y": y_tax,
                    "text": txt_tax,
                    "boxpoints": "outliers",
                    "marker": {"color": BUCKET_TAXABLE, "size": 4},
                    "line": {"color": BUCKET_TAXABLE, "width": 1.6},
                    "hovertemplate": f"%{{x}} · %{{text}}: {hover_fmt}<extra>Taxable (35%/20% Tax)</extra>",
                },
            ],
            "layout": layout,
        }

    # Chart 1: Stock ETFs CAGR Distribution — Retirement (0% Tax) vs. Taxable (35% ST / 20% LT)
    chart_stock_cagr = _build_grouped_boxplot(
        "stocks_deferred",
        "stocks_taxable",
        "cagr",
        study["stock_tickers"],
        title=f"Annualized Growth (CAGR) Distribution Across {n_stocks} Stock ETFs",
        subtitle="Retirement account (0% tax) vs. Taxable account (35% short-term / 20% long-term capital gains tax)",
        xaxis_title="Portfolio Strategy",
        yaxis_title="Net Annualized CAGR (%)",
        hover_fmt="%{y:.2f}% CAGR",
        ticksuffix="%",
    )

    # Chart 2: Stock ETFs Max Drawdown Distribution — Retirement vs. Taxable
    chart_stock_dd = _build_grouped_boxplot(
        "stocks_deferred",
        "stocks_taxable",
        "max_dd",
        study["stock_tickers"],
        title=f"Maximum Drawdown Distribution Across {n_stocks} Stock ETFs",
        subtitle="Downside protection survives heavy capital gains taxation across the full stock ETF distribution",
        xaxis_title="Portfolio Strategy",
        yaxis_title="Maximum Drawdown (%)",
        hover_fmt="%{y:.1f}% max drawdown",
        ticksuffix="%",
    )

    # Chart 3: Bond ETFs CAGR Distribution — Retirement vs. Taxable
    chart_bond_cagr = _build_grouped_boxplot(
        "bonds_deferred",
        "bonds_taxable",
        "cagr",
        study["bond_tickers"],
        title=f"Annualized Growth (CAGR) Distribution Across {n_bonds} Bond ETFs",
        subtitle="Retirement account (0% tax) vs. Taxable account (35% short-term / 20% long-term capital gains tax)",
        xaxis_title="Bond Sleeve Strategy",
        yaxis_title="Net Annualized CAGR (%)",
        hover_fmt="%{y:.2f}% CAGR",
        ticksuffix="%",
    )

    # Chart 4: Bond ETFs Max Drawdown Distribution — Retirement vs. Taxable
    chart_bond_dd = _build_grouped_boxplot(
        "bonds_deferred",
        "bonds_taxable",
        "max_dd",
        study["bond_tickers"],
        title=f"Maximum Drawdown Distribution Across {n_bonds} Bond ETFs",
        subtitle="Post-tax Multi-Moving Average (MMA) cuts fixed-income bear-market drawdowns nearly in half",
        xaxis_title="Bond Sleeve Strategy",
        yaxis_title="Maximum Drawdown (%)",
        hover_fmt="%{y:.1f}% max drawdown",
        ticksuffix="%",
    )

    # Chart 5: SPY $100,000 Growth Curve (Log Scale) — Retirement vs. Taxable MMA & Buy & Hold
    spy = study["spy_curves"]
    chart_spy_log = {
        "title": "Growth of $100,000 in S&P 500 (SPY): Retirement vs. Taxable Accounts",
        "subtitle": (
            f"Full common empirical window ({spy['dates'][0]} to {spy['dates'][-1]}) "
            "under Next-Day Open (t + 1) execution (log scale)"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Buy & Hold — Retirement (0% Tax)",
                "x": spy["dates"],
                "y": spy["BH_deferred"],
                "line": {"color": COLOR_STRATEGY_BUY_AND_HOLD, "width": 2.0, "dash": "dot"},
                "hovertemplate": "%{x}: $%{y:,.0f}<extra>Buy & Hold (0% Tax)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Multi-Moving Average (MMA) — Retirement (0% Tax)",
                "x": spy["dates"],
                "y": spy["MMA_deferred"],
                "line": {"color": STRATEGY_TREND_MMA, "width": 2.6},
                "hovertemplate": "%{x}: $%{y:,.0f}<extra>MMA (0% Tax)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Buy & Hold — Taxable (20% Exit LTCG)",
                "x": spy["dates"],
                "y": spy["BH_taxable"],
                "line": {"color": BUCKET_TAXABLE, "width": 2.0, "dash": "dash"},
                "hovertemplate": "%{x}: $%{y:,.0f}<extra>Buy & Hold (Taxable)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Multi-Moving Average (MMA) — Taxable (35%/20% Tax)",
                "x": spy["dates"],
                "y": spy["MMA_taxable"],
                "line": {"color": BUCKET_TRADITIONAL, "width": 2.6},
                "hovertemplate": "%{x}: $%{y:,.0f}<extra>MMA (Taxable)</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Date"},
            yaxis={"title": "Portfolio Value ($)", "tickprefix": "$", "type": "log"},
        ),
    }

    return {
        "stock_etfs_cagr_comparison": chart_stock_cagr,
        "stock_etfs_drawdown_comparison": chart_stock_dd,
        "bond_etfs_cagr_comparison": chart_bond_cagr,
        "bond_etfs_drawdown_comparison": chart_bond_dd,
        "spy_growth_retirement_vs_taxable": chart_spy_log,
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate charts for Capital Gains Tax Drag on Trend Rules: Taxable vs. Retirement Accounts."
    )
    charts = build_charts(end_date=end_date)
    GUIDE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GUIDE_DATA_DIR / "charts.json"
    out_path.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(charts)} charts to {out_path}")


if __name__ == "__main__":
    main()
