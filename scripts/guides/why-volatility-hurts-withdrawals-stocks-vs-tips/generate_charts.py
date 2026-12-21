"""
Standalone Plotly JSON chart producer for guide `why-volatility-hurts-withdrawals-stocks-vs-tips`.

Quantifies the extra compound real return that volatile assets must earn to match
a zero-volatility TIPS ladder over a 30-year retirement withdrawal horizon, using
`ebenezer.finance.decumulation_cone_engine` and `ebenezer.finance.historical_data`.
"""

from __future__ import annotations

from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (
    ASSET_BOND,
    ASSET_CASH,
    ASSET_OTHER,
    COLOR_SURFACE,
    CONE_P10_LINE,
    CONE_SHOCK_MEDIAN,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_TREND_MMA,
    base_layout,
    build_wealth_cone_failure_traces,
    build_wealth_cone_traces,
    parse_guide_cli_args,
)
from ebenezer.config import SURVIVAL_FLOOR_DOLLARS
from ebenezer.finance.decumulation_cone_engine import (
    calculate_zero_vol_breakeven_cagr,
    compute_iso_survival_frontier,
    simulate_decumulation_cone,
)
from ebenezer.finance.historical_data import (
    calculate_historical_asset_metrics,
    load_historical_swr_dataset,
)

SLUG: str = "why-volatility-hurts-withdrawals-stocks-vs-tips"
OUTPUT_CHARTS_PATH: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"

INITIAL_BALANCE: float = 1_000_000.0
ANNUAL_SPEND: float = 40_000.0
RETIREMENT_YEARS: int = 30
FRONTIER_RUNS: int = 2500
CONE_RUNS: int = 5000
LOG_AXIS_FLOOR_DOLLARS: float = float(SURVIVAL_FLOOR_DOLLARS)

ASSET_A_CAGR: float = 0.040
ASSET_A_VOL: float = 0.000
ASSET_B_CAGR: float = 0.080
ASSET_B_VOL: float = 0.160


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


def _resolve_historical_asset_metrics(end_date: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Loads full or `<= end_date` CPI-deflated empirical asset metrics purely in memory."""
    if end_date is None:
        return calculate_historical_asset_metrics(force_refresh=False)

    df_m, _ = load_historical_swr_dataset(force_refresh=False)
    df_m["cpi_rate"] = df_m["cpi"].pct_change().fillna(0.0)
    if len(df_m) > 1 and df_m.iloc[0]["ret_bh_factor"] == 1.0:
        df_m = df_m.iloc[1:].copy()
    df_m = df_m[df_m["date"] <= pd.Timestamp(end_date)].copy()
    if df_m.empty:
        raise ValueError(f"No historical monthly observations available on or before end_date={end_date!r}.")

    years_hist = len(df_m) / 12.0
    start_year = int(df_m["date"].min().year)
    end_year = int(df_m["date"].max().year)
    span_str = f"({start_year}–{end_year})"

    assets = {
        "sp500": df_m["ret_bh_factor"] - 1.0,
        "treas_5y": df_m["ret_treas_5y_duration"],
        "classic_6040": 0.60 * (df_m["ret_bh_factor"] - 1.0) + 0.40 * df_m["ret_treas_5y_duration"],
        "dynamic_100": df_m["ret_er_mma_factor"] - 1.0,
        "tbills": df_m["ret_rf"],
    }
    out: Dict[str, Dict[str, Any]] = {}
    for key, nom in assets.items():
        r_real = (1.0 + nom) / (1.0 + df_m["cpi_rate"]) - 1.0
        cagr = float((np.prod(1.0 + r_real) ** (1.0 / years_hist)) - 1.0)
        vol = float(np.std(np.log(1.0 + r_real)) * np.sqrt(12.0))
        out[key] = {
            "cagr": round(cagr, 4),
            "vol": round(vol, 4),
            "years": round(years_hist, 1),
            "start_year": start_year,
            "end_year": end_year,
            "span_str": span_str,
        }
    return out


def _build_depletable_log_line(
    values: Sequence[float],
    drop_y: float,
) -> Tuple[List[Optional[float]], List[str], bool]:
    """
    Formats a standalone line trace on a logarithmic dollar y-axis without clamping positive values:
    - Positive balances (`v > 0`) pass through unmodified.
    - The single depletion transition point (`prev > 0` and `v <= 0`) drops to `drop_y` below the axis floor.
    - Subsequent `$0` periods emit `None` (`null`) so no artificial flat shelf appears at the floor.
    """
    plot_y: List[Optional[float]] = []
    hover_labels: List[str] = []
    has_depletion = False
    for idx, raw in enumerate(values):
        val = float(raw)
        if val > 0.0:
            rounded = round(val, 0)
            plot_y.append(rounded)
            hover_labels.append(f"${rounded:,.0f}")
        else:
            has_depletion = True
            prev_pos = idx > 0 and float(values[idx - 1]) > 0.0
            plot_y.append(round(float(drop_y), 2) if prev_pos else None)
            hover_labels.append("$0 (Depleted)")
    return plot_y, hover_labels, has_depletion


def compute_guide_simulation_summary(end_date: Optional[str] = None) -> Dict[str, Any]:
    """Computes zero-volatility breakeven, 95%/99% Iso-Survival Frontiers, wealth cones, and empirical asset metrics."""
    clean_end_date = _normalize_end_date(end_date)

    zero_vol_be = calculate_zero_vol_breakeven_cagr(
        initial_balance=INITIAL_BALANCE,
        annual_withdrawal=ANNUAL_SPEND,
        horizon_years=RETIREMENT_YEARS,
    )

    vol_grid = [0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24]
    frontier_95 = compute_iso_survival_frontier(
        target_survival_rate=95.0,
        initial_balance=INITIAL_BALANCE,
        annual_withdrawal=ANNUAL_SPEND,
        horizon_years=RETIREMENT_YEARS,
        vol_grid=vol_grid,
        runs=FRONTIER_RUNS,
        seed=42,
    )
    frontier_99 = compute_iso_survival_frontier(
        target_survival_rate=99.0,
        initial_balance=INITIAL_BALANCE,
        annual_withdrawal=ANNUAL_SPEND,
        horizon_years=RETIREMENT_YEARS,
        vol_grid=vol_grid,
        runs=FRONTIER_RUNS,
        seed=42,
    )

    cone_a = simulate_decumulation_cone(
        cagr=ASSET_A_CAGR,
        volatility=ASSET_A_VOL,
        initial_balance=INITIAL_BALANCE,
        annual_withdrawal=ANNUAL_SPEND,
        horizon_years=RETIREMENT_YEARS,
        runs=CONE_RUNS,
        seed=42,
    )
    cone_b = simulate_decumulation_cone(
        cagr=ASSET_B_CAGR,
        volatility=ASSET_B_VOL,
        initial_balance=INITIAL_BALANCE,
        annual_withdrawal=ANNUAL_SPEND,
        horizon_years=RETIREMENT_YEARS,
        runs=CONE_RUNS,
        seed=42,
    )

    hist_metrics = _resolve_historical_asset_metrics(clean_end_date)
    start_yr = int(hist_metrics["sp500"]["start_year"])
    end_yr = int(hist_metrics["sp500"]["end_year"])
    span_label = f"({start_yr}–{end_yr})"

    v_arr = np.asarray([p["volatility"] * 100.0 for p in frontier_99], dtype=float)
    c95_arr = np.asarray([p["required_cagr"] * 100.0 for p in frontier_95], dtype=float)
    c99_arr = np.asarray([p["required_cagr"] * 100.0 for p in frontier_99], dtype=float)

    asset_defs = [
        ("Zero-Volatility TIPS Breakeven Floor", 0.0, zero_vol_be, ASSET_BOND),
        (f"3-Month T-Bills / Cash {span_label}", hist_metrics["tbills"]["vol"], hist_metrics["tbills"]["cagr"], ASSET_CASH),
        (f"5-Year U.S. Treasuries {span_label}", hist_metrics["treas_5y"]["vol"], hist_metrics["treas_5y"]["cagr"], ASSET_OTHER),
        (f"Classic 60/40 Portfolio {span_label}", hist_metrics["classic_6040"]["vol"], hist_metrics["classic_6040"]["cagr"], STRATEGY_BENCHMARK_BALANCED),
        (
            f"100% Stocks with Multi-Moving Average (MMA) {span_label}",
            hist_metrics["dynamic_100"]["vol"],
            hist_metrics["dynamic_100"]["cagr"],
            STRATEGY_TREND_MMA,
        ),
        (f"S&P 500 Buy & Hold {span_label}", hist_metrics["sp500"]["vol"], hist_metrics["sp500"]["cagr"], STRATEGY_BUY_AND_HOLD),
    ]

    asset_records: List[Dict[str, Any]] = []
    for label, vol_dec, cagr_dec, color in asset_defs:
        vol_pct = float(vol_dec) * 100.0
        cagr_pct = float(cagr_dec) * 100.0
        req_95 = float(np.interp(vol_pct, v_arr, c95_arr))
        req_99 = float(np.interp(vol_pct, v_arr, c99_arr))
        asset_records.append(
            {
                "name": label,
                "vol_pct": round(vol_pct, 2),
                "real_cagr_pct": round(cagr_pct, 2),
                "req_95_pct": round(req_95, 2),
                "cushion_95_pct": round(cagr_pct - req_95, 2),
                "req_99_pct": round(req_99, 2),
                "cushion_99_pct": round(cagr_pct - req_99, 2),
                "color": color,
            }
        )

    cash_cagr = float(hist_metrics["tbills"]["cagr"])
    if cash_cagr > 0.0 and (cash_cagr * INITIAL_BALANCE) < ANNUAL_SPEND:
        cash_depletion_years = -math.log(1.0 - (cash_cagr * INITIAL_BALANCE) / ANNUAL_SPEND) / math.log(1.0 + cash_cagr)
    else:
        cash_depletion_years = INITIAL_BALANCE / ANNUAL_SPEND

    return {
        "end_date": clean_end_date,
        "zero_vol_be_pct": round(zero_vol_be * 100.0, 2),
        "cash_depletion_years": round(cash_depletion_years, 1),
        "frontier_95": frontier_95,
        "frontier_99": frontier_99,
        "cone_a": cone_a,
        "cone_b": cone_b,
        "asset_records": asset_records,
        "hist_years": hist_metrics["sp500"]["years"],
        "start_year": start_yr,
        "end_year": end_yr,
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
    f95 = sim["frontier_95"]
    f99 = sim["frontier_99"]
    zbe_pct = sim["zero_vol_be_pct"]
    cone_a = sim["cone_a"]
    cone_b = sim["cone_b"]

    vols_pct = [round(float(p["volatility"]) * 100.0, 1) for p in f99]
    req_99_pct = [round(float(p["required_cagr"]) * 100.0, 2) for p in f99]
    req_95_pct = [round(float(p["required_cagr"]) * 100.0, 2) for p in f95]

    frontier_traces: List[Dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines+markers",
            "name": "99% 30-Year Survival Frontier",
            "x": vols_pct,
            "y": req_99_pct,
            "line": {"color": CONE_SHOCK_MEDIAN, "width": 3.0},
            "marker": {"size": 7, "color": CONE_SHOCK_MEDIAN},
            "hovertemplate": "Volatility σ = %{x:.1f}%<br>99% Survival Hurdle: %{y:.2f}% real CAGR<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines+markers",
            "name": "95% 30-Year Survival Frontier",
            "x": vols_pct,
            "y": req_95_pct,
            "line": {"color": CONE_P10_LINE, "width": 2.5, "dash": "dash"},
            "marker": {"size": 6, "color": CONE_P10_LINE},
            "hovertemplate": "Volatility σ = %{x:.1f}%<br>95% Survival Hurdle: %{y:.2f}% real CAGR<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"Zero-Volatility Minimum Survival Floor ({zbe_pct:.2f}%)",
            "x": [0.0, 24.0],
            "y": [zbe_pct, zbe_pct],
            "line": {"color": ASSET_BOND, "width": 1.6, "dash": "dot"},
            "hovertemplate": "Zero-Volatility Breakeven: %{y:.2f}% real CAGR<extra></extra>",
        },
    ]

    for rec in sim["asset_records"]:
        frontier_traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "name": rec["name"],
                "x": [rec["vol_pct"]],
                "y": [rec["real_cagr_pct"]],
                "marker": {
                    "size": 12,
                    "color": rec["color"],
                    "line": {"color": COLOR_SURFACE, "width": 1.8},
                },
                "hovertemplate": (
                    f"{rec['name']}<br>"
                    "Volatility σ: %{x:.2f}%<br>"
                    "Actual Real CAGR: %{y:.2f}%<br>"
                    f"vs. 95% Hurdle ({rec['req_95_pct']:.2f}%): {rec['cushion_95_pct']:+.2f}%<extra></extra>"
                ),
            }
        )

    chart_frontier: Dict[str, Any] = {
        "title": "Iso-Survival Return Frontier: Extra Return Needed to Offset Volatility",
        "subtitle": "Required Real Compound Return (%) for 95% and 99% 30-Year Survival at a 4.0% Initial Withdrawal Rate",
        "data": frontier_traces,
        "layout": base_layout(
            xaxis={
                "title": "Annual Return Volatility σ (%)",
                "ticksuffix": "%",
            },
            yaxis={
                "title": "Real Compound Annual Return (%)",
                "ticksuffix": "%",
            },
            hovermode="closest",
            height=430,
            margin={"l": 64, "r": 24, "t": 48, "b": 52},
        ),
    }

    years_axis = [int(y) for y in cone_b.years]
    drop_y = LOG_AXIS_FLOOR_DOLLARS * 0.5
    p1_y, p1_hover, has_depletion = _build_depletable_log_line(cone_b.p1, drop_y=drop_y)
    has_any_depletion = has_depletion or int(cone_b.failure_count) > 0
    max_cone_val = max(float(v) for v in cone_b.p90)
    lo_bound = LOG_AXIS_FLOOR_DOLLARS * 0.9 if has_any_depletion else max(LOG_AXIS_FLOOR_DOLLARS * 0.9, min(cone_b.p10) * 0.85)
    hi_bound = max_cone_val * 1.15

    cone_traces: List[Dict[str, Any]] = [
        *build_wealth_cone_failure_traces(
            years_axis,
            is_log=True,
            drop_y=drop_y,
            total_runs_label=cone_b.total_runs,
            failure_count=cone_b.failure_count,
            failure_min=cone_b.failure_min,
            failure_max=cone_b.failure_max,
            failure_paths=cone_b.failure_sample_paths,
            digits=0,
        ),
        *build_wealth_cone_traces(
            years_axis,
            cone_b.p10,
            cone_b.p25,
            cone_b.p50,
            cone_b.p75,
            cone_b.p90,
            median_name="Stocks (8% Real, 16% σ) — Median Balance",
            outer_band_name="Stocks (8% Real, 16% σ) — 10th–90th Percentile Band",
            inner_band_name="Stocks (8% Real, 16% σ) — 25th–75th Percentile Band",
            p90_name="Stocks (8% Real, 16% σ) — 90th Percentile",
            p75_name="Stocks (8% Real, 16% σ) — 75th Percentile",
            digits=0,
        ),
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Zero-Volatility 4.0% TIPS Baseline (100% Survival Floor)",
            "x": years_axis,
            "y": [round(float(v), 0) for v in cone_a.p50],
            "line": {"color": ASSET_BOND, "width": 3.0},
            "hovertemplate": "Year %{x} Zero-Vol TIPS Baseline: $%{y:,.0f}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Stocks (8% Real, 16% σ) — 1st Percentile (Left-Tail Depletion)",
            "x": years_axis,
            "y": p1_y,
            "customdata": p1_hover,
            "line": {"color": CONE_SHOCK_MEDIAN, "width": 2.2, "dash": "dot"},
            "hovertemplate": "Year %{x} Stocks 1st Pct: %{customdata}<extra></extra>",
        },
    ]

    chart_cones: Dict[str, Any] = {
        "title": "The Floor vs. The Ceiling: 30-Year Retirement Projection Cones",
        "subtitle": "Zero-Volatility 4.0% Real Baseline ($1,000,000 Flat Floor) vs. Volatile Stocks (8.0% Real Return, 16.0% σ)",
        "data": cone_traces,
        "layout": base_layout(
            xaxis="Retirement Year",
            yaxis={
                "title": "Real Portfolio Balance ($, Log Scale)",
                "type": "log",
                "tickprefix": "$",
                "range": [round(math.log10(lo_bound), 4), round(math.log10(hi_bound), 4)],
            },
            height=410,
            margin={"l": 72, "r": 24, "t": 44, "b": 48},
        ),
    }

    return {
        "iso_survival_frontier": chart_frontier,
        "floor_vs_ceiling_wealth_cones": chart_cones,
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for guide why-volatility-hurts-withdrawals-stocks-vs-tips."
    )
    sim = compute_guide_simulation_summary(end_date=end_date)
    charts = build_charts(end_date=end_date, sim=sim)
    OUTPUT_CHARTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CHARTS_PATH.write_text(
        json.dumps(charts, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    cb = sim["cone_b"]
    print(f"Wrote {OUTPUT_CHARTS_PATH} (end_date={end_date}, span={sim['start_year']}..{sim['end_year']})")
    print(f"Zero-vol breakeven: {sim['zero_vol_be_pct']:.2f}%, cash depletion: {sim['cash_depletion_years']:.1f} yrs")
    print(
        f"Asset B (8% / 16%): survival={cb.survival_rate:.2f}%, depletion={cb.depletion_probability:.2f}%, "
        f"p10=${cb.terminal_wealth_p10:,.0f}, p50=${cb.median_terminal_wealth:,.0f}, "
        f"p90=${cb.terminal_wealth_p90:,.0f}, p99=${cb.terminal_wealth_p99:,.0f}"
    )
    for p95, p99 in zip(sim["frontier_95"], sim["frontier_99"]):
        print(
            f"  Vol {p95['volatility']*100:4.1f}% -> 95%: {p95['required_cagr']*100:5.2f}% "
            f"(+{p95['volatility_tax']*100:5.2f}%) | 99%: {p99['required_cagr']*100:5.2f}% (+{p99['volatility_tax']*100:5.2f}%)"
        )
    for rec in sim["asset_records"]:
        print(
            f"  {rec['name']:56s}: CAGR={rec['real_cagr_pct']:5.2f}%, Vol={rec['vol_pct']:5.2f}%, "
            f"95% req={rec['req_95_pct']:5.2f}% ({rec['cushion_95_pct']:+5.2f}%), "
            f"99% req={rec['req_99_pct']:5.2f}% ({rec['cushion_99_pct']:+5.2f}%)"
        )


if __name__ == "__main__":
    main()
