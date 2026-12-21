"""
Standalone Plotly chart producer for guide:
`average-return-its-not-what-you-think`.

Quantifies the volatility drag gap (`g ≈ μ - σ² / 2`) between arithmetic mean returns
and geometric Compound Annual Growth Rate (CAGR) over 10,000 simulated 30-year paths
using `ebenezer.finance.core` and `ebenezer.finance.historical_data`.
"""

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (  # noqa: E402
    CONE_OPTIMAL_PLAN,
    CONE_P50_MEDIAN,
    CONE_SHOCK_MEDIAN,
    base_layout,
    build_wealth_cone_traces,
    parse_guide_cli_args,
    round_list,
)
from ebenezer.finance.core import calculate_cagr  # noqa: E402
from ebenezer.finance.historical_data import (  # noqa: E402
    calculate_historical_asset_metrics,
    load_historical_swr_dataset,
)

SLUG = "average-return-its-not-what-you-think"
OUTPUT_PATH = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"
NUM_SIMULATIONS = 10_000
NUM_YEARS = 30
MEAN_RETURN = 0.07
STD_DEV = 0.17
INITIAL_CAPITAL = 300_000.0
SEED = 42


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


def _resolve_sp500_real_vol_pct(end_date: Optional[str]) -> float:
    clean_end_date = _normalize_end_date(end_date)
    if clean_end_date is None:
        hist_metrics = calculate_historical_asset_metrics()
        return round(float(hist_metrics["sp500"]["vol"]) * 100.0, 1)

    df_m, _ = load_historical_swr_dataset()
    df_m = df_m.copy()
    df_m["cpi_rate"] = df_m["cpi"].pct_change().fillna(0.0)
    if len(df_m) > 1 and float(df_m.iloc[0]["ret_bh_factor"]) == 1.0:
        df_m = df_m.iloc[1:].copy()
    df_m = df_m[pd.to_datetime(df_m["date"]) <= pd.Timestamp(clean_end_date)].copy()
    if df_m.empty:
        raise ValueError(f"No historical S&P 500 observations found on or before {clean_end_date!r}.")
    r_real = df_m["ret_bh_factor"] / (1.0 + df_m["cpi_rate"]) - 1.0
    vol = round(float(np.std(np.log(1.0 + r_real)) * np.sqrt(12.0)), 4)
    return round(vol * 100.0, 1)


def compute_volatility_drag_simulation(
    num_simulations: int = NUM_SIMULATIONS,
    num_years: int = NUM_YEARS,
    mean_return: float = MEAN_RETURN,
    std_dev: float = STD_DEV,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Simulates 10,000 30-year return paths via an isolated RandomState without mutating global RNG."""
    rng = np.random.RandomState(seed)
    returns = rng.normal(loc=mean_return, scale=std_dev, size=(num_simulations, num_years))

    arithmetic_means = np.mean(returns, axis=1)
    wealth_factors = np.ones((num_simulations, num_years + 1), dtype=float)
    wealth_factors[:, 1:] = np.cumprod(np.maximum(1e-6, 1.0 + returns), axis=1)

    cagrs = np.array(
        [calculate_cagr(float(wealth_factors[i, -1]), 1.0, float(num_years)) for i in range(num_simulations)],
        dtype=float,
    )

    return {
        "arithmetic_means": arithmetic_means,
        "cagrs": cagrs,
        "wealth_trajectories": wealth_factors * INITIAL_CAPITAL,
    }


def build_charts(end_date: Optional[str] = None) -> dict[str, dict]:
    """Builds interactive Plotly charts illustrating arithmetic vs. geometric return drag."""
    sp500_real_vol_pct = _resolve_sp500_real_vol_pct(end_date)
    sim = compute_volatility_drag_simulation()

    cagrs_pct = sim["cagrs"] * 100.0
    avg_arith_pct = float(np.mean(sim["arithmetic_means"]) * 100.0)
    mean_cagr_pct = float(np.mean(cagrs_pct))
    median_cagr_pct = float(np.median(cagrs_pct))
    drag_pct = avg_arith_pct - mean_cagr_pct

    counts, bin_edges = np.histogram(cagrs_pct, bins=44)
    bin_centers = round_list((bin_edges[:-1] + bin_edges[1:]) / 2.0, 2)
    count_list = [int(c) for c in counts.tolist()]
    max_count = int(np.max(counts))

    hist_traces: List[Dict[str, Any]] = [
        {
            "type": "bar",
            "name": "Simulated 30-Year Geometric CAGRs",
            "x": bin_centers,
            "y": count_list,
            "marker": {"color": CONE_P50_MEDIAN},
            "hovertemplate": "30-Year CAGR ≈ %{x:.2f}%: %{y} paths<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"Median Geometric CAGR ({median_cagr_pct:.2f}%)",
            "x": [round(median_cagr_pct, 3), round(median_cagr_pct, 3)],
            "y": [0, max_count],
            "line": {"width": 2.5, "color": CONE_OPTIMAL_PLAN},
            "hovertemplate": f"Median Geometric CAGR: {median_cagr_pct:.2f}%<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"Arithmetic Mean Return ({avg_arith_pct:.2f}%)",
            "x": [round(avg_arith_pct, 3), round(avg_arith_pct, 3)],
            "y": [0, max_count],
            "line": {"width": 2.5, "dash": "dash", "color": CONE_SHOCK_MEDIAN},
            "hovertemplate": f"Arithmetic Mean: {avg_arith_pct:.2f}%<extra></extra>",
        },
    ]

    years_axis = list(range(0, NUM_YEARS + 1))
    traj_mat = sim["wealth_trajectories"]
    p10 = round_list(np.percentile(traj_mat, 10, axis=0))
    p25 = round_list(np.percentile(traj_mat, 25, axis=0))
    p50 = round_list(np.percentile(traj_mat, 50, axis=0))
    p75 = round_list(np.percentile(traj_mat, 75, axis=0))
    p90 = round_list(np.percentile(traj_mat, 90, axis=0))
    if min(p10) <= 0.0:
        raise ValueError("Log-scale volatility drag Ebenezer Money encountered non-positive percentile.")
    zero_vol_curve = round_list([INITIAL_CAPITAL * ((1.0 + MEAN_RETURN) ** yr) for yr in years_axis])

    cone_traces = build_wealth_cone_traces(
        years_axis,
        p10,
        p25,
        p50,
        p75,
        p90,
        median_name=f"Volatile Median (σ = 17%: ${p50[-1] / 1e6:.2f}M)",
    )
    cone_traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"Naive Zero-Volatility 7.0% Curve (${zero_vol_curve[-1] / 1e6:.2f}M)",
            "x": years_axis,
            "y": zero_vol_curve,
            "line": {"width": 2.5, "dash": "dash", "color": CONE_SHOCK_MEDIAN},
            "hovertemplate": "Year %{x} (σ = 0% Compounding): $%{y:,.0f}<extra></extra>",
        }
    )

    return {
        "cagr_distribution_histogram": {
            "title": "30-Year Geometric CAGR Distribution Across 10,000 Simulated Paths",
            "subtitle": f"Arithmetic mean μ = 7.0%, volatility σ = 17.0% (empirical S&P 500 real σ ≈ {sp500_real_vol_pct}%): volatility drag deducts {drag_pct:.2f}%/yr",
            "data": hist_traces,
            "layout": base_layout(
                {"title": "Realized 30-Year Annualized Return (CAGR %)", "ticksuffix": "%"},
                {"title": "Number of Simulated Paths"},
                hovermode="closest",
            ),
        },
        "volatility_drag_compounding_gap": {
            "title": "30-Year Growth of $300,000: Naive 7.0% Compounding vs. Volatile Median Path",
            "subtitle": "Annual return variance (σ² / 2 ≈ 1.45%/yr) pulls median 30-year wealth roughly $700,000 below a zero-volatility spreadsheet projection",
            "data": cone_traces,
            "layout": base_layout(
                {"title": "Years Invested", "tickformat": "d"},
                {
                    "title": "Portfolio Balance ($, Log Scale)",
                    "type": "log",
                    "tickmode": "array",
                    "tickvals": [100_000.0, 250_000.0, 500_000.0, 1_000_000.0, 2_500_000.0, 5_000_000.0, 10_000_000.0],
                    "ticktext": ["$100K", "$250K", "$500K", "$1.0M", "$2.5M", "$5.0M", "$10.0M"],
                },
            ),
        },
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts illustrating arithmetic mean return vs. geometric CAGR volatility drag."
    )
    charts = build_charts(end_date=end_date)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
