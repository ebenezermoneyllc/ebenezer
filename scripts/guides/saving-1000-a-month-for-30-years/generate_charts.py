"""
Standalone Plotly chart producer for guide:
`saving-1000-a-month-for-30-years`.

Evaluates 30-year monthly inflation-adjusted savings ($1,000/month) across every
complete historical U.S. market starting cohort using `ebenezer.finance.historical_data`.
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
    CONE_NAIVE_PLAN,
    CONE_OPTIMAL_PLAN,
    CONE_P10_LINE,
    CONE_SHOCK_MEDIAN,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_BUY_AND_HOLD,
    base_layout,
    build_wealth_cone_traces,
    parse_guide_cli_args,
    round_list,
)
from ebenezer.finance.core import annual_to_period_rate  # noqa: E402
from ebenezer.finance.historical_data import load_historical_swr_dataset  # noqa: E402

SLUG = "saving-1000-a-month-for-30-years"
OUTPUT_PATH = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"
MONTHLY_SAVINGS = 1_000.0
ACCUMULATION_YEARS = 30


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


def compute_historical_cohorts(
    monthly_savings: float = MONTHLY_SAVINGS,
    accumulation_years: int = ACCUMULATION_YEARS,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Computes 30-year real accumulation trajectories for every complete January start cohort."""
    clean_end_date = _normalize_end_date(end_date)
    df_monthly, _ = load_historical_swr_dataset()
    df = df_monthly.copy().reset_index(drop=True)
    df["year"] = pd.to_datetime(df["date"]).dt.year
    df["month"] = pd.to_datetime(df["date"]).dt.month
    df["cpi_ratio"] = (df["cpi"] / df["cpi"].shift(1)).fillna(1.0)

    df["sp500_real"] = df["ret_bh_factor"] / df["cpi_ratio"]
    df["aaa_real"] = df["ret_aaa_corp_duration_factor"] / df["cpi_ratio"]
    df["mix50_real"] = 0.5 * df["sp500_real"] + 0.5 * df["aaa_real"]

    if clean_end_date is not None:
        df = df[pd.to_datetime(df["date"]) <= pd.Timestamp(clean_end_date)].copy().reset_index(drop=True)

    n_months = accumulation_years * 12
    start_years = sorted(int(y) for y in df["year"].unique())

    sp500_yearly_paths: Dict[int, List[float]] = {}
    sp500_finals: Dict[int, float] = {}
    mix50_yearly_paths: Dict[int, List[float]] = {}
    mix50_finals: Dict[int, float] = {}

    for sy in start_years:
        jan_rows = df[(df["year"] == sy) & (df["month"] == 1)]
        if jan_rows.empty:
            continue
        start_idx = int(jan_rows.index[0])
        if start_idx + n_months > len(df):
            continue

        sub = df.iloc[start_idx : start_idx + n_months]
        sp_factors = sub["sp500_real"].values.astype(float)
        mix_factors = sub["mix50_real"].values.astype(float)

        v_sp = 0.0
        v_mix = 0.0
        sp_annual: List[float] = []
        mix_annual: List[float] = []
        for m_idx in range(n_months):
            v_sp = (v_sp + monthly_savings) * sp_factors[m_idx]
            v_mix = (v_mix + monthly_savings) * mix_factors[m_idx]
            if (m_idx + 1) % 12 == 0:
                sp_annual.append(v_sp)
                mix_annual.append(v_mix)

        sp500_yearly_paths[sy] = sp_annual
        sp500_finals[sy] = v_sp
        mix50_yearly_paths[sy] = mix_annual
        mix50_finals[sy] = v_mix

    if not sp500_finals:
        raise ValueError("No complete 30-year historical cohorts found.")

    monthly_r_7pct = annual_to_period_rate(0.07, 12.0)
    const_val = 0.0
    const_annual: List[float] = []
    for m_idx in range(n_months):
        const_val = (const_val + monthly_savings) * (1.0 + monthly_r_7pct)
        if (m_idx + 1) % 12 == 0:
            const_annual.append(const_val)

    return {
        "cohort_years": sorted(sp500_finals.keys()),
        "sp500_yearly_paths": sp500_yearly_paths,
        "sp500_finals": sp500_finals,
        "mix50_yearly_paths": mix50_yearly_paths,
        "mix50_finals": mix50_finals,
        "const_7pct_annual": const_annual,
    }


def build_charts(end_date: Optional[str] = None) -> dict[str, dict]:
    """Builds Plotly JSON charts for 30-year $1,000/month historical cohorts."""
    sim = compute_historical_cohorts(end_date=end_date)
    cohort_years: List[int] = sim["cohort_years"]
    first_yr, last_yr = cohort_years[0], cohort_years[-1]
    years_axis = list(range(1, ACCUMULATION_YEARS + 1))

    sp_paths_mat = np.array([sim["sp500_yearly_paths"][y] for y in cohort_years], dtype=float)
    sp_p10 = np.percentile(sp_paths_mat, 10, axis=0)
    sp_p25 = np.percentile(sp_paths_mat, 25, axis=0)
    sp_p50 = np.percentile(sp_paths_mat, 50, axis=0)
    sp_p75 = np.percentile(sp_paths_mat, 75, axis=0)
    sp_p90 = np.percentile(sp_paths_mat, 90, axis=0)
    if not bool(np.all(sp_p10 > 0.0)):
        raise ValueError("Log-scale cohort Ebenezer Money encountered non-positive balance.")

    sp_series = pd.Series(sim["sp500_finals"])
    best_sp_yr = int(sp_series.idxmax())
    worst_sp_yr = int(sp_series.idxmin())
    best_sp_val = float(sp_series.max())
    worst_sp_val = float(sp_series.min())
    spread_mult = best_sp_val / worst_sp_val

    sp_traj_traces = build_wealth_cone_traces(
        years_axis,
        sp_p10,
        sp_p25,
        sp_p50,
        sp_p75,
        sp_p90,
        median_name="Historical Median Path",
        outer_band_name="10th–90th Cohort Band",
        inner_band_name="25th–75th Cohort Band",
        p90_name="90th Percentile Cohort",
        p75_name="75th Percentile Cohort",
    )
    sp_traj_traces.extend(
        [
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"Best Start ({best_sp_yr}: ${best_sp_val / 1e6:.2f}M)",
                "x": years_axis,
                "y": round_list(sim["sp500_yearly_paths"][best_sp_yr]),
                "line": {"width": 2.2, "color": CONE_OPTIMAL_PLAN},
                "hovertemplate": f"{best_sp_yr} Cohort Year %{{x}}: $%{{y:,.0f}}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"Worst Start ({worst_sp_yr}: ${worst_sp_val / 1e3:.0f}K)",
                "x": years_axis,
                "y": round_list(sim["sp500_yearly_paths"][worst_sp_yr]),
                "line": {"width": 2.2, "color": CONE_SHOCK_MEDIAN},
                "hovertemplate": f"{worst_sp_yr} Cohort Year %{{x}}: $%{{y:,.0f}}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "7.0% Constant Real Return",
                "x": years_axis,
                "y": round_list(sim["const_7pct_annual"]),
                "line": {"width": 2, "dash": "dash", "color": CONE_NAIVE_PLAN},
                "hovertemplate": "Year %{x} (7.0% Constant): $%{y:,.0f}<extra></extra>",
            },
        ]
    )

    sp_by_yr = round_list([sim["sp500_finals"][y] for y in cohort_years])
    mix_by_yr = round_list([sim["mix50_finals"][y] for y in cohort_years])
    sp_median_line = [round(float(sp_series.median()), 2)] * len(cohort_years)

    cohort_bar_traces = [
        {
            "type": "bar",
            "name": "100% S&P 500 Total Return",
            "x": cohort_years,
            "y": sp_by_yr,
            "marker": {"color": STRATEGY_BUY_AND_HOLD},
            "hovertemplate": "Start Year %{x} (100% S&P 500): $%{y:,.0f}<extra></extra>",
        },
        {
            "type": "bar",
            "name": "50% S&P 500 / 50% Corporate Bonds",
            "x": cohort_years,
            "y": mix_by_yr,
            "marker": {"color": STRATEGY_BENCHMARK_BALANCED},
            "hovertemplate": "Start Year %{x} (50/50 Mix): $%{y:,.0f}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"S&P 500 Median (${float(sp_series.median()) / 1e6:.2f}M)",
            "x": cohort_years,
            "y": sp_median_line,
            "line": {"width": 2, "dash": "dash", "color": CONE_P10_LINE},
            "hovertemplate": "S&P 500 Historical Median: $%{y:,.0f}<extra></extra>",
        },
    ]

    cohort_bar_layout = base_layout(
        {
            "title": "Starting Year of 30-Year Savings Window",
            "tickformat": "d",
        },
        {
            "title": "Ending 30-Year Real Balance ($)",
            "tickprefix": "$",
        },
        hovermode="x unified",
    )
    cohort_bar_layout["barmode"] = "group"

    percentiles_labels = ["Minimum", "10th Pct", "25th Pct", "Median (50th)", "75th Pct", "90th Pct", "Maximum"]
    pct_points = [0, 10, 25, 50, 75, 90, 100]
    sp_pct_vals = round_list([np.percentile(list(sim["sp500_finals"].values()), p) for p in pct_points])
    mix_pct_vals = round_list([np.percentile(list(sim["mix50_finals"].values()), p) for p in pct_points])

    dist_layout = base_layout(
        {
            "title": "Historical Outcome Percentile",
        },
        {
            "title": "Ending 30-Year Real Balance ($)",
            "tickprefix": "$",
        },
        hovermode="x unified",
    )
    dist_layout["barmode"] = "group"

    return {
        "sp500_cohort_trajectories": {
            "title": f"S&P 500 30-Year Real Accumulation Cone ($1,000/Month, {first_yr}–{last_yr} Starts)",
            "subtitle": f"Inflation-adjusted portfolio growth across {len(cohort_years)} complete 30-year cohorts ({spread_mult:.2f}× spread from worst to best start)",
            "data": sp_traj_traces,
            "layout": base_layout(
                {
                    "title": "Years of Saving $1,000/Month",
                    "tickformat": "d",
                },
                {
                    "title": "Real Portfolio Value ($, Log Scale)",
                    "type": "log",
                    "tickmode": "array",
                    "tickvals": [10_000.0, 25_000.0, 50_000.0, 100_000.0, 250_000.0, 500_000.0, 1_000_000.0, 2_500_000.0],
                    "ticktext": ["$10K", "$25K", "$50K", "$100K", "$250K", "$500K", "$1.0M", "$2.5M"],
                },
            ),
        },
        "sp500_vs_5050_cohort_outcomes": {
            "title": f"30-Year Ending Real Wealth by Starting Cohort Year ({first_yr}–{last_yr})",
            "subtitle": "Every bar shows the inflation-adjusted 30-year ending balance for a saver investing $1,000/month starting that January",
            "data": cohort_bar_traces,
            "layout": cohort_bar_layout,
        },
        "ending_wealth_distribution": {
            "title": "30-Year Ending Wealth Percentiles: 100% S&P 500 vs. 50/50 Stocks & Bonds",
            "subtitle": "Adding 50% investment-grade corporate bonds narrows top-end dispersion while lowering median 30-year compounding",
            "data": [
                {
                    "type": "bar",
                    "name": "100% S&P 500",
                    "x": percentiles_labels,
                    "y": sp_pct_vals,
                    "marker": {"color": STRATEGY_BUY_AND_HOLD},
                    "hovertemplate": "%{x} (100% S&P 500): $%{y:,.0f}<extra></extra>",
                },
                {
                    "type": "bar",
                    "name": "50/50 Stocks & Corporate Bonds",
                    "x": percentiles_labels,
                    "y": mix_pct_vals,
                    "marker": {"color": STRATEGY_BENCHMARK_BALANCED},
                    "hovertemplate": "%{x} (50/50 Mix): $%{y:,.0f}<extra></extra>",
                },
            ],
            "layout": dist_layout,
        },
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for 30-year $1,000/month historical savings cohorts."
    )
    charts = build_charts(end_date=end_date)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
