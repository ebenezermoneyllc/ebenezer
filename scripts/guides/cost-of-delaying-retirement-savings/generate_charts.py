"""
Standalone Plotly chart producer for guide:
`cost-of-delaying-retirement-savings`.

Models Time Value of Money (TVM) compounding curves, logarithmic target-crossing penalties,
and out-of-pocket principal vs. investment growth across monthly savings tiers using
`ebenezer.finance.core` and `ebenezer.finance.historical_data`.
"""

from datetime import date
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

from scripts.guides._chart_helpers import (  # noqa: E402
    CONE_TARGET_FI,
    FLOW_CONTRIBUTIONS,
    FLOW_NET_GROWTH,
    STRATEGY_SLOTS,
    base_layout,
    parse_guide_cli_args,
    round_list,
)
from ebenezer.finance.core import simulate_balance_trajectory  # noqa: E402
from ebenezer.finance.historical_data import (  # noqa: E402
    calculate_historical_asset_metrics,
    load_historical_swr_dataset,
)

SLUG = "cost-of-delaying-retirement-savings"
OUTPUT_PATH = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"
REAL_RETURN_ANNUAL = 0.07
TARGET_WEALTH = 2_500_000.0
SAVINGS_TIERS = (1_000, 2_000, 3_000, 4_000, 5_000)
TIER_COLORS = STRATEGY_SLOTS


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


def _resolve_sp500_real_cagr_pct(end_date: Optional[str]) -> float:
    clean_end_date = _normalize_end_date(end_date)
    if clean_end_date is None:
        hist_metrics = calculate_historical_asset_metrics()
        return round(float(hist_metrics["sp500"]["cagr"]) * 100.0, 1)

    df_m, _ = load_historical_swr_dataset()
    df_m = df_m.copy()
    df_m["cpi_rate"] = df_m["cpi"].pct_change().fillna(0.0)
    if len(df_m) > 1 and float(df_m.iloc[0]["ret_bh_factor"]) == 1.0:
        df_m = df_m.iloc[1:].copy()
    df_m = df_m[pd.to_datetime(df_m["date"]) <= pd.Timestamp(clean_end_date)].copy()
    if df_m.empty:
        raise ValueError(f"No historical S&P 500 observations found on or before {clean_end_date!r}.")
    years_hist = len(df_m) / 12.0
    r_real = df_m["ret_bh_factor"] / (1.0 + df_m["cpi_rate"]) - 1.0
    cagr = round(float((np.prod(1.0 + r_real) ** (1.0 / years_hist)) - 1.0), 4)
    return round(cagr * 100.0, 1)


def compute_savings_tier_curve(
    monthly_savings: float,
    years: int = 40,
    real_return_annual: float = REAL_RETURN_ANNUAL,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes year-by-year annuity-due accumulation trajectory via `simulate_balance_trajectory`
    (contributions invested at the start of each year compounding at `real_return_annual`).
    """
    annual_savings = monthly_savings * 12.0
    if years <= 0:
        return np.array([0.0]), np.array([0.0])

    returns_arr = np.full(years, real_return_annual, dtype=float)
    step_balances, _, _ = simulate_balance_trajectory(
        returns_real=returns_arr,
        initial_balance=annual_savings,
        withdrawal_per_period=0.0,
        savings_per_period=annual_savings,
    )
    fv_values = np.zeros(years + 1, dtype=float)
    for t in range(1, years + 1):
        fv_values[t] = float(step_balances[t] - annual_savings)
    contributions = np.arange(0, years + 1, dtype=float) * annual_savings
    return fv_values, contributions


def exact_years_to_target(
    monthly_savings: float,
    target_amount: float = TARGET_WEALTH,
    real_return_annual: float = REAL_RETURN_ANNUAL,
) -> float:
    """Solves exact fractional years `t` where annuity-due FV reaches `target_amount`."""
    annual_savings = monthly_savings * 12.0
    ratio = 1.0 + (target_amount * real_return_annual) / (annual_savings * (1.0 + real_return_annual))
    return float(math.log(ratio) / math.log(1.0 + real_return_annual))


def build_charts(end_date: Optional[str] = None) -> dict[str, dict]:
    """Builds interactive Plotly charts quantifying the compounding cost of delaying savings."""
    sp500_hist_cagr_pct = _resolve_sp500_real_cagr_pct(end_date)

    years_full = list(range(0, 41))
    years_log = list(range(5, 41))

    linear_traces: List[Dict[str, Any]] = []
    log_traces: List[Dict[str, Any]] = []
    crossing_x: List[float] = []
    crossing_y: List[float] = []
    crossing_labels: List[str] = []

    curves_by_tier: Dict[int, np.ndarray] = {}
    contribs_by_tier: Dict[int, np.ndarray] = {}

    for tier, color in zip(SAVINGS_TIERS, TIER_COLORS):
        fv_arr, cb_arr = compute_savings_tier_curve(float(tier), years=40, real_return_annual=REAL_RETURN_ANNUAL)
        curves_by_tier[tier] = fv_arr
        contribs_by_tier[tier] = cb_arr
        t_cross = exact_years_to_target(float(tier))

        linear_traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"${tier:,}/month",
                "x": years_full,
                "y": round_list(fv_arr),
                "line": {"width": 2.5, "color": color},
                "hovertemplate": f"${tier:,}/mo at Year %{{x}}: $%{{y:,.0f}}<extra></extra>",
            }
        )
        log_traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"${tier:,}/mo ({t_cross:.1f} yrs to $2.5M)",
                "x": years_log,
                "y": round_list(fv_arr[5:]),
                "line": {"width": 2.5, "color": color},
                "hovertemplate": f"${tier:,}/mo at Year %{{x}}: $%{{y:,.0f}}<extra></extra>",
            }
        )
        crossing_x.append(round(t_cross, 2))
        crossing_y.append(TARGET_WEALTH)
        crossing_labels.append(f"${tier:,}/mo: {t_cross:.1f} yrs")

    linear_traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "$2.5M Retirement Target",
            "x": [0, 40],
            "y": [TARGET_WEALTH, TARGET_WEALTH],
            "line": {"width": 2, "dash": "dash", "color": CONE_TARGET_FI},
            "hovertemplate": "Target Balance: $%{y:,.0f}<extra></extra>",
        }
    )

    log_traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "$2.5M Target Line",
            "x": [5, 40],
            "y": [TARGET_WEALTH, TARGET_WEALTH],
            "line": {"width": 2, "dash": "dash", "color": CONE_TARGET_FI},
            "hovertemplate": "Target Balance: $%{y:,.0f}<extra></extra>",
        }
    )
    log_traces.append(
        {
            "type": "scatter",
            "mode": "markers",
            "name": "Target Crossing Milestones",
            "x": crossing_x,
            "y": crossing_y,
            "text": crossing_labels,
            "marker": {"size": 10, "color": list(TIER_COLORS)},
            "hovertemplate": "%{text} ($%{y:,.0f})<extra></extra>",
        }
    )

    milestone_specs = [
        ("$1,000/mo × 40 Yrs", 1_000, 40),
        ("$2,000/mo × 30 Yrs", 2_000, 30),
        ("$4,000/mo × 22 Yrs", 4_000, 22),
        ("$5,000/mo × 20 Yrs", 5_000, 20),
    ]
    cat_labels = [m[0] for m in milestone_specs]
    principal_vals = round_list([contribs_by_tier[t][yr] for _, t, yr in milestone_specs])
    growth_vals = round_list([curves_by_tier[t][yr] - contribs_by_tier[t][yr] for _, t, yr in milestone_specs])

    breakdown_layout = base_layout(
        {"title": "Savings Horizon & Required Monthly Contribution"},
        {"title": "Ending Real Balance ($)", "tickprefix": "$"},
    )
    breakdown_layout["barmode"] = "stack"

    return {
        "compounding_tiers_linear": {
            "title": "40-Year Real Portfolio Growth Across Monthly Savings Tiers (7.0% Real Return)",
            "subtitle": f"Compounding $1,000 to $5,000/month at 7.0% real return (empirical S&P 500 real CAGR: {sp500_hist_cagr_pct}%)",
            "data": linear_traces,
            "layout": base_layout(
                {"title": "Years of Saving", "tickformat": "d"},
                {"title": "Real Portfolio Balance ($)", "tickprefix": "$"},
            ),
        },
        "delay_penalty_log_cone": {
            "title": "Logarithmic View: Required Time to Reach a $2.5M Target by Monthly Savings",
            "subtitle": "Cutting your compounding runway in half from 40 years to 20 years forces a 5× jump in monthly contributions ($1,000 to $5,000/mo)",
            "data": log_traces,
            "layout": base_layout(
                {"title": "Years of Saving", "tickformat": "d"},
                {
                    "title": "Real Portfolio Balance ($, Log Scale)",
                    "type": "log",
                    "tickmode": "array",
                    "tickvals": [100_000.0, 250_000.0, 500_000.0, 1_000_000.0, 2_500_000.0, 5_000_000.0, 10_000_000.0],
                    "ticktext": ["$100K", "$250K", "$500K", "$1.0M", "$2.5M", "$5.0M", "$10.0M"],
                },
            ),
        },
        "contributions_vs_growth_breakdown": {
            "title": "Who Builds Your $2.5M Portfolio: Your Contributions vs. Compounding Growth",
            "subtitle": "Starting early lets investment returns fund 81% of your retirement nest egg; waiting 20 years forces you to fund nearly half out of pocket",
            "data": [
                {
                    "type": "bar",
                    "name": "Your Out-of-Pocket Contributions",
                    "x": cat_labels,
                    "y": principal_vals,
                    "marker": {"color": FLOW_CONTRIBUTIONS},
                    "hovertemplate": "%{x} Contributions: $%{y:,.0f}<extra></extra>",
                },
                {
                    "type": "bar",
                    "name": "Compounded Investment Growth",
                    "x": cat_labels,
                    "y": growth_vals,
                    "marker": {"color": FLOW_NET_GROWTH},
                    "hovertemplate": "%{x} Market Growth: $%{y:,.0f}<extra></extra>",
                },
            ],
            "layout": breakdown_layout,
        },
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts quantifying the compounding cost of delaying retirement savings."
    )
    charts = build_charts(end_date=end_date)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
