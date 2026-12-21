"""
Standalone Plotly chart producer for guide:
`hope-is-not-a-strategy-retirement-takes-planning`.

Models Forward Retirement Planning (starting from current savings to determine sustainable
retirement spending) vs. Backward Retirement Planning (starting from target retirement
income to solve for required savings and contribution growth) via `ebenezer.finance.sor_engine`.
"""

from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (  # noqa: E402
    CONE_P10_LINE,
    CONE_TARGET_FI,
    base_layout,
    build_wealth_cone_failure_traces,
    build_wealth_cone_traces,
    parse_guide_cli_args,
)
from ebenezer.config import SURVIVAL_FLOOR_DOLLARS  # noqa: E402
from ebenezer.finance.sor_engine import simulate_monte_carlo_paths  # noqa: E402

SLUG = "hope-is-not-a-strategy-retirement-takes-planning"
OUTPUT_PATH = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"
NUM_RUNS = 500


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


def _build_log_yaxis(title: str, tickvals: List[float], ticktext: List[str]) -> Dict[str, Any]:
    return {
        "title": title,
        "type": "log",
        "tickmode": "array",
        "tickvals": [float(v) for v in tickvals],
        "ticktext": ticktext,
    }


def _cone_traces(
    ages: List[int],
    df: pd.DataFrame,
    *,
    median_name: str,
) -> List[Dict[str, Any]]:
    raw = df.values.astype(float)
    p10 = np.percentile(raw, 10, axis=1)
    p25 = np.percentile(raw, 25, axis=1)
    p50 = np.percentile(raw, 50, axis=1)
    p75 = np.percentile(raw, 75, axis=1)
    p90 = np.percentile(raw, 90, axis=1)
    if not bool(np.all(p10 > 0.0)):
        raise ValueError("Log-scale projection cone percentile trace encountered non-positive value.")
    return build_wealth_cone_traces(
        ages,
        p10,
        p25,
        p50,
        p75,
        p90,
        median_name=median_name,
    )


def compute_planning_scenarios() -> Dict[str, Any]:
    """Runs all four 500-path Monte Carlo scenarios via local Generator seeding without mutating global RNG."""
    quinn_acc_df, _ = simulate_monte_carlo_paths(
        initial_balance=100_000.0,
        real_return=7.0,
        stdev=17.0,
        duration=30,
        runs=NUM_RUNS,
        mode="Savings",
        annual_savings=10_000.0,
        savings_growth=2.0,
    )
    quinn_wd_df, _ = simulate_monte_carlo_paths(
        initial_balance=1_000_000.0,
        real_return=5.8,
        stdev=6.1,
        duration=30,
        runs=NUM_RUNS,
        mode="Retirement",
        swr=5.0,
    )
    jordan_wd_df, _ = simulate_monte_carlo_paths(
        initial_balance=5_000_000.0,
        real_return=5.8,
        stdev=6.1,
        duration=30,
        runs=NUM_RUNS,
        mode="Retirement",
        swr=4.2,
    )
    jordan_acc_df, _ = simulate_monte_carlo_paths(
        initial_balance=600_000.0,
        real_return=7.0,
        stdev=17.0,
        duration=30,
        runs=NUM_RUNS,
        mode="Savings",
        annual_savings=80_000.0,
        savings_growth=7.0,
    )

    return {
        "quinn_acc_df": quinn_acc_df,
        "quinn_wd_df": quinn_wd_df,
        "jordan_wd_df": jordan_wd_df,
        "jordan_acc_df": jordan_acc_df,
    }


def build_charts(end_date: Optional[str] = None) -> dict[str, dict]:
    """Builds interactive Plotly chart specifications for Forward vs. Backward Planning."""
    _normalize_end_date(end_date)
    sims = compute_planning_scenarios()
    acc_ages = list(range(35, 66))
    ret_ages = list(range(65, 96))

    quinn_acc_med = float(np.median(sims["quinn_acc_df"].iloc[-1].values.astype(float)))
    quinn_acc_traces = _cone_traces(
        acc_ages,
        sims["quinn_acc_df"],
        median_name=f"Median Path (${quinn_acc_med / 1e6:.2f}M at Age 65)",
    )
    quinn_acc_traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Conservative Planning Target ($1.0M)",
            "x": [35, 65],
            "y": [1_000_000.0, 1_000_000.0],
            "line": {"width": 2, "dash": "dash", "color": CONE_P10_LINE},
            "hovertemplate": "Planning Floor: $%{y:,.0f}<extra></extra>",
        }
    )

    quinn_wd_mat = sims["quinn_wd_df"].values.astype(float).T
    quinn_wd_finals = quinn_wd_mat[:, -1]
    quinn_failures = int(np.sum(quinn_wd_finals <= 0.0))
    quinn_fail_pct = round(quinn_failures / NUM_RUNS * 100.0, 1)
    quinn_wd_med = float(np.median(quinn_wd_finals))
    floor_dollars = float(SURVIVAL_FLOOR_DOLLARS)
    quinn_wd_traces = [
        *build_wealth_cone_failure_traces(
            ret_ages,
            quinn_wd_mat,
            is_log=True,
            drop_y=floor_dollars * 0.1,
        ),
        *_cone_traces(
            ret_ages,
            sims["quinn_wd_df"],
            median_name=f"Median Real Balance (${quinn_wd_med / 1e6:.2f}M at Age 95)",
        ),
    ]
    quinn_wd_p90_max = float(np.max(np.percentile(quinn_wd_mat, 90, axis=0)))
    quinn_wd_yaxis = (
        {
            **_build_log_yaxis(
                "Real Portfolio Value ($, Log Scale)",
                [int(floor_dollars), 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000],
                ["≤$1k (Depleted)", "$10K", "$50K", "$100K", "$250K", "$500K", "$1.0M", "$2.5M"],
            ),
            "range": [
                round(math.log10(floor_dollars * 0.9), 6),
                round(math.log10(max(2_500_000.0, quinn_wd_p90_max) * 1.25), 6),
            ],
        }
        if quinn_failures > 0
        else _build_log_yaxis(
            "Real Portfolio Value ($, Log Scale)",
            [50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000],
            ["$50K", "$100K", "$250K", "$500K", "$1.0M", "$2.5M"],
        )
    )

    jordan_wd_finals = sims["jordan_wd_df"].iloc[-1].values.astype(float)
    jordan_failures = int(np.sum(jordan_wd_finals <= 0.0))
    jordan_wd_med = float(np.median(jordan_wd_finals))
    jordan_wd_traces = _cone_traces(
        ret_ages,
        sims["jordan_wd_df"],
        median_name=f"Median Real Balance (${jordan_wd_med / 1e6:.2f}M at Age 95)",
    )

    jordan_acc_med = float(np.median(sims["jordan_acc_df"].iloc[-1].values.astype(float)))
    jordan_acc_traces = _cone_traces(
        acc_ages,
        sims["jordan_acc_df"],
        median_name=f"Median Path (${jordan_acc_med / 1e6:.2f}M at Age 65)",
    )
    jordan_acc_traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Target Retirement Portfolio ($5.0M)",
            "x": [35, 65],
            "y": [5_000_000.0, 5_000_000.0],
            "line": {"width": 2, "dash": "dash", "color": CONE_TARGET_FI},
            "hovertemplate": "Target Goal: $%{y:,.0f}<extra></extra>",
        }
    )

    return {
        "quinn_accumulation_cone": {
            "title": "Forward Planning: 30-Year Savings Projection Cone (Age 35 to 65)",
            "subtitle": "$100,000 initial balance, $10,000/yr savings (growing contributions +2%/yr real), 100% stocks (7.0% real return, 17.0% volatility, 500 runs)",
            "data": quinn_acc_traces,
            "layout": base_layout(
                "Age",
                _build_log_yaxis(
                    "Real Portfolio Value ($, Log Scale)",
                    [100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000],
                    ["$100K", "$250K", "$500K", "$1.0M", "$2.5M", "$5.0M"],
                ),
            ),
        },
        "quinn_withdrawal_cone": {
            "title": "Forward Planning: 30-Year Retirement Withdrawal Projection Cone (Age 65 to 95)",
            "subtitle": f"$1.0M starting portfolio, 5.0% fixed withdrawal ($50,000/yr real), 50/50 stocks & bonds ({quinn_failures} of {NUM_RUNS} runs or {quinn_fail_pct}% depleted)",
            "data": quinn_wd_traces,
            "layout": base_layout(
                "Age",
                quinn_wd_yaxis,
            ),
        },
        "jordan_withdrawal_cone": {
            "title": "Backward Planning: Target Retirement Withdrawal Projection Cone (Age 65 to 95)",
            "subtitle": f"$5.0M starting portfolio, 4.2% fixed withdrawal ($210,000/yr real), 50/50 stocks & bonds ({jordan_failures} of {NUM_RUNS} runs depleted)",
            "data": jordan_wd_traces,
            "layout": base_layout(
                "Age",
                _build_log_yaxis(
                    "Real Portfolio Value ($, Log Scale)",
                    [1_000_000, 2_500_000, 5_000_000, 10_000_000, 20_000_000],
                    ["$1.0M", "$2.5M", "$5.0M", "$10.0M", "$20.0M"],
                ),
            ),
        },
        "jordan_accumulation_cone": {
            "title": "Backward Planning: High-Conviction 30-Year Savings Projection Cone (Age 35 to 65)",
            "subtitle": "$600,000 initial balance, $80,000/yr savings (growing contributions +7%/yr real), 100% stocks clearing the $5.0M floor across nearly every path",
            "data": jordan_acc_traces,
            "layout": base_layout(
                "Age",
                _build_log_yaxis(
                    "Real Portfolio Value ($, Log Scale)",
                    [500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000],
                    ["$500K", "$1.0M", "$2.5M", "$5.0M", "$10.0M", "$25.0M", "$50.0M"],
                ),
            ),
        },
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for forward vs. backward retirement planning."
    )
    charts = build_charts(end_date=end_date)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
