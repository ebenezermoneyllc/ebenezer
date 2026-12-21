"""
Standalone Plotly JSON chart producer for the `understanding-sequence-of-returns-risk` guide.

Delegates 5-year return-order balance trajectories to `ebenezer.finance.core.simulate_balance_trajectory`,
contrasting Early Loss (`-50%, 0%, 0%, 0%, +100%`) against Early Gain (`+100%, 0%, 0%, 0%, -50%`)
under `$100,000/yr` retirement withdrawals versus `$0/yr` buy-and-hold compounding.
"""

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (
    COLOR_BORDER_STRONG,
    COLOR_GRID_SUBTLE,
    CONE_NAIVE_PLAN,
    CONE_OPTIMAL_PLAN,
    CONE_P50_MEDIAN,
    CONE_SHOCK_MEDIAN,
    base_layout,
    parse_guide_cli_args,
)
from ebenezer.finance.core import simulate_balance_trajectory
from ebenezer.guides_loader import load_guide_metadata_and_markdown, validate_guide_dict

SLUG: str = "understanding-sequence-of-returns-risk"
GUIDE_OUT_DIR: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG


def _build_single_scenario_bar(
    years: List[str],
    balances: List[float],
    color: str,
    title: str,
    subtitle: str,
    ymax: float,
) -> Dict[str, Any]:
    layout = base_layout(
        xaxis={"title": "Retirement Timeline", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "Portfolio Balance ($)",
            "tickprefix": "$",
            "range": [0.0, ymax],
            "zeroline": True,
            "zerolinecolor": COLOR_BORDER_STRONG,
        },
        hovermode="x unified",
        margin={"l": 72, "r": 24, "t": 32, "b": 48},
    )
    layout["showlegend"] = False
    return {
        "title": title,
        "subtitle": subtitle,
        "data": [
            {
                "type": "bar",
                "name": "Portfolio Balance",
                "x": years,
                "y": balances,
                "text": [f"${v / 1_000.0:,.0f}k" for v in balances],
                "textposition": "outside",
                "marker": {"color": color},
                "hovertemplate": "%{x}: $%{y:,.0f}<extra></extra>",
            }
        ],
        "layout": layout,
    }


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds all standalone Plotly chart specs for `understanding-sequence-of-returns-risk`."""
    if end_date is not None and str(end_date).strip():
        date.fromisoformat(str(end_date).strip())

    initial_balance = 1_000_000.0
    annual_withdrawal = 100_000.0
    years = ["Start", "Year 1", "Year 2", "Year 3", "Year 4", "Year 5"]

    early_loss_rets = np.array([-0.50, 0.0, 0.0, 0.0, 1.00], dtype=np.float64)
    early_gain_rets = np.array([1.00, 0.0, 0.0, 0.0, -0.50], dtype=np.float64)

    loss_wd_arr, _, _ = simulate_balance_trajectory(
        returns_real=early_loss_rets,
        initial_balance=initial_balance,
        withdrawal_per_period=annual_withdrawal,
    )
    gain_wd_arr, _, _ = simulate_balance_trajectory(
        returns_real=early_gain_rets,
        initial_balance=initial_balance,
        withdrawal_per_period=annual_withdrawal,
    )
    loss_acc_arr, _, _ = simulate_balance_trajectory(
        returns_real=early_loss_rets,
        initial_balance=initial_balance,
        withdrawal_per_period=0.0,
    )
    gain_acc_arr, _, _ = simulate_balance_trajectory(
        returns_real=early_gain_rets,
        initial_balance=initial_balance,
        withdrawal_per_period=0.0,
    )

    loss_wd = [round(float(v), 2) for v in loss_wd_arr.tolist()]
    gain_wd = [round(float(v), 2) for v in gain_wd_arr.tolist()]
    loss_acc = [round(float(v), 2) for v in loss_acc_arr.tolist()]
    gain_acc = [round(float(v), 2) for v in gain_acc_arr.tolist()]
    terminal_gap = round(gain_wd[-1] - loss_wd[-1], 2)

    comparison_layout = base_layout(
        xaxis={"title": "Retirement Timeline", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "Portfolio Balance ($)",
            "tickprefix": "$",
            "range": [0.0, 2_200_000.0],
            "zeroline": True,
            "zerolinecolor": COLOR_BORDER_STRONG,
        },
        hovermode="x unified",
        margin={"l": 72, "r": 24, "t": 36, "b": 52},
    )

    return {
        "early_loss_sequence": _build_single_scenario_bar(
            years=years,
            balances=loss_wd,
            color=CONE_SHOCK_MEDIAN,
            title="Scenario 1: Early Loss Trap (-50%, 0%, 0%, 0%, +100%)",
            subtitle=(
                f"$1,000,000 starting portfolio with $100,000/yr withdrawals finishes at ${loss_wd[-1]:,.0f} "
                "despite a +100% Year-5 rebound"
            ),
            ymax=1_200_000.0,
        ),
        "early_gain_sequence": _build_single_scenario_bar(
            years=years,
            balances=gain_wd,
            color=CONE_P50_MEDIAN,
            title="Scenario 2: Early Gain Buffer (+100%, 0%, 0%, 0%, -50%)",
            subtitle=(
                f"$1,000,000 starting portfolio with $100,000/yr withdrawals finishes at ${gain_wd[-1]:,.0f} "
                "after absorbing the identical -50% crash in Year 5"
            ),
            ymax=2_200_000.0,
        ),
        "sequence_symmetry_vs_withdrawal_gap": {
            "title": f"Why Withdrawals Break Return Symmetry (${terminal_gap:,.0f} Sequence Gap)",
            "subtitle": "Zero-withdrawal paths converge to $1,000,000 regardless of order; $100,000/yr withdrawals split $700,000 vs. $100,000",
            "data": [
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": "Early Gain ($100k/yr Withdrawals)",
                    "x": years,
                    "y": gain_wd,
                    "line": {"color": CONE_P50_MEDIAN, "width": 3.0},
                    "marker": {"size": 8, "color": CONE_P50_MEDIAN},
                    "hovertemplate": "%{x}: $%{y:,.0f}<extra>Early Gain ($100k/yr)</extra>",
                },
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": "Early Loss ($100k/yr Withdrawals)",
                    "x": years,
                    "y": loss_wd,
                    "line": {"color": CONE_SHOCK_MEDIAN, "width": 3.0},
                    "marker": {"size": 8, "color": CONE_SHOCK_MEDIAN},
                    "hovertemplate": "%{x}: $%{y:,.0f}<extra>Early Loss ($100k/yr)</extra>",
                },
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": "Early Gain ($0 Withdrawals)",
                    "x": years,
                    "y": gain_acc,
                    "line": {"color": CONE_OPTIMAL_PLAN, "width": 2.0, "dash": "dot"},
                    "marker": {"size": 6, "color": CONE_OPTIMAL_PLAN},
                    "hovertemplate": "%{x}: $%{y:,.0f}<extra>Early Gain ($0 Withdrawals)</extra>",
                },
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": "Early Loss ($0 Withdrawals)",
                    "x": years,
                    "y": loss_acc,
                    "line": {"color": CONE_NAIVE_PLAN, "width": 2.0, "dash": "dash"},
                    "marker": {"size": 6, "color": CONE_NAIVE_PLAN},
                    "hovertemplate": "%{x}: $%{y:,.0f}<extra>Early Loss ($0 Withdrawals)</extra>",
                },
            ],
            "layout": comparison_layout,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    end_date = parse_guide_cli_args(
        f"Generate Plotly charts.json for {SLUG}.",
        argv=argv,
    )
    charts = build_charts(end_date=end_date)
    GUIDE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    charts_path = GUIDE_OUT_DIR / "charts.json"
    charts_path.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")

    guide_path = GUIDE_OUT_DIR / "guide.json"
    if guide_path.is_file():
        guide_data = load_guide_metadata_and_markdown(GUIDE_OUT_DIR)
        validate_guide_dict(guide_data, charts)


if __name__ == "__main__":
    main()
