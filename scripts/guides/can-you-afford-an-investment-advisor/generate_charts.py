"""
Standalone Plotly chart producer for guide:
`can-you-afford-an-investment-advisor`.

Quantifies how a 1.0% annual assets-under-management (AUM) advisor fee erodes
30-year savings accumulation, forces a 12% retirement spending cut to preserve
portfolio survival, and shrinks ending estate balances via `ebenezer.finance.sor_engine`.
"""

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (  # noqa: E402
    CONE_P50_MEDIAN,
    CONE_SHOCK_MEDIAN,
    base_layout,
    build_dual_cone_traces,
    parse_guide_cli_args,
    round_list,
)
from ebenezer.finance.sor_engine import simulate_monte_carlo_paths  # noqa: E402

SLUG = "can-you-afford-an-investment-advisor"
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


def compute_advisor_fee_scenarios() -> Dict[str, Any]:
    """Executes all four 500-run Monte Carlo simulations via local Generator seeding without mutating global RNG."""
    acc_no_fee_df, _ = simulate_monte_carlo_paths(
        initial_balance=0.0,
        real_return=7.0,
        stdev=17.0,
        duration=30,
        runs=NUM_RUNS,
        mode="Savings",
        annual_savings=12_000.0,
        savings_growth=3.0,
        annual_expense=0.0,
    )
    acc_with_fee_df, _ = simulate_monte_carlo_paths(
        initial_balance=0.0,
        real_return=7.0,
        stdev=17.0,
        duration=30,
        runs=NUM_RUNS,
        mode="Savings",
        annual_savings=12_000.0,
        savings_growth=3.0,
        annual_expense=1.0,
    )
    wd_no_fee_df, _ = simulate_monte_carlo_paths(
        initial_balance=1_200_000.0,
        real_return=5.8,
        stdev=6.1,
        duration=30,
        runs=NUM_RUNS,
        mode="Retirement",
        swr=5.0,
        annual_expense=0.0,
    )
    wd_with_fee_df, _ = simulate_monte_carlo_paths(
        initial_balance=1_200_000.0,
        real_return=5.8,
        stdev=6.1,
        duration=30,
        runs=NUM_RUNS,
        mode="Retirement",
        swr=4.4,
        annual_expense=1.0,
    )

    return {
        "acc_no_fee_df": acc_no_fee_df,
        "acc_with_fee_df": acc_with_fee_df,
        "wd_no_fee_df": wd_no_fee_df,
        "wd_with_fee_df": wd_with_fee_df,
    }


def build_charts(end_date: Optional[str] = None) -> dict[str, dict]:
    """Builds interactive Plotly charts comparing 0% self-directed vs. 1% AUM advisor fee paths."""
    _normalize_end_date(end_date)
    sims = compute_advisor_fee_scenarios()

    # Plot Years 1..30 on log scale for savings (Year 0 starts at $0, Year 1 starts at $12,000)
    acc_years = list(range(1, 31))
    acc_no_raw = sims["acc_no_fee_df"].iloc[1:].values.astype(float)
    acc_fee_raw = sims["acc_with_fee_df"].iloc[1:].values.astype(float)

    acc_no_p25 = round_list(np.percentile(acc_no_raw, 25, axis=1))
    acc_no_p50 = round_list(np.percentile(acc_no_raw, 50, axis=1))
    acc_no_p75 = round_list(np.percentile(acc_no_raw, 75, axis=1))

    acc_fee_p25 = round_list(np.percentile(acc_fee_raw, 25, axis=1))
    acc_fee_p50 = round_list(np.percentile(acc_fee_raw, 50, axis=1))
    acc_fee_p75 = round_list(np.percentile(acc_fee_raw, 75, axis=1))

    if min(min(acc_no_p25), min(acc_fee_p25)) <= 0.0:
        raise ValueError("Log-scale accumulation dual cone encountered non-positive percentile.")

    acc_drag = acc_no_p50[-1] - acc_fee_p50[-1]

    acc_traces = [
        *build_dual_cone_traces(
            acc_years,
            acc_no_p25,
            acc_no_p75,
            acc_no_p50,
            role="primary",
            upper_name="No Advisor 75th Pct",
            band_name="No Advisor 25th–75th Band",
            median_name=f"Self-Directed Median (${acc_no_p50[-1] / 1e6:.2f}M)",
            fill_alpha=0.16,
            median_width=3.0,
        ),
        *build_dual_cone_traces(
            acc_years,
            acc_fee_p25,
            acc_fee_p75,
            acc_fee_p50,
            role="stress",
            upper_name="1% Advisor 75th Pct",
            band_name="1% Advisor 25th–75th Band",
            median_name=f"1% Advisor Fee Median (${acc_fee_p50[-1] / 1e6:.2f}M)",
            fill_alpha=0.14,
            median_width=3.0,
            median_dash="dash",
        ),
    ]

    wd_years = list(range(0, 31))
    wd_no_raw = sims["wd_no_fee_df"].values.astype(float)
    wd_fee_raw = sims["wd_with_fee_df"].values.astype(float)

    wd_no_p25 = round_list(np.percentile(wd_no_raw, 25, axis=1))
    wd_no_p50 = round_list(np.percentile(wd_no_raw, 50, axis=1))
    wd_no_p75 = round_list(np.percentile(wd_no_raw, 75, axis=1))

    wd_fee_p25 = round_list(np.percentile(wd_fee_raw, 25, axis=1))
    wd_fee_p50 = round_list(np.percentile(wd_fee_raw, 50, axis=1))
    wd_fee_p75 = round_list(np.percentile(wd_fee_raw, 75, axis=1))

    if min(min(wd_no_p25), min(wd_fee_p25)) <= 0.0:
        raise ValueError("Log-scale retirement dual cone encountered non-positive percentile.")

    no_fee_survivors = wd_no_raw[-1][wd_no_raw[-1] > 0.0]
    with_fee_survivors = wd_fee_raw[-1][wd_fee_raw[-1] > 0.0]
    estate_no_fee_med = float(np.median(no_fee_survivors))
    estate_with_fee_med = float(np.median(with_fee_survivors))

    wd_traces = [
        *build_dual_cone_traces(
            wd_years,
            wd_no_p25,
            wd_no_p75,
            wd_no_p50,
            role="primary",
            upper_name="No Fee 75th Pct",
            band_name="No Fee 25th–75th Band",
            median_name="No Advisor: 5.0% Withdrawal ($60,000/yr)",
            fill_alpha=0.16,
            median_width=3.0,
        ),
        *build_dual_cone_traces(
            wd_years,
            wd_fee_p25,
            wd_fee_p75,
            wd_fee_p50,
            role="stress",
            upper_name="1% Fee 75th Pct",
            band_name="1% Fee 25th–75th Band",
            median_name="1% Advisor: 4.4% Withdrawal ($52,800/yr)",
            fill_alpha=0.14,
            median_width=3.0,
            median_dash="dash",
        ),
    ]

    milestone_labels = [
        "Savings Yr 30 (25th Pct)",
        "Savings Yr 30 (Median)",
        "Savings Yr 30 (75th Pct)",
        "Retirement Yr 30 Surviving Estate (Median)",
    ]
    no_fee_bars = round_list([acc_no_p25[-1], acc_no_p50[-1], acc_no_p75[-1], estate_no_fee_med])
    with_fee_bars = round_list([acc_fee_p25[-1], acc_fee_p50[-1], acc_fee_p75[-1], estate_with_fee_med])

    bar_layout = base_layout(
        {"title": "Lifecycle Wealth Milestone"},
        {"title": "Real Portfolio Balance ($)", "tickprefix": "$"},
    )
    bar_layout["barmode"] = "group"

    return {
        "accumulation_fee_drag": {
            "title": "30-Year Savings Projection Cone: Self-Directed (0% Fee) vs. 1% Annual Advisor Fee",
            "subtitle": f"Saving $12,000/yr (growing contributions +3%/yr real) in 100% stocks: a 1% annual fee costs ${acc_drag:,.0f} in median retirement wealth",
            "data": acc_traces,
            "layout": base_layout(
                {"title": "Years of Saving", "tickformat": "d"},
                {
                    "title": "Real Portfolio Value ($, Log Scale)",
                    "type": "log",
                    "tickmode": "array",
                    "tickvals": [10_000.0, 25_000.0, 50_000.0, 100_000.0, 250_000.0, 500_000.0, 1_000_000.0, 2_000_000.0],
                    "ticktext": ["$10K", "$25K", "$50K", "$100K", "$250K", "$500K", "$1.0M", "$2.0M"],
                },
            ),
        },
        "retirement_spending_and_estate_drag": {
            "title": "30-Year Retirement Withdrawal Paths on a $1.2M Balanced Portfolio",
            "subtitle": "Matching portfolio safety under a 1% AUM fee cuts annual retirement income by 12% ($60,000/yr down to $52,800/yr) and still shrinks ending estate wealth",
            "data": wd_traces,
            "layout": base_layout(
                {"title": "Years in Retirement", "tickformat": "d"},
                {
                    "title": "Real Portfolio Value ($, Log Scale)",
                    "type": "log",
                    "tickmode": "array",
                    "tickvals": [100_000.0, 250_000.0, 500_000.0, 1_000_000.0, 2_000_000.0, 3_500_000.0],
                    "ticktext": ["$100K", "$250K", "$500K", "$1.0M", "$2.0M", "$3.5M"],
                },
            ),
        },
        "lifetime_advisor_cost_comparison": {
            "title": "Lifecycle Balance Comparison: Self-Directed Index ETFs vs. 1% AUM Fee",
            "subtitle": "Compounded fee drag across 30 years of saving and 30 years of retirement withdrawals",
            "data": [
                {
                    "type": "bar",
                    "name": "Self-Directed (0.0% Advisor Fee)",
                    "x": milestone_labels,
                    "y": no_fee_bars,
                    "marker": {"color": CONE_P50_MEDIAN},
                    "hovertemplate": "%{x} (0% Fee): $%{y:,.0f}<extra></extra>",
                },
                {
                    "type": "bar",
                    "name": "Advised Portfolio (1.0% AUM Fee)",
                    "x": milestone_labels,
                    "y": with_fee_bars,
                    "marker": {"color": CONE_SHOCK_MEDIAN},
                    "hovertemplate": "%{x} (1% Fee): $%{y:,.0f}<extra></extra>",
                },
            ],
            "layout": bar_layout,
        },
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts comparing self-directed index investing against a 1% AUM advisor fee."
    )
    charts = build_charts(end_date=end_date)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
