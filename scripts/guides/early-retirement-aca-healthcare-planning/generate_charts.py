#!/usr/bin/env python3
"""
Standalone Plotly chart generator for Ebenezer Money guide:
"Planning Early Retirement Around ACA Healthcare Subsidies"

Uses `ebenezer.finance.tax_engine`, `ebenezer.finance.decumulation_step`,
and `ebenezer.finance.dp_backward_optimizer` to model ACA Premium Tax Credit
cliffs and multi-account early-retirement withdrawal strategies.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_FILING_JOINTLY,
    calculate_aca_subsidy,
    calculate_fpl,
)
from scripts.guides._chart_helpers import (
    BUCKET_TRADITIONAL,
    CONE_NAIVE_PLAN,
    CONE_OPTIMAL_PLAN,
    CONE_P10_LINE,
    FLOW_HEALTHCARE,
    base_layout,
    parse_guide_cli_args,
)

SLUG = "early-retirement-aca-healthcare-planning"
GUIDE_DATA_DIR = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG


def compute_aca_scenarios() -> Dict[str, Any]:
    """Computes the 2026 ACA subsidy curve and three age-60-to-95 retirement trajectories."""
    household_size = 2
    benchmark_couple_premium = 28_000.0  # $14,000 per person
    fpl_100 = float(calculate_fpl(household_size, "CO"))
    fpl_138 = round(fpl_100 * 1.38, 2)
    fpl_400 = round(fpl_100 * 4.00, 2)

    magi_grid: List[int] = sorted(
        set(
            list(range(0, 112_000, 1_000))
            + [
                int(round(fpl_100)) - 50,
                int(round(fpl_100)) + 50,
                int(round(fpl_138)) - 50,
                int(round(fpl_138)) + 50,
                int(round(fpl_400)) - 50,
                int(round(fpl_400)) + 50,
            ]
        )
    )

    exp_subsidy: List[float] = []
    exp_net_prem: List[float] = []
    non_exp_net_prem: List[float] = []

    for m in magi_grid:
        sub_co, oop_co = calculate_aca_subsidy(float(m), household_size, "CO", benchmark_couple_premium)
        # In Medicaid expansion states, < 138% FPL routes to Medicaid ($0 premium), whereas
        # avoiding Medicaid requires >= 138% FPL for marketplace PTC.
        if float(m) < fpl_138:
            oop_co_effective = 0.0
        else:
            oop_co_effective = oop_co
        _, oop_tx = calculate_aca_subsidy(float(m), household_size, "TX", benchmark_couple_premium)
        exp_subsidy.append(round(sub_co, 2))
        exp_net_prem.append(round(oop_co_effective, 2))
        non_exp_net_prem.append(round(oop_tx, 2))

    # Three comparative 35-year retirement paths (Ages 60 -> 95)
    # Using equal pre-tax savings effort (~$1.20M pre-tax equivalent at 22% career marginal rate):
    #   Case 1: $1,200,000 Traditional IRA, $0 Roth (Unoptimized annual draws)
    #   Case 2: $150,000 Traditional + $819,000 Roth ($150k + $819k / 0.78 = $1,200k pre-tax equivalent)
    #   Case 3: $1,200,000 Traditional IRA, $0 Roth (Bellman DP multi-year optimization)
    common_kwargs = {
        "target_spend": 100_000.0,
        "retirement_age": 60,
        "final_age": 95,
        "real_return": 0.04,
        "ss_benefit": 80_000.0,
        "ss_benefit_start_age": 67,
        "household_size": 2,
        "state": "CO",
        "state_tax_rate": 0.0,
        "flat_state_tax_rate_override": 0.0,
        "filing_status": FILING_STATUS_MARRIED_FILING_JOINTLY,
        "market_premium": 14_000.0,
        "spouse_age_diff": 0,
        "cash_percent_cash": 0.5,
    }

    res_case1 = simulate_naive_bridge_withdrawal(
        trad_bal=1_200_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        avoid_medicaid=True,
        **common_kwargs,
    )

    res_case2 = run_tube_solve_withdrawal(
        trad_bal=150_000.0,
        roth_bal=819_000.0,
        cash_bal=0.0,
        avoid_medicaid_for_non_seniors=True,
        do_conversions=False,
        silent=True,
        **common_kwargs,
    )

    res_case3 = run_tube_solve_withdrawal(
        trad_bal=1_200_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        avoid_medicaid_for_non_seniors=True,
        do_conversions=True,
        silent=True,
        **common_kwargs,
    )

    return {
        "fpl_100": fpl_100,
        "fpl_138": fpl_138,
        "fpl_400": fpl_400,
        "magi_grid": magi_grid,
        "exp_subsidy": exp_subsidy,
        "exp_net_prem": exp_net_prem,
        "non_exp_net_prem": non_exp_net_prem,
        "case1": res_case1,
        "case2": res_case2,
        "case3": res_case3,
    }


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds interactive Plotly chart specifications for Guide 4."""
    _ = end_date
    sim = compute_aca_scenarios()
    c1 = sim["case1"]
    c2 = sim["case2"]
    c3 = sim["case3"]

    # Chart 1: 2026 ACA Subsidy & Out-of-Pocket Premium Schedule across MAGI
    chart_cliffs = {
        "title": "2026 ACA Subsidies & Annual Out-of-Pocket Health Premiums (2-Person Couple)",
        "subtitle": (
            f"100% FPL = ${sim['fpl_100']:,.0f} | 138% Expansion Floor = ${sim['fpl_138']:,.0f} | "
            f"400% FPL Subsidy Cliff = ${sim['fpl_400']:,.0f} ($28,000 benchmark premium)"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Annual ACA Premium Tax Credit (Expansion State)",
                "x": sim["magi_grid"],
                "y": sim["exp_subsidy"],
                "line": {"color": CONE_OPTIMAL_PLAN, "width": 2.6},
                "hovertemplate": "MAGI $%{x:,.0f}: $%{y:,.0f} subsidy<extra>ACA Tax Credit</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Net Premium — Expansion State (Medicaid < 138% FPL)",
                "x": sim["magi_grid"],
                "y": sim["exp_net_prem"],
                "line": {"color": BUCKET_TRADITIONAL, "width": 2.4},
                "hovertemplate": "MAGI $%{x:,.0f}: $%{y:,.0f} net premium<extra>Expansion State</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Net Premium — Non-Expansion State (Gap < 100% FPL)",
                "x": sim["magi_grid"],
                "y": sim["non_exp_net_prem"],
                "line": {"color": FLOW_HEALTHCARE, "width": 2.0, "dash": "dash"},
                "hovertemplate": "MAGI $%{x:,.0f}: $%{y:,.0f} net premium<extra>Non-Expansion State</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Modified Adjusted Gross Income — MAGI ($)", "tickprefix": "$", "tickformat": ",.0f"},
            yaxis={"title": "Annual Dollars ($)", "tickprefix": "$", "tickformat": ",.0f"},
        ),
    }

    # Chart 2: Pre-65 & Early Medicare Annual Tax + Healthcare Costs (Ages 60..70)
    window_ages = [r.age for r in c1 if 60 <= r.age <= 70]
    c1_cost = [round(float(r.total_friction), 2) for r in c1 if 60 <= r.age <= 70]
    c2_cost = [round(float(r.total_friction), 2) for r in c2 if 60 <= r.age <= 70]
    c3_cost = [round(float(r.total_friction), 2) for r in c3 if 60 <= r.age <= 70]

    chart_friction = {
        "title": "Annual Federal Tax + Net Healthcare Cost Across Ages 60–70",
        "subtitle": "Comparing baseline Traditional-only draws, Traditional + Roth blending, and multi-year dynamic programming conversion modeling",
        "data": [
            {
                "type": "bar",
                "name": "Case 1: $1.20M Traditional Only (Baseline Draws)",
                "x": window_ages,
                "y": c1_cost,
                "marker": {"color": CONE_NAIVE_PLAN},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>Case 1 (Baseline)</extra>",
            },
            {
                "type": "bar",
                "name": "Case 2: $150k Trad + $819k Roth (ACA Floor Blend)",
                "x": window_ages,
                "y": c2_cost,
                "marker": {"color": CONE_P10_LINE},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>Case 2 (Trad + Roth)</extra>",
            },
            {
                "type": "bar",
                "name": "Case 3: $1.20M Traditional (Multi-Year DP Model)",
                "x": window_ages,
                "y": c3_cost,
                "marker": {"color": CONE_OPTIMAL_PLAN},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>Case 3 (DP Model)</extra>",
            },
        ],
        "layout": {
            **base_layout(
                xaxis={"title": "Retiree Age", "dtick": 1},
                yaxis={"title": "Annual Tax + Healthcare Outlay ($)", "tickprefix": "$", "tickformat": ",.0f"},
            ),
            "barmode": "group",
        },
    }

    # Chart 3: Total Portfolio Wealth Trajectory (Ages 60..95, Log Scale)
    ages_all = [r.age for r in c1]
    c1_bal = [round(float(r.total_bal), 2) for r in c1]
    c2_bal = [round(float(r.total_bal), 2) for r in c2]
    c3_bal = [round(float(r.total_bal), 2) for r in c3]

    chart_wealth = {
        "title": "Total Remaining Portfolio Balance (Ages 60–95, $100,000/yr Spending)",
        "subtitle": "Equal $1.20M pre-tax career savings effort at 4.0% real return with $80,000/yr Social Security at age 67 (log scale)",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Case 1: $1.20M Traditional Only (Baseline Draws)",
                "x": ages_all,
                "y": c1_bal,
                "line": {"color": CONE_NAIVE_PLAN, "width": 2.4, "dash": "dot"},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>Case 1 (Baseline)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Case 2: $150k Trad + $819k Roth (ACA Floor Blend)",
                "x": ages_all,
                "y": c2_bal,
                "line": {"color": CONE_P10_LINE, "width": 2.4, "dash": "dash"},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>Case 2 (Trad + Roth)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Case 3: $1.20M Traditional (Multi-Year DP Model)",
                "x": ages_all,
                "y": c3_bal,
                "line": {"color": CONE_OPTIMAL_PLAN, "width": 2.8},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>Case 3 (DP Model)</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Retiree Age", "dtick": 5},
            yaxis={"title": "Remaining Portfolio Balance ($)", "tickprefix": "$", "type": "log"},
        ),
    }

    return {
        "aca_subsidy_cliff_curve": chart_cliffs,
        "pre65_tax_and_healthcare_costs": chart_friction,
        "aca_case_wealth_trajectories": chart_wealth,
    }


def main() -> None:
    end_date = parse_guide_cli_args("Generate charts for Planning Early Retirement Around ACA Healthcare Subsidies.")
    charts = build_charts(end_date=end_date)
    GUIDE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GUIDE_DATA_DIR / "charts.json"
    out_path.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(charts)} charts to {out_path}")


if __name__ == "__main__":
    main()
