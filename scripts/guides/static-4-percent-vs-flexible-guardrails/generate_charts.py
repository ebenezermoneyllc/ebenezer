"""
Standalone Plotly JSON chart producer for guide `static-4-percent-vs-flexible-guardrails`.

Generates interactive Plotly chart specifications comparing static real withdrawal rates
against Percent-of-Portfolio and Flexible Guardrails withdrawal rules using
`ebenezer.finance.decumulation_sweeps` and `ebenezer.finance.swr_matrix_sweep`.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (
    COLOR_SURFACE,
    CONE_NAIVE_PLAN,
    CONE_P10_LINE,
    CONE_P50_MEDIAN,
    CONE_SURVIVAL_FLOOR,
    SURVIVAL_HEATMAP_COLORSCALE,
    base_layout,
    build_dual_cone_traces,
    parse_guide_cli_args,
)
from ebenezer.finance.decumulation_sweeps import run_duration_vs_swr_heatmap_sweep
from ebenezer.finance.swr_matrix_sweep import (
    VariableWithdrawalInput,
    simulate_variable_withdrawal_strategy,
)

SLUG: str = "static-4-percent-vs-flexible-guardrails"
OUTPUT_CHARTS_PATH: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"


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


def compute_guide_simulation_summary(
    heatmap_runs: int = 1000,
    strategy_runs: int = 500,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs the 2D SWR-by-horizon survival sweep and the 30-year 3-strategy comparison
    (Fixed Withdrawals, Percent of Portfolio, and Flexible Guardrails).
    """
    clean_end_date = _normalize_end_date(end_date)

    swr_grid = np.arange(3.0, 8.25, 0.25)
    durations_grid = np.arange(10, 52, 2)
    df_sweep = run_duration_vs_swr_heatmap_sweep(
        swr_range=swr_grid,
        durations=durations_grid,
        mean_real_return_pct=5.8,
        stdev_return_pct=9.0,
        runs=heatmap_runs,
        initial_balance=1_000_000.0,
        seed=42,
    )
    pivot_df = df_sweep.pivot(index="retirement_duration", columns="swr", values="success_rate")

    years = 30
    initial_bal = 1_000_000.0
    initial_swr = 0.05
    rng = np.random.RandomState(71)
    returns = rng.normal(loc=0.057, scale=0.054, size=(strategy_runs, years))

    fws_params = VariableWithdrawalInput(
        initial_balance=initial_bal,
        swr_annual=initial_swr,
        retirement_duration=years,
        swr_adjustment_factor=0.0,
        minimum_withdrawal_amount=0.0,
        withdrawal_rate_change_cap_upper=0.0,
        withdrawal_rate_change_cap_lower=0.0,
        failure_percent_of_initial_balance=0.05,
    )
    pps_params = VariableWithdrawalInput(
        initial_balance=initial_bal,
        swr_annual=initial_swr,
        retirement_duration=years,
        swr_adjustment_factor=0.0001,
        minimum_withdrawal_amount=45_000.0,
        withdrawal_rate_change_cap_upper=999.0,
        withdrawal_rate_change_cap_lower=0.99,
        failure_percent_of_initial_balance=0.05,
    )
    vws_params = VariableWithdrawalInput(
        initial_balance=initial_bal,
        swr_annual=initial_swr,
        retirement_duration=years,
        swr_adjustment_factor=0.50,
        minimum_withdrawal_amount=45_000.0,
        withdrawal_rate_change_cap_upper=0.05,
        withdrawal_rate_change_cap_lower=0.025,
        failure_percent_of_initial_balance=0.05,
    )

    strategies: Dict[str, Any] = {}
    for key, params in (("FWS", fws_params), ("PPS", pps_params), ("VWS", vws_params)):
        run_list = [simulate_variable_withdrawal_strategy(returns[r], params) for r in range(strategy_runs)]
        trajs = np.asarray([res.balance_history for res in run_list], dtype=np.float64)
        # Active annual withdrawals across years 1..30 (index 1..30 of withdrawal_history)
        w_mat = np.asarray([res.withdrawal_history[1:] for res in run_list], dtype=np.float64)
        failed_mask = np.asarray([not res.success for res in run_list], dtype=bool)
        active_w = w_mat[w_mat > 0.0]
        terminal_vals = np.asarray(
            [float(bal[bal > 0.0][-1]) if np.any(bal > 0.0) else 0.0 for bal in trajs],
            dtype=np.float64,
        )
        end_yr30 = np.maximum(trajs[:, -1], 0.0)

        strategies[key] = {
            "trajs": trajs,
            "w_mat": w_mat,
            "failures": int(np.sum(failed_mask)),
            "success_rate": round(float((1.0 - np.mean(failed_mask)) * 100.0), 2),
            "median_spending": round(float(np.median(active_w)), 0),
            "p25_spending": round(float(np.percentile(active_w, 25)), 0),
            "p75_spending": round(float(np.percentile(active_w, 75)), 0),
            "p90_spending": round(float(np.percentile(active_w, 90)), 0),
            "median_terminal": round(float(np.median(end_yr30)), 0),
            "p90_terminal": round(float(np.percentile(end_yr30, 90)), 0),
            "max_terminal": round(float(np.max(terminal_vals)), 0),
        }

    return {
        "end_date": clean_end_date,
        "pivot_df": pivot_df,
        "swr_vals": [round(float(x), 2) for x in pivot_df.columns.tolist()],
        "duration_vals": [int(y) for y in pivot_df.index.tolist()],
        "z_matrix": [
            [round(float(v), 2) for v in row]
            for row in pivot_df.values.tolist()
        ],
        "strategies": strategies,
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
    strategies = sim["strategies"]

    # 1. SWR vs. Remaining Horizon Survival Heatmap + Horizon Ratchet Path
    ratchet_swr = [3.5, 4.0, 5.0, 6.0, 7.0]
    ratchet_dur = [40, 30, 20, 15, 12]

    chart_heatmap: Dict[str, Any] = {
        "title": "Portfolio Survival Rate by Withdrawal Rate and Remaining Horizon",
        "subtitle": "50/50 Stock & Investment-Grade Bond Baseline (1,000 Monte Carlo Paths per Grid Cell)",
        "data": [
            {
                "type": "heatmap",
                "x": sim["swr_vals"],
                "y": sim["duration_vals"],
                "z": sim["z_matrix"],
                "zmin": 85.0,
                "zmax": 100.0,
                "colorscale": SURVIVAL_HEATMAP_COLORSCALE,
                "colorbar": {"title": "Survival (%)", "ticksuffix": "%"},
                "hovertemplate": (
                    "Withdrawal Rate: %{x:.2f}%<br>"
                    "Remaining Horizon: %{y} yrs<br>"
                    "Survival Rate: %{z:.1f}%<extra></extra>"
                ),
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Horizon Ratchet Path (Surviving Decade by Decade)",
                "x": ratchet_swr,
                "y": ratchet_dur,
                "line": {"color": CONE_P50_MEDIAN, "width": 3.5, "dash": "solid"},
                "marker": {"color": COLOR_SURFACE, "size": 9, "line": {"color": CONE_P50_MEDIAN, "width": 2.5}},
                "hovertemplate": (
                    "Ratchet Milestone: %{x:.1f}% withdrawal rate with %{y} yrs remaining<extra></extra>"
                ),
            },
        ],
        "layout": base_layout(
            xaxis={
                "title": "Annual Withdrawal Rate (% of Portfolio)",
                "ticksuffix": "%",
            },
            yaxis={"title": "Remaining Retirement Horizon (Years)"},
            hovermode="closest",
            height=420,
            margin={"l": 64, "r": 32, "t": 36, "b": 52},
        ),
    }

    # 2. 30-Year Logarithmic Wealth Percentile Trajectories (FWS vs. PPS vs. VWS)
    years_axis: List[int] = list(range(0, 31))

    def _pct_series(trajs: np.ndarray, q: float) -> List[float]:
        raw = np.percentile(trajs, q, axis=0)
        return [round(float(v), 2) for v in raw]

    fws_tr = strategies["FWS"]["trajs"]
    pps_tr = strategies["PPS"]["trajs"]
    vws_tr = strategies["VWS"]["trajs"]

    cone_traces: List[Dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Fixed $50k/yr — 90th Percentile",
            "x": years_axis,
            "y": _pct_series(fws_tr, 90),
            "line": {"color": CONE_NAIVE_PLAN, "width": 1.5, "dash": "dot"},
            "hovertemplate": "Year %{x} Fixed 90th Pct: $%{y:,.0f}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Fixed $50k/yr — Median Balance",
            "x": years_axis,
            "y": _pct_series(fws_tr, 50),
            "line": {"color": CONE_NAIVE_PLAN, "width": 2.8},
            "hovertemplate": "Year %{x} Fixed Median: $%{y:,.0f}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Percent of Portfolio (90% Floor) — Median Balance",
            "x": years_axis,
            "y": _pct_series(pps_tr, 50),
            "line": {"color": CONE_P10_LINE, "width": 2.6, "dash": "dash"},
            "hovertemplate": "Year %{x} Percent-of-Portfolio Median: $%{y:,.0f}<extra></extra>",
        },
        *build_dual_cone_traces(
            years_axis,
            _pct_series(vws_tr, 10),
            _pct_series(vws_tr, 90),
            _pct_series(vws_tr, 50),
            role="optimal",
            upper_name="Flexible Guardrails — 90th Percentile",
            band_name="Flexible Guardrails — 10th–90th Percentile Band",
            median_name="Flexible Guardrails — Median Balance",
            median_width=3.0,
            digits=2,
        ),
    ]

    chart_cones: Dict[str, Any] = {
        "title": "30-Year Portfolio Balance Trajectories: Fixed vs. Flexible Guardrails",
        "subtitle": "$1,000,000 Starting Portfolio at 5.0% Initial Withdrawal ($50,000/yr, Log Scale, 500 Paths)",
        "data": cone_traces,
        "layout": base_layout(
            xaxis="Retirement Year",
            yaxis={
                "title": "Real Portfolio Balance ($, Log Scale)",
                "type": "log",
                "tickprefix": "$",
            },
            height=400,
            margin={"l": 72, "r": 24, "t": 44, "b": 48},
        ),
    }

    # 3. Year-by-Year Real Annual Spending Trajectories Across the Three Rules
    spend_years: List[int] = list(range(1, 31))

    def _spend_q(w_mat: np.ndarray, q: float) -> List[float]:
        return [round(float(v), 0) for v in np.percentile(w_mat, q, axis=0)]

    vws_w = strategies["VWS"]["w_mat"]
    pps_w = strategies["PPS"]["w_mat"]

    spending_traces: List[Dict[str, Any]] = [
        *build_dual_cone_traces(
            spend_years,
            _spend_q(vws_w, 25),
            _spend_q(vws_w, 75),
            _spend_q(vws_w, 50),
            role="optimal",
            upper_name="Flexible Guardrails — 75th Percentile Income",
            band_name="Flexible Guardrails — 25th–75th Percentile Band",
            median_name="Flexible Guardrails — Median Annual Income",
            median_width=3.0,
            hover_value_fmt="$%{y:,.0f}/yr",
            digits=0,
        ),
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Percent of Portfolio — Median Annual Income",
            "x": spend_years,
            "y": _spend_q(pps_w, 50),
            "line": {"color": CONE_P10_LINE, "width": 2.4, "dash": "dash"},
            "hovertemplate": "Year %{x} Percent-of-Portfolio Median: $%{y:,.0f}/yr<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Fixed 5.0% Baseline ($50,000/yr Constant)",
            "x": spend_years,
            "y": [50_000.0] * 30,
            "line": {"color": CONE_NAIVE_PLAN, "width": 2.2},
            "hovertemplate": "Year %{x} Fixed Baseline: $%{y:,.0f}/yr<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "90% Protected Income Floor ($45,000/yr)",
            "x": spend_years,
            "y": [45_000.0] * 30,
            "line": {"color": CONE_SURVIVAL_FLOOR, "width": 1.6, "dash": "dot"},
            "hovertemplate": "Year %{x} Protected Floor: $%{y:,.0f}/yr<extra></extra>",
        },
    ]

    chart_spending: Dict[str, Any] = {
        "title": "Annual Real Retirement Income Over 30 Years by Withdrawal Rule",
        "subtitle": "Flexible Guardrails Redirect Market Gains Into Living Income While Holding a $45,000 Floor",
        "data": spending_traces,
        "layout": base_layout(
            xaxis="Retirement Year",
            yaxis={
                "title": "Annual Real Income ($/Year)",
                "tickprefix": "$",
            },
            height=390,
            margin={"l": 72, "r": 24, "t": 44, "b": 48},
        ),
    }

    return {
        "swr_duration_ratchet_heatmap": chart_heatmap,
        "strategy_wealth_cones": chart_cones,
        "annual_spending_distributions": chart_spending,
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for guide static-4-percent-vs-flexible-guardrails."
    )
    sim = compute_guide_simulation_summary(end_date=end_date)
    charts = build_charts(end_date=end_date, sim=sim)
    OUTPUT_CHARTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CHARTS_PATH.write_text(
        json.dumps(charts, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    piv = sim["pivot_df"]
    print(f"Wrote {OUTPUT_CHARTS_PATH} (end_date={end_date})")
    print("Heatmap checkpoints:")
    for dur, swr in ((50, 3.5), (40, 3.5), (30, 4.0), (30, 4.5), (20, 5.0), (12, 7.0), (10, 8.0)):
        print(f"  {dur}y @ {swr:.2f}% -> {float(piv.loc[dur, swr]):.2f}% survival")
    for k, st in sim["strategies"].items():
        print(
            f"  {k}: survival={st['success_rate']:.1f}% ({st['failures']} fails), "
            f"med_spend=${st['median_spending']:,.0f} (p25=${st['p25_spending']:,.0f}, p75=${st['p75_spending']:,.0f}), "
            f"med_term=${st['median_terminal']:,.0f}, max_term=${st['max_terminal']:,.0f}"
        )


if __name__ == "__main__":
    main()
