"""
Standalone Plotly chart generator for the "why-bond-choice-can-break-the-4-percent-rule" guide.

Evaluates 40-year historical Safe Withdrawal Rate (4.0% SWR) cohort survival across:
1. Failure definition: Bengen $0 balance solvency vs. 60% Behavioral Capital Floor
2. Bond duration (5Y vs. 20Y) and credit quality (U.S. Treasuries, Moody's AAA, Moody's BAA)
3. Passive Buy & Hold vs. Multi-Moving Average (MMA) equity + 10-month excess-return bond trend rules
4. Stock/bond allocation sweeps (70/30 down to 30/70) and 100%-pass Maximum SWR benchmarks
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ebenezer.finance.core import calculate_bond_returns
from ebenezer.finance.historical_data import load_historical_swr_dataset
from ebenezer.finance.historical_swr import (
    WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    run_swr_simulation,
)
from scripts.guides._chart_helpers import (
    ASSET_BOND,
    COLOR_GRID,
    COLOR_GRID_SUBTLE,
    CONE_NAIVE_PLAN,
    CONE_P10_LINE,
    CONE_SHOCK_MEDIAN,
    STRATEGY_ALT_VARIANT,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_TREND_MMA,
    base_layout,
    parse_guide_cli_args,
)

SLUG = "why-bond-choice-can-break-the-4-percent-rule"
CHARTS_OUTPUT_PATH = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"

SWR_CONSTANT: float = 4.0
MAX_SURVIVAL_YEARS: int = 40
BEHAVIORAL_FLOOR_RATE: float = 0.60


def _compute_bond_trend_factor(
    df_monthly: pd.DataFrame,
    bond_factor_col: str,
    rf_col: str = "ret_rf",
    signal_window: int = 10,
) -> pd.Series:
    """
    Computes a strict prior-month (no look-ahead) 10-month trailing excess-return
    trend signal on monthly bond returns, rotating to 3-Month T-Bills when negative.
    """
    bond_ret = df_monthly[bond_factor_col].to_numpy(dtype=float) - 1.0
    rf_ret = df_monthly[rf_col].to_numpy(dtype=float)
    excess = bond_ret - rf_ret

    n = len(excess)
    signal = np.zeros(n, dtype=float)
    for i in range(1, n):
        start_i = max(0, i - signal_window)
        signal[i] = 1.0 if float(np.mean(excess[start_i:i])) > 0.0 else 0.0

    blended_return = signal * bond_ret + (1.0 - signal) * rf_ret
    return pd.Series(1.0 + blended_return, index=df_monthly.index)


def _compute_survival_durations(
    df_monthly: pd.DataFrame,
    stock_col: str,
    bond_col: str,
    weight_stock: float,
    weight_bond: float,
    swr: float = SWR_CONSTANT,
    use_capital_floor: bool = True,
    floor_rate: float = BEHAVIORAL_FLOOR_RATE,
) -> pd.DataFrame:
    """Sweeps all complete 40-year monthly cohorts starting from Jan 1930."""
    start_date = pd.Timestamp("1930-01-01")
    last_date = pd.Timestamp(df_monthly["date"].iloc[-1])
    latest_start = last_date - pd.DateOffset(years=MAX_SURVIVAL_YEARS)
    starting_dates = pd.date_range(start=start_date, end=latest_start, freq="MS")

    target_months = MAX_SURVIVAL_YEARS * 12
    survival_years: List[float] = []
    cohort_dates: List[pd.Timestamp] = []

    for start in starting_dates:
        if int((df_monthly["date"] >= start).sum()) < target_months:
            continue
        end = start + pd.DateOffset(years=MAX_SURVIVAL_YEARS) - pd.DateOffset(days=1)
        succeeded, wealth_history = run_swr_simulation(
            df_monthly=df_monthly,
            stock_col=stock_col,
            bond_col=bond_col,
            weight_stock=weight_stock,
            weight_bond=weight_bond,
            start_date=start,
            end_date=end,
            swr=swr,
            return_real=True,
            exit_on_fail=True,
            min_months=target_months,
            use_capital_floor=use_capital_floor,
            floor_rate=floor_rate,
            withdrawal_mode=WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
        )
        if succeeded:
            surv = float(MAX_SURVIVAL_YEARS)
        else:
            surv = round(max(0.0, (len(wealth_history) - 1) / 12.0), 2)
        survival_years.append(surv)
        cohort_dates.append(start)

    out = pd.DataFrame({"date": cohort_dates, "survival": survival_years})
    out["decade"] = (out["date"].dt.year // 10 * 10).astype(str) + "s"
    return out


def _compute_max_swr_horizon(
    df_monthly: pd.DataFrame,
    stock_col: str,
    bond_col: str,
    weight_stock: float,
    weight_bond: float,
    horizon_years: int = 30,
    use_capital_floor: bool = False,
) -> float:
    """
    Finds the maximum initial SWR (to 0.05% precision) achieving 100% pass across all
    complete cohorts from Jan 1930. Evaluates known historical stress cohorts first so
    failing candidate SWRs short-circuit immediately without changing exactness.
    """
    start_date = pd.Timestamp("1930-01-01")
    last_date = pd.Timestamp(df_monthly["date"].iloc[-1])
    latest_start = last_date - pd.DateOffset(years=horizon_years)
    all_starts = list(pd.date_range(start=start_date, end=latest_start, freq="MS"))
    target_months = horizon_years * 12
    valid_starts = [
        s for s in all_starts if int((df_monthly["date"] >= s).sum()) >= target_months
    ]

    priority_years = {1965, 1966, 1968, 1969, 1937, 1930, 1946, 1973}
    ordered_starts = [s for s in valid_starts if s.year in priority_years] + [
        s for s in valid_starts if s.year not in priority_years
    ]

    best_swr = 1.50
    low = 1.50
    high = 6.50

    while low <= high + 1e-5:
        mid = round(round(((low + high) / 2.0) * 20.0) / 20.0, 2)
        mid = max(round(low, 2), min(round(high, 2), mid))

        all_passed = True
        for start in ordered_starts:
            end = start + pd.DateOffset(years=horizon_years) - pd.DateOffset(days=1)
            succeeded, _ = run_swr_simulation(
                df_monthly=df_monthly,
                stock_col=stock_col,
                bond_col=bond_col,
                weight_stock=weight_stock,
                weight_bond=weight_bond,
                start_date=start,
                end_date=end,
                swr=mid,
                return_real=True,
                exit_on_fail=True,
                min_months=target_months,
                use_capital_floor=use_capital_floor,
                withdrawal_mode=WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
            )
            if not succeeded:
                all_passed = False
                break

        if all_passed:
            best_swr = mid
            low = round(mid + 0.05, 2)
        else:
            high = round(mid - 0.05, 2)

    return best_swr


def _decade_summary(df_res: pd.DataFrame, decades: List[str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for dec in decades:
        vals = df_res[df_res["decade"] == dec]["survival"].to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        out[dec] = {
            "pass_pct": round(float(np.mean(vals == MAX_SURVIVAL_YEARS) * 100.0), 1),
            "median_yrs": round(float(np.median(vals)), 2),
        }
    all_vals = df_res["survival"].to_numpy(dtype=float)
    out["all_cohorts"] = {
        "pass_pct": round(float(np.mean(all_vals == MAX_SURVIVAL_YEARS) * 100.0), 1),
        "median_yrs": round(float(np.median(all_vals)), 2),
    }
    return out


def compute_guide_metrics(
    end_date: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    df_monthly, _ = load_historical_swr_dataset(use_monthly_dividends=True)
    df_monthly = df_monthly.copy()
    df_monthly["date"] = pd.to_datetime(df_monthly["date"])
    if end_date is not None:
        cutoff_ts = pd.Timestamp(end_date).normalize()
        month_ends = df_monthly["date"].dt.to_period("M").dt.end_time.dt.normalize()
        df_monthly = df_monthly[month_ends <= cutoff_ts].copy().reset_index(drop=True)
        if df_monthly.empty:
            raise ValueError(f"No completed macro months available on or before {end_date!r}.")

    # Constant-maturity monthly bond return factors
    df_monthly["ret_treas_5y_factor"] = 1.0 + calculate_bond_returns(
        df_monthly["yield_treas_5y"].values, maturity_years=5.0, periods_per_year=12.0
    )
    df_monthly["ret_treas_20y_factor"] = 1.0 + calculate_bond_returns(
        df_monthly["yield_treas_20y"].values, maturity_years=20.0, periods_per_year=12.0
    )
    df_monthly["ret_corp_5y_factor"] = 1.0 + calculate_bond_returns(
        df_monthly["yield_aaa_corp"].values, maturity_years=5.0, periods_per_year=12.0
    )
    df_monthly["ret_corp_20y_factor"] = 1.0 + calculate_bond_returns(
        df_monthly["yield_aaa_corp"].values, maturity_years=20.0, periods_per_year=12.0
    )
    df_monthly["ret_baa_5y_factor"] = 1.0 + calculate_bond_returns(
        df_monthly["yield_baa_corp"].values, maturity_years=5.0, periods_per_year=12.0
    )
    df_monthly["ret_baa_20y_factor"] = 1.0 + calculate_bond_returns(
        df_monthly["yield_baa_corp"].values, maturity_years=20.0, periods_per_year=12.0
    )

    # Trend-filtered bond factor columns
    df_monthly["ret_treas_5y_trend_factor"] = _compute_bond_trend_factor(df_monthly, "ret_treas_5y_factor")
    df_monthly["ret_treas_20y_trend_factor"] = _compute_bond_trend_factor(df_monthly, "ret_treas_20y_factor")
    df_monthly["ret_corp_5y_trend_factor"] = _compute_bond_trend_factor(df_monthly, "ret_corp_5y_factor")
    df_monthly["ret_corp_20y_trend_factor"] = _compute_bond_trend_factor(df_monthly, "ret_corp_20y_factor")
    df_monthly["ret_baa_5y_trend_factor"] = _compute_bond_trend_factor(df_monthly, "ret_baa_5y_factor")
    df_monthly["ret_baa_20y_trend_factor"] = _compute_bond_trend_factor(df_monthly, "ret_baa_20y_factor")

    candidate_decades = ["1930s", "1940s", "1950s", "1960s", "1970s", "1980s", "1990s"]

    # 1. Ruin definition comparison
    df_bengen_5t = _compute_survival_durations(
        df_monthly, "ret_bh_factor", "ret_treas_5y_factor", 0.5, 0.5, SWR_CONSTANT, use_capital_floor=False
    )
    if df_bengen_5t.empty:
        raise ValueError("No complete 40-year monthly SWR cohorts available for the selected date range.")
    present_decades = set(df_bengen_5t["decade"].unique())
    decades = [d for d in candidate_decades if d in present_decades]
    last_cohort_year = int(df_bengen_5t["date"].iloc[-1].year)

    df_floor_5t = _compute_survival_durations(
        df_monthly, "ret_bh_factor", "ret_treas_5y_factor", 0.5, 0.5, SWR_CONSTANT, use_capital_floor=True
    )
    df_bengen_20t = _compute_survival_durations(
        df_monthly, "ret_bh_factor", "ret_treas_20y_factor", 0.5, 0.5, SWR_CONSTANT, use_capital_floor=False
    )
    df_floor_20t = _compute_survival_durations(
        df_monthly, "ret_bh_factor", "ret_treas_20y_factor", 0.5, 0.5, SWR_CONSTANT, use_capital_floor=True
    )

    sum_bengen_5t = _decade_summary(df_bengen_5t, decades)
    sum_floor_5t = _decade_summary(df_floor_5t, decades)
    sum_bengen_20t = _decade_summary(df_bengen_20t, decades)
    sum_floor_20t = _decade_summary(df_floor_20t, decades)

    ruin_layout = base_layout(
        xaxis={"title": "Retirement Start Decade (Monthly Cohorts)", "type": "category", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "Cohorts Surviving Full 40 Years (%)",
            "ticksuffix": "%",
            "range": [0, 108],
            "gridcolor": COLOR_GRID,
        },
        height=380,
        margin={"l": 60, "r": 24, "t": 44, "b": 44},
    )
    ruin_layout["barmode"] = "group"
    chart_ruin_def: Dict[str, Any] = {
        "title": "40-Year Cohort Pass Rates by Decade: $0 Solvency vs. 60% Behavioral Capital Floor",
        "subtitle": "Passive 50/50 portfolios at 4.0% SWR showing hidden behavioral failures in 1960s and 1970s stagflation cohorts",
        "data": [
            {
                "type": "bar",
                "name": "5Y Treasury ($0 Solvency Rule)",
                "x": decades,
                "y": [sum_bengen_5t[d]["pass_pct"] for d in decades],
                "customdata": [sum_bengen_5t[d]["median_yrs"] for d in decades],
                "marker": {"color": CONE_NAIVE_PLAN},
                "hovertemplate": "%{x} · 5Y Treas ($0 Rule)<br>Pass Rate: %{y:.1f}% · Median Survival: %{customdata:.2f} yrs<extra></extra>",
            },
            {
                "type": "bar",
                "name": "5Y Treasury (60% Capital Floor)",
                "x": decades,
                "y": [sum_floor_5t[d]["pass_pct"] for d in decades],
                "customdata": [sum_floor_5t[d]["median_yrs"] for d in decades],
                "marker": {"color": STRATEGY_BENCHMARK_BALANCED},
                "hovertemplate": "%{x} · 5Y Treas (60% Floor)<br>Pass Rate: %{y:.1f}% · Median Survival: %{customdata:.2f} yrs<extra></extra>",
            },
            {
                "type": "bar",
                "name": "20Y Treasury (60% Capital Floor)",
                "x": decades,
                "y": [sum_floor_20t[d]["pass_pct"] for d in decades],
                "customdata": [sum_floor_20t[d]["median_yrs"] for d in decades],
                "marker": {"color": CONE_SHOCK_MEDIAN},
                "hovertemplate": "%{x} · 20Y Treas (60% Floor)<br>Pass Rate: %{y:.1f}% · Median Survival: %{customdata:.2f} yrs<extra></extra>",
            },
        ],
        "layout": ruin_layout,
    }

    # 2. Duration x Credit x Trend sweeps (50/50 at 4.0% SWR under 60% Capital Floor)
    sweeps_50_50 = {
        "5Y_Treasury_Passive": df_floor_5t,
        "5Y_AAA_Passive": _compute_survival_durations(df_monthly, "ret_bh_factor", "ret_corp_5y_factor", 0.5, 0.5),
        "5Y_BAA_Passive": _compute_survival_durations(df_monthly, "ret_bh_factor", "ret_baa_5y_factor", 0.5, 0.5),
        "20Y_Treasury_Passive": df_floor_20t,
        "20Y_AAA_Passive": _compute_survival_durations(df_monthly, "ret_bh_factor", "ret_corp_20y_factor", 0.5, 0.5),
        "20Y_BAA_Passive": _compute_survival_durations(df_monthly, "ret_bh_factor", "ret_baa_20y_factor", 0.5, 0.5),
        "5Y_Treasury_Dynamic": _compute_survival_durations(df_monthly, "ret_er_mma_factor", "ret_treas_5y_trend_factor", 0.5, 0.5),
        "5Y_AAA_Dynamic": _compute_survival_durations(df_monthly, "ret_er_mma_factor", "ret_corp_5y_trend_factor", 0.5, 0.5),
        "5Y_BAA_Dynamic": _compute_survival_durations(df_monthly, "ret_er_mma_factor", "ret_baa_5y_trend_factor", 0.5, 0.5),
        "20Y_Treasury_Dynamic": _compute_survival_durations(df_monthly, "ret_er_mma_factor", "ret_treas_20y_trend_factor", 0.5, 0.5),
        "20Y_AAA_Dynamic": _compute_survival_durations(df_monthly, "ret_er_mma_factor", "ret_corp_20y_trend_factor", 0.5, 0.5),
        "20Y_BAA_Dynamic": _compute_survival_durations(df_monthly, "ret_er_mma_factor", "ret_baa_20y_trend_factor", 0.5, 0.5),
    }

    duration_credit_summary = {
        k: _decade_summary(v, decades) for k, v in sweeps_50_50.items()
    }

    # 1970s 20Y Treasury failure timing stats
    f_70 = df_floor_20t[df_floor_20t["decade"] == "1970s"]["survival"].to_numpy(dtype=float)
    fails_70 = f_70[f_70 < MAX_SURVIVAL_YEARS]
    twenty_yr_1970s_detail = {
        "bengen_zero_bankruptcy_pct": round(100.0 - sum_bengen_20t.get("1970s", {"pass_pct": 100.0})["pass_pct"], 1),
        "floor_failure_pct": round(100.0 - sum_floor_20t.get("1970s", {"pass_pct": 100.0})["pass_pct"], 1),
        "floor_failures_mean_yrs": round(float(np.mean(fails_70)), 2) if len(fails_70) > 0 else 40.0,
    }

    # Chart 2: Interactive Boxplot of Survival Years Across Bond Choices in Stress & Full Decades
    box_configs = [
        ("20Y_Treasury_Passive", "20Y Treasury (Passive)", CONE_SHOCK_MEDIAN),
        ("5Y_Treasury_Passive", "5Y Treasury (Passive)", STRATEGY_BENCHMARK_BALANCED),
        ("5Y_BAA_Passive", "5Y BAA Corp (Passive)", ASSET_BOND),
        ("5Y_Treasury_Dynamic", "5Y Treasury + MMA Trend", STRATEGY_ALT_VARIANT),
        ("5Y_BAA_Dynamic", "5Y BAA Corp + MMA Trend", STRATEGY_TREND_MMA),
    ]
    box_traces: List[Dict[str, Any]] = []
    for key, label, color in box_configs:
        df_s = sweeps_50_50[key]
        sub = df_s[df_s["decade"].isin(decades)]
        box_traces.append(
            {
                "type": "box",
                "name": label,
                "x": sub["decade"].tolist(),
                "y": [round(float(v), 2) for v in sub["survival"].values],
                "marker": {"color": color, "size": 4},
                "line": {"color": color, "width": 1.6},
                "boxpoints": False,
            }
        )

    box_layout = base_layout(
        xaxis={"title": "Retirement Start Decade", "type": "category", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "Survival Before Capital Floor Breach (Years)",
            "range": [0, 42],
            "gridcolor": COLOR_GRID,
        },
        hovermode="closest",
        height=420,
        margin={"l": 60, "r": 24, "t": 44, "b": 44},
    )
    box_layout["boxmode"] = "group"
    chart_duration_credit: Dict[str, Any] = {
        "title": f"Portfolio Survival Distribution by Bond Duration, Credit & Trend Rules (50/50 at 4.0% SWR)",
        "subtitle": f"40-year cohort survival boxplots under the 60% Behavioral Capital Floor across starting decades ({decades[0]}–{decades[-1]})",
        "data": box_traces,
        "layout": box_layout,
    }

    # 3. Stock/Bond Allocation Sweep (70/30 down to 30/70)
    allocations = [
        ("70/30", 0.7, 0.3),
        ("60/40", 0.6, 0.4),
        ("50/50", 0.5, 0.5),
        ("40/60", 0.4, 0.6),
        ("30/70", 0.3, 0.7),
    ]
    alloc_summary: Dict[str, Dict[str, Any]] = {"passive_5y_treasury": {}, "dynamic_5y_baa_trend": {}}
    alloc_labels = [a[0] for a in allocations]

    pass_1960s_passive: List[float] = []
    pass_1960s_dynamic: List[float] = []
    pass_all_passive: List[float] = []
    pass_all_dynamic: List[float] = []

    for label, ws, wb in allocations:
        df_p = (
            df_floor_5t
            if label == "50/50"
            else _compute_survival_durations(df_monthly, "ret_bh_factor", "ret_treas_5y_factor", ws, wb)
        )
        df_d = (
            sweeps_50_50["5Y_BAA_Dynamic"]
            if label == "50/50"
            else _compute_survival_durations(df_monthly, "ret_er_mma_factor", "ret_baa_5y_trend_factor", ws, wb)
        )
        sp = _decade_summary(df_p, decades)
        sd = _decade_summary(df_d, decades)
        alloc_summary["passive_5y_treasury"][label] = sp
        alloc_summary["dynamic_5y_baa_trend"][label] = sd

        pass_1960s_passive.append(sp.get("1960s", sp["all_cohorts"])["pass_pct"])
        pass_1960s_dynamic.append(sd.get("1960s", sd["all_cohorts"])["pass_pct"])
        pass_all_passive.append(sp["all_cohorts"]["pass_pct"])
        pass_all_dynamic.append(sd["all_cohorts"]["pass_pct"])

    alloc_layout = base_layout(
        xaxis={"title": "Stock / Bond Allocation Split", "type": "category", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "40-Year Capital Floor Pass Rate (%)",
            "ticksuffix": "%",
            "range": [0, 108],
            "gridcolor": COLOR_GRID,
        },
        height=390,
        margin={"l": 60, "r": 24, "t": 44, "b": 44},
    )
    alloc_layout["barmode"] = "group"
    chart_alloc_sweep: Dict[str, Any] = {
        "title": "Stock/Bond Allocation Sweep (70/30 to 30/70): 40-Year Survival Pass Rates at 4.0% SWR",
        "subtitle": "Comparing Passive 5Y Treasuries vs. Dynamic Multi-Moving Average (MMA) + 5Y BAA Trend across all cohorts and the 1960s stress decade",
        "data": [
            {
                "type": "bar",
                "name": f"Passive 5Y Treasury (All Cohorts 1930–{last_cohort_year})",
                "x": alloc_labels,
                "y": pass_all_passive,
                "marker": {"color": STRATEGY_BENCHMARK_BALANCED},
                "hovertemplate": "%{x} Passive (All Cohorts): %{y:.1f}% pass<extra></extra>",
            },
            {
                "type": "bar",
                "name": f"Dynamic MMA + 5Y BAA Trend (All Cohorts 1930–{last_cohort_year})",
                "x": alloc_labels,
                "y": pass_all_dynamic,
                "marker": {"color": STRATEGY_TREND_MMA},
                "hovertemplate": "%{x} Dynamic MMA (All Cohorts): %{y:.1f}% pass<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Passive 5Y Treasury (1960s Stagflation Cohorts)",
                "x": alloc_labels,
                "y": pass_1960s_passive,
                "line": {"color": CONE_SHOCK_MEDIAN, "width": 2.4, "dash": "dot"},
                "marker": {"size": 8, "color": CONE_SHOCK_MEDIAN},
                "hovertemplate": "%{x} Passive (1960s Cohorts): %{y:.1f}% pass<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Dynamic MMA + 5Y BAA Trend (1960s Stagflation Cohorts)",
                "x": alloc_labels,
                "y": pass_1960s_dynamic,
                "line": {"color": CONE_P10_LINE, "width": 2.4},
                "marker": {"size": 8, "color": CONE_P10_LINE},
                "hovertemplate": "%{x} Dynamic MMA (1960s Cohorts): %{y:.1f}% pass<extra></extra>",
            },
        ],
        "layout": alloc_layout,
    }

    # 4. 100% Historical Pass Maximum SWR Benchmark Table & Chart
    max_swr_configs = [
        ("Passive 50/50 (5Y Treasuries)", "ret_bh_factor", "ret_treas_5y_factor", 0.5, 0.5),
        ("Dynamic 50/50 (MMA + 5Y BAA Trend)", "ret_er_mma_factor", "ret_baa_5y_trend_factor", 0.5, 0.5),
        ("Dynamic 60/40 (MMA + 5Y BAA Trend)", "ret_er_mma_factor", "ret_baa_5y_trend_factor", 0.6, 0.4),
        ("Dynamic 70/30 (MMA + 5Y BAA Trend)", "ret_er_mma_factor", "ret_baa_5y_trend_factor", 0.7, 0.3),
    ]
    max_swr_results: Dict[str, Dict[str, float]] = {}
    arch_labels: List[str] = []
    swr_30_bengen: List[float] = []
    swr_40_bengen: List[float] = []
    swr_40_floor: List[float] = []

    for arch_name, s_col, b_col, ws, wb in max_swr_configs:
        s30 = _compute_max_swr_horizon(df_monthly, s_col, b_col, ws, wb, horizon_years=30, use_capital_floor=False)
        s40 = _compute_max_swr_horizon(df_monthly, s_col, b_col, ws, wb, horizon_years=40, use_capital_floor=False)
        f40 = _compute_max_swr_horizon(df_monthly, s_col, b_col, ws, wb, horizon_years=40, use_capital_floor=True)
        max_swr_results[arch_name] = {
            "bengen_30y_pct": s30,
            "bengen_40y_pct": s40,
            "floor_40y_pct": f40,
        }
        arch_labels.append(arch_name)
        swr_30_bengen.append(s30)
        swr_40_bengen.append(s40)
        swr_40_floor.append(f40)

    max_swr_layout = base_layout(
        xaxis={"title": "Portfolio Architecture", "type": "category", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "100%-Pass Maximum SWR (%)",
            "ticksuffix": "%",
            "range": [0, 5.2],
            "gridcolor": COLOR_GRID,
        },
        height=390,
        margin={"l": 60, "r": 24, "t": 44, "b": 56},
    )
    max_swr_layout["barmode"] = "group"
    chart_max_swr: Dict[str, Any] = {
        "title": "100% Historical Pass Maximum Safe Withdrawal Rate (1930–Present Cohorts)",
        "subtitle": "Highest initial withdrawal rate (%) with zero cohort failures across 30Y/40Y $0 solvency vs. 40Y Behavioral Capital Floor",
        "data": [
            {
                "type": "bar",
                "name": "30-Year Horizon ($0 Solvency)",
                "x": arch_labels,
                "y": swr_30_bengen,
                "marker": {"color": STRATEGY_BENCHMARK_BALANCED},
                "text": [f"{v:.2f}%" for v in swr_30_bengen],
                "textposition": "outside",
                "hovertemplate": "%{x}<br>30Y $0 Solvency Max SWR: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "bar",
                "name": "40-Year Horizon ($0 Solvency)",
                "x": arch_labels,
                "y": swr_40_bengen,
                "marker": {"color": CONE_NAIVE_PLAN},
                "text": [f"{v:.2f}%" for v in swr_40_bengen],
                "textposition": "outside",
                "hovertemplate": "%{x}<br>40Y $0 Solvency Max SWR: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "bar",
                "name": "40-Year Horizon (60% Capital Floor)",
                "x": arch_labels,
                "y": swr_40_floor,
                "marker": {"color": STRATEGY_TREND_MMA},
                "text": [f"{v:.2f}%" for v in swr_40_floor],
                "textposition": "outside",
                "hovertemplate": "%{x}<br>40Y 60% Capital Floor Max SWR: %{y:.2f}%<extra></extra>",
            },
        ],
        "layout": max_swr_layout,
    }

    charts = {
        "ruin_definition_bengen_vs_floor": chart_ruin_def,
        "duration_and_credit_survival_boxplots": chart_duration_credit,
        "allocation_sweep_pass_rates": chart_alloc_sweep,
        "max_swr_100_percent_pass_comparison": chart_max_swr,
    }
    summary = {
        "ruin_definition": {
            "bengen_5y_treas": sum_bengen_5t,
            "floor_5y_treas": sum_floor_5t,
            "bengen_20y_treas": sum_bengen_20t,
            "floor_20y_treas": sum_floor_20t,
        },
        "twenty_yr_1970s_detail": twenty_yr_1970s_detail,
        "duration_credit_50_50": duration_credit_summary,
        "allocation_sweep": alloc_summary,
        "max_swr_100_pass": max_swr_results,
    }
    return charts, summary


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Returns the validated Plotly chart dictionary for `why-bond-choice-can-break-the-4-percent-rule`."""
    charts, _ = compute_guide_metrics(end_date=end_date)
    return charts


def main() -> None:
    end_date = parse_guide_cli_args("Generate charts for why-bond-choice-can-break-the-4-percent-rule.")
    charts, summary = compute_guide_metrics(end_date=end_date)
    CHARTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHARTS_OUTPUT_PATH.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
