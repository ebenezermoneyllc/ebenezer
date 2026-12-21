"""
Standalone Plotly JSON chart producer for the `safe-withdrawal-rate-failure` guide.

Evaluates 30-year rolling monthly retirement cohorts (`1928-01` onward) on a
50% S&P 500 / 50% 5-Year Intermediate U.S. Treasury portfolio across 3.0%, 4.0%, 5.0%,
and 6.0% initial withdrawal rates using `ebenezer.finance.*`.
"""

from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (
    COLOR_BORDER_STRONG,
    COLOR_GRID,
    COLOR_GRID_SUBTLE,
    CONE_ANNOTATION,
    CONE_OPTIMAL_PLAN,
    CONE_P10_LINE,
    CONE_P90_LINE,
    CONE_SHOCK_MEDIAN,
    CONE_SURVIVAL_FLOOR,
    CONE_WHAT_IF,
    STATUS_FAIL,
    STATUS_NEUTRAL,
    STATUS_PASS,
    STATUS_PASS_STRONG,
    STATUS_WARN,
    STRATEGY_BENCHMARK_BALANCED,
    base_layout,
    build_wealth_cone_failure_traces,
    build_wealth_cone_traces,
    parse_guide_cli_args,
)
from ebenezer.config import SURVIVAL_FLOOR_DOLLARS
from ebenezer.finance.decumulation_sweeps import run_historical_decumulation_sweep
from ebenezer.finance.historical_data import load_historical_swr_dataset
from ebenezer.guides_loader import load_guide_metadata_and_markdown, validate_guide_dict

SLUG: str = "safe-withdrawal-rate-failure"
GUIDE_OUT_DIR: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG


def _format_currency_tick(
    val: float,
    *,
    has_depleted: bool,
    has_floor: bool,
    floor_dollars: float,
) -> str:
    if has_floor and abs(val - floor_dollars) < 1e-6:
        floor_k = round(floor_dollars / 1000.0)
        return f"≤${floor_k:.0f}k (Depleted)" if has_depleted else f"≤${floor_k:.0f}k"
    if val >= 1_000_000.0:
        millions = val / 1_000_000.0
        label = f"{millions:.0f}" if abs(millions - round(millions)) < 1e-6 else f"{millions:.1f}"
        return f"${label}M"
    if val >= 1000.0:
        thousands = val / 1000.0
        label = f"{thousands:.0f}" if abs(thousands - round(thousands)) < 1e-6 else f"{thousands:.1f}"
        return f"${label}k"
    return f"${val:.0f}"


def _build_log_currency_axis(
    min_positive_val: float,
    max_val: float,
    title: str,
    *,
    has_depleted: bool = False,
    floor_dollars: float = float(SURVIVAL_FLOOR_DOLLARS),
) -> Dict[str, Any]:
    stops = [
        50.0,
        100.0,
        250.0,
        500.0,
        1000.0,
        2500.0,
        5000.0,
        10000.0,
        25000.0,
        50000.0,
        100000.0,
        250000.0,
        500000.0,
        1000000.0,
        2500000.0,
        5000000.0,
        10000000.0,
    ]
    has_floor = has_depleted or (floor_dollars >= 1000.0 and 0.0 < min_positive_val < floor_dollars)
    safe_min = max(floor_dollars, min_positive_val)
    lo_bound = floor_dollars * 0.9 if has_floor else max(floor_dollars * 0.85, safe_min * 0.85)
    hi_bound = max(lo_bound * 2.5, max_val * 1.25)
    chosen = [s for s in stops if lo_bound <= s <= hi_bound]
    if has_floor and floor_dollars not in chosen:
        chosen.insert(0, floor_dollars)
    if len(chosen) < 2:
        chosen = [100.0, 1000.0, 10000.0, 100000.0]
    return {
        "title": title,
        "type": "log",
        "range": [round(math.log10(lo_bound), 6), round(math.log10(hi_bound), 6)],
        "tickmode": "array",
        "tickvals": chosen,
        "ticktext": [
            _format_currency_tick(
                v,
                has_depleted=has_depleted,
                has_floor=has_floor,
                floor_dollars=floor_dollars,
            )
            for v in chosen
        ],
        "gridcolor": COLOR_GRID,
        "zeroline": False,
    }


def _to_log_band_y(arr: np.ndarray, drop_y: float) -> List[float]:
    return [round(float(v), 2) if float(v) > 0.0 else round(drop_y, 2) for v in arr]


def _to_log_line_y(arr: np.ndarray, drop_y: float) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for idx, raw_v in enumerate(arr):
        val = float(raw_v)
        if val > 0.0:
            out.append(round(val, 2))
        else:
            prev = float(arr[idx - 1]) if idx > 0 else 0.0
            out.append(round(drop_y, 2) if prev > 0.0 else None)
    return out


def _to_hover_labels(arr: np.ndarray) -> List[str]:
    return ["$0 (Depleted)" if float(v) <= 0.0 else f"${float(v):,.0f}" for v in arr]


def _build_segmented_index_traces(
    date_strs: List[str],
    real_index_vals: List[float],
    valid_cohort_set: Set[str],
    failing_cohort_set: Set[str],
) -> List[Dict[str, Any]]:
    """Splits a monthly index series into 3 clean Plotly traces (`None`-gapped) by cohort outcome."""
    buckets: Dict[str, Tuple[List[Any], List[Any]]] = {
        "surv": ([], []),
        "fail": ([], []),
        "inc": ([], []),
    }

    for i in range(len(date_strs) - 1):
        ym = date_strs[i][:7]
        if ym in failing_cohort_set:
            cat = "fail"
        elif ym in valid_cohort_set:
            cat = "surv"
        else:
            cat = "inc"
        xs, ys = buckets[cat]
        if xs and xs[-1] != date_strs[i]:
            xs.append(None)
            ys.append(None)
        if not xs or xs[-1] is None:
            xs.append(date_strs[i])
            ys.append(real_index_vals[i])
        xs.append(date_strs[i + 1])
        ys.append(real_index_vals[i + 1])

    specs = [
        ("surv", "Surviving 30-Yr Start Months", STATUS_PASS),
        ("fail", "Failing 30-Yr Start Months", STATUS_FAIL),
        ("inc", "Incomplete Horizon (<30 Yrs)", STATUS_NEUTRAL),
    ]
    traces: List[Dict[str, Any]] = []
    for key, label, color in specs:
        xs, ys = buckets[key]
        if xs:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": label,
                    "x": xs,
                    "y": ys,
                    "connectgaps": False,
                    "line": {"color": color, "width": 2.1},
                    "hovertemplate": "%{x}: $%{y:,.0f}<extra>" + label + "</extra>",
                }
            )
    return traces


def _sample_annual_points(traj_360: List[float], initial_val: float = 1_000_000.0) -> List[float]:
    """Extracts Year 0..30 real balances (every 12th month after Year 0)."""
    pts = [initial_val]
    for yr in range(1, 31):
        idx = min(yr * 12 - 1, len(traj_360) - 1)
        pts.append(round(float(traj_360[idx]), 2))
    return pts


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds all standalone Plotly chart specs for `safe-withdrawal-rate-failure`."""
    df_monthly, _ = load_historical_swr_dataset()
    if end_date is not None:
        cutoff_iso = date.fromisoformat(str(end_date).strip()).isoformat()
        month_ends = df_monthly["date"] + pd.offsets.MonthEnd(0)
        df_monthly = df_monthly[month_ends <= pd.Timestamp(cutoff_iso)].copy()

    df_m = df_monthly[df_monthly["date"] >= "1928-01-01"].copy().reset_index(drop=True)
    if df_m.empty:
        raise ValueError("No historical monthly data available on or after 1928-01-01.")
    df_m["stock_factor"] = df_m["ret_bh_factor"]
    df_m["bond_factor"] = df_m["ret_treas_5y_duration_factor"]
    max_year = int(df_m["date"].dt.year.max())

    nom_ret = 0.50 * (df_m["stock_factor"] - 1.0) + 0.50 * (df_m["bond_factor"] - 1.0)
    nominal_idx = 100.0 * np.cumprod(1.0 + nom_ret.values)
    first_cpi = float(df_m["cpi"].iloc[0])
    real_idx = nominal_idx * (first_cpi / df_m["cpi"].values)

    date_strs = df_m["date"].dt.strftime("%Y-%m-%d").tolist()
    nom_idx_list = [round(float(v), 2) for v in nominal_idx]
    real_idx_list = [round(float(v), 2) for v in real_idx]

    res_3, _ = run_historical_decumulation_sweep(df_m, 3.0, 30, stock_weight=0.50)
    res_4, _ = run_historical_decumulation_sweep(df_m, 4.0, 30, stock_weight=0.50)
    res_5, trajs_5 = run_historical_decumulation_sweep(df_m, 5.0, 30, stock_weight=0.50)
    res_6, trajs_6 = run_historical_decumulation_sweep(df_m, 6.0, 30, stock_weight=0.50)
    if not res_5:
        raise ValueError("Insufficient historical horizon for 30-year cohort evaluation.")

    n_cohorts = len(res_5)
    cohort_min, cohort_max = min(res_5.keys()), max(res_5.keys())
    rate_3 = round(100.0 * sum(res_3.values()) / n_cohorts, 1)
    rate_4 = round(100.0 * sum(res_4.values()) / n_cohorts, 1)
    rate_5 = round(100.0 * sum(res_5.values()) / n_cohorts, 1)
    rate_6 = round(100.0 * sum(res_6.values()) / n_cohorts, 1)

    valid_set = set(res_5.keys())
    failing_5_set = {k for k, ok in res_5.items() if not ok}
    failing_5_keys = sorted(failing_5_set)

    years = list(range(0, 31))
    all_5_annual = np.array([_sample_annual_points(trajs_5[k]) for k in sorted(res_5.keys())], dtype=np.float64)
    fail_5_annual = (
        np.array([_sample_annual_points(trajs_5[k]) for k in failing_5_keys], dtype=np.float64)
        if failing_5_keys
        else all_5_annual[:1]
    )
    all_6_annual = np.array([_sample_annual_points(trajs_6[k]) for k in sorted(res_6.keys())], dtype=np.float64)

    surv_5_keys = [k for k, ok in res_5.items() if ok]
    surv_5_sorted = sorted(surv_5_keys, key=lambda k: trajs_5[k][-1], reverse=True)
    top25_keys = surv_5_sorted[: max(1, len(surv_5_sorted) // 4)]
    top25_annual = np.array([_sample_annual_points(trajs_5[k]) for k in top25_keys], dtype=np.float64)
    top25_min_m = min(trajs_5[k][-1] for k in top25_keys) / 1_000_000.0
    top25_max_m = max(trajs_5[k][-1] for k in top25_keys) / 1_000_000.0

    all_5_pcts = np.percentile(all_5_annual, [10, 25, 50, 75, 90], axis=0)
    fail_5_med = np.percentile(fail_5_annual, 50, axis=0)
    yr15_fail_med_pct = 100.0 * float(fail_5_med[15]) / 1_000_000.0
    all_6_pcts = np.percentile(all_6_annual, [10, 50, 90], axis=0)
    top25_med = np.percentile(top25_annual, 50, axis=0)
    top25_p90 = np.percentile(top25_annual, 90, axis=0)

    floor_dollars = float(SURVIVAL_FLOOR_DOLLARS)
    drop_y = floor_dollars * 0.1

    case_cohorts = [
        ("1929-09", "Sep 1929 Market Peak", CONE_P10_LINE, "solid"),
        ("1937-03", "Mar 1937 Crash Echo", CONE_WHAT_IF, "dash"),
        ("1966-01", "Jan 1966 Stagflation Start", CONE_SHOCK_MEDIAN, "solid"),
        ("1968-12", "Dec 1968 Inflation Peak", CONE_SURVIVAL_FLOOR, "dot"),
    ]
    case_traces: List[Dict[str, Any]] = []
    for c_key, c_label, c_col, c_dash in case_cohorts:
        if c_key in trajs_5:
            pts_raw = _sample_annual_points(trajs_5[c_key])
            case_traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": c_label,
                    "x": years,
                    "y": pts_raw,
                    "line": {"color": c_col, "width": 2.4, "dash": c_dash},
                    "hovertemplate": f"Year %{{x}} ({c_label}): $%{{y:,.0f}}<extra></extra>",
                }
            )
    case_traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Year-15 Warning Floor ($500k)",
            "x": [0, 30],
            "y": [500000.0, 500000.0],
            "line": {"color": CONE_ANNOTATION, "width": 1.3, "dash": "dot"},
            "hovertemplate": "50% Real Principal Benchmark: $500,000<extra></extra>",
        }
    )

    cone_5_failure = build_wealth_cone_failure_traces(
        years,
        all_5_annual,
        is_log=True,
        drop_y=drop_y,
    )
    cone_5_core = build_wealth_cone_traces(
        years,
        _to_log_band_y(all_5_pcts[0], drop_y),
        _to_log_band_y(all_5_pcts[1], drop_y),
        _to_log_band_y(all_5_pcts[2], drop_y),
        _to_log_band_y(all_5_pcts[3], drop_y),
        _to_log_band_y(all_5_pcts[4], drop_y),
        median_name="Median All Cohorts (50th)",
        p90_name="90th Percentile (All Cohorts)",
    )
    cone_5_core[4]["y"] = _to_log_line_y(all_5_pcts[2], drop_y)
    cone_5_core[4]["connectgaps"] = False
    for tr_idx, raw_arr, pct_lbl in (
        (0, all_5_pcts[4], "90th"),
        (1, all_5_pcts[0], "10th"),
        (2, all_5_pcts[3], "75th"),
        (3, all_5_pcts[1], "25th"),
        (4, all_5_pcts[2], "All Median"),
    ):
        cone_5_core[tr_idx]["customdata"] = _to_hover_labels(raw_arr)
        cone_5_core[tr_idx]["hovertemplate"] = f"Year %{{x}} ({pct_lbl}): %{{customdata}}<extra></extra>"

    cone_5_traces: List[Dict[str, Any]] = [*cone_5_failure, *cone_5_core]

    cone_5_traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"Median Failing Cohort ({len(failing_5_keys)} Runs)",
            "x": years,
            "y": _to_log_line_y(fail_5_med, drop_y),
            "connectgaps": False,
            "customdata": _to_hover_labels(fail_5_med),
            "line": {"color": CONE_SHOCK_MEDIAN, "width": 2.6, "dash": "dash"},
            "hovertemplate": "Year %{x} (Failing Median): %{customdata}<extra></extra>",
        }
    )

    bars_layout = base_layout(
        xaxis={"title": "Initial Safe Withdrawal Rate", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "Historical Cohort Survival (%)",
            "ticksuffix": "%",
            "range": [0.0, 110.0],
        },
        margin={"l": 64, "r": 24, "t": 32, "b": 48},
    )
    bars_layout["showlegend"] = False

    return {
        "swr_30yr_survival_bars": {
            "title": "30-Year Historical Survival Rates by Withdrawal Rate (50/50 Portfolio)",
            "subtitle": f"{n_cohorts} rolling monthly 30-year cohorts ({cohort_min} through {cohort_max}, annual CPI step-up)",
            "data": [
                {
                    "type": "bar",
                    "name": "30-Year Survival Rate",
                    "x": ["3.0% SWR", "4.0% SWR", "5.0% SWR", "6.0% SWR"],
                    "y": [rate_3, rate_4, rate_5, rate_6],
                    "text": [f"{rate_3:.1f}%", f"{rate_4:.1f}%", f"{rate_5:.1f}%", f"{rate_6:.1f}%"],
                    "textposition": "outside",
                    "marker": {
                        "color": [STATUS_PASS_STRONG, STATUS_PASS, STATUS_WARN, STATUS_FAIL]
                    },
                    "hovertemplate": "%{x}: %{y:.1f}% survival<extra></extra>",
                }
            ],
            "layout": bars_layout,
        },
        "nominal_vs_real_5050_index": {
            "title": f"50/50 Portfolio: Nominal Growth vs. Real Purchasing Power (1928–{max_year})",
            "subtitle": "$100 invested in Jan 1928 (50% S&P 500 / 50% 5-Yr U.S. Treasuries, log scale)",
            "data": [
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Nominal Composite Value",
                    "x": date_strs,
                    "y": nom_idx_list,
                    "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.2},
                    "hovertemplate": "%{x} Nominal: $%{y:,.0f}<extra></extra>",
                },
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Real Purchasing Power (1928 Dollars)",
                    "x": date_strs,
                    "y": real_idx_list,
                    "line": {"color": CONE_WHAT_IF, "width": 2.2},
                    "hovertemplate": "%{x} Real: $%{y:,.0f}<extra></extra>",
                },
            ],
            "layout": base_layout(
                xaxis={"title": "Calendar Date", "gridcolor": COLOR_GRID_SUBTLE},
                yaxis=_build_log_currency_axis(
                    min(real_idx_list),
                    max(nom_idx_list),
                    "Index Value ($, Log Scale)",
                    has_depleted=False,
                    floor_dollars=50.0,
                ),
                hovermode="x unified",
                margin={"l": 72, "r": 24, "t": 36, "b": 52},
            ),
        },
        "failure_clusters_5pct_overlay": {
            "title": "Real 50/50 Index Colored by 30-Year 5.0% SWR Cohort Outcome",
            "subtitle": f"All {len(failing_5_keys)} failing start months cluster in 1928–1940 and 1955–1973; zero failures after Jul 1973",
            "data": _build_segmented_index_traces(date_strs, real_idx_list, valid_set, failing_5_set),
            "layout": base_layout(
                xaxis={"title": "Retirement Cohort Start Date", "gridcolor": COLOR_GRID_SUBTLE},
                yaxis=_build_log_currency_axis(
                    min(real_idx_list),
                    max(real_idx_list),
                    "Real 50/50 Index ($, Log Scale)",
                    has_depleted=False,
                    floor_dollars=50.0,
                ),
                hovermode="closest",
                margin={"l": 72, "r": 24, "t": 36, "b": 52},
            ),
        },
        "stagflation_1960s_case_study": {
            "title": "Case Study: Representative 5.0% SWR Failing Cohorts ($1.0M Real Start)",
            "subtitle": "Every failing 5.0% SWR cohort fell well below $500,000 real balance by Year 15 and depleted in Years 19–30",
            "data": case_traces,
            "layout": base_layout(
                xaxis={"title": "Years in Retirement", "gridcolor": COLOR_GRID_SUBTLE},
                yaxis={
                    "title": "Real Portfolio Balance ($)",
                    "tickprefix": "$",
                    "zeroline": True,
                    "zerolinecolor": COLOR_BORDER_STRONG,
                },
                hovermode="x unified",
                margin={"l": 72, "r": 24, "t": 36, "b": 52},
            ),
        },
        "swr_5pct_cohort_cones_and_failing": {
            "title": "5.0% SWR Historical Projection Cone vs. Median Failing Trajectory (Log Scale)",
            "subtitle": f"Across {n_cohorts} cohorts, failing runs ({len(failing_5_keys)}) hit a {yr15_fail_med_pct:.1f}% median balance ratio at Year 15",
            "data": cone_5_traces,
            "layout": base_layout(
                xaxis={"title": "Years in Retirement", "gridcolor": COLOR_GRID_SUBTLE},
                yaxis=_build_log_currency_axis(
                    floor_dollars,
                    float(np.max(all_5_pcts[4])),
                    "Real Portfolio Balance ($, Log Scale)",
                    has_depleted=True,
                ),
                hovermode="x unified",
                margin={"l": 72, "r": 24, "t": 36, "b": 52},
            ),
        },
        "swr_6pct_vs_top25_upside": {
            "title": "6.0% SWR Stress Median vs. Top-Quartile 5.0% SWR Upside (Log Scale)",
            "subtitle": (
                f"At 6.0% SWR survival drops to {rate_6:.1f}%, while top-quartile 5.0% SWR survivors "
                f"compound to ${top25_min_m:.2f}M–${top25_max_m:.2f}M"
            ),
            "data": [
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Top-Quartile 5.0% SWR (90th Pct)",
                    "x": years,
                    "y": _to_log_line_y(top25_p90, drop_y),
                    "connectgaps": False,
                    "customdata": _to_hover_labels(top25_p90),
                    "line": {"color": CONE_P90_LINE, "width": 2.2, "dash": "dot"},
                    "hovertemplate": "Year %{x} (Top-25% 90th): %{customdata}<extra></extra>",
                },
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Top-Quartile 5.0% SWR Median",
                    "x": years,
                    "y": _to_log_line_y(top25_med, drop_y),
                    "connectgaps": False,
                    "customdata": _to_hover_labels(top25_med),
                    "line": {"color": CONE_OPTIMAL_PLAN, "width": 2.8},
                    "hovertemplate": "Year %{x} (Top-25% Median): %{customdata}<extra></extra>",
                },
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "6.0% SWR Median (All Cohorts)",
                    "x": years,
                    "y": _to_log_line_y(all_6_pcts[1], drop_y),
                    "connectgaps": False,
                    "customdata": _to_hover_labels(all_6_pcts[1]),
                    "line": {"color": CONE_P10_LINE, "width": 2.6},
                    "hovertemplate": "Year %{x} (6.0% SWR Median): %{customdata}<extra></extra>",
                },
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "6.0% SWR 10th Percentile",
                    "x": years,
                    "y": _to_log_line_y(all_6_pcts[0], drop_y),
                    "connectgaps": False,
                    "customdata": _to_hover_labels(all_6_pcts[0]),
                    "line": {"color": CONE_SHOCK_MEDIAN, "width": 2.4, "dash": "dash"},
                    "hovertemplate": "Year %{x} (6.0% SWR 10th): %{customdata}<extra></extra>",
                },
            ],
            "layout": base_layout(
                xaxis={"title": "Years in Retirement", "gridcolor": COLOR_GRID_SUBTLE},
                yaxis=_build_log_currency_axis(
                    floor_dollars,
                    float(np.max(top25_p90)),
                    "Real Portfolio Balance ($, Log Scale)",
                    has_depleted=True,
                ),
                hovermode="x unified",
                margin={"l": 72, "r": 24, "t": 36, "b": 52},
            ),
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
