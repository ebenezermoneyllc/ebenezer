"""
Standalone Plotly JSON chart producer for the `safe-withdrawal-rate-for-shorter-retirements` guide.

Evaluates retirement withdrawal capacity across 10, 15, 20, 25, and 30-year horizons using:
1. 2D Horizon × SWR Monte Carlo survival sweep (`run_duration_vs_swr_heatmap_sweep`).
2. Parametric Return × Volatility survival heatmaps (`run_heatmap_sweep`) for 15-yr (4.5%),
   25-yr (4.5%), and 10-yr bridge (7.0%) horizons.
3. Rolling historical monthly cohorts on 100% S&P 500 equities (`run_historical_decumulation_sweep`)
   for 10-year (7.0% & 8.0% SWR), 15-year (4.5% SWR), 20-year (4.5% SWR), and 25-year (4.5% SWR) spans.
"""

from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (
    COLOR_GRID,
    COLOR_GRID_SUBTLE,
    COLOR_SURFACE,
    COLOR_TEXT_MAIN,
    CONE_SHOCK_MEDIAN,
    CONE_SHOCK_P10,
    CONE_WHAT_IF,
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_PASS_STRONG,
    STATUS_WARN,
    SURVIVAL_HEATMAP_COLORSCALE,
    base_layout,
    build_wealth_cone_failure_traces,
    build_wealth_cone_traces,
    parse_guide_cli_args,
)
from ebenezer.config import SURVIVAL_FLOOR_DOLLARS
from ebenezer.finance.decumulation_sweeps import (
    run_duration_vs_swr_heatmap_sweep,
    run_heatmap_sweep,
    run_historical_decumulation_sweep,
)
from ebenezer.finance.historical_data import (
    get_asset_class_annotations,
    load_historical_swr_dataset,
)
from ebenezer.guides_loader import load_guide_metadata_and_markdown, validate_guide_dict

SLUG: str = "safe-withdrawal-rate-for-shorter-retirements"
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
    return f"${round(val / 1000.0):.0f}k"


def _build_log_currency_axis(
    min_positive_val: float,
    max_val: float,
    title: str,
    *,
    has_depleted: bool = False,
) -> Dict[str, Any]:
    floor_dollars = float(SURVIVAL_FLOOR_DOLLARS)
    stops = [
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
        25000000.0,
    ]
    has_floor = has_depleted or (0.0 < min_positive_val < floor_dollars)
    safe_min = max(floor_dollars, min_positive_val)
    lo_bound = floor_dollars * 0.9 if has_floor else max(floor_dollars * 0.9, safe_min * 0.85)
    hi_bound = max(lo_bound * 2.5, max_val * 1.25)
    chosen = [s for s in stops if lo_bound <= s <= hi_bound]
    if has_floor and floor_dollars not in chosen:
        chosen.insert(0, floor_dollars)
    if len(chosen) < 2:
        chosen = [floor_dollars, 100000.0, 1000000.0, 10000000.0]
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


def _resolve_core_annotations(
    df_monthly: pd.DataFrame,
    end_date: Optional[str],
) -> Dict[str, Tuple[float, float]]:
    if end_date is None:
        ann = get_asset_class_annotations()
        return {
            k: (float(ann[k][0]), float(ann[k][1]))
            for k in ("5YR U.S. Trs", "Mixed (60/40)", "S&P500")
        }

    df_post53 = df_monthly[df_monthly["date"] >= "1953-04-01"].copy()
    if df_post53.empty:
        raise ValueError("No post-1953 monthly observations available for asset benchmark coordinates.")
    cpi_rate = df_post53["cpi"].pct_change().fillna(0.0)
    r_sp500 = df_post53["ret_bh_factor"] / (1.0 + cpi_rate) - 1.0
    r_5y_treas = (1.0 + df_post53["ret_treas_5y_duration"]) / (1.0 + cpi_rate) - 1.0
    nom_6040 = 0.60 * (df_post53["ret_bh_factor"] - 1.0) + 0.40 * df_post53["ret_treas_5y_duration"]
    r_6040 = (1.0 + nom_6040) / (1.0 + cpi_rate) - 1.0

    def _calc_stats(series: pd.Series) -> Tuple[float, float]:
        mean_ann = ((1.0 + series).prod() ** (12.0 / len(series)) - 1.0) * 100.0
        stdev_ann = series.std() * np.sqrt(12.0) * 100.0
        return round(float(mean_ann), 1), round(float(stdev_ann), 1)

    return {
        "5YR U.S. Trs": _calc_stats(r_5y_treas),
        "Mixed (60/40)": _calc_stats(r_6040),
        "S&P500": _calc_stats(r_sp500),
    }


def _build_return_stdev_heatmap(
    df_hm: pd.DataFrame,
    annotations: Dict[str, Tuple[float, float]],
    title: str,
    subtitle: str,
) -> Dict[str, Any]:
    piv = df_hm.pivot(index="stdev", columns="return", values="success_rate")
    x_vals = [round(float(v), 2) for v in piv.columns.tolist()]
    y_vals = [round(float(v), 2) for v in piv.index.tolist()]
    z_vals = [[round(float(cell), 1) for cell in row] for row in piv.values.tolist()]

    label_map = {
        "5YR U.S. Trs": "5-Yr Treasuries",
        "Mixed (60/40)": "Mixed 60/40",
        "S&P500": "S&P 500",
    }
    xs: List[float] = []
    ys: List[float] = []
    labels: List[str] = []
    for raw_key, display_name in label_map.items():
        if raw_key in annotations:
            ret_pct, std_pct = float(annotations[raw_key][0]), float(annotations[raw_key][1])
            xs.append(round(ret_pct, 2))
            ys.append(round(std_pct, 2))
            labels.append(f"{display_name} ({ret_pct:.1f}%, {std_pct:.1f}% σ)")

    return {
        "title": title,
        "subtitle": subtitle,
        "data": [
            {
                "type": "heatmap",
                "name": "Survival Rate",
                "x": x_vals,
                "y": y_vals,
                "z": z_vals,
                "zmin": 50.0,
                "zmax": 100.0,
                "colorscale": SURVIVAL_HEATMAP_COLORSCALE,
                "colorbar": {"title": "Survival (%)", "ticksuffix": "%"},
                "hovertemplate": (
                    "Real Return: %{x:.1f}%<br>"
                    "Annual Volatility (σ): %{y:.1f}%<br>"
                    "Survival Rate: %{z:.1f}%<extra></extra>"
                ),
            },
            {
                "type": "scatter",
                "mode": "markers+text",
                "name": "Historical Asset Benchmarks",
                "x": xs,
                "y": ys,
                "text": labels,
                "textposition": "top center",
                "textfont": {"color": COLOR_TEXT_MAIN, "size": 11},
                "marker": {
                    "size": 10,
                    "color": COLOR_SURFACE,
                    "line": {"color": COLOR_TEXT_MAIN, "width": 2.0},
                },
                "hovertemplate": "%{text}<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Expected Annual Real Return (%)", "ticksuffix": "%", "gridcolor": COLOR_GRID_SUBTLE},
            yaxis={"title": "Annual Return Volatility σ (%)", "ticksuffix": "%", "gridcolor": COLOR_GRID_SUBTLE},
            hovermode="closest",
            margin={"l": 64, "r": 32, "t": 28, "b": 52},
        ),
    }


def _sample_annual_points(
    traj_months: List[float],
    duration_years: int,
    initial_val: float = 1_000_000.0,
) -> List[float]:
    pts = [initial_val]
    for yr in range(1, duration_years + 1):
        idx = min(yr * 12 - 1, len(traj_months) - 1)
        pts.append(round(float(traj_months[idx]), 2))
    return pts


def _build_historical_cone_spec(
    trajs_by_cohort: Dict[str, List[float]],
    duration_years: int,
    stress_cohorts: List[Tuple[str, str, str, str]],
    title: str,
    subtitle: str,
) -> Dict[str, Any]:
    keys = sorted(trajs_by_cohort.keys())
    annual_mat = np.array(
        [_sample_annual_points(trajs_by_cohort[k], duration_years) for k in keys],
        dtype=np.float64,
    )
    years = list(range(0, duration_years + 1))
    pcts = np.percentile(annual_mat, [10, 25, 50, 75, 90], axis=0)
    has_depleted = bool(np.any(annual_mat[:, -1] <= 0.0))

    floor_dollars = float(SURVIVAL_FLOOR_DOLLARS)
    drop_y = floor_dollars * 0.1

    failure_traces = build_wealth_cone_failure_traces(
        years,
        annual_mat,
        is_log=True,
        drop_y=drop_y,
    )
    cone_traces = build_wealth_cone_traces(
        years,
        _to_log_band_y(pcts[0], drop_y),
        _to_log_band_y(pcts[1], drop_y),
        _to_log_band_y(pcts[2], drop_y),
        _to_log_band_y(pcts[3], drop_y),
        _to_log_band_y(pcts[4], drop_y),
    )
    cone_traces[4]["y"] = _to_log_line_y(pcts[2], drop_y)
    cone_traces[4]["connectgaps"] = False
    for tr_idx, raw_arr, pct_lbl in (
        (0, pcts[4], "90th"),
        (1, pcts[0], "10th"),
        (2, pcts[3], "75th"),
        (3, pcts[1], "25th"),
        (4, pcts[2], "Median"),
    ):
        cone_traces[tr_idx]["customdata"] = _to_hover_labels(raw_arr)
        cone_traces[tr_idx]["hovertemplate"] = f"Year %{{x}} ({pct_lbl}): %{{customdata}}<extra></extra>"

    traces: List[Dict[str, Any]] = [*failure_traces, *cone_traces]

    positive_vals: List[float] = [float(v) for v in pcts[0] if float(v) > 0.0]
    for c_key, c_label, c_col, c_dash in stress_cohorts:
        if c_key in trajs_by_cohort:
            pts = np.array(_sample_annual_points(trajs_by_cohort[c_key], duration_years), dtype=np.float64)
            positive_vals.extend(float(v) for v in pts if float(v) > 0.0)
            if np.any(pts <= 0.0):
                has_depleted = True
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": c_label,
                    "x": years,
                    "y": _to_log_line_y(pts, drop_y),
                    "connectgaps": False,
                    "customdata": _to_hover_labels(pts),
                    "line": {"color": c_col, "width": 2.2, "dash": c_dash},
                    "hovertemplate": f"Year %{{x}} ({c_label}): %{{customdata}}<extra></extra>",
                }
            )

    min_positive = min(positive_vals) if positive_vals else floor_dollars

    return {
        "title": title,
        "subtitle": subtitle,
        "data": traces,
        "layout": base_layout(
            xaxis={"title": "Years in Retirement", "gridcolor": COLOR_GRID_SUBTLE},
            yaxis=_build_log_currency_axis(
                min_positive,
                float(np.max(pcts[4])),
                "Real Portfolio Balance ($, Log Scale)",
                has_depleted=has_depleted,
            ),
            hovermode="x unified",
            margin={"l": 72, "r": 24, "t": 36, "b": 52},
        ),
    }


def _survival_bar_color(rate_pct: float) -> str:
    if rate_pct >= 99.0:
        return STATUS_PASS_STRONG
    if rate_pct >= 95.0:
        return STATUS_PASS
    if rate_pct >= 85.0:
        return STATUS_WARN
    return STATUS_FAIL


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds all standalone Plotly chart specs for `safe-withdrawal-rate-for-shorter-retirements`."""
    df_monthly, _ = load_historical_swr_dataset()
    if end_date is not None:
        cutoff_iso = date.fromisoformat(str(end_date).strip()).isoformat()
        month_ends = df_monthly["date"] + pd.offsets.MonthEnd(0)
        df_monthly = df_monthly[month_ends <= pd.Timestamp(cutoff_iso)].copy()

    annotations = _resolve_core_annotations(df_monthly, end_date)
    mix_ret, mix_std = float(annotations["Mixed (60/40)"][0]), float(annotations["Mixed (60/40)"][1])

    df_dur = run_duration_vs_swr_heatmap_sweep(
        swr_range=np.arange(4.0, 8.5, 0.5),
        durations=np.array([10, 15, 20, 25, 30]),
        mean_real_return_pct=mix_ret,
        stdev_return_pct=mix_std,
        runs=1000,
        seed=42,
    )
    piv_dur = df_dur.pivot(index="retirement_duration", columns="swr", values="success_rate")
    dur_x = [f"{float(c):.1f}%" for c in piv_dur.columns.tolist()]
    dur_y = [f"{int(r)} Yrs" for r in piv_dur.index.tolist()]
    dur_z = [[round(float(cell), 1) for cell in row] for row in piv_dur.values.tolist()]

    real_return_range = np.linspace(1.0, 9.0, 17, endpoint=True)
    stdev_range = np.linspace(1.0, 20.0, 20, endpoint=True)

    df_hm_45_15 = run_heatmap_sweep(0.045, real_return_range, stdev_range, retirement_years=15, num_simulations=500, seed=0)
    df_hm_45_25 = run_heatmap_sweep(0.045, real_return_range, stdev_range, retirement_years=25, num_simulations=500, seed=0)
    df_hm_70_10 = run_heatmap_sweep(0.070, real_return_range, stdev_range, retirement_years=10, num_simulations=500, seed=0)

    df_m = df_monthly[df_monthly["date"] >= "1928-01-01"].copy().reset_index(drop=True)
    if df_m.empty:
        raise ValueError("No historical monthly data available on or after 1928-01-01.")
    df_m["stock_factor"] = df_m["ret_bh_factor"]
    max_year = int(df_m["date"].dt.year.max())

    res_10_70, _ = run_historical_decumulation_sweep(df_m, 7.0, 10, stock_weight=1.0)
    res_10_80, trajs_10_80 = run_historical_decumulation_sweep(df_m, 8.0, 10, stock_weight=1.0)
    res_15_45, _ = run_historical_decumulation_sweep(df_m, 4.5, 15, stock_weight=1.0)
    res_20_45, trajs_20_45 = run_historical_decumulation_sweep(df_m, 4.5, 20, stock_weight=1.0)
    res_25_45, _ = run_historical_decumulation_sweep(df_m, 4.5, 25, stock_weight=1.0)
    if not res_25_45:
        raise ValueError("Insufficient historical horizon for 25-year cohort evaluation.")

    r_10_70 = round(100.0 * sum(res_10_70.values()) / len(res_10_70), 1)
    r_10_80 = round(100.0 * sum(res_10_80.values()) / len(res_10_80), 1)
    r_15_45 = round(100.0 * sum(res_15_45.values()) / len(res_15_45), 1)
    r_20_45 = round(100.0 * sum(res_20_45.values()) / len(res_20_45), 1)
    r_25_45 = round(100.0 * sum(res_25_45.values()) / len(res_25_45), 1)

    bar_labels = [
        "10-Yr @ 7.0% SWR",
        "10-Yr @ 8.0% SWR",
        "15-Yr @ 4.5% SWR",
        "20-Yr @ 4.5% SWR",
        "25-Yr @ 4.5% SWR",
    ]
    bar_vals = [r_10_70, r_10_80, r_15_45, r_20_45, r_25_45]
    n_fail_10_80 = len(res_10_80) - sum(res_10_80.values())
    span_yrs_10 = int(max(res_10_80.keys()).split("-")[0]) - int(min(res_10_80.keys()).split("-")[0]) + 1

    bars_layout = base_layout(
        xaxis={"title": "Horizon & Initial Withdrawal Rate", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "Historical Cohort Survival (%)",
            "ticksuffix": "%",
            "range": [80.0, 104.0],
        },
        margin={"l": 64, "r": 24, "t": 32, "b": 56},
    )
    bars_layout["showlegend"] = False

    return {
        "duration_vs_swr_survival_heatmap": {
            "title": "Monte Carlo Survival Rate by Retirement Horizon and SWR (60/40 Benchmark)",
            "subtitle": f"1,000 runs per cell ({mix_ret:.1f}% real return, {mix_std:.1f}% σ): shorter bridges unlock substantially higher spending",
            "data": [
                {
                    "type": "heatmap",
                    "name": "Survival Rate",
                    "x": dur_x,
                    "y": dur_y,
                    "z": dur_z,
                    "zmin": 30.0,
                    "zmax": 100.0,
                    "colorscale": SURVIVAL_HEATMAP_COLORSCALE,
                    "colorbar": {"title": "Survival (%)", "ticksuffix": "%"},
                    "hovertemplate": "SWR: %{x}<br>Horizon: %{y}<br>Survival: %{z:.1f}%<extra></extra>",
                }
            ],
            "layout": base_layout(
                xaxis={"title": "Initial Safe Withdrawal Rate (SWR)", "gridcolor": COLOR_GRID_SUBTLE},
                yaxis={"title": "Retirement Horizon", "gridcolor": COLOR_GRID_SUBTLE},
                hovermode="closest",
                margin={"l": 72, "r": 32, "t": 32, "b": 52},
            ),
        },
        "heatmap_45pct_15yr": _build_return_stdev_heatmap(
            df_hm_45_15,
            annotations,
            title="4.5% SWR Survival Map Over a 15-Year Horizon",
            subtitle="Across a 15-year bridge, 95%+ survival extends across almost the entire return and volatility grid",
        ),
        "heatmap_45pct_25yr": _build_return_stdev_heatmap(
            df_hm_45_25,
            annotations,
            title="4.5% SWR Survival Map Over a 25-Year Horizon",
            subtitle="Extending horizon to 25 years reintroduces sequence depletion when volatility exceeds 14% without 6%+ real returns",
        ),
        "heatmap_70pct_10yr": _build_return_stdev_heatmap(
            df_hm_70_10,
            annotations,
            title="7.0% SWR Survival Map Over a 10-Year Bridge Horizon",
            subtitle="A 10-year bridge until Social Security or pension activation supports 7.0% real withdrawals at 99%+ survival",
        ),
        "hist_short_horizon_survival_bars": {
            "title": f"Historical 100% S&P 500 Survival Across 10-to-25-Year Horizons (1928–{max_year} Data)",
            "subtitle": "Rolling monthly cohorts with annual CPI step-up on a 100% S&P 500 equity portfolio (0% bonds)",
            "data": [
                {
                    "type": "bar",
                    "name": "Historical Survival Rate",
                    "x": bar_labels,
                    "y": bar_vals,
                    "text": [f"{v:.1f}%" for v in bar_vals],
                    "textposition": "outside",
                    "marker": {"color": [_survival_bar_color(v) for v in bar_vals]},
                    "hovertemplate": "%{x}: %{y:.1f}% historical survival<extra></extra>",
                }
            ],
            "layout": bars_layout,
        },
        "hist_20yr_45pct_wealth_cone": _build_historical_cone_spec(
            trajs_20_45,
            duration_years=20,
            stress_cohorts=[
                ("1929-09", "Sep 1929 Market Peak (Depleted)", CONE_SHOCK_MEDIAN, "dash"),
                ("1968-12", "Dec 1968 Inflation Peak (Depleted)", CONE_SHOCK_P10, "dot"),
            ],
            title=f"20-Year Historical Projection Cone: 4.5% SWR on 100% S&P 500 ({len(res_20_45)} Cohorts)",
            subtitle=f"{r_20_45:.1f}% survival ({sum(res_20_45.values())}/{len(res_20_45)} monthly cohorts); zero Jan 1st start failures",
        ),
        "hist_10yr_80pct_wealth_cone": _build_historical_cone_spec(
            trajs_10_80,
            duration_years=10,
            stress_cohorts=[
                ("1929-09", "Sep 1929 Crash Peak", CONE_SHOCK_MEDIAN, "dash"),
                ("1973-01", "Jan 1973 Stagflation Bear", CONE_SHOCK_P10, "dot"),
                ("2000-08", "Aug 2000 Dot-Com Peak", CONE_WHAT_IF, "dashdot"),
            ],
            title=f"10-Year Bridge Stress Test: 8.0% SWR on 100% S&P 500 ({len(res_10_80)} Cohorts)",
            subtitle=(
                f"{r_10_80:.1f}% survival ({sum(res_10_80.values())}/{len(res_10_80)} cohorts); "
                f"{n_fail_10_80} peak-crash failures across {span_yrs_10} years of starts"
            ),
        ),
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
