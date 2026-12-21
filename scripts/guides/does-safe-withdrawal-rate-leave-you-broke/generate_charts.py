"""
Standalone Plotly JSON chart producer for the `does-safe-withdrawal-rate-leave-you-broke` guide.

Evaluates 30-year Year-30 ending real wealth distributions at a 4.0% Safe Withdrawal Rate across:
1. 500 Monte Carlo runs on a 60/40 Mixed benchmark (`get_asset_class_annotations`, `run_mc_decumulation_sweep`).
2. All rolling monthly historical 30-year cohorts (`1928-01` onward) on a 50/50 Stock/Treasury allocation.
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
    COLOR_GRID,
    COLOR_GRID_SUBTLE,
    CONE_ANNOTATION,
    CONE_OPTIMAL_PLAN,
    CONE_P50_MEDIAN,
    STATUS_FAIL,
    STATUS_NEUTRAL,
    STATUS_PASS,
    base_layout,
    build_wealth_cone_failure_traces,
    build_wealth_cone_traces,
    parse_guide_cli_args,
)
from ebenezer.config import SURVIVAL_FLOOR_DOLLARS
from ebenezer.finance.decumulation_sweeps import (
    run_historical_decumulation_sweep,
    run_mc_decumulation_sweep,
)
from ebenezer.finance.historical_data import (
    get_asset_class_annotations,
    load_historical_swr_dataset,
)
from ebenezer.guides_loader import load_guide_metadata_and_markdown, validate_guide_dict

SLUG: str = "does-safe-withdrawal-rate-leave-you-broke"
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
        chosen = [1000.0, 100000.0, 1000000.0, 5000000.0]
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


def _sample_annual_points(traj_360: List[float], initial_val: float = 1_000_000.0) -> List[float]:
    pts = [initial_val]
    for yr in range(1, 31):
        idx = min(yr * 12 - 1, len(traj_360) - 1)
        pts.append(round(float(traj_360[idx]), 2))
    return pts


def _resolve_6040_params(df_monthly: pd.DataFrame, end_date: Optional[str]) -> Tuple[float, float]:
    if end_date is None:
        ann = get_asset_class_annotations()
        return float(ann["Mixed (60/40)"][0]), float(ann["Mixed (60/40)"][1])

    df_post53 = df_monthly[df_monthly["date"] >= "1953-04-01"].copy()
    if df_post53.empty:
        raise ValueError("No post-1953 monthly observations available for 60/40 return/volatility parameters.")
    cpi_rate = df_post53["cpi"].pct_change().fillna(0.0)
    nom_6040 = 0.60 * (df_post53["ret_bh_factor"] - 1.0) + 0.40 * df_post53["ret_treas_5y_duration"]
    r_6040 = (1.0 + nom_6040) / (1.0 + cpi_rate) - 1.0
    mean_ann = ((1.0 + r_6040).prod() ** (12.0 / len(r_6040)) - 1.0) * 100.0
    stdev_ann = r_6040.std() * np.sqrt(12.0) * 100.0
    return round(float(mean_ann), 1), round(float(stdev_ann), 1)


def _build_wealth_cone_spec(
    annual_matrix: np.ndarray,
    title: str,
    subtitle: str,
) -> Dict[str, Any]:
    years = list(range(0, annual_matrix.shape[1]))
    pcts = np.percentile(annual_matrix, [10, 25, 50, 75, 90], axis=0)
    has_depleted = bool(np.any(annual_matrix[:, -1] <= 0.0))

    floor_dollars = float(SURVIVAL_FLOOR_DOLLARS)
    drop_y = floor_dollars * 0.1

    failure_traces = build_wealth_cone_failure_traces(
        years,
        annual_matrix,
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

    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Starting Principal ($1.0M)",
            "x": [0, years[-1]],
            "y": [1000000.0, 1000000.0],
            "line": {"color": CONE_ANNOTATION, "width": 1.4, "dash": "dash"},
            "hovertemplate": "Starting Principal: $1,000,000<extra></extra>",
        }
    )

    pos_p10 = pcts[0][pcts[0] > 0.0]
    min_positive = float(np.min(pos_p10)) if pos_p10.size > 0 else floor_dollars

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


def _bucket_shares_pct(finals: np.ndarray) -> List[float]:
    total = float(len(finals))
    bounds: List[Tuple[float, float]] = [
        (-1.0, 0.0),
        (0.0, 500_000.0),
        (500_000.0, 1_000_000.0),
        (1_000_000.0, 2_000_000.0),
        (2_000_000.0, 4_000_000.0),
        (4_000_000.0, float("inf")),
    ]
    shares: List[float] = []
    for idx, (lo, hi) in enumerate(bounds):
        if idx == 0:
            cnt = int(np.sum(finals <= 0.0))
        elif hi == float("inf"):
            cnt = int(np.sum(finals >= lo))
        else:
            cnt = (
                int(np.sum((finals > lo) & (finals < hi)))
                if idx == 1
                else int(np.sum((finals >= lo) & (finals < hi)))
            )
        shares.append(round(100.0 * cnt / total, 1))
    return shares


def _build_segmented_index_traces(
    date_strs: List[str],
    real_index_vals: List[float],
    valid_cohort_set: Set[str],
    failing_cohort_set: Set[str],
) -> List[Dict[str, Any]]:
    buckets: Dict[str, Tuple[List[Any], List[Any]]] = {
        "surv": ([], []),
        "fail": ([], []),
        "inc": ([], []),
    }
    for i in range(len(date_strs) - 1):
        ym = date_strs[i][:7]
        cat = "fail" if ym in failing_cohort_set else ("surv" if ym in valid_cohort_set else "inc")
        xs, ys = buckets[cat]
        if xs and xs[-1] != date_strs[i]:
            xs.append(None)
            ys.append(None)
        if not xs or xs[-1] is None:
            xs.append(date_strs[i])
            ys.append(real_index_vals[i])
        xs.append(date_strs[i + 1])
        ys.append(real_index_vals[i + 1])

    n_surv = len(valid_cohort_set - failing_cohort_set)
    failing_sorted = sorted(failing_cohort_set)
    fail_label = (
        f"Failing Start Months ({' & '.join(failing_sorted)})"
        if 1 <= len(failing_sorted) <= 3
        else f"Failing 30-Yr Start Months ({len(failing_sorted)})"
    )

    traces: List[Dict[str, Any]] = []
    for key, label, color, width in (
        ("surv", f"Surviving 30-Yr Start Months ({n_surv})", STATUS_PASS, 2.0),
        ("fail", fail_label, STATUS_FAIL, 3.2),
        ("inc", "Incomplete Horizon (<30 Yrs)", STATUS_NEUTRAL, 1.8),
    ):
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
                    "line": {"color": color, "width": width},
                    "hovertemplate": "%{x}: $%{y:,.0f}<extra>" + label + "</extra>",
                }
            )
    return traces


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds all standalone Plotly chart specs for `does-safe-withdrawal-rate-leave-you-broke`."""
    df_monthly, _ = load_historical_swr_dataset()
    if end_date is not None:
        cutoff_iso = date.fromisoformat(str(end_date).strip()).isoformat()
        month_ends = df_monthly["date"] + pd.offsets.MonthEnd(0)
        df_monthly = df_monthly[month_ends <= pd.Timestamp(cutoff_iso)].copy()

    mix_ret, mix_std = _resolve_6040_params(df_monthly, end_date)

    mc_trajs, mc_finals = run_mc_decumulation_sweep(
        swr_annual_pct=4.0,
        retirement_years=30,
        mean_return_pct=mix_ret,
        stdev_return_pct=mix_std,
        runs=500,
        initial_balance=1_000_000.0,
        seed=42,
    )
    mc_surv_pct = 100.0 * float(np.mean(mc_finals > 0.0))
    mc_median = float(np.median(mc_finals))
    mc_gt_1m_pct = 100.0 * float(np.mean(mc_finals >= 1_000_000.0))

    df_m = df_monthly[df_monthly["date"] >= "1928-01-01"].copy().reset_index(drop=True)
    if df_m.empty:
        raise ValueError("No historical monthly data available on or after 1928-01-01.")
    df_m["stock_factor"] = df_m["ret_bh_factor"]
    df_m["bond_factor"] = df_m["ret_treas_5y_duration_factor"]

    nom_ret = 0.50 * (df_m["stock_factor"] - 1.0) + 0.50 * (df_m["bond_factor"] - 1.0)
    nominal_idx = 100.0 * np.cumprod(1.0 + nom_ret.values)
    real_idx = nominal_idx * (float(df_m["cpi"].iloc[0]) / df_m["cpi"].values)
    date_strs = df_m["date"].dt.strftime("%Y-%m-%d").tolist()
    real_idx_list = [round(float(v), 2) for v in real_idx]

    hist_res, hist_trajs = run_historical_decumulation_sweep(df_m, 4.0, 30, stock_weight=0.50)
    if not hist_res:
        raise ValueError("Insufficient historical horizon for 30-year cohort evaluation.")
    n_hist = len(hist_res)
    n_surv = sum(hist_res.values())
    hist_keys = sorted(hist_res.keys())
    hist_annual = np.array([_sample_annual_points(hist_trajs[k]) for k in hist_keys], dtype=np.float64)
    hist_finals = np.array([hist_trajs[k][-1] for k in hist_keys], dtype=np.float64)
    hist_surv_pct = 100.0 * n_surv / n_hist
    hist_median = float(np.median(hist_finals))
    hist_gt_1m_pct = 100.0 * float(np.mean(hist_finals >= 1_000_000.0))

    bracket_labels = [
        "Depleted ($0)",
        "$1–$500k",
        "$500k–$1.0M",
        "$1.0M–$2.0M",
        "$2.0M–$4.0M",
        "$4.0M+",
    ]
    mc_shares = _bucket_shares_pct(mc_finals)
    hist_shares = _bucket_shares_pct(hist_finals)

    failing_4_set = {k for k, ok in hist_res.items() if not ok}
    dist_layout = base_layout(
        xaxis={"title": "Year-30 Ending Real Portfolio Balance", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis={
            "title": "Share of Retirements (%)",
            "ticksuffix": "%",
            "range": [0.0, max(max(mc_shares), max(hist_shares)) * 1.25],
        },
        margin={"l": 64, "r": 24, "t": 36, "b": 56},
    )
    dist_layout["barmode"] = "group"

    return {
        "mc_4pct_6040_wealth_cone": _build_wealth_cone_spec(
            mc_trajs,
            title="Monte Carlo 30-Year Projection Cone at 4.0% SWR (60/40 Portfolio)",
            subtitle=(
                f"500 runs ({mix_ret:.1f}% real return, {mix_std:.1f}% σ) | "
                f"{mc_surv_pct:.1f}% survival | {mc_gt_1m_pct:.1f}% finish ≥$1.0M | "
                f"Median Year-30 balance: ${mc_median:,.0f}"
            ),
        ),
        "hist_4pct_5050_wealth_cone": _build_wealth_cone_spec(
            hist_annual,
            title=f"Historical 30-Year Projection Cone at 4.0% SWR ({n_hist} Monthly Cohorts)",
            subtitle=(
                f"50/50 Stock/Treasury ({hist_keys[0]} through {hist_keys[-1]}) | "
                f"{hist_surv_pct:.1f}% survival | {hist_gt_1m_pct:.1f}% finish ≥$1.0M | "
                f"Median Year-30 balance: ${hist_median:,.0f}"
            ),
        ),
        "terminal_wealth_distribution_4pct": {
            "title": "Year-30 Ending Real Wealth Distribution ($1.0M Start, 4.0% SWR)",
            "subtitle": "Most 4.0% SWR retirements finish 30 years with more inflation-adjusted capital than Day 1",
            "data": [
                {
                    "type": "bar",
                    "name": f"Historical 50/50 ({n_hist} Cohorts)",
                    "x": bracket_labels,
                    "y": hist_shares,
                    "text": [f"{v:.1f}%" for v in hist_shares],
                    "textposition": "outside",
                    "marker": {"color": CONE_OPTIMAL_PLAN},
                    "hovertemplate": "%{x}: %{y:.1f}% of historical cohorts<extra></extra>",
                },
                {
                    "type": "bar",
                    "name": "Monte Carlo 60/40 (500 Runs)",
                    "x": bracket_labels,
                    "y": mc_shares,
                    "text": [f"{v:.1f}%" for v in mc_shares],
                    "textposition": "outside",
                    "marker": {"color": CONE_P50_MEDIAN},
                    "hovertemplate": "%{x}: %{y:.1f}% of simulated runs<extra></extra>",
                },
            ],
            "layout": dist_layout,
        },
        "hist_4pct_failure_index_overlay": {
            "title": "Real 50/50 Index Showing the Only Two 4.0% SWR Failures (1965-05 & 1965-11)",
            "subtitle": f"{n_surv} of {n_hist} historical 30-year cohorts survived; only two peak-1965 stagflation start months depleted",
            "data": _build_segmented_index_traces(date_strs, real_idx_list, set(hist_keys), failing_4_set),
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
