"""
Standalone Plotly JSON chart producer for the `understanding-safe-withdrawal-rate` guide.

Computes 30-year Monte Carlo survival heatmaps (4.0% vs. 6.0% SWR), post-1953 empirical
asset-class return/volatility benchmarks, and logarithmic wealth cones for Mixed 60/40
and 100% S&P 500 equity allocations using `ebenezer.finance.*`.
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
    CONE_ANNOTATION,
    CONE_P10_LINE,
    SURVIVAL_HEATMAP_COLORSCALE,
    base_layout,
    build_wealth_cone_failure_traces,
    build_wealth_cone_traces,
    parse_guide_cli_args,
)
from ebenezer.config import SURVIVAL_FLOOR_DOLLARS
from ebenezer.finance.core import calculate_bond_returns
from ebenezer.finance.decumulation_sweeps import (
    run_heatmap_sweep,
    run_mc_decumulation_sweep,
)
from ebenezer.finance.historical_data import (
    get_asset_class_annotations,
    load_historical_swr_dataset,
)
from ebenezer.guides_loader import load_guide_metadata_and_markdown, validate_guide_dict

SLUG: str = "understanding-safe-withdrawal-rate"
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
        50000000.0,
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


def _resolve_annotations(
    end_date: Optional[str],
) -> Tuple[Dict[str, Tuple[float, float, int, str]], int]:
    df_monthly, _ = load_historical_swr_dataset(use_monthly_dividends=True)
    if end_date is None:
        return get_asset_class_annotations(), int(df_monthly["date"].dt.year.max())

    cutoff_iso = date.fromisoformat(str(end_date).strip()).isoformat()
    cutoff_ts = pd.Timestamp(cutoff_iso)
    month_ends = df_monthly["date"] + pd.offsets.MonthEnd(0)
    df_sub = df_monthly[month_ends <= cutoff_ts].copy()
    df_m = df_sub[df_sub["date"] >= "1953-04-01"].copy()
    if df_m.empty:
        raise ValueError(f"No post-1953 completed monthly observations on or before {cutoff_iso!r}.")

    df_m["cpi_rate"] = df_m["cpi"].pct_change().fillna(0.0)
    df_m["ret_baa_corp_duration"] = calculate_bond_returns(
        df_m["yield_baa_corp"].values,
        maturity_years=20.0,
        periods_per_year=12.0,
    )
    r_sp500 = df_m["ret_bh_factor"] / (1.0 + df_m["cpi_rate"]) - 1.0
    r_5y_treas = (1.0 + df_m["ret_treas_5y_duration"]) / (1.0 + df_m["cpi_rate"]) - 1.0
    nom_6040 = 0.60 * (df_m["ret_bh_factor"] - 1.0) + 0.40 * df_m["ret_treas_5y_duration"]
    r_6040 = (1.0 + nom_6040) / (1.0 + df_m["cpi_rate"]) - 1.0
    r_aaa = (1.0 + df_m["ret_aaa_corp_duration"]) / (1.0 + df_m["cpi_rate"]) - 1.0
    r_baa = (1.0 + df_m["ret_baa_corp_duration"]) / (1.0 + df_m["cpi_rate"]) - 1.0

    def _calc_stats(series: pd.Series) -> Tuple[float, float]:
        mean_ann = ((1.0 + series).prod() ** (12.0 / len(series)) - 1.0) * 100.0
        stdev_ann = series.std() * np.sqrt(12.0) * 100.0
        return round(float(mean_ann), 1), round(float(stdev_ann), 1)

    sp500_ret, sp500_std = _calc_stats(r_sp500)
    treas5y_ret, treas5y_std = _calc_stats(r_5y_treas)
    mix6040_ret, mix6040_std = _calc_stats(r_6040)
    aaa_ret, aaa_std = _calc_stats(r_aaa)
    baa_ret, baa_std = _calc_stats(r_baa)

    sliced_annotations: Dict[str, Tuple[float, float, int, str]] = {
        "S&P500": (sp500_ret, sp500_std, 9, "circle,pad=0.3"),
        "5YR U.S. Trs": (treas5y_ret, treas5y_std, 7, "round,pad=0.3"),
        "bond - HQ": (aaa_ret, aaa_std, 7, "round,pad=0.3"),
        "bond - IG": (baa_ret, baa_std, 9, "round,pad=0.3"),
        "Mixed (60/40)": (mix6040_ret, mix6040_std, 9, "round,pad=0.3"),
    }
    return sliced_annotations, int(df_m["date"].dt.year.max())


def _build_heatmap_spec(
    df_hm: pd.DataFrame,
    title: str,
    subtitle: str,
    *,
    annotations: Optional[Dict[str, Any]] = None,
    end_year: int = 2026,
) -> Dict[str, Any]:
    piv = df_hm.pivot(index="stdev", columns="return", values="success_rate")
    x_vals = [round(float(v), 2) for v in piv.columns.tolist()]
    y_vals = [round(float(v), 2) for v in piv.index.tolist()]
    z_vals = [[round(float(cell), 1) for cell in row] for row in piv.values.tolist()]

    traces: List[Dict[str, Any]] = [
        {
            "type": "heatmap",
            "name": "30-Year Survival Rate",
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
                "30-Year Survival: %{z:.1f}%<extra></extra>"
            ),
        }
    ]

    if annotations:
        label_map = {
            "5YR U.S. Trs": "5-Yr U.S. Treasuries",
            "bond - HQ": "AAA Corp Bonds",
            "bond - IG": "BAA Corp Bonds",
            "Mixed (60/40)": "Mixed 60/40",
            "S&P500": "S&P 500 (100% Stocks)",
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

        traces.append(
            {
                "type": "scatter",
                "mode": "markers+text",
                "name": f"Historical Asset Classes (1953–{end_year})",
                "x": xs,
                "y": ys,
                "text": labels,
                "textposition": "top center",
                "textfont": {"color": COLOR_TEXT_MAIN, "size": 11},
                "marker": {
                    "size": 11,
                    "color": COLOR_SURFACE,
                    "line": {"color": COLOR_TEXT_MAIN, "width": 2.2},
                },
                "hovertemplate": "%{text}<extra></extra>",
            }
        )

    layout = base_layout(
        xaxis={
            "title": "Expected Annual Real Return (%)",
            "ticksuffix": "%",
            "gridcolor": COLOR_GRID_SUBTLE,
        },
        yaxis={
            "title": "Annual Return Volatility σ (%)",
            "ticksuffix": "%",
            "gridcolor": COLOR_GRID_SUBTLE,
        },
        hovermode="closest",
        margin={"l": 64, "r": 32, "t": 28, "b": 52},
    )
    return {
        "title": title,
        "subtitle": subtitle,
        "data": traces,
        "layout": layout,
    }


def _build_mc_wealth_cone_spec(
    trajectories: np.ndarray,
    title: str,
    subtitle: str,
) -> Dict[str, Any]:
    n_years = trajectories.shape[1] - 1
    years = list(range(0, n_years + 1))
    pcts = np.percentile(trajectories, [10, 25, 50, 75, 90], axis=0)
    p5_arr = np.percentile(trajectories, 5, axis=0)
    has_depleted = bool(np.any(trajectories[:, -1] <= 0.0))

    floor_dollars = float(SURVIVAL_FLOOR_DOLLARS)
    drop_y = floor_dollars * 0.1

    failure_traces = build_wealth_cone_failure_traces(
        years,
        trajectories,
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

    hover_specs = [
        (0, pcts[4], "90th"),
        (1, pcts[0], "10th"),
        (2, pcts[3], "75th"),
        (3, pcts[1], "25th"),
        (4, pcts[2], "Median"),
    ]
    for tr_idx, raw_arr, pct_lbl in hover_specs:
        cone_traces[tr_idx]["customdata"] = _to_hover_labels(raw_arr)
        cone_traces[tr_idx]["hovertemplate"] = f"Year %{{x}} ({pct_lbl}): %{{customdata}}<extra></extra>"

    traces: List[Dict[str, Any]] = [*failure_traces, *cone_traces]
    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "5th Percentile Stress Path",
            "x": years,
            "y": _to_log_line_y(p5_arr, drop_y),
            "connectgaps": False,
            "customdata": _to_hover_labels(p5_arr),
            "line": {"color": CONE_P10_LINE, "width": 1.8, "dash": "dash"},
            "hovertemplate": "Year %{x} (5th): %{customdata}<extra></extra>",
        }
    )
    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Starting Principal ($1.0M)",
            "x": [0, n_years],
            "y": [1000000.0, 1000000.0],
            "line": {"color": CONE_ANNOTATION, "width": 1.3, "dash": "dot"},
            "hovertemplate": "Starting Principal: $1,000,000<extra></extra>",
        }
    )

    pos_candidates = np.concatenate([pcts[0][pcts[0] > 0.0], p5_arr[p5_arr > 0.0]])
    min_positive = float(np.min(pos_candidates)) if pos_candidates.size > 0 else floor_dollars
    max_positive = float(np.max(pcts[4]))

    layout = base_layout(
        xaxis={"title": "Years in Retirement", "gridcolor": COLOR_GRID_SUBTLE},
        yaxis=_build_log_currency_axis(
            min_positive,
            max_positive,
            "Real Portfolio Balance ($, Log Scale)",
            has_depleted=has_depleted,
        ),
        hovermode="x unified",
        margin={"l": 72, "r": 24, "t": 36, "b": 52},
    )
    return {
        "title": title,
        "subtitle": subtitle,
        "data": traces,
        "layout": layout,
    }


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds all standalone Plotly chart specs for `understanding-safe-withdrawal-rate`."""
    annotations, end_year = _resolve_annotations(end_date)
    sp500_ret, sp500_std = float(annotations["S&P500"][0]), float(annotations["S&P500"][1])
    mix6040_ret, mix6040_std = float(annotations["Mixed (60/40)"][0]), float(annotations["Mixed (60/40)"][1])

    real_return_range = np.linspace(1.0, 9.0, 17, endpoint=True)
    stdev_range = np.linspace(1.0, 20.0, 20, endpoint=True)

    df_40 = run_heatmap_sweep(
        swr_rate=0.040,
        real_return_range=real_return_range,
        stdev_range=stdev_range,
        retirement_years=30,
        num_simulations=500,
        seed=0,
    )
    df_60 = run_heatmap_sweep(
        swr_rate=0.060,
        real_return_range=real_return_range,
        stdev_range=stdev_range,
        retirement_years=30,
        num_simulations=500,
        seed=0,
    )

    trajs_mix, finals_mix = run_mc_decumulation_sweep(
        swr_annual_pct=4.0,
        retirement_years=30,
        mean_return_pct=mix6040_ret,
        stdev_return_pct=mix6040_std,
        runs=500,
        initial_balance=1_000_000.0,
        seed=42,
    )
    mix_failures = int(np.sum(finals_mix <= 0.0))
    mix_surv_pct = 100.0 * (500 - mix_failures) / 500.0
    mix_median = float(np.median(finals_mix))

    trajs_stock, finals_stock = run_mc_decumulation_sweep(
        swr_annual_pct=4.0,
        retirement_years=30,
        mean_return_pct=sp500_ret,
        stdev_return_pct=sp500_std,
        runs=500,
        initial_balance=1_000_000.0,
        seed=42,
    )
    stock_failures = int(np.sum(finals_stock <= 0.0))
    stock_surv_pct = 100.0 * (500 - stock_failures) / 500.0
    stock_median = float(np.median(finals_stock))

    return {
        "swr_4pct_heatmap": _build_heatmap_spec(
            df_40,
            title="4.0% SWR 30-Year Monte Carlo Survival Rate Map",
            subtitle="500 simulated 30-year retirements per return/volatility coordinate ($40,000/yr real spending per $1.0M)",
            annotations=None,
            end_year=end_year,
        ),
        "swr_6pct_heatmap": _build_heatmap_spec(
            df_60,
            title="6.0% SWR 30-Year Monte Carlo Survival Rate Map",
            subtitle="Raising spending to $60,000/yr per $1.0M compresses the ≥95% survival zone to low-volatility high-return cells",
            annotations=None,
            end_year=end_year,
        ),
        "swr_4pct_asset_benchmarks": _build_heatmap_spec(
            df_40,
            title="4.0% SWR Survival Map with Historical Asset Class Coordinates",
            subtitle="Post-1953 annualized real returns and annual volatility (σ) overlaid onto the 4.0% SWR 30-year grid",
            annotations=annotations,
            end_year=end_year,
        ),
        "mixed_6040_wealth_cone": _build_mc_wealth_cone_spec(
            trajs_mix,
            title="Mixed 60/40 Portfolio: 30-Year Withdrawal Projection Cone at 4.0% SWR",
            subtitle=(
                f"{mix6040_ret:.1f}% real return, {mix6040_std:.1f}% σ | "
                f"{mix_surv_pct:.1f}% survival ({mix_failures}/500 depleted) | "
                f"Median Year-30 real balance: ${mix_median:,.0f}"
            ),
        ),
        "stock_100_wealth_cone": _build_mc_wealth_cone_spec(
            trajs_stock,
            title="100% S&P 500 Stocks: 30-Year Withdrawal Projection Cone at 4.0% SWR",
            subtitle=(
                f"{sp500_ret:.1f}% real return, {sp500_std:.1f}% σ | "
                f"{stock_surv_pct:.1f}% survival ({stock_failures}/500 depleted) | "
                f"Median Year-30 real balance: ${stock_median:,.0f}"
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
