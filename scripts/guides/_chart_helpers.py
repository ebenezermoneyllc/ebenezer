"""
Canonical app-locked visual token helpers, shared CLI parser (`--end-date`, `--fred-api-key`),
and Plotly builders for `scripts/guides/*/generate_charts.py`.

Imports every color, opacity, and typography token strictly from `ebenezer.viz_config`
with zero raw hex literals so guide charts share the exact visual language of the live
Overview, Portfolios, and Projections dashboard tabs.
"""

from __future__ import annotations

import argparse
from datetime import date
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ebenezer.config import MAX_FAILURE_PATH_LINES
from ebenezer.finance.core import (
    extract_cone_failure_overlay,
    resolve_failure_path_line_alpha,
)
from ebenezer.finance.historical_data import set_fred_api_key
from ebenezer.viz_config import (
    ASSET_CLASS_TOKENS,
    CASH_FLOW_TOKENS,
    CHART_DEFAULTS,
    SEMANTIC_TOKENS,
    STRATEGY_SLOT_TOKENS,
    TAX_BUCKET_TOKENS,
    CONE_TOKENS,
    hex_to_rgba,
)

# ---------------------------------------------------------------------------
# 1. Wealth Cones & Plan Comparisons (exact match to Projections tab)
# ---------------------------------------------------------------------------
CONE_BAND_OUTER_FILL: str = str(CONE_TOKENS["band_outer_fill"])
CONE_BAND_OUTER_ALPHA: float = float(CONE_TOKENS["band_outer_alpha"])
CONE_BAND_OUTER_RGBA: str = hex_to_rgba(CONE_BAND_OUTER_FILL, CONE_BAND_OUTER_ALPHA)
CONE_BAND_INNER_FILL: str = str(CONE_TOKENS["band_inner_fill"])
CONE_BAND_INNER_ALPHA: float = float(CONE_TOKENS["band_inner_alpha"])
CONE_BAND_INNER_RGBA: str = hex_to_rgba(CONE_BAND_INNER_FILL, CONE_BAND_INNER_ALPHA)
CONE_P90_LINE: str = str(CONE_TOKENS["p90_line"])
CONE_P50_MEDIAN: str = str(CONE_TOKENS["p50_median"])
CONE_P10_LINE: str = str(CONE_TOKENS["p10_line"])
CONE_OPTIMAL_PLAN: str = str(CONE_TOKENS["optimal_plan"])
CONE_NAIVE_PLAN: str = str(CONE_TOKENS["naive_plan"])
CONE_WHAT_IF: str = str(CONE_TOKENS["what_if_line"])
CONE_SHOCK_MEDIAN: str = str(CONE_TOKENS["shock_median"])
CONE_SHOCK_P10: str = str(CONE_TOKENS["shock_p10"])
CONE_FAILURE_BAND_FILL: str = str(CONE_TOKENS["failure_band_fill"])
CONE_FAILURE_BAND_ALPHA: float = float(CONE_TOKENS["failure_band_alpha"])
CONE_FAILURE_BAND_RGBA: str = hex_to_rgba(CONE_FAILURE_BAND_FILL, CONE_FAILURE_BAND_ALPHA)
CONE_FAILURE_PATH_LINE: str = str(CONE_TOKENS["failure_path_line"])
CONE_SURVIVAL_FLOOR: str = str(CONE_TOKENS["survival_floor_line"])
CONE_TARGET_FI: str = str(CONE_TOKENS["target_fi_line"])
CONE_ANNOTATION: str = str(CONE_TOKENS["annotation_color"])
CONE_HIST_BAR: str = str(CONE_TOKENS["hist_bar_fill"])
CONE_HIST_FAIL: str = str(CONE_TOKENS["hist_not_reached_fill"])

# ---------------------------------------------------------------------------
# 2. Tax Buckets (exact match to Overview & Projections tax-bucket donuts/bars)
# ---------------------------------------------------------------------------
BUCKET_TRADITIONAL: str = TAX_BUCKET_TOKENS["traditional"]
BUCKET_ROTH: str = TAX_BUCKET_TOKENS["roth_hsa"]
BUCKET_TAXABLE: str = TAX_BUCKET_TOKENS["taxable"]

# ---------------------------------------------------------------------------
# 3. Pure Asset Classes (exact match to Overview Asset Allocation donut)
# ---------------------------------------------------------------------------
ASSET_STOCK: str = ASSET_CLASS_TOKENS["stock"]
ASSET_BOND: str = ASSET_CLASS_TOKENS["bond"]
ASSET_CASH: str = ASSET_CLASS_TOKENS["cash"]
ASSET_OTHER: str = ASSET_CLASS_TOKENS["other"]

# ---------------------------------------------------------------------------
# 4. Multi-Strategy Comparisons (exact match to Portfolios tab slot_1..slot_5)
# ---------------------------------------------------------------------------
STRATEGY_BENCHMARK_BALANCED: str = STRATEGY_SLOT_TOKENS["slot_1"]  # Classic 60/40, 50/50 Passive, SMA
STRATEGY_TREND_MMA: str = STRATEGY_SLOT_TOKENS["slot_2"]           # Multi-Moving Average (MMA)
STRATEGY_ALT_MODERATE: str = STRATEGY_SLOT_TOKENS["slot_3"]        # 50/200-Day MA, Permanent, Dynamic 50/50
STRATEGY_ALT_VARIANT: str = STRATEGY_SLOT_TOKENS["slot_4"]         # MMA Fast, QQQ, 4th Variant
STRATEGY_BUY_AND_HOLD: str = STRATEGY_SLOT_TOKENS["slot_5"]        # S&P 500 / 100% Stock Buy & Hold baseline
STRATEGY_SLOTS: Tuple[str, ...] = (
    STRATEGY_SLOT_TOKENS["slot_1"],
    STRATEGY_SLOT_TOKENS["slot_2"],
    STRATEGY_SLOT_TOKENS["slot_3"],
    STRATEGY_SLOT_TOKENS["slot_4"],
    STRATEGY_SLOT_TOKENS["slot_5"],
)

# ---------------------------------------------------------------------------
# 5. Cash Flow, Taxes & Healthcare (exact match to Overview & Projections Sankey)
# ---------------------------------------------------------------------------
FLOW_TAXES: str = CASH_FLOW_TOKENS["taxes_paid"]
FLOW_HEALTHCARE: str = CASH_FLOW_TOKENS["health_cost"]
FLOW_ROTH_CONVERSION: str = CASH_FLOW_TOKENS["roth_conversion"]
FLOW_SOCIAL_SECURITY: str = CASH_FLOW_TOKENS["social_security"]
FLOW_CONTRIBUTIONS: str = CASH_FLOW_TOKENS["ongoing_additions"]
FLOW_NET_GROWTH: str = CASH_FLOW_TOKENS["net_savings"]

# ---------------------------------------------------------------------------
# 6. Discrete Outcomes, Chrome & Typography
# ---------------------------------------------------------------------------
STATUS_PASS: str = CONE_HIST_BAR
STATUS_PASS_STRONG: str = SEMANTIC_TOKENS["green"]
STATUS_FAIL: str = CONE_HIST_FAIL
STATUS_WARN: str = CONE_P10_LINE
STATUS_NEUTRAL: str = str(CONE_TOKENS["zero_line_color"])

COLOR_TEXT_MAIN: str = SEMANTIC_TOKENS["text_main"]
COLOR_ZERO_LINE: str = str(CONE_TOKENS["zero_line_color"])
COLOR_GRID: str = str(CONE_TOKENS["grid_color"])
COLOR_GRID_SUBTLE: str = str(CONE_TOKENS["grid_subtle"])
COLOR_BORDER_STRONG: str = SEMANTIC_TOKENS["border_strong"]
COLOR_SURFACE: str = SEMANTIC_TOKENS["surface"]
COLOR_SURFACE_MUTED: str = SEMANTIC_TOKENS["surface_muted"]
PAPER_BG_TRANSPARENT: str = str(CONE_TOKENS["paper_bgcolor"])
PLOT_BG_TRANSPARENT: str = str(CONE_TOKENS["plot_bgcolor"])
FONT_FAMILY: str = str(CHART_DEFAULTS["font_family"])

SURVIVAL_HEATMAP_COLORSCALE: List[List[Any]] = [
    [0.0, CONE_HIST_FAIL],
    [0.55, CONE_P10_LINE],
    [0.85, SEMANTIC_TOKENS["green_border"]],
    [0.95, CONE_HIST_BAR],
    [1.0, CASH_FLOW_TOKENS["net_savings"]],
]

CORRELATION_HEATMAP_COLORSCALE: List[List[Any]] = [
    [0.0, CONE_P50_MEDIAN],
    [0.25, SEMANTIC_TOKENS["accent_border"]],
    [0.5, COLOR_SURFACE],
    [0.75, SEMANTIC_TOKENS["red_border"]],
    [1.0, CONE_HIST_FAIL],
]

_DUAL_CONE_ROLE_COLORS: Dict[str, str] = {
    "primary": CONE_P50_MEDIAN,
    "optimal": CONE_OPTIMAL_PLAN,
    "naive": CONE_NAIVE_PLAN,
    "stress": CONE_SHOCK_MEDIAN,
    "what_if": CONE_WHAT_IF,
    "warn": CONE_P10_LINE,
}

_HEX_6_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_HEX_3_RE = re.compile(r"^#[0-9a-fA-F]{3}$")
_RGBA_RE = re.compile(
    r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*[\d.]+)?\s*\)$"
)


def round_list(values: Iterable[Any], digits: int = 2) -> List[float]:
    """Rounds an iterable of numeric values to native Python floats."""
    return [round(float(v), digits) for v in values]


def parse_guide_cli_args(
    description: str,
    argv: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Parses optional `--end-date YYYY-MM-DD` and `--fred-api-key` CLI arguments for guide chart generators."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional inclusive evaluation cutoff date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--fred-api-key",
        type=str,
        default=None,
        help="FRED API key for api.stlouisfed.org series downloads when refreshing guide charts online (https://fredaccount.stlouisfed.org/apikeys).",
    )
    args = parser.parse_args(argv)
    clean_fred_key: Optional[str] = None
    if args.fred_api_key is not None:
        clean_fred_key = str(args.fred_api_key).strip()
        if not clean_fred_key:
            raise ValueError("--fred-api-key cannot be empty.")

    resolved_end_date: Optional[str] = None
    if args.end_date is not None:
        clean_end = str(args.end_date).strip()
        if clean_end:
            try:
                resolved_end_date = date.fromisoformat(clean_end).isoformat()
            except ValueError as exc:
                raise ValueError(
                    f"Invalid --end-date {args.end_date!r}; expected YYYY-MM-DD."
                ) from exc

    if clean_fred_key is not None:
        set_fred_api_key(clean_fred_key)
    return resolved_end_date


def build_wealth_cone_traces(
    x: Sequence[Any],
    p10: Sequence[Any],
    p25: Sequence[Any],
    p50: Sequence[Any],
    p75: Sequence[Any],
    p90: Sequence[Any],
    *,
    median_name: str = "Median Balance (50th)",
    outer_band_name: str = "10th–90th Percentile Band",
    inner_band_name: str = "25th–75th Percentile Band",
    p90_name: str = "90th Percentile",
    p75_name: str = "75th Percentile",
    hover_value_fmt: str = "$%{y:,.0f}",
    digits: int = 2,
) -> List[Dict[str, Any]]:
    """
    Builds the 5 canonical Ebenezer Money traces matching the live Projections tab
    (`CONE_TOKENS`: outer `#bae6fd` @ 0.28, inner `#0e7490` @ 0.46,
    P90 `#379a8b`, P50 `#006ba2`, P10 `#d97706`).
    """
    x_list = list(x)
    return [
        {
            "type": "scatter",
            "mode": "lines",
            "name": p90_name,
            "x": x_list,
            "y": round_list(p90, digits),
            "line": {"width": 1.0, "color": CONE_P90_LINE, "dash": "dot"},
            "showlegend": False,
            "hovertemplate": f"90th Pct: {hover_value_fmt}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": outer_band_name,
            "x": x_list,
            "y": round_list(p10, digits),
            "fill": "tonexty",
            "fillcolor": CONE_BAND_OUTER_RGBA,
            "line": {"width": 1.0, "color": CONE_P10_LINE, "dash": "dot"},
            "hovertemplate": f"10th Pct: {hover_value_fmt}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": p75_name,
            "x": x_list,
            "y": round_list(p75, digits),
            "line": {"width": 0.0, "color": CONE_BAND_INNER_FILL},
            "showlegend": False,
            "hovertemplate": f"75th Pct: {hover_value_fmt}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": inner_band_name,
            "x": x_list,
            "y": round_list(p25, digits),
            "fill": "tonexty",
            "fillcolor": CONE_BAND_INNER_RGBA,
            "line": {"width": 0.0, "color": CONE_BAND_INNER_FILL},
            "hovertemplate": f"25th Pct: {hover_value_fmt}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": median_name,
            "x": x_list,
            "y": round_list(p50, digits),
            "line": {"width": float(CHART_DEFAULTS["median_line_width"]), "color": CONE_P50_MEDIAN},
            "hovertemplate": f"Median: {hover_value_fmt}<extra></extra>",
        },
    ]


def build_wealth_cone_failure_traces(
    x: Sequence[Any],
    trajectories: Optional[np.ndarray] = None,
    *,
    is_log: bool = True,
    drop_y: float = 100.0,
    max_lines: int = MAX_FAILURE_PATH_LINES,
    total_runs_label: Optional[int] = None,
    failure_count: int = 0,
    failure_min: Optional[Sequence[float]] = None,
    failure_max: Optional[Sequence[float]] = None,
    failure_paths: Optional[Sequence[Sequence[float]]] = None,
    digits: int = 2,
) -> List[Dict[str, Any]]:
    """
    Builds the conditional shaded red failure envelope (`failure_count >= 2`) and
    `None`-gapped darker-red depleted path hairlines (`failure_count >= 1`) to prepend
    underneath single-portfolio retirement withdrawal cones. Returns `[]` when `0` paths deplete.
    """
    x_list = list(x)
    n_steps = len(x_list)
    if n_steps < 2:
        return []

    if trajectories is not None:
        mat = np.asarray(trajectories, dtype=float)
        if mat.ndim != 2 or mat.shape[1] != n_steps:
            raise ValueError(
                f"trajectories shape {mat.shape} must be 2D with n_steps == len(x) ({n_steps})."
            )
        f_cnt, tot_runs, f_min, f_max, f_paths = extract_cone_failure_overlay(
            mat,
            max_lines=max_lines,
            digits=digits,
        )
    else:
        f_cnt = int(failure_count)
        tot_runs = int(total_runs_label) if total_runs_label is not None else f_cnt
        f_min = [round(float(v), digits) for v in failure_min] if failure_min is not None else None
        f_max = [round(float(v), digits) for v in failure_max] if failure_max is not None else None
        f_paths = (
            [[round(float(v), digits) for v in row] for row in failure_paths]
            if failure_paths is not None
            else None
        )

    if f_cnt <= 0 or not f_paths:
        return []

    eff_total = max(f_cnt, int(total_runs_label) if total_runs_label is not None else int(tot_runs))
    shown_cnt = len(f_paths)
    drop_val = round(float(drop_y), digits) if is_log else 0.0
    if is_log and drop_val <= 0.0:
        raise ValueError(f"drop_y must be strictly positive in log mode; got {drop_y!r}.")

    traces: List[Dict[str, Any]] = []
    if f_cnt >= 2 and f_min is not None and f_max is not None and len(f_min) == n_steps and len(f_max) == n_steps:
        last_pos_idx = 0
        for idx, v_max in enumerate(f_max):
            if float(v_max) > 0.0:
                last_pos_idx = idx
        end_idx = min(n_steps - 1, last_pos_idx + 1)
        x_band = x_list[: end_idx + 1]
        y_upper = [round(float(v), digits) if float(v) > 0.0 else drop_val for v in f_max[: end_idx + 1]]
        y_lower = [round(float(v), digits) if float(v) > 0.0 else drop_val for v in f_min[: end_idx + 1]]
        transparent_line = {"width": 0.0, "color": PAPER_BG_TRANSPARENT}
        traces.extend(
            [
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Depleted Path Envelope Upper",
                    "x": x_band,
                    "y": y_upper,
                    "line": transparent_line,
                    "legendgroup": "depleted_paths",
                    "showlegend": False,
                    "hoverinfo": "skip",
                },
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Depleted Path Envelope",
                    "x": x_band,
                    "y": y_lower,
                    "fill": "tonexty",
                    "fillcolor": CONE_FAILURE_BAND_RGBA,
                    "line": transparent_line,
                    "legendgroup": "depleted_paths",
                    "showlegend": False,
                    "hoverinfo": "skip",
                },
            ]
        )

    gx: List[Any] = []
    gy: List[Optional[float]] = []
    for p_idx, row in enumerate(f_paths):
        if len(row) != n_steps:
            raise ValueError(f"failure_paths[{p_idx}] length ({len(row)}) must match len(x) ({n_steps}).")
        for idx, raw_v in enumerate(row):
            val = float(raw_v)
            if val > 0.0:
                gx.append(x_list[idx])
                gy.append(round(val, digits))
            else:
                gx.append(x_list[idx])
                gy.append(drop_val)
                break
        if p_idx < shown_cnt - 1:
            gx.append(None)
            gy.append(None)

    line_alpha = resolve_failure_path_line_alpha(f_cnt, max_lines=max_lines)
    count_label = f"{f_cnt:,} of {eff_total:,}"
    trace_name = (
        f"Depleted Paths ({count_label}; {shown_cnt} shown)"
        if shown_cnt < f_cnt
        else f"Depleted Paths ({count_label})"
    )
    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": trace_name,
            "x": gx,
            "y": gy,
            "connectgaps": False,
            "legendgroup": "depleted_paths",
            "line": {"color": hex_to_rgba(CONE_FAILURE_PATH_LINE, line_alpha), "width": 1.15},
            "hoverinfo": "skip",
        }
    )
    return traces


def build_dual_cone_traces(
    x: Sequence[Any],
    lower: Sequence[Any],
    upper: Sequence[Any],
    median: Sequence[Any],
    *,
    role: str,
    upper_name: str,
    band_name: str,
    median_name: str,
    fill_alpha: float = 0.16,
    median_width: float = 2.8,
    median_dash: Optional[str] = None,
    hover_value_fmt: str = "$%{y:,.0f}",
    digits: int = 2,
) -> List[Dict[str, Any]]:
    """
    Builds a 3-trace band + median overlay for side-by-side dual-cone comparisons
    using semantic `CONE_TOKENS` roles (`primary`, `optimal`, `naive`, `stress`, `what_if`, `warn`).
    """
    if role not in _DUAL_CONE_ROLE_COLORS:
        raise ValueError(
            f"Unsupported dual-cone role {role!r}; expected one of {sorted(_DUAL_CONE_ROLE_COLORS)}."
        )
    color = _DUAL_CONE_ROLE_COLORS[role]
    x_list = list(x)
    med_line: Dict[str, Any] = {"width": float(median_width), "color": color}
    if median_dash:
        med_line["dash"] = median_dash
    return [
        {
            "type": "scatter",
            "mode": "lines",
            "name": upper_name,
            "x": x_list,
            "y": round_list(upper, digits),
            "line": {"width": 0.0, "color": color},
            "showlegend": False,
            "hovertemplate": f"{upper_name}: {hover_value_fmt}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": band_name,
            "x": x_list,
            "y": round_list(lower, digits),
            "fill": "tonexty",
            "fillcolor": hex_to_rgba(color, fill_alpha),
            "line": {"width": 0.0, "color": color},
            "hovertemplate": f"{band_name}: {hover_value_fmt}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": median_name,
            "x": x_list,
            "y": round_list(median, digits),
            "line": med_line,
            "hovertemplate": f"{median_name}: {hover_value_fmt}<extra></extra>",
        },
    ]


def collect_viz_config_allowed_colors() -> Tuple[Set[str], Set[Tuple[int, int, int]]]:
    """Returns canonical lowercase `#rrggbb` hexes and `(r, g, b)` tuples defined in `ebenezer.viz_config`."""
    allowed_hex: Set[str] = set()
    for token_map in (
        SEMANTIC_TOKENS,
        TAX_BUCKET_TOKENS,
        ASSET_CLASS_TOKENS,
        STRATEGY_SLOT_TOKENS,
        CASH_FLOW_TOKENS,
        CONE_TOKENS,
    ):
        for val in token_map.values():
            if not isinstance(val, str):
                continue
            clean = val.strip()
            if _HEX_6_RE.match(clean):
                allowed_hex.add(clean.lower())
            elif _HEX_3_RE.match(clean):
                expanded = "#" + "".join(ch * 2 for ch in clean[1:])
                allowed_hex.add(expanded.lower())
    allowed_rgb: Set[Tuple[int, int, int]] = {
        (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))
        for h in allowed_hex
    }
    allowed_rgb.add((0, 0, 0))  # Transparent / shadow rgba(0, 0, 0, a)
    return allowed_hex, allowed_rgb


def find_non_viz_config_colors(
    payload: Any,
    path_prefix: str = "charts",
) -> List[Tuple[str, str]]:
    """Recursively scans a Plotly `charts.json` payload and returns `(path, color)` for any off-palette color."""
    allowed_hex, allowed_rgb = collect_viz_config_allowed_colors()
    violations: List[Tuple[str, str]] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, str):
            clean = node.strip()
            if _HEX_6_RE.match(clean):
                if clean.lower() not in allowed_hex:
                    violations.append((path, clean))
            elif _HEX_3_RE.match(clean):
                expanded = "#" + "".join(ch * 2 for ch in clean[1:])
                if expanded.lower() not in allowed_hex:
                    violations.append((path, clean))
            else:
                m = _RGBA_RE.match(clean)
                if m is not None:
                    rgb = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                    if rgb not in allowed_rgb:
                        violations.append((path, clean))
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, dict):
            for key, val in node.items():
                _walk(val, f"{path}.{key}")

    _walk(payload, path_prefix)
    return violations


def base_layout(
    xaxis: Union[str, Dict[str, Any]],
    yaxis: Dict[str, Any],
    hovermode: str = "x unified",
    height: int = 380,
    *,
    margin: Dict[str, int] | None = None,
) -> Dict[str, Any]:
    """Builds a canonical transparent Plotly layout dict backed by `ebenezer.viz_config` tokens."""
    xaxis_dict: Dict[str, Any] = (
        {"title": xaxis, "gridcolor": COLOR_GRID, "zeroline": False}
        if isinstance(xaxis, str)
        else {"gridcolor": COLOR_GRID, "zeroline": False, **xaxis}
    )
    yaxis_dict: Dict[str, Any] = {"gridcolor": COLOR_GRID, "zeroline": False, **yaxis}
    return {
        "height": height,
        "paper_bgcolor": PAPER_BG_TRANSPARENT,
        "plot_bgcolor": PLOT_BG_TRANSPARENT,
        "hovermode": hovermode,
        "margin": dict(margin) if margin is not None else {"l": 68, "r": 24, "t": 36, "b": 54},
        "font": {
            "family": FONT_FAMILY,
            "color": COLOR_TEXT_MAIN,
            "size": 12,
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": int(CHART_DEFAULTS["legend_font_size_desktop"])},
        },
        "xaxis": xaxis_dict,
        "yaxis": yaxis_dict,
    }


__all__ = [
    "ASSET_BOND",
    "ASSET_CASH",
    "ASSET_OTHER",
    "ASSET_STOCK",
    "BUCKET_ROTH",
    "BUCKET_TAXABLE",
    "BUCKET_TRADITIONAL",
    "COLOR_BORDER_STRONG",
    "COLOR_GRID",
    "COLOR_GRID_SUBTLE",
    "COLOR_SURFACE",
    "COLOR_SURFACE_MUTED",
    "COLOR_TEXT_MAIN",
    "COLOR_ZERO_LINE",
    "CONE_ANNOTATION",
    "CONE_BAND_INNER_ALPHA",
    "CONE_BAND_INNER_FILL",
    "CONE_BAND_INNER_RGBA",
    "CONE_BAND_OUTER_ALPHA",
    "CONE_BAND_OUTER_FILL",
    "CONE_BAND_OUTER_RGBA",
    "CONE_FAILURE_BAND_ALPHA",
    "CONE_FAILURE_BAND_FILL",
    "CONE_FAILURE_BAND_RGBA",
    "CONE_FAILURE_PATH_LINE",
    "CONE_HIST_BAR",
    "CONE_HIST_FAIL",
    "CONE_NAIVE_PLAN",
    "CONE_OPTIMAL_PLAN",
    "CONE_P10_LINE",
    "CONE_P50_MEDIAN",
    "CONE_P90_LINE",
    "CONE_SHOCK_MEDIAN",
    "CONE_SHOCK_P10",
    "CONE_SURVIVAL_FLOOR",
    "CONE_TARGET_FI",
    "CONE_WHAT_IF",
    "CORRELATION_HEATMAP_COLORSCALE",
    "FLOW_CONTRIBUTIONS",
    "FLOW_HEALTHCARE",
    "FLOW_NET_GROWTH",
    "FLOW_ROTH_CONVERSION",
    "FLOW_SOCIAL_SECURITY",
    "FLOW_TAXES",
    "FONT_FAMILY",
    "PAPER_BG_TRANSPARENT",
    "PLOT_BG_TRANSPARENT",
    "STATUS_FAIL",
    "STATUS_NEUTRAL",
    "STATUS_PASS",
    "STATUS_PASS_STRONG",
    "STATUS_WARN",
    "STRATEGY_ALT_MODERATE",
    "STRATEGY_ALT_VARIANT",
    "STRATEGY_BENCHMARK_BALANCED",
    "STRATEGY_BUY_AND_HOLD",
    "STRATEGY_SLOTS",
    "STRATEGY_TREND_MMA",
    "SURVIVAL_HEATMAP_COLORSCALE",
    "base_layout",
    "build_dual_cone_traces",
    "build_wealth_cone_failure_traces",
    "build_wealth_cone_traces",
    "collect_viz_config_allowed_colors",
    "find_non_viz_config_colors",
    "hex_to_rgba",
    "parse_guide_cli_args",
    "round_list",
]
