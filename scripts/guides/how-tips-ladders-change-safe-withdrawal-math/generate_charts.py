"""
Standalone Plotly chart generator for the Ebenezer Money guide:
"How TIPS Ladders Change Safe Withdrawal Math".

Computes historical TIPS real-yield percentiles, breakeven inflation decomposition,
and closed-form held-to-maturity ladder safe withdrawal rates strictly from in-memory
FRED series in `ebenezer.finance.historical_data` and `ebenezer.finance.*`.
"""

from __future__ import annotations

from datetime import date
import functools
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (  # noqa: E402
    ASSET_BOND,
    ASSET_STOCK,
    CONE_ANNOTATION,
    CONE_P10_LINE,
    CONE_P90_LINE,
    CONE_TARGET_FI,
    STATUS_NEUTRAL,
    STRATEGY_ALT_VARIANT,
    base_layout,
    find_non_viz_config_colors,
    hex_to_rgba,
    parse_guide_cli_args,
)
from ebenezer.finance.core import (  # noqa: E402
    calculate_curve_ladder_swr,
    calculate_deterministic_terminal_wealth,
    calculate_guaranteed_swr,
)
from ebenezer.finance.decumulation_cone_engine import calculate_zero_vol_breakeven_cagr  # noqa: E402
from ebenezer.finance.historical_data import load_fred_public_data  # noqa: E402

SLUG: str = "how-tips-ladders-change-safe-withdrawal-math"
OUTPUT_PATH: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"

INITIAL_BALANCE: float = 1_000_000.0
ANNUAL_SPEND_4PCT: float = 40_000.0
ZIRP_START: str = "2010-08-10"
ZIRP_END: str = "2022-04-29"


def _normalize_optional_end_date(end_date: Optional[str]) -> Optional[str]:
    if end_date is None:
        return None
    clean = str(end_date).strip()
    if not clean:
        return None
    try:
        return date.fromisoformat(clean).isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid end_date {end_date!r}; expected YYYY-MM-DD.") from exc


def _compact_daily_series(
    df: pd.DataFrame,
    date_col: str = "date",
    val_col: str = "value",
    stride: int = 5,
    extra_extrema_cols: Iterable[str] = (),
) -> Tuple[List[str], List[float]]:
    """
    Produces a compact display trace from a full-resolution daily series while
    preserving the exact start date, end date, all-time minimum, and all-time maximum
    across `val_col` and any `extra_extrema_cols`.
    """
    cols = [date_col, val_col, *[c for c in extra_extrema_cols if c != val_col]]
    clean = df[cols].dropna().sort_values(date_col).reset_index(drop=True)
    if clean.empty:
        raise ValueError(f"Cannot compact empty series for column {val_col!r}.")

    n = len(clean)
    keep_idx = set(range(0, n, max(1, stride)))
    keep_idx.update({0, n - 1})
    for col in (val_col, *extra_extrema_cols):
        keep_idx.add(int(clean[col].idxmin()))
        keep_idx.add(int(clean[col].idxmax()))

    # Preserve 2008 GFC spike and 2020-2022 trough extrema explicitly
    for start_s, end_s in (("2008-09-01", "2008-12-31"), ("2020-01-01", "2022-06-30")):
        sub = clean[(clean[date_col] >= start_s) & (clean[date_col] <= end_s)]
        if not sub.empty:
            for col in (val_col, *extra_extrema_cols):
                keep_idx.add(int(sub[col].idxmin()))
                keep_idx.add(int(sub[col].idxmax()))

    ordered = sorted(keep_idx)
    dates_out = [pd.Timestamp(clean.loc[i, date_col]).strftime("%Y-%m-%d") for i in ordered]
    vals_out = [round(float(clean.loc[i, val_col]), 3) for i in ordered]
    return dates_out, vals_out


@functools.lru_cache(maxsize=8)
def compute_tips_metrics(end_date: Optional[str] = None) -> Dict[str, Any]:
    """Computes full-resolution TIPS real-yield, breakeven, and ladder amortization statistics."""
    clean_end = _normalize_optional_end_date(end_date)
    series_ids = ("DFII5", "DFII7", "DFII10", "DFII20", "DFII30", "T5YIE", "T10YIE")
    raw_series = {sid: load_fred_public_data(sid, force_refresh=False) for sid in series_ids}

    max_available_date = min(df["date"].max() for df in raw_series.values())
    latest_common_date = (
        min(pd.Timestamp(clean_end), max_available_date)
        if clean_end is not None
        else max_available_date
    )

    series_map: Dict[str, pd.DataFrame] = {}
    metrics: Dict[str, Dict[str, Any]] = {}

    for sid, df in raw_series.items():
        sliced = (
            df[df["date"] <= latest_common_date]
            .dropna(subset=["date", "value"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        if sliced.empty:
            raise ValueError(f"FRED series {sid} has no observations on or before {latest_common_date}.")
        series_map[sid] = sliced

        vals = sliced["value"].astype(float)
        latest_val = float(vals.iloc[-1])
        latest_date = pd.Timestamp(sliced["date"].iloc[-1]).strftime("%Y-%m-%d")
        days_higher = int((vals > latest_val).sum())
        pctile = float((vals <= latest_val).mean() * 100.0)
        pctile_display = min(pctile, 99.9) if days_higher > 0 else 100.0

        zirp_sub = sliced[(sliced["date"] >= ZIRP_START) & (sliced["date"] <= ZIRP_END)]["value"].astype(float)
        if zirp_sub.empty:
            raise ValueError(f"No observations in {ZIRP_START}..{ZIRP_END} for {sid}.")

        metrics[sid] = {
            "latest_value": round(latest_val, 2),
            "latest_date": latest_date,
            "start_date": pd.Timestamp(sliced["date"].iloc[0]).strftime("%Y-%m-%d"),
            "total_observations": int(len(vals)),
            "min_all_time": round(float(vals.min()), 2),
            "max_all_time": round(float(vals.max()), 2),
            "median_all_time": round(float(vals.median()), 2),
            "percentile": round(pctile_display, 1),
            "days_higher": days_higher,
            "zirp_median": round(float(zirp_sub.median()), 2),
            "zirp_min": round(float(zirp_sub.min()), 2),
            "zirp_neg_days": int((zirp_sub < 0.0).sum()),
            "zirp_total_days": int(len(zirp_sub)),
            "zirp_neg_pct": round(float((zirp_sub < 0.0).mean() * 100.0), 1),
        }

    r5 = metrics["DFII5"]["latest_value"]
    r7 = metrics["DFII7"]["latest_value"]
    r10 = metrics["DFII10"]["latest_value"]
    r20 = metrics["DFII20"]["latest_value"]
    r30 = metrics["DFII30"]["latest_value"]

    def _interp_curve(year_idx: int) -> float:
        if year_idx <= 5:
            return r5 / 100.0
        if year_idx <= 7:
            return (r5 + (r7 - r5) * (year_idx - 5) / 2.0) / 100.0
        if year_idx <= 10:
            return (r7 + (r10 - r7) * (year_idx - 7) / 3.0) / 100.0
        if year_idx <= 20:
            return (r10 + (r20 - r10) * (year_idx - 10) / 10.0) / 100.0
        if year_idx <= 30:
            return (r20 + (r30 - r20) * (year_idx - 20) / 10.0) / 100.0
        raise ValueError(f"TIPS maturity exceeds 30-year Treasury issuance cap: {year_idx}")

    yield_curve = {yr: _interp_curve(yr) for yr in range(1, 31)}
    zero_vol_cagr = calculate_zero_vol_breakeven_cagr(INITIAL_BALANCE, ANNUAL_SPEND_4PCT, 30)

    be_vals = series_map["T10YIE"]["value"].astype(float)
    in_band_pct = round(float(((be_vals >= 2.0) & (be_vals <= 2.5)).mean() * 100.0), 1)
    below_2_pct = round(float((be_vals < 2.0).mean() * 100.0), 1)

    horizons = (10, 15, 20, 25, 30)
    ladder_swr = {h: round(calculate_curve_ladder_swr(yield_curve, h) * 100.0, 2) for h in horizons}
    single_swr = {
        sid: {
            h: round(calculate_guaranteed_swr(metrics[sid]["latest_value"] / 100.0, h) * 100.0, 2)
            for h in horizons
        }
        for sid in ("DFII5", "DFII10", "DFII20", "DFII30")
    }
    term_wealth_4pct = {
        sid: round(
            max(
                0.0,
                calculate_deterministic_terminal_wealth(
                    INITIAL_BALANCE,
                    ANNUAL_SPEND_4PCT,
                    metrics[sid]["latest_value"] / 100.0,
                    30,
                ),
            ),
            0,
        )
        for sid in ("DFII5", "DFII10", "DFII20", "DFII30")
    }

    return {
        "latest_common_date": latest_common_date.strftime("%Y-%m-%d"),
        "series_map": series_map,
        "metrics": metrics,
        "yield_curve": yield_curve,
        "zero_vol_cagr": zero_vol_cagr,
        "ladder_swr": ladder_swr,
        "single_swr": single_swr,
        "term_wealth_4pct": term_wealth_4pct,
        "t10yie_in_band_pct": in_band_pct,
        "t10yie_below_2_pct": below_2_pct,
    }


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds interactive Plotly chart specifications for the TIPS ladder guide."""
    res = compute_tips_metrics(end_date=end_date)
    series_map: Dict[str, pd.DataFrame] = res["series_map"]
    metrics: Dict[str, Dict[str, Any]] = res["metrics"]
    yield_curve: Dict[int, float] = res["yield_curve"]
    zero_vol_cagr: float = float(res["zero_vol_cagr"])

    d10_dates, d10_vals = _compact_daily_series(series_map["DFII10"], stride=5)
    d5_dates, d5_vals = _compact_daily_series(series_map["DFII5"], stride=5)

    latest_10y = metrics["DFII10"]["latest_value"]
    pct_10y = metrics["DFII10"]["percentile"]
    start_dt = d10_dates[0]
    end_dt = d10_dates[-1]

    layout_history = base_layout(
        xaxis={"title": "Date"},
        yaxis={"title": "Real Yield Above Inflation (%)", "ticksuffix": "%"},
        margin={"t": 36, "r": 20, "b": 54, "l": 56},
    )
    layout_history["shapes"] = [
        {
            "type": "rect",
            "xref": "x",
            "yref": "paper",
            "x0": ZIRP_START,
            "x1": ZIRP_END,
            "y0": 0.0,
            "y1": 1.0,
            "fillcolor": hex_to_rgba(STATUS_NEUTRAL, 0.16),
            "line": {"width": 0},
        }
    ]

    chart_history: Dict[str, Any] = {
        "title": f"Historical U.S. TIPS Real Yields ({start_dt[:4]}–{end_dt[:4]})",
        "subtitle": (
            "Daily constant-maturity 10-Year (DFII10) and 5-Year (DFII5) real yields above CPI "
            "with the Aug 2010–Apr 2022 negative-yield era highlighted"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "10-Year TIPS Real Yield (DFII10)",
                "x": d10_dates,
                "y": d10_vals,
                "line": {"color": ASSET_BOND, "width": 2.2},
                "hovertemplate": "%{x}<br>10Y Real Yield: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "5-Year TIPS Real Yield (DFII5)",
                "x": d5_dates,
                "y": d5_vals,
                "line": {"color": STRATEGY_ALT_VARIANT, "width": 1.6},
                "opacity": 0.82,
                "hovertemplate": "%{x}<br>5Y Real Yield: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "0.0% Real Yield Floor",
                "x": [start_dt, end_dt],
                "y": [0.0, 0.0],
                "line": {"color": CONE_ANNOTATION, "width": 1.2, "dash": "dash"},
                "hoverinfo": "skip",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"Sample-End 10Y Yield: {latest_10y:.2f}% ({pct_10y:.1f}th Percentile)",
                "x": [start_dt, end_dt],
                "y": [latest_10y, latest_10y],
                "line": {"color": CONE_TARGET_FI, "width": 1.6, "dash": "dot"},
                "hovertemplate": f"10Y Reference: {latest_10y:.2f}% ({pct_10y:.1f}th percentile)<extra></extra>",
            },
        ],
        "layout": layout_history,
    }

    # Chart 2: Guaranteed Real Withdrawal Rate by Horizon (10..30 years)
    years_int = list(range(10, 31))
    ladder_curve = [round(calculate_curve_ladder_swr(yield_curve, h) * 100.0, 2) for h in years_int]
    r30_val = metrics["DFII30"]["latest_value"]
    r10_val = metrics["DFII10"]["latest_value"]
    r5_val = metrics["DFII5"]["latest_value"]

    swr_30y_curve = [round(calculate_guaranteed_swr(r30_val / 100.0, h) * 100.0, 2) for h in years_int]
    swr_10y_curve = [round(calculate_guaranteed_swr(r10_val / 100.0, h) * 100.0, 2) for h in years_int]
    swr_5y_curve = [round(calculate_guaranteed_swr(r5_val / 100.0, h) * 100.0, 2) for h in years_int]
    swr_zero_vol = [round(calculate_guaranteed_swr(zero_vol_cagr, h) * 100.0, 2) for h in years_int]

    chart_swr: Dict[str, Any] = {
        "title": "Guaranteed Real Withdrawal Rate by Horizon (10 to 30 Years)",
        "subtitle": (
            "Closed-form inflation-adjusted spending rates for a held-to-maturity TIPS ladder "
            "compared against constant-yield benchmarks and the classic 4.0% rule"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Held-to-Maturity TIPS Ladder (Full Curve)",
                "x": years_int,
                "y": ladder_curve,
                "line": {"color": ASSET_BOND, "width": 3.0},
                "marker": {"size": 6, "color": ASSET_BOND},
                "hovertemplate": "%{x}-Year Ladder: %{y:.2f}% guaranteed real withdrawal<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"30-Year TIPS Constant Yield ({r30_val:.2f}%)",
                "x": years_int,
                "y": swr_30y_curve,
                "line": {"color": ASSET_STOCK, "width": 1.9},
                "hovertemplate": "%{x}-Year Horizon: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"10-Year TIPS Constant Yield ({r10_val:.2f}%)",
                "x": years_int,
                "y": swr_10y_curve,
                "line": {"color": ASSET_BOND, "width": 1.9, "dash": "dot"},
                "hovertemplate": "%{x}-Year Horizon: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"5-Year TIPS Constant Yield ({r5_val:.2f}%)",
                "x": years_int,
                "y": swr_5y_curve,
                "line": {"color": STRATEGY_ALT_VARIANT, "width": 1.8},
                "hovertemplate": "%{x}-Year Horizon: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"Zero-Volatility 30Y Survival Floor ({zero_vol_cagr * 100.0:.2f}% Real)",
                "x": years_int,
                "y": swr_zero_vol,
                "line": {"color": CONE_ANNOTATION, "width": 1.6, "dash": "dash"},
                "hovertemplate": "%{x}-Year Horizon: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Classic 4.0% Withdrawal Benchmark",
                "x": [10, 30],
                "y": [4.0, 4.0],
                "line": {"color": CONE_TARGET_FI, "width": 1.6, "dash": "dashdot"},
                "hovertemplate": "Classic 4.0% Benchmark<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Spending Bridge or Retirement Horizon (Years)", "dtick": 5},
            yaxis={"title": "Guaranteed Real Withdrawal Rate (%)", "ticksuffix": "%"},
            margin={"t": 36, "r": 20, "b": 54, "l": 56},
        ),
    }

    # Chart 3: Decomposing 10-Year Nominal Treasury Yield = Real Yield + Breakeven Inflation
    merged_10y = (
        pd.merge(
            series_map["DFII10"][["date", "value"]],
            series_map["T10YIE"][["date", "value"]],
            on="date",
            suffixes=("_real", "_be"),
        )
        .dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )
    merged_10y["nominal"] = merged_10y["value_real"] + merged_10y["value_be"]

    dec_dates, dec_nom = _compact_daily_series(
        merged_10y,
        val_col="nominal",
        stride=5,
        extra_extrema_cols=("value_real", "value_be"),
    )
    merged_indexed = merged_10y.set_index(merged_10y["date"].dt.strftime("%Y-%m-%d"))
    dec_real = [round(float(merged_indexed.loc[d, "value_real"]), 3) for d in dec_dates]
    dec_be = [round(float(merged_indexed.loc[d, "value_be"]), 3) for d in dec_dates]
    med_be = metrics["T10YIE"]["median_all_time"]

    chart_breakeven: Dict[str, Any] = {
        "title": "Decomposing 10-Year Treasury Yields: Real Yield vs. Breakeven Inflation",
        "subtitle": (
            f"Implied 10-Year nominal yield split into TIPS real yield (DFII10) and breakeven "
            f"inflation (T10YIE, historical median {med_be:.2f}%)"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Implied 10-Year Nominal Yield (Real + Breakeven)",
                "x": dec_dates,
                "y": dec_nom,
                "line": {"color": CONE_ANNOTATION, "width": 1.8},
                "hovertemplate": "%{x}<br>Implied Nominal: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "10-Year TIPS Real Yield (DFII10)",
                "x": dec_dates,
                "y": dec_real,
                "line": {"color": ASSET_BOND, "width": 2.2},
                "hovertemplate": "%{x}<br>10Y Real Yield: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "10-Year Breakeven Inflation (T10YIE)",
                "x": dec_dates,
                "y": dec_be,
                "line": {"color": CONE_P10_LINE, "width": 2.0},
                "hovertemplate": "%{x}<br>10Y Breakeven Inflation: %{y:.2f}%<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"Historical Median Breakeven ({med_be:.2f}%)",
                "x": [dec_dates[0], dec_dates[-1]],
                "y": [med_be, med_be],
                "line": {"color": CONE_P90_LINE, "width": 1.4, "dash": "dash"},
                "hovertemplate": f"Historical Median Breakeven: {med_be:.2f}%<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Date"},
            yaxis={"title": "Annualized Yield / Inflation Rate (%)", "ticksuffix": "%"},
            margin={"t": 36, "r": 20, "b": 54, "l": 56},
        ),
    }

    return {
        "tips_historical_real_yields": chart_history,
        "tips_guaranteed_swr_by_horizon": chart_swr,
        "tips_breakeven_decomposition": chart_breakeven,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Generates and writes `charts.json` for `how-tips-ladders-change-safe-withdrawal-math`."""
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for how-tips-ladders-change-safe-withdrawal-math.",
        argv,
    )
    charts = build_charts(end_date=end_date)
    violations = find_non_viz_config_colors(charts)
    if violations:
        raise ValueError(f"Off-palette colors detected in {SLUG}: {violations}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    res = compute_tips_metrics(end_date=end_date)
    m = res["metrics"]
    print(f"Wrote {len(charts)} charts to {OUTPUT_PATH}")
    print(f"Snapshot date: {res['latest_common_date']} | Zero-vol 30Y breakeven: {res['zero_vol_cagr']*100:.2f}%")
    for sid in ("DFII5", "DFII7", "DFII10", "DFII20", "DFII30", "T5YIE", "T10YIE"):
        row = m[sid]
        print(
            f"  {sid:<6}: latest={row['latest_value']:.2f}% ({row['percentile']:.1f}%ile, "
            f"{row['days_higher']}/{row['total_observations']} higher), "
            f"peak={row['max_all_time']:.2f}%, trough={row['min_all_time']:.2f}%, "
            f"median={row['median_all_time']:.2f}%, "
            f"ZIRP med={row['zirp_median']:.2f}% ({row['zirp_neg_pct']:.1f}% neg, {row['zirp_neg_days']}/{row['zirp_total_days']})"
        )
    print("  Ladder SWRs:", res["ladder_swr"])
    print("  Single SWRs:", res["single_swr"])
    print("  Terminal wealth at 4% ($40k on $1M):", res["term_wealth_4pct"])
    print(
        f"  T10YIE in [2.0%, 2.5%]: {res['t10yie_in_band_pct']:.1f}%, <2.0%: {res['t10yie_below_2_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
