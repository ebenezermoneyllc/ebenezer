"""
Standalone Plotly chart generator for the Ebenezer Money guide:
"Can You Safely Retire on a 100% Stock Portfolio?".

Evaluates 30-year rolling Safe Withdrawal Rate (SWR) survival curves (1930–present cohorts),
historical crisis case studies (1929 Depression, 1966 Stagflation, 2000 Dot-Com/GFC, and
1989 Nikkei bubble collapse), and 1930–present bear-vs-bull monthly return profiles strictly
via `ebenezer.finance.historical_data` and `ebenezer.finance.historical_swr`.
"""

from __future__ import annotations

from datetime import date
import functools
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

from scripts.guides._chart_helpers import (  # noqa: E402
    STATUS_FAIL,
    STATUS_PASS,
    STRATEGY_ALT_MODERATE,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_TREND_MMA,
    base_layout,
    find_non_viz_config_colors,
    parse_guide_cli_args,
)
from ebenezer.finance.historical_data import (  # noqa: E402
    load_historical_swr_dataset,
    load_nikkei_swr_dataset,
)
from ebenezer.finance.historical_swr import (  # noqa: E402
    WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    find_max_swr,
    run_swr_simulation,
)
from ebenezer.viz_config import SURVIVAL_FLOOR_DOLLARS  # noqa: E402

SLUG: str = "retiring-on-100-percent-stocks-with-trend-rules"
OUTPUT_PATH: Path = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG / "charts.json"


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


def _resolve_strategy_cols(strategy_key: str) -> Tuple[str, Optional[str], float, float]:
    if strategy_key == "us_bh_100":
        return "ret_bh_factor", None, 1.0, 0.0
    if strategy_key == "us_passive_50_50":
        return "ret_bh_factor", "ret_treas_5y_duration_factor", 0.5, 0.5
    if strategy_key == "us_mma_100":
        return "ret_er_mma_factor", None, 1.0, 0.0
    if strategy_key == "us_dyn_50_50_corp":
        return "ret_er_mma_factor", "ret_aaa_corp_trend_factor", 0.5, 0.5
    if strategy_key == "jp_bh_100":
        return "ret_jp_bh_only", None, 1.0, 0.0
    if strategy_key == "jp_passive_50_50":
        return "ret_bh_factor", "ret_treas_5y_duration_factor", 0.5, 0.5
    if strategy_key == "jp_mma_100":
        return "ret_jp_mma_only", None, 1.0, 0.0
    if strategy_key == "jp_dyn_50_50":
        return "ret_er_mma_factor", "ret_treas_5y_duration_factor", 0.5, 0.5
    raise ValueError(f"Unknown strategy_key: {strategy_key!r}")


def _sim_swr(
    df_m: pd.DataFrame,
    strategy_key: str,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    swr: float,
    *,
    return_real: bool = True,
    exit_on_fail: bool = True,
    min_months: int = 360,
) -> Tuple[bool, pd.Series]:
    s_col, b_col, w_s, w_b = _resolve_strategy_cols(strategy_key)
    return run_swr_simulation(
        df_monthly=df_m,
        stock_col=s_col,
        bond_col=b_col,
        weight_stock=w_s,
        weight_bond=w_b,
        start_date=start_dt,
        end_date=end_dt,
        swr=swr,
        return_real=return_real,
        exit_on_fail=exit_on_fail,
        min_months=min_months,
        use_capital_floor=False,
        withdrawal_mode=WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    )


def _max_swr(
    df_m: pd.DataFrame,
    strategy_key: str,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    *,
    partial: bool = False,
    step: float = 0.05,
) -> float:
    s_col, b_col, w_s, w_b = _resolve_strategy_cols(strategy_key)
    return find_max_swr(
        df_monthly=df_m,
        stock_col=s_col,
        bond_col=b_col,
        weight_stock=w_s,
        weight_bond=w_b,
        start_date=start_dt,
        end_date=end_dt,
        partial=partial,
        step=step,
        use_capital_floor=False,
        withdrawal_mode=WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    )


def _extract_unclamped_log_xy(
    dates_all: List[str],
    series: pd.Series,
    indices: List[int],
    drop_y: float,
) -> Tuple[List[str], List[float]]:
    """
    Passes unmodified positive balances (`v > 0`) on a logarithmic money axis and terminates
    depleted paths with a single drop point (`drop_y`) below `yaxis.range[0]` on the first
    depletion transition step (zero trace clamping, zero fake horizontal flatline).
    """
    raw_vals = [float(v) for v in series.tolist()]
    total_len = len(dates_all)
    if len(raw_vals) < total_len:
        raw_vals.extend([0.0] * (total_len - len(raw_vals)))

    xs: List[str] = []
    ys: List[float] = []
    for i in indices:
        val = raw_vals[i]
        if val > 0.0:
            xs.append(dates_all[i])
            ys.append(round(val, 2))
        else:
            if xs:
                xs.append(dates_all[i])
                ys.append(round(drop_y, 2))
            break
    if not ys:
        xs = [dates_all[0]]
        ys = [round(drop_y, 2)]
    return xs, ys


@functools.lru_cache(maxsize=8)
def compute_stock_retirement_study(end_date: Optional[str] = None) -> Dict[str, Any]:
    """Runs full rolling 30-year SWR sweeps, crisis case studies, and bear/bull return splits."""
    clean_end = _normalize_optional_end_date(end_date)
    df_m, _ = load_historical_swr_dataset(force_refresh=False)
    df_nk_m, _ = load_nikkei_swr_dataset(force_refresh=False)

    if clean_end is not None:
        end_ts = pd.Timestamp(clean_end)
        end_period = end_ts.to_period("M")
        if end_ts.day < end_period.end_time.day - 4:
            end_period = end_period - 1
        df_m = df_m[df_m["date"].dt.to_period("M") <= end_period].copy().reset_index(drop=True)
        df_nk_m = df_nk_m[df_nk_m["date"].dt.to_period("M") <= end_period].copy().reset_index(drop=True)
        if df_m.empty or df_nk_m.empty:
            raise ValueError(f"Insufficient completed monthly history on or before {clean_end}.")

    start_anchor = pd.Timestamp("1930-01-01")
    last_month = pd.Timestamp(df_m["date"].iloc[-1])
    starting_dates = pd.date_range(
        start=start_anchor,
        end=last_month - pd.DateOffset(years=30),
        freq="MS",
    )
    n_windows = len(starting_dates)
    if n_windows < 1:
        raise ValueError("No completed 30-year rolling cohorts available for requested end_date.")

    swr_grid = [round(float(x), 3) for x in np.arange(3.0, 5.125, 0.125)]
    us_models = (
        ("us_passive_50_50", "Passive 50/50 (5Y Treasuries)"),
        ("us_mma_100", "100% S&P 500 Multi-Moving Average (MMA)"),
        ("us_dyn_50_50_corp", "Dynamic 50/50 (MMA Stocks + AAA Corporates)"),
        ("us_bh_100", "100% S&P 500 Buy & Hold"),
    )

    survival_pct: Dict[str, List[float]] = {k: [0.0] * len(swr_grid) for k, _ in us_models}
    fail_counts: Dict[str, List[int]] = {k: [0] * len(swr_grid) for k, _ in us_models}

    cohort_slices: List[Tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]] = []
    for s_dt in starting_dates:
        e_dt = s_dt + pd.DateOffset(years=30) - pd.DateOffset(days=1)
        sub_c = df_m[(df_m["date"] >= s_dt) & (df_m["date"] <= e_dt)].copy()
        cohort_slices.append((sub_c, s_dt, e_dt))

    for m_key, _ in us_models:
        unresolved_indices = list(range(n_windows))
        survived_so_far = 0
        for g_idx in range(len(swr_grid) - 1, -1, -1):
            swr_val = swr_grid[g_idx]
            still_failing: List[int] = []
            for c_idx in unresolved_indices:
                sub_c, s_dt, e_dt = cohort_slices[c_idx]
                ok, _ = _sim_swr(sub_c, m_key, s_dt, e_dt, swr_val, return_real=False, exit_on_fail=True)
                if ok:
                    survived_so_far += 1
                else:
                    still_failing.append(c_idx)
            unresolved_indices = still_failing
            survival_pct[m_key][g_idx] = round(survived_so_far / n_windows * 100.0, 2)
            fail_counts[m_key][g_idx] = n_windows - survived_so_far

    def _eval_case(
        df_src: pd.DataFrame,
        models: Tuple[Tuple[str, str], ...],
        c_start: str,
        years: int,
        swr_a: float,
        swr_b: float,
    ) -> Dict[str, Any]:
        sdt = pd.Timestamp(c_start)
        edt = sdt + pd.DateOffset(years=years) - pd.DateOffset(days=1)
        sub_slice = df_src[(df_src["date"] >= sdt) & (df_src["date"] <= edt)]
        if len(sub_slice) < 12:
            raise ValueError(f"Insufficient monthly observations for case study {c_start} ({len(sub_slice)} months).")
        actual_months = len(sub_slice)
        case_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sub_slice["date"]]
        rows: Dict[str, Any] = {}
        paths_a: Dict[str, pd.Series] = {}
        paths_b: Dict[str, pd.Series] = {}
        for mk, mlbl in models:
            mswr = _max_swr(df_src, mk, sdt, edt, partial=True, step=0.05)
            ok_a, p_a = _sim_swr(
                df_src, mk, sdt, edt, swr_a, return_real=True, exit_on_fail=False, min_months=actual_months
            )
            ok_b, p_b = _sim_swr(
                df_src, mk, sdt, edt, swr_b, return_real=True, exit_on_fail=False, min_months=actual_months
            )
            rows[mk] = {
                "label": mlbl,
                "max_swr": round(mswr, 2),
                "ok_a": ok_a,
                "term_a": round(float(p_a.iloc[-1]) if len(p_a) > 0 else 0.0, 0),
                "ok_b": ok_b,
                "term_b": round(float(p_b.iloc[-1]) if len(p_b) > 0 else 0.0, 0),
            }
            paths_a[mk] = p_a
            paths_b[mk] = p_b
        return {
            "start": c_start,
            "years": years,
            "n_months": actual_months,
            "dates": case_dates,
            "swr_a": swr_a,
            "swr_b": swr_b,
            "rows": rows,
            "paths_a": paths_a,
            "paths_b": paths_b,
        }

    us_3_models = us_models[:3]
    case_1929 = _eval_case(df_m, us_3_models, "1929-09-01", 30, 4.0, 4.5)
    case_1966 = _eval_case(df_m, us_3_models, "1966-01-01", 30, 4.0, 4.5)
    case_2000 = _eval_case(df_m, us_3_models, "2000-01-01", 26, 4.0, 4.5)

    jp_models = (
        ("jp_bh_100", "100% Nikkei 225 Buy & Hold"),
        ("jp_passive_50_50", "Passive 50/50 (Nikkei + 5Y U.S. Treasuries)"),
        ("jp_mma_100", "100% Nikkei 225 Multi-Moving Average (MMA)"),
        ("jp_dyn_50_50", "Dynamic 50/50 (Nikkei MMA + 5Y U.S. Treasuries)"),
    )
    case_1989 = _eval_case(df_nk_m, jp_models, "1989-12-01", 30, 3.0, 4.0)

    # Full-period 1930-present risk & Bear/Bull monthly return profile
    dm = df_m[df_m["date"] >= pd.Timestamp("1930-01-01")].copy().reset_index(drop=True)
    n_m = len(dm)
    rf_m = dm["ret_rf"].values.astype(float)
    bh_m = (dm["ret_bh_factor"] - 1.0).values.astype(float)
    p50_m = (dm["port_us_static_treas_5y_factor"] - 1.0).values.astype(float)
    mma_m = (dm["ret_er_mma_factor"] - 1.0).values.astype(float)
    d50_m = (dm["port_us_dynamic_aaa_corp_trend_5y_factor"] - 1.0).values.astype(float)

    bear_mask = bh_m < -0.02
    bull_mask = bh_m > 0.02

    risk_summary: Dict[str, Dict[str, float]] = {}
    for rk_lbl, r_arr in (
        ("100% S&P 500 Buy & Hold", bh_m),
        ("Passive 50/50 (5Y Treasuries)", p50_m),
        ("100% S&P 500 MMA", mma_m),
        ("Dynamic 50/50 (MMA + AAA Corp)", d50_m),
    ):
        cagr = (float(np.prod(1.0 + r_arr)) ** (12.0 / n_m) - 1.0) * 100.0
        vol = float(np.std(r_arr, ddof=1) * np.sqrt(12.0)) * 100.0
        exc = r_arr - rf_m
        sharpe = float(np.mean(exc) / np.std(exc, ddof=1) * np.sqrt(12.0))
        cum = np.cumprod(1.0 + r_arr)
        mdd = float(np.min(cum / np.maximum.accumulate(cum) - 1.0)) * 100.0
        risk_summary[rk_lbl] = {
            "cagr_pct": round(cagr, 2),
            "vol_pct": round(vol, 2),
            "sharpe": round(sharpe, 2),
            "max_dd_pct": round(mdd, 2),
            "bear_avg_pct": round(float(np.mean(r_arr[bear_mask])) * 100.0, 2),
            "bull_avg_pct": round(float(np.mean(r_arr[bull_mask])) * 100.0, 2),
        }

    return {
        "n_windows": n_windows,
        "first_cohort": starting_dates[0].strftime("%Y-%m"),
        "last_cohort": starting_dates[-1].strftime("%Y-%m"),
        "dataset_end": pd.Timestamp(dm["date"].iloc[-1]).strftime("%Y-%m"),
        "swr_grid": swr_grid,
        "survival_pct": survival_pct,
        "fail_counts": fail_counts,
        "case_1929": case_1929,
        "case_1966": case_1966,
        "case_2000": case_2000,
        "case_1989": case_1989,
        "bear_months": int(np.sum(bear_mask)),
        "bull_months": int(np.sum(bull_mask)),
        "risk_summary": risk_summary,
    }


def _build_log_wealth_yaxis(traces: List[Dict[str, Any]], axis_floor: float) -> Dict[str, Any]:
    max_y = max(max(float(v) for v in t["y"]) for t in traces)
    upper_log = round(math.log10(max(max_y * 1.25, axis_floor * 10.0)), 4)
    lower_log = round(math.log10(axis_floor), 4)
    return {
        "title": "Real Portfolio Value ($, Log Scale)",
        "tickprefix": "$",
        "type": "log",
        "range": [lower_log, upper_log],
    }


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds interactive Plotly chart specifications for `retiring-on-100-percent-stocks-with-trend-rules`."""
    st = compute_stock_retirement_study(end_date=end_date)
    swr_grid = st["swr_grid"]
    surv = st["survival_pct"]
    n_win = st["n_windows"]

    # Chart 1: 30-Year Rolling SWR Survival Rate Curves
    chart_swr_curves: Dict[str, Any] = {
        "title": (
            f"30-Year Safe Withdrawal Survival Rates "
            f"({n_win} Rolling Cohorts, {st['first_cohort'][:4]}–{st['last_cohort'][:4]})"
        ),
        "subtitle": (
            "Percentage of historical 30-year monthly starting cohorts surviving without depletion "
            "(annual rebalancing and annual CPI inflation adjustments)"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "100% S&P 500 Multi-Moving Average (MMA)",
                "x": swr_grid,
                "y": surv["us_mma_100"],
                "line": {"color": STRATEGY_TREND_MMA, "width": 2.8},
                "marker": {"size": 5, "color": STRATEGY_TREND_MMA},
                "hovertemplate": "100% S&P 500 MMA<br>Initial SWR %{x:.2f}%: %{y:.2f}% survival<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Passive 50/50 (S&P 500 + 5Y Treasuries)",
                "x": swr_grid,
                "y": surv["us_passive_50_50"],
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.4},
                "marker": {"size": 5, "color": STRATEGY_BENCHMARK_BALANCED},
                "hovertemplate": "Passive 50/50<br>Initial SWR %{x:.2f}%: %{y:.2f}% survival<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Dynamic 50/50 (MMA Stocks + AAA Corporates)",
                "x": swr_grid,
                "y": surv["us_dyn_50_50_corp"],
                "line": {"color": STRATEGY_ALT_MODERATE, "width": 2.0},
                "marker": {"size": 5, "color": STRATEGY_ALT_MODERATE},
                "hovertemplate": "Dynamic 50/50<br>Initial SWR %{x:.2f}%: %{y:.2f}% survival<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "100% S&P 500 Buy & Hold",
                "x": swr_grid,
                "y": surv["us_bh_100"],
                "line": {"color": STRATEGY_BUY_AND_HOLD, "width": 1.8, "dash": "dash"},
                "hovertemplate": "100% S&P 500 Buy & Hold<br>Initial SWR %{x:.2f}%: %{y:.2f}% survival<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Initial Annual Safe Withdrawal Rate (%)", "ticksuffix": "%"},
            yaxis={"title": "30-Year Cohort Survival Rate (%)", "ticksuffix": "%"},
            margin={"t": 36, "r": 20, "b": 54, "l": 56},
        ),
    }

    axis_floor = float(SURVIVAL_FLOOR_DOLLARS)
    drop_y = round(axis_floor * 0.5, 2)

    # Chart 2: January 1966 Stagflation Cohort Real Wealth Paths ($1,000,000 Start, Log Scale)
    c66 = st["case_1966"]
    dates_66: List[str] = c66["dates"]
    n_66 = len(dates_66)
    idx_66 = sorted(set(range(0, n_66, 3)) | {0, n_66 - 1})

    specs_66 = (
        ("100% S&P 500 MMA (4.0% SWR)", c66["paths_a"]["us_mma_100"], STRATEGY_TREND_MMA, 2.6, None, "100% S&P 500 MMA (4.0%)"),
        ("Passive 50/50 (4.0% SWR)", c66["paths_a"]["us_passive_50_50"], STRATEGY_BENCHMARK_BALANCED, 2.2, None, "Passive 50/50 (4.0%)"),
        ("Dynamic 50/50 (4.0% SWR)", c66["paths_a"]["us_dyn_50_50_corp"], STRATEGY_ALT_MODERATE, 2.0, None, "Dynamic 50/50 (4.0%)"),
        ("100% S&P 500 MMA (4.5% SWR)", c66["paths_b"]["us_mma_100"], STRATEGY_TREND_MMA, 1.6, "dot", "100% S&P 500 MMA (4.5%)"),
        ("Passive 50/50 (4.5% SWR)", c66["paths_b"]["us_passive_50_50"], STRATEGY_BENCHMARK_BALANCED, 1.6, "dot", "Passive 50/50 (4.5%)"),
    )
    traces_66: List[Dict[str, Any]] = []
    for t_name, p_ser, t_color, t_width, t_dash, hover_lbl in specs_66:
        tx, ty = _extract_unclamped_log_xy(dates_66, p_ser, idx_66, drop_y=drop_y)
        line_spec: Dict[str, Any] = {"color": t_color, "width": t_width}
        if t_dash:
            line_spec["dash"] = t_dash
        traces_66.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": t_name,
                "x": tx,
                "y": ty,
                "line": line_spec,
                "hovertemplate": f"{hover_lbl}<br>%{{x}}: $%{{y:,.0f}}<extra></extra>",
            }
        )

    chart_1966: Dict[str, Any] = {
        "title": "January 1966 Stagflation Cohort: Real Portfolio Paths ($1,000,000 Start)",
        "subtitle": (
            "30-year inflation-adjusted balances at 4.0% and 4.5% initial withdrawal rates "
            "(log scale; depleted paths drop off at ruin)"
        ),
        "data": traces_66,
        "layout": base_layout(
            xaxis={"title": "Year"},
            yaxis=_build_log_wealth_yaxis(traces_66, axis_floor),
            margin={"t": 36, "r": 20, "b": 54, "l": 64},
        ),
    }

    # Chart 3: December 1989 Nikkei Peak Secular Stagnation Case Study (3.0% SWR, Log Scale)
    c89 = st["case_1989"]
    dates_89: List[str] = c89["dates"]
    n_89 = len(dates_89)
    idx_89 = sorted(set(range(0, n_89, 3)) | {0, n_89 - 1})

    specs_89 = (
        ("Dynamic 50/50: Nikkei MMA + 5Y Treasuries (3.0% SWR)", c89["paths_a"]["jp_dyn_50_50"], STRATEGY_ALT_MODERATE, 2.8, None, "Dynamic 50/50 (3.0%)"),
        ("Passive 50/50: Nikkei + 5Y Treasuries (3.0% SWR)", c89["paths_a"]["jp_passive_50_50"], STRATEGY_BENCHMARK_BALANCED, 2.1, None, "Passive 50/50 (3.0%)"),
        ("100% Nikkei MMA (3.0% SWR)", c89["paths_a"]["jp_mma_100"], STRATEGY_TREND_MMA, 2.1, None, "100% Nikkei MMA (3.0%)"),
        ("100% Nikkei Buy & Hold (3.0% SWR)", c89["paths_a"]["jp_bh_100"], STRATEGY_BUY_AND_HOLD, 1.9, "dash", "100% Nikkei Buy & Hold (3.0%)"),
    )
    traces_89: List[Dict[str, Any]] = []
    for t_name, p_ser, t_color, t_width, t_dash, hover_lbl in specs_89:
        tx, ty = _extract_unclamped_log_xy(dates_89, p_ser, idx_89, drop_y=drop_y)
        line_spec = {"color": t_color, "width": t_width}
        if t_dash:
            line_spec["dash"] = t_dash
        traces_89.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": t_name,
                "x": tx,
                "y": ty,
                "line": line_spec,
                "hovertemplate": f"{hover_lbl}<br>%{{x}}: $%{{y:,.0f}}<extra></extra>",
            }
        )

    chart_1989: Dict[str, Any] = {
        "title": "December 1989 Nikkei Peak: 30-Year Secular Decline Stress Test ($1,000,000 Start)",
        "subtitle": (
            "Inflation-adjusted wealth paths at a 3.0% withdrawal rate when the stock market "
            "fails to reclaim its peak for three decades (log scale; depleted paths drop off at ruin)"
        ),
        "data": traces_89,
        "layout": base_layout(
            xaxis={"title": "Year"},
            yaxis=_build_log_wealth_yaxis(traces_89, axis_floor),
            margin={"t": 36, "r": 20, "b": 54, "l": 64},
        ),
    }

    # Chart 4: Bear vs. Bull Monthly Return Comparison (1930-present)
    r_sum = st["risk_summary"]
    model_names = list(r_sum.keys())
    bear_vals = [r_sum[k]["bear_avg_pct"] for k in model_names]
    bull_vals = [r_sum[k]["bull_avg_pct"] for k in model_names]

    layout_bear_bull = base_layout(
        xaxis={"title": "Portfolio Strategy"},
        yaxis={"title": "Average Monthly Total Return (%)", "ticksuffix": "%"},
        margin={"t": 36, "r": 20, "b": 54, "l": 56},
    )
    layout_bear_bull["barmode"] = "group"

    chart_bear_bull: Dict[str, Any] = {
        "title": f"Average Monthly Return in Bear vs. Bull Months (1930–{st['dataset_end'][:4]})",
        "subtitle": (
            f"Bear months: S&P 500 < -2% ({st['bear_months']} months) | "
            f"Bull months: S&P 500 > +2% ({st['bull_months']} months)"
        ),
        "data": [
            {
                "type": "bar",
                "name": f"Bear Months (S&P 500 < -2%, n={st['bear_months']})",
                "x": model_names,
                "y": bear_vals,
                "marker": {"color": STATUS_FAIL},
                "hovertemplate": "%{x}<br>Bear Month Avg: %{y:+.2f}%<extra></extra>",
            },
            {
                "type": "bar",
                "name": f"Bull Months (S&P 500 > +2%, n={st['bull_months']})",
                "x": model_names,
                "y": bull_vals,
                "marker": {"color": STATUS_PASS},
                "hovertemplate": "%{x}<br>Bull Month Avg: %{y:+.2f}%<extra></extra>",
            },
        ],
        "layout": layout_bear_bull,
    }

    return {
        "swr_survival_rates_30y": chart_swr_curves,
        "wealth_paths_1966_stagflation": chart_1966,
        "wealth_paths_1989_nikkei": chart_1989,
        "bear_vs_bull_monthly_returns": chart_bear_bull,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Generates and writes `charts.json` for `retiring-on-100-percent-stocks-with-trend-rules`."""
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for retiring-on-100-percent-stocks-with-trend-rules.",
        argv,
    )
    charts = build_charts(end_date=end_date)
    violations = find_non_viz_config_colors(charts)
    if violations:
        raise ValueError(f"Off-palette colors detected in {SLUG}: {violations}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(charts, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    st = compute_stock_retirement_study(end_date=end_date)
    print(f"Wrote {len(charts)} charts to {OUTPUT_PATH}")
    print(f"Windows: {st['n_windows']} ({st['first_cohort']} .. {st['last_cohort']}), dataset end: {st['dataset_end']}")
    for s_target in (3.5, 3.75, 4.0, 4.25, 4.5, 5.0):
        idx = st["swr_grid"].index(s_target)
        parts = [
            f"{mk}={st['survival_pct'][mk][idx]:.2f}% ({st['fail_counts'][mk][idx]} fails)"
            for mk in ("us_passive_50_50", "us_mma_100", "us_dyn_50_50_corp", "us_bh_100")
        ]
        print(f"  SWR {s_target:>4.2f}%: " + " | ".join(parts))
    for cname in ("case_1929", "case_1966", "case_2000", "case_1989"):
        c = st[cname]
        print(f"=== {cname} ({c['start']}, {c['years']}y, {c['swr_a']}% / {c['swr_b']}%) ===")
        for mk, r in c["rows"].items():
            print(
                f"  {r['label']:<48}: MaxSWR={r['max_swr']:>4.2f}% | "
                f"@{c['swr_a']}%=${r['term_a']:>10,.0f} ({r['ok_a']}) | "
                f"@{c['swr_b']}%=${r['term_b']:>10,.0f} ({r['ok_b']})"
            )
    print("=== Risk & Bear/Bull Summary ===")
    for k, v in st["risk_summary"].items():
        print(f"  {k:<34}: {v}")


if __name__ == "__main__":
    main()
