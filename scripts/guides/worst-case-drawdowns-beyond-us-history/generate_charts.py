"""
Standalone Plotly JSON chart producer for guide `worst-case-drawdowns-beyond-us-history`.

Contrasts U.S. 50/50 S&P 500 & 5-Year Treasury cohort survival against Japan's
34-year Nikkei 225 asset bubble collapse and 1985–2014 retirement withdrawal outcomes
using `ebenezer.finance.historical_data`, `ebenezer.finance.decumulation_sweeps`,
and `ebenezer.finance.historical_swr`.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.guides._chart_helpers import (
    COLOR_ZERO_LINE,
    CONE_P10_LINE,
    STATUS_FAIL,
    STRATEGY_BENCHMARK_BALANCED,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_TREND_MMA,
    base_layout,
    parse_guide_cli_args,
)
from ebenezer.finance.decumulation_sweeps import run_historical_decumulation_sweep
from ebenezer.finance.historical_data import (
    load_historical_swr_dataset,
    load_nikkei_raw_data,
    load_nikkei_swr_dataset,
)
from ebenezer.finance.historical_swr import (
    WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    run_swr_simulation,
)

SLUG: str = "worst-case-drawdowns-beyond-us-history"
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


def compute_guide_simulation_summary(end_date: Optional[str] = None) -> Dict[str, Any]:
    """Computes U.S. 50/50 SWR cohort outcomes, Nikkei stagnation stats, and 1985 retiree paths."""
    clean_end_date = _normalize_end_date(end_date)

    df_us_m, _ = load_historical_swr_dataset(use_monthly_dividends=True)
    df_nk_raw = load_nikkei_raw_data()
    df_nk_m, _ = load_nikkei_swr_dataset()

    if clean_end_date is not None:
        cutoff_ts = pd.Timestamp(clean_end_date)
        df_us_m = df_us_m[df_us_m["date"] <= cutoff_ts].copy().reset_index(drop=True)
        df_nk_raw = df_nk_raw[df_nk_raw["date"] <= cutoff_ts].copy().reset_index(drop=True)
        df_nk_m = df_nk_m[df_nk_m["date"] <= cutoff_ts].copy().reset_index(drop=True)

    # 1. U.S. 50/50 S&P 500 & 5-Year Treasury real cumulative wealth + 5.0% / 4.0% SWR sweeps
    df_us = df_us_m[df_us_m["date"].dt.year >= 1928].copy().reset_index(drop=True)
    if df_us.empty:
        raise ValueError(f"No U.S. monthly observations available on or before end_date={clean_end_date!r}.")
    df_us["stock_factor"] = df_us["ret_bh_factor"]
    df_us["bond_factor"] = df_us["ret_treas_5y_duration_factor"]
    df_us["nom_ret"] = 0.50 * (df_us["stock_factor"] - 1.0) + 0.50 * (df_us["bond_factor"] - 1.0)
    cpi_start = float(df_us["cpi"].iloc[0])
    df_us["real_wealth_index"] = (
        100.0 * np.exp(np.log(1.0 + df_us["nom_ret"].values).cumsum()) * (cpi_start / df_us["cpi"].values)
    )
    us_start_year = int(df_us["date"].min().year)
    us_end_year = int(df_us["date"].max().year)

    res_us_50, _ = run_historical_decumulation_sweep(
        df_m=df_us, swr_annual_pct=5.0, duration_years=30, stock_weight=0.50, start_year=1928
    )
    res_us_40, _ = run_historical_decumulation_sweep(
        df_m=df_us, swr_annual_pct=4.0, duration_years=30, stock_weight=0.50, start_year=1928
    )

    failing_cohorts_50 = {k for k, ok in res_us_50.items() if not ok}
    failing_years_50 = sorted({int(k[:4]) for k in failing_cohorts_50})
    failures_40_count = sum(1 for ok in res_us_40.values() if not ok)

    # 2. Nikkei 225 daily/monthly price history (1970–end_date)
    nk_70 = df_nk_raw[df_nk_raw["date"] >= "1970-01-01"].copy().reset_index(drop=True)
    if nk_70.empty:
        raise ValueError(f"No Nikkei 225 observations available on or before end_date={clean_end_date!r}.")
    nk_end_year = int(nk_70["date"].max().year)

    bubble_slice = nk_70[nk_70["date"] <= "2010-01-01"]
    peak_idx = int(bubble_slice["close"].idxmax())
    peak_val = float(nk_70.loc[peak_idx, "close"])
    peak_dt = pd.Timestamp(nk_70.loc[peak_idx, "date"])

    post_peak = nk_70[nk_70["date"] > peak_dt]
    recovered_rows = post_peak[post_peak["close"] >= peak_val]
    if recovered_rows.empty:
        if clean_end_date is not None and clean_end_date < "2024-03-01":
            rec_dt = pd.Timestamp(nk_70["date"].iloc[-1])
            rec_date_str = f"Unrecovered through {rec_dt.strftime('%b %Y')}"
            rec_years = round((rec_dt - peak_dt).days / 365.25, 1)
        else:
            raise RuntimeError("Expected Nikkei 225 nominal recovery observation in dataset.")
    else:
        rec_dt = pd.Timestamp(recovered_rows.iloc[0]["date"])
        rec_date_str = rec_dt.strftime("%b %Y")
        rec_years = round((rec_dt - peak_dt).days / 365.25, 1)

    low_idx = int(post_peak["close"].idxmin())
    low_val = float(nk_70.loc[low_idx, "close"])
    low_dt = pd.Timestamp(nk_70.loc[low_idx, "date"])
    low_pct_of_peak = round((low_val / peak_val) * 100.0, 1)

    stag_slice = nk_70[(nk_70["date"] >= "1992-01-01") & (nk_70["date"] <= "2020-01-01")]
    stag_avg = round(float(stag_slice["close"].mean()), 0)
    stag_pct_of_peak = round((stag_avg / peak_val) * 100.0, 1)

    jan_1985_slice = nk_70[(nk_70["date"] >= "1985-01-01") & (nk_70["date"] <= "1985-01-31")]
    jan_1985_price = float(jan_1985_slice["close"].iloc[0])
    bull_mult = round(peak_val / jan_1985_price, 2)
    bull_gain_pct = round((peak_val / jan_1985_price - 1.0) * 100.0, 1)

    nk_monthly_plot = nk_70.assign(ym=nk_70["date"].dt.to_period("M")).groupby("ym", as_index=False).tail(1)
    keep_nk_idx = sorted(set(nk_monthly_plot.index.tolist()) | {0, len(nk_70) - 1, peak_idx, low_idx})
    nk_sampled = nk_70.iloc[keep_nk_idx].reset_index(drop=True)

    # 3. January 1985 Retiree ($1,000,000 Starting Balance, 30-Year Horizon Jan 1985 – Dec 2014)
    nk_85_14 = df_nk_m[
        (df_nk_m["date"] >= pd.Timestamp("1985-01-01")) & (df_nk_m["date"] <= pd.Timestamp("2014-12-31"))
    ].copy().reset_index(drop=True)
    n_months_85 = len(nk_85_14)
    if n_months_85 < 1:
        raise ValueError(f"Insufficient Nikkei monthly history in 1985..2014 for end_date={clean_end_date!r}.")
    dates_85 = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in nk_85_14["date"].tolist()]

    swr_paths: Dict[str, Any] = {}
    for label, col, swr_pct in (
        ("5.0%", "ret_bh_factor", 5.0),
        ("3.0%", "ret_bh_factor", 3.0),
        ("2.0%", "ret_bh_factor", 2.0),
        ("4.0% MMA", "ret_er_mma_factor", 4.0),
    ):
        ok, series = run_swr_simulation(
            df_monthly=nk_85_14,
            stock_col=col,
            weight_stock=1.0,
            weight_bond=0.0,
            start_date=pd.Timestamp("1985-01-01"),
            end_date=pd.Timestamp("2014-12-31"),
            swr=swr_pct,
            return_real=True,
            exit_on_fail=True,
            min_months=n_months_85,
            withdrawal_mode=WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
        )
        raw_vals = [float(v) for v in series.tolist()]
        depletion_months = len(raw_vals) if not ok else None
        depletion_years = round(depletion_months / 12.0, 1) if depletion_months is not None else None
        depletion_cal_year = int(pd.Timestamp(dates_85[min(len(raw_vals) - 1, n_months_85 - 1)]).year) if not ok else None
        if len(raw_vals) < n_months_85:
            raw_vals.extend([0.0] * (n_months_85 - len(raw_vals)))
        else:
            raw_vals = raw_vals[:n_months_85]

        swr_paths[label] = {
            "survived": bool(ok),
            "values_real": raw_vals,
            "depletion_years": depletion_years,
            "depletion_cal_year": depletion_cal_year,
            "min_real": round(float(min(raw_vals)), 0),
            "final_real": round(float(raw_vals[-1]), 0),
            "peak_real": round(float(max(raw_vals)), 0),
        }

    return {
        "end_date": clean_end_date,
        "df_us": df_us,
        "us_start_year": us_start_year,
        "us_end_year": us_end_year,
        "res_us_50": res_us_50,
        "failing_cohorts_50": failing_cohorts_50,
        "failing_years_50": failing_years_50,
        "failures_40_count": failures_40_count,
        "total_us_cohorts": len(res_us_50),
        "failures_50_count": len(failing_cohorts_50),
        "nk_sampled": nk_sampled,
        "nk_end_year": nk_end_year,
        "peak_val": round(peak_val, 0),
        "peak_date_str": peak_dt.strftime("%b %Y"),
        "rec_date_str": rec_date_str,
        "rec_years": rec_years,
        "low_val": round(low_val, 0),
        "low_date_str": low_dt.strftime("%b %Y"),
        "low_pct_of_peak": low_pct_of_peak,
        "stag_avg": stag_avg,
        "stag_pct_of_peak": stag_pct_of_peak,
        "bull_mult": bull_mult,
        "bull_gain_pct": bull_gain_pct,
        "dates_85": dates_85,
        "swr_paths": swr_paths,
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
    df_us = sim["df_us"]
    failing_50 = sim["failing_cohorts_50"]
    us_start_yr = sim["us_start_year"]
    us_end_yr = sim["us_end_year"]
    nk_end_yr = sim["nk_end_year"]

    # Sample U.S. monthly series quarterly for compact JSON + mark failing 5.0% starting cohorts
    fail_rows = df_us[df_us["date"].dt.strftime("%Y-%m").isin(failing_50)].iloc[::3]
    keep_us_idx = sorted(
        set(range(0, len(df_us), 3))
        | {len(df_us) - 1}
        | set(fail_rows.index.tolist())
    )
    us_q = df_us.iloc[keep_us_idx].copy().reset_index(drop=True)

    chart_us: Dict[str, Any] = {
        "title": "U.S. 50/50 Stock & 5-Year Treasury Real Growth and 5.0% Withdrawal Failures",
        "subtitle": (
            f"Inflation-Adjusted Growth of $100 ({us_start_yr}–{us_end_yr}, Log Scale) "
            "With Failing 30-Year 5.0% Starting Cohorts Marked"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "U.S. 50/50 Real Total Return Index ($100 Start)",
                "x": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in us_q["date"].tolist()],
                "y": [round(float(v), 2) for v in us_q["real_wealth_index"].tolist()],
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.4},
                "hovertemplate": "%{x}<br>Real 50/50 Index: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "markers",
                "name": "30-Year Cohort Failed at 5.0% Withdrawal Rate",
                "x": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in fail_rows["date"].tolist()],
                "y": [round(float(v), 2) for v in fail_rows["real_wealth_index"].tolist()],
                "marker": {"color": STATUS_FAIL, "size": 7},
                "hovertemplate": "Retiring %{x}: 5.0% 30-Yr Withdrawal Depleted<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis="Cohort / Market Date",
            yaxis={
                "title": "Real Portfolio Index ($, Log Scale)",
                "type": "log",
                "tickprefix": "$",
            },
            height=390,
            margin={"l": 68, "r": 24, "t": 44, "b": 48},
        ),
    }

    # 2. Nikkei 225 Price History (1970–end_date)
    nk_s = sim["nk_sampled"]
    nk_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in nk_s["date"].tolist()]
    peak_val = float(sim["peak_val"])

    chart_nikkei: Dict[str, Any] = {
        "title": f"Japan Nikkei 225 Index History: A 34-Year Drawdown & Recovery (1970–{nk_end_yr})",
        "subtitle": (
            f"December 1989 Peak ({peak_val:,.0f} JPY) Was Not Regained Nominally Until "
            f"{sim['rec_date_str']} ({sim['rec_years']} Years Later)"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Nikkei 225 Nominal Index (JPY)",
                "x": nk_dates,
                "y": [round(float(v), 0) for v in nk_s["close"].tolist()],
                "line": {"color": STRATEGY_BUY_AND_HOLD, "width": 2.4},
                "hovertemplate": "%{x}<br>Nikkei 225: %{y:,.0f} JPY<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"Dec 1989 Bubble Peak ({peak_val:,.0f} JPY)",
                "x": [nk_dates[0], nk_dates[-1]],
                "y": [peak_val, peak_val],
                "line": {"color": STATUS_FAIL, "width": 1.8, "dash": "dash"},
                "hovertemplate": f"Dec 1989 Peak: {peak_val:,.0f} JPY<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis="Date",
            yaxis={
                "title": "Nikkei 225 Index Level (JPY, Log Scale)",
                "type": "log",
            },
            height=390,
            margin={"l": 72, "r": 24, "t": 44, "b": 48},
        ),
    }

    # 3. January 1985 Nikkei Retiree ($1,000,000 Start, 30-Year Horizon 1985–2014)
    # Sample every 3 months plus final point for compact JSON
    stride_idx = list(range(0, len(sim["dates_85"]), 3))
    if stride_idx[-1] != len(sim["dates_85"]) - 1:
        stride_idx.append(len(sim["dates_85"]) - 1)
    d85_sub = [sim["dates_85"][i] for i in stride_idx]

    def _sub_vals(key: str) -> List[float]:
        arr = sim["swr_paths"][key]["values_real"]
        return [round(float(arr[i]), 0) for i in stride_idx]

    chart_1985: Dict[str, Any] = {
        "title": "Retiring in January 1985 Before the Bubble Peak ($1,000,000 Starting Balance)",
        "subtitle": "30-Year Real Portfolio Balance (1985–2014) Despite a +237% Bull Run in Years 1–5",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "4.0% Withdrawal + Multi-Moving Average (MMA) Trend Rules",
                "x": d85_sub,
                "y": _sub_vals("4.0% MMA"),
                "line": {"color": STRATEGY_TREND_MMA, "width": 2.8},
                "hovertemplate": "%{x}<br>4.0% + MMA Real Balance: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "2.0% Fixed Withdrawal (Buy & Hold — Barely Survived)",
                "x": d85_sub,
                "y": _sub_vals("2.0%"),
                "line": {"color": STRATEGY_BENCHMARK_BALANCED, "width": 2.6},
                "hovertemplate": "%{x}<br>2.0% Buy & Hold Real Balance: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "3.0% Fixed Withdrawal (Buy & Hold — Depleted Year 26)",
                "x": d85_sub,
                "y": _sub_vals("3.0%"),
                "line": {"color": CONE_P10_LINE, "width": 2.3, "dash": "dash"},
                "hovertemplate": "%{x}<br>3.0% Buy & Hold Real Balance: $%{y:,.0f}<extra></extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "5.0% Fixed Withdrawal (Buy & Hold — Depleted Year 19)",
                "x": d85_sub,
                "y": _sub_vals("5.0%"),
                "line": {"color": STATUS_FAIL, "width": 2.3, "dash": "dot"},
                "hovertemplate": "%{x}<br>5.0% Buy & Hold Real Balance: $%{y:,.0f}<extra></extra>",
            },
        ],
        "layout": base_layout(
            xaxis="Retirement Date (1985–2014)",
            yaxis={
                "title": "Real Portfolio Balance (1985 $, Linear Scale)",
                "tickprefix": "$",
                "zeroline": True,
                "zerolinecolor": COLOR_ZERO_LINE,
            },
            height=400,
            margin={"l": 72, "r": 24, "t": 44, "b": 48},
        ),
    }

    return {
        "us_50_50_swr_cohorts": chart_us,
        "nikkei_225_stagnation_history": chart_nikkei,
        "nikkei_1985_retirement_trajectories": chart_1985,
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate Plotly charts for guide worst-case-drawdowns-beyond-us-history."
    )
    sim = compute_guide_simulation_summary(end_date=end_date)
    charts = build_charts(end_date=end_date, sim=sim)
    OUTPUT_CHARTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CHARTS_PATH.write_text(
        json.dumps(charts, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {OUTPUT_CHARTS_PATH} (end_date={end_date})")
    print(
        f"U.S. 50/50 cohorts ({sim['us_start_year']}..{sim['us_end_year']}): total={sim['total_us_cohorts']}, "
        f"4.0% fails={sim['failures_40_count']}, 5.0% fails={sim['failures_50_count']}"
    )
    print(
        f"Nikkei (1970..{sim['nk_end_year']}): peak={sim['peak_val']:,.0f} ({sim['peak_date_str']}), "
        f"rec={sim['rec_date_str']} ({sim['rec_years']}y), "
        f"low={sim['low_val']:,.0f} ({sim['low_date_str']}, {sim['low_pct_of_peak']}% of peak), "
        f"1992-2020 avg={sim['stag_avg']:,.0f} ({sim['stag_pct_of_peak']}% of peak), "
        f"1985-1989 bull={sim['bull_mult']}x (+{sim['bull_gain_pct']}%)"
    )
    for k, p in sim["swr_paths"].items():
        print(
            f"  1985 Path {k}: survived={p['survived']}, depl_yr={p['depletion_years']} ({p['depletion_cal_year']}), "
            f"peak_real=${p['peak_real']:,.0f}, min_real=${p['min_real']:,.0f}, final_real=${p['final_real']:,.0f}"
        )


if __name__ == "__main__":
    main()
