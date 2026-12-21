"""
Issue #19 Verification Tests:
1. Target Strategy backtest window & `shared_fvi` are decoupled from benchmark portfolios
   (e.g. `SPY` target strategy is never truncated by `VXUS` in `Boglehead 3-Fund` or `BND` in `Classic 60/40`).
2. Benchmarks starting after the target window are sliced cleanly with accurate `window_start`,
   `sample_years`, `limiting_ticker`, `is_truncated_window`, and `window_note` annotations,
   and benchmarks starting before a shorter target strategy (e.g. `AVUV`) are sliced to the target window.
3. Ground-truth financial parity (`calculate_cagr`, `calculate_annualized_volatility`,
   `calculate_max_drawdown`) and drawdown curve bounds (`-100.0 <= dd <= 0.0`).
"""

from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pytest

from ebenezer.config import TRADING_DAYS_PER_YEAR
from ebenezer.database import get_db_connection, init_database
from ebenezer.finance.core import (
    calculate_annualized_volatility,
    calculate_cagr,
    calculate_drawdown,
    calculate_max_drawdown,
)
from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives
from ebenezer.market_data import ensure_market_data_seeded, load_aligned_price_matrix


def test_target_strategy_window_decoupled_from_shorter_benchmarks_bundled_data(tmp_db_path: Path):
    """
    With bundled EOD data (`SPY` starts 2000-01-03, `BND` starts 2007-04-10, `VXUS` starts 2011-01-28),
    evaluating a 100% SPY Target Strategy must start at 2000-01-03 with `limiting_ticker == "SPY"`,
    rather than being truncated to 2011-01-28 by VXUS in the Boglehead 3-Fund benchmark.
    """
    res = evaluate_portfolio_vs_alternatives(
        target_sleeves=[{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        trend_rule="none",
        return_haircut_label="0%",
        initial_balance=1_000_000.0,
        annual_cash_flow=-40_000.0,
        horizon_years=25,
        mc_runs=80,
        db_path=tmp_db_path,
    )

    badge = res["sample_basis_badge"]
    assert badge["start_date"] == "2000-01-03"
    assert badge["limiting_ticker"] == "SPY"
    assert badge["sample_years"] > 24.0

    by_name = {p["name"]: p for p in res["portfolios"]}
    target = by_name["Your Target Strategy"]
    sp500 = by_name["S&P 500"]
    classic = by_name["Classic 60/40"]
    bogle = by_name["Boglehead 3-Fund"]

    # Target Strategy and S&P 500 share the exact 2000-01-03 .. end window
    assert target["window_start"] == "2000-01-03"
    assert target["is_truncated_window"] is False
    assert target["window_note"] == ""
    assert sp500["window_start"] == "2000-01-03"
    assert sp500["is_truncated_window"] is False
    assert sp500["cagr"] == pytest.approx(target["cagr"], abs=0.01)
    assert sp500["volatility_sigma"] == pytest.approx(target["volatility_sigma"], abs=0.01)

    # Benchmarks with shorter history start at their empirical inception and carry clear annotation
    assert classic["window_start"] == "2003-09-29"
    assert classic["is_truncated_window"] is True
    assert classic["limiting_ticker"] == "AGG"
    assert "2003-09-29" in classic["window_note"]
    assert "AGG" in classic["window_note"]

    assert bogle["window_start"] == "2011-01-28"
    assert bogle["is_truncated_window"] is True
    assert bogle["limiting_ticker"] == "VXUS"
    assert "2011-01-28" in bogle["window_note"]
    assert "VXUS" in bogle["window_note"]

    # Chart curve for Boglehead 3-Fund starts at 2011-01-28 (zero pre-inception fabrication)
    # and aligns its subsequent dates onto Target Strategy's X-axis sample grid
    assert bogle["sampled_dates"][0] == "2011-01-28"
    assert bogle["equity_curve"][0] == pytest.approx(100.0, abs=0.01)
    assert bogle["drawdown_curve"][0] == pytest.approx(0.0, abs=0.01)
    target_date_set = set(target["sampled_dates"])
    for d in bogle["sampled_dates"][1:]:
        assert d in target_date_set

    # All portfolios emit bounded underwater drawdown curves aligned with equity curves
    for p in res["portfolios"]:
        assert len(p["sampled_dates"]) == len(p["equity_curve"]) == len(p["drawdown_curve"])
        assert p["drawdown_curve"][0] == pytest.approx(0.0, abs=0.01)
        assert all(-100.0 <= dd <= 0.0 for dd in p["drawdown_curve"])

    # Independent ground-truth check on Boglehead 3-Fund over its 2011-01-28 .. end overlap
    b_dates, b_close, _, _, _ = load_aligned_price_matrix(["VTI", "VXUS", "BND"], db_path=tmp_db_path)
    assert b_dates[0] == "2011-01-28"
    w_map = {"VTI": 0.60, "VXUS": 0.20, "BND": 0.20}
    b_ret = np.zeros(len(b_dates), dtype=float)
    for sym, w in w_map.items():
        c = b_close[sym]
        r = np.zeros(len(b_dates), dtype=float)
        r[1:] = (c[1:] / c[:-1]) - 1.0
        b_ret += w * r
    eq = np.ones(len(b_dates), dtype=float) * 100.0
    eq[1:] = 100.0 * np.cumprod(1.0 + b_ret[1:])
    b_years = max(
        1.0 / 365.25,
        float((date.fromisoformat(b_dates[-1][:10]) - date.fromisoformat(b_dates[0][:10])).days) / 365.25,
    )
    expected_cagr = round(calculate_cagr(float(eq[-1]), 100.0, b_years) * 100.0, 2)
    expected_vol = round(calculate_annualized_volatility(eq, TRADING_DAYS_PER_YEAR), 2)
    expected_mdd = round(calculate_max_drawdown(eq) * 100.0, 2)
    assert bogle["cagr"] == pytest.approx(expected_cagr, abs=0.02)
    assert bogle["volatility_sigma"] == pytest.approx(expected_vol, abs=0.02)
    assert bogle["max_drawdown"] == pytest.approx(expected_mdd, abs=0.02)
    assert round(float(np.min(calculate_drawdown(eq) * 100.0)), 2) <= 0.0


def test_spy_1993_inception_not_truncated_by_2011_vxus(tmp_path: Path):
    """
    Verifies that when SPY history begins in 1993 in SQLite while VXUS begins in 2011,
    evaluate_portfolio_vs_alternatives starts the SPY Target Strategy in 1993 with >30 sample years.
    """
    db_file = tmp_path / "spy_1993.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)

    with get_db_connection(db_path=db_file, write=False) as conn:
        first_spy = conn.execute(
            "SELECT price_date, open_price, close_price, adj_close FROM market_prices WHERE ticker = 'SPY' ORDER BY price_date ASC LIMIT 1"
        ).fetchone()
    assert first_spy is not None

    # Build monotonic empirical-like daily bars for SPY from 1993-01-29 up to 1999-12-31
    pre_rows = []
    cur_dt = date(1993, 1, 29)
    end_pre_dt = date(1999, 12, 31)
    # Anchor price backwards smoothly to match the first 2000 bar
    trading_days = []
    while cur_dt <= end_pre_dt:
        if cur_dt.weekday() < 5:
            trading_days.append(cur_dt.isoformat())
        cur_dt += timedelta(days=1)

    target_2000_close = float(first_spy["adj_close"])
    daily_factor = 1.00035
    n_pre = len(trading_days)
    for idx, dt_str in enumerate(trading_days):
        px = round(target_2000_close / (daily_factor ** (n_pre - idx)), 4)
        pre_rows.append(("SPY", dt_str, px, px, px, 0.045))

    with get_db_connection(db_path=db_file, write=True) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            pre_rows,
        )

    res = evaluate_portfolio_vs_alternatives(
        target_sleeves=[{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        trend_rule="none",
        db_path=db_file,
        mc_runs=40,
    )
    badge = res["sample_basis_badge"]
    assert badge["start_date"] == "1993-01-29"
    assert badge["limiting_ticker"] == "SPY"
    assert badge["sample_years"] > 30.0

    by_name = {p["name"]: p for p in res["portfolios"]}
    assert by_name["Your Target Strategy"]["window_start"] == "1993-01-29"
    assert by_name["Boglehead 3-Fund"]["window_start"] == "2011-01-28"
    assert by_name["Boglehead 3-Fund"]["is_truncated_window"] is True
    assert by_name["Boglehead 3-Fund"]["limiting_ticker"] == "VXUS"


def test_shorter_target_strategy_slices_longer_benchmarks_and_isolates_fvi(tmp_db_path: Path):
    """
    1. When Target Strategy has a shorter history (100% AVUV starting 2019-09-26),
       all longer benchmarks (S&P 500, Classic 60/40, Boglehead 3-Fund) slice strictly
       to [2019-09-26 .. end_date] (`is_truncated_window is False`).
    2. When Target Strategy uses Buy & Hold (`none`) while `trend_rule="MMA"` is passed
       for benchmarks, Target Strategy `shared_fvi` stays 0 (starts 2000-01-03, not delayed
       by benchmark MMA warmup).
    """
    res_avuv = evaluate_portfolio_vs_alternatives(
        target_sleeves=[{"ticker": "AVUV", "target_weight_pct": 100.0, "trend_rule": "none"}],
        trend_rule="none",
        db_path=tmp_db_path,
        mc_runs=40,
    )
    badge_avuv = res_avuv["sample_basis_badge"]
    assert badge_avuv["start_date"] == "2019-09-26"
    assert badge_avuv["limiting_ticker"] == "AVUV"
    for p in res_avuv["portfolios"]:
        assert p["window_start"] == "2019-09-26"
        assert p["is_truncated_window"] is False
        assert p["window_note"] == ""

    # Benchmark trend warmup must not push back a Buy & Hold Target Strategy start date
    res_bh_vs_mma_bench = evaluate_portfolio_vs_alternatives(
        target_sleeves=[{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}],
        trend_rule="MMA",
        db_path=tmp_db_path,
        mc_runs=40,
    )
    assert res_bh_vs_mma_bench["sample_basis_badge"]["start_date"] == "2000-01-03"
    by_name = {p["name"]: p for p in res_bh_vs_mma_bench["portfolios"]}
    assert by_name["S&P 500"]["window_start"] > "2000-06-01"
    assert by_name["S&P 500"]["is_truncated_window"] is True
