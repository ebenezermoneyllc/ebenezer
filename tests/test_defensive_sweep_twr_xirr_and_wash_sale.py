"""
Anti-regression oracles and class-level guards for Milestone M2 (Batch 2D):
  - `P1-24` Part 2: `defensive_sweep_ticker` (t+1) conservation, ensemble sweep, pre-inception `^IRX` fallback,
    distinct BIL/SHV/TFLO/SHY/CASH/custom backtest + drift parity, Buy & Hold invariance, `/api/portfolio/backtest`.
  - `P0-17`: Textbook `Sortino` semi-deviation, `calculate_xirr` >90% branch suite, `calculate_twr_metrics`
    start-of-day inflow timing & `TX_TYPE_BALANCE_ADJUSTMENT` neutrality.
  - `P1-25`: `COALESCE(source, 'eod') = 'eod'` exclusion of `'archive_spot'` outliers across metadata, EOD API,
    actual returns `MAX(price_date)`, and fixed-income assumptions.
  - `P1-26`: Wash-sale `system_adjustment` exclusion and `fee` inclusion when `cost_basis_delta == 0.0`.
  - `P1-28`: Yahoo 429 vs. SimpleFIN polling isolation, 60s retry-storm prevention, and non-sticky `treas_refreshed`.
  - `P1-27`, `P2-07`, `P2-08`, `P2-09`, `P2-11` (Python): Pruned dead-code guards and preserved live endpoints/helpers.
"""
from ebenezer.finance.date_utils import NYSE_TZ, eastern_today

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import math
from pathlib import Path
import sqlite3
import time
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import pytest

from ebenezer import market_data as md_mod
from ebenezer.config import (
    ColumnNames,
    PRIMARY_PORTFOLIO_ID,
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_MA,
)
from ebenezer.database import (
    create_account,
    create_transaction,
    get_db_connection,
    get_system_state,
    reconcile_account,
    replace_portfolio_sleeves,
    update_user_profile,
)
from ebenezer.finance import plan_assumptions as pa_mod
from ebenezer.finance import trade_engine as te_mod
from ebenezer.finance.core import (
    calculate_sortino_ratio,
    calculate_twr_metrics,
    calculate_xirr,
)
from ebenezer.finance.allocation_drift import build_allocation_drift_table
from ebenezer.finance.portfolio_engine import (
    compute_actual_portfolio_returns,
    compute_wash_sale_exposure,
    evaluate_portfolio_vs_alternatives,
    evaluate_retirement_return_basis,
)
from ebenezer.main import app
from ebenezer.models import EnsembleParams, StrategyParams, TradeType
from ebenezer.scheduler import evaluate_and_run_due_polls, reset_simplefin_poll_state
from ebenezer.secrets_store import (
    resolve_datafile_slug_for_db_path,
    set_simplefin_access_url,
)
from ebenezer.snapshot_sync import build_complete_dashboard_payload
from ebenezer.ticker_metadata import (
    compute_ticker_quantitative_profile,
    generate_or_refresh_ticker_metadata,
)


def _seed_synthetic_eod_ticker(
    db_path: Path,
    ticker: str,
    *,
    num_bars: int = 120,
    start_date: str = "2020-01-02",
    daily_return: float = 0.0005,
    source: str = "eod",
    base_price: float = 100.0,
) -> None:
    """Seeds synthetic trading-day bars into `market_prices` for isolated unit checks."""
    d0 = date.fromisoformat(start_date)
    rows = []
    px = float(base_price)
    cur_d = d0
    while len(rows) < num_bars:
        if cur_d.weekday() < 5:
            op = px
            cl = px * (1.0 + daily_return)
            rows.append((ticker, cur_d.isoformat(), op, cl, cl, 0.04, source))
            px = cl
        cur_d += timedelta(days=1)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


# ---------------------------------------------------------------------------
# P1-24 Part 2: Defensive Sweep (t+1) Conservation, Multi-Asset & API Oracles
# ---------------------------------------------------------------------------
def test_trade_engine_defensive_sweep_tplus1_conservation_and_ensemble() -> None:
    """
    When defensive asset D == risky asset R (slippage=0, tax=0), switching between R and D
    via Next-Day Open (t+1) `ca_open_to_close_returns`, `ca_returns`, and `ca_close_to_open_returns`
    must conserve wealth identically to Buy & Hold on R within 1e-12, and propagate across ensembles.
    """
    dates = pd.bdate_range("2020-01-02", periods=60)
    rng = np.random.default_rng(2026)
    opens = np.empty(len(dates), dtype=float)
    closes = np.empty(len(dates), dtype=float)
    px = 100.0
    for i in range(len(dates)):
        op = px * (1.0 + float(rng.normal(0.0, 0.004)))
        cl = op * (1.0 + float(rng.normal(0.0004, 0.008)))
        opens[i] = op
        closes[i] = cl
        px = cl

    # Inject a pronounced drawdown and recovery to force multiple signal flips on MA(3, 10)
    opens[22:34] *= 0.78
    closes[22:34] *= 0.77
    opens[34:] *= 1.15
    closes[34:] *= 1.16

    df = pd.DataFrame(
        {
            ColumnNames.DATE: dates,
            ColumnNames.ADJ_OPEN: opens,
            ColumnNames.ADJ_CLOSE: closes,
            ColumnNames.ADJ_LOW: np.minimum(opens, closes),
            ColumnNames.RISK_FREE_INTEREST_RATE: np.full(len(dates), 4.0),
        }
    )
    df.attrs["ticker"] = "RISK_EQ"
    df.attrs["category"] = "stock-etfs"

    ca_returns = {}
    ca_holdings = {}
    ca_o2c = {}
    ca_c2o = {}
    for idx, ts in enumerate(dates):
        d_obj = ts.date()
        ca_holdings[d_obj] = "RISK_EQ"
        ca_o2c[d_obj] = (closes[idx] / opens[idx]) - 1.0
        if idx > 0:
            ca_returns[d_obj] = (closes[idx] / closes[idx - 1]) - 1.0
            ca_c2o[d_obj] = (opens[idx] / closes[idx - 1]) - 1.0

    fvi = 10
    bh_params = StrategyParams(
        strategy_id=STRATEGY_BUY_AND_HOLD,
        ma_short=0,
        ma_long=0,
        stop_loss=0.0,
        slippage_rate=0.0,
        short_term_tax_rate=0.0,
        long_term_tax_rate=0.0,
    )
    ma_params = StrategyParams(
        strategy_id=STRATEGY_MA,
        ma_short=3,
        ma_long=10,
        stop_loss=0.0,
        slippage_rate=0.0,
        short_term_tax_rate=0.0,
        long_term_tax_rate=0.0,
    )

    res_bh = te_mod.simulate_backtest(df, bh_params, initial_capital=1.0, force_fvi=fvi)
    res_sw = te_mod.simulate_backtest(
        df,
        ma_params,
        initial_capital=1.0,
        force_fvi=fvi,
        ca_returns=ca_returns,
        ca_holdings=ca_holdings,
        ca_open_to_close_returns=ca_o2c,
        ca_close_to_open_returns=ca_c2o,
    )
    # Must have actually entered & exited risky asset at least once to test transitions
    completed = [t for t in res_sw.trades if t.trade_type == TradeType.COMPLETED]
    assert len(completed) >= 1
    # When D == R with zero slippage and zero tax, every bar from fvi onward compounds identically to R
    expected_from_fvi = closes[fvi:] / closes[fvi - 1]
    np.testing.assert_allclose(res_sw.equity_curve[fvi:], expected_from_fvi, rtol=1e-12, atol=1e-12)
    # Also identical to Buy & Hold if Buy & Hold uses D == R during its initial pre-entry bar
    res_bh_ca = te_mod.simulate_backtest(
        df,
        bh_params,
        initial_capital=1.0,
        force_fvi=fvi,
        ca_returns=ca_returns,
        ca_holdings=ca_holdings,
        ca_open_to_close_returns=ca_o2c,
        ca_close_to_open_returns=ca_c2o,
    )
    np.testing.assert_allclose(res_sw.equity_curve[fvi:], res_bh_ca.equity_curve[fvi:], rtol=1e-12, atol=1e-12)

    # Ensemble sweep propagation & PENDING_SELL target_cash_sleeve check
    ens_prices = np.concatenate([np.linspace(100.0, 150.0, len(dates) - 1), [50.0]])
    df_exit = pd.DataFrame(
        {
            ColumnNames.DATE: dates,
            ColumnNames.ADJ_OPEN: ens_prices,
            ColumnNames.ADJ_CLOSE: ens_prices,
            ColumnNames.ADJ_LOW: ens_prices,
            ColumnNames.RISK_FREE_INTEREST_RATE: np.full(len(dates), 4.0),
        }
    )
    df_exit.attrs["ticker"] = "RISK_EQ"
    df_exit.attrs["category"] = "stock-etfs"
    ens = [
        EnsembleParams(strategy_id="MMA_1", weight=1.0 / 3.0, params=StrategyParams(strategy_id=STRATEGY_MA, ma_short=2, ma_long=5, stop_loss=0.9)),
        EnsembleParams(strategy_id="MMA_2", weight=1.0 / 3.0, params=StrategyParams(strategy_id=STRATEGY_MA, ma_short=3, ma_long=8, stop_loss=0.9)),
        EnsembleParams(strategy_id="MMA_3", weight=1.0 / 3.0, params=StrategyParams(strategy_id=STRATEGY_MA, ma_short=4, ma_long=12, stop_loss=0.9)),
    ]
    res_ens_ca = te_mod.simulate_ensemble_backtest(
        df_exit,
        ens,
        ca_returns=ca_returns,
        ca_holdings=ca_holdings,
        ca_open_to_close_returns=ca_o2c,
        ca_close_to_open_returns=ca_c2o,
    )
    res_ens_irx = te_mod.simulate_ensemble_backtest(df_exit, ens)
    assert res_ens_ca.equity_curve[-1] != pytest.approx(res_ens_irx.equity_curve[-1], rel=1e-4)
    pending_sells = [t for t in res_ens_ca.trades if t.trade_type == TradeType.PENDING_SELL]
    assert pending_sells and all(t.target_cash_sleeve == "RISK_EQ" for t in pending_sells)


def test_defensive_sweep_ticker_portfolio_engine_and_backtest_api(empty_db_path: Path) -> None:
    """
    Verifies:
      1. `SPY` + `TFLO` (`2014+`) on MMA retains full `2000+` sample (`limiting_ticker == 'SPY'`,
         `^IRX` pre-inception fallback, `TFLO` post-inception).
      2. Distinct CAGR / volatility / growth_of_10000 across `BIL`, `SHV`, `TFLO`, `SHY`, `CASH`, and custom `CSWP`.
      3. Buy & Hold (`none`) stays 100% invariant across all sweep tickers (`window_start == '2000-01-03'`).
      4. Explicit non-`'CASH'` per-sleeve override (`'SHY'`) overrides global `defensive_sweep_ticker`,
         while `'CASH'`/unset on trend sleeves resolves to `user_profile.defensive_sweep_ticker` in both
         simulations and `build_allocation_drift_table`.
      5. `GET /api/portfolio/backtest` returns 200 with active `defensive_sweep_ticker` and 400 on invalid / <30 bars.
    """
    _seed_synthetic_eod_ticker(empty_db_path, "CSWP", num_bars=60, start_date="2024-01-02", daily_return=0.0025)
    _seed_synthetic_eod_ticker(empty_db_path, "TINY29", num_bars=29, start_date="2025-01-02", daily_return=0.001)

    # 1. Pre-inception ^IRX fallback + distinct metrics across BIL / SHV / TFLO / SHY / CASH / CSWP
    mma_sleeves = [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "MMA"}]
    results_by_sweep = {}
    for sweep in ("BIL", "SHV", "TFLO", "SHY", "CASH", "CSWP"):
        res = evaluate_portfolio_vs_alternatives(
            target_sleeves=mma_sleeves,
            defensive_sweep_ticker=sweep,
            db_path=empty_db_path,
        )
        assert res["defensive_sweep_ticker"] == sweep
        assert res["sample_basis_badge"]["defensive_sweep_ticker"] == sweep
        tgt_row = res["portfolios"][0]
        assert tgt_row["limiting_ticker"] == "SPY"
        assert tgt_row["window_start"] < "2002-01-01"  # Never truncated to BIL 2007 or TFLO 2014 or CSWP 2024
        assert res["target_sleeves"][0]["defensive_ticker"] == sweep
        assert res["allocation_drift"]["rows"][0]["defensive_ticker"] == sweep
        results_by_sweep[sweep] = tgt_row

    # Every sweep ticker must produce a distinct terminal wealth / return profile
    terminal_vals = {r["growth_of_10000"][-1] for r in results_by_sweep.values()}
    assert len(terminal_vals) == len(results_by_sweep)

    # 2. Buy & Hold 100% invariance across all defensive_sweep_ticker choices
    bh_sleeves = [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "none"}]
    bh_bil = evaluate_portfolio_vs_alternatives(target_sleeves=bh_sleeves, defensive_sweep_ticker="BIL", db_path=empty_db_path)
    bh_tflo = evaluate_portfolio_vs_alternatives(target_sleeves=bh_sleeves, defensive_sweep_ticker="TFLO", db_path=empty_db_path)
    bh_cash = evaluate_portfolio_vs_alternatives(target_sleeves=bh_sleeves, defensive_sweep_ticker="CASH", db_path=empty_db_path)
    for bh_res in (bh_bil, bh_tflo, bh_cash):
        assert bh_res["portfolios"][0]["window_start"] == "2000-01-03"
        assert bh_res["portfolios"][0]["limiting_ticker"] == "SPY"
        assert bh_res["portfolios"][0]["cagr"] == bh_bil["portfolios"][0]["cagr"]
        assert bh_res["portfolios"][0]["volatility_sigma"] == bh_bil["portfolios"][0]["volatility_sigma"]
        assert bh_res["portfolios"][0]["growth_of_10000"] == bh_bil["portfolios"][0]["growth_of_10000"]
        assert bh_res["target_sleeves"][0]["defensive_ticker"] == "CASH"

    # 3. Explicit per-sleeve "SHY" override preserved over global "BIL"
    ovr_res = evaluate_portfolio_vs_alternatives(
        target_sleeves=[
            {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "MA", "defensive_ticker": "SHY"},
            {"ticker": "QQQ", "target_weight_pct": 40.0, "trend_rule": "MA", "defensive_ticker": "CASH"},
        ],
        defensive_sweep_ticker="BIL",
        db_path=empty_db_path,
    )
    by_t_ovr = {s["ticker"]: s for s in ovr_res["target_sleeves"]}
    assert by_t_ovr["SPY"]["defensive_ticker"] == "SHY"
    assert by_t_ovr["QQQ"]["defensive_ticker"] == "BIL"

    drift_direct = build_allocation_drift_table(
        sleeves=[
            {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "MA", "defensive_ticker": "SHY"},
            {"ticker": "QQQ", "target_weight_pct": 40.0, "trend_rule": "MA", "defensive_ticker": "CASH"},
        ],
        latest_signals={("SPY", "MA"): 1.0, ("QQQ", "MA"): 0.0},
        rule_details_map={},
        actual_register_weights={"SPY": 0.6, "QQQ": 0.4},
        ticker_dollars={"SPY": 60_000.0, "QQQ": 40_000.0},
        liquid_net_worth=100_000.0,
        is_user_defined=True,
        defensive_sweep_ticker="TFLO",
    )
    drift_rows = {r["ticker"]: r for r in drift_direct["rows"]}
    assert drift_rows["SPY"]["defensive_ticker"] == "SHY"
    assert drift_rows["QQQ"]["defensive_ticker"] == "TFLO"
    assert drift_direct["defensive_sweep_ticker"] == "TFLO"

    # 4. Retirement basis & snapshot_sync forwarding
    ret_shv = evaluate_retirement_return_basis(
        retirement_return_basis="target_strategy",
        target_sleeves=mma_sleeves,
        defensive_sweep_ticker="SHV",
        db_path=empty_db_path,
    )
    assert ret_shv["defensive_sweep_ticker"] == "SHV"
    assert ret_shv["historical_cagr_pct"] == pytest.approx(results_by_sweep["SHV"]["cagr"], abs=1e-9)

    replace_portfolio_sleeves(
        [{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "MMA", "defensive_ticker": "CASH"}],
        db_path=empty_db_path,
        portfolio_id=PRIMARY_PORTFOLIO_ID,
    )
    update_user_profile({"defensive_sweep_ticker": "TFLO", "retirement_return_basis": "target_strategy"}, db_path=empty_db_path)
    snap = build_complete_dashboard_payload(db_path=empty_db_path)
    pva_widget = snap["widgets"]["portfolio_vs_alternatives"]
    assert pva_widget["portfolios"][0]["cagr"] == pytest.approx(
        results_by_sweep["TFLO"]["cagr"], abs=1e-9
    )
    assert snap["retirement_basis"]["defensive_sweep_ticker"] == "TFLO"
    assert snap["retirement_basis"]["historical_cagr_pct"] == pytest.approx(
        results_by_sweep["TFLO"]["cagr"], abs=1e-9
    )

    # 5. API /api/portfolio/backtest 200 & 400 validation
    with TestClient(app) as client:
        r_shv = client.get("/api/portfolio/backtest", params={"defensive_sweep_ticker": "SHV"})
        r_cswp = client.get("/api/portfolio/backtest", params={"defensive_sweep_ticker": "CSWP"})
        assert r_shv.status_code == 200 and r_cswp.status_code == 200
        assert r_shv.json()["defensive_sweep_ticker"] == "SHV"
        assert r_cswp.json()["defensive_sweep_ticker"] == "CSWP"
        assert r_shv.json()["series"][0]["metrics"]["cagr"] != r_cswp.json()["series"][0]["metrics"]["cagr"]

        for bad_q in ("MD_BAD", "BAD!SYM", "123456789", "TINY29"):
            r_bad = client.get("/api/portfolio/backtest", params={"defensive_sweep_ticker": bad_q})
            assert r_bad.status_code == 400


# ---------------------------------------------------------------------------
# P0-17: Sortino Semi-Deviation, XIRR >90% Branches & TWR/Balance Adjustment
# ---------------------------------------------------------------------------
def test_sortino_semi_deviation_and_xirr_branch_oracles(empty_db_path: Path) -> None:
    """
    Verifies textbook Sortino target-zero semi-deviation across all N periods and comprehensive
    branch coverage of `calculate_xirr` (>90% branches).
    """
    # 1. Sortino textbook oracles
    assert calculate_sortino_ratio(np.array([0.01]), 0.0, 252) == 0.0
    assert calculate_sortino_ratio(np.array([0.01, 0.02, 0.03]), 0.0, 252) == 0.0

    const_neg = np.array([-0.02, -0.02, -0.02])
    assert calculate_sortino_ratio(const_neg, 0.0, 252) == pytest.approx(-math.sqrt(252), rel=1e-12)

    mixed = np.array([0.02, -0.01, 0.03, -0.02, 0.01, -0.03])
    rf_ann = 0.04
    per_rf = math.pow(1.0 + rf_ann, 1.0 / 252.0) - 1.0
    ex = mixed - per_rf
    dd_exp = math.sqrt(float(np.mean(np.minimum(ex, 0.0) ** 2)))
    expected_sortino = (float(np.mean(ex)) / dd_exp) * math.sqrt(252.0)
    assert calculate_sortino_ratio(mixed, rf_ann, 252) == pytest.approx(expected_sortino, rel=1e-12)

    # 2. calculate_xirr branch suite
    with pytest.raises(ValueError, match="equal-length"):
        calculate_xirr(["2025-01-01"], [-100.0, 110.0])
    assert calculate_xirr(["2025-01-01"], [-100.0]) is None
    with pytest.raises(ValueError, match="Non-finite"):
        calculate_xirr(["2025-01-01", "2026-01-01"], [-100.0, float("nan")])
    with pytest.raises(ValueError, match="Non-finite"):
        calculate_xirr(["2025-01-01", "2026-01-01"], [-100.0, float("inf")])

    # Tiny zero flows ignored -> < 2 distinct flows -> None
    assert calculate_xirr(["2025-01-01", "2026-01-01"], [-100.0, 0.0]) is None
    # Same-day net zero -> None
    assert calculate_xirr(["2025-01-01", "2025-01-01", "2026-01-01"], [-100.0, 100.0, 50.0]) is None
    # Same-sign flows -> None
    assert calculate_xirr(["2025-01-01", "2026-01-01"], [-100.0, -50.0]) is None
    # Zero span days (identical distinct-entry dates after aggregation cannot occur, but 2 entries same day) -> None
    assert calculate_xirr(["2025-01-01", "2025-01-01"], [-100.0, 100.0]) is None

    # Standard Newton convergence (2024 is a 366-day leap year -> exact 365.25 exponent)
    r_std = calculate_xirr(["2024-01-01", "2025-01-01"], [-1000.0, 1150.0])
    expected_std = (1150.0 / 1000.0) ** (365.25 / 366.0) - 1.0
    assert r_std is not None and r_std == pytest.approx(expected_std, abs=1e-7)

    # Extreme negative return r ≈ -0.95 (forces Newton clamp + scan grid + 80-step bisection)
    r_crash = calculate_xirr(["2024-01-01", "2025-01-01"], [-1000.0, 50.0])
    assert r_crash is not None and r_crash == pytest.approx(-0.95, abs=1e-3)

    # High positive return r > 10 (hits upper Newton clamp / scan grid)
    r_boom = calculate_xirr(["2024-01-01", "2025-01-01"], [-100.0, 1500.0])
    assert r_boom is not None and r_boom == pytest.approx(14.0, abs=0.1)

    # Multi-year exact root with intermediate cash flows hitting grid/bisection cleanly
    r_multi = calculate_xirr(
        ["2020-01-01", "2020-01-01", "2021-01-01", "2022-01-01"],
        [-500.0, -500.0, 2000.0, -10.0],
    )
    assert r_multi is not None and math.isfinite(r_multi)

    # Non-bracketable extreme drop (< -0.9999) returns None cleanly
    assert calculate_xirr(["2024-01-01", "2025-01-01"], [-1e9, 1.0]) is None

    # Zero-derivative at r=0.08 -> breaks Newton (L468) -> enters scan_grid + 80-step bisection
    cf1_bis = 200.0
    cf2_bis = -100.0 * (1.08 ** 4)
    r_bis = calculate_xirr(
        [date(2020, 1, 1), date(2024, 1, 1), date(2028, 1, 1)],
        [-50.0, cf1_bis, cf2_bis],
    )
    assert r_bis is not None and math.isfinite(r_bis)

    # Zero-derivative at r=0.08 with exact grid root r=-0.50 -> hits scan_grid exact match (L510)
    cf0_grid = -(cf1_bis * (0.5 ** -4) + cf2_bis * (0.5 ** -8))
    r_grid = calculate_xirr(
        ["2020-01-01", "2024-01-01", "2028-01-01"],
        [cf0_grid, cf1_bis, cf2_bis],
    )
    assert r_grid == pytest.approx(-0.50, abs=1e-9)

    # Upper Newton clamp r_next > 100.0 (L474)
    r_upper = calculate_xirr(["2020-01-01", "2024-01-01"], [-1.0, 1e6])
    assert r_upper is not None and r_upper == pytest.approx(10.0 ** 1.5 - 1.0, rel=1e-4)

    # Exact -0.9999 grid boundary hit (L506)
    r_floor = calculate_xirr(
        ["2020-01-01", "2021-01-01"],
        [-100.0, 100.0 * ((1.0 - 0.9999) ** (366.0 / 365.25))],
    )
    assert r_floor == pytest.approx(-0.9999, abs=1e-9)


def test_twr_start_of_day_inflow_and_balance_adjustment_neutrality(empty_db_path: Path) -> None:
    """
    Verifies:
      1. Intraday large deposit + -1% close (`v_prev=500, cf_t=100_000, v_curr=99_495`) yields `-1.0%` TWR
         (never `-100%` wipeout), and withdrawals keep `(v_curr - cf_t)/v_prev - 1`.
      2. Positive & negative `TX_TYPE_BALANCE_ADJUSTMENT` entries in `compute_actual_portfolio_returns`
         are treated as external cash flows (`dollar_gain == 0.0`, `twr_pct == 0.0`).
    """
    twr_dep = calculate_twr_metrics(
        ["2025-01-02", "2025-01-03"],
        [500.0, 99_495.0],
        [0.0, 100_000.0],
        annualize_when_ge_365=False,
    )
    assert twr_dep["twr_pct"] == pytest.approx(-1.0, abs=1e-6)
    assert twr_dep["cumulative_return_pct"] == pytest.approx(-1.0, abs=1e-6)

    twr_wd = calculate_twr_metrics(
        ["2025-01-02", "2025-01-03"],
        [100_000.0, 88_000.0],
        [0.0, -20_000.0],
        annualize_when_ge_365=False,
    )
    assert twr_wd["twr_pct"] == pytest.approx(8.0, abs=1e-6)

    # Live register balance_adjustment neutrality
    with closing(sqlite3.connect(empty_db_path)) as conn:
        spy_dates = [
            str(r[0])
            for r in conn.execute(
                "SELECT price_date FROM market_prices WHERE ticker='SPY' AND COALESCE(source,'eod')='eod' ORDER BY price_date DESC LIMIT 20"
            ).fetchall()
        ]
    spy_dates = list(reversed(spy_dates))
    brok = create_account("Brokerage", "taxable", owner="person_1", db_path=empty_db_path)
    create_transaction(
        brok["id"],
        spy_dates[0],
        "Opening Cash",
        10_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        brok["id"],
        spy_dates[5],
        "Reconcile Adjustment (+)",
        25_000.0,
        tx_type="balance_adjustment",
        category="adjustment",
        db_path=empty_db_path,
    )
    create_transaction(
        brok["id"],
        spy_dates[10],
        "Reconcile Adjustment (-)",
        -5_000.0,
        tx_type="balance_adjustment",
        category="adjustment",
        db_path=empty_db_path,
    )
    ret_res = compute_actual_portfolio_returns(db_path=empty_db_path, as_of_date=spy_dates[-1])
    max_win = ret_res["all_accounts"]["windows"]["max"]
    port_row = max_win["comparison"][0]
    assert port_row["starting_value"] == pytest.approx(10_000.0, abs=0.01)
    assert port_row["net_contributions"] == pytest.approx(20_000.0, abs=0.01)
    assert port_row["ending_value"] == pytest.approx(30_000.0, abs=0.01)
    assert port_row["dollar_gain"] == pytest.approx(0.0, abs=0.01)
    assert port_row["twr_pct"] == pytest.approx(0.0, abs=0.01)


# ---------------------------------------------------------------------------
# P1-25: COALESCE(source, 'eod') = 'eod' Filtering Across All 4 Modules
# ---------------------------------------------------------------------------
def test_eod_source_filtering_excludes_archive_spot_outliers(empty_db_path: Path, tmp_path: Path) -> None:
    """
    Verifies `'archive_spot'` spikes and future spot quotes never pollute:
      1. `compute_ticker_quantitative_profile`
      2. `generate_or_refresh_ticker_metadata` (`SPOTONLY` preservation)
      3. `GET /api/market-feed/eod`
      4. `compute_actual_portfolio_returns` `as_of_date`
      5. `plan_assumptions._query_db_fi_signature` and `_load_empirical_fixed_income_raw`
    """
    _seed_synthetic_eod_ticker(empty_db_path, "EODTEST", num_bars=60, start_date="2024-01-02", daily_return=0.001)
    baseline_prof = compute_ticker_quantitative_profile("EODTEST", db_path=empty_db_path)
    base_fi_raw = pa_mod._load_empirical_fixed_income_raw(db_path=empty_db_path)

    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        base_fi_sig = pa_mod._query_db_fi_signature(conn)
        eod_max_spy = str(
            conn.execute(
                "SELECT MAX(price_date) FROM market_prices WHERE COALESCE(source,'eod')='eod'"
            ).fetchone()[0]
        )

    # Inject 10x archive_spot spikes on non-trading dates + future archive_spot date + archive_spot-only SPOTONLY
    with closing(sqlite3.connect(empty_db_path)) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES (?, ?, ?, ?, ?, ?, 'archive_spot')",
            [
                ("EODTEST", "2024-05-04", 9999.0, 9999.0, 9999.0, 0.04),
                ("SPY", "2024-05-04", 9999.0, 9999.0, 9999.0, 0.04),
                ("SPOTONLY", "2024-06-03", 50.0, 50.0, 50.0, 0.04),
                ("SPOTONLY", "2099-01-05", 55.0, 55.0, 55.0, 0.04),
                ("BND", "2024-05-04", 9999.0, 9999.0, 9999.0, 0.04),
            ],
        )
        conn.commit()

    # 1. Profile unaffected
    after_prof = compute_ticker_quantitative_profile("EODTEST", db_path=empty_db_path)
    assert after_prof == baseline_prof

    # 2. Metadata preserves SPOTONLY baseline instead of wiping to N/A
    meta_file = tmp_path / "ticker_metadata.json"
    meta_file.write_text(
        '{"SPOTONLY": {"name": "Spot Only Fund", "class": "Stock", "vol": 12.0, "beta": 0.9, "max_dd": -15.0, "yrs": 5.0}}',
        encoding="utf-8",
    )
    refreshed_meta = generate_or_refresh_ticker_metadata(
        db_path=empty_db_path,
        metadata_path=meta_file,
        extra_tickers=["EODTEST", "SPOTONLY"],
    )
    assert refreshed_meta["SPOTONLY"]["vol"] == 12.0
    assert refreshed_meta["SPOTONLY"]["beta"] == 0.9

    # 3. /api/market-feed/eod in offline mode ignores archive_spot
    with TestClient(app) as client:
        r_eod = client.get("/api/market-feed/eod", params={"tickers": "EODTEST"})
        assert r_eod.status_code == 200
        bars = r_eod.json()["tickers"]["EODTEST"]
        assert all(b[0] != "2024-05-04" for b in bars)
        assert len(bars) == 60
        r_spot = client.get("/api/market-feed/eod", params={"tickers": "SPOTONLY"})
        assert r_spot.status_code == 400

    # 4. compute_actual_portfolio_returns caps as_of_date at EOD max, not 2099-01-05 archive_spot
    brok = create_account("Brokerage", "taxable", db_path=empty_db_path)
    create_transaction(brok["id"], "2024-01-02", "Open", 1000.0, tx_type="opening_cash", category="opening", db_path=empty_db_path)
    ret_res = compute_actual_portfolio_returns(db_path=empty_db_path, as_of_date=None)
    assert ret_res["as_of_date"] <= eod_max_spy or ret_res["as_of_date"] == date.today().isoformat()
    assert ret_res["as_of_date"] != "2099-01-05"

    # 5. plan_assumptions ignores archive_spot on BND
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        after_fi_sig = pa_mod._query_db_fi_signature(conn)
    assert after_fi_sig == base_fi_sig
    pa_mod._EMPIRICAL_FI_CACHE.clear()
    after_fi_raw = pa_mod._load_empirical_fixed_income_raw(db_path=empty_db_path)
    assert after_fi_raw["bnd_nom_cagr_dec"] == pytest.approx(base_fi_raw["bnd_nom_cagr_dec"], abs=1e-12)


# ---------------------------------------------------------------------------
# P1-26: Wash-Sale Precision (`system_adjustment` & Fee with cb_d == 0)
# ---------------------------------------------------------------------------
def test_wash_sale_excludes_system_adjustment_and_includes_fee(empty_db_path: Path) -> None:
    """
    Verifies:
      1. Reconcile `entry_source='system_adjustment'` shares_in does NOT trigger 30d wash-sale purchase flag,
         while manual `buy` DOES.
      2. When `cost_basis_delta == 0.0` and `fee > 0`, `fee` increases cost basis and reduces net sale proceeds,
         flipping a borderline gain into a realized loss (`< -$0.01`) for Case 2 / Case 3b.
    """
    today_dt = eastern_today()
    today_iso = today_dt.isoformat()
    buy_dt = (today_dt - timedelta(days=10)).isoformat()
    sale_dt = (today_dt - timedelta(days=5)).isoformat()

    taxable = create_account("Taxable", "taxable", owner="person_1", db_path=empty_db_path)
    _seed_synthetic_eod_ticker(empty_db_path, "WSTEST", num_bars=40, start_date=(today_dt - timedelta(days=60)).isoformat(), base_price=90.0, daily_return=0.0)

    # Buy 10 shares at $100 with price drop to $90 -> unrealized loss
    create_transaction(
        taxable["id"],
        buy_dt,
        "Initial Buy",
        -1000.0,
        tx_type="buy",
        category="investment",
        ticker="WSTEST",
        shares_delta=10.0,
        price_per_share=100.0,
        db_path=empty_db_path,
    )
    # Reconcile inserts a system_adjustment shares_in within 30 days
    reconcile_account(
        account_id=taxable["id"],
        target_cash_balance=0.0,
        target_positions=[{"ticker": "WSTEST", "target_shares": 12.0}],
        as_of_date=today_iso,
        use_opening_date=False,
        db_path=empty_db_path,
    )
    # Override the initial buy posted_date > 31 days ago so ONLY the system_adjustment is within 30 days
    old_dt = (today_dt - timedelta(days=45)).isoformat()
    with closing(sqlite3.connect(empty_db_path)) as conn:
        conn.execute(
            "UPDATE transactions SET posted_date = ? WHERE payee = 'Initial Buy'",
            (old_dt,),
        )
        conn.commit()

    ws_sys_only = compute_wash_sale_exposure(
        db_path=empty_db_path,
        trade_highlights=[{"ticker": "WSTEST", "action": "SELL", "latest_signal_pct": 0.0}],
        as_of_date=today_iso,
    )
    assert ws_sys_only["highlight_flags_by_ticker"] == {}
    assert ws_sys_only["position_flags_by_key"] == {}

    # Positive control: manual reinvest_div within 30d triggers Case 1 + Case 3a
    create_transaction(
        taxable["id"],
        buy_dt,
        "Manual DRIP",
        0.0,
        tx_type="reinvest_div",
        category="dividend",
        ticker="WSTEST",
        shares_delta=0.25,
        price_per_share=90.0,
        db_path=empty_db_path,
    )
    ws_manual = compute_wash_sale_exposure(
        db_path=empty_db_path,
        trade_highlights=[{"ticker": "WSTEST", "action": "SELL", "latest_signal_pct": 0.0}],
        as_of_date=today_iso,
    )
    assert "WSTEST" in ws_manual["highlight_flags_by_ticker"]
    assert f"{taxable['id']}:WSTEST" in ws_manual["position_flags_by_key"]

    # Now add a real buy with cost_basis_delta=0.0 and fee=25.0 for FEEZ, then sell at flat price with fee=25.0 -> -$50 loss
    _seed_synthetic_eod_ticker(empty_db_path, "FEEZ", num_bars=40, start_date=(today_dt - timedelta(days=60)).isoformat(), base_price=100.0, daily_return=0.0)
    create_transaction(
        taxable["id"],
        old_dt,
        "Buy FEEZ",
        -1000.0,
        tx_type="buy",
        category="investment",
        ticker="FEEZ",
        shares_delta=10.0,
        price_per_share=100.0,
        fee=25.0,
        db_path=empty_db_path,
    )
    create_transaction(
        taxable["id"],
        sale_dt,
        "Sell FEEZ",
        975.0,
        tx_type="sell",
        category="investment",
        ticker="FEEZ",
        shares_delta=-10.0,
        price_per_share=100.0,
        fee=25.0,
        db_path=empty_db_path,
    )
    # Zero cost_basis_delta explicitly in SQL to verify fallback path uses sh_d * px + fee
    with closing(sqlite3.connect(empty_db_path)) as conn:
        conn.execute("UPDATE transactions SET cost_basis_delta = 0.0, amount = -1000.0 WHERE payee = 'Buy FEEZ'")
        conn.execute("UPDATE transactions SET amount = 0.0 WHERE payee = 'Sell FEEZ'")
        conn.commit()

    ws_fee = compute_wash_sale_exposure(
        db_path=empty_db_path,
        trade_highlights=[{"ticker": "FEEZ", "action": "BUY", "latest_signal_pct": 100.0}],
        as_of_date=today_iso,
    )
    assert len(ws_fee["active_cooling_off_windows"]) == 1
    assert ws_fee["active_cooling_off_windows"][0]["ticker"] == "FEEZ"
    assert ws_fee["active_cooling_off_windows"][0]["realized_loss"] == pytest.approx(-50.0, abs=0.01)
    assert "FEEZ" in ws_fee["highlight_flags_by_ticker"]
    assert ws_fee["highlight_flags_by_ticker"]["FEEZ"]["case"] == "case_2_buy_after_loss_sale"


# ---------------------------------------------------------------------------
# P1-28: Yahoo 429 vs. SimpleFIN Isolation, Retry-Storm Guard & Sticky FRED
# ---------------------------------------------------------------------------
def test_scheduler_yahoo_429_simplefin_isolation_and_retry_storm_guard(empty_db_path: Path) -> None:
    """
    Verifies:
      1. Yahoo 429 cooldown skips `trigger_market_poll` while still running `sync_simplefin_transactions` once,
         and skips subsequent +60s ticks without retrying SimpleFIN every minute.
      2. SimpleFIN-only errors (`yahoo=False, treas=False, simplefin=True`) enter a 15-minute cooldown
         without bumping `last_market_poll_at`, retry after 900s, and respect `force_market=True`.
    """
    reset_simplefin_poll_state()
    md_mod.reset_yahoo_rate_limit_state()
    chk = create_account("Checking", "checking", db_path=empty_db_path)
    with closing(sqlite3.connect(empty_db_path)) as conn:
        conn.execute("UPDATE accounts SET simplefin_account_id = 'sf-acct-1' WHERE id = ?", (chk["id"],))
        conn.commit()
    sfin_slug = resolve_datafile_slug_for_db_path(db_path=empty_db_path)
    set_simplefin_access_url(sfin_slug, "https://example.invalid/sfin-token")

    t0 = datetime(2026, 12, 8, 17, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    with closing(sqlite3.connect(empty_db_path)) as conn:
        conn.execute(
            "UPDATE system_state SET last_market_poll_at = ? WHERE id = 1",
            ((t0 - timedelta(hours=2)).isoformat(),),
        )
        conn.commit()

    # Case 1: Yahoo 429 active + SimpleFIN ready -> runs SimpleFIN once, skips Yahoo, no 60s repeat
    update_user_profile(
        {
            "enable_simplefin": True,
            "market_poll_interval": "Daily",
            "daily_update_time": "16:30",
            "projection_poll_interval": "Manual",
        },
        db_path=empty_db_path,
    )
    md_mod._trip_yahoo_rate_limit(900.0)
    with (
        patch("ebenezer.scheduler.trigger_market_poll") as mock_mkt,
        patch("ebenezer.scheduler.sync_simplefin_transactions", return_value={"inserted": 1}) as mock_sf,
    ):
        res1 = evaluate_and_run_due_polls(db_path=empty_db_path, now_utc=t0)
        res2 = evaluate_and_run_due_polls(db_path=empty_db_path, now_utc=t0 + timedelta(seconds=60))
    assert res1["market_polled"] is True
    assert "simplefin" in res1["refreshed_sources"]
    assert res2["market_polled"] is False
    mock_mkt.assert_not_called()
    assert mock_sf.call_count == 1

    # Case 2: SimpleFIN-only error (quotes already current for 2026-06-08) -> no 60s storm, retries after 900s, force_market bypasses
    reset_simplefin_poll_state()
    md_mod.reset_yahoo_rate_limit_state()
    t_sf = datetime(2026, 6, 8, 17, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    with closing(sqlite3.connect(empty_db_path)) as conn:
        conn.execute(
            "UPDATE system_state SET last_market_poll_at = ? WHERE id = 1",
            ((t_sf - timedelta(hours=2)).isoformat(),),
        )
        conn.commit()
    before_poll_ts = get_system_state(db_path=empty_db_path)["last_market_poll_at"]
    with (
        patch("ebenezer.scheduler.trigger_market_poll", return_value={"seeded": False, "updated": False}),
        patch(
            "ebenezer.scheduler.sync_simplefin_transactions",
            side_effect=ValueError("SimpleFIN transient 503"),
        ) as mock_sf_err,
    ):
        e1 = evaluate_and_run_due_polls(db_path=empty_db_path, now_utc=t_sf)
        e2 = evaluate_and_run_due_polls(db_path=empty_db_path, now_utc=t_sf + timedelta(seconds=60))
        e3 = evaluate_and_run_due_polls(db_path=empty_db_path, now_utc=t_sf + timedelta(seconds=120))
        assert mock_sf_err.call_count == 1
        assert e1["refreshed_sources"] == []
        assert e2["market_polled"] is False and e3["market_polled"] is False
        assert get_system_state(db_path=empty_db_path)["last_market_poll_at"] == before_poll_ts

        # After 901s cooldown expires -> retries once; force_market bypasses immediately
        evaluate_and_run_due_polls(db_path=empty_db_path, now_utc=t_sf + timedelta(seconds=901))
        assert mock_sf_err.call_count == 2
        evaluate_and_run_due_polls(force_market=True, db_path=empty_db_path, now_utc=t_sf + timedelta(seconds=920))
        assert mock_sf_err.call_count == 3


def test_refresh_all_market_data_treas_refreshed_not_sticky(empty_db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verifies `_FRED_CACHE is not None` never causes `treasury_yields` to appear in `refreshed_sources`
    when within cooldown or when a fetch fails and falls back to `_FRED_CACHE`.
    """
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    orig_cache = md_mod._FRED_CACHE
    orig_ts = md_mod._FRED_LAST_FETCH_TIME
    try:
        md_mod._FRED_CACHE = {"2026-10": 0.0425}
        md_mod._FRED_LAST_FETCH_TIME = time.time()

        class _FailClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, url):
                raise httpx.ConnectError("offline")

        monkeypatch.setattr(httpx, "Client", _FailClient)
        monkeypatch.setattr(md_mod, "_fetch_yahoo_irx_rf_by_month", lambda *_a, **_kw: False)

        # Within 24h cooldown -> no fetch -> treasury_yields NOT in refreshed_sources
        with patch.object(md_mod, "download_yahoo_eod_bars", return_value=[]):
            res_off = md_mod.refresh_all_market_data(db_path=empty_db_path, force_fred=False)
            assert "treasury_yields" not in res_off["refreshed_sources"]

            # Transient network error on forced refresh falling back to _FRED_CACHE -> NOT in refreshed_sources
            res_fail = md_mod.refresh_all_market_data(db_path=empty_db_path, force_fred=True)
            assert "treasury_yields" not in res_fail["refreshed_sources"]
    finally:
        md_mod._FRED_CACHE = orig_cache
        md_mod._FRED_LAST_FETCH_TIME = orig_ts
