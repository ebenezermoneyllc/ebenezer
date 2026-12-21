"""
Unit and boundary tests for `ebenezer.finance.historical_swr`.
"""

import pandas as pd
import pytest

from ebenezer.finance.historical_swr import (
    WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    WITHDRAWAL_MODE_CONTINUOUS_REAL,
    find_max_swr,
    run_swr_simulation,
    simulate_empirical_decumulation,
)


def test_run_swr_simulation_basic_survival_and_ruin():
    """Verifies survival under conservative 4.0% SWR and depletion under 20.0% SWR."""
    dates = pd.date_range(start="1990-01-01", periods=360, freq="MS")
    df = pd.DataFrame(
        {
            "date": dates,
            "stock_ret": [1.006] * 360,
            "bond_ret": [1.003] * 360,
            "cpi": [100.0] * 360,
        }
    )

    success, paths = run_swr_simulation(
        df_monthly=df,
        stock_col="stock_ret",
        bond_col="bond_ret",
        weight_stock=0.5,
        weight_bond=0.5,
        swr=4.0,
        exit_on_fail=True,
        min_months=360,
    )
    assert success is True
    assert len(paths) == 360
    assert paths.iloc[-1] > 1_000_000.0

    success_fail, paths_fail = run_swr_simulation(
        df_monthly=df,
        stock_col="stock_ret",
        bond_col="bond_ret",
        weight_stock=0.5,
        weight_bond=0.5,
        swr=20.0,
        exit_on_fail=True,
        min_months=360,
    )
    assert success_fail is False
    assert len(paths_fail) < 360


def test_swr_annual_cpi_step_inflation_adjustment_and_rebalancing():
    """Verifies annual CPI step-up adjustments and 12-month bucket rebalancing."""
    dates = pd.date_range(start="1990-01-01", periods=24, freq="MS")
    cpi = [100.0] * 12 + [200.0] * 12
    df = pd.DataFrame(
        {
            "date": dates,
            "stock_ret": [1.0] * 24,
            "cpi": cpi,
        }
    )

    success, paths = run_swr_simulation(
        df_monthly=df,
        stock_col="stock_ret",
        weight_stock=1.0,
        swr=4.0,
        exit_on_fail=False,
        min_months=24,
        withdrawal_mode=WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    )
    assert success is True
    assert len(paths) == 24
    assert abs(paths.iloc[11] - 960_000.0) < 1.0
    assert abs(paths.iloc[12] - (960_000.0 - 6666.67)) < 1.0

    # Rebalancing check: stock doubles in month 0, bond stays flat; month 12 rebalances to 50/50
    dates_reb = pd.date_range(start="1990-01-01", periods=13, freq="MS")
    df_reb = pd.DataFrame(
        {
            "date": dates_reb,
            "stock_ret": [2.0] + [1.0] * 11 + [0.5],
            "bond_ret": [1.0] * 13,
            "cpi": [100.0] * 13,
        }
    )
    ok_reb, paths_reb = run_swr_simulation(
        df_monthly=df_reb,
        stock_col="stock_ret",
        bond_col="bond_ret",
        weight_stock=0.5,
        weight_bond=0.5,
        swr=0.0,
        exit_on_fail=False,
        min_months=13,
        withdrawal_mode=WITHDRAWAL_MODE_ANNUAL_CPI_STEP,
    )
    assert ok_reb is True
    # Month 11 balance is $1.5M ($1.0M stock + $0.5M bond).
    # Month 12 rebalances to $750k stock / $750k bond BEFORE month 12's -50% stock shock -> $375k + $750k = $1,125,000.
    assert paths_reb.iloc[11] == pytest.approx(1_500_000.0)
    assert paths_reb.iloc[12] == pytest.approx(1_125_000.0)


def test_capital_floor_and_input_validation():
    """Verifies horizon-scaled capital floor failure and explicit `ValueError` validation."""
    dates = pd.date_range(start="2000-01-01", periods=120, freq="MS")
    # Early 55% drop on month 0 breaches 60% floor even though portfolio never hits $0
    df = pd.DataFrame(
        {
            "date": dates,
            "stock_ret": [0.45] + [1.005] * 119,
            "cpi": [100.0] * 120,
        }
    )

    ok_no_floor, _ = run_swr_simulation(
        df_monthly=df,
        stock_col="stock_ret",
        swr=2.0,
        min_months=120,
        use_capital_floor=False,
    )
    ok_floor, _ = run_swr_simulation(
        df_monthly=df,
        stock_col="stock_ret",
        swr=2.0,
        min_months=120,
        use_capital_floor=True,
        floor_rate=0.60,
    )
    assert ok_no_floor is True
    assert ok_floor is False

    with pytest.raises(ValueError, match="Invalid withdrawal_mode"):
        run_swr_simulation(df_monthly=df, stock_col="stock_ret", withdrawal_mode="UNKNOWN")

    with pytest.raises(ValueError, match="swr must be non-negative"):
        run_swr_simulation(df_monthly=df, stock_col="stock_ret", swr=-1.0)


def test_find_max_swr_and_zero_floor_when_all_rates_fail():
    """Verifies `find_max_swr` sweep and `0.0` return when even `min_swr` depletes."""
    dates = pd.date_range(start="1990-01-01", periods=360, freq="MS")
    df_good = pd.DataFrame({"date": dates, "stock_ret": [1.008] * 360, "cpi": [100.0] * 360})
    max_swr = find_max_swr(
        df_monthly=df_good,
        stock_col="stock_ret",
        weight_stock=1.0,
        start_date=dates[0],
        end_date=dates[-1],
        step=0.05,
        withdrawal_mode=WITHDRAWAL_MODE_CONTINUOUS_REAL,
    )
    assert 9.0 <= max_swr <= 10.0

    df_crash = pd.DataFrame({"date": dates, "stock_ret": [0.85] * 360, "cpi": [100.0] * 360})
    assert find_max_swr(df_monthly=df_crash, stock_col="stock_ret", min_swr=1.0, step=0.5) == 0.0


def test_simulate_empirical_decumulation_zero_lookahead_and_staleness_guards():
    """Verifies backward as-of CPI indexing without lookahead bias plus pre-CPI and >90d staleness errors."""
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2000-01-03", "2000-02-15", freq="D")]
    n_days = len(dates)
    equity_tf = [1_000_000.0 * (1.0001**i) for i in range(n_days)]
    equity_bh = [1_000_000.0 * (1.00005**i) for i in range(n_days)]

    df_cpi = pd.DataFrame(
        {
            "date": ["1999-12-01", "2000-01-01", "2000-02-01", "2000-03-01"],
            "cpi": [168.3, 168.8, 169.8, 171.2],
        }
    )

    df_out = simulate_empirical_decumulation(
        dates=dates,
        equity_tf=equity_tf,
        equity_bh=equity_bh,
        start_date="2000-01-03",
        initial_balance=1_000_000.0,
        initial_annual_withdrawal=40_000.0,
        df_cpi=df_cpi,
    )

    assert df_out["cpi"].iloc[0] == pytest.approx(168.8)
    jan_mask = df_out["date"] < pd.to_datetime("2000-02-01")
    assert (df_out.loc[jan_mask, "cpi"] == 168.8).all()
    feb_mask = (df_out["date"] >= pd.to_datetime("2000-02-01")) & (df_out["date"] < pd.to_datetime("2000-03-01"))
    assert (df_out.loc[feb_mask, "cpi"] == 169.8).all()
    assert df_out["bal_tf"].iloc[-1] > df_out["bal_bh"].iloc[-1] > 0.0

    with pytest.raises(ValueError, match="precedes earliest available CPI observation"):
        simulate_empirical_decumulation(
            dates=["1999-12-15", "2000-01-03"],
            equity_tf=[100.0, 101.0],
            equity_bh=[100.0, 101.0],
            start_date="1999-12-15",
            df_cpi=pd.DataFrame({"date": ["2000-01-01"], "cpi": [168.8]}),
        )

    with pytest.raises(ValueError, match="maximum allowed forward staleness"):
        simulate_empirical_decumulation(
            dates=["2026-05-15", "2026-05-16"],
            equity_tf=[100.0, 101.0],
            equity_bh=[100.0, 101.0],
            start_date="2026-05-15",
            df_cpi=pd.DataFrame({"date": ["2026-01-01"], "cpi": [320.0]}),
        )

    with pytest.raises(ValueError, match="strictly positive and finite"):
        simulate_empirical_decumulation(
            dates=["2026-01-02", "2026-01-05"],
            equity_tf=[0.0, 100.0],
            equity_bh=[100.0, 101.0],
            start_date="2026-01-02",
        )
