import pytest
import numpy as np
import pandas as pd
from ebenezer import finance

def test_calculate_cagr():
    # 100 -> 144 in 2 years => (1.44)^(1/2) - 1 = 1.2 - 1 = 20%
    assert pytest.approx(finance.calculate_cagr(144.0, 100.0, 2.0)) == 0.20
    assert finance.calculate_cagr(100.0, 0.0, 2.0) == 0.0
    assert finance.calculate_cagr(100.0, 100.0, 0.0) == 0.0

def test_calculate_drawdown():
    balance = np.array([100.0, 110.0, 99.0, 121.0, 60.5])
    # Peak at 1: 110. Drawdown at 2: (99/110) - 1 = -0.1 (10%)
    # Peak at 3: 121. Drawdown at 4: (60.5/121) - 1 = -0.5 (50%)
    dd = finance.calculate_drawdown(balance)
    assert dd[2] == pytest.approx(-0.1)
    assert dd[4] == pytest.approx(-0.5)
    assert dd[1] == 0.0

def test_calculate_max_drawdown():
    balance = np.array([100.0, 110.0, 99.0, 121.0, 60.5])
    mdd = finance.calculate_max_drawdown(balance)
    assert mdd == pytest.approx(-0.5)

def test_calculate_sharpe_ratio():
    # Constant returns: 1% per period, 10 periods
    # Risk-free rate 0
    returns = np.array([0.01] * 10)
    # Mean = 0.01, Std = 0.0
    sharpe = finance.calculate_sharpe_ratio(returns, 0.0, 252)
    assert sharpe == 0.0 # Standard deviation is zero
    
    # Random returns
    returns = np.array([0.01, -0.01, 0.02, -0.02] * 25)
    sharpe = finance.calculate_sharpe_ratio(returns, 0.0, 1) # periods_per_year=1 for simplicity
    avg = np.mean(returns)
    std = np.std(returns)
    assert sharpe == pytest.approx(avg / std)

def test_simulate_balance_trajectory_success():
    # No growth, no savings, $1000 initial, $100 withdrawal per period
    returns = np.zeros(5)
    balances, withdrawals, failure_idx = finance.simulate_balance_trajectory(
        returns_real=returns,
        initial_balance=1000.0,
        withdrawal_per_period=100.0
    )
    # balances: [1000, 900, 800, 700, 600, 500]
    assert balances[-1] == 500.0
    assert failure_idx is None

def test_simulate_balance_trajectory_failure():
    # $300 initial, $100 withdrawal, 5 periods
    returns = np.zeros(5)
    balances, withdrawals, failure_idx = finance.simulate_balance_trajectory(
        returns_real=returns,
        initial_balance=300.0,
        withdrawal_per_period=100.0
    )
    # balances: [300, 200, 100, 0, -100, 0]
    # Failure happens at index 3 (Day 4) where it becomes < 0
    assert failure_idx == 3
    assert balances[4] == -100.0
    assert balances[5] == 0.0

def test_annual_to_period_rate():
    # (1 + 0.21)^(1/2) - 1 => 1.1 - 1 = 0.1
    rate = finance.annual_to_period_rate(0.21, 2)
    assert pytest.approx(rate) == 0.1

def test_slice_by_years():
    dates = np.array(['2019-01-01', '2020-01-01', '2021-01-01', '2022-01-01', '2023-01-01', '2024-01-01'])
    data = np.array([10, 20, 30, 40, 50, 60])
    
    # Happy path: 3 years back from 2024 is 2021
    sliced_dates, sliced_data = finance.slice_by_years(dates, data, 3)
    assert len(sliced_dates) == 4 # 2021, 2022, 2023, 2024
    assert sliced_dates[0] == '2021-01-01'
    assert sliced_data[0] == 30
    
    # Edge case: Insufficient history (Strict enforcement) -> Request 10 years
    sliced_dates_fail, sliced_data_fail = finance.slice_by_years(dates, data, 10)
    assert len(sliced_dates_fail) == 0
    assert len(sliced_data_fail) == 0
    
    # Edge case: Empty input
    sd, sdata = finance.slice_by_years(np.array([]), np.array([]), 5)
    assert len(sd) == 0

def test_trade_metrics():
    # calculate_profit_factor & calculate_win_rate
    trades = [
        {'net_gain': 1.1}, # Win
        {'net_gain': 1.2}, # Win
        {'net_gain': 0.9}, # Loss
        {'net_gain': 1.0}  # Breakeven (Not a win, not a loss)
    ]
    # Wins: 2/4 = 50%
    assert finance.calculate_win_rate(trades) == 0.5
    
    # Gross Profit = 0.1 + 0.2 = 0.3
    # Gross Loss = abs(0.9 - 1.0) = 0.1
    # PF = 0.3 / 0.1 = 3.0
    assert finance.calculate_profit_factor(trades) == pytest.approx(3.0)
    
    # Zero loss edge case (Infinite Profit Factor)
    trades_winning = [{'net_gain': 1.1}]
    assert finance.calculate_profit_factor(trades_winning) == float('inf')
    
    # Empty trade list edge cases
    assert finance.calculate_win_rate([]) == 0.0
    assert finance.calculate_profit_factor([]) == 1.0

def test_calculate_time_in_market():
    # 3 ones, 2 zeros -> 60%
    signals = pd.Series([1, 0, 1, 1, 0])
    assert finance.calculate_time_in_market(signals) == 60.0
    
    assert finance.calculate_time_in_market(pd.Series([], dtype=float)) == 0.0


def test_calculate_sortino_ratio():
    # Downside-only volatility test
    returns = np.array([0.02, 0.03, -0.01, 0.04, -0.02, 0.01] * 20)
    sortino = finance.calculate_sortino_ratio(returns, risk_free_rate=0.0, periods_per_year=252)
    assert sortino > 0.0

    # Geometric risk free rate non-zero test
    sortino_rf = finance.calculate_sortino_ratio(returns, risk_free_rate=0.03, periods_per_year=252)
    assert sortino_rf < sortino

    # All positive returns edge case (no downside)
    pos_returns = np.array([0.01, 0.02, 0.03])
    assert finance.calculate_sortino_ratio(pos_returns) == 0.0


def test_calculate_guaranteed_swr():
    # 0% real yield: pure cash liquidation -> 1 / horizon
    assert pytest.approx(finance.calculate_guaranteed_swr(0.0, 30)) == 1.0 / 30.0
    assert pytest.approx(finance.calculate_guaranteed_swr(0.0, 20)) == 0.05

    # 4.0% real yield over 30 years: exact annuity payout
    swr_4pct = finance.calculate_guaranteed_swr(0.04, 30)
    # 0.04 / (1 - 1.04^(-30)) ≈ 0.05783
    expected = 0.04 / (1.0 - (1.04 ** -30))
    assert pytest.approx(swr_4pct) == expected

    # Invalid horizon raises ValueError
    with pytest.raises(ValueError):
        finance.calculate_guaranteed_swr(0.02, 0)
    with pytest.raises(ValueError):
        finance.calculate_guaranteed_swr(0.02, -5)


def test_calculate_curve_ladder_swr():
    # Flat curve should match calculate_guaranteed_swr exactly
    flat_yield = 0.03
    curve_flat = {yr: flat_yield for yr in range(1, 31)}
    ladder_swr = finance.calculate_curve_ladder_swr(curve_flat, 30)
    guaranteed_swr = finance.calculate_guaranteed_swr(flat_yield, 30)
    assert pytest.approx(ladder_swr, rel=1e-6) == guaranteed_swr

    # Upward-sloping curve (2.0% at yr 1 to 3.5% at yr 30)
    curve_sloped = {yr: 0.02 + 0.015 * (yr / 30.0) for yr in range(1, 31)}
    swr_sloped = finance.calculate_curve_ladder_swr(curve_sloped, 30)
    # Must lie between flat 2.0% and flat 3.5% SWRs
    assert finance.calculate_guaranteed_swr(0.02, 30) < swr_sloped < finance.calculate_guaranteed_swr(0.035, 30)

    # Missing year raises KeyError
    with pytest.raises(KeyError):
        finance.calculate_curve_ladder_swr({1: 0.02, 2: 0.02}, 3)

    # Non-positive horizon raises ValueError
    with pytest.raises(ValueError):
        finance.calculate_curve_ladder_swr(curve_flat, 0)


def test_calculate_deterministic_terminal_wealth():
    # 1. Zero return, full depletion: $1M - 25 * $40k = 0
    bal_zero = finance.calculate_deterministic_terminal_wealth(1_000_000.0, 40_000.0, 0.0, 25)
    assert pytest.approx(bal_zero) == 0.0

    # 2. Perfect 4% capital preservation: $1M * 4% = $40k/yr interest, principal unchanged
    bal_pres = finance.calculate_deterministic_terminal_wealth(1_000_000.0, 40_000.0, 0.04, 30)
    assert pytest.approx(bal_pres, rel=1e-4) == 1_000_000.0

    # 3. Surplus compounding: $1M at 5% spending $40k/yr -> balance grows
    bal_grow = finance.calculate_deterministic_terminal_wealth(1_000_000.0, 40_000.0, 0.05, 10)
    assert bal_grow > 1_000_000.0

