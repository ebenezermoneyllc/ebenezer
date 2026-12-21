from datetime import date
from unittest.mock import patch
import pytest
import pandas as pd
import numpy as np
from ebenezer.finance import trade_engine
from ebenezer.models import StrategyParams, EnsembleParams, TradeType, ExitReason
from ebenezer.config import ColumnNames
from ebenezer.config import STRATEGY_MA, STRATEGY_EXCESS_RETURN_MMA_CA

def create_synthetic_data(length=100, initial_price=100.0, trend=0.0):
    """
    Creates a synthetic price series for testing.
    """
    prices = initial_price + np.arange(length) * trend
    df = pd.DataFrame({
        ColumnNames.ADJ_CLOSE: prices,
        ColumnNames.ADJ_OPEN: prices,
        ColumnNames.ADJ_LOW: prices,
        ColumnNames.DATE: pd.date_range(start='2020-01-01', periods=length, freq='D')
    })
    df.attrs['ticker'] = 'TEST_SYNTH'
    df.attrs['category'] = 'TEST_CAT'
    return df

def test_calculate_signals_ma():
    # Price crosses above MA(10)
    # MA(10) at index 9: mean of 100..109 = 104.5
    # Price at index 9: 109.  109 > 104.5 => Buy
    df = create_synthetic_data(length=50, initial_price=100.0, trend=1.0)
    params = StrategyParams(strategy_id=STRATEGY_MA, ma_short=2, ma_long=10)
    
    buy_sig, q_sig, _, _ = trade_engine.calculate_signals(df, params)
    
    # fvi (first valid index) for ma_long=10 is 9
    assert buy_sig.iat[8] == 0
    assert buy_sig.iat[9] == 1

def test_trade_logic_buy_sell():
    # 1. Rising price (Buy Signal)
    # 2. Falling price (Sell Signal)
    # 3. Verify trade exit and tax
    length = 60
    prices = np.concatenate([
        np.linspace(100, 200, 30), # Rising 30 days
        np.linspace(200, 150, 30)  # Falling 30 days
    ])
    df = pd.DataFrame({
        ColumnNames.ADJ_CLOSE: prices,
        ColumnNames.ADJ_OPEN: prices,
        ColumnNames.ADJ_LOW: prices,
        ColumnNames.DATE: pd.date_range(start='2020-01-01', periods=length, freq='D'),
        ColumnNames.RISK_FREE_INTEREST_RATE: [1.5] * length
    })
    df.attrs['ticker'] = 'TEST_BUY_SELL'
    df.attrs['category'] = 'TEST_CAT'
    
    # Use MA(2, 5) so it reacts quickly
    params = StrategyParams(
        strategy_id='STRATEGY_MA', 
        ma_short=2, 
        ma_long=5, 
        short_term_tax_rate=0.15,
        long_term_tax_rate=0.10
    )
    
    result = trade_engine.simulate_backtest(df, params)
    
    # Finding the first COMPLETED trade (skipping initial INTEREST entries)
    completed_trades = [t for t in result.trades if t.trade_type == TradeType.COMPLETED]
    assert len(completed_trades) >= 1
    
    first_trade = completed_trades[0]
    assert first_trade.trade_type == TradeType.COMPLETED
    assert first_trade.raw_gain > 1.0 # Profitable
    assert first_trade.tax_paid > 0.0 # Paid tax

def test_terminal_tax_parity():
    # Verify logic for "Open Trade" at end of simulation
    # Ensure it pays tax
    length = 20
    prices = np.linspace(100, 200, length)
    df = pd.DataFrame({
        ColumnNames.ADJ_CLOSE: prices,
        ColumnNames.ADJ_OPEN: prices,
        ColumnNames.ADJ_LOW: prices,
        ColumnNames.DATE: pd.date_range(start='2020-01-01', periods=length, freq='D'),
        ColumnNames.RISK_FREE_INTEREST_RATE: [1.5] * length
    })
    df.attrs['ticker'] = 'TEST_TAX'
    df.attrs['category'] = 'TEST_CAT'
    
    params = StrategyParams(
        strategy_id=STRATEGY_MA, 
        ma_short=2, 
        ma_long=5,
        short_term_tax_rate=0.15,
        long_term_tax_rate=0.10
    )
    
    result = trade_engine.simulate_backtest(df, params)
    
    # Since it's rising until the end, it should end with an "OPEN" trade
    # Note: final cash settlement uses INTEREST, but active trade uses OPEN
    open_trades = [t for t in result.trades if t.trade_type == TradeType.OPEN]
    assert len(open_trades) >= 1
    last_trade = open_trades[-1]
    assert last_trade.trade_type == TradeType.OPEN
    assert last_trade.exit_reason == ExitReason.MARK_TO_MARKET
    assert last_trade.tax_paid > 0.0
    
    # Final equity should be less than the gross gain due to tax
    assert result.equity_curve[-1] < 2.0


def test_pending_exit_and_target_cash_sleeve_and_ensemble_latest_signal():
    """
    Ground-truth validation for engine calculation layer (Rule #22):
    1. Single-strategy MMA_CA triggering an exit on the final bar:
       - latest_signal = 0.0 (forward-looking next-day open target exposure)
       - target_cash_sleeve populated on the PENDING_SELL trade entry
    2. Ensemble run where 1 of 3 equal-weighted sub-sleeves exits on the final bar:
       - latest_signal = 2/3 ≈ 0.6667
       - dates are python date objects (not epoch ints)
    """
    length = 80
    prices = np.concatenate([
        np.linspace(100.0, 150.0, 79),
        [110.0]  # Drop on final bar to cross below moving average
    ])
    dates = pd.date_range(end='2026-10-02', periods=length, freq='B')
    df = pd.DataFrame({
        ColumnNames.ADJ_CLOSE: prices,
        ColumnNames.ADJ_OPEN: prices,
        ColumnNames.ADJ_LOW: prices,
        ColumnNames.RISK_FREE_INTEREST_RATE: [5.0] * length,
        ColumnNames.DATE: dates
    })
    df.attrs['ticker'] = 'SHYG'
    df.attrs['category'] = 'Bond ETFs'

    final_date = dates[-1].date()
    assert final_date == date(2026, 10, 2) # Friday
    mock_ca_holdings = {final_date: "FLOT"}

    params_ca = StrategyParams(
        strategy_id=STRATEGY_EXCESS_RETURN_MMA_CA,
        ma_short=2,
        ma_long=5,
        stop_loss=0.90
    )

    with patch("ebenezer.finance.trade_engine.get_cash_alternative_holdings", return_value=mock_ca_holdings):
        res_single = trade_engine.simulate_backtest(df, params_ca)

    assert res_single.latest_signal == 0.0
    pending_trades = [t for t in res_single.trades if t.trade_type == TradeType.PENDING_SELL]
    assert len(pending_trades) == 1
    assert pending_trades[0].target_cash_sleeve == "FLOT"
    # Friday signal bar schedules pending exit execution for Monday (next NYSE session)
    assert pending_trades[0].close_date == date(2026, 10, 5)

    # Ensemble test:
    # Sleeve 1: fast MA(2, 5) -> triggers pending exit on final bar (latest_signal = 0.0)
    # Sleeve 2: slow MA(10, 20) -> remains invested (latest_signal = 1.0)
    # Sleeve 3: very slow MA(15, 25) -> remains invested (latest_signal = 1.0)
    e1 = EnsembleParams(strategy_id=STRATEGY_EXCESS_RETURN_MMA_CA, weight=1.0 / 3.0, params=StrategyParams(strategy_id=STRATEGY_EXCESS_RETURN_MMA_CA, ma_short=2, ma_long=5, stop_loss=0.90))
    e2 = EnsembleParams(strategy_id=STRATEGY_EXCESS_RETURN_MMA_CA, weight=1.0 / 3.0, params=StrategyParams(strategy_id=STRATEGY_EXCESS_RETURN_MMA_CA, ma_short=10, ma_long=20, stop_loss=0.70))
    e3 = EnsembleParams(strategy_id=STRATEGY_EXCESS_RETURN_MMA_CA, weight=1.0 / 3.0, params=StrategyParams(strategy_id=STRATEGY_EXCESS_RETURN_MMA_CA, ma_short=15, ma_long=25, stop_loss=0.70))

    with patch("ebenezer.finance.trade_engine.get_cash_alternative_holdings", return_value=mock_ca_holdings):
        res_ensemble = trade_engine.simulate_ensemble_backtest(df, [e1, e2, e3])

    assert abs(res_ensemble.latest_signal - (2.0 / 3.0)) < 0.001
    assert all(isinstance(d, date) for d in res_ensemble.dates)


if __name__ == "__main__":
    pytest.main([__file__])
