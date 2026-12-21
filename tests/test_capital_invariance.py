import pytest
import pandas as pd
import numpy as np
from ebenezer.finance import trade_engine
from ebenezer.models import StrategyParams

def create_market_data(n=200):
    """Creates synthetic price data with a clear buy/sell trend."""
    prices = np.linspace(100.0, 150.0, n // 2)
    prices = np.concatenate([prices, np.linspace(150.0, 120.0, n // 2)])
    
    df = pd.DataFrame({
        'AdjClose': prices,
        'AdjOpen': prices,
        'AdjLow': prices,
        'AdjHigh': prices,
        'US10YR': [4.0] * n, # 4% interest
        'Date': pd.date_range(start='2020-01-01', periods=n, freq='D')
    })
    df.attrs['ticker'] = 'TEST_INVARIANCE'
    df.attrs['category'] = 'TEST_CAT'
    return df

def test_capital_invariance_multipliers():
    """
    Verifies that starting with $1.0 vs $100,000 produces identical 
    multipliers for raw_gain and net_gain across all trade types.
    """
    df = create_market_data(200)
    params = StrategyParams(
        strategy_id='STRATEGY_MA', 
        ma_short=5, 
        ma_long=20,
        short_term_tax_rate=0.20 # Force tax calculations
    )
    
    # Run two identical simulations with vastly different initial balances
    res_small = trade_engine.simulate_backtest(df, params, initial_capital=1.0)
    res_large = trade_engine.simulate_backtest(df, params, initial_capital=100000.0)
    
    # 1. Final Equity Curve check (normalized)
    np.testing.assert_allclose(
        np.array(res_small.equity_curve),
        np.array(res_large.equity_curve) / 100000.0,
        rtol=1e-10,
        err_msg="Normalized equity curves differ with initial capital scale"
    )
    
    # 2. Trade Log Multiplier check
    assert len(res_small.trades) == len(res_large.trades)
    for i in range(len(res_small.trades)):
        t_small = res_small.trades[i]
        t_large = res_large.trades[i]
        
        # Multipliers (raw_gain, net_gain) must be identical (allowing for float ε)
        assert pytest.approx(t_small.raw_gain) == t_large.raw_gain, f"Raw gain mismatch in trade {i} ({t_small.trade_type})"
        assert pytest.approx(t_small.net_gain) == t_large.net_gain, f"Net gain mismatch in trade {i} ({t_small.trade_type})"
        
        # Absolute dollars (tax_paid) should be correctly scaled
        if t_small.tax_paid > 0:
            # Tax on 1.0 is ~0.00067. Tax on 100k is ~67.0.
            assert pytest.approx(t_small.tax_paid * 100000.0) == t_large.tax_paid

if __name__ == "__main__":
    pytest.main([__file__])
