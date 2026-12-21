import pandas as pd
from unittest.mock import patch
from datetime import date, timedelta
from ebenezer.models import StrategyParams, TradeType, ExitReason, SIGNAL_BUY, SIGNAL_NONE
from ebenezer.config import ColumnNames
from ebenezer.finance.trade_engine import simulate_backtest, STRATEGY_MA

def create_base_df(n=800, yield_val=4.0):
    prices = [100.0] * n
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(n)]
    df = pd.DataFrame({
        ColumnNames.ADJ_CLOSE: prices.copy(),
        ColumnNames.ADJ_OPEN: prices.copy(),
        ColumnNames.ADJ_HIGH: prices.copy(),
        ColumnNames.ADJ_LOW: prices.copy(),
        ColumnNames.RISK_FREE_INTEREST_RATE: [yield_val] * n # Customizable yield
    }, index=pd.to_datetime(dates))
    df.attrs['ticker'] = "TEST"
    return df

@patch('ebenezer.finance.trade_engine.calculate_signals')
def test_tplus1_execution_timing(mock_signals):
    df = create_base_df(30)
    buy_vec = pd.Series(0, index=df.index)
    buy_vec.iloc[10] = 1
    # Keep signal high to prevent immediate exit
    buy_vec.iloc[10:20] = 1
    mock_signals.return_value = (buy_vec, pd.Series(0, index=df.index), 0, {})
    params = StrategyParams(strategy_id=STRATEGY_MA)
    result = simulate_backtest(df, params)
    assert result.signals[11] == SIGNAL_BUY

@patch('ebenezer.finance.trade_engine.calculate_signals')
def test_stop_loss_close_evaluation(mock_signals):
    df = create_base_df(30)
    buy_vec = pd.Series(0, index=df.index)
    buy_vec.iloc[10:20] = 1
    mock_signals.return_value = (buy_vec, pd.Series(0, index=df.index), 0, {})
    
    # 1. Intraday low dip with close intact should NOT trigger stop-loss
    df_intraday = df.copy()
    df_intraday.iloc[11, df_intraday.columns.get_loc(ColumnNames.ADJ_LOW)] = 50.0
    params = StrategyParams(strategy_id=STRATEGY_MA, stop_loss=0.90)
    res_intraday = simulate_backtest(df_intraday, params)
    assert res_intraday.signals[11] == SIGNAL_BUY
    assert res_intraday.signals[12] == SIGNAL_BUY  # Kept invested because close didn't break stop

    # 2. Close below stop-loss triggers exit at next open
    df_close = df.copy()
    df_close.iloc[11, df_close.columns.get_loc(ColumnNames.ADJ_CLOSE)] = 50.0
    res_close = simulate_backtest(df_close, params)
    assert res_close.signals[11] == SIGNAL_BUY
    assert res_close.signals[12] == SIGNAL_NONE

@patch('ebenezer.finance.trade_engine.calculate_signals')
def test_tax_settlement_precision(mock_signals):
    df = create_base_df(100, yield_val=0.0)
    df.iloc[11, df.columns.get_loc(ColumnNames.ADJ_OPEN)] = 100.0
    df.iloc[11:21, df.columns.get_loc(ColumnNames.ADJ_CLOSE)] = 150.0
    df.iloc[11:21, df.columns.get_loc(ColumnNames.ADJ_LOW)] = 150.0
    df.iloc[12:22, df.columns.get_loc(ColumnNames.ADJ_OPEN)] = 150.0
    buy_vec = pd.Series(0, index=df.index)
    buy_vec.iloc[10:21] = 1
    buy_vec.iloc[20] = 0 # Exit signal at 20
    mock_signals.return_value = (buy_vec, pd.Series(0, index=df.index), 0, {})
    params = StrategyParams(strategy_id=STRATEGY_MA, short_term_tax_rate=0.20, stop_loss=0.0)
    result = simulate_backtest(df, params)
    comp_trades = [t for t in result.trades if t.trade_type == TradeType.COMPLETED]
    assert len(comp_trades) == 1
    assert abs(comp_trades[0].tax_paid - 0.10) < 1e-6
    assert abs(result.equity_curve[21] - 1.40) < 1e-6

@patch('ebenezer.finance.trade_engine.calculate_signals')
def test_tax_duration_threshold(mock_signals):
    params = StrategyParams(strategy_id=STRATEGY_MA, short_term_tax_rate=0.50, long_term_tax_rate=0.10, stop_loss=0.0)
    
    # ST Case (100 days)
    df_st = create_base_df(800, yield_val=0.0)
    df_st.iloc[11, df_st.columns.get_loc(ColumnNames.ADJ_OPEN)] = 100.0
    df_st.iloc[11:112, df_st.columns.get_loc(ColumnNames.ADJ_CLOSE)] = 200.0
    df_st.iloc[11:112, df_st.columns.get_loc(ColumnNames.ADJ_LOW)] = 200.0
    df_st.iloc[12:113, df_st.columns.get_loc(ColumnNames.ADJ_OPEN)] = 200.0
    buy_vec_st = pd.Series(0, index=df_st.index)
    buy_vec_st.iloc[10:112] = 1
    buy_vec_st.iloc[111] = 0
    mock_signals.return_value = (buy_vec_st, pd.Series(0, index=df_st.index), 0, {})
    res_st = simulate_backtest(df_st, params)
    # Filter for the actual completed trade
    comp_st = [t for t in res_st.trades if t.trade_type == TradeType.COMPLETED][0]
    assert comp_st.duration_days == 101
    assert abs(res_st.equity_curve[112] - 1.50) < 1e-6

    # LT Case (400 days)
    df_lt = create_base_df(800, yield_val=0.0)
    df_lt.iloc[11, df_lt.columns.get_loc(ColumnNames.ADJ_OPEN)] = 100.0
    df_lt.iloc[11:412, df_lt.columns.get_loc(ColumnNames.ADJ_CLOSE)] = 200.0
    df_lt.iloc[11:412, df_lt.columns.get_loc(ColumnNames.ADJ_LOW)] = 200.0
    df_lt.iloc[12:413, df_lt.columns.get_loc(ColumnNames.ADJ_OPEN)] = 200.0
    buy_vec_lt = pd.Series(0, index=df_lt.index)
    buy_vec_lt.iloc[10:412] = 1
    buy_vec_lt.iloc[411] = 0
    mock_signals.return_value = (buy_vec_lt, pd.Series(0, index=df_lt.index), 0, {})
    res_lt = simulate_backtest(df_lt, params)
    comp_lt = [t for t in res_lt.trades if t.trade_type == TradeType.COMPLETED][0]
    assert comp_lt.duration_days == 401
    assert abs(res_lt.equity_curve[412] - 1.90) < 1e-6

@patch('ebenezer.finance.trade_engine.calculate_signals')
def test_cash_tax_on_rollover(mock_signals):
    df = create_base_df(100)
    df.iloc[:21, df.columns.get_loc(ColumnNames.RISK_FREE_INTEREST_RATE)] = 10.0
    buy_vec = pd.Series(0, index=df.index)
    buy_vec.iloc[20:30] = 1
    mock_signals.return_value = (buy_vec, pd.Series(0, index=df.index), 0, {})
    params = StrategyParams(strategy_id=STRATEGY_MA, short_term_tax_rate=0.50)
    result = simulate_backtest(df, params)
    yield_factor = (1 + 10.0/100.0)**(1/252)
    raw_wealth = yield_factor ** 21
    expected = 1.0 + (raw_wealth - 1.0) * 0.50
    assert abs(result.equity_curve[21] - expected) < 1e-5


@patch('ebenezer.finance.trade_engine.calculate_signals')
def test_trailing_edge_pending_signals(mock_signals):
    df = create_base_df(30)
    
    # 1. PENDING BUY: Signal trips on the very last available row
    buy_vec = pd.Series(0, index=df.index)
    buy_vec.iloc[29] = 1 # Last day cross
    mock_signals.return_value = (buy_vec, pd.Series(0, index=df.index), 0, {})
    params = StrategyParams(strategy_id=STRATEGY_MA)
    res_buy = simulate_backtest(df, params)
    
    pending_buys = [t for t in res_buy.trades if t.trade_type == TradeType.PENDING_BUY]
    assert len(pending_buys) == 1
    assert pending_buys[0].open_date == pd.to_datetime(df.index[-1]).date() + timedelta(days=1)
    
    # 2. PENDING SELL: Holding a position, stop-loss hit on the very last row
    df.iloc[11, df.columns.get_loc(ColumnNames.ADJ_OPEN)] = 100.0
    df.iloc[11:30, df.columns.get_loc(ColumnNames.ADJ_CLOSE)] = 150.0  # Safe till end
    df.iloc[29, df.columns.get_loc(ColumnNames.ADJ_CLOSE)] = 50.0        # Crash on final day close
    
    buy_vec_sell = pd.Series(0, index=df.index)
    buy_vec_sell.iloc[10:30] = 1  # Continuous hold
    mock_signals.return_value = (buy_vec_sell, pd.Series(0, index=df.index), 0, {})
    params_sell = StrategyParams(strategy_id=STRATEGY_MA, stop_loss=0.90)
    res_sell = simulate_backtest(df, params_sell)
    
    pending_sells = [t for t in res_sell.trades if t.trade_type == TradeType.PENDING_SELL]
    assert len(pending_sells) == 1
    assert pending_sells[0].close_date == pd.to_datetime(df.index[-1]).date() + timedelta(days=1)
    assert pending_sells[0].exit_reason == ExitReason.STOP
