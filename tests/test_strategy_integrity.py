"""
v2/tests/test_strategy_integrity.py

Automated verification to ensure strategies.json ticker lists remain synchronized.
Ensures that all configured ticker lists for each category under 'investing' match 
the corresponding categories under 'trading' exactly.
"""

from ebenezer.finance.strategy_config import load_strategies

def test_investing_and_trading_tickers_synchronized():
    """
    Assert that the ticker list under each category for the 'investing' style
    matches the ticker list for the same category under the 'trading' style.
    """
    config = load_strategies()
    
    assert "investing" in config, "'investing' style must be configured in strategies.json"
    assert "trading" in config, "'trading' style must be configured in strategies.json"
    
    investing_cats = config["investing"]
    trading_cats = config["trading"]
    
    # We check categories that are present in both styles
    common_categories = set(investing_cats.keys()) & set(trading_cats.keys())
    
    assert len(common_categories) > 0, "No common categories found between investing and trading styles"
    
    for category in common_categories:
        investing_tickers = investing_cats[category].get("tickers", [])
        trading_tickers = trading_cats[category].get("tickers", [])
        
        investing_set = set(investing_tickers)
        trading_set = set(trading_tickers)
        
        # Check for set equality to find mismatched tickers
        missing_in_trading = investing_set - trading_set
        missing_in_investing = trading_set - investing_set
        
        assert investing_set == trading_set, (
            f"Ticker list mismatch under category '{category}'.\n"
            f"Missing in trading: {missing_in_trading}\n"
            f"Missing in investing: {missing_in_investing}"
        )
