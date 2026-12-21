"""
Unit and API tests for Historical Net Worth reconstruction (`compute_net_worth_history`,
`GET /api/overview/net-worth-history`, and `widgets.net_worth_buckets.history`).
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from ebenezer.config import CANONICAL_WIDGET_ROSTER, DecumulationKeys
from ebenezer.database import (
    compute_net_worth_history,
    compute_portfolio_buckets,
    create_account,
    create_transaction,
    export_backup_dict,
    get_db_connection,
    import_backup_dict,
    init_database,
    reconcile_account,
    update_account,
)
from ebenezer.market_data import backfill_historical_register_prices, lookup_rf_rate
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict


def test_empty_and_superseded_only_household_returns_empty_history(empty_db_path: Path):
    hist = compute_net_worth_history(db_path=empty_db_path)
    assert hist["dates"] == []
    assert hist["total_net_worth"] == []
    assert hist["liquid_net_worth"] == []
    assert hist["has_liabilities"] is False
    assert hist["fallback_priced_tickers"] == []
    assert hist["range_summaries"] == {}

    chk = create_account("Checking", "checking", db_path=empty_db_path)
    tx = create_transaction(
        account_id=chk["id"],
        posted_date=(eastern_today() - timedelta(days=10)).isoformat(),
        payee="Uncashed Check",
        amount=-200.0,
        category="essential",
        db_path=empty_db_path,
    )
    reconcile_account(
        account_id=chk["id"],
        window_start=tx["posted_date"],
        window_end=tx["posted_date"],
        target_cash_balance=0.0,
        insert_balance_adjustment=False,
        supersede_tx_ids=[tx["id"]],
        db_path=empty_db_path,
    )
    hist_after = compute_net_worth_history(db_path=empty_db_path)
    assert hist_after["dates"] == []


def test_today_point_matches_portfolio_buckets_and_preserves_9_widget_roster(api_client, tmp_db_path: Path):
    buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    hist = compute_net_worth_history(db_path=tmp_db_path)

    assert len(hist["dates"]) >= 2
    assert hist["total_net_worth"][-1] == pytest.approx(buckets["total_net_worth"], abs=0.01)
    assert hist["liquid_net_worth"][-1] == pytest.approx(buckets["liquid_net_worth"], abs=0.01)
    assert hist["trad_bal"][-1] == pytest.approx(buckets[DecumulationKeys.TRAD_BAL], abs=0.01)
    assert hist["roth_bal"][-1] == pytest.approx(buckets[DecumulationKeys.ROTH_BAL], abs=0.01)
    assert hist["taxable_bal"][-1] == pytest.approx(buckets[DecumulationKeys.TAXABLE_BAL], abs=0.01)
    assert hist["cash_bal"][-1] == pytest.approx(buckets[DecumulationKeys.CASH_BAL], abs=0.01)
    assert hist["other_asset_bal"][-1] == pytest.approx(buckets["other_asset_bal"], abs=0.01)
    assert hist["liability_bal"][-1] == pytest.approx(abs(min(0.0, buckets["liability_bal"])), abs=0.01)

    for rk in ("1y", "3y", "5y", "10y", "max"):
        assert rk in hist["range_summaries"]
        rs = hist["range_summaries"][rk]
        assert rs["end_net_worth"] == pytest.approx(buckets["total_net_worth"], abs=0.01)
        assert rs["change_dollars"] == pytest.approx(rs["end_net_worth"] - rs["start_net_worth"], abs=0.01)

    dash_resp = api_client.get("/api/dashboard")
    assert dash_resp.status_code == 200
    dash = dash_resp.json()
    expected_widgets = {w["widget_id"] for w in CANONICAL_WIDGET_ROSTER}
    assert set(dash["widgets"].keys()) == expected_widgets
    assert dash["widgets"]["net_worth_buckets"]["history"]["total_net_worth"][-1] == pytest.approx(
        buckets["total_net_worth"], abs=0.01
    )

    api_hist = api_client.get("/api/overview/net-worth-history")
    assert api_hist.status_code == 200
    assert api_hist.json()["total_net_worth"][-1] == pytest.approx(buckets["total_net_worth"], abs=0.01)


def test_closed_rollover_account_continuity_and_leftover_cutoff(empty_db_path: Path):
    today = eastern_today()
    d_open = (today - timedelta(days=180)).isoformat()
    d_roll = (today - timedelta(days=90)).isoformat()
    d_leftover_end = (today - timedelta(days=60)).isoformat()

    old_401k = create_account("Prior Employer 401k", "traditional", owner="person_1", db_path=empty_db_path)
    new_ira = create_account("Rollover IRA", "traditional", owner="person_1", db_path=empty_db_path)
    hidden_savings = create_account("Old Closed Credit Union", "savings", owner="joint", db_path=empty_db_path)

    create_transaction(
        account_id=old_401k["id"],
        posted_date=d_open,
        tx_type="opening_cash",
        payee="Opening 401k Balance",
        amount=120_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    # Direct rollover transfer from Old 401k -> New IRA on d_roll
    create_transaction(
        account_id=old_401k["id"],
        posted_date=d_roll,
        tx_type="transfer",
        payee="Direct Trustee Rollover",
        amount=-120_000.0,
        transfer_account_id=new_ira["id"],
        db_path=empty_db_path,
    )
    update_account(old_401k["id"], {"is_closed": True}, db_path=empty_db_path)

    # Closed account that still had $15,000 leftover when hidden/closed after d_leftover_end
    create_transaction(
        account_id=hidden_savings["id"],
        posted_date=d_open,
        tx_type="opening_cash",
        payee="Opening CU Balance",
        amount=15_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=hidden_savings["id"],
        posted_date=d_leftover_end,
        tx_type="cash_in",
        payee="Final Interest",
        amount=0.0,
        category="interest",
        db_path=empty_db_path,
    )
    update_account(hidden_savings["id"], {"is_closed": True}, db_path=empty_db_path)

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    assert buckets["total_net_worth"] == pytest.approx(120_000.0, abs=0.01)

    hist = compute_net_worth_history(db_path=empty_db_path)
    idx_by_dt = {d: i for i, d in enumerate(hist["dates"])}

    # On d_open and d_roll, both $120k retirement balance and $15k active CU balance are present ($135k, zero rollover cliff)
    assert hist["total_net_worth"][idx_by_dt[d_open]] == pytest.approx(135_000.0, abs=0.01)
    assert hist["total_net_worth"][idx_by_dt[d_roll]] == pytest.approx(135_000.0, abs=0.01)
    assert hist["trad_bal"][idx_by_dt[d_open]] == pytest.approx(120_000.0, abs=0.01)
    assert hist["trad_bal"][idx_by_dt[d_roll]] == pytest.approx(120_000.0, abs=0.01)

    # Day after d_leftover_end and Today: closed CU leftover $15k drops out cleanly; Today matches buckets ($120k)
    d_after_close = (today - timedelta(days=59)).isoformat()
    assert hist["total_net_worth"][idx_by_dt[d_after_close]] == pytest.approx(120_000.0, abs=0.01)
    assert hist["total_net_worth"][-1] == pytest.approx(buckets["total_net_worth"], abs=0.01)
    assert hist["liquid_net_worth"][-1] == pytest.approx(buckets["liquid_net_worth"], abs=0.01)


def test_unadjusted_close_valuation_stock_split_and_empirical_trade_fallback(empty_db_path: Path):
    today = eastern_today()
    d1 = (today - timedelta(days=120)).isoformat()
    d2 = (today - timedelta(days=60)).isoformat()
    d3 = (today - timedelta(days=10)).isoformat()

    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        # Insert synthetic ticker SPLITCO where historical close_price != dividend-adjusted adj_close
        conn.executemany(
            """
            INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate)
            VALUES (?, ?, ?, ?, ?, 0.04)
            """,
            [
                ("SPLITCO", d1, 200.0, 200.0, 160.0),  # Pre-dividend unadjusted close = $200, adj_close = $160
                ("SPLITCO", d2, 110.0, 110.0, 95.0),   # Post 2-for-1 split unadjusted close = $110
                ("SPLITCO", d3, 125.0, 125.0, 125.0),  # Latest bar close == adj_close = $125
            ],
        )

    brk = create_account("Taxable Brokerage", "taxable", owner="joint", db_path=empty_db_path)
    cit_401k = create_account("Private CIT 401k", "traditional", owner="person_1", db_path=empty_db_path)

    # Buy 10 shares of SPLITCO on d1 (funded by $2,000 opening cash), then 2-for-1 stock_split (+10 shares) on d2
    create_transaction(
        account_id=brk["id"],
        posted_date=d1,
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=2_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=brk["id"],
        posted_date=d1,
        tx_type="buy",
        payee="Buy SPLITCO",
        ticker="SPLITCO",
        shares_delta=10.0,
        price_per_share=200.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=brk["id"],
        posted_date=d2,
        tx_type="stock_split",
        payee="2-for-1 Split SPLITCO",
        ticker="SPLITCO",
        shares_delta=10.0,
        db_path=empty_db_path,
    )

    # Private 401k CIT (`MD_CIT_2055`) with ZERO market_prices rows: shares_in at price=0 on d1, reinvest_div at $50 on d2, buy at $55 on d3
    create_transaction(
        account_id=cit_401k["id"],
        posted_date=d2,
        tx_type="reinvest_div",
        payee="CIT Reinvest",
        ticker="MD_CIT_2055",
        shares_delta=10.0,
        price_per_share=50.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=cit_401k["id"],
        posted_date=d1,
        tx_type="shares_in",
        payee="Initial CIT Units",
        ticker="MD_CIT_2055",
        shares_delta=100.0,
        price_per_share=0.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=cit_401k["id"],
        posted_date=d3,
        tx_type="cash_in",
        payee="Employer Contribution",
        amount=550.0,
        category="contribution",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=cit_401k["id"],
        posted_date=d3,
        tx_type="buy",
        payee="Buy CIT",
        ticker="MD_CIT_2055",
        shares_delta=10.0,
        price_per_share=55.0,
        db_path=empty_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    hist = compute_net_worth_history(db_path=empty_db_path)
    idx_by_dt = {d: i for i, d in enumerate(hist["dates"])}

    # On d1: SPLITCO uses close_price=$200 (10 * 200 = $2,000, NOT adj_close $1,600);
    # MD_CIT_2055 falls back to earliest positive trade price $50 (100 * 50 = $5,000)
    assert hist["taxable_bal"][idx_by_dt[d1]] == pytest.approx(2_000.0, abs=0.01)
    assert hist["trad_bal"][idx_by_dt[d1]] == pytest.approx(5_000.0, abs=0.01)

    # On d2: SPLITCO has 20 shares * $110 close_price = $2,200; MD_CIT_2055 has 110 shares * $50 = $5,500
    assert hist["taxable_bal"][idx_by_dt[d2]] == pytest.approx(2_200.0, abs=0.01)
    assert hist["trad_bal"][idx_by_dt[d2]] == pytest.approx(5_500.0, abs=0.01)

    # On Today: SPLITCO 20 * $125 = $2,500; MD_CIT_2055 120 * $55 = $6,600; matches buckets to $0.01
    assert hist["fallback_priced_tickers"] == ["MD_CIT_2055"]
    assert hist["total_net_worth"][-1] == pytest.approx(buckets["total_net_worth"], abs=0.01)
    assert hist["total_net_worth"][-1] == pytest.approx(9_100.0, abs=0.01)


def test_liabilities_nonpositive_net_worth_flag_and_20_year_downsampling(empty_db_path: Path):
    today = eastern_today()
    d_early = (today - timedelta(days=365 * 20)).isoformat()
    d_mid = (today - timedelta(days=400)).isoformat()

    chk = create_account("Checking", "checking", owner="joint", db_path=empty_db_path)
    loan = create_account("Student Loan", "loan", owner="person_1", db_path=empty_db_path)

    # 20 years ago: $5,000 cash vs -$40,000 student loan -> Total Net Worth = -$35,000 (<= 0)
    create_transaction(
        account_id=chk["id"],
        posted_date=d_early,
        tx_type="opening_cash",
        payee="Initial Checking",
        amount=5_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=loan["id"],
        posted_date=d_early,
        tx_type="opening_cash",
        payee="Student Loan Principal",
        amount=-40_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    # 400 days ago: pay off loan to -$10,000 and add $80,000 savings -> Total Net Worth = +$75,000 (> 0)
    create_transaction(
        account_id=loan["id"],
        posted_date=d_mid,
        tx_type="cash_in",
        payee="Loan Paydown",
        amount=30_000.0,
        category="transfer",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=d_mid,
        tx_type="cash_in",
        payee="Bonus Savings",
        amount=80_000.0,
        category="income",
        db_path=empty_db_path,
    )

    hist = compute_net_worth_history(db_path=empty_db_path)
    assert len(hist["dates"]) <= 1050
    assert hist["has_liabilities"] is True
    assert hist["total_net_worth"][0] == pytest.approx(-35_000.0, abs=0.01)
    assert hist["liability_bal"][0] == pytest.approx(40_000.0, abs=0.01)
    assert hist["total_net_worth"][-1] == pytest.approx(75_000.0, abs=0.01)
    assert hist["liability_bal"][-1] == pytest.approx(10_000.0, abs=0.01)

    assert hist["range_summaries"]["max"]["has_nonpositive_total"] is True
    assert hist["range_summaries"]["1y"]["has_nonpositive_total"] is False


def test_moneydance_full_csnap_preservation_non_clobber_merge_and_rf_rates(tmp_path: Path):
    """
    Verifies > 10 historical Moneydance `csnap` snapshots survive conversion and import
    without `[-5:]` truncation, resolve authentic historical `lookup_rf_rate` yields,
    never clobber multi-column Yahoo OHLC rows on merge, and power `compute_net_worth_history`.
    """
    db_path = tmp_path / "md_csnap_full.db"
    init_database(db_path=db_path)

    # Seed rich multi-column OHLC bar for SPY on 2005-06-30 so we can verify merge doesn't clobber it
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            """
            INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate)
            VALUES ('SPY', '2005-06-30', 98.12, 119.18, 84.55, 0.0297)
            """
        )

    # Build a synthetic Moneydance JSON archive with 14 historical csnap dates for delisted CPQ
    # (1996..2002) plus an overlapping 2005-06-30 csnap for SPY
    cpq_snap_specs = [
        ("19960331", 18.0),
        ("19960630", 20.0),
        ("19960930", 22.0),
        ("19961231", 24.0),
        ("19970331", 26.0),
        ("19970630", 30.0),
        ("19970930", 35.0),
        ("19971231", 32.0),
        ("19980331", 28.0),
        ("19980630", 29.0),
        ("19981231", 42.0),
        ("19990630", 24.0),
        ("20000630", 26.0),
        ("20010630", 15.0),
    ]
    assert len(cpq_snap_specs) == 14  # Strictly > 10 historical snapshots

    all_items = [
        {"obj_type": "acct", "id": "root", "type": "r", "name": "Root"},
        {
            "obj_type": "curr",
            "id": "USD",
            "currid": "USD",
            "type": "c",
            "dec": "2",
            "name": "US Dollar",
        },
        {
            "obj_type": "curr",
            "id": "sec_cpq",
            "currid": "CPQ",
            "ticker": "CPQ",
            "type": "s",
            "dec": "4",
            "name": "Compaq Computer Corp",
            "rrate": str(1.0 / 15.0),
            "asof_dt": "20010630",
        },
        {
            "obj_type": "curr",
            "id": "sec_spy",
            "currid": "SPY",
            "ticker": "SPY",
            "type": "s",
            "dec": "4",
            "name": "SPDR S&P 500 ETF",
            "rrate": str(1.0 / 500.0),
            "asof_dt": "20250115",
        },
        {
            "obj_type": "acct",
            "id": "inv_1",
            "type": "v",
            "name": "90s Brokerage",
            "parentid": "root",
            "currid": "USD",
        },
        {
            "obj_type": "acct",
            "id": "sub_cpq",
            "type": "s",
            "name": "Compaq Computer",
            "parentid": "inv_1",
            "currid": "sec_cpq",
        },
        {
            "obj_type": "acct",
            "id": "sub_spy",
            "type": "s",
            "name": "SPDR S&P 500",
            "parentid": "inv_1",
            "currid": "sec_spy",
        },
        {
            "obj_type": "acct",
            "id": "cat_inc",
            "type": "i",
            "name": "Salary",
            "parentid": "root",
            "currid": "USD",
        },
        # Cash funding on 1996-03-15
        {
            "obj_type": "txn",
            "id": "tx_fund",
            "dt": "19960315",
            "td": "19960315",
            "desc": "Initial Deposit",
            "acctid": "inv_1",
            "stat": "X",
            "0.id": "s_fund",
            "0.acctid": "cat_inc",
            "0.pamt": "1000000",
            "0.samt": "-1000000",
        },
        # Buy 100 shares of CPQ @ $17.50 on 1996-03-31
        {
            "obj_type": "txn",
            "id": "tx_buy_cpq",
            "dt": "19960331",
            "td": "19960331",
            "desc": "Buy CPQ",
            "acctid": "inv_1",
            "stat": "X",
            "0.id": "s_cpq",
            "0.acctid": "sub_cpq",
            "0.pamt": "-175000",
            "0.samt": "1000000",
        },
        # Buy 10 shares of SPY @ $119.00 on 2005-06-30
        {
            "obj_type": "txn",
            "id": "tx_buy_spy",
            "dt": "20050630",
            "td": "20050630",
            "desc": "Buy SPY",
            "acctid": "inv_1",
            "stat": "X",
            "0.id": "s_spy",
            "0.acctid": "sub_spy",
            "0.pamt": "-119000",
            "0.samt": "100000",
        },
    ]
    for idx, (dt_md, px) in enumerate(cpq_snap_specs):
        all_items.append(
            {
                "obj_type": "csnap",
                "id": f"cs_cpq_{idx}",
                "curr": "sec_cpq",
                "dt": dt_md,
                "urt": f"{1.0 / px:.8f}",
            }
        )
    # Add overlapping csnap for SPY on 2005-06-30 with flat price 120.00 (must NOT clobber rich OHLC)
    all_items.append(
        {
            "obj_type": "csnap",
            "id": "cs_spy_ovl",
            "curr": "sec_spy",
            "dt": "20050630",
            "urt": f"{1.0 / 120.0:.8f}",
        }
    )

    md_archive = {"all_items": all_items}
    converted = convert_moneydance_to_backup_dict(md_archive)
    cpq_spots = [sp for sp in converted["spot_prices"] if sp[0] == "CPQ"]
    assert len(cpq_spots) == 14

    import_backup_dict(md_archive, db_path=db_path, import_mode="merge")

    with get_db_connection(db_path=db_path, write=False) as conn:
        cpq_rows = conn.execute(
            "SELECT price_date, close_price, rf_rate FROM market_prices WHERE ticker = 'CPQ' ORDER BY price_date ASC"
        ).fetchall()
        spy_ovl = conn.execute(
            "SELECT open_price, close_price, adj_close FROM market_prices WHERE ticker = 'SPY' AND price_date = '2005-06-30'"
        ).fetchone()

    assert len(cpq_rows) == 14
    assert cpq_rows[0]["price_date"] == "1996-03-31"
    assert cpq_rows[0]["close_price"] == pytest.approx(18.0, abs=1e-3)
    # 1996-03 TB3MS rate = 4.96% -> 0.0496 (not 2026 fallback_rf!)
    assert cpq_rows[0]["rf_rate"] == pytest.approx(lookup_rf_rate("1996-03-31", {}, 0.04), abs=1e-5)
    assert cpq_rows[10]["price_date"] == "1998-12-31"
    assert cpq_rows[10]["close_price"] == pytest.approx(42.0, abs=1e-3)

    # Rich SPY OHLC row on 2005-06-30 was NOT clobbered by flat csnap merge
    assert spy_ovl["open_price"] == pytest.approx(98.12)
    assert spy_ovl["close_price"] == pytest.approx(119.18)
    assert spy_ovl["adj_close"] == pytest.approx(84.55)

    # Verify compute_net_worth_history uses those preserved 1996-2001 csnap prices!
    hist = compute_net_worth_history(db_path=db_path)
    idx_by_dt = {d: i for i, d in enumerate(hist["dates"])}
    # Cash left after buying CPQ ($10,000 - $1,750 = $8,250) + 100 CPQ * $42 on 1998-12-31 = $12,450
    assert hist["taxable_bal"][idx_by_dt["1998-12-31"]] == pytest.approx(12_450.0, abs=0.01)


def test_range_scoped_categorized_fallback_tickers_and_zero_live_yahoo_on_read_path(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies:
      1. `compute_net_worth_history` NEVER triggers live Yahoo HTTP downloads on the read path,
         even when `EBENEZER_OFFLINE_MARKET_DATA=0` and `enable_yahoo_finance=True`.
      2. `range_summaries[rk]` accurately scopes `fallback_priced_tickers`,
         `downloadable_fallback_tickers`, and `unavailable_fallback_tickers` to each window
         (`1y` excludes a closed 1998 `CPQ` trade while `max` includes it).
      3. Running `backfill_historical_register_prices` removes backfilled `SPY` (`1997`) from
         `fallback_priced_tickers` and moves 404 delisted `CPQ` into `unavailable_fallback_tickers`
         (and preserves `'unavailable'` across `ebenezer_backup_v1` export/import).
    """
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")

    brk = create_account("Brokerage", "taxable", owner="joint", db_path=empty_db_path)
    today = eastern_today()
    recent_dt = (today - timedelta(days=60)).isoformat()

    # Deposit cash + buy SPY in 1997 (bundled SPY starts 2000-01-03 -> fallback in 1997..1999!)
    create_transaction(
        account_id=brk["id"],
        posted_date="1997-06-16",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=25_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=brk["id"],
        posted_date="1997-06-16",
        tx_type="buy",
        payee="Buy SPY",
        ticker="SPY",
        shares_delta=50.0,
        price_per_share=88.50,
        db_path=empty_db_path,
    )
    # Buy & sell delisted CPQ in 1998..2001 (insert 1 spot price in 2001 so create_transaction succeeds with Yahoo on,
    # or insert spot row for 2001-06-01 while 1998-03-10 is earlier -> fallback in 1998..2001, closed in 2001!)
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate) VALUES ('CPQ', '2001-06-01', 15.0, 15.0, 15.0, 0.0349)"
        )
    create_transaction(
        account_id=brk["id"],
        posted_date="1998-03-10",
        tx_type="buy",
        payee="Buy CPQ",
        ticker="CPQ",
        shares_delta=100.0,
        price_per_share=26.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=brk["id"],
        posted_date="2001-09-04",
        tx_type="sell",
        payee="Sell CPQ",
        ticker="CPQ",
        shares_delta=-100.0,
        price_per_share=12.0,
        db_path=empty_db_path,
    )
    # Recent private MD_CIT_RECENT trade (held in 1Y window -> unavailable/private in both 1Y and Max!)
    create_transaction(
        account_id=brk["id"],
        posted_date=recent_dt,
        tx_type="shares_in",
        payee="Private CIT",
        ticker="MD_CIT_RECENT",
        shares_delta=20.0,
        price_per_share=50.0,
        db_path=empty_db_path,
    )
    # Also include a ticker UNSEEDED_OLD closed in 1999 with 0 market_prices rows inserted directly
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            """
            INSERT INTO transactions (
                account_id, posted_date, tx_type, payee, amount, category, ticker,
                asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                fingerprint, version, updated_at
            ) VALUES (?, '1999-02-10', 'shares_in', 'Spin-off', 0.0, 'investment', 'SUNW',
                      'stock', 10.0, 35.0, 0.0, 350.0, 'fp-sunw-buy', 1, '2026-01-01T00:00:00Z'),
                     (?, '1999-11-15', 'shares_out', 'Merger', 0.0, 'investment', 'SUNW',
                      'stock', -10.0, 60.0, 0.0, -350.0, 'fp-sunw-sell', 1, '2026-01-01T00:00:00Z')
            """,
            (brk["id"], brk["id"]),
        )

    # Read path MUST make 0 live Yahoo calls even with EBENEZER_OFFLINE_MARKET_DATA=0!
    with patch("ebenezer.market_data.download_ticker_data") as mock_live_dl:
        hist_before = compute_net_worth_history(db_path=empty_db_path)
    mock_live_dl.assert_not_called()

    rs_1y = hist_before["range_summaries"]["1y"]
    rs_5y = hist_before["range_summaries"]["5y"]
    rs_max = hist_before["range_summaries"]["max"]

    # 1Y and 5Y ONLY include recent MD_CIT_RECENT (NOT 1990s CPQ, SUNW, or SPY!)
    assert rs_1y["fallback_priced_tickers"] == ["MD_CIT_RECENT"]
    assert rs_1y["downloadable_fallback_tickers"] == []
    assert rs_1y["unavailable_fallback_tickers"] == ["MD_CIT_RECENT"]
    assert rs_5y["fallback_priced_tickers"] == ["MD_CIT_RECENT"]

    # Max includes CPQ, MD_CIT_RECENT, SPY, SUNW: downloadable=[CPQ, SPY, SUNW], unavailable=[MD_CIT_RECENT]
    assert rs_max["fallback_priced_tickers"] == ["CPQ", "MD_CIT_RECENT", "SPY", "SUNW"]
    assert rs_max["downloadable_fallback_tickers"] == ["CPQ", "SPY", "SUNW"]
    assert rs_max["unavailable_fallback_tickers"] == ["MD_CIT_RECENT"]
    assert hist_before["fallback_priced_tickers"] == rs_max["fallback_priced_tickers"]

    # Now run one-time backfill: SPY downloads 1993+ history, CPQ & SUNW return 404 unavailable
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        existing_spy = [
            (r["ticker"], r["price_date"], r["open_price"], r["close_price"], r["adj_close"], r["rf_rate"])
            for r in conn.execute(
                "SELECT ticker, price_date, open_price, close_price, adj_close, rf_rate FROM market_prices WHERE ticker = 'SPY' ORDER BY price_date ASC"
            ).fetchall()
        ]

    def _mock_bf(ticker: str, rf_by_month, min_days: int = 1, period1: int = 0, now_utc=None):
        if ticker == "SPY":
            return [
                ("SPY", "1993-01-29", 24.6, 43.94, 24.6, 0.03),
                ("SPY", "1997-05-30", 58.0, 85.0, 58.0, 0.0505),
            ] + existing_spy
        raise ValueError(f"Ticker '{ticker}' not found on Yahoo Finance (HTTP 404).")

    with (
        patch("ebenezer.market_data.fetch_fred_latest_rf_by_month", side_effect=lambda base, **kw: dict(base)),
        patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_mock_bf),
    ):
        bf_res = backfill_historical_register_prices(db_path=empty_db_path)

    assert bf_res["backfilled_tickers"] == ["SPY"]
    assert bf_res["unavailable_tickers"] == ["CPQ", "SUNW"]

    hist_after = compute_net_worth_history(db_path=empty_db_path)
    rs_max_after = hist_after["range_summaries"]["max"]
    # SPY now has 1993+ EOD coverage -> disappears from fallback_priced_tickers!
    # CPQ and SUNW stay on register/spot fallback -> move into unavailable_fallback_tickers (0 downloadable left!)
    assert rs_max_after["fallback_priced_tickers"] == ["CPQ", "MD_CIT_RECENT", "SUNW"]
    assert rs_max_after["downloadable_fallback_tickers"] == []
    assert rs_max_after["unavailable_fallback_tickers"] == ["CPQ", "MD_CIT_RECENT", "SUNW"]

    # Export backup and restore onto a fresh DB -> 'unavailable' status for CPQ & SUNW survives roundtrip!
    exported = export_backup_dict(db_path=empty_db_path)
    assert any(r["ticker"] == "CPQ" and r["status"] == "unavailable" for r in exported["market_ticker_backfill_status"])
    restored_db = empty_db_path.parent / "restored_check.db"
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    import_backup_dict(exported, db_path=restored_db)
    hist_restored = compute_net_worth_history(db_path=restored_db)
    # On restored_db, CPQ & SUNW stay unavailable while SPY (only seeded 2000+ on new machine) becomes downloadable again!
    assert "CPQ" in hist_restored["range_summaries"]["max"]["unavailable_fallback_tickers"]
    assert "SUNW" in hist_restored["range_summaries"]["max"]["unavailable_fallback_tickers"]
    assert hist_restored["range_summaries"]["max"]["downloadable_fallback_tickers"] == ["SPY"]


def test_positive_credit_balance_on_liability_account_never_nets_real_debt(empty_db_path: Path):
    """
    Regression test: a positive credit balance (+$15,000 refund/overpayment) on Card A
    must flow into `cash_bal` and NEVER net against or mask real debt (-$9,500) on Card B
    in either `compute_portfolio_buckets()` or `compute_net_worth_history()`.
    """
    today = eastern_today()
    d_start = (today - timedelta(days=90)).isoformat()
    d_mid = (today - timedelta(days=30)).isoformat()

    chk = create_account("Joint Checking", "checking", owner="joint", db_path=empty_db_path)
    card_a = create_account("Card A (Refund Credit)", "credit_card", owner="person_1", db_path=empty_db_path)
    card_b = create_account("Card B (Carried Debt)", "credit_card", owner="person_2", db_path=empty_db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=d_start,
        tx_type="opening_cash",
        payee="Checking Opening",
        amount=20_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=card_a["id"],
        posted_date=d_start,
        tx_type="opening_cash",
        payee="Card A Overpayment Credit",
        amount=15_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=card_b["id"],
        posted_date=d_start,
        tx_type="opening_cash",
        payee="Card B Balance",
        amount=-9_500.0,
        category="opening",
        db_path=empty_db_path,
    )
    # Add a neutral mid-point check entry so multiple historical dates exist before Today
    create_transaction(
        account_id=chk["id"],
        posted_date=d_mid,
        tx_type="cash_in",
        payee="Zero Interest Posting",
        amount=0.0,
        category="interest",
        db_path=empty_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    hist = compute_net_worth_history(db_path=empty_db_path)

    # Portfolio buckets invariants
    assert buckets["liability_bal"] == pytest.approx(-9_500.0, abs=0.01)
    assert buckets[DecumulationKeys.CASH_BAL] == pytest.approx(35_000.0, abs=0.01)
    assert buckets["ticker_dollars"]["CASH"] == pytest.approx(35_000.0, abs=0.01)
    assert buckets[DecumulationKeys.OVERALL_ALLOCATION][DecumulationKeys.CASH_PCT] == pytest.approx(100.0, abs=0.01)
    assert buckets[DecumulationKeys.BUCKET_ALLOCATIONS][DecumulationKeys.CASH][
        DecumulationKeys.CASH_PCT
    ] == pytest.approx(100.0, abs=0.01)
    assert buckets["liquid_net_worth"] == pytest.approx(35_000.0, abs=0.01)
    assert buckets["other_asset_bal"] == pytest.approx(0.0, abs=0.01)
    # Net worth reflects exact net (+$5,500 from Card A + Card B relative to $20,000 Checking)
    assert buckets["total_net_worth"] == pytest.approx(25_500.0, abs=0.01)

    # Net worth history invariants across EVERY historical date and Today
    assert len(hist["dates"]) >= 3
    assert hist["has_liabilities"] is True
    for i, dt_iso in enumerate(hist["dates"]):
        assert hist["liability_bal"][i] == pytest.approx(9_500.0, abs=0.01), f"Masked debt on {dt_iso}"
        assert hist["cash_bal"][i] == pytest.approx(35_000.0, abs=0.01), f"Missing credit balance in cash on {dt_iso}"
        assert hist["liquid_net_worth"][i] == pytest.approx(35_000.0, abs=0.01)
        assert hist["total_net_worth"][i] == pytest.approx(25_500.0, abs=0.01)

    # Final Today point matches compute_portfolio_buckets() to $0.00
    assert hist["cash_bal"][-1] == pytest.approx(buckets[DecumulationKeys.CASH_BAL], abs=0.0)
    assert hist["liability_bal"][-1] == pytest.approx(abs(buckets["liability_bal"]), abs=0.0)
    assert hist["liquid_net_worth"][-1] == pytest.approx(buckets["liquid_net_worth"], abs=0.0)
    assert hist["other_asset_bal"][-1] == pytest.approx(buckets["other_asset_bal"], abs=0.0)
    assert hist["total_net_worth"][-1] == pytest.approx(buckets["total_net_worth"], abs=0.0)


def test_single_credit_card_positive_credit_balance_only_reports_zero_liabilities(empty_db_path: Path):
    """
    When a single liability account carries only a positive credit balance (+$500) with zero
    debt anywhere, `liability_bal == 0.0`, `has_liabilities is False`, and `total_net_worth`
    still includes `+$500` via `cash_bal`.
    """
    today = eastern_today()
    d_start = (today - timedelta(days=45)).isoformat()

    chk = create_account("Checking", "checking", owner="joint", db_path=empty_db_path)
    card = create_account("Refunded Card", "credit_card", owner="person_1", db_path=empty_db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=d_start,
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=10_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=card["id"],
        posted_date=d_start,
        tx_type="opening_cash",
        payee="Merchant Refund Credit",
        amount=500.0,
        category="opening",
        db_path=empty_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    hist = compute_net_worth_history(db_path=empty_db_path)

    assert buckets["liability_bal"] == 0.0
    assert buckets[DecumulationKeys.CASH_BAL] == pytest.approx(10_500.0, abs=0.01)
    assert buckets["liquid_net_worth"] == pytest.approx(10_500.0, abs=0.01)
    assert buckets["total_net_worth"] == pytest.approx(10_500.0, abs=0.01)

    assert hist["has_liabilities"] is False
    assert all(v == 0.0 for v in hist["liability_bal"])
    assert all(v == pytest.approx(10_500.0, abs=0.01) for v in hist["cash_bal"])
    assert all(v == pytest.approx(10_500.0, abs=0.01) for v in hist["total_net_worth"])
    assert hist["total_net_worth"][-1] == pytest.approx(buckets["total_net_worth"], abs=0.0)


def test_positive_security_position_on_liability_account_never_nets_debt(empty_db_path: Path):
    """
    If a liability account ever holds a positive security position (`mkt_val > 0`),
    it routes consistently into `other_asset_bal` across `compute_portfolio_buckets()`
    and `compute_net_worth_history()`, never netting down real debt on other accounts.
    """
    today = eastern_today()
    d_start = (today - timedelta(days=30)).isoformat()

    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            """
            INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate)
            VALUES ('COLLAT', ?, 200.0, 200.0, 200.0, 0.04)
            """,
            (d_start,),
        )

    chk = create_account("Checking", "checking", owner="joint", db_path=empty_db_path)
    loan = create_account("Auto Loan", "loan", owner="person_1", db_path=empty_db_path)
    card = create_account("Secured Card", "credit_card", owner="person_1", db_path=empty_db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=d_start,
        tx_type="opening_cash",
        payee="Checking",
        amount=5_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=loan["id"],
        posted_date=d_start,
        tx_type="opening_cash",
        payee="Loan Principal",
        amount=-12_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=card["id"],
        posted_date=d_start,
        tx_type="shares_in",
        payee="Collateral Shares",
        ticker="COLLAT",
        shares_delta=10.0,
        price_per_share=200.0,
        db_path=empty_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    hist = compute_net_worth_history(db_path=empty_db_path)

    assert buckets["liability_bal"] == pytest.approx(-12_000.0, abs=0.01)
    assert buckets["other_asset_bal"] == pytest.approx(2_000.0, abs=0.01)
    assert buckets[DecumulationKeys.CASH_BAL] == pytest.approx(5_000.0, abs=0.01)
    assert buckets["liquid_net_worth"] == pytest.approx(5_000.0, abs=0.01)
    assert buckets["total_net_worth"] == pytest.approx(-5_000.0, abs=0.01)

    assert hist["has_liabilities"] is True
    for i in range(len(hist["dates"])):
        assert hist["liability_bal"][i] == pytest.approx(12_000.0, abs=0.01)
        assert hist["other_asset_bal"][i] == pytest.approx(2_000.0, abs=0.01)
        assert hist["cash_bal"][i] == pytest.approx(5_000.0, abs=0.01)
        assert hist["total_net_worth"][i] == pytest.approx(-5_000.0, abs=0.01)
    assert hist["total_net_worth"][-1] == pytest.approx(buckets["total_net_worth"], abs=0.0)
    assert hist["liability_bal"][-1] == pytest.approx(abs(buckets["liability_bal"]), abs=0.0)


def test_roth_only_and_hsa_separation_in_buckets_upcoming_and_history(empty_db_path: Path):
    """
    Verifies `roth_only_bal` and `hsa_bal` partition `roth_bal` cent-for-cent across
    `compute_portfolio_buckets()`, `upcoming_summary`, and `compute_net_worth_history()`.
    """
    today = eastern_today()
    d_open = (today - timedelta(days=60)).isoformat()
    d_mid = (today - timedelta(days=20)).isoformat()
    d_future = (today + timedelta(days=7)).isoformat()

    chk = create_account("Checking", "checking", owner="person_1", db_path=empty_db_path)
    roth = create_account("Roth IRA", "roth", owner="person_1", db_path=empty_db_path)
    hsa = create_account("Health Savings Account", "hsa", owner="person_1", db_path=empty_db_path)

    create_transaction(chk["id"], d_open, "Checking Open", 10_000.0, tx_type="opening_cash", db_path=empty_db_path)
    create_transaction(roth["id"], d_open, "Roth Open", 40_000.0, tx_type="opening_cash", db_path=empty_db_path)
    create_transaction(hsa["id"], d_open, "HSA Open", 10_000.0, tx_type="opening_cash", db_path=empty_db_path)
    create_transaction(hsa["id"], d_mid, "HSA Contribution", 2_500.0, tx_type="cash_in", category="contribution", db_path=empty_db_path)

    # Upcoming transfers / medical outflows
    create_transaction(
        chk["id"],
        d_future,
        "Planned Roth Transfer",
        -2_000.0,
        tx_type="transfer",
        transfer_account_id=roth["id"],
        db_path=empty_db_path,
    )
    create_transaction(
        hsa["id"],
        d_future,
        "Upcoming Dental Outlay",
        -500.0,
        tx_type="cash_out",
        category="healthcare",
        db_path=empty_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    assert buckets["roth_only_bal"] == pytest.approx(40_000.0, abs=0.01)
    assert buckets[DecumulationKeys.HSA_BAL] == pytest.approx(12_500.0, abs=0.01)
    assert buckets[DecumulationKeys.ROTH_BAL] == pytest.approx(52_500.0, abs=0.01)
    assert buckets["roth_only_bal"] + buckets[DecumulationKeys.HSA_BAL] == pytest.approx(
        buckets[DecumulationKeys.ROTH_BAL], abs=0.0
    )

    up = buckets["upcoming_summary"]
    assert up["after_upcoming_roth_only_bal"] == pytest.approx(42_000.0, abs=0.01)
    assert up["after_upcoming_hsa_bal"] == pytest.approx(12_000.0, abs=0.01)
    assert up["after_upcoming_roth_bal"] == pytest.approx(54_000.0, abs=0.01)

    hist = compute_net_worth_history(db_path=empty_db_path)
    idx_by_dt = {d: i for i, d in enumerate(hist["dates"])}
    assert hist["roth_only_bal"][idx_by_dt[d_open]] == pytest.approx(40_000.0, abs=0.01)
    assert hist["hsa_bal"][idx_by_dt[d_open]] == pytest.approx(10_000.0, abs=0.01)
    assert hist["hsa_bal"][idx_by_dt[d_mid]] == pytest.approx(12_500.0, abs=0.01)

    for i in range(len(hist["dates"])):
        assert hist["roth_only_bal"][i] + hist["hsa_bal"][i] == pytest.approx(
            hist["roth_bal"][i], abs=0.01
        )
    assert hist["roth_only_bal"][-1] == pytest.approx(buckets["roth_only_bal"], abs=0.0)
    assert hist["hsa_bal"][-1] == pytest.approx(buckets[DecumulationKeys.HSA_BAL], abs=0.0)

