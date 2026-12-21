"""
Unit and API tests for Today-Scoped Live Balances (`posted_date <= today_iso`),
Deduplicated `upcoming_summary` Telemetry, Statement Reconciliation Immunity Against
Future-Dated Entries, and Unbounded Register `To` Date / `hidden_after_end_count` Filtering.
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ebenezer.config import DecumulationKeys
from ebenezer.database import (
    compute_account_ledgers,
    compute_net_worth_history,
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_transaction,
    get_db_connection,
    preview_account_reconcile,
    query_transactions,
    reconcile_account,
    update_account,
)
from ebenezer.main import app


def test_venture_x_upcoming_transfer_today_balances_history_reconcile_and_query(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verifies the Venture X future credit-card payment scenario end-to-end:
      - Checking `+$20,000` (`<= today`) and Credit Card `-$15,000` (`<= today`)
      - Paired future transfer (`today + 7 days`) `Checking -> Credit Card` for `$14,200`
      - Today-scoped balances vs. `after_upcoming_*` & deduplicated `upcoming_transfer_count == 1`
      - Zero cliff between Yesterday and Today in `compute_net_worth_history()`
      - `reconcile_account` against today's `-$15,000.00` statement balance creates zero bogus adjustment
      - `GET /api/transactions` returns `is_upcoming == True`, chronological `running_cash`, and exact `hidden_after_end_count`.
    """
    monkeypatch.setenv("EBENEZER_DB_PATH", str(empty_db_path))

    today = eastern_today()
    today_iso = today.isoformat()
    yesterday_iso = (today - timedelta(days=1)).isoformat()
    open_iso = (today - timedelta(days=20)).isoformat()
    start_1y_iso = (today - timedelta(days=365)).isoformat()
    future_iso = (today + timedelta(days=7)).isoformat()

    chk = create_account("Primary Checking", "checking", owner="joint", db_path=empty_db_path)
    cc = create_account("Venture X Card", "credit_card", owner="joint", db_path=empty_db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=open_iso,
        tx_type="opening_cash",
        payee="Opening Checking Balance",
        amount=20_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=cc["id"],
        posted_date=open_iso,
        tx_type="cash_out",
        payee="Prior Card Purchases",
        amount=-15_000.0,
        category="essential",
        db_path=empty_db_path,
    )
    # Neutral entry on yesterday so yesterday is explicitly present in eval_dates even on weekends
    create_transaction(
        account_id=chk["id"],
        posted_date=yesterday_iso,
        tx_type="cash_in",
        payee="Zero Check",
        amount=0.0,
        category="interest",
        db_path=empty_db_path,
    )
    # Paired future transfer (`today + 7 days`): Checking -> Venture X Card ($14,200)
    xfer_tx = create_transaction(
        account_id=chk["id"],
        posted_date=future_iso,
        tx_type="transfer",
        payee="Autopay Venture X",
        amount=-14_200.0,
        transfer_account_id=cc["id"],
        db_path=empty_db_path,
    )
    assert xfer_tx["transfer_tx_id"] is not None

    ledgers = compute_account_ledgers(db_path=empty_db_path)
    chk_acct = ledgers["accounts_by_id"][chk["id"]]
    cc_acct = ledgers["accounts_by_id"][cc["id"]]

    assert chk_acct["cash_balance"] == pytest.approx(20_000.0, abs=0.01)
    assert chk_acct["total_balance"] == pytest.approx(20_000.0, abs=0.01)
    assert chk_acct["upcoming_transaction_count"] == 1
    assert chk_acct["upcoming_cash_delta"] == pytest.approx(-14_200.0, abs=0.01)
    assert chk_acct["ending_cash_balance"] == pytest.approx(5_800.0, abs=0.01)
    assert chk_acct["ending_total_balance"] == pytest.approx(5_800.0, abs=0.01)
    assert chk_acct["next_upcoming_date"] == future_iso

    assert cc_acct["cash_balance"] == pytest.approx(-15_000.0, abs=0.01)
    assert cc_acct["total_balance"] == pytest.approx(-15_000.0, abs=0.01)
    assert cc_acct["upcoming_transaction_count"] == 1
    assert cc_acct["upcoming_cash_delta"] == pytest.approx(14_200.0, abs=0.01)
    assert cc_acct["ending_cash_balance"] == pytest.approx(-800.0, abs=0.01)
    assert cc_acct["ending_total_balance"] == pytest.approx(-800.0, abs=0.01)
    assert cc_acct["next_upcoming_date"] == future_iso

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    assert buckets[DecumulationKeys.CASH_BAL] == pytest.approx(20_000.0, abs=0.01)
    assert buckets["liability_bal"] == pytest.approx(-15_000.0, abs=0.01)
    assert buckets["liquid_net_worth"] == pytest.approx(20_000.0, abs=0.01)
    assert buckets["total_net_worth"] == pytest.approx(5_000.0, abs=0.01)

    upcoming = buckets["upcoming_summary"]
    assert upcoming["as_of_date"] == today_iso
    assert upcoming["upcoming_entry_count"] == 2
    assert upcoming["upcoming_transfer_count"] == 1
    assert upcoming["upcoming_transfer_amount"] == pytest.approx(14_200.0, abs=0.01)
    assert upcoming["upcoming_non_transfer_count"] == 0
    assert upcoming["upcoming_non_transfer_net"] == pytest.approx(0.0, abs=0.01)
    assert upcoming["after_upcoming_cash_bal"] == pytest.approx(5_800.0, abs=0.01)
    assert upcoming["after_upcoming_liability_bal"] == pytest.approx(-800.0, abs=0.01)
    assert upcoming["after_upcoming_liquid_net_worth"] == pytest.approx(5_800.0, abs=0.01)
    assert upcoming["after_upcoming_total_net_worth"] == pytest.approx(5_000.0, abs=0.01)
    assert len(upcoming["affected_accounts"]) == 2

    # Net Worth History: ends on today_iso (zero future date leak) and Yesterday == Today Liabilities == $15,000
    hist = compute_net_worth_history(db_path=empty_db_path)
    assert hist["dates"][-1] == today_iso
    assert all(d <= today_iso for d in hist["dates"])
    idx_by_dt = {d: i for i, d in enumerate(hist["dates"])}
    assert hist["liability_bal"][idx_by_dt[yesterday_iso]] == pytest.approx(15_000.0, abs=0.01)
    assert hist["liability_bal"][idx_by_dt[today_iso]] == pytest.approx(15_000.0, abs=0.01)
    assert hist["total_net_worth"][idx_by_dt[yesterday_iso]] == pytest.approx(5_000.0, abs=0.01)
    assert hist["total_net_worth"][idx_by_dt[today_iso]] == pytest.approx(5_000.0, abs=0.01)

    # Preview & Reconcile against today's -$15,000.00 statement balance: ZERO bogus $14,200 adjustment!
    rec_prev = preview_account_reconcile(
        account_id=cc["id"],
        as_of_date=today_iso,
        target_cash_balance=-15_000.0,
        db_path=empty_db_path,
    )
    assert rec_prev["derived_ending_balance"] == pytest.approx(-15_000.0, abs=0.01)
    assert rec_prev["ending_balance_diff"] == pytest.approx(0.0, abs=0.01)

    rec_res = reconcile_account(
        account_id=cc["id"],
        as_of_date=today_iso,
        target_cash_balance=-15_000.0,
        db_path=empty_db_path,
    )
    assert rec_res["adjustments_created"] == []
    assert rec_res["account"]["cash_balance"] == pytest.approx(-15_000.0, abs=0.01)
    assert rec_res["account"]["ending_cash_balance"] == pytest.approx(-800.0, abs=0.01)

    # Dashboard payload passes upcoming_summary through widgets.net_worth_buckets
    with TestClient(app) as client:
        dash_resp = client.get("/api/dashboard")
        assert dash_resp.status_code == 200
        dash_nw = dash_resp.json()["widgets"]["net_worth_buckets"]
        assert dash_nw["upcoming_summary"]["upcoming_transfer_count"] == 1
        assert dash_nw["upcoming_summary"]["upcoming_transfer_amount"] == pytest.approx(14_200.0, abs=0.01)

        # GET /api/transactions with 1Y start_date and NO end_date returns upcoming rows at top
        all_open_resp = client.get(f"/api/transactions?start_date={start_1y_iso}")
        assert all_open_resp.status_code == 200
        all_open_data = all_open_resp.json()
        assert all_open_data["hidden_after_end_count"] == 0
        top_two = all_open_data["transactions"][:2]
        assert len(top_two) == 2
        assert all(row["is_upcoming"] is True for row in top_two)
        assert all(row["posted_date"] == future_iso for row in top_two)

        cc_open_resp = client.get(f"/api/transactions?account_id={cc['id']}&start_date={start_1y_iso}")
        assert cc_open_resp.status_code == 200
        cc_txs = cc_open_resp.json()["transactions"]
        assert len(cc_txs) == 2
        assert cc_txs[0]["posted_date"] == future_iso
        assert cc_txs[0]["is_upcoming"] is True
        assert cc_txs[0]["reconciled"] is False
        assert cc_txs[0]["running_cash"] == pytest.approx(-800.0, abs=0.01)
        assert cc_txs[1]["posted_date"] == open_iso
        assert cc_txs[1]["is_upcoming"] is False
        assert cc_txs[1]["reconciled"] is True
        assert cc_txs[1]["running_cash"] == pytest.approx(-15_000.0, abs=0.01)

        # Passing end_date=today hides upcoming rows and reports exact hidden_after_end_count (1 per acct, 2 all)
        cc_end_resp = client.get(
            f"/api/transactions?account_id={cc['id']}&start_date={start_1y_iso}&end_date={today_iso}"
        )
        assert cc_end_resp.status_code == 200
        cc_end_json = cc_end_resp.json()
        assert len(cc_end_json["transactions"]) == 1
        assert cc_end_json["hidden_after_end_count"] == 1

        all_end_resp = client.get(f"/api/transactions?start_date={start_1y_iso}&end_date={today_iso}")
        assert all_end_resp.status_code == 200
        all_end_json = all_end_resp.json()
        assert all(not row["is_upcoming"] for row in all_end_json["transactions"])
        assert all_end_json["hidden_after_end_count"] == 2

        # Category filter that does not match upcoming transfers reports hidden_after_end_count == 0
        cat_end_resp = client.get(
            f"/api/transactions?start_date={start_1y_iso}&end_date={today_iso}&category=groceries"
        )
        assert cat_end_resp.status_code == 200
        assert cat_end_resp.json()["hidden_after_end_count"] == 0


def test_upcoming_shares_non_transfer_flows_trade_price_fallback_and_closed_accounts(
    empty_db_path: Path,
):
    """
    Verifies edge cases across `compute_account_ledgers`, `compute_portfolio_buckets`, and
    `compute_register_cash_flow_telemetry`:
      1. Future share purchases (`posted_date > today`) do not inflate today's `positions` or `invested_value`,
         while populating `ending_invested_value` and `after_upcoming_taxable_bal`.
      2. Private/unseeded tickers prefer `<= today` register trade prices over future trade prices.
      3. Non-transfer upcoming entries (`cash_in` / `cash_out`) populate `upcoming_non_transfer_count` &
         `upcoming_non_transfer_net` without leaking into Trailing 12M / YTD `compute_register_cash_flow_telemetry`.
      4. Closed (`is_closed = True`) accounts are excluded from `upcoming_summary`.
    """
    today = eastern_today()
    today_iso = today.isoformat()
    past_iso = (today - timedelta(days=30)).isoformat()
    future_iso = (today + timedelta(days=10)).isoformat()

    chk = create_account("Household Checking", "checking", owner="joint", db_path=empty_db_path)
    brk = create_account("Joint Brokerage", "taxable", owner="joint", db_path=empty_db_path)
    closed_acct = create_account("Old Closed Card", "credit_card", owner="person_1", db_path=empty_db_path)
    update_account(closed_acct["id"], {"is_closed": True}, db_path=empty_db_path)

    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute("DELETE FROM market_prices WHERE ticker = 'VTI' AND price_date > ?", (today_iso,))
        conn.execute(
            """
            INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate)
            VALUES ('VTI', ?, 250.0, 250.0, 250.0, 0.04)
            """,
            (today_iso,),
        )

    create_transaction(
        account_id=chk["id"],
        posted_date=past_iso,
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=10_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=past_iso,
        tx_type="cash_out",
        payee="Past Groceries",
        amount=-1_200.0,
        category="groceries",
        db_path=empty_db_path,
    )
    # Upcoming utility bill (-$350) and upcoming bonus (+$2,000) -> non-transfer net = +$1,650
    create_transaction(
        account_id=chk["id"],
        posted_date=future_iso,
        tx_type="cash_out",
        payee="Scheduled Utility Bill",
        amount=-350.0,
        category="utilities",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=future_iso,
        tx_type="cash_in",
        payee="Scheduled Bonus",
        amount=2_000.0,
        category="income",
        db_path=empty_db_path,
    )
    # Closed account future entry must NOT count in upcoming_summary
    create_transaction(
        account_id=closed_acct["id"],
        posted_date=future_iso,
        tx_type="cash_out",
        payee="Ignored Closed Entry",
        amount=-999.0,
        category="essential",
        db_path=empty_db_path,
    )

    # Brokerage: 10 shares of private `MD_PRIV_FUND` @ $100 on past_iso, plus future buy of 5 shares @ $200
    # and future buy of 4 shares of VTI @ $250 (funded by $2,000 opening cash on past_iso)
    create_transaction(
        account_id=brk["id"],
        posted_date=past_iso,
        tx_type="opening_cash",
        payee="Brokerage Cash",
        amount=3_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=brk["id"],
        posted_date=past_iso,
        tx_type="buy",
        payee="Buy Private Fund",
        ticker="MD_PRIV_FUND",
        shares_delta=10.0,
        price_per_share=100.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=brk["id"],
        posted_date=future_iso,
        tx_type="buy",
        payee="Future Private Fund Add",
        ticker="MD_PRIV_FUND",
        shares_delta=5.0,
        price_per_share=200.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=brk["id"],
        posted_date=future_iso,
        tx_type="buy",
        payee="Future VTI Buy",
        ticker="VTI",
        shares_delta=4.0,
        price_per_share=250.0,
        db_path=empty_db_path,
    )

    ledgers = compute_account_ledgers(db_path=empty_db_path)
    brk_acct = ledgers["accounts_by_id"][brk["id"]]
    # Today on brk: $3,000 - $1,000 = $2,000 cash; 10 sh MD_PRIV_FUND @ $100 (NOT future $200!) = $1,000 invested
    assert brk_acct["cash_balance"] == pytest.approx(2_000.0, abs=0.01)
    assert brk_acct["invested_value"] == pytest.approx(1_000.0, abs=0.01)
    assert brk_acct["total_balance"] == pytest.approx(3_000.0, abs=0.01)
    assert [p["ticker"] for p in brk_acct["positions"]] == ["MD_PRIV_FUND"]
    assert brk_acct["positions"][0]["shares"] == pytest.approx(10.0, abs=1e-6)
    assert brk_acct["positions"][0]["live_price"] == pytest.approx(100.0, abs=0.01)

    # Ending on brk: $2,000 - $1,000 (5*200) - $1,000 (4*250) = $0 cash; 15*100 + 4*250 = $2,500 invested
    assert brk_acct["ending_cash_balance"] == pytest.approx(0.0, abs=0.01)
    assert brk_acct["ending_invested_value"] == pytest.approx(2_500.0, abs=0.01)
    assert brk_acct["ending_total_balance"] == pytest.approx(2_500.0, abs=0.01)

    # Evaluate as_of_date=future_iso: all future entries become current
    ledgers_future = compute_account_ledgers(db_path=empty_db_path, as_of_date=future_iso)
    assert ledgers_future["accounts_by_id"][brk["id"]]["upcoming_transaction_count"] == 0
    assert ledgers_future["accounts_by_id"][chk["id"]]["cash_balance"] == pytest.approx(10_450.0, abs=0.01)

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    up = buckets["upcoming_summary"]
    assert up["upcoming_entry_count"] == 4  # 2 in chk + 2 in brk (closed_acct excluded!)
    assert up["upcoming_transfer_count"] == 0
    assert up["upcoming_non_transfer_count"] == 4
    # Net cash delta of non-transfers: -350 + 2000 - 1000 - 1000 = -350
    assert up["upcoming_non_transfer_net"] == pytest.approx(-350.0, abs=0.01)
    assert up["after_upcoming_cash_bal"] == pytest.approx(10_450.0, abs=0.01)
    assert up["after_upcoming_taxable_bal"] == pytest.approx(2_500.0, abs=0.01)
    assert len(up["affected_accounts"]) == 2

    # Cash-flow telemetry excludes future-dated income/spending (> today_iso)
    cf = compute_register_cash_flow_telemetry(db_path=empty_db_path, reference_date=today_iso)
    assert cf["core_annual_spend"] == pytest.approx(1_200.0, abs=0.01)
    assert cf["inflow_breakdown"]["earned_income"] == pytest.approx(0.0, abs=0.01)

    # Reconciling today's brokerage holdings (10 sh MD_PRIV_FUND, 0 sh VTI, $2,000 cash) ignores future buys
    brk_rec = reconcile_account(
        account_id=brk["id"],
        as_of_date=today_iso,
        target_cash_balance=2_000.0,
        target_positions=[{"ticker": "MD_PRIV_FUND", "target_shares": 10.0}],
        db_path=empty_db_path,
    )
    assert brk_rec["adjustments_created"] == []

    # Query with no end_date returns hidden_after_end_count == 0
    q_open = query_transactions(account_id=chk["id"], db_path=empty_db_path)
    assert q_open["hidden_after_end_count"] == 0
