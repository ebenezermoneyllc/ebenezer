"""
Deterministic 64-bit financial accounting tests for `ebenezer/reports/builtin/capital_gains.py`.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from ebenezer.database import (
    compute_account_ledgers,
    create_account,
    create_transaction,
    get_db_connection,
    set_account_opening_setup,
    update_account,
)
from ebenezer.reports import export_report_csv, get_report_by_id, run_report_by_id
from ebenezer.reports.builtin.capital_gains import (
    CAPITAL_GAINS_REPORT,
    COST_BASIS_METHOD_AVG,
    COST_BASIS_METHOD_FIFO,
    COST_BASIS_METHOD_LIFO,
    is_long_term_holding,
)


def _seed_taxable_multi_lot_db(db_path: Path) -> int:
    acct = create_account(
        name="Main Taxable Brokerage",
        account_type="taxable",
        institution="Fidelity",
        db_path=db_path,
    )
    aid = int(acct["id"])
    # Opening cash so buys are realistic
    create_transaction(
        account_id=aid,
        posted_date="2023-01-01",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=50000.0,
        category="opening",
        db_path=db_path,
    )
    # Lot 1 (long-term relative to 2025-06-15): 10 shares @ $100 + $5 fee = $1,005.00 basis ($100.50/sh)
    create_transaction(
        account_id=aid,
        posted_date="2023-01-10",
        tx_type="buy",
        payee="Buy VTI Lot 1",
        amount=-1005.0,
        category="investment",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=100.0,
        fee=5.0,
        db_path=db_path,
    )
    # Lot 2 (short-term relative to 2025-06-15): 10 shares @ $120 + $5 fee = $1,205.00 basis ($120.50/sh)
    create_transaction(
        account_id=aid,
        posted_date="2025-02-01",
        tx_type="buy",
        payee="Buy VTI Lot 2",
        amount=-1205.0,
        category="investment",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=120.0,
        fee=5.0,
        db_path=db_path,
    )
    # Sale spanning 15 shares @ $150 - $5 fee = $2,245.00 proceeds
    create_transaction(
        account_id=aid,
        posted_date="2025-06-15",
        tx_type="sell",
        payee="Sell VTI",
        amount=2245.0,
        category="investment",
        ticker="VTI",
        shares_delta=-15.0,
        price_per_share=150.0,
        fee=5.0,
        db_path=db_path,
    )
    return aid


def test_capital_gains_fifo_specific_id_lifo_and_average_cost_ledger_parity(
    empty_db_path: Path,
) -> None:
    aid = _seed_taxable_multi_lot_db(empty_db_path)

    # 1. FIFO (default): consumes 10 sh from Lot 1 ($1,005.00, LT) + 5 sh from Lot 2 ($602.50, ST)
    fifo = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2025", "account_ids": [aid]},
        db_path=empty_db_path,
    )
    assert len(fifo["rows"]) == 1
    row_f = fifo["rows"][0]
    assert row_f["basis_status"] == "verified"
    assert row_f["holding_period"] == "Mixed (ST + LT)"
    assert row_f["price_paid"] == pytest.approx(1607.50, abs=0.01)
    assert row_f["price_sold"] == pytest.approx(2245.00, abs=0.01)
    assert row_f["gain_loss"] == pytest.approx(637.50, abs=0.01)
    assert row_f["long_term_cost_basis"] == pytest.approx(1005.00, abs=0.01)
    assert row_f["short_term_cost_basis"] == pytest.approx(602.50, abs=0.01)
    assert (
        row_f["short_term_gain_loss"] + row_f["long_term_gain_loss"]
    ) == pytest.approx(row_f["gain_loss"], abs=0.01)

    hp_subs_f = {s["group_key"]: s for s in fifo["subtotals"] if s["group_type"] == "holding_period"}
    assert hp_subs_f["short_term"]["price_paid"] == pytest.approx(602.50, abs=0.01)
    assert hp_subs_f["long_term"]["price_paid"] == pytest.approx(1005.00, abs=0.01)
    assert (
        hp_subs_f["short_term"]["gain_loss"] + hp_subs_f["long_term"]["gain_loss"]
    ) == pytest.approx(fifo["totals"]["gain_loss"], abs=0.01)

    # 2. Specific-ID (LIFO): consumes 10 sh from Lot 2 ($1,205.00, ST) + 5 sh from Lot 1 ($502.50, LT)
    lifo = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2025", "account_ids": [aid], "cost_basis_method": COST_BASIS_METHOD_LIFO},
        db_path=empty_db_path,
    )
    row_l = lifo["rows"][0]
    assert row_l["holding_period"] == "Mixed (ST + LT)"
    assert row_l["price_paid"] == pytest.approx(1707.50, abs=0.01)
    assert row_l["price_sold"] == pytest.approx(2245.00, abs=0.01)
    assert row_l["gain_loss"] == pytest.approx(537.50, abs=0.01)
    assert row_l["short_term_cost_basis"] == pytest.approx(1205.00, abs=0.01)
    assert row_l["long_term_cost_basis"] == pytest.approx(502.50, abs=0.01)

    # 3. Average Cost: pool = 20 sh, $2,210.00 basis ($110.50/sh) -> 15 sh = $1,657.50 basis
    # Verify exact parity with compute_account_ledgers() cost_basis delta!
    pre_ledger = compute_account_ledgers(db_path=empty_db_path, as_of_date="2025-06-14")
    post_ledger = compute_account_ledgers(db_path=empty_db_path, as_of_date="2025-06-15")
    pre_basis = next(p["cost_basis_total"] for p in pre_ledger["positions"] if p["ticker"] == "VTI")
    post_basis = next(p["cost_basis_total"] for p in post_ledger["positions"] if p["ticker"] == "VTI")
    ledger_relieved_basis = pre_basis - post_basis

    avg = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2025", "account_ids": [aid], "cost_basis_method": COST_BASIS_METHOD_AVG},
        db_path=empty_db_path,
    )
    row_a = avg["rows"][0]
    assert row_a["holding_period"] == "Blended / N/A (Average Cost)"
    assert row_a["price_paid"] == pytest.approx(ledger_relieved_basis, abs=0.01)
    assert row_a["price_paid"] == pytest.approx(1657.50, abs=0.01)
    assert row_a["gain_loss"] == pytest.approx(587.50, abs=0.01)
    hp_subs_a = [s for s in avg["subtotals"] if s["group_type"] == "holding_period"]
    assert len(hp_subs_a) == 1
    assert hp_subs_a[0]["group_key"] == "blended"
    assert hp_subs_a[0]["price_paid"] == pytest.approx(1657.50, abs=0.01)


def test_stock_split_conserves_lot_basis_and_acquisition_date(empty_db_path: Path) -> None:
    acct = create_account(name="Split Brokerage", account_type="taxable", db_path=empty_db_path)
    aid = int(acct["id"])
    create_transaction(
        account_id=aid,
        posted_date="2023-01-01",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=20000.0,
        category="opening",
        db_path=empty_db_path,
    )
    # Buy 10 shares @ $200 ($2,000 basis) on 2023-04-01
    create_transaction(
        account_id=aid,
        posted_date="2023-04-01",
        tx_type="buy",
        payee="Buy AAPL",
        amount=-2000.0,
        category="investment",
        ticker="AAPL",
        shares_delta=10.0,
        price_per_share=200.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # 2-for-1 split (+10 shares -> 20 shares, basis stays $2,000, acq_date stays 2023-04-01)
    create_transaction(
        account_id=aid,
        posted_date="2024-06-01",
        tx_type="stock_split",
        payee="AAPL 2-for-1 Split",
        amount=0.0,
        category="investment",
        ticker="AAPL",
        shares_delta=10.0,
        price_per_share=0.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Sell 5 post-split shares on 2024-07-01 @ $120 ($600 proceeds, $500 basis -> Long-Term from 2023-04-01!)
    create_transaction(
        account_id=aid,
        posted_date="2024-07-01",
        tx_type="sell",
        payee="Sell AAPL",
        amount=600.0,
        category="investment",
        ticker="AAPL",
        shares_delta=-5.0,
        price_per_share=120.0,
        fee=0.0,
        db_path=empty_db_path,
    )

    for method in (COST_BASIS_METHOD_FIFO, COST_BASIS_METHOD_LIFO):
        res = run_report_by_id(
            "capital_gains",
            {"calendar_year": "2024", "account_ids": [aid], "cost_basis_method": method},
            db_path=empty_db_path,
        )
        assert len(res["rows"]) == 1
        row = res["rows"][0]
        assert row["acq_date"] == "2023-04-01"
        assert row["holding_period"] == "Long-Term"
        assert row["price_paid"] == pytest.approx(500.00, abs=0.01)
        assert row["price_sold"] == pytest.approx(600.00, abs=0.01)
        assert row["gain_loss"] == pytest.approx(100.00, abs=0.01)

    # Also verify Average Cost parity after split
    pre_l = compute_account_ledgers(db_path=empty_db_path, as_of_date="2024-06-30")
    post_l = compute_account_ledgers(db_path=empty_db_path, as_of_date="2024-07-01")
    relieved = (
        next(p["cost_basis_total"] for p in pre_l["positions"] if p["ticker"] == "AAPL")
        - next(p["cost_basis_total"] for p in post_l["positions"] if p["ticker"] == "AAPL")
    )
    avg = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2024", "account_ids": [aid], "cost_basis_method": COST_BASIS_METHOD_AVG},
        db_path=empty_db_path,
    )
    assert avg["rows"][0]["price_paid"] == pytest.approx(relieved, abs=0.01)
    assert avg["rows"][0]["price_paid"] == pytest.approx(500.00, abs=0.01)


def test_exact_one_year_boundary_and_feb29_leap_year() -> None:
    # Standard year boundary
    assert is_long_term_holding("2025-03-15", "2026-03-15") is False
    assert is_long_term_holding("2025-03-15", "2026-03-16") is True
    # Leap year Feb 29 acquisition: 1-year anniversary is Feb 28 of non-leap year; > Feb 28 is Mar 1
    assert is_long_term_holding("2024-02-29", "2025-02-28") is False
    assert is_long_term_holding("2024-02-29", "2025-03-01") is True
    # Non-leap Feb 28 -> leap year Feb 29
    assert is_long_term_holding("2023-02-28", "2024-02-28") is False
    assert is_long_term_holding("2023-02-28", "2024-02-29") is True


def test_all_investment_types_closed_accounts_preselection_and_subtotals(
    empty_db_path: Path,
) -> None:
    a_tax_open = create_account(name="Taxable Open", account_type="taxable", db_path=empty_db_path)
    a_tax_closed = create_account(name="Taxable Old", account_type="taxable", db_path=empty_db_path)
    a_trad = create_account(name="Trad IRA", account_type="traditional", db_path=empty_db_path)
    a_roth = create_account(name="Roth IRA", account_type="roth", db_path=empty_db_path)
    a_hsa = create_account(name="HSA", account_type="hsa", db_path=empty_db_path)
    a_chk = create_account(name="Checking", account_type="checking", db_path=empty_db_path)

    for acct, sym, basis_tot, proceeds in (
        (a_tax_open, "VOO", 1000.0, 1250.0),
        (a_tax_closed, "SPY", 2000.0, 2400.0),
        (a_trad, "BND", 1500.0, 1650.0),
        (a_roth, "QQQ", 3000.0, 3600.0),
        (a_hsa, "VTI", 500.0, 650.0),
    ):
        aid = int(acct["id"])
        create_transaction(
            account_id=aid,
            posted_date="2024-01-01",
            tx_type="opening_cash",
            payee="Open",
            amount=10000.0,
            category="opening",
            db_path=empty_db_path,
        )
        create_transaction(
            account_id=aid,
            posted_date="2024-01-10",
            tx_type="buy",
            payee=f"Buy {sym}",
            amount=-basis_tot,
            category="investment",
            ticker=sym,
            shares_delta=10.0,
            price_per_share=basis_tot / 10.0,
            fee=0.0,
            db_path=empty_db_path,
        )
        create_transaction(
            account_id=aid,
            posted_date="2025-05-01",
            tx_type="sell",
            payee=f"Sell {sym}",
            amount=proceeds,
            category="investment",
            ticker=sym,
            shares_delta=-10.0,
            price_per_share=proceeds / 10.0,
            fee=0.0,
            db_path=empty_db_path,
        )

    # Mark second taxable account closed
    update_account(int(a_tax_closed["id"]), updates={"is_closed": True}, db_path=empty_db_path)

    # Default run pre-selects active taxable accounts only (excluding closed/hidden accounts)
    # and emits an explicit excluded_hidden_accounts warning for the closed taxable account with 2025 sales.
    default_res = run_report_by_id("capital_gains", {"calendar_year": "2025"}, db_path=empty_db_path)
    assert default_res["applied_filters"]["account_ids"] == [int(a_tax_open["id"])]
    assert len(default_res["rows"]) == 1
    assert default_res["rows"][0]["account_name"] == "Taxable Open"
    assert default_res["totals"]["price_paid"] == pytest.approx(1000.0, abs=0.01)
    assert default_res["totals"]["price_sold"] == pytest.approx(1250.0, abs=0.01)
    assert default_res["totals"]["gain_loss"] == pytest.approx(250.0, abs=0.01)
    assert len(default_res["excluded_hidden_accounts"]) == 1
    assert default_res["excluded_hidden_accounts"][0]["account_id"] == int(a_tax_closed["id"])
    assert default_res["excluded_hidden_accounts"][0]["account_name"] == "Taxable Old"
    assert default_res["excluded_hidden_accounts"][0]["sale_count"] == 1
    assert default_res["excluded_hidden_accounts"][0]["proceeds"] == pytest.approx(2400.0, abs=0.01)
    hidden_warns = [w for w in default_res["warnings"] if w.get("warning_type") == "excluded_hidden_accounts"]
    assert len(hidden_warns) == 1
    assert hidden_warns[0]["account_ids"] == [int(a_tax_closed["id"])]
    assert "Taxable Old" in hidden_warns[0]["message"]

    # Explicitly including the closed taxable account includes its rows and clears the hidden-account warning
    with_closed_res = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2025", "account_ids": [int(a_tax_open["id"]), int(a_tax_closed["id"])]},
        db_path=empty_db_path,
    )
    assert any(r["account_name"] == "Taxable Old (Closed)" and r["is_closed"] for r in with_closed_res["rows"])
    assert with_closed_res["excluded_hidden_accounts"] == []
    assert not any(w.get("warning_type") == "excluded_hidden_accounts" for w in with_closed_res["warnings"])
    assert with_closed_res["totals"]["price_paid"] == pytest.approx(3000.0, abs=0.01)
    assert with_closed_res["totals"]["price_sold"] == pytest.approx(3650.0, abs=0.01)
    assert with_closed_res["totals"]["gain_loss"] == pytest.approx(650.0, abs=0.01)

    # Selecting all 4 investment types produces Taxable vs. Tax-Advantaged subtotals
    all_ids = [
        int(a_tax_open["id"]),
        int(a_tax_closed["id"]),
        int(a_trad["id"]),
        int(a_roth["id"]),
        int(a_hsa["id"]),
    ]
    all_res = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2025", "account_ids": all_ids},
        db_path=empty_db_path,
    )
    tax_subs = {s["group_key"]: s for s in all_res["subtotals"] if s["group_type"] == "tax_classification"}
    assert tax_subs["taxable"]["price_paid"] == pytest.approx(3000.0, abs=0.01)
    assert tax_subs["taxable"]["gain_loss"] == pytest.approx(650.0, abs=0.01)
    assert tax_subs["tax_advantaged"]["price_paid"] == pytest.approx(5000.0, abs=0.01)
    assert tax_subs["tax_advantaged"]["price_sold"] == pytest.approx(5900.0, abs=0.01)
    assert tax_subs["tax_advantaged"]["gain_loss"] == pytest.approx(900.0, abs=0.01)
    assert all_res["totals"]["gain_loss"] == pytest.approx(1550.0, abs=0.01)

    # Passing a checking account ID fails fast
    with pytest.raises(ValueError, match="not an investment account"):
        run_report_by_id(
            "capital_gains",
            {"calendar_year": "2025", "account_ids": [int(a_chk["id"])]},
            db_path=empty_db_path,
        )


def test_day0_opening_and_missing_shares_in_basis_flagging_without_silent_zero_fallback(
    empty_db_path: Path,
) -> None:
    tax_acct = create_account(name="Taxable Opening", account_type="taxable", db_path=empty_db_path)
    roth_acct = create_account(name="Roth Opening", account_type="roth", db_path=empty_db_path)
    tax_id = int(tax_acct["id"])
    roth_id = int(roth_acct["id"])

    # Roth Day-0 opening setup strips cost_basis_total -> cost_basis_delta == 0.0
    set_account_opening_setup(
        roth_id,
        as_of_date="2024-01-02",
        opening_cash_balance=1000.0,
        opening_positions=[{"ticker": "QQQ", "shares": 10.0, "price_per_share": 400.0}],
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=roth_id,
        posted_date="2025-06-01",
        tx_type="sell",
        payee="Sell QQQ",
        amount=4500.0,
        category="investment",
        ticker="QQQ",
        shares_delta=-10.0,
        price_per_share=450.0,
        fee=0.0,
        db_path=empty_db_path,
    )

    # Taxable: un-costed shares_in (cost_basis_delta=0) + verified buy lot
    create_transaction(
        account_id=tax_id,
        posted_date="2024-01-01",
        tx_type="opening_cash",
        payee="Open",
        amount=5000.0,
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=tax_id,
        posted_date="2024-02-01",
        tx_type="shares_in",
        payee="Transfer In VTI",
        amount=0.0,
        category="transfer",
        ticker="VTI",
        shares_delta=5.0,
        price_per_share=250.0,
        cost_basis_delta=0.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=tax_id,
        posted_date="2024-03-01",
        tx_type="buy",
        payee="Buy VTI Verified",
        amount=-1300.0,
        category="investment",
        ticker="VTI",
        shares_delta=5.0,
        price_per_share=260.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Sell 5 (consumes un-costed shares_in under FIFO)
    create_transaction(
        account_id=tax_id,
        posted_date="2025-04-01",
        tx_type="sell",
        payee="Sell VTI Uncosted",
        amount=1400.0,
        category="investment",
        ticker="VTI",
        shares_delta=-5.0,
        price_per_share=280.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Sell 5 (consumes verified buy lot)
    create_transaction(
        account_id=tax_id,
        posted_date="2025-05-01",
        tx_type="sell",
        payee="Sell VTI Verified",
        amount=1500.0,
        category="investment",
        ticker="VTI",
        shares_delta=-5.0,
        price_per_share=300.0,
        fee=0.0,
        db_path=empty_db_path,
    )

    res = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2025", "account_ids": [tax_id, roth_id]},
        db_path=empty_db_path,
    )
    assert len(res["rows"]) == 3
    by_ticker_payee = {(r["ticker"], r["price_sold"]): r for r in res["rows"]}

    roth_row = by_ticker_payee[("QQQ", 4500.0)]
    assert roth_row["basis_status"] == "missing_opening_basis"
    assert roth_row["price_paid"] is None
    assert roth_row["gain_loss"] is None

    uncosted_row = by_ticker_payee[("VTI", 1400.0)]
    assert uncosted_row["basis_status"] == "missing_shares_in_basis"
    assert uncosted_row["price_paid"] is None
    assert uncosted_row["gain_loss"] is None

    verified_row = by_ticker_payee[("VTI", 1500.0)]
    assert verified_row["basis_status"] == "verified"
    assert verified_row["price_paid"] == pytest.approx(1300.0, abs=0.01)
    assert verified_row["gain_loss"] == pytest.approx(200.0, abs=0.01)

    # Verified totals only include the verified sale; all-sales proceeds include everything
    assert res["totals"]["verified_transaction_count"] == 1
    assert res["totals"]["missing_basis_transaction_count"] == 2
    assert res["totals"]["price_paid"] == pytest.approx(1300.0, abs=0.01)
    assert res["totals"]["gain_loss"] == pytest.approx(200.0, abs=0.01)
    assert res["totals"]["verified_price_sold"] == pytest.approx(1500.0, abs=0.01)
    assert res["totals"]["missing_basis_proceeds"] == pytest.approx(5900.0, abs=0.01)
    assert res["totals"]["price_sold"] == pytest.approx(7400.0, abs=0.01)
    assert len(res["warnings"]) == 2

    # CSV formats None currency cells strictly as "" (never "0.00")
    csv_text = export_report_csv(get_report_by_id("capital_gains").definition, res)
    parsed = list(csv.reader(io.StringIO(csv_text)))
    qqq_csv = next(r for r in parsed if len(r) > 3 and r[3] == "QQQ")
    assert qqq_csv[7] == ""  # Price Paid
    assert qqq_csv[8] == "4500.00"  # Price Sold
    assert qqq_csv[9] == ""  # Gain / Loss

    # Average Cost flags both VTI sales while pool holds unknown-basis shares
    avg_res = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2025", "account_ids": [tax_id], "cost_basis_method": COST_BASIS_METHOD_AVG},
        db_path=empty_db_path,
    )
    assert all(r["price_paid"] is None and r["gain_loss"] is None for r in avg_res["rows"])
    assert avg_res["totals"]["price_paid"] is None
    assert avg_res["totals"]["gain_loss"] is None


def test_superseded_rows_shares_out_date_windows_and_non_prescriptive_defaults(
    empty_db_path: Path,
) -> None:
    acct = create_account(name="Window Brokerage", account_type="taxable", db_path=empty_db_path)
    aid = int(acct["id"])
    create_transaction(
        account_id=aid,
        posted_date="2022-01-01",
        tx_type="opening_cash",
        payee="Open",
        amount=20000.0,
        category="opening",
        db_path=empty_db_path,
    )
    # Buy 10 @ $100 (2022), Buy 10 @ $150 (2023)
    create_transaction(
        account_id=aid,
        posted_date="2022-02-01",
        tx_type="buy",
        payee="Buy 1",
        amount=-1000.0,
        category="investment",
        ticker="SPY",
        shares_delta=10.0,
        price_per_share=100.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date="2023-02-01",
        tx_type="buy",
        payee="Buy 2",
        amount=-1500.0,
        category="investment",
        ticker="SPY",
        shares_delta=10.0,
        price_per_share=150.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # shares_out 5 shares in 2023 (relieves 5 from Lot 1 under FIFO, not a taxable sale)
    create_transaction(
        account_id=aid,
        posted_date="2023-06-01",
        tx_type="shares_out",
        payee="Transfer Out",
        amount=0.0,
        category="transfer",
        ticker="SPY",
        shares_delta=-5.0,
        price_per_share=160.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Sell 5 in 2024 (consumes remaining 5 of Lot 1 @ $100 = $500 basis)
    create_transaction(
        account_id=aid,
        posted_date="2024-03-01",
        tx_type="sell",
        payee="Sell 2024",
        amount=900.0,
        category="investment",
        ticker="SPY",
        shares_delta=-5.0,
        price_per_share=180.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Sell 5 in 2025 (consumes 5 of Lot 2 @ $150 = $750 basis)
    create_transaction(
        account_id=aid,
        posted_date="2025-04-01",
        tx_type="sell",
        payee="Sell 2025",
        amount=1000.0,
        category="investment",
        ticker="SPY",
        shares_delta=-5.0,
        price_per_share=200.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Superseded sell in 2025 must be ignored completely
    sup = create_transaction(
        account_id=aid,
        posted_date="2025-05-01",
        tx_type="sell",
        payee="Superseded Sell",
        amount=5000.0,
        category="investment",
        ticker="SPY",
        shares_delta=-5.0,
        price_per_share=1000.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            "UPDATE transactions SET reconcile_status = 'superseded' WHERE id = ?",
            (int(sup["id"]),),
        )

    # Filtering to 2025 still replays 2022-2024 lots/shares_out/sells before emitting 2025
    res_2025 = run_report_by_id(
        "capital_gains",
        {"start_date": "2025-01-01", "end_date": "2025-12-31", "account_ids": [aid]},
        db_path=empty_db_path,
    )
    assert len(res_2025["rows"]) == 1
    assert res_2025["rows"][0]["posted_date"] == "2025-04-01"
    assert res_2025["rows"][0]["price_paid"] == pytest.approx(750.0, abs=0.01)
    assert res_2025["rows"][0]["price_sold"] == pytest.approx(1000.0, abs=0.01)
    assert res_2025["rows"][0]["gain_loss"] == pytest.approx(250.0, abs=0.01)

    assert CAPITAL_GAINS_REPORT.default_display_mode == "table"
    assert "not tax-filing advice" in res_2025["notice"].lower()
    assert "1091" in res_2025["notice"]
    assert "portfolios" in res_2025["notice"].lower()


def test_zero_basis_buy_reinvest_div_and_unmatched_shortfall_flagging(
    empty_db_path: Path,
) -> None:
    acct = create_account(name="Edge Brokerage", account_type="taxable", db_path=empty_db_path)
    aid = int(acct["id"])
    create_transaction(
        account_id=aid,
        posted_date="2024-01-01",
        tx_type="opening_cash",
        payee="Open",
        amount=10000.0,
        category="opening",
        db_path=empty_db_path,
    )
    # Zero-basis buy (VTI)
    create_transaction(
        account_id=aid,
        posted_date="2024-02-01",
        tx_type="buy",
        payee="Zero Basis Buy",
        amount=0.0,
        category="investment",
        ticker="VTI",
        shares_delta=4.0,
        price_per_share=0.0,
        fee=0.0,
        cost_basis_delta=0.0,
        db_path=empty_db_path,
    )
    # Zero-basis reinvest_div (SPY)
    create_transaction(
        account_id=aid,
        posted_date="2024-03-01",
        tx_type="reinvest_div",
        payee="Zero Basis Reinvest",
        amount=0.0,
        category="dividend",
        ticker="SPY",
        shares_delta=3.0,
        price_per_share=0.0,
        fee=0.0,
        cost_basis_delta=0.0,
        db_path=empty_db_path,
    )
    # Sell VTI (consumes zero-basis buy)
    create_transaction(
        account_id=aid,
        posted_date="2025-02-15",
        tx_type="sell",
        payee="Sell Zero Buy VTI",
        amount=1100.0,
        category="investment",
        ticker="VTI",
        shares_delta=-4.0,
        price_per_share=275.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Sell SPY (consumes zero-basis reinvest_div)
    create_transaction(
        account_id=aid,
        posted_date="2025-03-15",
        tx_type="sell",
        payee="Sell Zero Reinvest SPY",
        amount=1500.0,
        category="investment",
        ticker="SPY",
        shares_delta=-3.0,
        price_per_share=500.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Unmatched sell shortfall (QQQ: 0 shares acquired, 2 shares sold)
    create_transaction(
        account_id=aid,
        posted_date="2025-04-15",
        tx_type="sell",
        payee="Shortfall Sell QQQ",
        amount=900.0,
        category="investment",
        ticker="QQQ",
        shares_delta=-2.0,
        price_per_share=450.0,
        fee=0.0,
        db_path=empty_db_path,
    )

    for method in (COST_BASIS_METHOD_FIFO, COST_BASIS_METHOD_LIFO, COST_BASIS_METHOD_AVG):
        res = run_report_by_id(
            "capital_gains",
            {"calendar_year": "2025", "account_ids": [aid], "cost_basis_method": method},
            db_path=empty_db_path,
        )
        assert len(res["rows"]) == 3
        by_ticker = {r["ticker"]: r for r in res["rows"]}

        assert by_ticker["VTI"]["basis_status"] == "missing_acquisition_basis"
        assert by_ticker["VTI"]["price_paid"] is None
        assert by_ticker["VTI"]["gain_loss"] is None
        assert by_ticker["VTI"]["_flags"] == ["missing_acquisition_basis"]

        assert by_ticker["SPY"]["basis_status"] == "missing_acquisition_basis"
        assert by_ticker["SPY"]["price_paid"] is None
        assert by_ticker["SPY"]["gain_loss"] is None
        assert by_ticker["SPY"]["_flags"] == ["missing_acquisition_basis"]

        assert by_ticker["QQQ"]["basis_status"] == "missing_acquisition_lot"
        assert by_ticker["QQQ"]["price_paid"] is None
        assert by_ticker["QQQ"]["gain_loss"] is None
        assert by_ticker["QQQ"]["_flags"] == ["missing_acquisition_lot"]

        assert len(res["warnings"]) == 3
        assert res["totals"]["verified_transaction_count"] == 0
        assert res["totals"]["missing_basis_transaction_count"] == 3
        assert res["totals"]["price_paid"] is None
        assert res["totals"]["gain_loss"] is None
        assert res["totals"]["price_sold"] == pytest.approx(3500.0, abs=0.01)

    csv_text = export_report_csv(get_report_by_id("capital_gains").definition, res)
    parsed = list(csv.reader(io.StringIO(csv_text)))
    for sym, expected_proceeds in (("VTI", "1100.00"), ("SPY", "1500.00"), ("QQQ", "900.00")):
        csv_row = next(r for r in parsed if len(r) > 3 and r[3] == sym)
        assert csv_row[7] == ""
        assert csv_row[8] == expected_proceeds
        assert csv_row[9] == ""


def test_excluded_hidden_accounts_zero_noise_and_historical_year_scoping(
    empty_db_path: Path,
) -> None:
    """
    Verifies 40-year multi-account ergonomics without silent tax omissions:
      1. A closed taxable account with sales only in 1998 emits 0 warnings on a 2025 report,
         and triggers an explicit warning when querying 1998.
      2. A closed Traditional IRA with 2025 sales does NOT false-positive when only active Taxable
         is selected, and DOES warn when an active Tax-Advantaged account is also selected (or
         when 0 accounts are selected).
    """
    a_tax_active = create_account(name="Active Taxable", account_type="taxable", db_path=empty_db_path)
    a_tax_1998 = create_account(name="Legacy 1998 Brokerage", account_type="taxable", db_path=empty_db_path)
    a_ira_active = create_account(name="Active Trad IRA", account_type="traditional", db_path=empty_db_path)
    a_ira_closed = create_account(name="Closed Old IRA", account_type="traditional", db_path=empty_db_path)

    # Active taxable 2025 trade
    create_transaction(
        account_id=int(a_tax_active["id"]),
        posted_date="2023-01-10",
        tx_type="buy",
        payee="Buy VTI",
        amount=-1000.0,
        category="investment",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=100.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=int(a_tax_active["id"]),
        posted_date="2025-05-10",
        tx_type="sell",
        payee="Sell VTI",
        amount=1300.0,
        category="investment",
        ticker="VTI",
        shares_delta=-10.0,
        price_per_share=130.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Legacy closed taxable account: sales strictly in 1998
    create_transaction(
        account_id=int(a_tax_1998["id"]),
        posted_date="1997-01-10",
        tx_type="buy",
        payee="Buy SPY 97",
        amount=-500.0,
        category="investment",
        ticker="SPY",
        shares_delta=5.0,
        price_per_share=100.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=int(a_tax_1998["id"]),
        posted_date="1998-06-15",
        tx_type="sell",
        payee="Sell SPY 98",
        amount=700.0,
        category="investment",
        ticker="SPY",
        shares_delta=-5.0,
        price_per_share=140.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    # Closed IRA with a 2025 sale
    create_transaction(
        account_id=int(a_ira_closed["id"]),
        posted_date="2024-01-10",
        tx_type="buy",
        payee="Buy BND",
        amount=-800.0,
        category="investment",
        ticker="BND",
        shares_delta=10.0,
        price_per_share=80.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=int(a_ira_closed["id"]),
        posted_date="2025-04-10",
        tx_type="sell",
        payee="Sell BND",
        amount=900.0,
        category="investment",
        ticker="BND",
        shares_delta=-10.0,
        price_per_share=90.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    update_account(int(a_tax_1998["id"]), updates={"is_closed": True}, db_path=empty_db_path)
    update_account(int(a_ira_closed["id"]), updates={"is_closed": True}, db_path=empty_db_path)

    # 1. Default 2025 run (Active Taxable only): 0 hidden-account warnings!
    res_2025 = run_report_by_id("capital_gains", {"calendar_year": "2025"}, db_path=empty_db_path)
    assert res_2025["applied_filters"]["account_ids"] == [int(a_tax_active["id"])]
    assert res_2025["excluded_hidden_accounts"] == []
    assert not any(w.get("warning_type") == "excluded_hidden_accounts" for w in res_2025["warnings"])

    # 2. Historical 1998 audit: warns about Legacy 1998 Brokerage (and NOT Closed Old IRA)
    res_1998 = run_report_by_id("capital_gains", {"calendar_year": "1998"}, db_path=empty_db_path)
    assert len(res_1998["excluded_hidden_accounts"]) == 1
    assert res_1998["excluded_hidden_accounts"][0]["account_id"] == int(a_tax_1998["id"])
    assert res_1998["excluded_hidden_accounts"][0]["proceeds"] == pytest.approx(700.0, abs=0.01)

    # 3. 2025 run with Active Trad IRA also selected: now warns about Closed Old IRA
    res_with_ira = run_report_by_id(
        "capital_gains",
        {"calendar_year": "2025", "account_ids": [int(a_tax_active["id"]), int(a_ira_active["id"])]},
        db_path=empty_db_path,
    )
    assert len(res_with_ira["excluded_hidden_accounts"]) == 1
    assert res_with_ira["excluded_hidden_accounts"][0]["account_id"] == int(a_ira_closed["id"])
    assert res_with_ira["excluded_hidden_accounts"][0]["tax_classification"] == "Tax-Advantaged"

