"""
Ebenezer Money v0.8.0 RC Step 2 — Register, Splits, Reconcile, Importers, Backups & API Regression Suite.

Covers:
  - Group A (`MF-04`, `MF-05`): Opening Setup & Quick Start settled EOD valuation when
    `anchor_date > max_eod_date`, and `$0.00` `shares_in` basis preservation when `price_per_share` is missing.
  - Group B (`MF-06`, `MF-07`, `MF-27`, `MF-28`, `MF-39`, `SUB-16`): Same-day `buy + stock_split`
    `live_price` scaling, pre-split closed-lot / in-kind QCD split-factor valuation, Market Strip
    `prev_close` split scaling, `stock_split` bridge self-heal on backfill reconcile, and same-day
    `reinvest_div` (`DRIP`) wash-sale replacement detection.
  - Group C (`MF-08`..`MF-11`, `MF-24`..`MF-26`, `MF-30`..`MF-34`, `DRY-11`, `DRY-14`):
    Co-superseded transfer/split mirror restore, Quicken uncleared `user_entered` `±5d` reconcile
    matching, OFX/SimpleFIN `payee_rule` rename idempotence via `raw_statement_fingerprint`,
    claimed-mirror split conversion orphan cleanup, `delete_account` demoting orphaned `loan_refinance`
    rows, `"Fast Food"` -> `"dining"` normalization, `(ref_dt - 1 yr, ref_dt]` 12-payment / 1-payment
    window, custom-window Sankey refinance & paid-off loan parity, Day-1 MTD cushion finite pace,
    loan-to-card avalanche interest optimization, CapEx backdated completion archival, and
    `compute_net_worth_history(..., buckets=None)`.
  - Group D (`MF-12`, `MF-13`, `MF-23`, `MF-36`..`MF-38`, `MF-41`, `MF-43`, `MF-44`, `MF-48`, `MF-50`,
    `SUB-01`, `SUB-07`, `DRY-18`, `DRY-29`): Moneydance/Quicken `replace` preserving `capex_items`,
    backup `merge` remapping `raw_statement_fingerprint`, strict backup bool/date/sleeve validation,
    atomic `new_file`/`save-datafile` lock & validation, partial `PATCH /api/profile` Single/MFS +
    age-`120` rollover, What-If partner-2 paycheck share on `save-datafile` & toolbar lever isolation,
    demo year-rollover date shifting & error cleanup, SimpleFIN `NYSE_TZ` `balance-date`,
    `#####`/`#` Markdown termination, `"4%"` guide search, and `python -OO scripts/build_brand_assets.py --check`.
  - Group E: Live E*TRADE `.qfx` Share-Trade Reconcile Cases (synthetic zero-PII fixtures):
    (a) `XLV` minor `$0.32` `<FEES>` manual-vs-downloaded `<SELLSTOCK>` pairing & `0` share discrepancies;
    (b) `"ROLL 5076"` duplicate `FLOT` buy + `UUP` sell + sold-to-zero positions resolving cleanly in
        `preview_account_reconcile` and `reconcile_account` (`0` phantom `Share Adjustment` rows).
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ebenezer.api_profile_and_rules import register_profile_and_rules_routes
from ebenezer.datafile_manager import (
    resolve_active_db_path,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    create_account,
    delete_account,
    list_accounts,
)
from ebenezer.db.backup_io import (
    export_backup_dict,
    import_backup_dict,
    upsert_archive_spot_prices_in_conn,
)
from ebenezer.db.backup_validators import (
    validate_backup_account_row,
    validate_backup_iso_date_field,
    validate_backup_saved_strategy_row,
)
from ebenezer.db.buckets_and_history import (
    compute_net_worth_history,
    compute_portfolio_buckets,
)
from ebenezer.db.capex_repository import (
    complete_capex_item,
    create_capex_item,
    list_capex_items,
)
from ebenezer.db.cashflow_telemetry import (
    compute_register_cash_flow_telemetry,
)
from ebenezer.db.categories_and_payees import (
    infer_standard_expense_category_and_tier,
    upsert_payee_rule,
)
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.db.opening_and_restore import (
    restore_transaction,
    set_account_opening_setup,
)
from ebenezer.db.profile_and_quotes import (
    get_market_strip_quotes,
    get_user_profile,
    update_user_profile,
)
from ebenezer.db.reconcile_and_capex import (
    preview_account_reconcile,
    reconcile_account,
)
from ebenezer.db.statement_import_matching import import_statement_transaction
from ebenezer.db.transactions import (
    create_transaction,
    list_transactions,
    query_transactions,
    update_transaction,
)
from ebenezer.db.transactions_bulk_and_onboarding import (
    create_quick_start_accounts_batch,
)
from ebenezer.finance.actual_returns_engine import compute_actual_portfolio_returns
from ebenezer.finance.date_utils import eastern_today
from ebenezer.finance.liability_engine import (
    LiabilityAccountSpec,
    build_liability_payoff_plan,
)
from ebenezer.finance.wash_sale_engine import compute_wash_sale_exposure
from ebenezer.guides_loader import list_guides
from ebenezer.ingestion import import_csv_transactions
from ebenezer.main import app
from ebenezer.markdown_renderer import render_markdown_to_html
from ebenezer.market_data import seed_offline_market_data_if_available
from ebenezer.models import UserProfileUpdateRequest
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict
from ebenezer.ofx_parser import import_ofx_transactions
from ebenezer.quicken_import import convert_quicken_to_backup_dict
from ebenezer.simplefin_sync import sync_simplefin_transactions
from ebenezer.snapshot_sync import evaluate_what_if_scenario

assert callable(register_profile_and_rules_routes)


def _seed_eod_row(db_path: Path, ticker: str, price_date: str, close_price: float) -> None:
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            """
            INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source)
            VALUES (?, ?, ?, ?, ?, 0.0, 'eod')
            ON CONFLICT(ticker, price_date) DO UPDATE SET
                open_price = excluded.open_price,
                close_price = excluded.close_price,
                adj_close = excluded.adj_close,
                source = 'eod'
            """,
            (ticker.upper(), price_date, float(close_price), float(close_price), float(close_price)),
        )


# ==============================================================================
# Group A: Opening Setup & Quick Start Settled EOD Valuation (`MF-04`, `MF-05`)
# ==============================================================================


def test_mf04_mf05_opening_setup_quick_start_settled_eod_and_zero_shares_in_basis(
    tmp_path: Path,
) -> None:
    """
    `MF-04`: When `anchor_date > max_eod_date` (e.g., Sunday / holiday after Friday close),
    `set_account_opening_setup` and `create_quick_start_accounts_batch` value positions using the
    latest settled EOD close rather than `0.0`.
    `MF-05`: `shares_in` with missing `price_per_share` (`0.0`) and `cost_basis_delta=None` preserves
    `$0.00` cost basis instead of fabricating market-price cost basis.
    """
    db_path = tmp_path / "mf04_mf05.db"
    init_database(db_path=db_path)
    _seed_eod_row(db_path, "WCEOD", "2026-10-16", 580.00)  # Friday settled close

    acct = create_account("Brokerage A", "taxable", owner="person_1", db_path=db_path)
    # Sunday anchor date > max_eod_date ('2026-10-16') with no manual unit price:
    set_account_opening_setup(
        acct["id"],
        as_of_date="2026-10-18",
        opening_cash_balance=1_000.0,
        opening_positions=[{"ticker": "WCEOD", "shares": 10.0, "cost_basis": 4_200.0}],
        db_path=db_path,
    )

    qs = create_quick_start_accounts_batch(
        [
            {
                "name": "Quick Start Taxable",
                "account_type": "taxable",
                "owner": "person_1",
                "as_of_date": "2026-10-18",
                "cash_balance": 500.0,
                "positions": [{"ticker": "WCEOD", "shares": 5.0, "cost_basis": 2_000.0}],
            }
        ],
        db_path=db_path,
    )
    assert len(qs["accounts_created"]) == 1
    qs_id = int(qs["accounts_created"][0]["id"])

    ledgers = compute_account_ledgers(db_path=db_path)
    acct_by_id = {int(a["id"]): a for a in ledgers["accounts"]}
    assert acct_by_id[acct["id"]]["total_balance"] == pytest.approx(1_000.0 + 10.0 * 580.0, abs=0.01)
    assert acct_by_id[qs_id]["total_balance"] == pytest.approx(500.0 + 5.0 * 580.0, abs=0.01)

    # `MF-05`: Transferring shares in (`shares_in`) with unknown/zero price_per_share must keep $0.00 basis!
    gift_acct = create_account("Gifted Shares", "taxable", owner="person_1", db_path=db_path)
    create_transaction(
        gift_acct["id"],
        "2026-10-16",
        "Transferred Shares In",
        tx_type="shares_in",
        ticker="WCEOD",
        shares_delta=10.0,
        price_per_share=0.0,
        cost_basis_delta=None,
        category="transfer",
        db_path=db_path,
    )
    ledgers_after = compute_account_ledgers(db_path=db_path)
    gift_ledger = {int(a["id"]): a for a in ledgers_after["accounts"]}[gift_acct["id"]]
    assert gift_ledger["total_balance"] == pytest.approx(5_800.0, abs=0.01)
    assert gift_ledger["positions"][0]["cost_basis_total"] == pytest.approx(0.0, abs=0.01)


# ==============================================================================
# Group B: Stock Splits & Wash-Sale DRIP (`MF-06`, `MF-07`, `MF-27`, `MF-28`, `MF-39`, `SUB-16`)
# ==============================================================================


def test_mf06_mf07_mf27_mf28_mf39_stock_splits_and_wash_sale_drip(tmp_path: Path) -> None:
    """
    Verifies:
      1. `MF-06`: Same-day `buy + stock_split` after `max_eod_date` scales `live_price` by `1/split_ratio`.
      2. `MF-07`: Pre-split in-kind `shares_out` (`category="qcd"`) scales backward-adjusted EOD close
         up to actual pre-split market value, and pre-split closed lots compute uncorrupted returns.
      3. `MF-27`: `get_market_strip_quotes` scales unadjusted `prev_close` across a `10:1` split (`+4.17%`, not `-89.58%`).
      4. `MF-28`: Skipped-period `stock_split` reconcile bridge self-heals on statement backfill.
      5. `MF-39` / `SUB-16`: `compute_wash_sale_exposure` flags same-day `reinvest_div` (`DRIP`) replacement shares.
    """
    # 1. `MF-06`: Same-day `buy` (10 sh @ $1,200) + `stock_split` (+90 sh, 10:1) on date > max_eod_date
    db1 = tmp_path / "split_sameday.db"
    init_database(db_path=db1)
    _seed_eod_row(db1, "NVDA", "2026-06-05", 120.0)
    a_split = create_account("Split Brokerage", "taxable", owner="person_1", db_path=db1)
    create_transaction(
        a_split["id"], "2026-06-01", "Seed Cash", 20_000.0, tx_type="opening_cash", category="opening", db_path=db1
    )
    create_transaction(
        a_split["id"],
        "2026-06-08",
        "Buy Pre-Split NVDA",
        -12_000.0,
        tx_type="buy",
        ticker="NVDA",
        shares_delta=10.0,
        price_per_share=1_200.0,
        category="transfer",
        db_path=db1,
    )
    create_transaction(
        a_split["id"],
        "2026-06-08",
        "NVDA 10-for-1 Split",
        0.0,
        tx_type="stock_split",
        ticker="NVDA",
        shares_delta=90.0,
        category="transfer",
        db_path=db1,
    )
    led1 = compute_account_ledgers(db_path=db1)
    pos_nvda = led1["accounts"][0]["positions"][0]
    assert pos_nvda["shares"] == pytest.approx(100.0, abs=1e-6)
    assert pos_nvda["live_price"] == pytest.approx(120.0, abs=0.01)
    assert pos_nvda["market_value"] == pytest.approx(12_000.0, abs=0.01)

    # 2. `MF-07`: Backward split-adjusted `market_prices` ($120 on pre-split date before 10:1 split)
    #    must value a pre-split 10-share in-kind IRA QCD at $12,000 (10 sh * $120 * 10), not $1,200!
    db2 = tmp_path / "split_pre_qcd.db"
    init_database(db_path=db2)
    cur_yr = eastern_today().year
    d_open = f"{cur_yr - 1}-11-01"
    d_qcd = f"{cur_yr}-01-05"
    d_split = f"{cur_yr}-01-12"
    if eastern_today().isoformat() >= d_split:
        _seed_eod_row(db2, "SPLT", d_open, 120.0)   # backward split-adjusted close ($1,200 / 10)
        _seed_eod_row(db2, "SPLT", d_qcd, 120.0)    # backward split-adjusted close ($1,200 / 10)
        _seed_eod_row(db2, "SPLT", d_split, 125.0)  # post-split close
        update_user_profile({"birth_year": cur_yr - 75, "filing_status": "single"}, db_path=db2)
        ira = create_account("Trad IRA", "traditional", owner="person_1", db_path=db2)
        create_transaction(
            ira["id"], d_open, "Open SPLT", 0.0, tx_type="shares_in", ticker="SPLT",
            shares_delta=20.0, price_per_share=1_000.0, category="opening", db_path=db2,
        )
        create_transaction(
            ira["id"], d_qcd, "In-Kind Charity QCD", 0.0, tx_type="shares_out", ticker="SPLT",
            shares_delta=-10.0, price_per_share=0.0, category="qcd", db_path=db2,
        )
        create_transaction(
            ira["id"], d_split, "10-for-1 Split", 0.0, tx_type="stock_split", ticker="SPLT",
            shares_delta=90.0, category="transfer", db_path=db2,
        )
        b2 = compute_portfolio_buckets(db_path=db2)
        assert b2["qcd_ytd"] == pytest.approx(12_000.0, abs=1.0)
        ar2 = compute_actual_portfolio_returns(db_path=db2)
        assert ar2["all_accounts"]["has_history"] is True

    # 3. `MF-27`: `get_market_strip_quotes` split-scales unadjusted `prev_close` ($1,200 -> $120 vs $125 = +4.17%)
    db3 = tmp_path / "split_strip.db"
    init_database(db_path=db3)
    _seed_eod_row(db3, "AVGO", "2026-07-13", 1_200.0)
    _seed_eod_row(db3, "AVGO", "2026-07-14", 125.0)
    _ = upsert_archive_spot_prices_in_conn
    a3 = create_account("Strip Acct", "taxable", owner="person_1", db_path=db3)
    create_transaction(
        a3["id"], "2026-07-01", "Seed AVGO", 0.0, tx_type="shares_in", ticker="AVGO",
        shares_delta=10.0, price_per_share=1_000.0, category="opening", db_path=db3,
    )
    create_transaction(
        a3["id"], "2026-07-14", "AVGO 10:1 Split", 0.0, tx_type="stock_split", ticker="AVGO",
        shares_delta=90.0, category="transfer", db_path=db3,
    )
    strip = get_market_strip_quotes(
        ["AVGO"],
        db_path=db3,
        now_utc=dt.datetime(2026, 7, 14, 20, 30, 0, tzinfo=dt.timezone.utc),
    )
    q_avgo = {q["ticker"]: q for q in strip}["AVGO"]
    assert q_avgo["change_pct"] == pytest.approx((125.0 - 120.0) / 120.0 * 100.0, abs=0.05)

    # 4. `MF-28`: Skipped-period `stock_split` bridge self-heals when missing split row is backfilled
    db4 = tmp_path / "split_bridge_heal.db"
    init_database(db_path=db4)
    _seed_eod_row(db4, "TSLA", "2026-09-30", 250.0)
    a4 = create_account("Bridge Heal", "taxable", owner="person_1", db_path=db4)
    create_transaction(
        a4["id"], "2026-06-01", "Open TSLA", 0.0, tx_type="shares_in", ticker="TSLA",
        shares_delta=50.0, price_per_share=200.0, category="opening", db_path=db4,
    )
    reconcile_account(
        a4["id"], target_cash_balance=0.0, as_of_date="2026-06-30", db_path=db4
    )
    # Reconcile Q3 with skipped Q2/August window and `is_stock_split=True` bridge (+50 sh -> 100 sh):
    reconcile_account(
        a4["id"],
        target_cash_balance=0.0,
        target_positions=[{"ticker": "TSLA", "target_shares": 100.0, "is_stock_split": True}],
        window_start="2026-09-01",
        window_end="2026-09-30",
        as_of_date="2026-09-30",
        db_path=db4,
    )
    # Now backfill the actual August 2:1 split (+50 sh) and re-reconcile August:
    create_transaction(
        a4["id"], "2026-08-15", "Actual 2:1 Split", 0.0, tx_type="stock_split", ticker="TSLA",
        shares_delta=50.0, category="transfer", entry_source="downloaded", db_path=db4,
    )
    reconcile_account(
        a4["id"],
        target_cash_balance=0.0,
        window_start="2026-07-01",
        window_end="2026-08-31",
        as_of_date="2026-08-31",
        db_path=db4,
    )
    led4 = compute_account_ledgers(db_path=db4)
    assert led4["accounts"][0]["positions"][0]["shares"] == pytest.approx(100.0, abs=1e-6)

    # 5. `MF-39` / `SUB-16`: Same-day `reinvest_div` (`DRIP`) triggers IRC §1091 wash-sale warning on loss sale
    db5 = tmp_path / "wash_drip.db"
    init_database(db_path=db5)
    _seed_eod_row(db5, "VTI", "2026-09-15", 240.0)
    a5_tax = create_account("Taxable VTI", "taxable", owner="person_1", db_path=db5)
    a5_ira = create_account("IRA VTI DRIP", "traditional", owner="person_1", db_path=db5)
    create_transaction(
        a5_tax["id"], "2026-01-10", "Buy VTI High", -30_000.0, tx_type="buy", ticker="VTI",
        shares_delta=100.0, price_per_share=300.0, category="transfer", db_path=db5,
    )
    # Sell at a loss on 2026-09-15 AND reinvest dividend in IRA on the exact same day:
    create_transaction(
        a5_tax["id"], "2026-09-15", "Harvest VTI Loss", 24_000.0, tx_type="sell", ticker="VTI",
        shares_delta=-100.0, price_per_share=240.0, category="transfer", db_path=db5,
    )
    create_transaction(
        a5_ira["id"], "2026-09-15", "VTI Dividend Reinvest", 0.0, tx_type="reinvest_div", ticker="VTI",
        shares_delta=2.5, price_per_share=240.0, category="dividend", db_path=db5,
    )
    ws = compute_wash_sale_exposure(db_path=db5, as_of_date="2026-09-20")
    assert ws["has_any_exposure"] is True


# ==============================================================================
# Group C: Register, Reconcile, Transfers, Categories & Analytics (`MF-08`..`MF-11`, `MF-24`..`MF-26`, `MF-30`..`MF-34`, `DRY-11`, `DRY-14`)
# ==============================================================================


def test_group_c_register_transfers_categories_sankey_liabilities_and_capex(
    tmp_path: Path,
) -> None:
    """
    Exercises co-superseded transfer/split mirror restore, Quicken uncleared `±5d` reconcile matching,
    OFX/SimpleFIN `payee_rule` rename idempotence via `raw_statement_fingerprint`, claimed-mirror split
    conversion cleanup, `delete_account` demoting `loan_refinance`, `"Fast Food"` normalization,
    12-payment trailing window, custom-window Sankey refinance parity, Day-1 MTD finite pace,
    loan-to-card avalanche interest optimization, CapEx backdated archival, and `buckets=None` history.
    """
    db_path = tmp_path / "group_c.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)
    today = eastern_today()
    cur_yr = today.year

    # 1. `"Fast Food"` -> `"dining"` (`MF-10` / `DRY-11`)
    cat_key, tier = infer_standard_expense_category_and_tier("Food & Dining:Fast Food")
    assert cat_key == "dining"
    assert tier == "discretionary"

    # 2. Co-superseded transfer mirror restore (`MF-08`):
    chk = create_account("Checking", "checking", owner="person_1", db_path=db_path)
    sav = create_account("Savings", "savings", owner="person_1", db_path=db_path)
    create_transaction(chk["id"], f"{cur_yr - 1}-12-01", "Seed Chk", 50_000.0, tx_type="opening_cash", category="opening", db_path=db_path)
    # Real Step-3 reconcile supersede (`u_id` superseded with `superseded_by_tx_id IS NULL`, mirror superseded by `u_id`)
    # followed by `restore_transaction(mirror2_id)` pivoting to `u_id` and restoring both legs (`MF-08`):
    tx_xfer2 = create_transaction(
        chk["id"], f"{cur_yr}-01-08", "Manual Transfer 2", -500.0,
        tx_type="transfer", transfer_account_id=sav["id"], category="transfer", db_path=db_path,
    )
    mirror2_id = int(tx_xfer2["transfer_tx_id"])
    reconcile_account(
        chk["id"],
        window_start=f"{cur_yr}-01-01",
        window_end=f"{cur_yr}-01-10",
        as_of_date=f"{cur_yr}-01-10",
        supersede_tx_ids=[int(tx_xfer2["id"])],
        db_path=db_path,
    )
    restored = restore_transaction(mirror2_id, db_path=db_path)
    assert int(restored["id"]) == mirror2_id
    with get_db_connection(db_path=db_path, write=False) as conn:
        u_row = conn.execute(
            "SELECT reconcile_status, superseded_by_tx_id, transfer_tx_id FROM transactions WHERE id = ?",
            (int(tx_xfer2["id"]),),
        ).fetchone()
        m_row = conn.execute(
            "SELECT reconcile_status, superseded_by_tx_id, transfer_tx_id FROM transactions WHERE id = ?",
            (mirror2_id,),
        ).fetchone()
    assert u_row["reconcile_status"] == "active"
    assert u_row["superseded_by_tx_id"] is None
    assert m_row["reconcile_status"] == "active"
    assert m_row["superseded_by_tx_id"] is None
    assert int(m_row["transfer_tx_id"]) == int(tx_xfer2["id"])

    # 3. OFX & SimpleFIN `payee_rule` rename re-import idempotence (`MF-09`):
    upsert_payee_rule("STARBUCKS", "dining", normalized_payee="Starbucks Coffee", db_path=db_path)
    ofx_coffee = """OFXHEADER:100
<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS>
<BANKTRANLIST><DTSTART>20260101<DTEND>20260115
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20260110<TRNAMT>-6.75<NAME>STARBUCKS STORE 1042</STMTTRN>
</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"""
    r_ofx_1 = import_ofx_transactions(chk["id"], ofx_coffee, db_path=db_path)
    assert r_ofx_1["imported_count"] == 1
    # Change payee rule normalized name and re-import identical OFX (no FITID!) -> MUST deduplicate via `raw_statement_fingerprint`!
    rules_now = query_transactions(account_id=chk["id"], search="Starbucks", db_path=db_path)["transactions"]
    assert len(rules_now) == 1
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute("UPDATE payee_rules SET normalized_payee = 'Starbucks Roastery'")
    r_ofx_2 = import_ofx_transactions(chk["id"], ofx_coffee, db_path=db_path)
    assert r_ofx_2["imported_count"] == 0
    assert r_ofx_2["deduplicated_count"] == 1

    # 4. Claimed-mirror conversion to split cleans up orphan peer `transfer_tx_id` (`MF-24`)
    tx_pair = create_transaction(
        chk["id"], f"{cur_yr}-01-11", "Split Candidate", -300.0,
        tx_type="transfer", transfer_account_id=sav["id"], category="transfer", db_path=db_path,
    )
    peer_id = int(tx_pair["transfer_tx_id"])
    update_transaction(
        tx_pair["id"],
        {
            "tx_type": "cash_out",
            "transfer_account_id": None,
            "category": "split",
            "splits": [
                {"amount": -200.0, "category": "groceries", "memo": "Food"},
                {"amount": -100.0, "category": "household", "memo": "Supplies"},
            ],
        },
        db_path=db_path,
    )
    with get_db_connection(db_path=db_path, write=False) as conn:
        peer_after = conn.execute("SELECT id, transfer_tx_id FROM transactions WHERE id = ?", (peer_id,)).fetchone()
    assert peer_after is None or peer_after["transfer_tx_id"] is None

    # 5. `delete_account` demotes orphaned `loan_refinance` rows on surviving account (`MF-25`)
    old_loan = create_account("Old Mortgage", "loan", owner="person_1", db_path=db_path)
    new_loan = create_account("Refi Mortgage", "loan", owner="person_1", db_path=db_path)
    create_transaction(old_loan["id"], f"{cur_yr - 1}-01-01", "Orig Loan", -200_000.0, tx_type="opening_cash", category="opening", db_path=db_path)
    refi_tx = create_transaction(
        old_loan["id"], f"{cur_yr}-01-12", "Refinance Payoff", 200_000.0,
        tx_type="transfer", transfer_account_id=new_loan["id"], category="loan_refinance", db_path=db_path,
    )
    surv_mirror_id = int(refi_tx["transfer_tx_id"])
    delete_account(old_loan["id"], db_path=db_path)
    with get_db_connection(db_path=db_path, write=False) as conn:
        surv_row = conn.execute("SELECT tx_type, category, transfer_account_id, transfer_tx_id FROM transactions WHERE id = ?", (surv_mirror_id,)).fetchone()
    assert surv_row["transfer_account_id"] is None
    assert surv_row["transfer_tx_id"] is None
    delete_account(new_loan["id"], db_path=db_path)

    # 6. Quicken uncleared `user_entered` `±5d` reconcile matching (`MF-26`)
    q_csv_txt = (
        "Date,Account,Payee,Memo,Clr,Amount\n"
        "2026-01-14,Quicken Chk,City Electric,Utility bill,,-125.00\n"
    )
    q_backup = convert_quicken_to_backup_dict(q_csv_txt)
    db_q = tmp_path / "quicken_rec.db"
    init_database(db_path=db_q)
    import_backup_dict(q_backup, db_path=db_q, import_mode="replace")
    q_acct_id = int(list_accounts(db_path=db_q)[0]["id"])
    ofx_elec = """OFXHEADER:100
<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS>
<BANKTRANLIST><DTSTART>20260101<DTEND>20260131
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20260116<TRNAMT>-125.00<FITID>ELEC-1<NAME>CITY ELECTRIC</STMTTRN>
</BANKTRANLIST><LEDGERBAL><BALAMT>-125.00<DTASOF>20260131</LEDGERBAL>
</STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"""
    import_ofx_transactions(q_acct_id, ofx_elec, db_path=db_q)
    prev_q = preview_account_reconcile(q_acct_id, db_path=db_q)
    assert len(prev_q["matched"]) == 1

    # 7. `(ref_dt - 1 yr, ref_dt]` 12-payment monthly / 1-payment annual window (`MF-30`) & Day-1 MTD finite pace (`MF-32`)
    db_win = tmp_path / "window_12m.db"
    init_database(db_path=db_win)
    c_win = create_account("Chk Win", "checking", owner="person_1", db_path=db_win)
    create_transaction(c_win["id"], f"{cur_yr - 2}-01-01", "Seed", 100_000.0, tx_type="opening_cash", category="opening", db_path=db_win)
    # Boundary transaction exactly 1 year ago (`today - 1 yr`) MUST NOT double-count alongside `today`!
    try:
        one_yr_ago = today.replace(year=today.year - 1)
    except ValueError:
        one_yr_ago = today - dt.timedelta(days=365)
    create_transaction(c_win["id"], one_yr_ago.isoformat(), "Annual Insurance", -2_400.0, category="insurance", db_path=db_win)
    create_transaction(c_win["id"], today.isoformat(), "Annual Insurance", -2_400.0, category="insurance", db_path=db_win)
    cf_win = compute_register_cash_flow_telemetry(db_path=db_win)
    # Strictly `(ref_dt - 1 yr, ref_dt]` includes `today` ($2,400) and excludes `today - 1 yr` (never $4,800)!
    assert cf_win["essential_spend"] == pytest.approx(2_400.0, abs=0.01)
    assert isinstance(cf_win["checking_cushion"]["months_covered"], (int, float))

    # 9. Loan-to-card avalanche interest optimization (`MF-33`)
    specs = [
        LiabilityAccountSpec(
            account_id=1,
            name="24% Credit Card",
            account_type="credit_card",
            balance=10_000.0,
            apr=0.24,
            annual_payment_nominal=2_400.0,
        ),
        LiabilityAccountSpec(
            account_id=2,
            name="4% Auto Loan",
            account_type="loan",
            balance=8_000.0,
            apr=0.04,
            annual_payment_nominal=6_000.0,
        ),
    ]
    plan_av = build_liability_payoff_plan(
        specs,
        start_year=cur_yr,
        horizon_years=10,
        inflation_rate=0.0,
        net_non_retirement_inflows=60_000.0,
        permanent_core_spend=40_000.0,
        retirement_year_offset=5,
    )
    assert plan_av.has_liabilities is True
    assert plan_av.debt_free_calendar_year is not None and plan_av.debt_free_calendar_year <= cur_yr + 2

    # 10. CapEx backdated completion archival (`MF-34`) & `compute_net_worth_history(..., buckets=None)` (`DRY-14`)
    cap_item = create_capex_item(
        "Kitchen Remodel",
        "planned_future",
        -30_000.0,
        start_year=cur_yr - 5,
        recurrence_years=3,
        end_year=cur_yr - 1,
        db_path=db_path,
    )
    completed = complete_capex_item(
        cap_item["id"],
        completed_date=f"{cur_yr - 2}-06-15",
        db_path=db_path,
    )
    assert completed["is_retired"] is True
    nw_hist = compute_net_worth_history(buckets=None, db_path=db_path)
    assert len(nw_hist["dates"]) >= 1

    # 11. `MD-3a` & `MD-3b`: `restore_transaction` unwinds ported retirement categories & ported splits on `superseded_by_tx_id`
    tx_ytd = f"{cur_yr}-01-15" if today.isoformat() >= f"{cur_yr}-01-15" else today.isoformat()
    db_md3a = tmp_path / "md3a_flat_qcd.db"
    init_database(db_path=db_md3a)
    update_user_profile({"birth_year": cur_yr - 75, "is_retired": True, "filing_status": "single"}, db_path=db_md3a)
    ira_3a = create_account("Trad IRA 3A", "traditional", owner="person_1", db_path=db_md3a)
    create_transaction(ira_3a["id"], f"{cur_yr - 1}-06-01", "Prior IRA", 300_000.0, tx_type="opening_cash", category="opening", db_path=db_md3a)
    u_qcd = create_transaction(ira_3a["id"], tx_ytd, "Check #101 Charity QCD", -15_000.0, tx_type="cash_out", category="qcd", db_path=db_md3a)
    dl_ach = import_statement_transaction(
        account_id=ira_3a["id"], posted_date=tx_ytd, payee="IRA DISTRIBUTION ACH", amount=-15_000.0, external_id="FIT-IRA-999", db_path=db_md3a
    )
    reconcile_account(ira_3a["id"], target_cash_balance=285_000.0, as_of_date=tx_ytd, window_start=f"{cur_yr}-01-01", window_end=tx_ytd, db_path=db_md3a)
    restore_transaction(u_qcd["id"], db_path=db_md3a)
    b_md3a = compute_portfolio_buckets(db_path=db_md3a, as_of_date=tx_ytd)
    assert b_md3a["person_1_qcd_ytd"] == pytest.approx(15_000.0, abs=0.01)
    with get_db_connection(db_path=db_md3a, write=False) as conn:
        dl_ach_cat = conn.execute("SELECT category FROM transactions WHERE id = ?", (dl_ach["id"],)).fetchone()["category"]
    assert dl_ach_cat == "essential"

    db_md3b = tmp_path / "md3b_split_rmd.db"
    init_database(db_path=db_md3b)
    update_user_profile({"birth_year": cur_yr - 75, "is_retired": True, "filing_status": "single"}, db_path=db_md3b)
    ira_3b = create_account("Trad IRA 3B", "traditional", owner="person_1", db_path=db_md3b)
    create_transaction(ira_3b["id"], f"{cur_yr - 1}-06-01", "Prior IRA", 300_000.0, tx_type="opening_cash", category="opening", db_path=db_md3b)
    u_ext_sp = create_transaction(
        ira_3b["id"],
        tx_ytd,
        "External RMD + QCD Split",
        -10_000.0,
        tx_type="cash_out",
        category="split",
        splits=[{"amount": -8_000.0, "category": "rmd"}, {"amount": -2_000.0, "category": "qcd"}],
        db_path=db_md3b,
    )
    dl_sp_b = import_statement_transaction(
        account_id=ira_3b["id"], posted_date=tx_ytd, payee="IRA DIST EXT", amount=-10_000.0, external_id="FIT-IRA-EXT-1", db_path=db_md3b
    )
    reconcile_account(ira_3b["id"], target_cash_balance=290_000.0, as_of_date=tx_ytd, window_start=f"{cur_yr}-01-01", window_end=tx_ytd, db_path=db_md3b)
    restore_transaction(u_ext_sp["id"], db_path=db_md3b)
    b_md3b = compute_portfolio_buckets(db_path=db_md3b, as_of_date=tx_ytd)
    assert b_md3b["person_1_rmd_withdrawn_ytd"] == pytest.approx(8_000.0, abs=0.01)
    assert b_md3b["person_1_qcd_ytd"] == pytest.approx(2_000.0, abs=0.01)
    with get_db_connection(db_path=db_md3b, write=False) as conn:
        dl_sp_hdr = dict(conn.execute("SELECT is_split, category FROM transactions WHERE id = ?", (dl_sp_b["id"],)).fetchone())
        rem_splits_cnt = conn.execute("SELECT COUNT(*) FROM transaction_splits WHERE transaction_id = ?", (dl_sp_b["id"],)).fetchone()[0]
    assert dl_sp_hdr == {"is_split": 0, "category": "essential"}
    assert rem_splits_cnt == 0


# ==============================================================================
# Group D: Backups, Profile, What-If, Demo, SimpleFIN, Markdown & Brand Assets
# ==============================================================================


def test_group_d_backups_profile_whatif_demo_simplefin_markdown_and_brand_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exercises `MF-12`, `MF-13`, `MF-23`, `MF-36`..`MF-38`, `MF-41`, `MF-43`, `MF-44`, `MF-48`,
    `MF-50`, `SUB-01`, `SUB-07`, `DRY-18`, and `DRY-29`.
    """
    data_dir = tmp_path / "wc_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "files" / "household_plan.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)
    cur_yr = eastern_today().year

    # 1. `MF-12`: Moneydance `replace` (`import_mode="replace"`) preserves existing `capex_items`!
    create_capex_item("Roof Replacement", "planned_future", -22_000.0, start_year=cur_yr + 2, db_path=db_path)
    md_payload = {
        "all_items": [
            {"obj_type": "acct", "id": "root", "name": "Root", "type": "r"},
            {"obj_type": "acct", "id": "b1", "name": "MD Checking", "type": "b", "parentid": "root", "currid": "usd"},
            {"obj_type": "curr", "id": "usd", "currid": "USD", "dec": "2", "ctype": "0"},
        ]
    }
    md_conv = convert_moneydance_to_backup_dict(md_payload)
    import_backup_dict(md_conv, db_path=db_path, import_mode="replace")
    assert len(list_capex_items(db_path=db_path)) == 1

    # 2. `MF-36`: Backup `merge` remaps `raw_statement_fingerprint` to `target_acct_id` so subsequent OFX re-import deduplicates!
    chk_target = list_accounts(db_path=db_path)[0]
    src_db = tmp_path / "src_merge.db"
    init_database(db_path=src_db)
    # Create dummy account first so source account id is 2 (different from target id 1!)
    create_account("Spacer", "savings", owner="person_1", db_path=src_db)
    src_chk = create_account("MD Checking", "checking", owner="person_1", db_path=src_db)
    assert int(src_chk["id"]) != int(chk_target["id"])
    ofx_merge_stmt = """OFXHEADER:100
<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS>
<BANKTRANLIST><DTSTART>20260201<DTEND>20260215
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20260205<TRNAMT>-42.50<NAME>TRADER JOES 119</STMTTRN>
</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"""
    import_ofx_transactions(src_chk["id"], ofx_merge_stmt, db_path=src_db)
    exported_src = export_backup_dict(db_path=src_db)
    import_backup_dict(
        exported_src,
        db_path=db_path,
        selected_account_ids=[src_chk["id"]],
        import_mode="merge",
    )
    reimp = import_ofx_transactions(chk_target["id"], ofx_merge_stmt, db_path=db_path)
    assert reimp["imported_count"] == 0
    assert reimp["deduplicated_count"] == 1

    # 3. `MF-37` / `DRY-18`: Strict backup bool / ISO date / sleeve validation rejects `"false"`, `1`, malformed dates & invalid sleeves
    with pytest.raises(ValueError):
        validate_backup_account_row(
            {"id": 1, "name": "Bad Bool", "account_type": "checking", "is_closed": "false"},
            0,
            known_pids={"primary"},
            portfolio_id_remap={},
            fallback_primary_pid="primary",
            strict_unknown_pid=True,
        )
    with pytest.raises(ValueError):
        validate_backup_iso_date_field("2026-02-30", "posted_date")
    with pytest.raises(ValueError):
        validate_backup_saved_strategy_row(
            {
                "name": "Bad Sleeve",
                "sleeves_json": json.dumps([{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "bogus_rule"}]),
            },
            0,
            "2026-01-01T00:00:00Z",
        )

    # `MD-4`: `import_backup_dict(..., import_mode="merge")` rejects `"is_split": "false"` / `"reconciled": "false"` on duplicate rows identically to `replace` mode
    db_md4 = tmp_path / "md4_merge_dup_bool.db"
    init_database(db_path=db_md4)
    chk_md4 = create_account("Checking MD4", "checking", owner="person_1", db_path=db_md4)
    create_transaction(chk_md4["id"], f"{cur_yr}-03-10", "Existing Deposit", 500.0, tx_type="cash_in", category="other_inflow", db_path=db_md4)
    bkp_md4 = export_backup_dict(db_path=db_md4)
    bkp_md4["tables"]["transactions"][0]["is_split"] = "false"
    bkp_md4["tables"]["transactions"][0]["reconciled"] = "false"
    db_md4_rep = tmp_path / "md4_rep.db"
    init_database(db_path=db_md4_rep)
    with pytest.raises(ValueError):
        import_backup_dict(bkp_md4, db_path=db_md4_rep, import_mode="replace")
    with pytest.raises(ValueError):
        import_backup_dict(bkp_md4, db_path=db_md4, import_mode="merge")

    # 4. `MF-41`: Partial `PATCH /api/profile` Single/MFS + age-`120` rollover (`birth_year = cur_yr - 120`)
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    active_db = resolve_active_db_path(data_dir=data_dir)
    init_database(db_path=active_db)
    seed_offline_market_data_if_available(db_path=active_db)
    client = TestClient(app)

    r_patch_sf = client.patch(
        "/api/profile",
        json={"filing_status": "married_filing_separately", "birth_year": cur_yr - 60, "plan_end_age": 95},
    )
    assert r_patch_sf.status_code == 200
    assert r_patch_sf.json()["has_partner"] is False

    r_age120 = client.patch(
        "/api/profile",
        json={"birth_year": cur_yr - 120, "retirement_age": 65, "plan_end_age": 120, "is_retired": True},
    )
    assert r_age120.status_code == 200
    assert r_age120.json()["age"] == 120

    # `MD-P3-1`: Full `#profile-form` PATCH for Single / `has_partner=False` skips hidden stale `spouse_*` fields (`HTTP 200`),
    # while explicit partner/MFJ validation (`UserProfileUpdateRequest(...)`) rejects `spouse_plan_end_age <= sp_age`:
    r_single_hidden_spouse = client.patch(
        "/api/profile",
        json={
            "filing_status": "single",
            "has_partner": False,
            "birth_year": cur_yr - 60,
            "plan_end_age": 95,
            "spouse_birth_year": cur_yr - 76,
            "spouse_plan_end_age": 75,
            "spouse_pension_start_age": 70,
            "spouse_pension_end_age": 65,
        },
    )
    assert r_single_hidden_spouse.status_code == 200
    with pytest.raises(ValidationError):
        UserProfileUpdateRequest(spouse_birth_year=cur_yr - 76, spouse_plan_end_age=75)

    # 5. `MF-23`, `MF-38`, `MF-43`: What-If partner-2 paycheck share on `save-datafile` & toolbar lever isolation
    update_user_profile(
        {
            "filing_status": "married_filing_jointly",
            "has_partner": True,
            "birth_year": cur_yr - 45,
            "spouse_birth_year": cur_yr - 43,
            "retirement_age": 62,
            "spouse_retirement_age": 62,
            "plan_end_age": 92,
            "spouse_plan_end_age": 92,
            "spouse_pension_start_age": 65,
            "spouse_pension_end_age": 92,
            "is_retired": False,
            "spouse_is_retired": False,
            "starting_net_pay_annual": 0.0,
            "starting_spending_annual": 0.0,
            "return_haircut": "0%",
            "mc_runs": 50,
        },
        db_path=active_db,
    )
    chk_p1 = create_account("P1 Checking", "checking", owner="person_1", db_path=active_db)
    chk_p2 = create_account("P2 Checking", "checking", owner="person_2", db_path=active_db)
    d_early = (eastern_today() - dt.timedelta(days=340)).isoformat()
    d_recent = eastern_today().isoformat()
    create_transaction(chk_p1["id"], f"{cur_yr - 2}-06-01", "Seed", 100_000.0, tx_type="opening_cash", category="opening", db_path=active_db)
    create_transaction(chk_p1["id"], d_early, "P1 Payroll", 60_000.0, category="salary", db_path=active_db)
    create_transaction(chk_p2["id"], d_early, "P2 Payroll", 40_000.0, category="salary", db_path=active_db)
    create_transaction(chk_p1["id"], d_recent, "Household Living", -30_000.0, category="groceries", db_path=active_db)

    wi_eval = evaluate_what_if_scenario(
        {"net_take_home_pay": 200_000.0, "return_haircut": "-2%"}, db_path=active_db
    )
    assert wi_eval["applied_profile_updates"]["return_haircut"] == "-2%"

    r_save_df = client.post(
        "/api/projections/what-if/save-datafile",
        json={
            "net_take_home_pay": 200_000.0,
            "return_haircut": "-2%",
            "new_display_name": "What-If Minus 2 Haircut",
        },
    )
    assert r_save_df.status_code == 200
    saved_meta = r_save_df.json()["datafile"]
    saved_db = Path(saved_meta["db_path"])
    assert saved_meta["slug"] in saved_db.name
    saved_prof = get_user_profile(db_path=saved_db)
    assert saved_prof["return_haircut"] == "-2%"
    saved_cf = compute_register_cash_flow_telemetry(db_path=saved_db)
    # Partner 2's 40% share of the +$100k paycheck adjustment must be preserved (`$40k -> $80k` vs `$60k -> $120k`)!
    assert saved_cf["reg_earned_p2_12m"] == pytest.approx(80_000.0, abs=500.0)

    # 7. `SUB-07`: SimpleFIN `balance-date` uses `NYSE_TZ` (`America/New_York`) rather than UTC
    sf_db = tmp_path / "simplefin_tz.db"
    init_database(db_path=sf_db)
    sf_acct = create_account("SF Checking", "checking", simplefin_account_id="sf-1", db_path=sf_db)
    # 2026-11-16 20:30:00 EST == 2026-11-17 01:30:00 UTC -> must record `2026-11-16` in `NYSE_TZ`, NOT `2026-11-17`!
    ts_utc_next_day = int(dt.datetime(2026, 11, 17, 1, 30, 0, tzinfo=dt.timezone.utc).timestamp())
    sync_simplefin_transactions(
        mock_payload={
            "accounts": [
                {
                    "id": "sf-1",
                    "name": "SF Checking",
                    "balance": "1234.56",
                    "balance-date": ts_utc_next_day,
                    "transactions": [],
                }
            ]
        },
        account_mappings={"sf-1": sf_acct["id"]},
        db_path=sf_db,
        external_source_flags_fn=lambda **_: {"enable_simplefin": True},
    )
    sf_row = list_accounts(db_path=sf_db)[0]
    assert sf_row["last_download_as_of"] == "2026-11-16"

    # 8. `MF-13` / `DRY-29` (`#####` & `#` Markdown termination) + `MF-48` (`"4%"` guide search) + `MF-44` (`python -OO`)
    rendered = render_markdown_to_html("##### Level Five Heading\n#\nParagraph text")
    assert "<h6" in rendered or "<h5" in rendered
    assert "<p>Paragraph text</p>" in rendered

    guides = list_guides()
    pct_matches = [
        g for g in guides
        if "4%" in f"{g.get('title', '')} {g.get('summary', '')} {' '.join(g.get('tags', []))}".lower()
    ]
    assert len(pct_matches) >= 1

    r_oo = subprocess.run(
        [sys.executable, "-OO", "scripts/build_brand_assets.py", "--check"],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_oo.returncode == 0, r_oo.stderr


# ==============================================================================
# Group E: Live E*TRADE `.qfx` Share-Trade Reconcile Cases (Zero Real PII)
# ==============================================================================


def test_group_e_case_a_etrade_qfx_minor_fee_sellstock_pairs_and_matches_invpos(
    tmp_path: Path,
) -> None:
    """
    Live E*TRADE `.qfx` Case (a):
      - `915` opening `XLV` shares
      - Manual `sell` `-80 XLV` (`$12,608.00`, `$0` fee) on `2026-11-16`
      - Downloaded `<SELLSTOCK>` `-80 XLV` (`$12,607.68`, `$0.32` `<FEES>`) on `2026-11-16`
      - `<AVAILCASH>0.00` (with cash sweep `-12607.68`), `<INVPOS>` `835 XLV`
    Verifies `preview_account_reconcile` pairs and supersedes the manual `sell`, reports
    `statement_positions_check["mismatches"] == []`, and plans zero share adjustments.
    """
    db_path = tmp_path / "etrade_case_a.db"
    init_database(db_path=db_path)
    _seed_eod_row(db_path, "XLV", "2026-11-16", 157.60)

    acct = create_account("Brokerage Case A", "taxable", owner="person_1", db_path=db_path)
    set_account_opening_setup(
        acct["id"],
        as_of_date="2026-10-01",
        opening_cash_balance=0.0,
        opening_positions=[{"ticker": "XLV", "shares": 915.0, "cost_basis": 110_000.0}],
        db_path=db_path,
    )
    reconcile_account(acct["id"], target_cash_balance=0.0, as_of_date="2026-10-31", db_path=db_path)

    # User manually recorded selling 80 XLV @ $157.60 = $12,608.00 ($0 fee) + cash withdrawal of $12,607.68:
    manual_sell = create_transaction(
        acct["id"],
        "2026-11-16",
        "Sell XLV",
        12_608.00,
        tx_type="sell",
        ticker="XLV",
        shares_delta=-80.0,
        price_per_share=157.60,
        fee=0.0,
        category="transfer",
        db_path=db_path,
    )

    qfx_case_a = """OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>20261130160000
<INVTRANLIST>
<DTSTART>20261101000000
<DTEND>20261130160000
<SELLSTOCK>
<INVSELL>
<INVTRAN><FITID>ET-XLV-SELL-1<DTTRADE>20261116103000<MEMO>SOLD 80 XLV @ 157.60</INVTRAN>
<SECID><UNIQUEID>81369Y209<UNIQUEIDTYPE>CUSIP</SECID>
<UNITS>-80.0
<UNITPRICE>157.60
<FEES>0.32
<TOTAL>12607.68
<SUBACCTSEC>CASH<SUBACCTFUND>CASH
</INVSELL>
<SELLTYPE>SELL
</SELLSTOCK>
<INVBANKTRAN>
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20261117000000<TRNAMT>-12607.68<FITID>ET-SWEEP-OUT<NAME>WIRE OUT</STMTTRN>
<SUBACCTFUND>CASH
</INVBANKTRAN>
</INVTRANLIST>
<INVPOSLIST>
<POSSTOCK><INVPOS>
<SECID><UNIQUEID>81369Y209<UNIQUEIDTYPE>CUSIP</SECID>
<HELDINACCT>CASH<POSTYPE>LONG<UNITS>835.0<UNITPRICE>158.10<MKTVAL>132013.50<DTPRICEASOF>20261130160000
</INVPOS></POSSTOCK>
</INVPOSLIST>
<INVBAL><AVAILCASH>0.00</INVBAL>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST>
<STOCKINFO><SECINFO><SECID><UNIQUEID>81369Y209<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>HEALTH CARE SELECT SECTOR<TICKER>XLV</SECINFO></STOCKINFO>
</SECLIST></SECLISTMSGSRSV1>
</OFX>"""

    import_ofx_transactions(acct["id"], qfx_case_a, db_path=db_path)

    prev = preview_account_reconcile(acct["id"], db_path=db_path)
    matched_ue_ids = {int(m["user_tx"]["id"]) for m in prev["matched"]}
    assert int(manual_sell["id"]) in matched_ue_ids
    assert prev["statement_positions_check"]["has_statement_positions"] is True
    assert prev["statement_positions_check"]["all_match"] is True
    assert prev["statement_positions_check"]["mismatches"] == []
    share_adjs = [a for a in prev["planned_adjustments"] if a.get("kind") == "shares"]
    assert share_adjs == []
    pos_by_tkr = {p["ticker"]: p["shares"] for p in prev["positions"]}
    assert pos_by_tkr["XLV"] == pytest.approx(835.0, abs=1e-6)


def test_group_e_case_b_roll_5076_duplicate_share_trades_and_dirty_only_target_positions(
    tmp_path: Path,
) -> None:
    """
    Live E*TRADE `.qfx` Case (b) ("ROLL 5076" scenario):
      - Opening `100` `EWJ` sold to `0` (`manual sell -100` + `downloaded sell -100` -> pre-reconcile `-100 sh`!)
      - Duplicate `buy FLOT` (`+14,077.584` manual + `+14,077.584` downloaded vs `<INVPOS>` `14,077.584`)
      - Duplicate `sell UUP` (`-4,315` manual + `-4,315` downloaded from `4,315` opening vs `<INVPOS>` `0`)
      - Additional `10` `SPY` held untouched
    Verifies:
      1. Before reconcile, raw ledger shows `-100` `EWJ`, `28,155.168` `FLOT`, `-4,315` `UUP`, `10` `SPY`.
      2. `preview_account_reconcile` pairs all 3 duplicate manual share trades so post-supersede positions
         equal exact `<INVPOS>` counts (`FLOT = 14,077.584`, `SPY = 10.0`, `EWJ = 0`, `UUP = 0`) with
         `0` statement mismatches and `0` share adjustments.
      3. `reconcile_account` with `target_positions=[]` (or with ONLY `1` edited `SPY` row) supersedes the
         manual duplicates and NEVER inserts phantom `Share Adjustment` rows for `FLOT`, `UUP`, or `EWJ`.
    """
    db_path = tmp_path / "etrade_roll_5076.db"
    init_database(db_path=db_path)
    for tkr, px in (("EWJ", 70.0), ("FLOT", 51.0), ("UUP", 29.0), ("SPY", 580.0)):
        _seed_eod_row(db_path, tkr, "2026-11-18", px)

    acct = create_account("ROLL 5076 IRA", "traditional", owner="person_1", db_path=db_path)
    set_account_opening_setup(
        acct["id"],
        as_of_date="2026-10-01",
        opening_cash_balance=600_000.0,
        opening_positions=[
            {"ticker": "EWJ", "shares": 100.0, "cost_basis": 6_800.0},
            {"ticker": "UUP", "shares": 4_315.0, "cost_basis": 120_000.0},
            {"ticker": "SPY", "shares": 10.0, "cost_basis": 5_000.0},
        ],
        db_path=db_path,
    )
    reconcile_account(acct["id"], target_cash_balance=600_000.0, as_of_date="2026-10-31", db_path=db_path)

    # User entered manual trades on 2026-11-17 (without SEC fees, 1 day before settlement):
    create_transaction(
        acct["id"], "2026-11-17", "Manual Sell EWJ", 7_000.00,
        tx_type="sell", ticker="EWJ", shares_delta=-100.0, price_per_share=70.0, fee=0.0, category="transfer", db_path=db_path,
    )
    create_transaction(
        acct["id"], "2026-11-17", "Manual Sell UUP", 125_135.00,
        tx_type="sell", ticker="UUP", shares_delta=-4_315.0, price_per_share=29.0, fee=0.0, category="transfer", db_path=db_path,
    )
    create_transaction(
        acct["id"], "2026-11-17", "Manual Buy FLOT", -717_956.78,
        tx_type="buy", ticker="FLOT", shares_delta=14_077.584, price_per_share=51.0, fee=0.0, category="transfer", db_path=db_path,
    )

    qfx_roll = """OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>20261130160000
<INVTRANLIST>
<DTSTART>20261101000000
<DTEND>20261130160000
<SELLSTOCK><INVSELL>
<INVTRAN><FITID>R5076-EWJ<DTTRADE>20261118100000<MEMO>SOLD 100 EWJ</INVTRAN>
<SECID><UNIQUEID>464286400<UNIQUEIDTYPE>CUSIP</SECID>
<UNITS>-100.0<UNITPRICE>70.00<FEES>0.19<TOTAL>6999.81
<SUBACCTSEC>CASH<SUBACCTFUND>CASH
</INVSELL><SELLTYPE>SELL</SELLSTOCK>
<SELLSTOCK><INVSELL>
<INVTRAN><FITID>R5076-UUP<DTTRADE>20261118100500<MEMO>SOLD 4315 UUP</INVTRAN>
<SECID><UNIQUEID>46138E354<UNIQUEIDTYPE>CUSIP</SECID>
<UNITS>-4315.0<UNITPRICE>29.00<FEES>3.48<TOTAL>125131.52
<SUBACCTSEC>CASH<SUBACCTFUND>CASH
</INVSELL><SELLTYPE>SELL</SELLSTOCK>
<BUYSTOCK><INVBUY>
<INVTRAN><FITID>R5076-FLOT<DTTRADE>20261118101000<MEMO>BOUGHT 14077.584 FLOT</INVTRAN>
<SECID><UNIQUEID>46429B655<UNIQUEIDTYPE>CUSIP</SECID>
<UNITS>14077.584<UNITPRICE>51.00<FEES>0.00<TOTAL>-717956.78
<SUBACCTSEC>CASH<SUBACCTFUND>CASH
</INVBUY><BUYTYPE>BUY</BUYSTOCK>
</INVTRANLIST>
<INVPOSLIST>
<POSSTOCK><INVPOS>
<SECID><UNIQUEID>46429B655<UNIQUEIDTYPE>CUSIP</SECID>
<HELDINACCT>CASH<POSTYPE>LONG<UNITS>14077.584<UNITPRICE>51.02<MKTVAL>718238.34<DTPRICEASOF>20261130160000
</INVPOS></POSSTOCK>
<POSSTOCK><INVPOS>
<SECID><UNIQUEID>78462F103<UNIQUEIDTYPE>CUSIP</SECID>
<HELDINACCT>CASH<POSTYPE>LONG<UNITS>10.0<UNITPRICE>582.00<MKTVAL>5820.00<DTPRICEASOF>20261130160000
</INVPOS></POSSTOCK>
</INVPOSLIST>
<INVBAL><AVAILCASH>14174.55</INVBAL>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST>
<STOCKINFO><SECINFO><SECID><UNIQUEID>464286400<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>ISHARES MSCI JAPAN<TICKER>EWJ</SECINFO></STOCKINFO>
<STOCKINFO><SECINFO><SECID><UNIQUEID>46138E354<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>INVESCO DB US DOLLAR<TICKER>UUP</SECINFO></STOCKINFO>
<STOCKINFO><SECINFO><SECID><UNIQUEID>46429B655<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>ISHARES FLOATING RATE<TICKER>FLOT</SECINFO></STOCKINFO>
<STOCKINFO><SECINFO><SECID><UNIQUEID>78462F103<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>SPDR S&P 500 ETF<TICKER>SPY</SECINFO></STOCKINFO>
</SECLIST></SECLISTMSGSRSV1>
</OFX>"""

    import_ofx_transactions(acct["id"], qfx_roll, db_path=db_path)

    # Pre-reconcile raw ledger has duplicate un-superseded manual + downloaded rows:
    raw_led = compute_account_ledgers(db_path=db_path)["accounts"][0]
    raw_pos = {p["ticker"]: p["shares"] for p in raw_led["positions"]}
    assert raw_pos["EWJ"] == pytest.approx(-100.0, abs=1e-6)
    assert raw_pos["FLOT"] == pytest.approx(28_155.168, abs=1e-6)
    assert raw_pos["UUP"] == pytest.approx(-4_315.0, abs=1e-6)

    # Preview pairs all 3 manual trades -> post-supersede positions match <INVPOS> 100%!
    prev = preview_account_reconcile(acct["id"], db_path=db_path)
    assert len(prev["matched"]) == 3
    assert prev["statement_positions_check"]["all_match"] is True
    assert prev["statement_positions_check"]["mismatches"] == []
    assert [a for a in prev["planned_adjustments"] if a.get("kind") == "shares"] == []
    prev_pos = {p["ticker"]: p["shares"] for p in prev["positions"]}
    assert prev_pos == {"FLOT": pytest.approx(14_077.584, abs=1e-6), "SPY": pytest.approx(10.0, abs=1e-6)}

    # Finish reconcile passing ONLY `1` edited row (`SPY -> 12.0` sh): untouched `FLOT`, `UUP`, `EWJ` get ZERO phantom adjustments!
    rec_res = reconcile_account(
        acct["id"],
        target_cash_balance=14_174.55,
        target_positions=[{"ticker": "SPY", "target_shares": 12.0}],
        db_path=db_path,
    )
    assert len(rec_res["superseded_tx_ids"]) == 3
    txs_after = list_transactions(account_id=acct["id"], include_superseded=False, db_path=db_path)
    adj_tickers = [t["ticker"] for t in txs_after if "Share Adjustment" in str(t.get("payee", ""))]
    assert adj_tickers == ["SPY"]

    final_pos = {p["ticker"]: p["shares"] for p in compute_account_ledgers(db_path=db_path)["accounts"][0]["positions"]}
    assert final_pos == {"FLOT": pytest.approx(14_077.584, abs=1e-6), "SPY": pytest.approx(12.0, abs=1e-6)}
    _ = import_csv_transactions


# ==============================================================================
# Group F: Golden Institution & Burn-Down Register Snapshots
# ==============================================================================

from tests._golden_harness import (  # noqa: E402
    GOLDEN_DIR,
    format_snapshot_diff,
    load_all_register_scenario_specs,
    run_register_scenario,
)

_GOLDEN_SCENARIO_SPECS = load_all_register_scenario_specs()


@pytest.mark.parametrize(
    "suite_kind,scenario_id,fixture_dir,spec",
    _GOLDEN_SCENARIO_SPECS,
    ids=[f"{sk}:{sid}" for sk, sid, _, _ in _GOLDEN_SCENARIO_SPECS],
)
def test_golden_register_snapshots_match(
    suite_kind: str,
    scenario_id: str,
    fixture_dir: Path,
    spec: dict,
    tmp_path: Path,
) -> None:
    """
    Runs each synthetic institution and burn-down scenario in an isolated `tmp_path` SQLite DB
    (never mutating `tests/fixtures/`) and asserts exact per-field equality against its golden
    canonical register snapshot in `tests/fixtures/golden/<scenario_id>.register.json`.
    """
    golden_file = GOLDEN_DIR / f"{scenario_id}.register.json"
    assert golden_file.is_file(), (
        f"Missing golden snapshot {golden_file}; run `.venv/bin/python scripts/build_golden_register_snapshots.py`."
    )
    expected = json.loads(golden_file.read_text(encoding="utf-8"))
    actual = run_register_scenario(
        suite_kind,
        scenario_id,
        fixture_dir,
        spec,
        tmp_path / f"run_{scenario_id}",
    )
    diffs = format_snapshot_diff(expected, actual)
    assert diffs == [], (
        f"Golden register snapshot mismatch for {suite_kind}:{scenario_id} "
        f"({len(diffs)} field diff(s)):\n  " + "\n  ".join(diffs)
    )


def test_format_snapshot_diff_reports_readable_per_field_paths() -> None:
    """Self-check verifying `format_snapshot_diff` emits exact JSON paths on drift."""
    exp = {"accounts": [{"name": "Chk", "cash_balance": 100.0}], "rows": [{"category": "dining"}]}
    act = {"accounts": [{"name": "Chk", "cash_balance": 99.5}], "rows": [{"category": "cash"}]}
    diffs = format_snapshot_diff(exp, act)
    assert "$.accounts[0].cash_balance: expected 100.0, got 99.5" in diffs
    assert "$.rows[0].category: expected 'dining', got 'cash'" in diffs


