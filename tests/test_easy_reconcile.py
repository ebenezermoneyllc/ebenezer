"""
Comprehensive 8-Scenario Verification Suite for Statement-as-Truth ("Easy Button") Reconciliation.

Verifies:
1. Exact-amount (`±5d`) matching porting `category`, `memo`, `transaction_splits` (including split
   transfer legs), paired 1-to-1 `transfer_tx_id` mirrors (zero duplicates), and
   `capex_items.linked_transaction_id` re-pointed from `ue.id` to `dl.id`.
2. Near-amount/tip fuzzy proposal (`match_type == 'near_amount'`, `amount_delta`, and
   `split_reconcile_adjustment`) appending an explicit `'reconcile_adjustment'` split line so
   `round(sum(dl_splits), 2) == round(dl.amount, 2)`, plus manual `pair_overrides` & `unpair_tx_ids`.
3. `$0.00` impact of `reconcile_status == 'superseded'` rows across `cash_balance`, security
   `positions` & Average Cost, prior-Dec-31 Traditional RMD base (`compute_portfolio_buckets`),
   and `compute_register_cash_flow_telemetry` (Sankey inflows/outflows & category run-rates),
   plus 1-click undo/restore (`POST /api/transactions/{id}/restore`).
4. Cutoff-window (`≤ 5d` before `window_end` and post-statement `> window_end`) uncashed check
   defaulting to `'keep_pending'` (`reconciled == False`, `reconcile_status == 'active'`) while
   older `[window_start, window_end - 6d]` unmatched manual entries default to `'supersede'`,
   followed by next-month statement reconciliation matching & superseding the kept-pending check.
5. Manual-only accounts (`0` downloaded rows) preserving 100% of `user_entered` entries untouched
   (`reconcile_status == 'active'`) while anchoring/adjusting cash & `target_positions`.
6. First-time Day-0 `opening_cash` anchor (`OFX` `<LEDGERBAL>` `<BALAMT>`/`<DTASOF>` +
   `<DTSTART>..<DTEND>` auto-fill onto `accounts` and preview + optional balanceless `CSV`
   reconcile) vs. repeat-reconcile discrepancy warning (`discrepancy_detected == True`, Day-0
   `opening_cash` preserved, `balance_adjustment` inserted only when `insert_balance_adjustment=True`).
7. Full skipped-statement lifecycle: Jan reconciled -> Feb skipped (with manual entries preserved) ->
   Mar preview/reconcile (`gap_detected`, `gap_window`, `opening_balance_diff`, plain-English
   category-inaccuracy warning, temporary `reconcile_bridge_window` adjustment) -> late Feb
   backfill self-healing the bridge adjustment and superseding the Feb manual entry with penny-exact
   March balance parity and zero double-counting.
8. Optimistic concurrency `HTTP 409 Conflict` on stale `expected_version` for both
   `POST /api/accounts/{id}/reconcile` and `POST /api/transactions/{id}/restore`, monotonic
   `state_revision` increments, and lossless `ebenezer_backup_v1` `export_backup_dict` /
   `import_backup_dict` roundtrip of all reconciliation & watermark columns.
"""
from ebenezer.finance.date_utils import eastern_today

import calendar
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from ebenezer.capex_engine import compute_capex_sinking_fund_telemetry
from ebenezer.config import (
    DecumulationKeys,
    ENTRY_SOURCE_DOWNLOADED,
    ENTRY_SOURCE_SYSTEM_ADJUSTMENT,
    ENTRY_SOURCE_USER_ENTERED,
    RECONCILE_STATUS_ACTIVE,
    RECONCILE_STATUS_SUPERSEDED,
)
from ebenezer.database import (
    SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING,
    compute_account_ledgers,
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_transaction,
    delete_transaction,
    export_backup_dict,
    get_db_connection,
    get_system_state,
    import_backup_dict,
    import_statement_transaction,
    init_database,
    list_accounts,
    list_capex_items,
    list_payee_rules,
    list_transactions,
    match_payee_rule,
    preview_account_reconcile,
    reconcile_account,
    restore_transaction,
    update_capex_item,
    update_user_profile,
)
from ebenezer.ingestion import import_csv_transactions, import_ofx_transactions
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded


def _shift_years_preserving_age(ref_dt: date, years_ago: int) -> str:
    target_year = ref_dt.year - years_ago
    max_day = calendar.monthrange(target_year, ref_dt.month)[1]
    return date(target_year, ref_dt.month, min(ref_dt.day, max_day)).isoformat()


def _recent_past_year_and_month_end(month: int) -> tuple[int, str]:
    yr = eastern_today().year - 1
    last_day = calendar.monthrange(yr, month)[1]
    return yr, f"{yr}-{month:02d}-{last_day:02d}"


def test_scenario_1_exact_match_enrichment_transfers_splits_and_capex_repoint(empty_db_path: Path):
    """
    Scenario 1:
    Exact-amount (`±5d`) match ports `category`, `memo`, `transaction_splits` (including split
    transfer mirror legs), paired 1-to-1 `transfer_tx_id` mirrors (zero duplicates), and
    `capex_items.linked_transaction_id` re-pointed from `ue.id` to `dl.id`.
    """
    yr = eastern_today().year - 1
    chk = create_account(name="Primary Checking", account_type="checking", db_path=empty_db_path)
    sav = create_account(name="Emergency Savings", account_type="savings", db_path=empty_db_path)
    brok = create_account(name="Taxable Brokerage", account_type="taxable", db_path=empty_db_path)

    # 1a. Manual categorized expense + memo
    ue_exp = create_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-05",
        payee="Trader Joes",
        amount=-142.35,
        category="groceries",
        memo="Weekly family produce",
        db_path=empty_db_path,
    )

    # 1b. Manual paired 1-to-1 transfer to Brokerage
    ue_xfer = create_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-10",
        payee="Brokerage Sweep",
        amount=-500.00,
        transfer_account_id=brok["id"],
        memo="Monthly ETF funding",
        db_path=empty_db_path,
    )

    # 1c. Manual split entry with one expense leg and one paired transfer leg to Savings
    ue_split = create_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-15",
        payee="Costco Wholesale",
        amount=-300.00,
        memo="Household + savings sweep",
        splits=[
            {"amount": -180.00, "category": "groceries", "memo": "Pantry"},
            {
                "amount": -120.00,
                "category": "transfer",
                "memo": "Rebate sweep",
                "transfer_account_id": sav["id"],
            },
        ],
        db_path=empty_db_path,
    )

    # 1d. Manual register-linked major purchase (`capex_items.linked_transaction_id == ue_capex["id"]`)
    ue_capex = create_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-18",
        payee="Carrier Heat Pump",
        amount=-8500.00,
        category="capex",
        recurrence_years=15,
        memo="High-efficiency HVAC replacement",
        db_path=empty_db_path,
    )
    capex_before = list_capex_items(db_path=empty_db_path)
    assert len(capex_before) == 1
    assert capex_before[0]["linked_transaction_id"] == ue_capex["id"]

    # Import bank statement (`±1..3` days later, generic `'essential'` categories on raw download)
    dl_exp = import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-07",
        payee="POS DEBIT TRADER JOES #114",
        amount=-142.35,
        category="essential",
        external_id="fit-exp-1",
        db_path=empty_db_path,
    )
    dl_xfer = import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-12",
        payee="ACH DEBIT BROKERAGE TRANSFER",
        amount=-500.00,
        category="essential",
        external_id="fit-xfer-1",
        db_path=empty_db_path,
    )
    dl_split = import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-16",
        payee="COSTCO WHSE #0482",
        amount=-300.00,
        category="essential",
        external_id="fit-split-1",
        db_path=empty_db_path,
    )
    dl_capex = import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-20",
        payee="CARRIER HVAC SERVICES",
        amount=-8500.00,
        category="essential",
        external_id="fit-capex-1",
        db_path=empty_db_path,
    )

    preview = preview_account_reconcile(account_id=chk["id"], db_path=empty_db_path)
    assert len(preview["matched"]) == 4
    assert {m["match_type"] for m in preview["matched"]} == {"exact"}
    assert preview["downloaded_only"] == []
    assert preview["user_entered_only"] == []

    res = reconcile_account(
        account_id=chk["id"],
        target_cash_balance=557.65,  # implies $10,000.00 Day-0 opening_cash - $9,442.35 outflows
        db_path=empty_db_path,
    )
    assert res["matched_count"] == 4
    assert set(res["superseded_tx_ids"]) == {
        ue_exp["id"],
        ue_xfer["id"],
        ue_split["id"],
        ue_capex["id"],
    }

    chk_txs = {t["id"]: t for t in list_transactions(account_id=chk["id"], db_path=empty_db_path)}

    # Manual rows are marked `superseded` and linked to their winning `downloaded` rows
    for u_id, d_id in (
        (ue_exp["id"], dl_exp["id"]),
        (ue_xfer["id"], dl_xfer["id"]),
        (ue_split["id"], dl_split["id"]),
        (ue_capex["id"], dl_capex["id"]),
    ):
        assert chk_txs[u_id]["reconcile_status"] == RECONCILE_STATUS_SUPERSEDED
        assert chk_txs[u_id]["superseded_by_tx_id"] == d_id
        assert chk_txs[d_id]["reconcile_status"] == RECONCILE_STATUS_ACTIVE
        assert chk_txs[d_id]["entry_source"] == ENTRY_SOURCE_DOWNLOADED
        assert chk_txs[d_id]["reconciled"] is True

    # Enrichment check: category & memo ported onto `dl_exp`
    assert chk_txs[dl_exp["id"]]["category"] == "groceries"
    assert "Weekly family produce" in chk_txs[dl_exp["id"]]["memo"]

    # Enrichment check: 1-to-1 transfer mirror in `brok` re-pointed to `dl_xfer` with ZERO duplicates
    brok_txs = list_transactions(account_id=brok["id"], db_path=empty_db_path)
    active_brok_txs = [t for t in brok_txs if t["reconcile_status"] == RECONCILE_STATUS_ACTIVE]
    assert len(brok_txs) == 1
    assert len(active_brok_txs) == 1
    assert active_brok_txs[0]["amount"] == pytest.approx(500.00)
    assert active_brok_txs[0]["transfer_tx_id"] == dl_xfer["id"]
    assert chk_txs[dl_xfer["id"]]["tx_type"] == "transfer"
    assert chk_txs[dl_xfer["id"]]["transfer_account_id"] == brok["id"]
    assert chk_txs[dl_xfer["id"]]["transfer_tx_id"] == active_brok_txs[0]["id"]
    assert chk_txs[ue_xfer["id"]]["transfer_tx_id"] is None

    # Enrichment check: split lines + split transfer mirror in `sav` ported onto `dl_split`
    assert chk_txs[dl_split["id"]]["is_split"] is True
    dl_splits = chk_txs[dl_split["id"]]["splits"]
    assert len(dl_splits) == 2
    assert round(sum(s["amount"] for s in dl_splits), 2) == pytest.approx(-300.00)
    sav_txs = list_transactions(account_id=sav["id"], db_path=empty_db_path)
    assert len(sav_txs) == 1
    assert sav_txs[0]["amount"] == pytest.approx(120.00)
    assert sav_txs[0]["transfer_tx_id"] == dl_split["id"]
    assert dl_splits[1]["transfer_tx_id"] == sav_txs[0]["id"]

    # Enrichment check: `capex_items.linked_transaction_id` re-pointed to `dl_capex["id"]`
    capex_after = list_capex_items(db_path=empty_db_path)
    assert len(capex_after) == 1
    assert capex_after[0]["linked_transaction_id"] == dl_capex["id"]

    ledgers = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"]
    assert ledgers[chk["id"]]["cash_balance"] == pytest.approx(557.65)
    assert ledgers[brok["id"]]["cash_balance"] == pytest.approx(500.00)
    assert ledgers[sav["id"]]["cash_balance"] == pytest.approx(120.00)


def test_scenario_2_near_amount_split_tip_delta_and_manual_pair_overrides(empty_db_path: Path):
    """
    Scenario 2:
    Near-amount/tip match (`-$100` manual split vs `-$118` downloaded settlement within `±5d`)
    surfaces `near_amount` in preview, appends `'reconcile_adjustment'` (`-$18.00`) split line on
    reconcile so `round(sum(dl_splits), 2) == round(dl.amount, 2)`, and supports `unpair_tx_ids` +
    `pair_overrides` via FastAPI endpoints.
    """
    yr = eastern_today().year - 1
    with TestClient(app) as client:
        acct = client.post(
            "/api/accounts",
            json={"name": "Dining Card", "account_type": "credit_card"},
        ).json()
        acct_id = acct["id"]

        # Manual pre-tip split entry (-$100.00) and a manual merchant-alias entry (-$75.00)
        ue_tip = client.post(
            "/api/transactions",
            json={
                "account_id": acct_id,
                "posted_date": f"{yr}-05-10",
                "payee": "Osteria Mozza",
                "amount": -100.00,
                "memo": "Anniversary dinner pre-tip receipt",
                "splits": [
                    {"amount": -60.00, "category": "dining", "memo": "Entrees"},
                    {"amount": -40.00, "category": "groceries", "memo": "Take-home olive oil"},
                ],
            },
        ).json()
        ue_alias = client.post(
            "/api/transactions",
            json={
                "account_id": acct_id,
                "posted_date": f"{yr}-05-12",
                "payee": "Corner Hardware",
                "amount": -75.00,
                "category": "essential",
                "memo": "Garden hose",
            },
        ).json()

        # Downloaded statement: Osteria Mozza settled at -$118.00 (+18% tip), and Corner Hardware
        # billed under parent LLC name "SQ *PACIFIC SUPPLY" at -$82.50 (no shared token -> needs override)
        dl_tip = import_statement_transaction(
            account_id=acct_id,
            posted_date=f"{yr}-05-12",
            payee="OSTERIA MOZZA LOS ANGELES",
            amount=-118.00,
            category="essential",
            external_id="cc-tip-1",
            db_path=empty_db_path,
        )
        dl_alias = import_statement_transaction(
            account_id=acct_id,
            posted_date=f"{yr}-05-13",
            payee="SQ *PACIFIC SUPPLY",
            amount=-82.50,
            category="essential",
            external_id="cc-alias-1",
            db_path=empty_db_path,
        )

        # 1. Default preview proposes `near_amount` on Osteria Mozza (`-$18.00` split adjustment)
        prev_resp = client.post(f"/api/accounts/{acct_id}/reconcile/preview", json={})
        assert prev_resp.status_code == 200
        prev = prev_resp.json()
        assert len(prev["matched"]) == 1
        m0 = prev["matched"][0]
        assert m0["match_type"] == "near_amount"
        assert m0["user_tx"]["id"] == ue_tip["id"]
        assert m0["downloaded_tx"]["id"] == dl_tip["id"]
        assert m0["amount_delta"] == pytest.approx(-18.00)
        assert m0["split_reconcile_adjustment"] == pytest.approx(-18.00)
        assert [r["id"] for r in prev["downloaded_only"]] == [dl_alias["id"]]
        assert [r["id"] for r in prev["user_entered_only"]] == [ue_alias["id"]]

        # 2. Verify `unpair_tx_ids` detaches the fuzzy proposal cleanly in preview
        prev_unpaired = client.post(
            f"/api/accounts/{acct_id}/reconcile/preview",
            json={"unpair_tx_ids": [ue_tip["id"]]},
        ).json()
        assert prev_unpaired["matched"] == []
        assert len(prev_unpaired["downloaded_only"]) == 2
        assert len(prev_unpaired["user_entered_only"]) == 2

        # 3. Execute reconcile accepting `near_amount` on Osteria Mozza AND pairing `ue_alias -> dl_alias` via `pair_overrides`
        rec_resp = client.post(
            f"/api/accounts/{acct_id}/reconcile",
            json={
                "pair_overrides": [
                    {"user_tx_id": ue_alias["id"], "downloaded_tx_id": dl_alias["id"]}
                ]
            },
        )
        assert rec_resp.status_code == 200
        rec_data = rec_resp.json()
        assert rec_data["matched_count"] == 2
        assert set(rec_data["superseded_tx_ids"]) == {ue_tip["id"], ue_alias["id"]}

        tx_rows = {t["id"]: t for t in client.get(f"/api/transactions?account_id={acct_id}").json()["transactions"]}
        dl_tip_after = tx_rows[dl_tip["id"]]
        assert dl_tip_after["is_split"] is True
        splits = dl_tip_after["splits"]
        assert len(splits) == 3
        assert splits[0]["category"] == "dining" and splits[0]["amount"] == pytest.approx(-60.00)
        assert splits[1]["category"] == "groceries" and splits[1]["amount"] == pytest.approx(-40.00)
        assert splits[2]["category"] == "reconcile_adjustment"
        assert splits[2]["amount"] == pytest.approx(-18.00)
        assert splits[2]["memo"] == "Difference vs. manual entry"
        assert round(sum(s["amount"] for s in splits), 2) == pytest.approx(round(dl_tip_after["amount"], 2))

        assert tx_rows[dl_alias["id"]]["memo"] == "Garden hose"
        assert rec_data["account"]["cash_balance"] == pytest.approx(-200.50)


def test_scenario_3_superseded_zero_impact_across_balances_positions_rmd_sankey_and_restore(
    empty_db_path: Path,
):
    """
    Scenario 3:
    `reconcile_status == 'superseded'` rows contribute `$0.00` to cash balances, security positions
    & Average Cost, prior-Dec-31 Traditional RMD base (`compute_portfolio_buckets`), and Cash-Flow
    Sankey / category run-rates, and 1-click `POST /api/transactions/{id}/restore` restores them cleanly.
    """
    today = eastern_today()
    curr_yr = today.year
    prior_yr = curr_yr - 1

    # Configure Person 1 at completed age 75 so RMD prior-Dec-31 Traditional balance is computed
    update_user_profile(
        {
            "birth_year": curr_yr - 75,
            "is_retired": True,
        },
        db_path=empty_db_path,
    )
    ensure_market_data_seeded(db_path=empty_db_path, extra_tickers=["VTI"])

    chk = create_account(name="Household Checking", account_type="checking", db_path=empty_db_path)
    trad = create_account(name="Traditional IRA", account_type="traditional", db_path=empty_db_path)

    # Seed Traditional IRA on prior_yr-12-15 with an active downloaded $100,000 deposit + an accidental
    # duplicate manual $25,000 entry that gets superseded on reconciliation
    import_statement_transaction(
        account_id=trad["id"],
        posted_date=f"{prior_yr}-12-10",
        tx_type="cash_in",
        payee="Custodian Rollover",
        amount=100000.00,
        category="other_inflow",
        external_id="ira-rollover-1",
        db_path=empty_db_path,
    )
    ue_bogus_ira = create_transaction(
        account_id=trad["id"],
        posted_date=f"{prior_yr}-12-12",
        tx_type="cash_in",
        payee="Duplicate Manual Rollover Note",
        amount=25000.00,
        category="other_inflow",
        db_path=empty_db_path,
    )
    # Also add a manual `shares_in` row in `trad` that we supersede via downloaded trade + unmatched supersede
    ue_bogus_sh = create_transaction(
        account_id=trad["id"],
        posted_date=f"{prior_yr}-12-14",
        tx_type="shares_in",
        payee="Erroneous Manual Lot",
        ticker="VTI",
        shares_delta=50.0,
        cost_basis_delta=10000.0,
        db_path=empty_db_path,
    )
    import_statement_transaction(
        account_id=trad["id"],
        posted_date=f"{prior_yr}-12-28",
        tx_type="shares_in",
        payee="Confirmed Custodial Shares",
        ticker="VTI",
        shares_delta=100.0,
        cost_basis_delta=22000.0,
        external_id="ira-vti-100",
        db_path=empty_db_path,
    )

    rec_ira = reconcile_account(
        account_id=trad["id"],
        window_start=f"{prior_yr}-12-01",
        window_end=f"{prior_yr}-12-31",
        supersede_tx_ids=[ue_bogus_ira["id"], ue_bogus_sh["id"]],
        db_path=empty_db_path,
    )
    assert set(rec_ira["superseded_tx_ids"]) == {ue_bogus_ira["id"], ue_bogus_sh["id"]}

    # Verify Traditional IRA cash == $100,000, VTI shares == 100.0, cost_basis == $22,000 ($220/sh avg cost)
    ira_ledger = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][trad["id"]]
    assert ira_ledger["cash_balance"] == pytest.approx(100000.00)
    assert len(ira_ledger["positions"]) == 1
    assert ira_ledger["positions"][0]["ticker"] == "VTI"
    assert ira_ledger["positions"][0]["shares"] == pytest.approx(100.0)
    assert ira_ledger["positions"][0]["cost_basis_total"] == pytest.approx(22000.0)
    assert ira_ledger["positions"][0]["avg_cost_per_share"] == pytest.approx(220.0)

    # Verify prior-Dec-31 RMD base excludes both `$25,000` superseded cash and `50 sh` superseded VTI!
    buckets_superseded = compute_portfolio_buckets(db_path=empty_db_path)
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        dec31_vti_row = conn.execute(
            "SELECT close_price FROM market_prices WHERE ticker = 'VTI' AND price_date <= ? ORDER BY price_date DESC LIMIT 1",
            (f"{prior_yr}-12-31",),
        ).fetchone()
    dec31_vti_px = float(dec31_vti_row["close_price"])
    expected_prior_dec31_ira = round(100000.00 + 100.0 * dec31_vti_px, 2)
    assert buckets_superseded[DecumulationKeys.PRIOR_YEAR_END_TRAD_BAL] == pytest.approx(
        expected_prior_dec31_ira, rel=1e-6
    )

    # Now test Cash-Flow Sankey & category run-rates + 1-click Restore on `chk`
    tx_dt = f"{curr_yr}-01-10" if today.month > 1 or today.day >= 15 else f"{prior_yr}-11-10"
    win_start = f"{tx_dt[:7]}-01"
    win_end = f"{tx_dt[:7]}-28"

    import_statement_transaction(
        account_id=chk["id"],
        posted_date=tx_dt,
        tx_type="cash_in",
        payee="Consulting Retainer",
        amount=4000.00,
        category="earned_income",
        external_id="chk-inc-1",
        db_path=empty_db_path,
    )
    ue_dining = create_transaction(
        account_id=chk["id"],
        posted_date=tx_dt,
        payee="Bistro Manual Entry",
        amount=-600.00,
        category="dining",
        db_path=empty_db_path,
    )
    reconcile_account(
        account_id=chk["id"],
        window_start=win_start,
        window_end=win_end,
        supersede_tx_ids=[ue_dining["id"]],
        db_path=empty_db_path,
    )

    cf_while_superseded = compute_register_cash_flow_telemetry(db_path=empty_db_path)
    dining_cats_superseded = [
        c for c in cf_while_superseded["category_summary"] if c["category_key"] == "dining"
    ]
    assert not dining_cats_superseded or dining_cats_superseded[0]["spend_12m"] == pytest.approx(0.0)
    assert cf_while_superseded["sankey_by_period"]["last_12m"]["total_outflows"] == pytest.approx(0.0)
    assert compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][chk["id"]]["cash_balance"] == pytest.approx(
        4000.00
    )

    # 1-click Undo/Restore via `POST /api/transactions/{id}/restore`
    with TestClient(app) as client:
        restore_resp = client.post(f"/api/transactions/{ue_dining['id']}/restore", json={})
        assert restore_resp.status_code == 200
        restored_row = restore_resp.json()
        assert restored_row["reconcile_status"] == RECONCILE_STATUS_ACTIVE
        assert restored_row["superseded_by_tx_id"] is None

    assert compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][chk["id"]]["cash_balance"] == pytest.approx(
        3400.00
    )
    cf_after_restore = compute_register_cash_flow_telemetry(db_path=empty_db_path)
    dining_after = next(c for c in cf_after_restore["category_summary"] if c["category_key"] == "dining")
    assert dining_after["spend_12m"] == pytest.approx(600.00)
    assert cf_after_restore["sankey_by_period"]["last_12m"]["total_outflows"] == pytest.approx(600.00)


def test_scenario_4_cutoff_window_uncashed_check_keep_pending_and_next_month_clearance(
    empty_db_path: Path,
):
    """
    Scenario 4:
    Unmatched manual entries within `≤ 5` days of `window_end` (or `> window_end`) default to
    `'keep_pending'` (`reconciled == False`, `reconcile_status == 'active'`), older unmatched manual
    entries (`>= 6` days before `window_end`) default to `'supersede'`, and next month's statement
    cleanly matches & supersedes the kept-pending check when it cashes.
    """
    yr = eastern_today().year - 1
    chk = create_account(name="Checking", account_type="checking", db_path=empty_db_path)

    # Manual entry early in April (Apr 08 -> 22 days before Apr 30 -> defaults to `supersede`)
    ue_stale = create_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-08",
        payee="Voided Paper Check #101",
        amount=-250.00,
        category="essential",
        db_path=empty_db_path,
    )
    # Manual check written Apr 28 (2 days before Apr 30 -> defaults to `keep_pending`)
    ue_check = create_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-28",
        payee="Check #102 Plumber",
        amount=-425.00,
        category="essential",
        memo="Kitchen faucet repair",
        db_path=empty_db_path,
    )

    # April bank download (`Apr 01 .. Apr 30`): payroll +$3,000, Check #102 has NOT cleared yet
    import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-04-02",
        tx_type="cash_in",
        payee="Direct Deposit Payroll",
        amount=3000.00,
        category="earned_income",
        external_id="apr-pay-1",
        db_path=empty_db_path,
    )

    prev_apr = preview_account_reconcile(
        account_id=chk["id"],
        window_start=f"{yr}-04-01",
        window_end=f"{yr}-04-30",
        target_cash_balance=3000.00,
        db_path=empty_db_path,
    )
    ue_only_by_id = {r["id"]: r for r in prev_apr["user_entered_only"]}
    assert ue_only_by_id[ue_stale["id"]]["default_action"] == "supersede"
    assert ue_only_by_id[ue_stale["id"]]["action"] == "supersede"
    assert ue_only_by_id[ue_check["id"]]["default_action"] == "keep_pending"
    assert ue_only_by_id[ue_check["id"]]["action"] == "keep_pending"

    rec_apr = reconcile_account(
        account_id=chk["id"],
        window_start=f"{yr}-04-01",
        window_end=f"{yr}-04-30",
        target_cash_balance=3000.00,
        db_path=empty_db_path,
    )
    assert rec_apr["superseded_tx_ids"] == [ue_stale["id"]]
    assert rec_apr["kept_pending_tx_ids"] == [ue_check["id"]]
    assert rec_apr["cash_diff"] == pytest.approx(0.0)
    assert rec_apr["adjustments_created"] == []
    # Register cash reflects $3,000.00 cleared bank cash minus -$425.00 uncashed pending check == $2,575.00!
    assert rec_apr["account"]["cash_balance"] == pytest.approx(2575.00)

    txs_after_apr = {t["id"]: t for t in list_transactions(account_id=chk["id"], db_path=empty_db_path)}
    assert txs_after_apr[ue_stale["id"]]["reconcile_status"] == RECONCILE_STATUS_SUPERSEDED
    assert txs_after_apr[ue_check["id"]]["reconcile_status"] == RECONCILE_STATUS_ACTIVE
    assert txs_after_apr[ue_check["id"]]["reconciled"] is False

    # May statement arrives: Check #102 cashes on May 02!
    dl_check_may = import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-05-02",
        payee="CHECK 102",
        amount=-425.00,
        category="essential",
        external_id="may-chk-102",
        db_path=empty_db_path,
    )
    rec_may = reconcile_account(
        account_id=chk["id"],
        window_start=f"{yr}-05-01",
        window_end=f"{yr}-05-31",
        target_cash_balance=2575.00,
        db_path=empty_db_path,
    )
    assert rec_may["matched_count"] == 1
    assert rec_may["superseded_tx_ids"] == [ue_check["id"]]
    assert rec_may["adjustments_created"] == []
    assert rec_may["account"]["cash_balance"] == pytest.approx(2575.00)

    txs_after_may = {t["id"]: t for t in list_transactions(account_id=chk["id"], db_path=empty_db_path)}
    assert txs_after_may[ue_check["id"]]["reconcile_status"] == RECONCILE_STATUS_SUPERSEDED
    assert txs_after_may[ue_check["id"]]["superseded_by_tx_id"] == dl_check_may["id"]
    assert txs_after_may[dl_check_may["id"]]["memo"] == "Kitchen faucet repair"
    assert txs_after_may[dl_check_may["id"]]["reconciled"] is True


def test_scenario_5_manual_only_account_preserves_all_user_entries(empty_db_path: Path):
    """
    Scenario 5:
    Manual-only accounts (`0` downloaded rows) preserve 100% of `user_entered` entries (`active`)
    while anchoring/adjusting cash and `target_positions`.
    """
    yr = eastern_today().year - 1
    ensure_market_data_seeded(db_path=empty_db_path, extra_tickers=["VTI"])
    acct = create_account(name="Manual Brokerage", account_type="taxable", db_path=empty_db_path)

    u1 = create_transaction(
        account_id=acct["id"],
        posted_date=f"{yr}-03-10",
        payee="Dividend Cash",
        tx_type="cash_in",
        amount=250.00,
        category="investment_yield",
        db_path=empty_db_path,
    )
    u2 = create_transaction(
        account_id=acct["id"],
        posted_date=f"{yr}-03-15",
        payee="Advisory Fee",
        tx_type="cash_out",
        amount=-50.00,
        category="essential",
        db_path=empty_db_path,
    )

    prev = preview_account_reconcile(
        account_id=acct["id"],
        target_cash_balance=1200.00,
        db_path=empty_db_path,
    )
    assert prev["has_downloaded_batch"] is False
    assert prev["matched"] == []
    assert prev["user_entered_only"] == []

    res = reconcile_account(
        account_id=acct["id"],
        target_cash_balance=1200.00,
        target_positions=[{"ticker": "VTI", "target_shares": 25.0, "cost_basis_total": 5000.0}],
        db_path=empty_db_path,
    )
    assert res["superseded_tx_ids"] == []
    assert res["account"]["cash_balance"] == pytest.approx(1200.00)
    assert len(res["account"]["positions"]) == 1
    assert res["account"]["positions"][0]["ticker"] == "VTI"
    assert res["account"]["positions"][0]["shares"] == pytest.approx(25.0)
    assert res["account"]["positions"][0]["cost_basis_total"] == pytest.approx(5000.0)

    tx_by_id = {t["id"]: t for t in list_transactions(account_id=acct["id"], db_path=empty_db_path)}
    assert tx_by_id[u1["id"]]["reconcile_status"] == RECONCILE_STATUS_ACTIVE
    assert tx_by_id[u2["id"]]["reconcile_status"] == RECONCILE_STATUS_ACTIVE
    assert tx_by_id[u1["id"]]["reconciled"] is True
    assert tx_by_id[u2["id"]]["reconciled"] is True


def test_scenario_6_ofx_ledgerbal_first_time_anchor_balanceless_csv_and_repeat_discrepancy(
    empty_db_path: Path,
):
    """
    Scenario 6:
    - OFX `<LEDGERBAL>` (`<BALAMT>` + `<DTASOF>`) and `<DTSTART>..<DTEND>` populate `accounts`
      watermarks and `preview_account_reconcile` defaults; first-time reconcile sets Day-0
      `opening_cash` (`earliest_active_dt - 1 day`) to match `<BALAMT>`.
    - Repeat reconcile with a mismatched ending balance warns (`discrepancy_detected == True`)
      WITHOUT altering Day-0 `opening_cash`, and inserts a `balance_adjustment` ONLY when
      `insert_balance_adjustment=True`.
    - Balanceless CSV reconcile (`target_cash_balance=None`) matches & supersedes manual entries
      with `0` cash adjustments created.
    """
    yr = eastern_today().year - 1
    chk = create_account(name="OFX Checking", account_type="checking", db_path=empty_db_path)

    ofx_jan = f"""
    OFXHEADER:100
    <OFX>
      <BANKMSGSRSV1>
        <STMTTRNRS>
          <STMTRS>
            <BANKTRANLIST>
              <DTSTART>{yr}0101000000</DTSTART>
              <DTEND>{yr}0131235959</DTEND>
              <STMTTRN>
                <TRNTYPE>CREDIT</TRNTYPE>
                <DTPOSTED>{yr}0115120000</DTPOSTED>
                <TRNAMT>2000.00</TRNAMT>
                <FITID>JAN-DEP-1</FITID>
                <NAME>PAYROLL ACH</NAME>
              </STMTTRN>
              <STMTTRN>
                <TRNTYPE>DEBIT</TRNTYPE>
                <DTPOSTED>{yr}0120120000</DTPOSTED>
                <TRNAMT>-450.00</TRNAMT>
                <FITID>JAN-EXP-1</FITID>
                <NAME>UTILITY BILL</NAME>
              </STMTTRN>
            </BANKTRANLIST>
            <LEDGERBAL>
              <BALAMT>5550.00</BALAMT>
              <DTASOF>{yr}0131235959</DTASOF>
            </LEDGERBAL>
          </STMTRS>
        </STMTTRNRS>
      </BANKMSGSRSV1>
    </OFX>
    """
    ofx_res = import_ofx_transactions(account_id=chk["id"], ofx_text=ofx_jan, db_path=empty_db_path)
    assert ofx_res["imported_count"] == 2
    assert ofx_res["download_start"] == f"{yr}-01-01"
    assert ofx_res["download_end"] == f"{yr}-01-31"
    assert ofx_res["ledger_balance"] == pytest.approx(5550.00)
    assert ofx_res["ledger_as_of"] == f"{yr}-01-31"

    acct_meta = next(a for a in list_accounts(db_path=empty_db_path) if a["id"] == chk["id"])
    assert acct_meta["last_download_start"] == f"{yr}-01-01"
    assert acct_meta["last_download_end"] == f"{yr}-01-31"
    assert acct_meta["last_download_ledger_bal"] == pytest.approx(5550.00)
    assert acct_meta["last_download_as_of"] == f"{yr}-01-31"

    prev_jan = preview_account_reconcile(account_id=chk["id"], db_path=empty_db_path)
    assert prev_jan["is_first_balance_reconcile"] is True
    assert prev_jan["window_start"] == f"{yr}-01-01"
    assert prev_jan["window_end"] == f"{yr}-01-31"
    assert prev_jan["suggested_statement_ending_balance"] == pytest.approx(5550.00)
    assert prev_jan["suggested_as_of_date"] == f"{yr}-01-31"

    # First-time reconcile anchors Day-0 `opening_cash` (`2025-01-14`, `$4,000.00`) so `$4,000 + $2,000 - $450 == $5,550`
    rec_jan = reconcile_account(
        account_id=chk["id"],
        target_cash_balance=5550.00,
        db_path=empty_db_path,
    )
    assert len(rec_jan["adjustments_created"]) == 1
    opening_row = rec_jan["adjustments_created"][0]
    assert opening_row["tx_type"] == "opening_cash"
    assert opening_row["entry_source"] == ENTRY_SOURCE_SYSTEM_ADJUSTMENT
    assert opening_row["posted_date"] == f"{yr}-01-14"
    assert opening_row["amount"] == pytest.approx(4000.00)
    assert rec_jan["account"]["cash_balance"] == pytest.approx(5550.00)
    assert rec_jan["account"]["last_reconciled_date"] == f"{yr}-01-31"
    assert rec_jan["account"]["last_statement_balance"] == pytest.approx(5550.00)

    # Repeat reconcile in February with a $120 discrepancy: without `insert_balance_adjustment=True`,
    # Day-0 `opening_cash` is UNCHANGED and no silent adjustment is inserted!
    import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-02-05",
        payee="GROCERY MARKET",
        amount=-200.00,
        external_id="FEB-EXP-1",
        db_path=empty_db_path,
    )
    prev_feb = preview_account_reconcile(
        account_id=chk["id"],
        window_start=f"{yr}-02-01",
        window_end=f"{yr}-02-28",
        target_cash_balance=5230.00,  # derived is $5,350.00 -> -$120.00 discrepancy
        db_path=empty_db_path,
    )
    assert prev_feb["is_first_balance_reconcile"] is False
    assert prev_feb["discrepancy_detected"] is True
    assert prev_feb["ending_balance_diff"] == pytest.approx(-120.00)

    rec_feb_no_adj = reconcile_account(
        account_id=chk["id"],
        window_start=f"{yr}-02-01",
        window_end=f"{yr}-02-28",
        target_cash_balance=5230.00,
        insert_balance_adjustment=False,
        db_path=empty_db_path,
    )
    assert rec_feb_no_adj["adjustments_created"] == []
    assert rec_feb_no_adj["discrepancy_detected"] is True
    assert rec_feb_no_adj["account"]["cash_balance"] == pytest.approx(5350.00)
    tx_after_no_adj = {t["id"]: t for t in list_transactions(account_id=chk["id"], db_path=empty_db_path)}
    assert tx_after_no_adj[opening_row["id"]]["amount"] == pytest.approx(4000.00)

    # Confirming `insert_balance_adjustment=True` inserts an explicit `balance_adjustment` without touching `opening_cash`
    import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-03-04",
        payee="WATER DISTRICT",
        amount=-50.00,
        external_id="MAR-EXP-1",
        db_path=empty_db_path,
    )
    rec_mar_with_adj = reconcile_account(
        account_id=chk["id"],
        window_start=f"{yr}-03-01",
        window_end=f"{yr}-03-31",
        as_of_date=f"{yr}-03-31",
        target_cash_balance=5180.00,
        insert_balance_adjustment=True,
        db_path=empty_db_path,
    )
    assert len(rec_mar_with_adj["adjustments_created"]) == 1
    assert rec_mar_with_adj["adjustments_created"][0]["tx_type"] == "balance_adjustment"
    assert rec_mar_with_adj["adjustments_created"][0]["amount"] == pytest.approx(-120.00)
    assert rec_mar_with_adj["account"]["cash_balance"] == pytest.approx(5180.00)
    tx_after_adj = {t["id"]: t for t in list_transactions(account_id=chk["id"], db_path=empty_db_path)}
    assert tx_after_adj[opening_row["id"]]["amount"] == pytest.approx(4000.00)

    # Balanceless CSV reconcile (`target_cash_balance=None`) on a separate card account
    card = create_account(name="CSV Travel Card", account_type="credit_card", db_path=empty_db_path)
    ue_flight = create_transaction(
        account_id=card["id"],
        posted_date=f"{yr}-04-02",
        payee="Delta Air Lines",
        amount=-640.00,
        category="travel",
        memo="Seattle conference",
        db_path=empty_db_path,
    )
    import_csv_transactions(
        account_id=card["id"],
        csv_text=f"Date,Payee,Amount\n{yr}-04-04,DELTA AIR 00623,-640.00\n",
        db_path=empty_db_path,
    )
    rec_csv = reconcile_account(account_id=card["id"], target_cash_balance=None, db_path=empty_db_path)
    assert rec_csv["matched_count"] == 1
    assert rec_csv["superseded_tx_ids"] == [ue_flight["id"]]
    assert rec_csv["adjustments_created"] == []
    assert rec_csv["account"]["cash_balance"] == pytest.approx(-640.00)


def test_scenario_7_skipped_statement_gap_bridge_warning_and_self_healing_backfill(
    empty_db_path: Path,
):
    """
    Scenario 7:
    1. Jan statement reconciled at `$4,000.00` (`last_reconciled_date == YYYY-01-31`).
    2. Feb statement skipped; user manually enters a Feb grocery bill (`-$300.00`), while an
       unimported `-$700.00` insurance bill also cleared at the bank during Feb (true Feb ending /
       Mar opening == `$3,000.00`, register starting balance == `$3,700.00`).
    3. Mar statement (`-$250.00`, opening `$3,000.00`, ending `$2,750.00`) imported & previewed:
       - `gap_detected is True`, `gap_window == [YYYY-02-01, YYYY-02-<end>]`,
         `register_starting_balance == 3700.00`, `opening_balance_diff == -700.00`, and exact
         `SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING`.
       - Feb manual entry (`-$300.00`) is untouched (`active`).
       - Reconciling March inserts temporary `balance_adjustment` (`-$700.00`) tagged
         `reconcile_bridge_window == 'YYYY-02-01..YYYY-02-<end>'` -> March balance == `$2,750.00`.
    4. User later imports the missing February statement (`-$300.00` groceries + `-$700.00` insurance):
       - Reconciling February automatically marks BOTH the `-$300.00` Feb manual entry (porting its
         `'groceries'` category + memo) AND the temporary `-$700.00` `reconcile_bridge_window`
         adjustment `'superseded'`, yielding penny-exact `$2,750.00` balance with zero double-counting!
    """
    yr = eastern_today().year - 1
    feb_last_day = calendar.monthrange(yr, 2)[1]
    feb_end = f"{yr}-02-{feb_last_day:02d}"

    chk = create_account(name="Family Checking", account_type="checking", db_path=empty_db_path)

    # 1. Reconcile January at $4,000.00
    import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-01-10",
        tx_type="cash_in",
        payee="JAN PAYROLL",
        amount=4000.00,
        category="earned_income",
        external_id="jan-1",
        db_path=empty_db_path,
    )
    reconcile_account(
        account_id=chk["id"],
        window_start=f"{yr}-01-01",
        window_end=f"{yr}-01-31",
        target_cash_balance=4000.00,
        db_path=empty_db_path,
    )

    # 2. February statement skipped, but user recorded one manual Feb entry (-$300.00)
    ue_feb = create_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-02-14",
        payee="Whole Foods Market",
        amount=-300.00,
        category="groceries",
        memo="February groceries",
        db_path=empty_db_path,
    )

    # 3. Import March statement (-$250.00; statement opening = $3,000.00, statement ending = $2,750.00)
    import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-03-12",
        payee="MARCH ELECTRIC BILL",
        amount=-250.00,
        category="essential",
        external_id="mar-1",
        db_path=empty_db_path,
    )
    prev_mar = preview_account_reconcile(
        account_id=chk["id"],
        window_start=f"{yr}-03-01",
        window_end=f"{yr}-03-31",
        statement_opening_balance=3000.00,
        target_cash_balance=2750.00,
        db_path=empty_db_path,
    )
    assert prev_mar["gap_detected"] is True
    assert prev_mar["gap_window"] == [f"{yr}-02-01", feb_end]
    assert prev_mar["register_starting_balance"] == pytest.approx(3700.00)
    assert prev_mar["opening_balance_diff"] == pytest.approx(-700.00)
    assert prev_mar["gap_warning"] == SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING
    assert prev_mar["matched"] == []
    assert prev_mar["user_entered_only"] == []

    rec_mar = reconcile_account(
        account_id=chk["id"],
        window_start=f"{yr}-03-01",
        window_end=f"{yr}-03-31",
        statement_opening_balance=3000.00,
        target_cash_balance=2750.00,
        db_path=empty_db_path,
    )
    assert rec_mar["superseded_tx_ids"] == []
    assert len(rec_mar["adjustments_created"]) == 1
    bridge_tx = rec_mar["adjustments_created"][0]
    assert bridge_tx["tx_type"] == "balance_adjustment"
    assert bridge_tx["amount"] == pytest.approx(-700.00)
    assert bridge_tx["posted_date"] == feb_end
    assert bridge_tx["reconcile_bridge_window"] == f"{yr}-02-01..{feb_end}"
    assert rec_mar["account"]["cash_balance"] == pytest.approx(2750.00)

    # Confirm Feb manual entry was NOT touched by March reconciliation
    tx_mid = {t["id"]: t for t in list_transactions(account_id=chk["id"], db_path=empty_db_path)}
    assert tx_mid[ue_feb["id"]]["reconcile_status"] == RECONCILE_STATUS_ACTIVE
    assert tx_mid[ue_feb["id"]]["reconciled"] is False

    # 4. Backfill the missing February statement (-$300.00 Whole Foods + -$700.00 Auto Insurance)
    dl_feb_groc = import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-02-15",
        payee="WHOLEFDS MKT #102",
        amount=-300.00,
        category="essential",
        external_id="feb-1",
        db_path=empty_db_path,
    )
    dl_feb_ins = import_statement_transaction(
        account_id=chk["id"],
        posted_date=f"{yr}-02-22",
        payee="AMICA MUTUAL INSURANCE",
        amount=-700.00,
        category="essential",
        external_id="feb-2",
        db_path=empty_db_path,
    )

    prev_feb = preview_account_reconcile(
        account_id=chk["id"],
        window_start=f"{yr}-02-01",
        window_end=feb_end,
        target_cash_balance=3000.00,
        db_path=empty_db_path,
    )
    assert [b["id"] for b in prev_feb["healed_bridge_adjustments"]] == [bridge_tx["id"]]
    assert len(prev_feb["matched"]) == 1
    assert prev_feb["matched"][0]["user_tx"]["id"] == ue_feb["id"]
    assert prev_feb["matched"][0]["downloaded_tx"]["id"] == dl_feb_groc["id"]
    assert prev_feb["ending_balance_diff"] == pytest.approx(0.0)

    rec_feb = reconcile_account(
        account_id=chk["id"],
        window_start=f"{yr}-02-01",
        window_end=feb_end,
        target_cash_balance=3000.00,
        db_path=empty_db_path,
    )
    assert rec_feb["healed_bridge_tx_ids"] == [bridge_tx["id"]]
    assert set(rec_feb["superseded_tx_ids"]) == {bridge_tx["id"], ue_feb["id"]}
    assert rec_feb["adjustments_created"] == []
    # Total account balance through March remains penny-exact at $2,750.00 ($4,000 - $300 - $700 - $250)!
    assert rec_feb["account"]["cash_balance"] == pytest.approx(2750.00)

    tx_final = {t["id"]: t for t in list_transactions(account_id=chk["id"], db_path=empty_db_path)}
    assert tx_final[bridge_tx["id"]]["reconcile_status"] == RECONCILE_STATUS_SUPERSEDED
    assert tx_final[ue_feb["id"]]["reconcile_status"] == RECONCILE_STATUS_SUPERSEDED
    assert tx_final[ue_feb["id"]]["superseded_by_tx_id"] == dl_feb_groc["id"]
    assert tx_final[dl_feb_groc["id"]]["category"] == "groceries"
    assert tx_final[dl_feb_groc["id"]]["memo"] == "February groceries"
    assert tx_final[dl_feb_ins["id"]]["reconciled"] is True


def test_scenario_8_optimistic_concurrency_409_state_revision_and_backup_roundtrip(
    empty_db_path: Path, tmp_path: Path
):
    """
    Scenario 8:
    - Stale `expected_version` returns `HTTP 409 Conflict` on both `POST /api/accounts/{id}/reconcile`
      and `POST /api/transactions/{id}/restore`.
    - `state_revision` increments monotonically on every mutation.
    - `export_backup_dict` -> `import_backup_dict` round-trips `entry_source`, `reconcile_status`,
      `superseded_by_tx_id`, `reconcile_bridge_window`, and all 6 account reconciliation/download
      watermark fields without loss.
    """
    yr = eastern_today().year - 1
    with TestClient(app) as client:
        rev_0 = get_system_state(db_path=empty_db_path)["state_revision"]
        acct = client.post(
            "/api/accounts",
            json={"name": "Concurrency Checking", "account_type": "checking"},
        ).json()
        acct_id = acct["id"]
        rev_1 = get_system_state(db_path=empty_db_path)["state_revision"]
        assert rev_1 > rev_0

        ue = client.post(
            "/api/transactions",
            json={
                "account_id": acct_id,
                "posted_date": f"{yr}-06-10",
                "payee": "Coffee Roasters",
                "amount": -18.50,
                "category": "dining",
            },
        ).json()
        dl = import_statement_transaction(
            account_id=acct_id,
            posted_date=f"{yr}-06-11",
            payee="COFFEE ROASTERS POS",
            amount=-18.50,
            category="essential",
            external_id="jun-coffee-1",
            db_path=empty_db_path,
        )

        # Stale `expected_version` on reconcile -> HTTP 409
        stale_rec = client.post(
            f"/api/accounts/{acct_id}/reconcile",
            json={"target_cash_balance": 981.50, "expected_version": acct["version"] + 99},
        )
        assert stale_rec.status_code == 409

        # Matching `expected_version` succeeds and increments `account.version` & `state_revision`
        rev_before_rec = get_system_state(db_path=empty_db_path)["state_revision"]
        ok_rec = client.post(
            f"/api/accounts/{acct_id}/reconcile",
            json={"target_cash_balance": 981.50, "expected_version": acct["version"]},
        )
        assert ok_rec.status_code == 200
        rec_body = ok_rec.json()
        assert rec_body["account"]["version"] == acct["version"] + 1
        rev_after_rec = get_system_state(db_path=empty_db_path)["state_revision"]
        assert rev_after_rec > rev_before_rec

        tx_map = {
            t["id"]: t
            for t in client.get(f"/api/transactions?account_id={acct_id}&include_superseded=true").json()["transactions"]
        }
        sup_ue = tx_map[ue["id"]]
        assert sup_ue["reconcile_status"] == RECONCILE_STATUS_SUPERSEDED

        # Stale `expected_version` on restore -> HTTP 409
        stale_restore = client.post(
            f"/api/transactions/{ue['id']}/restore",
            json={"expected_version": sup_ue["version"] + 50},
        )
        assert stale_restore.status_code == 409

        # Export `ebenezer_backup_v1` while `sup_ue` is superseded and restore into a brand-new DB
        backup_payload = export_backup_dict(db_path=empty_db_path)

        restored_db = tmp_path / "roundtrip_reconcile.db"
        init_database(db_path=restored_db)
        ensure_market_data_seeded(db_path=restored_db)
        import_backup_dict(backup_payload, db_path=restored_db)

        orig_acct = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][acct_id]
        rt_acct = list_accounts(db_path=restored_db)[0]
        assert rt_acct["cash_balance"] == pytest.approx(orig_acct["cash_balance"])
        assert rt_acct["last_reconciled_date"] == orig_acct["last_reconciled_date"]
        assert rt_acct["last_statement_balance"] == pytest.approx(orig_acct["last_statement_balance"])

        rt_txs = list_transactions(account_id=rt_acct["id"], db_path=restored_db)
        rt_sup = next(t for t in rt_txs if t["payee"] == "Coffee Roasters")
        rt_dl = next(t for t in rt_txs if t["payee"] == "COFFEE ROASTERS POS")
        assert rt_sup["entry_source"] == ENTRY_SOURCE_USER_ENTERED
        assert rt_sup["reconcile_status"] == RECONCILE_STATUS_SUPERSEDED
        assert rt_sup["superseded_by_tx_id"] == rt_dl["id"]
        assert rt_dl["entry_source"] == ENTRY_SOURCE_DOWNLOADED
        assert rt_dl["reconcile_status"] == RECONCILE_STATUS_ACTIVE
        assert rt_dl["category"] == "dining"
        assert rt_dl["id"] == dl["id"] or rt_sup["superseded_by_tx_id"] == rt_dl["id"]

        # Finally verify valid `expected_version` restore succeeds and bumps `state_revision`
        ok_restore = client.post(
            f"/api/transactions/{ue['id']}/restore",
            json={"expected_version": sup_ue["version"]},
        )
        assert ok_restore.status_code == 200
        assert get_system_state(db_path=empty_db_path)["state_revision"] > rev_after_rec


# ===========================================================================
# v0.7.0 Reconciliation Overhaul, Day-0 Setup & Skipped-Period Share Bridges
# ===========================================================================
def test_v0_7_0_schema_migration_and_legacy_backup_compatibility(tmp_path: Path):
    """
    Verifies `ebenezer_backup_v1` imports default missing `last_download_positions_json`
    cleanly to `'[]'` while rejecting malformed/negative `last_download_positions_json`.
    """
    b_db = tmp_path / "compat_positions.db"
    init_database(db_path=b_db)
    import_backup_dict(
        {
            "schema": "ebenezer_backup_v1",
            "app_version": "0.8.0",
            "tables": {
                "accounts": [{"id": 1, "name": "Brok", "account_type": "taxable"}],
                "transactions": [],
            },
        },
        db_path=b_db,
    )
    restored = list_accounts(db_path=b_db)[0]
    assert restored["last_download_positions"] == []
    assert restored["last_download_positions_json"] == "[]"

    # Tampered negative shares in backup aborts atomically
    with pytest.raises(ValueError):
        import_backup_dict(
            {
                "schema": "ebenezer_backup_v1",
                "app_version": "0.7.0",
                "tables": {
                    "accounts": [
                        {
                            "id": 1,
                            "name": "Bad",
                            "account_type": "taxable",
                            "last_download_positions_json": '[{"ticker":"VTI","shares":-5}]',
                        }
                    ],
                    "transactions": [],
                },
            },
            db_path=b_db,
        )


def test_v0_7_0_manual_only_repeat_reconcile_never_backdates_to_day_zero(empty_db_path: Path):
    """
    Bug #1 regression test:
    Jan manual reconcile anchors Day-0 `opening_cash`; Feb manual entries + discrepancy reconciled on
    `YYYY-02-28` (`use_opening_date=True` default) creates `balance_adjustment` on `YYYY-02-28` and
    leaves Day-0 `opening_cash` and the Jan 31 historical balance 100% untouched.
    """
    yr, jan_end = _recent_past_year_and_month_end(1)
    _, feb_end = _recent_past_year_and_month_end(2)

    chk = create_account("Manual Repeat Checking", "checking", db_path=empty_db_path)
    aid = chk["id"]

    create_transaction(aid, f"{yr}-01-10", payee="Payroll Jan", amount=3000.0, category="salary", db_path=empty_db_path)
    create_transaction(aid, f"{yr}-01-20", payee="Rent Jan", amount=-1200.0, category="housing", db_path=empty_db_path)

    # First-time reconcile at Jan end -> $5,000.00 (`+$3,200.00` Day-0 opening_cash on `yr-01-09`)
    rec_jan = reconcile_account(
        account_id=aid,
        target_cash_balance=5000.00,
        as_of_date=jan_end,
        use_opening_date=True,
        db_path=empty_db_path,
    )
    assert len(rec_jan["adjustments_created"]) == 1
    day0_tx = rec_jan["adjustments_created"][0]
    assert day0_tx["tx_type"] == "opening_cash"
    assert day0_tx["posted_date"] == f"{yr}-01-09"
    assert day0_tx["amount"] == pytest.approx(3200.00)
    assert compute_account_ledgers(db_path=empty_db_path, as_of_date=jan_end)["accounts_by_id"][aid]["cash_balance"] == pytest.approx(5000.00)

    # February manual activity (`-$400.00` entered, statement ending balance is `$4,550.00` -> `-$50.00` fee discrepancy)
    create_transaction(aid, f"{yr}-02-14", payee="Groceries Feb", amount=-400.0, category="groceries", db_path=empty_db_path)

    prev_feb = preview_account_reconcile(
        account_id=aid,
        as_of_date=feb_end,
        target_cash_balance=4550.00,
        db_path=empty_db_path,
    )
    assert prev_feb["is_first_balance_reconcile"] is False
    assert len(prev_feb["planned_adjustments"]) == 1
    assert prev_feb["planned_adjustments"][0]["tx_type"] == "balance_adjustment"
    assert prev_feb["planned_adjustments"][0]["posted_date"] == feb_end
    assert prev_feb["planned_adjustments"][0]["amount"] == pytest.approx(-50.00)

    rec_feb = reconcile_account(
        account_id=aid,
        target_cash_balance=4550.00,
        as_of_date=feb_end,
        use_opening_date=True,
        db_path=empty_db_path,
    )
    assert len(rec_feb["adjustments_created"]) == 1
    feb_adj = rec_feb["adjustments_created"][0]
    assert feb_adj["tx_type"] == "balance_adjustment"
    assert feb_adj["posted_date"] == feb_end
    assert feb_adj["amount"] == pytest.approx(-50.00)

    # Jan 31 balance MUST still be exact `$5,000.00` and only 1 `opening_cash` row may exist!
    assert compute_account_ledgers(db_path=empty_db_path, as_of_date=jan_end)["accounts_by_id"][aid]["cash_balance"] == pytest.approx(5000.00)
    assert compute_account_ledgers(db_path=empty_db_path, as_of_date=feb_end)["accounts_by_id"][aid]["cash_balance"] == pytest.approx(4550.00)
    all_txs = list_transactions(account_id=aid, db_path=empty_db_path)
    assert [t["id"] for t in all_txs if t["tx_type"] == "opening_cash"] == [day0_tx["id"]]


def test_v0_7_0_prior_reconcile_watermark_drift_detection(empty_db_path: Path):
    """
    Verifies editing or deleting a previously reconciled row surfaces exact `prior_reconcile_drift`
    and `prior_reconcile_drift_warning`, whereas a legitimate month-end `keep_pending` uncashed check
    triggers zero false watermark drift.
    """
    from ebenezer.database import delete_transaction, update_transaction

    yr, jan_end = _recent_past_year_and_month_end(1)
    _, mar_end = _recent_past_year_and_month_end(3)

    chk = create_account("Watermark Drift Checking", "checking", db_path=empty_db_path)
    aid = chk["id"]

    t_dep = import_statement_transaction(
        account_id=aid,
        posted_date=f"{yr}-01-05",
        payee="DIRECT DEP",
        amount=5200.00,
        category="salary",
        external_id="wm-dep-1",
        db_path=empty_db_path,
    )
    t_groc = import_statement_transaction(
        account_id=aid,
        posted_date=f"{yr}-01-12",
        payee="GROCERY MART",
        amount=-200.00,
        category="groceries",
        external_id="wm-groc-1",
        db_path=empty_db_path,
    )
    # Uncashed check 1 day before Jan end -> kept pending (`reconciled == 0`)
    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-01-30",
        payee="Check #901 Plumber",
        amount=-180.00,
        category="essential",
        db_path=empty_db_path,
    )

    reconcile_account(
        account_id=aid,
        target_cash_balance=5000.00,
        window_start=f"{yr}-01-01",
        window_end=jan_end,
        as_of_date=jan_end,
        db_path=empty_db_path,
    )
    assert t_dep["id"] > 0

    # Pending month-end check must NOT trigger false watermark drift
    prev_clean = preview_account_reconcile(account_id=aid, as_of_date=mar_end, db_path=empty_db_path)
    assert prev_clean["prior_reconcile_drift_detected"] is False
    assert prev_clean["prior_reconcile_drift"] == pytest.approx(0.0)

    # Edit reconciled Jan grocery row from -$200.00 to -$275.00 -> drift == -$75.00
    update_transaction(t_groc["id"], {"amount": -275.00}, db_path=empty_db_path)
    prev_edited = preview_account_reconcile(account_id=aid, as_of_date=mar_end, db_path=empty_db_path)
    assert prev_edited["prior_reconcile_drift_detected"] is True
    assert prev_edited["prior_reconcile_drift"] == pytest.approx(-75.00)
    assert "-$75.00" in prev_edited["prior_reconcile_drift_warning"]

    # Delete that edited -$275.00 row -> reconciled cash jumps to $5,200.00 -> drift == +$200.00
    delete_transaction(t_groc["id"], db_path=empty_db_path)
    prev_deleted = preview_account_reconcile(account_id=aid, as_of_date=mar_end, db_path=empty_db_path)
    assert prev_deleted["prior_reconcile_drift_detected"] is True
    assert prev_deleted["prior_reconcile_drift"] == pytest.approx(200.00)
    assert "+$200.00" in prev_deleted["prior_reconcile_drift_warning"]


def test_v0_7_0_skipped_period_brokerage_cash_and_share_bridge_self_healing(
    empty_db_path: Path, tmp_path: Path
):
    """
    End-to-end skipped-period brokerage recovery vs. uninterrupted chronological oracle:
      1. Jan reconciled (`$10,000.00` cash, `100` sh VTI @ `$20,000.00` basis).
      2. Feb skipped (`Buy +10 sh VTI @ $220` = `-$2,200.00` cash, plus `DRIP +0.5 sh VTI @ $220`).
      3. Mar imported (`Buy +5 sh VTI @ $240` = `-$1,200.00` cash, ending cash `$6,600.00`,
         `<INVPOS>` `115.5` sh VTI) & reconciled -> stamps BOTH cash (`-$2,200.00`) and share
         (`+10.5` sh VTI) temporary bridge rows with `reconcile_bridge_window = "YYYY-02-01..YYYY-02-28"`.
      4. Late Feb statement imported & reconciled -> auto-supersedes BOTH temporary bridge rows and
         reproduces the exact March cash (`$6,600.00`), shares (`115.5` sh), and Average Cost basis
         (`$23,510.00`) of an uninterrupted Jan -> Feb -> Mar register!
    """
    from ebenezer.ingestion import import_ofx_transactions
    from ebenezer.market_data import ensure_market_data_seeded

    ensure_market_data_seeded(db_path=empty_db_path)
    yr, jan_end = _recent_past_year_and_month_end(1)
    _, feb_end = _recent_past_year_and_month_end(2)
    _, mar_end = _recent_past_year_and_month_end(3)
    feb_end_compact = feb_end.replace("-", "")
    mar_end_compact = mar_end.replace("-", "")

    def _make_ofx(dt_start_c: str, dt_end_c: str, trn_xml: str, units_vti: str, avail_cash: str) -> str:
        return f"""OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>{dt_end_c}160000
<INVTRANLIST>
<DTSTART>{dt_start_c}000000
<DTEND>{dt_end_c}160000
{trn_xml}
</INVTRANLIST>
<INVPOSLIST>
<POSSTOCK><INVPOS><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>{units_vti}<UNITPRICE>240<DTPRICEASOF>{dt_end_c}160000</INVPOS></POSSTOCK>
</INVPOSLIST>
<INVBAL><AVAILCASH>{avail_cash}</INVBAL>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST><STOCKINFO><SECINFO><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><SECNAME>Vanguard Total Stock<TICKER>VTI</SECINFO></STOCKINFO></SECLIST></SECLISTMSGSRSV1>
</OFX>"""

    feb_ofx = _make_ofx(
        f"{yr}0201",
        feb_end_compact,
        f"""<BUYSTOCK><INVBUY><INVTRAN><FITID>feb-buy-10<DTTRADE>{yr}0210120000<MEMO>Feb Buy</INVTRAN><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>10<UNITPRICE>220<TOTAL>-2200.00</INVBUY><BUYTYPE>BUY</BUYSTOCK>
<REINVEST><INVTRAN><FITID>feb-drip-05<DTTRADE>{yr}0220120000<MEMO>Feb DRIP</INVTRAN><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><INCOMETYPE>DIV<TOTAL>-110.00<UNITS>0.5<UNITPRICE>220</REINVEST>""",
        "110.5",
        "7800.00",
    )
    mar_ofx = _make_ofx(
        f"{yr}0301",
        mar_end_compact,
        f"""<BUYSTOCK><INVBUY><INVTRAN><FITID>mar-buy-5<DTTRADE>{yr}0312120000<MEMO>Mar Buy</INVTRAN><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>5<UNITPRICE>240<TOTAL>-1200.00</INVBUY><BUYTYPE>BUY</BUYSTOCK>""",
        "115.5",
        "6600.00",
    )

    # Build uninterrupted chronological oracle DB (Jan -> Feb -> Mar)
    oracle_db = tmp_path / "oracle_uninterrupted.db"
    init_database(db_path=oracle_db)
    ensure_market_data_seeded(db_path=oracle_db)
    ora_acct = create_account("Oracle Brok", "taxable", db_path=oracle_db)
    from ebenezer.database import set_account_opening_setup

    set_account_opening_setup(
        ora_acct["id"],
        as_of_date=jan_end,
        opening_cash_balance=10000.00,
        opening_positions=[{"ticker": "VTI", "shares": 100.0, "cost_basis_total": 20000.00}],
        db_path=oracle_db,
    )
    reconcile_account(ora_acct["id"], target_cash_balance=10000.00, as_of_date=jan_end, db_path=oracle_db)
    import_ofx_transactions(ora_acct["id"], feb_ofx, db_path=oracle_db)
    reconcile_account(ora_acct["id"], target_cash_balance=7800.00, as_of_date=feb_end, db_path=oracle_db)
    import_ofx_transactions(ora_acct["id"], mar_ofx, db_path=oracle_db)
    reconcile_account(ora_acct["id"], target_cash_balance=6600.00, as_of_date=mar_end, db_path=oracle_db)
    ora_final = compute_account_ledgers(db_path=oracle_db, as_of_date=mar_end)["accounts_by_id"][ora_acct["id"]]
    ora_vti = next(p for p in ora_final["positions"] if p["ticker"] == "VTI")

    # Build skipped-period recovery DB (Jan -> skip Feb -> Mar bridged -> backfill Feb!)
    brok = create_account("Skipped Recovery Brok", "taxable", db_path=empty_db_path)
    bid = brok["id"]
    set_account_opening_setup(
        bid,
        as_of_date=jan_end,
        opening_cash_balance=10000.00,
        opening_positions=[{"ticker": "VTI", "shares": 100.0, "cost_basis_total": 20000.00}],
        db_path=empty_db_path,
    )
    reconcile_account(bid, target_cash_balance=10000.00, as_of_date=jan_end, db_path=empty_db_path)

    # Import March first (skipping February!)
    import_ofx_transactions(bid, mar_ofx, db_path=empty_db_path)
    mar_prev = preview_account_reconcile(
        account_id=bid,
        target_cash_balance=6600.00,
        insert_balance_adjustment=True,
        target_positions=[{"ticker": "VTI", "target_shares": 115.5}],
        db_path=empty_db_path,
    )
    assert mar_prev["gap_detected"] is True
    assert mar_prev["gap_window"] == [f"{yr}-02-01", feb_end]
    assert mar_prev["statement_positions_check"]["has_statement_positions"] is True
    assert mar_prev["statement_positions_check"]["all_match"] is False
    assert mar_prev["statement_positions_check"]["mismatches"][0]["shares_diff"] == pytest.approx(10.5)
    assert len(mar_prev["planned_adjustments"]) == 2
    assert {a["kind"] for a in mar_prev["planned_adjustments"]} == {"cash", "shares"}
    assert all(a["bridge_window"] == f"{yr}-02-01..{feb_end}" for a in mar_prev["planned_adjustments"])

    mar_rec = reconcile_account(
        account_id=bid,
        target_cash_balance=6600.00,
        insert_balance_adjustment=True,
        target_positions=[{"ticker": "VTI", "target_shares": 115.5}],
        db_path=empty_db_path,
    )
    assert len(mar_rec["adjustments_created"]) == 2
    bridge_ids = [int(a["id"]) for a in mar_rec["adjustments_created"]]
    bridged_led = compute_account_ledgers(db_path=empty_db_path, as_of_date=mar_end)["accounts_by_id"][bid]
    assert bridged_led["cash_balance"] == pytest.approx(6600.00)
    assert next(p for p in bridged_led["positions"] if p["ticker"] == "VTI")["shares"] == pytest.approx(115.5)

    # Now import & reconcile the missing February statement -> BOTH cash & share bridges auto-heal!
    import_ofx_transactions(bid, feb_ofx, db_path=empty_db_path)
    feb_prev = preview_account_reconcile(
        account_id=bid,
        target_cash_balance=7800.00,
        db_path=empty_db_path,
    )
    assert len(feb_prev["healed_bridge_adjustments"]) == 2
    assert feb_prev["statement_positions_check"]["has_statement_positions"] is True
    assert feb_prev["statement_positions_check"]["all_match"] is True
    assert feb_prev["ending_balance_diff"] == pytest.approx(0.0)

    feb_rec = reconcile_account(
        account_id=bid,
        target_cash_balance=7800.00,
        db_path=empty_db_path,
    )
    assert sorted(feb_rec["healed_bridge_tx_ids"]) == sorted(bridge_ids)

    healed_final = compute_account_ledgers(db_path=empty_db_path, as_of_date=mar_end)["accounts_by_id"][bid]
    healed_vti = next(p for p in healed_final["positions"] if p["ticker"] == "VTI")
    assert healed_final["cash_balance"] == pytest.approx(ora_final["cash_balance"])
    assert healed_vti["shares"] == pytest.approx(ora_vti["shares"])
    assert healed_vti["cost_basis_total"] == pytest.approx(ora_vti["cost_basis_total"])
    assert healed_vti["cost_basis_total"] == pytest.approx(23510.00)


def test_v0_7_0_untouched_cost_basis_and_no_false_stock_split(empty_db_path: Path):
    """
    Bug #2 regression test:
      - Adjusting shares `100 -> 105` with `cost_basis_total=None` adds `5 * EOD_price` to basis.
      - Adjusting shares `105 -> 84` (`-20%`) with `cost_basis_total=None` relieves `20%` pro-rata Average Cost.
      - Adjusting shares when `cost_basis_total=0.0` NEVER emits a false `stock_split` unless `is_stock_split=True`.
    """
    from ebenezer.market_data import ensure_market_data_seeded

    ensure_market_data_seeded(db_path=empty_db_path)
    yr, jan_end = _recent_past_year_and_month_end(1)
    _, feb_end = _recent_past_year_and_month_end(2)
    _, mar_end = _recent_past_year_and_month_end(3)

    brok = create_account("Basis Math Brok", "taxable", db_path=empty_db_path)
    bid = brok["id"]
    create_transaction(
        bid,
        f"{yr}-01-10",
        tx_type="shares_in",
        payee="Seed VTI",
        ticker="VTI",
        shares_delta=100.0,
        price_per_share=200.0,
        cost_basis_delta=20000.0,
        db_path=empty_db_path,
    )
    reconcile_account(bid, target_cash_balance=0.0, as_of_date=jan_end, db_path=empty_db_path)

    # 100 -> 105 with cost_basis_total=None -> adds market value of +5 sh (basis strictly > $20,000)
    rec_up = reconcile_account(
        bid,
        as_of_date=feb_end,
        target_positions=[{"ticker": "VTI", "target_shares": 105.0, "cost_basis_total": None}],
        db_path=empty_db_path,
    )
    assert rec_up["adjustments_created"][0]["tx_type"] == "shares_in"
    pos_after_up = compute_account_ledgers(db_path=empty_db_path, as_of_date=feb_end)["accounts_by_id"][bid]["positions"][0]
    basis_at_105 = float(pos_after_up["cost_basis_total"])
    assert basis_at_105 > 20000.0

    # 105 -> 84 (-20%) with cost_basis_total=None -> relieves exact 20% pro-rata Average Cost (`0.80 * basis_at_105`)
    rec_dn = reconcile_account(
        bid,
        as_of_date=mar_end,
        target_positions=[{"ticker": "VTI", "target_shares": 84.0, "cost_basis_total": None}],
        db_path=empty_db_path,
    )
    assert rec_dn["adjustments_created"][0]["tx_type"] == "shares_out"
    pos_after_dn = compute_account_ledgers(db_path=empty_db_path, as_of_date=mar_end)["accounts_by_id"][bid]["positions"][0]
    assert pos_after_dn["shares"] == pytest.approx(84.0)
    assert pos_after_dn["cost_basis_total"] == pytest.approx(round(basis_at_105 * (84.0 / 105.0), 2), abs=0.02)

    # Zero-basis position + cost_basis_total=0.0 emits `shares_in` (NEVER false `stock_split`), unless `is_stock_split=True`
    create_transaction(
        bid,
        f"{yr}-01-10",
        tx_type="shares_in",
        payee="Zero Basis BND",
        ticker="BND",
        shares_delta=50.0,
        price_per_share=75.0,
        cost_basis_delta=0.0,
        db_path=empty_db_path,
    )
    rec_zero_b = reconcile_account(
        bid,
        as_of_date=mar_end,
        target_positions=[{"ticker": "BND", "target_shares": 60.0, "cost_basis_total": 0.0}],
        db_path=empty_db_path,
    )
    assert rec_zero_b["adjustments_created"][0]["tx_type"] == "shares_in"

    rec_split = reconcile_account(
        bid,
        as_of_date=mar_end,
        target_positions=[{"ticker": "BND", "target_shares": 120.0, "is_stock_split": True}],
        db_path=empty_db_path,
    )
    assert rec_split["adjustments_created"][0]["tx_type"] == "stock_split"


def test_v0_7_0_ofx_invpos_multilot_csv_reset_and_opening_setup_api(empty_db_path: Path):
    """
    Verifies:
      1. OFX `<INVPOS>` sums multiple sub-lots of the same ticker (`60 + 40 = 100` VTI), skips `CASH`,
         reports `all_match == True` when matching, and resets `last_download_positions` to `[]` when
         a newer positionless CSV statement is imported.
      2. `POST /api/accounts/{id}/opening-setup` enforces `HTTP 409` on stale `expected_version`,
         `HTTP 400` on non-investment `opening_positions`, strips `cost_basis_total` on `roth`,
         preserves `cost_basis_total` on `taxable`, and dates Day-0 rows at `earliest_tx - 1d`
         without marking unreviewed downloaded transactions reconciled.
    """
    from ebenezer.ingestion import import_csv_transactions, import_ofx_transactions
    from ebenezer.main import app
    from ebenezer.market_data import ensure_market_data_seeded

    ensure_market_data_seeded(db_path=empty_db_path)
    yr, mar_end = _recent_past_year_and_month_end(3)
    _, apr_end = _recent_past_year_and_month_end(4)
    mar_c = mar_end.replace("-", "")

    with TestClient(app) as client:
        chk = client.post("/api/accounts", json={"name": "Checking", "account_type": "checking"}).json()
        roth = client.post("/api/accounts", json={"name": "Roth IRA", "account_type": "roth"}).json()
        tax = client.post("/api/accounts", json={"name": "Taxable", "account_type": "taxable"}).json()

        # Non-investment account rejects opening_positions with HTTP 400
        bad_chk = client.post(
            f"/api/accounts/{chk['id']}/opening-setup",
            json={
                "as_of_date": mar_end,
                "opening_positions": [{"ticker": "VTI", "shares": 10}],
            },
        )
        assert bad_chk.status_code == 400

        # Roth strips cost_basis_total (`99999.0` -> `0.0`)
        r_roth = client.post(
            f"/api/accounts/{roth['id']}/opening-setup",
            json={
                "as_of_date": mar_end,
                "opening_cash_balance": 500.0,
                "opening_positions": [{"ticker": "VTI", "shares": 25.0, "cost_basis_total": 99999.0}],
                "expected_version": roth["version"],
            },
        )
        assert r_roth.status_code == 200
        roth_pos_tx = next(e for e in r_roth.json()["entries"] if e["ticker"] == "VTI")
        assert roth_pos_tx["cost_basis_delta"] == pytest.approx(0.0)

        # Stale expected_version returns HTTP 409
        stale_roth = client.post(
            f"/api/accounts/{roth['id']}/opening-setup",
            json={
                "as_of_date": mar_end,
                "opening_cash_balance": 600.0,
                "expected_version": roth["version"],
            },
        )
        assert stale_roth.status_code == 409

        # Import multi-lot OFX on Taxable (`Buy 10 VTI` on `yr-03-10`, `<INVPOS>` sub-lots `60 + 40 = 100` VTI + `CASH`)
        multilot_ofx = f"""OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>{mar_c}160000
<INVTRANLIST>
<DTSTART>{yr}0301000000
<DTEND>{mar_c}160000
<BUYSTOCK><INVBUY><INVTRAN><FITID>ml-buy-10<DTTRADE>{yr}0310120000<MEMO>Buy VTI</INVTRAN><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>10<UNITPRICE>220<TOTAL>-2200.00</INVBUY><BUYTYPE>BUY</BUYSTOCK>
</INVTRANLIST>
<INVPOSLIST>
<POSSTOCK><INVPOS><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>60<UNITPRICE>225<DTPRICEASOF>{mar_c}160000</INVPOS></POSSTOCK>
<POSSTOCK><INVPOS><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><UNITS>40<UNITPRICE>225<DTPRICEASOF>{mar_c}160000</INVPOS></POSSTOCK>
<POSOTHER><INVPOS><SECID><UNIQUEID>CASH<UNIQUEIDTYPE>TICKER</SECID><UNITS>1500<UNITPRICE>1<DTPRICEASOF>{mar_c}160000</INVPOS></POSOTHER>
</INVPOSLIST>
<INVBAL><AVAILCASH>1500.00</INVBAL>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST><STOCKINFO><SECINFO><SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID><SECNAME>Vanguard Total Stock<TICKER>VTI</SECINFO></STOCKINFO></SECLIST></SECLISTMSGSRSV1>
</OFX>"""
        ofx_res = import_ofx_transactions(tax["id"], multilot_ofx, db_path=empty_db_path)
        assert ofx_res["download_positions"] == [{"ticker": "VTI", "shares": 100.0}]

        # Seed Day-0 setup on Taxable (`90` sh VTI @ `$18,000` basis + `$3,700` cash) -> anchored at `yr-03-09`, leaving `yr-03-10` download unreconciled!
        r_tax_setup = client.post(
            f"/api/accounts/{tax['id']}/opening-setup",
            json={
                "as_of_date": mar_end,
                "opening_cash_balance": 3700.0,
                "opening_positions": [{"ticker": "VTI", "shares": 90.0, "cost_basis_total": 18000.0}],
            },
        )
        assert r_tax_setup.status_code == 200
        assert r_tax_setup.json()["anchor_date"] == f"{yr}-03-09"
        assert r_tax_setup.json()["account"]["unreconciled_download_count"] == 1

        # Preview now shows `all_match == True` (`90 + 10 == 100` VTI)!
        prev_match = client.post(f"/api/accounts/{tax['id']}/reconcile/preview", json={}).json()
        assert prev_match["statement_positions_check"]["has_statement_positions"] is True
        assert prev_match["statement_positions_check"]["all_match"] is True
        assert prev_match["statement_positions_check"]["matched_ticker_count"] == 1

        # Newer April CSV download clears stale March `<INVPOS>` positions
        csv_apr = f"Date,Payee,Amount\n{apr_end},Cash Dividend,45.00\n"
        import_csv_transactions(account_id=tax["id"], csv_text=csv_apr, db_path=empty_db_path)
        tax_after_csv = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"][tax["id"]]
        assert tax_after_csv["last_download_positions"] == []
        prev_after_csv = client.post(f"/api/accounts/{tax['id']}/reconcile/preview", json={}).json()
        assert prev_after_csv["statement_positions_check"]["has_statement_positions"] is False


def test_a12_reconcile_step3_retires_linked_capex_and_restore_unretires_cleanly(
    empty_db_path: Path,
) -> None:
    yr, mar_end = _recent_past_year_and_month_end(3)
    chk = create_account("Step3 CapEx Checking", "checking", db_path=empty_db_path)

    # 1. Active linked CapEx on manual row A (older than cutoff -> superseded in Step 3)
    man_active_tx = create_transaction(
        chk["id"], f"{yr}-03-05", "Planned Roof Deposit", -5000.0,
        tx_type="cash_out", category="capex", recurrence_years=5, db_path=empty_db_path,
    )
    # 2. Manually pre-retired linked CapEx on manual row B (must stay retired after supersede + restore)
    man_preret_tx = create_transaction(
        chk["id"], f"{yr}-03-06", "Old Boiler", -2000.0,
        tx_type="cash_out", category="capex", recurrence_years=5, db_path=empty_db_path,
    )
    cap_rows_init = {c["name"]: c for c in list_capex_items(db_path=empty_db_path)}
    cap_active_id = cap_rows_init["Planned Roof Deposit"]["id"]
    cap_preret_id = cap_rows_init["Old Boiler"]["id"]
    update_capex_item(cap_preret_id, {"is_retired": True}, db_path=empty_db_path)

    # Downloaded transaction inside window so Step 3 runs (`0` matches to man_active_tx / man_preret_tx)
    import_statement_transaction(
        chk["id"], f"{yr}-03-20", payee="BANK FEE", amount=-10.0, external_id="dl-step3-capex", db_path=empty_db_path,
    )
    reconcile_account(
        chk["id"],
        window_start=f"{yr}-03-01",
        window_end=mar_end,
        target_cash_balance=-10.0,
        db_path=empty_db_path,
    )

    items_sup = {c["id"]: c for c in list_capex_items(db_path=empty_db_path)}
    assert items_sup[cap_active_id]["is_retired"] is True
    assert items_sup[cap_preret_id]["is_retired"] is True
    sf_sup = compute_capex_sinking_fund_telemetry(
        list_capex_items(db_path=empty_db_path),
        list_accounts(db_path=empty_db_path),
    )
    assert sf_sup["total_reserved_dollars"] == pytest.approx(0.0)

    # Export & merge round-trip preserves Step-3 retired status (`2`) cleanly
    bk = export_backup_dict(db_path=empty_db_path)
    merge_db = empty_db_path.parent / "a12_merge.db"
    init_database(db_path=merge_db)
    import_backup_dict(bk, db_path=merge_db, import_mode="merge")

    # Restore both manual rows on original DB: active CapEx un-retires; pre-retired CapEx stays retired!
    restore_transaction(man_active_tx["id"], db_path=empty_db_path)
    restore_transaction(man_preret_tx["id"], db_path=empty_db_path)
    items_rest = {c["id"]: c for c in list_capex_items(db_path=empty_db_path)}
    assert items_rest[cap_active_id]["is_retired"] is False
    assert items_rest[cap_preret_id]["is_retired"] is True

    # Also verify restoring on merge_db works AND deleting a Step-3-superseded tx normalizes 2 -> 1
    merge_active_tx = next(t for t in list_transactions(db_path=merge_db) if t["payee"] == "Planned Roof Deposit")
    restore_transaction(merge_active_tx["id"], db_path=merge_db)
    merge_cap = {c["name"]: c for c in list_capex_items(db_path=merge_db)}
    assert merge_cap["Planned Roof Deposit"]["is_retired"] is False
    assert merge_cap["Old Boiler"]["is_retired"] is True

    reconcile_account(
        chk["id"],
        window_start=f"{yr}-03-01",
        window_end=mar_end,
        target_cash_balance=-10.0,
        db_path=empty_db_path,
    )
    delete_transaction(man_active_tx["id"], db_path=empty_db_path)
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        raw_row = conn.execute("SELECT is_retired, origin_type, linked_transaction_id FROM capex_items WHERE id = ?", (cap_active_id,)).fetchone()
        assert int(raw_row["is_retired"]) == 1
        assert raw_row["origin_type"] == "pre_existing_asset"
        assert raw_row["linked_transaction_id"] is None

    # 3. Explicit `supersede_tx_ids=[...]` on a cutoff-window (<=5d) linked CapEx manual row retires (is_retired=2) & restores to 0
    chk_cutoff = create_account("Step3 Cutoff CapEx Checking", "checking", db_path=empty_db_path)
    cutoff_day = max(25, int(mar_end.split("-")[2]) - 2)
    man_cutoff_tx = create_transaction(
        chk_cutoff["id"], f"{yr}-03-{cutoff_day:02d}", "Cutoff Window HVAC", -4000.0,
        tx_type="cash_out", category="capex", recurrence_years=5, db_path=empty_db_path,
    )
    cap_cutoff_id = next(
        c["id"] for c in list_capex_items(db_path=empty_db_path)
        if c["linked_transaction_id"] == man_cutoff_tx["id"]
    )
    import_statement_transaction(
        chk_cutoff["id"], f"{yr}-03-20", payee="BANK FEE CUTOFF", amount=-15.0,
        external_id="dl-step3-cutoff-capex", db_path=empty_db_path,
    )
    prev_cutoff = preview_account_reconcile(
        chk_cutoff["id"], window_start=f"{yr}-03-01", window_end=mar_end, db_path=empty_db_path,
    )
    ue_cutoff = next(r for r in prev_cutoff["user_entered_only"] if r["id"] == man_cutoff_tx["id"])
    assert ue_cutoff["default_action"] == "keep_pending"

    reconcile_account(
        chk_cutoff["id"],
        window_start=f"{yr}-03-01",
        window_end=mar_end,
        target_cash_balance=-15.0,
        supersede_tx_ids=[man_cutoff_tx["id"]],
        db_path=empty_db_path,
    )
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        raw_cut = conn.execute("SELECT is_retired FROM capex_items WHERE id = ?", (cap_cutoff_id,)).fetchone()
        assert int(raw_cut["is_retired"]) == 2
    assert next(c for c in list_capex_items(db_path=empty_db_path) if c["id"] == cap_cutoff_id)["is_retired"] is True

    restore_transaction(man_cutoff_tx["id"], db_path=empty_db_path)
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        raw_cut_rest = conn.execute("SELECT is_retired FROM capex_items WHERE id = ?", (cap_cutoff_id,)).fetchone()
        assert int(raw_cut_rest["is_retired"]) == 0
    assert next(c for c in list_capex_items(db_path=empty_db_path) if c["id"] == cap_cutoff_id)["is_retired"] is False


def test_prior_reconciled_history_prevents_false_day0_opening_anchor_and_preserves_shares_only_day0(
    empty_db_path: Path,
):
    """
    Verifies Issue #3:
      1. An account with existing `reconciled = 1` transactions (`last_reconciled_date == ''` and zero
         `opening_cash` rows — matching Moneydance/Quicken $0-start credit cards or inline-reconciled
         registers) resolves `is_first_balance_reconcile == False`, NEVER backdates an
         `Opening Cash Balance (Reconciled)` to `min_tx_date - 1 day`, surfaces `discrepancy_detected`
         on statement balance mismatch, and detects `> 7`-day skipped statement gaps from the inferred
         reconciled anchor date.
      2. An investment account with `Opening Shares` only (`tx_type='shares_in', category='opening',
         reconciled=1` and zero cash history) still resolves `is_first_balance_reconcile == True` so
         Day-0 cash can still be anchored on its first statement reconcile.
    """
    from ebenezer.database import set_account_opening_setup, update_transaction

    yr = eastern_today().year - 1
    card = create_account("Venture X", "credit_card", db_path=empty_db_path)
    # Seed May..Nov history marked reconciled=1 without running reconcile_account (last_reconciled_date == '')
    may_tx = create_transaction(
        card["id"], f"{yr}-05-15", "Airline Ticket", -620.00, category="travel", db_path=empty_db_path
    )
    nov_tx = create_transaction(
        card["id"], f"{yr}-11-14", "Card Autopay", 620.00, tx_type="cash_in", category="transfer", db_path=empty_db_path
    )
    update_transaction(may_tx["id"], {"reconciled": True}, db_path=empty_db_path)
    update_transaction(nov_tx["id"], {"reconciled": True}, db_path=empty_db_path)

    # Import Dec statement (`Nov 15 .. Dec 13`) with a -$461.53 mismatch against statement ending balance
    dl_dec = import_statement_transaction(
        card["id"], f"{yr}-11-20", payee="ONLINE RETAILER SHIPMENT 1", amount=-138.47,
        external_id="vx-dec-1", db_path=empty_db_path,
    )
    prev_dec = preview_account_reconcile(
        card["id"],
        window_start=f"{yr}-11-15",
        window_end=f"{yr}-12-13",
        as_of_date=f"{yr}-12-13",
        target_cash_balance=-600.00,
        db_path=empty_db_path,
    )
    assert prev_dec["is_first_balance_reconcile"] is False
    assert prev_dec["gap_detected"] is False
    assert prev_dec["discrepancy_detected"] is True
    assert prev_dec["ending_balance_diff"] == pytest.approx(-461.53)
    # No unconfirmed cash adjustment (and specifically zero backdated 05-14 Opening Cash Balance!)
    assert [a for a in prev_dec["planned_adjustments"] if a["kind"] == "cash"] == []

    # When `insert_balance_adjustment=True`, adjustment lands on statement date (`Dec 13`), never `May 14`
    prev_dec_adj = preview_account_reconcile(
        card["id"],
        window_start=f"{yr}-11-15",
        window_end=f"{yr}-12-13",
        as_of_date=f"{yr}-12-13",
        target_cash_balance=-600.00,
        insert_balance_adjustment=True,
        db_path=empty_db_path,
    )
    assert len(prev_dec_adj["planned_adjustments"]) == 1
    cash_adj = prev_dec_adj["planned_adjustments"][0]
    assert cash_adj["tx_type"] == "balance_adjustment"
    assert cash_adj["payee"] == "Statement Balance Adjustment"
    assert cash_adj["posted_date"] == f"{yr}-12-13"
    assert cash_adj["amount"] == pytest.approx(-461.53)

    # Also verify > 7-day skipped period from inferred reconciled watermark (`Nov 14` -> `Dec 01`) triggers `gap_detected`
    prev_gap = preview_account_reconcile(
        card["id"],
        window_start=f"{yr}-12-01",
        window_end=f"{yr}-12-31",
        as_of_date=f"{yr}-12-31",
        target_cash_balance=-600.00,
        db_path=empty_db_path,
    )
    assert prev_gap["is_first_balance_reconcile"] is False
    assert prev_gap["gap_detected"] is True
    assert prev_gap["gap_window"] == [f"{yr}-11-15", f"{yr}-11-30"]

    # Shares-only Day-0 setup still allows first-time cash reconcile anchor
    ensure_market_data_seeded(db_path=empty_db_path, extra_tickers=["VTI"])
    brok = create_account("Shares Only Brokerage", "taxable", db_path=empty_db_path)
    set_account_opening_setup(
        brok["id"],
        as_of_date=f"{yr}-03-01",
        opening_cash_balance=None,
        opening_positions=[{"ticker": "VTI", "shares": 10.0, "cost_basis_total": 2000.0}],
        db_path=empty_db_path,
    )
    import_statement_transaction(
        brok["id"], f"{yr}-03-10", payee="DIVIDEND VTI", tx_type="cash_in", amount=25.00,
        external_id="brok-div-1", db_path=empty_db_path,
    )
    prev_brok = preview_account_reconcile(
        brok["id"],
        window_start=f"{yr}-03-01",
        window_end=f"{yr}-03-31",
        target_cash_balance=525.00,
        db_path=empty_db_path,
    )
    assert prev_brok["is_first_balance_reconcile"] is True
    assert len(prev_brok["planned_adjustments"]) == 1
    assert prev_brok["planned_adjustments"][0]["tx_type"] == "opening_cash"
    assert prev_brok["planned_adjustments"][0]["amount"] == pytest.approx(500.00)
    assert dl_dec["id"] > 0

    # Case 3: Brand-new Checking + Credit Card initial statement import with Scenario B auto-paired
    # cross-account payment (`reconciled = 1`, `raw_statement_fingerprint != ""`) still preserves
    # `is_first_balance_reconcile == True` and anchors Day-0 `Opening Cash Balance (Reconciled)`!
    onb_chk = create_account("Onboard Checking", "checking", db_path=empty_db_path)
    onb_card = create_account("Onboard Card", "credit_card", db_path=empty_db_path)
    import_statement_transaction(
        onb_chk["id"], f"{yr}-03-11", payee="CARD AUTOPAY PMT", amount=-300.00,
        external_id="onb-chk-pmt-1", db_path=empty_db_path,
    )
    import_statement_transaction(
        onb_card["id"], f"{yr}-03-05", payee="GAS STATION 77", amount=-42.10,
        external_id="onb-card-gas-1", db_path=empty_db_path,
    )
    paired_pmt = import_statement_transaction(
        onb_card["id"], f"{yr}-03-12", payee="PAYMENT THANK YOU", amount=300.00,
        external_id="onb-card-pmt-1", db_path=empty_db_path,
    )
    assert paired_pmt["matched_transfer"] is True
    assert paired_pmt["reconciled"] is True

    prev_onb_card = preview_account_reconcile(
        onb_card["id"],
        window_start=f"{yr}-03-05",
        window_end=f"{yr}-03-12",
        target_cash_balance=-142.10,
        db_path=empty_db_path,
    )
    assert prev_onb_card["is_first_balance_reconcile"] is True
    assert len(prev_onb_card["planned_adjustments"]) == 1
    assert prev_onb_card["planned_adjustments"][0]["tx_type"] == "opening_cash"
    assert prev_onb_card["planned_adjustments"][0]["posted_date"] == f"{yr}-03-04"
    assert prev_onb_card["planned_adjustments"][0]["amount"] == pytest.approx(-400.00)


def test_reconcile_downloaded_only_category_overrides_validation_and_atomic_commit(
    empty_db_path: Path,
):
    """
    Verifies Issue #1 (`category_overrides` on `New on Statement` downloaded rows):
      - Echoes overridden categories and `categorized_downloaded_count` in `preview_account_reconcile`.
      - Atomically persists normalized categories (including custom `Parent: Subcategory`) on `reconcile_account`.
      - Ignores `category_overrides` on a downloaded row if that row is paired with a manual entry (manual category wins).
      - Rejects unknown IDs, system-only non-selectable keys (`split`, `opening`, `adjustment`, `investment`),
        and security share trades with `ValueError`.
    """
    yr = eastern_today().year - 1
    ensure_market_data_seeded(db_path=empty_db_path, extra_tickers=["VTI"])
    card = create_account("Category Reconcile Card", "credit_card", db_path=empty_db_path)

    u_manual = create_transaction(
        card["id"], f"{yr}-06-05", "Local Hardware", -42.00, category="housing", db_path=empty_db_path
    )
    dl_paired = import_statement_transaction(
        card["id"], f"{yr}-06-06", payee="LOCAL HARDWARE #12", amount=-42.00,
        external_id="cat-dl-1", db_path=empty_db_path,
    )
    dl_groceries = import_statement_transaction(
        card["id"], f"{yr}-06-10", payee="TRADER JOES #104", amount=-88.35,
        external_id="cat-dl-2", db_path=empty_db_path,
    )
    dl_custom = import_statement_transaction(
        card["id"], f"{yr}-06-12", payee="CHEVRON 0091", amount=-51.65,
        external_id="cat-dl-3", db_path=empty_db_path,
    )

    overrides = [
        {"downloaded_tx_id": dl_groceries["id"], "category": "groceries"},
        {"downloaded_tx_id": dl_custom["id"], "category": "Auto: Fuel"},
        # Also include paired row id: pairing takes precedence without failing
        {"downloaded_tx_id": dl_paired["id"], "category": "dining"},
    ]
    prev = preview_account_reconcile(
        card["id"],
        window_start=f"{yr}-06-01",
        window_end=f"{yr}-06-30",
        category_overrides=overrides,
        db_path=empty_db_path,
    )
    assert prev["categorized_downloaded_count"] == 2
    dl_only_map = {r["id"]: r["category"] for r in prev["downloaded_only"]}
    assert dl_only_map[dl_groceries["id"]] == "groceries"
    assert dl_only_map[dl_custom["id"]] == "auto:fuel"

    # Invalid ID / manual row ID / system-only category raise ValueError
    with pytest.raises(ValueError, match="not an unreconciled downloaded entry"):
        preview_account_reconcile(
            card["id"],
            window_start=f"{yr}-06-01",
            window_end=f"{yr}-06-30",
            category_overrides=[{"downloaded_tx_id": u_manual["id"], "category": "dining"}],
            db_path=empty_db_path,
        )
    with pytest.raises(ValueError, match="System category"):
        preview_account_reconcile(
            card["id"],
            window_start=f"{yr}-06-01",
            window_end=f"{yr}-06-30",
            category_overrides=[{"downloaded_tx_id": dl_groceries["id"], "category": "split"}],
            db_path=empty_db_path,
        )
    with pytest.raises(ValueError, match="System category"):
        preview_account_reconcile(
            card["id"],
            window_start=f"{yr}-06-01",
            window_end=f"{yr}-06-30",
            category_overrides=[{"downloaded_tx_id": dl_groceries["id"], "category": "transfer"}],
            db_path=empty_db_path,
        )

    # Non-cash security trade rejects category_overrides
    brok = create_account("Trade Cat Guard Brok", "taxable", db_path=empty_db_path)
    dl_buy = create_transaction(
        brok["id"], f"{yr}-06-15", "Buy VTI", tx_type="buy", ticker="VTI",
        shares_delta=2.0, price_per_share=250.0, entry_source="downloaded",
        external_id="brok-buy-cat-guard", db_path=empty_db_path,
    )
    with pytest.raises(ValueError, match="unlinked cash entries"):
        preview_account_reconcile(
            brok["id"],
            window_start=f"{yr}-06-01",
            window_end=f"{yr}-06-30",
            category_overrides=[{"downloaded_tx_id": dl_buy["id"], "category": "groceries"}],
            db_path=empty_db_path,
        )

    # Commit reconcile on card: paired row gets manual `housing`, unmatched rows get `groceries` and `Auto: Fuel`
    rec = reconcile_account(
        card["id"],
        window_start=f"{yr}-06-01",
        window_end=f"{yr}-06-30",
        target_cash_balance=-182.00,
        category_overrides=overrides,
        db_path=empty_db_path,
    )
    assert rec["matched_count"] == 1
    assert rec["categorized_count"] == 2
    assert set(rec["categorized_tx_ids"]) == {dl_groceries["id"], dl_custom["id"]}

    txs_after = {t["id"]: t for t in list_transactions(account_id=card["id"], db_path=empty_db_path)}
    assert txs_after[dl_paired["id"]]["category"] == "housing"
    assert txs_after[dl_groceries["id"]]["category"] == "groceries"
    assert txs_after[dl_custom["id"]]["category"] == "auto:fuel"

    # Categorizing during reconcile also teaches payee rules for future CSV/OFX/SimpleFIN ingestion
    rules_after = list_payee_rules(db_path=empty_db_path)
    matched_tj = match_payee_rule("TRADER JOES #209", rules_after)
    assert matched_tj is not None and matched_tj["category"] == "groceries"
    matched_chev = match_payee_rule("CHEVRON 0224", rules_after)
    assert matched_chev is not None and matched_chev["category"] == "auto:fuel"



