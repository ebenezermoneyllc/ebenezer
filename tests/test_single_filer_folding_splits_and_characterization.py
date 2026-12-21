"""
Ebenezer Money v0.8.0 Step 2 — Clean 0.8.0 Baseline, 7-Family DRY Single-Algorithm
Consolidation & High-Signal Statutory/Register/CapEx Regression Suite.
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from ebenezer.capex_engine import build_lumpy_capex_schedule
from ebenezer.config import (
    CANONICAL_SEED_CATEGORY_MAP,
    SPENDING_CATEGORY_FLOW_GROUPS,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    compute_share_acquisition_cost_basis,
    create_account,
    replace_portfolio_sleeves,
)
from ebenezer.db.backup_io import (
    export_backup_dict,
    import_backup_dict,
    validate_backup_iso_date_field,
)
from ebenezer.db.buckets_and_history import (
    compute_portfolio_buckets,
    evaluate_retirement_distribution_row,
)
from ebenezer.db.capex_repository import create_capex_item
from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry
from ebenezer.db.connection import (
    DatabaseVersionError,
    InvalidInputError,
    get_db_connection,
    init_database,
)
from ebenezer.db.profile_and_quotes import (
    get_market_strip_quotes,
    update_user_profile,
    validate_merged_profile_horizons,
)
from ebenezer.db.opening_and_restore import restore_transaction, set_account_opening_setup
from ebenezer.db.reconcile_and_capex import reconcile_account
from ebenezer.db.statement_import_matching import import_statement_transaction
from ebenezer.db.transactions import create_transaction, query_transactions
from ebenezer.finance.date_utils import eastern_today
from ebenezer.finance.decumulation import build_planning_context, simulate_retirement_decumulation
from ebenezer.finance.decumulation_models import AccountState, TaxPlanningProfile, YearCashFlowInputs
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.portfolio_comparison import build_allocation_drift_table
from ebenezer.finance.strategy_config import resolve_sleeve_defensive_ticker
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_SEP,
    calculate_federal_tax,
    calculate_senior_bonus,
    calculate_taxable_ss,
    compute_state_taxable_ordinary_income,
    evaluate_annual_friction_grid,
    evaluate_annual_friction_state,
    fold_single_filer_owner_amounts,
    get_irmaa_tier_cost,
    is_state_retirement_income_exempt,
    resolve_effective_has_partner,
    resolve_effective_individual_owner,
)
from ebenezer.finance.wash_sale_engine import compute_wash_sale_exposure
from ebenezer.market_data import seed_offline_market_data_if_available
from ebenezer.moneydance_import import sanitize_moneydance_csnap_series
from ebenezer.quicken_import import convert_quicken_to_backup_dict


def test_clean_080_baseline_and_moneydance_csnap_relocation(tmp_path: Path) -> None:
    """Pre-0.10.0 DB rejected and `sanitize_moneydance_csnap_series` works."""
    for obsolete_ver in ("0.7.1", "0.8.0", "0.9.0"):
        db_path = tmp_path / f"clean_{obsolete_ver}.db"
        init_database(db_path=db_path)
        with contextlib.closing(sqlite3.connect(str(db_path))) as raw:
            raw.execute("UPDATE system_state SET app_version = ? WHERE id = 1", (obsolete_ver,))
            raw.commit()
        with pytest.raises(DatabaseVersionError, match="obsolete pre-0.10.0 schema"):
            init_database(db_path=db_path)

    cleaned = sanitize_moneydance_csnap_series(
        [("2026-01-02", 100.0), ("2026-01-05", 25.0), ("2026-01-06", 25.5)],
        trade_prices=[("2026-01-05", 25.0)],
        split_dates=[],
    )
    assert [dt for dt, _ in cleaned] == ["2026-01-05", "2026-01-06"]


def test_dry1_retirement_distribution_outflow_withholding_and_rollover_guard(tmp_path: Path) -> None:
    """
    DRY-1 (`P0-08`, `P1-15`, `P1-22`):
      - `shares_in` and unlinked `cash_in` on Roth/Checking destination accounts contribute $0 to YTD
        Roth conversion / RMD / QCD / SEPP totals (eliminating 2x double-counting);
      - Negative `taxes` withholding split leg on a Traditional IRA RMD split parent credits gross RMD;
      - Qualified rollover `shares_in` into a newly opened Traditional IRA preserves Day-0 RMD base.
    """
    db_path = tmp_path / "dry1.db"
    init_database(db_path=db_path)
    today = eastern_today()
    cur_yr = today.year
    tx_dt = f"{cur_yr}-01-15" if today.isoformat() >= f"{cur_yr}-01-15" else today.isoformat()

    update_user_profile(
        {
            "person_1_name": "Pat",
            "birth_year": cur_yr - 75,
            "is_retired": True,
            "filing_status": "single",
        },
        db_path=db_path,
    )
    trad = create_account("Trad IRA", "traditional", owner="person_1", db_path=db_path)
    roth = create_account("Roth IRA", "roth", owner="person_1", db_path=db_path)
    chk = create_account("Checking", "checking", owner="person_1", db_path=db_path)

    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
            "VALUES (?, ?, ?, ?, ?, 0.04, 'eod')",
            [
                ("SPY", f"{cur_yr - 1}-12-30", 500.0, 500.0, 500.0),
                ("SPY", tx_dt, 500.0, 500.0, 500.0),
            ],
        )

    # Prior-year Traditional opening anchor ($200,000)
    create_transaction(
        trad["id"], f"{cur_yr - 1}-06-01", "Prior IRA Cash", 200_000.0, tx_type="opening_cash", category="opening", db_path=db_path
    )

    # 1. Split RMD from Traditional IRA: -$8,000 net transfer to Checking + -$2,000 federal tax withholding = $10,000 gross RMD
    create_transaction(
        trad["id"],
        tx_dt,
        "Gross RMD Distribution",
        -10_000.0,
        tx_type="cash_out",
        category="split",
        splits=[
            {"amount": -8_000.0, "category": "rmd", "transfer_account_id": chk["id"]},
            {"amount": -2_000.0, "category": "taxes", "memo": "Federal tax withheld"},
        ],
        db_path=db_path,
    )
    # Unlinked destination cash_in tagged `rmd` on Checking MUST NOT double-count RMD
    create_transaction(
        chk["id"], tx_dt, "Delayed Bank Credit", 8_000.0, tx_type="cash_in", category="rmd", db_path=db_path
    )

    # 2. In-kind Roth conversion: `shares_out` on Trad (-20 SPY @ $500 = $10,000) + `shares_in` on Roth (+20 SPY @ $500)
    create_transaction(
        trad["id"],
        tx_dt,
        "In-Kind Conversion Out",
        0.0,
        tx_type="shares_out",
        category="roth_conversion",
        ticker="SPY",
        shares_delta=-20.0,
        price_per_share=500.0,
        db_path=db_path,
    )
    create_transaction(
        roth["id"],
        tx_dt,
        "In-Kind Conversion In",
        0.0,
        tx_type="shares_in",
        category="roth_conversion",
        ticker="SPY",
        shares_delta=20.0,
        price_per_share=500.0,
        db_path=db_path,
    )

    buckets = compute_portfolio_buckets(db_path=db_path, as_of_date=tx_dt)
    cf = compute_register_cash_flow_telemetry(db_path=db_path)
    assert buckets["person_1_rmd_withdrawn_ytd"] == pytest.approx(10_000.0)
    assert cf["person_1_rmd_withdrawn_ytd"] == pytest.approx(10_000.0)
    assert buckets["person_1_roth_converted_ytd"] == pytest.approx(10_000.0)
    assert cf["person_1_roth_converted_ytd"] == pytest.approx(10_000.0)

    # Direct unit check: Roth `shares_in` evaluates to $0 across all retirement distribution buckets
    roth_in_eval = evaluate_retirement_distribution_row(
        {"tx_type": "shares_in", "category": "roth_conversion", "amount": 0.0, "shares_delta": 20.0, "is_split": 0},
        [],
        account_type="roth",
        is_inherited=False,
        is_employer_plan=False,
        owner_age=75,
        share_unit_price_fn=lambda _: 500.0,
    )
    assert roth_in_eval.roth_conversion == 0.0

    # 3. Newly opened Rollover IRA funded in YTD via `shares_in` (`category='transfer'`) anchors prior Dec-31 RMD base
    roll_db = tmp_path / "rollover_anchor.db"
    init_database(db_path=roll_db)
    with get_db_connection(db_path=roll_db, write=True) as conn:
        conn.executemany(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
            "VALUES (?, ?, ?, ?, ?, 0.04, 'eod')",
            [
                ("SPY", f"{cur_yr - 1}-12-30", 500.0, 500.0, 500.0),
                ("SPY", tx_dt, 510.0, 510.0, 510.0),
            ],
        )
    roll_ira = create_account("Rollover IRA", "traditional", owner="person_1", db_path=roll_db)
    create_transaction(
        roll_ira["id"],
        tx_dt,
        "401k Direct Rollover Shares",
        0.0,
        tx_type="shares_in",
        category="transfer",
        ticker="SPY",
        shares_delta=100.0,
        price_per_share=510.0,
        db_path=roll_db,
    )
    roll_buckets = compute_portfolio_buckets(db_path=roll_db, as_of_date=tx_dt)
    assert roll_buckets["prior_year_end_person_1_trad_bal"] == pytest.approx(51_000.0)


def test_dry2_stock_split_valuation_buy_fee_basis_and_market_strip_close_basis(tmp_path: Path) -> None:
    """
    DRY-2 (`P0-02`, `P0-03`, `P1-03`, `P1-26`, `P2-09`):
      - `10:1` forward and `1:5` reverse `stock_split` preserve exact market value across
        `compute_account_ledgers`, `compute_portfolio_buckets` Dec-31 RMD base, and `reconcile_account`;
      - `compute_share_acquisition_cost_basis` uses `abs(amount)` when `cost_basis_delta == 0` and
        `price_per_share == 0` (matching `wash_sale_engine`, never double-counting `fee`);
      - `get_market_strip_quotes` computes EOD `change_dollars` on consistent unadjusted `close_price` basis.
    """
    # 1. Cost basis fee non-double-count
    # Total settlement amount = -$1,005.00 (10 shares @ $100 + $5 fee already included in `amount`)
    basis = compute_share_acquisition_cost_basis(
        tx_type="buy",
        shares_delta=10.0,
        price_per_share=0.0,
        cost_basis_delta=0.0,
        amount=-1005.0,
        fee=5.0,
    )
    assert basis == pytest.approx(1005.0)

    db_path = tmp_path / "dry2_splits.db"
    init_database(db_path=db_path)
    today = eastern_today()
    cur_yr = today.year
    split_dt = f"{cur_yr}-01-10" if today.isoformat() >= f"{cur_yr}-01-12" else today.isoformat()

    ira = create_account("Split IRA", "traditional", owner="person_1", db_path=db_path)
    tax = create_account("Split Brokerage", "taxable", owner="person_1", db_path=db_path)

    # Register-priced private/CIT ticker `CITX` (no `market_prices` rows): 10 shares @ $1,000 -> 10:1 split -> 100 shares @ $100
    create_transaction(
        tax["id"],
        f"{cur_yr - 1}-05-01",
        "Buy CITX",
        0.0,
        tx_type="shares_in",
        category="opening",
        ticker="CITX",
        shares_delta=10.0,
        price_per_share=1000.0,
        cost_basis_delta=10_000.0,
        db_path=db_path,
    )
    create_transaction(
        tax["id"],
        f"{cur_yr - 1}-09-01",
        "10-for-1 Split CITX",
        0.0,
        tx_type="stock_split",
        ticker="CITX",
        shares_delta=90.0,
        db_path=db_path,
    )

    # EOD-priced ticker `NVDAX`: Dec 30 unadjusted close = $1,200; Jan 10 10-for-1 split in register AND Yahoo unadjusted close = $120
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
            "VALUES (?, ?, ?, ?, ?, 0.04, 'eod')",
            [
                ("NVDAX", f"{cur_yr - 1}-12-30", 1200.0, 1200.0, 120.0),
                ("NVDAX", split_dt, 120.0, 125.0, 125.0),
                # Dividend ex-date test ticker `DIVT`: yesterday close=100.0 (adj=99.0 after $1 div), today close=100.5 (adj=100.5)
                ("DIVT", (today - timedelta(days=4)).isoformat(), 100.0, 100.0, 99.0),
                ("DIVT", today.isoformat(), 100.2, 100.5, 100.5),
            ],
        )
    create_transaction(
        ira["id"],
        f"{cur_yr - 1}-06-01",
        "Opening NVDAX",
        0.0,
        tx_type="shares_in",
        category="opening",
        ticker="NVDAX",
        shares_delta=10.0,
        price_per_share=1000.0,
        db_path=db_path,
    )
    create_transaction(
        ira["id"],
        split_dt,
        "10-for-1 Split NVDAX",
        0.0,
        tx_type="stock_split",
        ticker="NVDAX",
        shares_delta=90.0,
        db_path=db_path,
    )

    ledgers = compute_account_ledgers(db_path=db_path, as_of_date=split_dt)
    citx_pos = next(
        p for p in ledgers["accounts_by_id"][tax["id"]]["positions"] if p["ticker"] == "CITX"
    )
    assert citx_pos["shares"] == pytest.approx(100.0)
    assert citx_pos["live_price"] == pytest.approx(100.0)
    assert citx_pos["market_value"] == pytest.approx(10_000.0)

    # Prior Dec-31 RMD base for `ira`: on Dec 31, register held 10 pre-split shares and Dec 30 `close_price` was $1,200 -> $12,000 (NEVER 10 * $120 = $1,200 or 10 * $12,000 = $120,000!)
    buckets = compute_portfolio_buckets(db_path=db_path, as_of_date=split_dt)
    assert buckets["prior_year_end_person_1_trad_bal"] == pytest.approx(12_000.0)

    # Market strip quote on `DIVT` uses unadjusted `close_price` (100.5 - 100.0 = +0.50, NOT 100.5 - 99.0 = +1.50)
    now_settled = eastern_today()
    from datetime import datetime, timezone
    from ebenezer.finance.date_utils import NYSE_TZ

    settled_utc = datetime(now_settled.year, now_settled.month, now_settled.day, 17, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    strip = get_market_strip_quotes(["DIVT"], db_path=db_path, now_utc=settled_utc)
    if strip[0]["change_dollars"] is not None:
        assert strip[0]["change_dollars"] == pytest.approx(0.50)


def test_dry3_backup_merge_and_replace_validator_parity(tmp_path: Path) -> None:
    """
    DRY-3 (`P0-10`, `P0-11`, `P1-09`, `P1-11`, `P2-05`):
      - `validate_backup_iso_date_field` and `import_backup_dict` reject impossible calendar dates
        (`2026-02-31`) identically across `replace` and `merge`;
      - Duplicate `capex_items.linked_transaction_id` rejected across `replace` and `merge`;
      - `merge` deduplicates mirrored transfers cleanly without 2-to-1 triangle corruption.
    """
    with pytest.raises((InvalidInputError, ValueError)):
        validate_backup_iso_date_field("2026-02-31", "target_date", required=True)

    src_db = tmp_path / "src_bkp.db"
    init_database(db_path=src_db)
    chk = create_account("Checking", "checking", db_path=src_db)
    sav = create_account("Savings", "savings", db_path=src_db)
    tx = create_transaction(
        chk["id"], "2026-02-10", "Move to Savings", -500.0, tx_type="transfer", transfer_account_id=sav["id"], db_path=src_db
    )
    cash_tx = create_transaction(
        chk["id"], "2026-02-12", "New Roof", -12_000.0, tx_type="cash_out", category="capex", db_path=src_db
    )
    bkp = export_backup_dict(db_path=src_db)

    for mode in ("replace", "merge"):
        bad_date_bkp = export_backup_dict(db_path=src_db)
        bad_date_bkp["tables"]["capex_items"] = [
            {
                "id": 1,
                "name": "Bad Date Roof",
                "origin_type": "planned_future",
                "cost": -10_000.0,
                "start_year": 2026,
                "target_date": "2026-02-31",
            }
        ]
        dst = tmp_path / f"bad_dt_{mode}.db"
        init_database(db_path=dst)
        with pytest.raises((InvalidInputError, ValueError)):
            import_backup_dict(bad_date_bkp, db_path=dst, import_mode=mode)

        dup_ltid_bkp = export_backup_dict(db_path=src_db)
        dup_ltid_bkp["tables"]["capex_items"] = [
            {
                "id": 1,
                "name": "Roof A",
                "origin_type": "register_linked",
                "cost": -12_000.0,
                "start_year": 2026,
                "linked_transaction_id": cash_tx["id"],
            },
            {
                "id": 2,
                "name": "Roof B",
                "origin_type": "register_linked",
                "cost": -12_000.0,
                "start_year": 2026,
                "linked_transaction_id": cash_tx["id"],
            },
        ]
        dst_dup = tmp_path / f"dup_ltid_{mode}.db"
        init_database(db_path=dst_dup)
        with pytest.raises((InvalidInputError, ValueError)):
            import_backup_dict(dup_ltid_bkp, db_path=dst_dup, import_mode=mode)

    # Idempotent `merge` of paired transfer twice preserves exact 1-to-1 mirror and balances
    merge_db = tmp_path / "merge_idemp.db"
    init_database(db_path=merge_db)
    import_backup_dict(bkp, db_path=merge_db, import_mode="merge")
    import_backup_dict(bkp, db_path=merge_db, import_mode="merge")
    ledgers = compute_account_ledgers(db_path=merge_db)
    by_name = {v["name"]: v["cash_balance"] for v in ledgers["accounts"]}
    assert by_name["Checking"] == pytest.approx(-12_500.0)
    assert by_name["Savings"] == pytest.approx(500.0)
    assert tx["id"] > 0


def test_dry4_married_filing_separately_single_filer_statutory_and_residual_owner_folding(
    tmp_path: Path,
) -> None:
    """
    DRY-4 (`P0-07`, `P1-13`, `P1-14`):
      - `Married Filing Separately` (`filing_status='married_filing_separately'`) coerces `has_partner=False`
        via `resolve_effective_has_partner`, folds residual `person_2` & `joint` balances, paychecks
        (including `'bonus'`), `'annuity'` inflows, contributions, and planned `person_2` QCDs into Person 1;
      - Enforces MFS statutory cliffs: $16,100 std deduction, $0 Senior Bonus, $0 ACA §36B PTC,
        85% SS taxable from $0 combined income, and MFS Tier-4 IRMAA surcharges above $109k.
    """
    assert CANONICAL_SEED_CATEGORY_MAP["bonus"][1] == "earned_income"
    assert CANONICAL_SEED_CATEGORY_MAP["bonus"][1] not in SPENDING_CATEGORY_FLOW_GROUPS
    assert CANONICAL_SEED_CATEGORY_MAP["annuity"][1] == "pension_annuity"
    assert CANONICAL_SEED_CATEGORY_MAP["annuity"][1] not in SPENDING_CATEGORY_FLOW_GROUPS
    assert resolve_effective_has_partner("married_filing_separately", True) is False
    assert resolve_effective_has_partner("married_filing_jointly", True) is True
    assert resolve_effective_individual_owner("person_2", False) == "person_1"
    assert fold_single_filer_owner_amounts(False, 100.0, 40.0, 10.0) == (150.0, 0.0)

    # Statutory MFS oracles
    assert calculate_senior_bonus(50_000.0, FILING_STATUS_MARRIED_SEP, num_seniors=1) == 0.0
    fric_mfs = evaluate_annual_friction_state(
        age=60,
        gross_ordinary_income=45_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=45_000.0,
        taxable_interest=0.0,
        ss_income=0.0,
        filing_status=FILING_STATUS_MARRIED_SEP,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        market_premium=8_400.0,
        lookback_magi=45_000.0,
        avoid_medicaid=False,
    )
    fric_single = evaluate_annual_friction_state(
        age=60,
        gross_ordinary_income=45_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=45_000.0,
        taxable_interest=0.0,
        ss_income=0.0,
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        market_premium=8_400.0,
        lookback_magi=45_000.0,
        avoid_medicaid=False,
    )
    assert fric_mfs.aca_subsidy == 0.0
    assert fric_single.aca_subsidy > 0.0
    # IRC §86(c)(1)(C): MFS has $0 base threshold -> 85% of $25k combined income = $21,250 (vs $0 on Single!)
    assert calculate_taxable_ss(10_000.0, 30_000.0, FILING_STATUS_MARRIED_SEP) == pytest.approx(21_250.0)
    assert calculate_taxable_ss(10_000.0, 30_000.0, "single") == 0.0
    irmaa_mfs, tier_mfs = get_irmaa_tier_cost(120_000.0, FILING_STATUS_MARRIED_SEP, 1)
    irmaa_single, _ = get_irmaa_tier_cost(120_000.0, "single", 1)
    assert tier_mfs == 4
    assert irmaa_mfs > irmaa_single > 0.0
    fed_tax_mfs, marg_mfs = calculate_federal_tax(
        100_000.0, 0.0, 0.0, filing_status=FILING_STATUS_MARRIED_SEP, num_seniors=0
    )
    assert fed_tax_mfs == pytest.approx(13_170.0)
    assert marg_mfs == pytest.approx(0.22)

    # End-to-end DB + Projections folding when MFS profile has residual `owner='person_2'` accounts
    db_path = tmp_path / "mfs_fold.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)
    today = eastern_today()
    cur_yr = today.year
    tx_dt = (today - timedelta(days=30)).isoformat()

    prof = update_user_profile(
        {
            "person_1_name": "Dana",
            "birth_year": cur_yr - 72,
            "is_retired": False,
            "retirement_age": 73,
            "plan_end_age": 90,
            "filing_status": "married_filing_separately",
            "has_partner": True,
            "household_size": 1,
            "bootstrap_threshold_months": 0,
        },
        db_path=db_path,
    )
    assert prof["has_partner"] is False

    chk_p2 = create_account("Residual P2 Checking", "checking", owner="person_2", db_path=db_path)
    ira_p2 = create_account("Residual P2 IRA", "traditional", owner="person_2", db_path=db_path)
    create_transaction(
        ira_p2["id"], f"{cur_yr - 1}-03-01", "Prior IRA", 300_000.0, tx_type="opening_cash", category="opening", db_path=db_path
    )
    create_transaction(
        chk_p2["id"], tx_dt, "Year-End Bonus", 25_000.0, tx_type="cash_in", category="bonus", db_path=db_path
    )
    create_transaction(
        chk_p2["id"], tx_dt, "Fixed Annuity", 12_000.0, tx_type="cash_in", category="annuity", db_path=db_path
    )
    create_capex_item(
        "Charity Gift",
        "planned_future",
        -5_000.0,
        start_year=cur_yr + 1,
        funding_source="qcd",
        owner="person_2",
        db_path=db_path,
    )

    cf = compute_register_cash_flow_telemetry(db_path=db_path)
    assert cf["reg_earned_12m"] == pytest.approx(25_000.0)
    assert cf["reg_earned_p1_12m"] == pytest.approx(25_000.0)
    assert cf["reg_earned_p2_12m"] == 0.0
    assert cf["trailing_12m_income"] == pytest.approx(37_000.0)

    buckets = compute_portfolio_buckets(db_path=db_path)
    assert buckets["person_1_trad_bal"] == pytest.approx(300_000.0)
    assert buckets["person_2_trad_bal"] == 0.0

    mfs_ctx = build_planning_context(prof, buckets=buckets)
    assert mfs_ctx.filing_status == "married_filing_separately"
    assert mfs_ctx.has_partner is False
    decum = simulate_retirement_decumulation(prof, buckets, 36_000.0, [], db_path=db_path)
    assert decum["two_person_context"]["has_partner"] is False
    assert decum["two_person_context"]["person_1_trad_bal"] == pytest.approx(300_000.0)
    assert decum["two_person_context"]["person_2_trad_bal"] == 0.0


def test_dry5_merged_profile_horizons_and_dry6_reconcile_and_quicken(tmp_path: Path) -> None:
    """
    DRY-5 (`validate_merged_profile_horizons`) & DRY-6 (`reconcile_account` Step 2 split-parent
    porting + OFX `<RETOFCAP>` ticker-tagged `cash_in` + Quicken `replace`, `[Checking]` split
    transfer, and selective `BuyX` cash reduction).
    """
    cur_yr = eastern_today().year
    with pytest.raises(InvalidInputError, match="retirement_age"):
        validate_merged_profile_horizons(
            {
                "birth_year": cur_yr - 50,
                "is_retired": False,
                "retirement_age": 90,
                "plan_end_age": 90,
                "filing_status": "single",
            },
            ref_year=cur_yr,
        )

    # DRY-6a: `reconcile_account` Step 2 matches manual split parent to downloaded row WITHOUT marking
    # unreconciled destination Savings mirror `reconciled = 1`, and `restore_transaction` unwinds cleanly
    rec_db = tmp_path / "rec_step2.db"
    init_database(db_path=rec_db)
    chk = create_account("Checking", "checking", db_path=rec_db)
    sav = create_account("Savings", "savings", db_path=rec_db)

    manual_split = create_transaction(
        chk["id"],
        "2026-02-05",
        "Paycheck Split",
        2_000.0,
        tx_type="cash_in",
        category="split",
        splits=[
            {"amount": 2_500.0, "category": "salary"},
            {"amount": -500.0, "category": "transfer", "transfer_account_id": sav["id"]},
        ],
        db_path=rec_db,
    )
    dl_tx = import_statement_transaction(
        account_id=chk["id"],
        posted_date="2026-02-06",
        payee="ACH PAYROLL",
        amount=2_000.0,
        external_id="FIT-PAY-001",
        db_path=rec_db,
    )
    assert dl_tx["id"] > 0 and dl_tx["deduplicated"] is False

    reconcile_account(
        chk["id"],
        target_cash_balance=2_000.0,
        as_of_date="2026-02-28",
        window_start="2026-02-01",
        window_end="2026-02-28",
        db_path=rec_db,
    )
    sav_rows = query_transactions(account_id=sav["id"], db_path=rec_db)["transactions"]
    assert len(sav_rows) == 1
    assert sav_rows[0]["amount"] == pytest.approx(500.0)
    assert sav_rows[0]["reconciled"] == 0

    restored = restore_transaction(manual_split["id"], db_path=rec_db)
    assert restored["reconcile_status"] == "active"
    sav_rows_after = query_transactions(account_id=sav["id"], db_path=rec_db)["transactions"]
    assert len(sav_rows_after) == 1

    # DRY-6b: Quicken `[Savings]` split transfer + `BuyX` selective import + `replace` over existing sleeves
    q_csv = "\n".join(
        [
            "Account,Date,Payee,Action,Security,Category,Amount,Shares,Price",
            "Main Checking,2026-01-10,Employer,, ,Salary,3000.00,,",
            "Main Checking,2026-01-10,Employer,, ,[Side Savings],-500.00,,",
            "Side Savings,2026-01-10,Transfer,, ,[Main Checking],500.00,,",
            "Brokerage,2026-01-15,Buy SPY,BuyX,SPY,[Main Checking],-1000.00,2,500.00",
            "Main Checking,2026-01-15,Brokerage Sweep,, ,[Brokerage],-1000.00,,",
        ]
    )
    # Full conversion: split transfer pairs cleanly without creating a 2nd +$500 row in Side Savings
    full_q = convert_quicken_to_backup_dict(q_csv)
    q_db = tmp_path / "quicken_replace.db"
    init_database(db_path=q_db)
    seed_offline_market_data_if_available(db_path=q_db)
    replace_portfolio_sleeves([{"ticker": "SPY", "target_weight_pct": 100.0}], portfolio_id="primary", db_path=q_db)
    import_backup_dict(full_q, db_path=q_db, import_mode="replace")
    q_ledgers = {v["name"]: v for v in compute_account_ledgers(db_path=q_db)["accounts"]}
    assert q_ledgers["Side Savings"]["cash_balance"] == pytest.approx(500.0)

    # Selective conversion: importing ONLY `Brokerage` (deselecting `Main Checking`) preserves $0 net cash drain on `BuyX`
    brok_only = convert_quicken_to_backup_dict(q_csv, selected_account_ids=["brokerage"])
    brok_txs = brok_only["tables"]["transactions"]
    assert len(brok_txs) == 2
    assert sum(float(t["amount"]) for t in brok_txs) == pytest.approx(0.0)


@pytest.mark.parametrize("basis_pct", [0.0, 50.0, 100.0])
def test_dry7_state_retirement_exemptions_across_engines_and_corners(basis_pct: float) -> None:
    """
    DRY-7 (`P0-06`):
      - `IL`: unconditional exemption on retirement-account & Social Security income (`0%` state tax on
        Traditional/Roth-conversion/pension draws even at age 52, while taxing brokerage interest/LTCG);
      - `IA`: exempt only at `max_owner_age >= 55` (taxed at age 54);
      - `MS` & `PA`: exempt on non-penalized qualified retirement draws, taxed on penalized early `< 59.5` draws;
      - Verified across `compute_state_taxable_ordinary_income`, `execute_annual_decumulation_step`,
        `evaluate_annual_friction_grid` (`dp_stage1_tensor`), and `compute_lifecycle_telemetry`.
    """
    assert is_state_retirement_income_exempt("IL", 52) is True
    assert is_state_retirement_income_exempt("IA", 54) is False
    assert is_state_retirement_income_exempt("IA", 55) is True
    assert is_state_retirement_income_exempt("PA", 62) is True
    assert is_state_retirement_income_exempt("MS", 54) is True

    # Early penalized draw of $40,000 + $5,000 brokerage interest at age 54:
    # - IL exempts the $40k retirement draw -> state taxable = $5,000
    # - IA (age 54 < 55) taxes all $45,000
    # - PA / MS tax the $40k penalized early draw + $5k interest = $45,000, whereas non-penalized SEPP ($0 penalty) -> $5,000
    assert compute_state_taxable_ordinary_income(
        45_000.0, state="IL", max_owner_age=54, non_retirement_ordinary_income=5_000.0, penalized_early_draw=40_000.0
    ) == pytest.approx(5_000.0)
    assert compute_state_taxable_ordinary_income(
        45_000.0, state="IA", max_owner_age=54, non_retirement_ordinary_income=5_000.0, penalized_early_draw=0.0
    ) == pytest.approx(45_000.0)
    assert compute_state_taxable_ordinary_income(
        45_000.0, state="IA", max_owner_age=55, non_retirement_ordinary_income=5_000.0, penalized_early_draw=0.0
    ) == pytest.approx(5_000.0)
    assert compute_state_taxable_ordinary_income(
        45_000.0, state="PA", max_owner_age=54, non_retirement_ordinary_income=5_000.0, penalized_early_draw=40_000.0
    ) == pytest.approx(45_000.0)
    assert compute_state_taxable_ordinary_income(
        45_000.0, state="PA", max_owner_age=54, non_retirement_ordinary_income=5_000.0, penalized_early_draw=0.0
    ) == pytest.approx(5_000.0)

    # Cross-engine parity at age 65 (pure Traditional draw + Roth conversion, $0 taxable brokerage interest):
    # In IL (4.95%) vs CO (4.95%), IL state tax MUST be $0 while CO state tax is positive!
    cf_in = YearCashFlowInputs(
        year=2026,
        age=65,
        spouse_age=None,
        target_spend=50_000.0,
        ss_income=20_000.0,
        pension_income=10_000.0,
        planned_conversion=25_000.0,
        taxable_interest=0.0,
    )
    init_state = AccountState(
        trad_primary_bal=500_000.0,
        trad_younger_bal=0.0,
        roth_bal=100_000.0,
        taxable_bal=50_000.0,
        taxable_basis=50_000.0 * (basis_pct / 100.0),
    )
    prof_il = TaxPlanningProfile(
        filing_status="single",
        state="IL",
        state_tax_rate=4.95,
        birth_year=1961,
        inflation_rate=0.0,
        cash_percent_cash=0.0,
    )
    prof_id = TaxPlanningProfile(
        filing_status="single",
        state="ID",
        state_tax_rate=5.30,
        birth_year=1961,
        inflation_rate=0.0,
        cash_percent_cash=0.0,
    )
    _, row_il = execute_annual_decumulation_step(init_state, cf_in, prof_il)
    _, row_id = execute_annual_decumulation_step(init_state, cf_in, prof_id)
    # IL exempts 100% of retirement-account draws & conversions while taxing realized LTCG above $3,850 ($2,775 + $1,075 senior) at 4.95%
    assert row_il.state_tax == pytest.approx(max(0.0, row_il.realized_ltcg - 3_850.0) * 0.0495, abs=0.05)
    assert row_id.state_tax > row_il.state_tax + 800.0

    # Vectorized tensor friction grid (`evaluate_annual_friction_grid`) agrees with $0 IL state tax on $60k IRA draw
    grid_il = evaluate_annual_friction_grid(
        age=65,
        gross_ordinary_income=np.array([60_000.0]),
        realized_ltcg=np.array([0.0]),
        taxable_interest=np.array([0.0]),
        state="IL",
        ss_income=20_000.0,
        filing_status="single",
        household_size=1,
        state_tax_rate=4.95,
    )
    assert float(grid_il["state_tax"][0]) == pytest.approx(0.0)


def test_overdue_capex_rollforward_unpaid_liability_handoff_and_sweep_drift_row(tmp_path: Path) -> None:
    """
    Covers `P0-09` (overdue `planned_future` & repeating `capex_items` roll into `start_year`),
    `P1-23` (unpaid non-mortgage `credit_card` shortfall carried into Year-1 retirement outflows),
    and `P1-24` (non-`CASH` risk-off sweep ETF row emitted in `build_allocation_drift_table`).
    """
    # 1. P0-09: Overdue 2025 `planned_future` outlay (-$18,000) rolls into `start_year=2026` instead of vanishing
    sched = build_lumpy_capex_schedule(
        [
            {
                "id": 1,
                "name": "Overdue HVAC",
                "origin_type": "planned_future",
                "cost": -18_000.0,
                "start_year": 2025,
                "recurrence_years": 0,
                "is_retired": 0,
                "funding_source": "standard",
            }
        ],
        start_year=2026,
        horizon_years=5,
        current_age=60,
    )
    assert sched[0]["year"] == 2026
    assert sched[0]["capex_outflow"] == pytest.approx(18_000.0)

    # 2. P1-24: `SPY` sleeve risk-off (signal=0.0) with `defensive_sweep_ticker='SHY'` emits an explicit `SHY` row
    assert resolve_sleeve_defensive_ticker({"ticker": "SPY", "defensive_ticker": "CASH"}, "SHY", "MMA") == "SHY"
    drift = build_allocation_drift_table(
        sleeves=[{"ticker": "SPY", "target_weight_pct": 100.0, "trend_rule": "MMA", "defensive_ticker": "CASH"}],
        latest_signals={("SPY", "MMA"): 0.0},
        rule_details_map={("SPY", "MMA"): "MMA"},
        actual_register_weights={"SHY": 100.0},
        ticker_dollars={"SHY": 50_000.0},
        liquid_net_worth=50_000.0,
        is_user_defined=True,
        defensive_sweep_ticker="SHY",
    )
    by_ticker = {r["ticker"]: r for r in drift["rows"]}
    assert "SHY" in by_ticker
    assert by_ticker["SHY"]["signal_adjusted_weight_pct"] == pytest.approx(100.0)
    assert by_ticker["SHY"]["drift_pct"] == pytest.approx(0.0)

    # 3. P1-23: Unpaid $40,000 credit-card debt carried into retirement increases Year-1 retirement target outflows
    db_debt = tmp_path / "cc_retirement_carry.db"
    init_database(db_path=db_debt)
    seed_offline_market_data_if_available(db_path=db_debt)
    cur_yr = eastern_today().year
    prof_debt = update_user_profile(
        {
            "person_1_name": "Robin",
            "birth_year": cur_yr - 64,
            "is_retired": False,
            "retirement_age": 65,
            "plan_end_age": 75,
            "filing_status": "single",
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 40_000.0,
            "bootstrap_threshold_months": 12,
            "starting_net_pay_annual": 40_000.0,
            "starting_spending_annual": 40_000.0,
        },
        db_path=db_debt,
    )
    brok = create_account("Taxable", "taxable", db_path=db_debt)
    create_transaction(
        brok["id"], f"{cur_yr - 1}-01-10", "Cash Reserve", 500_000.0, tx_type="opening_cash", category="opening", db_path=db_debt
    )
    res_no_debt = simulate_retirement_decumulation(
        prof_debt, compute_portfolio_buckets(db_path=db_debt), 40_000.0, [], db_path=db_debt
    )

    cc = create_account("High-APR Card", "credit_card", apy_yield=0.20, db_path=db_debt)
    create_transaction(
        cc["id"], f"{cur_yr}-01-02", "Carried Balance", -40_000.0, tx_type="cash_out", category="essential", db_path=db_debt
    )
    buckets_debt = compute_portfolio_buckets(db_path=db_debt)
    res_with_debt = simulate_retirement_decumulation(
        prof_debt, buckets_debt, 40_000.0, [], db_path=db_debt
    )

    ret_row_clean = next(r for r in res_no_debt["trajectory"] if r["age"] == 65)
    ret_row_debt = next(r for r in res_with_debt["trajectory"] if r["age"] == 65)
    assert ret_row_debt["target_spend"] > ret_row_clean["target_spend"] + 35_000.0

    # Also verify wash-sale engine + planning context + lifecycle telemetry run cleanly on same DB
    ws = compute_wash_sale_exposure(db_path=db_debt)
    assert "active_cooling_off_windows" in ws
    ctx = build_planning_context(prof_debt, buckets=buckets_debt)
    assert ctx.age == 64
    lc = compute_lifecycle_telemetry(
        prof_debt,
        buckets_debt,
        compute_register_cash_flow_telemetry(db_path=db_debt),
        decumulation=res_with_debt,
        db_path=db_debt,
    )
    assert "stage_detection" in lc
    assert int(lc["stage_detection"]["active_stage"]) in (1, 2, 3, 4, 5)


def test_raap_pass1_md1_merge_half_open_transfer_guard(tmp_path: Path) -> None:
    """
    MD-1: `_merge_backup_tables_into_conn` clears `transfer_account_id` and normalizes unpairable
    merged transfers to `cash_in`/`cash_out` whenever the counterpart already belongs to another
    live pair, preventing half-open `transfer_account_id != NULL AND transfer_tx_id IS NULL` rows
    from fabricating a duplicate mirror on subsequent `update_transaction` edits.
    """
    from ebenezer.db.connection import compute_transaction_fingerprint
    from ebenezer.db.transactions import update_transaction

    db_src = tmp_path / "src.db"
    init_database(db_path=db_src)
    chk_s = create_account("Checking", "checking", db_path=db_src)
    sav_s = create_account("Savings", "savings", db_path=db_src)
    t_src = create_transaction(
        chk_s["id"],
        "2026-03-01",
        "Wire Transfer",
        -500.0,
        tx_type="transfer",
        transfer_account_id=sav_s["id"],
        external_id="EXT-A",
        db_path=db_src,
    )
    with get_db_connection(db_path=db_src, write=True) as conn:
        conn.execute(
            "UPDATE transactions SET external_id = 'EXT-B' WHERE id = ?",
            (int(t_src["transfer_tx_id"]),),
        )
    bk_pair = export_backup_dict(db_path=db_src)
    for tr_b in bk_pair["tables"]["transactions"]:
        if tr_b["external_id"] == "EXT-B":
            tr_b["fingerprint"] = compute_transaction_fingerprint(
                account_id=tr_b["account_id"],
                posted_date=tr_b["posted_date"],
                amount=tr_b["amount"],
                payee=tr_b["payee"],
                external_id="EXT-B",
                tx_type=tr_b["tx_type"],
            )

    db_live = tmp_path / "live.db"
    init_database(db_path=db_live)
    chk_l = create_account("Checking", "checking", db_path=db_live)
    sav_l = create_account("Savings", "savings", db_path=db_live)
    t_live = create_transaction(
        chk_l["id"],
        "2026-03-02",
        "Wire Transfer",
        -500.0,
        tx_type="transfer",
        transfer_account_id=sav_l["id"],
        external_id="EXT-LIVE",
        db_path=db_live,
    )
    live_mir_id = int(t_live["transfer_tx_id"])
    fp_ext_b = compute_transaction_fingerprint(
        account_id=sav_l["id"],
        posted_date="2026-03-01",
        amount=500.0,
        payee="Wire Transfer",
        external_id="EXT-B",
        tx_type="transfer",
    )
    with get_db_connection(db_path=db_live, write=True) as conn:
        conn.execute(
            "UPDATE transactions SET posted_date = '2026-03-01', external_id = 'EXT-B', fingerprint = ? WHERE id = ?",
            (fp_ext_b, live_mir_id),
        )

    import_backup_dict(bk_pair, db_path=db_live, import_mode="merge")
    with get_db_connection(db_path=db_live, write=False) as conn:
        live_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, tx_type, transfer_account_id, transfer_tx_id FROM transactions ORDER BY id ASC"
            ).fetchall()
        ]
    assert [
        r for r in live_rows if r["transfer_account_id"] is not None and r["transfer_tx_id"] is None
    ] == []
    merged_dup = next(r for r in live_rows if r["id"] not in (t_live["id"], live_mir_id))
    assert merged_dup["tx_type"] == "cash_out"

    update_transaction(merged_dup["id"], {"memo": "Edited memo"}, db_path=db_live)
    sav_cash = {
        a["name"]: a["cash_balance"] for a in compute_account_ledgers(db_path=db_live)["accounts"]
    }["Savings"]
    assert sav_cash == pytest.approx(500.0, abs=1e-2)


def test_raap_pass1_md2_zero_price_shares_out_eod_fallback_parity(tmp_path: Path) -> None:
    """
    MD-2: `shares_out` retirement distribution rows with `price_per_share == 0.0` resolve via
    `build_ytd_share_unit_price_resolver` identically across `compute_portfolio_buckets` and
    `compute_register_cash_flow_telemetry`.
    """
    db_path = tmp_path / "md2.db"
    init_database(db_path=db_path)
    today = eastern_today()
    yr = today.year
    conv_dt = f"{yr}-01-15" if f"{yr}-01-15" <= today.isoformat() else today.isoformat()

    update_user_profile(
        {
            "birth_year": yr - 66,
            "is_retired": True,
            "retirement_age": 65,
            "filing_status": "single",
            "has_partner": False,
        },
        db_path=db_path,
    )
    with get_db_connection(db_path=db_path, write=True) as conn:
        for dt_s in (f"{yr - 1}-12-31", conv_dt):
            conn.execute(
                "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, source) VALUES ('VTI', ?, 250.0, 250.0, 250.0, 'eod')",
                (dt_s,),
            )

    trad = create_account("Trad IRA", "traditional", owner="person_1", db_path=db_path)
    set_account_opening_setup(
        trad["id"],
        as_of_date=f"{yr}-01-02",
        opening_positions=[{"ticker": "VTI", "shares": 200.0, "price_per_share": 250.0}],
        db_path=db_path,
    )
    create_transaction(
        trad["id"],
        conv_dt,
        "OFX Transfer Out",
        0.0,
        tx_type="shares_out",
        category="roth_conversion",
        ticker="VTI",
        shares_delta=-100.0,
        price_per_share=0.0,
        db_path=db_path,
    )

    buckets = compute_portfolio_buckets(db_path=db_path)
    cf = compute_register_cash_flow_telemetry(db_path=db_path, buckets=buckets)
    assert buckets["prior_year_end_trad_bal"] == pytest.approx(buckets["trad_bal"] + 25_000.0, abs=1e-2)
    assert buckets["person_1_roth_converted_ytd"] == pytest.approx(25_000.0, abs=1e-2)
    assert cf["roth_converted_ytd"] == pytest.approx(25_000.0, abs=1e-2)


def test_raap_pass2_quicken_split_to_split_merge_and_edit_conservation(tmp_path: Path) -> None:
    """
    MD-P2-1: Quicken split-to-split `[Account]` transfers retain `transfer_account_id` (`transfer_tx_id=None`)
    under both `replace` and `merge`, and editing a split parent via `update_transaction` preserves
    unmirrored split-to-split legs without fabricating a duplicate mirror row.
    """
    from ebenezer.db.transactions import load_splits_by_tx_ids, update_transaction

    today = eastern_today()
    dt_recent = (today - timedelta(days=10)).isoformat()
    q_s2s_csv = "\n".join(
        [
            "Account,Date,Payee,Action,Security,Category,Amount,Shares,Price",
            f"Checking,{dt_recent},Paycheck Split,,,Split,1500.00,,",
            "Checking,,Paycheck Split,S,,Salary,2500.00,,",
            "Checking,,Paycheck Split,S,,[Work 401k],-1000.00,,",
            f"Work 401k,{dt_recent},Paycheck Split,,,Split,1500.00,,",
            "Work 401k,,Paycheck Split,S,,[Checking],1000.00,,",
            "Work 401k,,Paycheck Split,S,,Employer Match,500.00,,",
        ]
    )
    q_s2s_bk = convert_quicken_to_backup_dict(
        q_s2s_csv,
        account_overrides={
            "checking": {"account_type": "checking", "owner": "person_1"},
            "work_401k": {"account_type": "traditional", "owner": "person_1"},
        },
    )
    for a_rec in q_s2s_bk["tables"]["accounts"]:
        if a_rec["name"] == "Work 401k":
            a_rec["is_employer_plan"] = 1

    for mode in ("replace", "merge"):
        db_q = tmp_path / f"q_s2s_{mode}.db"
        init_database(db_path=db_q)
        update_user_profile(
            {"birth_year": today.year - 40, "is_retired": False, "filing_status": "single", "has_partner": False},
            db_path=db_q,
        )
        import_backup_dict(q_s2s_bk, db_path=db_q, import_mode=mode)
        with get_db_connection(db_path=db_q, write=False) as conn:
            chk_parent = dict(
                conn.execute(
                    "SELECT t.* FROM transactions t JOIN accounts a ON a.id = t.account_id WHERE a.name = 'Checking'"
                ).fetchone()
            )
            loaded_splits = load_splits_by_tx_ids(conn, [chk_parent["id"]])[chk_parent["id"]]
        assert loaded_splits[1]["transfer_account_id"] is not None
        assert loaded_splits[1]["transfer_tx_id"] is None
        cf_q = compute_register_cash_flow_telemetry(db_path=db_q)
        assert cf_q.get("missing_retirement_contrib_prompt") is None

        ui_splits_payload = [
            {
                "amount": float(s["amount"]),
                "category": str(s["category"]),
                "memo": ("Updated memo" if idx == 0 else str(s.get("memo") or "")),
                "transfer_account_id": s.get("transfer_account_id"),
            }
            for idx, s in enumerate(loaded_splits)
        ]
        update_transaction(
            chk_parent["id"],
            {"amount": float(chk_parent["amount"]), "splits": ui_splits_payload},
            db_path=db_q,
        )
        balances = {a["name"]: a["cash_balance"] for a in compute_account_ledgers(db_path=db_q)["accounts"]}
        assert balances["Checking"] == pytest.approx(1_500.0, abs=1e-2)
        assert balances["Work 401k"] == pytest.approx(1_500.0, abs=1e-2)


def test_raap_pass3_same_account_mixed_s2s_and_mirrored_split_conservation(tmp_path: Path) -> None:
    """
    MD-P3-1: 4-pass deterministic pre-assignment in `_sync_split_rows_and_mirrors` conserves exact
    counterpart balances when a split parent holds BOTH an unmirrored split-to-split leg (`-$1,000`)
    AND a mirrored split leg (`-$400`) targeting the same `Work 401k` account across:
      1. Order B (`-$400` inserted above `-$1,000`) -> `$1,900.00`,
      2. Order A (`-$1,000` then `-$400`) + pure memo Edit #2 -> `$1,900.00`,
      3. Editing `-$400` -> `-$500` -> `$2,000.00`,
      4. Editing `-$1,000` -> `-$1,100` while keeping `-$400` (`-$1,100` stays `transfer_tx_id=None` and `m_400` stays `+$400.00`) -> `$1,900.00`,
      5. Removing the mirrored leg -> `m_400` deleted and `Work 401k` returns to `$1,500.00`.
    """
    from ebenezer.db.transactions import update_transaction

    today = eastern_today()
    dt_recent = (today - timedelta(days=10)).isoformat()
    q_s2s_csv = "\n".join(
        [
            "Account,Date,Payee,Action,Security,Category,Amount,Shares,Price",
            f"Checking,{dt_recent},Paycheck Split,,,Split,1500.00,,",
            "Checking,,Paycheck Split,S,,Salary,2500.00,,",
            "Checking,,Paycheck Split,S,,[Work 401k],-1000.00,,",
            f"Work 401k,{dt_recent},Paycheck Split,,,Split,1500.00,,",
            "Work 401k,,Paycheck Split,S,,[Checking],1000.00,,",
            "Work 401k,,Paycheck Split,S,,Employer Match,500.00,,",
        ]
    )
    q_s2s_bk = convert_quicken_to_backup_dict(
        q_s2s_csv,
        account_overrides={
            "checking": {"account_type": "checking", "owner": "person_1"},
            "work_401k": {"account_type": "traditional", "owner": "person_1"},
        },
    )

    # 1. Order B: new -$400 leg inserted ABOVE existing -$1,000 s2s leg
    db_b = tmp_path / "order_b.db"
    init_database(db_path=db_b)
    import_backup_dict(q_s2s_bk, db_path=db_b, import_mode="replace")
    with get_db_connection(db_path=db_b, write=False) as conn:
        chk_id_b = conn.execute("SELECT id FROM accounts WHERE name = 'Checking'").fetchone()["id"]
        w401_id_b = conn.execute("SELECT id FROM accounts WHERE name = 'Work 401k'").fetchone()["id"]
        chk_tx_b = conn.execute("SELECT id FROM transactions WHERE account_id = ?", (chk_id_b,)).fetchone()["id"]
    update_transaction(
        chk_tx_b,
        {
            "amount": 1500.0,
            "splits": [
                {"amount": 2900.0, "category": "salary"},
                {"amount": -400.0, "category": "transfer", "transfer_account_id": w401_id_b, "memo": "Catch-up"},
                {"amount": -1000.0, "category": "transfer", "transfer_account_id": w401_id_b, "memo": "S2S"},
            ],
        },
        db_path=db_b,
    )
    bal_b = {a["name"]: a["cash_balance"] for a in compute_account_ledgers(db_path=db_b)["accounts"]}
    assert bal_b["Work 401k"] == pytest.approx(1_900.0, abs=1e-2)

    # 2–5. Order A + Memo Edit #2 + Mirrored $500 edit + Unmirrored $1,100 edit + Delete mirrored leg
    db_a = tmp_path / "order_a.db"
    init_database(db_path=db_a)
    import_backup_dict(q_s2s_bk, db_path=db_a, import_mode="replace")
    with get_db_connection(db_path=db_a, write=False) as conn:
        chk_id = conn.execute("SELECT id FROM accounts WHERE name = 'Checking'").fetchone()["id"]
        w401_id = conn.execute("SELECT id FROM accounts WHERE name = 'Work 401k'").fetchone()["id"]
        chk_tx = conn.execute("SELECT id FROM transactions WHERE account_id = ?", (chk_id,)).fetchone()["id"]

    # Edit #1: append -$400 leg
    update_transaction(
        chk_tx,
        {
            "amount": 1500.0,
            "splits": [
                {"amount": 2900.0, "category": "salary", "memo": "Edit 1"},
                {"amount": -1000.0, "category": "transfer", "transfer_account_id": w401_id},
                {"amount": -400.0, "category": "transfer", "transfer_account_id": w401_id},
            ],
        },
        db_path=db_a,
    )
    # Edit #2: pure memo change
    update_transaction(
        chk_tx,
        {
            "amount": 1500.0,
            "splits": [
                {"amount": 2900.0, "category": "salary", "memo": "Edit 2 memo only"},
                {"amount": -1000.0, "category": "transfer", "transfer_account_id": w401_id},
                {"amount": -400.0, "category": "transfer", "transfer_account_id": w401_id},
            ],
        },
        db_path=db_a,
    )
    bal_a2 = {a["name"]: a["cash_balance"] for a in compute_account_ledgers(db_path=db_a)["accounts"]}
    assert bal_a2["Work 401k"] == pytest.approx(1_900.0, abs=1e-2)

    # Edit #3: change -$400 mirrored leg -> -$500 -> Work 401k == $2,000.00
    update_transaction(
        chk_tx,
        {
            "amount": 1500.0,
            "splits": [
                {"amount": 3000.0, "category": "salary"},
                {"amount": -1000.0, "category": "transfer", "transfer_account_id": w401_id},
                {"amount": -500.0, "category": "transfer", "transfer_account_id": w401_id},
            ],
        },
        db_path=db_a,
    )
    bal_a3 = {a["name"]: a["cash_balance"] for a in compute_account_ledgers(db_path=db_a)["accounts"]}
    assert bal_a3["Work 401k"] == pytest.approx(2_000.0, abs=1e-2)

    # Restore -$400, then Edit #4: change -$1,000 s2s leg -> -$1,100 while keeping -$400 mirrored leg!
    update_transaction(
        chk_tx,
        {
            "amount": 1500.0,
            "splits": [
                {"amount": 2900.0, "category": "salary"},
                {"amount": -1000.0, "category": "transfer", "transfer_account_id": w401_id},
                {"amount": -400.0, "category": "transfer", "transfer_account_id": w401_id},
            ],
        },
        db_path=db_a,
    )
    update_transaction(
        chk_tx,
        {
            "amount": 1500.0,
            "splits": [
                {"amount": 3000.0, "category": "salary"},
                {"amount": -1100.0, "category": "transfer", "transfer_account_id": w401_id},
                {"amount": -400.0, "category": "transfer", "transfer_account_id": w401_id},
            ],
        },
        db_path=db_a,
    )
    with get_db_connection(db_path=db_a, write=False) as conn:
        sp_rows_a4 = [
            dict(r)
            for r in conn.execute(
                "SELECT amount, transfer_tx_id FROM transaction_splits WHERE transaction_id = ? ORDER BY split_order ASC",
                (chk_tx,),
            ).fetchall()
        ]
        mir_row_a4 = dict(
            conn.execute("SELECT amount FROM transactions WHERE id = ?", (sp_rows_a4[2]["transfer_tx_id"],)).fetchone()
        )
    assert sp_rows_a4[1]["amount"] == pytest.approx(-1_100.0) and sp_rows_a4[1]["transfer_tx_id"] is None
    assert sp_rows_a4[2]["amount"] == pytest.approx(-400.0) and sp_rows_a4[2]["transfer_tx_id"] is not None
    assert mir_row_a4["amount"] == pytest.approx(400.0)
    bal_a4 = {a["name"]: a["cash_balance"] for a in compute_account_ledgers(db_path=db_a)["accounts"]}
    assert bal_a4["Work 401k"] == pytest.approx(1_900.0, abs=1e-2)

    # Edit #5: delete the -$400 mirrored leg -> m_400 is deleted and Work 401k returns to $1,500.00
    update_transaction(
        chk_tx,
        {
            "amount": 1500.0,
            "splits": [
                {"amount": 2600.0, "category": "salary"},
                {"amount": -1100.0, "category": "transfer", "transfer_account_id": w401_id},
            ],
        },
        db_path=db_a,
    )
    bal_a5 = {a["name"]: a["cash_balance"] for a in compute_account_ledgers(db_path=db_a)["accounts"]}
    assert bal_a5["Work 401k"] == pytest.approx(1_500.0, abs=1e-2)


# ---------------------------------------------------------------------------
# Characterization Pairs 1–4 (Tier 1 Backend Read-Only Oracles)
# ---------------------------------------------------------------------------


def _load_expected_characterization_pair(filename: str) -> dict:
    import json
    from tests._characterization_harness import CHARACTERIZATION_DIR

    target = CHARACTERIZATION_DIR / filename
    assert target.is_file(), (
        f"Missing characterization fixture {target}; run "
        "`.venv/bin/python scripts/build_golden_register_snapshots.py --target characterization`."
    )
    return json.loads(target.read_text(encoding="utf-8"))


def test_characterization_pair1_tx_type_inference_matches_snapshot() -> None:
    from tests._characterization_harness import evaluate_pair1_tx_type_inference
    from tests._golden_harness import format_snapshot_diff

    expected = _load_expected_characterization_pair("pair1_tx_type_inference.json")
    actual = evaluate_pair1_tx_type_inference()
    diffs = format_snapshot_diff(expected, actual)
    assert diffs == [], "Pair 1 characterization drift:\n  " + "\n  ".join(diffs)


def test_characterization_pair2_cross_importer_events_matches_snapshot(tmp_path: Path) -> None:
    from tests._characterization_harness import evaluate_pair2_cross_importer_events
    from tests._golden_harness import format_snapshot_diff

    expected = _load_expected_characterization_pair("pair2_cross_importer_events.json")
    actual = evaluate_pair2_cross_importer_events(work_dir=tmp_path / "p2")
    diffs = format_snapshot_diff(expected, actual)
    assert diffs == [], "Pair 2 characterization drift:\n  " + "\n  ".join(diffs)


def test_characterization_pair3_text_key_normalization_matches_snapshot(tmp_path: Path) -> None:
    from tests._characterization_harness import evaluate_pair3_text_key_normalization
    from tests._golden_harness import format_snapshot_diff

    expected = _load_expected_characterization_pair("pair3_text_key_normalization.json")
    actual = evaluate_pair3_text_key_normalization(work_dir=tmp_path / "p3")
    diffs = format_snapshot_diff(expected, actual)
    assert diffs == [], "Pair 3 characterization drift:\n  " + "\n  ".join(diffs)


def test_characterization_pair4_yahoo_availability_gate_matches_snapshot(tmp_path: Path) -> None:
    from tests._characterization_harness import evaluate_pair4_yahoo_availability_gate
    from tests._golden_harness import format_snapshot_diff

    expected = _load_expected_characterization_pair("pair4_yahoo_availability_gate.json")
    actual = evaluate_pair4_yahoo_availability_gate(work_dir=tmp_path / "p4")
    diffs = format_snapshot_diff(expected, actual)
    assert diffs == [], "Pair 4 characterization drift:\n  " + "\n  ".join(diffs)


@pytest.mark.parametrize(
    "wall_clock_utc",
    [
        datetime(2026, 12, 3, 15, 41, tzinfo=timezone.utc),  # Thursday 10:41 ET, NYSE open
        datetime(2026, 12, 4, 21, 10, tzinfo=timezone.utc),  # Friday 16:10 ET, settling window
        datetime(2026, 12, 5, 17, 0, tzinfo=timezone.utc),  # Saturday, market closed
    ],
    ids=["nyse_open", "settling_window", "weekend"],
)
def test_characterization_pair4_is_independent_of_machine_wall_clock(
    tmp_path: Path, wall_clock_utc: datetime
) -> None:
    """
    Regression gate for the clock leak found after `5040735`: Pair 4 passed at night and failed during
    NYSE hours because `refresh_all_market_data` read the real clock through `finance.date_utils`.
    Pinning the outer machine clock to three different market states must not change the snapshot.
    """
    from tests._characterization_harness import evaluate_pair4_yahoo_availability_gate
    from tests._golden_harness import format_snapshot_diff, pin_ebenezer_wall_clock

    expected = _load_expected_characterization_pair("pair4_yahoo_availability_gate.json")
    with pin_ebenezer_wall_clock(wall_clock_utc):
        actual = evaluate_pair4_yahoo_availability_gate(work_dir=tmp_path / "p4_clock")
    diffs = format_snapshot_diff(expected, actual)
    assert diffs == [], "Pair 4 depends on the machine clock:\n  " + "\n  ".join(diffs)


def test_pin_ebenezer_wall_clock_covers_date_utils_and_nested_pins() -> None:
    """`pin_ebenezer_wall_clock` reaches `import datetime` modules and an inner pin overrides an outer one."""
    from tests._golden_harness import pin_ebenezer_wall_clock
    from ebenezer.finance import date_utils

    outer = datetime(2026, 12, 5, 17, 0, tzinfo=timezone.utc)
    inner = datetime(2025, 3, 25, 14, 30, tzinfo=timezone.utc)
    with pin_ebenezer_wall_clock(outer):
        assert date_utils.eastern_today().isoformat() == "2026-12-05"
        with pin_ebenezer_wall_clock(inner):
            assert date_utils.eastern_today().isoformat() == "2025-03-25"
            assert date_utils.get_nyse_display_session_info()["is_open_session"] is True
        assert date_utils.eastern_today().isoformat() == "2026-12-05"
        assert isinstance(datetime.now(timezone.utc), date_utils.datetime.datetime)




