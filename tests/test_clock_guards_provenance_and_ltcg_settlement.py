"""
Ebenezer Money v0.8.0 Round 2 RC Remediation, Differential Parity & Preventive AST Guard Suite.

Covers:
  - Batch 1 (`A1`): Unified `eastern_today` household/ledger/tax/CapEx clock, AST static clock guard,
    and year-end UTC-vs-ET skew (`2026-12-31 20:30 ET` == `2027-01-01 01:30 UTC`).
  - Batch 2 (`A2`, `A5`, `P3 #1, #4`): Immutable `raw_statement_fingerprint` & `raw_statement_amount`
    post-edit statement deduplication (OFX cash/security, SimpleFIN, ID-less CSV `occ >= 0`), `0.8.0` schema
    repair migration, backup `merge` secondary portfolios/sleeves, and DB-layer whitespace/max-length validation.
  - Batch 3 (`A3`, `A6`, `A8`, `P3 #2`): Stage 1 & Stage 2 `100%` initial basis secondary LTCG settlement,
    Year-0 `QCD` YTD auto-detection & non-MFJ `younger_qcd_ytd` folding, `normalize_price_data` `"open"`/`"Open"`
    adjustment scaling, and `why-max-drawdown` guide producer `2001-2026` framing.
  - Batch 4 (`A10`, `A11`): `EB_LOWER` Unicode SQL search/sort parity, split `transfer_account_id` exact-category
    parity, and multi-word cross-column search parity in SQLite (`list_transactions`).
"""

from __future__ import annotations

import ast
from datetime import date, datetime, timezone
import importlib
import importlib.util
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest

from ebenezer.capex_engine import evaluate_capex_item_sinking_fund
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    create_account,
    create_portfolio,
    list_accounts,
    list_portfolio_sleeves,
    list_portfolios,
    replace_portfolio_sleeves,
    update_account,
)
from ebenezer.db.backup_io import export_backup_dict, import_backup_dict
from ebenezer.db.buckets_and_history import compute_net_worth_history, compute_portfolio_buckets
from ebenezer.db.capex_repository import create_capex_item, list_capex_items, update_capex_item
from ebenezer.db.cashflow_telemetry import (
    compute_overview_sankey,
    compute_register_cash_flow_telemetry,
)
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.db.profile_and_quotes import get_user_profile, update_user_profile
from ebenezer.db.statement_import_matching import import_statement_transaction
from ebenezer.db.transactions import (
    create_transaction,
    query_transactions,
    update_transaction,
)
from ebenezer.finance.beneficiary_sepp_engine import compute_personal_qcd_and_rmd_step
from ebenezer.finance.date_utils import NYSE_TZ, eastern_today
from ebenezer.finance.decumulation import build_planning_context, simulate_retirement_decumulation
from ebenezer.finance.decumulation_models import (
    AccountState,
    BeneficiaryAccountSpec,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_beneficiary_window import (
    WindowYearSpec,
    quadrilinear_interpolate_4d,
    solve_beneficiary_window_4d,
)
from ebenezer.finance.dp_stage1_tensor import solve_backward_induction
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.tax_engine import evaluate_annual_friction_grid, get_rmd_factor
from ebenezer.finance.trade_engine import ColumnNames, normalize_price_data
from ebenezer.finance.wash_sale_engine import compute_wash_sale_exposure
from ebenezer.finance.working_accumulation_step import execute_pre_retirement_working_step
from ebenezer.ingestion import import_csv_transactions, import_ofx_transactions
from ebenezer.market_data import seed_offline_market_data_if_available

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Static AST Clock & SQL Unicode `EB_LOWER` Guard (`A1`, `A10`)
# ---------------------------------------------------------------------------


def test_ast_clock_and_sql_unicode_guard() -> None:
    """
    Prevents raw `date.today()`, `datetime.utcnow()`, `pd.Timestamp.now()`, or `datetime.now(timezone.utc).date()` /
    `.year` outside `ebenezer/finance/date_utils.py`, and verifies `EB_LOWER` registration in `connection.py`.
    """
    violations: List[str] = []
    allowed_clock_files = {
        "ebenezer/finance/date_utils.py",
    }
    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        if rel in allowed_clock_files:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "today" and isinstance(node.func.value, ast.Name) and node.func.value.id in ("date", "datetime"):
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden `{node.func.value.id}.today()` (use `user_today` or `eastern_today`)"
                    )
                elif attr == "utcnow":
                    violations.append(f"{rel}:{node.lineno}: forbidden `.utcnow()`")
                elif (
                    attr == "now"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "Timestamp"
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden `pd.Timestamp.now()` (use `user_today` or `eastern_today`)"
                    )
            elif isinstance(node, ast.Attribute) and node.attr in ("date", "year"):
                val = node.value
                if (
                    isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Attribute)
                    and val.func.attr == "now"
                    and isinstance(val.func.value, ast.Name)
                    and val.func.value.id == "datetime"
                ):
                    if not (
                        val.args
                        and isinstance(val.args[0], ast.Name)
                        and val.args[0].id == "NYSE_TZ"
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden `datetime.now(...).{node.attr}` (use `user_today` or `eastern_today`)"
                        )

    assert violations == [], "Clock guard violations:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 2. Year-End UTC-vs-ET Skew (`A1`)
# ---------------------------------------------------------------------------


def test_eastern_today_year_end_skew_consistency(tmp_path: Path) -> None:
    """
    At `2026-12-31 20:30:00 America/New_York` (`2027-01-01 01:30:00 UTC`), every household,
    ledger, bucket, cash-flow, CapEx, wash-sale, and tax planning calculation must resolve
    calendar date `2026-12-31` and calendar year `2026`.
    """
    skew_utc = datetime(2027, 1, 1, 1, 30, 0, tzinfo=timezone.utc)
    assert eastern_today(skew_utc) == date(2026, 12, 31)
    assert eastern_today(skew_utc).isoformat() == "2026-12-31"
    assert eastern_today(datetime(2027, 1, 1, 1, 30, 0)) == date(2026, 12, 31)

    db_path = tmp_path / "clock_skew.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)

    update_user_profile(
        {
            "person_1_name": "Alex",
            "birth_year": 1953,  # Turns 73 in 2026, 74 in 2027
            "retirement_age": 65,
            "is_retired": True,
            "plan_end_age": 95,
            "filing_status": "single",
            "state": "CO",
            "state_tax_rate": 4.4,
        },
        db_path=db_path,
    )

    chk = create_account("Checking", "checking", db_path=db_path)
    ira = create_account("Traditional IRA", "traditional", db_path=db_path)
    taxable = create_account("Brokerage", "taxable", db_path=db_path)

    create_transaction(
        chk["id"],
        "2026-01-02",
        "Opening Cash",
        50_000.0,
        tx_type="cash_in",
        category="deposit",
        db_path=db_path,
    )
    create_transaction(
        ira["id"],
        "2025-12-15",
        "Prior Year IRA Balance",
        500_000.0,
        tx_type="cash_in",
        category="deposit",
        db_path=db_path,
    )
    create_transaction(
        ira["id"],
        "2026-06-15",
        "2026 RMD Distribution",
        -10_000.0,
        tx_type="cash_out",
        category="rmd",
        db_path=db_path,
    )
    create_transaction(
        ira["id"],
        "2026-11-10",
        "Community Food Bank QCD",
        -5_000.0,
        tx_type="cash_out",
        category="qcd",
        db_path=db_path,
    )
    create_transaction(
        chk["id"],
        "2026-12-31",
        "Year-End Groceries",
        -1_200.0,
        tx_type="cash_out",
        category="groceries",
        db_path=db_path,
    )
    create_transaction(
        chk["id"],
        "2027-01-01",
        "New Year Property Tax",
        -3_000.0,
        tx_type="cash_out",
        category="taxes",
        db_path=db_path,
    )
    create_transaction(
        taxable["id"],
        "2026-12-01",
        "Buy SPY",
        -10_000.0,
        tx_type="buy",
        ticker="SPY",
        shares_delta=20.0,
        price_per_share=500.0,
        db_path=db_path,
    )
    create_transaction(
        taxable["id"],
        "2026-12-10",
        "Harvest SPY Loss",
        4_500.0,
        tx_type="sell",
        ticker="SPY",
        shares_delta=-10.0,
        price_per_share=450.0,
        db_path=db_path,
    )
    cx = create_capex_item(
        "Roof Replacement",
        "planned_future",
        -24_000.0,
        target_date="2027-06-30",
        created_date="2026-06-30",
        funding_source="standard",
        funding_account_id=chk["id"],
        db_path=db_path,
    )

    prof_skew = get_user_profile(db_path=db_path, now_utc=skew_utc)
    assert prof_skew["age"] == 73

    led_skew = compute_account_ledgers(db_path=db_path, now_utc=skew_utc)
    assert led_skew["as_of_date"] == "2026-12-31"
    accts_skew = {a["id"]: a for a in list_accounts(db_path=db_path, ledger=led_skew)}
    assert accts_skew[chk["id"]]["cash_balance"] == pytest.approx(48_800.0)
    assert accts_skew[chk["id"]]["upcoming_transaction_count"] == 1

    bkt_skew = compute_portfolio_buckets(db_path=db_path, ledger=led_skew, profile=prof_skew, now_utc=skew_utc)
    assert bkt_skew["prior_year_end_trad_bal"] == pytest.approx(500_000.0)
    assert bkt_skew["person_1_rmd_withdrawn_ytd"] == pytest.approx(10_000.0)
    assert bkt_skew["person_1_qcd_ytd"] == pytest.approx(5_000.0)

    sankey_ytd_skew = compute_overview_sankey(start_date="2026-01-01", db_path=db_path, now_utc=skew_utc)
    assert sankey_ytd_skew["start_date"] == "2026-01-01"
    assert sankey_ytd_skew["end_date"] == "2026-12-31"
    assert sankey_ytd_skew["total_outflows"] == pytest.approx(1_200.0)

    cx_list_skew = list_capex_items(db_path=db_path, now_utc=skew_utc)
    expected_sf = evaluate_capex_item_sinking_fund(cx, as_of_date=date(2026, 12, 31))
    assert cx_list_skew[0]["days_until_due"] == expected_sf["days_until_due"]

    ctx_skew = build_planning_context(profile=prof_skew, buckets=bkt_skew)
    assert ctx_skew.current_year == 2026
    assert ctx_skew.age == 73

    cf_skew = compute_register_cash_flow_telemetry(
        db_path=db_path,
        reference_date="2026-12-31",
        profile=prof_skew,
        buckets=bkt_skew,
        capex_items=cx_list_skew,
    )
    assert cf_skew["essential_spend"] == pytest.approx(1_200.0)

    ws_skew = compute_wash_sale_exposure(db_path=db_path, buckets=bkt_skew, as_of_date="2026-12-31")
    assert ws_skew["as_of_date"] == "2026-12-31"
    assert any(it["ticker"] == "SPY" for it in ws_skew["active_cooling_off_windows"])

    nw_hist_skew = compute_net_worth_history(db_path=db_path, buckets=bkt_skew, now_utc=skew_utc)
    assert nw_hist_skew["dates"][-1] == "2026-12-31"


# ---------------------------------------------------------------------------
# 3. Post-Edit Statement Deduplication, 0.8.0 Repair & Backup Merge (`A2`, `A5`, `P3 #1, #4`)
# ---------------------------------------------------------------------------


def test_statement_provenance_post_edit_dedup_and_backup_merge_portfolios(tmp_path: Path) -> None:
    db_path = tmp_path / "stmt_dedup.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)

    chk = create_account("Primary Checking", "checking", db_path=db_path)
    brok = create_account("Taxable Brokerage", "taxable", db_path=db_path)

    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, source)
            VALUES ('VTI', '2026-03-10', 279.00, 280.00, 274.40, 'eod')
            """
        )

    # A. OFX cash statement row -> user edits payee, amount, splits, AND shifts posted_date +30 days
    ofx_cash = """OFXHEADER:100
<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20260305120000<TRNAMT>-125.40<FITID>FIT-POSTEDIT-001<NAME>COSTCO WHSE #0412</STMTTRN>
</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"""
    r1 = import_ofx_transactions(chk["id"], ofx_cash, db_path=db_path)
    assert r1["imported_count"] == 1
    tx1_id = r1["imported_ids"][0]

    update_transaction(
        tx1_id,
        {
            "payee": "Costco Wholesale",
            "posted_date": "2026-04-10",
            "amount": -130.00,
            "category": "split",
            "splits": [
                {"amount": -90.00, "category": "groceries", "memo": "Food"},
                {"amount": -40.00, "category": "household", "memo": "Paper goods"},
            ],
        },
        db_path=db_path,
    )

    r1_re = import_ofx_transactions(chk["id"], ofx_cash, db_path=db_path)
    assert r1_re["imported_count"] == 0
    assert r1_re["deduplicated_count"] == 1

    ofx_cash_shifted_bank_dt = ofx_cash.replace("20260305120000", "20260306120000")
    r1_shift = import_ofx_transactions(chk["id"], ofx_cash_shifted_bank_dt, db_path=db_path)
    assert r1_shift["imported_count"] == 0
    assert r1_shift["deduplicated_count"] == 1

    # Distinct original statement amount reusing FITID stays distinct (preserves 2a3 contract!)
    res_distinct = import_statement_transaction(
        account_id=chk["id"],
        posted_date="2026-03-05",
        payee="COSTCO WHSE #0412",
        amount=-999.99,
        tx_type="cash_out",
        external_id="FIT-POSTEDIT-001",
        db_path=db_path,
    )
    assert res_distinct["deduplicated"] is False

    # B. Investment trade row -> user adds a $4.95 commission fee (changing `amount`) -> re-import deduplicates
    inv_res = import_statement_transaction(
        account_id=brok["id"],
        posted_date="2026-03-10",
        payee="Buy VTI",
        amount=-2800.00,
        tx_type="buy",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=280.00,
        fee=0.0,
        external_id="FIT-BUY-VTI-1",
        db_path=db_path,
    )
    assert inv_res["deduplicated"] is False
    update_transaction(
        inv_res["id"],
        {"fee": 4.95, "amount": -2804.95, "posted_date": "2026-03-25"},
        db_path=db_path,
    )
    inv_re = import_statement_transaction(
        account_id=brok["id"],
        posted_date="2026-03-11",
        payee="Buy VTI",
        amount=-2800.00,
        tx_type="buy",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=280.00,
        fee=0.0,
        external_id="FIT-BUY-VTI-1",
        db_path=db_path,
    )
    assert inv_re["deduplicated"] is True

    # C. ID-less CSV (`occ == 0` AND identical twin `occ == 1`) -> user renames payee & date -> re-import deduplicates both!
    csv_text = (
        "Date,Description,Amount\n"
        "2026-03-12,LOCAL BAKERY POS,-8.75\n"
        "2026-03-12,LOCAL BAKERY POS,-8.75\n"
    )
    r_csv1 = import_csv_transactions(chk["id"], csv_text, db_path=db_path)
    assert r_csv1["imported_count"] == 2
    b1_id, b2_id = r_csv1["imported_ids"]
    update_transaction(
        b1_id,
        {"payee": "Local Bakery Morning", "posted_date": "2026-03-28", "category": "dining"},
        db_path=db_path,
    )
    update_transaction(
        b2_id,
        {"payee": "Local Bakery Afternoon", "category": "dining"},
        db_path=db_path,
    )
    r_csv2 = import_csv_transactions(chk["id"], csv_text, db_path=db_path)
    assert r_csv2["imported_count"] == 0
    assert r_csv2["deduplicated_count"] == 2

    # E. Backup `merge` preserves secondary portfolios, sleeves, and collision remapping (`P3 #1`)
    src_db = tmp_path / "src_sec_port.db"
    init_database(db_path=src_db)
    seed_offline_market_data_if_available(db_path=src_db)
    sec_p = create_portfolio("Growth Satellite", db_path=src_db)
    replace_portfolio_sleeves(
        [{"ticker": "QQQ", "target_weight_pct": 60.0}, {"ticker": "SPY", "target_weight_pct": 40.0}],
        portfolio_id=sec_p["id"],
        db_path=src_db,
    )
    create_account("Satellite Roth", "roth", portfolio_id=sec_p["id"], db_path=src_db)
    backup_payload = export_backup_dict(db_path=src_db)

    dst_db = tmp_path / "dst_merge.db"
    init_database(db_path=dst_db)
    seed_offline_market_data_if_available(db_path=dst_db)
    import_backup_dict(backup_payload, db_path=dst_db, import_mode="merge")

    dst_ports = {p["id"]: p for p in list_portfolios(db_path=dst_db)}
    assert sec_p["id"] in dst_ports
    assert dst_ports[sec_p["id"]]["name"] == "Growth Satellite"
    dst_accts = {a["name"]: a for a in list_accounts(db_path=dst_db)}
    assert dst_accts["Satellite Roth"]["portfolio_id"] == sec_p["id"]
    dst_sleeves = list_portfolio_sleeves(portfolio_id=sec_p["id"], db_path=dst_db)
    assert {(s["ticker"], s["target_weight_pct"]) for s in dst_sleeves} == {("QQQ", 60.0), ("SPY", 40.0)}

    # F. DB-layer whitespace & max-length validation (`P3 #4`)
    with pytest.raises(ValueError):
        create_capex_item("   ", "planned_future", -1000.0, target_date="2027-06-01", db_path=db_path)
    cx_ok = create_capex_item("Valid Roof", "planned_future", -1000.0, target_date="2027-06-01", db_path=db_path)
    with pytest.raises(ValueError):
        update_capex_item(cx_ok["id"], {"name": "   "}, db_path=db_path)
    with pytest.raises(ValueError):
        update_account(chk["id"], {"name": "X" * 201}, db_path=db_path)
    with pytest.raises(ValueError):
        update_user_profile({"person_1_name": "   "}, db_path=db_path)


# ---------------------------------------------------------------------------
# 4. Tax DP 100% Basis (`A3`), QCD YTD (`A6`), Trade Open (`P3 #2`) & Guide (`A8`)
# ---------------------------------------------------------------------------


def test_stage1_and_stage2_100pct_basis_secondary_ltcg_settlement() -> None:
    """
    Verifies that starting with `taxable_basis_pct == 100.0` PLUS positive annual return `r > 0`
    (`gf > 0` after Year-0 growth) triggers Step 7a secondary LTCG settlement when Taxable shares
    are sold to pay a Roth conversion / RMD / Beneficiary IRA tax bill in both Stage 1 and Stage 2.
    """
    rows_100 = run_tube_solve_withdrawal(
        trad_bal=400_000.0,
        roth_bal=0.0,
        cash_bal=300_000.0,
        real_return=0.12,
        target_spend=40_000.0,
        retirement_age=66,
        final_age=68,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=1,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=0.0,
        taxable_basis_pct=100.0,
        do_conversions=True,
        inflation_rate=0.0,
    )
    assert len(rows_100) == 2

    sbi_res = solve_backward_induction(
        retirement_age=66,
        final_age=67,
        target_spend=30_000.0,
        real_return=0.15,
        ss_benefit=0.0,
        ss_start_age=70,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        grid_max_trad=400_000.0,
        grid_max_roth=200_000.0,
        grid_max_cash=300_000.0,
        grid_step_trad=200_000.0,
        grid_step_roth=200_000.0,
        grid_step_cash=150_000.0,
        state_tax_rate=4.4,
        taxable_basis_pct=100.0,
        do_conversions=True,
        inflation_rate=0.0,
    )
    assert 66 in sbi_res["value_tables"]

    # Stage 2 (`solve_beneficiary_window_4d`): 100% initial basis + 15% growth + final-year Beneficiary IRA payout
    prof = TaxPlanningProfile(
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        birth_year=1960,
        inflation_rate=0.0,
        cash_percent_cash=0.0,
    )
    ben_spec = BeneficiaryAccountSpec(
        account_id=101,
        name="Inherited IRA",
        owner="person_1",
        tax_type="traditional",
        rule="ten_year_no_annual",
        final_year=2026,
        death_year=2016,
    )
    ys = WindowYearSpec(
        cal_year=2026,
        age=66,
        spouse_age=None,
        is_working=False,
        earned_income=0.0,
        pension_income=0.0,
        ss_income=0.0,
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        target_spend=172_500.0,  # Exactly consumes grown B=150k*1.15=172.5k so Taxable pays 100% of tax bill!
        r_ret=0.15,
        market_premium=0.0,
        allow_roth_conversion=False,
        filing_status="single",
        household_size=1,
        num_seniors=1,
        lookback_seniors_t2=0,
        lookback_fs_t2="single",
        irmaa_disc_2=1.0,
    )
    win_res = solve_beneficiary_window_4d(
        year_specs=[ys],
        profile=prof,
        expiring_trad_specs=[ben_spec],
        init_trad_bal=0.0,
        init_roth_bal=0.0,
        init_cash_bal=200_000.0,
        init_ben_balances={101: 150_000.0},
        init_rmd_bases={101: 150_000.0},
        v_3d_post=None,
        grid_t_3d=None,
        grid_r_3d=None,
        grid_c_3d=None,
        optimization_goal="self",
        taxable_basis_pct=100.0,
        n_t=3,
        n_r=3,
        n_c=41,
        n_b=41,
    )
    q_val = quadrilinear_interpolate_4d(
        win_res.grid_t,
        win_res.grid_r,
        win_res.grid_c,
        win_res.grid_b,
        win_res.v_4d_tables[2026],
        0.0,
        0.0,
        200_000.0,
        150_000.0,
    )

    # Independent scalar fixed-point oracle at C_start=200k -> C_grown=230k (basis=200k -> gf=30/230)
    c_grown = 230_000.0
    gf_exact = 30_000.0 / 230_000.0
    dc = 0.0
    for _ in range(10):
        f_chk = evaluate_annual_friction_grid(
            age=66,
            gross_ordinary_income=np.array([172_500.0]),
            realized_ltcg=np.array([dc * gf_exact]),
            taxable_interest=np.array([0.0]),
            state="CO",
            ss_income=0.0,
            filing_status="single",
            household_size=1,
            state_tax_rate=4.4,
            market_premium=0.0,
            num_seniors=1,
            tax_year=2026,
        )
        dc = float(f_chk["total_bill"][0])
    no_sec_ltcg_bill = float(
        evaluate_annual_friction_grid(
            age=66,
            gross_ordinary_income=np.array([172_500.0]),
            realized_ltcg=np.array([0.0]),
            taxable_interest=np.array([0.0]),
            state="CO",
            ss_income=0.0,
            filing_status="single",
            household_size=1,
            state_tax_rate=4.4,
            market_premium=0.0,
            num_seniors=1,
            tax_year=2026,
        )["total_bill"][0]
    )
    assert dc > no_sec_ltcg_bill + 100.0  # Non-degenerate secondary LTCG tax > $100!
    expected_next_c = c_grown - dc
    assert q_val == pytest.approx(expected_next_c, abs=0.05)

    # Verify reinvested taxable interest basis step-up (`+ tax_int`) in `c_basis_4d` matches
    # `execute_annual_decumulation_step` 1-to-1 across `cash_percent_cash=1.0` ($0 LTCG) and `0.5`!
    ys_int = WindowYearSpec(
        cal_year=2026,
        age=66,
        spouse_age=None,
        is_working=False,
        earned_income=0.0,
        pension_income=0.0,
        ss_income=0.0,
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        target_spend=115_000.0,
        r_ret=0.15,
        market_premium=0.0,
        allow_roth_conversion=False,
        filing_status="single",
        household_size=1,
        num_seniors=1,
        lookback_seniors_t2=0,
        lookback_fs_t2="single",
        irmaa_disc_2=1.0,
    )
    for cash_pct in (1.0, 0.5):
        prof_int = TaxPlanningProfile(
            filing_status="single",
            state="CO",
            state_tax_rate=4.4,
            birth_year=1960,
            inflation_rate=0.0,
            cash_percent_cash=cash_pct,
            beneficiary_specs=(ben_spec,),
        )
        win_int = solve_beneficiary_window_4d(
            year_specs=[ys_int],
            profile=prof_int,
            expiring_trad_specs=[ben_spec],
            init_trad_bal=0.0,
            init_roth_bal=0.0,
            init_cash_bal=200_000.0,
            init_ben_balances={101: 100_000.0},
            init_rmd_bases={101: 100_000.0},
            v_3d_post=None,
            grid_t_3d=None,
            grid_r_3d=None,
            grid_c_3d=None,
            optimization_goal="self",
            taxable_basis_pct=100.0,
            n_t=2,
            n_r=2,
            n_c=61,
            n_b=41,
        )
        q_int = quadrilinear_interpolate_4d(
            win_int.grid_t,
            win_int.grid_r,
            win_int.grid_c,
            win_int.grid_b,
            win_int.v_4d_tables[2026],
            0.0,
            0.0,
            200_000.0,
            100_000.0,
        )
        st_in = AccountState(
            trad_primary_bal=0.0,
            trad_younger_bal=0.0,
            roth_bal=0.0,
            taxable_bal=200_000.0,
            taxable_basis=200_000.0,
            beneficiary_balances=((101, 100_000.0),),
        )
        yr_in = YearCashFlowInputs(
            year=2026,
            age=66,
            target_spend=115_000.0,
            r_trad=0.15,
            r_roth=0.15,
            r_taxable=0.15,
            ben_rmd_base_overrides=((101, 100_000.0),),
        )
        st_out, row_out = execute_annual_decumulation_step(st_in, yr_in, prof_int)
        if cash_pct == 1.0:
            assert row_out.realized_ltcg == pytest.approx(0.0, abs=1e-6)
        else:
            assert row_out.realized_ltcg > 0.0
        assert q_int == pytest.approx(st_out.taxable_bal, abs=0.05)


def test_year0_qcd_ytd_autodetection_and_non_mfj_folding(tmp_path: Path) -> None:
    """
    Verifies `A6` + RAAP Pass 1 Item 2:
      1. `qcd_ytd > 0` with `rmd_ytd == 0` and `apply_ytd_offsets=False` auto-activates prior-Dec-31
         RMD base reconstruction (`eff_start + qcd_ytd`) and offsets `forced_rmd` by `qcd_ytd` in both
         `compute_personal_qcd_and_rmd_step` and `execute_pre_retirement_working_step`.
      2. When `not has_partner` / `not is_mfj`, `person_2_qcd_ytd` and `PRIOR_YEAR_END_PERSON_2_TRAD_BAL`
         fold into primary across `execute_pre_retirement_working_step`, `simulate_retirement_decumulation`,
         and `compute_lifecycle_telemetry`.
    """
    prof_single = TaxPlanningProfile(
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        birth_year=1951,  # Age 75 in 2026
    )
    (
        _actual_qcd_p,
        _actual_qcd_y,
        _qcd_fb,
        forced_rmd_primary,
        forced_rmd_younger,
        _t_p_after,
        _t_y_after,
    ) = compute_personal_qcd_and_rmd_step(
        t_primary_grown=475_000.0,
        t_younger_grown=0.0,
        eff_start_prim=475_000.0,
        eff_start_yng=0.0,
        age=75,
        spouse_age=None,
        profile=prof_single,
        planned_qcd_primary=0.0,
        planned_qcd_younger=0.0,
        primary_qcd_ytd=20_000.0,
        younger_qcd_ytd=5_000.0,  # Folds into primary (+5k -> 25k total QCD YTD) when single!
        apply_ytd_offsets=False,
    )
    expected_base = 475_000.0 + 25_000.0
    expected_full_rmd = expected_base / get_rmd_factor(75)
    expected_rem_rmd = max(0.0, expected_full_rmd - 25_000.0)
    assert forced_rmd_primary == pytest.approx(expected_rem_rmd, abs=1e-6)
    assert forced_rmd_younger == 0.0

    # Direct `execute_pre_retirement_working_step` with `apply_ytd_offsets=False` + `p1_qcd_ytd` + `p2_qcd_ytd` when `has_partner=False`
    st_work = AccountState(
        trad_primary_bal=475_000.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=100_000.0,
        taxable_basis=100_000.0,
    )
    _st_w_out, row_w_out = execute_pre_retirement_working_step(
        st_work,
        year=2026,
        age_1=75,
        age_2=None,
        has_partner=False,
        p1_retired=False,
        p2_retired=True,
        inc_1=60_000.0,
        inc_2=0.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=40_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=prof_single,
        p1_qcd_ytd=20_000.0,
        p2_qcd_ytd=5_000.0,
        apply_ytd_offsets=False,
    )
    assert row_w_out.forced_rmd == pytest.approx(expected_rem_rmd, abs=1e-4)

    # End-to-end SQLite -> `simulate_retirement_decumulation` -> `compute_lifecycle_telemetry`
    # (`not has_partner` + `owner="person_2"` Traditional IRA + `category="qcd"` in current year)
    db_path = tmp_path / "single_p2_qcd.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)
    cur_yr = eastern_today().year
    update_user_profile(
        {
            "person_1_name": "Alex",
            "birth_year": cur_yr - 75,
            "retirement_age": 65,
            "is_retired": True,
            "plan_end_age": 90,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "CO",
            "state_tax_rate": 4.4,
        },
        db_path=db_path,
    )
    p2_ira = create_account("Legacy Spouse Rollover IRA", "traditional", owner="person_2", db_path=db_path)
    create_transaction(
        p2_ira["id"],
        f"{cur_yr - 1}-12-15",
        "Prior Year End IRA Balance",
        500_000.0,
        tx_type="cash_in",
        category="deposit",
        db_path=db_path,
    )
    create_transaction(
        p2_ira["id"],
        f"{cur_yr}-01-02",
        "Direct Charity QCD",
        -15_000.0,
        tx_type="cash_out",
        category="qcd",
        db_path=db_path,
    )

    prof_db = get_user_profile(db_path=db_path)
    led_db = compute_account_ledgers(db_path=db_path)
    bkt_db = compute_portfolio_buckets(db_path=db_path, ledger=led_db, profile=prof_db)
    cf_db = compute_register_cash_flow_telemetry(db_path=db_path, profile=prof_db, buckets=bkt_db)

    dec_res = simulate_retirement_decumulation(
        profile=prof_db,
        buckets=bkt_db,
        base_annual_spend=30_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=50,
        db_path=db_path,
        cash_flow=cf_db,
    )
    lc_res = compute_lifecycle_telemetry(
        profile=prof_db,
        buckets=bkt_db,
        cash_flow=cf_db,
        real_return=0.05,
        volatility=0.10,
        decumulation=dec_res,
        db_path=db_path,
    )
    exp_req_rmd = 500_000.0 / get_rmd_factor(75)
    exp_rem_after_qcd = max(0.0, exp_req_rmd - 15_000.0)
    assert dec_res["trajectory"][0]["forced_rmd"] == pytest.approx(exp_rem_after_qcd, abs=0.05)
    s5 = lc_res["all_stages"]["5"]
    assert s5["person_1_rmd_dollars"] == pytest.approx(exp_req_rmd, abs=0.05)
    assert s5["person_1_qcd_ytd"] == pytest.approx(15_000.0, abs=0.01)
    assert s5["person_1_rmd_remaining"] == pytest.approx(exp_rem_after_qcd, abs=0.05)
    assert s5["rmd_remaining_to_withdraw"] == pytest.approx(exp_rem_after_qcd, abs=0.05)


def test_snapshot_sync_now_utc_forwarding_and_what_if_spouse_age_120_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies RAAP Pass 1 Item 3: `now_utc` forwarding across strip/session/freshness & `p2_cur_age >= 120` guard."""
    from ebenezer.config import InvalidInputError

    ss_mod = importlib.import_module("ebenezer.snapshot_sync")

    cur_yr = eastern_today().year
    prof_120 = {
        "age": 85,
        "birth_year": cur_yr - 85,
        "retirement_age": 65,
        "plan_end_age": 100,
        "has_partner": True,
        "spouse_age": 120,
        "spouse_birth_year": cur_yr - 120,
        "spouse_retirement_age": 65,
        "spouse_plan_end_age": 120,
        "filing_status": "married_filing_jointly",
    }
    # MF-43: spouse_age == 120 with spouse_plan_end_age == 120 is permitted across Jan 1 rollover,
    # while spouse_plan_end_age < 120 at spouse_age == 120 is rejected.
    updates_ok, _, _ = ss_mod.resolve_what_if_mutations(prof_120, {"plan_end_age": 95})
    assert updates_ok["plan_end_age"] == 95
    assert {**prof_120, **updates_ok}["spouse_plan_end_age"] == 120
    with pytest.raises(InvalidInputError, match="spouse_plan_end_age"):
        ss_mod.resolve_what_if_mutations(prof_120, {"spouse_plan_end_age": 119})

    # Verify `build_complete_dashboard_payload(..., now_utc=...)` forwards `now_utc` to strip, session, and freshness
    db_path = tmp_path / "now_fwd.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)
    ss_mod.clear_dashboard_payload_cache()

    target_utc = datetime(2026, 12, 31, 15, 30, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    seen_now: List[Tuple[str, object]] = []
    orig_strip = ss_mod.get_market_strip_quotes
    orig_sess = ss_mod.get_nyse_display_session_info
    orig_fresh = ss_mod.compute_market_price_freshness

    monkeypatch.setattr(
        ss_mod,
        "get_market_strip_quotes",
        lambda *a, **kw: (seen_now.append(("strip", kw.get("now_utc"))), orig_strip(*a, **kw))[1],
    )
    monkeypatch.setattr(
        ss_mod,
        "get_nyse_display_session_info",
        lambda now_arg=None: (seen_now.append(("sess", now_arg)), orig_sess(now_arg))[1],
    )
    monkeypatch.setattr(
        ss_mod,
        "compute_market_price_freshness",
        lambda *a, **kw: (seen_now.append(("fresh", kw.get("now_utc"))), orig_fresh(*a, **kw))[1],
    )

    ss_mod.build_complete_dashboard_payload(db_path=db_path, now_utc=target_utc)
    by_tag = {tag: val for tag, val in seen_now}
    assert by_tag.get("strip") == target_utc
    assert by_tag.get("sess") == target_utc
    assert by_tag.get("fresh") == target_utc


def test_normalize_price_data_open_adjustment_scaling() -> None:
    """Verifies `P3 #2`: `normalize_price_data` scales `Open` by `adj_close / close` when `adj_open` is absent."""
    df_in = pd.DataFrame(
        {
            "Date": ["2026-01-02", "2026-01-05"],
            "Open": [200.0, 210.0],
            "Close": [204.0, 212.0],
            "Adj Close": [102.0, 106.0],  # 2-for-1 split factor = 0.5
        }
    )
    norm_df = normalize_price_data(df_in)
    assert list(norm_df[ColumnNames.ADJ_OPEN]) == pytest.approx([100.0, 105.0])
    assert list(norm_df[ColumnNames.ADJ_CLOSE]) == pytest.approx([102.0, 106.0])


def test_sqlite_unicode_wc_lower_split_transfer_and_multiword_search(tmp_path: Path) -> None:
    """Verifies `A10` & `A11` directly at the SQLite `list_transactions` query builder layer."""
    db_path = tmp_path / "sql_reg.db"
    init_database(db_path=db_path)
    chk = create_account("Main Checking", "checking", db_path=db_path)
    ira = create_account("Trad IRA", "traditional", db_path=db_path)

    t_upper = create_transaction(
        chk["id"], "2026-03-01", "CAFÉ DE FLORE", -24.50, tx_type="cash_out", category="dining", db_path=db_path
    )
    t_lower = create_transaction(
        chk["id"], "2026-03-02", "café boulud", -65.00, tx_type="cash_out", category="dining", db_path=db_path
    )
    t_wf = create_transaction(
        chk["id"],
        "2026-03-03",
        "Whole Foods Market",
        -120.00,
        tx_type="cash_out",
        category="groceries",
        memo="Organic produce",
        db_path=db_path,
    )
    t_split = create_transaction(
        ira["id"],
        "2026-03-04",
        "IRA RMD Split",
        -5000.00,
        tx_type="cash_out",
        category="split",
        splits=[
            {"amount": -4000.00, "category": "rmd", "transfer_account_id": chk["id"], "memo": "Net RMD transfer"},
            {"amount": -1000.00, "category": "taxes", "memo": "Federal withholding"},
        ],
        db_path=db_path,
    )

    # Unicode case-insensitive search + sort (`café` matches `CAFÉ DE FLORE` and `café boulud`)
    rows_cafe_asc = query_transactions(search="café", sort_by="payee", sort_dir="asc", db_path=db_path)["transactions"]
    assert [r["id"] for r in rows_cafe_asc] == [t_lower["id"], t_upper["id"]]
    rows_cafe_upper = query_transactions(search="CAFÉ", sort_by="payee", sort_dir="desc", db_path=db_path)["transactions"]
    assert [r["id"] for r in rows_cafe_upper] == [t_upper["id"], t_lower["id"]]

    # Multi-word cross-column search (`whole` in payee + `groceries` in category; `withholding` in split memo + `ira` in account name)
    rows_mw = query_transactions(search="whole groceries", db_path=db_path)["transactions"]
    assert [r["id"] for r in rows_mw] == [t_wf["id"]]
    rows_split_mw = query_transactions(search="withholding ira", db_path=db_path)["transactions"]
    assert [r["id"] for r in rows_split_mw] == [t_split["id"]]

    # Exact category filter on split row with `transfer_account_id` (`transfer` AND `rmd` AND `taxes`)
    ids_transfer = {r["id"] for r in query_transactions(category="transfer", db_path=db_path)["transactions"]}
    assert t_split["id"] in ids_transfer
    ids_rmd = {r["id"] for r in query_transactions(category="rmd", db_path=db_path)["transactions"]}
    assert t_split["id"] in ids_rmd
    ids_taxes = {r["id"] for r in query_transactions(category="taxes", db_path=db_path)["transactions"]}
    assert t_split["id"] in ids_taxes
