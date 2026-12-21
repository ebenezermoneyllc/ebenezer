"""
Hermetic `tmp_path` test suite for baseline SQLite view `v_cashflow_entries`,
`ebenezer/reports/builtin/cashflow_query.py`, and the four built-in cash-flow and tax reports:
  - `spending_by_category`
  - `cash_flow_by_period`
  - `payee_summary`
  - `tax_deductions_and_contributions`
"""

from __future__ import annotations

from contextlib import closing
import csv
from datetime import timedelta
import io
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import pytest

from ebenezer.config import LIMIT_QCD_PER_PERSON_2026
from ebenezer.datafile_manager import import_sqlite_datafile
from ebenezer.db.accounts_and_portfolios import create_account
from ebenezer.db.backup_io import import_backup_dict
from ebenezer.db.cashflow_telemetry import compute_overview_sankey
from ebenezer.db.categories_and_payees import create_category_rule
from ebenezer.db.connection import (
    CASHFLOW_ENTRIES_VIEW_DDL,
    checkpoint_database_wal,
    get_active_user_timezone,
    get_db_connection,
    init_database,
)
from ebenezer.db.profile_and_quotes import update_user_profile
from ebenezer.db.transactions import create_transaction
from ebenezer.finance.date_utils import user_today
from ebenezer.main import app
from ebenezer.reports import (
    discover_reports,
    export_report_csv,
    get_report_by_id,
    resolve_viz_color,
    run_report_by_id,
)
from tests._gui_dom_harness import FORBIDDEN_UI_JARGON_RE

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "ebenezer" / "data" / "samples"

EXPECTED_VIEW_COLUMNS = [
    "tx_id",
    "posted_date",
    "account_id",
    "account_name",
    "account_type",
    "account_owner",
    "is_closed",
    "is_inherited",
    "is_deductible_mortgage",
    "tx_type",
    "payee",
    "leg_amount",
    "leg_category",
    "leg_memo",
    "shares_delta",
    "price_per_share",
    "cost_basis_delta",
    "is_linked_capex",
    "is_employer_plan",
    "fee",
    "ticker",
    "has_sibling_loan_transfer",
    "has_sibling_deductible_mortgage_transfer",
]


def _assert_charts_finite_and_tokenized(charts: List[Dict[str, Any]]) -> None:
    for chart in charts:
        series_list = chart.get("series") or []
        assert series_list, f"Chart {chart.get('chart_id')} has no series"
        for s in series_list:
            hex_color = resolve_viz_color(str(s["viz_group"]), str(s["viz_token"]))
            assert hex_color.startswith("#")
        for row in chart.get("data_rows") or []:
            for s in series_list:
                val = row.get(s["key"])
                assert isinstance(val, (int, float)) and not isinstance(val, bool)
                assert math.isfinite(float(val))


def test_v_cashflow_entries_pure_sqlite_ddl_splits_transfers_and_datafile_import(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "view_check.db"
    init_database(db_path=db_path)

    assert "LOWER(" not in CASHFLOW_ENTRIES_VIEW_DDL.upper()
    assert "EB_LOWER" not in CASHFLOW_ENTRIES_VIEW_DDL.upper()
    assert "EB_NORM_CAT" not in CASHFLOW_ENTRIES_VIEW_DDL.upper()

    chk = create_account(name="Checking", account_type="checking", owner="person_1", db_path=db_path)
    sav = create_account(name="Savings", account_type="savings", owner="person_1", db_path=db_path)
    mort = create_account(
        name="Home Mortgage",
        account_type="loan",
        owner="joint",
        is_deductible_mortgage=True,
        db_path=db_path,
    )
    chk_id = int(chk["id"])
    sav_id = int(sav["id"])
    mort_id = int(mort["id"])

    # 1. Normal spending row
    t_groc = create_transaction(
        account_id=chk_id,
        posted_date="2025-04-10",
        tx_type="cash_out",
        payee="Market Basket",
        amount=-120.0,
        category="groceries",
        db_path=db_path,
    )
    # 2. Linked CapEx row
    create_transaction(
        account_id=chk_id,
        posted_date="2025-04-12",
        tx_type="cash_out",
        payee="Roofing Co",
        amount=-9500.0,
        category="housing",
        capex_link={
            "enabled": True,
            "name": "Roof replacement",
            "recurrence_years": 20,
        },
        db_path=db_path,
    )
    # 3. Paired transfer Checking -> Savings (must be stripped from v_cashflow_entries)
    create_transaction(
        account_id=chk_id,
        posted_date="2025-04-15",
        tx_type="transfer",
        payee="Move to Savings",
        amount=-500.0,
        transfer_account_id=sav_id,
        db_path=db_path,
    )
    # 4. Split mortgage payment: principal transfer leg (stripped) + interest leg + escrow tax leg
    t_split = create_transaction(
        account_id=chk_id,
        posted_date="2025-05-01",
        tx_type="cash_out",
        payee="First National Mortgage",
        amount=-2400.0,
        splits=[
            {
                "amount": -1100.0,
                "category": "transfer",
                "transfer_account_id": mort_id,
                "memo": "Principal",
            },
            {"amount": -900.0, "category": "interest", "memo": "Monthly interest"},
            {"amount": -400.0, "category": "property_tax", "memo": "Escrow tax"},
        ],
        db_path=db_path,
    )
    # 5. Superseded row (must be excluded)
    t_sup = create_transaction(
        account_id=chk_id,
        posted_date="2025-05-03",
        tx_type="cash_out",
        payee="Old Superseded Draft",
        amount=-75.0,
        category="dining",
        db_path=db_path,
    )
    with get_db_connection(db_path=db_path, write=True) as wconn:
        wconn.execute(
            "UPDATE transactions SET reconcile_status = 'superseded' WHERE id = ?",
            (int(t_sup["id"]),),
        )

    # Query via raw stdlib sqlite3.connect WITHOUT registering any custom Python UDFs
    with closing(sqlite3.connect(str(db_path))) as raw_conn:
        raw_conn.row_factory = sqlite3.Row
        col_names = [
            str(r["name"])
            for r in raw_conn.execute("PRAGMA table_info(v_cashflow_entries)").fetchall()
        ]
        assert col_names == EXPECTED_VIEW_COLUMNS

        rows = [
            dict(r)
            for r in raw_conn.execute(
                "SELECT * FROM v_cashflow_entries ORDER BY posted_date ASC, tx_id ASC, leg_amount ASC"
            ).fetchall()
        ]

    # Only 4 legs should appear: groceries (-120), roof (-9500), split interest (-900), split property_tax (-400)
    assert len(rows) == 4
    by_cat = {r["leg_category"]: r for r in rows}
    assert set(by_cat.keys()) == {"groceries", "housing", "interest", "property_tax"}
    assert by_cat["groceries"]["tx_id"] == int(t_groc["id"])
    assert by_cat["groceries"]["is_linked_capex"] == 0
    assert by_cat["housing"]["is_linked_capex"] == 1
    assert by_cat["interest"]["tx_id"] == int(t_split["id"])
    assert by_cat["interest"]["has_sibling_loan_transfer"] == 1
    assert by_cat["interest"]["has_sibling_deductible_mortgage_transfer"] == 1
    assert by_cat["interest"]["shares_delta"] == 0.0
    assert by_cat["interest"]["ticker"] == ""

    # Existing DB missing view on noop path AND upgrade path must recreate v_cashflow_entries
    with get_db_connection(db_path=db_path, write=True) as wconn:
        wconn.execute("DROP VIEW IF EXISTS v_cashflow_entries")
    init_database(db_path=db_path)
    with closing(sqlite3.connect(str(db_path))) as raw_conn:
        assert raw_conn.execute("SELECT COUNT(*) FROM v_cashflow_entries").fetchone()[0] == 4

    with get_db_connection(db_path=db_path, write=True) as wconn:
        wconn.execute("DROP VIEW IF EXISTS v_cashflow_entries")
        wconn.execute("UPDATE system_state SET app_version = '0.10.0' WHERE id = 1")
    init_database(db_path=db_path)
    with closing(sqlite3.connect(str(db_path))) as raw_conn:
        assert raw_conn.execute("SELECT COUNT(*) FROM v_cashflow_entries").fetchone()[0] == 4

    # Datafile import allows v_cashflow_entries (rebuilding canonical view) but rejects suspicious_view
    checkpoint_database_wal(db_path)
    import_dir = tmp_path / "datafiles_env"
    import_dir.mkdir(parents=True, exist_ok=True)
    imported = import_sqlite_datafile(
        db_path.read_bytes(),
        filename="household_with_view.db",
        display_name="Household With View",
        data_dir=import_dir,
    )
    assert imported["imported"] is True

    bad_db = tmp_path / "suspicious.db"
    bad_db.write_bytes(db_path.read_bytes())
    with closing(sqlite3.connect(str(bad_db))) as bad_conn:
        bad_conn.execute("CREATE VIEW suspicious_view AS SELECT 1 AS x")
        bad_conn.commit()
        bad_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with pytest.raises(ValueError, match="unsupported view object 'suspicious_view'"):
        import_sqlite_datafile(
            bad_db.read_bytes(),
            filename="suspicious.db",
            data_dir=import_dir,
        )


@pytest.mark.parametrize(
    "sample_filename",
    sorted(p.name for p in SAMPLES_DIR.glob("*.json")),
)
def test_differential_cent_parity_against_overview_sankey_across_all_6_samples(
    tmp_path: Path,
    sample_filename: str,
) -> None:
    db_path = tmp_path / f"{sample_filename}.db"
    init_database(db_path=db_path)
    payload = json.loads((SAMPLES_DIR / sample_filename).read_text(encoding="utf-8"))
    import_backup_dict(payload, db_path=db_path, import_mode="replace")

    with get_db_connection(db_path=db_path, write=False) as conn:
        all_acct_ids = [
            int(r["id"]) for r in conn.execute("SELECT id FROM accounts ORDER BY id ASC").fetchall()
        ]

    # 1. Default Last 12 Months parity
    sankey_12m = compute_overview_sankey(db_path=db_path)
    rep_sub = run_report_by_id(
        "spending_by_category",
        {
            "calendar_year": "last_12m",
            "account_ids": all_acct_ids,
            "rollup_mode": "subcategories",
            "flow_view": "spending",
            "include_capex": False,
        },
        db_path=db_path,
    )
    _assert_charts_finite_and_tokenized(rep_sub["charts"])

    rep_non_tax = {
        r["category_key"]: r for r in rep_sub["rows"] if r["category_key"] != "taxes"
    }
    sankey_non_tax = {c["category_key"]: c for c in sankey_12m["categories"]}
    assert set(rep_non_tax.keys()) == set(sankey_non_tax.keys())
    for c_key, s_cat in sankey_non_tax.items():
        r_cat = rep_non_tax[c_key]
        assert r_cat["net_amount"] == pytest.approx(s_cat["amount"], abs=0.01)
        if s_cat["period_max_dollars"] is None:
            assert r_cat["period_cap"] is None
            assert r_cat["over_cap"] is None
        else:
            assert r_cat["period_cap"] == pytest.approx(s_cat["period_max_dollars"], abs=0.01)
            assert r_cat["over_cap"] == pytest.approx(s_cat["over_max_dollars"], abs=0.01)

    rep_tax_amt = sum(
        float(r["net_amount"]) for r in rep_sub["rows"] if r["category_key"] == "taxes"
    )
    assert rep_tax_amt == pytest.approx(float(sankey_12m["taxes_paid"]), abs=0.01)

    # 2. Parent-category rollup parity
    rep_par = run_report_by_id(
        "spending_by_category",
        {
            "calendar_year": "last_12m",
            "account_ids": all_acct_ids,
            "rollup_mode": "parent_categories",
            "flow_view": "spending",
            "include_capex": False,
        },
        db_path=db_path,
    )
    rep_par_map = {
        r["category_key"]: r for r in rep_par["rows"] if r["category_key"] != "taxes"
    }
    sankey_par_map = {c["category_key"]: c for c in sankey_12m["rollup_categories"]}
    assert set(rep_par_map.keys()) == set(sankey_par_map.keys())
    for p_key, s_par in sankey_par_map.items():
        assert rep_par_map[p_key]["net_amount"] == pytest.approx(s_par["amount"], abs=0.01)

    # 3. Income flow_view parity
    rep_inc = run_report_by_id(
        "spending_by_category",
        {
            "calendar_year": "last_12m",
            "account_ids": all_acct_ids,
            "flow_view": "income",
            "include_capex": False,
        },
        db_path=db_path,
    )
    sankey_inc_sources = {
        s["key"]: float(s["amount"])
        for s in sankey_12m["sources"]
        if s["key"] != "principal_draw"
    }
    rep_inc_map = {r["category_key"]: float(r["net_amount"]) for r in rep_inc["rows"]}
    assert set(rep_inc_map.keys()) == set(sankey_inc_sources.keys())
    for k, amt in sankey_inc_sources.items():
        assert rep_inc_map[k] == pytest.approx(amt, abs=0.01)
    assert float(rep_inc["totals"]["net_amount"]) == pytest.approx(
        float(sankey_12m["total_inflows"]), abs=0.01
    )

    # 4. Top-15 Payee Summary parity
    rep_payees = run_report_by_id(
        "payee_summary",
        {
            "calendar_year": "last_12m",
            "account_ids": all_acct_ids,
            "include_capex": False,
        },
        db_path=db_path,
    )
    _assert_charts_finite_and_tokenized(rep_payees["charts"])
    top15_rep = rep_payees["rows"][:15]
    top15_sankey = sankey_12m["top_payees"]
    assert len(top15_rep) == len(top15_sankey)
    for r_p, s_p in zip(top15_rep, top15_sankey):
        assert r_p["payee"] == s_p["payee"]
        assert r_p["net_spend"] == pytest.approx(s_p["spend_dollars"], abs=0.01)
        assert r_p["tx_count"] == s_p["tx_count"]
        assert r_p["primary_category"] == s_p["primary_category_label"]
        assert r_p["share_pct"] == pytest.approx(s_p["share_of_spend_pct"], abs=0.1)

    # 5. Annual Cash Flow by Period parity over prior completed calendar year
    prior_yr = int(str(sankey_12m["end_date"])[:4]) - 1
    s_yr = f"{prior_yr:04d}-01-01"
    e_yr = f"{prior_yr:04d}-12-31"
    sankey_yr = compute_overview_sankey(start_date=s_yr, end_date=e_yr, db_path=db_path)
    rep_cf_yr = run_report_by_id(
        "cash_flow_by_period",
        {
            "granularity": "annual",
            "calendar_year": str(prior_yr),
            "account_ids": all_acct_ids,
            "owner": "all",
            "include_capex": False,
        },
        db_path=db_path,
    )
    _assert_charts_finite_and_tokenized(rep_cf_yr["charts"])
    assert float(rep_cf_yr["totals"]["inflows"]) == pytest.approx(
        float(sankey_yr["total_inflows"]), abs=0.01
    )
    assert float(rep_cf_yr["totals"]["total_outflows"]) == pytest.approx(
        float(sankey_yr["total_outflows"]), abs=0.01
    )


def test_spending_period_payee_edge_cases_refunds_rollups_caps_future_rows_and_untruncated_payees(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "edge_cashflow.db"
    init_database(db_path=db_path)
    tz = get_active_user_timezone(db_path=db_path)
    today_dt = user_today(tz)
    prior_yr = today_dt.year - 1
    future_iso = (today_dt + timedelta(days=20)).isoformat()

    chk = create_account(name="Main Checking", account_type="checking", owner="person_1", db_path=db_path)
    cc = create_account(name="Rewards Card", account_type="credit_card", owner="person_1", db_path=db_path)
    loan = create_account(name="Auto Loan", account_type="loan", owner="person_1", db_path=db_path)
    loan2 = create_account(name="Refi Loan", account_type="loan", owner="person_1", db_path=db_path)
    closed_chk = create_account(
        name="Old Closed Checking",
        account_type="checking",
        owner="person_1",
        is_closed=True,
        db_path=db_path,
    )

    chk_id, cc_id, loan_id, loan2_id, closed_id = (
        int(chk["id"]),
        int(cc["id"]),
        int(loan["id"]),
        int(loan2["id"]),
        int(closed_chk["id"]),
    )

    # Category rules: Parent: Subcategory + annual cap + non_recurring tier
    create_category_rule(
        category_key="food:groceries",
        display_name="Groceries",
        flow_group="essential",
        annual_max_dollars=1200.0,
        db_path=db_path,
    )
    create_category_rule(
        category_key="food:dining",
        display_name="Dining Out",
        flow_group="discretionary",
        annual_max_dollars=None,
        db_path=db_path,
    )
    create_category_rule(
        category_key="reimbursable_work",
        display_name="Work Reimbursable",
        flow_group="non_recurring",
        annual_max_dollars=None,
        db_path=db_path,
    )

    # Seed prior-year transactions:
    # Salary in Jan only; Feb has $0 inflows -> savings_rate_pct must be None in Feb!
    create_transaction(
        account_id=chk_id,
        posted_date=f"{prior_yr}-01-15",
        tx_type="cash_in",
        payee="Employer Payroll",
        amount=6000.0,
        category="salary",
        db_path=db_path,
    )
    create_transaction(
        account_id=cc_id,
        posted_date=f"{prior_yr}-01-18",
        tx_type="cash_out",
        payee="Whole Foods",
        amount=-1600.0,
        category="food:groceries",
        db_path=db_path,
    )
    # Credit-card refund reduces food:groceries from $1,600 to $1,450 ($250 over $1,200 cap)
    create_transaction(
        account_id=cc_id,
        posted_date=f"{prior_yr}-01-22",
        tx_type="cash_in",
        payee="Whole Foods",
        amount=150.0,
        category="food:groceries",
        db_path=db_path,
    )
    create_transaction(
        account_id=cc_id,
        posted_date=f"{prior_yr}-02-10",
        tx_type="cash_out",
        payee="Bistro Cafe",
        amount=-300.0,
        category="food:dining",
        db_path=db_path,
    )
    # Ignored tier category -> excluded from spending and payee summary
    create_transaction(
        account_id=cc_id,
        posted_date=f"{prior_yr}-02-12",
        tx_type="cash_out",
        payee="Work Conference Hotel",
        amount=-900.0,
        category="reimbursable_work",
        db_path=db_path,
    )
    # Checking -> Loan payment ($450 counts in taxes_and_debt) vs Loan -> Loan refinance ($5,000 excluded!)
    create_transaction(
        account_id=chk_id,
        posted_date=f"{prior_yr}-02-15",
        tx_type="transfer",
        payee="Auto Loan Payment",
        amount=-450.0,
        transfer_account_id=loan_id,
        db_path=db_path,
    )
    create_transaction(
        account_id=loan2_id,
        posted_date=f"{prior_yr}-02-16",
        tx_type="transfer",
        payee="Loan Refi Payoff",
        amount=-5000.0,
        transfer_account_id=loan_id,
        db_path=db_path,
    )
    # Closed account activity in prior_yr -> triggers excluded_hidden_accounts warning by default
    create_transaction(
        account_id=closed_id,
        posted_date=f"{prior_yr}-03-05",
        tx_type="cash_out",
        payee="Closed Utility Co",
        amount=-88.0,
        category="utilities",
        db_path=db_path,
    )
    # Future-dated upcoming row (> user_today) -> must NEVER be counted in all/ytd/last_12m/future year
    create_transaction(
        account_id=chk_id,
        posted_date=future_iso,
        tx_type="cash_out",
        payee="Future Scheduled Contractor",
        amount=-7777.0,
        category="utilities",
        db_path=db_path,
    )

    # Seed 20 distinct small merchants in prior_yr-03 so total payees > 15 (22 total open payees)
    for idx in range(1, 21):
        create_transaction(
            account_id=cc_id,
            posted_date=f"{prior_yr}-03-{(idx % 25) + 1:02d}",
            tx_type="cash_out",
            payee=f"Merchant {idx:02d}",
            amount=-(10.0 + idx),
            category="shopping",
            db_path=db_path,
        )
    # Make Merchant 20 have 3 entries so min_tx_count=3 isolates it
    for extra_day in ("10", "20"):
        create_transaction(
            account_id=cc_id,
            posted_date=f"{prior_yr}-04-{extra_day}",
            tx_type="cash_out",
            payee="Merchant 20",
            amount=-30.0,
            category="shopping",
            db_path=db_path,
        )

    # Verify Spending by Category: cap proration, over_cap, None on uncapped, hidden warning, future exclusion
    sp_res = run_report_by_id(
        "spending_by_category",
        {"calendar_year": str(prior_yr), "rollup_mode": "subcategories"},
        db_path=db_path,
    )
    assert any(w.get("warning_type") == "excluded_hidden_accounts" for w in sp_res["warnings"])
    by_key = {r["category_key"]: r for r in sp_res["rows"]}
    assert "reimbursable_work" not in by_key
    assert "utilities" not in by_key  # Closed account + future row both excluded!

    groc_row = by_key["food:groceries"]
    assert groc_row["gross_outflow"] == pytest.approx(1600.0, abs=0.01)
    assert groc_row["refunds_credits"] == pytest.approx(150.0, abs=0.01)
    assert groc_row["net_amount"] == pytest.approx(1450.0, abs=0.01)
    assert groc_row["period_cap"] == pytest.approx(1200.0, abs=0.01)
    assert groc_row["over_cap"] == pytest.approx(250.0, abs=0.01)

    dining_row = by_key["food:dining"]
    assert dining_row["net_amount"] == pytest.approx(300.0, abs=0.01)
    assert dining_row["period_cap"] is None
    assert dining_row["over_cap"] is None

    # Half-year custom window prorates $1,200 annual cap by win_days / 365.25
    sp_half = run_report_by_id(
        "spending_by_category",
        {"start_date": f"{prior_yr}-01-01", "end_date": f"{prior_yr}-06-30"},
        db_path=db_path,
    )
    assert sp_half["applied_filters"]["calendar_year"] == "custom"
    groc_half = next(r for r in sp_half["rows"] if r["category_key"] == "food:groceries")
    assert groc_half["period_cap"] < 700.0

    # Parent rollup folds food:groceries ($1,450) + food:dining ($300) = $1,750 under parent "food"
    sp_parent = run_report_by_id(
        "spending_by_category",
        {"calendar_year": str(prior_yr), "rollup_mode": "parent_categories"},
        db_path=db_path,
    )
    food_parent = next(r for r in sp_parent["rows"] if r["category_key"] == "food")
    assert food_parent["net_amount"] == pytest.approx(1750.0, abs=0.01)
    assert food_parent["over_cap"] == pytest.approx(250.0, abs=0.01)

    # Future row excluded on "all" as well
    sp_all = run_report_by_id(
        "spending_by_category",
        {"calendar_year": "all"},
        db_path=db_path,
    )
    assert all(r["net_amount"] < 5000.0 for r in sp_all["rows"])

    # Cash Flow by Period: Feb inflows == $0 -> savings_rate_pct is None; loan transfer counted, refi excluded
    cf_res = run_report_by_id(
        "cash_flow_by_period",
        {"granularity": "monthly", "calendar_year": str(prior_yr)},
        db_path=db_path,
    )
    jan_row = next(r for r in cf_res["rows"] if r["period_key"] == f"{prior_yr}-01")
    feb_row = next(r for r in cf_res["rows"] if r["period_key"] == f"{prior_yr}-02")
    assert jan_row["inflows"] == pytest.approx(6000.0, abs=0.01)
    assert jan_row["savings_rate_pct"] is not None
    assert feb_row["inflows"] == pytest.approx(0.0, abs=0.01)
    assert feb_row["discretionary_spend"] == pytest.approx(300.0, abs=0.01)
    assert feb_row["taxes_and_debt"] == pytest.approx(450.0, abs=0.01)  # $5,000 loan->loan refi excluded
    assert feb_row["savings_rate_pct"] is None

    # Payee Summary: 22 total payees untruncated in rows & CSV vs Top-15 + "Other Payees" (16 bars) in chart
    payee_res = run_report_by_id(
        "payee_summary",
        {"calendar_year": str(prior_yr)},
        db_path=db_path,
    )
    assert len(payee_res["rows"]) == 22
    chart_data = payee_res["charts"][0]["data_rows"]
    assert len(chart_data) == 16
    assert chart_data[-1]["payee"] == "Other Payees"
    assert sum(float(d["net_spend"]) for d in chart_data) == pytest.approx(
        float(payee_res["totals"]["net_spend"]), abs=0.01
    )

    payee_csv = export_report_csv(get_report_by_id("payee_summary").definition, payee_res)
    parsed_payee_csv = list(csv.reader(io.StringIO(payee_csv)))
    # 1 header + 22 payee rows + 1 Grand Total = 24 lines
    assert len(parsed_payee_csv) == 24

    # min_tx_count=3 isolates Merchant 20; payee_search filters case-insensitively
    rec_res = run_report_by_id(
        "payee_summary",
        {"calendar_year": str(prior_yr), "min_tx_count": 3},
        db_path=db_path,
    )
    assert [r["payee"] for r in rec_res["rows"]] == ["Merchant 20"]
    assert rec_res["rows"][0]["tx_count"] == 3
    assert rec_res["rows"][0]["net_spend"] == pytest.approx(90.0, abs=0.01)

    search_res = run_report_by_id(
        "payee_summary",
        {"calendar_year": str(prior_yr), "payee_search": "WHOLE"},
        db_path=db_path,
    )
    assert [r["payee"] for r in search_res["rows"]] == ["Whole Foods"]


def test_tax_deductions_and_contributions_statutory_separations_and_owner_folding(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tax_prep.db"
    init_database(db_path=db_path)
    tz = get_active_user_timezone(db_path=db_path)
    tax_yr = user_today(tz).year - 1

    # Configure MFJ household where Person 1 is 73 (QCD-eligible) and Person 2 is 62 (under 70.5 QCD age)
    update_user_profile(
        {
            "person_1_name": "Alex",
            "person_2_name": "Blair",
            "filing_status": "married_filing_jointly",
            "has_partner": True,
            "birth_year": tax_yr - 73,
            "spouse_birth_year": tax_yr - 62,
        },
        db_path=db_path,
    )

    chk = create_account(name="Joint Checking", account_type="checking", owner="joint", db_path=db_path)
    tax_brok = create_account(name="Joint Taxable", account_type="taxable", owner="joint", db_path=db_path)
    hsa_p1 = create_account(name="Alex HSA", account_type="hsa", owner="person_1", db_path=db_path)
    ira_p1 = create_account(name="Alex Trad IRA", account_type="traditional", owner="person_1", db_path=db_path)
    k401_p1 = create_account(
        name="Alex 401k",
        account_type="traditional",
        owner="person_1",
        is_employer_plan=True,
        db_path=db_path,
    )
    ira_p2 = create_account(name="Blair Trad IRA", account_type="traditional", owner="person_2", db_path=db_path)
    roth_p2 = create_account(name="Blair Roth IRA", account_type="roth", owner="person_2", db_path=db_path)
    home_mort = create_account(
        name="Primary Mortgage",
        account_type="loan",
        owner="joint",
        is_deductible_mortgage=True,
        db_path=db_path,
    )
    car_loan = create_account(
        name="Car Loan",
        account_type="loan",
        owner="person_1",
        is_deductible_mortgage=False,
        db_path=db_path,
    )

    # 1. Out-of-pocket charitable gift ($2,500) vs IRA QCD ($115,000 -> $111,000 eligible + $4,000 over cap)
    create_transaction(
        account_id=int(chk["id"]),
        posted_date=f"{tax_yr}-03-10",
        tx_type="cash_out",
        payee="Community Food Bank",
        amount=-2500.0,
        category="charity",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(ira_p1["id"]),
        posted_date=f"{tax_yr}-04-15",
        tx_type="cash_out",
        payee="University Foundation QCD",
        amount=-float(LIMIT_QCD_PER_PERSON_2026 + 4000),
        category="qcd",
        db_path=db_path,
    )
    # Workplace 401(k) QCD ($3,000 -> ineligible employer plan) & under-70 spouse QCD ($2,000 -> under-age)
    create_transaction(
        account_id=int(k401_p1["id"]),
        posted_date=f"{tax_yr}-05-01",
        tx_type="cash_out",
        payee="401k Charity Attempt",
        amount=-3000.0,
        category="qcd",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(ira_p2["id"]),
        posted_date=f"{tax_yr}-05-10",
        tx_type="cash_out",
        payee="Under Age QCD Attempt",
        amount=-2000.0,
        category="qcd",
        db_path=db_path,
    )
    # Roth conversion ($15,000) & RMD ($12,000)
    create_transaction(
        account_id=int(ira_p1["id"]),
        posted_date=f"{tax_yr}-06-01",
        tx_type="cash_out",
        payee="Annual RMD",
        amount=-12000.0,
        category="rmd",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(ira_p2["id"]),
        posted_date=f"{tax_yr}-06-15",
        tx_type="cash_out",
        payee="Roth Conversion Step",
        amount=-15000.0,
        category="roth_conversion",
        db_path=db_path,
    )

    # 2. Out-of-pocket medical ($1,800) vs tax-free HSA medical disbursement ($950 Form 8889)
    create_transaction(
        account_id=int(chk["id"]),
        posted_date=f"{tax_yr}-07-01",
        tx_type="cash_out",
        payee="Dental Associates",
        amount=-1800.0,
        category="healthcare",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(hsa_p1["id"]),
        posted_date=f"{tax_yr}-07-05",
        tx_type="cash_out",
        payee="Vision Clinic HSA",
        amount=-950.0,
        category="healthcare",
        db_path=db_path,
    )

    # 3. Property tax ($6,400) + state tax payment ($3,100)
    create_transaction(
        account_id=int(chk["id"]),
        posted_date=f"{tax_yr}-08-01",
        tx_type="cash_out",
        payee="County Treasurer",
        amount=-6400.0,
        category="property_tax",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(chk["id"]),
        posted_date=f"{tax_yr}-09-15",
        tx_type="cash_out",
        payee="State Revenue Dept",
        amount=-3100.0,
        category="taxes",
        db_path=db_path,
    )

    # 4. Split deductible mortgage payment ($1,100 principal + $1,400 deductible interest)
    #    vs non-deductible car loan interest ($220 must be EXCLUDED from Schedule A!)
    create_transaction(
        account_id=int(chk["id"]),
        posted_date=f"{tax_yr}-10-01",
        tx_type="cash_out",
        payee="Home Mortgage Servicer",
        amount=-2500.0,
        splits=[
            {
                "amount": -1100.0,
                "category": "transfer",
                "transfer_account_id": int(home_mort["id"]),
                "memo": "Principal",
            },
            {"amount": -1400.0, "category": "interest", "memo": "Mortgage interest"},
        ],
        db_path=db_path,
    )
    create_transaction(
        account_id=int(car_loan["id"]),
        posted_date=f"{tax_yr}-10-05",
        tx_type="cash_out",
        payee="Auto Finance Charge",
        amount=-220.0,
        category="interest",
        db_path=db_path,
    )

    # 5. Retirement & HSA Contributions: P1 HSA payroll ($4,300) + Joint Checking -> P2 Roth transfer ($8,000)
    create_transaction(
        account_id=int(hsa_p1["id"]),
        posted_date=f"{tax_yr}-02-15",
        tx_type="cash_in",
        payee="Payroll HSA Contribution",
        amount=4300.0,
        category="contribution",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(chk["id"]),
        posted_date=f"{tax_yr}-03-20",
        tx_type="transfer",
        payee="Annual Spousal Roth Contribution",
        amount=-8000.0,
        transfer_account_id=int(roth_p2["id"]),
        db_path=db_path,
    )

    # 6. Taxable dividends ($600 cash_in + $450 DRIP reinvest_div) vs Roth IRA internal dividend ($900 EXCLUDED!)
    create_transaction(
        account_id=int(tax_brok["id"]),
        posted_date=f"{tax_yr}-06-25",
        tx_type="cash_in",
        payee="VTI Cash Dividend",
        amount=600.0,
        category="dividend",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(tax_brok["id"]),
        posted_date=f"{tax_yr}-09-25",
        tx_type="reinvest_div",
        payee="VTI DRIP Dividend",
        ticker="VTI",
        shares_delta=1.8,
        price_per_share=250.0,
        fee=0.0,
        db_path=db_path,
    )
    create_transaction(
        account_id=int(roth_p2["id"]),
        posted_date=f"{tax_yr}-09-25",
        tx_type="cash_in",
        payee="Internal Roth Dividend",
        amount=900.0,
        category="dividend",
        db_path=db_path,
    )

    res_mfj = run_report_by_id(
        "tax_deductions_and_contributions",
        {"calendar_year": str(tax_yr)},
        db_path=db_path,
    )
    _assert_charts_finite_and_tokenized(res_mfj["charts"])
    sub_by_grp = {st["label"]: float(st["amount"]) for st in res_mfj["subtotals"]}

    assert sub_by_grp["Schedule A — Charitable Giving"] == pytest.approx(2500.0, abs=0.01)
    assert sub_by_grp["Schedule A — Medical & Healthcare"] == pytest.approx(1800.0, abs=0.01)
    assert sub_by_grp["HSA Medical Disbursements (Form 8889)"] == pytest.approx(950.0, abs=0.01)
    assert sub_by_grp["Schedule A — Property & State/Local Taxes"] == pytest.approx(9500.0, abs=0.01)
    assert sub_by_grp["Schedule A — Mortgage Interest"] == pytest.approx(1400.0, abs=0.01)
    assert sub_by_grp["Retirement & HSA Contributions"] == pytest.approx(12300.0, abs=0.01)
    assert sub_by_grp["Retirement Distributions, Roth Conversions & QCDs"] == pytest.approx(
        float(LIMIT_QCD_PER_PERSON_2026 + 4000 + 3000 + 2000 + 12000 + 15000), abs=0.01
    )
    assert sub_by_grp["Taxable Brokerage Dividends & Interest"] == pytest.approx(1050.0, abs=0.01)

    # Verify QCD over-cap / workplace / under-age notes and Form 8889 HSA note
    dist_labels = {
        r["category_label"]
        for r in res_mfj["rows"]
        if r["tax_group"] == "Retirement Distributions, Roth Conversions & QCDs"
    }
    assert "Qualified Charitable Distribution (QCD)" in dist_labels
    assert "QCD Excess Over Annual Limit (Taxable)" in dist_labels
    assert "QCD Reclassified as Taxable (Workplace Plan)" in dist_labels
    assert "QCD Reclassified as Taxable (Under Age 70.5)" in dist_labels

    hsa_row = next(
        r for r in res_mfj["rows"] if r["tax_group"] == "HSA Medical Disbursements (Form 8889)"
    )
    assert "excluded from Schedule A" in hsa_row["notes"]

    # MFJ owner filter: owner="person_2" isolates Blair's $8,000 Roth contribution (and $17,000 IRA activity)
    res_p2 = run_report_by_id(
        "tax_deductions_and_contributions",
        {"calendar_year": str(tax_yr), "owner": "person_2"},
        db_path=db_path,
    )
    p2_contribs = [
        r for r in res_p2["rows"] if r["tax_group"] == "Retirement & HSA Contributions"
    ]
    assert len(p2_contribs) == 1
    assert p2_contribs[0]["amount"] == pytest.approx(8000.0, abs=0.01)

    # Switch profile to Single filer -> residual person_2 & joint accounts fold cleanly into Person 1 ("Alex")
    update_user_profile(
        {"filing_status": "single", "has_partner": False},
        db_path=db_path,
    )
    res_single_p1 = run_report_by_id(
        "tax_deductions_and_contributions",
        {"calendar_year": str(tax_yr), "owner": "person_1"},
        db_path=db_path,
    )
    single_contrib_sum = sum(
        float(r["amount"])
        for r in res_single_p1["rows"]
        if r["tax_group"] == "Retirement & HSA Contributions"
    )
    assert single_contrib_sum == pytest.approx(12300.0, abs=0.01)
    assert all(r["owner"] == "Alex" for r in res_single_p1["rows"])


def test_csv_formula_neutralization_empty_zero_single_row_api_roundtrip_and_zero_jargon(
    empty_db_path: Path,
) -> None:
    init_database(db_path=empty_db_path)
    client = TestClient(app)

    # 1. Empty ledger across all 5 built-in reports + zero UI jargon scan
    snap = discover_reports()
    assert list(snap.ordered_ids[:5]) == [
        "spending_by_category",
        "cash_flow_by_period",
        "payee_summary",
        "tax_deductions_and_contributions",
        "capital_gains",
    ]
    for rid in snap.ordered_ids[:5]:
        entry = snap.reports[rid]
        meta_json = json.dumps(entry.to_metadata_dict())
        assert FORBIDDEN_UI_JARGON_RE.search(meta_json) is None, (
            f"Forbidden UI jargon in {rid} metadata: {FORBIDDEN_UI_JARGON_RE.search(meta_json)}"
        )

        empty_res = client.post(f"/api/reports/{rid}/run", json={"filters": {}}).json()
        assert empty_res["rows"] == []
        # Re-POSTing applied_filters back into /run must succeed with HTTP 200 (zero unknown keys)
        repost = client.post(
            f"/api/reports/{rid}/run",
            json={"filters": empty_res["applied_filters"]},
        )
        assert repost.status_code == 200

        empty_csv_resp = client.post(f"/api/reports/{rid}/export.csv", json={"filters": {}})
        assert empty_csv_resp.status_code == 200
        empty_csv_rows = list(csv.reader(io.StringIO(empty_csv_resp.text)))
        expected_empty_lines = 2 if rid == "capital_gains" else 1
        assert len(empty_csv_rows) == expected_empty_lines

    # 2. $0 row + formula-injection prefixes (`=`, `+`, `-`, `@`) + None -> "" in CSV
    tz = get_active_user_timezone(db_path=empty_db_path)
    yr = user_today(tz).year - 1
    evil_acct = create_account(
        name="@EvilAccount",
        account_type="checking",
        owner="person_1",
        db_path=empty_db_path,
    )
    aid = int(evil_acct["id"])

    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-05-01",
        tx_type="cash_out",
        payee="=CMD|' /C calc'!A0",
        amount=0.0,
        category="groceries",
        db_path=empty_db_path,
    )
    zero_payee_res = run_report_by_id(
        "payee_summary",
        {"calendar_year": str(yr)},
        db_path=empty_db_path,
    )
    assert zero_payee_res["rows"] == []

    # Single active row with formula-injection payee/category/account names
    from ebenezer.db.categories_and_payees import upsert_category_rule

    upsert_category_rule(
        category_key="charity",
        display_name="+EvilCharity",
        flow_group="discretionary",
        tax_group="charitable",
        annual_max_dollars=None,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-06-10",
        tx_type="cash_out",
        payee="-EvilMerchant",
        amount=-250.0,
        category="charity",
        db_path=empty_db_path,
    )

    for rid, extra_filters in (
        ("spending_by_category", {"calendar_year": str(yr)}),
        ("cash_flow_by_period", {"granularity": "annual", "calendar_year": str(yr)}),
        ("payee_summary", {"calendar_year": str(yr)}),
        ("tax_deductions_and_contributions", {"calendar_year": str(yr)}),
    ):
        res = run_report_by_id(rid, extra_filters, db_path=empty_db_path)
        assert len(res["rows"]) == 1
        res_text_blobs = json.dumps(
            {
                "rows": res["rows"],
                "subtotals": res["subtotals"],
                "summary_cards": res["summary_cards"],
                "notice": res["notice"],
            }
        )
        assert FORBIDDEN_UI_JARGON_RE.search(res_text_blobs) is None

        csv_text = export_report_csv(get_report_by_id(rid).definition, res)
        parsed = list(csv.reader(io.StringIO(csv_text)))
        assert parsed[-1][0] == "Grand Total"

        if rid == "spending_by_category":
            # Uncapped category: period_cap (idx 8) and over_cap (idx 9) must be "" (never "0.00")
            assert parsed[1][0] == "'+EvilCharity"
            assert parsed[1][8] == ""
            assert parsed[1][9] == ""
        elif rid == "cash_flow_by_period":
            # $0 inflows: savings_rate_pct (idx 7) must be "" (never "0.00%")
            assert parsed[1][7] == ""
        elif rid == "payee_summary":
            assert parsed[1][0] == "'-EvilMerchant"
            assert parsed[1][1] == "'+EvilCharity"
        elif rid == "tax_deductions_and_contributions":
            assert parsed[1][1] == "'+EvilCharity"
            assert parsed[1][2] == "'@EvilAccount"


def test_raap_defect_1_capex_category_toggle_demo_50k_and_windfall_vs_rebate(
    tmp_path: Path,
) -> None:
    # 1. Bundled demo_data.json (2026 "Apex Roofing Replacement" -$50,000 on category="capex")
    demo_db = tmp_path / "demo_capex_50k.db"
    init_database(db_path=demo_db)
    demo_payload = json.loads((SAMPLES_DIR / "demo_data.json").read_text(encoding="utf-8"))
    import_backup_dict(demo_payload, db_path=demo_db, import_mode="replace")

    for rid, tot_key in (
        ("spending_by_category", "net_amount"),
        ("cash_flow_by_period", "total_outflows"),
        ("payee_summary", "net_spend"),
    ):
        r_excl = run_report_by_id(
            rid,
            {"calendar_year": "2026", "include_capex": False},
            db_path=demo_db,
        )
        r_incl = run_report_by_id(
            rid,
            {"calendar_year": "2026", "include_capex": True},
            db_path=demo_db,
        )
        assert float(r_incl["totals"][tot_key]) - float(r_excl["totals"][tot_key]) == pytest.approx(
            50000.0, abs=0.01
        )
        visible_cells = [
            r.get(col["key"])
            for r in r_incl["rows"]
            for col in r_incl["columns"]
        ]
        assert FORBIDDEN_UI_JARGON_RE.search(json.dumps(visible_cells)) is None

    sp_incl = run_report_by_id(
        "spending_by_category",
        {"calendar_year": "2026", "include_capex": True},
        db_path=demo_db,
    )
    capex_row = next(r for r in sp_incl["rows"] if r["category_key"] == "capex")
    assert capex_row["category_label"] == "Big Purchases"
    assert capex_row["net_amount"] == pytest.approx(50000.0, abs=0.01)

    payee_incl = run_report_by_id(
        "payee_summary",
        {"calendar_year": "2026", "include_capex": True},
        db_path=demo_db,
    )
    apex_row = next(r for r in payee_incl["rows"] if r["payee"] == "Apex Roofing Replacement")
    assert apex_row["net_spend"] == pytest.approx(50000.0, abs=0.01)
    assert apex_row["primary_category"] == "Big Purchases"

    # 2. Hermetic check: unlinked capex rebate nets against capex spend, while linked windfall (cost > 0)
    #    routes to Other Cash Inflows instead of wiping out capex spend.
    h_db = tmp_path / "capex_windfall_rebate.db"
    init_database(db_path=h_db)
    yr = user_today(get_active_user_timezone(db_path=h_db)).year - 1
    chk = create_account(name="Checking", account_type="checking", owner="person_1", db_path=h_db)
    aid = int(chk["id"])

    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-03-10",
        tx_type="cash_out",
        payee="HVAC Installer",
        amount=-20000.0,
        category="capex",
        capex_link={"enabled": True, "name": "HVAC System", "recurrence_years": 15},
        db_path=h_db,
    )
    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-03-25",
        tx_type="cash_in",
        payee="HVAC Installer",
        amount=1500.0,
        category="capex",
        capex_link={"enabled": False},
        db_path=h_db,
    )
    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-06-01",
        tx_type="cash_in",
        payee="Estate Distribution",
        amount=80000.0,
        category="capex",
        capex_link={"enabled": True, "name": "Inheritance Windfall", "recurrence_years": 0},
        db_path=h_db,
    )

    sp_h = run_report_by_id(
        "spending_by_category",
        {"calendar_year": str(yr), "include_capex": True},
        db_path=h_db,
    )
    assert sp_h["totals"]["net_amount"] == pytest.approx(18500.0, abs=0.01)

    sp_inc_h = run_report_by_id(
        "spending_by_category",
        {"calendar_year": str(yr), "flow_view": "income", "include_capex": True},
        db_path=h_db,
    )
    other_inf_row = next(r for r in sp_inc_h["rows"] if r["category_key"] == "other_inflows")
    assert other_inf_row["net_amount"] == pytest.approx(80000.0, abs=0.01)

    cf_h = run_report_by_id(
        "cash_flow_by_period",
        {"granularity": "annual", "calendar_year": str(yr), "include_capex": True},
        db_path=h_db,
    )
    assert cf_h["totals"]["inflows"] == pytest.approx(80000.0, abs=0.01)
    assert cf_h["totals"]["total_outflows"] == pytest.approx(18500.0, abs=0.01)
    assert cf_h["totals"]["net_cash_flow"] == pytest.approx(61500.0, abs=0.01)


def test_raap_defects_2_and_3_parent_rollup_over_cap_totals_and_flow_view_all_null_totals(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "rollup_and_flow_all.db"
    init_database(db_path=db_path)
    yr = user_today(get_active_user_timezone(db_path=db_path)).year - 1
    chk = create_account(name="Checking", account_type="checking", owner="person_1", db_path=db_path)
    aid = int(chk["id"])

    create_category_rule(
        category_key="food:groceries",
        display_name="Groceries",
        flow_group="essential",
        annual_max_dollars=1200.0,
        db_path=db_path,
    )
    create_category_rule(
        category_key="food:dining",
        display_name="Dining",
        flow_group="discretionary",
        annual_max_dollars=None,
        db_path=db_path,
    )

    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-02-01",
        tx_type="cash_in",
        payee="Payroll",
        amount=100000.0,
        category="salary",
        db_path=db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-02-10",
        tx_type="cash_out",
        payee="Supermarket",
        amount=-1500.0,
        category="food:groceries",
        db_path=db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-02-15",
        tx_type="cash_out",
        payee="Bistro",
        amount=-300.0,
        category="food:dining",
        db_path=db_path,
    )

    # Defect 2: Uncapped parent "food" with over-cap child "food:groceries" ($300 over cap)
    res_parent = run_report_by_id(
        "spending_by_category",
        {"calendar_year": str(yr), "rollup_mode": "parent_categories", "flow_view": "spending"},
        db_path=db_path,
    )
    assert len(res_parent["rows"]) == 1
    food_row = res_parent["rows"][0]
    assert food_row["period_cap"] is None
    assert food_row["over_cap"] == pytest.approx(300.0, abs=0.01)
    assert res_parent["totals"]["period_cap"] is None
    assert res_parent["totals"]["over_cap"] == pytest.approx(300.0, abs=0.01)
    inflow_kpi = next(c for c in res_parent["summary_cards"] if c["key"] == "total_inflows")
    assert inflow_kpi["subtext"] == "1 over cap"
    assert inflow_kpi["tone"] == "warning"

    # Defect 3: flow_view="all" must NOT add $100,000 income + $1,800 spend into $101,800 Grand Total
    res_all = run_report_by_id(
        "spending_by_category",
        {"calendar_year": str(yr), "rollup_mode": "subcategories", "flow_view": "all"},
        db_path=db_path,
    )
    assert res_all["totals"]["gross_outflow"] is None
    assert res_all["totals"]["refunds_credits"] is None
    assert res_all["totals"]["net_amount"] is None
    assert res_all["totals"]["share_pct"] is None
    sub_by_lbl = {s["label"]: float(s["net_amount"]) for s in res_all["subtotals"]}
    assert sub_by_lbl["Income"] == pytest.approx(100000.0, abs=0.01)
    assert sub_by_lbl["Essential"] == pytest.approx(1500.0, abs=0.01)
    assert sub_by_lbl["Discretionary"] == pytest.approx(300.0, abs=0.01)
    card_by_key = {c["key"]: c["value"] for c in res_all["summary_cards"]}
    assert card_by_key["total_inflows"] == pytest.approx(100000.0, abs=0.01)
    assert card_by_key["total_spending"] == pytest.approx(1800.0, abs=0.01)
    assert card_by_key["net_cash_flow"] == pytest.approx(98200.0, abs=0.01)

    csv_all = export_report_csv(get_report_by_id("spending_by_category").definition, res_all)
    parsed_all = list(csv.reader(io.StringIO(csv_all)))
    grand_row = parsed_all[-1]
    assert grand_row[0] == "Grand Total"
    assert grand_row[4] == ""  # gross_outflow None -> ""
    assert grand_row[5] == ""  # refunds_credits None -> ""
    assert grand_row[6] == ""  # net_amount None -> ""
    assert grand_row[7] == ""  # share_pct None -> ""


def test_raap_defect_4_payee_summary_cross_payee_refund_clamps_share_pct(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cross_payee_refund.db"
    init_database(db_path=db_path)
    yr = user_today(get_active_user_timezone(db_path=db_path)).year - 1
    cc = create_account(name="Card", account_type="credit_card", owner="person_1", db_path=db_path)
    aid = int(cc["id"])

    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-05-10",
        tx_type="cash_out",
        payee="Department Store A",
        amount=-175.0,
        category="shopping",
        db_path=db_path,
    )
    create_transaction(
        account_id=aid,
        posted_date=f"{yr}-05-14",
        tx_type="cash_in",
        payee="RETURN CREDIT PROCESSOR B",
        amount=110.0,
        category="shopping",
        db_path=db_path,
    )

    res = run_report_by_id("payee_summary", {"calendar_year": str(yr)}, db_path=db_path)
    assert len(res["rows"]) == 1
    row = res["rows"][0]
    assert row["payee"] == "Department Store A"
    assert row["net_spend"] == pytest.approx(175.0, abs=0.01)
    assert row["share_pct"] == pytest.approx(100.0, abs=0.1)
    assert 0.0 <= float(row["share_pct"]) <= 100.0
    assert 0.0 <= float(res["totals"]["share_pct"]) <= 100.0


def test_raap_defect_5_closed_account_paired_and_split_transfers_emit_hidden_warning(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "closed_transfer_warn.db"
    init_database(db_path=db_path)
    yr = user_today(get_active_user_timezone(db_path=db_path)).year - 1

    open_chk = create_account(name="Open Checking", account_type="checking", owner="person_1", db_path=db_path)
    open_roth = create_account(name="Open Roth", account_type="roth", owner="person_1", db_path=db_path)
    closed_ira = create_account(
        name="Closed Rollover IRA",
        account_type="traditional",
        owner="person_1",
        db_path=db_path,
    )
    closed_loan = create_account(
        name="Paid Off Mortgage",
        account_type="loan",
        owner="person_1",
        db_path=db_path,
    )

    # Record paired transfer Closed IRA -> Open Roth ($40,000) and split transfer Open Checking -> Closed Loan
    create_transaction(
        account_id=int(closed_ira["id"]),
        posted_date=f"{yr}-04-01",
        tx_type="transfer",
        payee="IRA Transfer to Roth",
        amount=-40000.0,
        transfer_account_id=int(open_roth["id"]),
        db_path=db_path,
    )
    create_transaction(
        account_id=int(open_chk["id"]),
        posted_date=f"{yr}-05-01",
        tx_type="cash_out",
        payee="Final Mortgage Payment",
        amount=-1500.0,
        splits=[
            {
                "amount": -1450.0,
                "category": "transfer",
                "transfer_account_id": int(closed_loan["id"]),
                "memo": "Final principal",
            },
            {"amount": -50.0, "category": "interest", "memo": "Final interest"},
        ],
        db_path=db_path,
    )

    with get_db_connection(db_path=db_path, write=True) as wconn:
        wconn.execute(
            "UPDATE accounts SET is_closed = 1 WHERE id IN (?, ?)",
            (int(closed_ira["id"]), int(closed_loan["id"])),
        )

    for rid in (
        "spending_by_category",
        "cash_flow_by_period",
        "payee_summary",
        "tax_deductions_and_contributions",
    ):
        res = run_report_by_id(rid, {"calendar_year": str(yr)}, db_path=db_path)
        hidden_warns = [
            w for w in res["warnings"] if w.get("warning_type") == "excluded_hidden_accounts"
        ]
        assert len(hidden_warns) == 1, f"Expected excluded_hidden_accounts warning on {rid}"
        warn = hidden_warns[0]
        assert set(warn["account_ids"]) == {int(closed_ira["id"]), int(closed_loan["id"])}
        counts_by_aid = {int(a["account_id"]): int(a["tx_count"]) for a in warn["accounts"]}
        assert counts_by_aid == {int(closed_ira["id"]): 1, int(closed_loan["id"]): 1}


def test_raap_defect_6_salt_subcategories_general_taxes_caveat_and_federal_exclusion(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "salt_subcategories.db"
    init_database(db_path=db_path)
    yr = user_today(get_active_user_timezone(db_path=db_path)).year - 1
    chk = create_account(name="Checking", account_type="checking", owner="person_1", db_path=db_path)
    aid = int(chk["id"])

    seeded = [
        ("real_estate_tax", -4200.0),
        ("taxes:property", -1800.0),
        ("state_tax", -2100.0),
        ("local_tax", -450.0),
        ("taxes:state_income", -900.0),
        ("sales_tax", -300.0),
        ("taxes", -1500.0),
        ("federal_tax", -8000.0),
        ("taxes:federal", -3500.0),
        ("fica", -2200.0),
    ]
    for idx, (cat_str, amt) in enumerate(seeded, 1):
        create_transaction(
            account_id=aid,
            posted_date=f"{yr}-06-{idx:02d}",
            tx_type="cash_out",
            payee=f"Tax Authority {idx}",
            amount=amt,
            category=cat_str,
            db_path=db_path,
        )

    res = run_report_by_id(
        "tax_deductions_and_contributions",
        {"calendar_year": str(yr)},
        db_path=db_path,
    )
    salt_rows = [
        r
        for r in res["rows"]
        if r["tax_group"] == "Schedule A — Property & State/Local Taxes"
    ]
    # Explicit federal_tax ($8,000), taxes:federal ($3,500), and fica ($2,200) must be EXCLUDED;
    # the 7 property / SALT / general taxes rows sum to 4200+1800+2100+450+900+300+1500 = $11,250.00
    salt_total = sum(float(r["amount"]) for r in salt_rows)
    assert salt_total == pytest.approx(11250.0, abs=0.01)

    by_lbl = {r["category_label"]: r for r in salt_rows}
    assert "Federal Tax" not in by_lbl
    assert "Taxes: Federal" not in by_lbl
    assert "Fica" not in by_lbl

    assert "property or real estate tax" in by_lbl["Real Estate Tax"]["notes"]
    assert "property or real estate tax" in by_lbl["Taxes: Property"]["notes"]
    assert "state or local tax outlay" in by_lbl["State Tax"]["notes"]
    assert "state or local tax outlay" in by_lbl["Local Tax"]["notes"]
    assert "state or local tax outlay" in by_lbl["Taxes: State Income"]["notes"]
    assert "state or local tax outlay" in by_lbl["Sales Tax"]["notes"]
    assert "may include non-deductible federal income or FICA taxes" in by_lbl["Taxes"]["notes"]


def test_milestone_2b_sqlite_category_rules_custom_income_schedules_form_8606_and_schedule_a_parity(
    tmp_path: Path,
) -> None:
    from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry

    db_path = tmp_path / "m2b_tax_and_cashflow.db"
    init_database(db_path=db_path)
    tz = get_active_user_timezone(db_path=db_path)
    today = user_today(tz)
    yr = today.year - 1
    ref_eoy = f"{yr}-12-31"

    update_user_profile(
        {
            "person_1_name": "Alex",
            "person_2_name": "Blair",
            "filing_status": "married_filing_jointly",
            "has_partner": True,
            "birth_year": yr - 52,
            "spouse_birth_year": yr - 50,
            "is_retired": False,
            "spouse_is_retired": False,
        },
        db_path=db_path,
    )

    chk = create_account(name="Joint Checking", account_type="checking", owner="joint", db_path=db_path)
    hsa = create_account(name="Alex HSA", account_type="hsa", owner="person_1", db_path=db_path)
    ira_p1 = create_account(name="Alex Trad IRA", account_type="traditional", owner="person_1", db_path=db_path)
    ira_p2 = create_account(name="Blair Trad IRA", account_type="traditional", owner="person_2", db_path=db_path)

    # Custom Income + Expense categories mapped to Schedule C, Schedule E, Schedule A, and Credits
    create_category_rule(
        category_key="consulting_income",
        display_name="Consulting Income",
        flow_group="earned_income",
        tax_group="sched_c_business",
        db_path=db_path,
    )
    create_category_rule(
        category_key="consulting_software",
        display_name="Consulting Software",
        flow_group="essential",
        tax_group="sched_c_business",
        db_path=db_path,
    )
    create_category_rule(
        category_key="rental_income",
        display_name="Rental Income",
        flow_group="other_inflow",
        tax_group="sched_e_rental",
        db_path=db_path,
    )
    create_category_rule(
        category_key="rental_repairs",
        display_name="Rental Repairs",
        flow_group="essential",
        tax_group="sched_e_rental",
        db_path=db_path,
    )
    create_category_rule(
        category_key="healthcare:orthodontics",
        display_name="Healthcare: Orthodontics",
        flow_group="essential",
        tax_group="medical",
        db_path=db_path,
    )
    create_category_rule(
        category_key="charity:animal_shelter",
        display_name="Charity: Animal Shelter",
        flow_group="discretionary",
        tax_group="charitable",
        db_path=db_path,
    )
    create_category_rule(
        category_key="taxes:county_real_estate",
        display_name="Taxes: County Real Estate",
        flow_group="essential",
        tax_group="property_tax",
        db_path=db_path,
    )
    create_category_rule(
        category_key="taxes:state_estimated",
        display_name="Taxes: State Estimated",
        flow_group="essential",
        tax_group="state_local_tax",
        db_path=db_path,
    )
    create_category_rule(
        category_key="taxes:irs_estimated",
        display_name="Taxes: IRS Estimated",
        flow_group="essential",
        tax_group="federal_income_tax",
        db_path=db_path,
    )
    create_category_rule(
        category_key="college_529_tuition",
        display_name="College Tuition",
        flow_group="essential",
        tax_group="education_8863_529",
        db_path=db_path,
    )
    create_category_rule(
        category_key="home_solar_credit",
        display_name="Solar Panel Install",
        flow_group="non_recurring",
        tax_group="adjustments_and_credits",
        db_path=db_path,
    )

    # Seed transactions across yr
    create_transaction(chk["id"], f"{yr}-02-15", "Client Retainer", 18000.0, tx_type="cash_in", category="consulting_income", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-02-20", "Cloud Hosting", -1400.0, tx_type="cash_out", category="consulting_software", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-03-01", "Duplex Tenant Rent", 24000.0, tx_type="cash_in", category="rental_income", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-03-12", "Plumber Duplex", -2200.0, tx_type="cash_out", category="rental_repairs", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-04-10", "Ortho Clinic", -3200.0, tx_type="cash_out", category="healthcare:orthodontics", db_path=db_path)
    create_transaction(hsa["id"], f"{yr}-04-18", "HSA Pharmacy", -600.0, tx_type="cash_out", category="healthcare:orthodontics", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-05-05", "Humane Society", -1750.0, tx_type="cash_out", category="charity:animal_shelter", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-06-15", "County Assessor", -5100.0, tx_type="cash_out", category="taxes:county_real_estate", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-06-20", "State Dept Revenue", -2900.0, tx_type="cash_out", category="taxes:state_estimated", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-06-25", "US Treasury 1040-ES", -9500.0, tx_type="cash_out", category="taxes:irs_estimated", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-08-15", "Daycare Center", -4800.0, tx_type="cash_out", category="childcare", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-09-01", "State University", -6500.0, tx_type="cash_out", category="college_529_tuition", db_path=db_path)
    create_transaction(chk["id"], f"{yr}-10-01", "Clean Energy Co", -4100.0, tx_type="cash_out", category="home_solar_credit", db_path=db_path)

    # Form 8606 Non-Deductible IRA Basis: P1 direct deposit ($7,500) + P2 Checking -> Trad IRA transfer ($8,600)
    create_transaction(
        ira_p1["id"],
        f"{yr}-04-01",
        "After-Tax IRA Contribution",
        7500.0,
        tx_type="cash_in",
        category="nondeductible_ira_contribution",
        db_path=db_path,
    )
    create_transaction(
        chk["id"],
        f"{yr}-04-02",
        "Spouse Backdoor Step 1",
        -8600.0,
        tx_type="transfer",
        category="nondeductible_ira_contribution",
        transfer_account_id=int(ira_p2["id"]),
        db_path=db_path,
    )

    # 1. Verify SQLite-driven Cash-Flow Telemetry & Schedule A auto-derived baseline parity
    cf = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=ref_eoy)
    assert cf["inflow_breakdown"]["earned_income"] == pytest.approx(18000.0, abs=0.01)
    assert cf["inflow_breakdown"]["other_one_off_inflows"] == pytest.approx(24000.0, abs=0.01)
    sched_a = cf["schedule_a_deductions"]
    assert sched_a["register_property_tax_annual"] == pytest.approx(5100.0, abs=0.01)  # excludes $2,900 state_local_tax & $9,500 federal
    assert sched_a["register_charitable_annual"] == pytest.approx(1750.0, abs=0.01)
    assert sched_a["register_medical_annual"] == pytest.approx(3200.0, abs=0.01)  # excludes $600 HSA disbursement

    cat_sum_by_key = {c["category_key"]: c for c in cf["category_summary"]}
    assert cat_sum_by_key["consulting_income"]["inflow_12m"] == pytest.approx(18000.0, abs=0.01)
    assert cat_sum_by_key["rental_income"]["inflow_12m"] == pytest.approx(24000.0, abs=0.01)

    # 2. Verify Spending by Category (flow_view="income") routes Consulting -> earned_salary & Rental -> other_inflows
    inc_rep = run_report_by_id(
        "spending_by_category",
        {"calendar_year": str(yr), "flow_view": "income"},
        db_path=db_path,
    )
    inc_by_key = {r["category_key"]: float(r["net_amount"]) for r in inc_rep["rows"]}
    assert inc_by_key["earned_salary"] == pytest.approx(18000.0, abs=0.01)
    assert inc_by_key["other_inflows"] == pytest.approx(24000.0, abs=0.01)

    # 3. Verify Cash Flow by Period counts Consulting ($18k) + Rental ($24k) + direct IRA contribution ($7.5k) = $49,500 in inflows
    cf_rep = run_report_by_id(
        "cash_flow_by_period",
        {"granularity": "annual", "calendar_year": str(yr)},
        db_path=db_path,
    )
    assert float(cf_rep["totals"]["inflows"]) == pytest.approx(49500.0, abs=0.01)

    # 4. Verify Tax Deductions & Contributions across all new schedules & Form 8606 per-spouse attribution
    tax_rep = run_report_by_id(
        "tax_deductions_and_contributions",
        {"calendar_year": str(yr)},
        db_path=db_path,
    )
    sub_by_grp = {st["label"]: float(st["amount"]) for st in tax_rep["subtotals"]}
    assert sub_by_grp["Schedule A — Charitable Giving"] == pytest.approx(1750.0, abs=0.01)
    assert sub_by_grp["Schedule A — Medical & Healthcare"] == pytest.approx(3200.0, abs=0.01)
    assert sub_by_grp["HSA Medical Disbursements (Form 8889)"] == pytest.approx(600.0, abs=0.01)
    assert sub_by_grp["Schedule A — Property & State/Local Taxes"] == pytest.approx(8000.0, abs=0.01)
    assert sub_by_grp["Federal Income & Estimated Taxes (Form 1040 / 1040-ES)"] == pytest.approx(9500.0, abs=0.01)
    assert sub_by_grp["Non-Deductible Traditional IRA Basis (Form 8606)"] == pytest.approx(16100.0, abs=0.01)
    assert sub_by_grp["Schedule C — Self-Employment & Business"] == pytest.approx(19400.0, abs=0.01)
    assert sub_by_grp["Schedule E — Rental Property & Royalties"] == pytest.approx(26200.0, abs=0.01)
    assert sub_by_grp["Tax Credits, Education & Adjustments (Forms 2441 / 8863 / Schedule 1)"] == pytest.approx(15400.0, abs=0.01)

    tax_p1 = run_report_by_id(
        "tax_deductions_and_contributions",
        {"calendar_year": str(yr), "owner": "person_1"},
        db_path=db_path,
    )
    p1_8606 = [r for r in tax_p1["rows"] if r["tax_group"] == "Non-Deductible Traditional IRA Basis (Form 8606)"]
    assert len(p1_8606) == 1 and float(p1_8606[0]["amount"]) == pytest.approx(7500.0, abs=0.01)

    tax_p2 = run_report_by_id(
        "tax_deductions_and_contributions",
        {"calendar_year": str(yr), "owner": "person_2"},
        db_path=db_path,
    )
    p2_8606 = [r for r in tax_p2["rows"] if r["tax_group"] == "Non-Deductible Traditional IRA Basis (Form 8606)"]
    assert len(p2_8606) == 1 and float(p2_8606[0]["amount"]) == pytest.approx(8600.0, abs=0.01)


