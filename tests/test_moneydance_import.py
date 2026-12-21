"""
Comprehensive unit and SQLite roundtrip tests for `ebenezer.moneydance_import`:
  - Investment `real_xfr_splits` matrix (active mirror, self-transfer, unselected account)
  - `SHARES_OUT` average-cost reduction and full exit
  - Multi-security swaps with & without residual cash
  - `NON_SPEND_CATEGORIES` account names across all 3 Moneydance transfer branches (`P0-09`)
  - Chronological `csplit` stock split replay + `csnap` spike sanitization
  - Selective `merge` and `replace_accounts` round-trips
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from ebenezer.config import (
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    TX_TYPE_TRANSFER,
)
from ebenezer.db.categories_and_payees import CANONICAL_NON_SPEND_SEED_KEYS
from ebenezer.database import (
    compute_account_ledgers,
    create_capex_item,
    export_backup_dict,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_accounts,
    list_capex_items,
    list_category_rules,
    list_transactions,
    update_user_profile,
    upsert_category_rule,
)
from ebenezer.datafile_manager import (
    create_datafile,
    get_datafiles_status_readonly,
    switch_datafile,
)
from ebenezer.main import app
from ebenezer.moneydance_import import (
    convert_moneydance_to_backup_dict,
    is_moneydance_json_dict,
)


def _recent_md_dates(*days_ago: int) -> list[str]:
    today = eastern_today()
    return [(today - timedelta(days=d)).strftime("%Y%m%d") for d in days_ago]


def _base_md_currencies() -> list[dict]:
    return [
        {
            "obj_type": "curr",
            "id": "USD",
            "currid": "USD",
            "type": "c",
            "dec": "2",
            "isbase": "y",
            "rrate": "1.0",
        },
        {
            "obj_type": "curr",
            "id": "sec_vti",
            "type": "s",
            "dec": "4",
            "ticker": "VTI",
            "name": "Vanguard Total Stock ETF",
            "rrate": "0.004",
        },
        {
            "obj_type": "curr",
            "id": "sec_vtsmx",
            "type": "s",
            "dec": "4",
            "ticker": "VTSMX",
            "name": "Vanguard Index Mutual",
            "rrate": "0.01",
        },
        {
            "obj_type": "curr",
            "id": "sec_vtsax",
            "type": "s",
            "dec": "4",
            "ticker": "VTSAX",
            "name": "Vanguard Admiral Mutual",
            "rrate": "0.01",
        },
    ]


def test_moneydance_investment_real_xfr_splits_matrix(tmp_path: Path) -> None:
    d_open, d_active, d_self, d_unsel = _recent_md_dates(40, 30, 20, 10)
    md_payload = {
        "metadata": {"version": "2024.4"},
        "all_items": [
            *_base_md_currencies(),
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {
                "obj_type": "acct",
                "id": "b_chk",
                "type": "b",
                "parentid": "root",
                "name": "Checking",
                "currid": "USD",
                "sbal": "2000000",
            },
            {
                "obj_type": "acct",
                "id": "v_brok",
                "type": "v",
                "parentid": "root",
                "name": "Taxable Brokerage",
                "currid": "USD",
                "sbal": "500000",
            },
            {
                "obj_type": "acct",
                "id": "v_sub_vti",
                "type": "s",
                "parentid": "v_brok",
                "name": "Vanguard Total Stock ETF",
                "currid": "sec_vti",
            },
            {
                "obj_type": "acct",
                "id": "c_unselected",
                "type": "c",
                "parentid": "root",
                "name": "Rewards Card",
                "currid": "USD",
                "sbal": "-20000",
            },
            {
                "obj_type": "acct",
                "id": "b_unselected",
                "type": "b",
                "parentid": "root",
                "name": "External Savings",
                "currid": "USD",
                "sbal": "100000",
            },
            # 1. Investment BUY + active real_xfr_splits leg from Checking ($2,500)
            {
                "obj_type": "txn",
                "id": "tx_buy_active_xfr",
                "acctid": "v_brok",
                "dt": d_active,
                "desc": "Buy VTI Funded by Checking",
                "0.acctid": "v_sub_vti",
                "0.pamt": "-250000",
                "0.samt": "100000",  # 10.0000 shares (dec=4)
                "1.acctid": "b_chk",
                "1.pamt": "250000",
                "1.samt": "-250000",
                "1.splittype": "xfr",
            },
            # 2. Investment BUY + self-transfer real_xfr_splits leg (sid == pid, net = +100.00)
            {
                "obj_type": "txn",
                "id": "tx_buy_self_xfr",
                "acctid": "v_brok",
                "dt": d_self,
                "desc": "Buy VTI Self Rebate",
                "0.acctid": "v_sub_vti",
                "0.pamt": "-50000",
                "0.samt": "20000",  # 2.0000 shares
                "1.acctid": "v_brok",
                "1.pamt": "25000",
                "1.samt": "-15000",
                "1.splittype": "xfr",
            },
            # 3. Investment BUY + unselected real_xfr_splits legs (Rewards Card -$300, External Savings +$400)
            {
                "obj_type": "txn",
                "id": "tx_buy_unsel_xfr",
                "acctid": "v_brok",
                "dt": d_unsel,
                "desc": "Buy VTI Mixed Funding",
                "0.acctid": "v_sub_vti",
                "0.pamt": "-100000",
                "0.samt": "40000",  # 4.0000 shares
                "1.acctid": "c_unselected",
                "1.pamt": "-30000",
                "1.samt": "30000",
                "1.splittype": "xfr",
                "2.acctid": "b_unselected",
                "2.pamt": "40000",
                "2.samt": "-40000",
                "2.splittype": "xfr",
            },
        ],
    }

    assert is_moneydance_json_dict(md_payload) is True
    db_path = tmp_path / "md_real_xfr.db"
    init_database(db_path=db_path)
    import_backup_dict(
        md_payload,
        db_path=db_path,
        selected_account_ids={"b_chk", "v_brok"},
    )

    accts = {a["name"]: a for a in list_accounts(db_path=db_path)}
    assert set(accts.keys()) == {"Checking", "Taxable Brokerage"}
    chk_id = accts["Checking"]["id"]
    brok_id = accts["Taxable Brokerage"]["id"]

    brok_txs = list_transactions(account_id=brok_id, db_path=db_path)
    chk_txs = list_transactions(account_id=chk_id, db_path=db_path)

    active_brok = next(t for t in brok_txs if t["external_id"] == "md:xfr:tx_buy_active_xfr:1:p")
    active_chk = next(t for t in chk_txs if t["external_id"] == "md:xfr:tx_buy_active_xfr:1:s")
    assert active_brok["tx_type"] == TX_TYPE_TRANSFER
    assert active_brok["amount"] == pytest.approx(2500.00)
    assert active_brok["transfer_account_id"] == chk_id
    assert active_brok["transfer_tx_id"] == active_chk["id"]
    assert active_chk["tx_type"] == TX_TYPE_TRANSFER
    assert active_chk["amount"] == pytest.approx(-2500.00)
    assert active_chk["transfer_account_id"] == brok_id
    assert active_chk["transfer_tx_id"] == active_brok["id"]

    self_tx = next(t for t in brok_txs if t["external_id"] == "md:selfxfr:tx_buy_self_xfr:1")
    assert self_tx["tx_type"] == TX_TYPE_TRANSFER
    assert self_tx["transfer_account_id"] is None
    assert self_tx["amount"] == pytest.approx(100.00)

    unsel_cc = next(t for t in brok_txs if t["external_id"] == "md:extxfr:tx_buy_unsel_xfr:1")
    assert unsel_cc["tx_type"] == TX_TYPE_CASH_OUT
    assert unsel_cc["category"] == "rewards_card"
    assert unsel_cc["amount"] == pytest.approx(-300.00)
    assert unsel_cc["transfer_account_id"] is None

    unsel_bank = next(t for t in brok_txs if t["external_id"] == "md:extxfr:tx_buy_unsel_xfr:2")
    assert unsel_bank["tx_type"] == TX_TYPE_CASH_IN
    assert unsel_bank["category"] == "external_savings"
    assert unsel_bank["amount"] == pytest.approx(400.00)

    rules = {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_path)}
    assert rules["rewards_card"] == "discretionary"
    assert rules["external_savings"] == "non_recurring"

    ledgers = compute_account_ledgers(db_path=db_path)["accounts_by_id"]
    # Checking: 20,000 - 2,500 = 17,500
    assert ledgers[chk_id]["cash_balance"] == pytest.approx(17500.00)
    # Brokerage: 5,000 + (-2500+2500) + (-500+100) + (-1000-300+400) = 3,700
    assert ledgers[brok_id]["cash_balance"] == pytest.approx(3700.00)
    assert ledgers[brok_id]["positions"][0]["shares"] == pytest.approx(16.0)


def test_moneydance_shares_out_and_proportional_cost_basis(tmp_path: Path) -> None:
    d1, d2, d3 = _recent_md_dates(30, 20, 10)
    md_payload = {
        "all_items": [
            *_base_md_currencies(),
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {
                "obj_type": "acct",
                "id": "v_brok",
                "type": "v",
                "parentid": "root",
                "name": "Brokerage",
                "currid": "USD",
                "sbal": "1000000",
            },
            {
                "obj_type": "acct",
                "id": "v_sub_vti",
                "type": "s",
                "parentid": "v_brok",
                "name": "Vanguard Total Stock ETF",
                "currid": "sec_vti",
            },
            {
                "obj_type": "txn",
                "id": "tx_buy_100",
                "acctid": "v_brok",
                "dt": d1,
                "desc": "Buy 100 VTI",
                "0.acctid": "v_sub_vti",
                "0.pamt": "-1000000",
                "0.samt": "1000000",  # 100.0000 shares @ $100
            },
            {
                "obj_type": "txn",
                "id": "tx_out_40",
                "acctid": "v_brok",
                "dt": d2,
                "desc": "Journal Out 40 VTI",
                "0.acctid": "v_sub_vti",
                "0.pamt": "0",
                "0.samt": "-400000",  # -40.0000 shares
            },
            {
                "obj_type": "txn",
                "id": "tx_out_60",
                "acctid": "v_brok",
                "dt": d3,
                "desc": "Journal Out Remaining 60 VTI",
                "0.acctid": "v_sub_vti",
                "0.pamt": "0",
                "0.samt": "-600000",  # -60.0000 shares
            },
        ],
    }

    db_partial = tmp_path / "md_shares_out_partial.db"
    partial_only = {
        "all_items": [it for it in md_payload["all_items"] if it.get("id") != "tx_out_60"]
    }
    init_database(db_path=db_partial)
    import_backup_dict(partial_only, db_path=db_partial)
    brok_id = list_accounts(db_path=db_partial)[0]["id"]
    txs = list_transactions(account_id=brok_id, db_path=db_partial)
    out_tx = next(t for t in txs if t["external_id"] == "md:sec:tx_out_40")
    assert out_tx["tx_type"] == TX_TYPE_SHARES_OUT
    assert out_tx["amount"] == pytest.approx(0.0)
    assert out_tx["category"] == "transfer"
    assert out_tx["cost_basis_delta"] == pytest.approx(0.0)
    assert out_tx["shares_delta"] == pytest.approx(-40.0)

    led_partial = compute_account_ledgers(db_path=db_partial)["accounts_by_id"][brok_id]
    assert led_partial["cash_balance"] == pytest.approx(0.0)
    assert led_partial["positions"][0]["shares"] == pytest.approx(60.0)
    assert led_partial["positions"][0]["cost_basis_total"] == pytest.approx(6000.0)

    db_full = tmp_path / "md_shares_out_full.db"
    init_database(db_path=db_full)
    import_backup_dict(md_payload, db_path=db_full)
    brok_full_id = list_accounts(db_path=db_full)[0]["id"]
    led_full = compute_account_ledgers(db_path=db_full)["accounts_by_id"][brok_full_id]
    assert led_full["positions"] == []


def test_moneydance_multi_security_swaps_with_and_without_residual_cash(tmp_path: Path) -> None:
    d1, d2, d3, d4 = _recent_md_dates(40, 30, 20, 10)
    md_payload = {
        "all_items": [
            *_base_md_currencies(),
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {
                "obj_type": "acct",
                "id": "v_ira",
                "type": "v",
                "parentid": "root",
                "name": "Rollover IRA",
                "currid": "USD",
                "sbal": "1000000",
            },
            {
                "obj_type": "acct",
                "id": "v_sub_vtsmx",
                "type": "s",
                "parentid": "v_ira",
                "name": "VTSMX",
                "currid": "sec_vtsmx",
            },
            {
                "obj_type": "acct",
                "id": "v_sub_vtsax",
                "type": "s",
                "parentid": "v_ira",
                "name": "VTSAX",
                "currid": "sec_vtsax",
            },
            {
                "obj_type": "acct",
                "id": "v_sub_vti",
                "type": "s",
                "parentid": "v_ira",
                "name": "VTI",
                "currid": "sec_vti",
            },
            # Initial holding: 100 VTSMX ($10,000)
            {
                "obj_type": "txn",
                "id": "tx_init",
                "acctid": "v_ira",
                "dt": d1,
                "desc": "Buy VTSMX",
                "0.acctid": "v_sub_vtsmx",
                "0.pamt": "-1000000",
                "0.samt": "1000000",
            },
            # Swap 1: -50 VTSMX + +48.5 VTSAX + +$12.34 residual cash
            {
                "obj_type": "txn",
                "id": "tx_swap_pos_cash",
                "acctid": "v_ira",
                "dt": d2,
                "desc": "Exchange VTSMX to VTSAX",
                "0.acctid": "v_sub_vtsmx",
                "0.pamt": "500000",
                "0.samt": "-500000",
                "1.acctid": "v_sub_vtsax",
                "1.pamt": "-498766",
                "1.samt": "485000",
            },
            # Swap 2: Dividend-flagged swap (-20 VTSMX -> +19.5 VTI) with -$5.00 fee/residual outflow
            {
                "obj_type": "txn",
                "id": "tx_swap_div_fee",
                "acctid": "v_ira",
                "dt": d3,
                "desc": "Dividend Reinvest Swap",
                "reinvest": "y",
                "0.acctid": "v_sub_vtsmx",
                "0.pamt": "200000",
                "0.samt": "-200000",
                "1.acctid": "v_sub_vti",
                "1.pamt": "-200500",
                "1.samt": "195000",
            },
            # Swap 3: Zero-cash exact swap (-30 VTSMX -> +30 VTSAX, residual == $0.00 -> omits msec-cash)
            {
                "obj_type": "txn",
                "id": "tx_swap_zero_cash",
                "acctid": "v_ira",
                "dt": d4,
                "desc": "Exact Share Conversion",
                "0.acctid": "v_sub_vtsmx",
                "0.pamt": "300000",
                "0.samt": "-300000",
                "1.acctid": "v_sub_vtsax",
                "1.pamt": "-300000",
                "1.samt": "300000",
            },
        ],
    }

    db_path = tmp_path / "md_swaps.db"
    init_database(db_path=db_path)
    import_backup_dict(md_payload, db_path=db_path)
    ira_id = list_accounts(db_path=db_path)[0]["id"]
    txs = list_transactions(account_id=ira_id, db_path=db_path)
    by_ext = {t["external_id"]: t for t in txs}

    assert by_ext["md:msec:tx_swap_pos_cash:0"]["tx_type"] == TX_TYPE_SHARES_OUT
    assert by_ext["md:msec:tx_swap_pos_cash:1"]["tx_type"] == TX_TYPE_SHARES_IN
    assert by_ext["md:msec-cash:tx_swap_pos_cash"]["tx_type"] == TX_TYPE_CASH_IN
    assert by_ext["md:msec-cash:tx_swap_pos_cash"]["category"] == "other_inflow"
    assert by_ext["md:msec-cash:tx_swap_pos_cash"]["amount"] == pytest.approx(12.34)

    assert by_ext["md:msec:tx_swap_div_fee:0"]["tx_type"] == TX_TYPE_SHARES_OUT
    assert by_ext["md:msec:tx_swap_div_fee:1"]["tx_type"] == TX_TYPE_REINVEST_DIV
    assert by_ext["md:msec-cash:tx_swap_div_fee"]["tx_type"] == TX_TYPE_CASH_OUT
    assert by_ext["md:msec-cash:tx_swap_div_fee"]["category"] == "investment"
    assert by_ext["md:msec-cash:tx_swap_div_fee"]["amount"] == pytest.approx(-5.00)

    assert "md:msec-cash:tx_swap_zero_cash" not in by_ext

    ledger = compute_account_ledgers(db_path=db_path)["accounts_by_id"][ira_id]
    assert ledger["cash_balance"] == pytest.approx(12.34 - 5.00)
    pos_shares = {p["ticker"]: p["shares"] for p in ledger["positions"]}
    assert "VTSMX" not in pos_shares
    assert pos_shares["VTSAX"] == pytest.approx(78.5)
    assert pos_shares["VTI"] == pytest.approx(19.5)


@pytest.mark.parametrize(
    "acct_name",
    ["Investment", "Income", "Interest", "Dividend", "Transfer", "Salary", "Pension", "CapEx"],
)
def test_moneydance_non_spend_category_account_names_rewritten_across_all_3_branches(
    tmp_path: Path, acct_name: str
) -> None:
    d_inact, d_cash, d_split, d_inv = _recent_md_dates(40, 30, 20, 10)
    norm_expected = f"{acct_name.lower()}_account"
    md_payload = {
        "all_items": [
            *_base_md_currencies(),
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {
                "obj_type": "acct",
                "id": "b_chk",
                "type": "b",
                "parentid": "root",
                "name": "Everyday Checking",
                "currid": "USD",
                "sbal": "500000",
            },
            {
                "obj_type": "acct",
                "id": "v_brok",
                "type": "v",
                "parentid": "root",
                "name": "Brokerage",
                "currid": "USD",
                "sbal": "500000",
            },
            {
                "obj_type": "acct",
                "id": "v_sub_vti",
                "type": "s",
                "parentid": "v_brok",
                "name": "VTI",
                "currid": "sec_vti",
            },
            # Unselected / inactive accounts named after NON_SPEND_CATEGORIES:
            # 1) Inactive bank parent (Branch L823)
            {
                "obj_type": "acct",
                "id": "b_inact_reserved",
                "type": "b",
                "parentid": "root",
                "name": acct_name,
                "currid": "USD",
                "is_inactive": "y",
            },
            # 2) Unselected credit card (Branch L939)
            {
                "obj_type": "acct",
                "id": "c_unsel_reserved",
                "type": "c",
                "parentid": "root",
                "name": acct_name,
                "currid": "USD",
            },
            # 3) Unselected loan (Branch L1276 real_xfr_splits)
            {
                "obj_type": "acct",
                "id": "l_unsel_reserved",
                "type": "l",
                "parentid": "root",
                "name": acct_name,
                "currid": "USD",
            },
            {"obj_type": "acct", "id": "e_groc", "type": "e", "parentid": "root", "name": "Groceries"},
            # Branch 1 (L823): inactive parent transfers into Checking
            {
                "obj_type": "txn",
                "id": "tx_b1",
                "acctid": "b_inact_reserved",
                "dt": d_inact,
                "desc": "Inactive Parent Xfer",
                "0.acctid": "b_chk",
                "0.pamt": "-10000",
                "0.samt": "10000",
                "0.splittype": "xfr",
            },
            # Branch 2a (L939) single leg: Checking pays unselected credit card
            {
                "obj_type": "txn",
                "id": "tx_b2_single",
                "acctid": "b_chk",
                "dt": d_cash,
                "desc": "Card Payment",
                "0.acctid": "c_unsel_reserved",
                "0.pamt": "-20000",
                "0.samt": "20000",
                "0.splittype": "xfr",
            },
            # Branch 2b (L939) split leg: Checking split payment with groceries + unselected card
            {
                "obj_type": "txn",
                "id": "tx_b2_split",
                "acctid": "b_chk",
                "dt": d_split,
                "desc": "Split Outflow",
                "0.acctid": "e_groc",
                "0.pamt": "-5000",
                "0.samt": "5000",
                "1.acctid": "c_unsel_reserved",
                "1.pamt": "-15000",
                "1.samt": "15000",
                "1.splittype": "xfr",
            },
            # Branch 3 (L1276): investment real_xfr_splits referencing unselected loan
            {
                "obj_type": "txn",
                "id": "tx_b3_inv",
                "acctid": "v_brok",
                "dt": d_inv,
                "desc": "Buy VTI + Loan Xfer",
                "0.acctid": "v_sub_vti",
                "0.pamt": "-25000",
                "0.samt": "10000",
                "1.acctid": "l_unsel_reserved",
                "1.pamt": "-30000",
                "1.samt": "30000",
                "1.splittype": "xfr",
            },
        ],
    }

    db_path = tmp_path / f"md_nonspend_{acct_name.lower()}.db"
    init_database(db_path=db_path)
    import_backup_dict(
        md_payload,
        db_path=db_path,
        selected_account_ids={"b_chk", "v_brok"},
    )

    all_txs = list_transactions(db_path=db_path)
    by_ext = {t["external_id"]: t for t in all_txs}

    assert by_ext["md:inact-xfr:tx_b1:0"]["category"] == norm_expected
    assert by_ext["md:extxfr:tx_b2_single:0"]["category"] == norm_expected
    assert by_ext["md:split:tx_b2_split"]["splits"][1]["category"] == norm_expected
    assert by_ext["md:extxfr:tx_b3_inv:1"]["category"] == norm_expected
    assert norm_expected not in CANONICAL_NON_SPEND_SEED_KEYS

    rules = {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_path)}
    assert norm_expected in rules

    # Export -> re-import round-trip cleanly succeeds without triggering reserved category validation errors
    exported = export_backup_dict(db_path=db_path)
    rt_db = tmp_path / f"md_nonspend_rt_{acct_name.lower()}.db"
    import_backup_dict(exported, db_path=rt_db)
    rt_rules = {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=rt_db)}
    assert norm_expected in rt_rules


def test_p0_09_regression_moneydance_unselected_investment_capex_and_backup_category_rule_rejection(
    tmp_path: Path,
) -> None:
    d1, d2 = _recent_md_dates(20, 10)
    md_payload = {
        "all_items": [
            *_base_md_currencies(),
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b_chk", "type": "b", "parentid": "root", "name": "Checking", "sbal": "100000"},
            {"obj_type": "acct", "id": "v_inv", "type": "v", "parentid": "root", "name": "Investment"},
            {"obj_type": "acct", "id": "b_cap", "type": "b", "parentid": "root", "name": "CapEx"},
            {
                "obj_type": "txn",
                "id": "tx_inv",
                "acctid": "b_chk",
                "dt": d1,
                "desc": "To Investment",
                "0.acctid": "v_inv",
                "0.pamt": "-50000",
                "0.samt": "50000",
                "0.splittype": "xfr",
            },
            {
                "obj_type": "txn",
                "id": "tx_cap",
                "acctid": "b_chk",
                "dt": d2,
                "desc": "To CapEx",
                "0.acctid": "b_cap",
                "0.pamt": "-25000",
                "0.samt": "25000",
                "0.splittype": "xfr",
            },
        ],
    }
    converted = convert_moneydance_to_backup_dict(md_payload, selected_md_account_ids={"b_chk"})
    cats = {t["category"] for t in converted["tables"]["transactions"]}
    assert {"investment_account", "capex_account"} <= cats
    assert "investment" not in cats
    assert "capex" not in cats
    rule_keys = {r["category_key"] for r in converted["tables"]["category_rules"]}
    assert rule_keys == {"investment_account", "capex_account"}

    # import_backup_dict MUST reject reserved NON_SPEND_CATEGORIES keys in category_rules
    bad_backup = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [],
            "transactions": [],
            "category_rules": [{"category_key": "transfer", "spend_tier": "ignore"}],
        },
    }
    bad_db = tmp_path / "p0_09_bad_cat_rule.db"
    init_database(db_path=bad_db)
    with pytest.raises(ValueError, match="reserved system"):
        import_backup_dict(bad_backup, db_path=bad_db)


def test_moneydance_chronological_csplit_and_csnap_spike_sanitization(tmp_path: Path) -> None:
    d_buy1, d_snap_spike, d_split1, d_split2, d_buy2, d_snap_post = _recent_md_dates(
        60, 50, 40, 30, 20, 10
    )
    md_payload = {
        "all_items": [
            {
                "obj_type": "curr",
                "id": "USD",
                "currid": "USD",
                "type": "c",
                "dec": "2",
                "isbase": "y",
                "rrate": "1.0",
            },
            {
                "obj_type": "curr",
                "id": "sec_nvda",
                "type": "s",
                "dec": "4",
                "ticker": "NVDA",
                "name": "NVIDIA Corp",
                "rrate": "0.01",  # $100 spot
            },
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {
                "obj_type": "acct",
                "id": "v_brok",
                "type": "v",
                "parentid": "root",
                "name": "Growth Brokerage",
                "currid": "USD",
                "sbal": "5000000",
            },
            {
                "obj_type": "acct",
                "id": "v_sub_nvda",
                "type": "s",
                "parentid": "v_brok",
                "name": "NVIDIA Corp",
                "currid": "sec_nvda",
            },
            # Buy 10 shares @ $600 before splits ($6,000 cost basis)
            {
                "obj_type": "txn",
                "id": "tx_buy_pre",
                "acctid": "v_brok",
                "dt": d_buy1,
                "desc": "Buy 10 NVDA",
                "0.acctid": "v_sub_nvda",
                "0.pamt": "-600000",
                "0.samt": "100000",
            },
            # Decimal-shift spike snapshot (1/urt = $6000 -> >4x vs $600 trade ref) -> sanitized out!
            {"obj_type": "csnap", "curr": "sec_nvda", "dt": d_snap_spike, "urt": str(1.0 / 6000.0)},
            # Split 1: 2-for-1 via oldshrs/newshrs -> 10 -> 20 (+10 shares_delta)
            {"obj_type": "csplit", "id": "sp1", "curr": "sec_nvda", "dt": d_split1, "oldshrs": "1", "newshrs": "2"},
            # Split 2: 3-for-1 via ratio -> 20 -> 60 (+40 shares_delta)
            {"obj_type": "csplit", "id": "sp2", "curr": "sec_nvda", "dt": d_split2, "ratio": "3"},
            # Buy 5 shares @ $100 after splits ($500 cost basis)
            {
                "obj_type": "txn",
                "id": "tx_buy_post",
                "acctid": "v_brok",
                "dt": d_buy2,
                "desc": "Buy 5 NVDA",
                "0.acctid": "v_sub_nvda",
                "0.pamt": "-50000",
                "0.samt": "50000",
            },
            {"obj_type": "csnap", "curr": "sec_nvda", "dt": d_snap_post, "urt": "0.01"},  # $100
        ],
    }

    converted = convert_moneydance_to_backup_dict(md_payload)
    # Verify spike snapshot was dropped and $100 post-split snapshot was kept
    nvda_spots = [(dt, p) for sym, dt, p in converted["spot_prices"] if sym == "NVDA"]
    assert all(p < 1000.0 for _, p in nvda_spots)

    db_path = tmp_path / "md_csplit.db"
    init_database(db_path=db_path)
    import_backup_dict(converted, db_path=db_path)
    brok_id = list_accounts(db_path=db_path)[0]["id"]
    txs = list_transactions(account_id=brok_id, db_path=db_path)
    split_txs = sorted(
        (t for t in txs if t["tx_type"] == TX_TYPE_STOCK_SPLIT),
        key=lambda t: t["posted_date"],
    )
    assert [t["shares_delta"] for t in split_txs] == [pytest.approx(10.0), pytest.approx(40.0)]

    ledger = compute_account_ledgers(db_path=db_path)["accounts_by_id"][brok_id]
    pos = ledger["positions"][0]
    assert pos["ticker"] == "NVDA"
    assert pos["shares"] == pytest.approx(65.0)
    assert pos["cost_basis_total"] == pytest.approx(6500.0)


def test_moneydance_selective_merge_and_replace_accounts_roundtrip(tmp_path: Path) -> None:
    d1, d2 = _recent_md_dates(20, 10)
    md_batch_1 = {
        "all_items": [
            *_base_md_currencies(),
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b_chk", "type": "b", "parentid": "root", "name": "Checking", "sbal": "500000"},
            {"obj_type": "acct", "id": "b_skip", "type": "b", "parentid": "root", "name": "Skipped Acct", "sbal": "100000"},
            {"obj_type": "acct", "id": "e_groc", "type": "e", "parentid": "root", "name": "Groceries"},
            {
                "obj_type": "txn",
                "id": "tx_groc_1",
                "acctid": "b_chk",
                "dt": d1,
                "desc": "Market",
                "0.acctid": "e_groc",
                "0.pamt": "-12000",
                "0.samt": "12000",
            },
        ],
    }
    md_batch_2 = {
        "all_items": [
            *md_batch_1["all_items"],
            {
                "obj_type": "txn",
                "id": "tx_groc_2",
                "acctid": "b_chk",
                "dt": d2,
                "desc": "Bakery",
                "0.acctid": "e_groc",
                "0.pamt": "-4500",
                "0.samt": "4500",
            },
        ],
    }

    db_path = tmp_path / "md_modes.db"
    init_database(db_path=db_path)
    update_user_profile({"person_1_name": "Jordan"}, db_path=db_path)
    create_capex_item(
        name="Roof Replacement",
        origin_type="planned_future",
        cost=-15000.0,
        start_year=2028,
        db_path=db_path,
    )
    upsert_category_rule(category_key="groceries", flow_group="discretionary", db_path=db_path)

    # 1. Selective merge preserves Jordan, Roof CapEx, and customized groceries='discretionary' rule
    m1 = import_backup_dict(
        md_batch_1,
        db_path=db_path,
        selected_account_ids={"b_chk"},
        account_overrides={"b_chk": {"owner": "joint"}},
        import_mode="merge",
    )
    assert m1["accounts"] == 1
    assert [a["name"] for a in list_accounts(db_path=db_path)] == ["Checking"]
    assert list_accounts(db_path=db_path)[0]["owner"] == "joint"

    m2 = import_backup_dict(
        md_batch_2,
        db_path=db_path,
        selected_account_ids={"b_chk"},
        account_overrides={"b_chk": {"owner": "joint"}},
        import_mode="merge",
    )
    assert m2["skipped_duplicates"] >= 2  # opening + tx_groc_1
    assert m2["transactions"] == 1  # tx_groc_2
    assert get_user_profile(db_path=db_path)["person_1_name"] == "Jordan"
    assert len(list_capex_items(db_path=db_path)) == 1
    assert {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_path)}["groceries"] == "discretionary"

    # 2. replace_accounts with preserve_category_rules=True keeps custom rule + profile + CapEx
    import_backup_dict(
        md_batch_1,
        db_path=db_path,
        selected_account_ids={"b_chk"},
        import_mode="replace_accounts",
        preserve_category_rules=True,
    )
    assert get_user_profile(db_path=db_path)["person_1_name"] == "Jordan"
    assert len(list_capex_items(db_path=db_path)) == 1
    assert {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_path)}["groceries"] == "discretionary"

    # 3. replace_accounts with preserve_category_rules=False resets category_rules to Moneydance defaults ('essential')
    import_backup_dict(
        md_batch_1,
        db_path=db_path,
        selected_account_ids={"b_chk"},
        import_mode="replace_accounts",
        preserve_category_rules=False,
    )
    assert get_user_profile(db_path=db_path)["person_1_name"] == "Jordan"
    assert len(list_capex_items(db_path=db_path)) == 1
    assert {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_path)}["groceries"] == "essential"


def test_api_import_backup_new_file_failure_rolls_back_active_slug_and_deletes_db(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-15: Failed `POST /api/backup/import` (`import_mode='new_file'`) restores `prev_slug` and removes new `.db`."""
    init_database(db_path=empty_db_path)
    sec = create_datafile("Secondary Household", switch_to=True)
    prev_slug = str(sec["datafile"]["slug"])
    status_before = get_datafiles_status_readonly()
    assert status_before["active_slug"] == prev_slug
    slugs_before = [f["slug"] for f in status_before["files"]]
    db_dir = empty_db_path.parent
    db_files_before = sorted(p.name for p in db_dir.glob("*.db*"))

    with TestClient(app) as client:
        # 1. Failure inside `import_backup_dict` (unsupported schema)
        r_bad_schema = client.post(
            "/api/backup/import",
            json={
                "import_mode": "new_file",
                "new_datafile_name": "Broken Import File",
                "payload": {"schema": "unsupported_v99"},
            },
        )
        assert r_bad_schema.status_code == 400
        status_after_1 = get_datafiles_status_readonly()
        assert status_after_1["active_slug"] == prev_slug
        assert [f["slug"] for f in status_after_1["files"]] == slugs_before
        assert sorted(p.name for p in db_dir.glob("*.db*")) == db_files_before

        # 2. Failure inside `seed_offline_market_data_if_available` after `import_backup_dict` succeeds
        def _boom_seed(*_args, **_kwargs):
            raise ValueError("Simulated market seed failure")

        monkeypatch.setattr("ebenezer.main.seed_offline_market_data_if_available", _boom_seed)
        valid_backup = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}]
            },
        }
        r_bad_seed = client.post(
            "/api/backup/import",
            json={
                "import_mode": "new_file",
                "new_datafile_name": "Seed Fail File",
                "payload": valid_backup,
            },
        )
        assert r_bad_seed.status_code == 400
        assert "Simulated market seed failure" in r_bad_seed.text
        status_after_2 = get_datafiles_status_readonly()
        assert status_after_2["active_slug"] == prev_slug
        assert [f["slug"] for f in status_after_2["files"]] == slugs_before
        assert sorted(p.name for p in db_dir.glob("*.db*")) == db_files_before

        # Clean switch back to verify prev_slug remains intact
        switch_datafile(prev_slug)
        assert get_datafiles_status_readonly()["active_slug"] == prev_slug
