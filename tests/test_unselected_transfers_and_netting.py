"""
Unit & Integration Tests for Issue #5:
- Unselected Account Transfers -> Named Category + Smart Default Spend Tier
- Netting Positive Credits / Two-Way Flows Within Expense Categories
- Import Preview Modal Copy
"""
from ebenezer.finance.date_utils import eastern_today

from pathlib import Path
import pytest

from ebenezer.config import (
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_TRANSFER,
)
from ebenezer.database import (
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    get_db_connection,
    import_backup_dict,
    init_database,
    list_accounts,
    list_category_rules,
    list_transactions,
    spend_tier_for_unselected_account_type,
    upsert_category_rule,
    utc_now_iso,
)
from ebenezer.moneydance_import import (
    convert_moneydance_to_backup_dict,
)


def test_spend_tier_for_unselected_account_type():
    assert spend_tier_for_unselected_account_type("c") == "discretionary"
    assert spend_tier_for_unselected_account_type("C") == "discretionary"
    assert spend_tier_for_unselected_account_type("l") == "essential"
    assert spend_tier_for_unselected_account_type("L") == "essential"
    assert spend_tier_for_unselected_account_type("b") == "non_recurring"
    assert spend_tier_for_unselected_account_type("v") == "non_recurring"
    assert spend_tier_for_unselected_account_type("a") == "non_recurring"
    assert spend_tier_for_unselected_account_type("") == "non_recurring"


def test_unselected_account_transfers_and_smart_category_rule_seeding(tmp_path: Path):
    db_path = tmp_path / "issue5_unselected.db"
    init_database(db_path=db_path)

    # 1. Pre-seed a custom rule for "chase_freedom" as "essential" to verify user customization preservation
    upsert_category_rule(
        category_key="chase_freedom",
        flow_group="essential",
        db_path=db_path,
    )

    md_payload = {
        "metadata": {"version": "2024.4 (5253)"},
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            # Active selected account: Everyday Checking (starting balance $10,000.00)
            {"obj_type": "acct", "id": "b_chk", "type": "b", "parentid": "root", "name": "Everyday Checking", "currid": "USD", "sbal": "1000000"},
            # Unselected / Inactive parent account: Closed Legacy Bank (type b -> ignore)
            {"obj_type": "acct", "id": "b_closed", "type": "b", "parentid": "root", "name": "Closed Legacy Bank", "currid": "USD", "is_inactive": "y"},
            # Unselected real accounts:
            # 1. Credit card (type c -> discretionary): Chase Freedom
            {"obj_type": "acct", "id": "c_chase", "type": "c", "parentid": "root", "name": "Chase Freedom", "currid": "USD", "sbal": "-50000"},
            # 2. Credit card (type c -> discretionary): Amex Platinum
            {"obj_type": "acct", "id": "c_amex", "type": "c", "parentid": "root", "name": "Amex Platinum", "currid": "USD", "sbal": "-120000"},
            # 3. Loan (type l -> essential): Honda Auto Loan
            {"obj_type": "acct", "id": "l_honda", "type": "l", "parentid": "root", "name": "Honda Auto Loan", "currid": "USD", "sbal": "-1500000"},
            # 4. Bank (type b -> ignore): High Yield Savings
            {"obj_type": "acct", "id": "b_hysa", "type": "b", "parentid": "root", "name": "High Yield Savings", "currid": "USD", "sbal": "5000000"},
            # 5. Investment (type v -> ignore): Vanguard Taxable
            {"obj_type": "acct", "id": "v_vang", "type": "v", "parentid": "root", "name": "Vanguard Taxable", "currid": "USD", "sbal": "8000000"},
            # Transactions:
            # Case 1: Inactive parent account b_closed transfers +$1,200.00 into active checking
            {
                "obj_type": "txn", "id": "tx_inact", "acctid": "b_closed", "dt": "20260110", "desc": "Final Closeout Transfer", "stat": "X",
                "0.acctid": "b_chk", "0.pamt": "-120000", "0.samt": "120000", "0.splittype": "xfr",
            },
            # Case 2a (else): Active checking transfers -$250.00 to unselected credit card Chase Freedom
            {
                "obj_type": "txn", "id": "tx_pay_chase", "acctid": "b_chk", "dt": "20260205", "desc": "Chase Card Payment", "stat": "X",
                "0.acctid": "c_chase", "0.pamt": "-25000", "0.samt": "25000", "0.splittype": "xfr",
            },
            # Case 2a (else): Active checking transfers -$450.00 to unselected credit card Amex Platinum
            {
                "obj_type": "txn", "id": "tx_pay_amex", "acctid": "b_chk", "dt": "20260212", "desc": "Amex Card Payment", "stat": "X",
                "0.acctid": "c_amex", "0.pamt": "-45000", "0.samt": "45000", "0.splittype": "xfr",
            },
            # Case 2a (else): Active checking transfers -$500.00 to unselected loan Honda Auto Loan
            {
                "obj_type": "txn", "id": "tx_pay_honda", "acctid": "b_chk", "dt": "20260218", "desc": "Car Payment", "stat": "X",
                "0.acctid": "l_honda", "0.pamt": "-50000", "0.samt": "50000", "0.splittype": "xfr",
            },
            # Case 2a (else): Active checking transfers -$1,000.00 to unselected bank High Yield Savings
            {
                "obj_type": "txn", "id": "tx_xfr_hysa", "acctid": "b_chk", "dt": "20260301", "desc": "Savings Deposit", "stat": "X",
                "0.acctid": "b_hysa", "0.pamt": "-100000", "0.samt": "100000", "0.splittype": "xfr",
            },
            # Case 2a (else): Active checking transfers -$2,000.00 to unselected brokerage Vanguard Taxable
            {
                "obj_type": "txn", "id": "tx_xfr_vang", "acctid": "b_chk", "dt": "20260315", "desc": "Brokerage Deposit", "stat": "X",
                "0.acctid": "v_vang", "0.pamt": "-200000", "0.samt": "200000", "0.splittype": "xfr",
            },
            # Case 2a (else): Unselected bank High Yield Savings transfers +$300.00 back into checking
            {
                "obj_type": "txn", "id": "tx_xfr_back", "acctid": "b_chk", "dt": "20260401", "desc": "Transfer from Savings", "stat": "X",
                "0.acctid": "b_hysa", "0.pamt": "30000", "0.samt": "-30000", "0.splittype": "xfr",
            },
        ],
    }

    # Selective import: only select Everyday Checking (b_chk)
    state = convert_moneydance_to_backup_dict(
        md_payload,
        selected_md_account_ids={"b_chk"},
    )

    # 1. Inspect converted tables before database import
    tables = state["tables"]
    assert len(tables["accounts"]) == 1
    assert tables["accounts"][0]["name"] == "Everyday Checking"

    # Category rules should have been auto-seeded in the converted state dictionary
    cat_rules_seeded = {r["category_key"]: r["flow_group"] for r in tables.get("category_rules", [])}
    assert cat_rules_seeded["closed_legacy_bank"] == "non_recurring"
    assert cat_rules_seeded["chase_freedom"] == "discretionary"
    assert cat_rules_seeded["amex_platinum"] == "discretionary"
    assert cat_rules_seeded["honda_auto_loan"] == "essential"
    assert cat_rules_seeded["high_yield_savings"] == "non_recurring"
    assert cat_rules_seeded["vanguard_taxable"] == "non_recurring"

    # Check transactions: none of the unselected transfers should have tx_type = transfer
    txs = tables["transactions"]
    for t in txs:
        if t["category"] == "opening":
            continue
        assert t["tx_type"] in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT), f"Unexpected tx_type {t['tx_type']}"
        assert t["transfer_account_id"] is None
        assert t["category"] in (
            "closed_legacy_bank",
            "chase_freedom",
            "amex_platinum",
            "honda_auto_loan",
            "high_yield_savings",
            "vanguard_taxable",
        )

    # 2. Import into SQLite
    counts = import_backup_dict(
        state_dict=md_payload,
        selected_account_ids=["b_chk"],
        db_path=db_path,
    )
    assert counts["accounts"] == 1

    # Verify only Everyday Checking is in accounts table
    accts = list_accounts(db_path=db_path)
    assert len(accts) == 1
    chk = accts[0]
    assert chk["name"] == "Everyday Checking"

    # Verify penny-exact cash balance:
    # Starting: 10,000 + 1,200 (inact) - 250 (chase) - 450 (amex) - 500 (honda) - 1,000 (hysa) - 2,000 (vang) + 300 (hysa return) = 7,300.00
    expected_bal = 10000.00 + 1200.00 - 250.00 - 450.00 - 500.00 - 1000.00 - 2000.00 + 300.00
    assert chk["cash_balance"] == pytest.approx(expected_bal)

    # Verify net worth buckets only include Everyday Checking ($7,300.00)
    buckets = compute_portfolio_buckets(db_path=db_path)
    assert buckets["total_net_worth"] == pytest.approx(expected_bal)

    # 3. Verify category_rules in database:
    # "chase_freedom" MUST retain user customization "essential"
    # "amex_platinum" MUST be auto-seeded as "discretionary"
    # "honda_auto_loan" MUST be auto-seeded as "essential"
    # "high_yield_savings" MUST be auto-seeded as "ignore"
    # "vanguard_taxable" MUST be auto-seeded as "ignore"
    # "closed_legacy_bank" MUST be auto-seeded as "ignore"
    rules_in_db = {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_path)}
    assert rules_in_db["chase_freedom"] == "essential", "User customization for chase_freedom was not preserved!"
    assert rules_in_db["amex_platinum"] == "discretionary"
    assert rules_in_db["honda_auto_loan"] == "essential"
    assert rules_in_db["high_yield_savings"] == "non_recurring"
    assert rules_in_db["vanguard_taxable"] == "non_recurring"
    assert rules_in_db["closed_legacy_bank"] == "non_recurring"


def test_cash_flow_telemetry_expense_category_netting(tmp_path: Path):
    db_path = tmp_path / "issue5_netting.db"
    init_database(db_path=db_path)

    # Create checking account and traditional IRA account
    with get_db_connection(db_path=db_path, write=True) as conn:
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO accounts (id, name, account_type, owner, is_closed, version, updated_at)
            VALUES (1, 'Main Checking', 'checking', 'person_1', 0, 1, ?)
            """,
            (now,),
        )
        conn.execute(
            """
            INSERT INTO accounts (id, name, account_type, owner, is_closed, version, updated_at)
            VALUES (2, 'Traditional IRA', 'traditional', 'person_1', 0, 1, ?)
            """,
            (now,),
        )

        today = eastern_today().isoformat()

        # Category rules:
        # dining -> discretionary
        # utilities -> essential
        # unselected_bank -> non_recurring
        conn.execute(
            "INSERT OR REPLACE INTO category_rules (category_key, display_name, flow_group, tax_group, is_system, version, updated_at) VALUES ('dining', 'Dining & Restaurants', 'discretionary', 'none', 0, 1, ?)",
            (now,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO category_rules (category_key, display_name, flow_group, tax_group, is_system, version, updated_at) VALUES ('utilities', 'Utilities & Internet', 'essential', 'none', 0, 1, ?)",
            (now,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO category_rules (category_key, display_name, flow_group, tax_group, is_system, version, updated_at) VALUES ('unselected_bank', 'Unselected Bank', 'non_recurring', 'none', 0, 1, ?)",
            (now,),
        )

        # 1. dining: -$2,000 outflow + +$500 return credit = $1,500 net discretionary spend
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, -2000.0, 'cash_out', 'dining', 'Restaurant Group', 'fp-din-1', 1, ?)
            """,
            (today, now),
        )
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, 500.0, 'cash_in', 'dining', 'Bistro Refund', 'fp-din-2', 1, ?)
            """,
            (today, now),
        )

        # 2. utilities: -$300 outflow with 0 credits = $300 net essential spend
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, -300.0, 'cash_out', 'utilities', 'Electric Co', 'fp-util-1', 1, ?)
            """,
            (today, now),
        )

        # 3. shopping: -$100 outflow + +$300 return credit -> net spend clamps to $0.0 (not -$200)
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, -100.0, 'cash_out', 'shopping', 'Retail Store', 'fp-shop-1', 1, ?)
            """,
            (today, now),
        )
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, 300.0, 'cash_in', 'shopping', 'Retail Return', 'fp-shop-2', 1, ?)
            """,
            (today, now),
        )

        # 4. travel: 0 outflow + +$400 credit -> net spend clamps to $0.0
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, 400.0, 'cash_in', 'travel', 'Airline Credit', 'fp-trav-1', 1, ?)
            """,
            (today, now),
        )

        # 5. unselected_bank: -$1,000 outflow + +$200 return credit = $800 ignored spend
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, -1000.0, 'cash_out', 'unselected_bank', 'External Transfer Out', 'fp-ub-1', 1, ?)
            """,
            (today, now),
        )
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, 200.0, 'cash_in', 'unselected_bank', 'External Transfer In', 'fp-ub-2', 1, ?)
            """,
            (today, now),
        )

        # 6. Traditional IRA (tax-sheltered): receives +$700 in dining -> must NOT net into dining expense!
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (2, ?, 700.0, 'cash_in', 'dining', 'Sheltered Inflow', 'fp-ira-1', 1, ?)
            """,
            (today, now),
        )

        # 7. Salary: +$5,000 earned salary -> must NOT net against expenses
        conn.execute(
            """
            INSERT INTO transactions (account_id, posted_date, amount, tx_type, category, payee, fingerprint, version, updated_at)
            VALUES (1, ?, 5000.0, 'cash_in', 'salary', 'Employer Corp', 'fp-sal-1', 1, ?)
            """,
            (today, now),
        )

    telemetry = compute_register_cash_flow_telemetry(db_path=db_path)

    # Inflows: salary should be $5,000
    assert telemetry["inflow_breakdown"]["earned_income"] == pytest.approx(5000.0)
    assert telemetry["sankey_by_period"]["last_12m"]["total_inflows"] == pytest.approx(5000.0)

    # Run-rate spend:
    # essential: $300.00 (utilities)
    # discretionary: $1,500.00 (dining: 2000 - 500)
    # core spend: $1,800.00
    # ignored spend 12m: $800.00 (unselected_bank: 1000 - 200)
    assert telemetry["essential_spend"] == pytest.approx(300.0)
    assert telemetry["discretionary_spend"] == pytest.approx(1500.0)
    assert telemetry["core_annual_spend"] == pytest.approx(1800.0)
    assert telemetry["ignored_non_recurring_spend_12m"] == pytest.approx(800.0)

    # Category summaries:
    cats = {c["category_key"]: c for c in telemetry["category_summary"]}
    assert cats["dining"]["spend_12m"] == pytest.approx(1500.0)
    assert cats["utilities"]["spend_12m"] == pytest.approx(300.0)
    assert cats["shopping"]["spend_12m"] == pytest.approx(0.0), "Shopping spend should clamp to $0.0"
    assert cats["travel"]["spend_12m"] == pytest.approx(0.0), "Travel spend should clamp to $0.0"
    assert cats["unselected_bank"]["spend_12m"] == pytest.approx(800.0)

    # Sankey period payload:
    sankey_12m = telemetry["sankey_by_period"]["last_12m"]
    sankey_cats = {c["category_key"]: c["amount"] for c in sankey_12m["categories"]}
    assert sankey_cats["dining"] == pytest.approx(1500.0)
    assert sankey_cats["utilities"] == pytest.approx(300.0)
    assert "shopping" not in sankey_cats  # clamped at 0.0, so excluded from Sankey
    assert "travel" not in sankey_cats
    assert "unselected_bank" not in sankey_cats  # ignore tier, so excluded from Sankey


def test_selective_backup_import_converts_top_level_unselected_transfers(tmp_path: Path):
    """
    P0-10 Regression: Selective `ebenezer_backup_v1` import converts top-level transfers
    referencing deselected accounts into `cash_out`/`cash_in` under the normalized unselected
    account category (rewriting `NON_SPEND_CATEGORIES` to `*_account`), seeds `category_rules`
    smart tiers while preserving pre-existing overrides, and leaves selected-to-selected transfers intact.
    """
    from datetime import timedelta

    today = eastern_today()
    dt_str = (today - timedelta(days=15)).isoformat()
    open_dt = (today - timedelta(days=400)).isoformat()

    backup_payload = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [
                {"id": 1, "name": "Checking 1", "account_type": "checking"},
                {"id": 2, "name": "Chase Freedom", "account_type": "credit_card"},
                {"id": 3, "name": "Home Mortgage", "account_type": "loan"},
                {"id": 4, "name": "Ally HYSA", "account_type": "savings"},
                {"id": 5, "name": "Investment", "account_type": "taxable"},
                {"id": 6, "name": "Checking 2", "account_type": "checking"},
            ],
            "category_rules": [
                {"category_key": "ally_hysa", "spend_tier": "ignore", "annual_max_dollars": None},
            ],
            "transactions": [
                {
                    "id": 100,
                    "account_id": 1,
                    "posted_date": open_dt,
                    "tx_type": "opening_cash",
                    "payee": "Opening Cash",
                    "amount": 25000.0,
                    "category": "opening",
                },
                {
                    "id": 101,
                    "account_id": 1,
                    "posted_date": dt_str,
                    "tx_type": "transfer",
                    "payee": "Chase Freedom Payment",
                    "amount": -450.0,
                    "category": "transfer",
                    "transfer_account_id": 2,
                    "transfer_tx_id": 201,
                },
                {
                    "id": 201,
                    "account_id": 2,
                    "posted_date": dt_str,
                    "tx_type": "transfer",
                    "payee": "Payment from Checking",
                    "amount": 450.0,
                    "category": "transfer",
                    "transfer_account_id": 1,
                    "transfer_tx_id": 101,
                },
                {
                    "id": 102,
                    "account_id": 1,
                    "posted_date": dt_str,
                    "tx_type": "transfer",
                    "payee": "Mortgage Payment",
                    "amount": -1800.0,
                    "category": "transfer",
                    "transfer_account_id": 3,
                },
                {
                    "id": 103,
                    "account_id": 1,
                    "posted_date": dt_str,
                    "tx_type": "transfer",
                    "payee": "Transfer to HYSA",
                    "amount": -1000.0,
                    "category": "transfer",
                    "transfer_account_id": 4,
                },
                {
                    "id": 104,
                    "account_id": 1,
                    "posted_date": dt_str,
                    "tx_type": "transfer",
                    "payee": "Transfer from HYSA",
                    "amount": 200.0,
                    "category": "transfer",
                    "transfer_account_id": 4,
                },
                {
                    "id": 105,
                    "account_id": 1,
                    "posted_date": dt_str,
                    "tx_type": "transfer",
                    "payee": "Transfer to Brokerage",
                    "amount": -300.0,
                    "category": "transfer",
                    "transfer_account_id": 5,
                },
                {
                    "id": 106,
                    "account_id": 1,
                    "posted_date": dt_str,
                    "tx_type": "transfer",
                    "payee": "Transfer to Checking 2",
                    "amount": -500.0,
                    "category": "transfer",
                    "transfer_account_id": 6,
                    "transfer_tx_id": 601,
                },
                {
                    "id": 601,
                    "account_id": 6,
                    "posted_date": dt_str,
                    "tx_type": "transfer",
                    "payee": "Transfer from Checking 1",
                    "amount": 500.0,
                    "category": "transfer",
                    "transfer_account_id": 1,
                    "transfer_tx_id": 106,
                },
            ],
        },
    }

    db_path = tmp_path / "p0_10_selective.db"
    init_database(db_path=db_path)
    import_backup_dict(backup_payload, selected_account_ids=["1", "6"], db_path=db_path)

    chk1_txs = {t["payee"]: t for t in list_transactions(account_id=1, db_path=db_path)}

    assert chk1_txs["Chase Freedom Payment"]["tx_type"] == TX_TYPE_CASH_OUT
    assert chk1_txs["Chase Freedom Payment"]["category"] == "chase_freedom"
    assert chk1_txs["Chase Freedom Payment"]["transfer_account_id"] is None
    assert chk1_txs["Chase Freedom Payment"]["transfer_tx_id"] is None

    assert chk1_txs["Mortgage Payment"]["tx_type"] == TX_TYPE_CASH_OUT
    assert chk1_txs["Mortgage Payment"]["category"] == "home_mortgage"
    assert chk1_txs["Mortgage Payment"]["transfer_account_id"] is None

    assert chk1_txs["Transfer to HYSA"]["tx_type"] == TX_TYPE_CASH_OUT
    assert chk1_txs["Transfer to HYSA"]["category"] == "ally_hysa"
    assert chk1_txs["Transfer from HYSA"]["tx_type"] == TX_TYPE_CASH_IN
    assert chk1_txs["Transfer from HYSA"]["category"] == "ally_hysa"

    assert chk1_txs["Transfer to Brokerage"]["tx_type"] == TX_TYPE_CASH_OUT
    assert chk1_txs["Transfer to Brokerage"]["category"] == "investment_account"

    assert chk1_txs["Transfer to Checking 2"]["tx_type"] == TX_TYPE_TRANSFER
    assert chk1_txs["Transfer to Checking 2"]["category"] == "transfer"
    assert chk1_txs["Transfer to Checking 2"]["transfer_account_id"] == 6

    rules = {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_path)}
    assert rules["chase_freedom"] == "discretionary"
    assert rules["home_mortgage"] == "essential"
    assert rules["ally_hysa"] == "non_recurring"
    assert rules["investment_account"] == "non_recurring"

    cf = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    assert cf["essential_spend"] == pytest.approx(1800.00)
    assert cf["discretionary_spend"] == pytest.approx(450.00)
    assert cf["core_annual_spend"] == pytest.approx(2250.00)

    # Pre-existing destination rule customization is preserved under merge and replace_accounts(preserve_category_rules=True)
    merge_db = tmp_path / "p0_10_preserve_rule.db"
    init_database(db_path=merge_db)
    upsert_category_rule(category_key="chase_freedom", flow_group="essential", db_path=merge_db)
    import_backup_dict(
        backup_payload,
        selected_account_ids=["1", "6"],
        import_mode="replace_accounts",
        preserve_category_rules=True,
        db_path=merge_db,
    )
    merged_rules = {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=merge_db)}
    assert merged_rules["chase_freedom"] == "essential"
    assert merged_rules["home_mortgage"] == "essential"
