"""
Hermetic unit and SQLite roundtrip tests for `ebenezer.quicken_import`.
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
from pathlib import Path
import re

import pytest

from ebenezer.config import (
    INDIVIDUAL_ONLY_ACCOUNT_TYPES,
    TX_TYPE_BUY,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    TX_TYPE_TRANSFER,
)
from ebenezer.database import (
    compute_account_ledgers,
    compute_portfolio_buckets,
    import_backup_dict,
    init_database,
    list_accounts,
    list_category_rules,
    list_transactions,
    spend_tier_for_unselected_account_type,
)
from ebenezer.db.accounts_and_portfolios import (
    infer_account_owner_from_name,
    infer_account_type_from_name,
)
from ebenezer.market_data import ensure_market_data_seeded
from ebenezer.quicken_import import (
    convert_quicken_to_backup_dict,
    extract_quicken_transfer_target,
    parse_quicken_amount,
    parse_quicken_date,
    preview_quicken_import_text,
)


def _utc_today():
    return eastern_today()


class TestDetectorsAndPrimitiveParsers:
    def test_preview_quicken_import_text_positive_and_negative_matrix(self) -> None:
        d_str = _utc_today().isoformat()

        mac_csv = (
            "Split,Date,Account,Num,Payee,Memo/Notes,Category,Tags,Amount\n"
            f",{d_str},Primary Checking,,Local Market,,Food:Groceries,,-$84.20\n"
        )
        assert preview_quicken_import_text(mac_csv)["source_format"] == "quicken_csv"
        assert preview_quicken_import_text("\ufeff" + mac_csv)["source_format"] == "quicken_csv"

        win_tsv = (
            "Register Report - Year to Date\n"
            "1/1/2025 through 12/31/2026\n\n"
            "\tDate\tAccount\tNum\tDescription\tMemo\tCategory\tTag\tClr\tAmount\n"
            "\t3/15/2026\tPrimary Checking\t101\tUtility Co\t\tUtilities\t\tR\t($110.00)\n"
        )
        assert preview_quicken_import_text(win_tsv)["source_format"] == "quicken_csv"

        inv_csv = (
            "Investment Transactions\n\n"
            "Date,Account,Action,Security,Ticker,Shares,Price,Commission,Amount\n"
            f"{d_str},Vanguard Brokerage,Buy,Vanguard Total Stock,VTI,10,250.00,0.00,-$2500.00\n"
        )
        assert preview_quicken_import_text(inv_csv)["source_format"] == "quicken_csv"

        # Negatives: single-account CSV without Account column, JSON, OFX, QIF, binary, empty
        for neg in (
            f"Date,Payee,Amount\n{d_str},Coffee,-4.50\n",
            f"Date,Description,Category,Amount\n{d_str},Coffee,Dining,-4.50\n",
            '{"schema": "ebenezer_backup_v1", "tables": {}}',
            '{"all_items": []}',
            "OFXHEADER:100\nDATA:OFXSGML\n<OFX></OFX>",
            "!Type:Bank\nD03/15/2026\nT-50.00\n^\n",
            "PK\x03\x04binary_xlsx_payload",
            "%PDF-1.7 fake pdf",
            "Date,Account,Amount\x00corrupt",
            "   \n  ",
            None,
        ):
            with pytest.raises(ValueError):
                preview_quicken_import_text(neg)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("$1,234.56", 1234.56),
            ("-$1,234.56", -1234.56),
            ("$-1,234.56", -1234.56),
            ("($125.40)", -125.40),
            ("(125.40)", -125.40),
            ("$(1,250.00)", -1250.00),
            ("125.40-", -125.40),
            ("+500.00", 500.00),
            ("+$1,500.25", 1500.25),
            ("($0.00)", 0.0),
            ("", None),
            ("   ", None),
            (None, None),
        ],
    )
    def test_parse_quicken_amount_formats(self, raw, expected) -> None:
        res = parse_quicken_amount(raw)
        if expected is None:
            assert res is None
        else:
            assert res == pytest.approx(expected)

    @pytest.mark.parametrize("bad_amt", ["abc", "$", "NaN", "inf", "-inf", True])
    def test_parse_quicken_amount_rejects_invalid_with_line_number(self, bad_amt) -> None:
        with pytest.raises(ValueError, match="Line 14"):
            parse_quicken_amount(bad_amt, line_number=14)

    @pytest.mark.parametrize(
        ("raw_dt", "expected_iso"),
        [
            ("2026-11-18", "2026-11-18"),
            ("3/5/2026", "2026-03-05"),
            ("03/05/2026", "2026-03-05"),
            ("3/5/26", "2026-03-05"),
            ("12/31/99", "1999-12-31"),
            ("2026/07/04", "2026-07-04"),
            ("2026/7/4", "2026-07-04"),
            ("3/ 5/2026", "2026-03-05"),
            ("3/ 5'26", "2026-03-05"),
        ],
    )
    def test_parse_quicken_date_formats(self, raw_dt: str, expected_iso: str) -> None:
        assert parse_quicken_date(raw_dt) == expected_iso

    @pytest.mark.parametrize("bad_dt", ["", "   ", "2026-02-30", "13/40/2026", "not-a-date", True])
    def test_parse_quicken_date_raises_line_numbered_error(self, bad_dt) -> None:
        with pytest.raises(ValueError, match="Line 9"):
            parse_quicken_date(bad_dt, line_number=9)

    def test_bracketed_transfer_extractor_and_account_type_inference(self) -> None:
        assert extract_quicken_transfer_target("[Primary Checking]") == "Primary Checking"
        assert extract_quicken_transfer_target("Transfer:[High Yield Savings]") == "High Yield Savings"
        assert extract_quicken_transfer_target("[Vanguard Brokerage]/TaxTag") == "Vanguard Brokerage"
        assert extract_quicken_transfer_target("Food:Groceries") is None

        assert infer_account_type_from_name("Employer 401(k)") == "traditional"
        assert infer_account_type_from_name("Rollover IRA") == "traditional"
        assert infer_account_type_from_name("Roth 401(k)") == "roth"
        assert infer_account_type_from_name("Roth IRA") == "roth"
        assert infer_account_type_from_name("Health HSA") == "hsa"
        assert infer_account_type_from_name("Vanguard Brokerage") == "taxable"
        assert infer_account_type_from_name("Living Trust") == "taxable"
        assert infer_account_type_from_name("Ally HYSA") == "savings"
        assert infer_account_type_from_name("Emergency Savings") == "savings"
        assert infer_account_type_from_name("Sapphire Visa") == "credit_card"
        assert infer_account_type_from_name("Gold Amex Card") == "credit_card"
        assert infer_account_type_from_name("Primary Residence Mortgage") == "loan"
        assert infer_account_type_from_name("Auto Loan") == "loan"
        assert infer_account_type_from_name("Everyday Checking") == "checking"

        assert infer_account_owner_from_name("Joint Checking", "checking") == "joint"
        for indiv_t in INDIVIDUAL_ONLY_ACCOUNT_TYPES:
            assert infer_account_owner_from_name("Joint Retirement Plan", indiv_t) == "person_1"

        assert spend_tier_for_unselected_account_type("credit_card") == "discretionary"
        assert spend_tier_for_unselected_account_type("loan") == "essential"
        assert spend_tier_for_unselected_account_type("savings") == "non_recurring"
        assert spend_tier_for_unselected_account_type("taxable") == "non_recurring"


class TestQuickenPreviewSplitsAndPairedTransfers:
    def test_preamble_footer_stripping_and_preview_manifest_shape(self) -> None:
        today = _utc_today()
        d1 = (today - timedelta(days=30)).strftime("%m/%d/%Y")
        d2 = (today - timedelta(days=20)).strftime("%m/%d/%Y")

        win_report = (
            "Transaction Report - All Accounts\n"
            f"1/1/{today.year} through 12/31/{today.year}\n"
            "\n"
            "Date\tAccount\tNum\tDescription\tMemo\tCategory\tTag\tClr\tAmount\n"
            "------------------------------------------------------------------------\n"
            f"{d1}\tJoint Checking\t\tOpening Balance\t\t[Joint Checking]\t\tR\t$10,000.00\n"
            f"{d2}\tJoint Checking\t\tTransfer to Roth\tContribution\t[Roth IRA]\t\tR\t($1,500.00)\n"
            f"{d2}\tRoth IRA\t\tTransfer from Checking\tContribution\t[Joint Checking]\t\tR\t$1,500.00\n"
            "\tTOTAL Joint Checking\t\t\t\t\t\t\t$8,500.00\n"
            "OVERALL TOTAL\t\t\t\t\t\t\t\t$10,000.00\n"
            "\t\t\tEnding Balance\t\t\t\t\t$10,000.00\n"
        )

        preview = preview_quicken_import_text(win_report)
        assert preview["source_format"] == "quicken_csv"
        assert preview["requires_account_selection"] is True
        assert preview["total_account_count"] == 2
        assert preview["active_account_count"] == 2
        assert preview["inactive_or_hidden_count"] == 0

        by_name = {a["name"]: a for a in preview["accounts"]}
        chk_p = by_name["Joint Checking"]
        roth_p = by_name["Roth IRA"]

        assert chk_p["inferred_type"] == "checking"
        assert chk_p["default_owner"] == "joint"
        assert chk_p["cash_balance"] == pytest.approx(8500.00)
        assert chk_p["tx_count"] == 2
        assert chk_p["default_selected"] is True
        assert chk_p["is_active_visible"] is True
        assert chk_p["visibility_badges"] == []

        assert roth_p["inferred_type"] == "roth"
        assert roth_p["default_owner"] == "person_1"
        assert roth_p["cash_balance"] == pytest.approx(1500.00)
        assert roth_p["tx_count"] == 1

    def test_windows_section_banners_void_checks_zero_split_legs_and_bank_interest(self) -> None:
        today = _utc_today()
        d1 = (today - timedelta(days=18)).strftime("%m/%d/%Y")
        d2 = (today - timedelta(days=12)).strftime("%m/%d/%Y")
        d3 = (today - timedelta(days=6)).strftime("%m/%d/%Y")

        win_grouped = (
            "Banking Transaction Report\n\n"
            "Date\tAccount\tNum\tDescription\tMemo\tCategory\tAction\tClr\tAmount\n"
            "INFLOWS\n"
            f"{d1}\tLocal Credit Union\t\tDirect Deposit\t\tSalary\tDeposit\tR\t$3,000.00\n"
            f"{d2}\tLocal Credit Union\t\tMonthly Interest\t\tInterest\tIntInc\tR\t$12.40\n"
            "TOTAL INFLOWS\t\t\t\t\t\t\t\t$3,012.40\n"
            "OUTFLOWS\n"
            f"{d2}\tLocal Credit Union\t1042\t**VOID** Contractor\tCancelled check\t\t\tR\t\n"
            f"{d3}\tLocal Credit Union\t1043\tSuperstore\t\t--Split--\t\tR\t($150.00)\n"
            "\t\t\t\tFood leg\tFood:Groceries\t\t\t($100.00)\n"
            "\t\t\t\tReceipt #884\t\t\t\t$0.00\n"
            "\t\t\t\tHome leg\tShopping\t\t\t($50.00)\n"
            "TOTAL OUTFLOWS\t\t\t\t\t\t\t\t($150.00)\n"
        )

        preview = preview_quicken_import_text(win_grouped)
        assert len(preview["accounts"]) == 1
        cu = preview["accounts"][0]
        # Bank interest (IntInc without Ticker/Security) must NOT misclassify checking as taxable brokerage
        assert cu["inferred_type"] == "checking"
        assert cu["cash_balance"] == pytest.approx(3000.00 + 12.40 - 150.00)
        assert cu["tx_count"] == 3

        backup = convert_quicken_to_backup_dict(win_grouped)
        splits = backup["tables"]["transaction_splits"]
        assert len(splits) == 2
        assert all(abs(float(sp["amount"])) > 0.0 for sp in splits)
        assert round(sum(float(sp["amount"]) for sp in splits), 2) == -150.00

    def test_mac_and_windows_splits_rounding_and_paired_transfer_dedup(
        self,
        tmp_path: Path,
    ) -> None:
        today = _utc_today()
        d_open = (today - timedelta(days=45)).isoformat()
        d_split = (today - timedelta(days=25)).isoformat()
        d_xfr_src = (today - timedelta(days=15)).isoformat()
        # Counterpart mirror posted 3 days later (within ±5 days window!)
        d_xfr_dst = (today - timedelta(days=12)).isoformat()
        # Separate same-dollar transfer 25 days later (outside ±5 days window -> NOT merged!)
        d_later = (today + timedelta(days=-2)).isoformat()

        quicken_mac_csv = "\n".join(
            [
                "Split,Date,Account,Num,Payee,Memo/Notes,Category,Tags,Amount",
                f',{d_open},Main Checking,,Opening Balance,,[Main Checking],,"$20,000.00"',
                # Split parent with 1-cent child rounding discrepancy (-33.33 - 33.33 - 33.33 = -99.99 vs -100.00)
                f",{d_split},Main Checking,,Warehouse Club,Weekend run,Split,,-$100.00",
                f"S,{d_split},Main Checking,,Warehouse Club,Produce,Food:Groceries,,-$33.33",
                f"S,{d_split},Main Checking,,Warehouse Club,Pantry,Food:Dining Out,,-$33.33",
                f"S,{d_split},Main Checking,,Warehouse Club,Paper goods,Shopping,,-$33.33",
                # Split mortgage payment where 1 leg transfers principal to [Home Mortgage]
                f',{d_split},Main Checking,,Bank Mortgage,Monthly P&I,Split,,"-$2,200.00"',
                f"S,{d_split},Main Checking,,Bank Mortgage,Principal,[Home Mortgage],,-$900.00",
                f'S,{d_split},Main Checking,,Bank Mortgage,Interest,Housing:Mortgage Interest,,"-$1,300.00"',
                # Top-level transfer to [Ally HYSA] + 3-day-delayed mirror in Ally HYSA
                f',{d_xfr_src},Main Checking,,Online Transfer,Save,Transfer:[Ally HYSA],,"-$2,500.00"',
                f',{d_xfr_dst},Ally HYSA,,Online Transfer,Save,[Main Checking],,"+$2,500.00"',
                # Second distinct -$2,500 transfer > 5 days later (one-sided in Main Checking)
                f',{d_later},Main Checking,,Second Transfer,Save 2,[Ally HYSA],,"-$2,500.00"',
                # Exported mirror in Home Mortgage for the split principal payment
                f',{d_open},Home Mortgage,,Opening Loan,,Opening,,"-$250,000.00"',
                f",{d_split},Home Mortgage,,Bank Mortgage,Principal,[Main Checking],,+$900.00",
            ]
        )

        backup = convert_quicken_to_backup_dict(quicken_mac_csv)
        assert backup["schema"] == "ebenezer_backup_v1"

        db_path = tmp_path / "quicken_splits.db"
        init_database(db_path=db_path)
        counts = import_backup_dict(backup, db_path=db_path)
        assert counts["accounts"] == 3

        accts = {a["name"]: a for a in list_accounts(db_path=db_path)}
        # Main Checking: 20,000 - 100 - 2,200 - 2,500 - 2,500 = 12,700.00
        assert accts["Main Checking"]["cash_balance"] == pytest.approx(12700.00)
        # Ally HYSA: +2,500 (deduplicated first transfer) + 2,500 (mirror of second transfer) = 5,000.00
        assert accts["Ally HYSA"]["cash_balance"] == pytest.approx(5000.00)
        # Home Mortgage: -250,000 + 900 (deduplicated split principal transfer!) = -249,100.00
        assert accts["Home Mortgage"]["cash_balance"] == pytest.approx(-249100.00)

        # Verify split sum exactness & bidirectional transfer_tx_id links
        splits_tbl = backup["tables"]["transaction_splits"]
        tx_by_id = {int(t["id"]): t for t in backup["tables"]["transactions"]}
        splits_by_parent = {}
        for sp in splits_tbl:
            splits_by_parent.setdefault(int(sp["transaction_id"]), []).append(sp)

        assert len(splits_by_parent) == 2
        for p_id, legs in splits_by_parent.items():
            parent_tx = tx_by_id[p_id]
            assert parent_tx["is_split"] == 1
            assert parent_tx["category"] == "split"
            assert round(sum(float(lg["amount"]) for lg in legs), 2) == round(
                float(parent_tx["amount"]), 2
            )

        # Check Home Mortgage mirror row points back to Main Checking split parent
        mort_id = accts["Home Mortgage"]["id"]
        mort_xfrs = [
            t
            for t in backup["tables"]["transactions"]
            if t["account_id"] == mort_id and t["tx_type"] == TX_TYPE_TRANSFER
        ]
        assert len(mort_xfrs) == 1
        mort_xfr = mort_xfrs[0]
        assert mort_xfr["transfer_tx_id"] in splits_by_parent

    def test_selective_import_unselected_counterpart_category_rules(
        self,
        tmp_path: Path,
    ) -> None:
        today = _utc_today()
        d1 = (today - timedelta(days=20)).isoformat()
        d2 = (today - timedelta(days=10)).isoformat()

        csv_text = "\n".join(
            [
                "Split,Date,Account,Payee,Category,Amount",
                f",{d1},Operating Checking,Opening Balance,[Operating Checking],$15,000.00",
                f",{d2},Operating Checking,Visa Autopay,[Sapphire Visa],-$640.50",
                f",{d2},Sapphire Visa,Visa Autopay,[Operating Checking],+$640.50",
                f",{d2},Operating Checking,Auto Lender,[Car Loan],-$485.00",
                f",{d2},Car Loan,Auto Lender,[Operating Checking],+$485.00",
                f",{d2},Operating Checking,Reserve Sweep,[Ally HYSA],-$1,000.00",
                f",{d2},Ally HYSA,Reserve Sweep,[Operating Checking],+$1,000.00",
            ]
        )

        # Select ONLY Operating Checking
        selective_backup = convert_quicken_to_backup_dict(
            csv_text,
            selected_account_ids=["operating_checking"],
        )
        db_path = tmp_path / "quicken_selective.db"
        init_database(db_path=db_path)
        import_backup_dict(selective_backup, db_path=db_path)

        accts = list_accounts(db_path=db_path)
        assert len(accts) == 1
        assert accts[0]["name"] == "Operating Checking"
        assert accts[0]["cash_balance"] == pytest.approx(15000.00 - 640.50 - 485.00 - 1000.00)

        txs = list_transactions(db_path=db_path)
        non_open = [t for t in txs if t["tx_type"] != TX_TYPE_OPENING_CASH]
        assert len(non_open) == 3
        for t in non_open:
            assert t["tx_type"] in (TX_TYPE_CASH_OUT, TX_TYPE_CASH_IN)
            assert t["transfer_account_id"] is None

        rules = {r["category_key"]: r["flow_group"] for r in list_category_rules(db_path=db_path)}
        assert rules["sapphire_visa"] == "discretionary"
        assert rules["car_loan"] == "essential"
        assert rules["ally_hysa"] == "non_recurring"


class TestQuickenInvestmentActionsAndSqliteLedger:
    def test_all_investment_actions_and_account_overrides_roundtrip(
        self,
        tmp_path: Path,
    ) -> None:
        today = _utc_today()
        d1 = (today - timedelta(days=40)).isoformat()
        d2 = (today - timedelta(days=35)).isoformat()
        d3 = (today - timedelta(days=30)).isoformat()
        d4 = (today - timedelta(days=25)).isoformat()
        d5 = (today - timedelta(days=20)).isoformat()
        d6 = (today - timedelta(days=15)).isoformat()
        d7 = (today - timedelta(days=10)).isoformat()
        d8 = (today - timedelta(days=5)).isoformat()

        inv_csv = "\n".join(
            [
                "Date,Account,Action,Payee,Security,Ticker,Shares,Price,Commission,Category,Amount",
                f'{d1},Vanguard Brokerage,Cash,Initial Cash,,,,,,Opening,"$50,000.00"',
                f'{d2},Vanguard Brokerage,ShrsIn,Transfer In VTI,Vanguard Total Stock,VTI,20,200.00,0.00,,"$4,000.00"',
                f'{d3},Vanguard Brokerage,Buy,Buy SPY,SPDR S&P 500,SPY,10,500.00,5.00,,"-$5,005.00"',
                f'{d4},Vanguard Brokerage,Bought,Buy BND,Vanguard Total Bond,BND,50,72.00,0.00,,"-$3,600.00"',
                f"{d5},Vanguard Brokerage,ReinvDiv,DRIP SPY,SPDR S&P 500,SPY,0.5,500.00,0.00,,$250.00",
                f"{d5},Vanguard Brokerage,Reinvest,DRIP BND,Vanguard Total Bond,BND,1.0,72.00,0.00,,$72.00",
                f"{d6},Vanguard Brokerage,StkSplit,2-for-1 Split VTI,Vanguard Total Stock,VTI,20,0.00,0.00,,$0.00",
                f'{d7},Vanguard Brokerage,Sell,Trim SPY,SPDR S&P 500,SPY,2.5,520.00,5.00,,"$1,295.00"',
                f"{d7},Vanguard Brokerage,Sold,Trim BND,Vanguard Total Bond,BND,11.0,73.00,0.00,,$803.00",
                f"{d8},Vanguard Brokerage,ShrsOut,Gift VTI,Vanguard Total Stock,VTI,5,0.00,0.00,,$0.00",
                f"{d8},Vanguard Brokerage,Div,VTI Cash Div,Vanguard Total Stock,VTI,,,,Dividend,$180.00",
                f"{d8},Vanguard Brokerage,IntInc,Sweep Interest,,,,,,Interest,$42.50",
            ]
        )

        # Reject invalid joint override on individual retirement override
        with pytest.raises(ValueError, match="cannot be 'joint'"):
            convert_quicken_to_backup_dict(
                inv_csv,
                account_overrides={
                    "vanguard_brokerage": {"account_type": "roth", "owner": "joint"},
                },
            )

        backup = convert_quicken_to_backup_dict(
            inv_csv,
            account_overrides={
                "vanguard_brokerage": {"account_type": "taxable", "owner": "joint"},
            },
        )

        # Verify every row has a deterministic 64-char hex SHA-256 fingerprint
        fps = [t["fingerprint"] for t in backup["tables"]["transactions"]]
        assert len(fps) == 12
        assert len(set(fps)) == 12
        assert all(re.fullmatch(r"[0-9a-f]{64}", fp) for fp in fps)

        tx_types = [t["tx_type"] for t in backup["tables"]["transactions"]]
        for expected_type in (
            TX_TYPE_OPENING_CASH,
            TX_TYPE_SHARES_IN,
            TX_TYPE_BUY,
            TX_TYPE_REINVEST_DIV,
            TX_TYPE_STOCK_SPLIT,
            TX_TYPE_SELL,
            TX_TYPE_SHARES_OUT,
            TX_TYPE_CASH_IN,
        ):
            assert expected_type in tx_types

        db_path = tmp_path / "quicken_inv.db"
        init_database(db_path=db_path)
        ensure_market_data_seeded(db_path=db_path)
        import_backup_dict(backup, db_path=db_path)

        ledgers = compute_account_ledgers(db_path=db_path)
        acct_info = ledgers["accounts"][0]
        assert acct_info["owner"] == "joint"
        # Cash: 50,000 - 5,005 (Buy SPY) - 3,600 (Bought BND) + 1,295 (Sell SPY) + 803 (Sold BND) + 180 (Div) + 42.50 (IntInc)
        expected_cash = 50000.00 - 5005.00 - 3600.00 + 1295.00 + 803.00 + 180.00 + 42.50
        assert acct_info["cash_balance"] == pytest.approx(expected_cash)

        pos_by_sym = {p["ticker"]: p for p in acct_info["positions"]}
        # VTI: 20 (ShrsIn) + 20 (StkSplit) - 5 (ShrsOut) = 35 shares
        # Basis: $4,000 across 40 post-split shares -> 5 removed relieves 5/40 = $500 -> $3,500 remaining basis
        assert pos_by_sym["VTI"]["shares"] == pytest.approx(35.0)
        assert pos_by_sym["VTI"]["cost_basis_total"] == pytest.approx(3500.00)

        # SPY: 10 (Buy, basis $5,005) + 0.5 (ReinvDiv, basis $250) = 10.5 shares ($5,255 basis)
        # Sell 2.5 shares relieves (2.5 / 10.5) * 5255 = $1,251.190476... -> remaining 8.0 shares, basis $4,003.81
        assert pos_by_sym["SPY"]["shares"] == pytest.approx(8.0)
        assert pos_by_sym["SPY"]["cost_basis_total"] == pytest.approx(5255.0 * (8.0 / 10.5), abs=0.02)

        # BND: 50 (Bought, basis $3,600) + 1.0 (Reinvest, basis $72) - 11.0 (Sold) = 40.0 shares
        assert pos_by_sym["BND"]["shares"] == pytest.approx(40.0)
        assert pos_by_sym["BND"]["cost_basis_total"] == pytest.approx(3672.0 * (40.0 / 51.0), abs=0.02)

        buckets = compute_portfolio_buckets(db_path=db_path)
        assert 0.0 <= buckets["taxable_basis_total"] <= buckets["taxable_bal"]
