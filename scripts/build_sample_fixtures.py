"""
Developer tool: builds sample backup files (the same lossless `ebenezer_backup_v1` JSON format that users export and import).

The 6 bundled household scenarios shipped with the app (`ebenezer/data/samples/*.json`) and every test fixture
(`tests/fixtures/samples/*.json`) are plain backup files produced here through the public repository API
(`create_account`, `create_transaction`, `reconcile_account`, `replace_portfolio_sleeves`, `upsert_category_rule`, ...).
Every account's cash balance and share positions are derived strictly from summing the entries in its single
unified `transactions` register.

Usage:
    .venv/bin/python scripts/build_sample_fixtures.py            # rebuild all 6 bundled samples + 6 test fixtures
    .venv/bin/python scripts/build_sample_fixtures.py samples    # rebuild all 6 bundled sample files
    .venv/bin/python scripts/build_sample_fixtures.py demo       # rebuild only demo_data.json
"""

from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SAMPLES_OUTPUT_DIR = REPO_ROOT / "ebenezer" / "data" / "samples"
TEST_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "samples"


STARTER_DEBT_SPEC: Dict[str, Any] = {
    "name": "starter_debt_paydown",
    "display_name": "Demo: Starter & Debt",
    "title": "Starter & Debt Paydown",
    "stage_badge": "Stage 1 · Accumulation",
    "household_summary": "Single · Age 29 · WA (0% state tax) · Retires at 60",
    "net_worth_summary": "≈ -$16k net worth ($14k checking + 401k vs. -$30k card & student loan)",
    "highlights": [
        "Split paycheck with 401(k) transfer leg & debt payments",
        "22% APR credit card + 6.5% student loan breakdown",
        "Over-budget dining cap highlighted on Sankey diagram",
    ],
    "description": "Early-career renter paying down credit card and student loan balances while capturing an employer 401(k) match.",
    "sort_order": 1,
    "profile": {
        "person_1_name": "Maya",
        "age": 29,
        "retirement_age": 60,
        "plan_end_age": 95,
        "is_retired": False,
        "ss_annual_fra": 32000.0,
        "ss_claim_age": 67,
        "has_partner": False,
        "filing_status": "single",
        "household_size": 1,
        "state": "WA",
        "state_tax_rate": 0.0,
        "aca_benchmark_premium": 7800.0,
        "profile_configured": 1,
    },
    "portfolio_sleeves": [
        {"ticker": "VTI", "target_weight_pct": 85.0, "trend_rule": "none"},
        {"ticker": "VXUS", "target_weight_pct": 15.0, "trend_rule": "none"},
    ],
    "accounts": [
        {
            "key": "checking",
            "name": "Everyday Checking",
            "type": "checking",
            "owner": "person_1",
            "institution": "BECU",
            "apy": 0.01,
            "notes": "Primary checking for rent, bills, and debt paydown",
            "target_cash": 4500.0,
            "opening_positions": [],
            "recurring": [
                {
                    "every_days": 32,
                    "count": 12,
                    "offset_days": 4,
                    "rows": [
                        ("Capitol Hill Apartment Rent", -1850.0, "housing", "Rent"),
                        ("Trader Joe's & Local Markets", -520.0, "groceries", "Groc"),
                        ("City Light, Fiber & Transit Pass", -230.0, "utilities", "Util"),
                        ("Renter & Dental Insurance", -180.0, "insurance", "Ins"),
                        ("Restaurants, Coffee & Live Music", -300.0, "dining", "Dine"),
                    ],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "trad_401k",
            "name": "Maya Employer 401k",
            "type": "traditional",
            "owner": "person_1",
            "institution": "Fidelity NetBenefits",
            "apy": 0.0,
            "is_employer_plan": True,
            "notes": "Active workplace 401(k) receiving payroll deferrals",
            "target_cash": 14.90,
            "opening_positions": [
                ("VTI", 22.0, 6200.0, "stock"),
                ("VXUS", 15.0, 1100.0, "stock"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "credit_card",
            "name": "Rewards Visa Card",
            "type": "credit_card",
            "owner": "person_1",
            "institution": "Chase",
            "apy": 0.22,
            "notes": "Carried balance from relocation and dental work (22% APR)",
            "target_cash": -11000.0,
            "opening_positions": [],
            "recurring": [
                {
                    "every_days": 32,
                    "count": 12,
                    "offset_days": 6,
                    "rows": [
                        ("Monthly Card Interest Charge", -195.0, "essential", "CardInt"),
                    ],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "student_loan",
            "name": "Federal Student Loan",
            "type": "loan",
            "owner": "person_1",
            "institution": "Nelnet",
            "apy": 0.065,
            "notes": "Undergraduate fixed-rate loan (6.5% APR)",
            "target_cash": -19000.0,
            "opening_positions": [],
            "recurring": [],
            "security_trades": [],
        },
    ],
    "split_transactions": [
        {
            "account": "checking",
            "every_days": 32,
            "count": 12,
            "offset_days": 2,
            "payee": "Employer Payroll Direct Deposit",
            "amount": 5200.0,
            "memo": "Monthly net paycheck with 401(k) deferral",
            "ext_prefix": "starter-pay-split",
            "splits": [
                {"amount": 5550.0, "category": "salary", "memo": "Monthly salary after tax withholdings"},
                {"amount": 200.0, "category": "bonus", "memo": "Monthly on-call stipend"},
                {"amount": -550.0, "transfer_account": "trad_401k", "memo": "Employee 401(k) payroll deferral"},
            ],
        }
    ],
    "paired_transfers": [
        {"from": "checking", "to": "credit_card", "days_ago": 32 * n + 8, "amount": -450.0, "payee": "Visa Card Monthly Paydown", "ext": f"xfer-cc-{n}"}
        for n in range(12)
    ]
    + [
        {"from": "checking", "to": "student_loan", "days_ago": 32 * n + 9, "amount": -280.0, "payee": "Nelnet Student Loan Payment", "ext": f"xfer-sl-{n}"}
        for n in range(12)
    ],
    "one_off_transactions": [],
    "category_rules": [
        {"category_key": "dining", "flow_group": "discretionary", "annual_max_dollars": 2400.0},
    ],
    "capex": [
        {
            "name": "Used Compact Commuter Car",
            "origin_type": "planned_future",
            "cost": -18000.0,
            "start_year_offset": 4,
            "recurrence_years": 10,
            "max_cycles": 2,
            "notes": "Planned cash vehicle purchase after high-interest card is paid off",
        }
    ],
}


DEMO_SPEC: Dict[str, Any] = {
    "name": "demo_data",
    "display_name": "Demo: Mid-Career Family",
    "title": "Mid-Career Family",
    "stage_badge": "Stage 1 · Accumulation",
    "household_summary": "Couple · Ages 46 & 44 · Household of 4 · CO · Retires at 56",
    "net_worth_summary": "≈ $1.19M net worth ($850k liquid + $650k home − $310k mortgage)",
    "highlights": [
        "2 Named Portfolios (Primary + Bridge Brokerage) with MMA trend rules",
        "Home asset, mortgage loan, 401(k), Rollover IRA, Roth & Family HSA",
        "Recurring & one-time Big Purchases (roof, vehicles & remodel)",
    ],
    "description": "Two-earner family of four balancing retirement accounts, a taxable bridge portfolio, a home mortgage, and planned family purchases.",
    "sort_order": 2,
    "profile": {
        "person_1_name": "Alex",
        "age": 46,
        "retirement_age": 56,
        "is_retired": False,
        "ss_annual_fra": 42000.0,
        "ss_claim_age": 67,
        "has_partner": True,
        "person_2_name": "Jordan",
        "spouse_age": 44,
        "spouse_retirement_age": 56,
        "spouse_is_retired": False,
        "spouse_ss_annual_fra": 32000.0,
        "spouse_ss_claim_age": 67,
        "joint_paycheck_p1_share_pct": 62.5,
        "filing_status": "married_filing_jointly",
        "household_size": 4,
        "state": "CO",
        "state_tax_rate": 4.4,
        "aca_benchmark_premium": 22400.0,
        "profile_configured": 1,
    },
    "portfolio_sleeves": [
        {"ticker": "VTI", "target_weight_pct": 55.0, "trend_rule": "MMA"},
        {"ticker": "VXUS", "target_weight_pct": 15.0, "trend_rule": "MMA"},
        {"ticker": "QQQ", "target_weight_pct": 10.0, "trend_rule": "MMA"},
        {"ticker": "BND", "target_weight_pct": 20.0, "trend_rule": "none"},
    ],
    "portfolios": [
        {
            "id": "eeb482cd-591e-4409-92cd-bea5dc015549",
            "key": "bridge",
            "name": "Bridge Brokerage",
            "sort_order": 2,
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "MMA"},
                {"ticker": "VXUS", "target_weight_pct": 20.0, "trend_rule": "MMA"},
                {"ticker": "BND", "target_weight_pct": 20.0, "trend_rule": "none"},
            ],
        }
    ],
    "accounts": [
        {
            "key": "checking",
            "name": "Joint Operating Checking",
            "type": "checking",
            "owner": "joint",
            "institution": "Ally Bank",
            "apy": 0.01,
            "notes": "Primary operating checking",
            "target_cash": 24000.0,
            "opening_positions": [],
            "recurring": [
                {
                    "every_days": 32,
                    "count": 12,
                    "offset_days": 2,
                    "rows": [
                        ("Alex Monthly Net Payroll Deposit", 10312.50, "salary", "PayAlex"),
                        ("Jordan Monthly Net Payroll Deposit", 6187.50, "salary", "PayJordan"),
                        ("Whole Foods & Local Groceries", -1250.0, "groceries", "Groceries"),
                        ("Xcel Energy & Municipal Water", -420.0, "utilities", "Utilities"),
                        ("Auto & Umbrella Insurance", -330.0, "insurance", "Insurance"),
                        ("Restaurants, Travel & Recreation", -1800.0, "dining", "Discretionary"),
                    ],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "savings",
            "name": "High-Yield Emergency Reserve",
            "type": "savings",
            "owner": "joint",
            "institution": "Vanguard Cash Plus",
            "apy": 0.045,
            "notes": "Liquid emergency reserve",
            "target_cash": 66000.0,
            "opening_positions": [],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "taxable",
            "name": "Joint Taxable Brokerage",
            "type": "taxable",
            "owner": "joint",
            "portfolio_key": "bridge",
            "institution": "Fidelity",
            "apy": 0.0,
            "notes": "After-tax bridge brokerage",
            "target_cash": 2400.0,
            "opening_positions": [
                ("VTI", 328.0, 68000.0, "stock"),
                ("VXUS", 280.0, 18500.0, "stock"),
                ("BND", 240.0, 17600.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [
                {"days_ago": 270, "tx_type": "buy", "ticker": "VTI", "shares": 13.0, "price": None, "fee": 4.95, "payee": "Buy VTI — Quarterly ETF Allocation"},
                {"days_ago": 180, "tx_type": "buy", "ticker": "VTI", "shares": 13.0, "price": None, "fee": 4.95, "payee": "Buy VTI — Quarterly ETF Allocation"},
                {"days_ago": 90, "tx_type": "buy", "ticker": "VTI", "shares": 13.0, "price": None, "fee": 4.95, "payee": "Buy VTI — Quarterly ETF Allocation"},
                {"days_ago": 14, "tx_type": "reinvest_div", "ticker": "VTI", "shares": 13.0, "price": None, "fee": 0.0, "payee": "Reinvest Dividend — VTI"},
            ],
        },
        {
            "key": "traditional_p1",
            "name": "Alex Traditional 401k",
            "type": "traditional",
            "owner": "person_1",
            "institution": "Vanguard",
            "apy": 0.0,
            "is_employer_plan": True,
            "notes": "Alex pre-tax retirement bucket",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 504.0, 118000.0, "stock"),
                ("BND", 750.0, 54000.0, "bond"),
            ],
            "recurring": [
                {
                    "every_days": 90,
                    "count": 4,
                    "offset_days": 10,
                    "rows": [("Quarterly 401k Employee + Employer Deferral", 3500.0, "contribution", "401K-P1")],
                }
            ],
            "security_trades": [
                {"days_ago": 280, "tx_type": "buy", "ticker": "VTI", "shares": 9.0, "price": None, "fee": 0.0, "payee": "401k Payroll Buy — VTI"},
                {"days_ago": 190, "tx_type": "buy", "ticker": "VTI", "shares": 9.0, "price": None, "fee": 0.0, "payee": "401k Payroll Buy — VTI"},
                {"days_ago": 100, "tx_type": "buy", "ticker": "VTI", "shares": 9.0, "price": None, "fee": 0.0, "payee": "401k Payroll Buy — VTI"},
                {"days_ago": 10, "tx_type": "buy", "ticker": "VTI", "shares": 9.0, "price": None, "fee": 0.0, "payee": "401k Payroll Buy — VTI"},
            ],
        },
        {
            "key": "traditional_p2",
            "name": "Jordan Rollover IRA",
            "type": "traditional",
            "owner": "person_2",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Jordan pre-tax retirement bucket",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 264.0, 62000.0, "stock"),
                ("BND", 420.0, 30000.0, "bond"),
            ],
            "recurring": [
                {
                    "every_days": 90,
                    "count": 4,
                    "offset_days": 11,
                    "rows": [("Quarterly 401k Deferral", 1500.0, "contribution", "401K-P2")],
                }
            ],
            "security_trades": [
                {"days_ago": 279, "tx_type": "buy", "ticker": "VTI", "shares": 4.0, "price": None, "fee": 0.0, "payee": "401k Buy — VTI"},
                {"days_ago": 189, "tx_type": "buy", "ticker": "VTI", "shares": 4.0, "price": None, "fee": 0.0, "payee": "401k Buy — VTI"},
                {"days_ago": 99, "tx_type": "buy", "ticker": "VTI", "shares": 4.0, "price": None, "fee": 0.0, "payee": "401k Buy — VTI"},
                {"days_ago": 9, "tx_type": "buy", "ticker": "VTI", "shares": 4.0, "price": None, "fee": 0.0, "payee": "401k Buy — VTI"},
            ],
        },
        {
            "key": "roth",
            "name": "Alex Roth IRA",
            "type": "roth",
            "owner": "person_1",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Tax-free growth bucket",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 222.0, 52000.0, "stock"),
                ("QQQ", 80.0, 29000.0, "stock"),
            ],
            "recurring": [
                {
                    "every_days": 180,
                    "count": 2,
                    "offset_days": 12,
                    "rows": [("Annual Roth IRA Cash Contribution", 3500.0, "contribution", "ROTH")],
                }
            ],
            "security_trades": [
                {"days_ago": 192, "tx_type": "buy", "ticker": "VTI", "shares": 9.0, "price": None, "fee": 0.0, "payee": "Roth Contribution Buy — VTI"},
                {"days_ago": 12, "tx_type": "buy", "ticker": "VTI", "shares": 9.0, "price": None, "fee": 0.0, "payee": "Roth Contribution Buy — VTI"},
            ],
        },
        {
            "key": "hsa",
            "name": "Family HSA",
            "type": "hsa",
            "owner": "person_1",
            "institution": "Fidelity HSA",
            "apy": 0.0,
            "notes": "Triple-tax-free medical bucket",
            "target_cash": 550.0,
            "opening_positions": [
                ("VTI", 84.0, 17500.0, "stock"),
            ],
            "recurring": [
                {
                    "every_days": 90,
                    "count": 4,
                    "offset_days": 10,
                    "rows": [("Quarterly Payroll HSA Contribution", 2137.50, "contribution", "HSA")],
                }
            ],
            "security_trades": [
                {"days_ago": 280, "tx_type": "buy", "ticker": "VTI", "shares": 5.5, "price": None, "fee": 0.0, "payee": "HSA Invest Sweep — VTI"},
                {"days_ago": 190, "tx_type": "buy", "ticker": "VTI", "shares": 5.5, "price": None, "fee": 0.0, "payee": "HSA Invest Sweep — VTI"},
                {"days_ago": 100, "tx_type": "buy", "ticker": "VTI", "shares": 5.5, "price": None, "fee": 0.0, "payee": "HSA Invest Sweep — VTI"},
                {"days_ago": 10, "tx_type": "buy", "ticker": "VTI", "shares": 5.5, "price": None, "fee": 0.0, "payee": "HSA Invest Sweep — VTI"},
            ],
        },
        {
            "key": "home",
            "name": "Primary Residence",
            "type": "other_asset",
            "owner": "joint",
            "institution": "Denver County Valuation",
            "apy": 0.0,
            "notes": "4-bedroom single-family residence",
            "target_cash": 650000.0,
            "opening_positions": [],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "mortgage",
            "name": "Primary Residence Mortgage",
            "type": "loan",
            "owner": "joint",
            "institution": "FirstBank Mortgage",
            "apy": 0.0525,
            "is_deductible_mortgage": True,
            "notes": "30-year fixed residential mortgage (5.25% APR)",
            "target_cash": -310000.0,
            "opening_positions": [],
            "recurring": [],
            "security_trades": [],
        },
    ],
    "split_transactions": [
        {
            "account": "checking",
            "every_days": 32,
            "count": 12,
            "offset_days": 2,
            "payee": "Mortgage & Property Tax Escrow",
            "amount": -3200.0,
            "memo": "Monthly mortgage P&I payment and property tax/insurance escrow",
            "ext_prefix": "demo-mtg-split",
            "splits": [
                {
                    "amount": -2300.0,
                    "transfer_account": "mortgage",
                    "memo": "Monthly mortgage principal and interest payment",
                },
                {
                    "amount": -900.0,
                    "category": "housing",
                    "memo": "Property tax and homeowners insurance escrow",
                },
            ],
        }
    ],
    "paired_transfers": [
        {"from": "checking", "to": "savings", "days_ago": 275, "amount": -2500.0, "payee": "Transfer — High-Yield Emergency Reserve", "ext": "xfer-sav-1"},
        {"from": "checking", "to": "savings", "days_ago": 185, "amount": -2500.0, "payee": "Transfer — High-Yield Emergency Reserve", "ext": "xfer-sav-2"},
        {"from": "checking", "to": "savings", "days_ago": 95, "amount": -2500.0, "payee": "Transfer — High-Yield Emergency Reserve", "ext": "xfer-sav-3"},
        {"from": "checking", "to": "savings", "days_ago": 15, "amount": -2500.0, "payee": "Transfer — High-Yield Emergency Reserve", "ext": "xfer-sav-4"},
        {"from": "checking", "to": "taxable", "days_ago": 272, "amount": -5000.0, "payee": "Transfer — Joint Taxable Brokerage", "ext": "xfer-tax-1"},
        {"from": "checking", "to": "taxable", "days_ago": 182, "amount": -5000.0, "payee": "Transfer — Joint Taxable Brokerage", "ext": "xfer-tax-2"},
        {"from": "checking", "to": "taxable", "days_ago": 92, "amount": -5000.0, "payee": "Transfer — Joint Taxable Brokerage", "ext": "xfer-tax-3"},
    ],
    "one_off_transactions": [
        {
            "key": "roof",
            "account": "checking",
            "days_ago": 210,
            "payee": "Apex Roofing Replacement",
            "amount": -50000.0,
            "category": "capex",
            "memo": "20-year architectural shingle replacement",
            "external_id": "capex-roof-1",
            "recurrence_years": 20,
        }
    ],
    "capex": [
        {
            "name": "Primary Family SUV (2022 Purchase)",
            "origin_type": "pre_existing_asset",
            "cost": -40000.0,
            "start_year_offset": -4,
            "recurrence_years": 10,
            "max_cycles": 3,
            "notes": "Existing vehicle; replaced every 10 years ($4,000/yr amortized)",
        },
        {
            "name": "Additional EV & Insurance Step-Up",
            "origin_type": "planned_future",
            "cost": -45000.0,
            "start_year_offset": 3,
            "recurrence_years": 10,
            "ongoing_annual_spend_delta": 2400.0,
            "max_cycles": 2,
            "funding_account": "savings",
            "created_date_offset_days": -180,
            "notes": "Planned additional car in 3 years with +$2,400/yr ongoing insurance and maintenance",
        },
        {
            "name": "Kitchen & Patio Remodel (One-Time)",
            "origin_type": "planned_future",
            "cost": -80000.0,
            "start_year_offset": 5,
            "recurrence_years": 0,
            "max_cycles": 1,
            "notes": "One-time planned home upgrade in 5 years",
        },
    ],
}


PRE_RETIREMENT_SPEC: Dict[str, Any] = {
    "name": "pre_retirement_catchup",
    "display_name": "Demo: Pre-Retirement",
    "title": "Pre-Retirement Catch-Up",
    "stage_badge": "Stage 2 · Pre-Retirement Transition",
    "household_summary": "Couple · Ages 59 & 56 · IL (0% retirement state tax) · Retiring at 62 & 60",
    "net_worth_summary": "≈ $1.28M net worth (~81% in pre-tax 401k/403b + -$65k tail mortgage)",
    "highlights": [
        "Staggered retirement dates with active employer 401(k)/403(b) plans",
        "Fixed nominal pension ($28.8k/yr, no COLA) starting at 62",
        "Planned +$185k home downsizing windfall reducing ongoing spend",
    ],
    "description": "Couple four years from full retirement stress-testing sequence risk, a non-COLA pension, and a planned home downsizing.",
    "sort_order": 3,
    "profile": {
        "person_1_name": "David",
        "age": 59,
        "retirement_age": 62,
        "plan_end_age": 92,
        "is_retired": False,
        "ss_annual_fra": 40000.0,
        "ss_claim_age": 67,
        "pension_annual": 28800.0,
        "pension_start_age": 62,
        "pension_has_cola": False,
        "has_partner": True,
        "person_2_name": "Elena",
        "spouse_age": 56,
        "spouse_retirement_age": 60,
        "spouse_plan_end_age": 94,
        "spouse_is_retired": False,
        "spouse_ss_annual_fra": 29000.0,
        "spouse_ss_claim_age": 67,
        "joint_paycheck_p1_share_pct": 62.5,
        "filing_status": "married_filing_jointly",
        "household_size": 2,
        "state": "IL",
        "state_tax_rate": 0.0,
        "aca_benchmark_premium": 21600.0,
        "profile_configured": 1,
    },
    "portfolio_sleeves": [
        {"ticker": "VTI", "target_weight_pct": 55.0, "trend_rule": "SMA"},
        {"ticker": "VXUS", "target_weight_pct": 15.0, "trend_rule": "none"},
        {"ticker": "BND", "target_weight_pct": 30.0, "trend_rule": "none"},
    ],
    "accounts": [
        {
            "key": "checking",
            "name": "Household Operating Checking",
            "type": "checking",
            "owner": "joint",
            "institution": "BMO Harris",
            "apy": 0.01,
            "notes": "Joint household checking",
            "target_cash": 32000.0,
            "opening_positions": [],
            "recurring": [
                {
                    "every_days": 32,
                    "count": 12,
                    "offset_days": 3,
                    "rows": [
                        ("David Monthly Net Payroll Deposit", 9500.0, "salary", "PrePayP1"),
                        ("Elena Monthly Net Payroll Deposit", 5700.0, "salary", "PrePayP2"),
                        ("Property Taxes, HOA & Home Maintenance", -2450.0, "housing", "PreHome"),
                        ("Groceries & Pharmacy", -1150.0, "groceries", "PreGroc"),
                        ("Gas, Electric & Water", -410.0, "utilities", "PreUtil"),
                        ("Auto, Home & Umbrella Insurance", -390.0, "insurance", "PreIns"),
                        ("Dining, Weekend Trips & Hobbies", -1600.0, "dining", "PreDine"),
                    ],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "taxable",
            "name": "Joint Bridge Brokerage",
            "type": "taxable",
            "owner": "joint",
            "institution": "Schwab",
            "apy": 0.0,
            "notes": "Taxable bridge reserve for ages 60-65",
            "target_cash": 3000.0,
            "opening_positions": [
                ("VTI", 240.0, 56000.0, "stock"),
                ("BND", 450.0, 31000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "trad_p1",
            "name": "David Employer 401k",
            "type": "traditional",
            "owner": "person_1",
            "institution": "Fidelity",
            "apy": 0.0,
            "is_employer_plan": True,
            "notes": "Primary pre-tax 401(k) with age-50+ catch-up contributions",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 1550.0, 340000.0, "stock"),
                ("VXUS", 600.0, 39000.0, "stock"),
                ("BND", 2900.0, 205000.0, "bond"),
            ],
            "recurring": [
                {
                    "every_days": 90,
                    "count": 4,
                    "offset_days": 8,
                    "rows": [("Quarterly 401k + Catch-Up Deferral", 7500.0, "contribution", "Pre401kP1")],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "trad_p2",
            "name": "Elena Employer 403b",
            "type": "traditional",
            "owner": "person_2",
            "institution": "TIAA",
            "apy": 0.0,
            "is_employer_plan": True,
            "notes": "Hospital 403(b) plan with catch-up contributions",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 450.0, 98000.0, "stock"),
                ("BND", 1150.0, 81000.0, "bond"),
            ],
            "recurring": [
                {
                    "every_days": 90,
                    "count": 4,
                    "offset_days": 9,
                    "rows": [("Quarterly 403b Deferral", 4500.0, "contribution", "Pre403bP2")],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "roth_p1",
            "name": "David Roth IRA",
            "type": "roth",
            "owner": "person_1",
            "institution": "Fidelity",
            "apy": 0.0,
            "notes": "Tax-free Roth reserve",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 200.0, 44000.0, "stock"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "roth_p2",
            "name": "Elena Roth IRA",
            "type": "roth",
            "owner": "person_2",
            "institution": "Fidelity",
            "apy": 0.0,
            "notes": "Spouse Roth reserve",
            "target_cash": 0.0,
            "opening_positions": [
                ("VXUS", 320.0, 21000.0, "stock"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "mortgage",
            "name": "Remaining Home Mortgage",
            "type": "loan",
            "owner": "joint",
            "institution": "Guaranteed Rate",
            "apy": 0.0375,
            "is_deductible_mortgage": True,
            "notes": "Final years of 15-year refinance (3.75% APR)",
            "target_cash": -65000.0,
            "opening_positions": [],
            "recurring": [],
            "security_trades": [],
        },
    ],
    "paired_transfers": [
        {"from": "checking", "to": "mortgage", "days_ago": 32 * n + 6, "amount": -1450.0, "payee": "Monthly Mortgage Principal Payment", "ext": f"pre-mtg-{n}"}
        for n in range(12)
    ],
    "one_off_transactions": [],
    "capex": [
        {
            "name": "Planned Home Downsizing Net Equity",
            "origin_type": "planned_future",
            "cost": 185000.0,
            "start_year_offset": 3,
            "recurrence_years": 0,
            "ongoing_annual_spend_delta": -3600.0,
            "max_cycles": 1,
            "notes": "Net proceeds from selling suburban home and buying townhouse at retirement (-$3,600/yr taxes & utilities)",
        },
        {
            "name": "Exterior Paint & HVAC Tune-Up Before Sale",
            "origin_type": "planned_future",
            "cost": -22000.0,
            "start_year_offset": 2,
            "recurrence_years": 0,
            "max_cycles": 1,
            "notes": "One-time pre-sale home refresh",
        },
    ],
}


EARLY_RETIREE_ACA_SPEC: Dict[str, Any] = {
    "name": "early_retiree_aca_bridge",
    "display_name": "Demo: Early Retiree (ACA)",
    "title": "Early Retiree & ACA Bridge",
    "stage_badge": "Stage 3 · Early Retirement",
    "household_summary": "Retired couple · Ages 54 & 52 · NC · 11–13 yrs before Medicare",
    "net_worth_summary": "≈ $1.60M liquid ($582k taxable at 62% basis + $759k IRA + $194k Roth + $65k cash)",
    "highlights": [
        "ACA health credit corridor (< 400% FPL) with $19.8k Silver benchmark",
        "Rule 72(t) SEPP penalty-free IRA bridge + multi-year Roth conversions",
        "Flexible spending guardrails vs. Fixed Real SWR matrix",
    ],
    "description": "Couple retired in their early 50s funding living expenses from a high-basis taxable account, Rule 72(t) SEPP, and calibrated Roth conversions inside ACA health credit limits.",
    "sort_order": 4,
    "profile": {
        "person_1_name": "Marcus",
        "age": 54,
        "retirement_age": 53,
        "plan_end_age": 93,
        "is_retired": True,
        "ss_annual_fra": 38000.0,
        "ss_claim_age": 67,
        "has_partner": True,
        "person_2_name": "Claire",
        "spouse_age": 52,
        "spouse_retirement_age": 51,
        "spouse_plan_end_age": 95,
        "spouse_is_retired": True,
        "spouse_ss_annual_fra": 28000.0,
        "spouse_ss_claim_age": 67,
        "filing_status": "married_filing_jointly",
        "household_size": 2,
        "state": "NC",
        "state_tax_rate": 4.25,
        "aca_benchmark_premium": 19800.0,
        "spending_policy": "dynamic",
        "enable_sepp": True,
        "profile_configured": 1,
    },
    "portfolio_sleeves": [
        {"ticker": "VTI", "target_weight_pct": 55.0, "trend_rule": "none"},
        {"ticker": "VXUS", "target_weight_pct": 15.0, "trend_rule": "none"},
        {"ticker": "BND", "target_weight_pct": 30.0, "trend_rule": "none"},
    ],
    "accounts": [
        {
            "key": "checking",
            "name": "Bridge Checking & Cash Reserve",
            "type": "checking",
            "owner": "joint",
            "institution": "Ally Bank",
            "apy": 0.038,
            "notes": "1-year living-expense cash buffer",
            "target_cash": 65000.0,
            "opening_positions": [],
            "recurring": [
                {
                    "every_days": 32,
                    "count": 12,
                    "offset_days": 4,
                    "rows": [
                        ("Property Tax, HOA & Home Maintenance", -1650.0, "housing", "AcaHome"),
                        ("Groceries & Farmers Market", -980.0, "groceries", "AcaGroc"),
                        ("Electric, Water & Fiber Internet", -340.0, "utilities", "AcaUtil"),
                        ("ACA Silver Plan Net Premium & Dental", -580.0, "healthcare", "AcaMed"),
                        ("Auto & Home Insurance", -250.0, "insurance", "AcaIns"),
                        ("National Parks Travel & Dining", -1400.0, "travel", "AcaTrav"),
                    ],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "taxable",
            "name": "Joint Taxable Bridge",
            "type": "taxable",
            "owner": "joint",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "After-tax bridge (~62% cost basis keeps capital gains low for ACA)",
            "target_cash": 5000.0,
            "opening_positions": [
                ("VTI", 1100.0, 255000.0, "stock"),
                ("VXUS", 1000.0, 52000.0, "stock"),
                ("BND", 1150.0, 51000.0, "bond"),
            ],
            "recurring": [
                {
                    "every_days": 90,
                    "count": 4,
                    "offset_days": 15,
                    "rows": [("Quarterly ETF Dividend Cash Payout", 2650.0, "dividend", "AcaDiv")],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "trad_p1",
            "name": "Marcus Rollover IRA",
            "type": "traditional",
            "owner": "person_1",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Pre-tax rollover IRA eligible for Rule 72(t) SEPP & conversions",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 900.0, 195000.0, "stock"),
                ("BND", 2100.0, 148000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "trad_p2",
            "name": "Claire Rollover IRA",
            "type": "traditional",
            "owner": "person_2",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Spouse pre-tax rollover IRA",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 520.0, 112000.0, "stock"),
                ("BND", 1100.0, 78000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "roth_p1",
            "name": "Marcus Roth IRA",
            "type": "roth",
            "owner": "person_1",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Tax-free Roth conversion destination",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 320.0, 72000.0, "stock"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "roth_p2",
            "name": "Claire Roth IRA",
            "type": "roth",
            "owner": "person_2",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Spouse tax-free Roth account",
            "target_cash": 0.0,
            "opening_positions": [
                ("QQQ", 108.0, 42000.0, "stock"),
            ],
            "recurring": [],
            "security_trades": [],
        },
    ],
    "paired_transfers": [
        {"from": "taxable", "to": "checking", "days_ago": 90 * n + 18, "amount": -12000.0, "payee": "Quarterly Bridge Transfer", "ext": f"aca-br-{n}"}
        for n in range(4)
    ],
    "one_off_transactions": [],
    "capex": [
        {
            "name": "Hybrid Crossover Replacement",
            "origin_type": "pre_existing_asset",
            "cost": -36000.0,
            "start_year_offset": -3,
            "recurrence_years": 12,
            "max_cycles": 3,
            "notes": "Replaced every 12 years ($3,000/yr amortized)",
        }
    ],
}


MEDICARE_CONVERSION_SPEC: Dict[str, Any] = {
    "name": "medicare_conversion_window",
    "display_name": "Demo: Medicare & Spousal SS",
    "title": "Medicare & Spousal Social Security",
    "stage_badge": "Stage 4 · Medicare & Conversion Window",
    "household_summary": "Retired couple · Ages 66 & 63 · CA · 1 on Medicare + 1 on ACA",
    "net_worth_summary": "≈ $2.20M liquid ($1.55M Traditional IRAs + $333k taxable + $233k Roth + $85k cash)",
    "highlights": [
        "Mixed-age Medicare IRMAA 2-year lookback + pre-65 ACA health plan",
        "50% spousal Social Security top-up ($0 own PIA) & 62–70 claiming table",
        "Survivor tax shift (MFJ → Single) modeled after age 82",
    ],
    "description": "Mixed-age retired couple navigating Medicare IRMAA brackets, pre-65 ACA coverage, a 50% spousal Social Security benefit, and pre-RMD Roth conversions before a Single-filer survivor shift.",
    "sort_order": 5,
    "profile": {
        "person_1_name": "Robert",
        "age": 66,
        "retirement_age": 64,
        "plan_end_age": 92,
        "is_retired": True,
        "ss_annual_fra": 44000.0,
        "ss_claim_age": 67,
        "has_partner": True,
        "person_2_name": "Grace",
        "spouse_age": 63,
        "spouse_retirement_age": 61,
        "spouse_plan_end_age": 82,
        "spouse_is_retired": True,
        "spouse_ss_annual_fra": 0.0,
        "spouse_ss_claim_age": 67,
        "filing_status": "married_filing_jointly",
        "household_size": 2,
        "state": "CA",
        "state_tax_rate": 9.3,
        "aca_benchmark_premium": 11400.0,
        "prior_2yr_magi": 168000.0,
        "prior_1yr_magi": 162000.0,
        "profile_configured": 1,
    },
    "portfolio_sleeves": [
        {"ticker": "VTI", "target_weight_pct": 50.0, "trend_rule": "none"},
        {"ticker": "VXUS", "target_weight_pct": 15.0, "trend_rule": "none"},
        {"ticker": "BND", "target_weight_pct": 35.0, "trend_rule": "none"},
    ],
    "accounts": [
        {
            "key": "checking",
            "name": "Joint Retirement Checking",
            "type": "checking",
            "owner": "joint",
            "institution": "Schwab Bank",
            "apy": 0.02,
            "notes": "Operating account for living expenses & healthcare premiums",
            "target_cash": 85000.0,
            "opening_positions": [],
            "recurring": [
                {
                    "every_days": 32,
                    "count": 12,
                    "offset_days": 5,
                    "rows": [
                        ("Coastal Condo Property Tax & HOA", -2400.0, "housing", "MedHome"),
                        ("Groceries & Specialty Markets", -1200.0, "groceries", "MedGroc"),
                        ("Medicare Part B + Pre-65 ACA Silver Plan", -1150.0, "healthcare", "MedHealth"),
                        ("PG&E, Water & Fiber", -390.0, "utilities", "MedUtil"),
                        ("Auto, Condo & Earthquake Insurance", -460.0, "insurance", "MedIns"),
                        ("Travel, Theater & Dining", -1900.0, "travel", "MedTrav"),
                    ],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "taxable",
            "name": "Joint Brokerage",
            "type": "taxable",
            "owner": "joint",
            "institution": "Schwab",
            "apy": 0.0,
            "notes": "After-tax brokerage funding pre-SS spending and Roth conversion tax",
            "target_cash": 4000.0,
            "opening_positions": [
                ("VTI", 650.0, 155000.0, "stock"),
                ("BND", 1200.0, 80000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "trad_p1",
            "name": "Robert Traditional IRA",
            "type": "traditional",
            "owner": "person_1",
            "institution": "Schwab",
            "apy": 0.0,
            "notes": "Large pre-tax rollover IRA targeted for pre-73 Roth conversions",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 1950.0, 410000.0, "stock"),
                ("VXUS", 1200.0, 74000.0, "stock"),
                ("BND", 4900.0, 345000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "trad_p2",
            "name": "Grace Spousal IRA",
            "type": "traditional",
            "owner": "person_2",
            "institution": "Schwab",
            "apy": 0.0,
            "notes": "Spousal Traditional IRA",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 650.0, 138000.0, "stock"),
                ("BND", 1800.0, 126000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "roth_p1",
            "name": "Robert Roth IRA",
            "type": "roth",
            "owner": "person_1",
            "institution": "Schwab",
            "apy": 0.0,
            "notes": "Tax-free Roth conversion account",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 420.0, 95000.0, "stock"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "roth_p2",
            "name": "Grace Roth IRA",
            "type": "roth",
            "owner": "person_2",
            "institution": "Schwab",
            "apy": 0.0,
            "notes": "Spouse tax-free Roth IRA",
            "target_cash": 0.0,
            "opening_positions": [
                ("VXUS", 910.0, 58000.0, "stock"),
            ],
            "recurring": [],
            "security_trades": [],
        },
    ],
    "paired_transfers": [],
    "one_off_transactions": [],
    "capex": [
        {
            "name": "European Anniversary River Cruise",
            "origin_type": "planned_future",
            "cost": -25000.0,
            "start_year_offset": 2,
            "recurrence_years": 0,
            "max_cycles": 1,
            "notes": "Planned celebration trip once both spouses are on Medicare",
        }
    ],
}


RMD_INHERITED_IRA_SPEC: Dict[str, Any] = {
    "name": "rmd_and_inherited_ira",
    "display_name": "Demo: RMDs & Inherited IRA",
    "title": "RMDs & Inherited 10-Yr IRA",
    "stage_badge": "Stage 5 · Required Distribution Phase",
    "household_summary": "Retired couple · Ages 75 & 73 · PA (0% retirement state tax)",
    "net_worth_summary": "≈ $2.80M liquid ($1.70M personal IRAs + $327k Inherited 10-Yr IRA + $435k taxable + $245k Roth + $95k cash)",
    "highlights": [
        "Per-owner SECURE 2.0 Uniform Lifetime Table III required distributions",
        "10-Year Inherited Traditional IRA with annual Table I RMD schedule",
        "Partial current-year RMD and direct IRA charitable (QCD) entries recorded in register",
    ],
    "description": "Retirees in their mid-70s coordinating personal SECURE 2.0 RMDs, a 10-year Inherited Traditional IRA deadline, Social Security benefits, and Medicare IRMAA tiers.",
    "sort_order": 6,
    "opening_days_ago": 420,
    "profile": {
        "person_1_name": "Arthur",
        "age": 75,
        "retirement_age": 65,
        "plan_end_age": 95,
        "is_retired": True,
        "ss_annual_fra": 42000.0,
        "ss_claim_age": 70,
        "has_partner": True,
        "person_2_name": "Helen",
        "spouse_age": 73,
        "spouse_retirement_age": 65,
        "spouse_plan_end_age": 95,
        "spouse_is_retired": True,
        "spouse_ss_annual_fra": 28000.0,
        "spouse_ss_claim_age": 67,
        "filing_status": "married_filing_jointly",
        "household_size": 2,
        "state": "PA",
        "state_tax_rate": 0.0,
        "prior_2yr_magi": 192000.0,
        "prior_1yr_magi": 198000.0,
        "profile_configured": 1,
    },
    "portfolio_sleeves": [
        {"ticker": "VTI", "target_weight_pct": 45.0, "trend_rule": "none"},
        {"ticker": "VXUS", "target_weight_pct": 10.0, "trend_rule": "none"},
        {"ticker": "BND", "target_weight_pct": 45.0, "trend_rule": "none"},
    ],
    "accounts": [
        {
            "key": "checking",
            "name": "Joint Retirement Checking",
            "type": "checking",
            "owner": "joint",
            "institution": "PNC Bank",
            "apy": 0.025,
            "notes": "Receives Social Security benefits and RMD distributions",
            "target_cash": 95000.0,
            "opening_positions": [],
            "recurring": [
                {
                    "every_days": 32,
                    "count": 12,
                    "offset_days": 3,
                    "rows": [
                        ("SSA Monthly Benefit — Arthur & Helen", 6670.0, "social_security", "RmdSS"),
                        ("Property Tax, Lawn & Snow Service", -1950.0, "housing", "RmdHome"),
                        ("Groceries & Household Supplies", -1100.0, "groceries", "RmdGroc"),
                        ("Medicare Part B, Part D & Medigap", -980.0, "healthcare", "RmdMed"),
                        ("Electric, Heating & Municipal Water", -380.0, "utilities", "RmdUtil"),
                        ("Auto, Home & Umbrella Insurance", -340.0, "insurance", "RmdIns"),
                        ("Family Visits, Gifts & Dining", -1750.0, "gifts", "RmdGift"),
                    ],
                }
            ],
            "security_trades": [],
        },
        {
            "key": "taxable",
            "name": "Joint Taxable Portfolio",
            "type": "taxable",
            "owner": "joint",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Reinvested RMD surplus and step-up-in-basis equity sleeve",
            "target_cash": 5000.0,
            "opening_positions": [
                ("VTI", 750.0, 165000.0, "stock"),
                ("BND", 2100.0, 140000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "trad_p1",
            "name": "Arthur Rollover IRA",
            "type": "traditional",
            "owner": "person_1",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Subject to age-75 Uniform Lifetime Table III RMD",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 1950.0, 390000.0, "stock"),
                ("BND", 5800.0, 410000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "trad_p2",
            "name": "Helen Traditional IRA",
            "type": "traditional",
            "owner": "person_2",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "First SECURE 2.0 RMD year at age 73",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 900.0, 185000.0, "stock"),
                ("BND", 3100.0, 218000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "roth_p1",
            "name": "Arthur Roth IRA",
            "type": "roth",
            "owner": "person_1",
            "institution": "Vanguard",
            "apy": 0.0,
            "notes": "Tax-free Roth reserve (exempt from lifetime RMDs)",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 520.0, 110000.0, "stock"),
                ("VXUS", 600.0, 38000.0, "stock"),
            ],
            "recurring": [],
            "security_trades": [],
        },
        {
            "key": "inherited_ira",
            "name": "Inherited Parent Traditional IRA",
            "type": "traditional",
            "owner": "person_1",
            "institution": "Fidelity",
            "apy": 0.0,
            "is_inherited": True,
            "inherited_rule": "ten_year_annual_rmd",
            "inherited_death_year_offset": -3,
            "inherited_final_year_offset": 7,
            "notes": "Non-spouse Beneficiary IRA under SECURE 2.0 10-year rule with annual Table I RMDs",
            "target_cash": 0.0,
            "opening_positions": [
                ("VTI", 550.0, 145000.0, "stock"),
                ("BND", 1700.0, 120000.0, "bond"),
            ],
            "recurring": [],
            "security_trades": [],
        },
    ],
    "paired_transfers": [
        {
            "from": "trad_p1",
            "to": "checking",
            "days_ago": 25,
            "ytd_only": True,
            "amount": -18000.0,
            "category": "rmd",
            "payee": "Arthur Partial YTD Required Minimum Distribution",
            "ext": "rmd-ytd-p1-1",
        },
        {
            "from": "inherited_ira",
            "to": "checking",
            "days_ago": 18,
            "ytd_only": True,
            "amount": -12000.0,
            "category": "rmd",
            "payee": "Inherited IRA Annual Table I RMD Distribution",
            "ext": "rmd-ytd-inh-1",
        },
    ],
    "one_off_transactions": [
        {
            "account": "trad_p1",
            "days_ago": 12,
            "ytd_only": True,
            "payee": "Community Foundation — Direct IRA Gift (QCD)",
            "amount": -6000.0,
            "category": "qcd",
            "memo": "Direct qualified charitable distribution counting toward Arthur RMD",
            "external_id": "qcd-ytd-p1-1",
        }
    ],
    "capex": [
        {
            "name": "Annual Community Foundation Gift (QCD)",
            "origin_type": "planned_future",
            "funding_source": "qcd",
            "owner": "person_1",
            "cost": -10000.0,
            "start_year_offset": 0,
            "recurrence_years": 1,
            "notes": "Direct IRA charitable gift counting toward Arthur's annual RMD with $0 taxable income",
        },
        {
            "name": "Walk-In Bath & First-Floor Accessibility Upgrade",
            "origin_type": "planned_future",
            "cost": -35000.0,
            "start_year_offset": 5,
            "recurrence_years": 0,
            "max_cycles": 1,
            "notes": "Planned aging-in-place home modification at age 80",
        },
    ],
}


BUNDLED_SAMPLE_SPECS: Dict[str, Dict[str, Any]] = {
    "starter_debt_paydown": STARTER_DEBT_SPEC,
    "demo_data": DEMO_SPEC,
    "pre_retirement_catchup": PRE_RETIREMENT_SPEC,
    "early_retiree_aca_bridge": EARLY_RETIREE_ACA_SPEC,
    "medicare_conversion_window": MEDICARE_CONVERSION_SPEC,
    "rmd_and_inherited_ira": RMD_INHERITED_IRA_SPEC,
}


def _small_spec(
    description: str,
    profile: Dict[str, Any],
    accounts: List[Dict[str, Any]],
    capex: Optional[List[Dict[str, Any]]] = None,
    portfolio_sleeves: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "description": description,
        "profile": profile,
        "portfolio_sleeves": portfolio_sleeves or [],
        "accounts": accounts,
        "paired_transfers": [],
        "one_off_transactions": [],
        "capex": capex or [],
    }


def _checking_with_payroll(monthly_income: float, monthly_spend: float) -> Dict[str, Any]:
    rows = []
    if monthly_income > 0.0:
        rows.append(("Employer Payroll", monthly_income, "salary", "Pay"))
    rows.extend(
        [
            ("Rent & Utilities", -monthly_spend * 0.5, "housing", "Home"),
            ("Groceries & Supplies", -monthly_spend * 0.25, "groceries", "Food"),
            ("Dining & Travel", -monthly_spend * 0.25, "dining", "Fun"),
        ]
    )
    return {
        "key": "checking",
        "name": "Checking",
        "type": "checking",
        "owner": "person_1",
        "institution": "Local Credit Union",
        "apy": 0.005,
        "notes": "",
        "target_cash": 15000.0,
        "opening_positions": [],
        "recurring": [
            {
                "every_days": 32,
                "count": 12,
                "offset_days": 3,
                "rows": rows,
            }
        ],
        "security_trades": [],
    }


FIXTURE_SPECS: Dict[str, Dict[str, Any]] = {
    "empty": _small_spec("Brand-new empty database with no accounts.", {}, []),
    "quick_start_no_import": _small_spec(
        "Day-1 post-Welcome-Wizard user with opening balances only and pre-import Starting Cash-Flow Estimates.",
        {
            "person_1_name": "Taylor",
            "age": 41,
            "retirement_age": 62,
            "plan_end_age": 95,
            "is_retired": False,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "CO",
            "state_tax_rate": 4.4,
            "aca_benchmark_premium": 8400.0,
            "bootstrap_threshold_months": 12,
            "starting_net_pay_annual": 96000.0,
            "starting_trad_contrib_annual": 19500.0,
            "starting_roth_hsa_contrib_annual": 7000.0,
            "starting_spending_annual": 58000.0,
            "retirement_spend_mode": "match_current",
            "planned_retirement_spend": 0.0,
            "ss_annual_fra": 34000.0,
            "ss_claim_age": 67,
            "onboarding_completed": 1,
            "profile_configured": 1,
        },
        [
            {
                "key": "checking",
                "name": "Primary Checking",
                "type": "checking",
                "owner": "person_1",
                "institution": "Ally Bank",
                "apy": 0.01,
                "notes": "Opening cash balance only (zero imported statements)",
                "target_cash": 18000.0,
                "opening_positions": [],
                "recurring": [],
                "security_trades": [],
            },
            {
                "key": "taxable",
                "name": "Taxable Brokerage",
                "type": "taxable",
                "owner": "person_1",
                "institution": "Fidelity",
                "apy": 0.0,
                "notes": "Opening ETF balance",
                "target_cash": 2000.0,
                "opening_positions": [("VTI", 180.0, 38000.0, "stock")],
                "recurring": [],
                "security_trades": [],
            },
            {
                "key": "trad_401k",
                "name": "Workplace 401k",
                "type": "traditional",
                "owner": "person_1",
                "institution": "Fidelity NetBenefits",
                "apy": 0.0,
                "is_employer_plan": True,
                "notes": "Opening workplace 401(k) balance",
                "target_cash": 0.0,
                "opening_positions": [
                    ("VTI", 320.0, 68000.0, "stock"),
                    ("BND", 250.0, 18000.0, "bond"),
                ],
                "recurring": [],
                "security_trades": [],
            },
            {
                "key": "roth",
                "name": "Roth IRA",
                "type": "roth",
                "owner": "person_1",
                "institution": "Fidelity",
                "apy": 0.0,
                "notes": "Opening Roth IRA balance",
                "target_cash": 0.0,
                "opening_positions": [("VTI", 140.0, 30000.0, "stock")],
                "recurring": [],
                "security_trades": [],
            },
        ],
    ),
    "partial_import_4mo": _small_spec(
        "User with 4 months of bank, payroll, and 401(k) history (bootstrap_threshold_months=3) annualizing register flows while turning Starting Estimates 100% off.",
        {
            "person_1_name": "Sam",
            "age": 38,
            "retirement_age": 60,
            "plan_end_age": 95,
            "is_retired": False,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "CO",
            "state_tax_rate": 4.4,
            "aca_benchmark_premium": 8400.0,
            "bootstrap_threshold_months": 3,
            "starting_net_pay_annual": 95000.0,
            "starting_trad_contrib_annual": 18000.0,
            "starting_roth_hsa_contrib_annual": 7000.0,
            "starting_spending_annual": 54000.0,
            "retirement_spend_mode": "match_current",
            "ss_annual_fra": 32000.0,
            "ss_claim_age": 67,
            "onboarding_completed": 1,
            "profile_configured": 1,
        },
        [
            {
                "key": "checking",
                "name": "Checking",
                "type": "checking",
                "owner": "person_1",
                "institution": "Local Credit Union",
                "apy": 0.01,
                "notes": "4 months of imported statements",
                "target_cash": 22000.0,
                "opening_positions": [],
                "recurring": [
                    {
                        "every_days": 37,
                        "count": 4,
                        "offset_days": 9,
                        "rows": [
                            ("Monthly Net Payroll", 7500.0, "salary", "P4Pay"),
                            ("Mortgage & HOA", -2400.0, "housing", "P4Home"),
                            ("Groceries & Utilities", -1100.0, "groceries", "P4Groc"),
                            ("Dining & Travel", -700.0, "dining", "P4Fun"),
                        ],
                    }
                ],
                "security_trades": [],
            },
            {
                "key": "trad_401k",
                "name": "Employer 401k",
                "type": "traditional",
                "owner": "person_1",
                "institution": "Vanguard",
                "apy": 0.0,
                "is_employer_plan": True,
                "notes": "4 months of payroll 401(k) deferrals",
                "target_cash": 7200.0,
                "opening_positions": [
                    ("VTI", 280.0, 58000.0, "stock"),
                    ("BND", 200.0, 14500.0, "bond"),
                ],
                "recurring": [
                    {
                        "every_days": 37,
                        "count": 4,
                        "offset_days": 9,
                        "rows": [
                            ("Monthly 401k Payroll Deferral", 1800.0, "contribution", "P4Trad"),
                        ],
                    }
                ],
                "security_trades": [],
            },
            {
                "key": "roth",
                "name": "Roth IRA",
                "type": "roth",
                "owner": "person_1",
                "institution": "Vanguard",
                "apy": 0.0,
                "notes": "4 months of Roth contributions",
                "target_cash": 2000.0,
                "opening_positions": [("VTI", 120.0, 25000.0, "stock")],
                "recurring": [
                    {
                        "every_days": 37,
                        "count": 4,
                        "offset_days": 9,
                        "rows": [
                            ("Monthly Roth Contribution", 500.0, "contribution", "P4Roth"),
                        ],
                    }
                ],
                "security_trades": [],
            },
        ],
    ),
    "young_accumulator": _small_spec(
        "Age 32 saver, retirement at 60, small taxable and Roth balances.",
        {
            "age": 32,
            "retirement_age": 60,
            "is_retired": False,
            "ss_annual_fra": 30000.0,
            "ss_claim_age": 67,
            "filing_status": "single",
            "has_partner": False,
            "household_size": 1,
            "profile_configured": 1,
        },
        [
            _checking_with_payroll(6200.0, 3400.0),
            {
                "key": "roth",
                "name": "Roth IRA",
                "type": "roth",
                "owner": "person_1",
                "institution": "Fidelity",
                "apy": 0.0,
                "notes": "",
                "target_cash": 0.0,
                "opening_positions": [("VTI", 150.0, 28000.0, "stock")],
                "recurring": [],
                "security_trades": [],
            },
        ],
    ),
    "early_retiree": _small_spec(
        "Age 58 & 55 couple, already retired before Medicare with taxable and split pre-tax balances.",
        {
            "age": 58,
            "retirement_age": 57,
            "is_retired": True,
            "ss_annual_fra": 42000.0,
            "ss_claim_age": 67,
            "has_partner": True,
            "spouse_age": 55,
            "spouse_retirement_age": 54,
            "spouse_is_retired": True,
            "spouse_ss_annual_fra": 28000.0,
            "spouse_ss_claim_age": 67,
            "profile_configured": 1,
        },
        [
            _checking_with_payroll(0.0, 7000.0),
            {
                "key": "taxable",
                "name": "Taxable Brokerage",
                "type": "taxable",
                "owner": "joint",
                "institution": "Schwab",
                "apy": 0.0,
                "notes": "",
                "target_cash": 0.0,
                "opening_positions": [("VTI", 2500.0, 330000.0, "stock"), ("BND", 1500.0, 105000.0, "bond")],
                "recurring": [],
                "security_trades": [],
            },
            {
                "key": "traditional",
                "name": "Traditional IRA",
                "type": "traditional",
                "owner": "person_1",
                "institution": "Vanguard",
                "apy": 0.0,
                "notes": "",
                "target_cash": 0.0,
                "opening_positions": [("VTI", 2000.0, 260000.0, "stock"), ("BND", 1500.0, 110000.0, "bond")],
                "recurring": [],
                "security_trades": [],
            },
            {
                "key": "traditional_spouse",
                "name": "Spouse Traditional IRA",
                "type": "traditional",
                "owner": "person_2",
                "institution": "Vanguard",
                "apy": 0.0,
                "notes": "",
                "target_cash": 0.0,
                "opening_positions": [("VTI", 1000.0, 140000.0, "stock"), ("BND", 1000.0, 70000.0, "bond")],
                "recurring": [],
                "security_trades": [],
            },
        ],
    ),
    "rmd_age": _small_spec(
        "Age 75, retired, large pre-tax balance subject to required minimum distributions.",
        {
            "age": 75,
            "retirement_age": 65,
            "is_retired": True,
            "has_partner": True,
            "spouse_age": 73,
            "spouse_retirement_age": 65,
            "spouse_is_retired": True,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 90000.0,
            "ss_annual_fra": 42000.0,
            "ss_claim_age": 70,
            "spouse_ss_annual_fra": 28000.0,
            "spouse_ss_claim_age": 67,
            "prior_2yr_magi": 110000.0,
            "prior_1yr_magi": 110000.0,
            "profile_configured": 1,
        },
        [
            _checking_with_payroll(0.0, 6500.0),
            {
                "key": "traditional",
                "name": "Traditional IRA",
                "type": "traditional",
                "owner": "person_1",
                "institution": "Vanguard",
                "apy": 0.0,
                "notes": "",
                "target_cash": 0.0,
                "opening_positions": [("VTI", 5000.0, 500000.0, "stock"), ("BND", 4000.0, 300000.0, "bond")],
                "recurring": [],
                "security_trades": [],
            },
        ],
    ),
}


def _resolve_tx_date(today: date, days_ago: int, ytd_only: bool = False) -> str:
    eff_days = int(days_ago)
    if ytd_only:
        max_ytd_days = max(0, (today - date(today.year, 1, 1)).days)
        eff_days = min(eff_days, max_ytd_days)
    return (today - timedelta(days=eff_days)).isoformat()


_BUILD_ENV_KEYS = (
    "EBENEZER_DATA_DIR",
    "EBENEZER_DB_PATH",
    "EBENEZER_OFFLINE_MARKET_DATA",
    "EBENEZER_OFFLINE_EOD_PATH",
)


def _build_sample_file(spec: Dict[str, Any], today: date) -> Dict[str, Any]:
    prev_env = {key: os.environ.get(key) for key in _BUILD_ENV_KEYS}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            os.environ["EBENEZER_DATA_DIR"] = str(tmp_dir)
            os.environ["EBENEZER_DB_PATH"] = str(tmp_dir / "build.db")
            os.environ["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
            os.environ["EBENEZER_OFFLINE_EOD_PATH"] = str(
                REPO_ROOT / "tests" / "fixtures" / "real_eod_prices.json.gz"
            )

            from ebenezer.config import PRIMARY_PORTFOLIO_ID
            from ebenezer.db.accounts_and_portfolios import (
                compute_account_ledgers,
                create_account,
                create_portfolio,
                replace_portfolio_sleeves,
            )
            from ebenezer.db.backup_io import export_backup_dict
            from ebenezer.db.categories_and_payees import upsert_category_rule
            from ebenezer.db.connection import get_db_connection, init_database
            from ebenezer.db.profile_and_quotes import update_user_profile
            from ebenezer.db.capex_repository import create_capex_item
            from ebenezer.db.reconcile_and_capex import reconcile_account
            from ebenezer.db.transactions import create_transaction
            from ebenezer.finance.strategy_config import (
                build_model_portfolio_presets,
                normalize_portfolio_strategy_source,
                normalize_trend_rule,
            )
            from ebenezer.market_data import ensure_market_data_seeded

            presets_map = build_model_portfolio_presets()

            def _resolve_sample_strategy_source(
                sleeve_list: List[Dict[str, Any]],
                explicit_raw: Optional[str] = None,
            ) -> str:
                if explicit_raw is not None:
                    return normalize_portfolio_strategy_source(explicit_raw, strict=True)
                sig = [
                    (
                        str(s["ticker"]).strip().upper(),
                        round(float(s["target_weight_pct"]), 2),
                        "none"
                        if str(s["ticker"]).strip().upper() in ("CASH", "BIL")
                        else normalize_trend_rule(s.get("trend_rule", "none"), strict=False),
                    )
                    for s in sleeve_list
                    if float(s.get("target_weight_pct", 0.0)) > 0.0
                ]
                for pr_id, pr_spec in presets_map.items():
                    pr_sig = [
                        (
                            str(ps["ticker"]).strip().upper(),
                            round(float(ps["target_weight_pct"]), 2),
                            "none"
                            if str(ps["ticker"]).strip().upper() in ("CASH", "BIL")
                            else normalize_trend_rule(ps.get("trend_rule", "none"), strict=False),
                        )
                        for ps in pr_spec["sleeves"]
                        if float(ps.get("target_weight_pct", 0.0)) > 0.0
                    ]
                    if sig == pr_sig:
                        return f"preset:{pr_id}"
                return ""

            db_path = tmp_dir / "build.db"
            init_database(db_path=db_path)
            ensure_market_data_seeded(db_path=db_path)

            prof_in = dict(spec["profile"]) if spec.get("profile") else {}
            if spec.get("tracked_market_tickers") and "tracked_market_tickers" not in prof_in:
                prof_in["tracked_market_tickers"] = spec["tracked_market_tickers"]
            if prof_in:
                if "age" in prof_in and prof_in.get("birth_year") is None:
                    prof_in["birth_year"] = today.year - int(prof_in["age"])
                if "spouse_age" in prof_in and prof_in.get("spouse_birth_year") is None:
                    prof_in["spouse_birth_year"] = today.year - int(prof_in["spouse_age"])
                prof_in.pop("age", None)
                prof_in.pop("spouse_age", None)
                update_user_profile(prof_in, db_path=db_path)

            portfolio_ids_by_key: Dict[str, str] = {"primary": PRIMARY_PORTFOLIO_ID}
            for extra_p in spec.get("portfolios") or []:
                created_p = create_portfolio(
                    name=extra_p["name"],
                    sort_order=extra_p.get("sort_order"),
                    db_path=db_path,
                )
                resolved_pid = str(extra_p.get("id") or created_p["id"]).strip()
                if resolved_pid != str(created_p["id"]):
                    with get_db_connection(db_path=db_path, write=True) as pconn:
                        pconn.execute(
                            "UPDATE portfolios SET id = ? WHERE id = ?",
                            (resolved_pid, str(created_p["id"])),
                        )
                p_key = str(extra_p.get("key") or resolved_pid)
                portfolio_ids_by_key[p_key] = resolved_pid
                if extra_p.get("sleeves"):
                    p_tickers = [
                        str(s["ticker"]).strip().upper()
                        for s in extra_p["sleeves"]
                        if str(s["ticker"]).strip().upper() != "CASH"
                    ]
                    if p_tickers:
                        ensure_market_data_seeded(db_path=db_path, extra_tickers=p_tickers)
                    replace_portfolio_sleeves(
                        list(extra_p["sleeves"]),
                        db_path=db_path,
                        portfolio_id=resolved_pid,
                        strategy_source=_resolve_sample_strategy_source(
                            list(extra_p["sleeves"]),
                            extra_p.get("strategy_source"),
                        ),
                    )

            if spec.get("portfolio_sleeves"):
                replace_portfolio_sleeves(
                    list(spec["portfolio_sleeves"]),
                    db_path=db_path,
                    portfolio_id=PRIMARY_PORTFOLIO_ID,
                    strategy_source=_resolve_sample_strategy_source(
                        list(spec["portfolio_sleeves"]),
                        spec.get("strategy_source"),
                    ),
                )

            default_opening_days = int(spec.get("opening_days_ago", 375))
            acct_ids: Dict[str, int] = {}

            for acct in spec["accounts"]:
                acct_pid = (
                    portfolio_ids_by_key[acct["portfolio_key"]]
                    if "portfolio_key" in acct
                    else acct.get("portfolio_id")
                )
                inh_final_yr = acct.get("inherited_final_year")
                if inh_final_yr is None and acct.get("inherited_final_year_offset") is not None:
                    inh_final_yr = today.year + int(acct["inherited_final_year_offset"])
                inh_death_yr = acct.get("inherited_death_year")
                if inh_death_yr is None and acct.get("inherited_death_year_offset") is not None:
                    inh_death_yr = today.year + int(acct["inherited_death_year_offset"])

                created = create_account(
                    name=acct["name"],
                    account_type=acct["type"],
                    owner=acct.get("owner", "person_1"),
                    portfolio_id=acct_pid,
                    institution=acct["institution"],
                    apy_yield=acct["apy"],
                    notes=acct["notes"],
                    is_employer_plan=bool(acct.get("is_employer_plan", False)),
                    is_deductible_mortgage=bool(acct.get("is_deductible_mortgage", False)),
                    is_inherited=bool(acct.get("is_inherited", False)),
                    inherited_rule=str(acct.get("inherited_rule", "none")),
                    inherited_final_year=inh_final_yr,
                    inherited_death_year=inh_death_yr,
                    inherited_recalc_spouse=bool(acct.get("inherited_recalc_spouse", False)),
                    inherited_initial_divisor=acct.get("inherited_initial_divisor"),
                    db_path=db_path,
                )
                aid = int(created["id"])
                acct_ids[acct["key"]] = aid

                acct_open_days = int(acct.get("opening_days_ago", default_opening_days))
                opening_date = (today - timedelta(days=acct_open_days + 1)).isoformat()
                for ticker, shares, basis, asset_class in acct.get("opening_positions", []):
                    create_transaction(
                        account_id=aid,
                        posted_date=opening_date,
                        tx_type="shares_in",
                        payee=f"Opening Shares — {ticker}",
                        ticker=ticker,
                        asset_class=asset_class,
                        shares_delta=shares,
                        cost_basis_delta=basis,
                        external_id=f"open-pos-{acct['key']}-{ticker}",
                        reconciled=True,
                        db_path=db_path,
                    )

                for block in acct.get("recurring", []):
                    for n in range(block["count"]):
                        tx_date = (today - timedelta(days=block["every_days"] * n + block["offset_days"])).isoformat()
                        for payee, amount, category, tag in block["rows"]:
                            create_transaction(
                                account_id=aid,
                                posted_date=tx_date,
                                payee=payee,
                                amount=amount,
                                category=category,
                                external_id=f"{tag}-{n}",
                                db_path=db_path,
                            )

                for idx, tr in enumerate(acct.get("security_trades", [])):
                    # Intentional simplification (<1% impact): uniform day-offset sample trade dates can land
                    # on calendar weekends and resolve to the most recent prior settled EOD close ($0.00 cash/share drift).
                    tx_date = (today - timedelta(days=int(tr["days_ago"]))).isoformat()
                    raw_px = tr.get("price")
                    if raw_px is None:
                        sym_up = str(tr["ticker"]).strip().upper()
                        ensure_market_data_seeded(db_path=db_path, extra_tickers=[sym_up])
                        with get_db_connection(db_path=db_path, write=False) as px_conn:
                            px_row = px_conn.execute(
                                """
                                SELECT close_price
                                FROM market_prices
                                WHERE ticker = ? AND price_date <= ? AND close_price > 0.0
                                ORDER BY price_date DESC
                                LIMIT 1
                                """,
                                (sym_up, tx_date),
                            ).fetchone()
                        if px_row is None:
                            raise RuntimeError(
                                f"Missing empirical EOD close_price for sample trade {sym_up} on or before {tx_date}."
                            )
                        eff_px = float(px_row["close_price"])
                    else:
                        eff_px = float(raw_px)
                    create_transaction(
                        account_id=aid,
                        posted_date=tx_date,
                        tx_type=tr["tx_type"],
                        payee=tr["payee"],
                        ticker=tr["ticker"],
                        shares_delta=float(tr["shares"]),
                        price_per_share=eff_px,
                        fee=float(tr.get("fee", 0.0)),
                        external_id=f"trade-{acct['key']}-{idx}",
                        db_path=db_path,
                    )

            for sp_idx, sp_block in enumerate(spec.get("split_transactions", [])):
                count = int(sp_block.get("count", 1))
                every_days = int(sp_block.get("every_days", 30))
                offset_days = int(sp_block.get("offset_days", sp_block.get("days_ago", 2)))
                ext_prefix = str(sp_block.get("ext_prefix") or f"split-{sp_idx}")
                resolved_splits = []
                for s_leg in sp_block["splits"]:
                    leg_dict: Dict[str, Any] = {
                        "amount": float(s_leg["amount"]),
                        "memo": str(s_leg.get("memo") or ""),
                    }
                    if "category" in s_leg and s_leg["category"]:
                        leg_dict["category"] = str(s_leg["category"])
                    if "transfer_account" in s_leg and s_leg["transfer_account"]:
                        leg_dict["transfer_account_id"] = acct_ids[s_leg["transfer_account"]]
                    resolved_splits.append(leg_dict)

                for n in range(count):
                    tx_date = _resolve_tx_date(
                        today,
                        every_days * n + offset_days,
                        ytd_only=bool(sp_block.get("ytd_only", False)),
                    )
                    create_transaction(
                        account_id=acct_ids[sp_block["account"]],
                        posted_date=tx_date,
                        payee=sp_block["payee"],
                        amount=float(sp_block["amount"]),
                        memo=str(sp_block.get("memo") or ""),
                        external_id=f"{ext_prefix}-{n}",
                        splits=resolved_splits,
                        db_path=db_path,
                    )

            for xfer in spec.get("paired_transfers", []):
                tx_date = _resolve_tx_date(
                    today,
                    int(xfer["days_ago"]),
                    ytd_only=bool(xfer.get("ytd_only", False)),
                )
                create_transaction(
                    account_id=acct_ids[xfer["from"]],
                    posted_date=tx_date,
                    tx_type="transfer",
                    payee=xfer["payee"],
                    amount=float(xfer["amount"]),
                    category=str(xfer.get("category") or "transfer"),
                    transfer_account_id=acct_ids[xfer["to"]],
                    external_id=xfer["ext"],
                    db_path=db_path,
                )

            for one in spec.get("one_off_transactions", []):
                tx_date = _resolve_tx_date(
                    today,
                    int(one["days_ago"]),
                    ytd_only=bool(one.get("ytd_only", False)),
                )
                create_transaction(
                    account_id=acct_ids[one["account"]],
                    posted_date=tx_date,
                    payee=one["payee"],
                    amount=one["amount"],
                    category=one["category"],
                    memo=one.get("memo", ""),
                    external_id=one["external_id"],
                    recurrence_years=one.get("recurrence_years", 0),
                    db_path=db_path,
                )

            # Reconcile every account's cash balance cleanly via an explicit backdated Opening Cash entry.
            # On investment accounts carrying Day-0 `opening_positions`, co-anchor `opening_cash` on the
            # same Day-0 `opening_date` so Net Worth Over Time never exhibits a 1-day pre-share cash cliff.
            pre_rec_ledgers = compute_account_ledgers(db_path=db_path)
            pre_rec_cash_by_aid = {
                int(a["id"]): float(a["cash_balance"])
                for a in (pre_rec_ledgers.get("accounts") or [])
            }
            for acct in spec["accounts"]:
                aid = acct_ids[acct["key"]]
                target_cash = float(acct.get("target_cash", 0.0))
                if acct.get("opening_positions"):
                    acct_open_days = int(acct.get("opening_days_ago", default_opening_days))
                    acct_open_iso = (today - timedelta(days=acct_open_days + 1)).isoformat()
                    cash_diff = round(target_cash - pre_rec_cash_by_aid.get(aid, 0.0), 2)
                    if abs(cash_diff) >= 0.01:
                        create_transaction(
                            account_id=aid,
                            posted_date=acct_open_iso,
                            tx_type="opening_cash",
                            payee="Opening Cash Balance (Reconciled)",
                            amount=cash_diff,
                            category="opening",
                            memo=f"Matched statement cash balance (${target_cash:,.2f})",
                            external_id=f"open-cash-{acct['key']}",
                            reconciled=True,
                            db_path=db_path,
                        )
                reconcile_account(
                    account_id=aid,
                    target_cash_balance=target_cash,
                    as_of_date=today.isoformat(),
                    use_opening_date=True,
                    mark_existing_reconciled=False,
                    db_path=db_path,
                )

            for rule in spec.get("category_rules", []):
                upsert_category_rule(
                    category_key=str(rule["category_key"]),
                    flow_group=str(rule["flow_group"]),
                    annual_max_dollars=rule.get("annual_max_dollars"),
                    tax_group=rule.get("tax_group"),
                    db_path=db_path,
                )

            for item in spec.get("capex", []):
                created_iso = (
                    (today + timedelta(days=int(item["created_date_offset_days"]))).isoformat()
                    if item.get("created_date_offset_days") is not None
                    else (today.isoformat() if item["origin_type"] == "planned_future" else None)
                )
                target_iso = item.get("target_date")
                if target_iso is None and item.get("target_date_offset_days") is not None:
                    target_iso = (today + timedelta(days=int(item["target_date_offset_days"]))).isoformat()
                funding_acct_id = (
                    acct_ids[item["funding_account"]] if item.get("funding_account") else None
                )
                create_capex_item(
                    name=item["name"],
                    origin_type=item["origin_type"],
                    cost=item["cost"],
                    start_year=today.year + item["start_year_offset"],
                    recurrence_years=item["recurrence_years"],
                    ongoing_annual_spend_delta=item.get("ongoing_annual_spend_delta", 0.0),
                    max_cycles=item.get("max_cycles"),
                    notes=item["notes"],
                    funding_source=item.get("funding_source", "standard"),
                    owner=item.get("owner", "person_1"),
                    funding_account_id=funding_acct_id,
                    target_date=target_iso,
                    created_date=created_iso,
                    db_path=db_path,
                )

            state = export_backup_dict(db_path=db_path)
    finally:
        for key, prev_val in prev_env.items():
            if prev_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev_val

    meta_out: Dict[str, Any] = {
        "description": spec["description"],
        "reference_date": today.isoformat(),
        "generated_by": "scripts/build_sample_fixtures.py",
    }
    for meta_key in (
        "name",
        "display_name",
        "title",
        "stage_badge",
        "household_summary",
        "net_worth_summary",
        "highlights",
        "sort_order",
    ):
        if meta_key in spec:
            meta_out[meta_key] = spec[meta_key]
    state["meta"] = meta_out
    state["exported_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return state


def build(names: List[str]) -> None:
    from ebenezer.finance.date_utils import eastern_today

    today = eastern_today()
    all_targets: Dict[str, tuple[Dict[str, Any], Path]] = {
        sample_key: (sample_spec, SAMPLES_OUTPUT_DIR / f"{sample_key}.json")
        for sample_key, sample_spec in BUNDLED_SAMPLE_SPECS.items()
    }
    for fix_key, fix_spec in FIXTURE_SPECS.items():
        all_targets[fix_key] = (fix_spec, TEST_FIXTURE_DIR / f"{fix_key}.json")

    if not names:
        selected_keys = list(all_targets.keys())
    else:
        selected_keys = []
        unknown: List[str] = []
        for raw in names:
            if raw == "samples":
                for sk in BUNDLED_SAMPLE_SPECS:
                    if sk not in selected_keys:
                        selected_keys.append(sk)
            elif raw == "demo":
                if "demo_data" not in selected_keys:
                    selected_keys.append("demo_data")
            elif raw in all_targets:
                if raw not in selected_keys:
                    selected_keys.append(raw)
            else:
                unknown.append(raw)
        if unknown:
            valid_choices = sorted({"samples", "demo", *all_targets.keys()})
            raise SystemExit(f"Unknown fixture(s) {unknown}. Choose from {valid_choices}.")

    for key in selected_keys:
        spec, out = all_targets[key]
        state = _build_sample_file(spec, today)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        counts = {t: len(rows) for t, rows in state["tables"].items() if rows}
        print(f"Wrote {out.relative_to(REPO_ROOT)}  {counts}")


if __name__ == "__main__":
    build(sys.argv[1:])
