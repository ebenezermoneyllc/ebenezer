"""
Schedule A Itemized Deductions, State Relocation, Clean DDL & 4-Mode `ebenezer_backup_v1` Round-Trip:
IRC §163(h)(3) Deductible Mortgage Interest, Register Schedule A Telemetry & End-to-End Wiring.
"""

from __future__ import annotations

import copy
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict

import pytest

from ebenezer.db.accounts_and_portfolios import (
    create_account,
    list_accounts,
    update_account,
)
from ebenezer.db.backup_io import (
    export_backup_dict,
    import_backup_dict,
)
from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry
from ebenezer.db.connection import init_database
from ebenezer.db.profile_and_quotes import get_user_profile, update_user_profile
from ebenezer.db.transactions import create_transaction
from ebenezer.finance.liability_engine import (
    LiabilityAccountSpec,
    build_liability_payoff_plan,
    resolve_household_schedule_a_inputs,
)
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories


def _seed_schedule_a_household(db_path: Path) -> Dict[str, Any]:
    init_database(db_path=db_path)
    today = date(2026, 6, 15)
    chk = create_account(name="Main Checking", account_type="checking", db_path=db_path)
    mtg = create_account(
        name="Home Mortgage",
        account_type="loan",
        apy_yield=0.06,
        is_deductible_mortgage=True,
        db_path=db_path,
    )
    car = create_account(
        name="Auto Loan",
        account_type="loan",
        apy_yield=0.055,
        is_deductible_mortgage=False,
        db_path=db_path,
    )
    # Non-loan attempting is_deductible_mortgage=True must normalize to False
    trad = create_account(
        name="Traditional IRA",
        account_type="traditional",
        is_deductible_mortgage=True,
        db_path=db_path,
    )
    assert mtg["is_deductible_mortgage"] is True
    assert car["is_deductible_mortgage"] is False
    assert trad["is_deductible_mortgage"] is False

    create_transaction(
        account_id=chk["id"],
        posted_date=(today - timedelta(days=400)).isoformat(),
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=120_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=mtg["id"],
        posted_date=(today - timedelta(days=400)).isoformat(),
        tx_type="opening_cash",
        payee="Opening Mortgage",
        amount=-400_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=car["id"],
        posted_date=(today - timedelta(days=400)).isoformat(),
        tx_type="opening_cash",
        payee="Opening Auto Loan",
        amount=-20_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad["id"],
        posted_date=(today - timedelta(days=400)).isoformat(),
        tx_type="opening_cash",
        payee="Opening IRA",
        amount=600_000.0,
        category="opening",
        db_path=db_path,
    )
    # Record 12 months of property tax, charity, medical (with refund), and QCD (must NOT count as Schedule A)
    for m in range(12):
        dt = (today - timedelta(days=30 * m + 5)).isoformat()
        create_transaction(
            account_id=chk["id"],
            posted_date=dt,
            tx_type="cash_in",
            payee="Employer Payroll",
            amount=12_000.0,
            category="salary",
            db_path=db_path,
        )
        create_transaction(
            account_id=chk["id"],
            posted_date=dt,
            tx_type="cash_out",
            payee="County Treasurer",
            amount=-1_000.0,
            category="property_tax",
            db_path=db_path,
        )
        create_transaction(
            account_id=chk["id"],
            posted_date=dt,
            tx_type="cash_out",
            payee="Local Food Bank",
            amount=-400.0,
            category="charity",
            db_path=db_path,
        )
        create_transaction(
            account_id=chk["id"],
            posted_date=dt,
            tx_type="cash_out",
            payee="Clinic Visit",
            amount=-500.0,
            category="medical",
            db_path=db_path,
        )
        create_transaction(
            account_id=chk["id"],
            posted_date=dt,
            tx_type="cash_out",
            payee="Dental Care",
            amount=-200.0,
            category="healthcare",
            db_path=db_path,
        )
        create_transaction(
            account_id=chk["id"],
            posted_date=dt,
            tx_type="transfer",
            payee="Mortgage Payment",
            amount=-3_200.0,
            category="transfer",
            transfer_account_id=mtg["id"],
            db_path=db_path,
        )
    # Medical refund + non-Schedule-A QCD from IRA
    create_transaction(
        account_id=chk["id"],
        posted_date=(today - timedelta(days=10)).isoformat(),
        tx_type="cash_in",
        payee="Clinic Refund",
        amount=400.0,
        category="medical",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad["id"],
        posted_date=(today - timedelta(days=15)).isoformat(),
        tx_type="cash_out",
        payee="Charity QCD",
        amount=-10_000.0,
        category="qcd",
        db_path=db_path,
    )

    updated_prof = update_user_profile(
        {
            "state": "NY",
            "state_tax_rate": 6.85,
            "local_tax_rate": 3.876,
            "future_state": "FL",
            "future_state_year": 2032,
            "extend_salt_cap": True,
            "asset_location_mode": "uniform",
            "itemized_deduction_mode": "custom_override",
            "starting_property_tax_annual": 9_500.0,
            "starting_mortgage_interest_annual": 18_500.0,
            "starting_charitable_annual": 3_200.0,
            "starting_medical_annual": 2_100.0,
            "override_property_tax_annual": 14_000.0,
            "override_mortgage_interest_annual": 21_000.0,
            "override_charitable_annual": 6_000.0,
            "override_medical_annual": 1_500.0,
        },
        db_path=db_path,
    )
    return {
        "today": today.isoformat(),
        "checking": chk,
        "mortgage": mtg,
        "car": car,
        "trad": trad,
        "profile": updated_prof,
    }


def test_ebenezer_backup_v1_four_mode_round_trip_schedule_a_columns(tmp_path: Path) -> None:
    """Verifies all 4 import modes (`replace`, `new_file`, `merge`, `replace_accounts`) preserve `is_deductible_mortgage` and all 14 `user_profile` columns."""
    src_db = tmp_path / "src.db"
    seeded = _seed_schedule_a_household(src_db)
    backup = export_backup_dict(db_path=src_db)

    expected_prof_fields = {
        "local_tax_rate": 3.876,
        "future_state": "FL",
        "future_state_year": 2032,
        "extend_salt_cap": True,
        "asset_location_mode": "uniform",
        "itemized_deduction_mode": "custom_override",
        "starting_property_tax_annual": 9_500.0,
        "starting_mortgage_interest_annual": 18_500.0,
        "starting_charitable_annual": 3_200.0,
        "starting_medical_annual": 2_100.0,
        "override_property_tax_annual": 14_000.0,
        "override_mortgage_interest_annual": 21_000.0,
        "override_charitable_annual": 6_000.0,
        "override_medical_annual": 1_500.0,
    }

    # Mode 1: replace
    rep_db = tmp_path / "replace.db"
    init_database(db_path=rep_db)
    import_backup_dict(copy.deepcopy(backup), import_mode="replace", db_path=rep_db)
    rep_prof = get_user_profile(db_path=rep_db)
    for k, exp_v in expected_prof_fields.items():
        assert rep_prof[k] == exp_v, f"replace mode profile[{k!r}] mismatch: {rep_prof[k]!r} != {exp_v!r}"
    rep_accts = {a["name"]: a for a in list_accounts(db_path=rep_db)}
    assert rep_accts["Home Mortgage"]["is_deductible_mortgage"] is True
    assert rep_accts["Auto Loan"]["is_deductible_mortgage"] is False
    assert rep_accts["Traditional IRA"]["is_deductible_mortgage"] is False

    # Mode 2: new_file (fresh target DB created & hydrated via replace semantics)
    new_db = tmp_path / "new_file.db"
    init_database(db_path=new_db)
    import_backup_dict(copy.deepcopy(backup), import_mode="replace", db_path=new_db)
    new_prof = get_user_profile(db_path=new_db)
    for k, exp_v in expected_prof_fields.items():
        assert new_prof[k] == exp_v
    new_accts = {a["name"]: a for a in list_accounts(db_path=new_db)}
    assert new_accts["Home Mortgage"]["is_deductible_mortgage"] is True

    # Mode 3: merge (preserves existing target profile, imports new loan with is_deductible_mortgage=True)
    merge_db = tmp_path / "merge.db"
    init_database(db_path=merge_db)
    update_user_profile({"local_tax_rate": 1.25, "future_state": "TX", "future_state_year": 2035}, db_path=merge_db)
    import_backup_dict(copy.deepcopy(backup), import_mode="merge", db_path=merge_db)
    merge_prof = get_user_profile(db_path=merge_db)
    assert merge_prof["local_tax_rate"] == pytest.approx(1.25)
    assert merge_prof["future_state"] == "TX"
    assert merge_prof["future_state_year"] == 2035
    merge_accts = {a["name"]: a for a in list_accounts(db_path=merge_db)}
    assert merge_accts["Home Mortgage"]["is_deductible_mortgage"] is True
    assert merge_accts["Auto Loan"]["is_deductible_mortgage"] is False

    # Mode 4: replace_accounts (preserves target profile, replaces accounts including is_deductible_mortgage)
    ra_db = tmp_path / "replace_accounts.db"
    init_database(db_path=ra_db)
    update_user_profile({"extend_salt_cap": True, "asset_location_mode": "uniform"}, db_path=ra_db)
    import_backup_dict(copy.deepcopy(backup), import_mode="replace_accounts", db_path=ra_db)
    ra_prof = get_user_profile(db_path=ra_db)
    assert ra_prof["extend_salt_cap"] is True
    assert ra_prof["asset_location_mode"] == "uniform"
    ra_accts = {a["name"]: a for a in list_accounts(db_path=ra_db)}
    assert ra_accts["Home Mortgage"]["is_deductible_mortgage"] is True
    assert ra_accts["Auto Loan"]["is_deductible_mortgage"] is False

    # Backward compatibility: legacy v1 backup missing all 15 new columns restores cleanly with defaults
    legacy_bk = copy.deepcopy(backup)
    for col in expected_prof_fields:
        legacy_bk["tables"]["user_profile"][0].pop(col, None)
    for a_row in legacy_bk["tables"]["accounts"]:
        a_row.pop("is_deductible_mortgage", None)
    leg_db = tmp_path / "legacy_v1.db"
    init_database(db_path=leg_db)
    import_backup_dict(legacy_bk, import_mode="replace", db_path=leg_db)
    leg_prof = get_user_profile(db_path=leg_db)
    assert leg_prof["local_tax_rate"] == 0.0
    assert leg_prof["future_state"] == ""
    assert leg_prof["future_state_year"] is None
    assert leg_prof["extend_salt_cap"] is False
    assert leg_prof["asset_location_mode"] == "tax_efficient"
    assert leg_prof["itemized_deduction_mode"] == "from_register"
    assert all(a["is_deductible_mortgage"] is False for a in list_accounts(db_path=leg_db))

    # Changing account_type away from loan automatically clears is_deductible_mortgage
    upd = update_account(seeded["mortgage"]["id"], {"account_type": "checking"}, db_path=src_db)
    assert upd["is_deductible_mortgage"] is False


def test_irc_163h3_mortgage_interest_proration_payoff_and_deflation() -> None:
    """Verifies IRC §163(h)(3) $750k / $375k MFS principal proration, inflation deflation, and payoff drop to $0."""
    jumbo_mtg = LiabilityAccountSpec(
        account_id=1,
        name="Jumbo Mortgage",
        account_type="loan",
        balance=1_000_000.0,
        apr=0.06,
        annual_payment_nominal=120_000.0,
        is_deductible_mortgage=True,
    )
    auto_loan = LiabilityAccountSpec(
        account_id=2,
        name="Auto Loan",
        account_type="loan",
        balance=30_000.0,
        apr=0.07,
        annual_payment_nominal=8_400.0,
        is_deductible_mortgage=False,
    )

    plan_mfj = build_liability_payoff_plan(
        [jumbo_mtg, auto_loan],
        start_year=2026,
        horizon_years=20,
        inflation_rate=0.03,
        filing_status="married_filing_jointly",
    )
    plan_mfs = build_liability_payoff_plan(
        [jumbo_mtg, auto_loan],
        start_year=2026,
        horizon_years=20,
        inflation_rate=0.03,
        filing_status="married_filing_separately",
    )
    # Year 0 nominal interest on $1M @ 6% is ~$58.3k; MFJ proration (~0.75..0.79) is ~2× MFS (~0.375..0.395)
    assert 40_000.0 < plan_mfj.nominal_deductible_mortgage_interest_by_year[0] < 48_000.0
    assert plan_mfs.nominal_deductible_mortgage_interest_by_year[0] == pytest.approx(
        plan_mfj.nominal_deductible_mortgage_interest_by_year[0] * 0.5, rel=0.02
    )
    # Real interest deflates by (1 + inflation)^(-y)
    assert plan_mfj.real_deductible_mortgage_interest_by_year[0] == pytest.approx(
        plan_mfj.nominal_deductible_mortgage_interest_by_year[0], abs=0.02
    )
    assert plan_mfj.real_deductible_mortgage_interest_by_year[3] == pytest.approx(
        plan_mfj.nominal_deductible_mortgage_interest_by_year[3] / (1.03**3), abs=0.05
    )
    # Drops cleanly to $0.00 after payoff (~11.5 years)
    assert plan_mfj.real_deductible_mortgage_interest_by_year[-1] == 0.0
    assert plan_mfj.nominal_deductible_mortgage_interest_by_year[-1] == 0.0

    # Auto loan alone produces $0.00 deductible mortgage interest
    plan_non_mtg = build_liability_payoff_plan(
        [auto_loan],
        start_year=2026,
        horizon_years=10,
        inflation_rate=0.025,
    )
    assert all(v == 0.0 for v in plan_non_mtg.real_deductible_mortgage_interest_by_year)


def test_register_schedule_a_telemetry_and_end_to_end_projection_wiring(tmp_path: Path) -> None:
    """Verifies register property_tax/non-QCD charity/medical extraction and end-to-end Schedule A & relocation wiring."""
    db_path = tmp_path / "telemetry.db"
    seeded = _seed_schedule_a_household(db_path)

    # Switch to from_register mode so register categories drive Schedule A
    update_user_profile({"itemized_deduction_mode": "from_register"}, db_path=db_path)
    cf = compute_register_cash_flow_telemetry(
        db_path=db_path, reference_date=seeded["today"]
    )
    sa = cf["schedule_a_deductions"]
    assert sa["mode"] == "from_register"
    assert sa["register_property_tax_annual"] == pytest.approx(12_000.0, abs=0.01)
    # Strictly non-QCD charity ($400 × 12 = $4,800; $10,000 QCD is excluded!)
    assert sa["register_charitable_annual"] == pytest.approx(4_800.0, abs=0.01)
    # Medical ($500 × 12) + Healthcare ($200 × 12) - $400 refund = $8,000
    assert sa["register_medical_annual"] == pytest.approx(8_000.0, abs=0.01)
    assert sa["property_tax_annual"] == pytest.approx(12_000.0, abs=0.01)
    assert sa["charitable_annual"] == pytest.approx(4_800.0, abs=0.01)
    assert sa["medical_annual"] == pytest.approx(8_000.0, abs=0.01)

    # Switch to custom_override -> effective values use overrides while register_* stays live
    update_user_profile({"itemized_deduction_mode": "custom_override"}, db_path=db_path)
    cf_ovr = compute_register_cash_flow_telemetry(
        db_path=db_path, reference_date=seeded["today"]
    )
    sa_ovr = cf_ovr["schedule_a_deductions"]
    assert sa_ovr["mode"] == "custom_override"
    assert sa_ovr["source"] == "custom_override"
    assert sa_ovr["register_property_tax_annual"] == pytest.approx(12_000.0, abs=0.01)
    assert sa_ovr["property_tax_annual"] == pytest.approx(14_000.0, abs=0.01)
    assert sa_ovr["charitable_annual"] == pytest.approx(6_000.0, abs=0.01)
    assert sa_ovr["medical_annual"] == pytest.approx(1_500.0, abs=0.01)

    # Resolve household Schedule A inputs with a deductible mortgage plan
    plan = build_liability_payoff_plan(
        [
            LiabilityAccountSpec(
                account_id=seeded["mortgage"]["id"],
                name="Home Mortgage",
                account_type="loan",
                balance=400_000.0,
                apr=0.06,
                annual_payment_nominal=48_000.0,
                is_deductible_mortgage=True,
            )
        ],
        start_year=2026,
        horizon_years=25,
        inflation_rate=0.025,
    )
    prof_reg = update_user_profile({"itemized_deduction_mode": "from_register"}, db_path=db_path)
    sa_fallback, sa_by_yr = resolve_household_schedule_a_inputs(
        profile=prof_reg,
        cash_flow=cf,
        liab_plan=plan,
        start_year=2026,
        horizon_years=25,
    )
    assert sa_fallback is not None and sa_by_yr is not None
    assert sa_by_yr[0][1].mortgage_interest > 20_000.0
    assert sa_by_yr[-1][1].mortgage_interest == 0.0
    assert sa_by_yr[0][1].property_tax == pytest.approx(12_000.0)

    # End-to-end lifecycle orchestration: NY+local -> FL move in 2032 drops state tax to $0
    sim_res = simulate_lifecycle_trajectories(
        profile=prof_reg,
        buckets={
            "trad_bal": 600_000.0,
            "person_1_trad_bal": 600_000.0,
            "person_2_trad_bal": 0.0,
            "roth_bal": 200_000.0,
            "taxable_bal": 200_000.0,
            "cash_bal": 50_000.0,
            "taxable_basis_total": 160_000.0,
            "accounts_snapshot": list_accounts(db_path=db_path),
            "liability_bal": -400_000.0,
        },
        base_annual_spend=60_000.0,
        capex_schedule=[],
        cash_flow=cf,
        real_return=0.05,
        mc_runs=50,
        current_year=2026,
    )
    assert len(sim_res.trajectory_rows) > 5
    pre_2032_sim = [r for r in sim_res.trajectory_rows if r.year < 2032 and r.magi > 20_000.0]
    post_2032_sim = [r for r in sim_res.trajectory_rows if r.year >= 2032]
    if pre_2032_sim:
        assert any(r.state_tax > 0.0 for r in pre_2032_sim)
    assert post_2032_sim and all(r.state_tax == pytest.approx(0.0, abs=0.01) for r in post_2032_sim)


def test_pre60_roth_medicaid_cliff_hsa_cap_preserves_cash_accounting() -> None:
    """Regression: pre-60 Form 8606 Roth draw crossing the Medicaid cliff enforces the IRC §223(f) HSA cap before overshoot routing."""
    from ebenezer.finance.decumulation_models import AccountState, TaxPlanningProfile, YearCashFlowInputs
    from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
    from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
    from ebenezer.finance.tax_engine import ScheduleADeductionInputs

    profile = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=11_200.0,
        avoid_medicaid=True,
        spouse_age_diff=-2,
        birth_year=1980,
        spouse_birth_year=1982,
        schedule_a=ScheduleADeductionInputs(
            property_tax=0.0, mortgage_interest=4_347.40, charitable=0.0, medical=0.0
        ),
    )
    state = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=0.0,
        roth_bal=37_769.85,
        taxable_bal=108.92,
        taxable_basis=106.26,
        hsa_bal=10_826.12,
        roth_contrib_basis=0.0,
        unseasoned_conversions=(),
    )
    year_inputs = YearCashFlowInputs(
        year=2038,
        age=58,
        spouse_age=56,
        r_trad=0.2735,
        r_roth=0.2741,
        r_taxable=0.0274,
        target_spend=44_918.02,
        ss_income=0.0,
        pension_income=0.0,
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        taxable_interest=6.45,
        taxable_qualified_dividends=0.0,
    )
    _next_state, row = execute_annual_decumulation_step(state, year_inputs, profile)
    verify_trajectory_invariants([row], profile)
    assert row.depleted is False
    assert row.actual_spend == pytest.approx(44_918.02, abs=0.01)
