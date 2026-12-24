"""
Phase 0 Milestone A Statutory, Net Working Cash-Flow, Per-Owner RMD & Schema Verification Suite.

Covers independent ground-truth assertions across:
  1. Working-year Net take-home pay ($/yr) with zero double tax deduction, $0 -> reg_earned_12m
     automatic 12-month paycheck fallback parity across Overview, Time-to-FI, and
     simulate_retirement_decumulation, external auto_trad_contrib_12m / auto_roth_hsa_contrib_12m
     (strictly excluding internal checking transfers, dividends, opening balances, and superseded rows),
     and staggered-couple net_pay / 0.75 bracket fill + SSA §403(f) earnings test.
  2. spouse_plan_end_age first-spouse death transition (MFJ -> Single brackets, Single IRMAA cliffs,
     household_size - 1, deceased spouse pension stop, and survivor Social Security step-up).
  3. SSA §202 50% spousal top-up across $0-PIA non-working spouse, low-PIA spouse (0 < PIA_2 < 0.5 * PIA_1),
     early claiming at 62 (35% spousal reduction -> 32.5% of worker PIA), age 67 FRA (50%),
     age 70 (0% DRCs on spousal top-up, capped at 50%), waiting until primary worker claims, and
     Stage 4 two-person ss_claim_matrix ($0 when spouse_age_at_row < 62).
  4. pension_has_cola & spouse_pension_has_cola: False -> exact (1 + π)^(-t) real decay across
     working years, Bellman DP, Naive baseline, Stochastic cones, and lifecycle inflows vs. True -> constant real.
  5. Stage 5 per-owner YTD RMD non-pooling under Treas. Reg. §1.401(a)(9)-8 Q&A-9 and removal of
     conservative_4pct / growth_6pct toy RMD paths.
  6. profile_configured lifecycle (0 on fresh init_database, 1 after PUT /api/profile, import_backup_dict,
     or Demo Household), 51-jurisdiction DEFAULT_STATE_RATES_BY_CODE + RETIREMENT_EXEMPT_INCOME_TAX_STATES,
     and strict finite Pydantic rejection of bool / NaN / Inf / out-of-range spouse_plan_end_age.
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
import json
from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_TYPE_HSA,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TRADITIONAL,
    BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
    DEFAULT_STATE_RATES_BY_CODE,
    DEFAULT_USER_PROFILE,
    DecumulationKeys,
    PENSION_HAS_COLA,
    RETIREMENT_EXEMPT_INCOME_TAX_STATES,
    SPOUSE_PENSION_HAS_COLA,
    SPOUSE_PLAN_END_AGE,
    TX_TYPE_BALANCE_ADJUSTMENT,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_SHARES_IN,
    build_frontend_defaults_payload,
)
from ebenezer.database import (
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_transaction,
    export_backup_dict,
    get_db_connection,
    get_user_profile,
    import_backup_dict,
    init_database,
    update_user_profile,
)
from ebenezer.datafile_manager import ensure_demo_datafile
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_models import (
    AccountState,
    RetirementSchedules,
    TaxPlanningProfile,
)
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.stochastic_tax_engine import simulate_stochastic_decumulation_cone
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_SINGLE,
    NO_INCOME_TAX_STATES,
    adjust_spousal_benefit_for_claim_age,
    adjust_ss_benefit_for_claim_age,
    calculate_federal_tax,
    calculate_payable_ss_with_earnings_test,
    calculate_spousal_ss_top_up,
    calculate_state_tax,
    get_irmaa_tier_cost,
    get_rmd_factor,
)
from ebenezer.finance.working_accumulation_step import execute_pre_retirement_working_step
from ebenezer.main import app
from ebenezer.models import UserProfileUpdateRequest


def _utc_today_and_year():
    today = eastern_today()
    return today, today.year


def _base_buckets(
    p1_trad: float = 400_000.0,
    p2_trad: float = 300_000.0,
    roth: float = 200_000.0,
    taxable: float = 200_000.0,
    cash: float = 50_000.0,
    basis_total: float = 150_000.0,
) -> Dict[str, Any]:
    tot_trad = p1_trad + p2_trad
    return {
        DecumulationKeys.TRAD_BAL: tot_trad,
        DecumulationKeys.PERSON_1_TRAD_BAL: p1_trad,
        DecumulationKeys.PERSON_2_TRAD_BAL: p2_trad,
        DecumulationKeys.PRIOR_YEAR_END_TRAD_BAL: tot_trad,
        DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: p1_trad,
        DecumulationKeys.PRIOR_YEAR_END_PERSON_2_TRAD_BAL: p2_trad,
        DecumulationKeys.YOUNGER_SPOUSE_TRAD_SHARE: (p2_trad / tot_trad) if tot_trad > 0 else 0.0,
        DecumulationKeys.ROTH_BAL: roth,
        DecumulationKeys.TAXABLE_BAL: taxable,
        DecumulationKeys.CASH_BAL: cash,
        DecumulationKeys.HSA_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: basis_total,
        "liquid_net_worth": tot_trad + roth + taxable + cash,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 60.0,
            DecumulationKeys.BOND_PCT: 30.0,
            DecumulationKeys.CASH_PCT: 10.0,
        },
    }


# ---------------------------------------------------------------------------
# 1. Working-Year Net Take-Home Pay, 12m Register Fallback, Auto Contributions & Staggered Bracket Fill
# ---------------------------------------------------------------------------
def test_working_net_take_home_pay_zero_double_tax_and_12m_fallback_parity(tmp_path: Path) -> None:
    today, cur_yr = _utc_today_and_year()
    db_path = tmp_path / "net_income.db"
    init_database(db_path=db_path)

    # Set working household with $0 manual annual_income so 12m register paychecks drive all 3 engines
    update_user_profile(
        {
            "birth_year": cur_yr - 45,
            "spouse_birth_year": cur_yr - 43,
            "retirement_age": 55,
            "spouse_retirement_age": 55,
            "plan_end_age": 90,
            "spouse_plan_end_age": 90,
            "is_retired": False,
            "spouse_is_retired": False,
            "has_partner": True,
            "filing_status": FILING_STATUS_MARRIED_JOINT,
            "state": "CO",
            "state_tax_rate": 4.4,
            "ss_annual_fra": 32_000.0,
            "spouse_ss_annual_fra": 28_000.0,
            "inflation_rate": 0.0,
        },
        db_path=db_path,
    )

    chk = create_account(name="Checking", account_type="checking", owner=ACCOUNT_OWNER_PERSON_1, db_path=db_path)
    trad = create_account(name="401k", account_type=ACCOUNT_TYPE_TRADITIONAL, owner=ACCOUNT_OWNER_PERSON_1, db_path=db_path)
    roth = create_account(name="Roth IRA", account_type=ACCOUNT_TYPE_ROTH, owner=ACCOUNT_OWNER_PERSON_1, db_path=db_path)
    hsa = create_account(name="HSA", account_type=ACCOUNT_TYPE_HSA, owner=ACCOUNT_OWNER_PERSON_2, db_path=db_path)
    inh_trad = create_account(
        name="Inherited IRA",
        account_type=ACCOUNT_TYPE_TRADITIONAL,
        owner=ACCOUNT_OWNER_PERSON_1,
        is_inherited=True,
        inherited_rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        inherited_death_year=cur_yr - 2,
        inherited_final_year=cur_yr + 8,
        db_path=db_path,
    )

    recent_date = (today - timedelta(days=30)).isoformat()
    older_recent = (today - timedelta(days=60)).isoformat()

    # Opening balances (must NOT count as 12m external contributions or earned income)
    create_transaction(
        account_id=chk["id"],
        posted_date=older_recent,
        tx_type=TX_TYPE_OPENING_CASH,
        payee="Opening Checking",
        amount=50_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad["id"],
        posted_date=older_recent,
        tx_type=TX_TYPE_OPENING_CASH,
        payee="Opening 401k",
        amount=250_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=roth["id"],
        posted_date=older_recent,
        tx_type=TX_TYPE_OPENING_CASH,
        payee="Opening Roth",
        amount=100_000.0,
        category="opening",
        db_path=db_path,
    )

    # Net paycheck deposits into checking: $144,000/yr, core spend: $84,000/yr -> $60,000 checking surplus
    create_transaction(
        account_id=chk["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_CASH_IN,
        payee="Employer Direct Deposit",
        amount=144_000.0,
        category="salary",
        db_path=db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_CASH_OUT,
        payee="Household Living Expenses",
        amount=-84_000.0,
        category="housing",
        db_path=db_path,
    )

    # Internal transfer from Checking -> Roth IRA ($7,000): MUST be excluded from auto_roth_hsa_contrib_12m
    create_transaction(
        account_id=chk["id"],
        posted_date=recent_date,
        tx_type="transfer",
        payee="Transfer to Roth IRA",
        amount=-7_000.0,
        category="transfer",
        transfer_account_id=roth["id"],
        db_path=db_path,
    )

    # Genuine external payroll 401(k) cash contribution ($23,500) + shares_in match ($6,500) = $30,000
    create_transaction(
        account_id=trad["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_CASH_IN,
        payee="Payroll Pre-Tax 401k",
        amount=23_500.0,
        category="contribution",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_SHARES_IN,
        payee="Employer 401k Match",
        amount=0.0,
        category="contribution",
        ticker="SPY",
        shares_delta=10.0,
        price_per_share=650.0,
        cost_basis_delta=6_500.0,
        db_path=db_path,
    )

    # Genuine external payroll Roth ($8,000) + payroll HSA ($4,300) = $12,300
    create_transaction(
        account_id=roth["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_CASH_IN,
        payee="Payroll Roth 401k",
        amount=8_000.0,
        category="contribution",
        db_path=db_path,
    )
    create_transaction(
        account_id=hsa["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_CASH_IN,
        payee="Payroll HSA Contribution",
        amount=4_300.0,
        category="contribution",
        db_path=db_path,
    )

    # Internal dividend, balance adjustment, inherited cash_in, and superseded contribution: ALL excluded
    create_transaction(
        account_id=trad["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_CASH_IN,
        payee="Internal 401k Dividend",
        amount=1_500.0,
        category="dividend",
        ticker="SPY",
        db_path=db_path,
    )
    create_transaction(
        account_id=roth["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_BALANCE_ADJUSTMENT,
        payee="Reconcile Adj",
        amount=500.0,
        category="adjustment",
        db_path=db_path,
    )
    create_transaction(
        account_id=inh_trad["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_CASH_IN,
        payee="Inherited Settlement",
        amount=9_000.0,
        category="contribution",
        db_path=db_path,
    )
    sup_tx = create_transaction(
        account_id=trad["id"],
        posted_date=recent_date,
        tx_type=TX_TYPE_CASH_IN,
        payee="Superseded Contribution",
        amount=5_000.0,
        category="contribution",
        db_path=db_path,
    )
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute("UPDATE transactions SET reconcile_status = 'superseded' WHERE id = ?", (sup_tx["id"],))

    cf = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    assert cf["reg_earned_12m"] == pytest.approx(144_000.0, abs=0.01)
    assert cf["inflow_breakdown"]["earned_income"] == pytest.approx(144_000.0, abs=0.01)
    assert cf["inflow_breakdown"]["external_retirement_contributions_12m"] == pytest.approx(42_300.0, abs=0.01)
    # Only internal $1,500 401(k) dividend + $9,000 inherited settlement are in excluded_sheltered_yield_12m
    assert cf["inflow_breakdown"]["excluded_sheltered_yield_12m"] == pytest.approx(10_500.0, abs=0.01)
    assert cf["auto_trad_contrib_12m"] == pytest.approx(30_000.0, abs=0.01)
    assert cf["auto_roth_hsa_contrib_12m"] == pytest.approx(12_300.0, abs=0.01)
    # Total annual savings = $60k checking surplus + $30k Trad + $12.3k Roth/HSA = $102,300
    assert cf["annual_savings"] == pytest.approx(102_300.0, abs=0.01)

    sankey_12m = cf["sankey_by_period"]["last_12m"]
    assert sankey_12m["total_inflows"] == pytest.approx(144_000.0 + 42_300.0, abs=0.01)
    for top_n_k in ("5", "8", "12", "15"):
        vw = sankey_12m["views"][top_n_k]
        assert sum(float(s["amount"]) for s in vw["sources"]) == pytest.approx(vw["hub_total"], abs=0.02)
        assert sum(float(d["amount"]) for d in vw["destinations"]) == pytest.approx(vw["hub_total"], abs=0.02)

    prof = get_user_profile(db_path=db_path)
    buckets = compute_portfolio_buckets(db_path=db_path)
    # Zero return isolates pure cash-flow conservation across Overview, Time-to-FI, and Decumulation
    decum = simulate_retirement_decumulation(
        profile={**prof, "cash_percent_cash": 0.0},
        buckets=buckets,
        base_annual_spend=cf["core_annual_spend"],
        capex_schedule=[],
        real_return=0.0,
        volatility=0.10,
        mc_runs=25,
        working_real_return=0.0,
        db_path=db_path,
        cash_flow=cf,
    )
    life = compute_lifecycle_telemetry(
        profile=prof,
        buckets=buckets,
        cash_flow=cf,
        real_return=0.0,
        volatility=0.10,
        decumulation=decum,
        db_path=db_path,
    )
    assert life["all_stages"]["1"]["annual_savings_dollars"] == pytest.approx(102_300.0, abs=0.01)
    s2_stress = {
        row_s["scenario"]: row_s["starting_wealth"]
        for row_s in life["all_stages"]["2"]["retirement_date_stress_tests"]
    }
    assert s2_stress["Delay Retirement +1 Year"] - s2_stress["Retire Today (Baseline)"] == pytest.approx(
        102_300.0, abs=0.05
    )

    yr0 = decum["trajectory"][0]
    # Pure working year: $0 federal/state double-deduction on $144k net pay; $60k checking surplus + $30k Trad + $12.3k Roth/HSA
    assert yr0["fed_tax"] == pytest.approx(0.0, abs=0.01)
    assert yr0["state_tax"] == pytest.approx(0.0, abs=0.01)
    assert yr0["agi"] == pytest.approx(144_000.0 / 0.75, abs=0.05)
    own_init_trad = buckets["trad_bal"] - buckets["beneficiary_trad_bal"]
    assert yr0["trad_bal"] - own_init_trad == pytest.approx(30_000.0, abs=0.05)
    assert yr0["roth_bal"] - buckets["roth_bal"] == pytest.approx(12_300.0, abs=0.05)
    lc_raw = simulate_lifecycle_trajectories(
        profile={**prof, "cash_percent_cash": 0.0},
        buckets=buckets,
        base_annual_spend=cf["core_annual_spend"],
        capex_schedule=[],
        real_return=0.0,
        volatility=0.10,
        mc_runs=25,
        working_real_return=0.0,
        db_path=db_path,
        cash_flow=cf,
    )
    r0 = lc_raw.trajectory_rows[0]
    yr0_tot_savings = float(r0.surplus_deposited_taxable + r0.pre_tax_contrib + r0.roth_contrib)
    assert yr0_tot_savings == pytest.approx(cf["annual_savings"], abs=0.01)

    # Verify Starting Estimates apply strictly while register_history_days < threshold_days, and turn 100% off once bootstrap_threshold_months == 0
    update_user_profile(
        {
            "bootstrap_threshold_months": 12,
            "starting_net_pay_annual": 185_000.0,
            "starting_spending_annual": 90_000.0,
        },
        db_path=db_path,
    )
    cf_boot = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    assert cf_boot["cash_flow_source"] == "starting_estimates"
    assert cf_boot["inflow_breakdown"]["earned_income"] == pytest.approx(185_000.0, abs=0.01)

    update_user_profile({"bootstrap_threshold_months": 0}, db_path=db_path)
    cf_reg_only = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    assert cf_reg_only["cash_flow_source"] == "register_12m"
    assert cf_reg_only["inflow_breakdown"]["earned_income"] == pytest.approx(144_000.0, abs=0.01)
    assert cf_reg_only["annual_savings"] == pytest.approx(102_300.0, abs=0.01)


def test_staggered_couple_gross_up_bracket_fill_and_ssa_earnings_test() -> None:
    _, cur_yr = _utc_today_and_year()
    # Partner 1 (age 76, retired, taking RMD) + Partner 2 (age 60, working, $90k net take-home -> $120k gross)
    p1_by = cur_yr - 76
    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=0.0,
        spouse_age_diff=-16,
        birth_year=p1_by,
        spouse_birth_year=cur_yr - 60,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
    )
    s0 = AccountState(
        trad_primary_bal=500_000.0,
        trad_younger_bal=100_000.0,
        roth_bal=100_000.0,
        taxable_bal=80_000.0,
        taxable_basis=80_000.0,
    )
    s1, row = execute_pre_retirement_working_step(
        s0,
        year=cur_yr,
        age_1=76,
        age_2=60,
        has_partner=True,
        p1_retired=True,
        p2_retired=False,
        inc_1=0.0,
        inc_2=90_000.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=70_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.0,
        profile=profile,
        lookback_magi=120_000.0,
    )
    verify_trajectory_invariants([row], profile)

    from ebenezer.finance.tax_engine import get_joint_life_rmd_factor

    expected_rmd = 500_000.0 / get_joint_life_rmd_factor(76, 60, is_mfj=True)
    gross_wages = 90_000.0 / 0.75
    assert row.forced_rmd == pytest.approx(expected_rmd, abs=0.05)
    assert row.agi == pytest.approx(gross_wages + expected_rmd, abs=0.05)

    fed_tot, _ = calculate_federal_tax(
        ordinary_income=gross_wages + expected_rmd,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        num_seniors=1,
        tax_year=cur_yr,
    )
    fed_wage_only, _ = calculate_federal_tax(
        ordinary_income=gross_wages,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        num_seniors=1,
        tax_year=cur_yr,
    )
    st_tot = calculate_state_tax(
        ordinary_income=gross_wages + expected_rmd,
        state_tax_rate=4.4,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        num_seniors=1,
        age=76,
        tax_year=cur_yr,
    )
    st_wage_only = calculate_state_tax(
        ordinary_income=gross_wages,
        state_tax_rate=4.4,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        num_seniors=1,
        age=76,
        tax_year=cur_yr,
    )
    assert row.fed_tax == pytest.approx(fed_tot - fed_wage_only, abs=0.05)
    assert row.state_tax == pytest.approx(st_tot - st_wage_only, abs=0.05)
    # Net $90k take-home is NOT double-taxed; only incremental RMD tax + Medicare Part B ($2,434.80) come out
    expected_surplus = 90_000.0 + expected_rmd - 70_000.0 - row.total_friction
    assert row.surplus_deposited_taxable == pytest.approx(expected_surplus, abs=0.05)
    assert s1.taxable_bal == pytest.approx(80_000.0 + expected_surplus, abs=0.05)

    # Also verify SSA §403(f) $24,480 earnings test evaluates against grossed-up net_pay / 0.75
    prof_ss_work = {
        DecumulationKeys.AGE: 63,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 63,
        DecumulationKeys.RETIREMENT_AGE: 67,
        DecumulationKeys.PLAN_END_AGE: 80,
        DecumulationKeys.IS_RETIRED: False,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 22_500.0,  # Net $22.5k -> Gross $30.0k (> $24,480 threshold!)
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "FL",
        DecumulationKeys.STATE_TAX_RATE: 0.0,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 0.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 40_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 40_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 30_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 62,
        DecumulationKeys.INFLATION_RATE: 0.0,
    }
    res_ss_work = simulate_lifecycle_trajectories(
        profile=prof_ss_work,
        buckets=_base_buckets(p1_trad=200_000.0, p2_trad=0.0),
        base_annual_spend=30_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        mc_runs=20,
        current_year=cur_yr,
    )
    adj_62 = adjust_ss_benefit_for_claim_age(30_000.0 / 12.0, claim_age=62) * 12.0
    expected_payable = calculate_payable_ss_with_earnings_test(
        adj_62, age=63, claim_age=62, earned_income=(22_500.0 / 0.75)
    )
    assert expected_payable < adj_62
    assert res_ss_work.trajectory_rows[0].ss_income == pytest.approx(expected_payable, abs=0.05)


# ---------------------------------------------------------------------------
# 2. First-Spouse Death Transition (spouse_plan_end_age)
# ---------------------------------------------------------------------------
def test_spouse_plan_end_age_first_spouse_death_transition() -> None:
    _, cur_yr = _utc_today_and_year()
    # Both age 70; Person 1 lives to 85, Person 2 passes at spouse_plan_end_age=74 (survivor starts at 75)
    prof = {
        DecumulationKeys.AGE: 70,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 70,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.PLAN_END_AGE: 85,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.SPOUSE_AGE: 70,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: cur_yr - 70,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 65,
        DecumulationKeys.SPOUSE_PLAN_END_AGE: 74,
        DecumulationKeys.SPOUSE_IS_RETIRED: True,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.STATE: "FL",
        DecumulationKeys.STATE_TAX_RATE: 0.0,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 0.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 150_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 150_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 24_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 40_000.0,
        DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 70,  # Deceased spouse earned 24% DRCs -> $49,600/yr
        DecumulationKeys.PENSION_ANNUAL: 10_000.0,
        DecumulationKeys.PENSION_START_AGE: 65,
        DecumulationKeys.PENSION_END_AGE: 95,
        DecumulationKeys.PENSION_HAS_COLA: True,
        DecumulationKeys.SPOUSE_PENSION_ANNUAL: 18_000.0,
        DecumulationKeys.SPOUSE_PENSION_START_AGE: 65,
        DecumulationKeys.SPOUSE_PENSION_END_AGE: 95,
        DecumulationKeys.SPOUSE_PENSION_HAS_COLA: True,
        DecumulationKeys.DO_CONVERSIONS: False,
        DecumulationKeys.INFLATION_RATE: 0.0,
        DecumulationKeys.CASH_PERCENT_CASH: 0.0,
    }
    lc = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=_base_buckets(p1_trad=300_000.0, p2_trad=300_000.0, roth=100_000.0, taxable=300_000.0, cash=0.0, basis_total=300_000.0),
        base_annual_spend=140_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=25,
        current_year=cur_yr,
    )
    by_age = {r.age: r for r in lc.trajectory_rows}
    r74 = by_age[74]
    r75 = by_age[75]

    p2_ss_70 = adjust_ss_benefit_for_claim_age(40_000.0 / 12.0, claim_age=70) * 12.0  # $49,600
    # At age 74 (both alive): SS = $24,000 + $49,600 = $73,600; pensions = $10,000 + $18,000 = $28,000
    assert r74.ss_income == pytest.approx(24_000.0 + p2_ss_70, abs=0.05)
    assert r74.pension_income + r74.supplemental_income == pytest.approx(28_000.0, abs=0.05)

    # At age 75 (Person 2 deceased): survivor SS steps up to 100% of Person 2's $49,600; Person 2's $18k pension stops!
    assert r75.ss_income == pytest.approx(p2_ss_70, abs=0.05)
    assert r75.pension_income + r75.supplemental_income == pytest.approx(10_000.0, abs=0.05)

    # Verify Single brackets at age 75 (1 senior) vs MFJ brackets at age 74 (2 seniors)
    expected_single_fed_75, _ = calculate_federal_tax(
        ordinary_income=(r75.pension_income + r75.supplemental_income + r75.forced_rmd + r75.w_trad + r75.paid_trad),
        ss_benefit=r75.ss_income,
        capital_gains=r75.realized_ltcg,
        taxable_interest=r75.taxable_interest,
        filing_status=FILING_STATUS_SINGLE,
        num_seniors=1,
        tax_year=r75.year,
    )
    assert r75.fed_tax == pytest.approx(expected_single_fed_75, abs=0.10)

    # Verify Single IRMAA cliff at age 77 using age-75 lookback MAGI (> $109k Single cliff even if <= $218k MFJ cliff!)
    r77 = by_age[77]
    exp_irmaa_77, exp_tier_77 = get_irmaa_tier_cost(r75.agi, FILING_STATUS_SINGLE, 1)
    assert r77.irmaa_tier == exp_tier_77
    assert r77.irmaa_cost == pytest.approx(exp_irmaa_77, abs=0.05)


# ---------------------------------------------------------------------------
# 3. SSA §202 50% Spousal Top-Up & Stage 4 Two-Person Claiming Table
# ---------------------------------------------------------------------------
def test_ssa_section_202_spousal_top_up_and_stage4_two_person_matrix() -> None:
    _, cur_yr = _utc_today_and_year()
    # Non-working spouse ($0 PIA) paired with $36,000 PIA worker:
    # Claim at 62 -> 32.5% ($11,700); FRA 67 -> 50% ($18,000); Age 70 -> 50% ($18,000, 0% DRCs on top-up)
    top_62 = calculate_spousal_ss_top_up(
        age_1=62, claim_age_1=62, own_benefit_1=25_200.0, pia_1=36_000.0,
        age_2=62, claim_age_2=62, own_benefit_2=0.0, pia_2=0.0,
    )
    assert top_62 == pytest.approx((0.0, 36_000.0 * 0.5 * 0.65), abs=0.05)

    top_67 = calculate_spousal_ss_top_up(
        age_1=67, claim_age_1=67, own_benefit_1=36_000.0, pia_1=36_000.0,
        age_2=67, claim_age_2=67, own_benefit_2=0.0, pia_2=0.0,
    )
    assert top_67 == pytest.approx((0.0, 18_000.0), abs=0.05)

    top_70 = calculate_spousal_ss_top_up(
        age_1=70, claim_age_1=70, own_benefit_1=44_640.0, pia_1=36_000.0,
        age_2=70, claim_age_2=70, own_benefit_2=0.0, pia_2=0.0,
    )
    assert top_70 == pytest.approx((0.0, 18_000.0), abs=0.05)

    # Low-PIA spouse (0 < PIA_2=$10,000 < 0.5 * PIA_1=$18,000):
    # At 62: own $7,000 + 65% of $8,000 excess ($5,200) -> $12,200 total for spouse
    _, low_top_62 = calculate_spousal_ss_top_up(
        age_1=62, claim_age_1=62, own_benefit_1=25_200.0, pia_1=36_000.0,
        age_2=62, claim_age_2=62, own_benefit_2=7_000.0, pia_2=10_000.0,
    )
    assert 7_000.0 + low_top_62 == pytest.approx(12_200.0, abs=0.05)

    # At 70: own $12,400 (with 24% DRCs) + ($8,000 - $2,400 DRC offset = $5,600) -> capped at $18,000 (50% of worker PIA)
    _, low_top_70 = calculate_spousal_ss_top_up(
        age_1=70, claim_age_1=70, own_benefit_1=44_640.0, pia_1=36_000.0,
        age_2=70, claim_age_2=70, own_benefit_2=12_400.0, pia_2=10_000.0,
    )
    assert 12_400.0 + low_top_70 == pytest.approx(18_000.0, abs=0.05)

    # Waiting until primary worker claims (worker claims at 67, non-working spouse claims at 62, same age):
    # Ages 62..66 -> $0 total SS; Age 67+ -> $36,000 + $18,000 (entitlement_age = max(62, 67) = 67!) = $54,000
    prof_wait = {
        DecumulationKeys.AGE: 62,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 62,
        DecumulationKeys.RETIREMENT_AGE: 62,
        DecumulationKeys.PLAN_END_AGE: 75,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.SPOUSE_AGE: 62,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: cur_yr - 62,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 62,
        DecumulationKeys.SPOUSE_PLAN_END_AGE: 75,
        DecumulationKeys.SPOUSE_IS_RETIRED: True,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 12_000.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 80_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 80_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 36_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 0.0,
        DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 62,
        DecumulationKeys.INFLATION_RATE: 0.025,
    }
    decum_wait = simulate_retirement_decumulation(
        profile=prof_wait,
        buckets=_base_buckets(),
        base_annual_spend=70_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.11,
        mc_runs=25,
    )
    for opt_r, naive_r in zip(decum_wait["trajectory"], decum_wait["naive_trajectory"]):
        if opt_r["age"] < 67:
            assert opt_r["ss_income"] == pytest.approx(0.0, abs=0.01)
            assert naive_r["ss_income"] == pytest.approx(0.0, abs=0.01)
        else:
            assert opt_r["ss_income"] == pytest.approx(54_000.0, abs=0.05)
            assert naive_r["ss_income"] == pytest.approx(54_000.0, abs=0.05)

    # Stage 4 two-person ss_claim_matrix with 4-year age gap (age=62, spouse_age=58, spouse PIA=$0)
    prof_gap = {
        **prof_wait,
        DecumulationKeys.SPOUSE_AGE: 58,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: cur_yr - 58,
    }
    life_gap = compute_lifecycle_telemetry(
        profile=prof_gap,
        buckets=_base_buckets(),
        cash_flow={
            "core_annual_spend": 70_000.0,
            "true_normalized_annual_run_rate": 70_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
            "rmd_withdrawn_ytd": 0.0,
        },
        real_return=0.05,
        volatility=0.11,
    )
    s4_rows = {r["claim_age"]: r for r in life_gap["all_stages"]["4"]["ss_claim_matrix"]["by_mode"]["real"]}
    # Partner 2's configured SPOUSE_SS_CLAIM_AGE (62) is held constant across P1 claiming rows 62..70 ($11,700 spousal top-up)
    spousal_at_cfg_62 = adjust_spousal_benefit_for_claim_age(18_000.0 / 12.0, 62) * 12.0
    for ca in (62, 63, 64, 65):
        assert s4_rows[ca]["spouse_age"] == ca - 4
        assert s4_rows[ca]["starting_annual_benefit"] == pytest.approx(
            adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, ca) * 12.0 + spousal_at_cfg_62,
            abs=0.05,
        )
    assert s4_rows[66]["spouse_age"] == 62
    assert s4_rows[66]["starting_annual_benefit"] == pytest.approx(
        adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, 66) * 12.0 + spousal_at_cfg_62,
        abs=0.05,
    )
    assert s4_rows[67]["pct_of_fra"] == pytest.approx(100.0, abs=0.05)


# ---------------------------------------------------------------------------
# 4. Pension COLA vs. Fixed Nominal Real Decay Across All Engines
# ---------------------------------------------------------------------------
def test_pension_has_cola_real_decay_vs_indexed_across_all_engines() -> None:
    _, cur_yr = _utc_today_and_year()
    inf = 0.03
    tax_prof = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        birth_year=cur_yr - 65,
        inflation_rate=inf,
    )
    sched_fixed = RetirementSchedules(
        base_spend=60_000.0,
        pension_income=24_000.0,
        pension_start_age=65,
        pension_end_age=90,
        pension_1_has_cola=False,
    )
    sched_cola = RetirementSchedules(
        base_spend=60_000.0,
        pension_income=24_000.0,
        pension_start_age=65,
        pension_end_age=90,
        pension_1_has_cola=True,
    )
    assert sched_fixed.pension_at_age(75, tax_prof) == pytest.approx(24_000.0 * (1.03 ** -10), abs=0.02)
    assert sched_cola.pension_at_age(75, tax_prof) == pytest.approx(24_000.0, abs=0.02)
    assert sched_fixed.pension_at_age(90, tax_prof) == 0.0

    # End-to-end across staggered working years -> Bellman DP -> Naive -> Stochastic Cones -> Lifecycle inflows
    def _run_pension_mode(p1_cola: bool, p2_cola: bool):
        prof = {
            DecumulationKeys.AGE: 63,
            DecumulationKeys.BIRTH_YEAR: cur_yr - 63,
            DecumulationKeys.RETIREMENT_AGE: 63,
            DecumulationKeys.PLAN_END_AGE: 78,
            DecumulationKeys.IS_RETIRED: True,
            DecumulationKeys.HAS_PARTNER: True,
            DecumulationKeys.SPOUSE_AGE: 61,
            DecumulationKeys.SPOUSE_BIRTH_YEAR: cur_yr - 61,
            DecumulationKeys.SPOUSE_RETIREMENT_AGE: 63,
            DecumulationKeys.SPOUSE_PLAN_END_AGE: 78,
            DecumulationKeys.SPOUSE_IS_RETIRED: False,
            DecumulationKeys.STARTING_NET_PAY_ANNUAL: 80_000.0,
            DecumulationKeys.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
            DecumulationKeys.HOUSEHOLD_SIZE: 2,
            DecumulationKeys.STATE: "CO",
            DecumulationKeys.STATE_TAX_RATE: 4.4,
            DecumulationKeys.ACA_BENCHMARK_PREMIUM: 12_000.0,
            DecumulationKeys.PRIOR_2YR_MAGI: 95_000.0,
            DecumulationKeys.PRIOR_1YR_MAGI: 95_000.0,
            DecumulationKeys.SS_ANNUAL_FRA: 0.0,
            DecumulationKeys.SS_CLAIM_AGE: 67,
            DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 0.0,
            DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 67,
            DecumulationKeys.PENSION_ANNUAL: 20_000.0,
            DecumulationKeys.PENSION_START_AGE: 63,
            DecumulationKeys.PENSION_END_AGE: 90,
            DecumulationKeys.PENSION_HAS_COLA: p1_cola,
            DecumulationKeys.SPOUSE_PENSION_ANNUAL: 15_000.0,
            DecumulationKeys.SPOUSE_PENSION_START_AGE: 63,
            DecumulationKeys.SPOUSE_PENSION_END_AGE: 90,
            DecumulationKeys.SPOUSE_PENSION_HAS_COLA: p2_cola,
            DecumulationKeys.INFLATION_RATE: inf,
        }
        buckets = _base_buckets()
        decum = simulate_retirement_decumulation(
            profile=prof,
            buckets=buckets,
            base_annual_spend=65_000.0,
            capex_schedule=[],
            real_return=0.05,
            volatility=0.11,
            mc_runs=30,
        )
        life = compute_lifecycle_telemetry(
            profile=prof,
            buckets=buckets,
            cash_flow={
                "core_annual_spend": 65_000.0,
                "true_normalized_annual_run_rate": 65_000.0,
                "annual_savings": 0.0,
                "savings_rate_pct": 0.0,
                "rmd_withdrawn_ytd": 0.0,
            },
            real_return=0.05,
            volatility=0.11,
            decumulation=decum,
        )
        return decum, life

    dec_fixed, life_fixed = _run_pension_mode(False, False)
    dec_cola, life_cola = _run_pension_mode(True, True)

    # Working year 1 (Person 1 age 64 = 1 yr after pen_start_1=63, Person 2 still working earning $80k net):
    assert dec_fixed["trajectory"][1]["pension_income"] == pytest.approx(
        80_000.0 + 20_000.0 * (1.03 ** -1), abs=0.05
    )
    assert dec_cola["trajectory"][1]["pension_income"] == pytest.approx(80_000.0 + 20_000.0, abs=0.05)

    # Retirement year at Person 1 age 70 (7 yrs after 63), Person 2 age 68 (5 yrs after 63):
    opt_70_fixed = next(r for r in dec_fixed["trajectory"] if r["age"] == 70)
    naive_70_fixed = next(r for r in dec_fixed["naive_trajectory"] if r["age"] == 70)
    opt_70_cola = next(r for r in dec_cola["trajectory"] if r["age"] == 70)
    expected_pen_70_fixed = 20_000.0 * (1.03 ** -7) + 15_000.0 * (1.03 ** -5)
    assert opt_70_fixed["pension_income"] == pytest.approx(expected_pen_70_fixed, abs=0.05)
    assert naive_70_fixed["pension_income"] == pytest.approx(expected_pen_70_fixed, abs=0.05)
    assert opt_70_cola["pension_income"] == pytest.approx(35_000.0, abs=0.05)

    # Stochastic cone median terminal wealth and Stage 3 scheduled peak inflow are higher with COLA
    assert (
        dec_cola[DecumulationKeys.RETIREMENT_WEALTH_CONE][DecumulationKeys.MEDIAN_TERMINAL_WEALTH]
        > dec_fixed[DecumulationKeys.RETIREMENT_WEALTH_CONE][DecumulationKeys.MEDIAN_TERMINAL_WEALTH]
    )
    assert (
        life_cola["all_stages"]["3"]["scheduled_peak_inflow_annual"]
        > life_fixed["all_stages"]["3"]["scheduled_peak_inflow_annual"]
    )

    # Direct stochastic cone call with pension_1_has_cola=False vs True
    cone_no_cola = simulate_stochastic_decumulation_cone(
        trad_bal=300_000.0,
        roth_bal=100_000.0,
        cash_bal=100_000.0,
        taxable_basis_pct=80.0,
        base_spend=55_000.0,
        retirement_age=65,
        final_age=85,
        real_return=0.04,
        volatility=0.10,
        pension_income=25_000.0,
        pension_start_age=65,
        pension_end_age=85,
        pension_1_has_cola=False,
        inflation_rate=0.03,
        state="NV",
        runs=30,
        start_year=cur_yr,
    )
    cone_with_cola = simulate_stochastic_decumulation_cone(
        trad_bal=300_000.0,
        roth_bal=100_000.0,
        cash_bal=100_000.0,
        taxable_basis_pct=80.0,
        base_spend=55_000.0,
        retirement_age=65,
        final_age=85,
        real_return=0.04,
        volatility=0.10,
        pension_income=25_000.0,
        pension_start_age=65,
        pension_end_age=85,
        pension_1_has_cola=True,
        inflation_rate=0.03,
        state="NV",
        runs=30,
        start_year=cur_yr,
    )
    assert cone_with_cola.median_terminal_wealth > cone_no_cola.median_terminal_wealth


# ---------------------------------------------------------------------------
# 5. Stage 5 Per-Owner YTD RMD Non-Pooling & Removal of Toy 4% / 6% Paths
# ---------------------------------------------------------------------------
def test_stage5_per_owner_ytd_rmd_non_pooling_and_toy_scenario_removal(tmp_path: Path) -> None:
    today, cur_yr = _utc_today_and_year()
    db_path = tmp_path / "rmd_non_pooling.db"
    init_database(db_path=db_path)

    # Both spouses age 76 (past SECURE 2.0 RMD start age 73)
    update_user_profile(
        {
            "birth_year": cur_yr - 76,
            "spouse_birth_year": cur_yr - 76,
            "retirement_age": 65,
            "spouse_retirement_age": 65,
            "is_retired": True,
            "spouse_is_retired": True,
            "has_partner": True,
            "filing_status": FILING_STATUS_MARRIED_JOINT,
            "state": "CO",
            "state_tax_rate": 4.4,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 70_000.0,
        },
        db_path=db_path,
    )
    p1_ira = create_account(name="P1 IRA", account_type=ACCOUNT_TYPE_TRADITIONAL, owner=ACCOUNT_OWNER_PERSON_1, db_path=db_path)
    p2_ira = create_account(name="P2 IRA", account_type=ACCOUNT_TYPE_TRADITIONAL, owner=ACCOUNT_OWNER_PERSON_2, db_path=db_path)
    inh_ira = create_account(
        name="Inherited Traditional IRA",
        account_type=ACCOUNT_TYPE_TRADITIONAL,
        owner=ACCOUNT_OWNER_PERSON_1,
        is_inherited=True,
        inherited_rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        inherited_death_year=cur_yr - 3,
        inherited_final_year=cur_yr + 7,
        db_path=db_path,
    )

    prior_yr_date = f"{cur_yr - 1}-06-15"
    ytd_date = f"{cur_yr}-01-01" if today.month == 1 and today.day == 1 else (today - timedelta(days=1)).isoformat()

    create_transaction(
        account_id=p1_ira["id"],
        posted_date=prior_yr_date,
        tx_type=TX_TYPE_OPENING_CASH,
        payee="Opening P1 IRA",
        amount=474_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=p2_ira["id"],
        posted_date=prior_yr_date,
        tx_type=TX_TYPE_OPENING_CASH,
        payee="Opening P2 IRA",
        amount=237_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=inh_ira["id"],
        posted_date=prior_yr_date,
        tx_type=TX_TYPE_OPENING_CASH,
        payee="Opening Inherited IRA",
        amount=100_000.0,
        category="opening",
        db_path=db_path,
    )

    f76 = get_rmd_factor(76)  # 23.7 -> req_rmd_1 = $20,000, req_rmd_2 = $10,000
    req_rmd_1 = 474_000.0 / f76
    req_rmd_2 = 237_000.0 / f76

    # Person 1 withdraws DOUBLE their own RMD ($40,000 YTD), while Person 2 and Inherited IRA withdraw $0 YTD!
    create_transaction(
        account_id=p1_ira["id"],
        posted_date=ytd_date,
        tx_type=TX_TYPE_CASH_OUT,
        payee="P1 Over-Withdrawal RMD",
        amount=-(2.0 * req_rmd_1),
        category="rmd",
        db_path=db_path,
    )

    cf = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    assert cf["person_1_rmd_withdrawn_ytd"] == pytest.approx(2.0 * req_rmd_1, abs=0.05)
    assert cf["person_2_rmd_withdrawn_ytd"] == pytest.approx(0.0, abs=0.01)
    assert cf["beneficiary_rmd_withdrawn_ytd"] == pytest.approx(0.0, abs=0.01)
    assert cf["rmd_withdrawn_ytd"] == pytest.approx(2.0 * req_rmd_1, abs=0.05)

    prof = get_user_profile(db_path=db_path)
    buckets = compute_portfolio_buckets(db_path=db_path)
    life = compute_lifecycle_telemetry(
        profile=prof,
        buckets=buckets,
        cash_flow=cf,
        real_return=0.05,
        volatility=0.11,
        db_path=db_path,
    )
    s5 = life["all_stages"]["5"]
    ben_req = life["beneficiary_rmd_summary"]["total_mandatory_rmd"]
    assert ben_req > 0.0
    assert s5["person_1_rmd_remaining"] == pytest.approx(0.0, abs=0.01)
    assert s5["person_2_rmd_remaining"] == pytest.approx(req_rmd_2, abs=0.05)
    assert s5["beneficiary_rmd_remaining"] == pytest.approx(ben_req, abs=0.05)
    # Treas. Reg. §1.401(a)(9)-8 Q&A-9: Person 1's excess RMD NEVER offsets Person 2's or Beneficiary IRA's RMD!
    assert s5["rmd_remaining_to_withdraw"] == pytest.approx(req_rmd_2 + ben_req, abs=0.05)
    assert s5["rmd_satisfied"] is False

    # Toy 4% / 6% scenarios permanently removed
    assert set(s5["rmd_schedule_scenarios"].keys()) == {"optimal", "no_conversions"}
    assert set(s5["nominal_rmd_schedule_scenarios"].keys()) == {"optimal", "no_conversions"}


# ---------------------------------------------------------------------------
# 6. profile_configured Lifecycle, 51-Jurisdiction State Rates & Strict Pydantic Validation
# ---------------------------------------------------------------------------
def test_profile_configured_lifecycle_state_rates_and_strict_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 51 US jurisdictions + retirement-exempt states in config and frontend payload
    assert SPOUSE_PLAN_END_AGE == "spouse_plan_end_age"
    assert PENSION_HAS_COLA == "pension_has_cola"
    assert SPOUSE_PENSION_HAS_COLA == "spouse_pension_has_cola"
    assert DEFAULT_USER_PROFILE["spouse_plan_end_age"] == 95
    assert DEFAULT_USER_PROFILE["pension_has_cola"] is False
    assert DEFAULT_USER_PROFILE["spouse_pension_has_cola"] is False
    assert DEFAULT_USER_PROFILE["profile_configured"] is False

    assert len(DEFAULT_STATE_RATES_BY_CODE) == 51
    assert "DC" in DEFAULT_STATE_RATES_BY_CODE
    assert DEFAULT_STATE_RATES_BY_CODE["CO"] == ("Colorado", 4.4)
    for zero_code in (*NO_INCOME_TAX_STATES, "WA"):
        assert DEFAULT_STATE_RATES_BY_CODE[zero_code][1] == 0.0
    assert RETIREMENT_EXEMPT_INCOME_TAX_STATES == ("IA", "IL", "MS", "PA")

    fe_defaults = build_frontend_defaults_payload()
    assert len(fe_defaults["default_state_rates_by_code"]) == 51
    assert fe_defaults["default_state_rates_by_code"]["CO"] == ["Colorado", 4.4]
    assert fe_defaults["retirement_exempt_income_tax_states"] == ["IA", "IL", "MS", "PA"]

    # Strict Pydantic validation on spouse_plan_end_age & pension COLA flags
    valid_req = UserProfileUpdateRequest(spouse_plan_end_age=88, pension_has_cola=True, spouse_pension_has_cola=False)
    assert valid_req.spouse_plan_end_age == 88
    assert valid_req.pension_has_cola is True
    assert valid_req.spouse_pension_has_cola is False

    for invalid_age in (True, False, float("nan"), float("inf"), -float("inf"), 49, 121, 92.5, "90"):
        with pytest.raises(ValidationError):
            UserProfileUpdateRequest(spouse_plan_end_age=invalid_age)  # type: ignore[arg-type]

    # 1) Fresh init_database -> profile_configured is False (0)
    fresh_db = tmp_path / "fresh.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path / "data_dir"))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(fresh_db))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(tmp_path / "snap.json"))
    init_database(db_path=fresh_db)
    prof_0 = get_user_profile(db_path=fresh_db)
    assert prof_0["profile_configured"] is False
    assert prof_0["spouse_plan_end_age"] == 95
    assert prof_0["pension_has_cola"] is False
    assert prof_0["spouse_pension_has_cola"] is False

    # 2) PUT /api/profile -> profile_configured becomes True (1), and stale expected_version -> HTTP 409
    with TestClient(app) as client:
        get_res = client.get("/api/profile")
        assert get_res.status_code == 200
        assert get_res.json()["profile_configured"] is False

        bad_put = client.put("/api/profile", json={"spouse_plan_end_age": 45})
        assert bad_put.status_code == 422

        put_res = client.put(
            "/api/profile",
            json={
                "spouse_plan_end_age": 89,
                "pension_has_cola": True,
                "expected_version": prof_0["version"],
            },
        )
        assert put_res.status_code == 200
        body = put_res.json()
        assert body["profile_configured"] is True
        assert body["spouse_plan_end_age"] == 89
        assert body["pension_has_cola"] is True

        stale_put = client.put(
            "/api/profile",
            json={"spouse_plan_end_age": 91, "expected_version": prof_0["version"]},
        )
        assert stale_put.status_code == 409

    # 3) import_backup_dict on a brand-new DB -> profile_configured becomes True, and corrupt values raise ValueError
    backup_payload = export_backup_dict(db_path=fresh_db)
    restored_db = tmp_path / "restored.db"
    init_database(db_path=restored_db)
    assert get_user_profile(db_path=restored_db)["profile_configured"] is False
    import_backup_dict(backup_payload, db_path=restored_db)
    restored_prof = get_user_profile(db_path=restored_db)
    assert restored_prof["profile_configured"] is True
    assert restored_prof["spouse_plan_end_age"] == 89
    assert restored_prof["pension_has_cola"] is True

    for bad_field, bad_val in (
        ("spouse_plan_end_age", None),
        ("spouse_plan_end_age", True),
        ("spouse_plan_end_age", 40),
        ("pension_has_cola", None),
        ("pension_has_cola", "false"),
        ("spouse_pension_has_cola", 2),
    ):
        corrupt_payload = json.loads(json.dumps(backup_payload))
        corrupt_payload["tables"]["user_profile"][0][bad_field] = bad_val
        with pytest.raises(ValueError):
            import_backup_dict(corrupt_payload, db_path=restored_db)
        with pytest.raises(ValueError):
            update_user_profile({bad_field: bad_val}, db_path=restored_db)

    # 4) ensure_demo_datafile -> profile_configured becomes True
    demo_json_path = Path(__file__).resolve().parent.parent / "ebenezer" / "data" / "samples" / "demo_data.json"
    demo_payload = json.loads(demo_json_path.read_text(encoding="utf-8"))
    demo_dir = tmp_path / "demo_multi"
    demo_res = ensure_demo_datafile(demo_payload, data_dir=demo_dir)
    demo_db_path = Path(demo_res["active_db_path"])
    assert get_user_profile(db_path=demo_db_path)["profile_configured"] is True


# ---------------------------------------------------------------------------
# 7. Working-Year Lumpy CapEx / Checking Shortfall Preserves Payroll 401(k)/Roth/HSA
# ---------------------------------------------------------------------------
def test_working_year_lumpy_capex_shortfall_preserves_payroll_retirement_contribs() -> None:
    _, cur_yr = _utc_today_and_year()
    prof_t = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=0.0,
        spouse_age_diff=-2,
        birth_year=cur_yr - 46,
        spouse_birth_year=cur_yr - 44,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
    )
    s0 = AccountState(
        trad_primary_bal=200_000.0,
        trad_younger_bal=150_000.0,
        roth_bal=100_000.0,
        taxable_bal=250_000.0,
        taxable_basis=250_000.0,
    )
    # $144k net pay vs $84k core spend + $85k lumpy car/roof CapEx = $169k required cash ($25k Taxable draw)
    s1, row_capex = execute_pre_retirement_working_step(
        state=s0,
        year=cur_yr,
        age_1=46,
        age_2=44,
        has_partner=True,
        p1_retired=False,
        p2_retired=False,
        inc_1=90_000.0,
        inc_2=54_000.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=84_000.0,
        capex_outflow=85_000.0,
        windfall_inflow=0.0,
        real_return=0.0,
        profile=prof_t,
        lookback_magi=None,
        auto_trad_contrib=30_000.0,
        auto_roth_hsa_contrib=12_300.0,
    )
    verify_trajectory_invariants([row_capex], prof_t)
    assert not row_capex.depleted
    assert row_capex.pre_tax_contrib == pytest.approx(30_000.0, abs=0.01)
    assert row_capex.roth_contrib == pytest.approx(12_300.0, abs=0.01)
    assert s1.trad_primary_bal - s0.trad_primary_bal == pytest.approx(30_000.0 * (90_000.0 / 144_000.0), abs=0.05)
    assert s1.trad_younger_bal - s0.trad_younger_bal == pytest.approx(30_000.0 * (54_000.0 / 144_000.0), abs=0.05)
    assert s1.roth_bal - s0.roth_bal == pytest.approx(12_300.0, abs=0.05)
    assert s0.taxable_bal - s1.taxable_bal == pytest.approx(25_000.0, abs=0.10)

    # Also verify 4D Beneficiary IRA window solvent working-year CapEx credits auto_trad / auto_roth_hsa
    prof_4d = {
        DecumulationKeys.AGE: 52,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 52,
        DecumulationKeys.RETIREMENT_AGE: 56,
        DecumulationKeys.PLAN_END_AGE: 85,
        DecumulationKeys.IS_RETIRED: False,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 100_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 30_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 10_000.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 100_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 100_000.0,
        DecumulationKeys.INFLATION_RATE: 0.0,
    }
    buckets_4d = {
        DecumulationKeys.TRAD_BAL: 400_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 300_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 120_000.0,
        DecumulationKeys.TAXABLE_BAL: 250_000.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 250_000.0,
        DecumulationKeys.CASH_BAL: 50_000.0,
        DecumulationKeys.BENEFICIARY_TRAD_BAL: 100_000.0,
        DecumulationKeys.BENEFICIARY_ROTH_BAL: 0.0,
        DecumulationKeys.BENEFICIARY_ACCOUNTS: [
            {
                "account_id": 901,
                "name": "Inherited IRA",
                "owner": ACCOUNT_OWNER_PERSON_1,
                "tax_type": ACCOUNT_TYPE_TRADITIONAL,
                "balance": 100_000.0,
                "prior_year_end_bal": 100_000.0,
                "inherited_rule": BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
                "inherited_final_year": cur_yr + 8,
                "inherited_death_year": cur_yr - 2,
                "inherited_recalc_spouse": False,
                "inherited_initial_divisor": None,
                "ytd_rmd_withdrawn": 0.0,
            }
        ],
        DecumulationKeys.OVERALL_ALLOCATION: {"stock_pct": 60.0, "bond_pct": 30.0, "cash_pct": 10.0},
    }
    res_4d = simulate_lifecycle_trajectories(
        profile=prof_4d,
        buckets=buckets_4d,
        base_annual_spend=70_000.0,
        capex_schedule=[{"year": cur_yr, "capex_outflow": 75_000.0, "windfall_inflow": 0.0, "ongoing_spend_delta": 0.0}],
        real_return=0.0,
        volatility=0.10,
        mc_runs=20,
        working_real_return=0.0,
        cash_flow={"auto_trad_contrib_12m": 23_500.0, "auto_roth_hsa_contrib_12m": 7_000.0},
    )
    assert res_4d.trajectory_rows[0].pre_tax_contrib == pytest.approx(23_500.0, abs=0.05)
    assert res_4d.trajectory_rows[0].roth_contrib == pytest.approx(7_000.0, abs=0.05)


# ---------------------------------------------------------------------------
# 8. Already-In-Pay Non-COLA Pension Anchors at Current Age (Real & Nominal $)
# ---------------------------------------------------------------------------
def test_already_in_pay_non_cola_pension_anchors_at_current_age_in_real_and_nominal(tmp_path: Path) -> None:
    today, cur_yr = _utc_today_and_year()
    db_path = tmp_path / "in_pay_pension.db"
    init_database(db_path=db_path)
    update_user_profile(
        {
            "birth_year": cur_yr - 70,
            "retirement_age": 62,
            "plan_end_age": 85,
            "is_retired": True,
            "has_partner": False,
            "filing_status": FILING_STATUS_SINGLE,
            "household_size": 1,
            "state": "CO",
            "state_tax_rate": 4.4,
            "ss_annual_fra": 0.0,
            "pension_annual": 24_000.0,
            "pension_start_age": 62,
            "pension_end_age": 95,
            "pension_has_cola": False,
            "inflation_rate": 0.03,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 55_000.0,
            "starting_spending_annual": 55_000.0,
        },
        db_path=db_path,
    )
    cf = compute_register_cash_flow_telemetry(db_path=db_path, reference_date=today.isoformat())
    # Overview Year 0 must equal full $24,000.00/yr today, never slashed by 8 years of past inflation
    assert cf["inflow_breakdown"]["ss_and_pension_income"] == pytest.approx(24_000.0, abs=0.01)

    prof = get_user_profile(db_path=db_path)
    decum = simulate_retirement_decumulation(
        profile=prof,
        buckets=_base_buckets(p1_trad=300_000.0, p2_trad=0.0, roth=100_000.0, taxable=150_000.0, cash=50_000.0),
        base_annual_spend=55_000.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.10,
        mc_runs=25,
        cash_flow=cf,
    )
    # Year 0 Real $ == $24,000, Year k Real $ == $24,000 * 1.03^(-k), and EVERY year in Nominal $ == $24,000.00
    assert decum["trajectory"][0]["pension_income"] == pytest.approx(24_000.0, abs=0.02)
    assert decum["trajectory"][5]["pension_income"] == pytest.approx(24_000.0 * (1.03 ** -5), abs=0.05)
    for nom_row in decum["nominal_trajectory"]:
        assert nom_row["pension_income"] == pytest.approx(24_000.0, abs=0.05)


# ---------------------------------------------------------------------------
# 9. 4D Beneficiary Window Survivor SS Step-Up, Stage 4 FRA % & Sample Fixtures
# ---------------------------------------------------------------------------
def test_4d_beneficiary_window_retired_survivor_ss_step_up_and_stage4_fra_pct() -> None:
    _, cur_yr = _utc_today_and_year()
    # Primary worker (age 67, $36k PIA claimed at 67, plan_end_age=68) + $0-PIA spouse (age 67, plan_end_age=80)
    # holding an expiring 10-year Beneficiary IRA (final_year = cur_yr + 6 -> ages 67..73 inside 4D window)
    prof_surv = {
        DecumulationKeys.AGE: 67,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 67,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.PLAN_END_AGE: 68,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.SPOUSE_AGE: 67,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: cur_yr - 67,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 65,
        DecumulationKeys.SPOUSE_PLAN_END_AGE: 80,
        DecumulationKeys.SPOUSE_IS_RETIRED: True,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 12_000.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 85_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 85_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 36_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 0.0,
        DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 67,
        DecumulationKeys.INFLATION_RATE: 0.025,
    }
    buckets_surv = {
        **_base_buckets(p1_trad=250_000.0, p2_trad=150_000.0),
        DecumulationKeys.TRAD_BAL: 520_000.0,
        DecumulationKeys.BENEFICIARY_TRAD_BAL: 120_000.0,
        DecumulationKeys.BENEFICIARY_ROTH_BAL: 0.0,
        DecumulationKeys.BENEFICIARY_ACCOUNTS: [
            {
                "account_id": 902,
                "name": "Inherited Traditional IRA",
                "owner": ACCOUNT_OWNER_PERSON_1,
                "tax_type": ACCOUNT_TYPE_TRADITIONAL,
                "balance": 120_000.0,
                "prior_year_end_bal": 120_000.0,
                "inherited_rule": BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
                "inherited_final_year": cur_yr + 6,
                "inherited_death_year": cur_yr - 4,
                "inherited_recalc_spouse": False,
                "inherited_initial_divisor": None,
                "ytd_rmd_withdrawn": 0.0,
            }
        ],
    }
    decum_surv = simulate_retirement_decumulation(
        profile=prof_surv,
        buckets=buckets_surv,
        base_annual_spend=65_000.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.10,
        mc_runs=25,
    )
    # Ages 67..68 (both alive): $36k worker + $18k spousal = $54,000; Age 69+ (inside 4D window): survivor gets $36,000 (100% of worker)
    by_yr = {r["year"]: r for r in decum_surv["trajectory"]}
    assert by_yr[cur_yr]["ss_income"] == pytest.approx(54_000.0, abs=0.05)
    assert by_yr[cur_yr + 2]["ss_income"] == pytest.approx(36_000.0, abs=0.05)
    assert by_yr[cur_yr + 4]["ss_income"] == pytest.approx(36_000.0, abs=0.05)

    # Stage 4 ss_claim_matrix pct_of_fra == 100.0% at FRA 67 for $36k + $0 PIA couple ($54k combined FRA)
    life_s4 = compute_lifecycle_telemetry(
        profile={**prof_surv, DecumulationKeys.PLAN_END_AGE: 90, DecumulationKeys.SPOUSE_PLAN_END_AGE: 90},
        buckets=_base_buckets(),
        cash_flow={
            "core_annual_spend": 65_000.0,
            "true_normalized_annual_run_rate": 65_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
            "rmd_withdrawn_ytd": 0.0,
        },
        real_return=0.045,
        volatility=0.10,
    )
    row_67 = next(r for r in life_s4["all_stages"]["4"]["ss_claim_matrix"]["by_mode"]["real"] if r["claim_age"] == 67)
    assert row_67["starting_annual_benefit"] == pytest.approx(54_000.0, abs=0.05)
    assert row_67["pct_of_fra"] == pytest.approx(100.0, abs=0.1)

    # Sample fixtures pure-register schema & profile_configured parity
    repo_root = Path(__file__).resolve().parent.parent
    demo_doc = json.loads((repo_root / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(encoding="utf-8"))
    demo_up = demo_doc["tables"]["user_profile"][0]
    assert "annual_income" not in demo_up
    assert "spouse_annual_income" not in demo_up
    assert demo_up["joint_paycheck_p1_share_pct"] == pytest.approx(62.5)
    assert demo_up["profile_configured"] == 1

    ya_doc = json.loads((repo_root / "tests" / "fixtures" / "samples" / "young_accumulator.json").read_text(encoding="utf-8"))
    assert "annual_income" not in ya_doc["tables"]["user_profile"][0]
    assert ya_doc["tables"]["user_profile"][0]["profile_configured"] == 1

    empty_doc = json.loads((repo_root / "tests" / "fixtures" / "samples" / "empty.json").read_text(encoding="utf-8"))
    assert empty_doc["tables"]["user_profile"][0]["profile_configured"] == 0
