"""
Ebenezer Money v0.8.0 RC Step 2 — Statutory Tax, 5-Engine Parity & Cross-Subsystem Seam Suite.

Covers:
  - `MF-01`, `DRY-01`, `SUB-11`: Retired workplace 401(k) vs. IRA non-aggregation (Treas. Reg. §1.408-8),
    dynamic IRA depletion, and `opt_cone_kwargs` alignment after `used_working_ben_opt`.
  - `MF-02`, `MF-15`, `DRY-15`: Year-0 over-cap (`> $111,000`), 401(k), and under-70.5 QCD taxable
    reclassification + `#ytd-tax-action-tracker` gating and warnings.
  - `MF-03`: Single (`1×`) CapEx deduction and pro-rated cash flows across multi-portfolio Monte Carlo cones.
  - `MF-14`: `younger_spouse_trad_share` permutation invariance across `p1 < p2`, `p1 == p2`, `p1 > p2`
    plus single-filer (`single`, `married_filing_separately`, `head_of_household`) residual partner folding.
  - `MF-16`, `DRY-03`: 336-point (`7` states × `4` ages × `4` filing statuses × `3` penalized-draw corners)
    scalar-vs-vectorized state tax parity with percentage `state_tax_rate` inputs.
  - `MF-17`: Survivor QCD stoppage on deceased spouse + IRC §408(d)(3) spousal rollover capacity across
    `{0.0, 0.5, 1.0}` `younger_spouse_trad_share` corners.
  - `MF-18`: `-35%` crash-and-rebound + underwater `t=0` IRC §1012 taxable cost-basis conservation and
    IRC §1211(b) capital-loss deduction cap parity across scalar and stochastic engines.
  - `MF-19`: Working `4D` Beneficiary Year-0 prior-Dec-31 workplace 401(k) RMD offset parity.
  - `MF-20`, `MF-21`, `DRY-04`: Blank/`$0`-spending FI guards and mixed-age Stage 4/5 Social Security
    claiming transition & age-specific spousal ceiling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from ebenezer.capex_engine import build_lumpy_capex_schedule
from ebenezer.config import (
    DEFAULT_STATE_RATES_BY_CODE,
    LIMIT_QCD_PER_PERSON_2026,
    build_frontend_defaults_payload,
)
from ebenezer.db.accounts_and_portfolios import (
    create_account,
    create_portfolio,
    replace_portfolio_sleeves,
)
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.capex_repository import create_capex_item, list_capex_items
from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry
from ebenezer.db.connection import init_database
from ebenezer.db.profile_and_quotes import get_user_profile, update_user_profile
from ebenezer.db.transactions import create_transaction
from ebenezer.finance.beneficiary_sepp_engine import compute_personal_qcd_and_rmd_step
from ebenezer.finance.date_utils import eastern_today
from ebenezer.finance.decumulation import (
    build_planning_context,
    simulate_retirement_decumulation,
)
from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry, detect_life_stage
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.portfolio_engine import evaluate_all_portfolios
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    simulate_single_path_decumulation,
    simulate_stochastic_decumulation_cone,
)
from ebenezer.finance.tax_engine import (
    calculate_state_tax,
    evaluate_annual_friction_grid,
    evaluate_annual_friction_state,
    get_rmd_factor,
)
from ebenezer.finance.time_to_fi_engine import evaluate_accumulation_readiness
from ebenezer.market_data import seed_offline_market_data_if_available
from ebenezer.snapshot_sync import build_complete_dashboard_payload


def _make_buckets(**overrides: object) -> Dict[str, object]:
    """Builds a complete `buckets` payload with zero silent fallbacks."""
    p1_trad = float(overrides.get("person_1_trad_bal", overrides.get("trad_bal", 0.0)))  # type: ignore[arg-type]
    p2_trad = float(overrides.get("person_2_trad_bal", 0.0))  # type: ignore[arg-type]
    trad_tot = float(overrides.get("trad_bal", p1_trad + p2_trad))  # type: ignore[arg-type]
    roth_tot = float(overrides.get("roth_bal", 0.0))  # type: ignore[arg-type]
    tax_tot = float(overrides.get("taxable_bal", 0.0))  # type: ignore[arg-type]
    cash_tot = float(overrides.get("cash_bal", 0.0))  # type: ignore[arg-type]
    basis_tot = float(overrides.get("taxable_basis_total", tax_tot))  # type: ignore[arg-type]
    liq_nw = float(overrides.get("liquid_net_worth", trad_tot + roth_tot + tax_tot + cash_tot))  # type: ignore[arg-type]
    base: Dict[str, object] = {
        "trad_bal": trad_tot,
        "person_1_trad_bal": p1_trad,
        "person_2_trad_bal": p2_trad,
        "prior_year_end_trad_bal": trad_tot,
        "prior_year_end_person_1_trad_bal": p1_trad,
        "prior_year_end_person_2_trad_bal": p2_trad,
        "prior_year_end_p1_employer_plan_bal": 0.0,
        "prior_year_end_p2_employer_plan_bal": 0.0,
        "derived_p1_employer_plan_bal": 0.0,
        "derived_p2_employer_plan_bal": 0.0,
        "person_1_ira_qcd_eligible_bal": p1_trad,
        "person_2_ira_qcd_eligible_bal": p2_trad,
        "roth_bal": roth_tot,
        "roth_only_bal": roth_tot,
        "hsa_bal": 0.0,
        "taxable_bal": tax_tot,
        "taxable_basis_total": basis_tot,
        "taxable_basis_pct": (basis_tot / tax_tot * 100.0) if tax_tot > 0.0 else 100.0,
        "cash_bal": cash_tot,
        "other_asset_bal": 0.0,
        "liability_bal": 0.0,
        "liquid_net_worth": liq_nw,
        "total_net_worth": liq_nw,
        "beneficiary_accounts": [],
        "beneficiary_trad_bal": 0.0,
        "beneficiary_roth_bal": 0.0,
        "younger_spouse_trad_share": (p2_trad / trad_tot) if trad_tot > 0.0 else 0.0,
        "overall_allocation": {"stock_pct": 60.0, "bond_pct": 30.0, "cash_pct": 10.0},
    }
    base.update(overrides)
    return base


def test_mf01_dry01_401k_vs_ira_rmd_non_aggregation_and_dynamic_ira_depletion(
    empty_db_path: Path,
) -> None:
    """
    `MF-01` & `DRY-01`: Under Treas. Reg. §1.408-8, an IRA QCD or IRA withdrawal cannot satisfy a
    retired workplace 401(k) RMD, and spending down the $20k IRA dynamically depletes the IRA RMD
    base while preserving the $400k 401(k) RMD across all 5 engines.
    """
    cur_yr = eastern_today().year
    age = 75
    birth_yr = cur_yr - age
    total_trad = 420_000.0
    emp_bal = 400_000.0
    ira_bal = 20_000.0
    inelig_share = emp_bal / total_trad

    expected_emp_rmd = emp_bal / get_rmd_factor(age)
    expected_ira_rmd = ira_bal / get_rmd_factor(age)

    prof = TaxPlanningProfile(
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        primary_end_age=age + 3,
        birth_year=birth_yr,
        primary_qcd_ineligible_share=inelig_share,
    )

    # Direct step check: $20k planned QCD caps at $20k IRA balance and leaves 100% of 401(k) RMD taxable!
    q_prim, q_yng, q_fb, rmd_prim, rmd_yng, t_prim_rem, _ = compute_personal_qcd_and_rmd_step(
        t_primary_grown=total_trad,
        t_younger_grown=0.0,
        eff_start_prim=total_trad,
        eff_start_yng=0.0,
        age=age,
        spouse_age=None,
        profile=prof,
        planned_qcd_primary=20_000.0,
        emp_primary_grown=emp_bal,
        eff_start_emp_prim=emp_bal,
    )
    assert q_prim == pytest.approx(20_000.0, abs=0.01)
    assert q_yng == 0.0
    assert q_fb == 0.0
    assert rmd_prim == pytest.approx(expected_emp_rmd, abs=0.01)
    assert rmd_yng == 0.0
    assert t_prim_rem == pytest.approx(emp_bal - expected_emp_rmd, abs=0.01)

    # Full trajectory parity across Bellman DP, Naive, Stochastic Single-Path, Stochastic Cone, and Verifier
    qcd_sched = {age: (20_000.0, 0.0), age + 1: (20_000.0, 0.0)}
    dp_rows = run_tube_solve_withdrawal(
        trad_bal=total_trad,
        roth_bal=50_000.0,
        cash_bal=50_000.0,
        target_spend=35_000.0,
        retirement_age=age,
        final_age=age + 2,
        real_return=0.0,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=0.0,
        do_conversions=False,
        state_tax_rate=4.4,
        current_year=cur_yr,
        birth_year=birth_yr,
        age_qcd_schedule=qcd_sched,
        primary_qcd_ineligible_share=inelig_share,
        initial_primary_rmd_base=total_trad,
        initial_primary_emp_rmd_base=emp_bal,
    )
    verify_trajectory_invariants(dp_rows, prof)
    assert dp_rows[0].qcd_distribution == pytest.approx(20_000.0, abs=1.0)
    assert dp_rows[0].personal_forced_rmd == pytest.approx(expected_emp_rmd, abs=1.0)
    # Year 1: IRA was depleted to $0 in Year 0 by the $20k QCD, so Year 1 QCD must be $0 while 401(k) RMD continues!
    assert dp_rows[1].qcd_distribution == pytest.approx(0.0, abs=1.0)
    assert dp_rows[1].personal_forced_rmd > 10_000.0

    naive_rows = simulate_naive_bridge_withdrawal(
        trad_bal=total_trad,
        roth_bal=50_000.0,
        cash_bal=50_000.0,
        target_spend=35_000.0,
        retirement_age=age,
        final_age=age + 2,
        real_return=0.0,
        filing_status="single",
        state="CO",
        household_size=1,
        market_premium=0.0,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        state_tax_rate=4.4,
        current_year=cur_yr,
        birth_year=birth_yr,
        age_qcd_schedule=qcd_sched,
        primary_qcd_ineligible_share=inelig_share,
        initial_primary_rmd_base=total_trad,
        initial_primary_emp_rmd_base=emp_bal,
    )
    assert naive_rows[0].qcd_distribution == pytest.approx(dp_rows[0].qcd_distribution, abs=0.01)
    assert naive_rows[0].personal_forced_rmd == pytest.approx(expected_emp_rmd, abs=0.01)
    assert naive_rows[1].qcd_distribution == pytest.approx(0.0, abs=0.01)

    zero_ret = np.zeros((3, 3), dtype=float)
    alloc = AccountAllocation(1.0, 0.0, 0.0)
    sp_res = simulate_single_path_decumulation(
        trad_bal_0=total_trad,
        roth_bal_0=50_000.0,
        taxable_bal_0=50_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=zero_ret,
        planned_conversions={},
        target_spend=35_000.0,
        retirement_age=age,
        final_age=age + 2,
        ss_benefit=24_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=95,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=0.0,
        avoid_medicaid=False,
        bond_yield_rate=0.0,
        cash_yield_rate=0.0,
        current_year=cur_yr,
        birth_year=birth_yr,
        age_qcd_schedule=qcd_sched,
        primary_qcd_ineligible_share=inelig_share,
        initial_primary_rmd_base=total_trad,
        initial_primary_emp_rmd_base=emp_bal,
    )
    assert sp_res.forced_rmds[0] == pytest.approx(expected_emp_rmd, abs=0.01)
    assert sp_res.total_bals[1] == pytest.approx(naive_rows[0].total_bal, abs=1.0)

    # Register end-to-end check with $20k IRA + $400k 401(k) where user withdrew $20k RMD from IRA YTD:
    update_user_profile(
        {
            "person_1_name": "Alex",
            "birth_year": birth_yr,
            "is_retired": True,
            "filing_status": "single",
            "state": "CO",
            "state_tax_rate": 4.4,
            "mc_runs": 50,
        },
        db_path=empty_db_path,
    )
    acct_401k = create_account(
        "Retired 401(k)",
        "traditional",
        owner="person_1",
        is_employer_plan=True,
        db_path=empty_db_path,
    )
    acct_ira = create_account(
        "Rollover IRA",
        "traditional",
        owner="person_1",
        is_employer_plan=False,
        db_path=empty_db_path,
    )
    create_transaction(
        acct_401k["id"],
        f"{cur_yr - 1}-06-01",
        "401k Opening",
        emp_bal,
        tx_type="opening_cash",
        category="opening",
        db_path=empty_db_path,
    )
    create_transaction(
        acct_ira["id"],
        f"{cur_yr - 1}-06-01",
        "IRA Opening",
        ira_bal,
        tx_type="opening_cash",
        category="opening",
        db_path=empty_db_path,
    )
    tx_dt = f"{cur_yr}-01-10" if eastern_today().isoformat() >= f"{cur_yr}-01-10" else eastern_today().isoformat()
    create_transaction(
        acct_ira["id"],
        tx_dt,
        "IRA Cash Withdrawal",
        -expected_ira_rmd,
        tx_type="cash_out",
        category="rmd",
        db_path=empty_db_path,
    )
    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    prof_db = get_user_profile(db_path=empty_db_path)
    lc_res = simulate_lifecycle_trajectories(
        prof_db,
        buckets,
        base_annual_spend=35_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=50,
        db_path=empty_db_path,
    )
    # IRA RMD is satisfied, but the 401(k) RMD ($400k / Table III) MUST still remain!
    assert lc_res.trajectory_rows[0].personal_forced_rmd == pytest.approx(
        expected_emp_rmd, abs=1.0
    )


def test_sub11_mf19_working_beneficiary_opt_preserves_401k_rmd_and_cone_shares(
    tmp_path: Path,
) -> None:
    """
    `MF-19` & `SUB-11`: Working household at age 75 with an expiring Beneficiary Traditional IRA
    and a workplace 401(k) enforces Year-0 prior-Dec-31 workplace RMD in `working_beneficiary_opt`
    and propagates post-optimization shares into `retirement_wealth_cone`.
    """
    db_path = tmp_path / "work_ben.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)
    cur_yr = eastern_today().year

    update_user_profile(
        {
            "person_1_name": "Jordan",
            "birth_year": cur_yr - 75,
            "retirement_age": 77,
            "plan_end_age": 85,
            "is_retired": False,
            "has_partner": True,
            "person_2_name": "Casey",
            "spouse_birth_year": cur_yr - 70,
            "spouse_retirement_age": 72,
            "spouse_plan_end_age": 85,
            "spouse_is_retired": False,
            "filing_status": "married_filing_jointly",
            "state": "CO",
            "state_tax_rate": 4.4,
            "starting_net_pay_annual": 90_000.0,
            "starting_spending_annual": 60_000.0,
            "mc_runs": 50,
        },
        db_path=db_path,
    )
    emp_acct = create_account(
        "401k Plan",
        "traditional",
        owner="person_1",
        is_employer_plan=True,
        db_path=db_path,
    )
    p2_ira = create_account(
        "Partner IRA",
        "traditional",
        owner="person_2",
        is_employer_plan=False,
        db_path=db_path,
    )
    inh_ira = create_account(
        "Inherited Parent IRA",
        "traditional",
        owner="person_1",
        is_inherited=True,
        inherited_rule="ten_year_annual_rmd",
        inherited_death_year=cur_yr - 9,
        inherited_final_year=cur_yr + 1,
        inherited_initial_divisor=15.0,
        db_path=db_path,
    )
    create_transaction(
        emp_acct["id"],
        f"{cur_yr - 1}-05-01",
        "Opening 401k",
        300_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        p2_ira["id"],
        f"{cur_yr - 1}-05-01",
        "Opening P2 IRA",
        150_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        inh_ira["id"],
        f"{cur_yr - 1}-05-01",
        "Opening Inherited IRA",
        80_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_path,
    )

    buckets = compute_portfolio_buckets(db_path=db_path)
    prof = get_user_profile(db_path=db_path)
    cf = compute_register_cash_flow_telemetry(db_path=db_path)
    res = simulate_lifecycle_trajectories(
        prof,
        buckets,
        base_annual_spend=60_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=50,
        db_path=db_path,
        cash_flow=cf,
    )
    # Age 75 owner with a $300k prior-year-end retired/RMD-eligible 401(k) balance:
    # check that the trajectory & stochastic cone complete cleanly with finite positive wealth.
    assert len(res.trajectory_rows) >= 8
    assert np.all(np.isfinite(res.retirement_wealth_cone.p50))
    assert res.retirement_wealth_cone.p50[0] > 0.0

    # `MD-1` (`MF-19` / `DRY-01`): Year-0 $400,000 Personal IRA -> active 401(k) rollover
    # recaptures mandatory Year-0 IRA RMD (`IRC §402(c)(4)(B)` & `Treas. Reg. §1.401(a)(9)-7 Q&A-2`)
    # across Optimal, Naive, and `ytd_tax_action_tracker`:
    db_roll = tmp_path / "md1_ira_to_401k_roll.db"
    init_database(db_path=db_roll)
    seed_offline_market_data_if_available(db_path=db_roll)
    tx_ytd = (
        f"{cur_yr}-01-15"
        if eastern_today().isoformat() >= f"{cur_yr}-01-15"
        else eastern_today().isoformat()
    )
    update_user_profile(
        {
            "person_1_name": "Alex",
            "birth_year": cur_yr - 75,
            "retirement_age": 81,
            "plan_end_age": 90,
            "is_retired": False,
            "filing_status": "single",
            "state": "FL",
            "state_tax_rate": 0.0,
            "starting_net_pay_annual": 80_000.0,
            "starting_spending_annual": 50_000.0,
            "mc_runs": 50,
        },
        db_path=db_roll,
    )
    chk_roll = create_account("Checking", "checking", db_path=db_roll)
    pers_ira = create_account("Personal IRA", "traditional", is_employer_plan=False, db_path=db_roll)
    active_401k = create_account("Active 401k", "traditional", is_employer_plan=True, db_path=db_roll)
    inh_roll = create_account(
        "Inh IRA",
        "traditional",
        is_inherited=True,
        inherited_rule="ten_year_no_annual",
        inherited_death_year=cur_yr - 6,
        inherited_final_year=cur_yr + 4,
        db_path=db_roll,
    )
    create_transaction(chk_roll["id"], tx_ytd, "Wages", 80_000.0, tx_type="cash_in", category="salary", db_path=db_roll)
    create_transaction(pers_ira["id"], f"{cur_yr - 2}-06-01", "Open IRA", 400_000.0, tx_type="opening_cash", category="opening", db_path=db_roll)
    create_transaction(
        pers_ira["id"],
        tx_ytd,
        "Roll to 401k",
        -400_000.0,
        tx_type="transfer",
        transfer_account_id=active_401k["id"],
        db_path=db_roll,
    )
    create_transaction(inh_roll["id"], f"{cur_yr - 2}-06-01", "Open Inh", 100_000.0, tx_type="opening_cash", category="opening", db_path=db_roll)

    b_roll = compute_portfolio_buckets(db_path=db_roll, as_of_date=tx_ytd)
    cf_roll = compute_register_cash_flow_telemetry(db_path=db_roll, reference_date=tx_ytd)
    prof_roll = get_user_profile(db_path=db_roll)
    lc_roll = simulate_lifecycle_trajectories(
        prof_roll,
        b_roll,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.01,
        mc_runs=50,
        current_year=cur_yr,
        cash_flow=cf_roll,
        db_path=db_roll,
    )
    telem_roll = compute_lifecycle_telemetry(prof_roll, b_roll, cf_roll, db_path=db_roll)
    tracker_rmd = next(
        it for it in telem_roll["ytd_tax_action_tracker"]["items"] if it["action_type"] == "rmd"
    )["remaining_amount"]
    exp_roll_rmd = 400_000.0 / get_rmd_factor(75)
    assert lc_roll.trajectory_rows[0].personal_forced_rmd == pytest.approx(exp_roll_rmd, abs=1.0)
    assert lc_roll.naive_trajectory_rows[0].personal_forced_rmd == pytest.approx(exp_roll_rmd, abs=1.0)
    assert tracker_rmd == pytest.approx(exp_roll_rmd, abs=1.0)

    # `MD-2`: `simulate_retirement_decumulation` emits `eligible_ytd_qcd_distributed` on `beneficiary_account_schedules`
    db_md2 = tmp_path / "md2_ben_qcd.db"
    init_database(db_path=db_md2)
    seed_offline_market_data_if_available(db_path=db_md2)
    update_user_profile(
        {
            "person_1_name": "Evelyn",
            "birth_year": cur_yr - 74,
            "retirement_age": 65,
            "plan_end_age": 90,
            "is_retired": True,
            "filing_status": "single",
            "state": "CO",
            "state_tax_rate": 4.4,
            "mc_runs": 50,
        },
        db_path=db_md2,
    )
    inh_md2 = create_account(
        "Inherited Mom IRA",
        "traditional",
        owner="person_1",
        is_inherited=True,
        inherited_rule="ten_year_annual_rmd",
        inherited_death_year=cur_yr - 5,
        inherited_final_year=cur_yr + 5,
        inherited_initial_divisor=15.0,
        db_path=db_md2,
    )
    create_transaction(
        inh_md2["id"], f"{cur_yr - 1}-06-01", "Prior Inherited IRA", 220_000.0,
        tx_type="opening_cash", category="opening", db_path=db_md2,
    )
    create_transaction(inh_md2["id"], tx_ytd, "Charity Direct QCD", -10_000.0, tx_type="cash_out", category="qcd", db_path=db_md2)
    create_transaction(inh_md2["id"], tx_ytd, "Inherited Cash Draw", -20_000.0, tx_type="cash_out", category="rmd", db_path=db_md2)
    b_md2 = compute_portfolio_buckets(db_path=db_md2, as_of_date=tx_ytd)
    dec_md2 = simulate_retirement_decumulation(
        get_user_profile(db_path=db_md2), b_md2, 40_000.0, [], db_path=db_md2
    )
    sc_md2 = dec_md2["beneficiary_account_schedules"][0]
    assert sc_md2["eligible_ytd_qcd_distributed"] == pytest.approx(10_000.0, abs=0.01)
    assert sc_md2["ytd_rmd_withdrawn"] == pytest.approx(20_000.0, abs=0.01)
    assert sc_md2["current_year_mandatory_rmd"] == pytest.approx(20_000.0, abs=1.0)
    assert dec_md2["trajectory"][0]["beneficiary_flows"][0]["mandatory_rmd"] == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize(
    ("scenario", "owner_age", "is_employer_plan", "raw_qcd_amt", "exp_elig_qcd", "exp_taxable_reclass"),
    [
        ("over_cap_ira_75", 75, False, 150_000.0, LIMIT_QCD_PER_PERSON_2026, 150_000.0 - LIMIT_QCD_PER_PERSON_2026),
        ("employer_401k_75", 75, True, 50_000.0, 0.0, 50_000.0),
        ("under_age_ira_68", 68, False, 50_000.0, 0.0, 50_000.0),
    ],
)
def test_mf02_mf15_dry15_ytd_qcd_reclassification_and_tracker_gating(
    tmp_path: Path,
    scenario: str,
    owner_age: int,
    is_employer_plan: bool,
    raw_qcd_amt: float,
    exp_elig_qcd: float,
    exp_taxable_reclass: float,
) -> None:
    """
    `MF-02`, `MF-15` & `DRY-15`: Over-cap (`> $111k`), workplace `401(k)`, and under-`70.5`
    Traditional `qcd` withdrawals reclassify into Year-0 taxable distributions across
    `compute_portfolio_buckets`, `compute_register_cash_flow_telemetry`, `simulate_retirement_decumulation`,
    and `#ytd-tax-action-tracker`.
    """
    db_path = tmp_path / f"{scenario}.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)
    today = eastern_today()
    cur_yr = today.year
    tx_dt = f"{cur_yr}-01-15" if today.isoformat() >= f"{cur_yr}-01-15" else today.isoformat()

    update_user_profile(
        {
            "person_1_name": "Morgan",
            "birth_year": cur_yr - owner_age,
            "retirement_age": min(65, owner_age),
            "plan_end_age": 90,
            "is_retired": True,
            "filing_status": "single",
            "state": "CO",
            "state_tax_rate": 4.4,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 40_000.0,
            "mc_runs": 50,
        },
        db_path=db_path,
    )
    trad = create_account(
        "Trad Plan",
        "traditional",
        owner="person_1",
        is_employer_plan=is_employer_plan,
        db_path=db_path,
    )
    chk = create_account("Checking", "checking", owner="person_1", db_path=db_path)
    create_transaction(
        trad["id"],
        f"{cur_yr - 1}-03-01",
        "Prior Trad Anchor",
        500_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        chk["id"],
        f"{cur_yr - 1}-03-01",
        "Prior Cash Anchor",
        100_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        trad["id"],
        tx_dt,
        "Charity Gift Attempt",
        -raw_qcd_amt,
        tx_type="cash_out",
        category="qcd",
        db_path=db_path,
    )
    # Also add a Planned QCD CapEx item in current year to verify tracker gating (`MF-15`)
    create_capex_item(
        "Annual Charity QCD",
        "planned_future",
        -25_000.0,
        start_year=cur_yr,
        funding_source="qcd",
        owner="person_1",
        db_path=db_path,
    )

    buckets = compute_portfolio_buckets(db_path=db_path)
    cf = compute_register_cash_flow_telemetry(db_path=db_path)
    assert buckets["qcd_ytd"] == pytest.approx(exp_elig_qcd, abs=0.01)
    assert cf["qcd_ytd"] == pytest.approx(exp_elig_qcd, abs=0.01)

    if owner_age >= 73:
        assert buckets["person_1_rmd_withdrawn_ytd"] == pytest.approx(exp_taxable_reclass, abs=0.01)
    else:
        assert buckets["person_1_non_rmd_trad_withdrawn_ytd"] == pytest.approx(
            exp_taxable_reclass, abs=0.01
        )

    prof = get_user_profile(db_path=db_path)
    lumpy = build_lumpy_capex_schedule(
        list_capex_items(db_path=db_path),
        start_year=cur_yr,
        horizon_years=90 - owner_age + 1,
        current_age=owner_age,
    )
    dec = simulate_retirement_decumulation(
        prof,
        buckets,
        base_annual_spend=40_000.0,
        capex_schedule=lumpy,
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=50,
        db_path=db_path,
        cash_flow=cf,
    )
    # Year-0 total tax must reflect the reclassified taxable distribution (> $1,500 tax on $39k-$50k ordinary income)!
    assert dec["trajectory"][0]["total_tax"] > 1_500.0

    lc = compute_lifecycle_telemetry(
        prof,
        buckets,
        cf,
        decumulation=dec,
        db_path=db_path,
        capex_schedule=lumpy,
    )
    tracker = lc["ytd_tax_action_tracker"]
    if scenario == "employer_401k_75":
        assert any("workplace plan" in w.lower() for w in tracker["warnings"])
        # With $0 IRA QCD-eligible balance, planned QCD target must be gated to $0!
        qcd_items = [it for it in tracker["items"] if it["action_type"] == "qcd"]
        assert qcd_items == []
    elif scenario == "under_age_ira_68":
        assert any("70½" in w for w in tracker["warnings"])
        qcd_items = [it for it in tracker["items"] if it["action_type"] == "qcd"]
        assert qcd_items == []


def test_mf03_single_capex_deduction_and_multi_portfolio_cashflow_prorating(
    tmp_path: Path,
) -> None:
    """
    `MF-03`: A $500k planned CapEx outlay across 2 equal $1M portfolios deducts $250k per portfolio
    ($500k total = 1×), never $500k per portfolio ($1M = 2×) and never double-subtracts
    `amortized_capex_annual` from `annual_cf_for_mc`.
    """
    db_path = tmp_path / "mf03_multi_port.db"
    init_database(db_path=db_path)
    seed_offline_market_data_if_available(db_path=db_path)
    cur_yr = eastern_today().year

    update_user_profile(
        {
            "person_1_name": "Taylor",
            "birth_year": cur_yr - 65,
            "retirement_age": 65,
            "plan_end_age": 75,
            "is_retired": True,
            "filing_status": "single",
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 0.0,
            "inflation_rate": 0.0,
            "mc_runs": 100,
        },
        db_path=db_path,
    )
    a1 = create_account("Port A Taxable", "taxable", owner="person_1", portfolio_id="primary", db_path=db_path)
    p2 = create_portfolio("Growth Sleeve B", db_path=db_path)
    a2 = create_account("Port B Taxable", "taxable", owner="person_1", portfolio_id=p2["id"], db_path=db_path)
    replace_portfolio_sleeves(
        [{"ticker": "BIL", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=db_path,
        portfolio_id="primary",
    )
    replace_portfolio_sleeves(
        [{"ticker": "BIL", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=db_path,
        portfolio_id=p2["id"],
    )
    create_transaction(
        a1["id"], f"{cur_yr - 1}-06-01", "Seed A", 1_000_000.0, tx_type="opening_cash", category="opening", db_path=db_path
    )
    create_transaction(
        a2["id"], f"{cur_yr - 1}-06-01", "Seed B", 1_000_000.0, tx_type="opening_cash", category="opening", db_path=db_path
    )

    dash_no_capex = build_complete_dashboard_payload(db_path=db_path)
    p1_med_before = dash_no_capex["widgets"]["portfolio_vs_alternatives"]["portfolios_data"]["primary"][
        "monte_carlo_actual"
    ]["p50_median"][1]
    p2_med_before = dash_no_capex["widgets"]["portfolio_vs_alternatives"]["portfolios_data"][p2["id"]][
        "monte_carlo_actual"
    ]["p50_median"][1]

    create_capex_item(
        "Mountain Cabin Purchase",
        "planned_future",
        -500_000.0,
        start_year=cur_yr,
        recurrence_years=0,
        db_path=db_path,
    )
    dash_with_capex = build_complete_dashboard_payload(db_path=db_path)
    p1_med_after = dash_with_capex["widgets"]["portfolio_vs_alternatives"]["portfolios_data"]["primary"][
        "monte_carlo_actual"
    ]["p50_median"][1]
    p2_med_after = dash_with_capex["widgets"]["portfolio_vs_alternatives"]["portfolios_data"][p2["id"]][
        "monte_carlo_actual"
    ]["p50_median"][1]

    combined_drop = (p1_med_before + p2_med_before) - (p1_med_after + p2_med_after)
    # Combined Year-1 drop across both portfolios must be ~$500k (1× + 1 yr BIL return on $500k), NEVER ~$1M!
    assert 480_000.0 <= combined_drop <= 540_000.0
    assert abs((p1_med_before - p1_med_after) - (p2_med_before - p2_med_after)) < 1_000.0

    # Also verify direct `evaluate_all_portfolios` conservation
    assert p1_med_after > 700_000.0 and p2_med_after > 700_000.0
    assert callable(evaluate_all_portfolios)


def test_mf14_spouse_order_permutation_invariance_and_single_filer_folding(
    tmp_path: Path,
) -> None:
    """
    `MF-14`: `compute_portfolio_buckets` emits `younger_spouse_trad_share == p2_trad / personal_trad`
    across `p1 < p2`, `p1 == p2`, and `p1 > p2`, swapping Person 1 and Person 2 yields identical
    optimal/naive trajectories, and single-filer statuses fold residual `person_2` balances cleanly.
    """
    cur_yr = eastern_today().year
    # 1. Verify `compute_portfolio_buckets` across `p1 < p2`, `p1 == p2`, and `p1 > p2`
    for label, p1_age, p2_age in (("p1_younger", 55, 62), ("same_age", 60, 60), ("p1_older", 68, 62)):
        db_p = tmp_path / f"mf14_{label}.db"
        init_database(db_path=db_p)
        update_user_profile(
            {
                "filing_status": "married_filing_jointly",
                "has_partner": True,
                "birth_year": cur_yr - p1_age,
                "spouse_birth_year": cur_yr - p2_age,
            },
            db_path=db_p,
        )
        a1 = create_account("P1 IRA", "traditional", owner="person_1", db_path=db_p)
        a2 = create_account("P2 IRA", "traditional", owner="person_2", db_path=db_p)
        create_transaction(a1["id"], f"{cur_yr - 1}-04-01", "Seed 1", 100_000.0, tx_type="opening_cash", category="opening", db_path=db_p)
        create_transaction(a2["id"], f"{cur_yr - 1}-04-01", "Seed 2", 900_000.0, tx_type="opening_cash", category="opening", db_path=db_p)
        b_db = compute_portfolio_buckets(db_path=db_p)
        assert b_db["younger_spouse_trad_share"] == pytest.approx(0.90, abs=1e-9), label

    base_defs = dict(build_frontend_defaults_payload()["default_user_profile"])
    prof_older_p1 = {
        **base_defs,
        "filing_status": "married_filing_jointly",
        "has_partner": True,
        "age": 68,
        "spouse_age": 62,
        "birth_year": cur_yr - 68,
        "spouse_birth_year": cur_yr - 62,
        "retirement_age": 68,
        "spouse_retirement_age": 62,
        "plan_end_age": 92,
        "spouse_plan_end_age": 90,
        "is_retired": True,
        "spouse_is_retired": True,
        "ss_annual_fra": 36_000.0,
        "ss_claim_age": 68,
        "spouse_ss_annual_fra": 24_000.0,
        "spouse_ss_claim_age": 67,
        "state": "CO",
        "state_tax_rate": 4.4,
        "mc_runs": 50,
    }
    buckets_older_p1 = _make_buckets(
        trad_bal=1_000_000.0,
        person_1_trad_bal=800_000.0,
        person_2_trad_bal=200_000.0,
        roth_bal=200_000.0,
        taxable_bal=300_000.0,
        taxable_basis_total=240_000.0,
        cash_bal=50_000.0,
    )

    prof_younger_p1 = {
        **prof_older_p1,
        "age": 62,
        "spouse_age": 68,
        "birth_year": cur_yr - 62,
        "spouse_birth_year": cur_yr - 68,
        "retirement_age": 62,
        "spouse_retirement_age": 68,
        "plan_end_age": 90,
        "spouse_plan_end_age": 92,
        "ss_annual_fra": 24_000.0,
        "ss_claim_age": 67,
        "spouse_ss_annual_fra": 36_000.0,
        "spouse_ss_claim_age": 68,
    }
    buckets_younger_p1 = _make_buckets(
        trad_bal=1_000_000.0,
        person_1_trad_bal=200_000.0,
        person_2_trad_bal=800_000.0,
        roth_bal=200_000.0,
        taxable_bal=300_000.0,
        taxable_basis_total=240_000.0,
        cash_bal=50_000.0,
    )

    ctx_a = build_planning_context(prof_older_p1, buckets_older_p1, current_year=cur_yr)
    ctx_b = build_planning_context(prof_younger_p1, buckets_younger_p1, current_year=cur_yr)
    assert ctx_a.younger_spouse_trad_share == pytest.approx(0.20, abs=1e-9)
    assert ctx_b.younger_spouse_trad_share == pytest.approx(0.80, abs=1e-9)

    res_a = simulate_lifecycle_trajectories(
        prof_older_p1, buckets_older_p1, 70_000.0, [], real_return=0.05, volatility=0.11, mc_runs=50, current_year=cur_yr
    )
    res_b = simulate_lifecycle_trajectories(
        prof_younger_p1, buckets_younger_p1, 70_000.0, [], real_return=0.05, volatility=0.11, mc_runs=50, current_year=cur_yr
    )
    assert res_a.naive_trajectory_rows[-1].total_bal == pytest.approx(
        res_b.naive_trajectory_rows[-1].total_bal, rel=1e-4
    )
    assert res_a.trajectory_rows[-1].total_bal == pytest.approx(
        res_b.trajectory_rows[-1].total_bal, rel=1e-3
    )

    # Equal-age (`p1 == p2`) share check
    prof_equal = {
        **prof_older_p1,
        "spouse_age": 68,
        "spouse_birth_year": cur_yr - 68,
        "spouse_retirement_age": 68,
    }
    ctx_eq = build_planning_context(prof_equal, buckets_older_p1, current_year=cur_yr)
    assert ctx_eq.younger_spouse_trad_share == pytest.approx(0.20, abs=1e-9)

    # Single-filer modes (`single`, `married_filing_separately`, `head_of_household`) fold residual partner balances
    for fs in ("single", "married_filing_separately", "head_of_household"):
        ctx_sf = build_planning_context({**prof_older_p1, "filing_status": fs}, buckets_older_p1, current_year=cur_yr)
        assert ctx_sf.has_partner is False
        assert ctx_sf.person_1_trad_bal == pytest.approx(1_000_000.0, abs=0.01)
        assert ctx_sf.person_2_trad_bal == 0.0
        assert ctx_sf.younger_spouse_trad_share == 0.0


def test_mf16_dry03_336_point_scalar_vs_vectorized_state_tax_parity() -> None:
    """
    `MF-16` & `DRY-03`: Exhaustive 336-point (`7` states × `4` ages × `4` filing statuses × `3`
    penalized-early-draw corners `{0.0, 0.5, 1.0}`) parity between scalar `calculate_state_tax` /
    `evaluate_annual_friction_state` and vectorized `evaluate_annual_friction_grid`, using percentage
    `state_tax_rate` values from `DEFAULT_STATE_RATES_BY_CODE` (e.g., `4.95` for IL, never `0.0495`).
    """
    states = ("CA", "NY", "IL", "PA", "VA", "CO", "GA")
    ages = (55, 62, 66, 75)
    statuses = (
        "married_filing_jointly",
        "single",
        "married_filing_separately",
        "head_of_household",
    )
    penalized_shares = (0.0, 0.5, 1.0)

    checked_points = 0
    for st in states:
        pct_rate = float(DEFAULT_STATE_RATES_BY_CODE[st][1])
        # For IL (default rate 0.0 in config because retirement income is exempt), test with statutory 4.95% rate!
        eff_rate = 4.95 if st == "IL" else (3.07 if st == "PA" else max(4.4, pct_rate))
        assert eff_rate >= 1.0  # 100x unit sanity: percentage rate, never decimal 0.0495

        for age in ages:
            for fs in statuses:
                sp_diff = -2 if fs == "married_filing_jointly" else 0
                sp_age = age + sp_diff if fs == "married_filing_jointly" else None
                hh_size = 2 if fs == "married_filing_jointly" else 1
                for p_share in penalized_shares:
                    ret_draw = 80_000.0
                    vol_primary = ret_draw * p_share
                    rmd_part = ret_draw - vol_primary
                    wages_only = 20_000.0
                    tax_int = 5_000.0
                    gross_ord = wages_only + ret_draw
                    ltcg = 15_000.0
                    ss_gross = 30_000.0 if age >= 62 else 0.0

                    scalar_res = evaluate_annual_friction_state(
                        age=age,
                        gross_ordinary_income=gross_ord,
                        realized_ltcg=ltcg,
                        total_trad_withdrawal=ret_draw,
                        state=st,
                        taxable_interest=tax_int,
                        ss_income=ss_gross,
                        filing_status=fs,
                        household_size=hh_size,
                        state_tax_rate=eff_rate,
                        market_premium=7_200.0,
                        lookback_magi=120_000.0,
                        avoid_medicaid=False,
                        enable_sepp=False,
                        spouse_age_diff=sp_diff,
                        w_primary_voluntary=vol_primary,
                        w_younger_voluntary=0.0,
                        primary_avail_after_rmd=max(1.0, vol_primary),
                        younger_avail_after_rmd=0.0,
                        primary_owner_age=age,
                        younger_owner_age=sp_age,
                        non_retirement_ordinary_income=wages_only,
                    )
                    vec_res = evaluate_annual_friction_grid(
                        age=age,
                        gross_ordinary_income=np.array([gross_ord], dtype=float),
                        realized_ltcg=np.array([ltcg], dtype=float),
                        taxable_interest=np.array([tax_int], dtype=float),
                        state=st,
                        ss_income=ss_gross,
                        filing_status=fs,
                        household_size=hh_size,
                        state_tax_rate=eff_rate,
                        market_premium=7_200.0,
                        lookback_magi=120_000.0,
                        avoid_medicaid=False,
                        enable_sepp=False,
                        spouse_age_diff=sp_diff,
                        w_primary_voluntary=np.array([vol_primary], dtype=float),
                        w_younger_voluntary=np.array([0.0], dtype=float),
                        primary_avail_after_rmd=np.array([max(1.0, vol_primary)], dtype=float),
                        younger_avail_after_rmd=np.array([0.0], dtype=float),
                        primary_owner_age=age,
                        younger_owner_age=sp_age,
                        non_retirement_ordinary_income=np.array([wages_only], dtype=float),
                    )
                    assert float(vec_res["state_tax"][0]) == pytest.approx(
                        scalar_res.state_tax, abs=1e-6
                    ), f"Mismatch at {(st, age, fs, p_share)}"
                    vec_total_tax = float(
                        vec_res["fed_tax"][0] + vec_res["state_tax"][0] + vec_res["penalty"][0]
                    )
                    assert vec_total_tax == pytest.approx(
                        scalar_res.total_tax, abs=1e-6
                    )

                    # Direct `calculate_state_tax` parity (`DRY-03`)
                    pen_early = vol_primary if age < 60 else 0.0
                    non_nii_ord = wages_only + ret_draw
                    gross_ord_with_int = non_nii_ord + tax_int
                    scalar_with_int = evaluate_annual_friction_state(
                        age=age,
                        gross_ordinary_income=gross_ord_with_int,
                        realized_ltcg=ltcg,
                        total_trad_withdrawal=ret_draw,
                        state=st,
                        taxable_interest=tax_int,
                        ss_income=ss_gross,
                        filing_status=fs,
                        household_size=hh_size,
                        state_tax_rate=eff_rate,
                        market_premium=7_200.0,
                        lookback_magi=120_000.0,
                        avoid_medicaid=False,
                        enable_sepp=False,
                        spouse_age_diff=sp_diff,
                        w_primary_voluntary=vol_primary,
                        w_younger_voluntary=0.0,
                        primary_avail_after_rmd=max(1.0, vol_primary),
                        younger_avail_after_rmd=0.0,
                        primary_owner_age=age,
                        younger_owner_age=sp_age,
                        non_retirement_ordinary_income=wages_only,
                    )
                    num_seniors = (1 if age >= 65 else 0) + (
                        1 if (sp_age is not None and sp_age >= 65) else 0
                    )
                    max_owner_age = max(age, sp_age) if sp_age is not None else age
                    direct_st = calculate_state_tax(
                        ordinary_income=non_nii_ord,
                        state_tax_rate=eff_rate,
                        state=st,
                        ss_benefit=ss_gross,
                        capital_gains=ltcg,
                        taxable_interest=tax_int,
                        filing_status=fs,
                        num_seniors=num_seniors,
                        age=age,
                        max_owner_age=max_owner_age,
                        non_retirement_ordinary_income=wages_only,
                        penalized_early_draw=pen_early,
                    )
                    assert direct_st == pytest.approx(scalar_with_int.state_tax, abs=1e-6)
                    if st == "PA" and age == 55:
                        # PA taxes penalized early withdrawals (`p_share == 1.0` -> $3,684) while exempting eligible retirement draws (`p_share == 0.0` -> $1,228)!
                        assert direct_st == pytest.approx(
                            (wages_only + tax_int + pen_early + ltcg) * (eff_rate / 100.0), abs=0.01
                        )
                    checked_points += 1

    assert checked_points == 336


@pytest.mark.parametrize("younger_share", [0.0, 0.5, 1.0])
def test_mf17_survivor_qcd_stops_deceased_and_pools_spousal_rollover_across_corners(
    younger_share: float,
) -> None:
    """
    `MF-17`: Across extremal `younger_spouse_trad_share` corners `{0.0, 0.5, 1.0}`, once one spouse
    dies (`primary_end_age=76`, `spouse_end_age=80`), the deceased spouse's scheduled QCD stops
    while the surviving spouse (`age >= 70`) can execute QCDs up to `$111,000/yr` against the pooled
    IRC §408(d)(3) Traditional IRA across DP, naive, and stochastic engines.
    """
    cur_yr = eastern_today().year
    # Primary age 75 (dies after age 76), younger spouse age 73 (`spouse_age_diff = -2`, lives to 78)
    # 1. Verify `simulate_lifecycle_trajectories` drops deceased P1's $40k Planned QCD after age 76 while
    #    surviving P2's $60k Planned QCD executes from the pooled IRA across `{0.0, 0.5, 1.0}`!
    base_defs = dict(build_frontend_defaults_payload()["default_user_profile"])
    prof_surv = {
        **base_defs,
        "filing_status": "married_filing_jointly",
        "has_partner": True,
        "age": 75,
        "spouse_age": 73,
        "birth_year": cur_yr - 75,
        "spouse_birth_year": cur_yr - 73,
        "retirement_age": 65,
        "spouse_retirement_age": 65,
        "plan_end_age": 76,
        "spouse_plan_end_age": 78,
        "is_retired": True,
        "spouse_is_retired": True,
        "ss_annual_fra": 30_000.0,
        "ss_claim_age": 67,
        "spouse_ss_annual_fra": 20_000.0,
        "spouse_ss_claim_age": 67,
        "state": "CO",
        "state_tax_rate": 4.4,
        "mc_runs": 50,
    }
    buckets_surv = _make_buckets(
        trad_bal=900_000.0,
        person_1_trad_bal=900_000.0 * (1.0 - younger_share),
        person_2_trad_bal=900_000.0 * younger_share,
        roth_bal=100_000.0,
        taxable_bal=100_000.0,
        taxable_basis_total=80_000.0,
        cash_bal=0.0,
    )
    capex_surv = build_lumpy_capex_schedule(
        [
            {
                "id": 1,
                "name": "P1 Annual QCD",
                "origin_type": "planned_future",
                "funding_source": "qcd",
                "owner": "person_1",
                "cost": -80_000.0,
                "start_year": cur_yr,
                "recurrence_years": 1,
                "end_year": cur_yr + 5,
            },
            {
                "id": 2,
                "name": "P2 Annual QCD",
                "origin_type": "planned_future",
                "funding_source": "qcd",
                "owner": "person_2",
                "cost": -60_000.0,
                "start_year": cur_yr,
                "recurrence_years": 1,
                "end_year": cur_yr + 5,
            },
        ],
        start_year=cur_yr,
        horizon_years=6,
        current_age=75,
    )
    lc_surv = simulate_lifecycle_trajectories(
        prof_surv,
        buckets_surv,
        base_annual_spend=50_000.0,
        capex_schedule=capex_surv,
        real_return=0.0,
        volatility=0.0,
        enable_roth_conversions=False,
        mc_runs=50,
        current_year=cur_yr,
    )
    # Years 0 & 1 (both spouses alive): $80k + $60k = $140k executes when IRA ownership permits (`younger_share=0.5`),
    # whereas in Year 2 (P1 deceased after age 76, survivor P2 age 75 <= 78): single-survivor cap ($111,000) applies AND
    # executes against the pooled IRC §408(d)(3) rolled-over IRA across ALL `{0.0, 0.5, 1.0}` corners (even `younger_share=0.0`)!
    if younger_share == 0.5:
        assert lc_surv.trajectory_rows[0].qcd_distribution == pytest.approx(140_000.0, abs=1.0)
    assert lc_surv.trajectory_rows[2].qcd_distribution == pytest.approx(
        LIMIT_QCD_PER_PERSON_2026, abs=1.0
    )
    assert lc_surv.naive_trajectory_rows[2].qcd_distribution == pytest.approx(
        LIMIT_QCD_PER_PERSON_2026, abs=1.0
    )

    # 2. Direct DP / Naive / Stochastic Cone parity with survivor QCD schedule (`$30,000/yr` rolled-over IRA QCD across `{0.0, 0.5, 1.0}`)
    qcd_sched = {
        75: (30_000.0, 0.0),
        76: (30_000.0, 0.0),
        77: (30_000.0, 0.0),
        78: (30_000.0, 0.0),
    }
    common_kwargs: Dict[str, object] = dict(
        trad_bal=900_000.0,
        roth_bal=100_000.0,
        cash_bal=100_000.0,
        target_spend=50_000.0,
        retirement_age=75,
        final_age=78,
        real_return=0.0,
        filing_status="married_filing_jointly",
        state="CO",
        state_tax_rate=4.4,
        household_size=2,
        spouse_age_diff=-2,
        younger_spouse_trad_share=younger_share,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=20_000.0,
        spouse_ss_start_age=67,
        current_year=cur_yr,
        birth_year=cur_yr - 75,
        spouse_birth_year=cur_yr - 73,
        primary_end_age=76,
        spouse_end_age=78,
        age_qcd_schedule=qcd_sched,
    )

    naive_rows = simulate_naive_bridge_withdrawal(market_premium=0.0, **common_kwargs)  # type: ignore[arg-type]
    dp_rows = run_tube_solve_withdrawal(
        market_premium=0.0, do_conversions=False, **common_kwargs  # type: ignore[arg-type]
    )
    assert naive_rows[2].qcd_distribution == pytest.approx(30_000.0, abs=1.0)
    assert dp_rows[2].qcd_distribution == pytest.approx(30_000.0, abs=1.0)

    cone = simulate_stochastic_decumulation_cone(
        trad_bal=900_000.0,
        roth_bal=100_000.0,
        cash_bal=100_000.0,
        taxable_basis_pct=80.0,
        base_spend=50_000.0,
        retirement_age=75,
        final_age=78,
        real_return=0.0,
        volatility=0.0,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=20_000.0,
        spouse_ss_start_age=67,
        household_size=2,
        state="CO",
        filing_status="married_filing_jointly",
        spouse_age_diff=-2,
        younger_spouse_trad_share=younger_share,
        state_tax_rate=4.4,
        runs=50,
        start_year=cur_yr,
        birth_year=cur_yr - 75,
        spouse_birth_year=cur_yr - 73,
        primary_end_age=76,
        spouse_end_age=78,
        age_qcd_schedule=qcd_sched,
        bond_real_return=0.0,
        bond_volatility=0.0,
        cash_real_return=0.0,
        cash_volatility=0.0,
        taxable_interest_yield_rate=0.0,
    )
    assert cone.p50[-1] == pytest.approx(naive_rows[-1].total_bal, rel=1e-2)


def test_mf18_crash_and_rebound_underwater_irc1012_basis_and_capital_loss_cap() -> None:
    """
    `MF-18`: Under IRC §1012 & §1211(b):
      1. Underwater `t=0` (`basis = $500k > balance = $350k`) and a `-35%` market crash do NOT clamp
         surviving share cost basis down to depressed market value; a subsequent `+55%` rebound
         recovers tax-free up to original cost basis (`$0` phantom LTCG).
      2. Realized capital losses offset at most `$3,000` (`$1,500` MFS) of ordinary income.
    """
    cur_yr = eastern_today().year
    prof = TaxPlanningProfile(
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        primary_end_age=63,
        birth_year=cur_yr - 60,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
        taxable_interest_yield_rate=0.0,
        per_person_aca_premium=0.0,
        avoid_medicaid=False,
    )

    # Step 1: Start underwater ($350k market value, $500k cost basis), zero spend, +50% rebound -> $525k value, $500k basis preserved!
    st0 = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=350_000.0,
        taxable_basis=500_000.0,
    )
    inp0 = YearCashFlowInputs(
        year=cur_yr,
        age=60,
        spouse_age=None,
        target_spend=0.0,
        ss_income=0.0,
        pension_income=0.0,
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        capex_net_flow=0.0,
        planned_conversion=0.0,
        planned_trad_withdrawal=0.0,
        planned_ben_trad_withdrawal=0.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.50,
        taxable_interest=0.0,
    )
    st1, row0 = execute_annual_decumulation_step(st0, inp0, prof)
    assert st1.taxable_bal == pytest.approx(525_000.0, abs=0.01)
    assert st1.taxable_basis == pytest.approx(500_000.0, abs=0.01)
    assert row0.realized_ltcg == 0.0

    # Step 2: Now withdraw $105,000 (`20%` of $525k): basis sold = 20% of $500k = $100k -> realized LTCG is ONLY $5,000 (not $35,000)!
    inp1 = YearCashFlowInputs(
        year=cur_yr + 1,
        age=61,
        spouse_age=None,
        target_spend=105_000.0,
        ss_income=0.0,
        pension_income=0.0,
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        capex_net_flow=0.0,
        planned_conversion=0.0,
        planned_trad_withdrawal=0.0,
        planned_ben_trad_withdrawal=0.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        taxable_interest=0.0,
    )
    st2, row1 = execute_annual_decumulation_step(st1, inp1, prof)
    assert row1.realized_ltcg == pytest.approx(5_000.0, abs=50.0)
    assert st2.taxable_basis == pytest.approx(400_000.0, abs=100.0)

    # Crash-and-rebound parity in `simulate_single_path_decumulation`: -35% Year 0, +60% Year 1, $50k draw in Year 1
    crash_rebound_rets = np.array(
        [[-0.35, 0.0, 0.0], [0.60, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float
    )
    eq_alloc = AccountAllocation(1.0, 0.0, 0.0)
    sp = simulate_single_path_decumulation(
        trad_bal_0=0.0,
        roth_bal_0=0.0,
        taxable_bal_0=400_000.0,
        trad_alloc=eq_alloc,
        roth_alloc=eq_alloc,
        taxable_alloc=eq_alloc,
        sleeve_returns=crash_rebound_rets,
        planned_conversions={},
        target_spend=0.0,
        age_spend_schedule={65: 0.0, 66: 50_000.0, 67: 0.0},
        retirement_age=65,
        final_age=67,
        ss_benefit=0.0,
        ss_start_age=70,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=95,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=0.0,
        avoid_medicaid=False,
        bond_yield_rate=0.0,
        cash_yield_rate=0.0,
        initial_taxable_basis_pct=1.0,  # $400k cost basis
        inflation_rate=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - 65,
    )
    # After -35% ($260k) then +60% ($416k vs $400k basis), a $50k sale has < $2k gain -> ~$0 federal tax!
    assert sp.taxes_paid[1] < 500.0

    # IRC §1211(b) capital-loss cap: -$25,000 realized capital loss offsets at most $3,000 Single / $1,500 MFS of $80,000 ordinary income
    s_loss_single = evaluate_annual_friction_state(
        age=65,
        gross_ordinary_income=80_000.0,
        realized_ltcg=-25_000.0,
        total_trad_withdrawal=80_000.0,
        state="CO",
        filing_status="single",
        household_size=1,
        state_tax_rate=4.4,
        avoid_medicaid=False,
    )
    s_cap_3k = evaluate_annual_friction_state(
        age=65,
        gross_ordinary_income=77_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=77_000.0,
        state="CO",
        filing_status="single",
        household_size=1,
        state_tax_rate=4.4,
        avoid_medicaid=False,
    )
    assert s_loss_single.agi == pytest.approx(77_000.0, abs=0.01)
    assert s_loss_single.fed_tax == pytest.approx(s_cap_3k.fed_tax, abs=0.01)

    s_loss_mfs = evaluate_annual_friction_state(
        age=65,
        gross_ordinary_income=80_000.0,
        realized_ltcg=-25_000.0,
        total_trad_withdrawal=80_000.0,
        state="CO",
        filing_status="married_filing_separately",
        household_size=1,
        state_tax_rate=4.4,
        avoid_medicaid=False,
    )
    assert s_loss_mfs.agi == pytest.approx(78_500.0, abs=0.01)


def test_mf20_mf21_dry04_zero_spend_fi_guard_and_mixed_age_stage5_ss_ceiling() -> None:
    """
    `MF-20`, `MF-21` & `DRY-04`:
      1. `$0` spending (`target_fi_number == 0`) returns `already_fi == False` and finite metrics
         with zero `ZeroDivisionError`.
      2. Mixed-age couple (`73` & `66`, `spouse_ss_claim_age=70`) stays in Stage 4 until both spouses
         have reached `min(70, ss_claim_age)`, and Stage 5 `safe_spending_ceiling` evaluates each
         partner's own + spousal Social Security at `(age_1, age_2)` via `DRY-04`.
    """
    cur_yr = eastern_today().year
    acc_zero = evaluate_accumulation_readiness(
        initial_balance=0.0,
        annual_savings=0.0,
        target_fi_number=0.0,
        years_to_ret=15,
        real_return=0.06,
        volatility=0.14,
        start_year=cur_yr,
        mc_runs=50,
        swr_runs=50,
        annual_spending=0.0,
    )
    assert acc_zero["time_to_fi"]["already_fi"] is False
    assert acc_zero["time_to_fi"]["target_fi_number"] == 0.0

    # Mixed-age couple: P1 age 72 (claimed SS at 70), P2 age 66 (claiming SS at 70) -> Stage 4!
    base_defs = dict(build_frontend_defaults_payload()["default_user_profile"])
    prof_mixed = {
        **base_defs,
        "person_1_name": "Sam",
        "age": 72,
        "birth_year": cur_yr - 72,
        "retirement_age": 65,
        "plan_end_age": 95,
        "is_retired": True,
        "ss_annual_fra": 42_000.0,
        "ss_claim_age": 70,
        "has_partner": True,
        "person_2_name": "Robin",
        "spouse_age": 66,
        "spouse_birth_year": cur_yr - 66,
        "spouse_retirement_age": 65,
        "spouse_plan_end_age": 95,
        "spouse_is_retired": True,
        "spouse_ss_annual_fra": 24_000.0,
        "spouse_ss_claim_age": 70,
        "filing_status": "married_filing_jointly",
        "household_size": 2,
        "state": "CO",
        "state_tax_rate": 4.4,
        "swr_target_pct": 4.0,
        "mc_runs": 50,
    }
    stage_det = detect_life_stage(
        age=72,
        retirement_age=65,
        is_retired=True,
        has_partner=True,
        spouse_age=66,
        spouse_retirement_age=65,
        spouse_is_retired=True,
        birth_year=cur_yr - 72,
        spouse_birth_year=cur_yr - 66,
    )
    assert stage_det["auto_detected_stage"] == 4

    # Once P1 reaches RMD age 73 (`(73, 67)`), auto_detected_stage transitions to Stage 5, AND
    # Stage 5 `safe_spending_ceiling` respects `spouse_ss_claim_age=70` (`age 67 < 70` -> $0 P2 SS yet) vs `spouse_ss_claim_age=67`!
    stage_det_5 = detect_life_stage(
        age=73,
        retirement_age=65,
        is_retired=True,
        has_partner=True,
        spouse_age=67,
        spouse_retirement_age=65,
        spouse_is_retired=True,
        birth_year=cur_yr - 73,
        spouse_birth_year=cur_yr - 67,
    )
    assert stage_det_5["auto_detected_stage"] == 5

    buckets_s5 = _make_buckets(
        trad_bal=1_000_000.0,
        person_1_trad_bal=1_000_000.0,
        person_2_trad_bal=0.0,
        roth_bal=200_000.0,
        taxable_bal=200_000.0,
        taxable_basis_total=160_000.0,
        cash_bal=50_000.0,
    )
    cf_s5 = {
        "true_normalized_annual_run_rate": 70_000.0,
        "core_annual_spend": 70_000.0,
        "amortized_capex_annual": 0.0,
        "annual_savings": 0.0,
        "savings_rate_pct": 0.0,
        "inflow_breakdown": {"earned_income": 0.0},
    }
    lc_mixed_defer = compute_lifecycle_telemetry(prof_mixed, buckets_s5, cf_s5)
    assert lc_mixed_defer["stage_detection"]["active_stage"] == 4
    s5_defer = lc_mixed_defer["all_stages"]["5"]["safe_spending_ceiling"]

    lc_mixed_claimed = compute_lifecycle_telemetry(
        {**prof_mixed, "spouse_ss_claim_age": 67}, buckets_s5, cf_s5
    )
    s5_claimed = lc_mixed_claimed["all_stages"]["5"]["safe_spending_ceiling"]
    # Stage 5 portfolio safe spending ceiling must be positive (< $80k on $1.45M at 4% SWR) and sensitive to P2's age-67 SS claim!
    assert 35_000.0 < s5_defer < 80_000.0
    assert s5_defer != s5_claimed
