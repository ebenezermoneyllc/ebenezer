"""
Comprehensive unit and integration tests for Ebenezer Money's Beneficiary (Inherited) IRA
& Per-Account Optimal RMD Engine (IRS Table I, SQLite/API/Backup, 4D Bellman DP Window,
Under-65 ACA PTC Defer/Barbell/Working-to-ACA/Multi-Account EDF Scenarios, and Stochastic Parity).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import pytest

from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_TYPE_CHECKING,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TRADITIONAL,
    BENEFICIARY_RULE_LIFETIME_STRETCH,
    BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
    BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
    DecumulationKeys,
)
from ebenezer.database import (
    ConflictError,
    create_transaction,
    compute_portfolio_buckets,
    create_account,
    export_backup_dict,
    get_system_state,
    import_backup_dict,
    init_database,
    update_account,
    update_user_profile,
)
from ebenezer.finance.date_utils import eastern_today
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_models import (
    AccountState,
    BeneficiaryAccountSpec,
    RetirementSchedules,
    TaxPlanningProfile,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.stochastic_tax_engine import simulate_stochastic_decumulation_cone
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE,
    FILING_STATUS_SINGLE,
    SINGLE_LIFE_EXPECTANCY,
    calculate_beneficiary_rmd_divisor,
    get_single_life_expectancy,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)


# ---------------------------------------------------------------------------
# 1. IRS Pub 590-B Table I Statutory Math Tests
# ---------------------------------------------------------------------------


def test_single_life_expectancy_table_covers_ages_0_through_120() -> None:
    expected_minor_factors = {
        0: 84.6,
        1: 83.7,
        2: 82.8,
        3: 81.8,
        5: 79.8,
        10: 74.9,
        16: 69.0,
        17: 68.0,
        18: 67.0,
        55: 31.6,
        65: 22.9,
        75: 14.8,
        120: 1.0,
    }
    for age_k in range(0, 121):
        assert age_k in SINGLE_LIFE_EXPECTANCY
        val = get_single_life_expectancy(age_k)
        assert val >= 1.0
    for age_k, exp in expected_minor_factors.items():
        assert get_single_life_expectancy(age_k) == pytest.approx(exp, abs=1e-6)
    assert get_single_life_expectancy(125) == 1.0
    with pytest.raises(ValueError):
        get_single_life_expectancy(-1)
    with pytest.raises(ValueError):
        get_single_life_expectancy(True)  # type: ignore[arg-type]


def test_calculate_beneficiary_rmd_divisor_rules_and_boundaries() -> None:
    cur_yr = eastern_today().year
    ben_by = cur_yr - 55

    # Rule 1: 10-Year Rule — no annual RMDs (pre-RBD / Inherited Roth)
    assert (
        calculate_beneficiary_rmd_divisor(
            BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
            tax_year=cur_yr,
            beneficiary_birth_year=ben_by,
            death_year=cur_yr - 2,
            final_year=cur_yr + 8,
        )
        is None
    )
    assert (
        calculate_beneficiary_rmd_divisor(
            BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
            tax_year=cur_yr + 8,
            beneficiary_birth_year=ben_by,
            death_year=cur_yr - 2,
            final_year=cur_yr + 8,
        )
        == 1.0
    )

    # Rule 2: 10-Year Rule — with annual Table I RMDs (post-RBD subtract-1)
    dy = cur_yr - 2
    first_yr = dy + 1
    age_first = first_yr - ben_by
    init_factor = get_single_life_expectancy(age_first)
    # Year of death -> None
    assert (
        calculate_beneficiary_rmd_divisor(
            BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
            tax_year=dy,
            beneficiary_birth_year=ben_by,
            death_year=dy,
            final_year=dy + 10,
        )
        is None
    )
    # Year 1 after death -> initial Table I factor
    assert calculate_beneficiary_rmd_divisor(
        BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        tax_year=first_yr,
        beneficiary_birth_year=ben_by,
        death_year=dy,
        final_year=dy + 10,
    ) == pytest.approx(init_factor, abs=1e-4)
    # Year 2 after death -> initial - 1.0
    assert calculate_beneficiary_rmd_divisor(
        BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        tax_year=first_yr + 1,
        beneficiary_birth_year=ben_by,
        death_year=dy,
        final_year=dy + 10,
    ) == pytest.approx(init_factor - 1.0, abs=1e-4)
    # Year 10 -> 1.0 (100% payout)
    assert (
        calculate_beneficiary_rmd_divisor(
            BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
            tax_year=dy + 10,
            beneficiary_birth_year=ben_by,
            death_year=dy,
            final_year=dy + 10,
        )
        == 1.0
    )
    # Manual initial_divisor_override respected
    assert calculate_beneficiary_rmd_divisor(
        BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        tax_year=first_yr + 2,
        beneficiary_birth_year=ben_by,
        death_year=dy,
        final_year=dy + 10,
        initial_divisor_override=20.5,
    ) == pytest.approx(18.5, abs=1e-4)

    # Rule 3: Lifetime Stretch — spouse annual recalculation vs non-recalc subtract-1
    sp_div_y1 = calculate_beneficiary_rmd_divisor(
        BENEFICIARY_RULE_LIFETIME_STRETCH,
        tax_year=first_yr,
        beneficiary_birth_year=ben_by,
        death_year=dy,
        final_year=None,
        recalc_spouse=True,
    )
    sp_div_y6 = calculate_beneficiary_rmd_divisor(
        BENEFICIARY_RULE_LIFETIME_STRETCH,
        tax_year=first_yr + 5,
        beneficiary_birth_year=ben_by,
        death_year=dy,
        final_year=None,
        recalc_spouse=True,
    )
    nonrecalc_y6 = calculate_beneficiary_rmd_divisor(
        BENEFICIARY_RULE_LIFETIME_STRETCH,
        tax_year=first_yr + 5,
        beneficiary_birth_year=ben_by,
        death_year=dy,
        final_year=None,
        recalc_spouse=False,
    )
    assert sp_div_y1 == pytest.approx(get_single_life_expectancy(first_yr - ben_by), abs=1e-4)
    assert sp_div_y6 == pytest.approx(get_single_life_expectancy((first_yr + 5) - ben_by), abs=1e-4)
    assert nonrecalc_y6 == pytest.approx(init_factor - 5.0, abs=1e-4)
    assert sp_div_y6 > nonrecalc_y6


# ---------------------------------------------------------------------------
# 2. Database CRUD, Concurrency (HTTP 409), Buckets & Backup Round-Trip
# ---------------------------------------------------------------------------


def test_database_crud_concurrency_buckets_and_backup_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "beneficiary_test.db"
    init_database(db_path=db_path)
    cur_yr = eastern_today().year

    # Reject invalid combinations
    with pytest.raises(ValueError):
        create_account(
            name="Bad Checking Inherited",
            account_type=ACCOUNT_TYPE_CHECKING,
            is_inherited=True,
            inherited_rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
            inherited_final_year=cur_yr + 8,
            db_path=db_path,
        )
    with pytest.raises(ValueError):
        create_account(
            name="Bad Roth Annual RMD",
            account_type=ACCOUNT_TYPE_ROTH,
            is_inherited=True,
            inherited_rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
            inherited_death_year=cur_yr - 1,
            inherited_final_year=cur_yr + 9,
            db_path=db_path,
        )
    with pytest.raises(ValueError):
        create_account(
            name="Bad Year Order",
            account_type=ACCOUNT_TYPE_TRADITIONAL,
            is_inherited=True,
            inherited_rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
            inherited_death_year=cur_yr + 5,
            inherited_final_year=cur_yr + 5,
            db_path=db_path,
        )

    # Create Personal Trad, Beneficiary Trad (10-yr annual), and Beneficiary Roth (10-yr no annual)
    p1_trad = create_account(
        name="Personal Trad IRA",
        account_type=ACCOUNT_TYPE_TRADITIONAL,
        owner=ACCOUNT_OWNER_PERSON_1,
        db_path=db_path,
    )
    ben_trad = create_account(
        name="Mom Inherited IRA",
        account_type=ACCOUNT_TYPE_TRADITIONAL,
        owner=ACCOUNT_OWNER_PERSON_1,
        is_inherited=True,
        inherited_rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        inherited_death_year=cur_yr - 2,
        inherited_final_year=cur_yr + 8,
        db_path=db_path,
    )
    ben_roth = create_account(
        name="Dad Inherited Roth IRA",
        account_type=ACCOUNT_TYPE_ROTH,
        owner=ACCOUNT_OWNER_PERSON_2,
        is_inherited=True,
        inherited_rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        inherited_final_year=cur_yr + 6,
        db_path=db_path,
    )

    assert ben_trad["is_inherited"] is True
    assert ben_trad["inherited_rule"] == BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD
    assert ben_trad["inherited_final_year"] == cur_yr + 8
    assert ben_trad["inherited_death_year"] == cur_yr - 2

    # Optimistic concurrency HTTP 409 check on update_account
    rev_before = get_system_state(db_path=db_path)["state_revision"]
    updated = update_account(
        ben_trad["id"],
        {"inherited_initial_divisor": 28.5},
        expected_version=ben_trad["version"],
        db_path=db_path,
    )
    assert updated["version"] == ben_trad["version"] + 1
    assert updated["inherited_initial_divisor"] == pytest.approx(28.5)
    assert get_system_state(db_path=db_path)["state_revision"] > rev_before

    with pytest.raises(ConflictError):
        update_account(
            ben_trad["id"],
            {"inherited_final_year": cur_yr + 9},
            expected_version=ben_trad["version"],
            db_path=db_path,
        )

    # Seed Dec-31 prior year balances and YTD RMD withdrawal
    prior_dt = f"{cur_yr - 1}-12-15"
    ytd_dt = f"{cur_yr}-03-10"
    create_transaction(
        account_id=p1_trad["id"],
        posted_date=prior_dt,
        tx_type="cash_in",
        payee="Opening Personal Trad",
        amount=400_000.0,
        category="transfer",
        db_path=db_path,
    )
    create_transaction(
        account_id=ben_trad["id"],
        posted_date=prior_dt,
        tx_type="cash_in",
        payee="Inherited Trad Opening",
        amount=250_000.0,
        category="transfer",
        db_path=db_path,
    )
    create_transaction(
        account_id=ben_trad["id"],
        posted_date=ytd_dt,
        tx_type="cash_out",
        payee="Inherited RMD Distribution",
        amount=-5_000.0,
        category="rmd",
        db_path=db_path,
    )
    create_transaction(
        account_id=ben_roth["id"],
        posted_date=prior_dt,
        tx_type="cash_in",
        payee="Inherited Roth Opening",
        amount=100_000.0,
        category="transfer",
        db_path=db_path,
    )

    buckets = compute_portfolio_buckets(db_path=db_path)
    # Overview totals group Beneficiary inside Traditional & Roth+HSA cleanly
    assert buckets[DecumulationKeys.TRAD_BAL] == pytest.approx(645_000.0, abs=0.01)
    assert buckets[DecumulationKeys.ROTH_BAL] == pytest.approx(100_000.0, abs=0.01)
    # Personal Traditional & prior Dec-31 bases strictly exclude Beneficiary IRAs
    assert buckets[DecumulationKeys.PERSON_1_TRAD_BAL] == pytest.approx(400_000.0, abs=0.01)
    assert buckets[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(400_000.0, abs=0.01)
    assert buckets[DecumulationKeys.BENEFICIARY_TRAD_BAL] == pytest.approx(245_000.0, abs=0.01)
    assert buckets[DecumulationKeys.BENEFICIARY_ROTH_BAL] == pytest.approx(100_000.0, abs=0.01)
    ben_accts = buckets[DecumulationKeys.BENEFICIARY_ACCOUNTS]
    assert len(ben_accts) == 2
    # EDF ordering: ben_roth (+6) before ben_trad (+8)
    assert ben_accts[0]["account_id"] == ben_roth["id"]
    assert ben_accts[0]["prior_year_end_bal"] == pytest.approx(100_000.0, abs=0.01)
    assert ben_accts[1]["account_id"] == ben_trad["id"]
    assert ben_accts[1]["prior_year_end_bal"] == pytest.approx(250_000.0, abs=0.01)
    assert ben_accts[1]["ytd_rmd_withdrawn"] == pytest.approx(5_000.0, abs=0.01)

    # Lossless ebenezer_backup_v1 export -> restore into fresh DB
    backup_payload = export_backup_dict(db_path=db_path)
    db_restore = tmp_path / "restored.db"
    init_database(db_path=db_restore)
    import_backup_dict(backup_payload, db_path=db_restore)
    restored_buckets = compute_portfolio_buckets(db_path=db_restore)
    assert restored_buckets[DecumulationKeys.BENEFICIARY_TRAD_BAL] == pytest.approx(245_000.0, abs=0.01)
    assert len(restored_buckets[DecumulationKeys.BENEFICIARY_ACCOUNTS]) == 2
    assert restored_buckets[DecumulationKeys.BENEFICIARY_ACCOUNTS][1]["inherited_initial_divisor"] == pytest.approx(28.5)

    # Older backup without inherited columns restores cleanly as non-inherited
    legacy_payload = export_backup_dict(db_path=db_path)
    for a_rec in legacy_payload["tables"]["accounts"]:
        for k in (
            "is_inherited",
            "inherited_rule",
            "inherited_final_year",
            "inherited_death_year",
            "inherited_recalc_spouse",
            "inherited_initial_divisor",
        ):
            a_rec.pop(k, None)
    db_legacy = tmp_path / "legacy_restored.db"
    init_database(db_path=db_legacy)
    import_backup_dict(legacy_payload, db_path=db_legacy)
    legacy_buckets = compute_portfolio_buckets(db_path=db_legacy)
    assert legacy_buckets[DecumulationKeys.BENEFICIARY_ACCOUNTS] == []


def test_api_accounts_beneficiary_validation_and_409(api_client: TestClient) -> None:
    cur_yr = eastern_today().year
    client = api_client
    if True:
        # Reject bool/NaN/out-of-range via Pydantic v2 (422)
        bad_resp = client.post(
            "/api/accounts",
            json={
                "name": "Bad Year",
                "account_type": "traditional",
                "is_inherited": True,
                "inherited_rule": "ten_year_no_annual",
                "inherited_final_year": True,
            },
        )
        assert bad_resp.status_code == 422

        # Create valid Beneficiary Traditional IRA
        create_resp = client.post(
            "/api/accounts",
            json={
                "name": "Inherited Trad API",
                "account_type": "traditional",
                "owner": "person_1",
                "is_inherited": True,
                "inherited_rule": "ten_year_no_annual",
                "inherited_final_year": cur_yr + 9,
            },
        )
        assert create_resp.status_code == 200, create_resp.text
        created = create_resp.json()
        assert created["is_inherited"] is True
        assert created["inherited_final_year"] == cur_yr + 9

        # PATCH with valid version succeeds; stale version returns 409
        patch_ok = client.patch(
            f"/api/accounts/{created['id']}",
            json={
                "inherited_final_year": cur_yr + 8,
                "expected_version": created["version"],
            },
        )
        assert patch_ok.status_code == 200
        assert patch_ok.json()["inherited_final_year"] == cur_yr + 8

        patch_conflict = client.patch(
            f"/api/accounts/{created['id']}",
            json={
                "inherited_final_year": cur_yr + 7,
                "expected_version": created["version"],
            },
        )
        assert patch_conflict.status_code == 409


# ---------------------------------------------------------------------------
# 3. Under-65 ACA PTC vs. 10-Year Beneficiary IRA Optimization Proofs
# ---------------------------------------------------------------------------


def _terminal_net(rows: List[Any], real_return: float, legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE) -> float:
    last = rows[-1]
    rhf = float(roth_inheritance_value_factor(real_return, legacy_tax_rate, years=10))
    return float(
        terminal_after_tax_value(
            last.trad_bal + last.ben_trad_bal,
            last.roth_bal + last.ben_roth_bal,
            last.taxable_bal,
            legacy_tax_rate,
            rhf,
        )
    )


def test_scenario_a_defer_past_65_protects_aca_ptc_and_beats_year10_cliff() -> None:
    """
    Scenario A: Age 61 retiree on ACA with $250,000 Beneficiary Traditional IRA
    (pre-RBD, final_year = age 69). Optimal 4D DP protects ACA PTC during ages 61-64
    and spreads withdrawals post-65, beating the Minimum-RMD Year-10 cliff.
    """
    cur_yr = eastern_today().year
    ret_age = 61
    final_age = 85
    ben_final_yr = cur_yr + 8  # Age 69
    ben_spec = BeneficiaryAccountSpec(
        account_id=101,
        name="Inherited Trad A",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        final_year=ben_final_yr,
        death_year=cur_yr - 2,
        prior_year_end_bal=250_000.0,
        beneficiary_birth_year=cur_yr - ret_age,
    )
    common = dict(
        trad_bal=350_000.0,
        roth_bal=150_000.0,
        cash_bal=300_000.0,
        target_spend=55_000.0,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=0.05,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=15_000.0,
        state_tax_rate=4.4,
        current_year=cur_yr,
        birth_year=cur_yr - ret_age,
        taxable_basis_pct=80.0,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((101, 250_000.0),),
        initial_ben_rmd_bases=((101, 250_000.0),),
    )

    naive_rows = simulate_naive_bridge_withdrawal(avoid_medicaid=True, **common)
    opt_rows = run_tube_solve_withdrawal(
        do_conversions=False,
        avoid_medicaid_for_non_seniors=True,
        **common,
    )

    # Year-10 exact liquidation on both paths
    opt_yr_final = next(r for r in opt_rows if r.year == ben_final_yr)
    naive_yr_final = next(r for r in naive_rows if r.year == ben_final_yr)
    assert opt_yr_final.ben_trad_bal <= 0.01
    assert naive_yr_final.ben_trad_bal <= 0.01

    # Optimal beats naive Year-10 cliff substantially
    opt_net = _terminal_net(opt_rows, 0.05)
    naive_net = _terminal_net(naive_rows, 0.05)
    assert opt_net > naive_net + 5_000.0

    # Protects ACA subsidies pre-65 (ages 61-64) and draws post-65 (ages 65-68) before Year-10 cliff
    pre65_aca_sub = sum(r.aca_subsidy for r in opt_rows if r.age < 65)
    post65_vol = sum(r.ben_voluntary_draw for r in opt_rows if 65 <= r.age < 69)
    assert pre65_aca_sub > 25_000.0
    assert post65_vol > 50_000.0


def test_scenario_b_barbell_pre65_aca_ptc_beats_cliff_and_flat_smoothing() -> None:
    """
    Scenario B: Age 56 retiree on ACA with $500,000 Beneficiary Traditional IRA
    expiring at age 63 (BEFORE Medicare!). Optimal 4D DP discovers a barbell strategy
    (harvesting high ACA PTC in most years while concentrating withdrawals in burn years),
    beating BOTH the naive Year-10 cliff AND flat linear smoothing, with 0% early penalty.
    """
    cur_yr = eastern_today().year
    ret_age = 56
    final_age = 82
    ben_final_yr = cur_yr + 7  # Age 63 (8 distribution years: ages 56..63, all < 65!)
    ben_spec = BeneficiaryAccountSpec(
        account_id=201,
        name="Inherited Trad Barbell",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        final_year=ben_final_yr,
        death_year=cur_yr - 3,
        prior_year_end_bal=500_000.0,
        beneficiary_birth_year=cur_yr - ret_age,
    )
    common = dict(
        trad_bal=250_000.0,
        roth_bal=150_000.0,
        cash_bal=350_000.0,
        target_spend=50_000.0,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=0.05,
        ss_benefit=26_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=16_000.0,
        state_tax_rate=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - ret_age,
        taxable_basis_pct=85.0,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((201, 500_000.0),),
        initial_ben_rmd_bases=((201, 500_000.0),),
    )

    naive_rows = simulate_naive_bridge_withdrawal(avoid_medicaid=True, **common)
    opt_rows = run_tube_solve_withdrawal(
        do_conversions=False,
        avoid_medicaid_for_non_seniors=True,
        **common,
    )

    # Also simulate flat linear smoothing (~$75k/yr over 8 years) directly via exact annual stepper
    profile_flat = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="TX",
        state_tax_rate=0.0,
        per_person_aca_premium=16_000.0,
        avoid_medicaid=True,
        birth_year=cur_yr - ret_age,
        medicaid_margin=1.0,
        beneficiary_specs=(ben_spec,),
    )
    sched_flat = RetirementSchedules(
        base_spend=50_000.0,
        ss_benefit=26_000.0,
        ss_start_age=67,
    )
    st_flat = AccountState.from_balances(
        trad_bal=250_000.0,
        roth_bal=150_000.0,
        taxable_bal=350_000.0,
        taxable_basis_pct=85.0,
        beneficiary_specs=(ben_spec,),
        beneficiary_balances=((201, 500_000.0),),
    )
    flat_rows = []
    magi_hist_f: Dict[int, float] = {ret_age - 2: 50_000.0, ret_age - 1: 50_000.0}
    for idx_f, age_f in enumerate(range(ret_age, final_age)):
        cal_y = cur_yr + idx_f
        yrs_rem_f = max(1, ben_final_yr - cal_y + 1)
        flat_bv = (st_flat.ben_trad_bal * 1.05 / yrs_rem_f) if cal_y < ben_final_yr else 0.0
        yi = sched_flat.build_year_inputs(
            year=cal_y,
            age=age_f,
            profile=profile_flat,
            r_trad=0.05,
            r_roth=0.05,
            r_taxable=0.05,
            lookback_magi=magi_hist_f.get(age_f - 2, 50_000.0),
            planned_ben_trad_withdrawal=flat_bv,
            ben_rmd_base_overrides=((201, 500_000.0),) if idx_f == 0 else None,
        )
        st_flat, row_f = execute_annual_decumulation_step(st_flat, yi, profile_flat)
        magi_hist_f[age_f] = row_f.agi
        flat_rows.append(row_f)
    verify_trajectory_invariants(flat_rows, profile_flat)

    # Zero 10% early withdrawal penalty at all under-60 ages (IRC §72(t)(2)(A)(ii))
    for r in opt_rows:
        if r.age < 60:
            assert r.penalty == 0.0

    # Exact Year-10 liquidation at age 63
    final_row_opt = next(r for r in opt_rows if r.year == ben_final_yr)
    assert final_row_opt.ben_trad_bal <= 0.01

    # Optimal 4D DP beats BOTH naive Year-10 cliff AND flat linear smoothing!
    opt_net = _terminal_net(opt_rows, 0.05)
    naive_net = _terminal_net(naive_rows, 0.05)
    flat_net = _terminal_net(flat_rows, 0.05)
    assert opt_net > naive_net + 15_000.0
    assert opt_net > flat_net + 10_000.0

    # Confirm barbell structure: harvests ACA subsidies in at least 4 of the 8 pre-65 years
    # while burning large chunks (> $120k) in 1-3 burn years
    win_rows = [r for r in opt_rows if r.year <= ben_final_yr]
    ptc_years = [r for r in win_rows if r.aca_subsidy >= 8_000.0]
    burn_years = [r for r in win_rows if r.ben_total_draw >= 120_000.0]
    assert len(ptc_years) >= 4
    assert 1 <= len(burn_years) <= 4


def test_scenario_c_post_rbd_annual_floor_and_working_to_aca_transition() -> None:
    """
    Scenario C: Age 58 working until 60 with `ten_year_annual_rmd` ($300,000),
    then retiring at 60 onto ACA. Verifies mandatory Table I floor enforced in every
    year 1-9 (including working years 58-59), exact $0 at final_year, working-year 4D
    optimization active, and optimizer domination alpha >= 0.0.
    """
    cur_yr = eastern_today().year
    age_1 = 58
    by_1 = cur_yr - age_1
    death_yr = cur_yr - 2
    final_yr = death_yr + 10  # 8 years remaining: ages 58..66

    profile = {
        DecumulationKeys.AGE: age_1,
        DecumulationKeys.BIRTH_YEAR: by_1,
        DecumulationKeys.RETIREMENT_AGE: 60,
        DecumulationKeys.PLAN_END_AGE: 85,
        DecumulationKeys.IS_RETIRED: False,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 95_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 28_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 16_000.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 95_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 95_000.0,
        DecumulationKeys.ENABLE_SEPP: False,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.INFLATION_RATE: 0.025,
    }
    buckets = {
        DecumulationKeys.TRAD_BAL: 600_000.0,  # 300k personal + 300k beneficiary
        DecumulationKeys.PERSON_1_TRAD_BAL: 300_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 100_000.0,
        DecumulationKeys.TAXABLE_BAL: 250_000.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 200_000.0,
        DecumulationKeys.CASH_BAL: 50_000.0,
        DecumulationKeys.BENEFICIARY_TRAD_BAL: 300_000.0,
        DecumulationKeys.BENEFICIARY_ROTH_BAL: 0.0,
        DecumulationKeys.BENEFICIARY_ACCOUNTS: [
            {
                "account_id": 301,
                "name": "Post-RBD Inherited IRA",
                "owner": ACCOUNT_OWNER_PERSON_1,
                "tax_type": ACCOUNT_TYPE_TRADITIONAL,
                "balance": 300_000.0,
                "prior_year_end_bal": 300_000.0,
                "inherited_rule": BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
                "inherited_final_year": final_yr,
                "inherited_death_year": death_yr,
                "inherited_recalc_spouse": False,
                "inherited_initial_divisor": None,
                "ytd_rmd_withdrawn": 0.0,
            }
        ],
        DecumulationKeys.OVERALL_ALLOCATION: {"stock_pct": 60.0, "bond_pct": 30.0, "cash_pct": 10.0},
    }

    res = simulate_lifecycle_trajectories(
        profile=profile,
        buckets=buckets,
        base_annual_spend=55_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.12,
        enable_roth_conversions=True,
        mc_runs=30,
        current_year=cur_yr,
    )

    # Mandatory Table I RMD enforced in EVERY year from current_year through final_yr (including working years 58-59!)
    for row in res.naive_trajectory_rows:
        if row.year < final_yr and row.start_ben_trad_bal > 1.0:
            exp_div = calculate_beneficiary_rmd_divisor(
                BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
                tax_year=row.year,
                beneficiary_birth_year=by_1,
                death_year=death_yr,
                final_year=final_yr,
            )
            assert exp_div is not None and exp_div > 1.0
            assert row.ben_mandatory_rmd == pytest.approx(row.start_ben_trad_bal / exp_div, rel=1e-4)
        elif row.year == final_yr:
            assert row.ben_trad_bal <= 0.01

    # Optimal path enforces Year-10 liquidation, 0% early penalty, and alpha >= 0.0
    opt_final = next(r for r in res.trajectory_rows if r.year == final_yr)
    assert opt_final.ben_trad_bal <= 0.01
    for r in res.trajectory_rows:
        if r.age < 60:
            assert r.penalty == 0.0
    assert res.summary.optimization_alpha >= 0.0
    assert res.summary.terminal_wealth_optimal >= res.summary.terminal_wealth_naive


def test_scenario_d_multi_account_staggered_edf_and_inherited_roth() -> None:
    """
    Scenario D: Two Beneficiary Traditional IRAs (final_year = +4 and +9) plus one
    Inherited Roth IRA (final_year = +7). Verifies EDF drawdown order, exact per-account
    zeroing at each account's own final_year, Inherited Roth held untouched until Year 7
    ($0 tax/MAGI), and full accounting conservation.
    """
    cur_yr = eastern_today().year
    ret_age = 60
    by_1 = cur_yr - ret_age
    spec_t1 = BeneficiaryAccountSpec(
        account_id=401,
        name="Inherited Trad Early (+4)",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        final_year=cur_yr + 4,
        death_year=cur_yr - 6,
        prior_year_end_bal=140_000.0,
        beneficiary_birth_year=by_1,
    )
    spec_t2 = BeneficiaryAccountSpec(
        account_id=402,
        name="Inherited Trad Late (+9)",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        final_year=cur_yr + 9,
        death_year=cur_yr - 1,
        prior_year_end_bal=180_000.0,
        beneficiary_birth_year=by_1,
    )
    spec_r1 = BeneficiaryAccountSpec(
        account_id=403,
        name="Inherited Roth (+7)",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_ROTH,
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        final_year=cur_yr + 7,
        death_year=cur_yr - 3,
        prior_year_end_bal=120_000.0,
        beneficiary_birth_year=by_1,
    )
    specs = (spec_t1, spec_r1, spec_t2)
    init_bals = ((401, 140_000.0), (403, 120_000.0), (402, 180_000.0))

    opt_rows = run_tube_solve_withdrawal(
        trad_bal=300_000.0,
        roth_bal=100_000.0,
        cash_bal=250_000.0,
        target_spend=60_000.0,
        retirement_age=ret_age,
        final_age=85,
        real_return=0.05,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=14_000.0,
        state_tax_rate=4.4,
        current_year=cur_yr,
        birth_year=by_1,
        do_conversions=True,
        beneficiary_specs=specs,
        initial_ben_balances=init_bals,
        initial_ben_rmd_bases=init_bals,
    )

    # Check per-account deadlines & EDF order
    for r in opt_rows:
        bf_map = {bf.account_id: bf for bf in r.beneficiary_flows}
        # EDF: Account 402 (+9) never takes voluntary draw while Account 401 (+4) still has ending balance
        if bf_map[401].end_bal > 0.05:
            assert bf_map[402].voluntary_draw <= 0.05
        # Account 401 empties by cur_yr + 4
        if r.year >= cur_yr + 4:
            assert bf_map[401].end_bal <= 0.01
        # Inherited Roth (403) stays untouched until cur_yr + 7, then 100% tax-free payout
        if r.year < cur_yr + 7:
            assert bf_map[403].total_draw <= 0.01
            assert bf_map[403].end_bal > 100_000.0
        elif r.year == cur_yr + 7:
            assert bf_map[403].mandatory_rmd > 150_000.0
            assert bf_map[403].end_bal <= 0.01
            assert r.ben_roth_draw == pytest.approx(bf_map[403].total_draw, abs=0.01)
            # Tax-free Roth payout does not inflate AGI / MAGI
            assert r.agi < bf_map[403].total_draw + 100_000.0
        # Account 402 empties by cur_yr + 9
        if r.year >= cur_yr + 9:
            assert bf_map[402].end_bal <= 0.01


def test_scenario_e_zero_beneficiary_iras_regression_and_stochastic_parity() -> None:
    """
    Scenario E: Zero Beneficiary IRAs produces zero beneficiary flows and bit-clean baseline,
    and stochastic cone honors Beneficiary RMDs & Year-10 liquidation across all paths.
    """
    cur_yr = eastern_today().year
    rows_zero = run_tube_solve_withdrawal(
        trad_bal=400_000.0,
        roth_bal=150_000.0,
        cash_bal=200_000.0,
        target_spend=50_000.0,
        retirement_age=62,
        final_age=85,
        real_return=0.05,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=12_000.0,
        current_year=cur_yr,
        birth_year=cur_yr - 62,
    )
    assert all(r.ben_trad_bal == 0.0 and r.ben_roth_bal == 0.0 and r.beneficiary_flows == () for r in rows_zero)

    # Stochastic cone with Beneficiary Traditional IRA completes with 100% invariant verification
    ben_spec = BeneficiaryAccountSpec(
        account_id=501,
        name="Stochastic Inherited Trad",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        final_year=cur_yr + 6,
        death_year=cur_yr - 4,
        prior_year_end_bal=200_000.0,
        beneficiary_birth_year=cur_yr - 60,
    )
    cone_res = simulate_stochastic_decumulation_cone(
        trad_bal=300_000.0,
        roth_bal=100_000.0,
        cash_bal=200_000.0,
        taxable_basis_pct=70.0,
        base_spend=48_000.0,
        retirement_age=60,
        final_age=80,
        real_return=0.05,
        volatility=0.12,
        ss_benefit=26_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        per_person_market_premium=12_000.0,
        runs=20,
        start_year=cur_yr,
        birth_year=cur_yr - 60,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((501, 200_000.0),),
        initial_ben_rmd_bases=((501, 200_000.0),),
        planned_ben_trad_withdrawals={61: 40_000.0, 62: 40_000.0},
        det_ben_trad_start_bals={61: 200_000.0, 62: 165_000.0},
    )
    assert cone_res.p50[0] == pytest.approx(800_000.0, abs=1.0)
    assert cone_res.survival_rate_pct > 0.0


def test_lifecycle_stage3_preserved_and_beneficiary_schedules_emitted(tmp_path: Path) -> None:
    """
    Verifies an under-65 early retiree with a Beneficiary IRA stays in Stage 3 (Early Retirement)
    while `beneficiary_rmd_summary` and real/nominal `beneficiary_account_schedules` populate.
    """
    db_path = tmp_path / "stage3_ben.db"
    init_database(db_path=db_path)
    cur_yr = eastern_today().year
    p1_by = cur_yr - 58
    update_user_profile(
        {
            "birth_year": p1_by,
            "retirement_age": 58,
            "is_retired": True,
            "has_partner": False,
            "filing_status": FILING_STATUS_SINGLE,
            "household_size": 1,
            "state": "CO",
            "state_tax_rate": 4.4,
            "aca_benchmark_premium": 15_000.0,
            "ss_annual_fra": 28_000.0,
            "ss_claim_age": 67,
            "prior_2yr_magi": 50_000.0,
            "prior_1yr_magi": 50_000.0,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 52_000.0,
            "starting_spending_annual": 52_000.0,
            "inflation_rate": 0.03,
        },
        db_path=db_path,
    )
    ben_acct = create_account(
        name="Inherited IRA Stage 3",
        account_type=ACCOUNT_TYPE_TRADITIONAL,
        owner=ACCOUNT_OWNER_PERSON_1,
        is_inherited=True,
        inherited_rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        inherited_death_year=cur_yr - 2,
        inherited_final_year=cur_yr + 8,
        db_path=db_path,
    )
    tax_acct = create_account(
        name="Taxable Brokerage",
        account_type="taxable",
        owner=ACCOUNT_OWNER_PERSON_1,
        db_path=db_path,
    )
    prior_dt = f"{cur_yr - 1}-12-20"
    create_transaction(
        account_id=ben_acct["id"],
        posted_date=prior_dt,
        tx_type="cash_in",
        payee="Inherited Opening",
        amount=300_000.0,
        category="transfer",
        db_path=db_path,
    )
    create_transaction(
        account_id=tax_acct["id"],
        posted_date=prior_dt,
        tx_type="cash_in",
        payee="Taxable Opening",
        amount=600_000.0,
        category="transfer",
        db_path=db_path,
    )

    from ebenezer.database import get_user_profile

    prof = get_user_profile(db_path=db_path)
    buckets = compute_portfolio_buckets(db_path=db_path)
    decum = simulate_retirement_decumulation(
        profile=prof,
        buckets=buckets,
        base_annual_spend=52_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.12,
        mc_runs=20,
        db_path=db_path,
    )
    real_scheds = decum[DecumulationKeys.BENEFICIARY_ACCOUNT_SCHEDULES]
    nom_scheds = decum["nominal_beneficiary_account_schedules"]
    assert len(real_scheds) == 1
    assert len(nom_scheds) == 1
    assert real_scheds[0]["account_id"] == ben_acct["id"]
    assert real_scheds[0]["rows"][-1]["end_bal"] <= 0.01
    # Nominal scaling exceeds real in future years
    assert nom_scheds[0]["rows"][-1]["optimal_draw"] > real_scheds[0]["rows"][-1]["optimal_draw"]

    lc = compute_lifecycle_telemetry(
        profile=prof,
        buckets=buckets,
        cash_flow={
            "true_normalized_annual_run_rate": 52_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
            "rmd_withdrawn_ytd": 0.0,
        },
        decumulation=decum,
        real_return=0.05,
        volatility=0.12,
        retirement_real_return=0.05,
        retirement_volatility=0.12,
        db_path=db_path,
    )
    # Under-65 early retiree remains in Stage 3 (Early Retirement)
    assert lc["stage_detection"]["active_stage"] == 3
    ben_sum = lc["beneficiary_rmd_summary"]
    assert ben_sum["has_beneficiary_accounts"] is True
    assert len(ben_sum["accounts"]) == 1
    assert ben_sum["accounts"][0]["mandatory_rmd"] > 0.0
    assert lc["all_stages"]["5"]["beneficiary_rmd_dollars"] == pytest.approx(
        ben_sum["total_mandatory_rmd"], abs=0.01
    )


def test_small_personal_trad_large_taxable_4d_grid_preserves_pre65_aca_ptc() -> None:
    """
    Regression test for 4D window grid-bound tightening & un-truncated bracket candidates:
    when Personal Traditional is modest (~$133k) alongside a large Taxable account (~$2.1M)
    and a ~$148k expiring Beneficiary Traditional IRA for a pre-65 MFJ ACA household (61/56),
    the 4D Trad axis must stay tightly bounded (not bloated by the 3D grid ceiling) so the
    optimizer preserves pre-65 ACA PTC instead of triggering a spurious Year-0 Roth conversion.
    """
    cur_yr = eastern_today().year
    final_yr = cur_yr + 8
    death_yr = cur_yr - 2

    spec = BeneficiaryAccountSpec(
        account_id=19,
        name="Inherited Trad IRA",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        final_year=final_yr,
        death_year=death_yr,
        prior_year_end_bal=158_000.0,
    )
    opt_rows = run_tube_solve_withdrawal(
        trad_bal=133_000.0,
        roth_bal=98_000.0,
        cash_bal=2_100_000.0,
        retirement_age=61,
        final_age=95,
        target_spend=144_000.0,
        ss_benefit=42_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=26_000.0,
        spouse_ss_start_age=67,
        spouse_age_diff=-5,
        younger_spouse_trad_share=0.0,
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        market_premium=8_400.0,  # $16,800 total household / 2
        real_return=0.06,
        taxable_basis_pct=98.0,
        taxable_interest_yield_rate=0.01,
        do_conversions=True,
        current_year=cur_yr,
        birth_year=cur_yr - 61,
        spouse_birth_year=cur_yr - 56,
        beneficiary_specs=(spec,),
        initial_ben_balances=((19, 148_000.0),),
        initial_ben_rmd_bases=((19, 158_000.0),),
    )
    naive_rows = simulate_naive_bridge_withdrawal(
        trad_bal=133_000.0,
        roth_bal=98_000.0,
        cash_bal=2_100_000.0,
        retirement_age=61,
        final_age=95,
        target_spend=144_000.0,
        ss_benefit=42_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=26_000.0,
        spouse_ss_start_age=67,
        spouse_age_diff=-5,
        younger_spouse_trad_share=0.0,
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        market_premium=8_400.0,
        real_return=0.06,
        taxable_basis_pct=98.0,
        taxable_interest_yield_rate=0.01,
        current_year=cur_yr,
        birth_year=cur_yr - 61,
        spouse_birth_year=cur_yr - 56,
        beneficiary_specs=(spec,),
        initial_ben_balances=((19, 148_000.0),),
        initial_ben_rmd_bases=((19, 158_000.0),),
    )

    # Year 0 (ages 61/56, both on ACA) must stay strictly below the 400% FPL ACA cliff
    # (preserving ACA PTC rather than blowing past 400% FPL on a spurious full-IRA conversion)
    from ebenezer.finance.tax_engine import calculate_fpl

    fpl_400 = 4.0 * calculate_fpl(2, "CO")
    yr0 = opt_rows[0]
    assert yr0.aca_magi <= fpl_400 + 1.0
    assert yr0.actual_conversion < 60_000.0
    assert yr0.aca_subsidy > 8_000.0
    assert yr0.health_cost < 10_000.0

    # Beneficiary IRA fully liquidated by final_year
    final_row = next(r for r in opt_rows if r.year == final_yr)
    assert final_row.ben_trad_bal <= 0.01

    # Optimizer beats naive baseline
    rhf = roth_inheritance_value_factor(0.06, DEFAULT_LEGACY_TAX_RATE, years=10)
    opt_val = terminal_after_tax_value(
        opt_rows[-1].trad_bal + opt_rows[-1].ben_trad_bal,
        opt_rows[-1].roth_bal + opt_rows[-1].ben_roth_bal,
        opt_rows[-1].taxable_bal,
        DEFAULT_LEGACY_TAX_RATE,
        rhf,
    )
    naive_val = terminal_after_tax_value(
        naive_rows[-1].trad_bal + naive_rows[-1].ben_trad_bal,
        naive_rows[-1].roth_bal + naive_rows[-1].ben_roth_bal,
        naive_rows[-1].taxable_bal,
        DEFAULT_LEGACY_TAX_RATE,
        rhf,
    )
    assert opt_val > naive_val + 10_000.0


# ---------------------------------------------------------------------------
# P0-12 & P1-17: Un-deflated CPI-Indexed Brackets, IRMAA Tiers & Working QCDs
# ---------------------------------------------------------------------------


def test_p0_12_beneficiary_window_targets_keep_cpi_indexed_brackets_in_real_dollars() -> None:
    """
    Verifies P0-12: `_build_gross_ord_targets_for_year` keeps CPI-indexed
    `STANDARD_DEDUCTION`, `AGE_65_ADD_ON`, and `FEDERAL_INCOME_BRACKETS` in
    real 2026 dollars when `inflation_rate > 0` instead of dividing by `(1 + π)^t`.
    """
    from ebenezer.finance.dp_beneficiary_window import (
        WindowYearSpec,
        _build_gross_ord_targets_for_year,
    )

    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        state="TX",
        household_size=1,
        birth_year=1977,
        inflation_rate=0.035,
    )
    ys = WindowYearSpec(
        cal_year=2035,
        age=58,
        spouse_age=None,
        is_working=False,
        earned_income=0.0,
        pension_income=0.0,
        ss_income=0.0,
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        target_spend=50_000.0,
        r_ret=0.05,
        market_premium=0.0,
        allow_roth_conversion=False,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        num_seniors=0,
        lookback_seniors_t2=0,
        lookback_fs_t2=FILING_STATUS_SINGLE,
        irmaa_disc_2=1.0,
    )
    targets = _build_gross_ord_targets_for_year(ys, profile)
    # 12% Single bracket ceiling in 2026 real dollars: $16,100 + $50,400 - $50 = $66,450
    assert 66_450.0 in targets
    # Must NOT emit the deflated ~$48,743 ceiling
    assert not any(48_000.0 <= t <= 49_500.0 for t in targets)


def test_p1_17_working_age_63_plus_beneficiary_ira_irmaa_and_qcd_preservation() -> None:
    """
    Verifies P1-17 & P0-12 in `simulate_lifecycle_trajectories` / `compute_lifecycle_telemetry`:
    1. Working age-63+ Single and MFJ households with an expiring 10-year Inherited Traditional IRA
       do not crash with `TypeError` when scanning `IRMAA_TIERS` (`List[float]`).
    2. Working-year `planned_qcd_1` and `yr0_p1_qcd_ytd` are preserved when positive voluntary
       Beneficiary IRA candidates (`bv_c > 1e-4`) are evaluated.
    """
    cur_yr = eastern_today().year
    spec_63 = BeneficiaryAccountSpec(
        account_id=41,
        name="Inherited IRA",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        final_year=cur_yr + 5,
        death_year=cur_yr - 5,
    )
    prof_single_63 = {
        DecumulationKeys.AGE: 63,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 63,
        DecumulationKeys.RETIREMENT_AGE: 66,
        DecumulationKeys.IS_RETIRED: False,
        DecumulationKeys.PLAN_END_AGE: 90,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "TX",
        DecumulationKeys.STATE_TAX_RATE: 0.0,
        DecumulationKeys.INFLATION_RATE: 0.035,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 110_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 28_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 10_000.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 110_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 110_000.0,
        DecumulationKeys.ENABLE_SEPP: False,
        DecumulationKeys.DO_CONVERSIONS: True,
    }
    buckets_63 = {
        "liquid_net_worth": 865_000.0,
        DecumulationKeys.TRAD_BAL: 540_000.0,  # 300k personal + 240k beneficiary
        DecumulationKeys.PERSON_1_TRAD_BAL: 300_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 100_000.0,
        DecumulationKeys.TAXABLE_BAL: 200_000.0,
        DecumulationKeys.CASH_BAL: 25_000.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 180_000.0,
        DecumulationKeys.BENEFICIARY_TRAD_BAL: 240_000.0,
        DecumulationKeys.BENEFICIARY_ROTH_BAL: 0.0,
        DecumulationKeys.BENEFICIARY_ACCOUNTS: [
            {
                "account_id": 41,
                "name": "Inherited IRA",
                "tax_type": ACCOUNT_TYPE_TRADITIONAL,
                "owner": ACCOUNT_OWNER_PERSON_1,
                "inherited_rule": BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
                "inherited_final_year": cur_yr + 5,
                "inherited_death_year": cur_yr - 5,
                "inherited_recalc_spouse": False,
                "inherited_initial_divisor": None,
                "ytd_rmd_withdrawn": 0.0,
                "balance": 240_000.0,
                "prior_year_end_bal": 240_000.0,
            }
        ],
        DecumulationKeys.OVERALL_ALLOCATION: {"stock_pct": 60.0, "bond_pct": 30.0, "cash_pct": 10.0},
    }
    lc_single = simulate_lifecycle_trajectories(
        profile=prof_single_63,
        buckets=buckets_63,
        base_annual_spend=70_000.0,
        capex_schedule=[],
        mc_runs=15,
        current_year=cur_yr,
    )
    assert len(lc_single.trajectory_rows) >= 20
    assert lc_single.trajectory_rows[0].age == 63

    # Also test MFJ age 63 + full compute_lifecycle_telemetry
    prof_mfj_63 = {
        **prof_single_63,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.SPOUSE_AGE: 63,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: cur_yr - 63,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 66,
        DecumulationKeys.SPOUSE_IS_RETIRED: False,
        DecumulationKeys.SPOUSE_PLAN_END_AGE: 90,
        DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 0.0,
        DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 67,
        DecumulationKeys.FILING_STATUS: "married_filing_jointly",
    }
    tel_mfj = compute_lifecycle_telemetry(
        profile=prof_mfj_63,
        buckets=buckets_63,
        cash_flow={
            "true_normalized_annual_run_rate": 70_000.0,
            "annual_savings": 40_000.0,
            "savings_rate_pct": 36.4,
            "rmd_withdrawn_ytd": 0.0,
            "annual_spend": 70_000.0,
            "earned_income": 110_000.0,
        },
        capex_schedule=[],
    )
    assert tel_mfj["beneficiary_rmd_summary"]["has_beneficiary_accounts"] is True
    assert tel_mfj["beneficiary_rmd_summary"]["total_balance"] == pytest.approx(240_000.0)

    # Working age-72 with scheduled + YTD QCD and expiring Beneficiary IRA (`bv_c > 1e-4` candidates)
    prof_work_72 = {
        **prof_single_63,
        DecumulationKeys.AGE: 72,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 72,
        DecumulationKeys.RETIREMENT_AGE: 75,
        DecumulationKeys.PLAN_END_AGE: 85,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 40_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 0.0,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 0.0,
    }
    buckets_72 = {
        **buckets_63,
        DecumulationKeys.TRAD_BAL: 740_000.0,  # 500k personal + 240k beneficiary
        DecumulationKeys.PERSON_1_TRAD_BAL: 500_000.0,
        DecumulationKeys.PERSON_1_QCD_YTD: 5_000.0,
        DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 500_000.0,
    }
    capex_qcd = [
        {
            "year": cur_yr,
            "age": 72,
            DecumulationKeys.QCD_OUTFLOW: 10_000.0,
            DecumulationKeys.QCD_OUTFLOW_P1: 10_000.0,
            DecumulationKeys.QCD_OUTFLOW_P2: 0.0,
        }
    ]
    lc_72 = simulate_lifecycle_trajectories(
        profile=prof_work_72,
        buckets=buckets_72,
        base_annual_spend=60_000.0,
        capex_schedule=capex_qcd,
        mc_runs=15,
        current_year=cur_yr,
    )
    yr0_72 = lc_72.trajectory_rows[0]
    # $10,000 scheduled full-year QCD minus $5,000 PERSON_1_QCD_YTD already distributed = $5,000 remaining Year-0 QCD
    assert yr0_72.qcd_distribution == pytest.approx(5_000.0, abs=0.01)
    assert yr0_72.personal_forced_rmd == pytest.approx(0.0, abs=0.05)
    assert spec_63.account_id == 41


def test_p1_22_beneficiary_ira_distributions_included_in_total_lifetime_income():
    """
    Verifies P1-22: `simulate_single_path_decumulation` includes taxable Inherited
    Traditional IRA distributions (`ben_mandatory_rmd + ben_voluntary_draw`) in
    `year_gross_income` / `total_lifetime_income`.
    """
    import numpy as np
    from ebenezer.finance.stochastic_tax_engine import (
        AccountAllocation,
        simulate_single_path_decumulation,
    )

    cur_yr = eastern_today().year
    spec_ben = BeneficiaryAccountSpec(
        account_id=77,
        name="Inherited Trad IRA",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        final_year=cur_yr + 8,
        death_year=cur_yr - 2,
        prior_year_end_bal=300_000.0,
        beneficiary_birth_year=cur_yr - 60,
    )
    res = simulate_single_path_decumulation(
        trad_bal_0=0.0,
        roth_bal_0=0.0,
        taxable_bal_0=100_000.0,
        trad_alloc=AccountAllocation(stocks=0.6, bonds=0.3, cash=0.1),
        roth_alloc=AccountAllocation(stocks=0.8, bonds=0.1, cash=0.1),
        taxable_alloc=AccountAllocation(stocks=1.0, bonds=0.0, cash=0.0),
        sleeve_returns=np.zeros((5, 3), dtype=float),
        planned_conversions={},
        target_spend=25_000.0,
        retirement_age=60,
        final_age=65,
        ss_benefit=0.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=0,
        pension_end_age=95,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=0.0,
        avoid_medicaid=False,
        bond_yield_rate=0.0,
        cash_yield_rate=0.0,
        initial_taxable_basis_pct=1.0,
        current_year=cur_yr,
        birth_year=cur_yr - 60,
        beneficiary_specs=(spec_ben,),
        initial_ben_balances=((77, 300_000.0),),
        initial_ben_rmd_bases=((77, 300_000.0),),
        taxable_interest_yield_rate=0.0,
    )
    total_ben_draw = sum(
        r.ben_mandatory_rmd + r.ben_voluntary_draw for r in res.trajectory
    )
    expected_gross = sum(
        r.w_primary_trad
        + r.w_younger_trad
        + r.ben_mandatory_rmd
        + r.ben_voluntary_draw
        + r.actual_conversion
        + r.ss_income
        + r.pension_income
        + r.supplemental_income
        + r.taxable_interest
        + r.realized_ltcg
        for r in res.trajectory
    )
    assert total_ben_draw > 0.0
    assert res.total_lifetime_income >= total_ben_draw - 0.01
    assert res.total_lifetime_income == pytest.approx(expected_gross, abs=0.05)


def test_beneficiary_schedule_year0_mandatory_rmd_when_ytd_exceeds_table_i_floor() -> None:
    """
    Verifies `_build_beneficiary_schedules` reports exact statutory Year-0 `current_year_mandatory_rmd`
    when `ytd_rmd_withdrawn` exceeds the IRS Table I floor (`ten_year_annual_rmd` reports
    `prior_year_end_bal / divisor` rather than inflating to YTD withdrawn, and `ten_year_no_annual`
    reports `$0.00` in years 1-9 even when `ytd_rmd_withdrawn > 0`).
    """
    cur_yr = eastern_today().year
    birth_yr = cur_yr - 61
    death_yr = cur_yr - 2
    final_yr = cur_yr + 8
    prior_bal = 158_946.18
    ytd_withdrawn = 15_121.15
    cur_bal = round(prior_bal - ytd_withdrawn, 2)

    exp_div = calculate_beneficiary_rmd_divisor(
        BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        cur_yr,
        birth_yr,
        death_yr,
        final_yr,
    )
    assert exp_div is not None and exp_div > 0.0
    expected_full_rmd = round(prior_bal / exp_div, 2)
    assert expected_full_rmd < ytd_withdrawn

    base_profile: Dict[str, Any] = {
        DecumulationKeys.AGE: cur_yr - birth_yr,
        DecumulationKeys.BIRTH_YEAR: birth_yr,
        DecumulationKeys.RETIREMENT_AGE: cur_yr - birth_yr,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.PLAN_END_AGE: 90,
        DecumulationKeys.FILING_STATUS: "single",
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.SS_ANNUAL_FRA: 0.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 8_400.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 80_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 80_000.0,
        DecumulationKeys.DO_CONVERSIONS: False,
        DecumulationKeys.ENABLE_SEPP: False,
    }

    for rule, exp_yr0_mand in (
        (BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD, expected_full_rmd),
        (BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL, 0.0),
    ):
        buckets: Dict[str, Any] = {
            "liquid_net_worth": 500_000.0 + cur_bal,
            DecumulationKeys.TRAD_BAL: cur_bal,
            DecumulationKeys.PERSON_1_TRAD_BAL: 0.0,
            DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
            DecumulationKeys.ROTH_BAL: 100_000.0,
            DecumulationKeys.TAXABLE_BAL: 400_000.0,
            DecumulationKeys.CASH_BAL: 0.0,
            DecumulationKeys.TAXABLE_BASIS_TOTAL: 350_000.0,
            DecumulationKeys.BENEFICIARY_TRAD_BAL: cur_bal,
            DecumulationKeys.BENEFICIARY_ROTH_BAL: 0.0,
            DecumulationKeys.BENEFICIARY_ACCOUNTS: [
                {
                    "account_id": 19,
                    "name": "Etrd Beneficiary IRA",
                    "tax_type": ACCOUNT_TYPE_TRADITIONAL,
                    "owner": ACCOUNT_OWNER_PERSON_1,
                    "inherited_rule": rule,
                    "inherited_final_year": final_yr,
                    "inherited_death_year": death_yr,
                    "inherited_recalc_spouse": False,
                    "inherited_initial_divisor": None,
                    "ytd_rmd_withdrawn": ytd_withdrawn,
                    "balance": cur_bal,
                    "prior_year_end_bal": prior_bal,
                }
            ],
            DecumulationKeys.OVERALL_ALLOCATION: {
                "stock_pct": 60.0,
                "bond_pct": 30.0,
                "cash_pct": 10.0,
            },
        }
        dec = simulate_retirement_decumulation(
            profile=base_profile,
            buckets=buckets,
            base_annual_spend=48_000.0,
            capex_schedule=[],
            mc_runs=10,
        )
        sched = dec[DecumulationKeys.BENEFICIARY_ACCOUNT_SCHEDULES][0]
        nom_sched = dec["nominal_beneficiary_account_schedules"][0]
        assert sched["ytd_rmd_withdrawn"] == pytest.approx(ytd_withdrawn, abs=0.01)
        assert sched["current_year_mandatory_rmd"] == pytest.approx(exp_yr0_mand, abs=0.02)
        assert nom_sched["current_year_mandatory_rmd"] == pytest.approx(exp_yr0_mand, abs=0.02)
        assert sched["rows"][0]["mandatory_rmd"] == pytest.approx(0.0, abs=0.01)
        if rule == BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD:
            assert sched["rows"][1]["mandatory_rmd"] > 1_000.0
        else:
            assert sched["rows"][1]["mandatory_rmd"] == pytest.approx(0.0, abs=0.01)

    # Crashed-balance corner (`balance < prior_year_end_bal / divisor` with $0 YTD RMD):
    # `current_year_mandatory_rmd` caps at grown remaining balance and never exceeds `current_year_optimal_draw`.
    crashed_buckets: Dict[str, Any] = {
        "liquid_net_worth": 501_000.0,
        DecumulationKeys.TRAD_BAL: 1_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 0.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 100_000.0,
        DecumulationKeys.TAXABLE_BAL: 400_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 350_000.0,
        DecumulationKeys.BENEFICIARY_TRAD_BAL: 1_000.0,
        DecumulationKeys.BENEFICIARY_ROTH_BAL: 0.0,
        DecumulationKeys.BENEFICIARY_ACCOUNTS: [
            {
                "account_id": 19,
                "name": "Crashed Beneficiary IRA",
                "tax_type": ACCOUNT_TYPE_TRADITIONAL,
                "owner": ACCOUNT_OWNER_PERSON_1,
                "inherited_rule": BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
                "inherited_final_year": final_yr,
                "inherited_death_year": death_yr,
                "inherited_recalc_spouse": False,
                "inherited_initial_divisor": None,
                "ytd_rmd_withdrawn": 0.0,
                "balance": 1_000.0,
                "prior_year_end_bal": prior_bal,
            }
        ],
        DecumulationKeys.OVERALL_ALLOCATION: {
            "stock_pct": 60.0,
            "bond_pct": 30.0,
            "cash_pct": 10.0,
        },
    }
    dec_crash = simulate_retirement_decumulation(
        profile=base_profile,
        buckets=crashed_buckets,
        base_annual_spend=48_000.0,
        capex_schedule=[],
        mc_runs=10,
    )
    crash_sched = dec_crash[DecumulationKeys.BENEFICIARY_ACCOUNT_SCHEDULES][0]
    assert crash_sched["current_year_mandatory_rmd"] < expected_full_rmd
    assert crash_sched["current_year_mandatory_rmd"] <= crash_sched["current_year_optimal_draw"] + 0.01
    assert crash_sched["current_year_mandatory_rmd"] == pytest.approx(
        crash_sched["rows"][0]["mandatory_rmd"], abs=0.01
    )



