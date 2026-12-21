"""
Oracle & Unit Test Suite for Pre-60 5-Year Roth Conversion Ladders, Form 8606 FIFO Ordering,
IRC §223(f) HSA Medical-First Sub-Ledger, and IRS Joint Life Table II RMDs.

Verifies:
  1. Register reconstruction in isolated `tmp_path` SQLite (`compute_portfolio_buckets`):
     `roth_contribution_basis` and `< 5`-year `initial_unseasoned_conversions` (netting internal
     Roth-to-Roth transfers, deduplicating paired `traditional -> roth` conversion mirror legs,
     applying historical Form 8606 withdrawal ordering, and excluding inherited Roth & HSA).
  2. Pre-60 5-year Roth conversion ladders in `run_tube_solve_withdrawal`:
     - Unlocked `age=52` retiree with `Taxable + roth_contrib_basis >= B_5yr(52)` executes positive
       pre-60 conversions at `$0` penalty.
     - Pre-60 retiree with `$0` liquid runway is deterred by the `10%` 5-year recapture gate.
     - Rule 72(t) SEPP-locked (`enable_sepp=True`) pre-60 owners remain strictly blocked (`0.0`).
  3. Stage-2 exact Form 8606 Part III FIFO ordering (`execute_annual_decumulation_step`):
     drains seasoned basis + matured (`>= 5`-yr) conversions first (`$0` tax, `$0` penalty), then
     `< 5`-yr `unseasoned_conversions` FIFO (`$0` income tax + `10%` IRC §408A(d)(3)(F) recapture),
     then earnings (`ordinary income + 10%` penalty); `$0` recapture once `>= 5` yrs or `age >= 60`.
  4. IRC §223(f) `HSA` medical-first sub-ledger: tax-free reimbursement of `medical_outflow` +
     `health_cost` before `Taxable` LTCG sales; untouched by non-medical spending until non-HSA
     depletion, then taxed as ordinary income + `20%` penalty `< 65` and `0%` penalty `>= 65`.
  5. IRS Joint Life Table II (`> 10`-yr younger spouse on `MFJ`) across `execute_annual_decumulation_step`,
     `solve_backward_induction`, and `run_tube_solve_withdrawal`, reverting to Table III on
     `Single`, `MFS`, `HOH`, `<= 10`-yr age gap, and after spouse death (survivor transition).
  6. Extremal corners (`{0.0, 50.0, 100.0}` `taxable_basis_pct`), all household modes (`MFJ`,
     `Single`, `MFS`, `HOH`, survivor), and `100x` rate-unit sanity (`local_tax_rate=2.5` vs `0.025`).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ebenezer.config import DecumulationKeys
from ebenezer.db.accounts_and_portfolios import create_account
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.connection import init_database
from ebenezer.db.transactions import create_transaction
from ebenezer.finance.asset_location import ASSET_LOCATION_MODE_TAX_EFFICIENT
from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_stage1_tensor import solve_backward_induction
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.tax_engine import (
    FILING_STATUS_HEAD_OF_HOUSEHOLD,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
    calculate_state_tax,
    calculate_taxable_ss,
    get_joint_life_rmd_factor,
    get_rmd_factor,
)


def test_register_reconstructs_roth_contribution_basis_and_unseasoned_conversions(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "roth_basis_recon.db"
    init_database(db_path=db_path)

    roth_1 = create_account("Roth IRA 1", "roth", owner="person_1", db_path=db_path)
    roth_2 = create_account("Roth IRA 2", "roth", owner="person_2", db_path=db_path)
    trad_1 = create_account("Traditional IRA", "traditional", owner="person_1", db_path=db_path)
    inh_roth = create_account(
        "Inherited Roth IRA",
        "roth",
        owner="person_1",
        is_inherited=True,
        inherited_rule="ten_year_no_annual",
        inherited_death_year=2022,
        inherited_final_year=2032,
        db_path=db_path,
    )
    hsa_acct = create_account("Health Savings", "hsa", owner="person_1", db_path=db_path)

    # 1. Opening + regular contributions + >= 5-year seasoned conversion (2020 -> seasoned by 2026):
    #    $40,000 opening + $7,000 contribution + $25,000 2020 conversion = $72,000 gross seasoned inflows
    create_transaction(
        roth_1["id"], "2019-03-10", "Opening Roth", 40_000.0, tx_type="opening_cash", db_path=db_path
    )
    create_transaction(
        roth_1["id"],
        "2020-06-15",
        "2020 Conversion",
        25_000.0,
        tx_type="cash_in",
        category="roth_conversion",
        db_path=db_path,
    )
    create_transaction(
        roth_2["id"],
        "2021-04-10",
        "2021 Contribution",
        7_000.0,
        tx_type="cash_in",
        category="contribution",
        db_path=db_path,
    )

    # 2. Internal Roth-to-Roth transfer ($15,000 from Roth 1 -> Roth 2) MUST net to $0 basis change!
    create_transaction(
        roth_1["id"],
        "2022-05-01",
        "Internal Roth Consolidation",
        -15_000.0,
        tx_type="transfer",
        transfer_account_id=roth_2["id"],
        db_path=db_path,
    )

    # 3. Paired Traditional -> Roth conversion transfer in 2023 ($30,000; 2026 - 2023 = 3 < 5 -> unseasoned!)
    create_transaction(
        trad_1["id"], "2019-01-02", "Opening Trad", 200_000.0, tx_type="opening_cash", db_path=db_path
    )
    create_transaction(
        trad_1["id"],
        "2023-11-20",
        "2023 Roth Conversion",
        -30_000.0,
        tx_type="transfer",
        transfer_account_id=roth_1["id"],
        db_path=db_path,
    )

    # 4. Historical external Roth withdrawal of $12,000 in 2024 drains seasoned basis ($72k -> $60k)
    create_transaction(
        roth_1["id"], "2024-02-15", "Roth Distribution", -12_000.0, tx_type="cash_out", db_path=db_path
    )

    # 5. Direct unseasoned conversion in 2025 ($18,000) + investment dividend growth ($9,500)
    create_transaction(
        roth_2["id"],
        "2025-08-10",
        "2025 Conversion",
        18_000.0,
        tx_type="cash_in",
        category="roth_conversion",
        db_path=db_path,
    )
    create_transaction(
        roth_1["id"],
        "2025-12-20",
        "Roth Dividend",
        9_500.0,
        tx_type="cash_in",
        category="dividend",
        db_path=db_path,
    )

    # 6. Inherited Roth ($50,000) and HSA ($22,000) must NOT pollute personal Roth basis!
    create_transaction(
        inh_roth["id"], "2022-07-01", "Inherited Roth", 50_000.0, tx_type="opening_cash", db_path=db_path
    )
    create_transaction(
        hsa_acct["id"], "2022-07-01", "HSA Opening", 22_000.0, tx_type="opening_cash", db_path=db_path
    )

    buckets = compute_portfolio_buckets(db_path=db_path, as_of_date="2026-06-01")
    # Personal Roth cash = 40k + 25k + 7k + 30k - 12k + 18k + 9.5k = $117,500 (+ $50k Inherited Roth = $167,500 roth_only_bal)
    assert buckets[DecumulationKeys.HSA_BAL] == pytest.approx(22_000.0, abs=0.01)
    assert buckets[DecumulationKeys.BENEFICIARY_ROTH_BAL] == pytest.approx(50_000.0, abs=0.01)
    assert buckets["roth_only_bal"] == pytest.approx(167_500.0, abs=0.01)
    assert buckets["roth_contribution_basis"] == pytest.approx(60_000.0, abs=0.01)
    assert buckets["initial_unseasoned_conversions"] == [[2023, 30_000.0], [2025, 18_000.0]]

    # 7. Now test a large withdrawal of $70,000 in 2026-07-01: drains all $60k seasoned + $10k of 2023 FIFO slot!
    create_transaction(
        roth_1["id"], "2026-07-01", "Large Pre-60 Draw", -70_000.0, tx_type="cash_out", db_path=db_path
    )
    buckets_after = compute_portfolio_buckets(db_path=db_path, as_of_date="2026-08-01")
    assert buckets_after["roth_contribution_basis"] == pytest.approx(0.0, abs=0.01)
    assert buckets_after["initial_unseasoned_conversions"] == [[2023, 20_000.0], [2025, 18_000.0]]


def test_pre60_roth_conversion_ladder_with_runway_vs_no_runway_vs_sepp_lock() -> None:
    # 1. Unlocked age-52 retiree WITH $450k liquid/seasoned runway >= B_5yr(52) ($4 * $48k = $192k)
    rows_with_runway = run_tube_solve_withdrawal(
        trad_bal=1_100_000.0,
        roth_bal=150_000.0,
        cash_bal=300_000.0,
        target_spend=48_000.0,
        retirement_age=52,
        final_age=66,
        real_return=0.045,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8_500.0,
        do_conversions=True,
        avoid_medicaid_for_non_seniors=True,
        enable_sepp=False,
        taxable_basis_pct=90.0,
        state_tax_rate=0.0,
        current_year=2026,
        initial_roth_contrib_basis=150_000.0,
        silent=True,
    )
    pre60_convs_runway = sum(r.actual_conversion for r in rows_with_runway if r.age < 60)
    assert rows_with_runway[0].actual_conversion > 15_000.0
    assert pre60_convs_runway > 100_000.0
    # Zero early withdrawal or recapture penalties across the entire pre-60 ladder!
    assert all(r.roth_recapture_penalty == pytest.approx(0.0, abs=0.01) for r in rows_with_runway)
    assert all(r.penalty == pytest.approx(0.0, abs=0.01) for r in rows_with_runway)

    # 2a. Pre-60 retiree WITHOUT liquid runway (`Taxable = $0`, `roth_contrib_basis = $0`) is deterred
    #     from reckless pre-60 conversions that would immediately incur double early-distribution penalties
    rows_zero_runway = run_tube_solve_withdrawal(
        trad_bal=1_100_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=48_000.0,
        retirement_age=52,
        final_age=66,
        real_return=0.045,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8_500.0,
        do_conversions=True,
        avoid_medicaid_for_non_seniors=True,
        enable_sepp=False,
        taxable_basis_pct=100.0,
        state_tax_rate=0.0,
        current_year=2026,
        initial_roth_contrib_basis=0.0,
        silent=True,
    )
    assert rows_zero_runway[0].actual_conversion < rows_with_runway[0].actual_conversion * 0.70

    # 2b. Ceteris-paribus 10% B_5yr recapture gate isolation on identical (T=$600k, R=$175k, C=$45k):
    #     100% seasoned Roth basis ($175k + $45k >= B_5yr=$192k -> $0 recapture) converts strictly more
    #     at age 52 than 0% Roth basis ($45k < B_5yr=$192k -> 10% recapture gate active)!
    common_5yr_kw = dict(
        trad_bal=600_000.0,
        roth_bal=175_000.0,
        cash_bal=45_000.0,
        target_spend=48_000.0,
        retirement_age=52,
        final_age=62,
        real_return=0.03,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8_500.0,
        do_conversions=True,
        avoid_medicaid_for_non_seniors=True,
        enable_sepp=False,
        taxable_basis_pct=100.0,
        legacy_tax_rate=0.14,
        state_tax_rate=0.0,
        current_year=2026,
        silent=True,
    )
    rows_seasoned_cp = run_tube_solve_withdrawal(
        **common_5yr_kw, initial_roth_contrib_basis=175_000.0
    )
    rows_unseasoned_cp = run_tube_solve_withdrawal(
        **common_5yr_kw, initial_roth_contrib_basis=0.0
    )
    assert rows_unseasoned_cp[0].actual_conversion < rows_seasoned_cp[0].actual_conversion

    # 3. Rule 72(t) SEPP-locked pre-60 retiree (`enable_sepp=True`) remains strictly blocked (`0.0` conversion)
    rows_sepp = run_tube_solve_withdrawal(
        trad_bal=1_100_000.0,
        roth_bal=150_000.0,
        cash_bal=300_000.0,
        target_spend=48_000.0,
        retirement_age=52,
        final_age=62,
        real_return=0.045,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8_500.0,
        do_conversions=True,
        avoid_medicaid_for_non_seniors=True,
        enable_sepp=True,
        taxable_basis_pct=90.0,
        state_tax_rate=0.0,
        current_year=2026,
        initial_roth_contrib_basis=150_000.0,
        silent=True,
    )
    assert all(r.actual_conversion == pytest.approx(0.0, abs=1e-6) for r in rows_sepp if r.age < 60)
    assert all(r.penalty == pytest.approx(0.0, abs=0.01) for r in rows_sepp)


def test_stage2_form_8606_fifo_ordering_recapture_and_earnings_penalties() -> None:
    prof_pre60 = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="TX",
        state_tax_rate=0.0,
        birth_year=1973,  # age 53 in 2026
    )
    # Total Roth = $150,000:
    #   - $20,000 regular contrib basis
    #   - (2021, $15,000) -> 2026 - 2021 == 5 >= 5 -> matures into $35,000 total seasoned basis!
    #   - (2023, $30,000) -> unseasoned FIFO slot 1
    #   - (2025, $25,000) -> unseasoned FIFO slot 2
    #   - Remaining $60,000 = investment earnings!
    base_state = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=0.0,
        roth_bal=150_000.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
        roth_contrib_basis=20_000.0,
        unseasoned_conversions=((2021, 15_000.0), (2023, 30_000.0), (2025, 25_000.0)),
    )

    # Case A: Draw $35,000 -> drains 100% of seasoned ($20k + matured $15k 2021 slot): $0 tax, $0 penalty!
    s_a, r_a = execute_annual_decumulation_step(
        base_state,
        YearCashFlowInputs(year=2026, age=53, target_spend=35_000.0, r_trad=0.0, r_roth=0.0, r_taxable=0.0),
        prof_pre60,
    )
    verify_trajectory_invariants([r_a], prof_pre60)
    assert r_a.fed_tax == pytest.approx(0.0, abs=0.01)
    assert r_a.roth_recapture_penalty == pytest.approx(0.0, abs=0.01)
    assert r_a.penalty == pytest.approx(0.0, abs=0.01)
    assert s_a.roth_contrib_basis == pytest.approx(0.0, abs=0.01)
    assert s_a.unseasoned_conversions == ((2023, 30_000.0), (2025, 25_000.0))

    # Case B: Spend $53,000 from Roth (with $0 Taxable) -> $35,000 seasoned + $18,000 unseasoned for spend,
    #         PLUS Step 7c fixed-point draws extra unseasoned Roth to pay the 10% recapture penalty
    #         (`d_unseasoned = $18,000 / 0.90 = $20,000`, `recapture_penalty = $2,000`, `$0` income tax!)
    s_b, r_b = execute_annual_decumulation_step(
        base_state,
        YearCashFlowInputs(year=2026, age=53, target_spend=53_000.0, r_trad=0.0, r_roth=0.0, r_taxable=0.0),
        prof_pre60,
    )
    verify_trajectory_invariants([r_b], prof_pre60)
    assert r_b.fed_tax == pytest.approx(0.0, abs=0.01)  # Converted principal is ALWAYS income-tax-free!
    assert r_b.w_roth == pytest.approx(53_000.0, abs=0.01)
    assert r_b.paid_roth == pytest.approx(2_000.0, abs=0.02)
    assert r_b.roth_recapture_penalty == pytest.approx(2_000.0, abs=0.02)
    assert r_b.penalty == pytest.approx(2_000.0, abs=0.02)
    # Oldest 2023 slot ($30k) reduced by $20k -> $10k; newer 2025 slot ($25k) untouched!
    assert len(s_b.unseasoned_conversions) == 2
    assert s_b.unseasoned_conversions[0][0] == 2023
    assert s_b.unseasoned_conversions[0][1] == pytest.approx(10_000.0, abs=0.02)
    assert s_b.unseasoned_conversions[1] == (2025, 25_000.0)

    # Case C: Spend $110,000 -> drains $35k seasoned + all $55k unseasoned ($5,500 recapture) + earnings
    #         (taxed as ordinary income + 10% early distribution penalty!)
    s_c, r_c = execute_annual_decumulation_step(
        base_state,
        YearCashFlowInputs(year=2026, age=53, target_spend=110_000.0, r_trad=0.0, r_roth=0.0, r_taxable=0.0),
        prof_pre60,
    )
    verify_trajectory_invariants([r_c], prof_pre60)
    assert r_c.roth_recapture_penalty == pytest.approx(5_500.0, abs=0.01)
    earnings_drawn_c = (r_c.w_roth + r_c.paid_roth) - 90_000.0
    assert earnings_drawn_c > 25_000.0
    assert r_c.penalty == pytest.approx(5_500.0 + 0.10 * earnings_drawn_c, abs=0.02)
    assert r_c.fed_tax > 500.0  # Earnings above $16,100 standard deduction taxed as ordinary income!
    assert s_c.unseasoned_conversions == ()

    # Case D: Once owner reaches age >= 60, even a 1-year-old conversion + earnings draws at $0 tax & $0 penalty!
    prof_60 = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="TX",
        state_tax_rate=0.0,
        birth_year=1966,  # age 60 in 2026
    )
    s_d, r_d = execute_annual_decumulation_step(
        base_state,
        YearCashFlowInputs(year=2026, age=60, target_spend=140_000.0, r_trad=0.0, r_roth=0.0, r_taxable=0.0),
        prof_60,
    )
    verify_trajectory_invariants([r_d], prof_60)
    assert r_d.roth_recapture_penalty == pytest.approx(0.0, abs=0.01)
    assert r_d.penalty == pytest.approx(0.0, abs=0.01)
    assert r_d.fed_tax == pytest.approx(0.0, abs=0.01)


def test_hsa_medical_first_subledger_and_nonmedical_depletion_penalties() -> None:
    # 1. Medical-first offset: HSA pays `medical_outflow` ($6,000) + `health_cost` tax-free before Taxable
    #    (0% basis -> 100% LTCG!) is sold, while non-medical spending ($34,000) leaves remaining HSA intact!
    prof_62 = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=10_000.0,
        avoid_medicaid=True,
        birth_year=1964,
    )
    state_with_hsa = AccountState.from_balances(
        trad_bal=0.0,
        roth_bal=0.0,
        taxable_bal=200_000.0,
        taxable_basis_pct=0.0,
        hsa_bal=40_000.0,
    )
    state_no_hsa = AccountState.from_balances(
        trad_bal=0.0,
        roth_bal=0.0,
        taxable_bal=240_000.0,
        taxable_basis_pct=0.0,
        hsa_bal=0.0,
    )
    yr_in = YearCashFlowInputs(
        year=2026,
        age=62,
        target_spend=40_000.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        taxable_interest=0.0,
        medical_outflow=6_000.0,
    )
    next_hsa, row_hsa = execute_annual_decumulation_step(state_with_hsa, yr_in, prof_62)
    _, row_nohsa = execute_annual_decumulation_step(state_no_hsa, yr_in, prof_62)
    verify_trajectory_invariants([row_hsa], prof_62)

    assert row_hsa.w_hsa == pytest.approx(6_000.0, abs=0.01)
    assert row_hsa.w_taxable == pytest.approx(34_000.0, abs=0.01)
    assert row_hsa.paid_hsa == pytest.approx(row_hsa.health_cost, abs=0.01)
    assert row_hsa.hsa_nonmedical_draw == pytest.approx(0.0, abs=0.01)
    assert row_hsa.penalty == pytest.approx(0.0, abs=0.01)
    # HSA tax-free medical reimbursement avoids realizing LTCG on Taxable!
    assert row_hsa.realized_ltcg < row_nohsa.realized_ltcg - 5_500.0
    assert next_hsa.hsa_bal == pytest.approx(40_000.0 - row_hsa.w_hsa - row_hsa.paid_hsa, abs=0.01)

    # 2. Non-HSA depletion fallback at age 58 (< 65): ordinary income + 20% IRC §223(f)(4)(A) penalty!
    prof_58 = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        birth_year=1968,
    )
    only_hsa = AccountState.from_balances(
        trad_bal=0.0, roth_bal=0.0, taxable_bal=0.0, hsa_bal=60_000.0
    )
    s_58, r_58 = execute_annual_decumulation_step(
        only_hsa,
        YearCashFlowInputs(year=2026, age=58, target_spend=30_000.0, r_trad=0.0, r_roth=0.0, r_taxable=0.0),
        prof_58,
    )
    verify_trajectory_invariants([r_58], prof_58)
    assert r_58.hsa_nonmedical_draw == pytest.approx(r_58.w_hsa + r_58.paid_hsa, abs=0.01)
    assert r_58.hsa_nonmedical_draw > 38_000.0
    assert r_58.penalty == pytest.approx(0.20 * r_58.hsa_nonmedical_draw, abs=0.02)
    assert r_58.fed_tax > 2_000.0
    assert s_58.hsa_bal == pytest.approx(60_000.0 - r_58.hsa_nonmedical_draw, abs=0.01)

    # 3. Non-HSA depletion fallback at age 67 (>= 65): ordinary income + 0% penalty!
    prof_67 = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        birth_year=1959,
    )
    _, r_67 = execute_annual_decumulation_step(
        only_hsa,
        YearCashFlowInputs(year=2026, age=67, target_spend=30_000.0, r_trad=0.0, r_roth=0.0, r_taxable=0.0),
        prof_67,
    )
    verify_trajectory_invariants([r_67], prof_67)
    assert r_67.hsa_nonmedical_draw > 31_000.0
    assert r_67.penalty == pytest.approx(0.0, abs=0.01)
    assert r_67.fed_tax > 500.0


def test_joint_life_table_ii_rmd_on_younger_spouse_mfj_and_table_iii_reversion() -> None:
    # Owner age 76, spouse age 60 (16 years younger > 10) on MFJ
    f_ii = get_joint_life_rmd_factor(76, 60, is_mfj=True)
    f_iii = get_rmd_factor(76)
    assert f_ii > f_iii + 3.0  # IRS Table II (28.0) > Table III (23.7)

    trad_0 = 1_000_000.0
    expected_rmd_ii = trad_0 / f_ii
    expected_rmd_iii = trad_0 / f_iii

    # 1. Step & DP solver on MFJ with 16-year younger spouse (spouse_end_age=76 -> spouse dies after Year 0!)
    rows_mfj_ii = run_tube_solve_withdrawal(
        trad_bal=trad_0,
        roth_bal=50_000.0,
        cash_bal=100_000.0,
        target_spend=30_000.0,
        retirement_age=76,
        final_age=79,
        real_return=0.0,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="TX",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        market_premium=0.0,
        spouse_age_diff=-16,
        younger_spouse_trad_share=0.0,
        do_conversions=False,
        state_tax_rate=0.0,
        current_year=2026,
        birth_year=1950,
        spouse_birth_year=1966,
        spouse_end_age=60,  # Spouse alive at age 60 (Year 0), deceased at Year 1 (owner age 77)!
        silent=True,
    )
    # Year 0 (both alive, 16-yr gap): Joint Life Table II RMD!
    assert rows_mfj_ii[0].personal_forced_rmd == pytest.approx(expected_rmd_ii, abs=0.02)
    # Year 1 (survivor transition after spouse death): reverts to Uniform Lifetime Table III at age 77!
    expected_yr1_iii = rows_mfj_ii[0].trad_bal / get_rmd_factor(77)
    assert rows_mfj_ii[1].personal_forced_rmd == pytest.approx(expected_yr1_iii, abs=0.02)

    # 2. Direct Stage-1 3D tensor parity on Table II
    s1 = solve_backward_induction(
        retirement_age=76,
        final_age=78,
        target_spend=30_000.0,
        real_return=0.0,
        ss_benefit=25_000.0,
        ss_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        younger_spouse_trad_share=0.0,
        household_size=2,
        state="TX",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        market_premium=0.0,
        spouse_age_diff=-16,
        cash_percent_cash=0.0,
        avoid_medicaid=False,
        legacy_tax_rate=0.24,
        do_conversions=False,
        current_year=2026,
        birth_year=1950,
        spouse_birth_year=1966,
        grid_max_trad=1_000_000.0,
        grid_max_roth=100_000.0,
        grid_max_cash=100_000.0,
        grid_step_trad=500_000.0,
        grid_step_roth=100_000.0,
        grid_step_cash=100_000.0,
    )
    # At (T=$1,000,000, R=$100,000, C=$100,000) with $0 conversions and $25k SS at age 76 (>= 65),
    # Form 1040 AGI / IRMAA MAGI = IRC §86 taxable SS + Table II RMD!
    expected_taxable_ss_ii = calculate_taxable_ss(
        expected_rmd_ii, 25_000.0, FILING_STATUS_MARRIED_JOINT, tax_year=2026
    )
    assert s1["policy_tables"][76][-1, -1, -1] == pytest.approx(
        expected_taxable_ss_ii + expected_rmd_ii, abs=1.0
    )

    # 3. Single, MFS, HOH, and MFJ with <= 10-year spouse gap all use Table III
    for fs, sp_diff in (
        (FILING_STATUS_SINGLE, -16),
        (FILING_STATUS_MARRIED_SEP, -16),
        (FILING_STATUS_HEAD_OF_HOUSEHOLD, -16),
        (FILING_STATUS_MARRIED_JOINT, -8),
    ):
        rows_iii = run_tube_solve_withdrawal(
            trad_bal=trad_0,
            roth_bal=50_000.0,
            cash_bal=100_000.0,
            target_spend=30_000.0,
            retirement_age=76,
            final_age=78,
            real_return=0.0,
            ss_benefit=25_000.0,
            ss_benefit_start_age=67,
            household_size=2 if fs == FILING_STATUS_MARRIED_JOINT else 1,
            state="TX",
            filing_status=fs,
            market_premium=0.0,
            spouse_age_diff=sp_diff,
            younger_spouse_trad_share=0.0,
            do_conversions=False,
            state_tax_rate=0.0,
            current_year=2026,
            birth_year=1950,
            silent=True,
        )
        assert rows_iii[0].personal_forced_rmd == pytest.approx(expected_rmd_iii, abs=0.02)


def test_100x_local_tax_rate_unit_sanity() -> None:
    # 100x rate-unit sanity: `local_tax_rate` is strictly percentage points in `[0.0, 100.0]`
    # (`2.5` == `2.5%` = `0.025` decimal, `0.5` == `0.5%` = `0.005` decimal — never `250%` or `50%`!),
    # while `state_tax_rate` (`4.4` vs `0.044`) stays invariant on progressive state brackets.
    base_ny = calculate_state_tax(100_000.0, state="NY", filing_status=FILING_STATUS_SINGLE, local_tax_rate=0.0)
    tax_ny_25 = calculate_state_tax(100_000.0, state="NY", filing_status=FILING_STATUS_SINGLE, local_tax_rate=2.5)
    tax_ny_05 = calculate_state_tax(100_000.0, state="NY", filing_status=FILING_STATUS_SINGLE, local_tax_rate=0.5)
    # NY single standard deduction is $8,000 -> taxable base = $92,000:
    #   +2.5% local adds exact 0.025 * $92,000 = $2,300.00 (NOT $230,000!)
    #   +0.5% local adds exact 0.005 * $92,000 = $460.00 (NOT $46,000!)
    assert (tax_ny_25 - base_ny) == pytest.approx(92_000.0 * 0.025, abs=0.01)
    assert (tax_ny_05 - base_ny) == pytest.approx(92_000.0 * 0.005, abs=0.01)
    with pytest.raises(ValueError):
        calculate_state_tax(100_000.0, state="NY", filing_status=FILING_STATUS_SINGLE, local_tax_rate=105.0)

    rows_pct = run_tube_solve_withdrawal(
        trad_bal=500_000.0,
        roth_bal=100_000.0,
        cash_bal=150_000.0,
        target_spend=55_000.0,
        retirement_age=63,
        final_age=67,
        real_return=0.04,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        do_conversions=True,
        state_tax_rate=4.4,
        local_tax_rate=2.5,
        current_year=2026,
        silent=True,
    )
    rows_dec = run_tube_solve_withdrawal(
        trad_bal=500_000.0,
        roth_bal=100_000.0,
        cash_bal=150_000.0,
        target_spend=55_000.0,
        retirement_age=63,
        final_age=67,
        real_return=0.04,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        do_conversions=True,
        state_tax_rate=0.044,
        local_tax_rate=2.5,
        current_year=2026,
        silent=True,
    )
    for rp, rd in zip(rows_pct, rows_dec):
        assert rp.state_tax == pytest.approx(rd.state_tax, abs=0.01)
        assert rp.total_tax == pytest.approx(rd.total_tax, abs=0.01)
        assert rp.total_bal == pytest.approx(rd.total_bal, abs=0.01)


@pytest.mark.parametrize(
    ("fs", "has_p", "sp_end"),
    [
        (FILING_STATUS_MARRIED_JOINT, True, 85),
        (FILING_STATUS_MARRIED_JOINT, True, 57),  # Survivor transition during pre-60 ladder
        (FILING_STATUS_SINGLE, False, None),
        (FILING_STATUS_MARRIED_SEP, True, 85),  # Single-filer folding of residual person_2
        (FILING_STATUS_HEAD_OF_HOUSEHOLD, False, None),
    ],
)
def test_household_modes_and_basis_corners(
    fs: str,
    has_p: bool,
    sp_end: int | None,
) -> None:
    for basis_frac in (0.0, 0.5, 1.0):
        profile = {
            DecumulationKeys.AGE: 55,
            DecumulationKeys.BIRTH_YEAR: 1971,
            DecumulationKeys.RETIREMENT_AGE: 55,
            DecumulationKeys.PLAN_END_AGE: 65,
            DecumulationKeys.IS_RETIRED: True,
            DecumulationKeys.HAS_PARTNER: has_p,
            DecumulationKeys.SPOUSE_AGE: 53,
            DecumulationKeys.SPOUSE_BIRTH_YEAR: 1973,
            DecumulationKeys.SPOUSE_RETIREMENT_AGE: 53,
            DecumulationKeys.SPOUSE_PLAN_END_AGE: sp_end if sp_end is not None else 65,
            DecumulationKeys.SPOUSE_IS_RETIRED: True,
            DecumulationKeys.FILING_STATUS: fs,
            DecumulationKeys.HOUSEHOLD_SIZE: 2 if fs == FILING_STATUS_MARRIED_JOINT else 1,
            DecumulationKeys.STATE: "CO",
            DecumulationKeys.STATE_TAX_RATE: 4.4,
            DecumulationKeys.SS_ANNUAL_FRA: 28_000.0,
            DecumulationKeys.SS_CLAIM_AGE: 67,
            DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 18_000.0,
            DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 67,
            DecumulationKeys.ACA_BENCHMARK_PREMIUM: 10_000.0,
            DecumulationKeys.PRIOR_2YR_MAGI: 60_000.0,
            DecumulationKeys.PRIOR_1YR_MAGI: 60_000.0,
            DecumulationKeys.SPENDING_POLICY: DecumulationKeys.SPENDING_POLICY_FIXED,
            "asset_location_mode": ASSET_LOCATION_MODE_TAX_EFFICIENT,
            "equity_dividend_yield_dec": 0.015,
        }
        buckets = {
            DecumulationKeys.TRAD_BAL: 600_000.0,
            DecumulationKeys.PERSON_1_TRAD_BAL: 400_000.0,
            DecumulationKeys.PERSON_2_TRAD_BAL: 200_000.0,
            DecumulationKeys.ROTH_BAL: 120_000.0,
            "roth_only_bal": 95_000.0,
            DecumulationKeys.HSA_BAL: 25_000.0,
            "roth_contribution_basis": 65_000.0,
            "initial_unseasoned_conversions": [[2024, 20_000.0]],
            DecumulationKeys.TAXABLE_BAL: 200_000.0,
            DecumulationKeys.CASH_BAL: 20_000.0,
            DecumulationKeys.TAXABLE_BASIS_TOTAL: 200_000.0 * basis_frac,
            DecumulationKeys.OVERALL_ALLOCATION: {
                DecumulationKeys.STOCK_PCT: 60.0,
                DecumulationKeys.BOND_PCT: 30.0,
                DecumulationKeys.CASH_PCT: 10.0,
            },
        }
        res = simulate_lifecycle_trajectories(
            profile=profile,
            buckets=buckets,
            base_annual_spend=48_000.0,
            capex_schedule=[],
            real_return=0.045,
            volatility=0.10,
            enable_roth_conversions=True,
            mc_runs=20,
            current_year=2026,
        )
        assert len(res.trajectory_rows) >= 10
        assert res.summary.solvency_passed
        assert res.trajectory_rows[0].start_hsa_bal == pytest.approx(25_000.0, abs=0.01)


def test_hsa_medicaid_cliff_crossing_rebalances_medical_cap_and_conserves_cash() -> None:
    """
    Verifies that when initial Step 7a-0 tentatively draws `paid_hsa_med` below a downward Medicaid
    cliff (`health_cost == full market premium`) and subsequent Step 7d or Step 7e draws ordinary
    income across the Medicaid threshold (`health_cost` drops sharply due to ACA §36B subsidies),
    `paid_hsa_med` contracts to the final statutory `health_cost + medical_outflow` ceiling under
    IRC §223(f) and double-entry cash conservation (`sources == uses`) holds to `$0.00`.
    """
    prof = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=11_200.0,
        avoid_medicaid=False,
        birth_year=1980,
        spouse_birth_year=1982,
    )
    # Non-expansion state (TX) downward Medicaid cliff at 100% FPL where Step 7e non-medical HSA crosses cliff
    prof_tx = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="TX",
        state_tax_rate=0.0,
        per_person_aca_premium=11_200.0,
        avoid_medicaid=False,
        birth_year=1965,
        spouse_birth_year=1967,
    )
    for active_prof, trad_init in ((prof, 80_000.0), (prof_tx, 20_500.0)):
        st = AccountState(
            trad_primary_bal=0.0,
            trad_younger_bal=trad_init,
            roth_bal=18_000.0,
            hsa_bal=45_000.0,
            roth_contrib_basis=0.0,
            unseasoned_conversions=((2025, 18_000.0),),
            taxable_bal=0.0,
            taxable_basis=0.0,
        )
        yi = YearCashFlowInputs(
            year=2026,
            age=61,
            spouse_age=59,
            target_spend=37_500.0,
            ss_income=0.0,
            pension_income=0.0,
            supplemental_income=0.0,
            nontaxable_inflow=0.0,
            planned_conversion=0.0,
            r_trad=0.0,
            r_roth=0.0,
            r_taxable=0.0,
        )
        _, row = execute_annual_decumulation_step(st, yi, active_prof)
        verify_trajectory_invariants([row], active_prof)
        tax_free_hsa_used = (row.w_hsa + row.paid_hsa) - row.hsa_nonmedical_draw
        assert tax_free_hsa_used <= row.health_cost + 1e-3

