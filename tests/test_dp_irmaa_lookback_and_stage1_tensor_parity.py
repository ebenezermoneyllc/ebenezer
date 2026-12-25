"""
Phase 3 optimizer & cliff-settlement regression suite:
  H-D (Item 11): 2-year Medicare IRMAA lookback in Bellman DP (`dp_stage1_tensor.py`, `dp_backward_optimizer.py`).
  M-1 (Item 12): Stage-1 tensor parity with Step engine on mixed-age 10% spillover penalty,
                 SEPP excess withdrawal solvency/penalty, per-owner RMDs, taxable interest, and LTCG.
  M-2 (Item 13): Cliff-safe smallest-valid-root settlement in Step 7d & Step 7a (`decumulation_step.py`).
"""
from ebenezer.finance.date_utils import eastern_today


import pytest

from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_stage1_tensor import (
    generate_backward_magi_candidates,
    solve_backward_induction,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT as MFJ,
    FILING_STATUS_SINGLE as SINGLE,
    IRMAA_TIERS,
    MARGIN,
    calculate_ss_taxable_amount,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)

CURRENT_YEAR = eastern_today().year


# ============================================================================
# Item 11 (H-D): 2-Year Medicare IRMAA Lookback in Bellman DP
# ============================================================================
def test_hd_candidates_emit_2yr_lookback_irmaa_cliffs_before_medicare_enrollment():
    # 1. Single retiree at age 63 (turns 65 in t + 2): must emit Single IRMAA cliffs
    cands_single_63 = generate_backward_magi_candidates(
        age=63,
        trad_grown=600_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=50_000.0,
        filing_status=SINGLE,
        household_size=1,
        state="FL",
        market_premium=0.0,
        tax_year=CURRENT_YEAR,
    )
    assert round(IRMAA_TIERS[SINGLE][0] - MARGIN, 2) in cands_single_63
    assert round(IRMAA_TIERS[SINGLE][1] - MARGIN, 2) in cands_single_63

    # 2. Mixed-age MFJ where Primary is 60 and Spouse is 63 (spouse_age_diff = +3 -> Spouse turns 65 in t + 2)
    cands_mixed_60_63 = generate_backward_magi_candidates(
        age=60,
        trad_grown=900_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=60_000.0,
        filing_status=MFJ,
        household_size=2,
        state="FL",
        spouse_age_diff=3,
        market_premium=0.0,
        tax_year=CURRENT_YEAR,
    )
    assert round(IRMAA_TIERS[MFJ][0] - MARGIN, 2) in cands_mixed_60_63

    # 3. Age 63 receiving $30,000 early Social Security: reporting `row.magi` at age < 65 is `aca_magi`
    # (`gross_ord + 100% * ss`), whereas year t + 2 IRMAA tests `row.agi` (`gross_ord + taxable_ss`).
    # At `agi = 218,000 - MARGIN`, `taxable_ss = 0.85 * 30,000 = 25,500`, so `aca_magi = agi + 4,500`.
    ss_early = 30_000.0
    target_agi = IRMAA_TIERS[MFJ][0] - MARGIN
    taxable_ss = calculate_ss_taxable_amount(ss_early, target_agi, MFJ)
    expected_reporting_magi = round(target_agi + (ss_early - taxable_ss), 2)
    cands_early_ss_63 = generate_backward_magi_candidates(
        age=63,
        trad_grown=900_000.0,
        cash_growth=0.0,
        ss_this_year=ss_early,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=60_000.0,
        filing_status=MFJ,
        household_size=2,
        state="FL",
        market_premium=0.0,
        tax_year=CURRENT_YEAR,
    )
    assert expected_reporting_magi in cands_early_ss_63


def test_hd_dp_avoids_2yr_lookback_irmaa_cliff_at_ages_63_64_and_maximizes_terminal_wealth():
    """
    MFJ couple both age 63 retiring at 63 through 68 (`0%` return, `FL`, `legacy_tax_rate = 0.24`,
    `$2,000,000` Traditional, `$500,000` Cash at 100% basis, `$60,000` spend, `$0` ACA).
    Converting inside the `22%` MFJ bracket above `$218,000` (`$218,000 .. $243,600`) saves at most
    `2% * $25,600 = $512` of tax vs `24%` legacy, while crossing `$218,000` at ages 63, 64, or 65
    triggers `2 * $1,148.40 = $2,296.80` of Medicare IRMAA two years later (ages 65, 66, 67).
    The 2-year-lookback-aware Bellman DP must cap AGI `<= $218,000` at ages 63, 64, and 65 (incurring
    `$0` IRMAA across the entire horizon) while converting above `$218,000` in ages 66–67 where
    `age + 2 >= final_age` triggers no in-horizon IRMAA.
    """
    rows = run_tube_solve_withdrawal(
        trad_bal=2_000_000.0,
        roth_bal=0.0,
        cash_bal=500_000.0,
        target_spend=60_000.0,
        retirement_age=63,
        final_age=68,
        real_return=0.0,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="FL",
        filing_status=MFJ,
        market_premium=0.0,
        do_conversions=True,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.24,
        prior_2yr_magi=60_000.0,
        prior_1yr_magi=60_000.0,
        current_year=CURRENT_YEAR,
        inflation_rate=0.0,
    )
    by_age = {r.age: r for r in rows}
    assert by_age[63].agi <= IRMAA_TIERS[MFJ][0]
    assert by_age[64].agi <= IRMAA_TIERS[MFJ][0]
    assert by_age[65].agi <= IRMAA_TIERS[MFJ][0]
    assert sum(r.irmaa_cost for r in rows) == pytest.approx(0.0, abs=0.01)

    # Ages 66 and 67 have `age + 2 >= final_age (68)`, so no future IRMAA applies:
    # DP should convert up to top of the 22% MFJ bracket (> $240,000 AGI).
    assert by_age[66].agi > 240_000.0
    assert by_age[67].agi > 240_000.0

    hvf = float(roth_inheritance_value_factor(0.0, 0.24, years=10))
    term_at = float(
        terminal_after_tax_value(
            rows[-1].trad_bal, rows[-1].roth_bal, rows[-1].taxable_bal, 0.24, hvf
        )
    )
    # Strictly beats the lag-blind $1,799,055.00 baseline by > $3,000!
    assert term_at > 1_802_000.0


# ============================================================================
# Item 12 (M-1): Stage-1 Tensor Parity with Step Engine
# ============================================================================
def test_m1_stage1_mixed_age_spillover_penalty_parity_with_step_engine():
    """
    Mixed-age MFJ couple: Primary age 62 (>= 60, owns 25% = $100k of $400k Trad),
    Spouse age 54 (< 60, owns 75% = $300k of $400k Trad), Roth = $0, Cash = $0,
    target_spend = $140,000, do_conversions = True.
    Funding $140k spend + taxes exhausts Primary's $100k IRA and spills > $60k into
    Spouse's pre-60 IRA, incurring > $6,000 of 10% IRC §72(t)(1) penalty even though
    `eff_do_conversions` is True.
    """
    s1 = solve_backward_induction(
        retirement_age=62,
        final_age=63,
        target_spend=140_000.0,
        real_return=0.0,
        ss_benefit=0.0,
        ss_start_age=67,
        household_size=2,
        state="FL",
        filing_status=MFJ,
        market_premium=0.0,
        spouse_age_diff=-8,
        younger_spouse_trad_share=0.75,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.0,
        grid_max_trad=600_000.0,
        grid_max_roth=200_000.0,
        grid_max_cash=200_000.0,
        grid_step_trad=200_000.0,
        grid_step_roth=200_000.0,
        grid_step_cash=200_000.0,
        do_conversions=True,
        current_year=CURRENT_YEAR,
        state_tax_rate=0.0,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
    )
    prof = TaxPlanningProfile(
        filing_status=MFJ,
        household_size=2,
        state="FL",
        spouse_age_diff=-8,
        younger_spouse_trad_share=0.75,
        legacy_tax_rate=0.0,
        birth_year=CURRENT_YEAR - 62,
        spouse_birth_year=CURRENT_YEAR - 54,
        inflation_rate=0.0,
    )
    st = AccountState.from_balances(
        trad_bal=400_000.0,
        roth_bal=0.0,
        taxable_bal=0.0,
        taxable_basis_pct=100.0,
        is_mfj=True,
        younger_spouse_trad_share=0.75,
    )
    _, step_row = execute_annual_decumulation_step(
        st, YearCashFlowInputs(year=CURRENT_YEAR, age=62, spouse_age=54, target_spend=140_000.0), prof
    )
    assert step_row.penalty > 6_000.0
    tensor_val = float(s1["value_tables"][62][2, 0, 0])  # grid_trad[2] == $400,000
    assert tensor_val == pytest.approx(step_row.total_bal, abs=250.0)


def test_m1_stage1_sepp_excess_withdrawal_solvency_and_penalty_parity():
    """
    Single retiree age 50 with `enable_sepp=True`, `$400,000` Traditional (`sepp_limit ~ $24,132`),
    `$0` Roth, `$0` Taxable, and `$45,000` spend (`> sepp_limit`).
    `execute_annual_decumulation_step` withdraws above `sepp_limit` with the 10% excess penalty
    and remains solvent (`~$347k` ending balance); Stage 1 must NOT clamp `trad_w` at `sepp_limit`
    and falsely mark the `$400,000` node insolvent!
    """
    s1 = solve_backward_induction(
        retirement_age=50,
        final_age=51,
        target_spend=45_000.0,
        real_return=0.0,
        ss_benefit=0.0,
        ss_start_age=67,
        household_size=1,
        state="FL",
        filing_status=SINGLE,
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.0,
        grid_max_trad=600_000.0,
        grid_max_roth=200_000.0,
        grid_max_cash=200_000.0,
        grid_step_trad=200_000.0,
        grid_step_roth=200_000.0,
        grid_step_cash=200_000.0,
        enable_sepp=True,
        initial_trad_for_sepp=400_000.0,
        do_conversions=False,
        current_year=CURRENT_YEAR,
        state_tax_rate=0.0,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
    )
    prof = TaxPlanningProfile(
        filing_status=SINGLE,
        household_size=1,
        state="FL",
        enable_sepp=True,
        legacy_tax_rate=0.0,
        birth_year=CURRENT_YEAR - 50,
        inflation_rate=0.0,
    )
    from ebenezer.finance.tax_engine import build_owner_sepp_schedule

    prim_sepp = build_owner_sepp_schedule(400_000.0, 50, enable_sepp=True)
    st = AccountState.from_balances(trad_bal=400_000.0, roth_bal=0.0, taxable_bal=0.0)
    _, step_row = execute_annual_decumulation_step(
        st,
        YearCashFlowInputs(
            year=CURRENT_YEAR, age=50, target_spend=45_000.0, primary_sepp_schedule=prim_sepp
        ),
        prof,
    )
    assert not step_row.depleted
    assert step_row.penalty > 4_500.0
    tensor_val = float(s1["value_tables"][50][2, 0, 0])  # grid_trad[2] == $400,000
    assert tensor_val == pytest.approx(step_row.total_bal, abs=250.0)


def test_m1_stage1_rmd_taxable_interest_and_ltcg_parity_with_step_engine():
    # Subcase A: Age 76 RMD + taxable interest ($2M Trad, $400k Cash at 50% basis, 50% cash yield)
    s1_rmd = solve_backward_induction(
        retirement_age=76,
        final_age=77,
        target_spend=40_000.0,
        real_return=0.04,
        ss_benefit=36_000.0,
        ss_start_age=67,
        household_size=1,
        state="CO",
        filing_status=SINGLE,
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.50,
        legacy_tax_rate=0.0,
        grid_max_trad=2_000_000.0,
        grid_max_roth=400_000.0,
        grid_max_cash=1_000_000.0,
        grid_step_trad=500_000.0,
        grid_step_roth=200_000.0,
        grid_step_cash=200_000.0,
        do_conversions=False,
        current_year=CURRENT_YEAR,
        state_tax_rate=4.4,
        taxable_basis_pct=50.0,
        inflation_rate=0.0,
    )
    prof_rmd = TaxPlanningProfile(
        filing_status=SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        cash_percent_cash=0.50,
        legacy_tax_rate=0.0,
        birth_year=1950,
        inflation_rate=0.0,
    )
    st_rmd = AccountState.from_balances(
        trad_bal=2_000_000.0, roth_bal=0.0, taxable_bal=400_000.0, taxable_basis_pct=50.0
    )
    _, row_rmd = execute_annual_decumulation_step(
        st_rmd,
        YearCashFlowInputs(
            year=CURRENT_YEAR,
            age=76,
            target_spend=40_000.0,
            ss_income=36_000.0,
            r_trad=0.04,
            r_roth=0.04,
            r_taxable=0.04,
            lookback_magi=40_000.0,
        ),
        prof_rmd,
    )
    assert float(s1_rmd["value_tables"][76][4, 0, 2]) == pytest.approx(row_rmd.total_bal, abs=250.0)

    # Subcase B: Age 62 low-basis Taxable LTCG ($500k Trad, $100k Cash at 20% basis) + ACA cliff
    s1_ltcg = solve_backward_induction(
        retirement_age=62,
        final_age=63,
        target_spend=50_000.0,
        real_return=0.0,
        ss_benefit=0.0,
        ss_start_age=67,
        household_size=1,
        state="CO",
        filing_status=SINGLE,
        market_premium=9_000.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.24,
        grid_max_trad=1_000_000.0,
        grid_max_roth=500_000.0,
        grid_max_cash=500_000.0,
        grid_step_trad=250_000.0,
        grid_step_roth=100_000.0,
        grid_step_cash=100_000.0,
        do_conversions=True,
        current_year=CURRENT_YEAR,
        state_tax_rate=4.4,
        taxable_basis_pct=20.0,
        inflation_rate=0.0,
    )
    prof_ltcg = TaxPlanningProfile(
        filing_status=SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=9_000.0,
        legacy_tax_rate=0.24,
        birth_year=CURRENT_YEAR - 62,
        inflation_rate=0.0,
    )
    st_ltcg = AccountState.from_balances(
        trad_bal=500_000.0, roth_bal=0.0, taxable_bal=100_000.0, taxable_basis_pct=20.0
    )
    best_step_at = max(
        float(terminal_after_tax_value(r.trad_bal, r.roth_bal, r.taxable_bal, 0.24, 1.0))
        for preserve_su, tw_cands in (
            (False, (0.0,)),
            (True, tuple(float(w) for w in range(0, 75_001, 500))),
        )
        for tw_v in tw_cands
        for conv in (range(0, 100_001, 500) if tw_v == 0.0 else (0,))
        for _, r in [
            execute_annual_decumulation_step(
                st_ltcg,
                YearCashFlowInputs(
                    year=CURRENT_YEAR,
                    age=62,
                    target_spend=50_000.0,
                    planned_conversion=float(conv),
                    planned_trad_withdrawal=tw_v,
                    preserve_taxable_for_stepup=preserve_su,
                ),
                prof_ltcg,
            )
        ]
        if not r.depleted
    )
    assert float(s1_ltcg["value_tables"][62][2, 0, 1]) == pytest.approx(best_step_at, abs=500.0)
    # Policy MAGI must recognize the >= $40,000 of realized LTCG and target below 400% FPL ($63,840)
    assert 40_000.0 < float(s1_ltcg["policy_tables"][62][2, 0, 1]) <= 63_840.0


# ============================================================================
# Item 13 (M-2): Cliff-Safe Smallest-Root Settlement in Step 7d & Step 7a
# ============================================================================
def test_m2_step_7d_finds_smallest_root_below_aca_400_fpl_cliff():
    """
    Single age 62 in FL (`400% FPL = $63,840`), `$500,000` Traditional, `$0` Roth/Taxable,
    `$50,000` spend, `$12,000` ACA benchmark premium.
    True smallest Traditional settlement draw is `$11,276.27` (`aca_magi = $61,276.27 < $63,840`,
    preserving `$5,896.88` of ACA subsidy). Naive full-range `[unpaid, max_draw]` bisection
    probes across `$63,840`, sees negative net yield right above the cliff, discards the lower
    sub-interval, and jumps to `$18,166.67` (`$0` subsidy).
    """
    prof = TaxPlanningProfile(
        filing_status=SINGLE,
        household_size=1,
        state="FL",
        state_tax_rate=0.0,
        per_person_aca_premium=12_000.0,
        birth_year=CURRENT_YEAR - 62,
        inflation_rate=0.0,
    )
    st = AccountState(
        trad_primary_bal=500_000.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
    )
    _, row = execute_annual_decumulation_step(
        st, YearCashFlowInputs(year=CURRENT_YEAR, age=62, target_spend=50_000.0), prof
    )
    assert row.aca_magi < 63_840.0
    assert row.aca_subsidy > 5_800.0
    assert row.paid_trad == pytest.approx(11_276.27, abs=0.05)
    verify_trajectory_invariants([row], prof)


def test_m2_step_7a_finds_smallest_root_across_medicaid_and_aca_400_fpl_cliffs():
    """
    3-person MFJ household in CO (`138% FPL = $37,701.60`, `400% FPL = $109,280.00`),
    `$37,000` supplemental income matching `$37,000` spend (`aca_magi = $37,000`, just `$701.60`
    below 138% FPL), `$0` Traditional/Roth, `$150,000` Taxable at `0%` basis, `$25,000` per-person
    ACA premium (`$75,000` unsubsidized).
    Selling `~$1,223` of `0%`-basis Taxable crosses `138% FPL`, activating `~$73,800` of ACA
    subsidies and settling the entire tax + healthcare bill well below `400% FPL` (`~$1,223` total
    draw instead of jumping past `400% FPL` to `$79,174.90`!).
    """
    prof = TaxPlanningProfile(
        filing_status=MFJ,
        household_size=3,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=25_000.0,
        avoid_medicaid=True,
        birth_year=CURRENT_YEAR - 62,
        inflation_rate=0.0,
    )
    st = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=150_000.0,
        taxable_basis=0.0,
    )
    _, row = execute_annual_decumulation_step(
        st,
        YearCashFlowInputs(
            year=CURRENT_YEAR,
            age=62,
            spouse_age=62,
            target_spend=37_000.0,
            supplemental_income=37_000.0,
        ),
        prof,
    )
    assert 37_701.60 <= row.aca_magi < 42_000.0
    assert row.aca_subsidy > 73_000.0
    assert row.paid_taxable < 2_500.0
    verify_trajectory_invariants([row], prof)


# ============================================================================
# Adversarial Boundary & Cross-Feature Edge Cases (Phase 3)
# ============================================================================
def test_hd_age_62_pre_lookback_window_unpenalized_and_survivor_t2_uses_single_irmaa():
    # 1. At age 62 (both partners 62 -> 64 in t + 2, NOT Medicare-enrolled yet), DP converts freely
    # up to the top of the 22% MFJ bracket (~$243,598) rather than stopping at $218,000, while at
    # age 63 (65 in t + 2) it caps AGI <= $218,000.
    rows = run_tube_solve_withdrawal(
        trad_bal=2_000_000.0,
        roth_bal=0.0,
        cash_bal=500_000.0,
        target_spend=60_000.0,
        retirement_age=62,
        final_age=67,
        real_return=0.0,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="FL",
        filing_status=MFJ,
        market_premium=0.0,
        do_conversions=True,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.24,
        prior_2yr_magi=60_000.0,
        prior_1yr_magi=60_000.0,
        current_year=CURRENT_YEAR,
    )
    by_age = {r.age: r for r in rows}
    assert by_age[62].agi > 240_000.0
    assert by_age[63].agi <= IRMAA_TIERS[MFJ][0]
    assert by_age[64].agi <= IRMAA_TIERS[MFJ][0]
    assert sum(r.irmaa_cost for r in rows) == pytest.approx(0.0, abs=0.01)

    # 2. MFJ -> Single survivor transition in t + 2 (`primary_end_age=68`, so at `age=67`, `age + 2 = 69`
    # files Single with `IRMAA_TIERS[SINGLE][0] = $109,000`):
    cands_surv = generate_backward_magi_candidates(
        age=67,
        trad_grown=800_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=50_000.0,
        filing_status=MFJ,
        household_size=2,
        state="FL",
        market_premium=0.0,
        irmaa_lookback_seniors=1,
        irmaa_lookback_filing_status=SINGLE,
    )
    assert round(IRMAA_TIERS[SINGLE][0] - MARGIN, 2) in cands_surv


def test_m1_evaluate_annual_friction_grid_exact_parity_across_states_and_statuses():
    import numpy as np
    from ebenezer.finance.tax_engine import (
        OwnerSeppSchedule,
        evaluate_annual_friction_grid,
        evaluate_annual_friction_state,
    )

    rng = np.random.default_rng(20261116)
    states = ["CO", "FL", "TX", "CA", "WA", "SC", "CT", "MN", "NM", "RI", "VT", "UT", "MT"]
    fss = ["single", "married_filing_jointly", "married_filing_separately", "head_of_household"]

    for i in range(60):
        st = states[i % len(states)]
        fs = fss[i % len(fss)]
        is_mfj = fs == "married_filing_jointly"
        age = int(rng.integers(48, 82))
        sp_diff = int(rng.choice([-8, -3, 0, 5])) if is_mfj else 0
        hh = 2 if is_mfj else (2 if fs == "head_of_household" else 1)
        ss = float(rng.choice([0.0, 22_000.0, 48_000.0]))
        st_rate = float(rng.choice([0.0, 4.4, 7.0]))
        prem = float(rng.choice([0.0, 9_500.0]))
        avoid_med = bool(i % 2 == 0)
        en_sepp = bool(i % 3 == 0)
        yr = int(rng.choice([CURRENT_YEAR, CURRENT_YEAR + 2, CURRENT_YEAR + 4]))
        ext_sr = bool(i % 5 == 0)
        lb = None if (i % 4 == 0) else float(rng.uniform(40_000.0, 300_000.0))
        p_sc = (
            OwnerSeppSchedule(start_age=50, annual_amount=20_000.0, prior_exempt_total=40_000.0)
            if (en_sepp and age < 60)
            else None
        )
        s_sc = (
            OwnerSeppSchedule(start_age=50, annual_amount=15_000.0, prior_exempt_total=30_000.0)
            if (en_sepp and is_mfj and age + sp_diff < 60)
            else None
        )

        g_ord = rng.uniform(0.0, 350_000.0, size=5)
        ltcg = rng.uniform(0.0, 80_000.0, size=5)
        t_int = np.minimum(g_ord, rng.uniform(0.0, 15_000.0, size=5))
        w_p = rng.uniform(0.0, 60_000.0, size=5)
        w_y = rng.uniform(0.0, 40_000.0, size=5) if is_mfj else np.zeros(5)
        c_p = rng.uniform(0.0, 30_000.0, size=5)
        c_y = rng.uniform(0.0, 20_000.0, size=5) if is_mfj else np.zeros(5)
        av_p = rng.uniform(10_000.0, 200_000.0, size=5)
        av_y = rng.uniform(10_000.0, 200_000.0, size=5)

        vec = evaluate_annual_friction_grid(
            age=age,
            gross_ordinary_income=g_ord,
            realized_ltcg=ltcg,
            taxable_interest=t_int,
            state=st,
            ss_income=ss,
            filing_status=fs,
            household_size=hh,
            state_tax_rate=st_rate,
            market_premium=prem,
            lookback_magi=lb,
            avoid_medicaid=avoid_med,
            enable_sepp=en_sepp,
            spouse_age_diff=sp_diff,
            tax_year=yr,
            extend_senior_bonus=ext_sr,
            primary_sepp_schedule=p_sc,
            spouse_sepp_schedule=s_sc,
            w_primary_voluntary=w_p,
            w_younger_voluntary=w_y,
            c_primary=c_p,
            c_younger=c_y,
            primary_avail_after_rmd=av_p,
            younger_avail_after_rmd=av_y,
        )
        for k in range(5):
            sc = evaluate_annual_friction_state(
                age=age,
                gross_ordinary_income=float(g_ord[k]),
                realized_ltcg=float(ltcg[k]),
                total_trad_withdrawal=float(w_p[k] + w_y[k]),
                state=st,
                taxable_interest=float(t_int[k]),
                ss_income=ss,
                filing_status=fs,
                household_size=hh,
                state_tax_rate=st_rate,
                market_premium=prem,
                lookback_magi=lb,
                avoid_medicaid=avoid_med,
                enable_sepp=en_sepp,
                spouse_age_diff=sp_diff,
                tax_year=yr,
                extend_senior_bonus=ext_sr,
                primary_sepp_schedule=p_sc,
                spouse_sepp_schedule=s_sc,
                w_primary_voluntary=float(w_p[k]),
                w_younger_voluntary=float(w_y[k]),
                c_primary=float(c_p[k]),
                c_younger=float(c_y[k]),
                primary_avail_after_rmd=float(av_p[k]),
                younger_avail_after_rmd=float(av_y[k]),
            )
            for field in (
                "total_bill",
                "magi",
                "agi",
                "aca_magi",
                "fed_tax",
                "state_tax",
                "penalty",
                "health_cost",
            ):
                assert float(vec[field][k]) == pytest.approx(float(getattr(sc, field)), abs=1e-8)


def test_m1_stage1_sepp_multi_year_recapture_accumulates_prior_exempt_total():
    """
    When SEPP starts at `retirement_age=50`, by `age=52` two compliant pre-60 SEPP years have
    accumulated `2 * sepp_limit` in `prior_exempt_total`. On a `(T=$400k, R=0, C=0)` node at
    `age=52` forced to over-withdraw for `$45k` spend, Stage 1 must include the retroactive
    IRC §72(t)(4) recapture penalty (`0.10 * 2 * sepp_limit` ~ `$4,826`), matching Step!
    """
    from dataclasses import replace
    from ebenezer.finance.tax_engine import build_owner_sepp_schedule

    s1 = solve_backward_induction(
        retirement_age=50,
        final_age=53,
        target_spend=45_000.0,
        real_return=0.0,
        ss_benefit=0.0,
        ss_start_age=67,
        household_size=1,
        state="FL",
        filing_status=SINGLE,
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.0,
        grid_max_trad=600_000.0,
        grid_max_roth=200_000.0,
        grid_max_cash=200_000.0,
        grid_step_trad=200_000.0,
        grid_step_roth=200_000.0,
        grid_step_cash=200_000.0,
        enable_sepp=True,
        initial_trad_for_sepp=400_000.0,
        do_conversions=False,
        current_year=CURRENT_YEAR,
        state_tax_rate=0.0,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
    )
    base_sepp = build_owner_sepp_schedule(400_000.0, 50, enable_sepp=True)
    assert base_sepp is not None
    sepp_yr2 = replace(base_sepp, prior_exempt_total=2.0 * base_sepp.annual_amount)
    prof = TaxPlanningProfile(
        filing_status=SINGLE,
        household_size=1,
        state="FL",
        enable_sepp=True,
        legacy_tax_rate=0.0,
        birth_year=CURRENT_YEAR - 50,
        inflation_rate=0.0,
    )
    st = AccountState.from_balances(trad_bal=400_000.0, roth_bal=0.0, taxable_bal=0.0)
    _, step_row = execute_annual_decumulation_step(
        st,
        YearCashFlowInputs(
            year=CURRENT_YEAR + 2, age=52, target_spend=45_000.0, primary_sepp_schedule=sepp_yr2
        ),
        prof,
    )
    # Penalty includes ~$4,826 recapture + ~10% of ~$58,700 current draw (> $10,000 total!)
    assert step_row.penalty > 10_000.0
    assert float(s1["value_tables"][52][2, 0, 0]) == pytest.approx(step_row.total_bal, abs=250.0)


def test_m2_step_7d_dead_zone_max_draw_preserves_solvency_instead_of_false_depletion():
    """
    Adversarial boundary case: Single age 62 in FL (`400% FPL = $63,840`) with `$65,000`
    starting Traditional (`$50,000` spend -> `curr_trad = max_draw = $15,000` entering Step 7d).
    At `max_draw = $15,000`, `aca_magi = $65,000 > $63,840` loses the `$5,897` ACA subsidy so
    `net_yield($15,000) < unpaid ($8,800)`! Checking `max_draw` up front would falsely declare
    the household insolvent (`depleted = True`, `$0` ending balance), whereas the true smallest
    root `d* = $11,276.27 < $15,000` keeps the household 100% solvent with `$3,723.73` left!
    """
    prof = TaxPlanningProfile(
        filing_status=SINGLE,
        household_size=1,
        state="FL",
        state_tax_rate=0.0,
        per_person_aca_premium=12_000.0,
        birth_year=CURRENT_YEAR - 62,
        inflation_rate=0.0,
    )
    st = AccountState(
        trad_primary_bal=65_000.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
    )
    _, row = execute_annual_decumulation_step(
        st, YearCashFlowInputs(year=CURRENT_YEAR, age=62, target_spend=50_000.0), prof
    )
    assert row.depleted is False
    assert row.shortfall == pytest.approx(0.0, abs=1e-4)
    assert row.paid_trad == pytest.approx(11_276.27, abs=0.05)
    assert row.trad_bal == pytest.approx(65_000.0 - 50_000.0 - 11_276.27, abs=0.05)
    assert row.aca_subsidy > 5_800.0
    verify_trajectory_invariants([row], prof)


def test_m2_step_7a_near_100pct_basis_crosses_medicaid_floor_cleanly():
    """
    RAAP Pass-1 regression: when `gain_frac_7a` is tiny (`99.9999%` cost basis -> `gain_frac = 1e-6`),
    and `aca_magi` starts `$0.005` below `138% FPL` (`medicaid_split_draw = $5,000` vs `$12,000`
    unsubsidized ACA premium), `d_post_med` must scale by `1 / gain_frac_7a` so IEEE-754 rounding
    cannot stall below `138% FPL`.
    """
    prof = TaxPlanningProfile(
        filing_status=SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=0.0,
        per_person_aca_premium=12_000.0,
        avoid_medicaid=True,
        birth_year=CURRENT_YEAR - 62,
        inflation_rate=0.0,
    )
    # 138% FPL Single CO = 15,960 * 1.38 = 22,024.80; start $0.005 below at 22,024.795
    supp = 22_024.795
    st = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=50_000.0,
        taxable_basis=50_000.0 * (1.0 - 1e-6),
    )
    _, row = execute_annual_decumulation_step(
        st,
        YearCashFlowInputs(
            year=CURRENT_YEAR,
            age=62,
            target_spend=supp,
            supplemental_income=supp,
        ),
        prof,
    )
    from ebenezer.finance.tax_engine import evaluate_annual_friction_state

    exp_sub_fric = evaluate_annual_friction_state(
        age=62,
        gross_ordinary_income=supp,
        realized_ltcg=0.005,
        total_trad_withdrawal=0.0,
        state="CO",
        filing_status=SINGLE,
        household_size=1,
        market_premium=12_000.0,
        avoid_medicaid=True,
    )
    assert row.aca_magi >= 22_024.80 - 1e-7
    assert row.aca_subsidy > 11_000.0
    assert row.paid_taxable == pytest.approx(exp_sub_fric.total_bill, abs=0.05)
    assert row.taxable_overshoot_redeposit == pytest.approx(
        5_000.0 - exp_sub_fric.total_bill, abs=0.05
    )
    verify_trajectory_invariants([row], prof)


def test_m1_stage1_step7d_convex_aca_band_preserves_solvency_and_parity():
    """
    Within 133%-300% FPL, ACA expected contribution `aca_magi * linear_rate(aca_magi)` is strictly
    convex (`f'' > 0`), so backward-chord secant extrapolation strictly undershoots the root.
    Stage 1 Step 7d must still converge to `<= $0.01` residual and never falsely mark solvent
    `$500k-$1.5M` Traditional-only nodes insolvent (`-$7` / `-$17`) or discard optimal `conv = $0`.
    """
    s1_ca = solve_backward_induction(
        retirement_age=62,
        final_age=63,
        target_spend=35_000.0,
        real_return=0.0,
        ss_benefit=24_000.0,
        ss_start_age=62,
        household_size=2,
        state="CA",
        filing_status=MFJ,
        market_premium=14_000.0,
        spouse_age_diff=-7,
        younger_spouse_trad_share=1.0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.0,
        grid_max_trad=1_000_000.0,
        grid_max_roth=500_000.0,
        grid_max_cash=500_000.0,
        grid_step_trad=500_000.0,
        grid_step_roth=500_000.0,
        grid_step_cash=100_000.0,
        do_conversions=False,
        current_year=CURRENT_YEAR,
        state_tax_rate=9.3,
        taxable_basis_pct=20.0,
        inflation_rate=0.0,
    )
    prof_ca = TaxPlanningProfile(
        filing_status=MFJ,
        household_size=2,
        state="CA",
        state_tax_rate=9.3,
        per_person_aca_premium=14_000.0,
        spouse_age_diff=-7,
        younger_spouse_trad_share=1.0,
        legacy_tax_rate=0.0,
        birth_year=CURRENT_YEAR - 62,
        spouse_birth_year=CURRENT_YEAR - 55,
        medicaid_margin=1.0,
        inflation_rate=0.0,
    )
    st_ca = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=500_000.0,
        roth_bal=0.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
    )
    _, row_ca = execute_annual_decumulation_step(
        st_ca,
        YearCashFlowInputs(
            year=CURRENT_YEAR, age=62, spouse_age=55, target_spend=35_000.0, ss_income=24_000.0
        ),
        prof_ca,
    )
    assert float(s1_ca["value_tables"][62][1, 0, 0]) == pytest.approx(row_ca.total_bal, abs=5.0)

    # Also verify MFJ 64 in CO ($1.5M Trad, $0 Roth/Cash, legacy=0.24): `conv=0` beats converting into 30% ACA+CO+Fed drag
    s1_co = solve_backward_induction(
        retirement_age=64,
        final_age=65,
        target_spend=50_000.0,
        real_return=0.0,
        ss_benefit=0.0,
        ss_start_age=70,
        household_size=2,
        state="CO",
        filing_status=MFJ,
        market_premium=10_000.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.24,
        grid_max_trad=1_500_000.0,
        grid_max_roth=500_000.0,
        grid_max_cash=500_000.0,
        grid_step_trad=500_000.0,
        grid_step_roth=500_000.0,
        grid_step_cash=500_000.0,
        do_conversions=True,
        current_year=CURRENT_YEAR,
        state_tax_rate=4.4,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
    )
    prof_co = TaxPlanningProfile(
        filing_status=MFJ,
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=10_000.0,
        legacy_tax_rate=0.24,
        birth_year=CURRENT_YEAR - 64,
        medicaid_margin=1.0,
        inflation_rate=0.0,
    )
    st_co = AccountState.from_balances(trad_bal=1_500_000.0, roth_bal=0.0, taxable_bal=0.0, is_mfj=True)
    _, row_co_zero = execute_annual_decumulation_step(
        st_co,
        YearCashFlowInputs(year=CURRENT_YEAR, age=64, spouse_age=64, target_spend=50_000.0),
        prof_co,
    )
    zero_at = float(terminal_after_tax_value(row_co_zero.trad_bal, 0.0, 0.0, 0.24, 1.0))
    assert float(s1_co["value_tables"][64][3, 0, 0]) >= zero_at - 1.0


def test_m1_stage1_step7a_medicaid_floor_appreciated_cash_no_oscillation():
    """
    When `T = 0, R = 0, C = $100,000` (20% basis) starts with `aca_magi = $24,000` below CA's
    `138% FPL = $29,863.20` (`avoid_medicaid=True`), Stage-1 Step 7a must NOT oscillate
    `$24,000 -> $0 -> $24,000 -> $0` across the Medicaid floor and falsely declare the `$100,000`
    cash node bankrupt (`-$48,000`); it must match Step (`~$102,970.07`).
    """
    s1 = solve_backward_induction(
        retirement_age=62,
        final_age=63,
        target_spend=20_000.0,
        real_return=0.0,
        ss_benefit=24_000.0,
        ss_start_age=62,
        household_size=2,
        state="CA",
        filing_status=MFJ,
        market_premium=14_000.0,
        spouse_age_diff=-7,
        younger_spouse_trad_share=1.0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.0,
        grid_max_trad=1_000_000.0,
        grid_max_roth=500_000.0,
        grid_max_cash=500_000.0,
        grid_step_trad=500_000.0,
        grid_step_roth=500_000.0,
        grid_step_cash=100_000.0,
        do_conversions=False,
        current_year=CURRENT_YEAR,
        state_tax_rate=9.3,
        taxable_basis_pct=20.0,
        inflation_rate=0.0,
    )
    prof = TaxPlanningProfile(
        filing_status=MFJ,
        household_size=2,
        state="CA",
        state_tax_rate=9.3,
        per_person_aca_premium=14_000.0,
        spouse_age_diff=-7,
        younger_spouse_trad_share=1.0,
        legacy_tax_rate=0.0,
        birth_year=CURRENT_YEAR - 62,
        spouse_birth_year=CURRENT_YEAR - 55,
        medicaid_margin=1.0,
        inflation_rate=0.0,
    )
    st = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=100_000.0,
        taxable_basis=20_000.0,
    )
    _, row = execute_annual_decumulation_step(
        st,
        YearCashFlowInputs(
            year=CURRENT_YEAR, age=62, spouse_age=55, target_spend=20_000.0, ss_income=24_000.0
        ),
        prof,
    )
    assert float(s1["value_tables"][62][0, 0, 1]) == pytest.approx(row.total_bal, abs=50.0)


def test_hd_m1_stage1_zero_cash_zero_roth_conversion_candidates_account_for_step7d_grossup():
    """
    On `(T = $2M, R = $0, C = $0)` at age 63 (`final_age = 66`, FL MFJ, `legacy_tax_rate = 0.24`),
    conversion taxes are settled from Traditional in Step 7d (`~$30,300`). Stage 1 must evaluate
    the Step-7d-gross-up-adjusted conversion (`~$127,698`) that lands post-settlement AGI right
    below `$218,000` (`~$217,998`), rather than overshooting to `$257,400` and collapsing `policy`
    down to `$145,433`.
    """
    s1 = solve_backward_induction(
        retirement_age=63,
        final_age=66,
        target_spend=60_000.0,
        real_return=0.0,
        ss_benefit=0.0,
        ss_start_age=70,
        household_size=2,
        state="FL",
        filing_status=MFJ,
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.24,
        grid_max_trad=2_000_000.0,
        grid_max_roth=1_500_000.0,
        grid_max_cash=500_000.0,
        grid_step_trad=500_000.0,
        grid_step_roth=250_000.0,
        grid_step_cash=500_000.0,
        do_conversions=True,
        current_year=CURRENT_YEAR,
        state_tax_rate=0.0,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
        prior_2yr_magi=60_000.0,
        prior_1yr_magi=60_000.0,
    )
    pol_63 = float(s1["policy_tables"][63][4, 0, 0])
    assert pol_63 == pytest.approx(IRMAA_TIERS[MFJ][0] - MARGIN, abs=1.0)


def test_m2_avoid_medicaid_false_expansion_state_preserves_medicaid_root_without_jumping_cliff():
    """
    When `avoid_medicaid=False` in an expansion state (`CO`), crossing `138% FPL = $22,024.80`
    causes an UPWARD jump in `total_bill` (`$0` Medicaid -> `~$760` ACA premium). Selling high-basis
    Taxable shares (`99.999%` basis) must find the `$853.17` Medicaid root strictly below `138% FPL`
    rather than splitting with a `$10` blind spot and jumping onto ACA (`$1,612.77`).
    """
    from ebenezer.finance.tax_engine import evaluate_annual_friction_state

    prof = TaxPlanningProfile(
        filing_status=SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=12_000.0,
        avoid_medicaid=False,
        birth_year=CURRENT_YEAR - 62,
        inflation_rate=0.0,
    )
    f_ref = evaluate_annual_friction_state(
        age=62,
        gross_ordinary_income=22_024.79,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="CO",
        filing_status=SINGLE,
        household_size=1,
        state_tax_rate=4.4,
        market_premium=12_000.0,
        avoid_medicaid=False,
    )
    supp = 22_024.80 - 1e-5 * (f_ref.total_bill + 5.0)
    st = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=50_000.0,
        taxable_basis=50_000.0 * (1.0 - 1e-5),
    )
    _, row = execute_annual_decumulation_step(
        st,
        YearCashFlowInputs(year=CURRENT_YEAR, age=62, target_spend=supp, supplemental_income=supp),
        prof,
    )
    assert row.aca_magi < 22_024.80
    assert row.health_cost == pytest.approx(0.0, abs=1e-6)
    assert row.paid_taxable == pytest.approx(f_ref.total_bill, abs=0.05)
    verify_trajectory_invariants([row], prof)


def test_m2_step_7d_gt_100pct_marginal_tax_band_does_not_liquidate_entire_ira():
    """
    Inside a continuous `> 100%` marginal friction band (`VT` `$65k-$75k` SS phase-out + Federal
    `85%` SS torpedo + ACA phase-out + `10%` 72(t) penalty -> `slope ~ 105%`), settling a `$0.01`
    residual bill in Step 7d must find the smallest valid root just past the phase-out (`< $15,000`)
    and NEVER time out at 96 Kleene steps to liquidate all `$500,000` of the Traditional IRA.
    """
    from ebenezer.finance.tax_engine import evaluate_annual_friction_state

    prof = TaxPlanningProfile(
        filing_status=MFJ,
        household_size=6,
        state="VT",
        state_tax_rate=8.75,
        per_person_aca_premium=10_000.0,
        avoid_medicaid=True,
        spouse_age_diff=-6,
        younger_spouse_trad_share=1.0,
        birth_year=CURRENT_YEAR - 64,
        spouse_birth_year=CURRENT_YEAR - 58,
        inflation_rate=0.0,
    )
    g0 = 4_000.0
    f0 = evaluate_annual_friction_state(
        age=64,
        gross_ordinary_income=g0,
        realized_ltcg=30_000.0,
        total_trad_withdrawal=0.0,
        state="VT",
        ss_income=80_000.0,
        filing_status=MFJ,
        household_size=6,
        state_tax_rate=8.75,
        market_premium=10_000.0,
        avoid_medicaid=True,
        spouse_age_diff=-6,
        w_primary_voluntary=0.0,
        w_younger_voluntary=0.0,
        primary_avail_after_rmd=0.0,
        younger_avail_after_rmd=500_000.0,
    )
    st = AccountState(
        trad_primary_bal=0.0,
        trad_younger_bal=500_000.0,
        roth_bal=f0.total_bill - 0.01,
        taxable_bal=30_000.0,
        taxable_basis=0.0,
    )
    _, row = execute_annual_decumulation_step(
        st,
        YearCashFlowInputs(
            year=CURRENT_YEAR,
            age=64,
            spouse_age=58,
            target_spend=80_000.0 + g0 + 30_000.0,
            ss_income=80_000.0,
            supplemental_income=g0,
        ),
        prof,
    )
    assert row.paid_trad < 15_000.0
    assert row.trad_bal > 485_000.0
    verify_trajectory_invariants([row], prof)


def test_hd_stage1_deferred_irmaa_trad_grossup_uses_t2_marginal_rate_not_legacy_rate():
    """
    When `Roth = $0` and `Cash = $0`, Year `t + 2`'s Medicare IRMAA surcharge is funded from
    Traditional in Step 7d at Year `t + 2`'s marginal tax rate (`35%`), NOT `legacy_tax_rate` (`0%`).
    Stage 1 must gross up deferred IRMAA by `1 / (1 - tau_{t+2})` (`$3,238.15`), matching forward
    Step playback rather than under-deducting by `$1,133.35`.
    """
    prof = TaxPlanningProfile(
        filing_status=MFJ,
        household_size=2,
        state="FL",
        legacy_tax_rate=0.0,
        birth_year=CURRENT_YEAR - 63,
        inflation_rate=0.0,
    )
    st = AccountState.from_balances(trad_bal=1_000_000.0, roth_bal=0.0, taxable_bal=0.0, is_mfj=True)
    st1, r63 = execute_annual_decumulation_step(
        st,
        YearCashFlowInputs(year=CURRENT_YEAR, age=63, spouse_age=63, target_spend=188_000.0, lookback_magi=60_000.0),
        prof,
    )
    st2, _ = execute_annual_decumulation_step(
        st1,
        YearCashFlowInputs(year=CURRENT_YEAR + 1, age=64, spouse_age=64, target_spend=0.0, lookback_magi=60_000.0),
        prof,
    )
    st3, _ = execute_annual_decumulation_step(
        st2,
        YearCashFlowInputs(
            year=CURRENT_YEAR + 2,
            age=65,
            spouse_age=65,
            target_spend=430_000.0,
            supplemental_income=430_000.0,
            lookback_magi=r63.agi,
        ),
        prof,
    )
    s1 = solve_backward_induction(
        retirement_age=63,
        final_age=66,
        target_spend=188_000.0,
        real_return=0.0,
        ss_benefit=0.0,
        ss_start_age=70,
        household_size=2,
        state="FL",
        filing_status=MFJ,
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.0,
        grid_max_trad=1_000_000.0,
        grid_max_roth=100_000.0,
        grid_max_cash=100_000.0,
        grid_step_trad=500_000.0,
        grid_step_roth=100_000.0,
        grid_step_cash=100_000.0,
        do_conversions=False,
        current_year=CURRENT_YEAR,
        state_tax_rate=0.0,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
        age_spend_schedule={63: 188_000.0, 64: 0.0, 65: 430_000.0},
        age_supplemental_income_schedule={65: 430_000.0},
        prior_2yr_magi=60_000.0,
        prior_1yr_magi=60_000.0,
    )
    assert float(s1["value_tables"][63][2, 0, 0]) == pytest.approx(st3.total_bal, abs=100.0)

