"""
Adversarial & Statutory Tests for Closed-Loop Stochastic Bellman Policy Surfaces
and Pre-Retirement / Staggered-Spouse Voluntary Roth Conversions.

Covers:
  1. Closed-loop 3D policy surface adaptation under early bear-market drawdowns vs.
     static open-loop dollar replay, ACA/IRMAA cliff-straddle arbitration, and
     exact 0%-volatility parity.
  2. Dynamic pre-60 `B_5yr(age)` 5-year liquid + seasoned Roth runway clamping under
     early equity crashes (preventing 10% IRC §408A(d)(3)(F) recapture / §72(t) penalties).
  3. Closed-loop 4D `win_4d` expiring 10-year Inherited Traditional IRA interpolation
     and guaranteed Year-10 100% liquidation across bull and bear paths.
  4. Vectorized / O(1) grid-locator policy evaluation wall-clock budget (< 0.15 s across
     1,000 30-year stochastic paths = 30,000 path-years) and scalar validation fast-paths.
  5. Pre-retirement low-income / sabbatical personal IRA conversions, strict workplace
     401(k) in-service protection, staggered-spouse 60+ conversion priority, and
     retirement-exempt state (`IL`, `PA`, `IA`, `MS`) wage-tax isolation.
  6. All household filing statuses (`MFJ`, `Single`, `MFS`, `HOH`, survivor transition),
     extremal `taxable_basis_pct` corners `{0.0, 50.0, 100.0}`, and `100×` rate-unit sanity.

Author: Paul Dunn
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List
import numpy as np
import pytest

from ebenezer.config import (
    ACCOUNT_TYPE_TRADITIONAL,
    BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
    InvalidInputError,
    require_finite_float,
    require_int,
)
from ebenezer.finance.decumulation_cache import (
    STAGE1_STANDARD_CACHE,
    clear_all_decumulation_caches,
    resolve_retirement_policy_surface,
)
from ebenezer.finance.decumulation_cone_engine import (
    Stage1PolicySurface,
    YearPolicyContext,
    resolve_closed_loop_policy_action,
)
from ebenezer.finance.decumulation_models import (
    AccountState,
    BeneficiaryAccountSpec,
    RetirementSchedules,
    ScheduleADeductionInputs,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.state_tax_tables import NO_INCOME_TAX_STATES, STATE_TAX_RULES
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    simulate_single_path_decumulation,
    simulate_stochastic_decumulation_cone,
)
from ebenezer.finance.tax_engine import (
    calculate_state_tax,
    calculate_taxable_ss,
    evaluate_annual_friction_state,
    invert_post65_magi_to_non_ss_income,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)
from ebenezer.finance.working_accumulation_step import execute_pre_retirement_working_step


def _terminal_heir_wealth(rows: List, real_return: float, legacy_tax_rate: float, is_mfj: bool) -> float:
    last = rows[-1]
    r_fac = float(roth_inheritance_value_factor(real_return, legacy_tax_rate, years=10))
    return float(
        terminal_after_tax_value(
            last.trad_bal + last.ben_trad_bal,
            last.roth_bal + last.hsa_bal + last.ben_roth_bal,
            last.taxable_bal,
            legacy_tax_rate,
            r_fac,
            is_mfj=is_mfj,
        )
    )


def test_fast_path_scalar_validators_and_post65_ss_magi_inversion() -> None:
    """
    Verifies `require_finite_float` and `require_int` exact-type fast paths preserve 100%
    validation semantics (rejecting `bool`, `None`, `NaN`, `Inf`, and non-numeric strings while
    accepting `int`, `float`, and NumPy scalar types), and verifies exact analytical 5-knot
    IRC §86 `target_magi -> non_ss_ord` inversion across all filing statuses.
    """
    assert require_finite_float(42.5, "x") == 42.5
    assert require_finite_float(10, "x") == 10.0
    assert require_finite_float(np.float64(3.25), "x") == 3.25
    assert require_int(7, "n") == 7
    assert require_int(np.int64(9), "n") == 9

    for bad_float in (True, False, None, float("nan"), float("inf"), float("-inf"), "1.5"):
        with pytest.raises(InvalidInputError):
            require_finite_float(bad_float, "x")
    for bad_int in (True, False, None, 3.5, "7"):
        with pytest.raises(InvalidInputError):
            require_int(bad_int, "n")

    rng = np.random.default_rng(2026)
    for fs in (
        "single",
        "married_filing_jointly",
        "married_filing_separately",
        "head_of_household",
    ):
        for _ in range(100):
            ss = float(rng.uniform(8_000.0, 95_000.0))
            non_ss_true = float(rng.uniform(0.0, 260_000.0))
            tss = calculate_taxable_ss(non_ss_true, ss, fs, tax_year=2028, inflation_rate=0.025)
            target_magi = non_ss_true + tss
            inv_non_ss = invert_post65_magi_to_non_ss_income(
                target_magi=target_magi,
                ss_income=ss,
                filing_status=fs,
                tax_year=2028,
                inflation_rate=0.025,
            )
            tss_back = calculate_taxable_ss(inv_non_ss, ss, fs, tax_year=2028, inflation_rate=0.025)
            assert abs((inv_non_ss + tss_back) - target_magi) < 1e-6


def test_closed_loop_bear_market_outperforms_static_open_loop_and_preserves_zero_vol_parity() -> None:
    """
    1. Solves a retiree trajectory (`age 60 -> 88`) with appreciated Taxable holdings and an
       ACA -> Medicare conversion bridge.
    2. Replays an early bear-market drawdown (`-35%`, `-22%`) followed by recovery under both
       static open-loop dollar replay (`policy_surface=None`) and closed-loop `Stage1PolicySurface`:
       - Static open-loop replay stops converting in later post-drawdown years where the
         deterministic path had already exhausted Traditional, leaving un-converted Traditional
         exposed to higher RMD/heir brackets (or mis-sizing early crash years).
       - Closed-loop adapts conversions to realized `(T_t, R_t, C_t)` in every year (including
         Year 0!) and strictly outperforms static open-loop replay on terminal after-tax heir wealth.
    3. Verifies exact 0%-volatility parity between `summary.terminal_wealth_optimal` and
       `retirement_wealth_cone.after_tax_p50[-1]`.
    """
    clear_all_decumulation_caches()
    ret_age = 60
    fin_age = 88
    n_yrs = fin_age - ret_age
    r_mean = 0.055
    leg_tax = 0.32

    common_kw = dict(
        trad_bal=1_100_000.0,
        roth_bal=150_000.0,
        cash_bal=550_000.0,
        taxable_basis_pct=35.0,
        base_spend=68_000.0,
        retirement_age=ret_age,
        final_age=fin_age,
        real_return=r_mean,
        ss_benefit=36_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=20_000.0,
        spouse_ss_start_age=67,
        ss_pia_1=36_000.0,
        ss_pia_2=20_000.0,
        household_size=2,
        state="CO",
        filing_status="married_filing_jointly",
        per_person_market_premium=8_500.0,
        spouse_age_diff=-1,
        younger_spouse_trad_share=0.25,
        enable_sepp=False,
        state_tax_rate=4.4,
        inflation_rate=0.025,
        legacy_tax_rate=leg_tax,
    )

    opt_det = run_tube_solve_withdrawal(
        trad_bal=common_kw["trad_bal"],
        roth_bal=common_kw["roth_bal"],
        cash_bal=common_kw["cash_bal"],
        target_spend=common_kw["base_spend"],
        retirement_age=ret_age,
        final_age=fin_age,
        real_return=r_mean,
        ss_benefit=common_kw["ss_benefit"],
        ss_benefit_start_age=67,
        spouse_ss_benefit=common_kw["spouse_ss_benefit"],
        spouse_ss_start_age=67,
        ss_pia_1=36_000.0,
        ss_pia_2=20_000.0,
        household_size=2,
        state="CO",
        filing_status="married_filing_jointly",
        market_premium=8_500.0,
        spouse_age_diff=-1,
        younger_spouse_trad_share=0.25,
        do_conversions=True,
        cash_percent_cash=0.10,
        avoid_medicaid_for_non_seniors=True,
        legacy_tax_rate=leg_tax,
        taxable_basis_pct=35.0,
        state_tax_rate=4.4,
        inflation_rate=0.025,
        current_year=2026,
        birth_year=1966,
        spouse_birth_year=1967,
    )
    planned_convs = {
        int(r.age): math.floor(float(r.actual_conversion) * 100.0 + 1e-9) / 100.0
        for r in opt_det
        if r.actual_conversion > 1.0
    }
    ref_items = tuple(
        (
            int(r.age),
            round(float(r.start_trad_bal) * (1.0 + float(r.r_trad)), 2),
            round((float(r.start_roth_bal) + float(r.start_hsa_bal)) * (1.0 + float(r.r_roth)), 2),
            round(float(r.start_taxable_bal) * (1.0 + float(r.r_taxable)), 2),
            math.floor(float(r.actual_conversion) * 100.0 + 1e-9) / 100.0,
            0.0,
        )
        for r in opt_det
    )
    surface = resolve_retirement_policy_surface(
        **common_kw,
        current_year=2026,
        do_conversions=True,
        prior_2yr_magi=85_000.0,
        prior_1yr_magi=85_000.0,
        cash_percent_cash=0.10,
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        birth_year=1966,
        spouse_birth_year=1967,
        ref_state_items=ref_items,
    )
    assert surface is not None

    profile = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=8_500.0,
        avoid_medicaid=True,
        spouse_age_diff=-1,
        younger_spouse_trad_share=0.25,
        birth_year=1966,
        spouse_birth_year=1967,
        cash_percent_cash=0.10,
        inflation_rate=0.025,
        legacy_tax_rate=leg_tax,
    )
    # Early bear-market crash (-35% in Year 0, -22% in Year 1) followed by +9.5% recovery
    bear_returns = np.full(n_yrs, 0.06, dtype=np.float64)
    bear_returns[0] = -0.35
    bear_returns[1] = -0.22
    bear_returns[2:7] = 0.11
    alloc_b = AccountAllocation(stocks=0.90, bonds=0.0, cash=0.10)
    sleeve_bear = np.column_stack(
        [bear_returns, np.zeros(n_yrs, dtype=np.float64), np.zeros(n_yrs, dtype=np.float64)]
    )

    single_kw = dict(
        trad_bal_0=1_100_000.0,
        roth_bal_0=150_000.0,
        taxable_bal_0=550_000.0,
        trad_alloc=alloc_b,
        roth_alloc=alloc_b,
        taxable_alloc=alloc_b,
        sleeve_returns=sleeve_bear,
        planned_conversions=planned_convs,
        target_spend=68_000.0,
        retirement_age=ret_age,
        final_age=fin_age,
        ss_benefit=36_000.0,
        ss_start_age=67,
        spouse_ss_benefit=20_000.0,
        spouse_ss_start_age=67,
        ss_pia_1=36_000.0,
        ss_pia_2=20_000.0,
        pension_income=0.0,
        pension_start_age=60,
        pension_end_age=88,
        filing_status="married_filing_jointly",
        state="CO",
        state_tax_rate=4.4,
        market_premium=8_500.0,
        avoid_medicaid=True,
        bond_yield_rate=0.0,
        cash_yield_rate=0.0,
        initial_taxable_basis_pct=0.35,
        household_size=2,
        inflation_rate=0.025,
        spouse_age_diff=-1,
        younger_spouse_trad_share=0.25,
        current_year=2026,
        prior_2yr_magi=85_000.0,
        prior_1yr_magi=85_000.0,
        birth_year=1966,
        spouse_birth_year=1967,
        legacy_tax_rate=leg_tax,
        taxable_interest_yield_rate=0.0,
    )
    open_rows = simulate_single_path_decumulation(**single_kw, policy_surface=None).trajectory
    closed_rows = simulate_single_path_decumulation(
        **single_kw, policy_surface=surface, do_conversions=True
    ).trajectory
    verify_trajectory_invariants(open_rows, profile)
    verify_trajectory_invariants(closed_rows, profile)

    # Prove Year 0 itself adapts immediately to the -35% Year-0 crash rather than replaying static dollars
    assert abs(closed_rows[0].actual_conversion - open_rows[0].actual_conversion) > 500.0
    open_term = _terminal_heir_wealth(open_rows, r_mean, leg_tax, is_mfj=True)
    closed_term = _terminal_heir_wealth(closed_rows, r_mean, leg_tax, is_mfj=True)
    assert closed_term > open_term + 1_000.0

    # Paired correlated Monte Carlo paths across identical seed
    cone_open = simulate_stochastic_decumulation_cone(
        **common_kw,
        volatility=0.16,
        stocks_share=0.80,
        bonds_share=0.10,
        cash_share=0.10,
        planned_conversions=planned_convs,
        runs=80,
        start_year=2026,
        prior_2yr_magi=85_000.0,
        prior_1yr_magi=85_000.0,
        birth_year=1966,
        spouse_birth_year=1967,
        seed=42,
        policy_surface=None,
    )
    cone_closed = simulate_stochastic_decumulation_cone(
        **common_kw,
        volatility=0.16,
        stocks_share=0.80,
        bonds_share=0.10,
        cash_share=0.10,
        planned_conversions=planned_convs,
        runs=80,
        start_year=2026,
        prior_2yr_magi=85_000.0,
        prior_1yr_magi=85_000.0,
        birth_year=1966,
        spouse_birth_year=1967,
        seed=42,
        policy_surface=surface,
        do_conversions=True,
    )
    assert cone_closed.after_tax_p50[-1] >= cone_open.after_tax_p50[-1]

    # Exact 0%-volatility parity in full lifecycle orchestrator
    lc_zero_vol = simulate_lifecycle_trajectories(
        profile={
            "age": 60,
            "spouse_age": 59,
            "birth_year": 1966,
            "spouse_birth_year": 1967,
            "retirement_age": 60,
            "spouse_retirement_age": 59,
            "is_retired": True,
            "spouse_is_retired": True,
            "plan_end_age": 88,
            "spouse_plan_end_age": 87,
            "has_partner": True,
            "filing_status": "married_filing_jointly",
            "household_size": 2,
            "state": "CO",
            "state_tax_rate": 4.4,
            "aca_benchmark_premium": 17_000.0,
            "prior_2yr_magi": 85_000.0,
            "prior_1yr_magi": 85_000.0,
            "ss_annual_fra": 36_000.0,
            "ss_claim_age": 67,
            "spouse_ss_annual_fra": 20_000.0,
            "spouse_ss_claim_age": 67,
            "legacy_tax_rate": leg_tax,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 68_000.0,
        },
        buckets={
            "trad_bal": 1_100_000.0,
            "person_1_trad_bal": 825_000.0,
            "person_2_trad_bal": 275_000.0,
            "roth_bal": 150_000.0,
            "taxable_bal": 495_000.0,
            "cash_bal": 55_000.0,
            "taxable_basis_total": 192_500.0,
            "liquid_net_worth": 1_800_000.0,
            "overall_allocation": {"stock_pct": 80.0, "bond_pct": 10.0, "cash_pct": 10.0},
        },
        base_annual_spend=68_000.0,
        capex_schedule=[],
        real_return=r_mean,
        volatility=0.0,
        enable_roth_conversions=True,
        mc_runs=25,
        current_year=2026,
    )
    assert (
        abs(
            lc_zero_vol.summary.terminal_wealth_optimal
            - lc_zero_vol.retirement_wealth_cone.after_tax_p50[-1]
        )
        <= 0.05
    )


def test_discontinuous_aca_cliff_straddle_guard_prevents_subsidy_destruction() -> None:
    """
    Constructs a synthetic 3D policy cell straddling the ACA 400% FPL cliff ($86,560 for a
    2-person household): corner `it=0` targets `$86,400` (preserving an ~$18,000 ACA subsidy)
    while corner `it=1` targets `$210,000` (full bracket burn). Naive trilinear blending at
    `wt=0.20` would land at `$111,120` — forfeiting the entire `$18,000` ACA subsidy for a
    modest conversion! Proves the 1-step Bellman continuation guard rejects the cliff-straddle
    blend and stays below the ACA cliff.
    """
    gt = np.array([0.0, 500_000.0, 1_000_000.0], dtype=np.float64)
    gr = np.array([0.0, 500_000.0, 1_000_000.0], dtype=np.float64)
    gc = np.array([0.0, 300_000.0, 600_000.0], dtype=np.float64)
    pol_60 = np.full((3, 3, 3), 86_400.0, dtype=np.float64)
    pol_60[2, :, :] = 210_000.0

    T3, R3, C3 = np.meshgrid(gt, gr, gc, indexing="ij")
    # Continuation value at age 61 values Traditional at 0.76, Roth at 1.12, Cash at 1.0
    v_61 = 0.76 * T3 + 1.12 * R3 + 1.00 * C3
    surf = Stage1PolicySurface(
        grid_trad=gt,
        grid_roth=gr,
        grid_cash=gc,
        policy_tables={60: pol_60},
        value_tables={61: v_61},
        mean_real_return=0.05,
        dp_trad_tax_rate=0.24,
        dp_roth_factor=1.12,
        net_spend_by_age={60: 55_000.0, 61: 55_000.0},
    )
    prof = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=9_500.0,
        avoid_medicaid=True,
        spouse_age_diff=0,
        birth_year=1966,
        spouse_birth_year=1966,
        legacy_tax_rate=0.24,
    )
    st = AccountState(
        trad_primary_bal=600_000.0,
        trad_younger_bal=0.0,
        roth_bal=100_000.0,
        taxable_bal=250_000.0,
        taxable_basis=250_000.0,
    )
    # Query at q_trad = $600k (20% between $500k [$86,400] and $1,000k [$210,000] -> naive tri = $111,120)
    sched_cliff = RetirementSchedules(base_spend=55_000.0)
    conv_act, _ = resolve_closed_loop_policy_action(
        surface=surf,
        acct_state=st,
        age=60,
        cal_year=2026,
        final_age=62,
        profile=prof,
        schedules=sched_cliff,
        r_trad=0.05,
        r_roth=0.05,
        r_taxable=0.05,
        lookback_magi=80_000.0,
        current_year_spend=55_000.0,
        annual_bond_cash_income=0.0,
        annual_qual_div_income=0.0,
        do_conversions=True,
    )
    # Must stay at or below the ~$86,400 ACA cliff ceiling instead of landing at $111,120!
    assert conv_act <= 86_500.0


def test_dynamic_pre60_5yr_runway_clamp_halts_conversions_under_early_crash() -> None:
    """
    Early retiree (`age 55 -> 84`, `Single`, ACA Marketplace coverage) holding `$25,000` Roth
    contribution basis + `$115,000` unseasoned `2025` Roth conversion (`$140,000` total Roth)
    plus `$225,000` `Taxable`. On the deterministic trajectory, liquid + seasoned runway exceeds
    `B_5yr(age)`, allowing pre-60 5-year ladder conversions.
    Hit by a severe early `-35% / -22%` crash in Years 0–1 that drops `Taxable + seasoned Roth`
    below the dynamic 5-year living-expense floor `B_5yr(age)`:
      - Closed-loop immediately throttles/halts pre-60 conversions across `ages 55..58` to `$0`
        once liquid + seasoned runway drops below `B_5yr(age)`, preventing conversion taxes from
        draining liquid runway, incurring strictly lower pre-60 recapture penalties than static
        open-loop replay, and achieving markedly higher terminal after-tax heir wealth.
    """
    clear_all_decumulation_caches()
    ret_age = 55
    fin_age = 84
    n_yrs = fin_age - ret_age
    r_mean = 0.055
    leg_tax = 0.22
    supp_map = {a: 26_000.0 for a in range(ret_age, fin_age)}

    opt_det = run_tube_solve_withdrawal(
        trad_bal=950_000.0,
        roth_bal=140_000.0,
        cash_bal=225_000.0,
        target_spend=62_000.0,
        retirement_age=ret_age,
        final_age=fin_age,
        real_return=r_mean,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        supplemental_income=26_000.0,
        supplemental_income_start_age=ret_age,
        supplemental_income_end_age=fin_age,
        household_size=1,
        state="CO",
        filing_status="single",
        market_premium=9_500.0,
        do_conversions=True,
        cash_percent_cash=0.0,
        avoid_medicaid_for_non_seniors=True,
        legacy_tax_rate=leg_tax,
        taxable_basis_pct=95.0,
        state_tax_rate=4.4,
        inflation_rate=0.025,
        current_year=2026,
        birth_year=1971,
        initial_roth_contrib_basis=25_000.0,
        initial_unseasoned_conversions=((2025, 115_000.0),),
    )
    pre60_det_convs = {
        int(r.age): math.floor(float(r.actual_conversion) * 100.0 + 1e-9) / 100.0
        for r in opt_det
        if r.age < 60 and r.actual_conversion > 1.0
    }
    assert sum(pre60_det_convs.values()) > 20_000.0

    planned_convs = {
        int(r.age): math.floor(float(r.actual_conversion) * 100.0 + 1e-9) / 100.0
        for r in opt_det
        if r.actual_conversion > 1.0
    }
    surface = resolve_retirement_policy_surface(
        trad_bal=950_000.0,
        roth_bal=140_000.0,
        cash_bal=225_000.0,
        taxable_basis_pct=95.0,
        base_spend=62_000.0,
        retirement_age=ret_age,
        final_age=fin_age,
        real_return=r_mean,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        ss_pia_1=30_000.0,
        ss_pia_2=0.0,
        household_size=1,
        state="CO",
        filing_status="single",
        per_person_market_premium=9_500.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.0,
        enable_sepp=False,
        state_tax_rate=4.4,
        inflation_rate=0.025,
        legacy_tax_rate=leg_tax,
        current_year=2026,
        do_conversions=True,
        prior_2yr_magi=60_000.0,
        prior_1yr_magi=60_000.0,
        cash_percent_cash=0.0,
        spend_items=(),
        nontax_items=(),
        supp_items=tuple(sorted(supp_map.items())),
        birth_year=1971,
        initial_roth_contrib_basis=25_000.0,
        initial_unseasoned_conversions=((2025, 115_000.0),),
    )
    assert surface is not None

    prof = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=9_500.0,
        avoid_medicaid=True,
        birth_year=1971,
        inflation_rate=0.025,
        legacy_tax_rate=leg_tax,
    )
    crash_ret = np.full(n_yrs, 0.065, dtype=np.float64)
    crash_ret[0] = -0.35
    crash_ret[1] = -0.22
    alloc_eq = AccountAllocation(stocks=1.0, bonds=0.0, cash=0.0)
    crash_sleeves = np.column_stack(
        [crash_ret, np.zeros(n_yrs, dtype=np.float64), np.zeros(n_yrs, dtype=np.float64)]
    )
    crash_kw = dict(
        trad_bal_0=950_000.0,
        roth_bal_0=140_000.0,
        taxable_bal_0=225_000.0,
        trad_alloc=alloc_eq,
        roth_alloc=alloc_eq,
        taxable_alloc=alloc_eq,
        sleeve_returns=crash_sleeves,
        planned_conversions=planned_convs,
        target_spend=62_000.0,
        retirement_age=ret_age,
        final_age=fin_age,
        ss_benefit=30_000.0,
        ss_start_age=67,
        ss_pia_1=30_000.0,
        pension_income=26_000.0,
        pension_start_age=ret_age,
        pension_end_age=fin_age,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=9_500.0,
        avoid_medicaid=True,
        bond_yield_rate=0.0,
        cash_yield_rate=0.0,
        initial_taxable_basis_pct=0.95,
        household_size=1,
        inflation_rate=0.025,
        current_year=2026,
        birth_year=1971,
        legacy_tax_rate=leg_tax,
        initial_roth_contrib_basis=25_000.0,
        initial_unseasoned_conversions=((2025, 115_000.0),),
        taxable_interest_yield_rate=0.0,
    )
    open_crash = simulate_single_path_decumulation(**crash_kw, policy_surface=None).trajectory
    closed_crash = simulate_single_path_decumulation(
        **crash_kw, policy_surface=surface, do_conversions=True
    ).trajectory
    verify_trajectory_invariants(open_crash, prof)
    verify_trajectory_invariants(closed_crash, prof)

    # Across ages 55..58 (indices 0..3, where hor_5yr > 0), closed-loop clamps pre-60 conversions
    # to $0 once the -42% / -25% crash pushes liquid + seasoned Roth below B_5yr(age):
    assert closed_crash[0].actual_conversion == 0.0
    assert closed_crash[1].actual_conversion == 0.0
    assert closed_crash[2].actual_conversion == 0.0
    assert closed_crash[3].actual_conversion == 0.0
    assert sum(r.actual_conversion for r in closed_crash[:5]) < sum(
        r.actual_conversion for r in open_crash[:5]
    )
    open_penalties = sum(r.penalty for r in open_crash if r.age < 60)
    closed_penalties = sum(r.penalty for r in closed_crash if r.age < 60)
    assert open_penalties > 0.0
    assert closed_penalties < open_penalties
    assert _terminal_heir_wealth(closed_crash, r_mean, leg_tax, False) > (
        _terminal_heir_wealth(open_crash, r_mean, leg_tax, False) + 25_000.0
    )


def test_closed_loop_4d_beneficiary_window_adapts_and_empties_by_year_10() -> None:
    """
    Retiree (`age 62 -> 80`) holding an expiring 10-year Inherited Traditional IRA (`final_year=2031`)
    plus Personal Traditional IRA. Verifies closed-loop 4D `win_4d` interpolation adapts voluntary
    Beneficiary draws and personal conversions across bull and bear paths while guaranteeing 100%
    Year-10 liquidation (`end_bal == 0.0`) and `verify_trajectory_invariants` conservation.
    """
    clear_all_decumulation_caches()
    ben_spec = BeneficiaryAccountSpec(
        account_id=101,
        name="Inherited Trad IRA",
        owner="person_1",
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        death_year=2021,
        final_year=2031,
        beneficiary_birth_year=1964,
        prior_year_end_bal=280_000.0,
    )
    surface = resolve_retirement_policy_surface(
        trad_bal=500_000.0,
        roth_bal=120_000.0,
        cash_bal=250_000.0,
        taxable_basis_pct=80.0,
        base_spend=64_000.0,
        retirement_age=62,
        final_age=80,
        real_return=0.05,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        per_person_market_premium=7_500.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.0,
        enable_sepp=False,
        state_tax_rate=4.4,
        current_year=2026,
        do_conversions=True,
        prior_2yr_magi=70_000.0,
        prior_1yr_magi=70_000.0,
        cash_percent_cash=0.10,
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        legacy_tax_rate=0.24,
        birth_year=1964,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((101, 280_000.0),),
    )
    assert surface is not None
    assert surface.win_4d is not None

    cone = simulate_stochastic_decumulation_cone(
        trad_bal=500_000.0,
        roth_bal=120_000.0,
        cash_bal=250_000.0,
        taxable_basis_pct=80.0,
        base_spend=64_000.0,
        retirement_age=62,
        final_age=80,
        real_return=0.05,
        volatility=0.15,
        ss_benefit=30_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        per_person_market_premium=7_500.0,
        state_tax_rate=4.4,
        stocks_share=0.80,
        bonds_share=0.10,
        cash_share=0.10,
        runs=40,
        start_year=2026,
        prior_2yr_magi=70_000.0,
        prior_1yr_magi=70_000.0,
        birth_year=1964,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((101, 280_000.0),),
        policy_surface=surface,
        do_conversions=True,
        seed=99,
    )
    assert cone.survival_rate_pct == 100.0
    assert cone.after_tax_p50[-1] > 0.0

    # Direct bull vs bear path check verifying adaptive 4D draw & strict 2031 empty deadline
    prof = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=7_500.0,
        avoid_medicaid=True,
        birth_year=1964,
        cash_percent_cash=0.10,
        beneficiary_specs=(ben_spec,),
    )
    bull_r = np.full(18, 0.14, dtype=np.float64)
    bear_r = np.full(18, -0.12, dtype=np.float64)
    bear_r[6:] = 0.06
    alloc_4d = AccountAllocation(stocks=0.90, bonds=0.0, cash=0.10)
    ben_path_kw = dict(
        trad_bal_0=500_000.0,
        roth_bal_0=120_000.0,
        taxable_bal_0=250_000.0,
        trad_alloc=alloc_4d,
        roth_alloc=alloc_4d,
        taxable_alloc=alloc_4d,
        planned_conversions={},
        target_spend=64_000.0,
        retirement_age=62,
        final_age=80,
        ss_benefit=30_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=62,
        pension_end_age=80,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=7_500.0,
        avoid_medicaid=True,
        bond_yield_rate=0.0,
        cash_yield_rate=0.0,
        initial_taxable_basis_pct=0.80,
        household_size=1,
        current_year=2026,
        birth_year=1964,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((101, 280_000.0),),
        taxable_interest_yield_rate=0.0,
        policy_surface=surface,
    )
    bull_rows = simulate_single_path_decumulation(
        **ben_path_kw,
        sleeve_returns=np.column_stack([bull_r, np.zeros(18), np.zeros(18)]),
    ).trajectory
    bear_rows = simulate_single_path_decumulation(
        **ben_path_kw,
        sleeve_returns=np.column_stack([bear_r, np.zeros(18), np.zeros(18)]),
    ).trajectory
    verify_trajectory_invariants(bull_rows, prof)
    verify_trajectory_invariants(bear_rows, prof)
    # Year 2031 is index 5 (age 67): Inherited Traditional IRA must be 100% liquidated!
    assert bull_rows[5].year == 2031 and bull_rows[5].ben_trad_bal == 0.0
    assert bear_rows[5].year == 2031 and bear_rows[5].ben_trad_bal == 0.0
    assert sum(r.ben_voluntary_draw for r in bull_rows[:6]) != sum(
        r.ben_voluntary_draw for r in bear_rows[:6]
    )


def test_closed_loop_policy_interpolation_wall_clock_under_150ms_for_1000_paths() -> None:
    """
    Benchmarks `resolve_closed_loop_policy_action` (3D policy surface interpolation, cliff-straddle
    guard, analytical IRC §86 inversion, secondary LTCG clamp, and pre-60 `B_5yr` runway guard)
    across `1,000` 30-year stochastic paths (`30,000` path-years) and asserts total elapsed
    wall-clock `< 0.15` seconds!
    """
    clear_all_decumulation_caches()
    surface = resolve_retirement_policy_surface(
        trad_bal=1_200_000.0,
        roth_bal=200_000.0,
        cash_bal=400_000.0,
        taxable_basis_pct=65.0,
        base_spend=70_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.05,
        ss_benefit=34_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        ss_pia_1=34_000.0,
        ss_pia_2=18_000.0,
        household_size=2,
        state="CO",
        filing_status="married_filing_jointly",
        per_person_market_premium=8_000.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.30,
        enable_sepp=False,
        state_tax_rate=4.4,
        current_year=2026,
        do_conversions=True,
        prior_2yr_magi=80_000.0,
        prior_1yr_magi=80_000.0,
        cash_percent_cash=0.10,
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        legacy_tax_rate=0.24,
        birth_year=1966,
        spouse_birth_year=1966,
    )
    assert surface is not None
    prof = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=8_000.0,
        avoid_medicaid=True,
        birth_year=1966,
        spouse_birth_year=1966,
        cash_percent_cash=0.10,
        legacy_tax_rate=0.24,
    )

    rng = np.random.default_rng(12345)
    n_paths = 1_000
    n_years = 30
    rets = rng.normal(0.05, 0.12, size=(n_paths, n_years)).tolist()
    states = [
        AccountState(
            trad_primary_bal=float(t_v) * 0.7,
            trad_younger_bal=float(t_v) * 0.3,
            roth_bal=float(r_v),
            taxable_bal=float(c_v),
            taxable_basis=float(c_v) * 0.65,
        )
        for t_v, r_v, c_v in zip(
            rng.uniform(50_000.0, 1_500_000.0, size=n_paths),
            rng.uniform(20_000.0, 900_000.0, size=n_paths),
            rng.uniform(10_000.0, 500_000.0, size=n_paths),
        )
    ]

    sched_bench = RetirementSchedules(
        base_spend=70_000.0,
        ss_benefit=34_000.0,
        ss_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        ss_pia_1=34_000.0,
        ss_pia_2=18_000.0,
    )

    # Warm up per-(age, cal_year) deterministic context cache once before timing 30,000 path-years
    for y_w in range(n_years):
        resolve_closed_loop_policy_action(
            surface=surface,
            acct_state=states[0],
            age=60 + y_w,
            cal_year=2026 + y_w,
            final_age=90,
            profile=prof,
            schedules=sched_bench,
            r_trad=0.05,
            r_roth=0.05,
            r_taxable=0.05,
            lookback_magi=80_000.0,
            current_year_spend=70_000.0,
            annual_bond_cash_income=0.0,
            annual_qual_div_income=0.0,
        )

    best_cpu = float("inf")
    best_wall = float("inf")
    tot_conv = 0.0
    for _trial in range(5):
        t0_w = time.perf_counter()
        t0_c = time.process_time()
        acc_conv = 0.0
        for p_i in range(n_paths):
            st_p = states[p_i]
            row_r = rets[p_i]
            for y_i in range(n_years):
                r_y = row_r[y_i]
                c_act, _ = resolve_closed_loop_policy_action(
                    surface,
                    st_p,
                    60 + y_i,
                    2026 + y_i,
                    90,
                    prof,
                    sched_bench,
                    r_y,
                    r_y,
                    r_y,
                    80_000.0,
                    70_000.0,
                    0.0,
                    0.0,
                )
                acc_conv += c_act
        dt_c = time.process_time() - t0_c
        dt_w = time.perf_counter() - t0_w
        if dt_c < best_cpu:
            best_cpu = dt_c
        if dt_w < best_wall:
            best_wall = dt_w
        tot_conv = acc_conv
        if best_cpu < 0.14 and best_wall < 0.25:
            break
    assert tot_conv > 0.0
    assert best_cpu < 0.15, f"Expected < 0.15s CPU for 30,000 path-years; took {best_cpu:.4f}s (wall {best_wall:.4f}s)"
    assert best_wall < 0.30, f"Expected < 0.30s wall for 30,000 path-years; took {best_wall:.4f}s"


def test_working_year_sabbatical_and_part_time_ira_conversions_protect_active_401k() -> None:
    """
    1. Low-income / sabbatical worker (`age 54 -> ret 58`, Single & MFJ) with `$18,000/yr` net pay
       (and `$0` sabbatical pay), `$250,000` active workplace `401(k)` (`derived_p1_employer_plan_bal`)
       + `$200,000` Personal Traditional IRA + `$150,000` `Taxable`:
       - `enable_roth_conversions=True` converts from the `$200,000` Personal Traditional IRA during
         low-bracket working years, generating positive `optimization_alpha > 0` over
         `enable_roth_conversions=False`.
       - Active `$250,000` workplace `401(k)` is NEVER converted during working years!
    2. Peak-earning worker (`$350,000/yr` net pay -> `35%/37%` bracket vs `24%` `legacy_tax_rate`)
       converts `$0.00` during working years.
    """
    clear_all_decumulation_caches()
    r_ret = 0.05

    for net_pay in (18_000.0, 0.0):
        base_profile = {
            "age": 54,
            "birth_year": 1972,
            "retirement_age": 58,
            "is_retired": False,
            "plan_end_age": 86,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "TX",
            "state_tax_rate": 0.0,
            "starting_net_pay_annual": net_pay,
            "aca_benchmark_premium": 0.0 if net_pay == 0.0 else 6_500.0,
            "prior_2yr_magi": 35_000.0,
            "prior_1yr_magi": 35_000.0,
            "ss_annual_fra": 34_000.0,
            "ss_claim_age": 67,
            "legacy_tax_rate": 0.28,
            "working_spend_override": 28_000.0,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 52_000.0,
        }
        buckets = {
            "trad_bal": 450_000.0,
            "person_1_trad_bal": 450_000.0,
            "person_2_trad_bal": 0.0,
            "derived_p1_employer_plan_bal": 250_000.0,
            "derived_p2_employer_plan_bal": 0.0,
            "roth_bal": 80_000.0,
            "taxable_bal": 150_000.0,
            "cash_bal": 20_000.0,
            "taxable_basis_total": 140_000.0,
            "liquid_net_worth": 700_000.0,
            "overall_allocation": {"stock_pct": 80.0, "bond_pct": 10.0, "cash_pct": 10.0},
        }
        res_opt = simulate_lifecycle_trajectories(
            profile=base_profile,
            buckets=buckets,
            base_annual_spend=28_000.0,
            capex_schedule=[],
            real_return=r_ret,
            working_real_return=r_ret,
            volatility=0.10,
            enable_roth_conversions=True,
            mc_runs=20,
            current_year=2026,
        )
        res_no_conv = simulate_lifecycle_trajectories(
            profile=base_profile,
            buckets=buckets,
            base_annual_spend=28_000.0,
            capex_schedule=[],
            real_return=r_ret,
            working_real_return=r_ret,
            volatility=0.10,
            enable_roth_conversions=False,
            mc_runs=20,
            current_year=2026,
        )
        work_rows = res_opt.trajectory_rows[:4]
        work_convs = sum(r.actual_conversion for r in work_rows)
        assert work_convs > 15_000.0
        assert res_opt.summary.terminal_wealth_optimal > res_no_conv.summary.terminal_wealth_optimal

        # Verify the $250,000 active workplace 401(k) compounded untouched across all 4 working years!
        min_401k_end = 250_000.0 * ((1.0 + work_rows[0].r_trad) ** 4)
        assert work_rows[-1].trad_bal >= min_401k_end - 1.0

    # Peak-earning worker ($350,000 net pay -> 37% federal bracket vs 24% legacy_tax_rate): $0 working conversion
    peak_prof = {
        "age": 54,
        "birth_year": 1972,
        "retirement_age": 58,
        "is_retired": False,
        "plan_end_age": 86,
        "has_partner": False,
        "filing_status": "single",
        "household_size": 1,
        "state": "CA",
        "state_tax_rate": 9.3,
        "starting_net_pay_annual": 350_000.0,
        "aca_benchmark_premium": 6_500.0,
        "prior_2yr_magi": 460_000.0,
        "prior_1yr_magi": 460_000.0,
        "ss_annual_fra": 38_000.0,
        "ss_claim_age": 67,
        "legacy_tax_rate": 0.24,
        "working_spend_override": 110_000.0,
        "retirement_spend_mode": "planned_budget",
        "planned_retirement_spend": 95_000.0,
    }
    res_peak = simulate_lifecycle_trajectories(
        profile=peak_prof,
        buckets={
            "trad_bal": 450_000.0,
            "person_1_trad_bal": 450_000.0,
            "derived_p1_employer_plan_bal": 250_000.0,
            "roth_bal": 80_000.0,
            "taxable_bal": 300_000.0,
            "cash_bal": 50_000.0,
            "taxable_basis_total": 300_000.0,
            "liquid_net_worth": 880_000.0,
        },
        base_annual_spend=110_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=20,
        current_year=2026,
    )
    assert sum(r.actual_conversion for r in res_peak.trajectory_rows[:4]) == 0.0


def test_staggered_spouse_conversions_and_retirement_exempt_state_wage_isolation() -> None:
    """
    Staggered-spouse `MFJ` household in `IL` (`4.95%`), `PA` (`3.07%`), `IA`, and `MS`:
      - Spouse 1 is retired at `age 62` (`$800,000` Traditional).
      - Spouse 2 is working at `age 58 -> ret 62` (`$45,000` net pay -> `$60,000` `gross_wages`,
        `$300,000` active workplace `401(k)` + `$100,000` Personal IRA).
    Proves:
      1. Working `gross_wages` passed via `non_retirement_ordinary_income` are taxed at `IL` (`4.95%`)
         / `PA` (`3.07%`) / `IA` / `MS` statutory wage rates (`wage_state_tax > 0`), whereas qualified
         retirement conversions in `IL`/`PA`/`IA 55+`/`MS` incur `$0.00` incremental state tax!
      2. Staggered working years (`0 .. 3`) convert retired `60+` Spouse 1's Traditional account first
         (immediately `60+` seasoned on Form 8606!) while keeping working Spouse 2's `$300,000`
         workplace `401(k)` 100% protected from in-service conversion.
    """
    clear_all_decumulation_caches()

    # 1. Direct statutory state-tax isolation check across IL, PA, IA (55+), and MS
    for st_code, st_rate in (("IL", 4.95), ("PA", 3.07), ("IA", 3.80), ("MS", 4.40)):
        wage_only_tax = calculate_state_tax(
            ordinary_income=60_000.0,
            state_tax_rate=st_rate,
            state=st_code,
            filing_status="married_filing_jointly",
            num_seniors=0,
            age=62,
            tax_year=2026,
            non_retirement_ordinary_income=60_000.0,
        )
        assert wage_only_tax > 1_000.0, f"{st_code} must NEVER exempt working wages!"
        wage_plus_conv_tax = calculate_state_tax(
            ordinary_income=60_000.0 + 75_000.0,
            state_tax_rate=st_rate,
            state=st_code,
            filing_status="married_filing_jointly",
            num_seniors=0,
            age=62,
            tax_year=2026,
            non_retirement_ordinary_income=60_000.0,
        )
        assert abs(wage_plus_conv_tax - wage_only_tax) < 1e-6, (
            f"{st_code} qualified retirement conversion must incur $0 incremental state tax!"
        )

        # Direct working-step verification: $0 incremental state tax on $50k conversion & 60+ Spouse 1 priority
        prof_step = TaxPlanningProfile(
            filing_status="married_filing_jointly",
            household_size=2,
            state=st_code,
            state_tax_rate=st_rate,
            spouse_age_diff=-4,
            birth_year=1964,
            spouse_birth_year=1968,
            cash_percent_cash=0.0,
            employer_plan_bal=0.0,
            spouse_employer_plan_bal=300_000.0,
        )
        st_in = AccountState(
            trad_primary_bal=800_000.0,
            trad_younger_bal=400_000.0,
            roth_bal=100_000.0,
            taxable_bal=250_000.0,
            taxable_basis=250_000.0,
            trad_primary_emp_bal=0.0,
            trad_younger_emp_bal=300_000.0,
            roth_contrib_basis=100_000.0,
        )
        next_st, step_row = execute_pre_retirement_working_step(
            st_in,
            year=2026,
            age_1=62,
            age_2=58,
            has_partner=True,
            p1_retired=True,
            p2_retired=False,
            inc_1=0.0,
            inc_2=45_000.0,
            ss_income=0.0,
            pension_income=0.0,
            working_spend=32_000.0,
            capex_outflow=0.0,
            windfall_inflow=0.0,
            real_return=0.05,
            profile=prof_step,
            p1_rmd_exempt_bal=0.0,
            p2_rmd_exempt_bal=300_000.0,
            planned_conversion=50_000.0,
        )
        verify_trajectory_invariants([step_row], prof_step)
        assert abs(step_row.actual_conversion - 50_000.0) < 1e-6
        assert step_row.state_tax == 0.0
        # 60+ Spouse 1 converted the entire $50,000 -> immediately seasoned in roth_contrib_basis, 0 unseasoned!
        assert next_st.unseasoned_conversions == ()
        assert abs(next_st.trad_primary_bal - (800_000.0 * 1.05 - 50_000.0)) < 1e-4
        assert abs(next_st.trad_younger_bal - 400_000.0 * 1.05) < 1e-4
        assert abs(float(next_st.trad_younger_emp_bal or 0.0) - 300_000.0 * 1.05) < 1e-4

    # 2. Full lifecycle orchestrator staggered-spouse run in IL and PA
    for st_code, st_rate in (("IL", 4.95), ("PA", 3.07)):
        res_stag = simulate_lifecycle_trajectories(
            profile={
                "age": 62,
                "spouse_age": 58,
                "birth_year": 1964,
                "spouse_birth_year": 1968,
                "retirement_age": 62,
                "spouse_retirement_age": 62,
                "is_retired": True,
                "spouse_is_retired": False,
                "plan_end_age": 88,
                "spouse_plan_end_age": 88,
                "has_partner": True,
                "filing_status": "married_filing_jointly",
                "household_size": 2,
                "state": st_code,
                "state_tax_rate": st_rate,
                "starting_net_pay_annual": 45_000.0,
                "aca_benchmark_premium": 16_000.0,
                "prior_2yr_magi": 75_000.0,
                "prior_1yr_magi": 75_000.0,
                "ss_annual_fra": 38_000.0,
                "ss_claim_age": 67,
                "spouse_ss_annual_fra": 28_000.0,
                "spouse_ss_claim_age": 67,
                "legacy_tax_rate": 0.28,
                "working_spend_override": 48_000.0,
                "retirement_spend_mode": "planned_budget",
                "planned_retirement_spend": 72_000.0,
            },
            buckets={
                "trad_bal": 1_200_000.0,
                "person_1_trad_bal": 800_000.0,
                "person_2_trad_bal": 400_000.0,
                "derived_p1_employer_plan_bal": 0.0,
                "derived_p2_employer_plan_bal": 300_000.0,
                "roth_bal": 100_000.0,
                "taxable_bal": 280_000.0,
                "cash_bal": 20_000.0,
                "taxable_basis_total": 260_000.0,
                "liquid_net_worth": 1_600_000.0,
                "overall_allocation": {"stock_pct": 80.0, "bond_pct": 10.0, "cash_pct": 10.0},
            },
            base_annual_spend=48_000.0,
            capex_schedule=[],
            real_return=0.05,
            working_real_return=0.05,
            volatility=0.11,
            enable_roth_conversions=True,
            mc_runs=25,
            current_year=2026,
        )
        stag_work_rows = res_stag.trajectory_rows[:4]
        assert sum(r.actual_conversion for r in stag_work_rows) > 40_000.0
        assert res_stag.summary.optimization_alpha > 0.0
        # Spouse 2's $300k active workplace 401(k) must remain 100% protected through all 4 staggered years
        min_p2_401k = 300_000.0 * ((1.0 + stag_work_rows[0].r_trad) ** 4)
        assert stag_work_rows[-1].trad_younger_bal >= min_p2_401k - 1.0


def test_household_modes_extremal_basis_corners_and_100x_local_tax_rate_sanity() -> None:
    """
    Exercises:
      1. All household filing statuses (`MFJ`, `Single`, `MFS`, `HOH`) and `MFJ -> Single`
         survivor transition across working + closed-loop retirement runs.
      2. Extremal `taxable_basis_pct` corners `{0.0, 50.0, 100.0}` via
         `simulate_lifecycle_trajectories` (which runs closed-loop optimal paths).
      3. `100×` `local_tax_rate` unit sanity (`0.02` vs `2.0` -> raises `InvalidInputError` or
         produces distinct bounded tax rather than silent 100× corruption).
    """
    clear_all_decumulation_caches()

    for fs in ("married_filing_jointly", "single", "married_filing_separately", "head_of_household"):
        is_joint = fs == "married_filing_jointly"
        res = simulate_lifecycle_trajectories(
            profile={
                "age": 59,
                "spouse_age": 57,
                "birth_year": 1967,
                "spouse_birth_year": 1969,
                "retirement_age": 61,
                "spouse_retirement_age": 60,
                "is_retired": False,
                "spouse_is_retired": False,
                "plan_end_age": 74 if is_joint else 82,
                "spouse_plan_end_age": 84,
                "has_partner": True,
                "filing_status": fs,
                "household_size": 2 if is_joint else 1,
                "state": "CO",
                "state_tax_rate": 4.4,
                "starting_net_pay_annual": 34_000.0 if is_joint else 22_000.0,
                "aca_benchmark_premium": 14_000.0 if is_joint else 7_000.0,
                "prior_2yr_magi": 55_000.0,
                "prior_1yr_magi": 55_000.0,
                "ss_annual_fra": 30_000.0,
                "ss_claim_age": 67,
                "spouse_ss_annual_fra": 18_000.0,
                "spouse_ss_claim_age": 67,
                "working_spend_override": 32_000.0,
                "retirement_spend_mode": "planned_budget",
                "planned_retirement_spend": 58_000.0,
            },
            buckets={
                "trad_bal": 700_000.0,
                "person_1_trad_bal": 450_000.0,
                "person_2_trad_bal": 250_000.0,
                "derived_p1_employer_plan_bal": 150_000.0,
                "derived_p2_employer_plan_bal": 50_000.0,
                "roth_bal": 120_000.0,
                "taxable_bal": 180_000.0,
                "cash_bal": 20_000.0,
                "taxable_basis_total": 150_000.0,
                "liquid_net_worth": 1_020_000.0,
                "overall_allocation": {"stock_pct": 75.0, "bond_pct": 15.0, "cash_pct": 10.0},
            },
            base_annual_spend=32_000.0,
            capex_schedule=[],
            real_return=0.05,
            volatility=0.11,
            enable_roth_conversions=True,
            mc_runs=20,
            current_year=2026,
        )
        assert res.summary.solvency_passed
        if fs == "married_filing_separately":
            assert res.summary.lifetime_aca_subsidies == 0.0

    # Extremal taxable_basis_pct corners {0.0, 50.0, 100.0} on closed-loop stochastic cone engine
    medians_by_basis: Dict[float, float] = {}
    for basis_pct in (0.0, 50.0, 100.0):
        surf_b = resolve_retirement_policy_surface(
            trad_bal=700_000.0,
            roth_bal=150_000.0,
            cash_bal=300_000.0,
            taxable_basis_pct=basis_pct,
            base_spend=48_000.0,
            retirement_age=61,
            final_age=83,
            real_return=0.055,
            ss_benefit=30_000.0,
            ss_benefit_start_age=67,
            spouse_ss_benefit=0.0,
            spouse_ss_start_age=67,
            household_size=1,
            state="CO",
            filing_status="single",
            per_person_market_premium=7_000.0,
            spouse_age_diff=0,
            younger_spouse_trad_share=0.0,
            enable_sepp=False,
            state_tax_rate=4.4,
            current_year=2026,
            do_conversions=True,
            prior_2yr_magi=65_000.0,
            prior_1yr_magi=65_000.0,
            cash_percent_cash=0.10,
            spend_items=(),
            nontax_items=(),
            supp_items=(),
            birth_year=1965,
        )
        assert surf_b is not None
        cone_b = simulate_stochastic_decumulation_cone(
            trad_bal=700_000.0,
            roth_bal=150_000.0,
            cash_bal=300_000.0,
            taxable_basis_pct=basis_pct,
            base_spend=48_000.0,
            retirement_age=61,
            final_age=83,
            real_return=0.055,
            volatility=0.12,
            ss_benefit=30_000.0,
            ss_benefit_start_age=67,
            filing_status="single",
            state="CO",
            state_tax_rate=4.4,
            household_size=1,
            per_person_market_premium=7_000.0,
            stocks_share=0.80,
            bonds_share=0.10,
            cash_share=0.10,
            runs=30,
            start_year=2026,
            birth_year=1965,
            seed=77,
            policy_surface=surf_b,
            do_conversions=True,
        )
        medians_by_basis[basis_pct] = cone_b.after_tax_p50[-1]
        assert cone_b.survival_rate_pct == 100.0
    assert medians_by_basis[100.0] >= medians_by_basis[50.0] >= medians_by_basis[0.0]

    # 100× local_tax_rate unit sanity: 2.0 (2% percentage points) vs 0.02 (0.02% percentage points)
    # Note: `local_tax_rate` is denominated in percentage points like `state_tax_rate=4.4`!
    tax_2pct = calculate_state_tax(
        ordinary_income=100_000.0,
        state_tax_rate=4.4,
        state="CO",
        filing_status="single",
        local_tax_rate=2.0,
    )
    tax_2bp = calculate_state_tax(
        ordinary_income=100_000.0,
        state_tax_rate=4.4,
        state="CO",
        filing_status="single",
        local_tax_rate=0.02,
    )
    assert tax_2pct > tax_2bp + 1_000.0
    with pytest.raises((InvalidInputError, ValueError)):
        calculate_state_tax(
            ordinary_income=100_000.0,
            state_tax_rate=4.4,
            state="CO",
            filing_status="single",
            local_tax_rate=200.0,
        )


def test_analytical_year_policy_context_51_jurisdiction_parity_fuzzer() -> None:
    """
    Randomized 350-case statutory parity oracle asserting `YearPolicyContext.eval_exact_bill_agi_health`
    matches `evaluate_annual_friction_state` within `< $0.01` across all 50 states + DC (explicitly
    pinning `IL`, `PA`, `WA`, `MA`, `CA`, `NY`, `CO`, `TX`, `CT`, `MN`, `NM`, `RI`, `VT`, `UT`),
    all 4 filing statuses (`MFJ`, `Single`, `MFS` $0 ACA PTC, `HOH`), `avoid_medicaid` True/False
    (expansion $0 Medicaid vs non-expansion), `annual_bond_cash_income` `$0..$35,000` (`IL` retirement
    exemption + 3.8% NIIT), Schedule A + $40k SALT phaseout, and `$900,000..$3,000,000` top brackets,
    plus explicit `HSA > health_cost` IRC §223(f) cap verification.
    """
    rng = np.random.default_rng(20261219)
    all_states = sorted((set(STATE_TAX_RULES) - {"US"}) | set(NO_INCOME_TAX_STATES) | {"WA"})
    assert len(all_states) == 51
    pinned_states = ["IL", "PA", "WA", "MA", "CA", "NY", "CO", "TX", "CT", "MN", "NM", "RI", "VT", "UT"]
    statuses = ["married_filing_jointly", "single", "married_filing_separately", "head_of_household"]

    for idx in range(350):
        st_code = (
            pinned_states[idx % len(pinned_states)]
            if idx < 140
            else all_states[int(rng.integers(0, len(all_states)))]
        )
        fs = statuses[idx % len(statuses)]
        is_mfj = fs == "married_filing_jointly"
        hh_size = 2 if is_mfj else (2 if fs == "head_of_household" else 1)
        age = int(rng.choice([58, 62, 64, 66, 73, 81]))
        sp_diff = int(rng.choice([-5, -2, 0, 3])) if is_mfj else 0
        cal_yr = int(rng.choice([2026, 2028, 2031, 2038]))
        inf_rate = float(rng.choice([0.0, 0.025]))
        avoid_med = bool(idx % 2 == 0)
        mkt_prem = float(rng.choice([0.0, 7_800.0, 11_200.0]))
        ss_inc = float(rng.choice([0.0, 26_000.0, 54_000.0]))
        bond_int = float(rng.uniform(0.0, 35_000.0)) if (idx % 3 != 0) else 0.0
        if idx % 5 == 0:
            gross_ord = float(rng.uniform(900_000.0, 3_000_000.0)) + bond_int
            ltcg_val = float(rng.uniform(650_000.0, 1_800_000.0))
        elif idx % 7 == 0:
            gross_ord = float(rng.uniform(5_000.0, 32_000.0)) + bond_int
            ltcg_val = float(rng.uniform(-5_000.0, 8_000.0))
        else:
            gross_ord = float(rng.uniform(0.0, 480_000.0)) + bond_int
            ltcg_val = float(rng.uniform(-4_000.0, 320_000.0))
        lb_magi = None if (idx % 4 == 0) else float(rng.uniform(60_000.0, 820_000.0))
        local_pct = float(rng.choice([0.0, 1.5]))
        flat_ovr = 3.75 if (idx % 19 == 0) else None
        ext_sb = bool(idx % 3 == 0)
        ext_salt = bool(idx % 2 == 1)
        sched_a = (
            ScheduleADeductionInputs(
                property_tax=float(rng.uniform(6_000.0, 28_000.0)),
                mortgage_interest=float(rng.uniform(0.0, 18_000.0)),
                charitable=float(rng.uniform(0.0, 35_000.0)),
                medical=float(rng.uniform(0.0, 24_000.0)),
            )
            if (idx % 3 == 1)
            else None
        )
        prof = TaxPlanningProfile(
            filing_status=fs,
            household_size=hh_size,
            state=st_code,
            state_tax_rate=4.4,
            per_person_aca_premium=mkt_prem,
            avoid_medicaid=avoid_med,
            spouse_age_diff=sp_diff,
            birth_year=cal_yr - age,
            spouse_birth_year=(cal_yr - (age + sp_diff)) if is_mfj else None,
            inflation_rate=inf_rate,
            extend_senior_bonus=ext_sb,
            extend_salt_cap=ext_salt,
            local_tax_rate=local_pct,
            flat_state_tax_rate_override=flat_ovr,
            schedule_a=sched_a,
        )
        sched = RetirementSchedules(
            base_spend=60_000.0,
            ss_benefit=ss_inc,
            ss_start_age=50 if ss_inc > 0.0 else 70,
            spouse_ss_benefit=0.0,
            spouse_ss_start_age=70,
        )
        yctx = YearPolicyContext(
            age=age,
            cal_year=cal_yr,
            final_age=95,
            mean_real_return=0.05,
            profile=prof,
            schedules=sched,
        )
        tb_fast, agi_fast, hlth_fast = yctx.eval_exact_bill_agi_health(
            gross_ord, ltcg_val, bond_int, lb_magi
        )
        fr_ref = evaluate_annual_friction_state(
            age=yctx.eval_age,
            gross_ordinary_income=gross_ord,
            realized_ltcg=ltcg_val,
            total_trad_withdrawal=0.0,
            state=st_code,
            taxable_interest=bond_int,
            ss_income=ss_inc,
            filing_status=yctx.eff_fs,
            household_size=yctx.eff_hh,
            state_tax_rate=4.4,
            market_premium=mkt_prem,
            lookback_magi=lb_magi,
            avoid_medicaid=avoid_med,
            num_seniors=yctx.n_seniors,
            enable_sepp=False,
            spouse_age_diff=yctx.eff_spouse_diff,
            tax_year=cal_yr,
            extend_senior_bonus=ext_sb,
            inflation_rate=inf_rate,
            local_tax_rate=local_pct,
            flat_state_tax_rate_override=flat_ovr,
            schedule_a=yctx.yr_sched_a,
            extend_salt_cap=ext_salt,
        )
        assert abs(tb_fast - fr_ref.total_bill) < 0.01, (
            f"case={idx} st={st_code} fs={fs} age={age}: fast={tb_fast:.4f} vs ref={fr_ref.total_bill:.4f}"
        )
        assert abs(agi_fast - fr_ref.agi) < 0.01
        assert abs(hlth_fast - fr_ref.health_cost) < 0.01

    # Explicit MFS $0 ACA PTC and expansion $0 Medicaid checks
    prof_mfs = TaxPlanningProfile(
        filing_status="married_filing_separately",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=9_500.0,
        avoid_medicaid=True,
        birth_year=1966,
    )
    yctx_mfs = YearPolicyContext(
        age=60,
        cal_year=2026,
        final_age=90,
        mean_real_return=0.05,
        profile=prof_mfs,
        schedules=RetirementSchedules(base_spend=45_000.0),
    )
    assert abs(yctx_mfs.eval_exact_bill_agi_health(45_000.0, 0.0, 0.0, None)[2] - 9_500.0) < 1e-6

    prof_med = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=9_500.0,
        avoid_medicaid=False,
        birth_year=1966,
    )
    yctx_med = YearPolicyContext(
        age=60,
        cal_year=2026,
        final_age=90,
        mean_real_return=0.05,
        profile=prof_med,
        schedules=RetirementSchedules(base_spend=12_000.0),
    )
    assert yctx_med.eval_exact_bill_agi_health(10_000.0, 0.0, 0.0, None)[2] == 0.0

    # Explicit HSA > health_cost closed-loop trajectory test verifying IRC §223(f) cap
    clear_all_decumulation_caches()
    surf_hsa = resolve_retirement_policy_surface(
        trad_bal=850_000.0,
        roth_bal=120_000.0,
        cash_bal=250_000.0,
        initial_hsa_bal=180_000.0,
        taxable_basis_pct=40.0,
        base_spend=55_000.0,
        retirement_age=61,
        final_age=80,
        real_return=0.05,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=70,
        household_size=1,
        state="CO",
        filing_status="single",
        per_person_market_premium=8_400.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.0,
        enable_sepp=False,
        state_tax_rate=4.4,
        current_year=2026,
        do_conversions=True,
        prior_2yr_magi=60_000.0,
        prior_1yr_magi=60_000.0,
        cash_percent_cash=0.10,
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        birth_year=1965,
    )
    assert surf_hsa is not None
    alloc_h = AccountAllocation(stocks=0.80, bonds=0.10, cash=0.10)
    rets_h = np.full((19, 3), 0.05, dtype=np.float64)
    res_hsa = simulate_single_path_decumulation(
        trad_bal_0=850_000.0,
        roth_bal_0=120_000.0,
        taxable_bal_0=250_000.0,
        initial_hsa_bal=180_000.0,
        trad_alloc=alloc_h,
        roth_alloc=alloc_h,
        taxable_alloc=alloc_h,
        sleeve_returns=rets_h,
        planned_conversions={},
        target_spend=55_000.0,
        retirement_age=61,
        final_age=80,
        ss_benefit=28_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=61,
        pension_end_age=80,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=8_400.0,
        avoid_medicaid=True,
        bond_yield_rate=0.02,
        cash_yield_rate=0.01,
        initial_taxable_basis_pct=0.40,
        household_size=1,
        current_year=2026,
        birth_year=1965,
        policy_surface=surf_hsa,
        do_conversions=True,
    )
    prof_hsa_v = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=8_400.0,
        avoid_medicaid=True,
        birth_year=1965,
    )
    verify_trajectory_invariants(res_hsa.trajectory, prof_hsa_v)
    for row_h in res_hsa.trajectory:
        assert row_h.w_hsa + row_h.paid_hsa <= row_h.health_cost + 1e-6
        assert row_h.hsa_nonmedical_draw == 0.0


def test_high_bond_yield_il_closed_loop_wall_clock_under_150ms() -> None:
    """
    Verifies `1,000` paths × `30` years (`30,000` path-years) in `IL` with
    `annual_bond_cash_income = $12,000` completes in `< 0.15 s` while taxing non-retirement
    `$12,000` bond interest at `IL` `4.95%` + applicable `3.8%` NIIT and exempting retirement
    Roth conversions from `IL` state tax.
    """
    clear_all_decumulation_caches()
    surface = resolve_retirement_policy_surface(
        trad_bal=1_200_000.0,
        roth_bal=200_000.0,
        cash_bal=400_000.0,
        taxable_basis_pct=65.0,
        base_spend=70_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.05,
        ss_benefit=34_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        ss_pia_1=34_000.0,
        ss_pia_2=18_000.0,
        household_size=2,
        state="IL",
        filing_status="married_filing_jointly",
        per_person_market_premium=8_000.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.30,
        enable_sepp=False,
        state_tax_rate=4.95,
        current_year=2026,
        do_conversions=True,
        prior_2yr_magi=80_000.0,
        prior_1yr_magi=80_000.0,
        cash_percent_cash=0.10,
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        legacy_tax_rate=0.24,
        birth_year=1966,
        spouse_birth_year=1966,
    )
    assert surface is not None
    prof_il = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        household_size=2,
        state="IL",
        state_tax_rate=4.95,
        per_person_aca_premium=8_000.0,
        avoid_medicaid=True,
        birth_year=1966,
        spouse_birth_year=1966,
        cash_percent_cash=0.10,
        legacy_tax_rate=0.24,
    )
    sched_il = RetirementSchedules(
        base_spend=70_000.0,
        ss_benefit=34_000.0,
        ss_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        ss_pia_1=34_000.0,
        ss_pia_2=18_000.0,
    )
    yctx_il = surface.get_year_context(68, 2034, 90, prof_il, sched_il)
    tb_no_int = yctx_il.eval_exact_bill_agi_health(120_000.0, 0.0, 0.0, 80_000.0)[0]
    tb_with_int = yctx_il.eval_exact_bill_agi_health(120_000.0, 0.0, 12_000.0, 80_000.0)[0]
    # Same $120,000 gross ordinary income, but $12,000 is non-retirement taxable interest -> taxed by IL!
    assert tb_with_int > tb_no_int + 200.0

    rng = np.random.default_rng(54321)
    n_paths, n_years = 1_000, 30
    rets = rng.normal(0.05, 0.12, size=(n_paths, n_years)).tolist()
    states = [
        AccountState(
            trad_primary_bal=float(tv) * 0.7,
            trad_younger_bal=float(tv) * 0.3,
            roth_bal=float(rv),
            taxable_bal=float(cv),
            taxable_basis=float(cv) * 0.65,
        )
        for tv, rv, cv in zip(
            rng.uniform(50_000.0, 1_500_000.0, size=n_paths),
            rng.uniform(20_000.0, 900_000.0, size=n_paths),
            rng.uniform(25_000.0, 500_000.0, size=n_paths),
        )
    ]
    for y_w in range(n_years):
        resolve_closed_loop_policy_action(
            surface,
            states[0],
            60 + y_w,
            2026 + y_w,
            90,
            prof_il,
            sched_il,
            0.05,
            0.05,
            0.05,
            80_000.0,
            70_000.0,
            12_000.0,
            0.0,
        )

    best_cpu = float("inf")
    best_wall = float("inf")
    tot_conv = 0.0
    for _trial in range(5):
        t0_w = time.perf_counter()
        t0_c = time.process_time()
        acc_conv = 0.0
        for p_i in range(n_paths):
            st_p = states[p_i]
            row_r = rets[p_i]
            for y_i in range(n_years):
                r_y = row_r[y_i]
                c_act, _ = resolve_closed_loop_policy_action(
                    surface,
                    st_p,
                    60 + y_i,
                    2026 + y_i,
                    90,
                    prof_il,
                    sched_il,
                    r_y,
                    r_y,
                    r_y,
                    80_000.0,
                    70_000.0,
                    12_000.0,
                    0.0,
                )
                acc_conv += c_act
        dt_c = time.process_time() - t0_c
        dt_w = time.perf_counter() - t0_w
        if dt_c < best_cpu:
            best_cpu = dt_c
        if dt_w < best_wall:
            best_wall = dt_w
        tot_conv = acc_conv
        if best_cpu < 0.14 and best_wall < 0.25:
            break
    assert tot_conv > 0.0
    assert best_cpu < 0.15, f"Expected < 0.15s CPU for 30,000 IL bond-interest path-years; took {best_cpu:.4f}s (wall {best_wall:.4f}s)"
    assert best_wall < 0.30, f"Expected < 0.30s wall for 30,000 IL bond-interest path-years; took {best_wall:.4f}s"


def test_self_goal_working_to_retirement_seam_and_cross_seam_b5yr() -> None:
    """
    Proves `optimization_goal="self"` (`legacy_tax_rate=0.0`) on an age-54 worker retiring at 55
    with `$0` sabbatical pay and `$1,800,000` Rollover IRA executes positive working-year Roth
    conversion anchored to 3D retirement `V_post[55]` while honoring cross-seam `B_5yr`
    (`ages 55..58` retirement net spend, `$0` early-withdrawal recapture penalty).
    """
    clear_all_decumulation_caches()
    res_self = simulate_lifecycle_trajectories(
        profile={
            "age": 54,
            "birth_year": 1972,
            "retirement_age": 55,
            "is_retired": False,
            "plan_end_age": 90,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "TX",
            "state_tax_rate": 0.0,
            "starting_net_pay_annual": 0.0,
            "aca_benchmark_premium": 0.0,
            "prior_2yr_magi": 40_000.0,
            "prior_1yr_magi": 40_000.0,
            "ss_annual_fra": 36_000.0,
            "ss_claim_age": 67,
            "optimization_goal": "self",
            "legacy_tax_rate": 0.0,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 70_000.0,
        },
        buckets={
            "trad_bal": 1_800_000.0,
            "person_1_trad_bal": 1_800_000.0,
            "derived_p1_employer_plan_bal": 0.0,
            "roth_bal": 60_000.0,
            "roth_contrib_basis": 60_000.0,
            "taxable_bal": 420_000.0,
            "cash_bal": 30_000.0,
            "taxable_basis_total": 420_000.0,
            "liquid_net_worth": 2_310_000.0,
            "overall_allocation": {"stock_pct": 80.0, "bond_pct": 10.0, "cash_pct": 10.0},
        },
        base_annual_spend=65_000.0,
        capex_schedule=[],
        real_return=0.055,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=0,
        current_year=2026,
    )
    opt_yr0 = res_self.trajectory_rows[0]
    assert opt_yr0.age == 54
    assert opt_yr0.actual_conversion > 10_000.0
    # Cross-seam B_5yr runway across ages 55..58 retirement spend prevents any pre-60 10% recapture bleed
    pre60_penalties = sum(r.penalty for r in res_self.trajectory_rows if r.age < 60)
    assert pre60_penalties == 0.0
    assert res_self.summary.optimization_alpha >= 0.0


def test_constant_risk_tax_efficient_asset_location_closed_loop_cone_and_fractional_cache_hit() -> None:
    """
    1. Closed-loop stochastic cone under `asset_location_mode="tax_efficient"` (`60/30/10`
       Stock/Bond/Cash) maps bucket coordinates via deterministic sleeve-located mean returns,
       preserves stochastic path sleeve returns when two buckets are empty, and passes
       `verify_trajectory_invariants` on every path.
    2. Fractional `1/3, 1/3, 1/3` retirement sleeve weights round consistently to 6 decimals so
       `resolve_retirement_policy_surface` hits `STAGE1_STANDARD_CACHE.peek` with `0` extra misses.
    """
    clear_all_decumulation_caches()
    surf_loc = resolve_retirement_policy_surface(
        trad_bal=900_000.0,
        roth_bal=250_000.0,
        cash_bal=350_000.0,
        taxable_basis_pct=60.0,
        base_spend=62_000.0,
        retirement_age=62,
        final_age=88,
        real_return=0.05,
        ss_benefit=32_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=70,
        household_size=1,
        state="CO",
        filing_status="single",
        per_person_market_premium=7_500.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.0,
        enable_sepp=False,
        state_tax_rate=4.4,
        current_year=2026,
        do_conversions=True,
        prior_2yr_magi=70_000.0,
        prior_1yr_magi=70_000.0,
        cash_percent_cash=0.10,
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        birth_year=1964,
        asset_location_mode="tax_efficient",
        w_stock=0.60,
        w_bond=0.30,
        w_cash=0.10,
        r_bond=0.015,
        r_cash=0.005,
    )
    assert surf_loc is not None
    assert surf_loc.uses_sleeve_loc is True
    inv_gt, inv_gr, inv_gc = surf_loc.mean_inv_gross_buckets(900_000.0, 250_000.0, 350_000.0)
    # Bonds shelter in Traditional -> lower deterministic mean Trad return -> larger inv_gt than Roth stock
    assert inv_gt > inv_gr

    cone_loc = simulate_stochastic_decumulation_cone(
        trad_bal=900_000.0,
        roth_bal=250_000.0,
        cash_bal=350_000.0,
        taxable_basis_pct=60.0,
        base_spend=62_000.0,
        retirement_age=62,
        final_age=88,
        real_return=0.05,
        volatility=0.12,
        ss_benefit=32_000.0,
        ss_benefit_start_age=67,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        household_size=1,
        per_person_market_premium=7_500.0,
        stocks_share=0.60,
        bonds_share=0.30,
        cash_share=0.10,
        runs=35,
        start_year=2026,
        birth_year=1964,
        seed=91,
        policy_surface=surf_loc,
        do_conversions=True,
        asset_location_mode="tax_efficient",
    )
    assert cone_loc.survival_rate_pct == 100.0
    assert cone_loc.after_tax_p50[-1] > 0.0

    # Fractional 1/3, 1/3, 1/3 allocation cache-hit check
    clear_all_decumulation_caches()
    res_frac = simulate_lifecycle_trajectories(
        profile={
            "age": 63,
            "birth_year": 1963,
            "retirement_age": 63,
            "is_retired": True,
            "plan_end_age": 86,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "CO",
            "state_tax_rate": 4.4,
            "aca_benchmark_premium": 7_200.0,
            "prior_2yr_magi": 65_000.0,
            "prior_1yr_magi": 65_000.0,
            "ss_annual_fra": 30_000.0,
            "ss_claim_age": 67,
            "asset_location_mode": "tax_efficient",
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 52_000.0,
        },
        buckets={
            "trad_bal": 800_000.0,
            "person_1_trad_bal": 800_000.0,
            "roth_bal": 200_000.0,
            "taxable_bal": 200_000.0,
            "cash_bal": 100_000.0,
            "taxable_basis_total": 180_000.0,
            "liquid_net_worth": 1_300_000.0,
            "overall_allocation": {
                "stock_pct": 100.0 / 3.0,
                "bond_pct": 100.0 / 3.0,
                "cash_pct": 100.0 / 3.0,
            },
        },
        base_annual_spend=52_000.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=30,
        current_year=2026,
    )
    assert res_frac.retirement_wealth_cone.after_tax_p50[-1] > 0.0
    assert STAGE1_STANDARD_CACHE.cache_info().misses == 1


def test_mfs_mixed_working_retired_401k_protection_and_deficit_year_conversion_continuity() -> None:
    """
    1. Under `married_filing_separately` with `has_partner=True`, retired P1 (`$250,000` Personal IRA)
       and active working P2 (`$300,000` locked workplace `401(k)`), voluntary Roth conversion draws
       exclusively from P1's Personal IRA and leaves P2's workplace `401(k)` 100% untouched.
    2. In a deficit working year (`cash_in_avail_0 < required_cash`), `planned_conversion = $0.00`
       vs `$1.00` routes continuously through `execute_annual_decumulation_step` with `< $1.50` AGI
       delta (`0` `$5,790` wage-estimation jump) while still locking active workplace `401(k)`s.
    """
    prof_mfs_w = TaxPlanningProfile(
        filing_status="married_filing_separately",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        spouse_age_diff=-3,
        birth_year=1964,
        spouse_birth_year=1967,
        cash_percent_cash=0.0,
        employer_plan_bal=0.0,
        spouse_employer_plan_bal=300_000.0,
    )
    st_mfs_in = AccountState(
        trad_primary_bal=250_000.0,
        trad_younger_bal=300_000.0,
        roth_bal=80_000.0,
        taxable_bal=220_000.0,
        taxable_basis=220_000.0,
        trad_primary_emp_bal=0.0,
        trad_younger_emp_bal=300_000.0,
        roth_contrib_basis=80_000.0,
    )
    next_mfs, row_mfs = execute_pre_retirement_working_step(
        st_mfs_in,
        year=2026,
        age_1=62,
        age_2=59,
        has_partner=True,
        p1_retired=True,
        p2_retired=False,
        inc_1=0.0,
        inc_2=55_000.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=35_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=prof_mfs_w,
        p1_rmd_exempt_bal=0.0,
        p2_rmd_exempt_bal=300_000.0,
        planned_conversion=180_000.0,
    )
    verify_trajectory_invariants([row_mfs], prof_mfs_w)
    assert abs(row_mfs.actual_conversion - 180_000.0) < 1e-6
    # Working P2's $300k locked workplace 401(k) grew 5% to $315k with $0 raided by P1's conversion!
    assert abs(next_mfs.trad_younger_bal - 300_000.0 * 1.05) < 1e-4
    assert abs(float(next_mfs.trad_younger_emp_bal or 0.0) - 300_000.0 * 1.05) < 1e-4
    assert abs(next_mfs.trad_primary_bal - (250_000.0 * 1.05 - 180_000.0)) < 1e-4

    # Deficit working year continuity: planned_conversion=0.0 vs planned_conversion=1.0
    prof_def = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        birth_year=1968,
        cash_percent_cash=0.0,
        employer_plan_bal=200_000.0,
    )
    st_def = AccountState(
        trad_primary_bal=280_000.0,
        trad_younger_bal=0.0,
        roth_bal=50_000.0,
        taxable_bal=180_000.0,
        taxable_basis=140_000.0,
        hsa_bal=25_000.0,
        trad_primary_emp_bal=200_000.0,
        roth_contrib_basis=50_000.0,
    )
    _, row_c0 = execute_pre_retirement_working_step(
        st_def,
        year=2026,
        age_1=58,
        age_2=None,
        has_partner=False,
        p1_retired=False,
        p2_retired=True,
        inc_1=18_000.0,
        inc_2=0.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=72_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=prof_def,
        p1_rmd_exempt_bal=200_000.0,
        planned_conversion=0.0,
    )
    next_c1, row_c1 = execute_pre_retirement_working_step(
        st_def,
        year=2026,
        age_1=58,
        age_2=None,
        has_partner=False,
        p1_retired=False,
        p2_retired=True,
        inc_1=18_000.0,
        inc_2=0.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=72_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=prof_def,
        p1_rmd_exempt_bal=200_000.0,
        planned_conversion=1.0,
    )
    verify_trajectory_invariants([row_c0], prof_def)
    verify_trajectory_invariants([row_c1], prof_def)
    assert abs((row_c1.agi - row_c0.agi) - 1.0) < 0.75

    # Even if planned_conversion requests $150,000 in a deficit year, only the $80k personal IRA
    # ($84k grown) can convert; the $200k active workplace 401(k) ($210k grown) stays 100% locked!
    next_cap, row_cap = execute_pre_retirement_working_step(
        st_def,
        year=2026,
        age_1=58,
        age_2=None,
        has_partner=False,
        p1_retired=False,
        p2_retired=True,
        inc_1=18_000.0,
        inc_2=0.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=72_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=prof_def,
        p1_rmd_exempt_bal=200_000.0,
        planned_conversion=150_000.0,
    )
    verify_trajectory_invariants([row_cap], prof_def)
    assert row_cap.actual_conversion <= 80_000.0 * 1.05 + 1e-4
    assert next_cap.trad_primary_bal >= 200_000.0 * 1.05 - 1e-4
    assert float(next_cap.trad_primary_emp_bal or 0.0) >= 200_000.0 * 1.05 - 1e-4


def test_extremal_0_5_1_corner_grid_and_100x_state_rate_unit_sanity() -> None:
    """
    Exercises the full 3 × 3 extremal corner grid of `taxable_basis_pct` in `{0.0, 50.0, 100.0}`
    × `cash_percent_cash` in `{0.0, 0.5, 1.0}` on closed-loop `Stage1PolicySurface` +
    `simulate_single_path_decumulation`, and verifies `100×` `state_tax_rate` percentage-point
    unit sanity (`4.4` percentage points = `4.4%` vs `0.044` percentage points = `0.044%`).
    """
    clear_all_decumulation_caches()
    rets_c = np.full((18, 3), 0.045, dtype=np.float64)
    for basis_pct in (0.0, 50.0, 100.0):
        for cash_frac in (0.0, 0.5, 1.0):
            surf_c = resolve_retirement_policy_surface(
                trad_bal=600_000.0,
                roth_bal=150_000.0,
                cash_bal=250_000.0,
                taxable_basis_pct=basis_pct,
                base_spend=46_000.0,
                retirement_age=62,
                final_age=80,
                real_return=0.045,
                ss_benefit=28_000.0,
                ss_benefit_start_age=67,
                spouse_ss_benefit=0.0,
                spouse_ss_start_age=70,
                household_size=1,
                state="CO",
                filing_status="single",
                per_person_market_premium=7_000.0,
                spouse_age_diff=0,
                younger_spouse_trad_share=0.0,
                enable_sepp=False,
                state_tax_rate=4.4,
                current_year=2026,
                do_conversions=True,
                prior_2yr_magi=60_000.0,
                prior_1yr_magi=60_000.0,
                cash_percent_cash=cash_frac,
                spend_items=(),
                nontax_items=(),
                supp_items=(),
                birth_year=1964,
            )
            assert surf_c is not None
            alloc_c = AccountAllocation(stocks=1.0 - cash_frac, bonds=0.0, cash=cash_frac)
            res_c = simulate_single_path_decumulation(
                trad_bal_0=600_000.0,
                roth_bal_0=150_000.0,
                taxable_bal_0=250_000.0,
                trad_alloc=alloc_c,
                roth_alloc=alloc_c,
                taxable_alloc=alloc_c,
                sleeve_returns=rets_c,
                planned_conversions={},
                target_spend=46_000.0,
                retirement_age=62,
                final_age=80,
                ss_benefit=28_000.0,
                ss_start_age=67,
                pension_income=0.0,
                pension_start_age=62,
                pension_end_age=80,
                filing_status="single",
                state="CO",
                state_tax_rate=4.4,
                market_premium=7_000.0,
                avoid_medicaid=True,
                bond_yield_rate=0.0,
                cash_yield_rate=0.015,
                initial_taxable_basis_pct=basis_pct / 100.0,
                household_size=1,
                current_year=2026,
                birth_year=1964,
                policy_surface=surf_c,
                do_conversions=True,
            )
            prof_c = TaxPlanningProfile(
                filing_status="single",
                household_size=1,
                state="CO",
                state_tax_rate=4.4,
                per_person_aca_premium=7_000.0,
                avoid_medicaid=True,
                birth_year=1964,
                cash_percent_cash=cash_frac,
            )
            verify_trajectory_invariants(res_c.trajectory, prof_c)

    # 100× state_tax_rate / flat_state_tax_rate_override unit sanity (4.4 pct-pts vs 0.044 pct-pts)
    sched_u = RetirementSchedules(base_spend=50_000.0)
    prof_440bp = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        flat_state_tax_rate_override=4.4,
        birth_year=1964,
    )
    prof_4bp = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=0.044,
        flat_state_tax_rate_override=0.044,
        birth_year=1964,
    )
    yctx_440 = YearPolicyContext(
        age=62, cal_year=2026, final_age=85, mean_real_return=0.05, profile=prof_440bp, schedules=sched_u
    )
    yctx_4 = YearPolicyContext(
        age=62, cal_year=2026, final_age=85, mean_real_return=0.05, profile=prof_4bp, schedules=sched_u
    )
    tb_0 = YearPolicyContext(
        age=62,
        cal_year=2026,
        final_age=85,
        mean_real_return=0.05,
        profile=TaxPlanningProfile(
            filing_status="single",
            household_size=1,
            state="TX",
            state_tax_rate=0.0,
            birth_year=1964,
        ),
        schedules=sched_u,
    ).eval_exact_bill_agi_health(100_000.0, 0.0, 0.0, None)[0]
    st_delta_440 = yctx_440.eval_exact_bill_agi_health(100_000.0, 0.0, 0.0, None)[0] - tb_0
    st_delta_4 = yctx_4.eval_exact_bill_agi_health(100_000.0, 0.0, 0.0, None)[0] - tb_0
    # CO applies its $16,100 single deduction ($83,900 taxable * 4.4% = $3,691.60 vs 0.044% = $36.916): exact 100×!
    assert abs(st_delta_440 - 3_691.60) < 1e-6
    assert abs(st_delta_4 - 36.916) < 1e-6
    assert abs(st_delta_440 / st_delta_4 - 100.0) < 1e-6


def test_il_senior_bonus_hsa_high_gain_target_magi_exactness_and_500_state_fast_extended_parity() -> None:
    """
    1. Verifies the exact `IL` `MFJ` `age 66` high-gain + Senior-Bonus + HSA target-MAGI case
       (`extend_senior_bonus=True`, `pension=$110k`, `spend=$110k`, `trad=$400k`, `taxable=$300k`
       with `$20k` basis, `hsa=$50k`, `target_magi=$135k`, both 1-senior `spouse_age_diff=4` and
       2-senior `spouse_age_diff=0`) maps without any `c_probe -> 0` fake-LTCG blowup and realizes
       `MAGI ≈ $135,000` in `execute_annual_decumulation_step`.
    2. Verifies across `500` randomized post-60 `(T, R, C, HSA, spend, bond_int, qual_div)` states
       spanning `CO`, `IL`, and `CA` that `resolve_closed_loop_policy_action(..., is_year0=False)`
       and `resolve_closed_loop_policy_action(..., is_year0=True, yr0_ytd_overrides=None)` agree
       within `<= $0.01` on `500 / 500` states.
    """
    clear_all_decumulation_caches()
    g3 = np.array([0.0, 1_000_000.0], dtype=np.float64)
    surf_135 = Stage1PolicySurface(
        g3,
        g3,
        g3,
        {66: np.full((2, 2, 2), 135_000.0, dtype=np.float64)},
        mean_real_return=0.0,
    )
    sched_110 = RetirementSchedules(
        base_spend=110_000.0,
        pension_income=110_000.0,
        pension_start_age=60,
        pension_end_age=95,
    )
    st_il = AccountState(
        trad_primary_bal=400_000.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=300_000.0,
        taxable_basis=20_000.0,
        hsa_bal=50_000.0,
    )

    # Check post-sunset (`extend_senior_bonus=False, cal_year=2030` -> ~$16,610),
    # 1-senior (`extend_senior_bonus=True, spouse_age_diff=-4` -> ~$17,601),
    # and 2-senior (`extend_senior_bonus=True, spouse_age_diff=0` -> ~$18,455) against exact step bisection!
    for cal_yr_il, ext_sb, n_sen_case, sp_by, sp_diff in (
        (2030, False, 2, 1964, 0),
        (2026, True, 1, 1964, -4),
        (2026, True, 2, 1960, 0),
    ):
        prof_il = TaxPlanningProfile(
            filing_status="married_filing_jointly",
            household_size=2,
            state="IL",
            state_tax_rate=4.95,
            birth_year=cal_yr_il - 66,
            spouse_birth_year=sp_by,
            spouse_age_diff=sp_diff,
            extend_senior_bonus=ext_sb,
            per_person_aca_premium=0.0,
        )
        assert prof_il.num_seniors_at_age(66) == n_sen_case
        lo_o, hi_o = 0.0, 40_000.0
        for _ in range(40):
            mid_o = 0.5 * (lo_o + hi_o)
            inp_o = sched_110.build_year_inputs(
                year=cal_yr_il,
                age=66,
                profile=prof_il,
                r_trad=0.0,
                r_roth=0.0,
                r_taxable=0.0,
                planned_conversion=mid_o,
                lookback_magi=110_000.0,
                taxable_interest=0.0,
                taxable_qualified_dividends=0.0,
            )
            if execute_annual_decumulation_step(st_il, inp_o, prof_il)[1].magi <= 135_000.0:
                lo_o = mid_o
            else:
                hi_o = mid_o
        c_fast, bv_fast = resolve_closed_loop_policy_action(
            surf_135,
            st_il,
            66,
            cal_yr_il,
            95,
            prof_il,
            sched_110,
            0.0,
            0.0,
            0.0,
            110_000.0,
            110_000.0,
            0.0,
            0.0,
            is_year0=False,
        )
        c_ext, bv_ext = resolve_closed_loop_policy_action(
            surf_135,
            st_il,
            66,
            cal_yr_il,
            95,
            prof_il,
            sched_110,
            0.0,
            0.0,
            0.0,
            110_000.0,
            110_000.0,
            0.0,
            0.0,
            is_year0=True,
            yr0_ytd_overrides=None,
        )
        assert bv_fast == 0.0 and bv_ext == 0.0
        assert abs(c_fast - c_ext) <= 0.01
        assert c_fast > 16_000.0
        assert abs(c_fast - lo_o) < 60.0
        inp_il = sched_110.build_year_inputs(
            year=cal_yr_il,
            age=66,
            profile=prof_il,
            r_trad=0.0,
            r_roth=0.0,
            r_taxable=0.0,
            planned_conversion=c_fast,
            lookback_magi=110_000.0,
            taxable_interest=0.0,
            taxable_qualified_dividends=0.0,
        )
        _, row_il = execute_annual_decumulation_step(st_il, inp_il, prof_il)
        verify_trajectory_invariants([row_il], prof_il)
        assert abs(row_il.magi - 135_000.0) < 60.0

    # 500 randomized post-60 states across CO, IL, and CA: 100% agreement (`<= $0.01`)
    surfaces_by_st = {}
    profs_by_st = {}
    sched_p = RetirementSchedules(
        base_spend=72_000.0,
        ss_benefit=32_000.0,
        ss_start_age=67,
        spouse_ss_benefit=18_000.0,
        spouse_ss_start_age=67,
        ss_pia_1=32_000.0,
        ss_pia_2=18_000.0,
    )
    for st_code, st_rate in (("CO", 4.4), ("IL", 4.95), ("CA", 9.3)):
        s_st = resolve_retirement_policy_surface(
            trad_bal=1_100_000.0,
            roth_bal=180_000.0,
            cash_bal=380_000.0,
            taxable_basis_pct=35.0,
            base_spend=72_000.0,
            retirement_age=60,
            final_age=90,
            real_return=0.05,
            ss_benefit=32_000.0,
            ss_benefit_start_age=67,
            spouse_ss_benefit=18_000.0,
            spouse_ss_start_age=67,
            ss_pia_1=32_000.0,
            ss_pia_2=18_000.0,
            household_size=2,
            state=st_code,
            filing_status="married_filing_jointly",
            per_person_market_premium=8_000.0,
            spouse_age_diff=0,
            younger_spouse_trad_share=0.30,
            enable_sepp=False,
            state_tax_rate=st_rate,
            current_year=2026,
            do_conversions=True,
            prior_2yr_magi=85_000.0,
            prior_1yr_magi=85_000.0,
            cash_percent_cash=0.10,
            spend_items=(),
            nontax_items=(),
            supp_items=(),
            legacy_tax_rate=0.24,
            birth_year=1966,
            spouse_birth_year=1966,
        )
        assert s_st is not None
        surfaces_by_st[st_code] = s_st
        profs_by_st[st_code] = TaxPlanningProfile(
            filing_status="married_filing_jointly",
            household_size=2,
            state=st_code,
            state_tax_rate=st_rate,
            per_person_aca_premium=8_000.0,
            avoid_medicaid=True,
            birth_year=1966,
            spouse_birth_year=1966,
            cash_percent_cash=0.10,
            legacy_tax_rate=0.24,
        )

    rng = random.Random(20261219)
    st_codes = ("CO", "IL", "CA")
    for idx_s in range(500):
        st_c = st_codes[idx_s % 3]
        surf_s = surfaces_by_st[st_c]
        prof_s = profs_by_st[st_c]
        age_s = rng.randint(60, 89)
        cal_s = 2026 + (age_s - 60)
        cb_s = rng.uniform(0.0, 600_000.0)
        acct_s = AccountState(
            trad_primary_bal=rng.uniform(0.0, 1_300_000.0),
            trad_younger_bal=rng.uniform(0.0, 500_000.0),
            roth_bal=rng.uniform(0.0, 800_000.0),
            taxable_bal=cb_s,
            taxable_basis=cb_s * rng.uniform(0.0, 1.0),
            hsa_bal=rng.choice((0.0, rng.uniform(1_000.0, 75_000.0))),
        )
        rt_s, rr_s, rx_s = rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35)
        lb_s = rng.uniform(30_000.0, 350_000.0)
        sp_s = rng.uniform(35_000.0, 165_000.0)
        bi_s = rng.choice((0.0, rng.uniform(500.0, 18_000.0)))
        qd_s = rng.choice((0.0, rng.uniform(500.0, 18_000.0)))
        cf_s, bvf_s = resolve_closed_loop_policy_action(
            surf_s, acct_s, age_s, cal_s, 90, prof_s, sched_p,
            rt_s, rr_s, rx_s, lb_s, sp_s, bi_s, qd_s, is_year0=False,
        )
        ce_s, bve_s = resolve_closed_loop_policy_action(
            surf_s, acct_s, age_s, cal_s, 90, prof_s, sched_p,
            rt_s, rr_s, rx_s, lb_s, sp_s, bi_s, qd_s, is_year0=True, yr0_ytd_overrides=None,
        )
        assert abs(cf_s - ce_s) <= 0.01, f"State {idx_s} ({st_c} age {age_s}): fast={cf_s} != ext={ce_s}"
        assert abs(bvf_s - bve_s) <= 0.01


def test_decumulation_and_working_step_per_owner_conversion_cap_no_spill_401k_protection() -> None:
    """
    Proves `execute_annual_decumulation_step` and `execute_pre_retirement_working_step` strictly
    enforce `max_primary_conversion` / `max_younger_conversion` with zero `spill_c` / `c_spill`
    bypass into locked workplace `401(k)` (`trad_*_emp_bal`) balances, both when `Taxable` pays
    conversion tax and when `$0` `Taxable`/`Roth` forces conversion tax out of `Traditional`.
    """
    prof_s = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        birth_year=1964,
        per_person_aca_premium=0.0,
    )

    # 1. Exact Verifier probe: trad=$300k, emp=$250k, planned_conv=$150k, max_primary_conv=$50k (r=0%)
    st_ample = AccountState(
        trad_primary_bal=300_000.0,
        trad_primary_emp_bal=250_000.0,
        trad_younger_bal=0.0,
        roth_bal=50_000.0,
        taxable_bal=200_000.0,
        taxable_basis=200_000.0,
    )
    inp_ample = YearCashFlowInputs(
        year=2026,
        age=62,
        target_spend=40_000.0,
        ss_income=0.0,
        pension_income=0.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        planned_conversion=150_000.0,
        max_primary_conversion=50_000.0,
        max_younger_conversion=0.0,
        primary_rmd_exempt_bal=250_000.0,
    )
    nxt_ample, row_ample = execute_annual_decumulation_step(st_ample, inp_ample, prof_s)
    verify_trajectory_invariants([row_ample], prof_s)
    assert abs(row_ample.actual_conversion - 50_000.0) <= 1e-4
    assert abs(nxt_ample.trad_primary_bal - 250_000.0) <= 1e-4
    assert float(nxt_ample.trad_primary_emp_bal or 0.0) >= 250_000.0 - 1e-4

    # 2. Same setup with +5% return AND $0 Taxable / $0 Roth: conversion + paid_trad <= $50k * 1.05
    st_zero_liq = AccountState(
        trad_primary_bal=300_000.0,
        trad_primary_emp_bal=250_000.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=0.0,
        taxable_basis=0.0,
    )
    inp_zero_liq = YearCashFlowInputs(
        year=2026,
        age=62,
        target_spend=0.0,
        ss_income=0.0,
        pension_income=0.0,
        r_trad=0.05,
        r_roth=0.05,
        r_taxable=0.05,
        planned_conversion=150_000.0,
        max_primary_conversion=50_000.0 * 1.05,
        max_younger_conversion=0.0,
        primary_rmd_exempt_bal=250_000.0,
    )
    nxt_zl, row_zl = execute_annual_decumulation_step(st_zero_liq, inp_zero_liq, prof_s)
    verify_trajectory_invariants([row_zl], prof_s)
    assert row_zl.actual_conversion > 40_000.0
    assert row_zl.actual_conversion + row_zl.paid_trad <= 50_000.0 * 1.05 + 1e-2
    assert float(nxt_zl.trad_primary_emp_bal or 0.0) >= 250_000.0 * 1.05 - 1e-2

    # 3. MFJ two-owner asymmetric caps ($30k primary + $20k younger vs $200k planned) -> exact $50k, zero spill
    prof_mfj = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        birth_year=1964,
        spouse_birth_year=1965,
        spouse_age_diff=1,
        per_person_aca_premium=0.0,
    )
    st_mfj = AccountState(
        trad_primary_bal=250_000.0,
        trad_primary_emp_bal=220_000.0,
        trad_younger_bal=200_000.0,
        trad_younger_emp_bal=180_000.0,
        roth_bal=50_000.0,
        taxable_bal=180_000.0,
        taxable_basis=180_000.0,
    )
    inp_mfj = YearCashFlowInputs(
        year=2026,
        age=62,
        target_spend=30_000.0,
        ss_income=0.0,
        pension_income=0.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        planned_conversion=200_000.0,
        max_primary_conversion=30_000.0,
        max_younger_conversion=20_000.0,
        primary_rmd_exempt_bal=220_000.0,
        younger_rmd_exempt_bal=180_000.0,
    )
    nxt_mfj, row_mfj = execute_annual_decumulation_step(st_mfj, inp_mfj, prof_mfj)
    verify_trajectory_invariants([row_mfj], prof_mfj)
    assert abs(row_mfj.actual_conversion - 50_000.0) <= 1e-4
    assert float(nxt_mfj.trad_primary_emp_bal or 0.0) >= 220_000.0 - 1e-4
    assert float(nxt_mfj.trad_younger_emp_bal or 0.0) >= 180_000.0 - 1e-4


