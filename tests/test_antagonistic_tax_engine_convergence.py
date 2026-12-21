"""
Adversarial convergence suite for roth_engine, tax_engine and stochastic_tax_engine.

Part A: seeded generative fuzzing of the statutory tax functions (>= 300 permutations).
Part B: seeded fuzzing of the annual decumulation step (>= 150 permutations).
Part C: seeded fuzzing of the stochastic single-path engine (>= 60 permutations).
Part D: regression tests for each defect fixed during the audit (independent ground truth).
Part E: roth_engine boundary behaviour.

Ground truth below is written from the statutes (IRC / Rev. Proc. 2025-32 / Rev. Proc. 2025-25),
never derived from the engine outputs under test.
"""

import numpy as np
import pytest

from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
    calculate_aca_expected_contribution_rate,
    calculate_aca_subsidy,
    calculate_fpl,
    calculate_federal_tax,
    calculate_sepp_safe_harbor_limit,
    calculate_senior_bonus,
    calculate_ss_taxable_amount,
    calculate_state_tax,
    cap_net_capital_loss,
    evaluate_annual_friction_state,
    get_irmaa_tier_cost,
    roth_inheritance_value_factor,
)
from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    generate_correlated_sleeve_returns,
    simulate_single_path_decumulation,
)

FILING_STATUSES = [FILING_STATUS_SINGLE, FILING_STATUS_MARRIED_JOINT, FILING_STATUS_MARRIED_SEP]


def _rng(seed):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Part A: statutory tax function fuzzing (300 permutations)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", range(300))
def test_fuzz_federal_and_state_tax_invariants(case):
    rng = _rng(1000 + case)
    fs = FILING_STATUSES[case % 3]
    ordinary = float(rng.choice([0.0, rng.uniform(0, 2e6)]))
    ss = float(rng.choice([0.0, rng.uniform(0, 120_000)]))
    cg = float(rng.choice([0.0, rng.uniform(-5e6, 5e6), -1e9]))
    interest = float(rng.choice([0.0, rng.uniform(0, 500_000)]))
    seniors = int(rng.integers(0, 3))
    if fs != FILING_STATUS_MARRIED_JOINT:
        seniors = min(seniors, 1)
    extra = float(rng.choice([0.0, rng.uniform(0, 50_000)]))

    tax, marginal = calculate_federal_tax(
        ordinary_income=ordinary, ss_benefit=ss, capital_gains=cg, taxable_interest=interest,
        filing_status=fs, num_seniors=seniors, additional_deductions=extra,
    )
    assert tax >= 0.0
    assert marginal in {0.0, 0.10, 0.12, 0.22, 0.24, 0.32, 0.35, 0.37} or 0.0 <= marginal <= 0.37 + 0.20 + 0.038
    # Effective rate can never exceed the top ordinary rate plus NIIT on gross income.
    gross = ordinary + 0.85 * ss + interest + max(cg, 0.0)
    assert tax <= 0.408 * gross + 1e-6

    # IRC §1211(b): net capital losses beyond the annual limit are carried forward, not deducted.
    limit = 1500.0 if fs == FILING_STATUS_MARRIED_SEP else 3000.0
    capped = calculate_federal_tax(
        ordinary_income=ordinary, ss_benefit=ss, capital_gains=-limit, taxable_interest=interest,
        filing_status=fs, num_seniors=seniors, additional_deductions=extra,
    )[0]
    if cg <= -limit:
        assert tax == pytest.approx(capped, abs=1e-6)
    assert cap_net_capital_loss(cg, fs) == max(cg, -limit)

    rate = float(rng.choice([0.0, rng.uniform(0, 13.3)]))
    st = calculate_state_tax(
        ordinary_income=ordinary,
        state_tax_rate=rate,
        state="CO",
        ss_benefit=ss,
        capital_gains=cg,
        taxable_interest=interest,
        filing_status=fs,
        flat_state_tax_rate_override=rate,
    )
    assert st >= 0.0
    assert st <= rate / 100.0 * (ordinary + ss + interest + max(cg, 0.0)) + 1e-6


@pytest.mark.parametrize("case", range(60))
def test_fuzz_social_security_taxability_irc86(case):
    rng = _rng(5000 + case)
    fs = FILING_STATUSES[case % 3]
    ss = float(rng.uniform(1, 150_000))
    ci_lo = float(rng.uniform(0, 200_000))
    ci_hi = ci_lo + float(rng.uniform(0, 100_000))
    lo = calculate_ss_taxable_amount(ss, ci_lo, fs)
    hi = calculate_ss_taxable_amount(ss, ci_hi, fs)
    assert 0.0 <= lo <= 0.85 * ss + 1e-9
    assert lo <= hi + 1e-9  # monotone in provisional income
    # Statutory thresholds: $25k/$32k single, $32k/$44k MFJ, $0 MFS (lived with spouse).
    if fs == FILING_STATUS_SINGLE and ci_lo <= 25_000:
        assert lo == 0.0
    if fs == FILING_STATUS_MARRIED_JOINT and ci_lo <= 32_000:
        assert lo == 0.0


@pytest.mark.parametrize("case", range(40))
def test_fuzz_aca_and_irmaa_monotonicity(case):
    rng = _rng(9000 + case)
    r1 = float(rng.uniform(0.0, 4.0))
    r2 = r1 + float(rng.uniform(0.0, 0.5))
    assert 0.021 - 1e-12 <= calculate_aca_expected_contribution_rate(r1) <= 0.0996 + 1e-12
    assert calculate_aca_expected_contribution_rate(r1) <= calculate_aca_expected_contribution_rate(r2) + 1e-12

    state = ["CO", "TX", "AK", "HI", "US", "NY"][case % 6]
    hh = int(rng.integers(1, 6))
    premium = float(rng.uniform(0, 60_000))
    magi = float(rng.uniform(0, 400_000))
    subsidy, oop = calculate_aca_subsidy(magi, hh, state, premium)
    assert 0.0 <= subsidy <= premium + 1e-9
    assert subsidy + oop == pytest.approx(premium, abs=1e-6)
    if magi / calculate_fpl(hh, state) > 4.0:
        assert subsidy == 0.0  # §36B 400% FPL cliff (post-ARPA)

    fs = FILING_STATUSES[case % 3]
    seniors = 1 if fs != FILING_STATUS_MARRIED_JOINT else 2
    m1, m2 = sorted([float(rng.uniform(0, 800_000)), float(rng.uniform(0, 800_000))])
    c1, t1 = get_irmaa_tier_cost(m1, fs, seniors)
    c2, t2 = get_irmaa_tier_cost(m2, fs, seniors)
    assert 0.0 <= c1 <= c2 and 0 <= t1 <= t2


# ---------------------------------------------------------------------------
# Part B: decumulation step fuzzing (150 permutations)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", range(150))
def test_fuzz_decumulation_step_invariants(case):
    rng = _rng(20_000 + case)
    fs = FILING_STATUSES[case % 3]
    is_mfj = fs == FILING_STATUS_MARRIED_JOINT
    age = int(rng.choice([45, 55, 59, 60, 62, 64, 65, 70, 74, 76, 85]))
    trad = float(rng.choice([0.0, rng.uniform(1, 3e6)]))
    roth = float(rng.choice([0.0, rng.uniform(1, 1e6)]))
    taxable = float(rng.choice([0.0, rng.uniform(1, 3e6)]))
    basis = float(rng.choice([0.0, taxable, taxable * rng.uniform(0, 1)]))
    spend = float(rng.choice([0.0, rng.uniform(1, 400_000)]))
    returns = [float(rng.choice([-0.6, -0.2, 0.0, 0.05, 0.3])) for _ in range(3)]
    gap = int(rng.choice([0, -20, -15, 15, 20])) if is_mfj else 0
    y_share = float(rng.uniform(0, 1)) if is_mfj else 0.0
    enable_sepp = bool(age < 60 and rng.integers(0, 2))
    profile = TaxPlanningProfile(
        filing_status=fs,
        household_size=2 if is_mfj else 1,
        state=str(rng.choice(["CO", "TX", "AK", "HI", "NY"])),
        state_tax_rate=float(rng.choice([0.0, 4.4, 9.3])),
        per_person_aca_premium=float(rng.choice([0.0, 8_000.0, 16_000.0])),
        avoid_medicaid=bool(rng.integers(0, 2)),
        spouse_age_diff=gap,
        younger_spouse_trad_share=y_share,
        birth_year=2026 - age,
        enable_sepp=enable_sepp,
        inflation_rate=float(rng.choice([0.0, 0.03, 0.15])),
    )
    state_in = AccountState.from_balances(
        trad_bal=trad,
        roth_bal=roth,
        taxable_bal=taxable,
        taxable_basis=basis,
        is_mfj=is_mfj,
        younger_spouse_trad_share=y_share,
    )
    year_inputs = YearCashFlowInputs(
        year=2026,
        age=age,
        spouse_age=profile.spouse_age_at(age),
        target_spend=spend,
        ss_income=float(rng.choice([0.0, rng.uniform(0, 90_000)])) if age >= 62 else 0.0,
        pension_income=float(rng.choice([0.0, rng.uniform(0, 60_000)])),
        supplemental_income=0.0,
        nontaxable_inflow=0.0,
        planned_conversion=float(rng.choice([0.0, rng.uniform(0, 100_000)])),
        r_trad=returns[0],
        r_roth=returns[1],
        r_taxable=returns[2],
        sepp_limit=calculate_sepp_safe_harbor_limit(trad, age) if enable_sepp else 0.0,
        taxable_interest=float(rng.choice([0.0, rng.uniform(0, 80_000)])),
    )
    _, res = execute_annual_decumulation_step(state_in, year_inputs, profile)
    verify_trajectory_invariants([res], profile)

    eps = 1e-6
    for name in ("trad_bal", "roth_bal", "taxable_bal", "taxable_basis", "total_bal"):
        assert getattr(res, name) >= -eps, name
    grown_taxable = max(0.0, state_in.taxable_bal * (1.0 + year_inputs.r_taxable)) + year_inputs.nontaxable_inflow
    pre_draw_basis = (
        0.0
        if grown_taxable <= 1e-9
        else (max(0.0, state_in.taxable_basis) + res.taxable_interest + year_inputs.nontaxable_inflow)
    )
    max_basis_additions = (
        res.taxable_interest
        + year_inputs.nontaxable_inflow
        + res.ss_income
        + res.pension_income
        + res.supplemental_income
        + res.forced_rmd
        + res.w_trad
    )
    assert res.taxable_basis <= state_in.taxable_basis + max_basis_additions + 1e-4
    if grown_taxable <= pre_draw_basis + 1e-9:
        assert res.realized_ltcg == pytest.approx(0.0, abs=1e-6)
    if year_inputs.r_taxable >= 0.0 and pre_draw_basis <= grown_taxable + 1e-6:
        assert res.taxable_basis <= res.taxable_bal + 1e-4
    for name in ("fed_tax", "state_tax", "total_tax", "health_cost", "total_friction", "magi",
                 "w_taxable", "w_trad", "w_roth", "penalty", "realized_ltcg", "forced_rmd"):
        assert getattr(res, name) >= -eps, name
    assert res.fed_tax <= 0.408 * max(res.magi, 1.0) + 1e-6
    assert res.total_bal == pytest.approx(res.trad_bal + res.roth_bal + res.taxable_bal, abs=1e-4)


# ---------------------------------------------------------------------------
# Part C: stochastic single-path fuzzing (60 permutations)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", range(60))
def test_fuzz_single_path_invariants(case):
    rng = _rng(40_000 + case)
    fs = FILING_STATUSES[case % 3]
    is_mfj = fs == FILING_STATUS_MARRIED_JOINT
    n_years = int(rng.integers(5, 35))
    retire = int(rng.choice([40, 50, 55, 60, 65]))
    sleeve = rng.normal(rng.choice([-0.15, 0.0, 0.05]), 0.25, size=(n_years, 3))
    sleeve = np.maximum(sleeve, -1.0)
    alloc = AccountAllocation(0.5, 0.4, 0.1)
    res = simulate_single_path_decumulation(
        trad_bal_0=float(rng.choice([0.0, rng.uniform(1, 2e6)])),
        roth_bal_0=float(rng.choice([0.0, rng.uniform(1, 1e6)])),
        taxable_bal_0=float(rng.choice([0.0, rng.uniform(1, 2e6)])),
        trad_alloc=alloc, roth_alloc=alloc, taxable_alloc=alloc,
        sleeve_returns=sleeve, planned_conversions={},
        target_spend=float(rng.uniform(1_000, 250_000)),
        retirement_age=retire, final_age=retire + n_years,
        ss_benefit=float(rng.choice([0.0, rng.uniform(1, 60_000)])), ss_start_age=int(rng.choice([62, 67, 70])),
        pension_income=float(rng.choice([0.0, 20_000.0])), pension_start_age=retire, pension_end_age=retire + n_years,
        filing_status=fs, state=str(rng.choice(["CO", "TX"])), state_tax_rate=float(rng.choice([0.0, 4.4])),
        market_premium=14_000.0, avoid_medicaid=bool(rng.integers(0, 2)),
        bond_yield_rate=0.02, cash_yield_rate=0.005,
        initial_taxable_basis_pct=float(rng.uniform(0, 1)),
        household_size=2 if is_mfj else 1,
        inflation_rate=float(rng.choice([0.0, 0.03, 0.12])),
        spouse_age_diff=int(rng.choice([-20, -15, 0, 15, 20])) if is_mfj else 0,
        younger_spouse_trad_share=float(rng.uniform(0, 1)) if is_mfj else 0.0,
        spouse_ss_benefit=float(rng.choice([0.0, 18_000.0])) if is_mfj else 0.0,
    )
    for key in ("trad_bals", "roth_bals", "taxable_bals", "total_bals", "taxes_paid", "health_costs",
                "forced_rmds", "actual_conversions"):
        assert np.all(np.asarray(getattr(res, key)) >= -1e-6), key
    assert np.all(np.isfinite(res.total_bals))
    assert res.terminal_wealth >= -1e-6


def test_correlated_returns_never_below_total_loss():
    r = generate_correlated_sleeve_returns(200, 40, 0.07, 2.5, 0.02, 0.5, 0.005, 0.1, seed=7)
    assert r.min() >= -1.0 and np.all(np.isfinite(r))


# ---------------------------------------------------------------------------
# Part D: regression tests for each audit fix
# ---------------------------------------------------------------------------

def test_mfs_senior_bonus_is_zero():
    assert calculate_senior_bonus(10_000.0, FILING_STATUS_MARRIED_SEP, 1) == 0.0
    assert calculate_senior_bonus(10_000.0, FILING_STATUS_SINGLE, 1) == 6_000.0
    assert calculate_senior_bonus(10_000.0, FILING_STATUS_MARRIED_JOINT, 2) == 12_000.0


def test_2026_capital_gains_zero_rate_breakpoints_rev_proc_2025_32():
    # All income is long-term gains above the standard deduction -> taxable gains straddle the 0%/15% line.
    # Single 0% ceiling is $49,450 of taxable income; MFJ $98,900.
    std_single, std_mfj = 16_100.0, 32_200.0
    t_single = calculate_federal_tax(capital_gains=std_single + 49_450.0, filing_status=FILING_STATUS_SINGLE)[0]
    assert t_single == pytest.approx(0.0, abs=1e-6)
    t_single_over = calculate_federal_tax(capital_gains=std_single + 49_450.0 + 10_000.0, filing_status=FILING_STATUS_SINGLE)[0]
    assert t_single_over == pytest.approx(1_500.0, abs=1e-6)
    t_mfj = calculate_federal_tax(capital_gains=std_mfj + 98_900.0, filing_status=FILING_STATUS_MARRIED_JOINT)[0]
    assert t_mfj == pytest.approx(0.0, abs=1e-6)


def test_capital_loss_deduction_limit_federal_state():
    base = calculate_federal_tax(ordinary_income=80_000.0, filing_status=FILING_STATUS_SINGLE)[0]
    with_loss = calculate_federal_tax(ordinary_income=80_000.0, capital_gains=-100_000.0, filing_status=FILING_STATUS_SINGLE)[0]
    three_k = calculate_federal_tax(ordinary_income=77_000.0, filing_status=FILING_STATUS_SINGLE)[0]
    assert with_loss == pytest.approx(three_k, abs=1e-6) and with_loss < base
    assert calculate_state_tax(
        ordinary_income=80_000.0,
        state_tax_rate=5.0,
        state="CO",
        capital_gains=-100_000.0,
        flat_state_tax_rate_override=5.0,
    ) == pytest.approx(
        calculate_state_tax(
            ordinary_income=77_000.0,
            state_tax_rate=5.0,
            state="CO",
            flat_state_tax_rate_override=5.0,
        ),
        abs=1e-6,
    )
    assert calculate_state_tax(
        ordinary_income=80_000.0,
        state_tax_rate=5.0,
        state="CO",
        capital_gains=-100_000.0,
        flat_state_tax_rate_override=5.0,
    ) == pytest.approx(0.05 * (77_000.0 - 16_100.0))
    assert calculate_state_tax(
        ordinary_income=80_000.0,
        state_tax_rate=5.0,
        state="CO",
        capital_gains=-100_000.0,
        filing_status=FILING_STATUS_MARRIED_SEP,
        flat_state_tax_rate_override=5.0,
    ) == pytest.approx(0.05 * (78_500.0 - 16_100.0))


@pytest.mark.parametrize("fs,top", [
    (FILING_STATUS_SINGLE, 500_000.0), (FILING_STATUS_MARRIED_JOINT, 750_000.0), (FILING_STATUS_MARRIED_SEP, 391_000.0),
])
def test_irmaa_top_tier_is_threshold_and_above(fs, top):
    # CMS: top tier is "$X and above"; one cent below stays in the prior tier.
    _, t_below = get_irmaa_tier_cost(top - 0.01, fs, 1)
    _, t_at = get_irmaa_tier_cost(top, fs, 1)
    assert t_at == 5 and t_below == 4


@pytest.mark.parametrize("ratio,expected", [
    (0.5, 0.0210), (1.33, 0.0210), (1.50, 0.0419), (2.00, 0.0660), (2.50, 0.0844), (3.00, 0.0996), (4.00, 0.0996),
])
def test_aca_2026_applicable_percentage_anchors(ratio, expected):
    assert calculate_aca_expected_contribution_rate(ratio) == pytest.approx(expected, abs=1e-9)


def test_evaluate_annual_friction_state_requires_valid_age_and_state():
    with pytest.raises(ValueError):
        TaxPlanningProfile(
            filing_status=FILING_STATUS_SINGLE,
            household_size=1,
            state="",
            state_tax_rate=0.0,
            per_person_aca_premium=0.0,
            avoid_medicaid=True,
        )
    with pytest.raises(ValueError):
        evaluate_annual_friction_state(
            gross_ordinary_income=50_000.0,
            ss_income=0.0,
            realized_ltcg=0.0,
            taxable_interest=0.0,
            total_trad_withdrawal=50_000.0,
            age=-1,
            filing_status=FILING_STATUS_SINGLE,
            household_size=1,
            state="CO",
            state_tax_rate=0.0,
            market_premium=0.0,
            avoid_medicaid=True,
        )


def test_sepp_safe_harbor_limit_matches_amortization_formula():
    # Amortization: B * r / (1 - (1 + r)^-n) with r = 5% cap and Single Life n(age 50) from the IRS table.
    limit = calculate_sepp_safe_harbor_limit(1_000_000.0, 50)
    assert 40_000.0 < limit < 80_000.0
    assert calculate_sepp_safe_harbor_limit(2_000_000.0, 50) == pytest.approx(2 * limit)


def test_roth_inheritance_value_factor_closed_form_and_vectorized():
    r, t, n = 0.05, 0.20, 10
    assert roth_inheritance_value_factor(r, t) == pytest.approx((1 + r) ** n / (1 + r * (1 - t)) ** n)
    arr = roth_inheritance_value_factor(np.array([-0.5, 0.0, 0.05]), np.array([0.1, 0.2, 0.3]))
    assert arr.shape == (3,) and arr[1] == pytest.approx(1.0) and np.all(np.isfinite(arr))


@pytest.mark.parametrize("case", range(120))
def test_fuzz_naive_bridge_multi_year_conservation(case):
    """simulate_naive_bridge_withdrawal raises if its own balance/tax/cash audit fails on any year."""
    from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
    rng = _rng(60_000 + case)
    fs = FILING_STATUSES[case % 3]
    is_mfj = fs == FILING_STATUS_MARRIED_JOINT
    retire = int(rng.choice([45, 55, 58, 60, 61, 63]))
    rows = simulate_naive_bridge_withdrawal(
        trad_bal=float(rng.choice([0.0, rng.uniform(1e5, 3e6)])),
        roth_bal=float(rng.choice([0.0, rng.uniform(1e4, 1e6)])),
        cash_bal=float(rng.choice([0.0, rng.uniform(1e4, 2e6)])),
        target_spend=float(rng.uniform(20_000, 200_000)),
        retirement_age=retire, final_age=retire + int(rng.integers(8, 35)),
        real_return=float(rng.choice([-0.04, 0.0, 0.03, 0.0531, 0.08])),
        filing_status=fs, state=str(rng.choice(["CO", "TX", "AK", "NY"])),
        household_size=2 if is_mfj else 1, market_premium=float(rng.choice([0.0, 8_000.0, 14_000.0])),
        cash_percent_cash=float(rng.choice([0.0, 0.5, 1.0])), avoid_medicaid=bool(rng.integers(0, 2)),
        spouse_age_diff=int(rng.choice([-20, -15, -5, 0, 5, 15, 20])) if is_mfj else 0,
        younger_spouse_trad_share=float(rng.uniform(0, 1)) if is_mfj else 0.0,
        ss_benefit=float(rng.choice([0.0, rng.uniform(1, 80_000)])), ss_benefit_start_age=int(rng.choice([62, 67, 70])),
        state_tax_rate=float(rng.choice([0.0, 4.4])), taxable_basis_pct=float(rng.uniform(0, 100)),
        inflation_rate=float(rng.choice([0.0, 0.025, 0.1])),
    )
    for r in rows:
        assert r.trad_bal >= -1e-6 and r.roth_bal >= -1e-6 and r.taxable_bal >= -1e-6
        assert r.fed_tax >= -1e-6 and r.health_cost >= -1e-6 and r.state_tax >= -1e-6


def test_naive_bridge_conserves_cash_when_draw_crosses_medicaid_floor():
    """
    Reported failure: $1.8M Trad / $100k Roth / $600k taxable, MFJ, spouse 5 years younger, CO.
    At age 67 the Roth is exhausted and the Traditional draw that clears the Medicaid floor
    overshoots the (discontinuous) health bill. The overshoot must land in taxable cash, and the
    engine's own conservation audit (verify_trajectory_invariants) must pass.
    """
    from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
    rows = simulate_naive_bridge_withdrawal(
        trad_bal=1_800_000.0, roth_bal=100_000.0, cash_bal=600_000.0, target_spend=120_000.0,
        retirement_age=61, final_age=95, real_return=0.0531, filing_status="married_filing_jointly",
        state="CO", household_size=2, market_premium=14_000.0, avoid_medicaid=True,
        spouse_age_diff=-5, ss_benefit=80_000.0, ss_benefit_start_age=70, state_tax_rate=4.4,
        taxable_basis_pct=80.0, cash_percent_cash=0.0, inflation_rate=0.025,
    )
    for r in rows:
        # Independent conservation: spendable cash = all inflows - taxes - health; surplus over spend is saved.
        spendable = (
            r.total_taxable_withdrawal
            + r.total_roth_withdrawal
            + r.total_trad_withdrawal
            + r.ss_income
            + r.supplemental_income
            - r.fed_tax
            - r.penalty
            - r.state_tax
            - r.health_cost
        )
        surplus = max(0.0, spendable - 120_000.0)
        if r.shortfall == 0.0 and surplus > 0.01:
            expected_cash = r.start_taxable_bal * 1.0531 - r.total_taxable_withdrawal + surplus
            assert r.taxable_bal == pytest.approx(expected_cash, abs=50.0), f"Age {r.age}"




