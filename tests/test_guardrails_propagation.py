"""
Targeted unit, cache-key, validation, and propagation tests for the four
Flexible Spending Guardrails parameters across `ebenezer/finance/*`.
"""
from ebenezer.finance.date_utils import eastern_today

import pytest

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    CALC_MAX_CHANGE_CAP,
    CALC_MAX_SWR_ADJUSTMENT,
    CALC_MAX_WITHDRAWAL_FLOOR,
    CALC_MIN_CHANGE_CAP,
    CALC_MIN_SWR_ADJUSTMENT,
    CALC_MIN_WITHDRAWAL_FLOOR,
    DecumulationKeys,
    InvalidInputError,
)
from ebenezer.finance.decumulation import (
    build_planning_context,
    evaluate_early_retirement_sorr_scenarios,
    simulate_retirement_decumulation,
)
from ebenezer.finance.decumulation_cache import cached_stochastic_cone
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.sor_engine import simulate_monte_carlo_paths
from ebenezer.finance.stochastic_tax_engine import simulate_stochastic_decumulation_cone
from ebenezer.finance.tax_engine import FILING_STATUS_MARRIED_JOINT, FILING_STATUS_SINGLE


def _base_profile(**overrides):
    cur_yr = eastern_today().year
    K = DecumulationKeys
    prof = {
        K.PERSON_1_NAME: "Alex",
        K.PERSON_2_NAME: "Sam",
        K.AGE: 58,
        K.SPOUSE_AGE: 56,
        K.BIRTH_YEAR: cur_yr - 58,
        K.SPOUSE_BIRTH_YEAR: cur_yr - 56,
        K.HAS_PARTNER: True,
        K.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
        K.HOUSEHOLD_SIZE: 2,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 4.4,
        K.RETIREMENT_AGE: 60,
        K.SPOUSE_RETIREMENT_AGE: 60,
        K.PLAN_END_AGE: 88,
        K.IS_RETIRED: False,
        K.SPOUSE_IS_RETIRED: False,
        K.STARTING_NET_PAY_ANNUAL: 230_000.0,
        K.JOINT_PAYCHECK_P1_SHARE_PCT: (150_000.0 / 230_000.0) * 100.0,
        K.SS_ANNUAL_FRA: 32_000.0,
        K.SS_CLAIM_AGE: 67,
        K.SPOUSE_SS_ANNUAL_FRA: 24_000.0,
        K.SPOUSE_SS_CLAIM_AGE: 67,
        K.PENSION_ANNUAL: 0.0,
        K.PENSION_START_AGE: 65,
        K.PENSION_END_AGE: 88,
        K.SPOUSE_PENSION_ANNUAL: 0.0,
        K.ACA_BENCHMARK_PREMIUM: 12_000.0,
        K.PRIOR_2YR_MAGI: 130_000.0,
        K.PRIOR_1YR_MAGI: 130_000.0,
        K.SPENDING_POLICY: K.SPENDING_POLICY_DYNAMIC,
        "swr_target_pct": 4.5,
    }
    prof.update(overrides)
    return prof


def _base_buckets():
    K = DecumulationKeys
    return {
        K.TRAD_BAL: 950_000.0,
        K.PERSON_1_TRAD_BAL: 600_000.0,
        K.PERSON_2_TRAD_BAL: 350_000.0,
        K.ROTH_BAL: 240_000.0,
        K.TAXABLE_BAL: 210_000.0,
        K.CASH_BAL: 40_000.0,
        K.TAXABLE_BASIS_TOTAL: 150_000.0,
        "liquid_net_worth": 1_440_000.0,
        K.OVERALL_ALLOCATION: {
            K.STOCK_PCT: 65.0,
            K.BOND_PCT: 25.0,
            K.CASH_PCT: 10.0,
        },
    }


def test_planning_context_guardrail_defaults_zero_preservation_and_policy_normalization() -> None:
    buckets = _base_buckets()

    # 1. Missing guardrail keys default cleanly to (50.0, 5.0, 2.5, 90.0)
    ctx_def = build_planning_context(_base_profile(), buckets)
    assert ctx_def.swr_adjustment == pytest.approx(CALC_DEFAULT_SWR_ADJUSTMENT)
    assert ctx_def.change_cap_upper == pytest.approx(CALC_DEFAULT_CHANGE_CAP_UPPER)
    assert ctx_def.change_cap_lower == pytest.approx(CALC_DEFAULT_CHANGE_CAP_LOWER)
    assert ctx_def.withdrawal_floor == pytest.approx(CALC_DEFAULT_WITHDRAWAL_FLOOR)

    # 2. Explicit 0.0 values are preserved (never treated as falsy)
    ctx_zero = build_planning_context(
        _base_profile(
            swr_adjustment=0.0,
            change_cap_upper=0.0,
            change_cap_lower=0.0,
            withdrawal_floor=0.0,
        ),
        buckets,
    )
    assert ctx_zero.swr_adjustment == 0.0
    assert ctx_zero.change_cap_upper == 0.0
    assert ctx_zero.change_cap_lower == 0.0
    assert ctx_zero.withdrawal_floor == 0.0

    # 3. Policy aliases normalize while preserving stored numeric guardrail values
    for raw_pol, expected_pol in [
        ("guardrails", DecumulationKeys.SPENDING_POLICY_DYNAMIC),
        ("dynamic_guardrails", DecumulationKeys.SPENDING_POLICY_DYNAMIC),
        ("fixed", DecumulationKeys.SPENDING_POLICY_FIXED),
    ]:
        ctx_pol = build_planning_context(
            _base_profile(
                spending_policy=raw_pol,
                swr_adjustment=125.0,
                change_cap_upper=18.0,
                change_cap_lower=7.5,
                withdrawal_floor=82.0,
            ),
            buckets,
        )
        assert ctx_pol.spending_policy == expected_pol
        assert ctx_pol.swr_adjustment == pytest.approx(125.0)
        assert ctx_pol.change_cap_upper == pytest.approx(18.0)
        assert ctx_pol.change_cap_lower == pytest.approx(7.5)
        assert ctx_pol.withdrawal_floor == pytest.approx(82.0)


def test_stochastic_cone_defaults_parameter_sensitivity_and_zero_floor_preservation() -> None:
    common = dict(
        trad_bal=600_000.0,
        roth_bal=250_000.0,
        cash_bal=200_000.0,
        taxable_basis_pct=75.0,
        base_spend=55_000.0,
        retirement_age=65,
        final_age=85,
        real_return=0.05,
        volatility=0.18,
        ss_benefit=20_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        spending_policy="dynamic",
        runs=40,
        start_year=2026,
        seed=42,
    )

    cone_implicit = simulate_stochastic_decumulation_cone(**common)
    cone_explicit = simulate_stochastic_decumulation_cone(
        **common,
        swr_adjustment=CALC_DEFAULT_SWR_ADJUSTMENT,
        change_cap_upper=CALC_DEFAULT_CHANGE_CAP_UPPER,
        change_cap_lower=CALC_DEFAULT_CHANGE_CAP_LOWER,
        withdrawal_floor=CALC_DEFAULT_WITHDRAWAL_FLOOR,
    )
    assert cone_implicit.p10 == cone_explicit.p10
    assert cone_implicit.p50 == cone_explicit.p50
    assert cone_implicit.p90 == cone_explicit.p90
    assert cone_implicit.spending_p10 == cone_explicit.spending_p10
    assert cone_implicit.spending_p50 == cone_explicit.spending_p50
    assert cone_implicit.spending_p90 == cone_explicit.spending_p90
    assert cone_implicit.survival_rate_pct == cone_explicit.survival_rate_pct

    # swr_adjustment sensitivity: 10.0 vs 150.0 increases spending dispersion
    cone_low_adj = simulate_stochastic_decumulation_cone(**common, swr_adjustment=10.0, change_cap_upper=25.0, change_cap_lower=20.0)
    cone_high_adj = simulate_stochastic_decumulation_cone(**common, swr_adjustment=150.0, change_cap_upper=25.0, change_cap_lower=20.0)
    spread_low = max(hi - lo for lo, hi in zip(cone_low_adj.spending_p10[1:], cone_low_adj.spending_p90[1:]))
    spread_high = max(hi - lo for lo, hi in zip(cone_high_adj.spending_p10[1:], cone_high_adj.spending_p90[1:]))
    assert spread_high > spread_low

    # change_cap_upper sensitivity: 0.0 vs 25.0 increases upper spending p90
    common_up = {**common, "real_return": 0.08}
    cone_cap_up_0 = simulate_stochastic_decumulation_cone(**common_up, swr_adjustment=150.0, change_cap_upper=0.0)
    cone_cap_up_25 = simulate_stochastic_decumulation_cone(**common_up, swr_adjustment=150.0, change_cap_upper=25.0)
    assert max(cone_cap_up_25.spending_p90[1:]) > max(cone_cap_up_0.spending_p90[1:])

    # change_cap_lower sensitivity: 0.0 vs 20.0 cuts spending faster in early downturn years and improves terminal p50
    common_down = {**common, "real_return": -0.02, "base_spend": 65_000.0}
    cone_cap_dn_0 = simulate_stochastic_decumulation_cone(
        **common_down, swr_adjustment=150.0, change_cap_lower=0.0, withdrawal_floor=50.0
    )
    cone_cap_dn_20 = simulate_stochastic_decumulation_cone(
        **common_down, swr_adjustment=150.0, change_cap_lower=20.0, withdrawal_floor=50.0
    )
    assert cone_cap_dn_20.spending_p10[1] < cone_cap_dn_0.spending_p10[1]
    assert cone_cap_dn_20.spending_p10[2] < cone_cap_dn_0.spending_p10[2]
    assert cone_cap_dn_20.p50[-1] >= cone_cap_dn_0.p50[-1]

    # withdrawal_floor sensitivity: 50.0 allows cuts below base_spend while 100.0 floors at base_spend
    common_floor = {
        **common,
        "trad_bal": 1_200_000.0,
        "roth_bal": 400_000.0,
        "cash_bal": 300_000.0,
        "real_return": -0.02,
        "base_spend": 65_000.0,
        "final_age": 75,
    }
    cone_floor_50 = simulate_stochastic_decumulation_cone(
        **common_floor, swr_adjustment=150.0, change_cap_lower=25.0, withdrawal_floor=50.0
    )
    cone_floor_100 = simulate_stochastic_decumulation_cone(
        **common_floor, swr_adjustment=150.0, change_cap_lower=25.0, withdrawal_floor=100.0
    )
    assert min(cone_floor_50.spending_p10[1:]) < 65_000.0
    assert min(cone_floor_100.spending_p10[1:]) >= 65_000.0 - 0.01

    # 0.0 preservation: swr_adjustment=0.0 under dynamic keeps constant baseline spending
    cone_zero_adj = simulate_stochastic_decumulation_cone(**common, swr_adjustment=0.0)
    assert cone_zero_adj.spending_p10 == cone_zero_adj.spending_p50 == cone_zero_adj.spending_p90


def test_stochastic_cone_fixed_policy_ignores_swr_adjustment() -> None:
    common = dict(
        trad_bal=600_000.0,
        roth_bal=250_000.0,
        cash_bal=200_000.0,
        taxable_basis_pct=75.0,
        base_spend=55_000.0,
        retirement_age=65,
        final_age=80,
        real_return=0.05,
        volatility=0.16,
        spending_policy="fixed",
        runs=30,
        start_year=2026,
        seed=42,
    )
    cone_a = simulate_stochastic_decumulation_cone(
        **common,
        swr_adjustment=150.0,
        change_cap_upper=25.0,
        change_cap_lower=20.0,
        withdrawal_floor=60.0,
    )
    cone_b = simulate_stochastic_decumulation_cone(**common, swr_adjustment=0.0)
    assert cone_a.spending_policy == "fixed"
    assert cone_a.p10 == cone_b.p10
    assert cone_a.p50 == cone_b.p50
    assert cone_a.p90 == cone_b.p90
    assert cone_a.spending_p10 == cone_b.spending_p10
    assert cone_a.spending_p50 == cone_b.spending_p50
    assert cone_a.spending_p90 == cone_b.spending_p90
    assert cone_a.survival_rate_pct == cone_b.survival_rate_pct


def test_stochastic_cone_and_sorr_guardrail_bounds_validation() -> None:
    cone_base = dict(
        trad_bal=400_000.0,
        roth_bal=100_000.0,
        cash_bal=100_000.0,
        taxable_basis_pct=80.0,
        base_spend=30_000.0,
        retirement_age=65,
        final_age=70,
        real_return=0.05,
        volatility=0.12,
        runs=12,
        start_year=2026,
        seed=42,
    )
    sorr_base = dict(
        initial_wealth=800_000.0,
        annual_spend=32_000.0,
        retirement_age=65,
        start_year=2026,
        horizon_years=10,
        real_return=0.05,
        volatility=0.12,
        spending_policy="dynamic",
        mc_runs=25,
    )

    bad_cases = [
        ("swr_adjustment", [True, False, None, "50", float("nan"), float("inf"), float("-inf"), CALC_MIN_SWR_ADJUSTMENT - 0.01, CALC_MAX_SWR_ADJUSTMENT + 0.01]),
        ("change_cap_upper", [True, False, None, "5", float("nan"), float("inf"), CALC_MIN_CHANGE_CAP - 0.01, CALC_MAX_CHANGE_CAP + 0.01]),
        ("change_cap_lower", [True, False, None, "2.5", float("nan"), float("inf"), CALC_MIN_CHANGE_CAP - 0.01, CALC_MAX_CHANGE_CAP + 0.01]),
        ("withdrawal_floor", [True, False, None, "90", float("nan"), float("inf"), CALC_MIN_WITHDRAWAL_FLOOR - 0.01, CALC_MAX_WITHDRAWAL_FLOOR + 0.01]),
    ]
    for param, bad_vals in bad_cases:
        for bad_val in bad_vals:
            with pytest.raises(InvalidInputError):
                simulate_stochastic_decumulation_cone(**{**cone_base, param: bad_val})
            with pytest.raises(InvalidInputError):
                evaluate_early_retirement_sorr_scenarios(**{**sorr_base, param: bad_val})

    # Inclusive boundary values succeed
    cone_min = simulate_stochastic_decumulation_cone(
        **cone_base,
        swr_adjustment=CALC_MIN_SWR_ADJUSTMENT,
        change_cap_upper=CALC_MIN_CHANGE_CAP,
        change_cap_lower=CALC_MIN_CHANGE_CAP,
        withdrawal_floor=CALC_MIN_WITHDRAWAL_FLOOR,
    )
    cone_max = simulate_stochastic_decumulation_cone(
        **cone_base,
        swr_adjustment=CALC_MAX_SWR_ADJUSTMENT,
        change_cap_upper=CALC_MAX_CHANGE_CAP,
        change_cap_lower=CALC_MAX_CHANGE_CAP,
        withdrawal_floor=CALC_MAX_WITHDRAWAL_FLOOR,
    )
    assert len(cone_min.years) == 6
    assert len(cone_max.years) == 6


def test_cached_stochastic_cone_lru_key_differentiates_all_four_params() -> None:
    cached_stochastic_cone.cache_clear()
    base_kwargs = dict(
        trad_bal=500_000.0,
        roth_bal=150_000.0,
        cash_bal=100_000.0,
        taxable_basis_pct=80.0,
        base_spend=40_000.0,
        retirement_age=65,
        final_age=75,
        real_return=0.05,
        volatility=0.14,
        ss_benefit=20_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        per_person_market_premium=0.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.0,
        enable_sepp=False,
        state_tax_rate=0.0,
        spending_policy="dynamic",
        stocks_share=0.60,
        bonds_share=0.30,
        cash_share=0.10,
        conv_items=(),
        trad_w_items=(),
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        mc_runs=20,
        cone_start_yr=2026,
        swr_adjustment=50.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=90.0,
    )

    cached_stochastic_cone(**base_kwargs)
    info = cached_stochastic_cone.cache_info()
    assert (info.misses, info.hits) == (1, 0)

    cached_stochastic_cone(**base_kwargs)
    info = cached_stochastic_cone.cache_info()
    assert (info.misses, info.hits) == (1, 1)

    for idx, (k, v) in enumerate(
        [
            ("swr_adjustment", 120.0),
            ("change_cap_upper", 20.0),
            ("change_cap_lower", 15.0),
            ("withdrawal_floor", 70.0),
        ],
        start=2,
    ):
        cached_stochastic_cone(**{**base_kwargs, k: v})
        info = cached_stochastic_cone.cache_info()
        assert (info.misses, info.hits) == (idx, 1)


def test_simulate_lifecycle_trajectories_propagates_guardrails_and_preserves_zero() -> None:
    buckets = _base_buckets()
    common_args = dict(
        buckets=buckets,
        base_annual_spend=78_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.16,
        enable_roth_conversions=True,
        mc_runs=30,
        current_year=2026,
    )

    res_def = simulate_lifecycle_trajectories(
        profile=_base_profile(
            swr_adjustment=50.0,
            change_cap_upper=5.0,
            change_cap_lower=2.5,
            withdrawal_floor=90.0,
        ),
        **common_args,
    )
    res_custom = simulate_lifecycle_trajectories(
        profile=_base_profile(
            swr_adjustment=150.0,
            change_cap_upper=25.0,
            change_cap_lower=20.0,
            withdrawal_floor=60.0,
        ),
        **common_args,
    )
    # Both DP/naive deterministic trajectories and stochastic cone respond to dynamic guardrail params
    assert res_def.trajectory_rows != res_custom.trajectory_rows
    assert res_def.naive_trajectory_rows != res_custom.naive_trajectory_rows
    assert (
        res_def.retirement_wealth_cone.spending_p90 != res_custom.retirement_wealth_cone.spending_p90
        or res_def.retirement_wealth_cone.spending_p10 != res_custom.retirement_wealth_cone.spending_p10
    )

    # 0.0 swr_adjustment under dynamic preserves 0.0 (zero spending spread)
    res_zero = simulate_lifecycle_trajectories(
        profile=_base_profile(swr_adjustment=0.0),
        **common_args,
    )
    assert res_zero.retirement_wealth_cone.spending_p10 == res_zero.retirement_wealth_cone.spending_p90

    # Fixed policy ignores non-zero swr_adjustment
    res_fixed_custom = simulate_lifecycle_trajectories(
        profile=_base_profile(
            spending_policy=DecumulationKeys.SPENDING_POLICY_FIXED,
            swr_adjustment=150.0,
        ),
        **common_args,
    )
    res_fixed_zero = simulate_lifecycle_trajectories(
        profile=_base_profile(
            spending_policy=DecumulationKeys.SPENDING_POLICY_FIXED,
            swr_adjustment=0.0,
        ),
        **common_args,
    )
    assert res_fixed_custom.trajectory_rows == res_fixed_zero.trajectory_rows
    assert res_fixed_custom.retirement_wealth_cone == res_fixed_zero.retirement_wealth_cone


def test_sorr_and_retirement_decumulation_guardrail_propagation() -> None:
    common_sorr = dict(
        initial_wealth=1_200_000.0,
        annual_spend=60_000.0,
        retirement_age=60,
        start_year=2026,
        horizon_years=25,
        real_return=0.055,
        volatility=0.16,
        ss_benefit=24_000.0,
        ss_start_age=67,
        spending_policy="dynamic",
        mc_runs=80,
    )
    sorr_def = evaluate_early_retirement_sorr_scenarios(**common_sorr)
    sorr_custom = evaluate_early_retirement_sorr_scenarios(
        **common_sorr,
        swr_adjustment=150.0,
        change_cap_upper=25.0,
        change_cap_lower=20.0,
        withdrawal_floor=60.0,
    )
    by_def = {s["id"]: s for s in sorr_def["scenarios"]}
    by_custom = {s["id"]: s for s in sorr_custom["scenarios"]}
    assert by_def["none"]["median_terminal_wealth"] != by_custom["none"]["median_terminal_wealth"]
    assert by_def["early_bear_2yr"]["median_terminal_wealth"] != by_custom["early_bear_2yr"]["median_terminal_wealth"]

    # Direct parity with simulate_monte_carlo_paths for "none"
    hist_df, _ = simulate_monte_carlo_paths(
        initial_balance=1_200_000.0,
        real_return=5.5,
        stdev=16.0,
        duration=25,
        runs=80,
        mode="Retirement",
        swr=(60_000.0 / 1_200_000.0) * 100.0,
        retirement_age=60,
        ss_benefit=24_000.0,
        ss_start_age=67,
        swr_adjustment=150.0,
        change_cap_upper=25.0,
        change_cap_lower=20.0,
        withdrawal_floor=60.0,
    )
    exp_med = round(float(hist_df.iloc[-1].median()), 2)
    assert by_custom["none"]["median_terminal_wealth"] == pytest.approx(exp_med, abs=1.0)

    # Fixed policy ignores non-zero swr_adjustment
    sorr_fixed_custom = evaluate_early_retirement_sorr_scenarios(
        **{**common_sorr, "spending_policy": "fixed"},
        swr_adjustment=150.0,
    )
    sorr_fixed_zero = evaluate_early_retirement_sorr_scenarios(
        **{**common_sorr, "spending_policy": "fixed"},
        swr_adjustment=0.0,
    )
    assert sorr_fixed_custom["scenarios"] == sorr_fixed_zero["scenarios"]

    # simulate_retirement_decumulation forwards configured guardrails to both cone & SORR (real + nominal)
    buckets = _base_buckets()
    decum_def = simulate_retirement_decumulation(
        profile=_base_profile(
            swr_adjustment=50.0,
            change_cap_upper=5.0,
            change_cap_lower=2.5,
            withdrawal_floor=90.0,
        ),
        buckets=buckets,
        base_annual_spend=72_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.16,
        mc_runs=80,
    )
    decum_custom = simulate_retirement_decumulation(
        profile=_base_profile(
            swr_adjustment=150.0,
            change_cap_upper=25.0,
            change_cap_lower=20.0,
            withdrawal_floor=60.0,
        ),
        buckets=buckets,
        base_annual_spend=72_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.16,
        mc_runs=80,
    )
    assert (
        decum_def["retirement_wealth_cone"]["spending_p90"]
        != decum_custom["retirement_wealth_cone"]["spending_p90"]
    )
    assert (
        decum_def["nominal_retirement_wealth_cone"]["spending_p90"]
        != decum_custom["nominal_retirement_wealth_cone"]["spending_p90"]
    )
    assert (
        decum_def["sorr_scenarios"]["scenarios"][1]["median_terminal_wealth"]
        != decum_custom["sorr_scenarios"]["scenarios"][1]["median_terminal_wealth"]
    )
    assert (
        decum_def["nominal_sorr_scenarios"]["scenarios"][1]["median_terminal_wealth"]
        != decum_custom["nominal_sorr_scenarios"]["scenarios"][1]["median_terminal_wealth"]
    )


def test_lifecycle_stage_3_guardrail_spend_bounds() -> None:
    buckets = _base_buckets()
    total_nw = float(buckets["liquid_net_worth"])
    swr_pct = 4.5
    swr_dec = swr_pct / 100.0
    cash_flow = {
        "true_normalized_annual_run_rate": 72_000.0,
        "core_annual_spend": 72_000.0,
        "annual_savings": 30_000.0,
        "savings_rate_pct": 15.0,
    }

    for cap_up, cap_down in [(5.0, 2.5), (20.0, 10.0), (0.0, 0.0)]:
        prof = _base_profile(
            swr_target_pct=swr_pct,
            change_cap_upper=cap_up,
            change_cap_lower=cap_down,
        )
        tel = compute_lifecycle_telemetry(
            profile=prof,
            buckets=buckets,
            cash_flow=cash_flow,
            real_return=0.055,
            volatility=0.14,
        )
        s3 = tel["all_stages"]["3"]
        assert s3["guardrail_upper_spend"] == pytest.approx(
            round(total_nw * (swr_dec * (1.0 + cap_up / 100.0)), 2)
        )
        assert s3["guardrail_lower_spend"] == pytest.approx(
            round(total_nw * (swr_dec * (1.0 - cap_down / 100.0)), 2)
        )


def test_sorr_post_shock_tail_withdrawal_floor_not_double_compounded() -> None:
    sorr_res = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=1_000_000.0,
        annual_spend=50_000.0,
        retirement_age=60,
        start_year=2026,
        horizon_years=10,
        real_return=-0.02,
        volatility=0.10,
        spending_policy="dynamic",
        mc_runs=50,
        swr_adjustment=160.0,
        change_cap_upper=25.0,
        change_cap_lower=15.0,
        withdrawal_floor=80.0,
    )
    eb = next(s for s in sorr_res["scenarios"] if s["id"] == "early_bear_2yr")

    # Deterministic 2-year shock prefix (-20%, -15%) hits the $40,000 floor (80% of $50,000):
    # Yr 1: bal = 1_000_000 * 0.80 - 50_000 = 750_000; swr = 0.05 * 0.85 = 0.0425; w = max(31_875, 40_000) = 40_000
    # Yr 2: bal = 750_000 * 0.85 - 40_000 = 597_500; swr = 0.0425 * 0.85 = 0.036125; w = max(21_584.69, 40_000) = 40_000
    post_shock_bal = 597_500.0
    post_shock_w = 40_000.0
    rem_swr_pct = (post_shock_w / post_shock_bal) * 100.0

    # Tail floor must remain anchored to $40,000 (tail_floor_pct = 100.0) and un-ratcheted curr_swr = 0.036125
    intended_tail_df, _ = simulate_monte_carlo_paths(
        initial_balance=post_shock_bal,
        real_return=-2.0,
        stdev=10.0,
        duration=8,
        runs=50,
        mode="Retirement",
        swr=rem_swr_pct,
        retirement_age=62,
        swr_adjustment=160.0,
        change_cap_upper=25.0,
        change_cap_lower=15.0,
        withdrawal_floor=100.0,
        annual_withdrawal=post_shock_w,
        baseline_swr_override=0.036125,
        withdrawal_floor_dollars=40_000.0,
    )
    buggy_tail_df, _ = simulate_monte_carlo_paths(
        initial_balance=post_shock_bal,
        real_return=-2.0,
        stdev=10.0,
        duration=8,
        runs=50,
        mode="Retirement",
        swr=rem_swr_pct,
        retirement_age=62,
        swr_adjustment=160.0,
        change_cap_upper=25.0,
        change_cap_lower=15.0,
        withdrawal_floor=80.0,
    )

    intended_p50 = [round(float(v), 2) for v in intended_tail_df.median(axis=1)]
    buggy_p50_end = round(float(buggy_tail_df.iloc[-1].median()), 2)
    assert eb["p50"][2:] == intended_p50
    assert eb["median_terminal_wealth"] == intended_p50[-1]
    assert eb["median_terminal_wealth"] != buggy_p50_end

    # Partial floor (40% -> $20,000) where post-shock curr_withdrawal > withdrawal_floor_amt
    sorr_partial = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=1_000_000.0,
        annual_spend=50_000.0,
        retirement_age=60,
        start_year=2026,
        horizon_years=10,
        real_return=-0.02,
        volatility=0.10,
        spending_policy="dynamic",
        mc_runs=50,
        swr_adjustment=160.0,
        change_cap_upper=25.0,
        change_cap_lower=15.0,
        withdrawal_floor=40.0,
    )
    eb_partial = next(s for s in sorr_partial["scenarios"] if s["id"] == "early_bear_2yr")
    # Yr 1: bal = 750_000; swr = 0.0425; w = max(31_875, 20_000) = 31_875
    # Yr 2: bal = 750_000 * 0.85 - 31_875 = 605_625; swr = 0.036125; w = max(21_878.203125, 20_000) = 21_878.203125
    partial_bal = 605_625.0
    partial_w = partial_bal * (0.05 * 0.85 * 0.85)
    partial_floor_pct = (20_000.0 / partial_w) * 100.0
    partial_tail_df, _ = simulate_monte_carlo_paths(
        initial_balance=partial_bal,
        real_return=-2.0,
        stdev=10.0,
        duration=8,
        runs=50,
        mode="Retirement",
        swr=(partial_w / partial_bal) * 100.0,
        retirement_age=62,
        swr_adjustment=160.0,
        change_cap_upper=25.0,
        change_cap_lower=15.0,
        withdrawal_floor=partial_floor_pct,
    )
    assert eb_partial["p50"][2:] == [round(float(v), 2) for v in partial_tail_df.median(axis=1)]

    # Zero floor: withdrawal_floor=0.0 keeps tail_floor_pct == 0.0
    sorr_zero = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=1_000_000.0,
        annual_spend=50_000.0,
        retirement_age=60,
        start_year=2026,
        horizon_years=10,
        real_return=-0.02,
        volatility=0.10,
        spending_policy="dynamic",
        mc_runs=50,
        swr_adjustment=160.0,
        change_cap_upper=25.0,
        change_cap_lower=15.0,
        withdrawal_floor=0.0,
    )
    eb_zero = next(s for s in sorr_zero["scenarios"] if s["id"] == "early_bear_2yr")
    zero_tail_df, _ = simulate_monte_carlo_paths(
        initial_balance=partial_bal,
        real_return=-2.0,
        stdev=10.0,
        duration=8,
        runs=50,
        mode="Retirement",
        swr=(partial_w / partial_bal) * 100.0,
        retirement_age=62,
        swr_adjustment=160.0,
        change_cap_upper=25.0,
        change_cap_lower=15.0,
        withdrawal_floor=0.0,
    )
    assert eb_zero["p50"][2:] == [round(float(v), 2) for v in zero_tail_df.median(axis=1)]

