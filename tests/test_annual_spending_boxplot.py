"""
Unit & Integration Tests for the Annual Retirement Spending & Investment Income
Yearly Boxplot Quantiles (`StochasticDecumulationConeResult`) and Scorecard
`Min / Median / Max` Retirement Horizon Summaries (`LifecycleTrajectorySummary`).

Covers:
1. Exact quantile monotonicity (`min <= p10 <= p25 <= p50 <= p75 <= p90 <= max`) across
   retirement years only (`retirement_age -> final_age`) for both `spending_*` and
   `portfolio_income_*`.
2. Physical cash-flow bounds (`0.0 <= portfolio_income <= actual_spend`), exclusion of
   internal Roth conversions from `portfolio_income`, downsizing windfall deductions,
   and step-down in `portfolio_income_p50` once Social Security begins at age 67 while
   `spending_p50` remains continuous.
3. Fixed (`p25 == p50 == p75` on solvent early years, `spending_floor_series is None`)
   vs. Flexible Guardrails (`p90 > p50 > p10` after Year 1, `spending_floor_series`
   matching `base_spend * withdrawal_floor / 100`) distributions, plus depleted `$0`
   portfolio edge cases.
4. Exact per-year nominal `(1 + π)^t` inflation scaling in `simulate_retirement_decumulation`
   (`_scale_cone_to_nominal`, `_scale_trajectory_to_nominal`, and direct nominal retirement-row
   `min / median / max` computation in `_scale_summary_to_nominal`, proving non-monotonic
   nominal trajectories do NOT multiply the real median by a single year's inflation factor).
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today

from typing import Any, Dict

import numpy as np
import pytest

from ebenezer.capex_engine import build_lumpy_capex_schedule
from ebenezer.config import DecumulationKeys
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    generate_correlated_sleeve_returns,
    simulate_single_path_decumulation,
    simulate_stochastic_decumulation_cone,
)


def _utc_year() -> int:
    return eastern_today().year


def _build_two_person_profile_and_buckets(
    *,
    age: int = 58,
    retirement_age: int = 62,
    plan_end_age: int = 90,
    is_retired: bool = False,
    spending_policy: str = "fixed",
    swr_adjustment: float = 50.0,
    withdrawal_floor: float = 85.0,
    inflation_rate: float = 0.03,
    ss_fra_1: float = 42_000.0,
    ss_claim_1: int = 67,
    ss_fra_2: float = 30_000.0,
    ss_claim_2: int = 67,
    trad_bal: float = 1_200_000.0,
    roth_bal: float = 400_000.0,
    taxable_bal: float = 600_000.0,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    now_yr = _utc_year()
    spouse_age = age - 2
    spouse_ret_age = retirement_age - 2
    profile: Dict[str, Any] = {
        DecumulationKeys.FILING_STATUS: "married_filing_jointly",
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.PERSON_1_NAME: "Alex",
        DecumulationKeys.PERSON_2_NAME: "Jordan",
        DecumulationKeys.AGE: age,
        DecumulationKeys.BIRTH_YEAR: now_yr - age,
        DecumulationKeys.RETIREMENT_AGE: retirement_age,
        DecumulationKeys.IS_RETIRED: is_retired,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 0.0 if is_retired else 300_000.0,
        DecumulationKeys.JOINT_PAYCHECK_P1_SHARE_PCT: (185_000.0 / 300_000.0) * 100.0,
        DecumulationKeys.SPOUSE_AGE: spouse_age,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: now_yr - spouse_age,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: spouse_ret_age,
        DecumulationKeys.SPOUSE_IS_RETIRED: is_retired,
        DecumulationKeys.PLAN_END_AGE: plan_end_age,
        DecumulationKeys.SPOUSE_PLAN_END_AGE: plan_end_age,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 16_800.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 120_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 120_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: ss_fra_1,
        DecumulationKeys.SS_CLAIM_AGE: ss_claim_1,
        DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: ss_fra_2,
        DecumulationKeys.SPOUSE_SS_CLAIM_AGE: ss_claim_2,
        DecumulationKeys.PENSION_ANNUAL: 0.0,
        DecumulationKeys.PENSION_START_AGE: 65,
        DecumulationKeys.PENSION_END_AGE: 95,
        DecumulationKeys.SPOUSE_PENSION_ANNUAL: 0.0,
        DecumulationKeys.SPOUSE_PENSION_START_AGE: 65,
        DecumulationKeys.SPOUSE_PENSION_END_AGE: 95,
        DecumulationKeys.SPENDING_POLICY: spending_policy,
        DecumulationKeys.SWR_ADJUSTMENT: swr_adjustment,
        DecumulationKeys.CHANGE_CAP_UPPER: 5.0,
        DecumulationKeys.CHANGE_CAP_LOWER: 2.5,
        DecumulationKeys.WITHDRAWAL_FLOOR: withdrawal_floor,
        DecumulationKeys.INFLATION_RATE: inflation_rate,
        DecumulationKeys.LEGACY_TAX_RATE: 0.24,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.ENABLE_SEPP: False,
    }
    buckets: Dict[str, Any] = {
        DecumulationKeys.TRAD_BAL: trad_bal,
        DecumulationKeys.PERSON_1_TRAD_BAL: trad_bal * 0.65,
        DecumulationKeys.PERSON_2_TRAD_BAL: trad_bal * 0.35,
        DecumulationKeys.YOUNGER_SPOUSE_TRAD_SHARE: 0.35 if trad_bal > 0.0 else 0.0,
        DecumulationKeys.ROTH_BAL: roth_bal,
        DecumulationKeys.TAXABLE_BAL: taxable_bal,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: taxable_bal * 0.75,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 60.0,
            DecumulationKeys.BOND_PCT: 30.0,
            DecumulationKeys.CASH_PCT: 10.0,
        },
    }
    return profile, buckets


def test_quantile_ordering_bounds_and_ss_step_down_at_67() -> None:
    now_yr = _utc_year()
    ret_age = 62
    final_age = 82
    n_years = final_age - ret_age
    base_spend = 100_000.0
    ss_benefit = 42_000.0

    cone = simulate_stochastic_decumulation_cone(
        trad_bal=1_400_000.0,
        roth_bal=500_000.0,
        cash_bal=700_000.0,
        taxable_basis_pct=80.0,
        base_spend=base_spend,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=0.055,
        volatility=0.12,
        ss_benefit=ss_benefit,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        per_person_market_premium=7_200.0,
        state_tax_rate=4.4,
        spending_policy="fixed",
        planned_conversions={62: 65_000.0, 63: 65_000.0, 64: 65_000.0},
        runs=80,
        start_year=now_yr,
        birth_year=now_yr - ret_age,
        seed=42,
    )

    assert cone.spending_years == [now_yr + y for y in range(n_years)]
    assert len(cone.years) == n_years + 1
    assert cone.years[:-1] == cone.spending_years
    assert cone.spending_floor_series is None

    spend_series = (
        cone.spending_min,
        cone.spending_p10,
        cone.spending_p25,
        cone.spending_p50,
        cone.spending_p75,
        cone.spending_p90,
        cone.spending_max,
    )
    port_series = (
        cone.portfolio_income_min,
        cone.portfolio_income_p10,
        cone.portfolio_income_p25,
        cone.portfolio_income_p50,
        cone.portfolio_income_p75,
        cone.portfolio_income_p90,
        cone.portfolio_income_max,
    )
    for arr in spend_series + port_series:
        assert arr is not None and len(arr) == n_years

    for y_idx in range(n_years):
        s_vals = [arr[y_idx] for arr in spend_series if arr is not None]
        p_vals = [arr[y_idx] for arr in port_series if arr is not None]
        assert s_vals == sorted(s_vals), f"Spending quantiles out of order at idx {y_idx}: {s_vals}"
        assert p_vals == sorted(p_vals), f"Portfolio income quantiles out of order at idx {y_idx}: {p_vals}"
        assert 0.0 <= p_vals[0]
        assert p_vals[-1] <= s_vals[-1] + 1e-6
        assert cone.portfolio_income_p50[y_idx] <= cone.spending_p50[y_idx] + 1e-6

    # Ages 62..66 (indices 0..4): fixed solvent early years have p25 == p50 == p75 == $100,000,
    # and internal $65,000 Roth conversions MUST NOT inflate portfolio_income!
    for early_idx in range(5):
        assert cone.spending_p25[early_idx] == pytest.approx(base_spend, abs=0.01)
        assert cone.spending_p50[early_idx] == pytest.approx(base_spend, abs=0.01)
        assert cone.spending_p75[early_idx] == pytest.approx(base_spend, abs=0.01)
        assert cone.portfolio_income_p50[early_idx] == pytest.approx(base_spend, abs=0.01)

    # At age 67 (index 5), Social Security ($42,000) begins:
    # spending_p50 stays continuous at $100,000 while portfolio_income_p50 steps down by $42,000 to $58,000!
    idx_66 = 66 - ret_age
    idx_67 = 67 - ret_age
    assert cone.spending_p50[idx_66] == pytest.approx(base_spend, abs=0.01)
    assert cone.spending_p50[idx_67] == pytest.approx(base_spend, abs=0.01)
    assert cone.portfolio_income_p50[idx_67] == pytest.approx(base_spend - ss_benefit, abs=0.01)
    assert cone.portfolio_income_p50[idx_66] - cone.portfolio_income_p50[idx_67] == pytest.approx(
        ss_benefit, abs=0.01
    )


def test_flexible_guardrails_dispersion_floor_series_and_windfall_depletion_bounds() -> None:
    now_yr = _utc_year()
    ret_age = 60
    final_age = 80
    base_spend = 96_000.0
    floor_pct = 85.0

    cone_dyn = simulate_stochastic_decumulation_cone(
        trad_bal=1_200_000.0,
        roth_bal=400_000.0,
        cash_bal=600_000.0,
        taxable_basis_pct=80.0,
        base_spend=base_spend,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=0.055,
        volatility=0.14,
        ss_benefit=36_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status="single",
        per_person_market_premium=6_000.0,
        state_tax_rate=4.4,
        spending_policy="dynamic",
        swr_adjustment=60.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=floor_pct,
        age_nontaxable_inflow_schedule={63: 150_000.0},
        runs=120,
        start_year=now_yr,
        birth_year=now_yr - ret_age,
        seed=42,
    )

    assert cone_dyn.spending_floor_series is not None
    expected_floor = round(base_spend * (floor_pct / 100.0), 2)
    assert cone_dyn.spending_floor_series == [expected_floor] * (final_age - ret_age)

    # Year 1 (index 0) starts at base_spend; after Year 1 (indices >= 2), guardrails disperse p90 > p50 > p10
    assert cone_dyn.spending_p50[0] == pytest.approx(base_spend, abs=0.01)
    for y_idx in range(2, final_age - ret_age):
        assert cone_dyn.spending_p90[y_idx] > cone_dyn.spending_p50[y_idx] > cone_dyn.spending_p10[y_idx]

    # At age 63 (index 3), a $150,000 non-taxable windfall covers median spending ($0 from investments)
    # and reduces max path portfolio draw by exactly $150,000!
    idx_windfall = 63 - ret_age
    assert cone_dyn.portfolio_income_p50[idx_windfall] == 0.0
    assert cone_dyn.portfolio_income_max[idx_windfall] == pytest.approx(
        max(0.0, cone_dyn.spending_max[idx_windfall] - 150_000.0), abs=0.02
    )
    assert cone_dyn.spending_p50[idx_windfall] > 80_000.0

    # Single-path depletion test: tiny portfolio ($40k) against $90k target spend depletes in Year 1,
    # and post-depletion years have portfolio_incomes == 0.0 while SS funds actual_spend!
    rets = generate_correlated_sleeve_returns(
        n_runs=1,
        n_years=6,
        stocks_cagr=0.04,
        stocks_vol=0.05,
        bonds_cagr=0.015,
        bonds_vol=0.02,
        cash_cagr=0.005,
        cash_vol=0.005,
        seed=7,
    )
    alloc = AccountAllocation(0.6, 0.3, 0.1)
    dep_path = simulate_single_path_decumulation(
        trad_bal_0=20_000.0,
        roth_bal_0=10_000.0,
        taxable_bal_0=10_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=rets[0],
        planned_conversions={},
        target_spend=90_000.0,
        retirement_age=66,
        final_age=72,
        ss_benefit=36_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=95,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=0.0,
        avoid_medicaid=False,
        bond_yield_rate=0.015,
        cash_yield_rate=0.005,
        current_year=now_yr,
        birth_year=now_yr - 66,
    )
    assert dep_path.success is False
    assert dep_path.portfolio_incomes is not None
    assert np.all(dep_path.portfolio_incomes >= 0.0)
    assert np.all(dep_path.portfolio_incomes <= dep_path.annual_spendings + 1e-6)
    # Post-depletion years (ages 67..71, indices 1..5) have $0 portfolio balance -> $0 from investments, >$30k SS spend
    for post_idx in range(1, 6):
        assert dep_path.portfolio_incomes[post_idx] == 0.0
        assert dep_path.annual_spendings[post_idx] > 30_000.0


def test_nominal_inflation_scaling_and_non_monotonic_scorecard_median_accuracy() -> None:
    inflation_rate = 0.04
    base_spend = 100_000.0
    profile, buckets = _build_two_person_profile_and_buckets(
        age=59,
        retirement_age=62,
        plan_end_age=80,
        is_retired=False,
        spending_policy="dynamic",
        swr_adjustment=50.0,
        withdrawal_floor=88.0,
        inflation_rate=inflation_rate,
        ss_fra_1=44_000.0,
        ss_claim_1=67,
        ss_fra_2=32_000.0,
        ss_claim_2=67,
    )

    out = simulate_retirement_decumulation(
        profile=profile,
        buckets=buckets,
        base_annual_spend=base_spend,
        capex_schedule=[],
        real_return=0.055,
        volatility=0.12,
        mc_runs=40,
    )

    real_traj = out[DecumulationKeys.TRAJECTORY]
    nom_traj = out["nominal_trajectory"]
    real_naive = out[DecumulationKeys.NAIVE_TRAJECTORY]
    nom_naive = out["nominal_naive_trajectory"]
    real_cone = out[DecumulationKeys.RETIREMENT_WEALTH_CONE]
    nom_cone = out["nominal_retirement_wealth_cone"]
    real_sum = out[DecumulationKeys.SUMMARY]
    nom_sum = out["nominal_summary"]

    base_year = int(real_traj[0][DecumulationKeys.YEAR])
    ret_start_year = int(real_cone[DecumulationKeys.SPENDING_YEARS][0])
    # Pre-retirement working years (ages 59..61) precede ret_start_year!
    assert ret_start_year == base_year + 3

    # 1. Verify per-row `actual_spend` and `portfolio_spending_funded` exist and scale by (1 + π)^t
    for r_real, r_nom in zip(real_traj, nom_traj):
        yr = int(r_real[DecumulationKeys.YEAR])
        factor = (1.0 + inflation_rate) ** (yr - base_year)
        assert DecumulationKeys.ACTUAL_SPEND in r_real
        assert DecumulationKeys.PORTFOLIO_SPENDING_FUNDED in r_real
        assert 0.0 <= r_real[DecumulationKeys.PORTFOLIO_SPENDING_FUNDED] <= r_real[DecumulationKeys.ACTUAL_SPEND] + 0.01
        assert r_nom[DecumulationKeys.ACTUAL_SPEND] == pytest.approx(
            round(r_real[DecumulationKeys.ACTUAL_SPEND] * factor, 2), abs=0.02
        )
        assert r_nom[DecumulationKeys.PORTFOLIO_SPENDING_FUNDED] == pytest.approx(
            round(r_real[DecumulationKeys.PORTFOLIO_SPENDING_FUNDED] * factor, 2), abs=0.02
        )

    # 2. Verify ALL cone spending_* / portfolio_income_* / spending_floor_series scale by spending_years[idx]
    spend_years = real_cone[DecumulationKeys.SPENDING_YEARS]
    assert nom_cone[DecumulationKeys.SPENDING_YEARS] == spend_years
    for cone_key in (
        DecumulationKeys.SPENDING_MIN,
        DecumulationKeys.SPENDING_P10,
        DecumulationKeys.SPENDING_P25,
        DecumulationKeys.SPENDING_P50,
        DecumulationKeys.SPENDING_P75,
        DecumulationKeys.SPENDING_P90,
        DecumulationKeys.SPENDING_MAX,
        DecumulationKeys.PORTFOLIO_INCOME_MIN,
        DecumulationKeys.PORTFOLIO_INCOME_P10,
        DecumulationKeys.PORTFOLIO_INCOME_P25,
        DecumulationKeys.PORTFOLIO_INCOME_P50,
        DecumulationKeys.PORTFOLIO_INCOME_P75,
        DecumulationKeys.PORTFOLIO_INCOME_P90,
        DecumulationKeys.PORTFOLIO_INCOME_MAX,
        DecumulationKeys.SPENDING_FLOOR_SERIES,
    ):
        r_series = real_cone[cone_key]
        n_series = nom_cone[cone_key]
        assert len(r_series) == len(spend_years) == len(n_series)
        for idx, yr in enumerate(spend_years):
            f_yr = (1.0 + inflation_rate) ** (int(yr) - base_year)
            assert n_series[idx] == pytest.approx(round(r_series[idx] * f_yr, 2), abs=0.02)

    # 3. Verify Real & Nominal Scorecard Min / Median / Max match independent retirement-only slices
    #    (excluding pre-retirement working rows where portfolio_spending_funded == 0.0!)
    real_opt_ret = [r for r in real_traj if int(r[DecumulationKeys.YEAR]) >= ret_start_year]
    nom_opt_ret = [r for r in nom_traj if int(r[DecumulationKeys.YEAR]) >= ret_start_year]
    nom_naive_ret = [r for r in nom_naive if int(r[DecumulationKeys.YEAR]) >= ret_start_year]
    assert len(real_opt_ret) < len(real_traj)

    # Working years had $0 portfolio draw; retirement years all have >$0 portfolio draw, so min > 0!
    assert real_sum[DecumulationKeys.OPT_PORTFOLIO_INCOME_MIN] > 0.0

    indep_nom_opt_spend = [r[DecumulationKeys.ACTUAL_SPEND] for r in nom_opt_ret]
    indep_nom_opt_port = [r[DecumulationKeys.PORTFOLIO_SPENDING_FUNDED] for r in nom_opt_ret]
    indep_nom_naive_spend = [r[DecumulationKeys.ACTUAL_SPEND] for r in nom_naive_ret]
    indep_nom_naive_port = [r[DecumulationKeys.PORTFOLIO_SPENDING_FUNDED] for r in nom_naive_ret]

    assert nom_sum[DecumulationKeys.OPT_ANNUAL_SPEND_MIN] == pytest.approx(min(indep_nom_opt_spend), abs=0.02)
    assert nom_sum[DecumulationKeys.OPT_ANNUAL_SPEND_MEDIAN] == pytest.approx(
        float(np.median(indep_nom_opt_spend)), abs=0.02
    )
    assert nom_sum[DecumulationKeys.OPT_ANNUAL_SPEND_MAX] == pytest.approx(max(indep_nom_opt_spend), abs=0.02)

    assert nom_sum[DecumulationKeys.OPT_PORTFOLIO_INCOME_MIN] == pytest.approx(min(indep_nom_opt_port), abs=0.02)
    assert nom_sum[DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN] == pytest.approx(
        float(np.median(indep_nom_opt_port)), abs=0.02
    )
    assert nom_sum[DecumulationKeys.OPT_PORTFOLIO_INCOME_MAX] == pytest.approx(max(indep_nom_opt_port), abs=0.02)

    assert nom_sum[DecumulationKeys.NAIVE_ANNUAL_SPEND_MEDIAN] == pytest.approx(
        float(np.median(indep_nom_naive_spend)), abs=0.02
    )
    assert nom_sum[DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MEDIAN] == pytest.approx(
        float(np.median(indep_nom_naive_port)), abs=0.02
    )

    # Confirm non-monotonic nominal portfolio income median is NOT naive terminal-factor or Year-1 scaling!
    term_factor = (1.0 + inflation_rate) ** (int(real_traj[-1][DecumulationKeys.YEAR]) - base_year)
    ret1_factor = (1.0 + inflation_rate) ** (ret_start_year - base_year)
    assert abs(
        nom_sum[DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN]
        - real_sum[DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN] * term_factor
    ) > 500.0
    assert abs(
        nom_sum[DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN]
        - real_sum[DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN] * ret1_factor
    ) > 500.0


def test_unfunded_zero_portfolio_and_zero_retirement_horizon_edge_cases() -> None:
    # 1. $0 liquid portfolio household with Social Security
    prof_zero, buckets_zero = _build_two_person_profile_and_buckets(
        age=65,
        retirement_age=65,
        plan_end_age=75,
        is_retired=True,
        trad_bal=0.0,
        roth_bal=0.0,
        taxable_bal=0.0,
    )
    out_zero = simulate_retirement_decumulation(
        profile=prof_zero,
        buckets=buckets_zero,
        base_annual_spend=80_000.0,
        capex_schedule=[],
        mc_runs=20,
    )
    sum_zero = out_zero[DecumulationKeys.SUMMARY]
    cone_zero = out_zero[DecumulationKeys.RETIREMENT_WEALTH_CONE]
    assert sum_zero[DecumulationKeys.OPT_PORTFOLIO_INCOME_MAX] == 0.0
    assert sum_zero[DecumulationKeys.NAIVE_PORTFOLIO_INCOME_MAX] == 0.0
    assert sum_zero[DecumulationKeys.OPT_ANNUAL_SPEND_MAX] > 0.0
    assert all(v == 0.0 for v in cone_zero[DecumulationKeys.PORTFOLIO_INCOME_P50])

    # 2. Never-retired horizon (retirement_age > plan_end_age -> empty retirement slice -> 0.0)
    prof_unret, buckets_unret = _build_two_person_profile_and_buckets(
        age=45,
        retirement_age=70,
        plan_end_age=60,
        is_retired=False,
    )
    out_unret = simulate_retirement_decumulation(
        profile=prof_unret,
        buckets=buckets_unret,
        base_annual_spend=80_000.0,
        capex_schedule=[],
        mc_runs=20,
    )
    for sum_block in (out_unret[DecumulationKeys.SUMMARY], out_unret["nominal_summary"]):
        assert sum_block[DecumulationKeys.OPT_ANNUAL_SPEND_MIN] == 0.0
        assert sum_block[DecumulationKeys.OPT_ANNUAL_SPEND_MEDIAN] == 0.0
        assert sum_block[DecumulationKeys.OPT_ANNUAL_SPEND_MAX] == 0.0
        assert sum_block[DecumulationKeys.OPT_PORTFOLIO_INCOME_MIN] == 0.0
        assert sum_block[DecumulationKeys.OPT_PORTFOLIO_INCOME_MEDIAN] == 0.0
        assert sum_block[DecumulationKeys.OPT_PORTFOLIO_INCOME_MAX] == 0.0


def test_capex_events_and_outflows_real_vs_nominal_across_long_retirement_horizon() -> None:
    """
    Verifies every retirement row in `trajectory` (Real $) and `nominal_trajectory`
    (Nominal `(1 + π)^offset` $) carries exact `capex_outflow`, `windfall_inflow`, and
    itemized `capex_events` strings computed in 64-bit Python, including events > 30 years out.
    """
    prof, buckets = _build_two_person_profile_and_buckets(
        age=55,
        retirement_age=55,
        plan_end_age=92,
        is_retired=True,
    )
    inf_rate = 0.03
    prof[DecumulationKeys.INFLATION_RATE] = inf_rate
    now_yr = eastern_today().year
    yr_remodel = now_yr + 5
    yr_late_roof = now_yr + 34  # Beyond 30-year slice -> proves full horizon_years coverage
    yr_downsize = now_yr + 12

    capex_items = [
        {
            "id": 1,
            "name": "Kitchen & Patio Remodel",
            "origin_type": "planned_future",
            "cost": -80_000.0,
            "start_year": yr_remodel,
            "recurrence_years": 0,
            "ongoing_annual_spend_delta": 0.0,
            "is_retired": False,
        },
        {
            "id": 2,
            "name": "Roof Replacement",
            "origin_type": "planned_future",
            "cost": -50_000.0,
            "start_year": yr_late_roof,
            "recurrence_years": 0,
            "ongoing_annual_spend_delta": 0.0,
            "is_retired": False,
        },
        {
            "id": 3,
            "name": "Home Downsize Proceeds",
            "origin_type": "planned_future",
            "cost": 250_000.0,
            "start_year": yr_downsize,
            "recurrence_years": 0,
            "ongoing_annual_spend_delta": 0.0,
            "is_retired": False,
        },
    ]
    horizon_years = 92 - 55 + 1
    sched = build_lumpy_capex_schedule(
        capex_items=capex_items,
        start_year=now_yr,
        horizon_years=horizon_years,
        current_age=55,
    )
    out = simulate_retirement_decumulation(
        profile=prof,
        buckets=buckets,
        base_annual_spend=90_000.0,
        capex_schedule=sched,
        mc_runs=20,
    )

    real_by_yr = {int(r[DecumulationKeys.YEAR]): r for r in out[DecumulationKeys.TRAJECTORY]}
    nom_by_yr = {int(r[DecumulationKeys.YEAR]): r for r in out["nominal_trajectory"]}
    base_yr = int(out[DecumulationKeys.TRAJECTORY][0][DecumulationKeys.YEAR])

    # Year +5: Real $80,000 vs Nominal $80,000 * (1.03)^offset
    f_rem = (1.0 + inf_rate) ** (yr_remodel - base_yr)
    assert real_by_yr[yr_remodel][DecumulationKeys.CAPEX_OUTFLOW] == pytest.approx(80_000.0, abs=0.01)
    assert real_by_yr[yr_remodel]["capex_events"] == ["Kitchen & Patio Remodel ($80,000)"]
    assert nom_by_yr[yr_remodel][DecumulationKeys.CAPEX_OUTFLOW] == pytest.approx(
        round(80_000.0 * f_rem, 2), abs=0.02
    )
    assert nom_by_yr[yr_remodel]["capex_events"] == [
        f"Kitchen & Patio Remodel (${round(80_000.0 * f_rem):,.0f})"
    ]

    # Year +34 (> 30 yrs): Roof Replacement present in both Real and Nominal trajectories
    f_roof = (1.0 + inf_rate) ** (yr_late_roof - base_yr)
    assert real_by_yr[yr_late_roof][DecumulationKeys.CAPEX_OUTFLOW] == pytest.approx(50_000.0, abs=0.01)
    assert real_by_yr[yr_late_roof]["capex_events"] == ["Roof Replacement ($50,000)"]
    assert nom_by_yr[yr_late_roof]["capex_events"] == [
        f"Roof Replacement (${round(50_000.0 * f_roof):,.0f})"
    ]

    # Year +12: Positive windfall inflow formatted with "+$... inflow"
    f_down = (1.0 + inf_rate) ** (yr_downsize - base_yr)
    assert real_by_yr[yr_downsize][DecumulationKeys.WINDFALL_INFLOW] == pytest.approx(250_000.0, abs=0.01)
    assert real_by_yr[yr_downsize]["capex_events"] == ["Home Downsize Proceeds (+$250,000 inflow)"]
    assert nom_by_yr[yr_downsize]["capex_events"] == [
        f"Home Downsize Proceeds (+${round(250_000.0 * f_down):,.0f} inflow)"
    ]


def test_p1_21_dynamic_spending_floor_series_honors_capex_and_downsizing():
    """
    Verifies P1-21: `spending_floor_series` in both `simulate_stochastic_decumulation_cone`
    and the deterministic fallback cone scales dynamically per year for lumpy CapEx outlays
    and downsizing step-downs via `resolve_guardrail_year_spend(...)`.
    """
    from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories

    cur_yr = eastern_today().year
    ret_age = 62
    base_spend = 60_000.0
    floor_pct = 70.0
    base_floor = base_spend * (floor_pct / 100.0)
    age_spend_schedule = {
        ret_age + 2: base_spend + 40_000.0,  # Lumpy CapEx outlay
        ret_age + 5: base_spend * 0.70,      # Downsizing step-down
    }
    cone = simulate_stochastic_decumulation_cone(
        trad_bal=1_200_000.0,
        roth_bal=300_000.0,
        cash_bal=200_000.0,
        taxable_basis_pct=0.80,
        base_spend=base_spend,
        retirement_age=ret_age,
        final_age=ret_age + 10,
        real_return=0.05,
        volatility=0.12,
        spending_policy="dynamic",
        swr_adjustment=80.0,
        change_cap_upper=5.0,
        change_cap_lower=10.0,
        withdrawal_floor=floor_pct,
        age_spend_schedule=age_spend_schedule,
        runs=20,
        start_year=cur_yr,
        birth_year=cur_yr - ret_age,
        seed=42,
    )
    assert cone.spending_floor_series is not None
    assert cone.spending_floor_series[0] == pytest.approx(base_floor, abs=0.01)
    assert cone.spending_floor_series[2] == pytest.approx(base_floor + 40_000.0, abs=0.01)
    assert cone.spending_floor_series[5] == pytest.approx(base_floor * 0.70, abs=0.01)

    # Also check deterministic fallback cone inside simulate_lifecycle_trajectories ($0 liquid portfolio)
    lc_fb = simulate_lifecycle_trajectories(
        profile={
            "birth_year": cur_yr - ret_age,
            "age": ret_age,
            "retirement_age": ret_age,
            "plan_end_age": ret_age + 10,
            "is_retired": True,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "CO",
            "state_tax_rate": 4.4,
            "ss_annual_fra": 0.0,
            "ss_claim_age": 67,
            "aca_benchmark_premium": 0.0,
            "prior_2yr_magi": 60_000.0,
            "prior_1yr_magi": 60_000.0,
            "inflation_rate": 0.025,
            "spending_policy": "dynamic",
            "swr_adjustment": 80.0,
            "change_cap_upper": 5.0,
            "change_cap_lower": 10.0,
            "withdrawal_floor": floor_pct,
        },
        buckets={
            "trad_bal": 0.0,
            "roth_bal": 0.0,
            "taxable_bal": 0.0,
            "taxable_basis_total": 0.0,
            "taxable_basis_pct": 100.0,
            "cash_bal": 0.0,
            "overall_allocation": {"stock_pct": 60.0, "bond_pct": 30.0, "cash_pct": 10.0},
        },
        base_annual_spend=base_spend,
        capex_schedule=[
            {"year": cur_yr + 2, "capex_outflow": 40_000.0, "ongoing_spend_delta": 0.0},
            {"year": cur_yr + 5, "capex_outflow": 0.0, "ongoing_spend_delta": -(base_spend * 0.30)},
        ],
        mc_runs=10,
        current_year=cur_yr,
    )
    fb_floor = lc_fb.retirement_wealth_cone.spending_floor_series
    assert fb_floor is not None
    assert fb_floor[0] == pytest.approx(base_floor, abs=0.01)
    assert fb_floor[2] == pytest.approx(base_floor + 40_000.0, abs=0.01)
    assert fb_floor[5] == pytest.approx(base_floor * 0.70, abs=0.01)
