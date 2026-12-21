"""
tests/test_time_to_fi.py

Unit and functional test suite for Time to FI Simulation Engine.
Verifies target FI calculations, deterministic crossing mathematical proofs,
Coast FIRE contribution freezing, Barista FIRE net expense adjustments,
unified 45-year lognormal Monte Carlo cones, crossing histograms, sentinel
percentiles, retired Stage-1 previews, real vs. nominal scaling, and live API
profile recalculation.
"""
from ebenezer.finance.date_utils import eastern_today
from datetime import date, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from ebenezer.config import DecumulationKeys
from ebenezer.database import (
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    get_user_profile,
)
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.sor_engine import simulate_monte_carlo_paths
from ebenezer.finance.time_to_fi_engine import (
    MAX_SIM_YEARS,
    estimate_deterministic_years_to_fi,
    evaluate_accumulation_readiness,
)


def test_time_to_fi_standard_deterministic_crossing():
    """
    Independent ground-truth proof for standard FIRE:
    - Expenses: $40,000/yr, SWR: 4.0% -> Target FI = $40,000 / 0.04 = $1,000,000
    - Initial Balance: $100,000
    - Annual Savings: $50,000/yr (constant, savings_growth=0.0)
    - Zero Market Return: 0.0%, Zero Volatility: 0.0%
    Math:
    - Balance(t) = $100,000 + t * $50,000
    - Target: $100,000 + t * $50,000 >= $1,000,000 => t >= 18.0 years.
    Every simulation path must record crossing_year == 18.
    """
    target_fi = 40000.0 / 0.04
    assert target_fi == 1000000.0

    hist_df, crossing_years = simulate_monte_carlo_paths(
        initial_balance=100000.0,
        real_return=0.0,
        stdev=0.0,
        duration=25,
        runs=5,
        mode="Savings",
        annual_savings=50000.0,
        savings_growth=0.0,
        annual_expense=0.0,
        target_fi=target_fi
    )

    assert len(crossing_years) == 5
    for cy in crossing_years:
        assert cy == 18

    # Balance at Year 18 must equal exactly $1,000,000.00
    assert hist_df.iloc[18, 0] == pytest.approx(1000000.0, abs=1e-6)
    # Balance at Year 17 must be $950,000.00 (prior to crossing)
    assert hist_df.iloc[17, 0] == pytest.approx(950000.0, abs=1e-6)


def test_time_to_fi_coast_fire_contribution_freezing():
    """
    Verifies that Coast FIRE mode ignores annual savings contributions and compounds
    strictly via asset growth:
    - Initial Balance: $500,000
    - Return: 10.0%, Volatility: 0.0%
    - Annual Savings: $0 (contributions frozen)
    Math:
    - Year 1: $500,000 * 1.10 = $550,000
    - Year 2: $550,000 * 1.10 = $605,000
    - Year 3: $605,000 * 1.10 = $665,500
    """
    target_fi = 1000000.0
    hist_df, crossing_years = simulate_monte_carlo_paths(
        initial_balance=500000.0,
        real_return=10.0,
        stdev=0.0,
        duration=10,
        runs=1,
        mode="Savings",
        annual_savings=0.0,  # Coast mode sets savings to 0
        savings_growth=0.0,
        annual_expense=0.0,
        target_fi=target_fi
    )

    assert hist_df.iloc[0, 0] == pytest.approx(500000.0, abs=1e-6)
    assert hist_df.iloc[1, 0] == pytest.approx(550000.0, abs=1e-6)
    assert hist_df.iloc[2, 0] == pytest.approx(605000.0, abs=1e-6)
    assert hist_df.iloc[3, 0] == pytest.approx(665500.0, abs=1e-6)
    # Reaches $1M at year 8: 500k * (1.10)^8 ≈ $1,071,794
    assert crossing_years[0] == 8








def test_deterministic_years_to_fi_and_headless_accumulation_readiness():
    """
    Verifies estimate_deterministic_years_to_fi boundary conditions and
    evaluate_accumulation_readiness quantile / SWR survival matrix invariants.
    """
    assert estimate_deterministic_years_to_fi(1_200_000.0, 1_000_000.0, 20_000.0, 0.05) == 0.0
    assert estimate_deterministic_years_to_fi(100_000.0, 1_000_000.0, 0.0, 0.0) == 99.0
    # Extreme -100% return with positive savings must not raise ZeroDivisionError
    assert estimate_deterministic_years_to_fi(0.0, 10_000.0, 20_000.0, -1.0) == pytest.approx(0.5, abs=0.1)
    # $100k + $50k/yr at 0% real return reaches $1,000,000 in exactly 18.0 years
    assert estimate_deterministic_years_to_fi(100_000.0, 1_000_000.0, 50_000.0, 0.0) == pytest.approx(18.0, abs=0.1)

    res_fi = evaluate_accumulation_readiness(
        initial_balance=1_500_000.0,
        annual_savings=40_000.0,
        target_fi_number=1_200_000.0,
        years_to_ret=10,
        real_return=0.055,
        volatility=0.12,
        start_year=2026,
        mc_runs=40,
        swr_runs=30,
    )
    assert res_fi["time_to_fi"]["already_fi"] is True
    assert res_fi["time_to_fi"]["median_years_to_fi"] == 0.0
    cone = res_fi["projected_wealth_cone"]
    assert len(cone["years"]) == 11
    for p10, p25, p50, p75, p90 in zip(cone["p10"], cone["p25"], cone["p50"], cone["p75"], cone["p90"]):
        assert p10 <= p25 <= p50 <= p75 <= p90 + 1e-6

    res_acc = evaluate_accumulation_readiness(
        initial_balance=300_000.0,
        annual_savings=60_000.0,
        target_fi_number=1_500_000.0,
        years_to_ret=12,
        real_return=0.06,
        volatility=0.13,
        start_year=2026,
        mc_runs=40,
        swr_runs=30,
    )
    assert res_acc["time_to_fi"]["already_fi"] is False
    assert res_acc["time_to_fi"]["median_years_to_fi"] > 0.0
    swr_mat = res_acc["swr_readiness_matrix"]
    assert swr_mat["durations"] == [20, 30, 40]
    assert len(swr_mat["rows"]) == 6
    # 3.0% SWR survival over 30 years must be >= 5.5% SWR survival over 30 years
    assert swr_mat["rows"][0]["survival_by_duration"]["30"] >= swr_mat["rows"][-1]["survival_by_duration"]["30"]

    # Global np.random RNG state must be strictly preserved even when init_bal < target_fi_number
    np.random.seed(999)
    expected_rng_sample = np.random.uniform(0.0, 1.0, size=5)
    np.random.seed(999)
    _ = evaluate_accumulation_readiness(
        initial_balance=100_000.0,
        annual_savings=30_000.0,
        target_fi_number=1_000_000.0,
        years_to_ret=15,
        real_return=0.06,
        volatility=0.14,
        start_year=2026,
        mc_runs=20,
        swr_runs=15,
        seed=42,
    )
    actual_rng_sample = np.random.uniform(0.0, 1.0, size=5)
    np.testing.assert_allclose(actual_rng_sample, expected_rng_sample, rtol=0.0, atol=0.0)


def _iso_birthdate_for_age(completed_age: int) -> str:
    today = eastern_today()
    anchor = today - timedelta(days=90)
    return date(anchor.year - int(completed_age), anchor.month, min(anchor.day, 28)).isoformat()


def _synthetic_buckets(liquid_net_worth: float, trad_share: float = 0.6) -> dict:
    trad_bal = round(liquid_net_worth * trad_share, 2)
    roth_bal = round(liquid_net_worth * 0.25, 2)
    taxable_bal = round(max(0.0, liquid_net_worth - trad_bal - roth_bal), 2)
    return {
        "liquid_net_worth": float(liquid_net_worth),
        DecumulationKeys.TRAD_BAL: trad_bal,
        DecumulationKeys.ROTH_BAL: roth_bal,
        DecumulationKeys.TAXABLE_BAL: taxable_bal,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 70.0,
            DecumulationKeys.BOND_PCT: 20.0,
            DecumulationKeys.CASH_PCT: 10.0,
        },
        DecumulationKeys.TAXABLE_BASIS_TOTAL: round(taxable_bal * 0.7, 2),
        DecumulationKeys.PERSON_1_TRAD_BAL: trad_bal,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
    }


def test_unified_45y_deterministic_and_stochastic_crossing_parity(empty_db_path: Path):
    """
    Verifies R1: one shared 45-year lognormal MC trajectory matrix drives
    `projected_wealth_cone`, crossing percentiles (`p10..p90`), `crossing_histogram`,
    and Stage 1 `years_to_fi` in `compute_lifecycle_telemetry`.
    """
    assert MAX_SIM_YEARS == 45

    det = evaluate_accumulation_readiness(
        initial_balance=100_000.0,
        annual_savings=50_000.0,
        target_fi_number=1_000_000.0,
        years_to_ret=10,
        real_return=0.0,
        volatility=0.0,
        start_year=2026,
        mc_runs=40,
        swr_runs=20,
        swr_target_pct=4.0,
        annual_spending=40_000.0,
    )
    tfi_det = det["time_to_fi"]
    cone_det = det["projected_wealth_cone"]
    assert tfi_det["already_fi"] is False
    assert tfi_det["max_sim_years"] == 45
    assert tfi_det["target_fi_number"] == 1_000_000.0
    assert tfi_det["swr_target_pct"] == 4.0
    assert tfi_det["annual_spending"] == 40_000.0
    assert tfi_det["p10_years_to_fi"] == 18.0
    assert tfi_det["p25_years_to_fi"] == 18.0
    assert tfi_det["median_years_to_fi"] == 18.0
    assert tfi_det["p75_years_to_fi"] == 18.0
    assert tfi_det["p90_years_to_fi"] == 18.0
    assert tfi_det["prob_fi_by_retirement_pct"] == 0.0
    assert tfi_det["prob_fi_within_45y_pct"] == 100.0
    assert tfi_det["crossing_histogram"] == {
        "years": [18],
        "counts": [40],
        "year_counts": {"18": 40},
        "reached_count": 40,
        "not_reached_count": 0,
        "total_runs": 40,
        "max_sim_years": 45,
    }
    p50_cross_idx = next(i for i, v in enumerate(cone_det["p50"]) if v >= 1_000_000.0)
    assert p50_cross_idx == 18

    # Coast (annual_savings=0.0, 10% return) and Barista (target_fi=$500k) via unified engine
    coast = evaluate_accumulation_readiness(
        initial_balance=500_000.0,
        annual_savings=0.0,
        target_fi_number=1_000_000.0,
        years_to_ret=10,
        real_return=0.10,
        volatility=0.0,
        start_year=2026,
        mc_runs=20,
        swr_runs=20,
    )
    assert coast["time_to_fi"]["median_years_to_fi"] == 8.0
    assert coast["projected_wealth_cone"]["p50"][1] == pytest.approx(550_000.0, abs=0.01)

    barista = evaluate_accumulation_readiness(
        initial_balance=100_000.0,
        annual_savings=50_000.0,
        target_fi_number=500_000.0,
        years_to_ret=10,
        real_return=0.0,
        volatility=0.0,
        start_year=2026,
        mc_runs=20,
        swr_runs=20,
    )
    assert barista["time_to_fi"]["median_years_to_fi"] == 8.0

    # Stochastic parity across even (250) and odd (251) mc_runs + Stage 1 lifecycle parity
    for n_runs in (250, 251):
        stoch = evaluate_accumulation_readiness(
            initial_balance=250_000.0,
            annual_savings=45_000.0,
            target_fi_number=1_500_000.0,
            years_to_ret=14,
            real_return=0.055,
            volatility=0.14,
            start_year=2026,
            mc_runs=n_runs,
            swr_runs=25,
            seed=42,
        )
        st_tfi = stoch["time_to_fi"]
        st_cone = stoch["projected_wealth_cone"]
        hist = st_tfi["crossing_histogram"]

        finite_qs = [
            st_tfi[k]
            for k in (
                "p10_years_to_fi",
                "p25_years_to_fi",
                "median_years_to_fi",
                "p75_years_to_fi",
                "p90_years_to_fi",
            )
            if st_tfi[k] is not None
        ]
        assert finite_qs == sorted(finite_qs)
        assert sum(hist["counts"]) == hist["reached_count"]
        assert hist["reached_count"] + hist["not_reached_count"] == hist["total_runs"] == n_runs
        assert sum(hist["year_counts"].values()) == hist["reached_count"]
        assert st_tfi["prob_fi_within_45y_pct"] == pytest.approx(
            round((hist["reached_count"] / n_runs) * 100.0, 1), abs=1e-6
        )
        p50_idx = next(i for i, v in enumerate(st_cone["p50"]) if v >= 1_500_000.0)
        assert abs(p50_idx - st_tfi["median_years_to_fi"]) <= 1.0

    base_profile = get_user_profile(db_path=empty_db_path)
    cur_yr = eastern_today().year
    prof = {
        **base_profile,
        DecumulationKeys.AGE: 40,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 40,
        DecumulationKeys.RETIREMENT_AGE: 56,
        DecumulationKeys.IS_RETIRED: False,
        DecumulationKeys.HAS_PARTNER: False,
        "swr_target_pct": 4.0,
        "inflation_rate": 0.025,
        "stage_override": None,
    }
    buckets = _synthetic_buckets(250_000.0)
    cash_flow = {
        "true_normalized_annual_run_rate": 60_000.0,
        "core_annual_spend": 60_000.0,
        "annual_savings": 45_000.0,
        "savings_rate_pct": 42.86,
    }
    tel = compute_lifecycle_telemetry(
        prof,
        buckets,
        cash_flow,
        real_return=0.055,
        volatility=0.14,
    )
    s1 = tel["all_stages"]["1"]
    acc_tfi = tel["accumulation_calculators"]["time_to_fi"]
    assert s1["years_to_fi"] == acc_tfi["median_years_to_fi"]
    assert s1["prob_fi_by_retirement_pct"] == acc_tfi["prob_fi_by_retirement_pct"]
    assert s1["estimated_retirement_wealth"] == acc_tfi["estimated_retirement_wealth"]
    assert s1["already_fi"] == acc_tfi["already_fi"]


def test_crossing_sentinel_edge_cases_and_already_fi_horizon():
    """
    Verifies R1 crossing percentile sentinel behavior (>45 yrs -> None),
    0% / <50% / 50%-90% crossing edge cases, zero target FI, and already_fi horizon preservation.
    """
    # 0% crossing within 45 years
    never = evaluate_accumulation_readiness(
        initial_balance=50_000.0,
        annual_savings=0.0,
        target_fi_number=5_000_000.0,
        years_to_ret=15,
        real_return=0.02,
        volatility=0.05,
        start_year=2026,
        mc_runs=60,
        swr_runs=20,
        seed=42,
    )
    nt = never["time_to_fi"]
    assert nt["p10_years_to_fi"] is None
    assert nt["p25_years_to_fi"] is None
    assert nt["median_years_to_fi"] is None
    assert nt["p75_years_to_fi"] is None
    assert nt["p90_years_to_fi"] is None
    assert nt["prob_fi_within_45y_pct"] == 0.0
    assert nt["crossing_histogram"] == {
        "years": [],
        "counts": [],
        "year_counts": {},
        "reached_count": 0,
        "not_reached_count": 60,
        "total_runs": 60,
        "max_sim_years": 45,
    }
    assert never["projected_wealth_cone"]["horizon_years"] == 45

    # 10% <= prob < 50%: p10 is finite, median/p75/p90 must be None (no 46-sentinel median bias!)
    under_half = evaluate_accumulation_readiness(
        initial_balance=100_000.0,
        annual_savings=10_000.0,
        target_fi_number=2_000_000.0,
        years_to_ret=20,
        real_return=0.035,
        volatility=0.14,
        start_year=2026,
        mc_runs=100,
        swr_runs=20,
        seed=42,
    )
    uh = under_half["time_to_fi"]
    assert 10.0 <= uh["prob_fi_within_45y_pct"] < 50.0
    assert uh["p10_years_to_fi"] is not None
    assert uh["median_years_to_fi"] is None
    assert uh["p75_years_to_fi"] is None
    assert uh["p90_years_to_fi"] is None
    assert uh["crossing_histogram"]["not_reached_count"] > 50

    # 50% <= prob < 90%: median is finite, p90 must be None
    mid_prob = evaluate_accumulation_readiness(
        initial_balance=200_000.0,
        annual_savings=15_000.0,
        target_fi_number=2_000_000.0,
        years_to_ret=20,
        real_return=0.04,
        volatility=0.14,
        start_year=2026,
        mc_runs=100,
        swr_runs=20,
        seed=42,
    )
    mp = mid_prob["time_to_fi"]
    assert 50.0 <= mp["prob_fi_within_45y_pct"] < 90.0
    assert mp["median_years_to_fi"] is not None
    assert mp["p90_years_to_fi"] is None
    assert 0 < mp["crossing_histogram"]["not_reached_count"] < 50

    # already_fi=True preserves len(years) == 11 when years_to_ret=10
    already = evaluate_accumulation_readiness(
        initial_balance=1_500_000.0,
        annual_savings=40_000.0,
        target_fi_number=1_200_000.0,
        years_to_ret=10,
        real_return=0.055,
        volatility=0.12,
        start_year=2026,
        mc_runs=40,
        swr_runs=20,
        seed=42,
    )
    at = already["time_to_fi"]
    assert at["already_fi"] is True
    assert at["p10_years_to_fi"] == 0.0
    assert at["p25_years_to_fi"] == 0.0
    assert at["median_years_to_fi"] == 0.0
    assert at["p75_years_to_fi"] == 0.0
    assert at["p90_years_to_fi"] == 0.0
    assert len(already["projected_wealth_cone"]["years"]) == 11
    assert at["crossing_histogram"] == {
        "years": [0],
        "counts": [40],
        "year_counts": {"0": 40},
        "reached_count": 40,
        "not_reached_count": 0,
        "total_runs": 40,
        "max_sim_years": 45,
    }

    # Zero target FI number ($0 spending / blank datafile) requires target_fi_number > 0 before already_fi=True (MF-20)
    zero_tgt = evaluate_accumulation_readiness(
        initial_balance=0.0,
        annual_savings=0.0,
        target_fi_number=0.0,
        years_to_ret=10,
        real_return=0.04,
        volatility=0.0,
        start_year=2026,
        mc_runs=20,
        swr_runs=20,
    )
    assert zero_tgt["time_to_fi"]["already_fi"] is False
    assert zero_tgt["time_to_fi"]["target_fi_number"] == 0.0
    assert zero_tgt["time_to_fi"]["median_years_to_fi"] is None
    assert zero_tgt["time_to_fi"]["prob_fi_by_retirement_pct"] == 0.0
    assert zero_tgt["time_to_fi"]["prob_fi_within_45y_pct"] == 0.0
    assert zero_tgt["time_to_fi"]["estimated_retirement_wealth"] == 0.0


def test_dynamic_cone_horizon_and_retired_stage1_preview(empty_db_path: Path):
    """
    Verifies dynamic cone horizon covers crossings within 5..45 years even when
    years_to_ret is small, and verifies retired Stage-1 previews evaluate
    `estimated_retirement_wealth` and `prob_fi_by_retirement_pct` at `max(1, ret_age - age)`.
    """
    dyn = evaluate_accumulation_readiness(
        initial_balance=100_000.0,
        annual_savings=50_000.0,
        target_fi_number=1_000_000.0,
        years_to_ret=5,
        real_return=0.0,
        volatility=0.0,
        start_year=2026,
        mc_runs=20,
        swr_runs=20,
    )
    cone = dyn["projected_wealth_cone"]
    assert 18 <= cone["horizon_years"] <= 45
    assert cone["p50"][18] >= 1_000_000.0
    assert dyn["time_to_fi"]["estimated_retirement_wealth"] == pytest.approx(350_000.0, abs=0.01)

    short_horizon = evaluate_accumulation_readiness(
        initial_balance=900_000.0,
        annual_savings=100_000.0,
        target_fi_number=1_000_000.0,
        years_to_ret=1,
        real_return=0.0,
        volatility=0.0,
        start_year=2026,
        mc_runs=20,
        swr_runs=20,
    )
    assert short_horizon["projected_wealth_cone"]["horizon_years"] >= 5

    base_profile = get_user_profile(db_path=empty_db_path)
    cur_yr = eastern_today().year
    buckets = _synthetic_buckets(400_000.0)
    cash_flow = {
        "true_normalized_annual_run_rate": 60_000.0,
        "core_annual_spend": 60_000.0,
        "annual_savings": 30_000.0,
        "savings_rate_pct": 33.33,
    }

    # Retired Stage-1 preview with age < retirement_age (48 < 58 => years_to_ret = 10)
    prof_pre_ret_age = {
        **base_profile,
        DecumulationKeys.AGE: 48,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 48,
        DecumulationKeys.RETIREMENT_AGE: 58,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: False,
        "swr_target_pct": 4.0,
        "inflation_rate": 0.025,
        "stage_override": 1,
    }
    tel_10 = compute_lifecycle_telemetry(
        prof_pre_ret_age, buckets, cash_flow, real_return=0.05, volatility=0.12
    )
    assert tel_10["stage_detection"]["years_to_retirement"] == 0
    exp_10 = evaluate_accumulation_readiness(
        initial_balance=400_000.0,
        annual_savings=30_000.0,
        target_fi_number=1_500_000.0,
        years_to_ret=10,
        real_return=0.05,
        volatility=0.12,
        start_year=cur_yr,
        inflation_rate=0.025,
        swr_target_pct=4.0,
        annual_spending=60_000.0,
    )
    assert tel_10["all_stages"]["1"]["estimated_retirement_wealth"] == pytest.approx(
        exp_10["time_to_fi"]["estimated_retirement_wealth"], abs=0.01
    )
    assert tel_10["all_stages"]["1"]["prob_fi_by_retirement_pct"] == pytest.approx(
        exp_10["time_to_fi"]["prob_fi_by_retirement_pct"], abs=0.01
    )
    assert tel_10["all_stages"]["1"]["estimated_retirement_wealth"] > 400_000.0

    # Retired Stage-1 preview with age >= retirement_age (62 >= 58 => max(1, 58 - 62) = 1)
    prof_post_ret_age = {
        **prof_pre_ret_age,
        DecumulationKeys.AGE: 62,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 62,
    }
    tel_1 = compute_lifecycle_telemetry(
        prof_post_ret_age, buckets, cash_flow, real_return=0.05, volatility=0.12
    )
    exp_1 = evaluate_accumulation_readiness(
        initial_balance=400_000.0,
        annual_savings=30_000.0,
        target_fi_number=1_500_000.0,
        years_to_ret=1,
        real_return=0.05,
        volatility=0.12,
        start_year=cur_yr,
        inflation_rate=0.025,
        swr_target_pct=4.0,
        annual_spending=60_000.0,
    )
    assert tel_1["all_stages"]["1"]["estimated_retirement_wealth"] == pytest.approx(
        exp_1["time_to_fi"]["estimated_retirement_wealth"], abs=0.01
    )
    assert tel_1["all_stages"]["1"]["prob_fi_by_retirement_pct"] == pytest.approx(
        exp_1["time_to_fi"]["prob_fi_by_retirement_pct"], abs=0.01
    )


def test_swr_reduction_raises_target_fi_and_median_years():
    """Reducing SWR (3.0% -> 2.0%) raises target_fi_number and median_years_to_fi consistently."""
    spend = 80_000.0
    res_3pct = evaluate_accumulation_readiness(
        initial_balance=500_000.0,
        annual_savings=50_000.0,
        target_fi_number=spend / 0.03,
        years_to_ret=15,
        real_return=0.05,
        volatility=0.12,
        start_year=2026,
        mc_runs=150,
        swr_runs=30,
        seed=42,
        swr_target_pct=3.0,
        annual_spending=spend,
    )
    res_2pct = evaluate_accumulation_readiness(
        initial_balance=500_000.0,
        annual_savings=50_000.0,
        target_fi_number=spend / 0.02,
        years_to_ret=15,
        real_return=0.05,
        volatility=0.12,
        start_year=2026,
        mc_runs=150,
        swr_runs=30,
        seed=42,
        swr_target_pct=2.0,
        annual_spending=spend,
    )
    assert res_3pct["time_to_fi"]["target_fi_number"] == pytest.approx(2_666_666.67, abs=0.02)
    assert res_2pct["time_to_fi"]["target_fi_number"] == pytest.approx(4_000_000.0, abs=0.02)
    assert (
        res_2pct["projected_wealth_cone"]["target_fi_number"]
        == res_2pct["time_to_fi"]["target_fi_number"]
    )
    assert res_2pct["time_to_fi"]["median_years_to_fi"] > res_3pct["time_to_fi"]["median_years_to_fi"]


def test_nominal_cone_scaling_crossing_invariance_and_stage4_5_nominal_tables(tmp_db_path: Path):
    """
    Verifies R2 Python `(1 + π)ᵗ` scaling:
    1. `nominal_projected_wealth_cone` scales cone percentiles and `target_fi_series` by `(1 + π)ᵗ`,
       while real cone, crossing years, and histogram remain 100% invariant across inflation rates.
    2. `lifecycle.py` handles explicit `inflation_rate=0.0` (no `0.0 or 0.025` bug) and custom
       `inflation_rate=0.035` across Stage 4 `ss_claim_matrix` and Stage 5 `nominal_rmd_schedule_scenarios`.
    """
    res_0 = evaluate_accumulation_readiness(
        initial_balance=250_000.0,
        annual_savings=40_000.0,
        target_fi_number=1_200_000.0,
        years_to_ret=12,
        real_return=0.055,
        volatility=0.14,
        start_year=2026,
        mc_runs=120,
        swr_runs=30,
        seed=42,
        inflation_rate=0.0,
    )
    res_35 = evaluate_accumulation_readiness(
        initial_balance=250_000.0,
        annual_savings=40_000.0,
        target_fi_number=1_200_000.0,
        years_to_ret=12,
        real_return=0.055,
        volatility=0.14,
        start_year=2026,
        mc_runs=120,
        swr_runs=30,
        seed=42,
        inflation_rate=0.035,
    )
    assert {
        k: v for k, v in res_35["time_to_fi"].items() if not k.startswith("nominal_")
    } == {
        k: v for k, v in res_0["time_to_fi"].items() if not k.startswith("nominal_")
    }
    for band in ("p10", "p25", "p50", "p75", "p90"):
        assert res_35["time_to_fi"]["nominal_retirement_horizon_wealth_percentiles"][band] == pytest.approx(
            res_0["time_to_fi"]["retirement_horizon_wealth_percentiles"][band] * (1.035**12),
            rel=1e-4,
            abs=0.05,
        )
    assert res_35["projected_wealth_cone"]["p50"] == res_0["projected_wealth_cone"]["p50"]
    assert res_35["projected_wealth_cone"]["dollars_mode"] == "real"
    assert all(v == 1_200_000.0 for v in res_35["projected_wealth_cone"]["target_fi_series"])

    nom_cone = res_35["nominal_projected_wealth_cone"]
    real_cone = res_35["projected_wealth_cone"]
    assert nom_cone["dollars_mode"] == "nominal"
    assert nom_cone["inflation_rate_pct"] == 3.5
    assert nom_cone["years"] == real_cone["years"]
    for t in range(len(nom_cone["years"])):
        factor = 1.035**t
        assert nom_cone["target_fi_series"][t] == pytest.approx(1_200_000.0 * factor, abs=0.02)
        for band in ("p10", "p25", "p50", "p75", "p90"):
            assert nom_cone[band][t] == pytest.approx(real_cone[band][t] * factor, rel=1e-4, abs=0.05)
    assert nom_cone["estimated_retirement_wealth"] == pytest.approx(
        real_cone["estimated_retirement_wealth"] * (1.035**12), rel=1e-4, abs=0.05
    )

    buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    cash_flow = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
    base_profile = get_user_profile(db_path=tmp_db_path)
    cur_yr = eastern_today().year

    # Explicit 0.0 inflation must NOT revert to 2.5% in Stage 4 ss_claim_matrix
    prof_zero_inf = {
        **base_profile,
        DecumulationKeys.AGE: 74,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 74,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.SS_ANNUAL_FRA: 36_000.0,
        "inflation_rate": 0.0,
    }
    tel_zero = compute_lifecycle_telemetry(prof_zero_inf, buckets, cash_flow, real_return=0.05)
    ss_zero = tel_zero["all_stages"]["4"]["ss_claim_matrix"]
    assert ss_zero["nominal_cola_pct"] == 0.0
    assert ss_zero["by_mode"]["nominal"] == ss_zero["by_mode"]["real"]
    assert ss_zero["summary_by_mode"]["nominal"] == ss_zero["summary_by_mode"]["real"]

    # Custom 3.5% inflation across Stage 4 SS & Stage 5 RMD nominal schedules
    prof_35 = {**prof_zero_inf, "inflation_rate": 0.035}
    decum_35 = simulate_retirement_decumulation(
        profile=prof_35,
        buckets=buckets,
        base_annual_spend=float(cash_flow.get("core_annual_spend", 80_000.0)),
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        mc_runs=25,
    )
    tel_35 = compute_lifecycle_telemetry(
        prof_35, buckets, cash_flow, real_return=0.05, decumulation=decum_35
    )
    ss_35 = tel_35["all_stages"]["4"]["ss_claim_matrix"]
    assert ss_35["nominal_cola_pct"] == 3.5
    assert "real" in ss_35["by_mode"] and "nominal" in ss_35["by_mode"]
    assert "real" in ss_35["summary_by_mode"] and "nominal" in ss_35["summary_by_mode"]
    assert "real" not in ss_35 and "nominal" not in ss_35
    assert "by_cola" not in ss_35
    row67_real = next(r for r in ss_35["by_mode"]["real"] if r["claim_age"] == 67)
    row67_nom = next(r for r in ss_35["by_mode"]["nominal"] if r["claim_age"] == 67)
    assert row67_real["benefit_at_75_with_cola"] == pytest.approx(row67_real["starting_annual_benefit"], abs=0.02)
    assert row67_nom["benefit_at_75_with_cola"] == pytest.approx(
        row67_nom["starting_annual_benefit"] * (1.035**1), abs=0.05
    )

    s5 = tel_35["all_stages"]["5"]
    real_rmd = s5["rmd_schedule_scenarios"]
    nom_rmd = s5["nominal_rmd_schedule_scenarios"]
    assert set(nom_rmd.keys()) == set(real_rmd.keys()) == {
        "optimal",
        "no_conversions",
    }
    base_yr = int(decum_35["trajectory"][0]["year"]) if decum_35.get("trajectory") else cur_yr
    for scen_key in real_rmd:
        assert len(nom_rmd[scen_key]) == len(real_rmd[scen_key])
        for rr, nr in zip(real_rmd[scen_key], nom_rmd[scen_key]):
            assert nr["year"] == rr["year"]
            assert nr["age"] == rr["age"]
            assert nr["irs_factor"] == rr["irs_factor"]
            assert nr["rmd_pct"] == rr["rmd_pct"]
            factor = 1.035 ** max(0, int(rr["year"]) - base_yr)
            assert nr["projected_trad_balance"] == pytest.approx(
                rr["projected_trad_balance"] * factor, abs=0.05
            )
            assert nr["required_rmd"] == pytest.approx(rr["required_rmd"] * factor, abs=0.05)
            assert nr["estimated_total_tax"] == pytest.approx(
                rr["estimated_total_tax"] * factor, abs=0.05
            )

    # Optimal nominal RMD rows align with decumulation["nominal_trajectory"]
    nom_traj_by_yr = {int(r["year"]): r for r in decum_35["nominal_trajectory"]}
    for nr in nom_rmd["optimal"]:
        tr = nom_traj_by_yr[int(nr["year"])]
        assert nr["projected_trad_balance"] == pytest.approx(tr["trad_bal"], abs=0.05)
        assert nr["required_rmd"] == pytest.approx(tr["forced_rmd"], abs=0.05)


def test_time_to_fi_api_profile_recalculation_flow(api_client: TestClient):
    """
    Verifies live `/api/profile` -> `/api/dashboard` recalculation for Time-to-FI,
    SWR target changes, inflation scaling, and `projection_dollars_mode`.
    """
    prof_resp = api_client.get("/api/profile")
    assert prof_resp.status_code == 200
    ver = int(prof_resp.json()["version"])

    put_resp = api_client.put(
        "/api/profile",
        json={
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 80_000.0,
            "swr_target_pct": 2.5,
            "inflation_rate": 0.03,
            "projection_dollars_mode": "nominal",
            "expected_version": ver,
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["projection_dollars_mode"] == "nominal"

    dash = api_client.get("/api/dashboard").json()
    assert dash["user_profile"]["projection_dollars_mode"] == "nominal"

    cf = dash["widgets"]["cash_flow_run_rate"]
    assert cf["core_annual_spend"] != pytest.approx(80_000.0, abs=1.0)
    expected_norm_spend = (
        80_000.0
        + float(cf["amortized_capex_annual"])
        + float(cf["active_ongoing_spend_delta"])
    )
    expected_target_fi = expected_norm_spend / 0.025
    lc = dash["widgets"]["lifecycle_telemetry"]
    acc = lc["accumulation_calculators"]
    tfi = acc["time_to_fi"]
    s1 = lc["all_stages"]["1"]
    nom_cone = acc["nominal_projected_wealth_cone"]

    assert tfi["annual_spending"] == pytest.approx(expected_norm_spend, abs=0.02)
    assert tfi["target_fi_number"] == pytest.approx(expected_target_fi, abs=0.02)
    assert tfi["swr_target_pct"] == 2.5
    assert s1["years_to_fi"] == tfi["median_years_to_fi"]
    assert nom_cone["dollars_mode"] == "nominal"
    assert nom_cone["inflation_rate_pct"] == 3.0
    assert nom_cone["target_fi_series"][-1] == pytest.approx(
        tfi["target_fi_number"] * (1.03 ** nom_cone["horizon_years"]), abs=0.10
    )
    assert lc["all_stages"]["4"]["ss_claim_matrix"]["nominal_cola_pct"] == 3.0

    # Raising SWR via PATCH /api/profile recalculates target_fi_number and projection_dollars_mode back to real
    ver2 = int(put_resp.json()["version"])
    patch_resp = api_client.patch(
        "/api/profile",
        json={
            "swr_target_pct": 4.0,
            "projection_dollars_mode": "real",
            "expected_version": ver2,
        },
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["projection_dollars_mode"] == "real"

    dash2 = api_client.get("/api/dashboard").json()
    tfi2 = dash2["widgets"]["lifecycle_telemetry"]["accumulation_calculators"]["time_to_fi"]
    assert tfi2["target_fi_number"] == pytest.approx(expected_norm_spend / 0.04, abs=0.02)
    assert tfi2["swr_target_pct"] == 4.0
    assert tfi2["target_fi_number"] < tfi["target_fi_number"]

