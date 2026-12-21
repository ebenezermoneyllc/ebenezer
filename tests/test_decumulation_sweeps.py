"""
Unit and boundary tests for `ebenezer.finance.decumulation_sweeps`.
"""

import numpy as np
import pandas as pd
import pytest

from tests.historical_mock_fixtures import install_mock_historical_upstream
from ebenezer.finance.decumulation_sweeps import (
    run_duration_vs_swr_heatmap_sweep,
    run_heatmap_sweep,
    run_historical_decumulation_sweep,
    run_mc_decumulation_sweep,
)
from ebenezer.finance.historical_data import load_historical_swr_dataset


def test_run_historical_decumulation_sweep_empirical_and_validation(monkeypatch: pytest.MonkeyPatch):
    """Verifies rolling cohort sweeps on deterministic in-memory historical data and input validation."""
    install_mock_historical_upstream(monkeypatch)
    df_monthly, _ = load_historical_swr_dataset()

    res_3pct, traj_3pct = run_historical_decumulation_sweep(
        df_m=df_monthly,
        swr_annual_pct=3.0,
        duration_years=30,
        stock_weight=0.60,
        start_year=1960,
        dataset_end_year=2000,
        stock_col="ret_bh_factor",
        bond_col="ret_treas_5y_duration_factor",
    )
    res_6pct, _ = run_historical_decumulation_sweep(
        df_m=df_monthly,
        swr_annual_pct=6.0,
        duration_years=30,
        stock_weight=0.60,
        start_year=1960,
        dataset_end_year=2000,
        stock_col="ret_bh_factor",
        bond_col="ret_treas_5y_duration_factor",
    )

    assert len(res_3pct) == 11 * 12  # 1960-01 through 1970-12 inclusive
    assert "1966-01" in res_3pct
    assert len(traj_3pct["1966-01"]) == 360

    surv_3pct = sum(res_3pct.values()) / len(res_3pct)
    surv_6pct = sum(res_6pct.values()) / len(res_6pct)
    assert surv_3pct == pytest.approx(1.0)
    assert surv_3pct > surv_6pct

    # Missing bond_factor when stock_weight != 1.0 must raise explicit ValueError (not assert)
    df_no_bond = pd.DataFrame(
        {
            "date": pd.date_range("2000-01-01", periods=24, freq="MS"),
            "stock_factor": [1.005] * 24,
            "cpi": [100.0] * 24,
        }
    )
    with pytest.raises(ValueError, match="bond_factor"):
        run_historical_decumulation_sweep(df_no_bond, swr_annual_pct=4.0, duration_years=1, stock_weight=0.5)


def test_parametric_heatmap_and_mc_sweeps_determinism_and_monotonicity():
    """Verifies deterministic seeding, SWR normalization, and monotonic survival physics."""
    ret_grid = np.array([2.0, 7.0])
    vol_grid = np.array([5.0, 18.0])

    df_dec = run_heatmap_sweep(
        swr_rate=0.04,
        real_return_range=ret_grid,
        stdev_range=vol_grid,
        retirement_years=30,
        num_simulations=150,
        seed=12,
    )
    df_pct = run_heatmap_sweep(
        swr_rate=4.0,
        real_return_range=ret_grid,
        stdev_range=vol_grid,
        retirement_years=30,
        num_simulations=150,
        seed=12,
    )
    pd.testing.assert_frame_equal(df_dec, df_pct)

    # Higher return + lower vol (7%, 5%) must strictly dominate lower return + higher vol (2%, 18%)
    best_cell = float(df_dec[(df_dec["return"] == 7.0) & (df_dec["stdev"] == 5.0)]["success_rate"].iloc[0])
    worst_cell = float(df_dec[(df_dec["return"] == 2.0) & (df_dec["stdev"] == 18.0)]["success_rate"].iloc[0])
    assert best_cell == pytest.approx(100.0)
    assert best_cell > worst_cell

    trajs, finals = run_mc_decumulation_sweep(
        swr_annual_pct=4.0,
        retirement_years=25,
        mean_return_pct=5.8,
        stdev_return_pct=9.0,
        runs=80,
        initial_balance=1_000_000.0,
        seed=42,
    )
    assert trajs.shape == (80, 26)
    assert finals.shape == (80,)
    assert np.allclose(finals, trajs[:, -1])

    df_dur = run_duration_vs_swr_heatmap_sweep(
        swr_range=np.array([4.0, 7.0]),
        durations=np.array([15, 40]),
        mean_real_return_pct=5.5,
        stdev_return_pct=10.0,
        runs=200,
        seed=99,
    )
    assert set(df_dur.columns) == {"swr", "retirement_duration", "success_rate"}
    s_15y_4 = float(df_dur[(df_dur["retirement_duration"] == 15) & (df_dur["swr"] == 4.0)]["success_rate"].iloc[0])
    s_40y_7 = float(df_dur[(df_dur["retirement_duration"] == 40) & (df_dur["swr"] == 7.0)]["success_rate"].iloc[0])
    assert s_15y_4 > s_40y_7


def test_p0_14_and_p1_19_couple_sorr_pensions_swap_symmetry_and_half_open_bounds():
    """
    Verifies couple SORR pensions with independent windows, COLA, spouse_age_diff,
    half-open [start_age, end_age) termination, and `pension_anchor_age=None` handling.
    """
    from ebenezer.finance.decumulation import evaluate_early_retirement_sorr_scenarios
    from ebenezer.finance.sor_engine import simulate_monte_carlo_paths

    # 1. `simulate_monte_carlo_paths` with pension_start_age > 0 and anchor None
    df_anchor_none, _ = simulate_monte_carlo_paths(
        initial_balance=1_000_000.0,
        real_return=0.0,
        stdev=0.0,
        mode="Retirement",
        swr=4.0,
        duration=10,
        runs=20,
        retirement_age=60,
        pension_amount=15_000.0,
        pension_start_age=62,
        pension_end_age=65,
    )
    assert len(df_anchor_none) == 11

    # 2. Half-open [start_age, end_age): at ages 62, 63, 64 pension=20,000; at age 65 pension=0 -> full 40,000 draw
    df_half, _ = simulate_monte_carlo_paths(
        initial_balance=1_000_000.0,
        real_return=0.0,
        stdev=0.0,
        duration=8,
        runs=1,
        mode="Retirement",
        swr=4.0,
        retirement_age=60,
        pension_amount=20_000.0,
        pension_start_age=62,
        pension_end_age=65,
        pension_has_cola=False,
        inflation_rate=0.0,
    )
    # t=0 (iloc[0]) is 1,000,000.
    # Year 0..1 (ages 60, 61 -> iloc[1..2]): draw 40k each -> 960k, 920k
    # Year 2..4 (ages 62, 63, 64 -> iloc[3..5]): draw 20k each -> 900k, 880k, 860k
    # Year 5 (age 65 -> iloc[6]): pension ended (< 65), draw full 40k -> 820k
    assert float(df_half.iloc[5, 0]) == pytest.approx(860_000.0, abs=1.0)
    assert float(df_half.iloc[6, 0]) == pytest.approx(820_000.0, abs=1.0)

    # 3. Person 1 <-> Person 2 swap symmetry across evaluate_early_retirement_sorr_scenarios
    sorr_a = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=1_200_000.0,
        annual_spend=70_000.0,
        retirement_age=60,
        start_year=2026,
        horizon_years=25,
        real_return=0.04,
        volatility=0.10,
        ss_benefit=0.0,
        pension_amount=18_000.0,
        pension_start_age=62,
        pension_end_age=70,
        pension_has_cola=False,
        pension_anchor_age=60,
        spouse_pension_amount=24_000.0,
        spouse_pension_start_age=58,
        spouse_pension_end_age=67,
        spouse_pension_has_cola=True,
        spouse_pension_anchor_age=55,
        spouse_age_diff=-5,
        inflation_rate=0.03,
        mc_runs=40,
    )
    # Swap Person 1 and Person 2 while keeping exact same calendar schedule:
    # Former spouse (now primary) is 55 (retires at 55), former primary (now spouse) is 60 (spouse_age_diff = +5)
    sorr_b = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=1_200_000.0,
        annual_spend=70_000.0,
        retirement_age=55,
        start_year=2026,
        horizon_years=25,
        real_return=0.04,
        volatility=0.10,
        ss_benefit=0.0,
        pension_amount=24_000.0,
        pension_start_age=58,
        pension_end_age=67,
        pension_has_cola=True,
        pension_anchor_age=55,
        spouse_pension_amount=18_000.0,
        spouse_pension_start_age=62,
        spouse_pension_end_age=70,
        spouse_pension_has_cola=False,
        spouse_pension_anchor_age=60,
        spouse_age_diff=5,
        inflation_rate=0.03,
        mc_runs=40,
    )
    by_id_a = {s["id"]: s for s in sorr_a["scenarios"]}
    by_id_b = {s["id"]: s for s in sorr_b["scenarios"]}
    assert by_id_a["none"]["survival_rate_pct"] == pytest.approx(
        by_id_b["none"]["survival_rate_pct"], abs=1e-6
    )
    assert by_id_a["none"]["p50"] == pytest.approx(by_id_b["none"]["p50"], abs=0.02)
    assert by_id_a["severe_crash_3yr"]["p50"] == pytest.approx(
        by_id_b["severe_crash_3yr"]["p50"], abs=0.02
    )


def test_p0_16_lognormal_median_parity_and_zero_floor_inflow_survival():
    """
    Verifies:
    1. Lognormal return sampling in sor_engine and decumulation_sweeps matches
       lognormal median exp(log(1 + cagr)) - 1 = cagr without -sigma^2/2 arithmetic drag.
    2. Dynamic spending with 0% withdrawal floor and guaranteed inflows does not suffer
       Zeno's paradox collapse to -50.0% required return cushion.
    """
    from ebenezer.finance.decumulation_cone_engine import calculate_portfolio_iso_survival_metrics
    from ebenezer.finance.sor_engine import simulate_monte_carlo_paths

    # A. sor_engine Savings median matches (1 + 0.07)^20 despite 20% vol
    df_mc, _ = simulate_monte_carlo_paths(
        initial_balance=100_000.0,
        real_return=7.0,
        stdev=20.0,
        duration=20,
        runs=2000,
        mode="Savings",
        swr=0.0,
        seed=7,
    )
    med_sor = float(np.median(df_mc.iloc[-1].to_numpy(dtype=float)))
    expected_20y = 100_000.0 * (1.07**20)
    assert abs(med_sor - expected_20y) / expected_20y < 0.08

    # B. decumulation_sweeps median matches (1 + 0.07)^20 despite 20% vol
    _, finals = run_mc_decumulation_sweep(
        swr_annual_pct=0.0,
        retirement_years=20,
        mean_return_pct=7.0,
        stdev_return_pct=20.0,
        runs=2000,
        initial_balance=100_000.0,
        seed=7,
    )
    med_sweep = float(np.median(finals))
    assert abs(med_sweep - expected_20y) / expected_20y < 0.08

    # C. 0% dynamic withdrawal floor + guaranteed SS inflow avoids Zeno collapse to -50.0%
    iso_res = calculate_portfolio_iso_survival_metrics(
        real_cagr=5.0,
        real_vol=12.0,
        target_survival_rate=95.0,
        swr=0.06,
        horizon_years=30,
        initial_balance=1_000_000.0,
        annual_withdrawal=60_000.0,
        guaranteed_inflows=[0.0] * 2 + [30_000.0] * 28,
        spending_policy="dynamic",
        swr_adjustment=100.0,
        change_cap_upper=5.0,
        change_cap_lower=10.0,
        withdrawal_floor=0.0,
    )
    assert iso_res["required_hurdle"] > -25.0
    assert iso_res["zero_vol_floor"] > -25.0
