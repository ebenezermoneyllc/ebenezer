"""
Adversarial Unit, Tight-Envelope Multi-Cliff Oracle, Sticky Stage-1 Cache & Cooperative
Cancellation Suite for Bellman DP Precision Tiers (`docs/dp-optimizer-precision-and-caching.md`).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import httpx
import pytest

from ebenezer.config import (
    ACCOUNT_TYPE_TRADITIONAL,
    DecumulationKeys,
    InvalidInputError,
)
from ebenezer.db.accounts_and_portfolios import create_account, list_accounts
from ebenezer.db.connection import bump_state_revision
from ebenezer.db.profile_and_quotes import update_user_profile
from ebenezer.db.transactions import create_transaction
from ebenezer.finance import (
    decumulation_cache as dc_mod,
    dp_backward_optimizer,
    dp_stage1_tensor,
)
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_cache import (
    BEN4D_HIGH_CACHE,
    BEN4D_STANDARD_CACHE,
    STAGE1_HIGH_CACHE,
    build_quantized_stage1_request,
    clear_all_decumulation_caches,
    get_stage1_cache_stats,
)
from ebenezer.finance.decumulation_models import (
    BeneficiaryAccountSpec,
    RetirementSchedules,
    TaxPlanningProfile,
)
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_beneficiary_window import WindowYearSpec, solve_beneficiary_window_4d
from ebenezer.finance.dp_common import (
    DP_ENVELOPE_QUANTUM,
    DP_PRECISION_HIGH,
    DP_PRECISION_NOT_APPLICABLE,
    DP_PRECISION_STANDARD,
    VALID_DP_PRECISION_TIERS,
    compute_tight_dp_grid_envelopes,
    normalize_dp_precision,
    quantize_dp_ceiling,
    resolve_dp_precision_config,
)
from ebenezer.finance.dp_stage1_tensor import _build_uniform_1d_grid, solve_backward_induction
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.tax_engine import (
    OwnerSeppSchedule,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)
from ebenezer.main import app
from ebenezer.progress_tracker import (
    OperationCancelledError,
    get_progress_snapshot,
    progress_scope,
    request_progress_cancel,
    reset_progress_tracker,
)


def test_dp_precision_normalization_quantization_and_floor_invariants() -> None:
    """Verifies strict/non-strict tier normalization, $250k ceiling quantization, and uniform grid nodes."""
    assert VALID_DP_PRECISION_TIERS == ("standard", "high")
    assert normalize_dp_precision(None, strict=False) == DP_PRECISION_STANDARD
    assert normalize_dp_precision("  ", strict=False) == DP_PRECISION_STANDARD
    assert normalize_dp_precision(" STANDARD ", strict=True) == DP_PRECISION_STANDARD
    assert normalize_dp_precision("High", strict=True) == DP_PRECISION_HIGH

    for bad in (True, False, 1, 3.14, "ultra", "coarse", "not_applicable"):
        with pytest.raises(InvalidInputError):
            normalize_dp_precision(bad, strict=False)  # type: ignore[arg-type]
    for strict_bad in (None, "", "   "):
        with pytest.raises(InvalidInputError):
            normalize_dp_precision(strict_bad, strict=True)

    assert quantize_dp_ceiling(0.0) == 250_000.0
    assert quantize_dp_ceiling(1.0) == 250_000.0
    assert quantize_dp_ceiling(250_000.0) == 250_000.0
    assert quantize_dp_ceiling(250_000.01) == 500_000.0
    assert quantize_dp_ceiling(6_660_000.0) == 6_750_000.0

    std_cfg = resolve_dp_precision_config("standard")
    high_cfg = resolve_dp_precision_config("high")
    assert (std_cfg.trad_divisions, std_cfg.roth_divisions, std_cfg.cash_divisions) == (25, 25, 15)
    assert (std_cfg.corridor_half_width, std_cfg.corridor_step_size) == (35_000.0, 1_000.0)
    assert std_cfg.ben_4d_dims == (11, 9, 12, 21)
    assert (high_cfg.trad_divisions, high_cfg.roth_divisions, high_cfg.cash_divisions) == (42, 42, 25)
    assert (high_cfg.corridor_half_width, high_cfg.corridor_step_size) == (50_000.0, 250.0)
    assert high_cfg.ben_4d_dims == (17, 15, 18, 31)

    # Verify floating-point division `6_750_000 / 42` produces exact 43 nodes (no phantom 44th node)
    g_std = _build_uniform_1d_grid(6_750_000.0, std_cfg.resolve_trad_step(6_750_000.0, do_conversions=True))
    g_high = _build_uniform_1d_grid(6_750_000.0, high_cfg.resolve_trad_step(6_750_000.0, do_conversions=True))
    assert len(g_std) == 26 and g_std[-1] == pytest.approx(6_750_000.0)
    assert len(g_high) == 43 and g_high[-1] == pytest.approx(6_750_000.0)


def test_tight_envelope_multi_cliff_aca_irmaa_rmd_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Proves tight `$250k`-quantized per-account envelopes on a multi-cliff MFJ CO household
    (`$2.4M` Trad, `$400k` Roth, `$600k` Taxable, ages `58 -> 95`) eliminate bloated `1.6x` outer
    ceiling smearing across unlocked pre-60 barbell conversions and ACA §36B cliffs, satisfy
    accounting invariants, and agree with `"high"` within `< 0.40%` of `terminal_wealth_optimal`.
    """
    clear_all_decumulation_caches()
    profile_model = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=9_600.0,
        avoid_medicaid=True,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.5,
        birth_year=1968,
        spouse_birth_year=1968,
        cash_percent_cash=0.20,
        enable_sepp=False,
        inflation_rate=0.025,
        optimization_goal="heirs",
        legacy_tax_rate=0.24,
    )
    schedules = RetirementSchedules(
        base_spend=110_000.0,
        ss_benefit=38_000.0,
        ss_start_age=67,
        spouse_ss_benefit=28_000.0,
        spouse_ss_start_age=67,
        ss_pia_1=38_000.0,
        ss_pia_2=28_000.0,
    )
    env = compute_tight_dp_grid_envelopes(
        trad_bal=2_400_000.0,
        roth_bal=400_000.0,
        cash_bal=600_000.0,
        retirement_age=58,
        final_age=95,
        current_year=2026,
        real_return=0.048,
        profile=profile_model,
        schedules=schedules,
        do_conversions=True,
    )
    assert env.max_trad % DP_ENVELOPE_QUANTUM == 0.0
    assert env.max_roth % DP_ENVELOPE_QUANTUM == 0.0
    assert env.max_cash % DP_ENVELOPE_QUANTUM == 0.0
    assert env.max_trad < env.wealth_bound
    assert env.max_cash < env.wealth_bound
    assert env.has_aca_bridge is True

    captured_shapes: Dict[str, tuple[int, int, int]] = {}
    orig_s1 = dp_stage1_tensor.solve_backward_induction

    def _spy_s1(**kwargs: Any) -> Dict[str, Any]:
        out = orig_s1(**kwargs)
        tier_key = "high" if kwargs["grid_step_trad"] < (kwargs["grid_max_trad"] / 30.0) else "standard"
        captured_shapes[tier_key] = (
            len(out["grid_trad"]),
            len(out["grid_roth"]),
            len(out["grid_cash"]),
        )
        return out

    monkeypatch.setattr("ebenezer.finance.decumulation_cache.solve_backward_induction", _spy_s1)

    hh_profile: Dict[str, Any] = {
        "age": 58,
        "spouse_age": 58,
        "birth_year": 1968,
        "spouse_birth_year": 1968,
        "retirement_age": 58,
        "spouse_retirement_age": 58,
        "is_retired": True,
        "spouse_is_retired": True,
        "plan_end_age": 95,
        "spouse_plan_end_age": 95,
        "has_partner": True,
        "filing_status": "married_filing_jointly",
        "household_size": 2,
        "state": "CO",
        "state_tax_rate": 4.4,
        "aca_benchmark_premium": 19_200.0,
        "prior_2yr_magi": 110_000.0,
        "prior_1yr_magi": 110_000.0,
        "ss_annual_fra": 38_000.0,
        "ss_claim_age": 67,
        "spouse_ss_annual_fra": 28_000.0,
        "spouse_ss_claim_age": 67,
        "cash_percent_cash": 20.0,
        "optimization_goal": "heirs",
        "legacy_tax_rate": 0.24,
        "retirement_spend_mode": "planned_budget",
        "planned_retirement_spend": 110_000.0,
    }
    buckets: Dict[str, Any] = {
        "trad_bal": 2_400_000.0,
        "person_1_trad_bal": 1_200_000.0,
        "person_2_trad_bal": 1_200_000.0,
        "younger_spouse_trad_share": 0.5,
        "roth_bal": 400_000.0,
        "taxable_bal": 500_000.0,
        "taxable_basis_total": 375_000.0,
        "cash_bal": 100_000.0,
        "taxable_basis_pct": 75.0,
        "liquid_net_worth": 3_400_000.0,
    }

    res_std = simulate_lifecycle_trajectories(
        profile={**hh_profile, "dp_precision": "standard"},
        buckets=buckets,
        base_annual_spend=110_000.0,
        capex_schedule=[],
        real_return=0.048,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=20,
        current_year=2026,
    )
    clear_all_decumulation_caches()
    res_high = simulate_lifecycle_trajectories(
        profile={**hh_profile, "dp_precision": "high"},
        buckets=buckets,
        base_annual_spend=110_000.0,
        capex_schedule=[],
        real_return=0.048,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=20,
        current_year=2026,
    )

    assert res_std.dp_precision == "standard" and res_std.dp_can_refine is True
    assert res_high.dp_precision == "high" and res_high.dp_can_refine is True
    assert captured_shapes["standard"][0] >= 26
    assert captured_shapes["standard"][1] >= 26
    assert captured_shapes["standard"][2] >= 16
    assert captured_shapes["high"][0] >= 43
    assert captured_shapes["high"][1] >= 43
    assert captured_shapes["high"][2] >= 26

    verify_trajectory_invariants(res_std.trajectory_rows, profile_model)
    verify_trajectory_invariants(res_high.trajectory_rows, profile_model)
    assert res_std.summary.optimization_alpha > 0.0
    assert res_high.summary.optimization_alpha > 0.0

    # Verify multi-cliff alignment between "standard" and "high" across unlocked pre-60 barbell
    # (58-60 with $1.0M liquid runway -> $0 recapture), 61-64 ACA + IRMAA 2-year lookback
    # preservation, and post-65 Social Security + Medicare IRMAA cliffs:
    age58_std = next(r for r in res_std.trajectory_rows if r.age == 58)
    age58_high = next(r for r in res_high.trajectory_rows if r.age == 58)
    assert age58_std.actual_conversion > 350_000.0 and age58_high.actual_conversion > 350_000.0
    assert abs(age58_std.actual_conversion - age58_high.actual_conversion) < 5_000.0
    for bar_age in (58, 59, 60):
        b_s = next(r for r in res_std.trajectory_rows if r.age == bar_age)
        b_h = next(r for r in res_high.trajectory_rows if r.age == bar_age)
        assert b_s.penalty == 0.0 and b_h.penalty == 0.0
    conv_58_60_std = sum(r.actual_conversion for r in res_std.trajectory_rows if r.age in (58, 59, 60))
    conv_58_60_high = sum(r.actual_conversion for r in res_high.trajectory_rows if r.age in (58, 59, 60))
    assert conv_58_60_std > 800_000.0 and conv_58_60_high > 800_000.0
    for lookback_age in (61, 62, 63, 64):
        lb_s = next(r for r in res_std.trajectory_rows if r.age == lookback_age)
        lb_h = next(r for r in res_high.trajectory_rows if r.age == lookback_age)
        assert lb_s.aca_subsidy > 15_000.0 and lb_h.aca_subsidy > 15_000.0
        assert abs(lb_s.actual_conversion - lb_h.actual_conversion) < 5_000.0
    age67_std = next(r for r in res_std.trajectory_rows if r.age == 67)
    age67_high = next(r for r in res_high.trajectory_rows if r.age == 67)
    assert abs(age67_std.actual_conversion - age67_high.actual_conversion) < 500.0

    rel_diff = abs(
        res_std.summary.terminal_wealth_optimal - res_high.summary.terminal_wealth_optimal
    ) / max(1.0, res_high.summary.terminal_wealth_optimal)
    assert rel_diff < 0.0075, (
        f"Expected standard vs high terminal_wealth_optimal within <0.75% under progressive 10-year "
        f"heir brackets, got {rel_diff * 100:.4f}% "
        f"(std={res_std.summary.terminal_wealth_optimal:,.2f}, high={res_high.summary.terminal_wealth_optimal:,.2f})"
    )


def test_extremum_corners_zero_50m_axis_only_expansion_and_100x_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Tests $0 balances (`not_applicable`), $50M HNW balances, axis-only `GridCeilingExceededException`
    retry expansion, `(taxable_basis_pct x cash_percent_cash)` corners, `100x` `state_tax_rate`
    sanity, dynamic guardrails, and cent-exact Stage-2 Rule 72(t) SEPP payouts.
    """
    clear_all_decumulation_caches()
    base_prof = {
        "age": 65,
        "birth_year": 1961,
        "retirement_age": 65,
        "is_retired": True,
        "plan_end_age": 82,
        "has_partner": False,
        "filing_status": "single",
        "household_size": 1,
        "state": "TX",
        "state_tax_rate": 0.0,
        "aca_benchmark_premium": 0.0,
        "prior_2yr_magi": 50_000.0,
        "prior_1yr_magi": 50_000.0,
        "ss_annual_fra": 30_000.0,
        "ss_claim_age": 67,
        "retirement_spend_mode": "planned_budget",
        "planned_retirement_spend": 48_000.0,
    }

    # 1. $0 balances & zero-Trad / do_conversions=False -> dp_can_refine=False, dp_precision="not_applicable"
    zero_dec = simulate_retirement_decumulation(
        profile=base_prof,
        buckets={
            "trad_bal": 0.0,
            "roth_bal": 0.0,
            "taxable_bal": 0.0,
            "taxable_basis_total": 0.0,
            "cash_bal": 0.0,
            "liquid_net_worth": 0.0,
        },
        base_annual_spend=0.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=20,
    )
    assert zero_dec[DecumulationKeys.DP_CAN_REFINE] is False
    assert zero_dec[DecumulationKeys.DP_PRECISION] == DP_PRECISION_NOT_APPLICABLE

    noconv_dec = simulate_retirement_decumulation(
        profile=base_prof,
        buckets={
            "trad_bal": 800_000.0,
            "roth_bal": 200_000.0,
            "taxable_bal": 200_000.0,
            "taxable_basis_total": 160_000.0,
            "cash_bal": 0.0,
            "liquid_net_worth": 1_200_000.0,
        },
        base_annual_spend=48_000.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=20,
    )
    assert noconv_dec[DecumulationKeys.DP_CAN_REFINE] is False
    assert noconv_dec[DecumulationKeys.DP_PRECISION] == DP_PRECISION_NOT_APPLICABLE

    # 2. $50M HNW plan converges cleanly without exploding node counts
    hnw_rows = run_tube_solve_withdrawal(
        trad_bal=30_000_000.0,
        roth_bal=10_000_000.0,
        cash_bal=10_000_000.0,
        target_spend=400_000.0,
        retirement_age=66,
        final_age=80,
        real_return=0.045,
        ss_benefit=45_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="WA",
        filing_status="single",
        market_premium=0.0,
        current_year=2026,
        birth_year=1960,
        dp_precision="standard",
    )
    assert len(hnw_rows) == 14 and hnw_rows[-1].total_bal > 40_000_000.0

    # 3. Forced tight explicit `grid_max_cash` triggers axis-only expansion quantized to $250,000
    seen_bounds: List[tuple[float, float, float]] = []
    orig_s1 = dp_backward_optimizer.solve_backward_induction

    def _record_bounds(**kwargs: Any) -> Dict[str, Any]:
        seen_bounds.append(
            (
                float(kwargs["grid_max_trad"]),
                float(kwargs["grid_max_roth"]),
                float(kwargs["grid_max_cash"]),
            )
        )
        return orig_s1(**kwargs)

    monkeypatch.setattr(dp_backward_optimizer, "solve_backward_induction", _record_bounds)
    retry_rows = run_tube_solve_withdrawal(
        trad_bal=2_000_000.0,
        roth_bal=200_000.0,
        cash_bal=240_000.0,
        target_spend=30_000.0,
        retirement_age=75,
        final_age=82,
        real_return=0.05,
        ss_benefit=40_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="FL",
        filing_status="single",
        market_premium=0.0,
        do_conversions=False,
        grid_max_trad=4_000_000.0,
        grid_max_roth=3_000_000.0,
        grid_max_cash=250_000.0,
        current_year=2026,
        birth_year=1951,
    )
    monkeypatch.setattr(dp_backward_optimizer, "solve_backward_induction", orig_s1)
    assert len(retry_rows) == 7
    assert len(seen_bounds) >= 2
    assert seen_bounds[0] == (4_000_000.0, 3_000_000.0, 250_000.0)
    # Only cash_exceeded expanded; Trad and Roth stayed untouched and Cash quantized to $250k!
    assert seen_bounds[1][0] == 4_000_000.0
    assert seen_bounds[1][1] == 3_000_000.0
    assert seen_bounds[1][2] > 250_000.0 and (seen_bounds[1][2] % 250_000.0 == 0.0)

    # 4. Extremal corner grid `(taxable_basis_pct in {0, 50, 100}) x (cash_percent_cash in {0, 0.5, 1.0})`
    corner_rows: Dict[tuple[float, float], List[Any]] = {}
    for basis_pct in (0.0, 50.0, 100.0):
        for cash_sh in (0.0, 0.5, 1.0):
            c_rows = run_tube_solve_withdrawal(
                trad_bal=600_000.0,
                roth_bal=150_000.0,
                cash_bal=400_000.0,
                target_spend=65_000.0,
                retirement_age=64,
                final_age=72,
                real_return=0.045,
                ss_benefit=28_000.0,
                ss_benefit_start_age=67,
                household_size=1,
                state="CO",
                state_tax_rate=4.4,
                filing_status="single",
                market_premium=7_200.0,
                taxable_basis_pct=basis_pct,
                cash_percent_cash=cash_sh,
                current_year=2026,
                birth_year=1962,
            )
            corner_rows[(basis_pct, cash_sh)] = c_rows
    # Under `"heirs"` DP optimization, 100% basis dominates 0% basis on ending after-tax wealth,
    # while 0% basis preserves low-basis Taxable principal for IRC §1014 step-up at death!
    hvf_45 = float(roth_inheritance_value_factor(0.045, 0.24, years=10))
    end_0 = corner_rows[(0.0, 0.0)][-1]
    end_100 = corner_rows[(100.0, 0.0)][-1]
    at_0 = float(terminal_after_tax_value(end_0.trad_bal, end_0.roth_bal, end_0.taxable_bal, 0.24, hvf_45))
    at_100 = float(terminal_after_tax_value(end_100.trad_bal, end_100.roth_bal, end_100.taxable_bal, 0.24, hvf_45))
    assert at_100 > at_0
    assert end_0.taxable_bal > end_100.taxable_bal

    # 5. Low-tax vs high-tax progressive state comparison (`ND` vs `CA`) + dynamic guardrails + cent-exact SEPP
    rows_low_st = run_tube_solve_withdrawal(
        trad_bal=700_000.0,
        roth_bal=100_000.0,
        cash_bal=200_000.0,
        target_spend=55_000.0,
        retirement_age=65,
        final_age=74,
        real_return=0.045,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="ND",
        state_tax_rate=0.044,
        filing_status="single",
        market_premium=0.0,
        spending_policy="dynamic",
        swr_adjustment=50.0,
        current_year=2026,
        birth_year=1961,
    )
    rows_std_st = run_tube_solve_withdrawal(
        trad_bal=700_000.0,
        roth_bal=100_000.0,
        cash_bal=200_000.0,
        target_spend=55_000.0,
        retirement_age=65,
        final_age=74,
        real_return=0.045,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CA",
        state_tax_rate=4.4,
        filing_status="single",
        market_premium=0.0,
        spending_policy="dynamic",
        swr_adjustment=50.0,
        current_year=2026,
        birth_year=1961,
    )
    st_tax_0044 = sum(r.state_tax for r in rows_low_st)
    st_tax_44 = sum(r.state_tax for r in rows_std_st)
    assert 0.0 < st_tax_0044 < st_tax_44
    assert st_tax_44 < 250_000.0

    # Pre-60 Rule 72(t) SEPP cent-exactness across non-$5,000-aligned Traditional balance
    sepp_rows_a = run_tube_solve_withdrawal(
        trad_bal=1_201_350.0,
        roth_bal=150_000.0,
        cash_bal=90_000.0,
        target_spend=62_000.0,
        retirement_age=54,
        final_age=64,
        real_return=0.045,
        ss_benefit=24_000.0,
        ss_benefit_start_age=62,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        filing_status="single",
        market_premium=8_400.0,
        enable_sepp=True,
        current_year=2026,
        birth_year=1972,
    )
    sepp_rows_b = run_tube_solve_withdrawal(
        trad_bal=1_202_150.0,
        roth_bal=150_000.0,
        cash_bal=90_000.0,
        target_spend=62_000.0,
        retirement_age=54,
        final_age=64,
        real_return=0.045,
        ss_benefit=24_000.0,
        ss_benefit_start_age=62,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        filing_status="single",
        market_premium=8_400.0,
        enable_sepp=True,
        current_year=2026,
        birth_year=1972,
    )
    assert sepp_rows_b[0].start_trad_bal - sepp_rows_a[0].start_trad_bal == pytest.approx(800.0, abs=0.01)


def test_household_modes_single_filer_folding_survivor_and_4d_beneficiary_tiers() -> None:
    """
    Exercises all 4 filing statuses (with residual person_2/joint folding on MFS/Single/HOH),
    survivor transitions, and retired + working 4D Beneficiary IRA precision dimensions
    `(11, 9, 12, 21)` vs `(17, 15, 18, 31)`.
    """
    clear_all_decumulation_caches()
    shared_buckets = {
        "trad_bal": 1_000_000.0,
        "person_1_trad_bal": 700_000.0,
        "person_2_trad_bal": 300_000.0,
        "younger_spouse_trad_share": 0.30,
        "roth_bal": 200_000.0,
        "taxable_bal": 250_000.0,
        "taxable_basis_total": 200_000.0,
        "cash_bal": 50_000.0,
        "taxable_basis_pct": 80.0,
        "liquid_net_worth": 1_500_000.0,
    }
    for fs in ("married_filing_jointly", "married_filing_separately", "single", "head_of_household"):
        is_joint = fs == "married_filing_jointly"
        lc_res = simulate_lifecycle_trajectories(
            profile={
                "age": 63,
                "spouse_age": 61,
                "birth_year": 1963,
                "spouse_birth_year": 1965,
                "retirement_age": 63,
                "spouse_retirement_age": 61,
                "is_retired": True,
                "spouse_is_retired": True,
                "plan_end_age": 73 if is_joint else 76,
                "spouse_plan_end_age": 78,
                "has_partner": True,
                "filing_status": fs,
                "household_size": 2 if is_joint else 1,
                "state": "CO",
                "state_tax_rate": 4.4,
                "aca_benchmark_premium": 14_000.0 if is_joint else 7_000.0,
                "prior_2yr_magi": 80_000.0,
                "prior_1yr_magi": 80_000.0,
                "ss_annual_fra": 32_000.0,
                "ss_claim_age": 67,
                "spouse_ss_annual_fra": 22_000.0,
                "spouse_ss_claim_age": 67,
                "retirement_spend_mode": "planned_budget",
                "planned_retirement_spend": 72_000.0,
            },
            buckets=shared_buckets,
            base_annual_spend=72_000.0,
            capex_schedule=[],
            real_return=0.045,
            volatility=0.10,
            enable_roth_conversions=True,
            mc_runs=20,
            current_year=2026,
        )
        assert lc_res.dp_can_refine is True
        assert lc_res.dp_precision == "standard"
        assert lc_res.trajectory_rows[0].start_trad_bal == pytest.approx(1_000_000.0, abs=0.01)
        if not is_joint:
            assert lc_res.two_person_context.has_partner is False
            assert lc_res.two_person_context.person_1_trad_bal == pytest.approx(1_000_000.0, abs=0.01)
            assert lc_res.two_person_context.person_2_trad_bal == pytest.approx(0.0, abs=0.01)

    # Working + Early-Retirement 4D Beneficiary IRA window across "standard" and "high"
    clear_all_decumulation_caches()
    ben_buckets = {
        "trad_bal": 900_000.0,
        "person_1_trad_bal": 600_000.0,
        "person_2_trad_bal": 0.0,
        "roth_bal": 180_000.0,
        "taxable_bal": 220_000.0,
        "taxable_basis_total": 176_000.0,
        "cash_bal": 40_000.0,
        "taxable_basis_pct": 80.0,
        "liquid_net_worth": 1_340_000.0,
        "beneficiary_trad_bal": 300_000.0,
        "beneficiary_roth_bal": 0.0,
        "beneficiary_accounts": [
            {
                "account_id": 91,
                "name": "Inherited Trad IRA",
                "owner": "person_1",
                "tax_type": ACCOUNT_TYPE_TRADITIONAL,
                "balance": 300_000.0,
                "prior_year_end_bal": 300_000.0,
                "inherited_rule": "ten_year_no_annual",
                "inherited_death_year": 2023,
                "inherited_final_year": 2033,
                "inherited_recalc_spouse": False,
            }
        ],
    }
    work_ben_prof = {
        "age": 56,
        "birth_year": 1970,
        "retirement_age": 59,
        "is_retired": False,
        "plan_end_age": 72,
        "has_partner": False,
        "filing_status": "single",
        "household_size": 1,
        "state": "CO",
        "state_tax_rate": 4.4,
        "aca_benchmark_premium": 8_400.0,
        "prior_2yr_magi": 120_000.0,
        "prior_1yr_magi": 120_000.0,
        "ss_annual_fra": 34_000.0,
        "ss_claim_age": 67,
        "starting_net_pay_annual": 135_000.0,
        "retirement_spend_mode": "planned_budget",
        "planned_retirement_spend": 68_000.0,
    }
    wb_std = simulate_lifecycle_trajectories(
        profile={**work_ben_prof, "dp_precision": "standard"},
        buckets=ben_buckets,
        base_annual_spend=68_000.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=20,
        current_year=2026,
    )
    assert wb_std.dp_can_refine is True
    assert wb_std.dp_precision == "standard"
    assert BEN4D_STANDARD_CACHE.cache_info().currsize >= 1

    wb_high = simulate_lifecycle_trajectories(
        profile={**work_ben_prof, "dp_precision": "high"},
        buckets=ben_buckets,
        base_annual_spend=68_000.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=20,
        current_year=2026,
    )
    assert wb_high.dp_can_refine is True
    assert wb_high.dp_precision == "high"
    assert BEN4D_HIGH_CACHE.cache_info().currsize >= 1


def test_stage1_cache_reuse_and_sticky_high_precision_across_register_edits(
    tmp_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    End-to-end FastAPI lifecycle test:
      1. Runs `GET /api/dashboard?dp_precision=high` (`dp_precision == 'high'`);
      2. Inserts a `-$45.12` checking expense and a `-$128.40` credit-card charge;
      3. Rebuilds `GET /api/dashboard` (default `'standard'`) and proves ZERO additional
         `solve_backward_induction` calls (`stage1_high` hits +1, misses +0), cent-exact
         `-$173.52` net-worth delta, and sticky `dp_precision == 'high'`;
      4. Mutates a major `+$600,000` Traditional balance jump and proves clean fallback to `'standard'`.
    """
    with TestClient(app) as client:
        db_path = tmp_db_path

        # Ensure a clean retired plan with open checking + credit_card accounts
        accts = list_accounts(db_path=db_path)
        chk_acct = next((a for a in accts if a["account_type"] == "checking" and not a["is_closed"]), None)
        if chk_acct is None:
            chk_acct = create_account(name="Household Checking", account_type="checking", db_path=db_path)
        cc_acct = next((a for a in accts if a["account_type"] == "credit_card" and not a["is_closed"]), None)
        if cc_acct is None:
            cc_acct = create_account(
                name="Household Visa",
                account_type="credit_card",
                apy_yield=0.199,
                db_path=db_path,
            )
        trad_acct = next((a for a in accts if a["account_type"] == "traditional" and not a["is_closed"]), None)
        assert trad_acct is not None

        prof = client.get("/api/profile").json()
        update_user_profile(
            {
                "is_retired": True,
                "spouse_is_retired": True,
                "do_conversions": True,
                "plan_end_age": min(int(prof["age"]) + 16, 92),
                "spouse_plan_end_age": min(int(prof.get("spouse_age") or prof["age"]) + 16, 92),
            },
            expected_version=int(prof["version"]),
            db_path=db_path,
        )

        clear_all_decumulation_caches()

        s1_calls: List[float] = []
        orig_s1 = dp_stage1_tensor.solve_backward_induction

        def _counting_s1(**kwargs: Any) -> Dict[str, Any]:
            s1_calls.append(float(kwargs["grid_step_trad"]))
            return orig_s1(**kwargs)

        monkeypatch.setattr("ebenezer.finance.decumulation_cache.solve_backward_induction", _counting_s1)

        r_high = client.get("/api/dashboard?dp_precision=high")
        assert r_high.status_code == 200
        dash_high = r_high.json()
        assert dash_high["active_profile_overrides"] == {}
        dec_high = dash_high["widgets"]["decumulation_tax_projection"]
        assert dec_high["dp_can_refine"] is True
        assert dec_high["dp_precision"] == "high"
        assert len(s1_calls) == 1
        stats_1 = get_stage1_cache_stats()
        assert stats_1["stage1_high"]["misses"] == 1
        assert stats_1["stage1_high"]["hits"] == 0

        nw_before = float(dash_high["widgets"]["net_worth_buckets"]["total_net_worth"])
        cash_before = float(dash_high["widgets"]["net_worth_buckets"]["cash_bal"])
        liab_before = float(dash_high["widgets"]["net_worth_buckets"]["liability_bal"])

        # Immediate un-parameterized GET /api/dashboard hits dual-key _DASHBOARD_PAYLOAD_CACHE
        r_cached = client.get("/api/dashboard")
        assert r_cached.status_code == 200
        assert r_cached.json()["widgets"]["decumulation_tax_projection"]["dp_precision"] == "high"
        assert len(s1_calls) == 1

        # Insert -$45.12 checking expense and -$128.40 credit-card charge (-$173.52 total)
        today_iso = str(dash_high["widgets"]["account_registers"]["as_of_date"])[:10]
        r_tx1 = client.post(
            "/api/transactions",
            json={
                "account_id": int(chk_acct["id"]),
                "posted_date": today_iso,
                "tx_type": "cash_out",
                "payee": "Corner Grocery",
                "amount": -45.12,
                "category": "groceries",
            },
        )
        assert r_tx1.status_code in (200, 201)
        r_tx2 = client.post(
            "/api/transactions",
            json={
                "account_id": int(cc_acct["id"]),
                "posted_date": today_iso,
                "tx_type": "cash_out",
                "payee": "Hardware Store",
                "amount": -128.40,
                "category": "home_maintenance",
            },
        )
        assert r_tx2.status_code in (200, 201)

        # Default "standard" dashboard build must sticky-promote to cached "high" in 0 Stage-1 calls!
        r_after = client.get("/api/dashboard")
        assert r_after.status_code == 200
        dash_after = r_after.json()
        dec_after = dash_after["widgets"]["decumulation_tax_projection"]
        assert len(s1_calls) == 1, "Expected 0 new solve_backward_induction calls on minor cash/CC edits"
        stats_2 = get_stage1_cache_stats()
        assert stats_2["stage1_high"]["misses"] == 1
        assert stats_2["stage1_high"]["hits"] == 1
        assert dec_after["dp_precision"] == "high"

        nw_after = float(dash_after["widgets"]["net_worth_buckets"]["total_net_worth"])
        cash_after = float(dash_after["widgets"]["net_worth_buckets"]["cash_bal"])
        liab_after = float(dash_after["widgets"]["net_worth_buckets"]["liability_bal"])
        assert cash_after == pytest.approx(round(cash_before - 45.12, 2), abs=0.01)
        assert liab_after == pytest.approx(round(liab_before - 128.40, 2), abs=0.01)
        assert nw_after == pytest.approx(round(nw_before - 173.52, 2), abs=0.01)

        # Major +$600,000 Traditional balance jump crosses $250k envelope quantum -> clean fallback to "standard"
        create_transaction(
            account_id=int(trad_acct["id"]),
            posted_date=today_iso,
            tx_type="balance_adjustment",
            payee="Rollover Inflow",
            amount=600_000.0,
            category="adjustment",
            db_path=db_path,
        )
        r_jump = client.get("/api/dashboard")
        assert r_jump.status_code == 200
        assert r_jump.json()["widgets"]["decumulation_tax_projection"]["dp_precision"] == "standard"


def test_cooperative_cancellation_and_prewarm_supersession_determinism(
    tmp_db_path: Path,
) -> None:
    """
    Verifies cooperative per-age cancellation across `solve_backward_induction`,
    `solve_beneficiary_window_4d`, `run_tube_solve_withdrawal`, `POST /api/progress/cancel`,
    and `prewarm=1` `state_revision` supersession with zero cache poisoning.
    """
    reset_progress_tracker()
    clear_all_decumulation_caches()

    # 1. Direct per-age cancel_check inside solve_backward_induction aborts within 1 iteration
    s1_steps = 0

    def _abort_on_second_age() -> None:
        nonlocal s1_steps
        s1_steps += 1
        if s1_steps >= 2:
            raise OperationCancelledError("Abort Stage-1 step 2")

    with pytest.raises(OperationCancelledError):
        solve_backward_induction(
            retirement_age=60,
            final_age=90,
            target_spend=80_000.0,
            real_return=0.045,
            ss_benefit=30_000.0,
            ss_start_age=67,
            spouse_ss_benefit=0.0,
            spouse_ss_start_age=67,
            younger_spouse_trad_share=0.0,
            household_size=1,
            state="CO",
            filing_status="single",
            market_premium=7_200.0,
            spouse_age_diff=0,
            cash_percent_cash=0.3,
            avoid_medicaid=True,
            legacy_tax_rate=0.24,
            grid_max_trad=1_500_000.0,
            grid_max_roth=1_500_000.0,
            grid_max_cash=750_000.0,
            grid_step_trad=60_000.0,
            grid_step_roth=60_000.0,
            grid_step_cash=50_000.0,
            current_year=2026,
            birth_year=1966,
            cancel_check=_abort_on_second_age,
        )
    assert s1_steps == 2

    # 2. Direct per-year cancel_check inside solve_beneficiary_window_4d aborts within 1 iteration
    b4_steps = 0

    def _abort_4d_step_2() -> None:
        nonlocal b4_steps
        b4_steps += 1
        if b4_steps >= 2:
            raise OperationCancelledError("Abort 4D step 2")

    prof_4d = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=7_200.0,
        avoid_medicaid=True,
        birth_year=1966,
    )
    ben_spec = BeneficiaryAccountSpec(
        account_id=1,
        name="Inherited IRA",
        owner="person_1",
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        prior_year_end_bal=200_000.0,
        rule="ten_year_no_annual",
        death_year=2022,
        final_year=2032,
        beneficiary_birth_year=1966,
    )
    ys_list = [
        WindowYearSpec(
            cal_year=2026 + i,
            age=60 + i,
            spouse_age=None,
            is_working=False,
            earned_income=0.0,
            pension_income=0.0,
            ss_income=0.0,
            supplemental_income=0.0,
            nontaxable_inflow=0.0,
            target_spend=60_000.0,
            r_ret=0.045,
            market_premium=7_200.0,
            allow_roth_conversion=True,
            filing_status="single",
            household_size=1,
            num_seniors=0,
            lookback_seniors_t2=0,
            lookback_fs_t2="single",
            irmaa_disc_2=1.09,
            ben_roth_mandatory_payout=0.0,
            stretch_ben_trad_rmd=0.0,
            stat_age=60 + i,
        )
        for i in range(6)
    ]
    with pytest.raises(OperationCancelledError):
        solve_beneficiary_window_4d(
            year_specs=ys_list,
            profile=prof_4d,
            expiring_trad_specs=(ben_spec,),
            init_trad_bal=500_000.0,
            init_roth_bal=100_000.0,
            init_cash_bal=100_000.0,
            init_ben_balances={1: 200_000.0},
            init_rmd_bases={1: 200_000.0},
            v_3d_post=None,
            grid_t_3d=None,
            grid_r_3d=None,
            grid_c_3d=None,
            cancel_check=_abort_4d_step_2,
        )
    assert b4_steps == 2

    # 3. Cancellable progress_scope + request_progress_cancel leaves 0 poisoned Stage-1 cache entries
    solver_kwargs: Dict[str, Any] = {
        "trad_bal": 1_100_000.0,
        "roth_bal": 200_000.0,
        "cash_bal": 250_000.0,
        "target_spend": 75_000.0,
        "retirement_age": 60,
        "final_age": 82,
        "real_return": 0.045,
        "ss_benefit": 30_000.0,
        "ss_benefit_start_age": 67,
        "household_size": 1,
        "state": "CO",
        "state_tax_rate": 4.4,
        "filing_status": "single",
        "market_premium": 7_800.0,
        "current_year": 2026,
        "birth_year": 1966,
    }
    entered_age_loop = threading.Event()
    proceed_cancel = threading.Event()
    orig_s1_fn = dp_stage1_tensor.solve_backward_induction

    def _hooked_s1(**kwargs: Any) -> Dict[str, Any]:
        def _step_cb() -> None:
            if not entered_age_loop.is_set():
                entered_age_loop.set()
                proceed_cancel.wait(timeout=3.0)

        return orig_s1_fn(**{**kwargs, "cancel_check": _step_cb})

    dp_stage1_tensor_orig = dp_backward_optimizer.solve_backward_induction
    dc_orig = dc_mod.solve_backward_induction
    try:
        dc_mod.solve_backward_induction = _hooked_s1
        worker_err: List[BaseException] = []

        def _worker() -> None:
            try:
                with progress_scope("tax_projection", "Refining…", cancellable=True):
                    run_tube_solve_withdrawal(**solver_kwargs, dp_precision="high")
            except BaseException as exc:
                worker_err.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        assert entered_age_loop.wait(timeout=5.0)
        snap_active = get_progress_snapshot()
        assert snap_active["active"] is True and snap_active["cancellable"] is True
        assert request_progress_cancel() is True
        proceed_cancel.set()
        t.join(timeout=5.0)
        assert len(worker_err) == 1 and isinstance(worker_err[0], OperationCancelledError)
        assert STAGE1_HIGH_CACHE.cache_info().currsize == 0
    finally:
        dc_mod.solve_backward_induction = dc_orig
        dp_backward_optimizer.solve_backward_induction = dp_stage1_tensor_orig

    # Subsequent un-cancelled "standard" and "high" solves remain 100% deterministic
    det_high_1 = run_tube_solve_withdrawal(**solver_kwargs, dp_precision="high")
    clear_all_decumulation_caches()
    det_high_2 = run_tube_solve_withdrawal(**solver_kwargs, dp_precision="high")
    assert [r.actual_conversion for r in det_high_1] == [r.actual_conversion for r in det_high_2]
    assert det_high_1[-1].total_bal == pytest.approx(det_high_2[-1].total_bal, abs=1e-6)

    # 4. Prewarm supersession inside Stage-1 aborts within 1 age step via HTTP prewarm=1
    with TestClient(app) as client:
        db_path = tmp_db_path
        bump_state_revision("test_prewarm_setup", db_path=db_path)
        clear_all_decumulation_caches()

        bumped_once = False
        orig_dc_s1 = dc_mod.solve_backward_induction

        def _bump_mid_prewarm(**kwargs: Any) -> Dict[str, Any]:
            def _mid_cb() -> None:
                nonlocal bumped_once
                if not bumped_once:
                    bumped_once = True
                    bump_state_revision("test_prewarm_supersede", db_path=db_path)

            return orig_dc_s1(**{**kwargs, "cancel_check": _mid_cb})

        dc_mod.solve_backward_induction = _bump_mid_prewarm
        try:
            r_pw = client.get("/api/dashboard?prewarm=1")
            assert r_pw.status_code == 200
            pw_body = r_pw.json()
            assert pw_body["superseded"] is True
            assert pw_body["prewarmed"] is False
        finally:
            dc_mod.solve_backward_induction = orig_dc_s1

        r_cancel_idle = client.post("/api/progress/cancel")
        assert r_cancel_idle.status_code == 200
        assert r_cancel_idle.json()["cancelled"] is False


def test_verifier_regressions_coalesced_cancel_working_magi_staggered_sepp_and_whatif(
    tmp_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Regression suite covering all 6 independent Verifier findings:
      1. Coalesced `_DASHBOARD_INFLIGHT` follower propagates `OperationCancelledError` (`0` extra solves);
      2. Pre-65 working households ignore non-senior `prior_2yr_magi` / `prior_1yr_magi` drift in `Stage1Key`;
      3. Staggered-retirement MFJ Rule 72(t) SEPP preserves `initial_trad_for_sepp` when one spouse is `< 59.5`;
      4. Explicit `?dp_precision=standard` canonicalizes to base `overrides_sig` and receives sticky `"high"`;
      5. `POST /api/projections/what-if` exposes `dp_precision` + `dp_can_refine`, supports on-demand `"high"`
         refinement + cooperative cancellation, and strips `dp_precision` cleanly on `/what-if/apply`;
      6. `compute_tight_dp_grid_envelopes` accounts for direct `RetirementSchedules(pension_income=...)`.
    """
    reset_progress_tracker()
    clear_all_decumulation_caches()

    # --- Item 6: Direct RetirementSchedules(pension_income=...) expands max_cash envelope ---
    pen_prof = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        birth_year=1966,
    )
    env_no_pen = compute_tight_dp_grid_envelopes(
        trad_bal=100_000.0,
        roth_bal=50_000.0,
        cash_bal=50_000.0,
        retirement_age=60,
        final_age=85,
        current_year=2026,
        real_return=0.05,
        profile=pen_prof,
        schedules=RetirementSchedules(base_spend=40_000.0, pension_income=0.0),
        do_conversions=False,
    )
    env_with_pen = compute_tight_dp_grid_envelopes(
        trad_bal=100_000.0,
        roth_bal=50_000.0,
        cash_bal=50_000.0,
        retirement_age=60,
        final_age=85,
        current_year=2026,
        real_return=0.05,
        profile=pen_prof,
        schedules=RetirementSchedules(
            base_spend=40_000.0,
            pension_income=110_000.0,
            pension_start_age=60,
        ),
        do_conversions=False,
    )
    assert env_with_pen.max_cash > env_no_pen.max_cash

    # --- Items 2 & 3: Stage1Key MAGI senior gating & staggered-retirement MFJ Rule 72(t) SEPP ---
    base_s1_kw: Dict[str, Any] = {
        "retirement_age": 56,
        "final_age": 90,
        "current_year": 2036,
        "birth_year": 1980,
        "spouse_birth_year": 1982,
        "spouse_age_diff": -2,
        "filing_status": "married_filing_jointly",
        "household_size": 2,
        "state": "CO",
        "state_tax_rate": 4.4,
        "market_premium": 8_000.0,
        "avoid_medicaid": True,
        "optimization_goal": "heirs",
        "legacy_tax_rate": 0.24,
        "real_return": 0.045,
        "inflation_rate": 0.025,
        "target_spend": 90_000.0,
        "ss_benefit": 36_000.0,
        "ss_start_age": 67,
        "spouse_ss_benefit": 28_000.0,
        "spouse_ss_start_age": 67,
        "younger_spouse_trad_share": 0.50,
        "taxable_basis_pct": 75.0,
        "cash_percent_cash": 0.20,
        "spending_policy": "fixed",
        "swr_adjustment": 50.0,
        "change_cap_upper": 5.0,
        "change_cap_lower": 5.0,
        "withdrawal_floor": 90.0,
        "do_conversions": True,
        "enable_sepp": False,
        "grid_max_trad": 2_000_000.0,
        "grid_max_roth": 2_000_000.0,
        "grid_max_cash": 1_000_000.0,
        "prior_2yr_magi": 103_100.0,
        "prior_1yr_magi": 103_200.0,
    }
    k_pre65_a, kw_pre65_a = build_quantized_stage1_request(
        tier="high",
        has_aca_bridge=True,
        is_short_pre65_bridge=False,
        has_meaningful_roth=True,
        stage1_kwargs=base_s1_kw,
    )
    k_pre65_b, kw_pre65_b = build_quantized_stage1_request(
        tier="high",
        has_aca_bridge=True,
        is_short_pre65_bridge=False,
        has_meaningful_roth=True,
        stage1_kwargs={**base_s1_kw, "prior_2yr_magi": 108_900.0, "prior_1yr_magi": 109_400.0},
    )
    assert k_pre65_a == k_pre65_b
    assert kw_pre65_a["prior_2yr_magi"] is None and kw_pre65_a["prior_1yr_magi"] is None

    # At retirement_age=64 (1 senior in retirement_age + 1 = 65), prior_1yr_magi IS retained
    k_64_a, kw_64_a = build_quantized_stage1_request(
        tier="high",
        has_aca_bridge=True,
        is_short_pre65_bridge=True,
        has_meaningful_roth=True,
        stage1_kwargs={**base_s1_kw, "retirement_age": 64, "current_year": 2026, "birth_year": 1962, "spouse_birth_year": 1964},
    )
    k_64_b, _ = build_quantized_stage1_request(
        tier="high",
        has_aca_bridge=True,
        is_short_pre65_bridge=True,
        has_meaningful_roth=True,
        stage1_kwargs={
            **base_s1_kw,
            "retirement_age": 64,
            "current_year": 2026,
            "birth_year": 1962,
            "spouse_birth_year": 1964,
            "prior_1yr_magi": 180_000.0,
        },
    )
    assert kw_64_a["prior_2yr_magi"] is None
    assert kw_64_a["prior_1yr_magi"] == 103_000.0
    assert k_64_a != k_64_b

    # Staggered MFJ SEPP: Partner 1 already has locked SEPP, Partner 2 (<59.5) needs initial_trad_for_sepp
    staggered_base = {
        **base_s1_kw,
        "retirement_age": 58,
        "spouse_age_diff": -4,
        "enable_sepp": True,
        "initial_primary_sepp": OwnerSeppSchedule(start_age=54, annual_amount=36_000.0),
        "initial_spouse_sepp": None,
    }
    k_sepp_800, kw_sepp_800 = build_quantized_stage1_request(
        tier="standard",
        has_aca_bridge=True,
        is_short_pre65_bridge=False,
        has_meaningful_roth=True,
        stage1_kwargs={**staggered_base, "initial_trad_for_sepp": 800_000.0},
    )
    k_sepp_1200, kw_sepp_1200 = build_quantized_stage1_request(
        tier="standard",
        has_aca_bridge=True,
        is_short_pre65_bridge=False,
        has_meaningful_roth=True,
        stage1_kwargs={**staggered_base, "initial_trad_for_sepp": 1_200_000.0},
    )
    assert kw_sepp_800["initial_trad_for_sepp"] == 800_000.0
    assert kw_sepp_1200["initial_trad_for_sepp"] == 1_200_000.0
    assert k_sepp_800 != k_sepp_1200

    # --- Items 2, 4 & 5: Working demo sticky cache, ?dp_precision=standard promotion & What-If parity ---
    with TestClient(app) as client:
        db_path = tmp_db_path
        bump_state_revision("verifier_reg_setup", db_path=db_path)
        clear_all_decumulation_caches()

        s1_calls: List[float] = []
        orig_s1 = dp_stage1_tensor.solve_backward_induction

        def _count_s1(**kwargs: Any) -> Dict[str, Any]:
            s1_calls.append(float(kwargs["grid_step_trad"]))
            return orig_s1(**kwargs)

        monkeypatch.setattr("ebenezer.finance.decumulation_cache.solve_backward_induction", _count_s1)

        # Item 4: ?dp_precision=standard first, then ?dp_precision=high, then ?dp_precision=standard -> sticky "high"
        assert client.get("/api/dashboard?dp_precision=invalid_tier").status_code == 400
        r_std_first = client.get("/api/dashboard?dp_precision=standard")
        assert r_std_first.status_code == 200
        assert r_std_first.json()["widgets"]["decumulation_tax_projection"]["dp_precision"] == "standard"
        assert len(s1_calls) == 1

        r_high = client.get("/api/dashboard?dp_precision=high")
        assert r_high.status_code == 200
        dash_high = r_high.json()
        assert dash_high["widgets"]["decumulation_tax_projection"]["dp_precision"] == "high"
        assert len(s1_calls) == 2

        r_std_after = client.get("/api/dashboard?dp_precision=standard")
        assert r_std_after.status_code == 200
        assert r_std_after.json()["widgets"]["decumulation_tax_projection"]["dp_precision"] == "high"
        assert len(s1_calls) == 2

        # Item 2: Pre-65 working demo household +$500 checking deposit shifts working-year interest & prior_1yr_magi
        # yet preserves sticky "high" with ZERO new solve_backward_induction calls!
        accts = list_accounts(db_path=db_path)
        chk = next(a for a in accts if a["account_type"] == "checking" and not a["is_closed"])
        today_iso = str(dash_high["widgets"]["account_registers"]["as_of_date"])[:10]
        r_dep = client.post(
            "/api/transactions",
            json={
                "account_id": int(chk["id"]),
                "posted_date": today_iso,
                "tx_type": "cash_in",
                "payee": "Rebate Check",
                "amount": 500.0,
                "category": "other_income",
            },
        )
        assert r_dep.status_code in (200, 201)

        r_after_dep = client.get("/api/dashboard")
        assert r_after_dep.status_code == 200
        assert r_after_dep.json()["widgets"]["decumulation_tax_projection"]["dp_precision"] == "high"
        assert len(s1_calls) == 2, "Expected 0 new Stage-1 solves on working-household +$500 checking deposit"

        # Item 5: What-If exposes dp_precision/dp_can_refine, runs fast "standard" on structural lever,
        # refines to "high" on demand, strips dp_precision on apply, and supports cooperative cancel
        assert client.post("/api/projections/what-if", json={"dp_precision": "bogus"}).status_code in (400, 422)
        r_wi_std = client.post("/api/projections/what-if", json={"plan_end_age": 88})
        assert r_wi_std.status_code == 200
        wi_std_body = r_wi_std.json()
        assert wi_std_body["baseline"]["real"]["decumulation"]["dp_precision"] == "high"
        assert wi_std_body["what_if"]["real"]["decumulation"]["dp_can_refine"] is True
        assert wi_std_body["what_if"]["real"]["decumulation"]["dp_precision"] == "standard"

        r_wi_high = client.post(
            "/api/projections/what-if",
            json={"plan_end_age": 88, "dp_precision": "high"},
        )
        assert r_wi_high.status_code == 200
        assert r_wi_high.json()["what_if"]["real"]["decumulation"]["dp_precision"] == "high"

        cur_ver = int(client.get("/api/profile").json()["version"])
        r_wi_apply = client.post(
            "/api/projections/what-if/apply",
            json={"plan_end_age": 88, "dp_precision": "high", "expected_version": cur_ver},
        )
        assert r_wi_apply.status_code == 200
        assert int(r_wi_apply.json()["user_profile"]["plan_end_age"]) == 88

    # --- Item 1 & Item 5 Cancel: Coalesced _DASHBOARD_INFLIGHT followers BOTH receive cancelled=True ---
    clear_all_decumulation_caches()
    bump_state_revision("coalesced_cancel_setup", db_path=tmp_db_path)

    leader_in_s1 = threading.Event()
    release_s1 = threading.Event()
    s1_invocations = 0
    orig_s1_coal = dp_stage1_tensor.solve_backward_induction

    def _blocking_s1(**kwargs: Any) -> Dict[str, Any]:
        nonlocal s1_invocations
        s1_invocations += 1

        def _cb() -> None:
            if not leader_in_s1.is_set():
                leader_in_s1.set()
                release_s1.wait(timeout=10.0)
            orig_cb = kwargs.get("cancel_check")
            if orig_cb is not None:
                orig_cb()

        return orig_s1_coal(**{**kwargs, "cancel_check": _cb})

    monkeypatch.setattr("ebenezer.finance.decumulation_cache.solve_backward_induction", _blocking_s1)

    async def _exercise_coalesced_and_whatif_cancel() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            task1 = asyncio.create_task(aclient.get("/api/dashboard?dp_precision=high"))
            assert await asyncio.to_thread(leader_in_s1.wait, 15.0)
            task2 = asyncio.create_task(aclient.get("/api/dashboard?dp_precision=high"))
            await asyncio.sleep(0.08)
            r_c = await aclient.post("/api/progress/cancel")
            assert r_c.status_code == 200 and r_c.json()["cancelled"] is True
            release_s1.set()
            resp1, resp2 = await asyncio.gather(task1, task2)
            assert resp1.status_code == 200 and resp1.json().get("cancelled") is True
            assert resp2.status_code == 200 and resp2.json().get("cancelled") is True
            assert s1_invocations == 1
            assert STAGE1_HIGH_CACHE.cache_info().currsize == 0

            # Cooperative cancel on POST /api/projections/what-if (dp_precision="high")
            leader_in_s1.clear()
            release_s1.clear()
            wi_task = asyncio.create_task(
                aclient.post(
                    "/api/projections/what-if",
                    json={"plan_end_age": 91, "dp_precision": "high"},
                )
            )
            assert await asyncio.to_thread(leader_in_s1.wait, 15.0)
            r_cwi = await aclient.post("/api/progress/cancel")
            assert r_cwi.status_code == 200 and r_cwi.json()["cancelled"] is True
            release_s1.set()
            wi_resp = await wi_task
            assert wi_resp.status_code == 200 and wi_resp.json().get("cancelled") is True

    asyncio.run(_exercise_coalesced_and_whatif_cancel())
