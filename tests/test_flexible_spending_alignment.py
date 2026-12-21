"""
Alignment, Exact Formula Parity, Zero-Volatility Cone Agreement, and Boundary Suite
for Flexible Spending Guardrails across Bellman DP, Naive Withdrawal, and Stochastic Engines.
"""
from ebenezer.finance.date_utils import eastern_today

from typing import Any, Dict, List

import numpy as np
import pytest

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    CALC_MAX_CHANGE_CAP,
    CALC_MAX_SWR_ADJUSTMENT,
    CALC_MAX_WITHDRAWAL_FLOOR,
    DecumulationKeys,
    InvalidInputError,
)
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_cache import cached_retirement_solve
from ebenezer.finance.decumulation_models import TaxPlanningProfile
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_common import (
    build_deterministic_guardrail_swr_schedule,
    compute_guardrail_target_spend,
    compute_next_guardrail_swr,
    normalize_spending_policy,
    resolve_guardrail_year_spend,
)
from ebenezer.finance.dp_stage1_tensor import solve_backward_induction
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    simulate_single_path_decumulation,
    simulate_stochastic_decumulation_cone,
)
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_SINGLE,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)


def _utc_year() -> int:
    return eastern_today().year


def _retired_single_profile(**overrides: Any) -> Dict[str, Any]:
    cur_yr = _utc_year()
    K = DecumulationKeys
    prof: Dict[str, Any] = {
        K.PERSON_1_NAME: "Jordan",
        K.AGE: 60,
        K.BIRTH_YEAR: cur_yr - 60,
        K.HAS_PARTNER: False,
        K.FILING_STATUS: FILING_STATUS_SINGLE,
        K.HOUSEHOLD_SIZE: 1,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 4.4,
        K.RETIREMENT_AGE: 60,
        K.PLAN_END_AGE: 88,
        K.IS_RETIRED: True,
        K.SS_ANNUAL_FRA: 30_000.0,
        K.SS_CLAIM_AGE: 67,
        K.PENSION_ANNUAL: 0.0,
        K.PENSION_START_AGE: 65,
        K.PENSION_END_AGE: 88,
        K.ACA_BENCHMARK_PREMIUM: 8_400.0,
        K.PRIOR_2YR_MAGI: 85_000.0,
        K.PRIOR_1YR_MAGI: 85_000.0,
        K.INFLATION_RATE: 0.025,
        K.SPENDING_POLICY: K.SPENDING_POLICY_DYNAMIC,
        K.SWR_ADJUSTMENT: CALC_DEFAULT_SWR_ADJUSTMENT,
        K.CHANGE_CAP_UPPER: CALC_DEFAULT_CHANGE_CAP_UPPER,
        K.CHANGE_CAP_LOWER: CALC_DEFAULT_CHANGE_CAP_LOWER,
        K.WITHDRAWAL_FLOOR: CALC_DEFAULT_WITHDRAWAL_FLOOR,
    }
    prof.update(overrides)
    return prof


def _two_million_buckets() -> Dict[str, Any]:
    K = DecumulationKeys
    return {
        K.TRAD_BAL: 1_200_000.0,
        K.PERSON_1_TRAD_BAL: 1_200_000.0,
        K.PERSON_2_TRAD_BAL: 0.0,
        K.ROTH_BAL: 400_000.0,
        K.TAXABLE_BAL: 350_000.0,
        K.CASH_BAL: 50_000.0,
        K.TAXABLE_BASIS_TOTAL: 280_000.0,
        "liquid_net_worth": 2_000_000.0,
        K.OVERALL_ALLOCATION: {
            K.STOCK_PCT: 60.0,
            K.BOND_PCT: 30.0,
            K.CASH_PCT: 10.0,
        },
    }


def _independent_guardrail_spend_from_rows(
    rows: List[Any],
    initial_total_balance: float,
    base_spend: float,
    real_return: float,
    swr_adjustment: float,
    change_cap_upper: float,
    change_cap_lower: float,
    withdrawal_floor: float,
    sched_by_age: Dict[int, float] | None = None,
) -> List[float]:
    """Independent reference implementation of the annual Guyton-Klinger guardrail formula."""
    adj_factor = max(0.0, swr_adjustment / 100.0)
    cap_up = change_cap_upper / 100.0
    cap_down = change_cap_lower / 100.0
    floor_dollars = base_spend * (withdrawal_floor / 100.0) if withdrawal_floor > 0.0 else 0.0
    current_swr = (base_spend / initial_total_balance) if initial_total_balance > 0.0 else 0.0
    year_target = base_spend

    expected: List[float] = []
    for idx, r in enumerate(rows):
        sched = (sched_by_age or {}).get(r.age, base_spend)
        if idx > 0 and adj_factor > 0.0 and initial_total_balance > 0.0:
            proposed = current_swr * (1.0 + real_return * adj_factor)
            current_swr = max(
                current_swr * (1.0 - cap_down),
                min(proposed, current_swr * (1.0 + cap_up)),
            )
            prev_end_total = rows[idx - 1].total_bal
            year_target = (
                max(prev_end_total * current_swr, floor_dollars)
                if prev_end_total > 0.0
                else floor_dollars
            )
        if sched >= base_spend or base_spend <= 0.0:
            expected.append(year_target + (sched - base_spend))
        else:
            expected.append(year_target * (sched / base_spend))
    return expected


# ==============================================================================
# 0. Shared Guardrail Helpers (`dp_common.py`) Unit & Validation Tests
# ==============================================================================


def test_dp_common_guardrail_helpers_and_validation() -> None:
    assert normalize_spending_policy("fixed") == DecumulationKeys.SPENDING_POLICY_FIXED
    assert normalize_spending_policy("  FIXED ") == DecumulationKeys.SPENDING_POLICY_FIXED
    assert normalize_spending_policy("dynamic") == DecumulationKeys.SPENDING_POLICY_DYNAMIC
    assert normalize_spending_policy("Guardrails") == DecumulationKeys.SPENDING_POLICY_DYNAMIC
    assert normalize_spending_policy("dynamic_guardrails") == DecumulationKeys.SPENDING_POLICY_DYNAMIC

    for bad_pol in ("", "   ", "unknown_mode", "fixed_real", "constant_real", None, True):
        with pytest.raises(InvalidInputError):
            normalize_spending_policy(bad_pol)  # type: ignore[arg-type]

    # Positive return within cap vs clamped at upper/lower caps
    assert compute_next_guardrail_swr(0.04, 0.06, 50.0, 5.0, 2.5) == pytest.approx(0.04 * 1.03)
    assert compute_next_guardrail_swr(0.04, 0.20, 50.0, 5.0, 2.5) == pytest.approx(0.04 * 1.05)
    assert compute_next_guardrail_swr(0.04, -0.20, 50.0, 5.0, 2.5) == pytest.approx(0.04 * 0.975)
    assert compute_next_guardrail_swr(0.04, 0.15, 0.0, 5.0, 2.5) == pytest.approx(0.04)

    # Scalar and 3D tensor target spend + CapEx resolution
    grid_w = np.array([[[0.0, 1_500_000.0], [2_200_000.0, 3_000_000.0]]], dtype=np.float64)
    dyn_grid = compute_guardrail_target_spend(grid_w, 0.04, 72_000.0)
    np.testing.assert_allclose(
        dyn_grid,
        np.array([[[72_000.0, 72_000.0], [88_000.0, 120_000.0]]], dtype=np.float64),
    )

    # Additive spike when scheduled_spend >= base_target_spend
    spiked = resolve_guardrail_year_spend(dyn_grid, 80_000.0, 110_000.0)
    np.testing.assert_allclose(spiked, dyn_grid + 30_000.0)

    # Proportional scaling when scheduled_spend < base_target_spend
    scaled = resolve_guardrail_year_spend(dyn_grid, 80_000.0, 60_000.0)
    np.testing.assert_allclose(scaled, dyn_grid * 0.75)

    # Deterministic schedule with mapping returns
    sched_map = build_deterministic_guardrail_swr_schedule(
        retirement_age=60,
        final_age=63,
        initial_total_balance=2_000_000.0,
        base_target_spend=80_000.0,
        real_return={60: 0.06, 61: -0.10, 62: 0.04},
        swr_adjustment=50.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=90.0,
    )
    assert sched_map[60] == pytest.approx(0.04)
    assert sched_map[61] == pytest.approx(0.04 * 1.03)
    assert sched_map[62] == pytest.approx(0.04 * 1.03 * 0.975)

    with pytest.raises(InvalidInputError):
        compute_guardrail_target_spend(-1.0, 0.04, 72_000.0)
    with pytest.raises(InvalidInputError):
        solve_backward_induction(
            retirement_age=60,
            final_age=65,
            target_spend=60_000.0,
            real_return=0.05,
            ss_benefit=24_000.0,
            ss_start_age=67,
            household_size=1,
            state="CO",
            filing_status=FILING_STATUS_SINGLE,
            market_premium=6_000.0,
            spouse_age_diff=0,
            cash_percent_cash=0.4,
            spending_policy="dynamic",
            swr_adjustment=50.0,
            initial_total_balance=None,
        )


# ==============================================================================
# 1. Fixed Policy Bit-for-Bit Invariance Across All Guardrail Values
# ==============================================================================


def test_fixed_spending_policy_is_bit_identical_regardless_of_guardrail_params() -> None:
    cur_yr = _utc_year()
    buckets = _two_million_buckets()

    res_fixed_default = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(
            spending_policy="fixed",
            swr_adjustment=0.0,
            change_cap_upper=0.0,
            change_cap_lower=0.0,
            withdrawal_floor=0.0,
        ),
        buckets=buckets,
        base_annual_spend=80_000.0,
        capex_schedule=[],
        real_return=0.065,
        volatility=0.12,
        enable_roth_conversions=True,
        mc_runs=40,
        current_year=cur_yr,
    )
    res_fixed_extreme = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(
            spending_policy="fixed",
            swr_adjustment=CALC_MAX_SWR_ADJUSTMENT,
            change_cap_upper=CALC_MAX_CHANGE_CAP,
            change_cap_lower=CALC_MAX_CHANGE_CAP,
            withdrawal_floor=CALC_MAX_WITHDRAWAL_FLOOR,
        ),
        buckets=buckets,
        base_annual_spend=80_000.0,
        capex_schedule=[],
        real_return=0.065,
        volatility=0.12,
        enable_roth_conversions=True,
        mc_runs=40,
        current_year=cur_yr,
    )

    assert res_fixed_default.trajectory_rows == res_fixed_extreme.trajectory_rows
    assert res_fixed_default.naive_trajectory_rows == res_fixed_extreme.naive_trajectory_rows
    assert res_fixed_default.retirement_wealth_cone == res_fixed_extreme.retirement_wealth_cone
    assert res_fixed_default.summary == res_fixed_extreme.summary
    assert all(r.target_spend == pytest.approx(80_000.0) for r in res_fixed_default.trajectory_rows)


# ==============================================================================
# 2. Dynamic Spending (`real_return > base_swr`): Formula Parity & Cone Alignment
# ==============================================================================


def test_dynamic_guardrails_positive_return_tracks_formula_and_wealth_cone() -> None:
    cur_yr = _utc_year()
    buckets = _two_million_buckets()
    base_spend = 80_000.0
    real_return = 0.065

    res_fixed = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(spending_policy="fixed"),
        buckets=buckets,
        base_annual_spend=base_spend,
        capex_schedule=[],
        real_return=real_return,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=120,
        current_year=cur_yr,
    )
    res_dyn = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(
            spending_policy="dynamic",
            swr_adjustment=50.0,
            change_cap_upper=5.0,
            change_cap_lower=2.5,
            withdrawal_floor=90.0,
        ),
        buckets=buckets,
        base_annual_spend=base_spend,
        capex_schedule=[],
        real_return=real_return,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=120,
        current_year=cur_yr,
    )

    opt_rows = res_dyn.trajectory_rows
    naive_rows = res_dyn.naive_trajectory_rows
    cone = res_dyn.retirement_wealth_cone

    # Year 0 starts at $80k; Years k >= 1 step upward dynamically above $80k
    assert opt_rows[0].target_spend == pytest.approx(base_spend, abs=0.01)
    assert naive_rows[0].target_spend == pytest.approx(base_spend, abs=0.01)
    assert all(r.target_spend > base_spend for r in opt_rows[1:])
    assert all(r.target_spend > base_spend for r in naive_rows[1:])
    assert opt_rows[-1].target_spend > 140_000.0

    # Exact formula parity on both Optimal and Naive trajectories
    exp_opt_spend = _independent_guardrail_spend_from_rows(
        rows=opt_rows,
        initial_total_balance=2_000_000.0,
        base_spend=base_spend,
        real_return=real_return,
        swr_adjustment=50.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=90.0,
    )
    exp_naive_spend = _independent_guardrail_spend_from_rows(
        rows=naive_rows,
        initial_total_balance=2_000_000.0,
        base_spend=base_spend,
        real_return=real_return,
        swr_adjustment=50.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=90.0,
    )
    for r_o, exp_o in zip(opt_rows, exp_opt_spend):
        assert r_o.target_spend == pytest.approx(exp_o, abs=0.02)
    for r_n, exp_n in zip(naive_rows, exp_naive_spend):
        assert r_n.target_spend == pytest.approx(exp_n, abs=0.02)

    # Optimal trajectory stays cleanly inside [P10, P90] of the dynamic Ebenezer Money
    # (whereas unaligned fixed-spend terminal wealth diverges far above dynamic P50)
    assert res_fixed.trajectory_rows[-1].total_bal > res_dyn.trajectory_rows[-1].total_bal * 1.4
    for idx, r_o in enumerate(opt_rows):
        cone_idx = idx + 1
        assert cone.p10[cone_idx] <= r_o.total_bal <= cone.p90[cone_idx], (
            f"Age {r_o.age}: opt total_bal {r_o.total_bal:,.2f} outside "
            f"[{cone.p10[cone_idx]:,.2f}, {cone.p90[cone_idx]:,.2f}]"
        )

    # Lifetime after-tax utility domination & non-negative optimization_alpha
    rvf = float(roth_inheritance_value_factor(real_return, DEFAULT_LEGACY_TAX_RATE, years=10))
    opt_term_at = float(
        terminal_after_tax_value(
            opt_rows[-1].trad_bal,
            opt_rows[-1].roth_bal,
            opt_rows[-1].taxable_bal,
            DEFAULT_LEGACY_TAX_RATE,
            rvf,
        )
    )
    naive_term_at = float(
        terminal_after_tax_value(
            naive_rows[-1].trad_bal,
            naive_rows[-1].roth_bal,
            naive_rows[-1].taxable_bal,
            DEFAULT_LEGACY_TAX_RATE,
            rvf,
        )
    )
    opt_lifetime_util = opt_term_at + sum(max(0.0, r.target_spend - r.shortfall) for r in opt_rows)
    naive_lifetime_util = naive_term_at + sum(
        max(0.0, r.target_spend - r.shortfall) for r in naive_rows
    )
    assert opt_lifetime_util >= naive_lifetime_util - 1.0
    assert res_dyn.summary.optimization_alpha >= 0.0

    # UI payload (`simulate_retirement_decumulation`) real & nominal consistency
    ui_payload = simulate_retirement_decumulation(
        profile=_retired_single_profile(spending_policy="dynamic"),
        buckets=buckets,
        base_annual_spend=base_spend,
        capex_schedule=[],
        real_return=real_return,
        volatility=0.11,
        mc_runs=60,
    )
    assert ui_payload[DecumulationKeys.SUMMARY][DecumulationKeys.OPTIMIZATION_ALPHA] >= 0.0
    assert ui_payload["nominal_summary"][DecumulationKeys.OPTIMIZATION_ALPHA] >= 0.0
    assert ui_payload[DecumulationKeys.TRAJECTORY][-1][DecumulationKeys.TARGET_SPEND] > 140_000.0
    base_yr = int(ui_payload[DecumulationKeys.TRAJECTORY][0][DecumulationKeys.YEAR])
    last_yr = int(ui_payload[DecumulationKeys.TRAJECTORY][-1][DecumulationKeys.YEAR])
    inf_fac = (1.0 + 0.025) ** (last_yr - base_yr)
    assert ui_payload["nominal_trajectory"][-1][DecumulationKeys.TARGET_SPEND] == pytest.approx(
        ui_payload[DecumulationKeys.TRAJECTORY][-1][DecumulationKeys.TARGET_SPEND] * inf_fac,
        abs=1.0,
    )


# ==============================================================================
# 3. Low / Negative Return (`real_return = -0.02`): Step-Down Cap & Floor
# ==============================================================================


def test_dynamic_guardrails_negative_return_respects_lower_cap_and_floor() -> None:
    cur_yr = _utc_year()
    buckets = _two_million_buckets()
    base_spend = 80_000.0
    floor_pct = 90.0
    floor_dollars = 72_000.0

    # Include a $25,000 one-time CapEx purchase at age 66 (offset 6)
    capex_sched = [{"age": 66, "year": cur_yr + 6, "capex_outflow": 25_000.0}]

    res_neg = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(
            spending_policy="dynamic",
            swr_adjustment=50.0,
            change_cap_upper=5.0,
            change_cap_lower=2.5,
            withdrawal_floor=floor_pct,
        ),
        buckets=buckets,
        base_annual_spend=base_spend,
        capex_schedule=capex_sched,
        real_return=-0.02,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=50,
        current_year=cur_yr,
    )

    sched_map = {66: base_spend + 25_000.0}
    exp_spend = _independent_guardrail_spend_from_rows(
        rows=res_neg.trajectory_rows,
        initial_total_balance=2_000_000.0,
        base_spend=base_spend,
        real_return=-0.02,
        swr_adjustment=50.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=floor_pct,
        sched_by_age=sched_map,
    )
    for row, exp_s in zip(res_neg.trajectory_rows, exp_spend):
        assert row.target_spend == pytest.approx(exp_s, abs=0.02)
        if row.age == 66:
            assert row.target_spend >= floor_dollars + 25_000.0 - 0.02
        else:
            assert row.target_spend >= floor_dollars - 0.02

    # Verify annual SWR step-down never exceeds change_cap_lower (2.5%/yr) under a -8% return
    swr_sched = build_deterministic_guardrail_swr_schedule(
        retirement_age=60,
        final_age=70,
        initial_total_balance=2_000_000.0,
        base_target_spend=80_000.0,
        real_return=-0.08,
        swr_adjustment=100.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=50.0,
    )
    for age in range(61, 70):
        assert swr_sched[age] == pytest.approx(swr_sched[age - 1] * (1.0 - 0.025), rel=1e-12)


# ==============================================================================
# 4. Zero-Volatility Parity Check (`volatility = 0.0` and `0.0001`)
# ==============================================================================


def test_zero_volatility_parity_between_bellman_dp_naive_and_stochastic_cone() -> None:
    cur_yr = _utc_year()
    trad_0, roth_0, cash_0 = 1_100_000.0, 350_000.0, 250_000.0
    basis_pct = 75.0
    base_spend = 72_000.0
    ret_age, final_age = 60, 82
    real_return = 0.055
    inf_rate = 0.025
    b_sh, c_sh = 0.30, 0.10
    bond_r, cash_r = 0.015, 0.005
    tax_yield = b_sh * (bond_r + inf_rate) + c_sh * (cash_r + inf_rate)

    guardrail_kw = dict(
        spending_policy="dynamic",
        swr_adjustment=75.0,
        change_cap_upper=6.0,
        change_cap_lower=3.0,
        withdrawal_floor=85.0,
    )

    naive_rows = simulate_naive_bridge_withdrawal(
        trad_bal=trad_0,
        roth_bal=roth_0,
        cash_bal=cash_0,
        target_spend=base_spend,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=real_return,
        filing_status=FILING_STATUS_SINGLE,
        state="CO",
        household_size=1,
        market_premium=7_200.0,
        cash_percent_cash=b_sh + c_sh,
        taxable_interest_yield_rate=tax_yield,
        avoid_medicaid=True,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        state_tax_rate=4.4,
        current_year=cur_yr,
        taxable_basis_pct=basis_pct,
        inflation_rate=inf_rate,
        **guardrail_kw,
    )
    dp_zero_conv = run_tube_solve_withdrawal(
        trad_bal=trad_0,
        roth_bal=roth_0,
        cash_bal=cash_0,
        target_spend=base_spend,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=real_return,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=7_200.0,
        do_conversions=False,
        cash_percent_cash=b_sh + c_sh,
        taxable_interest_yield_rate=tax_yield,
        avoid_medicaid_for_non_seniors=True,
        state_tax_rate=4.4,
        current_year=cur_yr,
        taxable_basis_pct=basis_pct,
        inflation_rate=inf_rate,
        **guardrail_kw,
    )

    alloc = AccountAllocation(stocks=0.60, bonds=b_sh, cash=c_sh).normalized()
    stocks_r = (real_return - b_sh * bond_r - c_sh * cash_r) / 0.60
    zero_vol_rets = np.tile(
        np.array([[stocks_r, bond_r, cash_r]], dtype=float), (final_age - ret_age, 1)
    )
    mc_zero_conv = simulate_single_path_decumulation(
        trad_bal_0=trad_0,
        roth_bal_0=roth_0,
        taxable_bal_0=cash_0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=zero_vol_rets,
        planned_conversions={},
        target_spend=base_spend,
        retirement_age=ret_age,
        final_age=final_age,
        ss_benefit=28_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=final_age,
        filing_status=FILING_STATUS_SINGLE,
        state="CO",
        state_tax_rate=4.4,
        market_premium=7_200.0,
        avoid_medicaid=True,
        bond_yield_rate=bond_r,
        cash_yield_rate=cash_r,
        initial_taxable_basis_pct=basis_pct / 100.0,
        household_size=1,
        inflation_rate=inf_rate,
        swr_adjustment=75.0,
        change_cap_upper=6.0,
        change_cap_lower=3.0,
        withdrawal_floor=85.0,
        current_year=cur_yr,
    )

    # 3-way zero-vol parity on No-Conversions trajectory to $0.01
    for r_n, r_d, r_m in zip(naive_rows, dp_zero_conv, mc_zero_conv.trajectory):
        assert r_n.target_spend == pytest.approx(r_m.target_spend, abs=0.01)
        assert r_d.target_spend == pytest.approx(r_m.target_spend, abs=0.01)
        assert r_n.total_bal == pytest.approx(r_m.total_bal, abs=0.01)
        assert r_d.total_bal == pytest.approx(r_m.total_bal, abs=0.01)

    # Optimal Bellman DP replay parity vs zero-volatility Stochastic Cone P50
    dp_opt = run_tube_solve_withdrawal(
        trad_bal=trad_0,
        roth_bal=roth_0,
        cash_bal=cash_0,
        target_spend=base_spend,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=real_return,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=7_200.0,
        do_conversions=True,
        cash_percent_cash=b_sh + c_sh,
        taxable_interest_yield_rate=tax_yield,
        avoid_medicaid_for_non_seniors=True,
        state_tax_rate=4.4,
        current_year=cur_yr,
        taxable_basis_pct=basis_pct,
        inflation_rate=inf_rate,
        **guardrail_kw,
    )
    planned_convs = {r.age: r.actual_conversion for r in dp_opt if r.actual_conversion > 0.0}
    planned_trad_w = {
        r.age: float(r.w_trad + r.paid_trad)
        for r in dp_opt
        if r.age < 60 and r.actual_conversion <= 1e-6 and (r.w_trad + r.paid_trad) > 0.0
    }
    mc_opt_replay = simulate_single_path_decumulation(
        trad_bal_0=trad_0,
        roth_bal_0=roth_0,
        taxable_bal_0=cash_0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=zero_vol_rets,
        planned_conversions=planned_convs,
        planned_trad_withdrawals=planned_trad_w,
        target_spend=base_spend,
        retirement_age=ret_age,
        final_age=final_age,
        ss_benefit=28_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=final_age,
        filing_status=FILING_STATUS_SINGLE,
        state="CO",
        state_tax_rate=4.4,
        market_premium=7_200.0,
        avoid_medicaid=True,
        bond_yield_rate=bond_r,
        cash_yield_rate=cash_r,
        initial_taxable_basis_pct=basis_pct / 100.0,
        household_size=1,
        inflation_rate=inf_rate,
        swr_adjustment=75.0,
        change_cap_upper=6.0,
        change_cap_lower=3.0,
        withdrawal_floor=85.0,
        current_year=cur_yr,
    )
    for r_opt, r_rep in zip(dp_opt, mc_opt_replay.trajectory):
        assert r_rep.target_spend == pytest.approx(r_opt.target_spend, abs=0.01)
        assert r_rep.total_bal == pytest.approx(r_opt.total_bal, abs=0.01)

    cone_zero_vol = simulate_stochastic_decumulation_cone(
        trad_bal=trad_0,
        roth_bal=roth_0,
        cash_bal=cash_0,
        taxable_basis_pct=basis_pct,
        base_spend=base_spend,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=real_return,
        volatility=0.0,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        per_person_market_premium=7_200.0,
        state_tax_rate=4.4,
        stocks_share=0.60,
        bonds_share=b_sh,
        cash_share=c_sh,
        planned_conversions=planned_convs,
        planned_trad_withdrawals=planned_trad_w,
        runs=20,
        start_year=cur_yr,
        inflation_rate=inf_rate,
        bond_real_return=bond_r,
        bond_volatility=0.0,
        cash_real_return=cash_r,
        cash_volatility=0.0,
        **guardrail_kw,
    )
    # Note: `generate_correlated_sleeve_returns` adds 1e-12 Cholesky diagonal regularization (~1e-6 sigma)
    for idx, r_opt in enumerate(dp_opt):
        assert cone_zero_vol.p50[idx + 1] == pytest.approx(r_opt.total_bal, abs=5.0)
        assert cone_zero_vol.spending_p50 is not None
        assert cone_zero_vol.spending_p50[idx] == pytest.approx(r_opt.actual_spend, abs=2.0)

    # Near-zero volatility (`0.0001`) through `simulate_lifecycle_trajectories`
    near_zero_res = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(**guardrail_kw),
        buckets=_two_million_buckets(),
        base_annual_spend=80_000.0,
        capex_schedule=[],
        real_return=0.06,
        volatility=0.0001,
        enable_roth_conversions=True,
        mc_runs=40,
        current_year=cur_yr,
    )
    for idx, r_lc in enumerate(near_zero_res.trajectory_rows):
        p50_bal = near_zero_res.retirement_wealth_cone.p50[idx + 1]
        assert p50_bal == pytest.approx(r_lc.total_bal, rel=0.005, abs=250.0)


# ==============================================================================
# 5. Edge Cases & Cache Key Differentiation
# ==============================================================================


def test_edge_cases_zero_balance_and_zero_adjustment() -> None:
    cur_yr = _utc_year()
    K = DecumulationKeys

    # 5a. $0 initial portfolio balance with Social Security under dynamic policy
    zero_buckets = {
        K.TRAD_BAL: 0.0,
        K.PERSON_1_TRAD_BAL: 0.0,
        K.PERSON_2_TRAD_BAL: 0.0,
        K.ROTH_BAL: 0.0,
        K.TAXABLE_BAL: 0.0,
        K.CASH_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: 0.0,
    }
    res_zero_bal = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(age=67, retirement_age=67, spending_policy="dynamic"),
        buckets=zero_buckets,
        base_annual_spend=24_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.12,
        mc_runs=20,
        current_year=cur_yr,
    )
    assert len(res_zero_bal.trajectory_rows) == 88 - 67 + 1
    assert all(r.target_spend == pytest.approx(24_000.0) for r in res_zero_bal.trajectory_rows)

    # 5b. swr_adjustment = 0.0 under dynamic policy matches fixed policy
    buckets = _two_million_buckets()
    res_dyn_zero_adj = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(
            plan_end_age=78, spending_policy="dynamic", swr_adjustment=0.0
        ),
        buckets=buckets,
        base_annual_spend=80_000.0,
        capex_schedule=[],
        real_return=0.065,
        volatility=0.12,
        mc_runs=30,
        current_year=cur_yr,
    )
    res_fixed_ref = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(
            plan_end_age=78, spending_policy="fixed", swr_adjustment=0.0
        ),
        buckets=buckets,
        base_annual_spend=80_000.0,
        capex_schedule=[],
        real_return=0.065,
        volatility=0.12,
        mc_runs=30,
        current_year=cur_yr,
    )
    assert res_dyn_zero_adj.trajectory_rows == res_fixed_ref.trajectory_rows
    assert res_dyn_zero_adj.naive_trajectory_rows == res_fixed_ref.naive_trajectory_rows


def test_edge_case_hundred_percent_withdrawal_floor_ratchet() -> None:
    cur_yr = _utc_year()
    buckets = _two_million_buckets()

    # 5c. withdrawal_floor = 100.0 prevents downward cuts below baseline while allowing upside
    res_floor_100_down = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(
            plan_end_age=78,
            spending_policy="dynamic",
            swr_adjustment=80.0,
            withdrawal_floor=100.0,
        ),
        buckets=buckets,
        base_annual_spend=80_000.0,
        capex_schedule=[],
        real_return=-0.03,
        volatility=0.10,
        mc_runs=30,
        current_year=cur_yr,
    )
    assert all(
        r.target_spend == pytest.approx(80_000.0) for r in res_floor_100_down.trajectory_rows
    )

    res_floor_100_up = simulate_lifecycle_trajectories(
        profile=_retired_single_profile(
            plan_end_age=78,
            spending_policy="dynamic",
            swr_adjustment=80.0,
            withdrawal_floor=100.0,
        ),
        buckets=buckets,
        base_annual_spend=80_000.0,
        capex_schedule=[],
        real_return=0.07,
        volatility=0.10,
        mc_runs=30,
        current_year=cur_yr,
    )
    assert all(r.target_spend > 80_000.0 for r in res_floor_100_up.trajectory_rows[1:])


def test_edge_case_mixed_age_mfj_couple_with_lumpy_capex_and_survivor_horizon() -> None:
    cur_yr = _utc_year()
    K = DecumulationKeys

    # 5d. Two-person mixed-age MFJ couple with staggered ages, survivor horizon, and lumpy CapEx
    mfj_profile = {
        K.PERSON_1_NAME: "Alex",
        K.PERSON_2_NAME: "Taylor",
        K.AGE: 63,
        K.SPOUSE_AGE: 58,
        K.BIRTH_YEAR: cur_yr - 63,
        K.SPOUSE_BIRTH_YEAR: cur_yr - 58,
        K.HAS_PARTNER: True,
        K.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
        K.HOUSEHOLD_SIZE: 2,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 4.4,
        K.RETIREMENT_AGE: 63,
        K.SPOUSE_RETIREMENT_AGE: 58,
        K.PLAN_END_AGE: 86,
        K.SPOUSE_PLAN_END_AGE: 88,
        K.IS_RETIRED: True,
        K.SPOUSE_IS_RETIRED: True,
        K.SS_ANNUAL_FRA: 34_000.0,
        K.SS_CLAIM_AGE: 67,
        K.SPOUSE_SS_ANNUAL_FRA: 26_000.0,
        K.SPOUSE_SS_CLAIM_AGE: 67,
        K.PENSION_ANNUAL: 12_000.0,
        K.PENSION_START_AGE: 65,
        K.PENSION_END_AGE: 86,
        K.SPOUSE_PENSION_ANNUAL: 0.0,
        K.ACA_BENCHMARK_PREMIUM: 14_400.0,
        K.PRIOR_2YR_MAGI: 110_000.0,
        K.PRIOR_1YR_MAGI: 110_000.0,
        K.INFLATION_RATE: 0.025,
        K.SPENDING_POLICY: K.SPENDING_POLICY_DYNAMIC,
        K.SWR_ADJUSTMENT: 60.0,
        K.CHANGE_CAP_UPPER: 5.0,
        K.CHANGE_CAP_LOWER: 2.5,
        K.WITHDRAWAL_FLOOR: 85.0,
    }
    mfj_buckets = {
        K.TRAD_BAL: 1_500_000.0,
        K.PERSON_1_TRAD_BAL: 950_000.0,
        K.PERSON_2_TRAD_BAL: 550_000.0,
        K.ROTH_BAL: 350_000.0,
        K.TAXABLE_BAL: 400_000.0,
        K.CASH_BAL: 50_000.0,
        K.TAXABLE_BASIS_TOTAL: 300_000.0,
        K.OVERALL_ALLOCATION: {K.STOCK_PCT: 60.0, K.BOND_PCT: 30.0, K.CASH_PCT: 10.0},
    }
    mfj_capex = [
        {"age": 65, "year": cur_yr + 2, "capex_outflow": 45_000.0},
        {
            "age": 70,
            "year": cur_yr + 7,
            "windfall_inflow": 180_000.0,
            "ongoing_spend_delta": -15_000.0,
        },
    ]
    res_mfj = simulate_lifecycle_trajectories(
        profile=mfj_profile,
        buckets=mfj_buckets,
        base_annual_spend=92_000.0,
        capex_schedule=mfj_capex,
        real_return=0.06,
        volatility=0.12,
        enable_roth_conversions=True,
        mc_runs=50,
        current_year=cur_yr,
    )
    mfj_tax_profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=7_200.0,
        avoid_medicaid=True,
        spouse_age_diff=-5,
        younger_spouse_trad_share=550_000.0 / 1_500_000.0,
        birth_year=cur_yr - 63,
        spouse_birth_year=cur_yr - 58,
        inflation_rate=0.025,
        primary_end_age=86,
        spouse_end_age=88,
    )
    verify_trajectory_invariants(res_mfj.trajectory_rows, mfj_tax_profile)
    verify_trajectory_invariants(res_mfj.naive_trajectory_rows, mfj_tax_profile)
    assert res_mfj.summary.optimization_alpha >= 0.0

    sched_mfj = {65: 92_000.0 + 45_000.0, 70: 92_000.0 - 15_000.0}
    exp_mfj_spend = _independent_guardrail_spend_from_rows(
        rows=res_mfj.trajectory_rows,
        initial_total_balance=2_300_000.0,
        base_spend=92_000.0,
        real_return=0.06,
        swr_adjustment=60.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=85.0,
        sched_by_age=sched_mfj,
    )
    for row, exp_s in zip(res_mfj.trajectory_rows, exp_mfj_spend):
        assert row.target_spend == pytest.approx(exp_s, abs=0.05)


def test_cached_retirement_solve_lru_key_differentiates_policy_and_guardrail_params() -> None:
    cur_yr = _utc_year()
    cached_retirement_solve.cache_clear()
    base_kw: Dict[str, Any] = dict(
        trad_bal=400_000.0,
        roth_bal=150_000.0,
        cash_bal=100_000.0,
        taxable_basis_pct=80.0,
        base_spend=32_000.0,
        retirement_age=65,
        final_age=72,
        real_return=0.05,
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
        state_tax_rate=4.4,
        current_year=cur_yr,
        do_conversions=False,
        prior_2yr_magi=40_000.0,
        cash_percent_cash=0.40,
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        legacy_tax_rate=DEFAULT_LEGACY_TAX_RATE,
        spending_policy="dynamic",
        swr_adjustment=50.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=90.0,
    )

    cached_retirement_solve(**base_kw)
    assert (cached_retirement_solve.cache_info().misses, cached_retirement_solve.cache_info().hits) == (1, 0)

    cached_retirement_solve(**base_kw)
    assert (cached_retirement_solve.cache_info().misses, cached_retirement_solve.cache_info().hits) == (1, 1)

    for expected_misses, (k, v) in enumerate(
        [
            ("spending_policy", "fixed"),
            ("swr_adjustment", 120.0),
            ("change_cap_upper", 15.0),
            ("change_cap_lower", 10.0),
            ("withdrawal_floor", 75.0),
        ],
        start=2,
    ):
        cached_retirement_solve(**{**base_kw, k: v})
        info = cached_retirement_solve.cache_info()
        assert (info.misses, info.hits) == (expected_misses, 1)


def test_dynamic_guardrails_preserves_roth_conversion_alpha_without_false_adopt_naive() -> None:
    """
    Verifies a two-person early-retiree household (ages 61 & 56, ~$700k Traditional + ~$1.7M
    Taxable/Roth, $145k spend, $50k + $32k SS at 67, dynamic 90% floor) executes substantial
    Roth conversions and achieves >$100k positive after-tax alpha without false `adopt_naive` overwrite.
    """
    cur_yr = _utc_year()
    K = DecumulationKeys
    profile: Dict[str, Any] = {
        K.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
        K.HAS_PARTNER: True,
        K.HOUSEHOLD_SIZE: 2,
        K.PERSON_1_NAME: "Partner 1",
        K.PERSON_2_NAME: "Partner 2",
        K.AGE: 61,
        K.BIRTH_YEAR: cur_yr - 61,
        K.RETIREMENT_AGE: 61,
        K.IS_RETIRED: True,
        K.SPOUSE_AGE: 56,
        K.SPOUSE_BIRTH_YEAR: cur_yr - 56,
        K.SPOUSE_RETIREMENT_AGE: 56,
        K.SPOUSE_IS_RETIRED: True,
        K.PLAN_END_AGE: 94,
        K.SPOUSE_PLAN_END_AGE: 94,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 4.4,
        K.ACA_BENCHMARK_PREMIUM: 18_000.0,
        K.PRIOR_2YR_MAGI: 130_000.0,
        K.PRIOR_1YR_MAGI: 130_000.0,
        K.SS_ANNUAL_FRA: 50_000.0,
        K.SS_CLAIM_AGE: 67,
        K.SPOUSE_SS_ANNUAL_FRA: 32_000.0,
        K.SPOUSE_SS_CLAIM_AGE: 67,
        K.SPENDING_POLICY: "dynamic",
        K.SWR_ADJUSTMENT: 100.0,
        K.CHANGE_CAP_UPPER: 5.0,
        K.CHANGE_CAP_LOWER: 2.5,
        K.WITHDRAWAL_FLOOR: 90.0,
        K.INFLATION_RATE: 0.025,
        K.LEGACY_TAX_RATE: 0.24,
        K.DO_CONVERSIONS: True,
        K.ENABLE_SEPP: False,
    }
    buckets: Dict[str, Any] = {
        K.TRAD_BAL: 700_000.0,
        K.PERSON_1_TRAD_BAL: 500_000.0,
        K.PERSON_2_TRAD_BAL: 200_000.0,
        K.YOUNGER_SPOUSE_TRAD_SHARE: 200_000.0 / 700_000.0,
        K.ROTH_BAL: 500_000.0,
        K.TAXABLE_BAL: 1_200_000.0,
        K.CASH_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: 950_000.0,
        K.OVERALL_ALLOCATION: {
            K.STOCK_PCT: 25.0,
            K.BOND_PCT: 50.0,
            K.CASH_PCT: 25.0,
        },
    }

    res_uniform = simulate_lifecycle_trajectories(
        profile={**profile, "asset_location_mode": "uniform"},
        buckets=buckets,
        base_annual_spend=145_000.0,
        capex_schedule=[],
        real_return=0.0312,
        volatility=0.068,
        enable_roth_conversions=True,
        mc_runs=60,
        current_year=cur_yr,
    )
    assert res_uniform.summary.total_roth_conversions > 100_000.0
    assert res_uniform.summary.optimization_alpha > 100_000.0

    res = simulate_lifecycle_trajectories(
        profile=profile,
        buckets=buckets,
        base_annual_spend=145_000.0,
        capex_schedule=[],
        real_return=0.0312,
        volatility=0.068,
        enable_roth_conversions=True,
        mc_runs=60,
        current_year=cur_yr,
    )

    assert res.summary.total_roth_conversions > 100_000.0
    assert res.summary.optimization_alpha > 15_000.0
    assert res.naive_retirement_wealth_cone is not None
    assert res.retirement_wealth_cone.after_tax_p50 is not None
    assert res.naive_retirement_wealth_cone.after_tax_p50 is not None
    assert len(res.retirement_wealth_cone.after_tax_p50) == len(res.retirement_wealth_cone.p50)
    assert (
        res.retirement_wealth_cone.after_tax_p50[-1]
        > res.naive_retirement_wealth_cone.after_tax_p50[-1]
    )


def test_correlated_sleeve_return_rebalancing_calibration_and_zero_vol_parity() -> None:
    """
    Verifies antithetic lognormal `generate_correlated_sleeve_returns` + `simulate_stochastic_decumulation_cone`
    eliminate phantom Erb-Harvey rebalancing drift across multi-sleeve allocations (`25/75` and `60/40`)
    so zero-spend median terminal wealth matches `(1 + real_return)^T` within 1%, with $0.01 zero-vol parity.
    """
    cur_yr = _utc_year()
    # Pre-65 35-year window (`30 -> 65`) isolates pure multi-sleeve rebalancing without age-65+ Medicare Part B/D deductions
    ret_age = 30
    final_age = 65
    horizon = final_age - ret_age
    init_roth = 1_000_000.0

    for stocks_sh, bonds_sh, cash_sh, target_r, target_vol in (
        (0.25, 0.50, 0.25, 0.0312, 0.068),
        (0.60, 0.40, 0.00, 0.0520, 0.112),
    ):
        cone = simulate_stochastic_decumulation_cone(
            trad_bal=0.0,
            roth_bal=init_roth,
            cash_bal=0.0,
            taxable_basis_pct=100.0,
            base_spend=0.0,
            retirement_age=ret_age,
            final_age=final_age,
            real_return=target_r,
            volatility=target_vol,
            ss_benefit=0.0,
            ss_benefit_start_age=70,
            household_size=1,
            state="TX",
            filing_status=FILING_STATUS_SINGLE,
            per_person_market_premium=0.0,
            state_tax_rate=0.0,
            stocks_share=stocks_sh,
            bonds_share=bonds_sh,
            cash_share=cash_sh,
            runs=2000,
            start_year=cur_yr,
            birth_year=cur_yr - ret_age,
            seed=42,
        )
        expected_terminal = init_roth * ((1.0 + target_r) ** horizon)
        assert cone.median_terminal_wealth == pytest.approx(expected_terminal, rel=0.01)

    # Exact $0.01 zero-volatility parity (zero 1e-12 Cholesky diagonal noise)
    cone_zero_vol = simulate_stochastic_decumulation_cone(
        trad_bal=0.0,
        roth_bal=init_roth,
        cash_bal=0.0,
        taxable_basis_pct=100.0,
        base_spend=0.0,
        retirement_age=ret_age,
        final_age=final_age,
        real_return=0.035,
        volatility=0.0,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        per_person_market_premium=0.0,
        state_tax_rate=0.0,
        stocks_share=0.25,
        bonds_share=0.50,
        cash_share=0.25,
        bond_volatility=0.0,
        cash_volatility=0.0,
        runs=20,
        start_year=cur_yr,
        birth_year=cur_yr - ret_age,
        seed=42,
    )
    expected_zero_vol_terminal = round(init_roth * ((1.0 + 0.035) ** horizon), 2)
    assert cone_zero_vol.median_terminal_wealth == pytest.approx(
        expected_zero_vol_terminal, abs=0.01
    )
    assert cone_zero_vol.p10[-1] == pytest.approx(expected_zero_vol_terminal, abs=0.01)
    assert cone_zero_vol.p90[-1] == pytest.approx(expected_zero_vol_terminal, abs=0.01)

