"""
Differential Parity, Independent Oracle Fuzzing, Schedule Equivalence & Monotonicity Suite.

Verifies the unified single-source-of-truth decumulation architecture across:
  1. 3-Way Zero-Volatility Path Parity (`run_tube_solve_withdrawal(do_conversions=False)`,
     `simulate_naive_bridge_withdrawal`, `simulate_single_path_decumulation(volatility=0)`).
  2. Bellman DP Optimal Replay Parity (`run_tube_solve_withdrawal(do_conversions=True)`
     replayed through `simulate_single_path_decumulation(volatility=0)`).
  3. 220-Household Seeded Property Fuzzing against `verify_trajectory_invariants`,
     Stage-1 Tensor vs. Scalar `execute_annual_decumulation_step` Differential Checks,
     Adversarial Solvency/Insolvency/MFS/Dynamic-Yield Edge Cases, and Multi-Stage
     `simulate_lifecycle_trajectories` Seam Auditing.
  4. Schedule Equivalence (`$0.00` drift) and Economic Monotonicity Laws.
"""
from ebenezer.finance.date_utils import eastern_today

from dataclasses import dataclass, replace
from typing import Dict, List, Optional
import numpy as np
import pytest

from ebenezer.config import DecumulationKeys
from ebenezer.finance.decumulation_models import (
    AccountState,
    AnnualTrajectoryRow,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step,
    execute_depleted_year_step,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import (
    map_target_magi_to_planned_conversion,
    run_tube_solve_withdrawal,
)
from ebenezer.finance.dp_stage1_tensor import (
    generate_backward_magi_candidates,
    solve_backward_induction,
)
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    simulate_single_path_decumulation,
    simulate_stochastic_decumulation_cone,
)
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE,
    FILING_STATUS_HEAD_OF_HOUSEHOLD,
    FILING_STATUS_MARRIED_FILING_JOINTLY,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
    calculate_fpl,
    calculate_sepp_schedule,
    get_irmaa_tier_cost,
    get_rmd_factor,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)
from ebenezer.finance.working_accumulation_step import execute_pre_retirement_working_step


@dataclass(frozen=True)
class ZeroVolParityScenario:
    trad_bal: float
    roth_bal: float
    cash_bal: float
    target_spend: float
    retirement_age: int
    final_age: int
    real_return: float
    ss_benefit: float
    ss_start_age: int
    spouse_ss_benefit: float
    spouse_ss_start_age: int
    filing_status: str
    household_size: int
    state: str
    state_tax_rate: float
    market_premium: float
    cash_percent_cash: float
    taxable_basis_pct: float
    inflation_rate: float
    enable_sepp: bool
    spouse_age_diff: int
    younger_spouse_trad_share: float
    avoid_medicaid: bool
    age_spend_schedule: Optional[Dict[int, float]] = None
    age_nontaxable_inflow_schedule: Optional[Dict[int, float]] = None
    age_supplemental_income_schedule: Optional[Dict[int, float]] = None


@dataclass(frozen=True)
class ReplayParityScenario:
    trad_bal: float
    roth_bal: float
    cash_bal: float
    target_spend: float
    retirement_age: int
    final_age: int
    real_return: float
    ss_benefit: float
    ss_start_age: int
    spouse_ss_benefit: float
    spouse_ss_start_age: int
    filing_status: str
    household_size: int
    state: str
    state_tax_rate: float
    market_premium: float
    cash_percent_cash: float
    taxable_basis_pct: float
    inflation_rate: float
    enable_sepp: bool
    spouse_age_diff: int
    younger_spouse_trad_share: float
    optimization_goal: str
    legacy_tax_rate: float


def _assert_rows_match_within_cent(
    rows_a: List[AnnualTrajectoryRow],
    rows_b: List[AnnualTrajectoryRow],
    label_a: str,
    label_b: str,
    tol: float = 0.01,
) -> None:
    """Asserts year-by-year numerical parity across balances, basis, taxes, and healthcare."""
    assert len(rows_a) == len(rows_b), (
        f"Trajectory length mismatch ({label_a}={len(rows_a)} vs {label_b}={len(rows_b)})"
    )
    checked_attrs = (
        "trad_bal",
        "trad_primary_bal",
        "trad_younger_bal",
        "roth_bal",
        "taxable_bal",
        "taxable_basis",
        "total_bal",
        "actual_spend",
        "shortfall",
        "forced_rmd",
        "actual_conversion",
        "total_trad_withdrawal",
        "total_roth_withdrawal",
        "total_taxable_withdrawal",
        "realized_ltcg",
        "magi",
        "agi",
        "fed_tax",
        "state_tax",
        "penalty",
        "health_cost",
        "aca_subsidy",
        "irmaa_cost",
        "total_tax",
        "total_friction",
    )
    for r_a, r_b in zip(rows_a, rows_b):
        assert r_a.age == r_b.age
        assert r_a.depleted is r_b.depleted
        for attr in checked_attrs:
            val_a = getattr(r_a, attr)
            val_b = getattr(r_b, attr)
            assert val_a == pytest.approx(val_b, abs=tol), (
                f"[Age {r_a.age} | {attr}] {label_a}={val_a:.6f} != {label_b}={val_b:.6f}"
            )


# ==============================================================================
# 1. 3-Way Zero-Volatility Path Parity (`$0.01` tolerance)
# ==============================================================================


@pytest.mark.parametrize(
    "scenario_id,cfg",
    [
        (
            "single_aca_bridge_50_70",
            ZeroVolParityScenario(
                trad_bal=650_000.0,
                roth_bal=140_000.0,
                cash_bal=120_000.0,
                target_spend=46_000.0,
                retirement_age=50,
                final_age=70,
                real_return=0.04,
                ss_benefit=28_000.0,
                ss_start_age=67,
                spouse_ss_benefit=0.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_SINGLE,
                household_size=1,
                state="CO",
                state_tax_rate=4.4,
                market_premium=8_400.0,
                cash_percent_cash=0.40,
                taxable_basis_pct=65.0,
                inflation_rate=0.0,
                enable_sepp=False,
                spouse_age_diff=0,
                younger_spouse_trad_share=0.0,
                avoid_medicaid=True,
            ),
        ),
        (
            "mfj_mixed_age_67_60",
            ZeroVolParityScenario(
                trad_bal=1_100_000.0,
                roth_bal=250_000.0,
                cash_bal=180_000.0,
                target_spend=78_000.0,
                retirement_age=67,
                final_age=82,
                real_return=0.045,
                ss_benefit=36_000.0,
                ss_start_age=67,
                spouse_ss_benefit=22_000.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
                household_size=2,
                state="CO",
                state_tax_rate=4.4,
                market_premium=9_000.0,
                cash_percent_cash=0.35,
                taxable_basis_pct=70.0,
                inflation_rate=0.025,
                enable_sepp=False,
                spouse_age_diff=-7,
                younger_spouse_trad_share=0.40,
                avoid_medicaid=True,
            ),
        ),
        (
            "sepp_early_retire_52_62",
            ZeroVolParityScenario(
                trad_bal=900_000.0,
                roth_bal=60_000.0,
                cash_bal=80_000.0,
                target_spend=48_000.0,
                retirement_age=52,
                final_age=62,
                real_return=0.04,
                ss_benefit=0.0,
                ss_start_age=67,
                spouse_ss_benefit=0.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_SINGLE,
                household_size=1,
                state="CO",
                state_tax_rate=0.0,
                market_premium=8_000.0,
                cash_percent_cash=0.50,
                taxable_basis_pct=80.0,
                inflation_rate=0.02,
                enable_sepp=True,
                spouse_age_diff=0,
                younger_spouse_trad_share=0.0,
                avoid_medicaid=True,
            ),
        ),
        (
            "positive_inflation_rmd_72_85",
            ZeroVolParityScenario(
                trad_bal=1_400_000.0,
                roth_bal=300_000.0,
                cash_bal=220_000.0,
                target_spend=85_000.0,
                retirement_age=72,
                final_age=85,
                real_return=0.038,
                ss_benefit=38_000.0,
                ss_start_age=70,
                spouse_ss_benefit=24_000.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
                household_size=2,
                state="CO",
                state_tax_rate=4.0,
                market_premium=0.0,
                cash_percent_cash=0.40,
                taxable_basis_pct=55.0,
                inflation_rate=0.03,
                enable_sepp=False,
                spouse_age_diff=-2,
                younger_spouse_trad_share=0.25,
                avoid_medicaid=True,
            ),
        ),
        (
            "lumpy_capex_and_windfalls_58_75",
            ZeroVolParityScenario(
                trad_bal=800_000.0,
                roth_bal=180_000.0,
                cash_bal=160_000.0,
                target_spend=55_000.0,
                retirement_age=58,
                final_age=75,
                real_return=0.042,
                ss_benefit=30_000.0,
                ss_start_age=67,
                spouse_ss_benefit=0.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_SINGLE,
                household_size=1,
                state="TX",
                state_tax_rate=0.0,
                market_premium=9_200.0,
                cash_percent_cash=0.25,
                taxable_basis_pct=60.0,
                inflation_rate=0.025,
                enable_sepp=False,
                spouse_age_diff=0,
                younger_spouse_trad_share=0.0,
                avoid_medicaid=True,
                age_spend_schedule={60: 95_000.0, 66: 72_000.0},
                age_nontaxable_inflow_schedule={63: 150_000.0},
                age_supplemental_income_schedule={58: 18_000.0, 59: 18_000.0},
            ),
        ),
    ],
)
def test_three_way_zero_volatility_path_parity(scenario_id: str, cfg: ZeroVolParityScenario) -> None:
    """
    Verifies that `run_tube_solve_withdrawal(do_conversions=False)`,
    `simulate_naive_bridge_withdrawal`, and `simulate_single_path_decumulation(volatility=0)`
    produce identical year-by-year balances, basis, taxes, and healthcare costs within `$0.01`.
    """
    n_years = cfg.final_age - cfg.retirement_age
    r_val = cfg.real_return

    dp_zero_rows = run_tube_solve_withdrawal(
        trad_bal=cfg.trad_bal,
        roth_bal=cfg.roth_bal,
        cash_bal=cfg.cash_bal,
        target_spend=cfg.target_spend,
        retirement_age=cfg.retirement_age,
        final_age=cfg.final_age,
        real_return=r_val,
        ss_benefit=cfg.ss_benefit,
        ss_benefit_start_age=cfg.ss_start_age,
        spouse_ss_benefit=cfg.spouse_ss_benefit,
        spouse_ss_start_age=cfg.spouse_ss_start_age,
        household_size=cfg.household_size,
        state=cfg.state,
        filing_status=cfg.filing_status,
        market_premium=cfg.market_premium,
        spouse_age_diff=cfg.spouse_age_diff,
        do_conversions=False,
        cash_percent_cash=cfg.cash_percent_cash,
        avoid_medicaid_for_non_seniors=cfg.avoid_medicaid,
        younger_spouse_trad_share=cfg.younger_spouse_trad_share,
        enable_sepp=cfg.enable_sepp,
        state_tax_rate=cfg.state_tax_rate,
        taxable_basis_pct=cfg.taxable_basis_pct,
        inflation_rate=cfg.inflation_rate,
        age_spend_schedule=cfg.age_spend_schedule,
        age_nontaxable_inflow_schedule=cfg.age_nontaxable_inflow_schedule,
        age_supplemental_income_schedule=cfg.age_supplemental_income_schedule,
        current_year=2026,
        silent=True,
    )

    naive_rows = simulate_naive_bridge_withdrawal(
        trad_bal=cfg.trad_bal,
        roth_bal=cfg.roth_bal,
        cash_bal=cfg.cash_bal,
        target_spend=cfg.target_spend,
        retirement_age=cfg.retirement_age,
        final_age=cfg.final_age,
        real_return=r_val,
        ss_benefit=cfg.ss_benefit,
        ss_benefit_start_age=cfg.ss_start_age,
        spouse_ss_benefit=cfg.spouse_ss_benefit,
        spouse_ss_start_age=cfg.spouse_ss_start_age,
        household_size=cfg.household_size,
        state=cfg.state,
        filing_status=cfg.filing_status,
        market_premium=cfg.market_premium,
        cash_percent_cash=cfg.cash_percent_cash,
        avoid_medicaid=cfg.avoid_medicaid,
        spouse_age_diff=cfg.spouse_age_diff,
        younger_spouse_trad_share=cfg.younger_spouse_trad_share,
        enable_sepp=cfg.enable_sepp,
        state_tax_rate=cfg.state_tax_rate,
        taxable_basis_pct=cfg.taxable_basis_pct,
        inflation_rate=cfg.inflation_rate,
        age_spend_schedule=cfg.age_spend_schedule,
        age_nontaxable_inflow_schedule=cfg.age_nontaxable_inflow_schedule,
        age_supplemental_income_schedule=cfg.age_supplemental_income_schedule,
        current_year=2026,
    )

    sleeve_returns = np.full((n_years, 3), r_val, dtype=float)
    full_eq = AccountAllocation(stocks=1.0, bonds=0.0, cash=0.0)
    tax_alloc = AccountAllocation(
        stocks=1.0 - cfg.cash_percent_cash,
        bonds=cfg.cash_percent_cash,
        cash=0.0,
    )
    stoch_res = simulate_single_path_decumulation(
        trad_bal_0=cfg.trad_bal,
        roth_bal_0=cfg.roth_bal,
        taxable_bal_0=cfg.cash_bal,
        trad_alloc=full_eq,
        roth_alloc=full_eq,
        taxable_alloc=tax_alloc,
        sleeve_returns=sleeve_returns,
        planned_conversions={},
        target_spend=cfg.target_spend,
        retirement_age=cfg.retirement_age,
        final_age=cfg.final_age,
        ss_benefit=cfg.ss_benefit,
        ss_start_age=cfg.ss_start_age,
        spouse_ss_benefit=cfg.spouse_ss_benefit,
        spouse_ss_start_age=cfg.spouse_ss_start_age,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=95,
        filing_status=cfg.filing_status,
        state=cfg.state,
        state_tax_rate=cfg.state_tax_rate,
        market_premium=cfg.market_premium,
        avoid_medicaid=cfg.avoid_medicaid,
        bond_yield_rate=r_val,
        cash_yield_rate=r_val,
        initial_taxable_basis_pct=cfg.taxable_basis_pct / 100.0,
        household_size=cfg.household_size,
        inflation_rate=cfg.inflation_rate,
        enable_sepp=cfg.enable_sepp,
        spouse_age_diff=cfg.spouse_age_diff,
        younger_spouse_trad_share=cfg.younger_spouse_trad_share,
        age_spend_schedule=cfg.age_spend_schedule,
        age_nontaxable_inflow_schedule=cfg.age_nontaxable_inflow_schedule,
        age_supplemental_income_schedule=cfg.age_supplemental_income_schedule,
        current_year=2026,
    )

    _assert_rows_match_within_cent(
        dp_zero_rows, naive_rows, f"{scenario_id}:dp_zero", f"{scenario_id}:naive"
    )
    _assert_rows_match_within_cent(
        naive_rows, stoch_res.trajectory, f"{scenario_id}:naive", f"{scenario_id}:stochastic"
    )


# ==============================================================================
# 2. Bellman DP Optimal Replay Parity (`$0.01` tolerance)
# ==============================================================================


@pytest.mark.parametrize(
    "scenario_id,cfg",
    [
        (
            "roth_conversion_mfj_60_88",
            ReplayParityScenario(
                trad_bal=1_600_000.0,
                roth_bal=220_000.0,
                cash_bal=150_000.0,
                target_spend=82_000.0,
                retirement_age=60,
                final_age=88,
                real_return=0.045,
                ss_benefit=36_000.0,
                ss_start_age=67,
                spouse_ss_benefit=20_000.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
                household_size=2,
                state="CO",
                state_tax_rate=4.4,
                market_premium=11_000.0,
                cash_percent_cash=0.30,
                taxable_basis_pct=70.0,
                inflation_rate=0.025,
                enable_sepp=False,
                spouse_age_diff=-2,
                younger_spouse_trad_share=0.30,
                optimization_goal="heirs",
                legacy_tax_rate=0.20,
            ),
        ),
        (
            "roth_bequest_single_62_86",
            ReplayParityScenario(
                trad_bal=1_800_000.0,
                roth_bal=300_000.0,
                cash_bal=200_000.0,
                target_spend=75_000.0,
                retirement_age=62,
                final_age=86,
                real_return=0.042,
                ss_benefit=40_000.0,
                ss_start_age=70,
                spouse_ss_benefit=0.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_SINGLE,
                household_size=1,
                state="CO",
                state_tax_rate=4.4,
                market_premium=9_500.0,
                cash_percent_cash=0.25,
                taxable_basis_pct=65.0,
                inflation_rate=0.025,
                enable_sepp=False,
                spouse_age_diff=0,
                younger_spouse_trad_share=0.0,
                optimization_goal="roth_bequest",
                legacy_tax_rate=0.28,
            ),
        ),
        (
            "pre60_bridge_rationing_54_66",
            ReplayParityScenario(
                trad_bal=950_000.0,
                roth_bal=120_000.0,
                cash_bal=140_000.0,
                target_spend=52_000.0,
                retirement_age=54,
                final_age=66,
                real_return=0.04,
                ss_benefit=28_000.0,
                ss_start_age=67,
                spouse_ss_benefit=0.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_SINGLE,
                household_size=1,
                state="CO",
                state_tax_rate=0.0,
                market_premium=8_500.0,
                cash_percent_cash=0.40,
                taxable_basis_pct=75.0,
                inflation_rate=0.02,
                enable_sepp=False,
                spouse_age_diff=0,
                younger_spouse_trad_share=0.0,
                optimization_goal="heirs",
                legacy_tax_rate=0.20,
            ),
        ),
        (
            "pre60_sepp_rationing_46_62",
            ReplayParityScenario(
                trad_bal=1_200_000.0,
                roth_bal=100_000.0,
                cash_bal=180_000.0,
                target_spend=56_000.0,
                retirement_age=46,
                final_age=62,
                real_return=0.04,
                ss_benefit=0.0,
                ss_start_age=67,
                spouse_ss_benefit=0.0,
                spouse_ss_start_age=67,
                filing_status=FILING_STATUS_SINGLE,
                household_size=1,
                state="CO",
                state_tax_rate=0.0,
                market_premium=8_200.0,
                cash_percent_cash=0.50,
                taxable_basis_pct=70.0,
                inflation_rate=0.025,
                enable_sepp=True,
                spouse_age_diff=0,
                younger_spouse_trad_share=0.0,
                optimization_goal="heirs",
                legacy_tax_rate=0.20,
            ),
        ),
    ],
)
def test_bellman_dp_optimal_replay_parity(scenario_id: str, cfg: ReplayParityScenario) -> None:
    """
    Verifies that replaying `planned_conversions` (and pre-60 `planned_trad_withdrawals`)
    from `run_tube_solve_withdrawal(do_conversions=True)` through
    `simulate_single_path_decumulation(volatility=0)` reproduces every year's balances,
    taxes, IRMAA surcharges, and terminal wealth within `$0.01`.
    """
    n_years = cfg.final_age - cfg.retirement_age
    r_val = cfg.real_return

    dp_rows = run_tube_solve_withdrawal(
        trad_bal=cfg.trad_bal,
        roth_bal=cfg.roth_bal,
        cash_bal=cfg.cash_bal,
        target_spend=cfg.target_spend,
        retirement_age=cfg.retirement_age,
        final_age=cfg.final_age,
        real_return=r_val,
        ss_benefit=cfg.ss_benefit,
        ss_benefit_start_age=cfg.ss_start_age,
        spouse_ss_benefit=cfg.spouse_ss_benefit,
        spouse_ss_start_age=cfg.spouse_ss_start_age,
        household_size=cfg.household_size,
        state=cfg.state,
        filing_status=cfg.filing_status,
        market_premium=cfg.market_premium,
        spouse_age_diff=cfg.spouse_age_diff,
        do_conversions=True,
        cash_percent_cash=cfg.cash_percent_cash,
        avoid_medicaid_for_non_seniors=True,
        optimization_goal=cfg.optimization_goal,
        legacy_tax_rate=cfg.legacy_tax_rate,
        younger_spouse_trad_share=cfg.younger_spouse_trad_share,
        enable_sepp=cfg.enable_sepp,
        state_tax_rate=cfg.state_tax_rate,
        taxable_basis_pct=cfg.taxable_basis_pct,
        inflation_rate=cfg.inflation_rate,
        current_year=2026,
        silent=True,
    )

    planned_conversions = {int(r.age): float(r.actual_conversion) for r in dp_rows}
    planned_trad_withdrawals = {
        int(r.age): float(r.w_trad + r.paid_trad)
        for r in dp_rows
        if (
            (
                r.age < 60
                and (r.spouse_age is None or r.spouse_age < 60)
                and r.actual_conversion <= 1e-6
                and (r.w_trad + r.paid_trad) > 0.0
            )
            or (r.preserve_taxable_for_stepup and r.w_trad > r.forced_rmd + 1e-6)
        )
    }
    preserve_stepup_schedule = {
        int(r.age): True for r in dp_rows if r.preserve_taxable_for_stepup
    }

    sleeve_returns = np.full((n_years, 3), r_val, dtype=float)
    full_eq = AccountAllocation(stocks=1.0, bonds=0.0, cash=0.0)
    tax_alloc = AccountAllocation(
        stocks=1.0 - cfg.cash_percent_cash,
        bonds=cfg.cash_percent_cash,
        cash=0.0,
    )
    replay = simulate_single_path_decumulation(
        trad_bal_0=cfg.trad_bal,
        roth_bal_0=cfg.roth_bal,
        taxable_bal_0=cfg.cash_bal,
        trad_alloc=full_eq,
        roth_alloc=full_eq,
        taxable_alloc=tax_alloc,
        sleeve_returns=sleeve_returns,
        planned_conversions=planned_conversions,
        planned_trad_withdrawals=planned_trad_withdrawals,
        target_spend=cfg.target_spend,
        retirement_age=cfg.retirement_age,
        final_age=cfg.final_age,
        ss_benefit=cfg.ss_benefit,
        ss_start_age=cfg.ss_start_age,
        spouse_ss_benefit=cfg.spouse_ss_benefit,
        spouse_ss_start_age=cfg.spouse_ss_start_age,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=95,
        filing_status=cfg.filing_status,
        state=cfg.state,
        state_tax_rate=cfg.state_tax_rate,
        market_premium=cfg.market_premium,
        avoid_medicaid=True,
        bond_yield_rate=r_val,
        cash_yield_rate=r_val,
        initial_taxable_basis_pct=cfg.taxable_basis_pct / 100.0,
        household_size=cfg.household_size,
        inflation_rate=cfg.inflation_rate,
        enable_sepp=cfg.enable_sepp,
        spouse_age_diff=cfg.spouse_age_diff,
        younger_spouse_trad_share=cfg.younger_spouse_trad_share,
        current_year=2026,
        preserve_stepup_schedule=preserve_stepup_schedule,
    )

    _assert_rows_match_within_cent(
        dp_rows, replay.trajectory, f"{scenario_id}:dp_opt", f"{scenario_id}:replay"
    )
    assert replay.terminal_wealth == pytest.approx(dp_rows[-1].total_bal, abs=0.01)


# ==============================================================================
# 3. 220-Household Property Fuzzing, Tensor Differential Check & Lifecycle Seam
# ==============================================================================


def test_randomized_220_households_pass_independent_oracle() -> None:
    """
    Generates 220 seeded random household configurations (including 0%–100% basis,
    mixed spouse ages, pensions, windfalls, extreme negative returns, and insolvency)
    and verifies every trajectory passes `verify_trajectory_invariants`.
    """
    rng = np.random.default_rng(20260415)
    filing_statuses = [
        FILING_STATUS_SINGLE,
        FILING_STATUS_MARRIED_FILING_JOINTLY,
        FILING_STATUS_MARRIED_SEP,
        FILING_STATUS_HEAD_OF_HOUSEHOLD,
    ]
    states = ["CO", "TX", "CA", "FL", "NY", "WA"]

    depleted_seen = 0
    solvent_seen = 0

    for idx in range(220):
        fs = filing_statuses[idx % len(filing_statuses)]
        is_mfj = fs == FILING_STATUS_MARRIED_FILING_JOINTLY
        hh_size = int(rng.integers(2, 5)) if is_mfj else int(rng.integers(1, 3))
        state = states[int(rng.integers(0, len(states)))]
        ret_age = int(rng.integers(45, 76))
        horizon = int(rng.integers(5, 25))
        final_age = min(98, ret_age + horizon)

        trad_bal = float(rng.uniform(0.0, 2_200_000.0))
        roth_bal = float(rng.uniform(0.0, 600_000.0))
        cash_bal = float(rng.uniform(0.0, 800_000.0))
        basis_pct = float(rng.choice([0.0, 25.0, 60.0, 85.0, 100.0]))
        cash_pct_cash = float(rng.uniform(0.0, 1.0))
        inf_rate = float(rng.uniform(0.0, 0.08))
        state_tax = float(rng.uniform(0.0, 9.5))
        aca_prem = float(rng.uniform(0.0, 14_000.0))
        avoid_med = bool(rng.integers(0, 2))
        enable_sepp = bool(ret_age < 60 and rng.integers(0, 2))
        spouse_diff = int(rng.integers(-10, 9)) if is_mfj else 0
        younger_share = float(rng.uniform(0.0, 1.0)) if is_mfj else 0.0
        target_spend = float(rng.uniform(25_000.0, 160_000.0))

        profile = TaxPlanningProfile(
            filing_status=fs,
            household_size=hh_size,
            state=state,
            state_tax_rate=state_tax,
            per_person_aca_premium=aca_prem,
            avoid_medicaid=avoid_med,
            spouse_age_diff=spouse_diff,
            younger_spouse_trad_share=younger_share,
            birth_year=2026 - ret_age,
            cash_percent_cash=cash_pct_cash,
            enable_sepp=enable_sepp,
            inflation_rate=inf_rate,
        )
        acct_state = AccountState.from_balances(
            trad_bal=trad_bal,
            roth_bal=roth_bal,
            taxable_bal=cash_bal,
            taxable_basis_pct=basis_pct,
            is_mfj=is_mfj,
            younger_spouse_trad_share=younger_share,
        )
        sepp_lim = (
            float(calculate_sepp_schedule(trad_bal, ret_age)["max_annual_payout"])
            if (enable_sepp and trad_bal > 0.0 and ret_age < 60)
            else 0.0
        )

        ss_primary = float(rng.uniform(0.0, 42_000.0))
        ss_spouse = float(rng.uniform(0.0, 28_000.0)) if is_mfj else 0.0
        pension = float(rng.uniform(0.0, 30_000.0)) if (idx % 3 == 0) else 0.0

        rows: List[AnnualTrajectoryRow] = []
        depleted = False
        lb_magi = target_spend

        for y_off, age in enumerate(range(ret_age, final_age)):
            cal_year = 2026 + y_off
            r_t = float(rng.uniform(-0.35, 0.25))
            r_r = float(rng.uniform(-0.35, 0.25))
            r_c = float(rng.uniform(-0.30, 0.22))
            sp_age = profile.spouse_age_at(age)
            ss_yr = (ss_primary if age >= 67 else 0.0) + (
                ss_spouse if (sp_age is not None and sp_age >= 67) else 0.0
            )
            windfall = float(rng.uniform(10_000.0, 120_000.0)) if (y_off == 2 and idx % 5 == 0) else 0.0
            planned_conv = (
                float(rng.uniform(0.0, 80_000.0))
                if (age >= 60 and not depleted and idx % 2 == 0)
                else 0.0
            )
            yr_spend = target_spend + (25_000.0 if y_off == 1 and idx % 7 == 0 else 0.0)

            year_in = YearCashFlowInputs(
                year=cal_year,
                age=age,
                spouse_age=sp_age,
                target_spend=yr_spend,
                ss_income=ss_yr,
                pension_income=pension if age >= 62 else 0.0,
                supplemental_income=12_000.0 if (y_off == 0 and idx % 4 == 0) else 0.0,
                nontaxable_inflow=windfall,
                planned_conversion=planned_conv,
                r_trad=r_t,
                r_roth=r_r,
                r_taxable=r_c,
                lookback_magi=lb_magi,
                sepp_limit=sepp_lim,
            )

            if depleted:
                acct_state, row = execute_depleted_year_step(year_in, profile)
            else:
                acct_state, row = execute_annual_decumulation_step(acct_state, year_in, profile)
                if row.depleted:
                    depleted = True

            lb_magi = row.agi
            rows.append(row)

        verify_trajectory_invariants(rows, profile)
        if depleted:
            depleted_seen += 1
        else:
            solvent_seen += 1

    assert solvent_seen >= 80
    assert depleted_seen >= 20


@pytest.mark.parametrize(
    "filing_status,hh_size,state,age",
    [
        (FILING_STATUS_SINGLE, 1, "CO", 62),
        (FILING_STATUS_MARRIED_FILING_JOINTLY, 2, "CO", 63),
        (FILING_STATUS_MARRIED_SEP, 1, "TX", 64),
        (FILING_STATUS_HEAD_OF_HOUSEHOLD, 2, "TX", 61),
    ],
)
def test_stage1_tensor_vs_scalar_step_differential_parity(
    filing_status: str, hh_size: int, state: str, age: int
) -> None:
    """
    Differential check verifying that 1-year Stage-1 vectorized tensor evaluation
    (`solve_backward_induction` with `final_age = age + 1`, `legacy_tax_rate = 0.0`,
    `100%` cost basis) agrees closely with maximizing scalar `execute_annual_decumulation_step`
    across `Single`, `MFJ`, `MFS`, and `HOH` in expansion and non-expansion states.
    """
    real_return = 0.04
    target_spend = 55_000.0
    market_premium = 9_000.0
    state_tax_rate = 4.0

    stage1 = solve_backward_induction(
        retirement_age=age,
        final_age=age + 1,
        target_spend=target_spend,
        real_return=real_return,
        ss_benefit=0.0,
        ss_start_age=67,
        household_size=hh_size,
        state=state,
        filing_status=filing_status,
        market_premium=market_premium,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        avoid_medicaid=True,
        legacy_tax_rate=0.0,
        grid_max_trad=2_000_000.0,
        grid_max_roth=1_000_000.0,
        grid_max_cash=1_000_000.0,
        grid_step_trad=200_000.0,
        grid_step_roth=200_000.0,
        grid_step_cash=200_000.0,
        do_conversions=True,
        current_year=2026,
        state_tax_rate=state_tax_rate,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
    )

    v_grid = stage1["value_tables"][age]
    grid_t = stage1["grid_trad"]
    grid_r = stage1["grid_roth"]
    grid_c = stage1["grid_cash"]

    profile = TaxPlanningProfile(
        filing_status=filing_status,
        household_size=hh_size,
        state=state,
        state_tax_rate=state_tax_rate,
        per_person_aca_premium=market_premium,
        avoid_medicaid=True,
        birth_year=2026 - age,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
        legacy_tax_rate=0.0,
        medicaid_margin=1.0,
    )

    # Probe interior solvent grid nodes `(it, ir, ic)`
    probe_indices = [(2, 1, 1), (3, 1, 2), (4, 2, 1), (5, 0, 2)]
    for it, ir, ic in probe_indices:
        t_val = float(grid_t[it])
        r_val = float(grid_r[ir])
        c_val = float(grid_c[ic])
        tensor_val = float(v_grid[it, ir, ic])

        state_node = AccountState.from_balances(
            trad_bal=t_val,
            roth_bal=r_val,
            taxable_bal=c_val,
            taxable_basis_pct=100.0,
            is_mfj=(filing_status == FILING_STATUS_MARRIED_FILING_JOINTLY),
        )
        base_in = YearCashFlowInputs(
            year=2026,
            age=age,
            spouse_age=profile.spouse_age_at(age),
            target_spend=target_spend,
            r_trad=real_return,
            r_roth=real_return,
            r_taxable=real_return,
            lookback_magi=target_spend,
        )
        _, base_row = execute_annual_decumulation_step(state_node, base_in, profile)
        cand_magis = generate_backward_magi_candidates(
            age=age,
            trad_grown=t_val * (1.0 + real_return),
            cash_growth=0.0,
            ss_this_year=0.0,
            supplemental_income=0.0,
            forced_rmd=base_row.forced_rmd,
            target_spend=target_spend,
            filing_status=filing_status,
            household_size=hh_size,
            state=state,
            avoid_medicaid=True,
            spouse_age_diff=0,
            market_premium=market_premium,
        )
        best_scalar = base_row.total_bal
        for m_cand in cand_magis:
            c_plan = map_target_magi_to_planned_conversion(
                m_cand, state_node, base_in, profile, baseline_row=base_row
            )
            if c_plan > 0.0:
                _, cand_row = execute_annual_decumulation_step(
                    state_node,
                    YearCashFlowInputs(
                        year=2026,
                        age=age,
                        spouse_age=profile.spouse_age_at(age),
                        target_spend=target_spend,
                        planned_conversion=c_plan,
                        r_trad=real_return,
                        r_roth=real_return,
                        r_taxable=real_return,
                        lookback_magi=target_spend,
                    ),
                    profile,
                )
                if not cand_row.depleted:
                    best_scalar = max(best_scalar, cand_row.total_bal)

        assert tensor_val == pytest.approx(best_scalar, rel=1e-3, abs=250.0)


def test_stage1_tensor_vs_scalar_randomized_differential_parity() -> None:
    """
    Checks 1-year Stage-1 vectorized tensor evaluation against scalar
    `execute_annual_decumulation_step` across 24 seeded random combinations with
    non-100% cost basis (`15%–90%`), positive `cash_percent_cash`, Social Security,
    positive inflation, SECURE 2.0 RMD ages (`55–78`), and all 4 filing statuses.
    """
    rng = np.random.default_rng(20261115)
    filing_statuses = [
        FILING_STATUS_SINGLE,
        FILING_STATUS_MARRIED_FILING_JOINTLY,
        FILING_STATUS_MARRIED_SEP,
        FILING_STATUS_HEAD_OF_HOUSEHOLD,
    ]
    states = ["CO", "TX", "CA", "FL"]

    for idx in range(24):
        fs = filing_statuses[idx % len(filing_statuses)]
        is_mfj = fs == FILING_STATUS_MARRIED_FILING_JOINTLY
        hh_size = 2 if is_mfj else 1
        state = states[idx % len(states)]
        age = int(rng.integers(55, 79))
        real_return = float(rng.uniform(0.025, 0.06))
        target_spend = float(rng.uniform(40_000.0, 95_000.0))
        ss_benefit = float(rng.choice([0.0, 24_000.0, 42_000.0]))
        cash_pct_cash = float(rng.choice([0.0, 0.25, 0.60, 1.0]))
        basis_pct = float(rng.choice([15.0, 45.0, 75.0, 100.0]))
        inf_rate = float(rng.choice([0.0, 0.025, 0.04]))
        state_tax_rate = float(rng.choice([0.0, 4.4, 7.5]))
        market_premium = float(rng.choice([8_500.0, 12_500.0]))
        spouse_diff = int(rng.choice([-4, 0, 3])) if is_mfj else 0
        do_conv = bool(age >= 60)

        stage1 = solve_backward_induction(
            retirement_age=age,
            final_age=age + 1,
            target_spend=target_spend,
            real_return=real_return,
            ss_benefit=ss_benefit,
            ss_start_age=67,
            household_size=hh_size,
            state=state,
            filing_status=fs,
            market_premium=market_premium,
            spouse_age_diff=spouse_diff,
            cash_percent_cash=cash_pct_cash,
            avoid_medicaid=True,
            legacy_tax_rate=0.0,
            grid_max_trad=1_600_000.0,
            grid_max_roth=800_000.0,
            grid_max_cash=800_000.0,
            grid_step_trad=400_000.0,
            grid_step_roth=400_000.0,
            grid_step_cash=400_000.0,
            do_conversions=do_conv,
            current_year=2026,
            state_tax_rate=state_tax_rate,
            taxable_basis_pct=basis_pct,
            inflation_rate=inf_rate,
        )

        v_grid = stage1["value_tables"][age]
        grid_t = stage1["grid_trad"]
        grid_r = stage1["grid_roth"]
        grid_c = stage1["grid_cash"]

        profile = TaxPlanningProfile(
            filing_status=fs,
            household_size=hh_size,
            state=state,
            state_tax_rate=state_tax_rate,
            per_person_aca_premium=market_premium,
            avoid_medicaid=True,
            spouse_age_diff=spouse_diff,
            birth_year=2026 - age,
            cash_percent_cash=cash_pct_cash,
            inflation_rate=inf_rate,
            legacy_tax_rate=0.0,
            medicaid_margin=1.0,
        )

        t_val = float(grid_t[2])
        r_val = float(grid_r[1])
        c_val = float(grid_c[1])
        tensor_val = float(v_grid[2, 1, 1])

        state_node = AccountState.from_balances(
            trad_bal=t_val,
            roth_bal=r_val,
            taxable_bal=c_val,
            taxable_basis_pct=basis_pct,
            is_mfj=is_mfj,
        )
        ss_yr = ss_benefit if age >= 67 else 0.0
        cash_growth = c_val * real_return * cash_pct_cash
        base_in = YearCashFlowInputs(
            year=2026,
            age=age,
            spouse_age=profile.spouse_age_at(age),
            target_spend=target_spend,
            ss_income=ss_yr,
            r_trad=real_return,
            r_roth=real_return,
            r_taxable=real_return,
            lookback_magi=target_spend,
        )
        _, base_row = execute_annual_decumulation_step(state_node, base_in, profile)
        best_scalar = base_row.total_bal
        if do_conv:
            cand_magis = generate_backward_magi_candidates(
                age=age,
                trad_grown=t_val * (1.0 + real_return),
                cash_growth=cash_growth,
                ss_this_year=ss_yr,
                supplemental_income=0.0,
                forced_rmd=base_row.forced_rmd,
                target_spend=target_spend,
                filing_status=fs,
                household_size=hh_size,
                state=state,
                avoid_medicaid=True,
                spouse_age_diff=spouse_diff,
                market_premium=market_premium,
            )
            for m_cand in cand_magis:
                c_plan = map_target_magi_to_planned_conversion(
                    m_cand, state_node, base_in, profile, baseline_row=base_row
                )
                if c_plan > 0.0:
                    _, cand_row = execute_annual_decumulation_step(
                        state_node,
                        replace(base_in, planned_conversion=c_plan),
                        profile,
                    )
                    if not cand_row.depleted:
                        best_scalar = max(best_scalar, cand_row.total_bal)

        assert tensor_val == pytest.approx(best_scalar, rel=0.02, abs=600.0)


def test_voluntary_conversion_caps_before_inducing_insolvency_and_mc_ruin() -> None:
    """
    Regression guard: when a pre-computed `planned_conversion` exceeds tax-affordable
    liquidity on a solvent portfolio, `execute_annual_decumulation_step` caps the
    voluntary conversion via bisection rather than triggering insolvency or wiping Roth.
    """
    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        birth_year=1961,
    )
    state = AccountState.from_balances(
        trad_bal=190_000.0,
        roth_bal=5_000.0,
        taxable_bal=0.0,
        taxable_basis_pct=100.0,
    )
    year_in = YearCashFlowInputs(
        year=2026,
        age=65,
        target_spend=50_000.0,
        planned_conversion=150_000.0,
    )
    _, row = execute_annual_decumulation_step(state, year_in, profile)
    assert row.depleted is False
    assert row.actual_spend == pytest.approx(50_000.0, abs=0.01)
    assert row.shortfall == pytest.approx(0.0, abs=0.01)
    assert 95_000.0 < row.actual_conversion < 150_000.0
    assert row.roth_bal > 95_000.0
    verify_trajectory_invariants([row], profile)

    # Monte Carlo replay of aggressive DP conversions must never induce false bankruptcies
    dp_rows = run_tube_solve_withdrawal(
        trad_bal=1_150_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=85_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.045,
        ss_benefit=65_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14_000.0,
        do_conversions=True,
        current_year=2026,
        silent=True,
    )
    planned_conv = {int(r.age): float(r.actual_conversion) for r in dp_rows}

    opt_cone = simulate_stochastic_decumulation_cone(
        trad_bal=1_150_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        taxable_basis_pct=100.0,
        base_spend=85_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.045,
        volatility=0.14,
        ss_benefit=65_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        per_person_market_premium=14_000.0,
        stocks_share=0.75,
        bonds_share=0.20,
        cash_share=0.05,
        planned_conversions=planned_conv,
        runs=120,
        start_year=2026,
        seed=42,
    )
    zero_cone = simulate_stochastic_decumulation_cone(
        trad_bal=1_150_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        taxable_basis_pct=100.0,
        base_spend=85_000.0,
        retirement_age=60,
        final_age=90,
        real_return=0.045,
        volatility=0.14,
        ss_benefit=65_000.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        per_person_market_premium=14_000.0,
        stocks_share=0.75,
        bonds_share=0.20,
        cash_share=0.05,
        planned_conversions={},
        runs=120,
        start_year=2026,
        seed=42,
    )
    assert opt_cone.survival_rate_pct >= zero_cone.survival_rate_pct


def test_depleted_year_nontaxable_windfall_conserves_cash_without_double_counting() -> None:
    """
    Regression guard: when a household with `$0` starting portfolio receives a `$30,000`
    `nontaxable_inflow` against `$60,000` `target_spend` (and `$2,434.80` Medicare),
    `actual_spend` equals `$27,565.20` (not double-counted `$57,565.20`) and
    `surplus_deposited_taxable` records `$30,000`.
    """
    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="CO",
        state_tax_rate=0.0,
        birth_year=1961,
    )
    _, row = execute_annual_decumulation_step(
        AccountState.zero(),
        YearCashFlowInputs(
            year=2026,
            age=65,
            target_spend=60_000.0,
            nontaxable_inflow=30_000.0,
        ),
        profile,
    )
    assert row.depleted is True
    assert row.actual_spend == pytest.approx(27_565.20, abs=0.01)
    assert row.shortfall == pytest.approx(32_434.80, abs=0.01)
    assert row.surplus_deposited_taxable == pytest.approx(30_000.0, abs=0.01)
    verify_trajectory_invariants([row], profile)


def test_verifier_rejects_corrupted_depleted_rows_and_partner_trad_split_drift() -> None:
    """
    Verifies `verify_trajectory_invariants` actively enforces roll-forwards, zero
    voluntary conversions, cash conservation on `depleted=True` rows, and two-account
    Traditional split continuity across years.
    """
    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="CO",
        spouse_age_diff=-3,
        younger_spouse_trad_share=0.40,
        birth_year=1961,
    )
    _, dep_row = execute_annual_decumulation_step(
        AccountState.from_balances(
            trad_bal=10_000.0,
            roth_bal=5_000.0,
            taxable_bal=0.0,
            is_mfj=True,
            younger_spouse_trad_share=0.40,
        ),
        YearCashFlowInputs(year=2026, age=65, spouse_age=62, target_spend=80_000.0),
        profile,
    )
    verify_trajectory_invariants([dep_row], profile)

    # 1. Tampered actual_spend on depleted row (with offsetting shortfall) must fail depleted cash conservation
    with pytest.raises(ValueError, match="Depleted cash accounting failure"):
        verify_trajectory_invariants(
            [
                replace(
                    dep_row,
                    actual_spend=dep_row.actual_spend + 10_000.0,
                    shortfall=dep_row.shortfall - 10_000.0,
                )
            ],
            profile,
        )

    # 2. Positive voluntary conversion on depleted row must fail
    with pytest.raises(ValueError, match="Depleted row recorded voluntary conversion"):
        verify_trajectory_invariants(
            [replace(dep_row, actual_conversion=5_000.0)],
            profile,
        )

    # 3. Broken partner Traditional split continuity across years must fail
    s0 = AccountState.from_balances(
        trad_bal=500_000.0,
        roth_bal=100_000.0,
        taxable_bal=100_000.0,
        is_mfj=True,
        younger_spouse_trad_share=0.40,
    )
    s1, r0 = execute_annual_decumulation_step(
        s0, YearCashFlowInputs(year=2026, age=65, spouse_age=62, target_spend=50_000.0), profile
    )
    _, r1 = execute_annual_decumulation_step(
        s1, YearCashFlowInputs(year=2027, age=66, spouse_age=63, target_spend=50_000.0), profile
    )
    verify_trajectory_invariants([r0, r1], profile)

    drifted_r1 = replace(
        r1,
        start_trad_primary_bal=r1.start_trad_primary_bal + 25_000.0,
        start_trad_younger_bal=r1.start_trad_younger_bal - 25_000.0,
    )
    with pytest.raises(ValueError, match="Primary Traditional continuity failure"):
        verify_trajectory_invariants([r0, drifted_r1], profile)


def test_working_step_preserves_partner_trad_splits_under_married_filing_separately() -> None:
    """
    Regression guard: `execute_pre_retirement_working_step` with `has_partner=True`
    and `filing_status=FILING_STATUS_MARRIED_SEP` preserves Partner 1 / Partner 2
    Traditional ownership across both working surplus and CapEx shortfall years.
    """
    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_SEP,
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        per_person_aca_premium=12_000.0,
        birth_year=1974,
    )
    s0 = AccountState(
        trad_primary_bal=300_000.0,
        trad_younger_bal=200_000.0,
        roth_bal=80_000.0,
        taxable_bal=60_000.0,
        taxable_basis=50_000.0,
    )
    s1, row_surplus = execute_pre_retirement_working_step(
        s0,
        year=2026,
        age_1=52,
        age_2=49,
        has_partner=True,
        p1_retired=False,
        p2_retired=False,
        inc_1=140_000.0,
        inc_2=90_000.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=80_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=profile,
    )
    assert s1.trad_younger_bal > 200_000.0
    assert row_surplus.start_trad_primary_bal == pytest.approx(300_000.0)
    assert row_surplus.start_trad_younger_bal == pytest.approx(200_000.0)

    s2, row_shortfall = execute_pre_retirement_working_step(
        s1,
        year=2027,
        age_1=53,
        age_2=50,
        has_partner=True,
        p1_retired=False,
        p2_retired=False,
        inc_1=140_000.0,
        inc_2=90_000.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=80_000.0,
        capex_outflow=240_000.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=profile,
    )
    assert s2.trad_younger_bal > 0.0
    assert s2.trad_primary_bal / s2.trad_bal == pytest.approx(0.60, abs=0.03)
    verify_trajectory_invariants([row_surplus, row_shortfall], profile)


def test_lifecycle_trajectories_derives_cash_percent_cash_from_bucket_allocations() -> None:
    """
    Regression guard: `simulate_lifecycle_trajectories` derives
    `cash_percent_cash` dynamically from `bucket_allocations` / `cash_bal` rather
    than hardcoding `0.30`.
    """
    profile_dict = {
        DecumulationKeys.AGE: 62,
        DecumulationKeys.BIRTH_YEAR: 1964,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.RETIREMENT_AGE: 62,
        DecumulationKeys.PLAN_END_AGE: 75,
        DecumulationKeys.SS_ANNUAL_FRA: 28_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 9_000.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 145_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 145_000.0,
        DecumulationKeys.SPENDING_POLICY: DecumulationKeys.SPENDING_POLICY_FIXED,
    }
    buckets_equity = {
        DecumulationKeys.TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BAL: 600_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 300_000.0,
        DecumulationKeys.BUCKET_ALLOCATIONS: {
            DecumulationKeys.TAXABLE: {
                DecumulationKeys.STOCK_PCT: 100.0,
                DecumulationKeys.BOND_PCT: 0.0,
                DecumulationKeys.CASH_PCT: 0.0,
            },
        },
    }
    buckets_fixed_income = {
        DecumulationKeys.TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BAL: 600_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 300_000.0,
        DecumulationKeys.BUCKET_ALLOCATIONS: {
            DecumulationKeys.TAXABLE: {
                DecumulationKeys.STOCK_PCT: 0.0,
                DecumulationKeys.BOND_PCT: 100.0,
                DecumulationKeys.CASH_PCT: 0.0,
            },
        },
    }

    res_eq = simulate_lifecycle_trajectories(
        profile=profile_dict,
        buckets=buckets_equity,
        base_annual_spend=36_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=20,
        current_year=2026,
    )
    res_fi = simulate_lifecycle_trajectories(
        profile=profile_dict,
        buckets=buckets_fixed_income,
        base_annual_spend=36_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=20,
        current_year=2026,
    )
    assert res_eq.retirement_year_1_row is not None
    assert res_fi.retirement_year_1_row is not None
    # 100% bond taxable sleeve imputes $30,000 ordinary interest into Year-1 MAGI vs $0 on 100% equity
    assert res_fi.retirement_year_1_row.magi > res_eq.retirement_year_1_row.magi + 10_000.0


def test_simulate_lifecycle_trajectories_working_to_retirement_seam() -> None:
    """
    Verifies multi-stage working-to-retirement lifecycle simulation (`TwoPersonPlanningContext`,
    staggered spouse retirement, lumpy CapEx/windfall schedule, DP domination over Naive,
    and both Fixed & Dynamic Stochastic Decumulation Cones) using `DecumulationKeys`.
    """
    profile_dict = {
        DecumulationKeys.AGE: 58,
        DecumulationKeys.SPOUSE_AGE: 54,
        DecumulationKeys.BIRTH_YEAR: 1968,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_MARRIED_FILING_JOINTLY,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.RETIREMENT_AGE: 60,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 62,
        DecumulationKeys.PLAN_END_AGE: 88,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 245_000.0,
        DecumulationKeys.JOINT_PAYCHECK_P1_SHARE_PCT: (150_000.0 / 245_000.0) * 100.0,
        DecumulationKeys.SS_ANNUAL_FRA: 34_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 24_000.0,
        DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 67,
        DecumulationKeys.PENSION_ANNUAL: 12_000.0,
        DecumulationKeys.PENSION_START_AGE: 65,
        DecumulationKeys.PENSION_END_AGE: 88,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 13_000.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 145_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 145_000.0,
        DecumulationKeys.SPENDING_POLICY: DecumulationKeys.SPENDING_POLICY_FIXED,
    }
    buckets_dict = {
        DecumulationKeys.TRAD_BAL: 950_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 600_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 350_000.0,
        DecumulationKeys.ROTH_BAL: 240_000.0,
        DecumulationKeys.TAXABLE_BAL: 210_000.0,
        DecumulationKeys.CASH_BAL: 40_000.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 150_000.0,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 65.0,
            DecumulationKeys.BOND_PCT: 25.0,
            DecumulationKeys.CASH_PCT: 10.0,
        },
    }
    capex_schedule = [
        {DecumulationKeys.AGE: 61, DecumulationKeys.CAPEX_OUTFLOW: 35_000.0, DecumulationKeys.WINDFALL_INFLOW: 0.0},
        {DecumulationKeys.AGE: 68, DecumulationKeys.CAPEX_OUTFLOW: 0.0, DecumulationKeys.WINDFALL_INFLOW: 120_000.0},
    ]

    res_fixed = simulate_lifecycle_trajectories(
        profile=profile_dict,
        buckets=buckets_dict,
        base_annual_spend=78_000.0,
        capex_schedule=capex_schedule,
        real_return=0.045,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=40,
        current_year=2026,
    )

    assert len(res_fixed.trajectory_rows) > 25
    assert res_fixed.retirement_year_1_row is not None
    assert res_fixed.summary.terminal_wealth_optimal >= res_fixed.summary.terminal_wealth_naive - 0.01
    assert 0.0 <= res_fixed.retirement_wealth_cone.survival_rate_pct <= 100.0
    assert res_fixed.retirement_wealth_cone.spending_policy == DecumulationKeys.SPENDING_POLICY_FIXED

    # Dynamic guardrails policy produces non-zero cross-path spending dispersion under positive volatility
    profile_dyn = dict(profile_dict)
    profile_dyn[DecumulationKeys.SPENDING_POLICY] = DecumulationKeys.SPENDING_POLICY_DYNAMIC
    res_dyn = simulate_lifecycle_trajectories(
        profile=profile_dyn,
        buckets=buckets_dict,
        base_annual_spend=78_000.0,
        capex_schedule=capex_schedule,
        real_return=0.045,
        volatility=0.14,
        enable_roth_conversions=True,
        mc_runs=40,
        current_year=2026,
    )
    assert res_dyn.retirement_wealth_cone.spending_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
    assert any(
        hi > lo
        for lo, hi in zip(
            res_dyn.retirement_wealth_cone.spending_p10[1:],
            res_dyn.retirement_wealth_cone.spending_p90[1:],
        )
    )


# ==============================================================================
# 4. Schedule Equivalence (`$0.00`) & Economic Monotonicity
# ==============================================================================


def test_constant_schedules_equal_scalar_parameters_to_zero_cents() -> None:
    """
    Verifies that constant `age_spend_schedule`, `age_supplemental_income_schedule`,
    and zero `age_nontaxable_inflow_schedule` match scalar parameters to `$0.00`.
    """
    ages = range(60, 75)
    const_spend = {a: 64_000.0 for a in ages}
    const_supp = {a: 15_000.0 if 60 <= a < 68 else 0.0 for a in ages}
    zero_nontax = {a: 0.0 for a in ages}

    scalar_dp = run_tube_solve_withdrawal(
        trad_bal=900_000.0,
        roth_bal=150_000.0,
        cash_bal=120_000.0,
        target_spend=64_000.0,
        retirement_age=60,
        final_age=75,
        real_return=0.04,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8_500.0,
        supplemental_income=15_000.0,
        supplemental_income_start_age=60,
        supplemental_income_end_age=68,
        do_conversions=True,
        current_year=2026,
        silent=True,
    )
    sched_dp = run_tube_solve_withdrawal(
        trad_bal=900_000.0,
        roth_bal=150_000.0,
        cash_bal=120_000.0,
        target_spend=50_000.0,
        retirement_age=60,
        final_age=75,
        real_return=0.04,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8_500.0,
        supplemental_income=0.0,
        age_spend_schedule=const_spend,
        age_supplemental_income_schedule=const_supp,
        age_nontaxable_inflow_schedule=zero_nontax,
        do_conversions=True,
        current_year=2026,
        silent=True,
    )
    _assert_rows_match_within_cent(scalar_dp, sched_dp, "scalar_dp", "sched_dp", tol=1e-9)

    scalar_naive = simulate_naive_bridge_withdrawal(
        trad_bal=900_000.0,
        roth_bal=150_000.0,
        cash_bal=120_000.0,
        target_spend=64_000.0,
        retirement_age=60,
        final_age=75,
        real_return=0.04,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8_500.0,
        supplemental_income=15_000.0,
        supplemental_income_start_age=60,
        supplemental_income_end_age=68,
        current_year=2026,
    )
    sched_naive = simulate_naive_bridge_withdrawal(
        trad_bal=900_000.0,
        roth_bal=150_000.0,
        cash_bal=120_000.0,
        target_spend=50_000.0,
        retirement_age=60,
        final_age=75,
        real_return=0.04,
        ss_benefit=28_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=8_500.0,
        supplemental_income=0.0,
        age_spend_schedule=const_spend,
        age_supplemental_income_schedule=const_supp,
        age_nontaxable_inflow_schedule=zero_nontax,
        current_year=2026,
    )
    _assert_rows_match_within_cent(scalar_naive, sched_naive, "scalar_naive", "sched_naive", tol=1e-9)


def test_wealth_inflow_and_spending_monotonicity_laws() -> None:
    """
    Verifies economic monotonicity:
      - Strictly larger starting balance (`+$50,000` in Trad, Roth, or Taxable) or
        strictly larger `nontaxable_inflow` (`+$50,000`) never reduces terminal net estate.
      - Strictly higher post-65 spending (`+$10,000/yr` outside ACA subsidy cliffs)
        never leaves strictly higher terminal wealth.
    """
    K = DecumulationKeys
    legacy_rate = 0.20

    def _net_estate(rows: List[AnnualTrajectoryRow]) -> float:
        last = rows[-1]
        return last.trad_bal * (1.0 - legacy_rate) + last.roth_bal + last.taxable_bal

    base_kwargs = {
        K.TRAD_BAL: 1_000_000.0,
        K.ROTH_BAL: 200_000.0,
        K.CASH_BAL: 150_000.0,
        K.TARGET_SPEND: 70_000.0,
        K.RETIREMENT_AGE: 65,
        K.FINAL_AGE: 85,
        K.REAL_RETURN: 0.04,
        K.SS_BENEFIT: 32_000.0,
        K.SS_BENEFIT_START_AGE: 67,
        K.HOUSEHOLD_SIZE: 1,
        K.STATE: "CO",
        K.FILING_STATUS: FILING_STATUS_SINGLE,
        K.MARKET_PREMIUM: 0.0,
        K.LEGACY_TAX_RATE: legacy_rate,
        "current_year": 2026,
    }

    base_naive = simulate_naive_bridge_withdrawal(
        **{k: v for k, v in base_kwargs.items() if k != K.LEGACY_TAX_RATE}
    )
    base_dp = run_tube_solve_withdrawal(**base_kwargs, do_conversions=True, silent=True)

    for bucket_key in (K.TRAD_BAL, K.ROTH_BAL, K.CASH_BAL):
        richer_kwargs = dict(base_kwargs)
        richer_kwargs[bucket_key] = float(base_kwargs[bucket_key]) + 50_000.0
        richer_naive = simulate_naive_bridge_withdrawal(
            **{k: v for k, v in richer_kwargs.items() if k != K.LEGACY_TAX_RATE}
        )
        richer_dp = run_tube_solve_withdrawal(**richer_kwargs, do_conversions=True, silent=True)
        assert _net_estate(richer_naive) >= _net_estate(base_naive)
        assert _net_estate(richer_dp) >= _net_estate(base_dp) - 100.0

    windfall_naive = simulate_naive_bridge_withdrawal(
        **{k: v for k, v in base_kwargs.items() if k != K.LEGACY_TAX_RATE},
        age_nontaxable_inflow_schedule={68: 50_000.0},
    )
    windfall_dp = run_tube_solve_withdrawal(
        **base_kwargs,
        age_nontaxable_inflow_schedule={68: 50_000.0},
        do_conversions=True,
        silent=True,
    )
    assert _net_estate(windfall_naive) > _net_estate(base_naive)
    assert _net_estate(windfall_dp) > _net_estate(base_dp)

    higher_spend_kwargs = dict(base_kwargs)
    higher_spend_kwargs[K.TARGET_SPEND] = 80_000.0
    higher_spend_naive = simulate_naive_bridge_withdrawal(
        **{k: v for k, v in higher_spend_kwargs.items() if k != K.LEGACY_TAX_RATE}
    )
    higher_spend_dp = run_tube_solve_withdrawal(**higher_spend_kwargs, do_conversions=True, silent=True)
    assert higher_spend_naive[-1].total_bal < base_naive[-1].total_bal
    assert higher_spend_dp[-1].total_bal < base_dp[-1].total_bal


# ==============================================================================
# 5. Per-Partner SECURE 2.0 RMDs, Post-Depletion Arrays, Cone Parity & Roth Grid
# ==============================================================================


def test_statutory_per_partner_secure_2_rmds_across_step_dp_and_tensor() -> None:
    """
    Verifies IRC §401(a)(9) & Treas. Reg. §1.408-8 Q&A-9 individual per-partner RMDs:
      1. 75/65 couple (`spouse_age_diff=-10`, `40%` spouse Trad share): only the 75-year-old
         primary's `$600k` IRA takes an RMD (`$600k / 24.6`); the 65-year-old spouse's `$400k`
         IRA takes `$0` RMD and compounds untouched.
      2. 70/76 couple (`spouse_age_diff=+6`, `40%` spouse Trad share): the 76-year-old spouse's
         `$400k` IRA takes its mandatory RMD (`$400k / 23.7`) deducted strictly from the spouse's
         IRA while the 70-year-old primary's `$600k` IRA takes `$0` RMD.
      3. 74/74 couple straddling the 1959/1960 SECURE 2.0 birth-year boundary (`birth_year=1959`
         RMD age 73 vs `spouse_birth_year=1960` RMD age 75).
    """
    # 1. 75/65 couple: Primary 75 (born 1951 -> RMD 73), Spouse 65 (born 1961 -> RMD 75)
    profile_75_65 = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="CO",
        state_tax_rate=0.0,
        spouse_age_diff=-10,
        younger_spouse_trad_share=0.40,
        birth_year=1951,
        cash_percent_cash=0.0,
    )
    state_75_65 = AccountState.from_balances(
        trad_bal=1_000_000.0,
        roth_bal=0.0,
        taxable_bal=150_000.0,
        taxable_basis_pct=100.0,
        is_mfj=True,
        younger_spouse_trad_share=0.40,
    )
    _, row_75_65 = execute_annual_decumulation_step(
        state_75_65,
        YearCashFlowInputs(
            year=2026,
            age=75,
            spouse_age=65,
            target_spend=20_000.0,
            r_trad=0.04,
            r_roth=0.04,
            r_taxable=0.04,
        ),
        profile_75_65,
    )
    expected_rmd_75 = 600_000.0 / get_rmd_factor(75)
    assert row_75_65.forced_rmd == pytest.approx(expected_rmd_75, abs=0.01)
    assert row_75_65.w_primary_trad == pytest.approx(expected_rmd_75, abs=0.01)
    assert row_75_65.w_younger_trad == pytest.approx(0.0, abs=0.01)
    assert row_75_65.trad_younger_bal == pytest.approx(400_000.0 * 1.04, abs=0.01)
    verify_trajectory_invariants([row_75_65], profile_75_65)

    stage1_75_65 = solve_backward_induction(
        retirement_age=75,
        final_age=76,
        target_spend=20_000.0,
        real_return=0.04,
        ss_benefit=0.0,
        ss_start_age=70,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=0.0,
        spouse_age_diff=-10,
        younger_spouse_trad_share=0.40,
        cash_percent_cash=0.0,
        legacy_tax_rate=0.0,
        grid_max_trad=1_500_000.0,
        grid_max_roth=500_000.0,
        grid_max_cash=300_000.0,
        grid_step_trad=500_000.0,
        grid_step_roth=250_000.0,
        grid_step_cash=150_000.0,
        do_conversions=False,
        current_year=2026,
        state_tax_rate=0.0,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
    )
    assert stage1_75_65["value_tables"][75][2, 0, 1] == pytest.approx(
        row_75_65.total_bal, abs=100.0
    )

    # 2. 70/76 couple: Primary 70 (born 1956 -> no RMD), Spouse 76 (born 1950 -> RMD active)
    profile_70_76 = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="CO",
        state_tax_rate=0.0,
        spouse_age_diff=6,
        younger_spouse_trad_share=0.40,
        birth_year=1956,
        cash_percent_cash=0.0,
    )
    state_70_76 = AccountState.from_balances(
        trad_bal=1_000_000.0,
        roth_bal=0.0,
        taxable_bal=150_000.0,
        taxable_basis_pct=100.0,
        is_mfj=True,
        younger_spouse_trad_share=0.40,
    )
    _, row_70_76 = execute_annual_decumulation_step(
        state_70_76,
        YearCashFlowInputs(
            year=2026,
            age=70,
            spouse_age=76,
            target_spend=15_000.0,
            r_trad=0.04,
            r_roth=0.04,
            r_taxable=0.04,
        ),
        profile_70_76,
    )
    expected_rmd_76 = 400_000.0 / get_rmd_factor(76)
    assert row_70_76.forced_rmd == pytest.approx(expected_rmd_76, abs=0.01)
    assert row_70_76.w_primary_trad == pytest.approx(0.0, abs=0.01)
    assert row_70_76.w_younger_trad == pytest.approx(expected_rmd_76, abs=0.01)
    assert row_70_76.trad_primary_bal == pytest.approx(600_000.0 * 1.04, abs=0.01)
    assert row_70_76.trad_younger_bal == pytest.approx(
        400_000.0 * 1.04 - expected_rmd_76, abs=0.01
    )
    verify_trajectory_invariants([row_70_76], profile_70_76)

    dp_70_76 = run_tube_solve_withdrawal(
        trad_bal=1_000_000.0,
        roth_bal=0.0,
        cash_bal=150_000.0,
        target_spend=15_000.0,
        retirement_age=70,
        final_age=75,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=0.0,
        spouse_age_diff=6,
        younger_spouse_trad_share=0.40,
        do_conversions=False,
        cash_percent_cash=0.0,
        taxable_basis_pct=100.0,
        inflation_rate=0.0,
        current_year=2026,
        silent=True,
    )
    assert dp_70_76[0].forced_rmd == pytest.approx(expected_rmd_76, abs=0.01)
    assert dp_70_76[0].w_primary_trad == pytest.approx(0.0, abs=0.01)
    assert dp_70_76[0].w_younger_trad == pytest.approx(expected_rmd_76, abs=0.01)

    # 3. 74/74 SECURE 2.0 birth-year boundary (1959 -> RMD 73 vs 1960 -> RMD 75)
    profile_boundary = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="CO",
        spouse_age_diff=0,
        younger_spouse_trad_share=0.50,
        birth_year=1959,
        spouse_birth_year=1960,
        cash_percent_cash=0.0,
    )
    state_boundary = AccountState.from_balances(
        trad_bal=600_000.0,
        roth_bal=0.0,
        taxable_bal=100_000.0,
        taxable_basis_pct=100.0,
        is_mfj=True,
        younger_spouse_trad_share=0.50,
    )
    _, row_boundary = execute_annual_decumulation_step(
        state_boundary,
        YearCashFlowInputs(year=2034, age=74, spouse_age=74, target_spend=10_000.0),
        profile_boundary,
    )
    assert row_boundary.forced_rmd == pytest.approx(300_000.0 / get_rmd_factor(74), abs=0.01)
    assert row_boundary.trad_younger_bal == pytest.approx(300_000.0, abs=0.01)


def test_single_path_depletion_and_post_depletion_arrays_match_trajectory() -> None:
    """
    Regression guard: when `simulate_single_path_decumulation` depletes mid-horizon,
    both the depletion year and all post-depletion years record actual `taxes_paid`,
    `health_costs`, `annual_spendings`, and `total_lifetime_income` matching `result.trajectory`.
    """
    n_years = 10
    sleeve_returns = np.zeros((n_years, 3), dtype=float)
    alloc = AccountAllocation(stocks=0.60, bonds=0.40, cash=0.0)

    res = simulate_single_path_decumulation(
        trad_bal_0=25_000.0,
        roth_bal_0=10_000.0,
        taxable_bal_0=5_000.0,
        trad_alloc=alloc,
        roth_alloc=alloc,
        taxable_alloc=alloc,
        sleeve_returns=sleeve_returns,
        planned_conversions={},
        target_spend=70_000.0,
        retirement_age=67,
        final_age=67 + n_years,
        ss_benefit=36_000.0,
        ss_start_age=67,
        pension_income=18_000.0,
        pension_start_age=67,
        pension_end_age=80,
        filing_status=FILING_STATUS_SINGLE,
        state="CO",
        state_tax_rate=4.4,
        market_premium=0.0,
        avoid_medicaid=False,
        bond_yield_rate=0.02,
        cash_yield_rate=0.01,
        household_size=1,
        inflation_rate=0.0,
        swr_adjustment=50.0,
        current_year=2026,
    )

    assert res.success is False
    assert res.depletion_age is not None
    dep_idx = res.ages.index(res.depletion_age)
    assert 1 <= dep_idx < n_years - 2

    # Both the depletion year and post-depletion years have positive SS + pension funded spending & taxes
    assert res.trajectory[dep_idx].actual_spend > 30_000.0
    assert res.trajectory[-1].actual_spend > 30_000.0
    assert res.trajectory[-1].total_tax > 0.0
    assert res.trajectory[-1].health_cost > 0.0

    np.testing.assert_allclose(
        res.taxes_paid, [r.total_tax for r in res.trajectory], rtol=0.0, atol=1e-9
    )
    np.testing.assert_allclose(
        res.health_costs, [r.health_cost for r in res.trajectory], rtol=0.0, atol=1e-9
    )
    np.testing.assert_allclose(
        res.annual_spendings, [r.actual_spend for r in res.trajectory], rtol=0.0, atol=1e-9
    )

    expected_incomes = [
        (
            r.total_trad_withdrawal
            + r.actual_conversion
            + r.ss_income
            + r.pension_income
            + r.supplemental_income
            + r.taxable_interest
            + r.realized_ltcg
        )
        for r in res.trajectory
    ]
    assert res.total_lifetime_taxes == pytest.approx(
        sum(r.total_tax for r in res.trajectory), abs=1e-6
    )
    assert res.total_lifetime_health == pytest.approx(
        sum(r.health_cost for r in res.trajectory), abs=1e-6
    )
    assert res.total_lifetime_income == pytest.approx(sum(expected_incomes), abs=1e-6)


def test_lifecycle_avoid_medicaid_zero_premium_and_prior_2yr_magi_cone_parity() -> None:
    """
    Regression guard:
      1. When `aca_benchmark_premium == 0.0`, `simulate_lifecycle_trajectories` sets
         `avoid_medicaid=False` consistently across working, deterministic retirement, and
         stochastic cone paths (never forcing unnecessary Medicaid-floor Traditional top-ups).
      2. When retiring at age `65+`, `prior_2yr_magi` threads into `simulate_stochastic_decumulation_cone`
         so Year-1 and Year-2 Medicare IRMAA surcharges match `_cached_retirement_solve`.
    """
    # 1. Zero market premium -> no Medicaid floor Traditional top-up
    zero_prem_profile = {
        DecumulationKeys.AGE: 61,
        DecumulationKeys.BIRTH_YEAR: 1965,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 0.0,
        DecumulationKeys.RETIREMENT_AGE: 61,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.PLAN_END_AGE: 70,
        DecumulationKeys.SS_ANNUAL_FRA: 24_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 0.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 145_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 145_000.0,
    }
    zero_prem_buckets = {
        DecumulationKeys.TRAD_BAL: 300_000.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BAL: 900_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 900_000.0,
        DecumulationKeys.BUCKET_ALLOCATIONS: {
            DecumulationKeys.TAXABLE: {
                DecumulationKeys.STOCK_PCT: 100.0,
                DecumulationKeys.BOND_PCT: 0.0,
                DecumulationKeys.CASH_PCT: 0.0,
            }
        },
    }
    res_zero_prem = simulate_lifecycle_trajectories(
        profile=zero_prem_profile,
        buckets=zero_prem_buckets,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=20,
        current_year=2026,
    )
    assert res_zero_prem.retirement_year_1_row is not None
    assert res_zero_prem.retirement_year_1_row.w_trad == pytest.approx(0.0, abs=1e-6)

    # 2. Age-65 Medicare IRMAA 2-year lookback parity in stochastic cone & lifecycle orchestrator
    low_magi = 80_000.0
    high_magi = 550_000.0
    expected_surcharge, expected_tier = get_irmaa_tier_cost(high_magi, FILING_STATUS_SINGLE, 1)
    assert expected_tier >= 4 and expected_surcharge > 4_000.0

    cone_low = simulate_stochastic_decumulation_cone(
        trad_bal=0.0,
        roth_bal=0.0,
        cash_bal=1_000_000.0,
        taxable_basis_pct=100.0,
        base_spend=50_000.0,
        retirement_age=65,
        final_age=72,
        real_return=0.04,
        volatility=0.04,
        ss_benefit=0.0,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        runs=30,
        start_year=2026,
        prior_2yr_magi=low_magi,
        seed=42,
    )
    cone_high = simulate_stochastic_decumulation_cone(
        trad_bal=0.0,
        roth_bal=0.0,
        cash_bal=1_000_000.0,
        taxable_basis_pct=100.0,
        base_spend=50_000.0,
        retirement_age=65,
        final_age=72,
        real_return=0.04,
        volatility=0.04,
        ss_benefit=0.0,
        household_size=1,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        runs=30,
        start_year=2026,
        prior_2yr_magi=high_magi,
        seed=42,
    )
    # Year 1 (index 1) differs by exactly 1 year of IRMAA surcharge on identical return paths
    assert (cone_low.p50[1] - cone_high.p50[1]) == pytest.approx(expected_surcharge, abs=1.0)
    # Year 2 (index 2) differs by 2 years of compounded IRMAA surcharges
    assert (cone_low.p50[2] - cone_high.p50[2]) > 2.0 * expected_surcharge

    base_65_profile = {
        DecumulationKeys.AGE: 65,
        DecumulationKeys.BIRTH_YEAR: 1961,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 0.0,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.PLAN_END_AGE: 72,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 0.0,
        DecumulationKeys.SS_ANNUAL_FRA: 0.0,
        DecumulationKeys.PRIOR_2YR_MAGI: low_magi,
        DecumulationKeys.PRIOR_1YR_MAGI: low_magi,
    }
    cash_buckets_65 = {
        DecumulationKeys.TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BAL: 1_000_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 1_000_000.0,
    }
    lc_low = simulate_lifecycle_trajectories(
        profile=base_65_profile,
        buckets=cash_buckets_65,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.04,
        enable_roth_conversions=False,
        mc_runs=30,
        current_year=2026,
    )
    lc_high = simulate_lifecycle_trajectories(
        profile={
            **base_65_profile,
            DecumulationKeys.PRIOR_2YR_MAGI: high_magi,
            DecumulationKeys.PRIOR_1YR_MAGI: high_magi,
        },
        buckets=cash_buckets_65,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.04,
        enable_roth_conversions=False,
        mc_runs=30,
        current_year=2026,
    )
    assert lc_high.retirement_year_1_row is not None
    assert lc_high.retirement_year_1_row.irmaa_cost == pytest.approx(expected_surcharge, abs=0.01)
    assert (
        lc_low.retirement_wealth_cone.p50[1] - lc_high.retirement_wealth_cone.p50[1]
    ) == pytest.approx(expected_surcharge, abs=1.0)


@pytest.mark.parametrize(
    "legacy_rate,roth_floor",
    [
        # 0.20 keeps the original `~$25,000` Roth buffer; the shared default 0.24 shifts the DP
        # to a `$14,000` buffer at the 10-year horizon while MAGI and the subsidy guard still hold.
        (0.20, 20_000.0),
        (DEFAULT_LEGACY_TAX_RATE, 10_000.0),
    ],
)
def test_pre65_bridge_roth_grid_resolution_preserves_roth_to_avoid_aca_cliff(
    legacy_rate: float, roth_floor: float
) -> None:
    """
    Regression guard for `bridge_mfj_spousal_gap_55_65`: Stage-1 Roth grid sizing and step
    resolution preserves sufficient Roth entering Age 64 (`~$25,000`) to keep Age-64 MAGI
    well below the 400% FPL ACA cliff (`$86,560`), capturing `~$25,185` of Age-64 ACA subsidy.
    """
    aca_400_fpl = calculate_fpl(2, "TX") * 4.0
    rows = run_tube_solve_withdrawal(
        trad_bal=1_200_000.0,
        roth_bal=200_000.0,
        cash_bal=100_000.0,
        target_spend=65_000.0,
        retirement_age=55,
        final_age=65,
        real_return=0.035,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="TX",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=14_000.0,
        silent=True,
        spouse_age_diff=-5,
        younger_spouse_trad_share=0.40,
        avoid_medicaid_for_non_seniors=True,
        current_year=2026,
        legacy_tax_rate=legacy_rate,
    )
    age_63_row = rows[-2]
    age_64_row = rows[-1]
    assert age_63_row.age == 63 and age_64_row.age == 64
    assert age_63_row.roth_bal >= roth_floor
    rvf_64 = float(roth_inheritance_value_factor(0.035, legacy_rate, years=10))
    term_val_64 = float(
        terminal_after_tax_value(
            age_64_row.trad_bal, age_64_row.roth_bal, age_64_row.taxable_bal, legacy_rate, rvf_64
        )
    )
    if legacy_rate <= 0.20 + 1e-9:
        assert age_64_row.magi < aca_400_fpl
        assert age_64_row.aca_subsidy > 19_000.0
        assert term_val_64 > 1_015_000.0
    else:
        # With pre-60 conversions unlocked, ages 55..62 harvest the 400% FPL ACA cliff while at
        # legacy_rate=0.24 on the truncated 10-year horizon (0 post-65 conversion years), filling
        # the 24% MFJ bracket ($435,748; 24.61% total tax+ACA cost < 29.94% heir break-even)
        # strictly dominates capping age 64 below the cliff ($1,061k vs $1,045k); full-lifecycle
        # horizons (85 & 95 below) preserve age-64 MAGI < 400% FPL.
        assert sum(1 for r in rows if r.magi <= aca_400_fpl + 1.0 and r.aca_subsidy > 19_000.0) >= 8
        assert term_val_64 > 1_055_000.0

    # Full-lifecycle horizons (`final_age = 85` and `final_age = 95`) must ALSO preserve a
    # low-Roth bridge buffer entering Age 64 via the 2-slope Roth grid (`roth_fine_knee`),
    # avoiding the Age-64 400% FPL ACA cliff rather than gating resolution on `final_age <= 67`.
    for full_final_age in (85, 95):
        full_rows = run_tube_solve_withdrawal(
            trad_bal=1_200_000.0,
            roth_bal=200_000.0,
            cash_bal=100_000.0,
            target_spend=65_000.0,
            retirement_age=55,
            final_age=full_final_age,
            real_return=0.035,
            ss_benefit=36_000.0,
            ss_benefit_start_age=67,
            household_size=2,
            state="TX",
            filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
            market_premium=14_000.0,
            silent=True,
            spouse_age_diff=-5,
            younger_spouse_trad_share=0.40,
            avoid_medicaid_for_non_seniors=True,
            current_year=2026,
        )
        full_63 = next(r for r in full_rows if r.age == 63)
        full_64 = next(r for r in full_rows if r.age == 64)
        assert full_63.roth_bal >= 8_000.0
        assert full_64.magi < aca_400_fpl
        assert full_64.aca_subsidy > 20_000.0


def test_partner_order_symmetry_birth_year_forwarding_seam_irmaa_and_mixed_age_aca_cliff() -> None:
    """
    Regression guards for Round-2 adversarial findings:
      1. Partner-order symmetry: a `76/70` couple (`spouse_age_diff=-6`, `50%` spouse Trad share)
         and the identical `70/76` couple (`spouse_age_diff=+6`, `50%` spouse Trad share) both
         draw voluntary withdrawals/conversions from the 76-year-old's RMD-bearing IRA first and
         produce identical annual conversions, RMDs, taxes, and terminal wealth.
      2. Explicit SECURE 2.0 `birth_year` & `spouse_birth_year` preservation: a retiree born in
         late 1959 (`birth_year=1959`, completed `age=66` in 2026 where `2026 - 66 == 1960`)
         takes mandatory RMDs starting at statutory age `73` (not `75`) in retirement trajectories.
      3. Working-to-retirement 2-slot `(t - 2, t - 1)` IRMAA lookback: high working AGI at `age 64`
         triggers the exact Year-2 Medicare IRMAA surcharge at `age 66` while keeping Year-1
         (`age 65`) seeded from `prior_2yr_magi` (`age 63`).
      4. Mixed-age `65+ / <65` couple receiving Social Security (`age=68, spouse_age=62, ss=$30k`):
         `generate_backward_magi_candidates` emits the 400% FPL ACA cliff in `irmaa_magi`
         (`row.magi`) coordinates so `map_target_magi_to_planned_conversion` keeps `aca_magi`
         (`gross_ord + 100% * ss_income`) strictly below 400% FPL and preserves the spouse's subsidy.
    """
    K = DecumulationKeys

    # 1. Partner-order symmetry (`76/70` vs `70/76` over a 10-year horizon)
    rows_76_70 = run_tube_solve_withdrawal(
        trad_bal=1_000_000.0,
        roth_bal=0.0,
        cash_bal=200_000.0,
        target_spend=60_000.0,
        retirement_age=76,
        final_age=86,
        real_return=0.04,
        ss_benefit=30_000.0,
        ss_benefit_start_age=70,
        spouse_ss_benefit=30_000.0,
        spouse_ss_start_age=70,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=0.0,
        spouse_age_diff=-6,
        younger_spouse_trad_share=0.50,
        do_conversions=True,
        current_year=2026,
        silent=True,
    )
    rows_70_76 = run_tube_solve_withdrawal(
        trad_bal=1_000_000.0,
        roth_bal=0.0,
        cash_bal=200_000.0,
        target_spend=60_000.0,
        retirement_age=70,
        final_age=80,
        real_return=0.04,
        ss_benefit=30_000.0,
        ss_benefit_start_age=70,
        spouse_ss_benefit=30_000.0,
        spouse_ss_start_age=70,
        household_size=2,
        state="CO",
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        market_premium=0.0,
        spouse_age_diff=6,
        younger_spouse_trad_share=0.50,
        do_conversions=True,
        current_year=2026,
        silent=True,
    )
    for r_a, r_b in zip(rows_76_70, rows_70_76):
        assert r_a.actual_conversion == pytest.approx(r_b.actual_conversion, abs=0.01)
        assert r_a.forced_rmd == pytest.approx(r_b.forced_rmd, abs=0.01)
        assert r_a.total_tax == pytest.approx(r_b.total_tax, abs=0.01)
        assert r_a.trad_primary_bal == pytest.approx(r_b.trad_younger_bal, abs=0.01)
        assert r_a.trad_younger_bal == pytest.approx(r_b.trad_primary_bal, abs=0.01)
        assert r_a.total_bal == pytest.approx(r_b.total_bal, abs=0.01)

    # 2. Explicit `birth_year=1959` (completed `age=66` in 2026) enforces RMDs at 73 & 74
    prof_1959 = {
        K.AGE: 66,
        K.BIRTH_YEAR: 1959,
        K.RETIREMENT_AGE: 66,
        K.IS_RETIRED: True,
        K.PLAN_END_AGE: 76,
        K.HAS_PARTNER: False,
        K.FILING_STATUS: FILING_STATUS_SINGLE,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 0.0,
        K.ACA_BENCHMARK_PREMIUM: 0.0,
        K.PRIOR_2YR_MAGI: 50_000.0,
        K.PRIOR_1YR_MAGI: 50_000.0,
        K.SS_ANNUAL_FRA: 0.0,
    }
    buckets_half_m = {
        K.TRAD_BAL: 500_000.0,
        K.ROTH_BAL: 0.0,
        K.TAXABLE_BAL: 500_000.0,
        K.CASH_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: 500_000.0,
    }
    lc_1959 = simulate_lifecycle_trajectories(
        profile=prof_1959,
        buckets=buckets_half_m,
        base_annual_spend=40_000.0,
        capex_schedule=[],
        enable_roth_conversions=False,
        mc_runs=20,
        current_year=2026,
    )
    by_age_1959 = {r.age: r for r in lc_1959.trajectory_rows}
    assert by_age_1959[72].forced_rmd == pytest.approx(0.0, abs=1e-6)
    assert by_age_1959[73].forced_rmd == pytest.approx(
        by_age_1959[73].start_trad_bal / get_rmd_factor(73), abs=0.01
    )
    assert by_age_1959[74].forced_rmd == pytest.approx(
        by_age_1959[74].start_trad_bal / get_rmd_factor(74), abs=0.01
    )

    # 3. Working-to-retirement seam 2-slot IRMAA lookback (`age 64` working -> `age 65` retired)
    prof_seam = {
        K.AGE: 64,
        K.BIRTH_YEAR: 1962,
        K.RETIREMENT_AGE: 65,
        K.IS_RETIRED: False,
        K.PLAN_END_AGE: 70,
        K.STARTING_NET_PAY_ANNUAL: 450_000.0,
        K.HAS_PARTNER: False,
        K.FILING_STATUS: FILING_STATUS_SINGLE,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 0.0,
        K.ACA_BENCHMARK_PREMIUM: 0.0,
        K.PRIOR_2YR_MAGI: 60_000.0,
        K.PRIOR_1YR_MAGI: 60_000.0,
        K.SS_ANNUAL_FRA: 0.0,
    }
    lc_seam = simulate_lifecycle_trajectories(
        profile=prof_seam,
        buckets=buckets_half_m,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        enable_roth_conversions=False,
        mc_runs=20,
        current_year=2026,
    )
    seam_by_age = {r.age: r for r in lc_seam.trajectory_rows}
    exp_surcharge_66, exp_tier_66 = get_irmaa_tier_cost(
        seam_by_age[64].agi, FILING_STATUS_SINGLE, 1
    )
    assert exp_tier_66 >= 4 and exp_surcharge_66 > 5_000.0
    assert seam_by_age[65].irmaa_tier == 0 and seam_by_age[65].irmaa_cost == pytest.approx(0.0)
    assert seam_by_age[66].irmaa_tier == exp_tier_66
    assert seam_by_age[66].irmaa_cost == pytest.approx(exp_surcharge_66, abs=0.01)

    # 4. Mixed-age `68 / 62` couple receiving `$30k` Social Security targets exact 400% FPL in `aca_magi`
    fpl_400_co = calculate_fpl(2, "CO") * 4.0
    cands_68_62 = generate_backward_magi_candidates(
        age=68,
        trad_grown=800_000.0,
        cash_growth=0.0,
        ss_this_year=30_000.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=50_000.0,
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="CO",
        avoid_medicaid=True,
        spouse_age_diff=-6,
        market_premium=14_000.0,
    )
    aca_cliff_cand = next(c for c in cands_68_62 if 81_000.0 <= c <= 83_000.0)
    prof_68_62 = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="CO",
        per_person_aca_premium=14_000.0,
        avoid_medicaid=True,
        spouse_age_diff=-6,
        birth_year=1958,
        cash_percent_cash=0.0,
    )
    state_68_62 = AccountState.from_balances(
        trad_bal=800_000.0,
        roth_bal=0.0,
        taxable_bal=200_000.0,
        taxable_basis_pct=100.0,
        is_mfj=True,
    )
    base_in_68_62 = YearCashFlowInputs(
        year=2026,
        age=68,
        spouse_age=62,
        target_spend=50_000.0,
        ss_income=30_000.0,
    )
    mapped_conv = map_target_magi_to_planned_conversion(
        aca_cliff_cand, state_68_62, base_in_68_62, prof_68_62, enforce_penalty_free_age=True
    )
    assert mapped_conv > 50_000.0
    _, cliff_row = execute_annual_decumulation_step(
        state_68_62,
        replace(base_in_68_62, planned_conversion=mapped_conv),
        prof_68_62,
    )
    actual_aca_magi = (
        cliff_row.forced_rmd
        + cliff_row.actual_conversion
        + cliff_row.w_trad
        + cliff_row.paid_trad
        + cliff_row.ss_income
        + cliff_row.realized_ltcg
    )
    assert fpl_400_co - 10.0 <= actual_aca_magi < fpl_400_co
    assert cliff_row.aca_subsidy > 5_000.0


def test_verify_trajectory_invariants_exhaustive_negative_branches() -> None:
    """
    Exhaustive negative-invariant test suite exercising every `ValueError` violation site
    and sub-branch inside `ebenezer.finance.decumulation_verifier.verify_trajectory_invariants`.
    """
    from ebenezer.config import (
        ACCOUNT_OWNER_PERSON_1,
        ACCOUNT_TYPE_ROTH,
        ACCOUNT_TYPE_TRADITIONAL,
        BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
    )
    from ebenezer.finance.decumulation_models import (
        BeneficiaryAccountSpec,
        BeneficiaryAccountYearFlow,
        RetirementSchedules,
    )

    cur_yr = eastern_today().year
    ben_specs = (
        BeneficiaryAccountSpec(
            account_id=101,
            name="Inherited Trad A",
            owner=ACCOUNT_OWNER_PERSON_1,
            tax_type=ACCOUNT_TYPE_TRADITIONAL,
            rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
            final_year=cur_yr + 5,
            death_year=cur_yr - 5,
        ),
        BeneficiaryAccountSpec(
            account_id=102,
            name="Inherited Trad B",
            owner=ACCOUNT_OWNER_PERSON_1,
            tax_type=ACCOUNT_TYPE_TRADITIONAL,
            rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
            final_year=cur_yr + 5,
            death_year=cur_yr - 5,
        ),
        BeneficiaryAccountSpec(
            account_id=201,
            name="Inherited Roth A",
            owner=ACCOUNT_OWNER_PERSON_1,
            tax_type=ACCOUNT_TYPE_ROTH,
            rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
            final_year=cur_yr + 5,
            death_year=cur_yr - 5,
        ),
        BeneficiaryAccountSpec(
            account_id=202,
            name="Inherited Roth B",
            owner=ACCOUNT_OWNER_PERSON_1,
            tax_type=ACCOUNT_TYPE_ROTH,
            rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
            final_year=cur_yr + 5,
            death_year=cur_yr - 5,
        ),
    )
    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="TX",
        spouse_age_diff=-3,
        younger_spouse_trad_share=0.40,
        birth_year=cur_yr - 65,
        beneficiary_specs=ben_specs,
    )
    schedules = RetirementSchedules(base_spend=60_000.0)
    s0 = AccountState.from_balances(
        trad_bal=400_000.0,
        roth_bal=150_000.0,
        taxable_bal=200_000.0,
        taxable_basis_pct=60.0,
        is_mfj=True,
        younger_spouse_trad_share=0.40,
        beneficiary_specs=ben_specs,
        beneficiary_balances=((101, 30_000.0), (102, 50_000.0), (201, 20_000.0), (202, 30_000.0)),
    )
    s1, r0 = execute_annual_decumulation_step(
        s0, YearCashFlowInputs(year=cur_yr, age=65, spouse_age=62, target_spend=60_000.0), profile
    )
    _, r1 = execute_annual_decumulation_step(
        s1, YearCashFlowInputs(year=cur_yr + 1, age=66, spouse_age=63, target_spend=60_000.0), profile
    )
    verify_trajectory_invariants([r0, r1], profile, schedules=schedules)

    # Plain no-beneficiary solvent & depleted rows for isolated checks
    plain_profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        household_size=2,
        state="TX",
        spouse_age_diff=-3,
        younger_spouse_trad_share=0.40,
        birth_year=cur_yr - 65,
    )
    _, dep_row = execute_annual_decumulation_step(
        AccountState.from_balances(
            trad_bal=10_000.0, roth_bal=5_000.0, taxable_bal=0.0, is_mfj=True, younger_spouse_trad_share=0.40
        ),
        YearCashFlowInputs(year=cur_yr, age=65, spouse_age=62, target_spend=80_000.0),
        plain_profile,
    )
    ps0 = AccountState.from_balances(
        trad_bal=400_000.0,
        roth_bal=150_000.0,
        taxable_bal=200_000.0,
        taxable_basis_pct=60.0,
        is_mfj=True,
        younger_spouse_trad_share=0.40,
    )
    ps1, pr0 = execute_annual_decumulation_step(
        ps0, YearCashFlowInputs(year=cur_yr, age=65, spouse_age=62, target_spend=60_000.0), plain_profile
    )
    _, pr1 = execute_annual_decumulation_step(
        ps1, YearCashFlowInputs(year=cur_yr + 1, age=66, spouse_age=63, target_spend=60_000.0), plain_profile
    )

    def _expect_fail(bad_rows, prof=plain_profile, sched=None, match=None):
        with pytest.raises(ValueError, match=match):
            verify_trajectory_invariants(bad_rows, prof, schedules=sched)

    # Type guards (L56, L60)
    _expect_fail([pr0], prof="not-a-profile", match="Expected TaxPlanningProfile")
    _expect_fail([pr0], sched="not-a-schedule", match="Expected RetirementSchedules")

    # Finiteness & non-negativity & single-row bounds (L32, L192..276)
    _expect_fail([replace(pr0, trad_bal=float("nan"))], match="Non-finite trad_bal")
    _expect_fail([replace(pr0, trad_bal=-1.0)], match="Negative trad_bal")
    _expect_fail([replace(pr0, liability_bal=100.0)], match="Positive liability_bal")
    _expect_fail([replace(pr0, taxable_bal=0.0, taxable_basis=50.0)], match="cost basis")
    _expect_fail(
        [replace(pr0, realized_ltcg=pr0.w_taxable + pr0.paid_taxable + pr0.taxable_overshoot_redeposit + 50.0)],
        match="Realized LTCG",
    )
    _expect_fail([replace(pr0, target_spend=pr0.target_spend + 10.0)], match="Spending mismatch")
    _expect_fail([replace(pr0, total_tax=pr0.total_tax + 10.0)], match="total_tax")
    _expect_fail([replace(pr0, total_friction=pr0.total_friction + 10.0)], match="total_friction")
    _expect_fail(
        [replace(pr0, start_trad_primary_bal=pr0.start_trad_primary_bal + 10.0)],
        match="Starting two-account Traditional split mismatch",
    )
    _expect_fail(
        [replace(pr0, trad_primary_bal=pr0.trad_primary_bal + 10.0)],
        match="Two-account Traditional split mismatch",
    )
    _expect_fail([replace(pr0, ben_mandatory_rmd=pr0.forced_rmd + 10.0)], match="ben_mandatory_rmd")
    _expect_fail([replace(pr0, qcd_distribution=float("nan"))], match="Non-finite qcd_distribution")
    _expect_fail([replace(pr0, qcd_distribution=-1.0)], match="Negative qcd_distribution")
    _expect_fail(
        [replace(pr0, w_primary_trad=pr0.w_primary_trad + 10.0)],
        match="Two-account Traditional withdrawal mismatch",
    )
    _expect_fail([replace(pr0, total_bal=pr0.total_bal + 10.0)], match="total_bal")

    # Depleted-row ending-balance 6 OR branches (L313-325)
    _expect_fail(
        [replace(dep_row, trad_bal=1.0, trad_primary_bal=1.0, total_bal=dep_row.total_bal + 1.0)],
        match="Depleted row retains non-zero ending balance",
    )
    _expect_fail(
        [replace(dep_row, roth_bal=1.0, total_bal=dep_row.total_bal + 1.0)],
        match="Depleted row retains non-zero ending balance",
    )
    _expect_fail(
        [replace(dep_row, taxable_bal=1.0, total_bal=dep_row.total_bal + 1.0)],
        match="Depleted row retains non-zero ending balance",
    )
    _expect_fail(
        [replace(dep_row, taxable_bal=0.0, taxable_basis=0.005)],
        match="Depleted row retains non-zero ending balance",
    )
    _expect_fail(
        [replace(dep_row, ben_trad_bal=1.0, total_bal=dep_row.total_bal + 1.0)],
        match="Depleted row retains non-zero ending balance",
    )
    _expect_fail(
        [replace(dep_row, ben_roth_bal=1.0, total_bal=dep_row.total_bal + 1.0)],
        match="Depleted row retains non-zero ending balance",
    )
    # Depleted row schedule-fidelity branches (L585, L598 False branch)
    _expect_fail(
        [replace(dep_row, target_spend=dep_row.target_spend + 500.0, shortfall=dep_row.shortfall + 500.0)],
        sched=RetirementSchedules(base_spend=dep_row.target_spend),
        match="Scheduled target_spend mismatch",
    )
    verify_trajectory_invariants(
        [dep_row], plain_profile, schedules=RetirementSchedules(base_spend=dep_row.target_spend)
    )

    # Solvent shortfall & cash conservation (L347, L352)
    _expect_fail(
        [replace(pr0, shortfall=10.0, actual_spend=pr0.actual_spend - 10.0)],
        match="Solvent row reports positive shortfall",
    )
    _expect_fail(
        [replace(pr0, actual_spend=pr0.actual_spend + 50.0, target_spend=pr0.target_spend + 50.0)],
        match="Cash conservation failure",
    )

    # Account roll-forwards (L369, L377, L385, L483, L496)
    _expect_fail(
        [replace(pr0, trad_bal=pr0.trad_bal + 10.0, trad_primary_bal=pr0.trad_primary_bal + 10.0, total_bal=pr0.total_bal + 10.0)],
        match="Traditional roll-forward failure",
    )
    _expect_fail(
        [replace(pr0, ben_trad_bal=pr0.ben_trad_bal + 10.0, total_bal=pr0.total_bal + 10.0)],
        match="Beneficiary Traditional roll-forward failure",
    )
    _expect_fail(
        [replace(pr0, ben_roth_bal=pr0.ben_roth_bal + 10.0, total_bal=pr0.total_bal + 10.0)],
        match="Beneficiary Roth roll-forward failure",
    )
    _expect_fail(
        [replace(pr0, roth_bal=pr0.roth_bal + 10.0, total_bal=pr0.total_bal + 10.0)],
        match="Roth roll-forward failure",
    )
    _expect_fail(
        [replace(pr0, taxable_bal=pr0.taxable_bal + 10.0, total_bal=pr0.total_bal + 10.0)],
        match="Taxable roll-forward failure",
    )

    # Beneficiary flow negative/total/rollforward/deadline/sum mismatches (L406..473)
    bf0 = r0.beneficiary_flows[0]
    _expect_fail(
        [replace(r0, beneficiary_flows=(replace(bf0, start_bal=-1.0), *r0.beneficiary_flows[1:]))],
        prof=profile,
        match="Negative Beneficiary IRA flow",
    )
    _expect_fail(
        [replace(r0, beneficiary_flows=(replace(bf0, mandatory_rmd=-1.0), *r0.beneficiary_flows[1:]))],
        prof=profile,
        match="Negative Beneficiary IRA flow",
    )
    _expect_fail(
        [replace(r0, beneficiary_flows=(replace(bf0, voluntary_draw=-1.0), *r0.beneficiary_flows[1:]))],
        prof=profile,
        match="Negative Beneficiary IRA flow",
    )
    _expect_fail(
        [replace(r0, beneficiary_flows=(replace(bf0, end_bal=-1.0), *r0.beneficiary_flows[1:]))],
        prof=profile,
        match="Negative Beneficiary IRA flow",
    )
    _expect_fail(
        [replace(r0, beneficiary_flows=(replace(bf0, total_draw=bf0.total_draw + 10.0), *r0.beneficiary_flows[1:]))],
        prof=profile,
        match="total_draw",
    )
    _expect_fail(
        [replace(r0, beneficiary_flows=(replace(bf0, end_bal=bf0.end_bal + 10.0), *r0.beneficiary_flows[1:]))],
        prof=profile,
        match="roll-forward failure",
    )
    # Missed final_year deadline (L429-435) and clean final_year pass + unknown spec (L429 False)
    _expect_fail(
        [replace(r0, year=cur_yr + 5)],
        prof=profile,
        match="missed Year-10 final_year",
    )
    unknown_bf = BeneficiaryAccountYearFlow(
        account_id=999,
        name="Unregistered Inherited",
        owner=ACCOUNT_OWNER_PERSON_1,
        tax_type=ACCOUNT_TYPE_TRADITIONAL,
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None,
        start_bal=10_000.0,
        mandatory_rmd=0.0,
        voluntary_draw=10_000.0,
        total_draw=10_000.0,
        end_bal=0.0,
        is_final_year=True,
    )
    # Construct a zero-return clean row where `r_trad == 0` and all ben_* == 0 so clamp tricks work cleanly
    zero_prof = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="TX",
        birth_year=cur_yr - 65,
        beneficiary_specs=ben_specs,
    )
    _, zr0 = execute_annual_decumulation_step(
        AccountState.from_balances(
            trad_bal=100_000.0,
            roth_bal=0.0,
            taxable_bal=100_000.0,
            taxable_basis_pct=100.0,
        ),
        YearCashFlowInputs(
            year=cur_yr,
            age=65,
            r_trad=0.0,
            r_roth=0.0,
            r_taxable=0.0,
            target_spend=0.0,
        ),
        zero_prof,
    )
    verify_trajectory_invariants([zr0], zero_prof)

    # Check unknown spec (spec is None branch at L429) and final_year clean pass (L430 False)
    z_unknown_row = replace(
        zr0,
        year=cur_yr + 5,
        start_ben_trad_bal=10_000.0,
        ben_trad_bal=0.0,
        start_ben_roth_bal=0.0,
        ben_roth_bal=0.0,
        ben_mandatory_rmd=0.0,
        ben_voluntary_draw=10_000.0,
        ben_roth_draw=0.0,
        total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal,
        actual_spend=zr0.actual_spend + 10_000.0,
        target_spend=zr0.target_spend + 10_000.0,
        beneficiary_flows=(unknown_bf,),
    )
    verify_trajectory_invariants([z_unknown_row], zero_prof)
    # Also cover L550->559 (`row.beneficiary_flows` non-empty while `prev.beneficiary_flows` empty)
    next_taxable_bal = zr0.taxable_bal - zr0.paid_taxable
    unknown_bf_zero = replace(unknown_bf, start_bal=0.0, mandatory_rmd=0.0, voluntary_draw=0.0, total_draw=0.0, end_bal=0.0)
    verify_trajectory_invariants(
        [
            zr0,
            replace(
                zr0,
                year=zr0.year + 1,
                age=zr0.age + 1,
                start_trad_bal=zr0.trad_bal,
                start_trad_primary_bal=zr0.trad_primary_bal,
                start_trad_younger_bal=zr0.trad_younger_bal,
                start_roth_bal=zr0.roth_bal,
                start_taxable_bal=zr0.taxable_bal,
                start_taxable_basis=zr0.taxable_basis,
                taxable_bal=next_taxable_bal,
                taxable_basis=min(zr0.taxable_basis, next_taxable_bal),
                total_bal=zr0.trad_bal + zr0.roth_bal + next_taxable_bal,
                beneficiary_flows=(unknown_bf_zero,),
            ),
        ],
        zero_prof,
    )
    bf_final_ok = BeneficiaryAccountYearFlow(
        account_id=101, name="A", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_TRADITIONAL, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=10_000.0, mandatory_rmd=10_000.0, voluntary_draw=0.0, total_draw=10_000.0, end_bal=0.0, is_final_year=True,
    )
    verify_trajectory_invariants(
        [
            replace(
                zr0,
                year=cur_yr + 5,
                start_ben_trad_bal=10_000.0,
                ben_trad_bal=0.0,
                forced_rmd=10_000.0,
                ben_mandatory_rmd=10_000.0,
                total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal,
                actual_spend=zr0.actual_spend + 10_000.0,
                target_spend=zr0.target_spend + 10_000.0,
                beneficiary_flows=(bf_final_ok,),
            )
        ],
        zero_prof,
    )

    # L446: Beneficiary Traditional start sum mismatch (clamped at 0 so L377 passes)
    bf_t_a = BeneficiaryAccountYearFlow(
        account_id=101, name="A", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_TRADITIONAL, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=10_000.0, mandatory_rmd=10_000.0, voluntary_draw=0.0, total_draw=10_000.0, end_bal=0.0, is_final_year=False,
    )
    bf_t_b = BeneficiaryAccountYearFlow(
        account_id=102, name="B", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_TRADITIONAL, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=10_000.0, mandatory_rmd=10_000.0, voluntary_draw=0.0, total_draw=10_000.0, end_bal=0.0, is_final_year=False,
    )
    _expect_fail(
        [
            replace(
                zr0,
                year=cur_yr,
                start_ben_trad_bal=15_000.0,
                ben_trad_bal=0.0,
                start_ben_roth_bal=0.0,
                ben_roth_bal=0.0,
                forced_rmd=zr0.personal_forced_rmd + 20_000.0,
                ben_mandatory_rmd=20_000.0,
                ben_voluntary_draw=0.0,
                ben_roth_draw=0.0,
                total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal,
                actual_spend=zr0.actual_spend + 20_000.0,
                target_spend=zr0.target_spend + 20_000.0,
                beneficiary_flows=(bf_t_a, bf_t_b),
            )
        ],
        prof=zero_prof,
        match="Beneficiary Traditional start sum mismatch",
    )

    # L450: Beneficiary Roth start sum mismatch
    bf_r_a = BeneficiaryAccountYearFlow(
        account_id=201, name="RA", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_ROTH, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=20_000.0, mandatory_rmd=0.0, voluntary_draw=20_000.0, total_draw=20_000.0, end_bal=0.0, is_final_year=False,
    )
    _expect_fail(
        [
            replace(
                zr0,
                year=cur_yr,
                start_ben_trad_bal=0.0,
                ben_trad_bal=0.0,
                start_ben_roth_bal=15_000.0,
                ben_roth_bal=0.0,
                ben_mandatory_rmd=0.0,
                ben_voluntary_draw=0.0,
                ben_roth_draw=20_000.0,
                total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal,
                actual_spend=zr0.actual_spend + 20_000.0,
                target_spend=zr0.target_spend + 20_000.0,
                beneficiary_flows=(bf_r_a,),
            )
        ],
        prof=zero_prof,
        match="Beneficiary Roth start sum mismatch",
    )

    # L454: Beneficiary Traditional end sum mismatch (bf0 clamped at 0)
    bf_t_clamp = BeneficiaryAccountYearFlow(
        account_id=101, name="A", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_TRADITIONAL, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=10_000.0, mandatory_rmd=0.0, voluntary_draw=20_000.0, total_draw=20_000.0, end_bal=0.0, is_final_year=False,
    )
    bf_t_hold = BeneficiaryAccountYearFlow(
        account_id=102, name="B", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_TRADITIONAL, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=50_000.0, mandatory_rmd=0.0, voluntary_draw=0.0, total_draw=0.0, end_bal=50_000.0, is_final_year=False,
    )
    _expect_fail(
        [
            replace(
                zr0,
                year=cur_yr,
                start_ben_trad_bal=60_000.0,
                ben_trad_bal=40_000.0,
                start_ben_roth_bal=0.0,
                ben_roth_bal=0.0,
                ben_mandatory_rmd=0.0,
                ben_voluntary_draw=20_000.0,
                ben_roth_draw=0.0,
                total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal + 40_000.0,
                actual_spend=zr0.actual_spend + 20_000.0,
                target_spend=zr0.target_spend + 20_000.0,
                beneficiary_flows=(bf_t_clamp, bf_t_hold),
            )
        ],
        prof=zero_prof,
        match="Beneficiary Traditional end sum mismatch",
    )

    # L458: Beneficiary Roth end sum mismatch (bf0 clamped at 0)
    bf_r_clamp = BeneficiaryAccountYearFlow(
        account_id=201, name="RA", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_ROTH, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=10_000.0, mandatory_rmd=0.0, voluntary_draw=20_000.0, total_draw=20_000.0, end_bal=0.0, is_final_year=False,
    )
    bf_r_hold = BeneficiaryAccountYearFlow(
        account_id=202, name="RB", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_ROTH, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=50_000.0, mandatory_rmd=0.0, voluntary_draw=0.0, total_draw=0.0, end_bal=50_000.0, is_final_year=False,
    )
    _expect_fail(
        [
            replace(
                zr0,
                year=cur_yr,
                start_ben_trad_bal=0.0,
                ben_trad_bal=0.0,
                start_ben_roth_bal=60_000.0,
                ben_roth_bal=40_000.0,
                ben_mandatory_rmd=0.0,
                ben_voluntary_draw=0.0,
                ben_roth_draw=20_000.0,
                total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal + 40_000.0,
                actual_spend=zr0.actual_spend + 20_000.0,
                target_spend=zr0.target_spend + 20_000.0,
                beneficiary_flows=(bf_r_clamp, bf_r_hold),
            )
        ],
        prof=zero_prof,
        match="Beneficiary Roth end sum mismatch",
    )

    # L462: Beneficiary mandatory RMD sum mismatch
    bf_t_mand_skew = BeneficiaryAccountYearFlow(
        account_id=101, name="A", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_TRADITIONAL, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=10_000.0, mandatory_rmd=5_000.0, voluntary_draw=5_000.0, total_draw=10_000.0, end_bal=0.0, is_final_year=False,
    )
    _expect_fail(
        [
            replace(
                zr0,
                year=cur_yr,
                start_ben_trad_bal=10_000.0,
                ben_trad_bal=0.0,
                start_ben_roth_bal=0.0,
                ben_roth_bal=0.0,
                forced_rmd=zr0.personal_forced_rmd + 10_000.0,
                ben_mandatory_rmd=10_000.0,
                ben_voluntary_draw=0.0,
                ben_roth_draw=0.0,
                total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal,
                actual_spend=zr0.actual_spend + 10_000.0,
                target_spend=zr0.target_spend + 10_000.0,
                beneficiary_flows=(bf_t_mand_skew,),
            )
        ],
        prof=zero_prof,
        match="Beneficiary mandatory RMD sum mismatch",
    )

    # L466: Beneficiary voluntary draw sum mismatch (clamped at 0 so L377/L454 pass)
    bf_t_vol_clamp = BeneficiaryAccountYearFlow(
        account_id=101, name="A", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_TRADITIONAL, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=10_000.0, mandatory_rmd=0.0, voluntary_draw=10_000.0, total_draw=10_000.0, end_bal=0.0, is_final_year=False,
    )
    _expect_fail(
        [
            replace(
                zr0,
                year=cur_yr,
                start_ben_trad_bal=10_000.0,
                ben_trad_bal=0.0,
                start_ben_roth_bal=0.0,
                ben_roth_bal=0.0,
                ben_mandatory_rmd=0.0,
                ben_voluntary_draw=15_000.0,
                ben_roth_draw=0.0,
                total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal,
                actual_spend=zr0.actual_spend + 15_000.0,
                target_spend=zr0.target_spend + 15_000.0,
                beneficiary_flows=(bf_t_vol_clamp,),
            )
        ],
        prof=zero_prof,
        match="Beneficiary voluntary draw sum mismatch",
    )

    # L470: Beneficiary Roth draw sum mismatch (clamped at 0 so L385/L458 pass)
    bf_r_vol_clamp = BeneficiaryAccountYearFlow(
        account_id=201, name="RA", owner=ACCOUNT_OWNER_PERSON_1, tax_type=ACCOUNT_TYPE_ROTH, rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        divisor=None, start_bal=10_000.0, mandatory_rmd=0.0, voluntary_draw=10_000.0, total_draw=10_000.0, end_bal=0.0, is_final_year=False,
    )
    _expect_fail(
        [
            replace(
                zr0,
                year=cur_yr,
                start_ben_trad_bal=0.0,
                ben_trad_bal=0.0,
                start_ben_roth_bal=10_000.0,
                ben_roth_bal=0.0,
                ben_mandatory_rmd=0.0,
                ben_voluntary_draw=0.0,
                ben_roth_draw=15_000.0,
                total_bal=zr0.trad_bal + zr0.roth_bal + zr0.taxable_bal,
                actual_spend=zr0.actual_spend + 15_000.0,
                target_spend=zr0.target_spend + 15_000.0,
                beneficiary_flows=(bf_r_vol_clamp,),
            )
        ],
        prof=zero_prof,
        match="Beneficiary Roth draw sum mismatch",
    )

    # Cross-year continuity failures (L505..557)
    _expect_fail([pr0, replace(pr1, age=pr1.age + 2)], match="Non-sequential age transition")
    g_tr = 1.0 + pr1.r_trad
    _expect_fail(
        [
            pr0,
            replace(
                pr1,
                start_trad_bal=pr1.start_trad_bal + 10.0,
                start_trad_primary_bal=pr1.start_trad_primary_bal + 10.0,
                trad_bal=pr1.trad_bal + 10.0 * g_tr,
                trad_primary_bal=pr1.trad_primary_bal + 10.0 * g_tr,
                total_bal=pr1.total_bal + 10.0 * g_tr,
            ),
        ],
        match="Traditional continuity failure",
    )
    # Younger Traditional continuity failure (L520) via tolerance stacking within CONSERVATION_DOLLAR_TOLERANCE
    _expect_fail(
        [
            replace(
                pr0,
                trad_primary_bal=pr0.trad_primary_bal + 0.04,
                trad_bal=pr0.trad_bal + 0.04,
                total_bal=pr0.total_bal + 0.04,
            ),
            replace(
                pr1,
                start_trad_primary_bal=pr1.start_trad_primary_bal + 0.08,
                start_trad_younger_bal=pr1.start_trad_younger_bal - 0.08,
                trad_primary_bal=pr1.trad_primary_bal + 0.08 * g_tr,
                trad_younger_bal=pr1.trad_younger_bal - 0.08 * g_tr,
            ),
        ],
        match="Younger Traditional continuity failure",
    )
    g_ro = 1.0 + pr1.r_roth
    _expect_fail(
        [
            pr0,
            replace(
                pr1,
                start_roth_bal=pr1.start_roth_bal + 10.0,
                roth_bal=pr1.roth_bal + 10.0 * g_ro,
                total_bal=pr1.total_bal + 10.0 * g_ro,
            ),
        ],
        match="Roth continuity failure",
    )
    g_tx = 1.0 + pr1.r_taxable
    _expect_fail(
        [
            pr0,
            replace(
                pr1,
                start_taxable_bal=pr1.start_taxable_bal + 10.0,
                taxable_bal=pr1.taxable_bal + 10.0 * g_tx,
                total_bal=pr1.total_bal + 10.0 * g_tx,
            ),
        ],
        match="Taxable continuity failure",
    )
    _expect_fail(
        [pr0, replace(pr1, start_taxable_basis=pr1.start_taxable_basis + 10.0)],
        match="Taxable basis continuity failure",
    )
    _expect_fail(
        [
            pr0,
            replace(
                pr1,
                start_ben_trad_bal=pr1.start_ben_trad_bal + 10.0,
                ben_trad_bal=pr1.ben_trad_bal + 10.0 * g_tr,
                total_bal=pr1.total_bal + 10.0 * g_tr,
            ),
        ],
        match="Beneficiary Traditional continuity failure",
    )
    _expect_fail(
        [
            pr0,
            replace(
                pr1,
                start_ben_roth_bal=pr1.start_ben_roth_bal + 10.0,
                ben_roth_bal=pr1.ben_roth_bal + 10.0 * g_ro,
                total_bal=pr1.total_bal + 10.0 * g_ro,
            ),
        ],
        match="Beneficiary Roth continuity failure",
    )
    # Per-account beneficiary continuity failure (L553)
    bf1_a, bf1_b, bf1_ra, bf1_rb = r1.beneficiary_flows
    _expect_fail(
        [
            r0,
            replace(
                r1,
                beneficiary_flows=(
                    replace(bf1_a, start_bal=bf1_a.start_bal + 10.0, end_bal=bf1_a.end_bal + 10.0 * (1.0 + r1.r_trad)),
                    replace(bf1_b, start_bal=bf1_b.start_bal - 10.0, end_bal=bf1_b.end_bal - 10.0 * (1.0 + r1.r_trad)),
                    bf1_ra,
                    bf1_rb,
                ),
            ),
        ],
        prof=profile,
        match="continuity failure",
    )

    # Partner Traditional balance bounds & combined post-QCD ceiling (L562, L567, L576)
    _expect_fail(
        [
            replace(
                pr0,
                trad_primary_bal=pr0.trad_primary_bal + 100.0,
                trad_younger_bal=pr0.trad_younger_bal - 100.0,
            )
        ],
        match="Primary Traditional balance .* exceeds grown primary",
    )
    _expect_fail(
        [
            replace(
                pr0,
                trad_primary_bal=pr0.trad_primary_bal - 100.0,
                trad_younger_bal=pr0.trad_younger_bal + 100.0,
            )
        ],
        match="Younger Traditional balance .* exceeds grown younger",
    )
    _expect_fail(
        [
            replace(
                pr0,
                trad_primary_bal=pr0.trad_primary_bal + 0.04,
                trad_younger_bal=pr0.trad_younger_bal + 0.04,
                trad_bal=pr0.trad_bal + 0.04,
                total_bal=pr0.total_bal + 0.04,
            )
        ],
        match="Combined Traditional balance .* exceeds post-QCD ceiling",
    )


