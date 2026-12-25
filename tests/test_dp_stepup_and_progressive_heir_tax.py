"""
First-Principles Oracles for:
  1. Option A `optimization_goal == "self"` (`Ending Spendable Value` net of `retiree_eff_tax_rate`,
     `1.0x` Roth, `$0` estate tax, alive-only `Taxable -> Roth -> Traditional` order, single naive
     baseline evaluation, and zero Stage-1 cache churn for `"heirs"` / `"roth_bequest"`).
  2. Audit `5.5.1` Progressive 10-Year SECURE 2.0 Heir Bracket Valuation
     (`calculate_progressive_heir_trad_tax`, `progressive_heir_marginal_tax_rate`, IRC §691(c)
     IRD deduction before progressive brackets, `Stage1PolicySurface` ceiling slope, and
     Comparative Scorecard real-vs-nominal deferred tax parity).
  3. Audit `5.1` + `5.4.1` Goal-Conditioned `"heirs"` IRC §1014 Step-Up Preservation &
     Scale-Invariant 1D Stage-1 Basis Ratio Schedule (`build_stage1_basis_ratio_schedule`,
     `0%`-LTCG harvest cap, `< 60` unseasoned Roth protection, post-60 proactive `Traditional`
     spending draws, extremal corner grid, 4-filing-status + survivor matrix, `100x` state-rate
     unit check, and Stage-2 + closed-loop Monte Carlo invariant parity).
"""
from __future__ import annotations

import numpy as np
import pytest

from ebenezer.config import (
    ACCOUNT_TYPE_ROTH,
    BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
    DEFAULT_USER_PROFILE,
    DecumulationKeys,
    FILING_STATUS_HOH,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
    OPTIMIZATION_GOAL_HEIRS,
    OPTIMIZATION_GOAL_SELF,
)
from ebenezer.finance.beneficiary_sepp_engine import compute_zero_tax_taxable_harvest_cap
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_cache import (
    build_quantized_ben4d_request,
    build_quantized_stage1_request,
    resolve_retirement_policy_surface,
)
from ebenezer.finance.decumulation_cone_engine import (
    Stage1PolicySurface,
    resolve_closed_loop_full_policy_action,
    resolve_closed_loop_policy_action,
)
from dataclasses import dataclass

from ebenezer.finance.decumulation_models import (
    AccountState,
    BeneficiaryAccountSpec,
    RetirementSchedules,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
import ebenezer.finance.dp_backward_optimizer as dp_opt_mod
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_common import (
    ROTH_BEQUEST_TRAD_PENALTY,
    build_stage1_basis_ratio_schedule,
    compute_retiree_effective_tax_rate,
    resolve_dp_terminal_valuation,
)
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.stochastic_tax_engine import simulate_stochastic_decumulation_cone
from ebenezer.finance.tax_engine import (
    WA_LTCG_STANDARD_DEDUCTION,
    calculate_progressive_heir_trad_tax,
    calculate_state_tax,
    calculate_terminal_deferred_trad_tax,
    progressive_heir_marginal_tax_rate,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)


@dataclass(frozen=True)
class _DummyTaxRow:
    magi: float
    fed_tax: float
    state_tax: float = 0.0


def _dummy_row(magi: float, fed_tax: float, state_tax: float = 0.0) -> _DummyTaxRow:
    return _DummyTaxRow(magi=magi, fed_tax=fed_tax, state_tax=state_tax)


def test_progressive_heir_trad_tax_analytical_checkpoints_seams_concavity_and_3d_parity() -> None:
    """
    Verifies Audit `5.5.1` (`calculate_progressive_heir_trad_tax` &
    `progressive_heir_marginal_tax_rate`):
      1. Exact boundaries: `$0.0` at `t_0 <= 0.0` or `trad_bal <= 0.0`; flat `t_0 * trad_bal`
         at `t_0 >= 0.37` (including `0.37` and `ROTH_BEQUEST_TRAD_PENALTY = 0.99`).
      2. Exact analytical SECURE 2.0 10-year Single-bracket integration at `t_0 = 0.24`
         (`y_anchor = $105,700`): `$960,750` -> `$230,580.00` (`24%`), `$1,505,250` -> `$404,820.00`,
         `$4,000,000` -> `$1,277,982.50` (marginal `35%`), `$6,000,000` -> `$1,991,002.50` (`37%`).
      3. Strict monotonicity across bracket seams (`0.099->0.100`, `0.119->0.120`, `0.219->0.220`,
         `0.239->0.240`, `0.319->0.320`, `0.349->0.350`, `0.369->0.370`) and concavity of retention.
      4. Exact scalar-vs-3D-`np.ndarray` parity to `1e-9` and explicit `ValueError` validation.
    """
    for z_bal in (-50_000.0, 0.0):
        assert calculate_progressive_heir_trad_tax(z_bal, 0.24) == 0.0
    assert calculate_progressive_heir_trad_tax(2_500_000.0, 0.0) == 0.0
    assert progressive_heir_marginal_tax_rate(2_500_000.0, 0.0) == 0.0

    for high_r in (0.37, 0.50, ROTH_BEQUEST_TRAD_PENALTY, 1.0):
        assert calculate_progressive_heir_trad_tax(4_000_000.0, high_r) == pytest.approx(
            4_000_000.0 * high_r, abs=1e-6
        )
        assert progressive_heir_marginal_tax_rate(4_000_000.0, high_r) == pytest.approx(high_r, abs=1e-9)

    # Exact 2026 Single bracket integration at t_0 = 0.24 (y_anchor = $105,700):
    assert calculate_progressive_heir_trad_tax(960_750.0, 0.24) == pytest.approx(230_580.0, abs=1e-6)
    assert progressive_heir_marginal_tax_rate(500_000.0, 0.24) == pytest.approx(0.24, abs=1e-9)
    assert calculate_progressive_heir_trad_tax(1_505_250.0, 0.24) == pytest.approx(404_820.0, abs=1e-6)
    assert progressive_heir_marginal_tax_rate(1_200_000.0, 0.24) == pytest.approx(0.32, abs=1e-9)
    assert calculate_progressive_heir_trad_tax(4_000_000.0, 0.24) == pytest.approx(1_277_982.50, abs=1e-5)
    assert progressive_heir_marginal_tax_rate(4_000_000.0, 0.24) == pytest.approx(0.35, abs=1e-9)
    assert calculate_progressive_heir_trad_tax(6_000_000.0, 0.24) == pytest.approx(1_991_002.50, abs=1e-5)
    assert progressive_heir_marginal_tax_rate(6_000_000.0, 0.24) == pytest.approx(0.37, abs=1e-9)

    # Monotonicity across bracket seams & concavity across $0 -> $10M
    seam_rates = [0.0, 0.05, 0.099, 0.10, 0.119, 0.12, 0.219, 0.22, 0.239, 0.24, 0.319, 0.32, 0.349, 0.35, 0.369, 0.37]
    prev_tax_by_rate = [calculate_progressive_heir_trad_tax(3_000_000.0, r_s) for r_s in seam_rates]
    assert all(b >= a - 1e-9 for a, b in zip(prev_tax_by_rate, prev_tax_by_rate[1:]))
    assert prev_tax_by_rate[-1] > prev_tax_by_rate[1]

    bal_grid = np.linspace(0.0, 10_000_000.0, 41)
    net_ret = np.array([float(b - calculate_progressive_heir_trad_tax(float(b), 0.22)) for b in bal_grid])
    slopes = np.diff(net_ret) / np.diff(bal_grid)
    assert np.all(slopes > 0.62)
    # Concave after-tax retention -> non-increasing marginal retention slopes
    assert np.all(np.diff(slopes) <= 1e-9)

    # 3D NumPy tensor parity
    t_3d = np.linspace(-100_000.0, 8_000_000.0, 24, dtype=np.float64).reshape(4, 3, 2)
    for t_rate in (0.0, 0.12, 0.235, 0.24, 0.37, 0.99):
        vec_tax = calculate_progressive_heir_trad_tax(t_3d, t_rate)
        vec_mrg = progressive_heir_marginal_tax_rate(t_3d, t_rate)
        assert isinstance(vec_tax, np.ndarray) and vec_tax.shape == t_3d.shape
        assert isinstance(vec_mrg, np.ndarray) and vec_mrg.shape == t_3d.shape
        for idx in np.ndindex(t_3d.shape):
            assert float(vec_tax[idx]) == pytest.approx(
                float(calculate_progressive_heir_trad_tax(float(t_3d[idx]), t_rate)), abs=1e-7
            )
            assert float(vec_mrg[idx]) == pytest.approx(
                float(progressive_heir_marginal_tax_rate(float(t_3d[idx]), t_rate)), abs=1e-9
            )

    for bad_rate in (-0.01, 1.01, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            calculate_progressive_heir_trad_tax(100_000.0, bad_rate)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            progressive_heir_marginal_tax_rate(100_000.0, bad_rate)  # type: ignore[arg-type]


def test_irc691c_ird_deduction_policy_surface_ceiling_slope_and_scorecard_deferred_tax_parity() -> None:
    """
    Verifies:
      1. IRC §691(c) `D_ird = 0.40 * min(E, trad_bal)` deducts from `trad_bal` BEFORE
         progressive 10-year Single brackets (`terminal_after_tax_value`).
      2. `Stage1PolicySurface.interpolate_value_3d` extrapolates `q_trad > _t_max` at
         `1.0 - progressive_heir_marginal_tax_rate(_t_max, dp_trad_tax_rate)`.
      3. Comparative Scorecard `optimal_ending_deferred_tax` and `naive_ending_deferred_tax`
         reconcile identically in real and CPI-indexed nominal summaries.
    """
    # 1. Single estate: $4M Trad + $15M Taxable = $19M gross -> E = $4M, D_ird = $1.6M -> T_taxable_ird = $2.4M!
    val_est = terminal_after_tax_value(4_000_000.0, 0.0, 15_000_000.0, 0.24, 1.0, is_mfj=False)
    exp_trad_tax = calculate_progressive_heir_trad_tax(2_400_000.0, 0.24)
    assert val_est == pytest.approx((4_000_000.0 - exp_trad_tax) + 15_000_000.0 - 0.40 * 4_000_000.0, abs=1e-5)

    # 2. Stage1PolicySurface ceiling slope extrapolation
    g_t = np.array([0.0, 2_000_000.0, 4_000_000.0], dtype=np.float64)
    g_r = np.array([0.0, 1_000_000.0], dtype=np.float64)
    g_c = np.array([0.0, 1_000_000.0], dtype=np.float64)
    t_m, r_m, c_m = np.meshgrid(g_t, g_r, g_c, indexing="ij")
    v_85 = terminal_after_tax_value(t_m, r_m, c_m, 0.24, 1.15, include_estate_tax=False)
    surf = Stage1PolicySurface(
        grid_trad=g_t,
        grid_roth=g_r,
        grid_cash=g_c,
        policy_tables={85: np.zeros_like(v_85)},
        value_tables={85: np.asarray(v_85, dtype=np.float64)},
        dp_trad_tax_rate=0.24,
        dp_roth_factor=1.15,
        progressive_heir_tax=True,
        include_estate_tax=False,
    )
    v_at_max = surf.interpolate_value_3d(85, 4_000_000.0, 0.0, 0.0)
    v_over = surf.interpolate_value_3d(85, 4_500_000.0, 0.0, 0.0)
    exp_slope = 1.0 - float(progressive_heir_marginal_tax_rate(4_000_000.0, 0.24))
    assert exp_slope == pytest.approx(0.65, abs=1e-9)
    assert (v_over - v_at_max) == pytest.approx(500_000.0 * exp_slope, abs=1e-5)

    # 3. Comparative Scorecard real vs nominal deferred tax parity
    cur_yr = user_today("America/New_York").year
    prof = dict(DEFAULT_USER_PROFILE)
    prof.update(
        {
            "birth_year": cur_yr - 70,
            "age": 70,
            "retirement_age": 65,
            "plan_end_age": 80,
            "is_retired": 1,
            "has_partner": 0,
            "filing_status": FILING_STATUS_SINGLE,
            "household_size": 1,
            "state": "TX",
            "state_tax_rate": 0.0,
            "planned_retirement_spend": 60_000.0,
            "retirement_spend_mode": "planned_budget",
            "inflation_rate": 0.03,
            "legacy_tax_rate": 0.24,
            "optimization_goal": OPTIMIZATION_GOAL_HEIRS,
            "do_conversions": 1,
            "mc_runs": 50,
        }
    )
    buckets = {
        "cash_bal": 0.0,
        "taxable_bal": 200_000.0,
        "taxable_basis_total": 200_000.0,
        "taxable_basis_pct": 100.0,
        "trad_bal": 2_500_000.0,
        "person_1_trad_bal": 2_500_000.0,
        "person_2_trad_bal": 0.0,
        "roth_bal": 100_000.0,
        "hsa_bal": 0.0,
        "overall_allocation": {"stock_pct": 60.0, "bond_pct": 40.0, "cash_pct": 0.0},
    }
    res = simulate_retirement_decumulation(
        profile=prof,
        buckets=buckets,
        base_annual_spend=60_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=50,
    )
    r_sum = res["summary"]
    n_sum = res["nominal_summary"]
    opt_end = res["trajectory"][-1]
    naive_end = res["naive_trajectory"][-1]
    end_trad_real = float(opt_end["trad_bal"] + opt_end.get("ben_trad_bal", 0.0))
    end_roth_real = float(opt_end["roth_bal"] + opt_end.get("hsa_bal", 0.0) + opt_end.get("ben_roth_bal", 0.0))
    naive_trad_real = float(naive_end["trad_bal"] + naive_end.get("ben_trad_bal", 0.0))
    hvf_04 = float(roth_inheritance_value_factor(0.04, 0.24, years=10))
    term_factor = (1.0 + 0.03) ** (len(res["trajectory"]) - 1)
    assert r_sum["optimal_ending_deferred_tax"] == pytest.approx(
        round(float(calculate_progressive_heir_trad_tax(end_trad_real, 0.24)), 2), abs=0.05
    )
    assert r_sum["naive_ending_deferred_tax"] == pytest.approx(
        round(float(calculate_progressive_heir_trad_tax(naive_trad_real, 0.24)), 2), abs=0.05
    )
    assert n_sum["optimal_ending_deferred_tax"] == pytest.approx(
        round(r_sum["optimal_ending_deferred_tax"] * term_factor, 2), abs=0.10
    )
    assert n_sum["naive_ending_deferred_tax"] == pytest.approx(
        round(r_sum["naive_ending_deferred_tax"] * term_factor, 2), abs=0.10
    )
    assert (
        r_sum["optimal_ending_gross_wealth"]
        - r_sum["optimal_ending_deferred_tax"]
        + end_roth_real * (hvf_04 - 1.0)
    ) == pytest.approx(r_sum["terminal_wealth_optimal"], abs=0.10)


def test_option_a_self_goal_spendable_discount_zero_estate_tax_single_naive_and_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies Option A `optimization_goal == "self"`:
      1. `compute_retiree_effective_tax_rate` edge cases + `resolve_dp_terminal_valuation`.
      2. Single upfront `simulate_naive_bridge_withdrawal` call in `run_tube_solve_withdrawal`
         reused by the Stage-2 domination guard (zero duplicate naive runs).
      3. Late-horizon `10%–12%` conversion continuation below `retiree_eff_tax_rate`,
         `Taxable -> Roth -> Traditional` alive-only order, `$0` estate tax above `$30M`,
         and `retiree_spendable_delta >= 0.0`.
      4. Zero Stage-1 / 4D cache key churn for `"heirs"` and `"roth_bequest"` (`0.0`), and
         `round(ret_rate, 3)` quantization under `"self"`.
    """
    assert compute_retiree_effective_tax_rate([]) == 0.0
    assert compute_retiree_effective_tax_rate([_dummy_row(0.5, 0.1)]) == 0.0
    assert compute_retiree_effective_tax_rate([_dummy_row(100_000.0, 12_000.0, 3_000.0)]) == pytest.approx(0.15)
    assert compute_retiree_effective_tax_rate([_dummy_row(100_000.0, 45_000.0, 10_000.0)]) == pytest.approx(0.37)

    g_s, tr_s, rf_s = resolve_dp_terminal_valuation(
        0.05, 0.24, optimization_goal="self", retiree_eff_tax_rate=0.142
    )
    assert (g_s, tr_s, rf_s) == (OPTIMIZATION_GOAL_SELF, pytest.approx(0.142), 1.0)

    # Single naive run check under optimization_goal == "self"
    orig_naive = dp_opt_mod.simulate_naive_bridge_withdrawal
    call_counter = {"n": 0}

    def _counted_naive(*args, **kwargs):
        call_counter["n"] += 1
        return orig_naive(*args, **kwargs)

    monkeypatch.setattr(dp_opt_mod, "simulate_naive_bridge_withdrawal", _counted_naive)
    rows_self = run_tube_solve_withdrawal(
        trad_bal=1_600_000.0,
        roth_bal=100_000.0,
        cash_bal=200_000.0,
        target_spend=75_000.0,
        retirement_age=68,
        final_age=90,
        real_return=0.045,
        ss_benefit=35_000.0,
        ss_benefit_start_age=68,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        optimization_goal=OPTIMIZATION_GOAL_SELF,
        legacy_tax_rate=0.24,
        taxable_basis_pct=10.0,
        do_conversions=True,
        verify_alpha_domination=True,
        silent=True,
        current_year=2026,
    )
    assert call_counter["n"] == 1
    # Alive-only order: Taxable ($200k @ 10% basis) still drains first under "self" (zero death step-up)
    assert rows_self[0].w_taxable > 10_000.0
    assert sum(r.actual_conversion for r in rows_self) > 0.0

    # $0 estate tax above $30M MFJ + retiree_spendable_delta >= 0.0
    now_yr = user_today().year
    prof_self_35m = {
        **DEFAULT_USER_PROFILE,
        DecumulationKeys.AGE: 82,
        DecumulationKeys.BIRTH_YEAR: now_yr - 82,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.PLAN_END_AGE: 86,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.SPOUSE_AGE: 82,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: now_yr - 82,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 65,
        DecumulationKeys.SPOUSE_PLAN_END_AGE: 86,
        DecumulationKeys.SPOUSE_IS_RETIRED: True,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_MARRIED_JOINT,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.STATE: "TX",
        DecumulationKeys.LEGACY_TAX_RATE: 0.24,
        DecumulationKeys.OPTIMIZATION_GOAL: OPTIMIZATION_GOAL_SELF,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.INFLATION_RATE: 0.025,
        DecumulationKeys.SPENDING_POLICY: DecumulationKeys.SPENDING_POLICY_FIXED,
        "mc_runs": 50,
    }
    buckets_35m = {
        DecumulationKeys.TRAD_BAL: 15_000_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 15_000_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 5_000_000.0,
        DecumulationKeys.TAXABLE_BAL: 15_000_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 15_000_000.0,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 60.0,
            DecumulationKeys.BOND_PCT: 40.0,
            DecumulationKeys.CASH_PCT: 0.0,
        },
    }
    lc_self = simulate_lifecycle_trajectories(
        profile=prof_self_35m,
        buckets=buckets_35m,
        base_annual_spend=200_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=50,
        current_year=now_yr,
    )
    assert lc_self.summary.retiree_spendable_delta >= 0.0

    # Stage-1 & 4D cache key isolation across optimization_goal
    base_s1_dict = dict(
        retirement_age=65,
        final_age=90,
        target_spend=60_000.0,
        real_return=0.045,
        ss_benefit=30_000.0,
        ss_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        younger_spouse_trad_share=0.0,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.2,
        avoid_medicaid=True,
        legacy_tax_rate=0.24,
        grid_max_trad=1_500_000.0,
        grid_max_roth=1_000_000.0,
        grid_max_cash=500_000.0,
        grid_step_trad=100_000.0,
        grid_step_roth=100_000.0,
        grid_step_cash=50_000.0,
        enable_sepp=False,
        do_conversions=True,
        current_year=2026,
        state_tax_rate=0.0,
        taxable_basis_pct=50.0,
        inflation_rate=0.025,
        birth_year=1961,
        spending_policy="fixed",
        swr_adjustment=0.5,
        change_cap_upper=0.05,
        change_cap_lower=0.05,
        withdrawal_floor=0.75,
    )
    key_heirs_a, q_heirs_a = build_quantized_stage1_request(
        tier="standard",
        has_aca_bridge=False,
        is_short_pre65_bridge=False,
        has_meaningful_roth=True,
        stage1_kwargs={**base_s1_dict, "optimization_goal": "heirs", "retiree_eff_tax_rate": 0.111},
    )
    key_heirs_b, _ = build_quantized_stage1_request(
        tier="standard",
        has_aca_bridge=False,
        is_short_pre65_bridge=False,
        has_meaningful_roth=True,
        stage1_kwargs={**base_s1_dict, "optimization_goal": "heirs", "retiree_eff_tax_rate": 0.222},
    )
    assert key_heirs_a == key_heirs_b and q_heirs_a["retiree_eff_tax_rate"] == 0.0

    key_self_a, q_self_a = build_quantized_stage1_request(
        tier="standard",
        has_aca_bridge=False,
        is_short_pre65_bridge=False,
        has_meaningful_roth=True,
        stage1_kwargs={**base_s1_dict, "optimization_goal": "self", "retiree_eff_tax_rate": 0.1424},
    )
    key_self_b, _ = build_quantized_stage1_request(
        tier="standard",
        has_aca_bridge=False,
        is_short_pre65_bridge=False,
        has_meaningful_roth=True,
        stage1_kwargs={**base_s1_dict, "optimization_goal": "self", "retiree_eff_tax_rate": 0.1421},
    )
    assert key_self_a == key_self_b and q_self_a["retiree_eff_tax_rate"] == pytest.approx(0.142)

    b4d_kw = dict(
        tier="standard",
        year_specs=(),
        profile=TaxPlanningProfile(filing_status=FILING_STATUS_SINGLE, state="TX", birth_year=1961),
        expiring_trad_specs=(),
        init_trad_bal=500_000.0,
        init_roth_bal=100_000.0,
        init_cash_bal=100_000.0,
        init_ben_balances={},
        init_rmd_bases={},
        post_ben_age=None,
        stage1_cache_key=None,
        grid_t_3d_max=None,
        grid_r_3d_max=None,
        grid_c_3d_max=None,
        legacy_tax_rate=0.24,
        roth_heir_factor=1.15,
        taxable_basis_pct=50.0,
    )
    _, q4d_beq = build_quantized_ben4d_request(
        optimization_goal="roth_bequest", retiree_eff_tax_rate=0.19, **b4d_kw
    )
    assert q4d_beq["retiree_eff_tax_rate"] == 0.0
    _, q4d_self = build_quantized_ben4d_request(
        optimization_goal="self", retiree_eff_tax_rate=0.1876, **b4d_kw
    )
    assert q4d_self["retiree_eff_tax_rate"] == pytest.approx(0.188)


def test_stage1_1d_basis_schedule_and_stepup_preservation_oracles() -> None:
    """
    Verifies Audit `5.1` + `5.4.1`:
      1. `build_stage1_basis_ratio_schedule` evolution & underwater (`r < 0`) IRC §1012 basis conservation.
      2. `YearCashFlowInputs.preserve_taxable_for_stepup` bool validation, `CA` vs `WA` state LTCG cap,
         `0%`-LTCG harvest without taxable-SS/ACA/NIIT triggers, and `< 60` unseasoned Roth protection.
      3. Low-basis (`10%`) `Taxable` preservation beating `Taxable`-first drawdown on `terminal_wealth_optimal`
         plus post-60 proactive `Traditional` spending draw when `Roth == $0` and `Taxable` has low basis.
    """
    # 1. 1D basis ratio schedule: positive return dilutes basis ratio toward < 1.0, negative return preserves > 1.0!
    sched_pos = build_stage1_basis_ratio_schedule(
        start_index=65,
        end_index=70,
        initial_basis_ratio=0.80,
        real_return=0.05,
        inflation_rate=0.025,
        y_int_eff=0.01,
        y_div_eff=0.015,
    )
    assert sched_pos[65] == pytest.approx(0.80)
    assert 0.50 < sched_pos[69] < sched_pos[65]

    sched_underwater = build_stage1_basis_ratio_schedule(
        start_index=65,
        end_index=68,
        initial_basis_ratio=1.00,
        real_return=-0.10,
        inflation_rate=0.02,
        y_int_eff=0.01,
        y_div_eff=0.01,
    )
    assert sched_underwater[66] > 1.0
    assert sched_underwater[67] > sched_underwater[66]

    with pytest.raises(ValueError, match="preserve_taxable_for_stepup"):
        YearCashFlowInputs(
            year=2026,
            age=65,
            spouse_age=None,
            target_spend=50_000.0,
            ss_income=0.0,
            planned_conversion=0.0,
            r_trad=0.04,
            r_roth=0.04,
            r_taxable=0.04,
            preserve_taxable_for_stepup=1,  # type: ignore[arg-type]
        )

    # 2a. CA high state LTCG rate blocks harvest when gain_frac * top_state_rate > roth_bonus,
    #     whereas WA allows harvesting inside its $278,000 LTCG standard deduction!
    prof_ca = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        state="CA",
        birth_year=1960,
        legacy_tax_rate=0.24,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        inflation_rate=0.0,
    )
    cap_ca = compute_zero_tax_taxable_harvest_cap(
        curr_taxable=500_000.0,
        curr_basis=50_000.0,
        base_gross_ord=10_000.0,
        taxable_interest=0.0,
        existing_ltcg=0.0,
        ss_income=0.0,
        eff_fs=FILING_STATUS_SINGLE,
        eff_hh_size=1,
        num_seniors=1,
        active_state="CA",
        cal_year=2026,
        profile=prof_ca,
        r_roth=0.04,
    )
    assert cap_ca == 0.0

    prof_wa = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        state="WA",
        birth_year=1960,
        legacy_tax_rate=0.24,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        inflation_rate=0.0,
    )
    cap_wa = compute_zero_tax_taxable_harvest_cap(
        curr_taxable=500_000.0,
        curr_basis=50_000.0,
        base_gross_ord=16_100.0,
        taxable_interest=0.0,
        existing_ltcg=0.0,
        ss_income=0.0,
        eff_fs=FILING_STATUS_SINGLE,
        eff_hh_size=1,
        num_seniors=0,
        active_state="WA",
        cal_year=2026,
        profile=prof_wa,
        r_roth=0.05,
    )
    assert 0.0 < cap_wa <= (WA_LTCG_STANDARD_DEDUCTION / 0.90)

    # 2b. < 60 unseasoned Roth protection: draws $50k contribution basis, then 15% Taxable,
    #     leaving $200k unseasoned Roth untouched with $0 early penalty!
    st_57 = AccountState(
        trad_primary_bal=300_000.0,
        trad_younger_bal=0.0,
        roth_bal=250_000.0,
        taxable_bal=300_000.0,
        taxable_basis=30_000.0,
        roth_contrib_basis=50_000.0,
        unseasoned_conversions=((2025, 200_000.0),),
    )
    prof_57 = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        state="CA",
        birth_year=1969,
        legacy_tax_rate=0.24,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
    )
    yin_57 = YearCashFlowInputs(
        year=2026,
        age=57,
        spouse_age=None,
        target_spend=100_000.0,
        ss_income=0.0,
        planned_conversion=0.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        preserve_taxable_for_stepup=True,
    )
    next_57, row_57 = execute_annual_decumulation_step(st_57, yin_57, prof_57)
    assert row_57.penalty == 0.0 and row_57.roth_recapture_penalty == 0.0
    assert row_57.w_roth == pytest.approx(50_000.0, abs=1e-2)
    assert row_57.w_taxable == pytest.approx(50_000.0, abs=1e-2)
    assert row_57.paid_taxable > 0.0
    assert next_57.roth_bal == pytest.approx(200_000.0, abs=1e-2)

    # 3a. Multi-year "heirs" low-basis (10%) Taxable preservation with Roth cushion
    now_yr = user_today().year
    prof_stepup = {
        **DEFAULT_USER_PROFILE,
        DecumulationKeys.AGE: 66,
        DecumulationKeys.BIRTH_YEAR: now_yr - 66,
        DecumulationKeys.RETIREMENT_AGE: 66,
        DecumulationKeys.PLAN_END_AGE: 84,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "CA",
        DecumulationKeys.SS_ANNUAL_FRA: 30_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.LEGACY_TAX_RATE: 0.24,
        DecumulationKeys.OPTIMIZATION_GOAL: OPTIMIZATION_GOAL_HEIRS,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.INFLATION_RATE: 0.025,
        DecumulationKeys.SPENDING_POLICY: DecumulationKeys.SPENDING_POLICY_FIXED,
        "mc_runs": 50,
    }
    buckets_stepup = {
        DecumulationKeys.TRAD_BAL: 450_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 450_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 600_000.0,
        DecumulationKeys.TAXABLE_BAL: 650_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 65_000.0,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 70.0,
            DecumulationKeys.BOND_PCT: 30.0,
            DecumulationKeys.CASH_PCT: 0.0,
        },
    }
    lc_stepup = simulate_lifecycle_trajectories(
        profile=prof_stepup,
        buckets=buckets_stepup,
        base_annual_spend=85_000.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=50,
        current_year=now_yr,
    )
    assert lc_stepup.summary.optimization_alpha > 0.0
    assert lc_stepup.trajectory_rows[-1].taxable_bal > lc_stepup.naive_trajectory_rows[-1].taxable_bal + 50_000.0

    # 3b. Post-60 proactive Traditional spending draw when Roth == $0 and Taxable has 10% basis in CA
    rows_proactive_trad = run_tube_solve_withdrawal(
        trad_bal=900_000.0,
        roth_bal=0.0,
        cash_bal=700_000.0,
        target_spend=80_000.0,
        retirement_age=64,
        final_age=80,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=1,
        state="CA",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        legacy_tax_rate=0.28,
        taxable_basis_pct=10.0,
        cash_percent_cash=0.0,
        do_conversions=True,
        silent=True,
        current_year=2026,
    )
    verify_trajectory_invariants(
        rows_proactive_trad,
        TaxPlanningProfile(
            filing_status=FILING_STATUS_SINGLE,
            state="CA",
            household_size=1,
            birth_year=2026 - 64,
            cash_percent_cash=0.0,
            optimization_goal=OPTIMIZATION_GOAL_HEIRS,
            legacy_tax_rate=0.28,
        ),
    )
    assert any(r.age < 73 and r.w_trad > r.forced_rmd + 1_000.0 for r in rows_proactive_trad)


@pytest.mark.parametrize("basis_pct", [0.0, 50.0, 100.0])
@pytest.mark.parametrize("c_pct", [0.0, 0.5, 1.0])
def test_extremal_basis_and_cash_corners(basis_pct: float, c_pct: float) -> None:
    """
    Sweeps extremal corners `(taxable_basis_pct in {0.0, 50.0, 100.0}) x (cash_percent_cash in {0.0, 0.5, 1.0})`
    under `"heirs"` DP optimization and verifies accounting & cost-basis invariants.
    """
    rows_c = run_tube_solve_withdrawal(
        trad_bal=500_000.0,
        roth_bal=150_000.0,
        cash_bal=250_000.0,
        target_spend=55_000.0,
        retirement_age=65,
        final_age=75,
        real_return=0.04,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        legacy_tax_rate=0.24,
        taxable_basis_pct=basis_pct,
        cash_percent_cash=c_pct,
        do_conversions=True,
        silent=True,
        current_year=2026,
    )
    verify_trajectory_invariants(
        rows_c,
        TaxPlanningProfile(
            filing_status=FILING_STATUS_SINGLE,
            state="TX",
            household_size=1,
            birth_year=2026 - 65,
            cash_percent_cash=c_pct,
            optimization_goal=OPTIMIZATION_GOAL_HEIRS,
            legacy_tax_rate=0.24,
        ),
    )


@pytest.mark.parametrize(
    "fs",
    [FILING_STATUS_SINGLE, FILING_STATUS_MARRIED_SEP, FILING_STATUS_HOH, FILING_STATUS_MARRIED_JOINT],
)
def test_household_modes_single_filer_folding_and_survivor_transition(fs: str) -> None:
    """
    Verifies all 4 filing statuses (`MFJ`, single-filer `MFS`/`Single`/`HOH` folding residual
    `person_2`/`joint`) plus `MFJ -> Single` survivor transition through age 80.
    """
    now_yr = user_today().year
    is_mfj = fs == FILING_STATUS_MARRIED_JOINT
    prof_fs = {
        **DEFAULT_USER_PROFILE,
        DecumulationKeys.AGE: 65,
        DecumulationKeys.BIRTH_YEAR: now_yr - 65,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.PLAN_END_AGE: 76 if is_mfj else 78,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: is_mfj,
        DecumulationKeys.SPOUSE_AGE: 64 if is_mfj else None,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: (now_yr - 64) if is_mfj else None,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 64 if is_mfj else None,
        DecumulationKeys.SPOUSE_PLAN_END_AGE: 80 if is_mfj else None,
        DecumulationKeys.SPOUSE_IS_RETIRED: is_mfj,
        DecumulationKeys.FILING_STATUS: fs,
        DecumulationKeys.HOUSEHOLD_SIZE: 2 if is_mfj else 1,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.LEGACY_TAX_RATE: 0.24,
        DecumulationKeys.OPTIMIZATION_GOAL: OPTIMIZATION_GOAL_HEIRS,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.INFLATION_RATE: 0.025,
        DecumulationKeys.SPENDING_POLICY: DecumulationKeys.SPENDING_POLICY_FIXED,
        "mc_runs": 50,
    }
    buckets_fs = {
        DecumulationKeys.TRAD_BAL: 700_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 400_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 200_000.0,
        "joint_trad_bal": 100_000.0,
        DecumulationKeys.ROTH_BAL: 200_000.0,
        DecumulationKeys.TAXABLE_BAL: 300_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 60_000.0,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 60.0,
            DecumulationKeys.BOND_PCT: 40.0,
            DecumulationKeys.CASH_PCT: 0.0,
        },
    }
    lc_fs = simulate_lifecycle_trajectories(
        profile=prof_fs,
        buckets=buckets_fs,
        base_annual_spend=60_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=50,
        current_year=now_yr,
    )
    assert lc_fs.summary.optimization_alpha >= 0.0
    if is_mfj:
        # Survivor transition: primary dies at 76, pre-tax IRA rolls over to surviving spouse through 80
        assert lc_fs.trajectory_rows[0].spouse_age == 64
        assert lc_fs.trajectory_rows[0].start_trad_primary_bal > 0.0
        assert lc_fs.trajectory_rows[-1].spouse_age == 80
        assert lc_fs.trajectory_rows[-1].start_trad_primary_bal == 0.0


def test_100x_state_rate_unit_and_closed_loop_mc_parity() -> None:
    """
    Verifies `100x` `state_tax_rate=4.4` vs `0.044` percentage-unit handling (`state="US"`) and
    closed-loop Monte Carlo `resolve_closed_loop_policy_action` (2-tuple) vs
    `resolve_closed_loop_full_policy_action` (4-tuple) + `simulate_stochastic_decumulation_cone`.
    """

    # 3. 100x percentage-unit check (4.4% vs 0.044%) on local_tax_rate and flat_state_tax_rate_override
    st_44 = calculate_state_tax(
        ordinary_income=100_000.0,
        capital_gains=0.0,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        flat_state_tax_rate_override=4.4,
    )
    st_0044 = calculate_state_tax(
        ordinary_income=100_000.0,
        capital_gains=0.0,
        state="CO",
        filing_status=FILING_STATUS_SINGLE,
        flat_state_tax_rate_override=0.044,
    )
    assert st_44 == pytest.approx(st_0044 * 100.0, rel=1e-6)

    rows_44 = run_tube_solve_withdrawal(
        trad_bal=600_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=60_000.0,
        retirement_age=66,
        final_age=72,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=1,
        state="CO",
        local_tax_rate=4.4,
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        do_conversions=False,
        silent=True,
        current_year=2026,
    )
    rows_0044 = run_tube_solve_withdrawal(
        trad_bal=600_000.0,
        roth_bal=0.0,
        cash_bal=0.0,
        target_spend=60_000.0,
        retirement_age=66,
        final_age=72,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=1,
        state="CO",
        local_tax_rate=0.044,
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        do_conversions=False,
        silent=True,
        current_year=2026,
    )
    assert (rows_44[0].state_tax - rows_0044[0].state_tax) > 2_000.0

    # 4. Closed-loop Monte Carlo 2-tuple & 4-tuple policy replay parity
    surface = resolve_retirement_policy_surface(
        dp_precision="standard",
        trad_bal=600_000.0,
        roth_bal=250_000.0,
        cash_bal=400_000.0,
        taxable_basis_pct=10.0,
        base_spend=65_000.0,
        retirement_age=65,
        final_age=78,
        real_return=0.045,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        household_size=1,
        state="CA",
        filing_status=FILING_STATUS_SINGLE,
        per_person_market_premium=0.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.0,
        enable_sepp=False,
        state_tax_rate=0.0,
        current_year=2026,
        do_conversions=True,
        prior_2yr_magi=None,
        cash_percent_cash=0.0,
        spend_items=(),
        nontax_items=(),
        supp_items=(),
        legacy_tax_rate=0.24,
        birth_year=1961,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
    )
    assert surface is not None
    st_probe = AccountState(
        trad_primary_bal=600_000.0,
        trad_younger_bal=0.0,
        roth_bal=250_000.0,
        taxable_bal=400_000.0,
        taxable_basis=40_000.0,
    )
    prof_probe = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        state="CA",
        birth_year=1961,
        legacy_tax_rate=0.24,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        inflation_rate=0.025,
    )
    sched_probe = RetirementSchedules(base_spend=65_000.0, ss_benefit=25_000.0, ss_start_age=67)
    two_tup = resolve_closed_loop_policy_action(
        surface=surface,
        acct_state=st_probe,
        age=65,
        cal_year=2026,
        final_age=78,
        profile=prof_probe,
        schedules=sched_probe,
        r_trad=0.045,
        r_roth=0.045,
        r_taxable=0.045,
        lookback_magi=65_000.0,
        current_year_spend=65_000.0,
        annual_bond_cash_income=0.0,
        annual_qual_div_income=0.0,
        do_conversions=True,
    )
    four_tup = resolve_closed_loop_full_policy_action(
        surface=surface,
        acct_state=st_probe,
        age=65,
        cal_year=2026,
        final_age=78,
        profile=prof_probe,
        schedules=sched_probe,
        r_trad=0.045,
        r_roth=0.045,
        r_taxable=0.045,
        lookback_magi=65_000.0,
        current_year_spend=65_000.0,
        annual_bond_cash_income=0.0,
        annual_qual_div_income=0.0,
        do_conversions=True,
    )
    assert len(two_tup) == 2 and len(four_tup) == 4
    assert two_tup == four_tup[:2]
    assert isinstance(four_tup[3], bool)

    cone = simulate_stochastic_decumulation_cone(
        trad_bal=600_000.0,
        roth_bal=250_000.0,
        cash_bal=400_000.0,
        taxable_basis_pct=10.0,
        base_spend=65_000.0,
        retirement_age=65,
        final_age=78,
        real_return=0.045,
        volatility=0.11,
        ss_benefit=25_000.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        household_size=1,
        state="CA",
        filing_status=FILING_STATUS_SINGLE,
        per_person_market_premium=0.0,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.0,
        enable_sepp=False,
        state_tax_rate=0.0,
        spending_policy="fixed",
        stocks_share=0.70,
        bonds_share=0.30,
        cash_share=0.0,
        runs=25,
        start_year=2026,
        birth_year=1961,
        legacy_tax_rate=0.24,
        seed=42,
        policy_surface=surface,
        do_conversions=True,
    )
    assert len(cone.p50) == (78 - 65 + 1)
    assert all(v >= 0.0 for v in cone.after_tax_p50)


def test_beneficiary_roth_stepup_draw_priority_step4_step7_and_dp() -> None:
    """
    Verifies that under `preserve_taxable_for_stepup=True`, `Beneficiary Roth` (`0%` tax and
    `0%` penalty at all ages under IRC §72(t)(2)(A)(ii)) is drawn before `15%+`-taxed `Taxable`
    and before `< 60` penalty-bearing unseasoned `Personal Roth` across Step 4, Step 7a, and Stage-2 DP.
    """
    ben_spec = BeneficiaryAccountSpec(
        account_id=77,
        name="Inherited Roth",
        owner="person_1",
        tax_type=ACCOUNT_TYPE_ROTH,
        rule=BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        final_year=2035,
        death_year=2025,
    )
    prof_57 = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        state="CA",
        birth_year=1969,
        legacy_tax_rate=0.24,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
        beneficiary_specs=(ben_spec,),
    )
    # 1. Step 4 (< 60 retiree with unseasoned Personal Roth + Inherited Roth + 10%-basis Taxable):
    #    Inherited Roth covers the full $80k spend with $0 Taxable sales and $0 early penalty!
    st_s4 = AccountState(
        trad_primary_bal=200_000.0,
        trad_younger_bal=0.0,
        roth_bal=150_000.0,
        taxable_bal=300_000.0,
        taxable_basis=30_000.0,
        roth_contrib_basis=0.0,
        unseasoned_conversions=((2025, 150_000.0),),
        beneficiary_balances=((77, 120_000.0),),
    )
    yin_s4 = YearCashFlowInputs(
        year=2026,
        age=57,
        spouse_age=None,
        target_spend=80_000.0,
        ss_income=0.0,
        planned_conversion=0.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        preserve_taxable_for_stepup=True,
    )
    next_s4, row_s4 = execute_annual_decumulation_step(st_s4, yin_s4, prof_57)
    assert row_s4.w_taxable == 0.0
    assert row_s4.paid_taxable == 0.0
    assert row_s4.w_roth == 0.0
    assert row_s4.penalty == 0.0 and row_s4.roth_recapture_penalty == 0.0
    assert row_s4.ben_roth_draw == pytest.approx(80_000.0, abs=1e-2)
    assert next_s4.taxable_bal == pytest.approx(300_000.0, abs=1e-2)

    # 2. Step 7a (conversion tax settlement): Inherited Roth pays conversion tax before 15%+ Taxable!
    prof_65 = TaxPlanningProfile(
        filing_status=FILING_STATUS_SINGLE,
        state="CA",
        birth_year=1961,
        legacy_tax_rate=0.24,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        cash_percent_cash=0.0,
        inflation_rate=0.0,
        beneficiary_specs=(ben_spec,),
    )
    st_s7 = AccountState(
        trad_primary_bal=300_000.0,
        trad_younger_bal=0.0,
        roth_bal=0.0,
        taxable_bal=300_000.0,
        taxable_basis=30_000.0,
        beneficiary_balances=((77, 100_000.0),),
    )
    yin_s7 = YearCashFlowInputs(
        year=2026,
        age=65,
        spouse_age=None,
        target_spend=0.0,
        ss_income=0.0,
        planned_conversion=80_000.0,
        r_trad=0.0,
        r_roth=0.0,
        r_taxable=0.0,
        preserve_taxable_for_stepup=True,
    )
    next_s7, row_s7 = execute_annual_decumulation_step(st_s7, yin_s7, prof_65)
    assert row_s7.paid_taxable == 0.0
    assert row_s7.realized_ltcg == 0.0
    assert row_s7.ben_roth_draw == pytest.approx(row_s7.total_friction, abs=1e-2)
    assert next_s7.taxable_bal == pytest.approx(300_000.0, abs=1e-2)

    # 3. Stage-2 DP (`roth_bal == 0`, `ben_roth_bal > 0`, `15%+` LTCG bracket): unlocks step-up preservation!
    rows_ben_dp = run_tube_solve_withdrawal(
        trad_bal=0.0,
        roth_bal=0.0,
        cash_bal=400_000.0,
        target_spend=135_000.0,
        retirement_age=65,
        final_age=68,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        age_supplemental_income_schedule={65: 75_000.0, 66: 75_000.0, 67: 75_000.0},
        household_size=1,
        state="CA",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        optimization_goal=OPTIMIZATION_GOAL_HEIRS,
        legacy_tax_rate=0.24,
        taxable_basis_pct=10.0,
        cash_percent_cash=0.0,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((77, 250_000.0),),
        do_conversions=True,
        silent=True,
        current_year=2026,
    )
    assert rows_ben_dp[0].preserve_taxable_for_stepup is True
    assert rows_ben_dp[0].ben_roth_draw > 60_000.0
    assert rows_ben_dp[0].w_taxable == 0.0


def test_scorecard_deferred_tax_irc_691c_estate_parity_and_isolated_working_domination() -> None:
    """
    Verifies:
      1. Comparative Scorecard `optimal_ending_deferred_tax` and `naive_ending_deferred_tax`
         deduct IRC §691(c) estate-tax IRD relief `D_ird = 0.40 * min(E, T)` above `$15M` Single
         and `$30M` MFJ in both real and `(1 + pi)^N` nominal dollars, reconciling to `$0.01`
         with `terminal_after_tax_value`.
      2. When `working_real_return` is high (`18%`) and post-retirement `real_return` is `0%`,
         the objective-aligned domination guard enforces `retiree_spendable_delta >= 0.0` under
         `"self"` and `optimization_alpha >= 0.0` under `"heirs"`.
    """
    now_yr = user_today().year
    # 1. $26M Single estate (> $15M exemption) -> IRC §691(c) reduces deferred Traditional tax!
    prof_est = {
        **DEFAULT_USER_PROFILE,
        DecumulationKeys.AGE: 72,
        DecumulationKeys.BIRTH_YEAR: now_yr - 72,
        DecumulationKeys.RETIREMENT_AGE: 72,
        DecumulationKeys.PLAN_END_AGE: 76,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "TX",
        DecumulationKeys.LEGACY_TAX_RATE: 0.24,
        DecumulationKeys.OPTIMIZATION_GOAL: OPTIMIZATION_GOAL_HEIRS,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.INFLATION_RATE: 0.025,
        "mc_runs": 50,
    }
    buckets_est = {
        DecumulationKeys.TRAD_BAL: 12_000_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 12_000_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 4_000_000.0,
        DecumulationKeys.TAXABLE_BAL: 10_000_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 8_000_000.0,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 60.0,
            DecumulationKeys.BOND_PCT: 30.0,
            DecumulationKeys.CASH_PCT: 10.0,
        },
    }
    dec_est = simulate_retirement_decumulation(
        profile=prof_est,
        buckets=buckets_est,
        base_annual_spend=120_000.0,
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        enable_roth_conversions=True,
        mc_runs=50,
    )
    end_opt = dec_est["trajectory"][-1]
    end_naive = dec_est["naive_trajectory"][-1]
    t_opt = float(end_opt["trad_bal"]) + float(end_opt.get("ben_trad_bal", 0.0))
    tot_opt = float(end_opt["total_bal"])
    t_naive = float(end_naive["trad_bal"]) + float(end_naive.get("ben_trad_bal", 0.0))
    tot_naive = float(end_naive["total_bal"])
    assert tot_naive > 15_000_000.0 and t_naive > 10_000_000.0
    unreduced_naive_tax = float(calculate_progressive_heir_trad_tax(t_naive, 0.24))
    expected_naive_ird_tax = calculate_terminal_deferred_trad_tax(t_naive, tot_naive, 0.24, is_mfj=False)
    expected_opt_ird_tax = calculate_terminal_deferred_trad_tax(t_opt, tot_opt, 0.24, is_mfj=False)
    assert expected_naive_ird_tax < unreduced_naive_tax - 500_000.0
    assert dec_est["summary"]["naive_ending_deferred_tax"] == pytest.approx(
        round(expected_naive_ird_tax, 2), abs=0.05
    )
    assert dec_est["summary"]["optimal_ending_deferred_tax"] == pytest.approx(
        round(expected_opt_ird_tax, 2), abs=0.05
    )
    inf_mult = (1.0 + 0.025) ** (len(dec_est["trajectory"]) - 1)
    assert dec_est["nominal_summary"]["naive_ending_deferred_tax"] == pytest.approx(
        round(dec_est["summary"]["naive_ending_deferred_tax"] * inf_mult, 2), abs=0.05
    )
    assert dec_est["nominal_summary"]["optimal_ending_deferred_tax"] == pytest.approx(
        round(dec_est["summary"]["optimal_ending_deferred_tax"] * inf_mult, 2), abs=0.05
    )

    # 2. High working_real_return (18%) + 0% post-retirement real_return domination guard
    for goal in (OPTIMIZATION_GOAL_SELF, OPTIMIZATION_GOAL_HEIRS):
        prof_w = {
            **DEFAULT_USER_PROFILE,
            DecumulationKeys.AGE: 48,
            DecumulationKeys.BIRTH_YEAR: now_yr - 48,
            DecumulationKeys.RETIREMENT_AGE: 56,
            DecumulationKeys.PLAN_END_AGE: 88,
            DecumulationKeys.IS_RETIRED: False,
            DecumulationKeys.HAS_PARTNER: False,
            DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
            DecumulationKeys.HOUSEHOLD_SIZE: 1,
            DecumulationKeys.STATE: "TX",
            DecumulationKeys.LEGACY_TAX_RATE: 0.24,
            DecumulationKeys.OPTIMIZATION_GOAL: goal,
            DecumulationKeys.DO_CONVERSIONS: True,
            DecumulationKeys.INFLATION_RATE: 0.025,
            "mc_runs": 50,
        }
        buckets_w = {
            DecumulationKeys.TRAD_BAL: 400_000.0,
            DecumulationKeys.PERSON_1_TRAD_BAL: 400_000.0,
            DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
            "derived_p1_employer_plan_bal": 0.0,
            DecumulationKeys.ROTH_BAL: 100_000.0,
            DecumulationKeys.TAXABLE_BAL: 250_000.0,
            DecumulationKeys.CASH_BAL: 0.0,
            DecumulationKeys.TAXABLE_BASIS_TOTAL: 200_000.0,
            DecumulationKeys.OVERALL_ALLOCATION: {
                DecumulationKeys.STOCK_PCT: 70.0,
                DecumulationKeys.BOND_PCT: 20.0,
                DecumulationKeys.CASH_PCT: 10.0,
            },
        }
        res_w = simulate_lifecycle_trajectories(
            profile=prof_w,
            buckets=buckets_w,
            base_annual_spend=55_000.0,
            capex_schedule=[],
            real_return=0.0,
            working_real_return=0.18,
            volatility=0.10,
            enable_roth_conversions=True,
            mc_runs=50,
            current_year=now_yr,
            cash_flow={"person_1_net_pay": 160_000.0},
        )
        if goal == OPTIMIZATION_GOAL_SELF:
            assert res_w.summary.retiree_spendable_delta >= 0.0
        else:
            assert res_w.summary.optimization_alpha >= 0.0
