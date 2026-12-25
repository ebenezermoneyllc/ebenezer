"""
Reverse Solver-Parameter Exposure Contract & Bellman DP Optimization Goal Tests.

1. Enforces a bidirectional AST + `inspect.signature` contract between
   `run_tube_solve_withdrawal` (`dp_backward_optimizer.py`) and `cached_retirement_solve`
   (`decumulation_cache.py`) so no solver parameter can be silently dropped or hardcoded to
   a constant literal in production lifecycle runs.
2. Verifies mathematical ground truth across `optimization_goal` (`'self'`, `'heirs'`,
   `'roth_bequest'`), `Retiree Spendable Value`, and stateless `GET /api/dashboard` overrides.
"""
from ebenezer.finance.date_utils import user_today

import ast
import inspect
from pathlib import Path
from typing import Dict, FrozenSet

from fastapi.testclient import TestClient
import pytest

from tests._ast_repo_cache import get_cached_python_ast_and_source
from ebenezer.config import (
    DEFAULT_OPTIMIZATION_GOAL,
    DecumulationKeys,
    InvalidInputError,
    OPTIMIZATION_GOAL_HEIRS,
    OPTIMIZATION_GOAL_ROTH_BEQUEST,
    OPTIMIZATION_GOAL_SELF,
)
from ebenezer.database import export_backup_dict, import_backup_dict
from ebenezer.datafile_manager import resolve_active_db_path
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_cache import cached_retirement_solve
from ebenezer.finance.decumulation_models import normalize_optimization_goal
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_common import (
    ROTH_BEQUEST_TRAD_PENALTY,
    resolve_dp_terminal_valuation,
)
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.tax_engine import (
    FILING_STATUS_SINGLE,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)
from ebenezer.main import app

REPO_ROOT = Path(__file__).resolve().parent.parent
DECUMULATION_CACHE_PATH = REPO_ROOT / "ebenezer" / "finance" / "decumulation_cache.py"

WIRED_SOLVER_PARAMS: FrozenSet[str] = frozenset(
    {
        "trad_bal",
        "roth_bal",
        "cash_bal",
        "target_spend",
        "retirement_age",
        "final_age",
        "real_return",
        "ss_benefit",
        "ss_benefit_start_age",
        "spouse_ss_benefit",
        "spouse_ss_start_age",
        "ss_pia_1",
        "ss_pia_2",
        "household_size",
        "state",
        "filing_status",
        "market_premium",
        "spouse_age_diff",
        "younger_spouse_trad_share",
        "do_conversions",
        "cash_percent_cash",
        "avoid_medicaid_for_non_seniors",
        "optimization_goal",
        "legacy_tax_rate",
        "enable_sepp",
        "taxable_basis_pct",
        "state_tax_rate",
        "inflation_rate",
        "current_year",
        "age_spend_schedule",
        "age_nontaxable_inflow_schedule",
        "age_supplemental_income_schedule",
        "prior_2yr_magi",
        "prior_1yr_magi",
        "birth_year",
        "spouse_birth_year",
        "extend_senior_bonus",
        "primary_end_age",
        "spouse_end_age",
        "initial_primary_sepp",
        "initial_spouse_sepp",
        "initial_primary_rmd_base",
        "initial_younger_rmd_base",
        "taxable_interest_yield_rate",
        "spending_policy",
        "swr_adjustment",
        "change_cap_upper",
        "change_cap_lower",
        "withdrawal_floor",
        "beneficiary_specs",
        "initial_ben_balances",
        "initial_ben_rmd_bases",
        "age_qcd_schedule",
        "primary_qcd_ineligible_share",
        "younger_qcd_ineligible_share",
        "initial_primary_qcd_ytd",
        "initial_younger_qcd_ytd",
        "initial_primary_rmd_ytd",
        "initial_younger_rmd_ytd",
        "initial_primary_emp_rmd_base",
        "initial_younger_emp_rmd_base",
        "initial_primary_emp_rmd_ytd",
        "initial_younger_emp_rmd_ytd",
        "initial_primary_roth_converted_ytd",
        "initial_younger_roth_converted_ytd",
        "initial_primary_sepp_ytd",
        "initial_younger_sepp_ytd",
        "primary_is_person_2",
        "local_tax_rate",
        "flat_state_tax_rate_override",
        "future_state",
        "future_state_year",
        "schedule_a",
        "schedule_a_by_year",
        "extend_salt_cap",
        "asset_location_mode",
        "w_stock",
        "w_bond",
        "w_cash",
        "r_bond",
        "r_cash",
        "y_bond",
        "y_cash",
        "y_stock_div",
        "initial_roth_contrib_basis",
        "initial_unseasoned_conversions",
        "initial_hsa_bal",
        "age_medical_spend_schedule",
        "dp_precision",
    }
)

DOCUMENTED_INTERNAL_SOLVER_PARAMS: Dict[str, str] = {
    "silent": "Internal CLI table-print flag; production runs always stay quiet via default True.",
    "supplemental_income": (
        "Scalar convenience input superseded in lifecycle production by age_supplemental_income_schedule."
    ),
    "supplemental_income_start_age": (
        "Scalar window start superseded in lifecycle production by age_supplemental_income_schedule."
    ),
    "supplemental_income_end_age": (
        "Scalar window end superseded in lifecycle production by age_supplemental_income_schedule."
    ),
    "grid_max_trad": "Internal Stage-1 3D tensor upper bound auto-scaled from projected household wealth.",
    "grid_max_roth": "Internal Stage-1 3D tensor upper bound auto-scaled from projected household wealth.",
    "grid_max_cash": "Internal Stage-1 3D tensor upper bound auto-scaled from projected household wealth.",
    "grid_step_trad": "Internal Stage-1 3D tensor discretization step auto-scaled from grid bounds.",
    "grid_step_roth": "Internal Stage-1 3D tensor discretization step auto-scaled from grid bounds.",
    "grid_step_cash": "Internal Stage-1 3D tensor discretization step auto-scaled from grid bounds.",
    "corridor_half_width": "Internal Stage-2 local tube refinement half-width around Stage-1 macro policy.",
    "corridor_step_size": "Internal Stage-2 local tube refinement dollar step size.",
    "verify_alpha_domination": "Internal Stage-2 zero-conversion naive domination guard toggle (default True).",
    "precomputed_4d_window": "Optional precomputed 4D Beneficiary IRA tensor cache for direct solver callers.",
    "user_timezone": (
        "Fallback IANA time zone when direct solver callers omit current_year; production passes explicit user_today(user_timezone).year via current_year."
    ),
    "cancel_check": (
        "Optional per-age cooperative cancellation callback; production binds thread-local cancellation_scope across LRU cache boundaries."
    ),
    "emit_progress": (
        "Optional per-age determinate progress flag; production activates per-age progress via cancellation_scope(emit_dp_progress=True) on explicit high passes."
    ),
}


def test_reverse_solver_parameter_exposure_contract():
    """
    Ensures every parameter of `run_tube_solve_withdrawal` is partitioned into either
    `WIRED_SOLVER_PARAMS` (dynamically passed in `cached_retirement_solve` with zero
    `ast.Constant` hardcodes) or `DOCUMENTED_INTERNAL_SOLVER_PARAMS`, and confirms
    dead `final_tax_rate` is permanently removed.
    """
    sig = inspect.signature(run_tube_solve_withdrawal)
    actual_params = set(sig.parameters.keys())
    assert "final_tax_rate" not in actual_params

    internal_params = set(DOCUMENTED_INTERNAL_SOLVER_PARAMS.keys())
    overlap = WIRED_SOLVER_PARAMS & internal_params
    assert not overlap, f"Parameters cannot be both wired and internal: {sorted(overlap)}"

    expected_union = WIRED_SOLVER_PARAMS | internal_params
    unclassified = actual_params - expected_union
    stale = expected_union - actual_params
    assert not unclassified, (
        f"New run_tube_solve_withdrawal parameter(s) {sorted(unclassified)} must be wired end-to-end "
        f"through cached_retirement_solve -> user_profile -> UI or documented in DOCUMENTED_INTERNAL_SOLVER_PARAMS."
    )
    assert not stale, f"Stale parameter(s) in contract registry no longer on solver: {sorted(stale)}"

    for p_name, reason in DOCUMENTED_INTERNAL_SOLVER_PARAMS.items():
        assert isinstance(reason, str) and len(reason.strip()) >= 15, f"Missing rationale for {p_name}"

    cache_sig = inspect.signature(cached_retirement_solve.__wrapped__)
    assert "optimization_goal" in cache_sig.parameters

    _, tree = get_cached_python_ast_and_source(DECUMULATION_CACHE_PATH)
    cached_fn_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "cached_retirement_solve"
        ),
        None,
    )
    assert cached_fn_node is not None, "Could not find cached_retirement_solve in decumulation_cache.py"

    solver_calls = [
        sub
        for sub in ast.walk(cached_fn_node)
        if isinstance(sub, ast.Call)
        and (
            (isinstance(sub.func, ast.Name) and sub.func.id == "run_tube_solve_withdrawal")
            or (isinstance(sub.func, ast.Attribute) and sub.func.attr == "run_tube_solve_withdrawal")
        )
    ]
    assert len(solver_calls) == 1, f"Expected exactly 1 run_tube_solve_withdrawal call, found {len(solver_calls)}"
    call = solver_calls[0]
    assert len(call.args) == 0, "Pass all run_tube_solve_withdrawal arguments by keyword in cached_retirement_solve"

    passed_kwargs = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    missing_wired = WIRED_SOLVER_PARAMS - set(passed_kwargs.keys())
    unexpected_wired = set(passed_kwargs.keys()) - WIRED_SOLVER_PARAMS
    assert not missing_wired, f"cached_retirement_solve failed to wire solver params: {sorted(missing_wired)}"
    assert not unexpected_wired, (
        f"cached_retirement_solve passed undocumented/internal solver params: {sorted(unexpected_wired)}"
    )

    hardcoded_constants = [
        kw_name for kw_name, val_node in passed_kwargs.items() if isinstance(val_node, ast.Constant)
    ]
    assert not hardcoded_constants, (
        f"Wired solver params in cached_retirement_solve must NOT be hardcoded ast.Constant literals: "
        f"{sorted(hardcoded_constants)}"
    )


def test_normalize_optimization_goal_and_terminal_valuation_math():
    """Tests strict vs non-strict validation and exact terminal valuation weights across all 3 goals."""
    assert DEFAULT_OPTIMIZATION_GOAL == "heirs"
    assert normalize_optimization_goal(None, strict=False) == "heirs"
    assert normalize_optimization_goal("   ", strict=False) == "heirs"
    assert normalize_optimization_goal("SELF", strict=True) == "self"
    assert normalize_optimization_goal(" heirs ", strict=True) == "heirs"
    assert normalize_optimization_goal("Roth_Bequest", strict=True) == "roth_bequest"

    with pytest.raises(InvalidInputError):
        normalize_optimization_goal(None, strict=True)
    with pytest.raises(InvalidInputError):
        normalize_optimization_goal("   ", strict=True)

    for bad in ("invalid_goal", "estate", True, False, 123, ["heirs"]):
        with pytest.raises(InvalidInputError):
            normalize_optimization_goal(bad, strict=False)
        with pytest.raises(InvalidInputError):
            normalize_optimization_goal(bad, strict=True)

    r = 0.05
    leg = 0.24
    g_self, trad_self, roth_self = resolve_dp_terminal_valuation(r, leg, optimization_goal="self")
    assert g_self == OPTIMIZATION_GOAL_SELF
    assert trad_self == 0.0
    assert roth_self == 1.0
    assert terminal_after_tax_value(
        400_000.0, 250_000.0, 150_000.0, trad_self, roth_self,
        progressive_heir_tax=False, include_estate_tax=False,
    ) == pytest.approx(800_000.0)

    g_self_eff, trad_self_eff, roth_self_eff = resolve_dp_terminal_valuation(
        r, leg, optimization_goal="self", retiree_eff_tax_rate=0.165
    )
    assert g_self_eff == OPTIMIZATION_GOAL_SELF
    assert trad_self_eff == pytest.approx(0.165)
    assert roth_self_eff == 1.0
    assert terminal_after_tax_value(
        400_000.0, 250_000.0, 150_000.0, trad_self_eff, roth_self_eff,
        progressive_heir_tax=False, include_estate_tax=False,
    ) == pytest.approx(400_000.0 * (1.0 - 0.165) + 250_000.0 + 150_000.0)

    g_heirs, trad_heirs, roth_heirs = resolve_dp_terminal_valuation(r, leg, optimization_goal="heirs")
    assert g_heirs == OPTIMIZATION_GOAL_HEIRS
    assert trad_heirs == pytest.approx(0.24)
    assert roth_heirs == pytest.approx(float(roth_inheritance_value_factor(r, 0.24, years=10)))
    assert roth_heirs > 1.0

    g_beq, trad_beq, roth_beq = resolve_dp_terminal_valuation(r, leg, optimization_goal="roth_bequest")
    assert g_beq == OPTIMIZATION_GOAL_ROTH_BEQUEST
    assert trad_beq == pytest.approx(ROTH_BEQUEST_TRAD_PENALTY)
    assert roth_beq == pytest.approx(
        float(roth_inheritance_value_factor(r, ROTH_BEQUEST_TRAD_PENALTY, years=10))
    )


def _retiree_fixture_inputs(goal: str, *, dollars_mode: str = "real"):
    now_yr = user_today().year
    age = 65
    profile = {
        DecumulationKeys.PERSON_1_NAME: "Alex",
        DecumulationKeys.AGE: age,
        DecumulationKeys.BIRTH_YEAR: now_yr - age,
        DecumulationKeys.RETIREMENT_AGE: age,
        DecumulationKeys.PLAN_END_AGE: 82,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: FILING_STATUS_SINGLE,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "TX",
        DecumulationKeys.STATE_TAX_RATE: 0.0,
        DecumulationKeys.SS_ANNUAL_FRA: 0.0,
        DecumulationKeys.SS_CLAIM_AGE: 70,
        DecumulationKeys.PENSION_ANNUAL: 0.0,
        DecumulationKeys.PENSION_START_AGE: 65,
        DecumulationKeys.PENSION_END_AGE: 82,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 0.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 40_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 40_000.0,
        DecumulationKeys.LEGACY_TAX_RATE: 0.12,
        DecumulationKeys.OPTIMIZATION_GOAL: goal,
        DecumulationKeys.DO_CONVERSIONS: True,
        DecumulationKeys.ENABLE_SEPP: False,
        DecumulationKeys.EXTEND_SENIOR_BONUS: False,
        DecumulationKeys.INFLATION_RATE: 0.025,
        DecumulationKeys.PROJECTION_DOLLARS_MODE: dollars_mode,
        DecumulationKeys.SPENDING_POLICY: DecumulationKeys.SPENDING_POLICY_FIXED,
    }
    buckets = {
        DecumulationKeys.TRAD_BAL: 600_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 600_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 50_000.0,
        DecumulationKeys.TAXABLE_BAL: 1_000_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 950_000.0,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 60.0,
            DecumulationKeys.BOND_PCT: 30.0,
            DecumulationKeys.CASH_PCT: 10.0,
        },
    }
    return now_yr, profile, buckets


def test_three_optimization_goals_produce_distinct_trajectories_and_retiree_spendable_math():
    """
    Verifies end-to-end differentiation across `'self'`, `'heirs'`, and `'roth_bequest'`
    plus ground-truth `Retiree Spendable Value` in both real and `(1 + pi)^N` nominal summaries.
    """
    now_yr, prof_self, buckets = _retiree_fixture_inputs("self")
    _, prof_heirs, _ = _retiree_fixture_inputs("heirs")
    _, prof_beq, _ = _retiree_fixture_inputs("roth_bequest")

    res_self = simulate_lifecycle_trajectories(
        profile=prof_self,
        buckets=buckets,
        base_annual_spend=42_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=25,
        current_year=now_yr,
    )
    res_heirs = simulate_lifecycle_trajectories(
        profile=prof_heirs,
        buckets=buckets,
        base_annual_spend=42_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=25,
        current_year=now_yr,
    )
    res_beq = simulate_lifecycle_trajectories(
        profile=prof_beq,
        buckets=buckets,
        base_annual_spend=42_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=25,
        current_year=now_yr,
    )

    assert res_self.summary.optimization_goal == "self"
    assert res_heirs.summary.optimization_goal == "heirs"
    assert res_beq.summary.optimization_goal == "roth_bequest"

    # 1. Roth bequest eliminates Traditional IRA balance while reporting heir wealth at actual 12% legacy_tax_rate
    beq_last = res_beq.trajectory_rows[-1]
    heirs_last = res_heirs.trajectory_rows[-1]
    self_last = res_self.trajectory_rows[-1]
    assert beq_last.trad_bal < 1_000.0
    assert beq_last.trad_bal < heirs_last.trad_bal < self_last.trad_bal
    assert (
        res_beq.summary.total_roth_conversions
        > res_heirs.summary.total_roth_conversions
        > res_self.summary.total_roth_conversions
    )

    hvf_actual = float(roth_inheritance_value_factor(0.05, 0.12, years=10))
    for res_obj in (res_self, res_heirs, res_beq):
        opt_end = res_obj.trajectory_rows[-1]
        naive_end = res_obj.naive_trajectory_rows[-1]
        exp_heir_opt = round(
            float(
                terminal_after_tax_value(
                    opt_end.trad_bal + opt_end.ben_trad_bal,
                    opt_end.roth_bal + opt_end.ben_roth_bal,
                    opt_end.taxable_bal,
                    0.12,
                    hvf_actual,
                )
            ),
            2,
        )
        exp_heir_naive = round(
            float(
                terminal_after_tax_value(
                    naive_end.trad_bal + naive_end.ben_trad_bal,
                    naive_end.roth_bal + naive_end.ben_roth_bal,
                    naive_end.taxable_bal,
                    0.12,
                    hvf_actual,
                )
            ),
            2,
        )
        assert res_obj.summary.terminal_wealth_optimal == pytest.approx(exp_heir_opt, abs=0.02)
        assert res_obj.summary.terminal_wealth_naive == pytest.approx(exp_heir_naive, abs=0.02)

        # Ground-truth Retiree Spendable Value verification
        naive_rows = res_obj.naive_trajectory_rows
        tot_inc_tax = sum(r.fed_tax + r.state_tax for r in naive_rows)
        tot_magi = sum(r.magi for r in naive_rows)
        exp_ret_rate = min(0.37, max(0.0, tot_inc_tax / tot_magi)) if tot_magi > 1.0 else 0.0
        exp_ret_opt = round(
            (opt_end.trad_bal + opt_end.ben_trad_bal) * (1.0 - exp_ret_rate)
            + (opt_end.roth_bal + opt_end.ben_roth_bal)
            + opt_end.taxable_bal,
            2,
        )
        exp_ret_naive = round(
            (naive_end.trad_bal + naive_end.ben_trad_bal) * (1.0 - exp_ret_rate)
            + (naive_end.roth_bal + naive_end.ben_roth_bal)
            + naive_end.taxable_bal,
            2,
        )
        assert res_obj.summary.retiree_spendable_optimal == pytest.approx(exp_ret_opt, abs=0.02)
        assert res_obj.summary.retiree_spendable_naive == pytest.approx(exp_ret_naive, abs=0.02)
        assert res_obj.summary.retiree_spendable_delta == pytest.approx(
            round(exp_ret_opt - exp_ret_naive, 2), abs=0.02
        )
        assert res_obj.summary.retiree_eff_tax_rate_pct == pytest.approx(
            round(exp_ret_rate * 100.0, 1), abs=0.1
        )

    # 2. Under 'heirs', heir optimization_alpha >= 0 and beats 'self' / 'roth_bequest' on heir utility
    assert res_heirs.summary.optimization_alpha >= 0.0
    assert res_heirs.summary.terminal_wealth_optimal >= res_self.summary.terminal_wealth_optimal - 1.0
    assert res_heirs.summary.terminal_wealth_optimal >= res_beq.summary.terminal_wealth_optimal - 1.0

    # 3. Under 'self', terminal gross wealth (T + R + C) and Retiree Spendable Value beat 'roth_bequest'
    assert self_last.total_bal >= heirs_last.total_bal - 1.0
    assert self_last.total_bal > beq_last.total_bal
    assert res_self.summary.retiree_spendable_optimal > res_beq.summary.retiree_spendable_optimal
    assert res_beq.summary.optimization_alpha == pytest.approx(
        round(res_beq.summary.terminal_wealth_optimal - res_beq.summary.terminal_wealth_naive, 2),
        abs=0.02,
    )

    # 3b. When legacy_tax_rate = 0.0 (e.g. 0%-bracket heir) and optimization_goal = 'roth_bequest',
    #     the lifecycle domination guard preserves the Roth bequest plan and reports signed negative heir alpha.
    prof_zero_heir_beq = {**prof_beq, DecumulationKeys.LEGACY_TAX_RATE: 0.0}
    res_zero_heir_beq = simulate_lifecycle_trajectories(
        profile=prof_zero_heir_beq,
        buckets=buckets,
        base_annual_spend=42_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=20,
        current_year=now_yr,
    )
    assert res_zero_heir_beq.trajectory_rows[-1].trad_bal < 1_000.0
    assert res_zero_heir_beq.summary.optimization_alpha < 0.0
    assert res_zero_heir_beq.summary.optimization_alpha == pytest.approx(
        round(
            res_zero_heir_beq.summary.terminal_wealth_optimal
            - res_zero_heir_beq.summary.terminal_wealth_naive,
            2,
        ),
        abs=0.02,
    )

    # 4. Nominal scaling preserves Retiree Spendable Value and optimization_goal
    dec_ui = simulate_retirement_decumulation(
        profile=prof_beq,
        buckets=buckets,
        base_annual_spend=42_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=20,
    )
    real_sum = dec_ui["summary"]
    nom_sum = dec_ui["nominal_summary"]
    n_steps = len(dec_ui["trajectory"]) - 1
    inf_mult = (1.0 + 0.025) ** n_steps
    assert nom_sum["optimization_goal"] == "roth_bequest"
    assert nom_sum["retiree_eff_tax_rate_pct"] == pytest.approx(real_sum["retiree_eff_tax_rate_pct"])
    assert nom_sum["retiree_spendable_optimal"] == pytest.approx(
        round(real_sum["retiree_spendable_optimal"] * inf_mult, 2), abs=0.05
    )
    assert nom_sum["retiree_spendable_naive"] == pytest.approx(
        round(real_sum["retiree_spendable_naive"] * inf_mult, 2), abs=0.05
    )
    assert nom_sum["retiree_spendable_delta"] == pytest.approx(
        round(nom_sum["retiree_spendable_optimal"] - nom_sum["retiree_spendable_naive"], 2),
        abs=0.02,
    )


def test_dashboard_stateless_query_overrides_and_profile_persistence():
    """
    Verifies `GET /api/dashboard` stateless query overrides (`optimization_goal`,
    `retirement_return_basis`, `return_haircut`) never mutate SQLite, `user_profile`, or
    `state_revision`, while `PATCH /api/profile` and `ebenezer_backup_v1` persist cleanly.
    """
    with TestClient(app) as client:
        # Load demo dataset so accounts/Traditional IRA balances are non-trivial
        r_demo = client.post("/api/datafiles/load-demo")
        assert r_demo.status_code == 200

        prof_before = client.get("/api/profile").json()
        rev_before = int(client.get("/api/state/revision").json()["state_revision"])
        assert prof_before["optimization_goal"] == "heirs"

        base_dash = client.get("/api/dashboard").json()
        assert base_dash["active_profile_overrides"] == {}
        assert base_dash["user_profile"]["optimization_goal"] == "heirs"
        assert base_dash["widgets"]["decumulation_tax_projection"]["summary"]["optimization_goal"] == "heirs"

        ovr_dash_resp = client.get(
            "/api/dashboard",
            params={
                "optimization_goal": "roth_bequest",
                "retirement_return_basis": "permanent_portfolio",
                "return_haircut": "-2%",
            },
        )
        assert ovr_dash_resp.status_code == 200
        ovr_dash = ovr_dash_resp.json()
        assert ovr_dash["active_profile_overrides"] == {
            "optimization_goal": "roth_bequest",
            "retirement_return_basis": "permanent_portfolio",
            "return_haircut": "-2%",
        }
        # Saved user_profile in response AND SQLite must remain untouched!
        assert ovr_dash["user_profile"]["optimization_goal"] == "heirs"
        assert ovr_dash["user_profile"]["retirement_return_basis"] == prof_before["retirement_return_basis"]
        assert ovr_dash["user_profile"]["return_haircut"] == prof_before["return_haircut"]
        assert ovr_dash["plan_assumptions"]["optimization_goal"] == "roth_bequest"
        assert ovr_dash["retirement_basis"]["basis_id"] == "permanent_portfolio"
        assert ovr_dash["retirement_basis"]["applied_return_haircut_label"] == "-2%"
        assert (
            ovr_dash["widgets"]["decumulation_tax_projection"]["summary"]["optimization_goal"]
            == "roth_bequest"
        )

        prof_after_ovr = client.get("/api/profile").json()
        rev_after_ovr = int(client.get("/api/state/revision").json()["state_revision"])
        assert prof_after_ovr["version"] == prof_before["version"]
        assert prof_after_ovr["optimization_goal"] == "heirs"
        assert rev_after_ovr == rev_before

        # Invalid query override parameters must return HTTP 400
        for bad_params in (
            {"optimization_goal": "unknown_goal"},
            {"optimization_goal": ""},
            {"retirement_return_basis": "not_a_portfolio"},
            {"return_haircut": "-99%"},
        ):
            r_bad = client.get("/api/dashboard", params=bad_params)
            assert r_bad.status_code == 400

        # Persistent PATCH /api/profile + backup round-trip
        r_patch = client.patch(
            "/api/profile",
            json={
                "optimization_goal": "self",
                "expected_version": prof_before["version"],
            },
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()
        assert patched["optimization_goal"] == "self"
        assert patched["version"] == prof_before["version"] + 1
        assert int(client.get("/api/state/revision").json()["state_revision"]) > rev_before

        active_db = resolve_active_db_path()
        exported = export_backup_dict(db_path=active_db)
        assert exported["tables"]["user_profile"][0]["optimization_goal"] == "self"

        # Invalid optimization_goal in backup JSON must fail validation
        bad_backup = {
            **exported,
            "tables": {
                **exported["tables"],
                "user_profile": [{**exported["tables"]["user_profile"][0], "optimization_goal": "bogus"}],
            },
        }
        with pytest.raises(ValueError, match="optimization_goal"):
            import_backup_dict(bad_backup, db_path=active_db)
