"""
Unit, Differential Oracle, API, What-If & 4-Mode Backup Round-Trip Tests for the
3-Mode Retirement Planning Solver (`retirement_planning_mode`: `fixed_both` | `solve_age` | `solve_spend`).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient
import pytest

from sample_fixtures import load_sample_file
from ebenezer.capex_engine import build_lumpy_capex_schedule
from ebenezer.config import (
    DEFAULT_RETIREMENT_PLANNING_MODE,
    DEFAULT_USER_PROFILE,
    RETIREMENT_PLANNING_MODE_FIXED_BOTH,
    RETIREMENT_PLANNING_MODE_SOLVE_AGE,
    RETIREMENT_PLANNING_MODE_SOLVE_SPEND,
    VALID_RETIREMENT_PLANNING_MODES,
    build_frontend_defaults_payload,
)
from ebenezer.database import (
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    export_backup_dict,
    get_system_state,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_capex_items,
    update_user_profile,
)
from ebenezer.datafile_manager import switch_datafile
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation import (
    resolve_retirement_planning_mode,
    simulate_retirement_decumulation,
)
from ebenezer.finance.decumulation_models import normalize_retirement_planning_mode
from ebenezer.finance.lifecycle import (
    compute_lifecycle_telemetry,
    resolve_retirement_planning_mode as lifecycle_resolve_retirement_planning_mode,
)
from ebenezer.finance.plan_assumptions import build_plan_assumptions
from ebenezer.finance.time_to_fi_engine import evaluate_accumulation_readiness
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded


def _base_solver_profile(now_year: int = 2026) -> Dict[str, Any]:
    prof = dict(DEFAULT_USER_PROFILE)
    prof.update(
        {
            "birth_year": now_year - 42,
            "age": 42,
            "retirement_age": 60,
            "plan_end_age": 92,
            "is_retired": 0,
            "has_partner": 1,
            "spouse_birth_year": now_year - 39,
            "spouse_age": 39,
            "spouse_retirement_age": 57,
            "spouse_plan_end_age": 92,
            "spouse_is_retired": 0,
            "filing_status": "married_filing_jointly",
            "household_size": 2,
            "state": "CO",
            "state_tax_rate": 4.4,
            "retirement_planning_mode": "fixed_both",
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 80000.0,
            "swr_target_pct": 4.0,
            "inflation_rate": 0.025,
            "mc_runs": 120,
            "spending_policy": "fixed",
            "do_conversions": 1,
            "user_timezone": "America/New_York",
        }
    )
    return prof


def _base_solver_buckets(
    *,
    cash: float = 40000.0,
    taxable: float = 260000.0,
    taxable_basis_pct: float = 60.0,
    trad_p1: float = 300000.0,
    trad_p2: float = 200000.0,
    roth_p1: float = 120000.0,
    roth_p2: float = 80000.0,
) -> Dict[str, Any]:
    trad_total = trad_p1 + trad_p2
    roth_total = roth_p1 + roth_p2
    total_nw = cash + taxable + trad_total + roth_total
    return {
        "cash_bal": cash,
        "taxable_bal": taxable,
        "taxable_basis_total": round(taxable * (taxable_basis_pct / 100.0), 2),
        "taxable_basis_pct": taxable_basis_pct,
        "trad_bal": trad_total,
        "roth_bal": roth_total,
        "hsa_bal": 0.0,
        "illiquid_bal": 0.0,
        "liability_bal": 0.0,
        "total_net_worth": total_nw,
        "liquid_net_worth": total_nw,
        "person_1_trad_bal": trad_p1,
        "person_2_trad_bal": trad_p2,
        "joint_trad_bal": 0.0,
        "person_1_roth_bal": roth_p1,
        "person_2_roth_bal": roth_p2,
        "joint_roth_bal": 0.0,
        "beneficiary_accounts": [],
        "overall_allocation": {"stock_pct": 75.0, "bond_pct": 20.0, "cash_pct": 5.0},
    }


def _base_solver_cash_flow(
    *,
    annual_savings: float = 45000.0,
    normalized_spend: float = 80000.0,
    amortized_capex: float = 0.0,
    ongoing_delta: float = 0.0,
) -> Dict[str, Any]:
    core_spend = max(0.0, normalized_spend - amortized_capex - ongoing_delta)
    return {
        "normalized_annual_inflow": normalized_spend + annual_savings,
        "effective_annual_income": normalized_spend + annual_savings,
        "normalized_annual_outflow": core_spend,
        "core_annual_spend": core_spend,
        "amortized_capex_annual": amortized_capex,
        "active_ongoing_spend_delta": ongoing_delta,
        "true_normalized_annual_run_rate": normalized_spend,
        "normalized_retirement_annual_spend": normalized_spend,
        "annual_savings": annual_savings,
        "savings_rate_pct": 36.0,
        "inflow_breakdown": {
            "earned_income": normalized_spend + annual_savings,
            "social_security": 0.0,
            "pension": 0.0,
            "investment_cash": 0.0,
            "other_inflow": 0.0,
        },
        "annual_trad_contrib": 23000.0,
        "annual_roth_hsa_contrib": 14000.0,
    }


def test_normalize_retirement_planning_mode_strict_and_lenient() -> None:
    assert VALID_RETIREMENT_PLANNING_MODES == ("fixed_both", "solve_age", "solve_spend")
    assert DEFAULT_RETIREMENT_PLANNING_MODE == "fixed_both"
    assert DEFAULT_USER_PROFILE["retirement_planning_mode"] == "fixed_both"
    assert resolve_retirement_planning_mode is lifecycle_resolve_retirement_planning_mode

    defaults_payload = build_frontend_defaults_payload()
    assert defaults_payload["valid_retirement_planning_modes"] == [
        "fixed_both",
        "solve_age",
        "solve_spend",
    ]
    assert defaults_payload["default_user_profile"]["retirement_planning_mode"] == "fixed_both"

    for blank in (None, "", "   ", "\t\n"):
        assert normalize_retirement_planning_mode(blank, strict=True) == "fixed_both"
        assert normalize_retirement_planning_mode(blank, strict=False) == "fixed_both"

    assert normalize_retirement_planning_mode("fixed_both", strict=True) == "fixed_both"
    assert normalize_retirement_planning_mode("  SOLVE_AGE ", strict=True) == "solve_age"
    assert normalize_retirement_planning_mode("Solve_Spend\n", strict=True) == "solve_spend"

    for invalid in ("bogus", "auto", "fixed", True, False, 1, 0, 3.14, ["solve_age"], {"mode": "solve_age"}):
        with pytest.raises(ValueError):
            normalize_retirement_planning_mode(invalid, strict=True)
        assert normalize_retirement_planning_mode(invalid, strict=False) == "fixed_both"


def test_evaluate_accumulation_readiness_horizon_wealth_percentiles_real_and_nominal() -> None:
    res_zero = evaluate_accumulation_readiness(
        initial_balance=512345.678,
        annual_savings=30000.0,
        target_fi_number=1500000.0,
        years_to_ret=0,
        real_return=0.06,
        volatility=0.14,
        start_year=2026,
        swr_target_pct=4.0,
        annual_spending=60000.0,
        mc_runs=200,
        inflation_rate=0.03,
    )
    tfi_zero = res_zero["time_to_fi"]
    real_p_zero = tfi_zero["retirement_horizon_wealth_percentiles"]
    nom_p_zero = tfi_zero["nominal_retirement_horizon_wealth_percentiles"]
    for q in ("p10", "p25", "p50", "p75", "p90"):
        assert real_p_zero[q] == pytest.approx(512345.68, abs=0.01)
        assert nom_p_zero[q] == pytest.approx(512345.68, abs=0.01)

    res_eight = evaluate_accumulation_readiness(
        initial_balance=400000.0,
        annual_savings=40000.0,
        target_fi_number=1750000.0,
        years_to_ret=8,
        real_return=0.065,
        volatility=0.15,
        start_year=2026,
        swr_target_pct=4.0,
        annual_spending=70000.0,
        mc_runs=250,
        inflation_rate=0.03,
    )
    tfi_eight = res_eight["time_to_fi"]
    real_p = tfi_eight["retirement_horizon_wealth_percentiles"]
    nom_p = tfi_eight["nominal_retirement_horizon_wealth_percentiles"]
    assert real_p["p10"] <= real_p["p25"] <= real_p["p50"] <= real_p["p75"] <= real_p["p90"]
    assert real_p["p50"] == pytest.approx(res_eight["projected_wealth_cone"]["p50"][8], abs=0.02)
    inf_scale = 1.03 ** 8
    for q in ("p10", "p25", "p50", "p75", "p90"):
        assert nom_p[q] == pytest.approx(real_p[q] * inf_scale, abs=0.05)

    res_clamped = evaluate_accumulation_readiness(
        initial_balance=250000.0,
        annual_savings=25000.0,
        target_fi_number=1500000.0,
        years_to_ret=60,
        real_return=0.06,
        volatility=0.14,
        start_year=2026,
        swr_target_pct=4.0,
        annual_spending=60000.0,
        mc_runs=120,
        inflation_rate=0.025,
    )
    tfi_clamped = res_clamped["time_to_fi"]
    assert tfi_clamped["retirement_horizon_wealth_percentiles"]["p50"] == pytest.approx(
        res_clamped["projected_wealth_cone"]["p50"][45], abs=0.02
    )


def test_solve_age_mfj_staggered_retired_spouse_single_filer_folding_and_retired_noop() -> None:
    now_yr = user_today("America/New_York").year
    prof = _base_solver_profile(now_yr)
    prof["retirement_planning_mode"] = RETIREMENT_PLANNING_MODE_SOLVE_AGE
    buckets = _base_solver_buckets()
    cf = _base_solver_cash_flow(annual_savings=45000.0, normalized_spend=80000.0)

    resolved_mfj, solved_mfj = resolve_retirement_planning_mode(
        prof,
        buckets,
        cf,
        accum_real_return=0.065,
        accum_volatility=0.14,
    )
    assert solved_mfj["mode"] == "solve_age"
    assert solved_mfj["active"] is True
    assert solved_mfj["fi_reachable_within_45y"] is True
    assert solved_mfj["target_annual_spending"] == pytest.approx(80000.0)
    assert solved_mfj["target_fi_number"] == pytest.approx(2000000.0)
    expected_yrs = max(1, int(math.ceil(float(solved_mfj["median_years_to_fi"]))))
    assert solved_mfj["solved_years_to_retirement"] == expected_yrs
    assert solved_mfj["solved_retirement_age"] == prof["age"] + expected_yrs
    assert solved_mfj["solved_spouse_retirement_age"] == prof["spouse_age"] + expected_yrs
    assert solved_mfj["solved_retirement_year"] == now_yr + expected_yrs
    assert resolved_mfj["retirement_age"] == solved_mfj["solved_retirement_age"]
    assert resolved_mfj["spouse_retirement_age"] == solved_mfj["solved_spouse_retirement_age"]
    assert resolved_mfj["_retirement_planning_resolved"] is True

    # 1 retired spouse + 1 working spouse: retired partner's retirement_age stays untouched
    prof_half_ret = dict(prof)
    prof_half_ret["birth_year"] = now_yr - 61
    prof_half_ret["age"] = 61
    prof_half_ret["is_retired"] = 1
    prof_half_ret["retirement_age"] = 58
    prof_half_ret["spouse_birth_year"] = now_yr - 52
    prof_half_ret["spouse_age"] = 52
    prof_half_ret["spouse_is_retired"] = 0
    prof_half_ret["spouse_retirement_age"] = 62
    res_half, solved_half = resolve_retirement_planning_mode(
        prof_half_ret,
        buckets,
        cf,
        accum_real_return=0.065,
        accum_volatility=0.14,
    )
    assert solved_half["active"] is True
    assert res_half["retirement_age"] == 58
    assert solved_half["solved_retirement_age"] == 58
    assert res_half["spouse_retirement_age"] == 52 + solved_half["solved_years_to_retirement"]
    assert solved_half["solved_spouse_retirement_age"] == res_half["spouse_retirement_age"]

    # Single-filer modes (`single`, `married_filing_separately`, `head_of_household`) fold residual person_2/joint once
    for single_status in ("single", "married_filing_separately", "head_of_household"):
        prof_sf = dict(prof)
        prof_sf["filing_status"] = single_status
        prof_sf["has_partner"] = 1  # residual partner fields present in dict
        buckets_split_owners = _base_solver_buckets(
            cash=20000.0,
            taxable=180000.0,
            trad_p1=150000.0,
            trad_p2=250000.0,
            roth_p1=100000.0,
            roth_p2=100000.0,
        )
        buckets_all_p1 = _base_solver_buckets(
            cash=20000.0,
            taxable=180000.0,
            trad_p1=400000.0,
            trad_p2=0.0,
            roth_p1=200000.0,
            roth_p2=0.0,
        )
        res_sf, solved_sf = resolve_retirement_planning_mode(
            prof_sf,
            buckets_split_owners,
            cf,
            accum_real_return=0.065,
            accum_volatility=0.14,
        )
        _, solved_all_p1 = resolve_retirement_planning_mode(
            prof_sf,
            buckets_all_p1,
            cf,
            accum_real_return=0.065,
            accum_volatility=0.14,
        )
        assert solved_sf["active"] is True
        assert solved_sf["solved_spouse_retirement_age"] is None
        assert res_sf["spouse_retirement_age"] == prof_sf["spouse_retirement_age"]
        assert solved_sf["median_years_to_fi"] == pytest.approx(solved_all_p1["median_years_to_fi"])
        assert solved_sf["solved_retirement_age"] == solved_all_p1["solved_retirement_age"]

    # Effectively retired household: `fixed_both` and `solve_age` coerce to inactive `fixed_both`,
    # whereas `solve_spend` solves `liquid_net_worth × swr_target_pct` directly (`years_to_ret == 0`)
    # without double-counting Big Purchases and keeps Stage 3 `live_swr_pct == swr_target_pct`!
    prof_ret = dict(prof)
    prof_ret["birth_year"] = now_yr - 58
    prof_ret["age"] = 58
    prof_ret["retirement_age"] = 56
    prof_ret["is_retired"] = 1
    prof_ret["spouse_birth_year"] = now_yr - 56
    prof_ret["spouse_age"] = 56
    prof_ret["spouse_retirement_age"] = 55
    prof_ret["spouse_is_retired"] = 1
    prof_ret["swr_target_pct"] = 4.2
    for inactive_ret_mode in (RETIREMENT_PLANNING_MODE_FIXED_BOTH, RETIREMENT_PLANNING_MODE_SOLVE_AGE):
        prof_ret["retirement_planning_mode"] = inactive_ret_mode
        res_r, solved_r = resolve_retirement_planning_mode(
            prof_ret,
            buckets,
            cf,
            accum_real_return=0.065,
            accum_volatility=0.14,
        )
        assert solved_r == {
            "mode": RETIREMENT_PLANNING_MODE_FIXED_BOTH,
            "active": False,
            "effectively_retired": True,
        }
        assert "_retirement_planning_resolved" not in res_r

    cf_ret_capex = _base_solver_cash_flow(
        annual_savings=0.0,
        normalized_spend=75000.0,
        amortized_capex=10000.0,
        ongoing_delta=2000.0,
    )
    prof_ret["retirement_planning_mode"] = RETIREMENT_PLANNING_MODE_SOLVE_SPEND
    res_ret_sp, solved_ret_sp = resolve_retirement_planning_mode(
        prof_ret,
        buckets,
        cf_ret_capex,
        accum_real_return=0.065,
        accum_volatility=0.14,
    )
    expected_nw = round(float(buckets["liquid_net_worth"]), 2)
    expected_ret_spend = round(expected_nw * 0.042, 2)
    expected_ret_base = round(max(0.0, expected_ret_spend - 12000.0), 2)
    assert solved_ret_sp["mode"] == RETIREMENT_PLANNING_MODE_SOLVE_SPEND
    assert solved_ret_sp["active"] is True
    assert solved_ret_sp["effectively_retired"] is True
    assert solved_ret_sp["years_to_retirement"] == 0
    assert solved_ret_sp["projected_retirement_wealth_p50"] == pytest.approx(expected_nw)
    assert solved_ret_sp["solved_annual_spending"] == pytest.approx(expected_ret_spend)
    assert solved_ret_sp["solved_base_budget"] == pytest.approx(expected_ret_base)
    assert res_ret_sp["retirement_spend_mode"] == "planned_budget"
    assert res_ret_sp["planned_retirement_spend"] == pytest.approx(expected_ret_base)

    capex_ret_items = [
        {
            "id": 1,
            "name": "Vehicle Replacement",
            "origin_type": "planned_future",
            "funding_source": "standard",
            "owner": "person_1",
            "cost": -50000.0,
            "start_year": now_yr + 5,
            "recurrence_years": 10,
            "ongoing_annual_spend_delta": 2000.0,
            "is_retired": 0,
        }
    ]
    lumpy_ret = build_lumpy_capex_schedule(
        capex_items=capex_ret_items,
        start_year=now_yr,
        horizon_years=40,
        current_age=prof_ret["age"],
    )
    dec_ret_sp = simulate_retirement_decumulation(
        profile=prof_ret,
        buckets=buckets,
        base_annual_spend=cf_ret_capex["core_annual_spend"],
        capex_schedule=lumpy_ret,
        real_return=0.055,
        volatility=0.11,
        mc_runs=80,
        cash_flow=cf_ret_capex,
    )
    prof_ret_manual = {
        **prof_ret,
        "retirement_planning_mode": RETIREMENT_PLANNING_MODE_FIXED_BOTH,
        "retirement_spend_mode": "planned_budget",
        "planned_retirement_spend": expected_ret_base,
    }
    dec_ret_manual = simulate_retirement_decumulation(
        profile=prof_ret_manual,
        buckets=buckets,
        base_annual_spend=cf_ret_capex["core_annual_spend"],
        capex_schedule=lumpy_ret,
        real_return=0.055,
        volatility=0.11,
        mc_runs=80,
        cash_flow=cf_ret_capex,
    )
    assert dec_ret_sp["summary"]["terminal_wealth_optimal"] == pytest.approx(
        dec_ret_manual["summary"]["terminal_wealth_optimal"], rel=1e-6
    )

    lc_ret_sp = compute_lifecycle_telemetry(
        profile=prof_ret,
        buckets=buckets,
        cash_flow=cf_ret_capex,
        real_return=0.055,
        volatility=0.11,
        decumulation=dec_ret_sp,
        capex_schedule=lumpy_ret,
    )
    assert lc_ret_sp["stage_detection"]["active_stage"] == 3
    assert lc_ret_sp["active_stage_telemetry"]["live_swr_pct"] == pytest.approx(4.2, abs=0.01)


def test_solve_age_already_fi_preserves_working_stage2_and_unreachable_45y_clamps_below_plan_end() -> None:
    now_yr = user_today("America/New_York").year
    prof = _base_solver_profile(now_yr)
    prof["retirement_planning_mode"] = RETIREMENT_PLANNING_MODE_SOLVE_AGE
    prof["planned_retirement_spend"] = 70000.0
    prof["swr_target_pct"] = 4.0  # Target FI = $1,750,000
    rich_buckets = _base_solver_buckets(
        cash=100000.0,
        taxable=1200000.0,
        trad_p1=900000.0,
        trad_p2=600000.0,
        roth_p1=400000.0,
        roth_p2=300000.0,
    )  # $3,500,000 > $1,750,000 -> already_fi == True while still working!
    cf = _base_solver_cash_flow(annual_savings=50000.0, normalized_spend=70000.0)

    lc = compute_lifecycle_telemetry(
        profile=prof,
        buckets=rich_buckets,
        cash_flow=cf,
        real_return=0.065,
        volatility=0.14,
        retirement_real_return=0.055,
        retirement_volatility=0.11,
    )
    solved_fi = lc["solved_retirement_plan"]
    assert solved_fi["active"] is True
    assert solved_fi["already_fi"] is True
    assert solved_fi["solved_years_to_retirement"] == 0
    assert solved_fi["solved_retirement_age"] == prof["age"]
    assert solved_fi["solved_spouse_retirement_age"] == prof["spouse_age"]
    stage_det = lc["stage_detection"]
    assert stage_det["active_stage"] == 2
    assert stage_det["name"] == "Pre-Retirement Transition"
    assert stage_det["is_retired_plan"] is False
    assert stage_det["needs_retirement_age_update"] is False
    assert lc["accumulation_calculators"] is not None
    assert lc["accumulation_calculators"]["time_to_fi"]["already_fi"] is True

    # Unreachable FI (> 45y): $0 portfolio, $0 savings, $160k/yr target spend
    zero_buckets = _base_solver_buckets(
        cash=0.0, taxable=0.0, trad_p1=0.0, trad_p2=0.0, roth_p1=0.0, roth_p2=0.0
    )
    zero_cf = _base_solver_cash_flow(annual_savings=0.0, normalized_spend=160000.0)
    prof_unreach = dict(prof)
    prof_unreach["planned_retirement_spend"] = 160000.0
    _, solved_unreach = resolve_retirement_planning_mode(
        prof_unreach,
        zero_buckets,
        zero_cf,
        accum_real_return=0.05,
        accum_volatility=0.14,
    )
    assert solved_unreach["active"] is True
    assert solved_unreach["fi_reachable_within_45y"] is False
    assert solved_unreach["median_years_to_fi"] is None
    assert solved_unreach["solved_years_to_retirement"] == 45
    assert solved_unreach["solved_retirement_age"] == prof_unreach["age"] + 45
    assert solved_unreach["solved_retirement_age"] < prof_unreach["plan_end_age"]

    # Near plan_end_age boundary clamping: strictly `< plan_end_age`
    prof_near_end = dict(prof_unreach)
    prof_near_end["birth_year"] = now_yr - 88
    prof_near_end["age"] = 88
    prof_near_end["plan_end_age"] = 90
    prof_near_end["spouse_birth_year"] = now_yr - 87
    prof_near_end["spouse_age"] = 87
    prof_near_end["spouse_plan_end_age"] = 89
    res_near, solved_near = resolve_retirement_planning_mode(
        prof_near_end,
        zero_buckets,
        zero_cf,
        accum_real_return=0.05,
        accum_volatility=0.14,
    )
    assert res_near["retirement_age"] == 89
    assert res_near["retirement_age"] < prof_near_end["plan_end_age"]
    assert res_near["spouse_retirement_age"] == 88
    assert res_near["spouse_retirement_age"] < prof_near_end["spouse_plan_end_age"]
    assert solved_near["solved_retirement_age"] == 89
    assert solved_near["solved_spouse_retirement_age"] == 88


@pytest.mark.parametrize("basis_pct", [0.0, 50.0, 100.0])
def test_solve_spend_capex_non_double_counting_and_extremal_corners(basis_pct: float) -> None:
    now_yr = user_today("America/New_York").year
    prof = _base_solver_profile(now_yr)
    prof["retirement_planning_mode"] = RETIREMENT_PLANNING_MODE_SOLVE_SPEND
    prof["retirement_spend_mode"] = "match_current"
    prof["planned_retirement_spend"] = 250000.0  # ignored in solve_spend!
    prof["retirement_age"] = 50  # 8 yrs for P1 (age 42)
    prof["spouse_retirement_age"] = 49  # 10 yrs for P2 (age 39) -> household horizon = 10 yrs
    prof["swr_target_pct"] = 4.0
    prof["inflation_rate"] = 0.025

    buckets = _base_solver_buckets(taxable_basis_pct=basis_pct)
    amort_capex = 12000.0
    ongoing_delta = 3000.0
    cf = _base_solver_cash_flow(
        annual_savings=40000.0,
        normalized_spend=85000.0,
        amortized_capex=amort_capex,
        ongoing_delta=ongoing_delta,
    )
    capex_items = [
        {
            "id": 1,
            "name": "Roof & Exterior Replacement",
            "origin_type": "planned_future",
            "funding_source": "standard",
            "owner": "person_1",
            "cost": -60000.0,
            "start_year": now_yr + 12,
            "recurrence_years": 15,
            "ongoing_annual_spend_delta": ongoing_delta,
            "is_retired": 0,
        }
    ]
    lumpy_sched = build_lumpy_capex_schedule(
        capex_items=capex_items,
        start_year=now_yr,
        horizon_years=55,
        current_age=prof["age"],
    )

    resolved_prof, solved = resolve_retirement_planning_mode(
        prof,
        buckets,
        cf,
        accum_real_return=0.065,
        accum_volatility=0.14,
    )
    assert solved["mode"] == "solve_spend"
    assert solved["active"] is True
    assert solved["years_to_retirement"] == 10
    assert solved["retirement_year"] == now_yr + 10
    assert solved["amortized_big_purchases_annual"] == pytest.approx(15000.0)
    expected_p50_spend = round(solved["projected_retirement_wealth_p50"] * 0.04, 2)
    expected_nom_p50_spend = round(solved["nominal_projected_retirement_wealth_p50"] * 0.04, 2)
    assert solved["solved_annual_spending"] == pytest.approx(expected_p50_spend, abs=0.02)
    assert solved["nominal_solved_annual_spending"] == pytest.approx(expected_nom_p50_spend, abs=0.02)
    assert solved["p10_annual_spending"] <= solved["p25_annual_spending"] <= solved["solved_annual_spending"]
    assert solved["solved_annual_spending"] <= solved["p75_annual_spending"] <= solved["p90_annual_spending"]

    expected_base_budget = round(max(0.0, expected_p50_spend - 15000.0), 2)
    assert solved["solved_base_budget"] == pytest.approx(expected_base_budget)
    assert resolved_prof["retirement_spend_mode"] == "planned_budget"
    assert resolved_prof["planned_retirement_spend"] == pytest.approx(expected_base_budget)

    # Verify standalone decumulation does NOT double-count Big Purchases: matches manual fixed_both with expected_base_budget
    dec_solve = simulate_retirement_decumulation(
        profile=prof,
        buckets=buckets,
        base_annual_spend=cf["core_annual_spend"],
        capex_schedule=lumpy_sched,
        real_return=0.055,
        volatility=0.11,
        mc_runs=120,
        working_real_return=0.065,
        working_volatility=0.14,
        cash_flow=cf,
    )
    manual_fixed_prof = dict(prof)
    manual_fixed_prof["retirement_planning_mode"] = RETIREMENT_PLANNING_MODE_FIXED_BOTH
    manual_fixed_prof["retirement_spend_mode"] = "planned_budget"
    manual_fixed_prof["planned_retirement_spend"] = expected_base_budget
    dec_manual = simulate_retirement_decumulation(
        profile=manual_fixed_prof,
        buckets=buckets,
        base_annual_spend=cf["core_annual_spend"],
        capex_schedule=lumpy_sched,
        real_return=0.055,
        volatility=0.11,
        mc_runs=120,
        working_real_return=0.065,
        working_volatility=0.14,
        cash_flow=cf,
    )
    assert dec_solve["summary"]["terminal_wealth_optimal"] == pytest.approx(
        dec_manual["summary"]["terminal_wealth_optimal"], rel=1e-6
    )

    # Verify compute_lifecycle_telemetry sets target_fi_number == projected_retirement_wealth_p50
    lc_solve = compute_lifecycle_telemetry(
        profile=prof,
        buckets=buckets,
        cash_flow=cf,
        real_return=0.065,
        volatility=0.14,
        decumulation=dec_solve,
        retirement_real_return=0.055,
        retirement_volatility=0.11,
        capex_schedule=lumpy_sched,
    )
    assert lc_solve["accumulation_calculators"]["time_to_fi"]["target_fi_number"] == pytest.approx(
        solved["projected_retirement_wealth_p50"], abs=1.0
    )

    # Corner case: amortized Big Purchases exceed solved_p50_spend -> clamps solved_base_budget cleanly to 0.0
    cf_huge_capex = _base_solver_cash_flow(
        annual_savings=10000.0,
        normalized_spend=250000.0,
        amortized_capex=500000.0,
        ongoing_delta=0.0,
    )
    res_clamp, solved_clamp = resolve_retirement_planning_mode(
        prof,
        buckets,
        cf_huge_capex,
        accum_real_return=0.05,
        accum_volatility=0.14,
    )
    assert solved_clamp["solved_base_budget"] == 0.0
    assert res_clamp["planned_retirement_spend"] == 0.0


def test_state_tax_rate_100x_unit_sanity_across_solver_modes() -> None:
    """100× rate-unit check (`state_tax_rate=4.4` percentage points vs `0.044` decimal)."""
    now_yr = user_today("America/New_York").year
    buckets = _base_solver_buckets()
    cf = _base_solver_cash_flow()

    prof_pct = _base_solver_profile(now_yr)
    prof_pct["retirement_planning_mode"] = RETIREMENT_PLANNING_MODE_SOLVE_SPEND
    prof_pct["state"] = "CO"
    prof_pct["state_tax_rate"] = 4.4  # 4.4% statutory CO tax rate

    prof_tiny = dict(prof_pct)
    prof_tiny["state"] = "ND"  # Low-tax progressive state (0% up to $80,975 MFJ, 1.95% above)
    prof_tiny["state_tax_rate"] = 0.044

    dec_pct = simulate_retirement_decumulation(
        profile=prof_pct,
        buckets=buckets,
        base_annual_spend=cf["core_annual_spend"],
        capex_schedule=[],
        real_return=0.055,
        volatility=0.11,
        mc_runs=100,
        working_real_return=0.065,
        working_volatility=0.14,
        cash_flow=cf,
    )
    dec_tiny = simulate_retirement_decumulation(
        profile=prof_tiny,
        buckets=buckets,
        base_annual_spend=cf["core_annual_spend"],
        capex_schedule=[],
        real_return=0.055,
        volatility=0.11,
        mc_runs=100,
        working_real_return=0.065,
        working_volatility=0.14,
        cash_flow=cf,
    )
    assert dec_pct["summary"]["lifetime_tax_optimal"] > dec_tiny["summary"]["lifetime_tax_optimal"] + 10000.0

    # Fast-path unit callers passing `mc_runs < 50` (e.g. `mc_runs=20`) must never fail profile validation
    for mode in VALID_RETIREMENT_PLANNING_MODES:
        prof_fast = _base_solver_profile(now_yr)
        prof_fast.pop("mc_runs", None)
        prof_fast["retirement_planning_mode"] = mode
        dec_fast = simulate_retirement_decumulation(
            profile=prof_fast,
            buckets=buckets,
            base_annual_spend=cf["core_annual_spend"],
            capex_schedule=[],
            real_return=0.055,
            volatility=0.11,
            mc_runs=20,
            working_real_return=0.065,
            working_volatility=0.14,
            cash_flow=cf,
        )
        assert len(dec_fast["trajectory"]) > 10


def test_dashboard_standalone_parity_stateless_overrides_csv_and_what_if_endpoints(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    df_dir = tmp_path / "solver_datafile_store"
    df_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(df_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    active_db = Path(switch_datafile("my_household")["active_db_path"])
    load_sample_file("demo", db_path=active_db)
    ensure_market_data_seeded(db_path=active_db)

    with TestClient(app) as client:
        # Reject invalid retirement_planning_mode values across profile, dashboard, CSV, and What-If
        for bad_val in ("bogus", "", None, True, 123):
            r_patch = client.patch("/api/profile", json={"retirement_planning_mode": bad_val})
            assert r_patch.status_code in (400, 422)
        for bad_wi_val in ("bogus", "", True, 123):
            r_wi = client.post("/api/projections/what-if", json={"retirement_planning_mode": bad_wi_val})
            assert r_wi.status_code in (400, 422)

        assert client.get("/api/dashboard?retirement_planning_mode=bogus").status_code == 400
        assert (
            client.get("/api/export/projections-schedule.csv?retirement_planning_mode=bogus").status_code
            == 400
        )

        orig_prof = client.get("/api/profile").json()
        orig_rev = get_system_state(db_path=active_db)["state_revision"]

        # Stateless GET /api/dashboard & CSV override leaves SQLite untouched
        stateless_dash = client.get("/api/dashboard?retirement_planning_mode=solve_spend").json()
        assert stateless_dash["solved_retirement_plan"]["mode"] == "solve_spend"
        assert stateless_dash["solved_retirement_plan"]["active"] is True
        assert stateless_dash["user_profile"]["retirement_planning_mode"] == "fixed_both"
        csv_resp = client.get("/api/export/projections-schedule.csv?retirement_planning_mode=solve_spend")
        assert csv_resp.status_code == 200
        assert "year,age" in csv_resp.text.splitlines()[0].lower()
        assert get_system_state(db_path=active_db)["state_revision"] == orig_rev
        assert get_user_profile(db_path=active_db)["retirement_planning_mode"] == "fixed_both"

        # Verify 1-to-1 parity between build_complete_dashboard_payload and standalone Python engines
        for mode in ("solve_age", "solve_spend"):
            p_resp = client.patch(
                "/api/profile",
                json={"retirement_planning_mode": mode, "mc_runs": 100},
            )
            assert p_resp.status_code == 200, p_resp.text
            dash_resp = client.get("/api/dashboard")
            assert dash_resp.status_code == 200, dash_resp.text
            dash = dash_resp.json()
            assert dash["user_profile"]["retirement_planning_mode"] == mode
            assert dash["user_profile"]["retirement_age"] == orig_prof["retirement_age"]
            assert dash["user_profile"]["planned_retirement_spend"] == pytest.approx(
                orig_prof["planned_retirement_spend"]
            )
            assert dash["solved_retirement_plan"]["mode"] == mode
            assert dash["solved_retirement_plan"]["active"] is True
            dec_widget = dash["widgets"]["decumulation_tax_projection"]
            lc_widget = dash["widgets"]["lifecycle_telemetry"]
            assert dec_widget["solved_retirement_plan"] == dash["solved_retirement_plan"]
            assert lc_widget["solved_retirement_plan"] == dash["solved_retirement_plan"]

            saved_prof = get_user_profile(db_path=active_db)
            buckets = compute_portfolio_buckets(db_path=active_db)
            cf = compute_register_cash_flow_telemetry(db_path=active_db)
            pa_obj = build_plan_assumptions(
                profile=saved_prof,
                working_badge=dec_widget["accumulation_basis_badge"],
                retirement_badge=dec_widget["sample_basis_badge"],
                db_path=active_db,
            )
            accum_real = pa_obj.working_basis.effective_real_return_dec
            accum_vol = pa_obj.working_basis.historical_volatility_dec
            ret_real = pa_obj.retirement_basis.effective_real_return_dec
            ret_vol = pa_obj.retirement_basis.historical_volatility_dec
            ret_alloc = dec_widget["sample_basis_badge"].get("allocation")
            horizon_years = max(
                10,
                int(saved_prof["plan_end_age"]) - int(saved_prof["age"]) + 1,
                int(saved_prof.get("spouse_plan_end_age") or saved_prof["plan_end_age"])
                - int(saved_prof.get("spouse_age") or saved_prof["age"])
                + 1,
            )
            lumpy_sched = build_lumpy_capex_schedule(
                capex_items=list_capex_items(db_path=active_db),
                start_year=user_today(saved_prof["user_timezone"]).year,
                horizon_years=horizon_years,
                current_age=int(saved_prof["age"]),
            )
            standalone_dec = simulate_retirement_decumulation(
                profile=saved_prof,
                buckets=buckets,
                base_annual_spend=float(cf["core_annual_spend"]),
                capex_schedule=lumpy_sched,
                real_return=ret_real,
                volatility=ret_vol,
                enable_roth_conversions=bool(saved_prof["do_conversions"]),
                mc_runs=int(saved_prof["mc_runs"]),
                working_real_return=accum_real,
                retirement_allocation=ret_alloc,
                db_path=active_db,
                cash_flow=cf,
                working_volatility=accum_vol,
            )
            standalone_lc = compute_lifecycle_telemetry(
                profile=saved_prof,
                buckets=buckets,
                cash_flow=cf,
                real_return=accum_real,
                volatility=accum_vol,
                decumulation=standalone_dec,
                retirement_real_return=ret_real,
                retirement_volatility=ret_vol,
                retirement_basis_badge=dec_widget["sample_basis_badge"],
                accumulation_basis_badge=dec_widget["accumulation_basis_badge"],
                db_path=active_db,
                capex_schedule=lumpy_sched,
            )
            assert standalone_dec["solved_retirement_plan"] == dash["solved_retirement_plan"]
            assert standalone_lc["solved_retirement_plan"] == dash["solved_retirement_plan"]
            assert standalone_dec["summary"]["terminal_wealth_optimal"] == pytest.approx(
                dec_widget["summary"]["terminal_wealth_optimal"],
                rel=1e-6,
            )

        # In `solve_age`, lowering plan_end_age below hidden saved retirement_age succeeds cleanly;
        # switching back to `fixed_both` while retirement_age >= plan_end_age is rejected cleanly!
        client.patch(
            "/api/profile",
            json={"retirement_planning_mode": "fixed_both", "retirement_age": 65, "plan_end_age": 92},
        )
        ok_hidden_horizon = client.patch(
            "/api/profile",
            json={"retirement_planning_mode": "solve_age", "plan_end_age": 62},
        )
        assert ok_hidden_horizon.status_code == 200, ok_hidden_horizon.text
        bad_restore = client.patch("/api/profile", json={"retirement_planning_mode": "fixed_both"})
        assert bad_restore.status_code == 400
        assert client.patch(
            "/api/profile",
            json={"retirement_planning_mode": "fixed_both", "plan_end_age": 92},
        ).status_code == 200

        # What-If evaluate -> save-datafile -> apply 1-to-1 parity for `retirement_planning_mode`
        wi_req = {
            "retirement_planning_mode": "solve_spend",
            "retirement_age": 58,
            "swr_target_pct": 3.8,
        }
        wi_eval = client.post("/api/projections/what-if", json=wi_req)
        assert wi_eval.status_code == 200, wi_eval.text
        wi_json = wi_eval.json()
        assert wi_json["applied_profile_updates"]["retirement_planning_mode"] == "solve_spend"
        assert wi_json["what_if"]["real"]["solved_retirement_plan"]["mode"] == "solve_spend"
        assert wi_json["what_if"]["real"]["solved_retirement_plan"]["active"] is True

        save_df = client.post(
            "/api/projections/what-if/save-datafile",
            json={"new_display_name": "Solve Spend Scenario", **wi_req},
        )
        assert save_df.status_code == 200, save_df.text
        save_df_json = save_df.json()
        assert save_df_json["user_profile"]["retirement_planning_mode"] == "solve_spend"
        switch_datafile(save_df_json["source_slug"])

        apply_resp = client.post("/api/projections/what-if/apply", json=wi_req)
        assert apply_resp.status_code == 200, apply_resp.text
        dash_applied = client.get("/api/dashboard").json()
        assert dash_applied["user_profile"]["retirement_planning_mode"] == "solve_spend"
        assert dash_applied["solved_retirement_plan"] == wi_json["what_if"]["real"]["solved_retirement_plan"]
        assert dash_applied["widgets"]["decumulation_tax_projection"]["summary"][
            "terminal_wealth_optimal"
        ] == pytest.approx(
            wi_json["what_if"]["real"]["decumulation"]["terminal_wealth_optimal"],
            rel=1e-6,
        )

        # Retired `solve_spend` propagates solved withdrawal amount into `widgets["monte_carlo_cones"]` too
        assert client.patch(
            "/api/profile",
            json={
                "is_retired": True,
                "spouse_is_retired": True,
                "retirement_planning_mode": "solve_spend",
                "swr_target_pct": 4.5,
                "retirement_spend_mode": "planned_budget",
                "planned_retirement_spend": 0.0,
            },
        ).status_code == 200
        dash_ret_sp = client.get("/api/dashboard").json()
        ret_solved_base = dash_ret_sp["solved_retirement_plan"]["solved_base_budget"]
        assert ret_solved_base > 0.0
        assert client.patch(
            "/api/profile",
            json={
                "retirement_planning_mode": "fixed_both",
                "retirement_spend_mode": "planned_budget",
                "planned_retirement_spend": ret_solved_base,
            },
        ).status_code == 200
        dash_ret_manual = client.get("/api/dashboard").json()
        assert dash_ret_sp["widgets"]["monte_carlo_cones"]["actual_portfolio_cone"]["p50_median"] == pytest.approx(
            dash_ret_manual["widgets"]["monte_carlo_cones"]["actual_portfolio_cone"]["p50_median"],
            rel=1e-6,
        )


def test_backup_v1_four_mode_round_trip_legacy_default_and_invalid_rejection(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    df_dir = tmp_path / "backup_four_mode_store"
    df_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(df_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    active_db = Path(switch_datafile("my_household")["active_db_path"])
    load_sample_file("demo", db_path=active_db)
    update_user_profile({"retirement_planning_mode": "solve_spend"}, db_path=active_db)

    exported = export_backup_dict(db_path=active_db)
    assert exported["tables"]["user_profile"][0]["retirement_planning_mode"] == "solve_spend"

    # 1. `replace` mode restores `solve_spend`
    replace_db = tmp_path / "replace_target.db"
    init_database(replace_db)
    import_backup_dict(copy.deepcopy(exported), db_path=replace_db, import_mode="replace")
    assert get_user_profile(db_path=replace_db)["retirement_planning_mode"] == "solve_spend"

    # 2. `new_file` mode via `/api/backup/import` creates new datafile preserving `solve_spend`
    with TestClient(app) as client:
        nf_body = copy.deepcopy(exported)
        nf_body["import_mode"] = "new_file"
        nf_body["new_datafile_name"] = "Restored Solve Spend"
        nf_resp = client.post("/api/backup/import", json=nf_body)
        assert nf_resp.status_code == 200, nf_resp.text
        assert client.get("/api/profile").json()["retirement_planning_mode"] == "solve_spend"
        switch_datafile("my_household")

    # 3. `merge` and 4. `replace_accounts` preserve destination profile's `solve_age` while validating archive
    dest_db = tmp_path / "merge_dest.db"
    init_database(dest_db)
    load_sample_file("demo", db_path=dest_db)
    update_user_profile({"retirement_planning_mode": "solve_age"}, db_path=dest_db)

    import_backup_dict(copy.deepcopy(exported), db_path=dest_db, import_mode="merge")
    assert get_user_profile(db_path=dest_db)["retirement_planning_mode"] == "solve_age"

    import_backup_dict(copy.deepcopy(exported), db_path=dest_db, import_mode="replace_accounts")
    assert get_user_profile(db_path=dest_db)["retirement_planning_mode"] == "solve_age"

    # Legacy omitted / null / blank field defaults cleanly to `'fixed_both'`
    for legacy_val in ("__OMIT__", None, ""):
        legacy_payload = copy.deepcopy(exported)
        if legacy_val == "__OMIT__":
            legacy_payload["tables"]["user_profile"][0].pop("retirement_planning_mode", None)
        else:
            legacy_payload["tables"]["user_profile"][0]["retirement_planning_mode"] = legacy_val
        import_backup_dict(legacy_payload, db_path=replace_db, import_mode="replace")
        assert get_user_profile(db_path=replace_db)["retirement_planning_mode"] == "fixed_both"

    # Invalid values rejected pre-commit across all 4 modes
    for bad_mode_val in ("not_a_mode", 999, True):
        bad_archive = copy.deepcopy(exported)
        bad_archive["tables"]["user_profile"][0]["retirement_planning_mode"] = bad_mode_val
        for imp_mode in ("replace", "merge", "replace_accounts"):
            rev_before = get_system_state(db_path=dest_db)["state_revision"]
            with pytest.raises(ValueError):
                import_backup_dict(copy.deepcopy(bad_archive), db_path=dest_db, import_mode=imp_mode)
            assert get_system_state(db_path=dest_db)["state_revision"] == rev_before

        with TestClient(app) as client:
            bad_nf = copy.deepcopy(bad_archive)
            bad_nf["import_mode"] = "new_file"
            bad_nf["new_datafile_name"] = "Rejected Bad Mode"
            assert client.post("/api/backup/import", json=bad_nf).status_code == 400
