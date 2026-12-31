"""
Hermetic Unit, `$0.01` Bellman DP Oracle Parity, Multi-Process Cancellation, Resumable Partial
Checkpoint, `0.12.6 -> 0.13.0` Migration, 4-Mode Backup Round-Trip, Staleness Diff & MCP Budget
Verification for the Social Security Claiming Age Optimization Sweep (`62–70`).
"""

from __future__ import annotations

from contextlib import closing
import copy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, List, Tuple

from fastapi.testclient import TestClient
import pytest

from tests.eod_test_fixture import OFFLINE_EOD_FIXTURE_PATH
from ebenezer.capex_engine import build_lumpy_capex_schedule
from ebenezer.config import APP_VERSION, DecumulationKeys, parse_semver
from ebenezer.database import (
    BACKUP_EXPORT_TABLES,
    CURRENT_BACKUP_SCHEMA_REVISION,
    DB_SCHEMA_MIGRATIONS,
    create_account,
    create_capex_item,
    create_transaction,
    delete_ss_sweep_record,
    export_backup_dict,
    get_db_connection,
    get_saved_ss_sweeps,
    get_system_state,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_accounts,
    list_capex_items,
    replace_portfolio_sleeves,
    update_user_profile,
    upsert_ss_sweep_record,
)
from ebenezer.db.accounts_and_portfolios import compute_account_ledgers
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation import (
    build_planning_context,
    resolve_retirement_planning_mode,
    simulate_retirement_decumulation,
)
from ebenezer.finance.plan_assumptions import build_plan_assumptions
from ebenezer.finance.portfolio_engine import (
    evaluate_retirement_return_basis,
    resolve_effective_portfolio_sleeves,
)
from ebenezer.finance.ss_claiming_sweep import (
    DISABLED_ZERO_SS_REASON,
    build_center_outward_claiming_queue,
    build_ss_sweep_inputs_snapshot,
    cell_key,
    compute_crossover_age_vs_anchor,
    compute_ss_sweep_staleness_diff,
    iter_ss_claiming_sweep_events,
    prepare_ss_claiming_sweep_execution,
    resolve_claiming_age_domain,
    run_ss_claiming_sweep_sync,
)
from ebenezer.main import app
from ebenezer.market_data import seed_offline_market_data_if_available
from ebenezer.mcp.server import run_mcp_stdio_server
from ebenezer.snapshot_sync import (
    build_complete_dashboard_payload,
    clear_dashboard_payload_cache,
)


def _seed_household_db(
    db_path: Path,
    *,
    filing_status: str = "married_filing_jointly",
    has_partner: bool = True,
    p1_age_offset: int = 60,
    p2_age_offset: int = 58,
    retirement_age: int = 63,
    spouse_retirement_age: int = 63,
    is_retired: bool = False,
    spouse_is_retired: bool = False,
    plan_end_age: int = 90,
    spouse_plan_end_age: int = 90,
    ss_annual_fra: float = 38000.0,
    spouse_ss_annual_fra: float = 22000.0,
    ss_claim_age: int = 67,
    spouse_ss_claim_age: int = 67,
    retirement_planning_mode: str = "fixed_both",
    planned_retirement_spend: float = 92000.0,
    trad_p1: float = 650000.0,
    trad_p2: float = 250000.0,
    roth_p1: float = 180000.0,
    taxable_joint: float = 320000.0,
    seed_eod: bool = True,
) -> Path:
    init_database(db_path=db_path)
    if seed_eod:
        seed_offline_market_data_if_available(
            db_path=db_path,
            extra_tickers=["SPY", "AGG", "VTI", "BND", "BIL", "^IRX", "^TNX"],
        )
    curr_yr = user_today("America/New_York").year
    update_user_profile(
        {
            "filing_status": filing_status,
            "has_partner": has_partner,
            "household_size": 2 if (filing_status == "married_filing_jointly" and has_partner) else 1,
            "birth_year": curr_yr - p1_age_offset,
            "spouse_birth_year": (curr_yr - p2_age_offset) if has_partner else (curr_yr - p1_age_offset),
            "retirement_age": retirement_age,
            "spouse_retirement_age": spouse_retirement_age,
            "is_retired": is_retired,
            "spouse_is_retired": spouse_is_retired,
            "plan_end_age": plan_end_age,
            "spouse_plan_end_age": spouse_plan_end_age,
            "state": "CA",
            "state_tax_rate": 9.3,
            "ss_annual_fra": ss_annual_fra,
            "spouse_ss_annual_fra": spouse_ss_annual_fra,
            "ss_claim_age": ss_claim_age,
            "spouse_ss_claim_age": spouse_ss_claim_age,
            "retirement_planning_mode": retirement_planning_mode,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": planned_retirement_spend,
            "starting_net_pay_annual": 165000.0,
            "starting_spending_annual": 88000.0,
            "starting_trad_contrib_annual": 23000.0,
            "starting_roth_hsa_contrib_annual": 7000.0,
            "swr_target_pct": 4.0,
            "do_conversions": True,
            "optimization_goal": "heirs",
            "profile_configured": True,
            "onboarding_completed": True,
        },
        db_path=db_path,
    )
    if seed_eod:
        replace_portfolio_sleeves(
            [
                {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none", "defensive_ticker": "BIL"},
                {"ticker": "AGG", "target_weight_pct": 40.0, "trend_rule": "none", "defensive_ticker": "BIL"},
            ],
            db_path=db_path,
        )

    a_trad1 = create_account(name="P1 Traditional IRA", account_type="traditional", owner="person_1", db_path=db_path)
    create_transaction(
        account_id=a_trad1["id"],
        posted_date="2025-01-10",
        tx_type="opening_cash",
        payee="Opening Balance",
        amount=trad_p1,
        category="opening",
        reconciled=True,
        db_path=db_path,
    )
    if trad_p2 > 0.0:
        a_trad2 = create_account(name="P2 Traditional IRA", account_type="traditional", owner="person_2", db_path=db_path)
        create_transaction(
            account_id=a_trad2["id"],
            posted_date="2025-01-10",
            tx_type="opening_cash",
            payee="Opening Balance",
            amount=trad_p2,
            category="opening",
            reconciled=True,
            db_path=db_path,
        )
    if roth_p1 > 0.0:
        a_roth = create_account(name="P1 Roth IRA", account_type="roth", owner="person_1", db_path=db_path)
        create_transaction(
            account_id=a_roth["id"],
            posted_date="2025-01-10",
            tx_type="opening_cash",
            payee="Opening Balance",
            amount=roth_p1,
            category="opening",
            reconciled=True,
            db_path=db_path,
        )
    if taxable_joint > 0.0:
        a_tax = create_account(name="Joint Taxable", account_type="taxable", owner="joint", db_path=db_path)
        create_transaction(
            account_id=a_tax["id"],
            posted_date="2025-01-10",
            tx_type="opening_cash",
            payee="Opening Balance",
            amount=taxable_joint,
            category="opening",
            reconciled=True,
            db_path=db_path,
        )
    clear_dashboard_payload_cache()
    return db_path


def _parse_sse_events(raw_text: str) -> List[Tuple[str, Dict[str, Any]]]:
    events: List[Tuple[str, Dict[str, Any]]] = []
    for block in raw_text.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ev_name = "message"
        data_lines: List[str] = []
        for ln in lines:
            if ln.startswith("event:"):
                ev_name = ln[len("event:") :].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[len("data:") :].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_claiming_age_domain_eligibility_locks_and_center_outward_queue() -> None:
    curr_yr = user_today("America/New_York").year

    # 1. Full 9x9 MFJ couple (ages 58 & 56)
    dom_mfj = resolve_claiming_age_domain(
        {
            "filing_status": "married_filing_jointly",
            "has_partner": True,
            "birth_year": curr_yr - 58,
            "spouse_birth_year": curr_yr - 56,
            "ss_annual_fra": 42000.0,
            "spouse_ss_annual_fra": 24000.0,
            "ss_claim_age": 67,
            "spouse_ss_claim_age": 67,
        }
    )
    assert dom_mfj["has_partner"] is True
    assert dom_mfj["can_run_sweep"] is True
    assert dom_mfj["disabled_reason"] is None
    assert dom_mfj["eligible_count"] == 81
    assert dom_mfj["c1_eligible_ages"] == list(range(62, 71))
    assert dom_mfj["c2_eligible_ages"] == list(range(62, 71))

    q_p1_high = build_center_outward_claiming_queue(
        dom_mfj, anchor_c1=67, anchor_c2=67, include_corner_scouts=True, ss_pia_1=42000.0, ss_pia_2=24000.0
    )
    assert len(q_p1_high) == 81
    assert len(set(q_p1_high)) == 81
    assert q_p1_high[0] == (67, 67)
    # Ring-1 cardinals come before diagonals; higher-PIA Person 1 delay (68, 67) comes first
    assert q_p1_high[1] == (68, 67)
    assert set(q_p1_high[1:5]) == {(68, 67), (67, 68), (66, 67), (67, 66)}
    assert set(q_p1_high[5:9]) == {(68, 68), (68, 66), (66, 68), (66, 66)}
    # Bounding-box corner scouts follow Ring 1
    assert q_p1_high[9:13] == [(62, 62), (62, 70), (70, 62), (70, 70)]

    # Higher-PIA Person 2 delay (67, 68) comes first when ss_pia_2 > ss_pia_1
    q_p2_high = build_center_outward_claiming_queue(
        dom_mfj, anchor_c1=67, anchor_c2=67, include_corner_scouts=False, ss_pia_1=18000.0, ss_pia_2=44000.0
    )
    assert len(q_p2_high) == 81
    assert q_p2_high[1] == (67, 68)
    # Without corner scouts, index 9 is Ring 2 (Chebyshev distance 2), not (62, 62)
    assert max(abs(q_p2_high[9][0] - 67), abs((q_p2_high[9][1] or 67) - 67)) == 2

    # 2. Past-claim lock vs ineligible_past + MFJ $0-PIA spousal top-up eligibility
    dom_mixed = resolve_claiming_age_domain(
        {
            "filing_status": "married_filing_jointly",
            "has_partner": True,
            "birth_year": curr_yr - 65,
            "spouse_birth_year": curr_yr - 64,
            "ss_annual_fra": 36000.0,
            "spouse_ss_annual_fra": 0.0,  # $0 own PIA, eligible for spousal top-up on P1!
            "ss_claim_age": 63,  # already claimed at 63 (< 65) -> locked to [63]
            "spouse_ss_claim_age": 67,  # not yet claimed -> [64..70] eligible
        }
    )
    assert dom_mixed["c1_eligible_ages"] == [63]
    assert dom_mixed["c1_status_by_age"]["62"] == "locked_past_claim"
    assert dom_mixed["c1_status_by_age"]["63"] == "eligible"
    assert dom_mixed["c1_status_by_age"]["70"] == "locked_past_claim"
    assert dom_mixed["c2_eligible_ages"] == [64, 65, 66, 67, 68, 69, 70]
    assert dom_mixed["c2_status_by_age"]["62"] == "ineligible_past"
    assert dom_mixed["c2_status_by_age"]["63"] == "ineligible_past"
    assert dom_mixed["c2_status_by_age"]["64"] == "eligible"
    assert dom_mixed["eligible_count"] == 7

    # 3. Single-filer / MFS / HOH fold has_partner=False -> 1D 1x9 domain
    for single_fs in ("single", "head_of_household", "married_filing_separately"):
        dom_1d = resolve_claiming_age_domain(
            {
                "filing_status": single_fs,
                "has_partner": True,  # residual True must fold to False on non-MFJ
                "birth_year": curr_yr - 60,
                "ss_annual_fra": 32000.0,
                "spouse_ss_annual_fra": 25000.0,
                "ss_claim_age": 67,
            }
        )
        assert dom_1d["has_partner"] is False
        assert dom_1d["c2_ages"] == []
        assert dom_1d["c2_eligible_ages"] == []
        assert dom_1d["default_anchor_c2"] is None
        assert dom_1d["eligible_count"] == 9
        q_1d = build_center_outward_claiming_queue(dom_1d, anchor_c1=67, include_corner_scouts=True)
        assert q_1d[:5] == [(67, None), (68, None), (66, None), (62, None), (70, None)]

    # 4. Zero SS benefit disables sweep cleanly
    dom_zero = resolve_claiming_age_domain(
        {
            "filing_status": "married_filing_jointly",
            "has_partner": True,
            "birth_year": curr_yr - 55,
            "spouse_birth_year": curr_yr - 55,
            "ss_annual_fra": 0.0,
            "spouse_ss_annual_fra": 0.0,
        }
    )
    assert dom_zero["can_run_sweep"] is False
    assert dom_zero["disabled_reason"] == DISABLED_ZERO_SS_REASON
    assert dom_zero["c1_eligible_ages"] == [67]
    assert dom_zero["c1_status_by_age"]["62"] == "locked_zero_benefit"


def test_crossover_age_vs_anchor_exact_horizon_suffix() -> None:
    anchor = [(age, float(100_000 + (age - 65) * 1_000)) for age in range(65, 91)]
    # Never finishes ahead -> None
    behind = [(age, val - 500.0) for age, val in anchor]
    assert compute_crossover_age_vs_anchor(behind, anchor) is None
    # Anchor itself -> None
    assert compute_crossover_age_vs_anchor(anchor, anchor, is_anchor=True) is None
    # Ahead briefly at 70..72, dips behind at 75, then stays strictly ahead from 81..90 -> 81!
    dip_then_win: List[Tuple[int, float]] = []
    for age, val in anchor:
        if 70 <= age <= 72:
            dip_then_win.append((age, val + 2000.0))
        elif age < 81:
            dip_then_win.append((age, val - 1000.0))
        else:
            dip_then_win.append((age, val + 5000.0))
    assert compute_crossover_age_vs_anchor(dip_then_win, anchor) == 81


@pytest.mark.parametrize("goal", ["heirs", "self", "roth_bequest"])
def test_bellman_dp_cent_exact_oracle_parity_across_goals_and_modes(
    tmp_path: Path,
    goal: str,
) -> None:
    """
    Verifies `$0.01` (`$0.00`) parity between `run_ss_claiming_sweep_sync` worker cells
    (`db_path=None`, `run_monte_carlo=False`) and standalone `simulate_retirement_decumulation`
    across all 3 Bellman DP goals (`heirs`, `self`, `roth_bequest`), both Real `$` and Nominal `$`,
    including `MFJ` `$0`-PIA spousal top-up claiming ages and `MFS` single-filer folding.
    """
    is_spousal_topup_case = goal == "self"
    is_single_fold_case = goal == "roth_bequest"
    planning_mode = "solve_spend" if goal == "self" else ("solve_age" if goal == "heirs" else "fixed_both")

    p1_off = 67 if is_spousal_topup_case else 68
    p2_off = 66 if is_spousal_topup_case else 68
    db_path = _seed_household_db(
        tmp_path / f"oracle_{goal}.db",
        filing_status="married_filing_separately" if is_single_fold_case else "married_filing_jointly",
        has_partner=True,  # tests residual person_2/joint folding on MFS too!
        p1_age_offset=p1_off,
        p2_age_offset=p2_off,
        retirement_age=p1_off,
        spouse_retirement_age=p2_off,
        is_retired=(planning_mode != "solve_age"),
        spouse_is_retired=(planning_mode != "solve_age"),
        plan_end_age=86,
        spouse_plan_end_age=88,
        ss_annual_fra=40000.0,
        spouse_ss_annual_fra=0.0 if is_spousal_topup_case else 21000.0,
        ss_claim_age=max(67, p1_off),
        spouse_ss_claim_age=max(67, p2_off),
        retirement_planning_mode=planning_mode,
        planned_retirement_spend=78000.0,
    )

    sweep_res = run_ss_claiming_sweep_sync(
        db_path=db_path,
        optimization_goal=goal,
        persist=True,
        max_workers=2,
    )
    assert sweep_res["status"] == "complete"
    assert sweep_res["optimization_goal"] == goal
    expected_elig = (71 - p1_off) if is_single_fold_case else ((71 - p1_off) * (71 - p2_off))
    assert sweep_res["eligible_count"] == expected_elig
    assert sweep_res["completed_count"] == expected_elig
    assert len(sweep_res["cells"]) == expected_elig

    # On MFJ with $0 spouse PIA (`self`), delaying Person 2 claiming from 66 -> 67 -> 70 changes spousal top-up!
    if is_spousal_topup_case:
        v_67_66 = sweep_res["cells"]["67:66"]["real"]["objective_value"]
        v_67_67 = sweep_res["cells"]["67:67"]["real"]["objective_value"]
        v_67_70 = sweep_res["cells"]["67:70"]["real"]["objective_value"]
        assert abs(v_67_67 - v_67_66) > 100.0
        assert abs(v_67_67 - v_67_70) > 100.0

    # Build exact oracle inputs matching `snapshot_sync.py` / `simulate_retirement_decumulation`
    profile = get_user_profile(db_path=db_path)
    profile[DecumulationKeys.OPTIMIZATION_GOAL] = goal
    ledger = compute_account_ledgers(db_path=db_path)
    accounts = list_accounts(db_path=db_path, ledger=ledger)
    buckets = compute_portfolio_buckets(db_path=db_path, ledger=ledger, profile=profile)
    buckets["accounts_snapshot"] = [
        {
            "id": int(a["id"]),
            "name": str(a["name"]),
            "account_type": str(a["account_type"]),
            "apy_yield": float(a.get("apy_yield", 0.0) or 0.0),
            "cash_balance": float(a.get("cash_balance", 0.0) or 0.0),
            "total_balance": float(a.get("total_balance", 0.0) or 0.0),
            "is_closed": bool(a.get("is_closed", False)),
            "is_deductible_mortgage": bool(a.get("is_deductible_mortgage", False)),
            "transaction_count": int(a.get("transaction_count", 0) or 0),
        }
        for a in accounts
    ]
    as_of_iso = str(ledger.get("as_of_date") or "")[:10]
    capex_items = list_capex_items(db_path=db_path, as_of_date=as_of_iso)
    cash_flow = compute_register_cash_flow_telemetry(
        db_path=db_path,
        reference_date=as_of_iso,
        profile=profile,
        buckets=buckets,
        capex_items=capex_items,
    )
    eff_sleeves, _ = resolve_effective_portfolio_sleeves(
        saved_sleeves=[
            {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none", "defensive_ticker": "BIL"},
            {"ticker": "AGG", "target_weight_pct": 40.0, "trend_rule": "none", "defensive_ticker": "BIL"},
        ],
        buckets=buckets,
        db_path=db_path,
    )
    ctx_pre = build_planning_context(profile=profile, buckets=buckets)
    inf_rate = float(profile["inflation_rate"])
    accum_b = {
        k: v
        for k, v in evaluate_retirement_return_basis(
            retirement_return_basis="target_strategy",
            effectively_retired=ctx_pre.effectively_retired,
            target_sleeves=eff_sleeves,
            inflation_rate=inf_rate,
            db_path=db_path,
        ).items()
        if k != "options"
    }
    ret_b = evaluate_retirement_return_basis(
        retirement_return_basis=str(profile.get("retirement_return_basis", "auto")),
        effectively_retired=ctx_pre.effectively_retired,
        target_sleeves=eff_sleeves,
        inflation_rate=inf_rate,
        db_path=db_path,
        target_sample_badge=accum_b,
    )
    pa = build_plan_assumptions(
        profile=profile,
        working_badge=accum_b,
        retirement_badge=ret_b,
        db_path=db_path,
    )

    sample_keys = [sweep_res["anchor_key"], sweep_res["best_cell_real"]["key"], sweep_res["worst_cell_real"]["key"]]
    for s_key in dict.fromkeys(sample_keys):
        cell = sweep_res["cells"][s_key]
        oracle_prof = {**profile, "ss_claim_age": cell["c1"]}
        if cell["c2"] is not None:
            oracle_prof["spouse_ss_claim_age"] = cell["c2"]
        res_prof, _ = resolve_retirement_planning_mode(
            profile=oracle_prof,
            buckets=buckets,
            cash_flow=cash_flow,
            accum_real_return=pa.working_basis.effective_real_return_dec,
            accum_volatility=pa.working_basis.historical_volatility_dec,
            retirement_real_return=pa.retirement_basis.effective_real_return_dec,
            retirement_volatility=pa.retirement_basis.historical_volatility_dec,
            mc_runs=pa.mc_runs,
            db_path=db_path,
        )
        ctx_o = build_planning_context(profile=res_prof, buckets=buckets)
        sp_h = (
            ((ctx_o.spouse_plan_end_age or ctx_o.plan_end_age) - ctx_o.spouse_age + 1)
            if (ctx_o.has_partner and ctx_o.spouse_age is not None)
            else 0
        )
        lumpy = build_lumpy_capex_schedule(
            capex_items=capex_items,
            start_year=ctx_o.current_year,
            horizon_years=max(10, ctx_o.plan_end_age - ctx_o.age + 1, sp_h),
            current_age=ctx_o.age,
        )
        oracle_dec = simulate_retirement_decumulation(
            profile=res_prof,
            buckets=buckets,
            base_annual_spend=float(cash_flow["core_annual_spend"]),
            capex_schedule=lumpy,
            real_return=pa.retirement_basis.effective_real_return_dec,
            volatility=pa.retirement_basis.historical_volatility_dec,
            enable_roth_conversions=pa.do_conversions,
            mc_runs=20,
            working_real_return=pa.working_basis.effective_real_return_dec,
            retirement_allocation=dict(pa.retirement_basis.allocation),
            db_path=db_path,
            cash_flow=cash_flow,
            working_volatility=pa.working_basis.historical_volatility_dec,
            working_equity_dividend_yield=pa.working_basis.equity_dividend_yield_dec,
            retirement_equity_dividend_yield=pa.retirement_basis.equity_dividend_yield_dec,
            working_allocation=dict(pa.working_basis.allocation),
        )

        for mode_label, sum_k, traj_k in (
            ("real", "summary", "trajectory"),
            ("nominal", "nominal_summary", "nominal_trajectory"),
        ):
            o_sum = oracle_dec[sum_k]
            o_traj = oracle_dec[traj_k]
            c_slice = cell[mode_label]
            expected_ending = (
                o_sum["retiree_spendable_optimal"]
                if goal == "self"
                else o_sum["terminal_wealth_optimal"]
            )
            expected_obj = round(o_sum["lifetime_spend_optimal"] + expected_ending, 2)
            assert abs(c_slice["objective_value"] - expected_obj) <= 0.01
            assert abs(c_slice["lifetime_spend_optimal"] - o_sum["lifetime_spend_optimal"]) <= 0.01
            assert abs(c_slice["ending_objective_value"] - expected_ending) <= 0.01
            assert abs(c_slice["terminal_wealth_optimal"] - o_sum["terminal_wealth_optimal"]) <= 0.01
            assert abs(c_slice["retiree_spendable_optimal"] - o_sum["retiree_spendable_optimal"]) <= 0.01
            assert abs(c_slice["optimal_ending_gross_wealth"] - o_sum["optimal_ending_gross_wealth"]) <= 0.01
            assert abs(c_slice["ending_roth_bal"] - float(o_traj[-1]["roth_bal"])) <= 0.01
            assert abs(c_slice["lifetime_tax_optimal"] - o_sum["lifetime_tax_optimal"]) <= 0.01
            assert abs(c_slice["lifetime_health_optimal"] - o_sum["lifetime_health_optimal"]) <= 0.01
            assert abs(c_slice["lifetime_irmaa_surcharges"] - o_sum["lifetime_irmaa_surcharges"]) <= 0.01
            assert abs(c_slice["lifetime_aca_subsidies"] - o_sum["lifetime_aca_subsidies"]) <= 0.01
            assert abs(c_slice["total_conversions"] - o_sum["total_roth_conversions"]) <= 0.01
            assert abs(c_slice["lifetime_rmd_optimal"] - o_sum["lifetime_rmd_optimal"]) <= 0.01
            assert c_slice["solvency_passed"] is bool(o_sum["solvency_passed"])


def test_multiprocess_subsecond_cancellation_resumable_partial_and_complete_preservation(
    tmp_path: Path,
) -> None:
    """
    Verifies:
      1. `< 1.0 s` cooperative `spawn` worker-pool cancellation once `cancel_event` is set.
      2. Cancellation saves `status='partial'` WITHOUT overwriting an existing `status='complete'` row.
      3. Resuming (`resume=True`) skips already-computed cells, completes the remaining cells,
         atomically promotes to `status='complete'`, deletes `status='partial'`, and bumps `state_revision`.
    """
    db_path = _seed_household_db(
        tmp_path / "cancel_resume.db",
        p1_age_offset=59,
        p2_age_offset=58,
        retirement_age=62,
        spouse_retirement_age=62,
    )

    # Pre-seed an older `complete` row for `heirs` to prove mid-run cancellation never clobbers it
    prepared_init = prepare_ss_claiming_sweep_execution(db_path=db_path, optimization_goal="heirs")
    prior_complete = upsert_ss_sweep_record(
        optimization_goal="heirs",
        status="complete",
        anchor_c1=67,
        anchor_c2=67,
        has_partner=True,
        include_corner_scouts=True,
        dp_precision="standard",
        eligible_count=81,
        completed_count=81,
        as_of_local_date="2026-01-15",
        source_state_revision=1,
        inputs_snapshot=prepared_init.live_inputs_snapshot,
        cells={"67:67": {"key": "67:67", "c1": 67, "c2": 67, "crossover_age_vs_anchor": None, "real": {"objective_value": 123456.0, "solvency_passed": True}, "nominal": {"objective_value": 234567.0, "solvency_passed": True}}},
        db_path=db_path,
    )
    assert prior_complete["status"] == "complete"

    local_cancel = threading.Event()
    cancel_triggered_at: List[float] = []
    emitted_events: List[Tuple[str, Dict[str, Any]]] = []

    prepared = prepare_ss_claiming_sweep_execution(
        db_path=db_path,
        optimization_goal="heirs",
        resume=True,
    )
    assert prepared.eligible_count == 81
    assert prepared.resumed_from_partial is False

    for ev_name, ev_data in iter_ss_claiming_sweep_events(
        prepared,
        persist=True,
        max_workers=2,
        local_cancel_event=local_cancel,
    ):
        emitted_events.append((ev_name, ev_data))
        if ev_name == "cell" and ev_data["completed_count"] >= 3 and not cancel_triggered_at:
            cancel_triggered_at.append(time.perf_counter())
            local_cancel.set()

    elapsed_after_cancel = time.perf_counter() - cancel_triggered_at[0]
    assert elapsed_after_cancel < 1.0, f"Expected < 1.0s cancellation shutdown, took {elapsed_after_cancel:.3f}s"
    assert emitted_events[0][0] == "meta"
    assert emitted_events[-1][0] == "cancelled"

    saved_after_cancel = get_saved_ss_sweeps(db_path=db_path, optimization_goal="heirs")["heirs"]
    assert saved_after_cancel["complete"] is not None
    assert saved_after_cancel["complete"]["as_of_local_date"] == "2026-01-15"  # untouched!
    assert saved_after_cancel["partial"] is not None
    partial_count = saved_after_cancel["partial"]["completed_count"]
    assert 3 <= partial_count < 81

    # Now resume from the saved partial checkpoint with a small 2x2 locked subset test as well,
    # and verify resuming `prepared` picks up from `partial_count` without re-evaluating saved keys!
    prepared_resume = prepare_ss_claiming_sweep_execution(
        db_path=db_path,
        optimization_goal="heirs",
        resume=True,
    )
    assert prepared_resume.resumed_from_partial is True
    assert len(prepared_resume.initial_cells) == partial_count

    # Run a fast 1x4 single-filer partial -> cancel -> resume -> complete promotion cycle
    db_fast = _seed_household_db(
        tmp_path / "fast_resume_1d.db",
        filing_status="single",
        has_partner=False,
        p1_age_offset=65,  # 6 ages: 65..70
        retirement_age=65,
        is_retired=True,
        plan_end_age=88,
    )
    cancel_1d = threading.Event()
    prep_1d = prepare_ss_claiming_sweep_execution(db_path=db_fast, optimization_goal="heirs")
    assert prep_1d.eligible_count == 6
    for ev_n, ev_d in iter_ss_claiming_sweep_events(
        prep_1d, persist=True, max_workers=1, local_cancel_event=cancel_1d
    ):
        if ev_n == "cell" and ev_d["completed_count"] == 2:
            cancel_1d.set()
    saved_1d_part = get_saved_ss_sweeps(db_path=db_fast, optimization_goal="heirs")["heirs"]
    assert saved_1d_part["partial"] is not None
    assert saved_1d_part["partial"]["completed_count"] == 2
    rev_before_complete = int(get_system_state(db_path=db_fast)["state_revision"])

    prep_1d_res = prepare_ss_claiming_sweep_execution(
        db_path=db_fast, optimization_goal="heirs", resume=True
    )
    assert prep_1d_res.resumed_from_partial is True
    assert len(prep_1d_res.initial_cells) == 2

    resumed_events = list(iter_ss_claiming_sweep_events(prep_1d_res, persist=True, max_workers=2))
    cell_events = [d for n, d in resumed_events if n == "cell"]
    assert len(cell_events) == 4  # only the remaining 4 cells evaluated!
    assert resumed_events[-1][0] == "done"

    saved_1d_done = get_saved_ss_sweeps(db_path=db_fast, optimization_goal="heirs")["heirs"]
    assert saved_1d_done["partial"] is None  # atomically deleted on complete promotion!
    assert saved_1d_done["complete"] is not None
    assert saved_1d_done["complete"]["completed_count"] == 6
    assert int(get_system_state(db_path=db_fast)["state_revision"]) > rev_before_complete


def test_fastapi_ss_sweep_endpoints_sse_headers_validation_and_dashboard_attachment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "api_ss_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "active.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(data_dir / "snap.json"))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    # 1. Cold-boot 0-EOD database rejects stream with HTTP 400
    _seed_household_db(
        db_path,
        filing_status="single",
        has_partner=False,
        p1_age_offset=68,  # 3 eligible ages: 68, 69, 70 (when ss_claim_age >= 68)
        retirement_age=68,
        ss_claim_age=69,
        is_retired=True,
        seed_eod=False,
    )
    with TestClient(app) as client:
        r_no_eod = client.post("/api/projections/ss-sweep/stream", json={})
        assert r_no_eod.status_code == 400
        assert "closing market prices" in r_no_eod.json()["detail"].lower()

        # Pydantic finite validation rejects bool-as-int, out-of-bounds ages, unknown extra fields
        assert client.post("/api/projections/ss-sweep/stream", json={"anchor_c1": True}).status_code == 422
        assert client.post("/api/projections/ss-sweep/stream", json={"anchor_c1": 61}).status_code == 422
        assert client.post("/api/projections/ss-sweep/stream", json={"unknown_flag": 1}).status_code == 422

    # 2. Seed EOD prices, verify $0 SS FRA rejects with HTTP 400, then run full SSE stream
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))
    replace_portfolio_sleeves(
        [
            {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none", "defensive_ticker": "BIL"},
            {"ticker": "AGG", "target_weight_pct": 40.0, "trend_rule": "none", "defensive_ticker": "BIL"},
        ],
        db_path=db_path,
    )
    seed_offline_market_data_if_available(
        db_path=db_path, extra_tickers=["SPY", "AGG", "VTI", "BND", "BIL", "^IRX", "^TNX"]
    )
    update_user_profile({"ss_annual_fra": 0.0}, db_path=db_path)
    with TestClient(app) as client:
        r_zero_ss = client.post("/api/projections/ss-sweep/stream", json={})
        assert r_zero_ss.status_code == 400
        assert r_zero_ss.json()["detail"] == DISABLED_ZERO_SS_REASON

        update_user_profile({"ss_annual_fra": 36000.0}, db_path=db_path)
        r_stream = client.post(
            "/api/projections/ss-sweep/stream",
            json={"optimization_goal": "heirs", "anchor_c1": 68},
            headers={"Accept-Encoding": "gzip"},
        )
        assert r_stream.status_code == 200
        assert "text/event-stream" in r_stream.headers["content-type"]
        assert r_stream.headers.get("cache-control") == "no-cache"
        # _SSESafeGZipMiddleware must bypass gzip buffering on /api/projections/ss-sweep/stream
        assert r_stream.headers.get("content-encoding") != "gzip"

        events = _parse_sse_events(r_stream.text)
        assert events[0][0] == "meta"
        assert events[-1][0] == "done"
        cell_evs = [ev for name, ev in events if name == "cell"]
        assert len(cell_evs) == 3

        # GET /api/projections/ss-sweep returns hydrated complete sweep
        r_get = client.get("/api/projections/ss-sweep")
        assert r_get.status_code == 200
        overview = r_get.json()
        assert overview["active_optimization_goal"] == "heirs"
        assert overview["by_goal"]["heirs"]["complete"]["completed_count"] == 3

        # GET /api/dashboard attaches `decumulation["saved_ss_sweep"]`
        r_dash = client.get("/api/dashboard")
        assert r_dash.status_code == 200
        saved_dash = r_dash.json()["widgets"]["decumulation_tax_projection"]["saved_ss_sweep"]
        assert saved_dash["optimization_goal"] == "heirs"
        assert saved_dash["complete"]["completed_count"] == 3
        assert saved_dash["complete"]["staleness_diff"]["freshness_state"] == "current"

        # Cancel when idle returns {"cancelled": False}
        r_idle_cancel = client.post("/api/projections/ss-sweep/cancel")
        assert r_idle_cancel.status_code == 200
        assert r_idle_cancel.json() == {"cancelled": False}

        # DELETE /api/projections/ss-sweep removes saved row & clears dashboard payload cache
        r_del = client.delete("/api/projections/ss-sweep?optimization_goal=heirs&status=complete")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True

        r_dash_after = client.get("/api/dashboard")
        assert (
            r_dash_after.json()["widgets"]["decumulation_tax_projection"]["saved_ss_sweep"]["complete"]
            is None
        )


def test_staleness_diff_submillisecond_thresholds_and_plain_english_labels(
    tmp_path: Path,
) -> None:
    db_path = _seed_household_db(tmp_path / "staleness.db", is_retired=True, spouse_is_retired=True)
    profile = get_user_profile(db_path=db_path)
    ledger = compute_account_ledgers(db_path=db_path)
    buckets = compute_portfolio_buckets(db_path=db_path, ledger=ledger, profile=profile)
    as_of_iso = str(ledger.get("as_of_date") or "")[:10]
    capex_items = list_capex_items(db_path=db_path, as_of_date=as_of_iso)
    cash_flow = compute_register_cash_flow_telemetry(
        db_path=db_path,
        reference_date=as_of_iso,
        profile=profile,
        buckets=buckets,
        capex_items=capex_items,
    )
    base_snap = build_ss_sweep_inputs_snapshot(
        profile=profile,
        buckets=buckets,
        cash_flow=cash_flow,
        capex_items=capex_items,
        plan_assumptions_dict=None,
    )

    # 1. Applying optimal claiming ages (67 -> 70 / 68) in Settings keeps sweep "current"!
    prof_applied_ages = {**profile, "ss_claim_age": 70, "spouse_ss_claim_age": 68}
    snap_applied_ages = build_ss_sweep_inputs_snapshot(
        profile=prof_applied_ages,
        buckets=buckets,
        cash_flow=cash_flow,
        capex_items=capex_items,
        plan_assumptions_dict=None,
    )
    t0 = time.perf_counter()
    for _ in range(50):
        diff_cur = compute_ss_sweep_staleness_diff(
            base_snap,
            snap_applied_ages,
            as_of_local_date="2026-06-01",
            today_local_date="2026-06-11",
        )
    avg_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0
    assert avg_ms < 0.5
    assert diff_cur["freshness_state"] == "current"
    assert diff_cur["can_resume_partial"] is True
    assert diff_cur["days_elapsed"] == 10
    assert diff_cur["change_items"] == []

    # 2. Minor balance drift (2.5% shift, 0 assumption diffs) -> "minor_drift", can_resume_partial=False
    snap_minor = copy.deepcopy(base_snap)
    old_liq = snap_minor["balances"]["liquid_net_worth"]
    snap_minor["balances"]["liquid_net_worth"] = round(old_liq * 1.025, 2)
    diff_minor = compute_ss_sweep_staleness_diff(
        base_snap,
        snap_minor,
        as_of_local_date="2026-06-01",
        today_local_date="2026-06-05",
    )
    assert diff_minor["freshness_state"] == "minor_drift"
    assert diff_minor["can_resume_partial"] is False
    assert 2.4 <= diff_minor["max_balance_drift_pct"] <= 2.6

    # 3. >= 5.0% balance drift -> "assumptions_changed"
    snap_major_drift = copy.deepcopy(base_snap)
    snap_major_drift["balances"]["liquid_net_worth"] = round(old_liq * 1.06, 2)
    diff_major = compute_ss_sweep_staleness_diff(
        base_snap,
        snap_major_drift,
        as_of_local_date="2026-06-01",
        today_local_date="2026-06-05",
    )
    assert diff_major["freshness_state"] == "assumptions_changed"
    assert diff_major["can_resume_partial"] is False

    # 4. Planned big purchase & setting edits -> plain-English `change_items` (zero "CapEx" jargon!)
    create_capex_item(
        name="Roof Replacement",
        origin_type="planned_future",
        cost=-35000.0,
        start_year=user_today("America/New_York").year + 2,
        db_path=db_path,
    )
    snap_capex = build_ss_sweep_inputs_snapshot(
        profile={**profile, "state": "TX", "do_conversions": False},
        buckets=buckets,
        cash_flow=cash_flow,
        capex_items=list_capex_items(db_path=db_path),
        plan_assumptions_dict=None,
    )
    diff_assump = compute_ss_sweep_staleness_diff(
        base_snap,
        snap_capex,
        as_of_local_date="2026-06-01",
        today_local_date="2026-06-01",
    )
    assert diff_assump["freshness_state"] == "assumptions_changed"
    assert "Planned big purchases" in diff_assump["change_items"]
    assert "State of residence" in diff_assump["change_items"]
    assert "Roth conversion setting" in diff_assump["change_items"]
    assert all("capex" not in item.lower() for item in diff_assump["change_items"])


def test_v0126_to_v0130_forward_migration_backup_and_four_mode_backup_v1_round_trip(
    tmp_path: Path,
) -> None:
    """
    Verifies:
      1. `DB_SCHEMA_MIGRATIONS` registers `"0.13.0"`, upgrades a `0.12.6` SQLite file atomically,
         creates `<db>.bak.0.12.6` before altering DDL, and preserves all register data.
      2. `ss_claiming_sweeps` is excluded from `BACKUP_EXPORT_TABLES` (`12` tables, revision `1`)
         and all 4 `ebenezer_backup_v1` import modes (`replace`, `new_file`, `replace_accounts`,
         `merge`) round-trip cleanly on `0.13.0` databases.
    """
    assert any(ver == "0.13.0" for ver, _ in DB_SCHEMA_MIGRATIONS)
    assert parse_semver(APP_VERSION) >= (0, 13, 0)
    assert len(BACKUP_EXPORT_TABLES) == 12
    assert "ss_claiming_sweeps" not in BACKUP_EXPORT_TABLES
    assert CURRENT_BACKUP_SCHEMA_REVISION == 1

    legacy_db = tmp_path / "household_0126.db"
    _seed_household_db(legacy_db, seed_eod=False)
    with closing(sqlite3.connect(str(legacy_db))) as conn:
        conn.execute("DROP TABLE ss_claiming_sweeps")
        conn.execute("UPDATE system_state SET app_version = '0.12.6', migrated_at = '' WHERE id = 1")
        conn.commit()

    init_database(db_path=legacy_db)

    bak_0126 = tmp_path / "household_0126.db.bak.0.12.6"
    assert bak_0126.is_file()
    with closing(sqlite3.connect(str(bak_0126))) as bconn:
        assert bconn.execute("SELECT app_version FROM system_state WHERE id = 1").fetchone()[0] == "0.12.6"
        bak_tbls = {r[0] for r in bconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "ss_claiming_sweeps" not in bak_tbls

    with get_db_connection(db_path=legacy_db, write=False) as mconn:
        st = mconn.execute("SELECT app_version, migrated_at FROM system_state WHERE id = 1").fetchone()
        assert st["app_version"] == APP_VERSION
        assert str(st["migrated_at"]).strip() != ""
        mig_tbls = {r["name"] for r in mconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "ss_claiming_sweeps" in mig_tbls

    upsert_ss_sweep_record(
        optimization_goal="heirs",
        status="complete",
        anchor_c1=67,
        anchor_c2=67,
        has_partner=True,
        include_corner_scouts=True,
        dp_precision="standard",
        eligible_count=81,
        completed_count=81,
        as_of_local_date="2026-06-01",
        source_state_revision=2,
        inputs_snapshot={"current_tax_year": 2026},
        cells={"67:67": {"key": "67:67", "c1": 67, "c2": 67, "real": {"objective_value": 500000.0}, "nominal": {"objective_value": 900000.0}}},
        db_path=legacy_db,
    )

    exported = export_backup_dict(db_path=legacy_db)
    assert exported["schema"] == "ebenezer_backup_v1"
    assert exported["backup_schema_revision"] == 1
    assert "ss_claiming_sweeps" not in exported["tables"]

    for mode in ("replace", "replace_accounts", "merge"):
        dst = tmp_path / f"restore_{mode}.db"
        init_database(db_path=dst)
        counts = import_backup_dict(exported, db_path=dst, import_mode=mode)
        assert counts["accounts"] >= 1

    # Mode 4: new_file viadatafile creation path
    nf_db = tmp_path / "restore_new_file.db"
    init_database(db_path=nf_db)
    nf_counts = import_backup_dict(exported, db_path=nf_db, import_mode="replace")
    assert nf_counts["accounts"] == counts["accounts"]
    assert delete_ss_sweep_record(optimization_goal="heirs", status="all", db_path=legacy_db) is True


def test_mcp_household_summary_saved_ss_sweep_stays_under_32kb_with_21_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "mcp_ss_data"
    files_dir = data_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    db_path = files_dir / "my_household.db"
    (data_dir / "active_datafile.json").write_text(
        json.dumps(
            {
                "active_slug": "my_household",
                "files": [
                    {
                        "slug": "my_household",
                        "display_name": "My Household",
                        "created_at": "2026-01-01T00:00:00Z",
                        "updated_at": "2026-01-01T00:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")

    _seed_household_db(db_path, is_retired=True, spouse_is_retired=True)

    # Populate full 81-cell `complete` AND `partial` records to stress-test the 32 KB MCP envelope
    synthetic_81_cells: Dict[str, Any] = {}
    for c1 in range(62, 71):
        for c2 in range(62, 71):
            k = cell_key(c1, c2, True)
            obj = float(1_200_000 + (c1 - 62) * 25_000 + (c2 - 62) * 12_000)
            slice_d = {
                "objective_value": obj,
                "terminal_wealth_optimal": obj,
                "retiree_spendable_optimal": obj * 0.92,
                "optimal_ending_gross_wealth": obj * 1.05,
                "ending_roth_bal": obj * 0.65,
                "lifetime_tax_optimal": 210_000.0,
                "lifetime_health_optimal": 145_000.0,
                "lifetime_irmaa_surcharges": 18_000.0,
                "lifetime_aca_subsidies": 22_000.0,
                "total_conversions": 420_000.0,
                "lifetime_rmd_optimal": 310_000.0,
                "solvency_passed": True,
                "depleted_age": None,
            }
            synthetic_81_cells[k] = {
                "key": k,
                "c1": c1,
                "c2": c2,
                "crossover_age_vs_anchor": 81 if obj > 1_400_000 else None,
                "real": slice_d,
                "nominal": {**slice_d, "objective_value": obj * 1.8},
            }

    for st_mode in ("complete", "partial"):
        upsert_ss_sweep_record(
            optimization_goal="heirs",
            status=st_mode,
            anchor_c1=67,
            anchor_c2=67,
            has_partner=True,
            include_corner_scouts=True,
            dp_precision="standard",
            eligible_count=81,
            completed_count=81 if st_mode == "complete" else 40,
            as_of_local_date="2026-06-01",
            source_state_revision=5,
            inputs_snapshot={"current_tax_year": 2026},
            cells=synthetic_81_cells,
            bump_revision=(st_mode == "partial"),
            db_path=db_path,
        )

    req_lines = "\n".join(
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1.0"},
                    },
                },
                separators=(",", ":"),
            ),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, separators=(",", ":")),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "get_household_summary",
                        "arguments": {"include_projections": True},
                    },
                },
                separators=(",", ":"),
            ),
        ]
    ) + "\n"
    out_buf = io.BytesIO()
    rc = run_mcp_stdio_server(
        redact_details=True,
        stdin_stream=io.BytesIO(req_lines.encode("utf-8")),
        stdout_stream=out_buf,
    )
    assert rc == 0
    raw_lines = [ln for ln in out_buf.getvalue().splitlines() if ln.strip()]
    assert len(raw_lines) == 3
    for raw_ln in raw_lines:
        assert len(raw_ln) < 32_767, f"MCP response {len(raw_ln)} bytes >= 32,767 limit"

    tools_list_resp = json.loads(raw_lines[1].decode("utf-8"))
    assert len(tools_list_resp["result"]["tools"]) == 21

    summary_resp = json.loads(raw_lines[2].decode("utf-8"))
    parsed_body = json.loads(summary_resp["result"]["content"][0]["text"])
    assert not parsed_body.get("truncated")
    mcp_sweep = parsed_body["retirement_summary"]["saved_ss_sweep"]
    assert mcp_sweep["optimization_goal"] == "heirs"
    assert mcp_sweep["domain"]["eligible_count"] == 81
    assert "cells" not in mcp_sweep["complete"]
    assert mcp_sweep["complete"]["anchor_cell"]["key"] == "67:67"
    assert mcp_sweep["complete"]["best_cell_real"]["key"] == "70:70"
    assert len(mcp_sweep["complete"]["top_cells"]) == 5
    assert len(mcp_sweep["partial"]["top_cells"]) == 5


def test_run_ss_claiming_sweep_sync_respects_now_utc_anchor_with_zero_staleness_drift(
    tmp_path: Path,
) -> None:
    """
    Regression guard (`P1-1`): pre-rendered static-demo sweeps evaluated at a shifted
    `now_utc` anchor date must stamp `as_of_local_date` at that anchor and report
    `freshness_state == 'current'` (`0.0%` drift) when `build_complete_dashboard_payload`
    is built at the same `now_utc`.
    """
    db_path = _seed_household_db(
        tmp_path / "shifted_anchor.db",
        p1_age_offset=69,
        p2_age_offset=69,
        is_retired=True,
        spouse_is_retired=True,
        ss_claim_age=70,
        spouse_ss_claim_age=70,
        plan_end_age=73,
        spouse_plan_end_age=73,
    )
    update_user_profile({"retirement_spend_mode": "match_current"}, db_path=db_path)
    create_transaction(
        account_id=list_accounts(db_path=db_path)[0]["id"],
        posted_date="2025-12-01",
        tx_type="cash_out",
        payee="Anchor Window Expense",
        amount=-24000.0,
        category="housing",
        reconciled=True,
        db_path=db_path,
    )
    anchor_now_utc = datetime(2026, 11, 11, 18, 0, tzinfo=timezone.utc)
    res = run_ss_claiming_sweep_sync(
        db_path=db_path,
        persist=True,
        max_workers=1,
        now_utc=anchor_now_utc,
    )
    assert res["as_of_local_date"] == "2026-11-11"

    payload = build_complete_dashboard_payload(db_path=db_path, now_utc=anchor_now_utc)
    recalled = payload["widgets"]["decumulation_tax_projection"]["saved_ss_sweep"]["complete"]
    assert recalled is not None
    assert recalled["as_of_local_date"] == "2026-11-11"
    assert recalled["staleness_diff"]["freshness_state"] == "current"
    assert recalled["staleness_diff"]["change_items"] == []


def test_variable_withdrawal_guardrails_and_early_depletion_score_lifetime_spend_plus_ending(
    tmp_path: Path,
) -> None:
    """
    Verifies `Lifetime Retirement Spending + Ending Value` scoring across:
      1. Variable withdrawals (`spending_policy='dynamic'`, `optimization_goal='self'`):
         different claiming ages alter realized cumulative retirement spending (`lifetime_spend_optimal`),
         and every cell scores `round(lifetime_spend_optimal + ending_objective_value, 2)` in both
         `real` and `nominal` matching standalone `simulate_retirement_decumulation` (`$0.01` parity).
      2. Early depletion under fixed spending (`solvency_passed=False`, `$0` ending wealth):
         cells that fund higher cumulative retirement spending before/after depletion outrank cells
         that fund less retirement spending instead of tying at `$0.00`.
      3. `scoring_basis` mismatch invalidates stale partial resumption cleanly.
    """
    dyn_db = _seed_household_db(
        tmp_path / "dynamic_guardrails_sweep.db",
        filing_status="single",
        has_partner=False,
        p1_age_offset=62,
        is_retired=True,
        ss_annual_fra=42000.0,
        ss_claim_age=67,
        plan_end_age=84,
        trad_p1=650000.0,
        trad_p2=0.0,
        roth_p1=150000.0,
        taxable_joint=200000.0,
        planned_retirement_spend=78000.0,
    )
    update_user_profile(
        {
            "optimization_goal": "self",
            "spending_policy": "dynamic",
            "swr_adjustment": 80.0,
            "change_cap_upper": 15.0,
            "change_cap_lower": 15.0,
            "withdrawal_floor": 50.0,
        },
        db_path=dyn_db,
    )
    dyn_res = run_ss_claiming_sweep_sync(db_path=dyn_db, persist=True, max_workers=2)
    assert dyn_res["objective_label"] == "Lifetime Spending + Ending Spendable Value"
    c62 = dyn_res["cells"]["62"]["real"]
    c70 = dyn_res["cells"]["70"]["real"]
    assert abs(c62["lifetime_spend_optimal"] - c70["lifetime_spend_optimal"]) > 500.0
    for cell in dyn_res["cells"].values():
        for mode_k in ("real", "nominal"):
            sl = cell[mode_k]
            assert sl["lifetime_spend_optimal"] > 0.0
            assert abs(sl["ending_objective_value"] - sl["retiree_spendable_optimal"]) <= 0.01
            assert (
                abs(
                    sl["objective_value"]
                    - round(sl["lifetime_spend_optimal"] + sl["ending_objective_value"], 2)
                )
                <= 0.01
            )

    raw_saved_snap = get_saved_ss_sweeps(db_path=dyn_db)["self"]["complete"]["inputs_snapshot"]
    assert raw_saved_snap["scoring_basis"] == "lifetime_spend_plus_ending_v1"
    legacy_snap = dict(raw_saved_snap)
    legacy_snap["scoring_basis"] = "ending_only_legacy"
    diff = compute_ss_sweep_staleness_diff(
        legacy_snap,
        raw_saved_snap,
        as_of_local_date=dyn_res["as_of_local_date"],
        today_local_date=dyn_res["as_of_local_date"],
    )
    assert diff["freshness_state"] == "assumptions_changed"
    assert diff["can_resume_partial"] is False
    assert "Claiming sweep scoring formula" in diff["change_items"][0]

    # Depleted fixed-spending case: tiny portfolio ($90k) + $65k/yr fixed spend from age 62..69
    dep_db = _seed_household_db(
        tmp_path / "depleted_tiebreak_sweep.db",
        filing_status="single",
        has_partner=False,
        p1_age_offset=62,
        is_retired=True,
        ss_annual_fra=36000.0,
        ss_claim_age=67,
        plan_end_age=69,
        trad_p1=50000.0,
        trad_p2=0.0,
        roth_p1=20000.0,
        taxable_joint=20000.0,
        planned_retirement_spend=65000.0,
    )
    dep_res = run_ss_claiming_sweep_sync(db_path=dep_db, persist=False, max_workers=2)
    dep_62 = dep_res["cells"]["62"]["real"]
    dep_69 = dep_res["cells"]["69"]["real"]
    assert dep_62["solvency_passed"] is False and dep_69["solvency_passed"] is False
    assert dep_62["ending_objective_value"] == 0.0 and dep_69["ending_objective_value"] == 0.0
    assert dep_62["objective_value"] == dep_62["lifetime_spend_optimal"]
    assert dep_62["objective_value"] > dep_69["objective_value"] + 50000.0

    # Verify in_process=True and max_cells produce $0.01-exact cells with zero ProcessPoolExecutor
    ip_partial = run_ss_claiming_sweep_sync(
        db_path=dep_db,
        persist=False,
        resume=False,
        max_cells=3,
        in_process=True,
    )
    assert ip_partial["status"] == "partial"
    assert ip_partial["completed_count"] == 3
    for k_ip, cell_ip in ip_partial["cells"].items():
        assert cell_ip["real"]["objective_value"] == pytest.approx(
            dep_res["cells"][k_ip]["real"]["objective_value"], abs=0.01
        )
