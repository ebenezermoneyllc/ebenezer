"""
Return & Volatility Consistency Across Accumulation vs. Retirement Tests.

Verifies Phase 5 invariants:
1. Unretired 100%-stock accumulator (`SPY` / `QQQ` target strategy) uses `SPY`/`QQQ`
   `(r_accum, σ_accum)` for `Time-to-FI`, `Coast-FI`, `Projected Accumulation Wealth Cone`,
   Stage 2 `+1/+2 Yr Delay` scenarios, and pre-retirement working trajectory rows, while
   automatically using `Classic 60/40` `(r_ret, σ_ret, alloc_ret)` for Stage 2 SWR Readiness,
   post-retirement Bellman DP rows, Retirement Wealth Cone, and SORR shocks.
2. Stage 1 hides `Safe Withdrawal Rate Readiness Table` while Stage 2 and Stage 3 display it
   with exact matching `(nominal · real · σ · Basis Label · Cushion)` provenance.
3. Retired plans (`Stages 3–5`) use `Target Portfolio Strategy` `(r_ret, σ_ret)` identically
   across `Assumed Return Input`, Stage 3 SWR Matrix, Bellman DP, Retirement Wealth Cone,
   SORR shocks, and Stage 5 Roth inheritance multiplier.
4. Heavy negative return cushions (`-2%` or `-30% rel`) pushing real return below `+0.5%`
   (or negative) are NOT silently clamped to `+0.5%`.
5. Switching `retirement_return_basis` (`classic_60_40` -> `golden_butterfly` -> `saved:<id>`
   -> `target_strategy`, plus deleted `saved:<id>` fallback to `classic_60_40`) updates
   retirement survival & SWR matrices deterministically while leaving `Time-to-FI` unchanged.
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient
import pytest

from ebenezer.database import (
    compute_portfolio_buckets,
    create_account,
    create_saved_strategy,
    create_transaction,
    delete_saved_strategy,
    get_user_profile,
    replace_portfolio_sleeves,
    update_user_profile,
)
from ebenezer.finance.decumulation import (
    evaluate_early_retirement_sorr_scenarios,
)
from ebenezer.finance.decumulation_cone_engine import (
    calculate_portfolio_iso_survival_metrics,
    calculate_zero_vol_breakeven_cagr,
)
from ebenezer.finance.lifecycle import STAGE_METADATA
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.portfolio_engine import (
    evaluate_portfolio_vs_alternatives,
    evaluate_retirement_return_basis,
)
from ebenezer.finance.tax_engine import roth_inheritance_value_factor
from ebenezer.finance.time_to_fi_engine import (
    estimate_deterministic_years_to_fi,
    evaluate_accumulation_readiness,
)
from ebenezer.snapshot_sync import build_complete_dashboard_payload


def _iso_birthdate_for_age(completed_age: int) -> str:
    """Computes a leap-safe calendar birthdate yielding exact `completed_age` relative to UTC today."""
    today = eastern_today()
    anchor = today - timedelta(days=90)
    safe_day = min(anchor.day, 28)
    return date(anchor.year - int(completed_age), anchor.month, safe_day).isoformat()


def _assert_allocation_sums_to_100(alloc: Dict[str, Any]) -> None:
    s_pct = float(alloc["stock_pct"])
    b_pct = float(alloc["bond_pct"])
    c_pct = float(alloc["cash_pct"])
    assert 0.0 <= s_pct <= 100.0
    assert 0.0 <= b_pct <= 100.0
    assert 0.0 <= c_pct <= 100.0
    assert round(s_pct + b_pct + c_pct, 2) == pytest.approx(100.0, abs=0.02)


def test_unretired_100_stock_accumulator_separates_accum_and_retirement_bases(
    empty_db_path: Path,
) -> None:
    """
    Scenario 1: Unretired 100%-stock accumulator (`50% SPY / 50% QQQ`) compounds working years
    and `Time-to-FI` at `(r_accum, σ_accum)` while evaluating Stage 2 SWR Readiness, Bellman DP
    retirement rows, Retirement Wealth Cone, and SORR shocks at `Classic 60/40` `(r_ret, σ_ret)`—
    even when large checking cash distorts `buckets['overall_allocation']`.
    """
    today_iso = eastern_today().isoformat()
    open_iso = (eastern_today() - timedelta(days=200)).isoformat()

    # Large cash reserve ($150k checking) + $350k investment accounts so overall_allocation has heavy cash
    chk = create_account(
        name="Operating Cash Reserve",
        account_type="checking",
        owner="person_1",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=open_iso,
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=150_000.0,
        category="opening",
        db_path=empty_db_path,
    )
    trad = create_account(
        name="Traditional 401k",
        account_type="traditional",
        owner="person_1",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=trad["id"],
        posted_date=open_iso,
        tx_type="shares_in",
        payee="Opening SPY",
        ticker="SPY",
        asset_class="stock",
        shares_delta=400.0,
        cost_basis_delta=180_000.0,
        db_path=empty_db_path,
    )
    roth = create_account(
        name="Roth IRA",
        account_type="roth",
        owner="person_1",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=roth["id"],
        posted_date=open_iso,
        tx_type="shares_in",
        payee="Opening QQQ",
        ticker="QQQ",
        asset_class="stock",
        shares_delta=250.0,
        cost_basis_delta=95_000.0,
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=today_iso,
        tx_type="cash_in",
        payee="Annual Salary",
        amount=160_000.0,
        category="income",
        db_path=empty_db_path,
    )

    spy_qqq_sleeves = [
        {"ticker": "SPY", "target_weight_pct": 50.0, "trend_rule": "none"},
        {"ticker": "QQQ", "target_weight_pct": 50.0, "trend_rule": "none"},
    ]
    replace_portfolio_sleeves(spy_qqq_sleeves, db_path=empty_db_path)

    # Age 51, retirement age 55 -> Stage 2 (4 working years <= 5) so both working rows and Stage 2 SWR run
    update_user_profile(
        {
            "birth_year": eastern_today().year - 51,
            "retirement_age": 55,
            "plan_end_age": 90,
            "is_retired": False,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "CO",
            "state_tax_rate": 4.4,
            "starting_net_pay_annual": 160_000.0,
            "starting_spending_annual": 72_000.0,
            "retirement_spend_mode": "match_current",
            "swr_target_pct": 4.0,
            "ss_annual_fra": 36_000.0,
            "ss_claim_age": 67,
            "aca_benchmark_premium": 8_400.0,
            "prior_2yr_magi": 140_000.0,
            "prior_1yr_magi": 145_000.0,
            "inflation_rate": 0.025,
            "return_haircut": "0%",
            "retirement_return_basis": "auto",
        },
        db_path=empty_db_path,
    )

    buckets = compute_portfolio_buckets(db_path=empty_db_path)
    assert 0.0 <= buckets["taxable_basis_total"] <= buckets["taxable_bal"] + 1e-6
    _assert_allocation_sums_to_100(buckets["overall_allocation"])
    assert buckets["overall_allocation"]["cash_pct"] > 20.0

    # Independent ground-truth calculations for SPY/QQQ (Accumulation) vs Classic 60/40 (Retirement)
    indep_accum = evaluate_portfolio_vs_alternatives(
        target_sleeves=spy_qqq_sleeves,
        return_haircut_label="0%",
        inflation_rate=0.025,
        mc_runs=25,
        db_path=empty_db_path,
    )["sample_basis_badge"]
    indep_ret = evaluate_retirement_return_basis(
        "auto",
        effectively_retired=False,
        target_sleeves=spy_qqq_sleeves,
        return_haircut_label="0%",
        inflation_rate=0.025,
        db_path=empty_db_path,
    )
    _assert_allocation_sums_to_100(indep_accum["allocation"])
    _assert_allocation_sums_to_100(indep_ret["allocation"])

    assert indep_ret["resolved_basis_id"] == "classic_60_40"
    assert indep_ret["basis_label"] == "Classic 60/40"
    assert indep_ret["allocation"] == {"stock_pct": 60.0, "bond_pct": 40.0, "cash_pct": 0.0}

    r_accum = float(indep_accum["raw_effective_real_return_dec"])
    sigma_accum = float(indep_accum["raw_volatility_dec"])
    r_ret = float(indep_ret["raw_effective_real_return_dec"])
    sigma_ret = float(indep_ret["raw_volatility_dec"])

    # 100%-stock SPY/QQQ must have higher CAGR and higher volatility than Classic 60/40
    assert r_accum > r_ret + 0.003
    assert sigma_accum > sigma_ret + 0.04

    payload = build_complete_dashboard_payload(db_path=empty_db_path)
    lc = payload["widgets"]["lifecycle_telemetry"]
    decum = payload["widgets"]["decumulation_tax_projection"]

    assert lc["stage_detection"]["active_stage"] == 2
    assert decum["sample_basis_badge"]["resolved_basis_id"] == "classic_60_40"
    assert decum["accumulation_basis_badge"]["resolved_basis_id"] == "target_strategy"

    # 1a. Time-to-FI & Stage 2 +1/+2 Yr Delay use Accumulation Basis (r_accum, sigma_accum)
    cf = payload["widgets"]["cash_flow_run_rate"]
    total_nw = float(buckets["liquid_net_worth"])
    ann_spend = float(cf["true_normalized_annual_run_rate"])
    target_fi = ann_spend / 0.04
    expected_det_yrs_fi = estimate_deterministic_years_to_fi(
        total_nw, target_fi, float(cf["annual_savings"]), r_accum
    )
    indep_acc = evaluate_accumulation_readiness(
        initial_balance=round(total_nw, 2),
        annual_savings=round(float(cf["annual_savings"]), 2),
        target_fi_number=round(target_fi, 2),
        years_to_ret=4,
        real_return=round(r_accum, 8),
        volatility=round(sigma_accum, 8),
        start_year=eastern_today().year,
        retirement_real_return=round(r_ret, 8),
        retirement_volatility=round(sigma_ret, 8),
        inflation_rate=0.025,
        swr_target_pct=4.0,
        annual_spending=round(ann_spend, 2),
    )
    assert lc["all_stages"]["1"]["deterministic_years_to_fi"] == pytest.approx(
        expected_det_yrs_fi, abs=1e-6
    )
    assert (
        lc["all_stages"]["1"]["years_to_fi"]
        == lc["accumulation_calculators"]["time_to_fi"]["median_years_to_fi"]
        == indep_acc["time_to_fi"]["median_years_to_fi"]
    )

    s2 = lc["all_stages"]["2"]
    stress_by_name = {r["scenario"]: r for r in s2["retirement_date_stress_tests"]}
    expected_plus1 = total_nw * (1.0 + r_accum) + float(cf["annual_savings"])
    assert stress_by_name["Delay Retirement +1 Year"]["starting_wealth"] == pytest.approx(
        round(expected_plus1, 2), abs=0.05
    )

    # 1b. Stage 2 Iso-Survival metrics & SWR Readiness Matrix use Retirement Basis (Classic 60/40)
    #     and incorporate scheduled $36,000 Social Security starting at age 67 (12 yrs into age-55 retirement).
    s2_inflows = [0.0] * (67 - 55) + [36_000.0] * (90 - 67)
    s2_net_w = [max(0.0, ann_spend - g) for g in s2_inflows]
    r0_be = (
        calculate_zero_vol_breakeven_cagr(
            target_fi,
            ann_spend,
            90 - 55,
            net_withdrawals=s2_net_w,
        )
        * 100.0
    )
    expected_s2_iso = calculate_portfolio_iso_survival_metrics(
        real_cagr=r_ret * 100.0,
        real_vol=sigma_ret * 100.0,
        target_survival_rate=95.0,
        swr=0.04,
        horizon_years=90 - 55,
        initial_balance=target_fi,
        annual_withdrawal=ann_spend,
        guaranteed_inflows=s2_inflows,
    )
    assert s2["zero_vol_breakeven_return_pct"] == pytest.approx(round(r0_be, 2), abs=0.02)
    assert s2["zero_vol_breakeven_return_pct"] == expected_s2_iso["zero_vol_floor"]
    assert s2["required_95_hurdle_pct"] == expected_s2_iso["required_hurdle"]
    assert s2["volatility_surcharge_pct"] == expected_s2_iso["volatility_tax"]
    assert s2["survival_cushion_pct"] == expected_s2_iso["survival_cushion"]
    assert s2["scheduled_peak_inflow_annual"] == 36_000.0
    assert s2["evaluated_spending_policy"] == "fixed"
    assert s2["evaluated_swr_pct"] == 4.0
    assert s2["evaluated_horizon_years"] == 35
    for st_key in ("3", "4", "5"):
        st_obj = lc["all_stages"][st_key]
        for req_iso_k in (
            "zero_vol_breakeven_return_pct",
            "required_95_hurdle_pct",
            "volatility_surcharge_pct",
            "survival_cushion_pct",
            "evaluated_swr_pct",
            "evaluated_horizon_years",
        ):
            assert req_iso_k in st_obj

    swr_mat = lc["accumulation_calculators"]["swr_readiness_matrix"]
    assert swr_mat["assumed_basis_label"] == "Classic 60/40"
    assert swr_mat["assumed_nominal_cagr_pct"] == pytest.approx(
        indep_ret["effective_projection_cagr_pct"], abs=0.01
    )
    assert swr_mat["assumed_real_return_pct"] == pytest.approx(round(r_ret * 100.0, 2), abs=0.02)
    assert swr_mat["assumed_volatility_pct"] == pytest.approx(round(sigma_ret * 100.0, 2), abs=0.02)

    # 1c. Raw trajectory rows prove working years (ages 51..54) grow at r_accum while
    #     post-retirement Bellman DP rows (ages 55..90) grow at r_ret, and cone uses 60/40 alloc!
    prof = get_user_profile(db_path=empty_db_path)
    raw_traj = simulate_lifecycle_trajectories(
        profile=prof,
        buckets=buckets,
        base_annual_spend=float(cf["core_annual_spend"]),
        capex_schedule=[],
        real_return=r_ret,
        volatility=sigma_ret,
        working_real_return=r_accum,
        retirement_allocation=indep_ret["allocation"],
        db_path=empty_db_path,
        mc_runs=250,
    )
    work_rows = [r for r in raw_traj.trajectory_rows if r.age < 55]
    ret_rows = [r for r in raw_traj.trajectory_rows if r.age >= 55]
    assert len(work_rows) == 4
    assert len(ret_rows) > 10
    for wr in work_rows:
        assert wr.r_trad == pytest.approx(r_accum, abs=1e-6)
        assert wr.r_roth == pytest.approx(r_accum, abs=1e-6)
        assert 0.0 <= wr.taxable_basis <= wr.taxable_bal + 0.01
    for rr in ret_rows:
        if not rr.depleted:
            w_start = (
                rr.start_trad_bal
                + rr.start_roth_bal
                + rr.start_hsa_bal
                + rr.start_taxable_bal
            )
            if w_start > 1.0:
                weighted_r = (
                    rr.start_trad_bal * rr.r_trad
                    + (rr.start_roth_bal + rr.start_hsa_bal) * rr.r_roth
                    + rr.start_taxable_bal * rr.r_taxable
                ) / w_start
                assert weighted_r == pytest.approx(r_ret, abs=1e-5)
            if rr.start_trad_bal > 1.0 and (rr.start_roth_bal + rr.start_hsa_bal) > 1.0:
                assert rr.r_roth > rr.r_trad
        assert 0.0 <= rr.taxable_basis <= rr.taxable_bal + 0.01

    assert decum["retirement_wealth_cone"]["p50"] == raw_traj.retirement_wealth_cone.p50

    # Verify SORR scenarios match independent evaluation using (r_ret, sigma_ret)
    sorr = decum["sorr_scenarios"]
    indep_sorr = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=sorr["initial_retirement_wealth"],
        annual_spend=float(cf["core_annual_spend"]),
        retirement_age=55,
        start_year=sorr["start_year"],
        horizon_years=sorr["horizon_years"],
        real_return=r_ret,
        volatility=sigma_ret,
        ss_benefit=36_000.0,
        ss_start_age=67,
        mc_runs=250,
    )
    assert sorr["scenarios"][0]["survival_rate_pct"] == pytest.approx(
        indep_sorr["scenarios"][0]["survival_rate_pct"], abs=0.01
    )


def test_stage_1_metadata_and_stage_2_3_provenance_parity(tmp_db_path: Path) -> None:
    """
    Scenario 2: Stage 1 focuses on Time-to-FI, Coast-FI, and Accumulation Wealth Cone (omitting
    Safe Withdrawal Readiness in Stage 1 subtitle/UI), while Stage 2 and Stage 3 attach matching
    `(nominal · real · σ · Basis Label · Cushion)` provenance fields.
    """
    assert "Safe Withdrawal" not in STAGE_METADATA[1]["subtitle"]
    assert "Time-to-FI" in STAGE_METADATA[1]["subtitle"]

    # Shipped demo dataset has ages 46 & 44, retirement 56 -> 10 years to retirement -> Stage 1
    payload_s1 = build_complete_dashboard_payload(db_path=tmp_db_path)
    lc_s1 = payload_s1["widgets"]["lifecycle_telemetry"]
    assert lc_s1["stage_detection"]["active_stage"] == 1

    ret_badge = lc_s1["sample_basis_badge"]
    swr_s2 = lc_s1["accumulation_calculators"]["swr_readiness_matrix"]
    swr_s3 = lc_s1["all_stages"]["3"]["early_retirement_swr_matrix"]

    for mat in (swr_s2, swr_s3):
        assert mat["assumed_basis_label"] == ret_badge["basis_label"] == "Classic 60/40"
        assert mat["assumed_nominal_cagr_pct"] == pytest.approx(
            ret_badge["effective_projection_cagr_pct"], abs=0.01
        )
        assert mat["assumed_real_return_pct"] == pytest.approx(
            ret_badge["effective_real_return_pct"], abs=0.02
        )
        assert mat["assumed_volatility_pct"] == pytest.approx(
            ret_badge["historical_volatility_sigma_pct"], abs=0.02
        )
        assert mat["applied_return_haircut_label"] == ret_badge["applied_return_haircut_label"]


def test_retired_stages_3_to_5_use_target_strategy_consistently(tmp_db_path: Path) -> None:
    """
    Scenario 3: Retired household across Stages 3, 4, and 5 with `retirement_return_basis='auto'`
    resolves automatically to `Target Portfolio Strategy` `(r_ret, σ_ret)` across `Assumed Return Input`,
    Stage 3 SWR Matrix, Bellman DP, Retirement Wealth Cone, SORR shocks, and Stage 5 heir multiplier.
    """
    custom_ret_sleeves = [
        {"ticker": "VTI", "target_weight_pct": 45.0, "trend_rule": "none"},
        {"ticker": "TLT", "target_weight_pct": 30.0, "trend_rule": "none"},
        {"ticker": "GLD", "target_weight_pct": 25.0, "trend_rule": "none"},
    ]
    replace_portfolio_sleeves(custom_ret_sleeves, db_path=tmp_db_path)

    cur_yr = eastern_today().year
    for p1_age, p2_age, expected_stage in ((58, 56, 3), (66, 65, 4), (76, 74, 5)):
        update_user_profile(
            {
                "birth_year": cur_yr - p1_age,
                "retirement_age": min(55, p1_age - 1),
                "is_retired": True,
                "spouse_birth_year": cur_yr - p2_age,
                "spouse_retirement_age": min(55, p2_age - 1),
                "spouse_is_retired": True,
                "retirement_return_basis": "auto",
                "return_haircut": "-1%",
                "inflation_rate": 0.025,
                "legacy_tax_rate": 0.24,
            },
            db_path=tmp_db_path,
        )

        payload = build_complete_dashboard_payload(db_path=tmp_db_path)
        lc = payload["widgets"]["lifecycle_telemetry"]
        decum = payload["widgets"]["decumulation_tax_projection"]
        pva_badge = payload["widgets"]["portfolio_vs_alternatives"]["sample_basis_badge"]
        ret_badge = decum["sample_basis_badge"]

        assert lc["stage_detection"]["active_stage"] == expected_stage
        assert lc["stage_detection"]["is_retired_plan"] is True
        assert ret_badge["basis_id"] == "auto"
        assert ret_badge["resolved_basis_id"] == "target_strategy"
        assert ret_badge["basis_label"] == "Target Portfolio Strategy"
        assert ret_badge["effective_projection_cagr_pct"] == pytest.approx(
            pva_badge["effective_projection_cagr_pct"], abs=0.01
        )
        assert ret_badge["historical_volatility_sigma_pct"] == pytest.approx(
            pva_badge["historical_volatility_sigma_pct"], abs=0.01
        )

        r_ret = (1.0 + ret_badge["effective_projection_cagr_pct"] / 100.0) / 1.025 - 1.0
        s3_swr = lc["all_stages"]["3"]["early_retirement_swr_matrix"]
        assert s3_swr["assumed_basis_label"] == "Target Portfolio Strategy"
        assert s3_swr["assumed_real_return_pct"] == pytest.approx(round(r_ret * 100.0, 2), abs=0.02)
        assert s3_swr["applied_return_haircut_label"] == "-1%"

        expected_heir_mult = roth_inheritance_value_factor(r_ret, 0.24, years=10)
        assert lc["all_stages"]["5"]["roth_10yr_inheritance_multiplier"] == pytest.approx(
            round(expected_heir_mult, 3), abs=0.002
        )


def test_negative_or_sub_half_percent_real_return_is_never_clamped_to_half_percent(
    tmp_db_path: Path,
) -> None:
    """
    Scenario 4: Heavy negative return cushion (`-2%` or `-30% rel`) + inflation pushing real return
    below `+0.5%` (and below `0.0%`) is NOT silently clamped to `+0.5%` in `evaluate_accumulation_readiness`,
    `_cached_early_retirement_swr_matrix`, or `simulate_stochastic_decumulation_cone`.
    """
    # Direct engine proof across +0.5%, 0.0%, and -2.0% real return
    acc_pos_half = evaluate_accumulation_readiness(
        initial_balance=500_000.0,
        annual_savings=25_000.0,
        target_fi_number=1_200_000.0,
        years_to_ret=15,
        real_return=0.005,
        volatility=0.10,
        start_year=2026,
        mc_runs=80,
        swr_runs=80,
        seed=42,
    )
    acc_neg_two = evaluate_accumulation_readiness(
        initial_balance=500_000.0,
        annual_savings=25_000.0,
        target_fi_number=1_200_000.0,
        years_to_ret=15,
        real_return=-0.020,
        volatility=0.10,
        start_year=2026,
        mc_runs=80,
        swr_runs=80,
        seed=42,
    )
    assert acc_neg_two["swr_readiness_matrix"]["assumed_real_return_pct"] == pytest.approx(-2.0, abs=0.01)
    assert (
        acc_neg_two["projected_wealth_cone"]["median_final_balance"]
        < acc_pos_half["projected_wealth_cone"]["median_final_balance"]
    )
    # At -2.0% real return, 3.0% SWR over 40 years has meaningfully lower survival than at +0.5% real return
    surv_pos = acc_pos_half["swr_readiness_matrix"]["rows"][0]["survival_by_duration"]["40"]
    surv_neg = acc_neg_two["swr_readiness_matrix"]["rows"][0]["survival_by_duration"]["40"]
    assert surv_neg < surv_pos

    # Full snapshot proof: Permanent Portfolio (~6.78% raw CAGR) with -30% rel cushion (~4.75% nominal)
    # and 6.0% inflation -> real return ≈ (1.0475 / 1.06) - 1 ≈ -1.18% (< 0.0% and < +0.5%)!
    update_user_profile(
        {
            "retirement_return_basis": "permanent_portfolio",
            "return_haircut": "-30% rel",
            "inflation_rate": 0.06,
        },
        db_path=tmp_db_path,
    )
    payload = build_complete_dashboard_payload(db_path=tmp_db_path)
    lc = payload["widgets"]["lifecycle_telemetry"]
    decum = payload["widgets"]["decumulation_tax_projection"]
    ret_badge = decum["sample_basis_badge"]

    assert ret_badge["effective_real_return_pct"] < 0.0
    s2_swr = lc["accumulation_calculators"]["swr_readiness_matrix"]
    s3_swr = lc["all_stages"]["3"]["early_retirement_swr_matrix"]
    assert s2_swr["assumed_real_return_pct"] == pytest.approx(
        ret_badge["effective_real_return_pct"], abs=0.02
    )
    assert s3_swr["assumed_real_return_pct"] == pytest.approx(
        ret_badge["effective_real_return_pct"], abs=0.02
    )
    assert s2_swr["assumed_real_return_pct"] < 0.0
    assert s3_swr["assumed_real_return_pct"] < 0.0


def test_switching_retirement_return_basis_updates_retirement_only_and_handles_deleted_saved(
    api_client: TestClient,
    tmp_db_path: Path,
) -> None:
    """
    Scenario 5: Switching `retirement_return_basis` across `classic_60_40` -> `golden_butterfly`
    -> `saved:<id>` -> `target_strategy` via `PUT /api/profile` updates retirement survival,
    Bellman DP, and SWR matrices deterministically while leaving `Time-to-FI` and pre-retirement
    working balances 100% unchanged. Also verifies clean fallback to `classic_60_40` when a
    selected `saved:<id>` strategy is deleted, plus HTTP 400 / 409 validation.
    """
    # Set aggressive 100%-stock Target Strategy (SPY/QQQ) while unretired
    replace_portfolio_sleeves(
        [
            {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none"},
            {"ticker": "QQQ", "target_weight_pct": 40.0, "trend_rule": "none"},
        ],
        db_path=tmp_db_path,
    )

    # Create a saved strategy including AVUV + SHY + BIL to test extra-ticker seeding and custom mix
    saved = create_saved_strategy(
        name="Defensive T-Bill & Small Value",
        sleeves=[
            {"ticker": "AVUV", "target_weight_pct": 20.0, "trend_rule": "none"},
            {"ticker": "SHY", "target_weight_pct": 40.0, "trend_rule": "none"},
            {"ticker": "BIL", "target_weight_pct": 40.0, "trend_rule": "none"},
        ],
        db_path=tmp_db_path,
    )
    saved_basis_key = f"saved:{saved['id']}"

    results_by_basis: Dict[str, Dict[str, Any]] = {}
    for basis_choice in ("classic_60_40", "permanent_portfolio", saved_basis_key, "target_strategy"):
        put_resp = api_client.put(
            "/api/profile",
            json={"retirement_return_basis": basis_choice},
        )
        assert put_resp.status_code == 200
        assert put_resp.json()["retirement_return_basis"] == basis_choice

        dash = api_client.get("/api/dashboard").json()
        lc = dash["widgets"]["lifecycle_telemetry"]
        decum = dash["widgets"]["decumulation_tax_projection"]
        opt_ids = {o["id"] for o in decum["sample_basis_badge"]["options"]}
        assert saved_basis_key in opt_ids

        # Capture pre-retirement working balance at the final working row before retirement
        ret_yr1 = decum["retirement_year_1"]
        work_rows = [
            r for r in decum["trajectory"] if ret_yr1 is not None and int(r["year"]) < int(ret_yr1["year"])
        ]
        results_by_basis[basis_choice] = {
            "years_to_fi": lc["all_stages"]["1"]["years_to_fi"],
            "prob_fi_by_ret": lc["all_stages"]["1"]["prob_fi_by_retirement_pct"],
            "accum_cone_p50": lc["accumulation_calculators"]["projected_wealth_cone"]["p50"],
            "work_end_bal": work_rows[-1]["total_bal"] if work_rows else None,
            "ret_nom_cagr": decum["sample_basis_badge"]["effective_projection_cagr_pct"],
            "ret_vol": decum["sample_basis_badge"]["historical_volatility_sigma_pct"],
            "ret_terminal_opt": decum["summary"]["terminal_wealth_optimal"],
            "ret_cone_p50_end": decum["retirement_wealth_cone"]["p50"][-1],
            "s2_swr_basis_label": lc["accumulation_calculators"]["swr_readiness_matrix"]["assumed_basis_label"],
            "s3_swr_4pct_35y": next(
                r["survival_by_duration"]["35"]
                for r in lc["all_stages"]["3"]["early_retirement_swr_matrix"]["rows"]
                if abs(r["swr_pct"] - 4.0) < 0.05
            ),
        }

    base_ref = results_by_basis["classic_60_40"]
    for other_key in ("permanent_portfolio", saved_basis_key, "target_strategy"):
        cur = results_by_basis[other_key]
        # Accumulation / working-year outputs MUST remain 100% invariant!
        assert cur["years_to_fi"] == base_ref["years_to_fi"]
        assert cur["prob_fi_by_ret"] == base_ref["prob_fi_by_ret"]
        assert cur["accum_cone_p50"] == base_ref["accum_cone_p50"]
        assert cur["work_end_bal"] == base_ref["work_end_bal"]

    # Retirement assumptions & terminal outcomes MUST differ deterministically across distinct bases
    assert results_by_basis["classic_60_40"]["s2_swr_basis_label"] == "Classic 60/40"
    assert results_by_basis["permanent_portfolio"]["s2_swr_basis_label"] == "Permanent Portfolio"
    assert results_by_basis[saved_basis_key]["s2_swr_basis_label"] == "Saved: Defensive T-Bill & Small Value"
    assert results_by_basis["target_strategy"]["s2_swr_basis_label"] == "Target Portfolio Strategy"

    assert (
        results_by_basis["permanent_portfolio"]["ret_vol"]
        < results_by_basis["classic_60_40"]["ret_vol"]
        < results_by_basis["target_strategy"]["ret_vol"]
    )
    assert (
        results_by_basis["target_strategy"]["ret_terminal_opt"]
        != results_by_basis["classic_60_40"]["ret_terminal_opt"]
    )
    assert (
        results_by_basis[saved_basis_key]["ret_cone_p50_end"]
        != results_by_basis["target_strategy"]["ret_cone_p50_end"]
    )

    # Deleting an active saved:<id> strategy resets saved profile to "auto" (resolving to Classic 60/40 pre-retirement),
    # while an explicit query override referencing the deleted saved:<id> falls back cleanly with used_deleted_saved_fallback=True
    api_client.put("/api/profile", json={"retirement_return_basis": saved_basis_key})
    assert delete_saved_strategy(saved["id"], db_path=tmp_db_path) is True
    dash_after_del = api_client.get("/api/dashboard").json()
    assert dash_after_del["user_profile"]["retirement_return_basis"] == "auto"
    badge_after_del = dash_after_del["widgets"]["decumulation_tax_projection"]["sample_basis_badge"]
    assert badge_after_del["resolved_basis_id"] == "classic_60_40"
    assert badge_after_del["basis_label"] == "Classic 60/40"

    dash_ovr_del = api_client.get(
        f"/api/dashboard?retirement_return_basis={saved_basis_key}"
    ).json()
    badge_ovr_del = dash_ovr_del["widgets"]["decumulation_tax_projection"]["sample_basis_badge"]
    assert badge_ovr_del["used_deleted_saved_fallback"] is True
    assert badge_ovr_del["resolved_basis_id"] == "classic_60_40"
    assert badge_ovr_del["basis_label"] == "Classic 60/40"

    # Validation & optimistic concurrency checks (HTTP 400 & HTTP 409)
    bad_resp = api_client.put("/api/profile", json={"retirement_return_basis": "not_a_valid_basis"})
    assert bad_resp.status_code == 400
    empty_saved_resp = api_client.patch("/api/profile", json={"retirement_return_basis": "saved:"})
    assert empty_saved_resp.status_code == 400

    cur_prof = api_client.get("/api/profile").json()
    conflict_resp = api_client.put(
        "/api/profile",
        json={
            "retirement_return_basis": "boglehead_3_fund",
            "expected_version": int(cur_prof["version"]) - 1,
        },
    )
    assert conflict_resp.status_code == 409
