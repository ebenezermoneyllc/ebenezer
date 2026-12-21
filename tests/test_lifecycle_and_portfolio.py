"""
Verification Tests for the 5-Stage Life-Cycle Adaptive Telemetry Engine (Decisions 8 & 9)
and Portfolio vs. Alternatives + Trend Rules (SMA / MMA) + Historical Monte Carlo Cones (Decision 11).
"""
from ebenezer.finance.date_utils import eastern_today

from pathlib import Path
import pytest

from ebenezer.config import DecumulationKeys
from ebenezer.database import compute_portfolio_buckets, compute_register_cash_flow_telemetry, get_user_profile
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry, detect_life_stage
from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives


def test_five_stage_lifecycle_auto_detection_and_telemetry(tmp_db_path: Path):
    K = DecumulationKeys
    # Stage 1: Early/Mid Accumulator (> 5 yrs to retirement)
    s1 = detect_life_stage(age=38, retirement_age=52, is_retired=False)
    assert s1["active_stage"] == 1
    assert s1["auto_detected_stage"] == 1

    # Stage 2: Pre-Retirement Transition (<= 5 yrs to retirement)
    s2 = detect_life_stage(age=50, retirement_age=54, is_retired=False)
    assert s2["active_stage"] == 2

    # Stage 3: Early Retirement Bridge (Retired, Age < 63)
    s3 = detect_life_stage(age=55, retirement_age=54, is_retired=True)
    assert s3["active_stage"] == 3

    # Stage 4: Medicare, IRMAA & Social Security Window (Age 63–72)
    s4 = detect_life_stage(age=66, retirement_age=60, is_retired=True)
    assert s4["active_stage"] == 4

    # Stage 5: RMD & Estate Phase (Age 73+)
    s5 = detect_life_stage(age=75, retirement_age=65, is_retired=True)
    assert s5["active_stage"] == 5

    # Manual override
    s_override = detect_life_stage(age=38, retirement_age=52, is_retired=False, stage_override=4)
    assert s_override["active_stage"] == 4
    assert s_override["auto_detected_stage"] == 1
    assert s_override["is_overridden"] is True

    buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    cash_flow = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
    base_profile = get_user_profile(db_path=tmp_db_path)

    for stage_idx, (age, ret_age, retired) in [
        (1, (35, 50, False)),
        (2, (50, 53, False)),
        (3, (56, 54, True)),
        (4, (65, 60, True)),
        (5, (76, 65, True)),
    ]:
        prof = {
            **base_profile,
            K.AGE: age,
            K.BIRTH_YEAR: 2026 - age,
            K.RETIREMENT_AGE: ret_age,
            K.IS_RETIRED: retired,
            K.HAS_PARTNER: False,
            "stage_override": None,
        }
        tel = compute_lifecycle_telemetry(prof, buckets, cash_flow, real_return=0.06)
        assert tel["stage_detection"]["active_stage"] == stage_idx
        assert str(stage_idx) in tel["all_stages"]

    # Two-person stage auto-detection: Person 1 retired at 56 while Person 2 is 45 (retiring at 54 -> 9 yrs left)
    prof_two_person = {
        **base_profile,
        K.AGE: 56,
        K.BIRTH_YEAR: 1970,
        K.RETIREMENT_AGE: 54,
        K.IS_RETIRED: True,
        K.HAS_PARTNER: True,
        K.SPOUSE_AGE: 45,
        K.SPOUSE_BIRTH_YEAR: 1981,
        K.SPOUSE_RETIREMENT_AGE: 54,
        K.SPOUSE_IS_RETIRED: False,
        "stage_override": None,
    }
    tel_2p = compute_lifecycle_telemetry(prof_two_person, buckets, cash_flow, real_return=0.06)
    assert tel_2p["stage_detection"]["active_stage"] == 1
    assert tel_2p["stage_detection"]["years_to_retirement"] == 9

    # Check Stage 5 RMD calculation when age = 76 against Uniform Lifetime Table III (single / <=10-yr gap)
    # and IRS Joint Life Table II (>10-yr younger spouse on MFJ).
    from ebenezer.finance.tax_engine import get_joint_life_rmd_factor, get_rmd_factor

    prof_76 = {
        **base_profile,
        K.AGE: 76,
        K.BIRTH_YEAR: 1950,
        K.RETIREMENT_AGE: 65,
        K.IS_RETIRED: True,
        K.HAS_PARTNER: False,
        K.FILING_STATUS: "single",
    }
    tel_76 = compute_lifecycle_telemetry(prof_76, buckets, cash_flow, real_return=0.06)
    s5_data = tel_76["active_stage_telemetry"]
    p1_prior_trad = float(buckets[K.PRIOR_YEAR_END_TRAD_BAL])
    expected_rmd_76 = round(p1_prior_trad / get_rmd_factor(76), 2)
    assert s5_data["rmd_applicable_now"] is True
    assert expected_rmd_76 > 5000.0
    assert s5_data["required_rmd_dollars"] == pytest.approx(expected_rmd_76, abs=0.05)

    prof_76_joint = {
        **base_profile,
        K.AGE: 76,
        K.BIRTH_YEAR: 1950,
        K.RETIREMENT_AGE: 65,
        K.IS_RETIRED: True,
    }
    tel_76_joint = compute_lifecycle_telemetry(prof_76_joint, buckets, cash_flow, real_return=0.06)
    sp_age_default = int(base_profile[K.SPOUSE_AGE])
    expected_rmd_76_joint = round(
        float(buckets[K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL])
        / get_joint_life_rmd_factor(76, sp_age_default, is_mfj=True),
        2,
    )
    assert tel_76_joint["active_stage_telemetry"]["required_rmd_dollars"] == pytest.approx(
        expected_rmd_76_joint, abs=0.05
    )


def test_portfolio_vs_alternatives_trend_rules_and_monte_carlo_haircuts(tmp_db_path: Path):
    actual_w = {"VTI": 0.65, "VXUS": 0.15, "BND": 0.20}

    res_none = evaluate_portfolio_vs_alternatives(
        actual_weights=actual_w,
        trend_rule="none",
        return_haircut_label="0%",
        initial_balance=1000000.0,
        annual_cash_flow=-40000.0,
        horizon_years=25,
        mc_runs=120,
        db_path=tmp_db_path,
    )
    badge = res_none["sample_basis_badge"]
    assert badge["limiting_ticker"] == "VXUS"
    assert badge["sample_years"] > 2.0
    assert len(res_none["portfolios"]) == 5  # Actual + 4 canonical MODEL_PORTFOLIOS

    # Compare SMA (Single Moving Average) and MMA (Multi-Moving Average) trend rules
    res_sma = evaluate_portfolio_vs_alternatives(
        actual_weights=actual_w,
        trend_rule="SMA",
        return_haircut_label="-1%",
        initial_balance=1000000.0,
        annual_cash_flow=-40000.0,
        horizon_years=25,
        mc_runs=120,
        db_path=tmp_db_path,
    )
    res_mma = evaluate_portfolio_vs_alternatives(
        actual_weights=actual_w,
        trend_rule="MMA",
        return_haircut_label="-2%",
        initial_balance=1000000.0,
        annual_cash_flow=-40000.0,
        horizon_years=25,
        mc_runs=120,
        db_path=tmp_db_path,
    )

    actual_none = res_none["portfolios"][0]
    actual_sma = res_sma["portfolios"][0]
    actual_mma = res_mma["portfolios"][0]

    assert actual_sma["time_in_market"] < 100.0
    assert actual_mma["time_in_market"] < 100.0
    # Trend rules reduce drawdown during the seeded bear market windows
    assert abs(actual_sma["max_drawdown"]) < abs(actual_none["max_drawdown"])

    # Verify Conservative Return Haircut (-2%) reduces effective projection CAGR and median terminal wealth
    assert res_mma["sample_basis_badge"]["applied_return_haircut_pct"] == pytest.approx(-2.0)
    res_0_haircut = evaluate_portfolio_vs_alternatives(
        actual_weights=actual_w,
        trend_rule="MMA",
        return_haircut_label="0%",
        initial_balance=1000000.0,
        annual_cash_flow=-40000.0,
        horizon_years=25,
        mc_runs=120,
        db_path=tmp_db_path,
    )
    assert (
        res_mma["monte_carlo_actual"]["terminal_median_wealth"]
        < res_0_haircut["monte_carlo_actual"]["terminal_median_wealth"]
    )


def test_retirement_decumulation_adapter_maps_two_person_profile_buckets_and_capex_payload():
    """
    Verifies Ebenezer Money's thin simulate_retirement_decumulation adapter maps two-person
    household profile fields, owner-split Traditional buckets, and CapEx schedule rows into
    Ebenezer Money's UI payload schema (trajectory, naive_trajectory, retirement_wealth_cone,
    two_person_context, and summary).
    """
    K = DecumulationKeys
    base_year = eastern_today().year
    capex_schedule = [
        {
            K.YEAR: base_year + k,
            K.AGE: 63 + k,
            K.CAPEX_OUTFLOW: 50_000.0 if k == 2 else 0.0,
            K.WINDFALL_INFLOW: 150_000.0 if k == 5 else 0.0,
            K.ONGOING_SPEND_DELTA: -12_000.0 if k >= 5 else 0.0,
            K.NET_CASH_FLOW: (150_000.0 if k == 5 else 0.0) - (50_000.0 if k == 2 else 0.0),
        }
        for k in range(15)
    ]
    profile = {
        K.PERSON_1_NAME: "Alex",
        K.PERSON_2_NAME: "Jordan",
        K.AGE: 63,
        K.RETIREMENT_AGE: 63,
        K.PLAN_END_AGE: 77,
        K.IS_RETIRED: True,
        K.FILING_STATUS: "married_filing_jointly",
        K.HAS_PARTNER: True,
        K.SPOUSE_AGE: 60,
        K.SPOUSE_RETIREMENT_AGE: 60,
        K.SPOUSE_IS_RETIRED: True,
        K.HOUSEHOLD_SIZE: 2,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 4.4,
        K.ACA_BENCHMARK_PREMIUM: 18_000.0,
        K.PRIOR_2YR_MAGI: 95_000.0,
        K.PRIOR_1YR_MAGI: 95_000.0,
        K.SS_ANNUAL_FRA: 36_000.0,
        K.SS_CLAIM_AGE: 67,
        K.SPOUSE_SS_ANNUAL_FRA: 24_000.0,
        K.SPOUSE_SS_CLAIM_AGE: 67,
        K.PENSION_ANNUAL: 20_000.0,
        K.PENSION_START_AGE: 63,
        K.PENSION_END_AGE: 120,
        K.SPOUSE_PENSION_ANNUAL: 15_000.0,
        K.SPOUSE_PENSION_START_AGE: 65,
        K.SPOUSE_PENSION_END_AGE: 120,
        K.SPENDING_POLICY: K.SPENDING_POLICY_DYNAMIC,
    }
    buckets = {
        K.TRAD_BAL: 800_000.0,
        K.PERSON_1_TRAD_BAL: 500_000.0,
        K.PERSON_2_TRAD_BAL: 300_000.0,
        K.YOUNGER_SPOUSE_TRAD_SHARE: 0.375,
        K.ROTH_BAL: 200_000.0,
        K.TAXABLE_BAL: 220_000.0,
        K.CASH_BAL: 30_000.0,
        K.TAXABLE_BASIS_TOTAL: 160_000.0,
        K.OVERALL_ALLOCATION: {K.STOCK_PCT: 60.0, K.BOND_PCT: 30.0, K.CASH_PCT: 10.0},
    }

    payload = simulate_retirement_decumulation(
        profile=profile,
        buckets=buckets,
        base_annual_spend=72_000.0,
        capex_schedule=capex_schedule,
        real_return=0.045,
        volatility=0.12,
        enable_roth_conversions=True,
        mc_runs=25,
    )

    # Under M-7, horizon spans max over both partners' plan_end_age (Jordan age 60 -> 77 = 18 yrs,
    # with Single survivor transition at Person 1 age 78..80 / Jordan age 75..77).
    assert len(payload[K.TRAJECTORY]) == 18
    assert len(payload[K.NAIVE_TRAJECTORY]) == 18
    assert payload[K.TWO_PERSON_CONTEXT][K.PERSON_1_NAME] == "Alex"
    assert payload[K.TWO_PERSON_CONTEXT][K.PERSON_2_NAME] == "Jordan"
    assert payload[K.TWO_PERSON_CONTEXT][K.SPOUSE_AGE_DIFF] == -3
    assert payload[K.RETIREMENT_WEALTH_CONE][K.SPENDING_POLICY] == K.SPENDING_POLICY_DYNAMIC
    from ebenezer.finance.dp_common import (
        build_deterministic_guardrail_swr_schedule,
        compute_guardrail_target_spend,
        resolve_guardrail_year_spend,
    )
    from ebenezer.config import CALC_DEFAULT_WITHDRAWAL_FLOOR

    by_age = {r[K.AGE]: r for r in payload[K.TRAJECTORY]}
    init_liquid = 800_000.0 + 200_000.0 + 250_000.0  # trad + roth + (taxable + cash)
    swr_sched = build_deterministic_guardrail_swr_schedule(
        retirement_age=63,
        final_age=81,
        initial_total_balance=init_liquid,
        base_target_spend=72_000.0,
        real_return=0.045,
    )
    floor_dollars = 72_000.0 * (CALC_DEFAULT_WITHDRAWAL_FLOOR / 100.0)
    expected_age65_spend = resolve_guardrail_year_spend(
        compute_guardrail_target_spend(by_age[64][K.TOTAL_BAL], swr_sched[65], floor_dollars),
        72_000.0,
        72_000.0 + 50_000.0,
    )
    assert by_age[65][K.TARGET_SPEND] == pytest.approx(expected_age65_spend, abs=0.05)
    assert by_age[65][K.TARGET_SPEND] > 122_000.0
    assert by_age[68][K.NONTAXABLE_INFLOW] == pytest.approx(150_000.0, abs=1.0)
    # Default pension_has_cola=False decays Person 1's $20k fixed pension 5 yrs from 63->68; Jordan's $15k starts at spouse_age 65
    expected_age68_pension = 20_000.0 * (1.025 ** -5) + 15_000.0
    assert by_age[68][K.PENSION_INCOME] == pytest.approx(expected_age68_pension, abs=1.0)
    # The strategy is chosen on after-tax terminal value (shared heir tax rate), so gross
    # balances may be lower for the optimized path; alpha is the after-tax gap and is never negative.
    from ebenezer.finance.tax_engine import (
        DEFAULT_LEGACY_TAX_RATE,
        roth_inheritance_value_factor,
        terminal_after_tax_value,
    )

    rvf = float(roth_inheritance_value_factor(0.045, DEFAULT_LEGACY_TAX_RATE, years=10))

    def _at(step):
        return terminal_after_tax_value(
            step[K.TRAD_BAL], step[K.ROTH_BAL], step[K.TAXABLE_BAL], DEFAULT_LEGACY_TAX_RATE, rvf
        )

    opt_at = _at(payload[K.TRAJECTORY][-1])
    naive_at = _at(payload[K.NAIVE_TRAJECTORY][-1])
    assert opt_at >= naive_at - 0.05
    assert payload[K.SUMMARY][K.OPTIMIZATION_ALPHA] == pytest.approx(opt_at - naive_at, abs=0.1)
    assert payload[K.SUMMARY][K.OPTIMIZATION_ALPHA] >= 0.0

    # Zero everyday base spend with empty CapEx schedule must pass 0.0 (not 1.0) into the stochastic cone
    zero_spend_payload = simulate_retirement_decumulation(
        profile={**profile, K.SPENDING_POLICY: K.SPENDING_POLICY_FIXED, K.PLAN_END_AGE: 68},
        buckets=buckets,
        base_annual_spend=0.0,
        capex_schedule=[],
        real_return=0.045,
        volatility=0.12,
        enable_roth_conversions=False,
        mc_runs=15,
    )
    assert zero_spend_payload[K.RETIREMENT_WEALTH_CONE][K.SPENDING_P50] == [0.0] * 9


def test_portfolio_buy_and_hold_default_ma_50_200_and_bellman_dp_roth_alignment(
    tmp_db_path: Path, tmp_path: Path
):
    """
    Verifies:
    1. Default portfolio strategy uses `Buy & Hold` (`none`), supports `50/200-Day Moving Average` (`MA`),
       `Single Moving Average (SMA)`, and `Multi-Moving Average (MMA)` with full 10th-90th percentile cones.
    2. Stage 3 / Stage 4 `bellman_roth_conversion_window` in `lifecycle_telemetry` delegates to and
       matches Bellman DP `retirement_year_1.actual_conversion` from `simulate_retirement_decumulation`.
    """
    from ebenezer.database import init_database

    # Fresh initialized DB defaults profile `trend_rule` and fallback portfolio evaluation to Buy & Hold (`none`)
    fresh_db = tmp_path / "fresh_default_bh.db"
    init_database(db_path=fresh_db)
    assert get_user_profile(db_path=fresh_db)["trend_rule"] == "none"
    res_default_bh = evaluate_portfolio_vs_alternatives(
        actual_weights={"VTI": 0.60, "BND": 0.40},
        initial_balance=1_000_000.0,
        annual_cash_flow=-40_000.0,
        horizon_years=20,
        mc_runs=50,
        db_path=tmp_db_path,
    )
    assert res_default_bh["sample_basis_badge"]["trend_rule"] == "Buy & Hold"
    assert res_default_bh["portfolios"][0]["trend_rule"] == "Buy & Hold"
    assert all(s["trend_rule"] == "none" for s in res_default_bh["target_sleeves"])

    res_ma = evaluate_portfolio_vs_alternatives(
        actual_weights={"VTI": 0.60, "BND": 0.40},
        target_sleeves=[
            {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "MA"},
            {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
        ],
        return_haircut_label="0%",
        initial_balance=1_000_000.0,
        annual_cash_flow=-40_000.0,
        horizon_years=20,
        mc_runs=80,
        db_path=tmp_db_path,
    )
    vti_sleeve = next(s for s in res_ma["target_sleeves"] if s["ticker"] == "VTI")
    assert vti_sleeve["trend_rule"] == "MA"
    assert vti_sleeve["trend_rule_label"] == "50/200-Day Moving Average"
    assert "50" in vti_sleeve["rule_details"] and "200" in vti_sleeve["rule_details"]
    assert res_ma["portfolios"][0]["time_in_market"] < 100.0
    mc_cone = res_ma["monte_carlo_actual"]
    for pct_key in (
        DecumulationKeys.P10,
        DecumulationKeys.P25,
        "p50_median",
        DecumulationKeys.P75,
        DecumulationKeys.P90,
    ):
        assert len(mc_cone[pct_key]) == 21
    assert (
        mc_cone[DecumulationKeys.P10][-1]
        <= mc_cone["p50_median"][-1]
        <= mc_cone[DecumulationKeys.P90][-1]
    )

    # Verify Bellman DP Roth conversion alignment between decumulation_tax_projection and lifecycle_telemetry
    buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    cash_flow = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
    base_profile = get_user_profile(db_path=tmp_db_path)
    ret_profile = {
        **base_profile,
        DecumulationKeys.AGE: 60,
        DecumulationKeys.BIRTH_YEAR: eastern_today().year - 60,
        DecumulationKeys.RETIREMENT_AGE: 59,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.SPOUSE_AGE: 59,
        DecumulationKeys.SPOUSE_BIRTH_YEAR: eastern_today().year - 59,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 59,
        DecumulationKeys.SPOUSE_IS_RETIRED: True,
    }
    decum = simulate_retirement_decumulation(
        profile=ret_profile,
        buckets=buckets,
        base_annual_spend=float(cash_flow["core_annual_spend"]),
        capex_schedule=[],
        real_return=0.05,
        volatility=0.12,
        enable_roth_conversions=True,
        mc_runs=20,
    )
    tel = compute_lifecycle_telemetry(
        ret_profile,
        buckets,
        cash_flow,
        real_return=0.05,
        volatility=0.12,
        decumulation=decum,
    )
    expected_yr1_conv = round(
        float(decum[DecumulationKeys.RETIREMENT_YEAR_1][DecumulationKeys.ACTUAL_CONVERSION]), 2
    )
    s3_rw = tel["all_stages"]["3"]["bellman_roth_conversion_window"]
    s4_data = tel["all_stages"]["4"]
    assert s3_rw["recommended_annual_conversion"] == pytest.approx(expected_yr1_conv, abs=0.01)
    assert s4_data["recommended_pre_rmd_conversion"] == pytest.approx(expected_yr1_conv, abs=0.01)


def test_normalize_trend_rule_planning_context_and_stage3_bellman_magi_aca_subsidy(tmp_db_path: Path):
    """
    Verifies:
      1. `ebenezer.finance.strategy_config.normalize_trend_rule` handles strict vs non-strict validation cleanly.
      2. `build_planning_context` normalizes two-person ages, retirement flags, and buckets via `DecumulationKeys`.
      3. Retired Stage 3 `aca_estimated_annual_subsidy` uses `retirement_year_1.magi` from Bellman DP
         rather than the former `0.75 * normalized_spend` heuristic.
    """
    from ebenezer.finance.tax_engine import (
        MEDICAID_FPL_EXPANSION,
        MEDICAID_FPL_NON_EXPANSION,
        MEDICAID_NON_EXPANSION_STATES,
        calculate_aca_subsidy,
        calculate_fpl,
    )
    from ebenezer.config import DecumulationKeys
    from ebenezer.finance.decumulation import build_planning_context
    from ebenezer.finance.strategy_config import normalize_trend_rule

    assert normalize_trend_rule("50/200", strict=True) == "MA"
    assert normalize_trend_rule("50_200", strict=True) == "MA"
    assert normalize_trend_rule("sma", strict=True) == "SMA"
    assert normalize_trend_rule("mma", strict=True) == "MMA"
    assert normalize_trend_rule("NONE", strict=True) == "none"
    assert normalize_trend_rule("invalid_rule", strict=False) == "none"
    assert normalize_trend_rule(None, strict=False) == "none"
    with pytest.raises(ValueError, match="Invalid trend_rule"):
        normalize_trend_rule("invalid_rule", strict=True)
    with pytest.raises(ValueError, match="Invalid trend_rule"):
        normalize_trend_rule("", strict=True)

    buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    cash_flow = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
    base_profile = get_user_profile(db_path=tmp_db_path)
    cur_yr = eastern_today().year
    ret_profile = {
        **base_profile,
        DecumulationKeys.AGE: 57,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 57,
        DecumulationKeys.RETIREMENT_AGE: 55,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.FILING_STATUS: "married_filing_jointly",
        DecumulationKeys.SPOUSE_AGE: 55,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 55,
        DecumulationKeys.SPOUSE_IS_RETIRED: True,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 18_000.0,
    }
    ctx = build_planning_context(ret_profile, buckets, current_year=cur_yr)
    assert ctx.effectively_retired is True
    assert ctx.spouse_age_diff == -2
    assert ctx.per_person_aca_premium == pytest.approx(9_000.0)

    # Supply synthetic decumulation with yr1 MAGI distinct from 0.75 * normalized_spend to prove exact wiring
    distinct_yr1_magi = 54_321.0
    synthetic_decum = {
        DecumulationKeys.TRAJECTORY: [
            {
                DecumulationKeys.YEAR: cur_yr,
                DecumulationKeys.AGE: 57,
                DecumulationKeys.ACTUAL_CONVERSION: 12_345.0,
                DecumulationKeys.MAGI: distinct_yr1_magi,
                DecumulationKeys.ACA_MAGI: distinct_yr1_magi,
                DecumulationKeys.MARGINAL_RATE: 0.12,
            }
        ],
        DecumulationKeys.RETIREMENT_YEAR_1: {
            DecumulationKeys.YEAR: cur_yr,
            DecumulationKeys.AGE: 57,
            DecumulationKeys.ACTUAL_CONVERSION: 12_345.0,
            DecumulationKeys.MAGI: distinct_yr1_magi,
            DecumulationKeys.ACA_MAGI: distinct_yr1_magi,
            DecumulationKeys.MARGINAL_RATE: 0.12,
        },
    }
    tel = compute_lifecycle_telemetry(
        ret_profile,
        buckets,
        cash_flow,
        real_return=0.05,
        volatility=0.12,
        decumulation=synthetic_decum,
    )
    fpl_100 = calculate_fpl(2, "CO")
    med_floor = fpl_100 * (
        MEDICAID_FPL_NON_EXPANSION if "CO" in MEDICAID_NON_EXPANSION_STATES else MEDICAID_FPL_EXPANSION
    )
    aca_400 = fpl_100 * 4.0
    assert med_floor < distinct_yr1_magi < aca_400
    exp_sub, exp_oop = calculate_aca_subsidy(
        magi=distinct_yr1_magi,
        household_size=2,
        state="CO",
        market_premium=18_000.0,
    )
    s3 = tel["all_stages"]["3"]
    assert s3["aca_estimated_annual_subsidy"] == pytest.approx(round(exp_sub, 2), abs=0.01)
    assert s3["aca_estimated_net_premium"] == pytest.approx(round(exp_oop, 2), abs=0.01)
    assert s3["bellman_roth_conversion_window"]["planned_magi"] == pytest.approx(distinct_yr1_magi, abs=0.01)

    # 3b. When Bellman DP intentionally breaches the 400% FPL cliff in Year 1 for a large Roth conversion,
    #     Stage 3 truthfully reports $0.00 ACA credit rather than clamping MAGI below 400% FPL.
    cliff_breach_magi = aca_400 + 35_000.0
    cliff_breach_decum = {
        DecumulationKeys.TRAJECTORY: [
            {
                DecumulationKeys.YEAR: cur_yr,
                DecumulationKeys.AGE: 57,
                DecumulationKeys.SPOUSE_AGE: 55,
                DecumulationKeys.ACTUAL_CONVERSION: 95_000.0,
                DecumulationKeys.MAGI: cliff_breach_magi,
                DecumulationKeys.ACA_MAGI: cliff_breach_magi,
                DecumulationKeys.ACA_SUBSIDY: 0.0,
                DecumulationKeys.MARGINAL_RATE: 0.22,
            }
        ],
        DecumulationKeys.RETIREMENT_YEAR_1: {
            DecumulationKeys.YEAR: cur_yr,
            DecumulationKeys.AGE: 57,
            DecumulationKeys.SPOUSE_AGE: 55,
            DecumulationKeys.ACTUAL_CONVERSION: 95_000.0,
            DecumulationKeys.MAGI: cliff_breach_magi,
            DecumulationKeys.ACA_MAGI: cliff_breach_magi,
            DecumulationKeys.ACA_SUBSIDY: 0.0,
            DecumulationKeys.MARGINAL_RATE: 0.22,
        },
    }
    tel_cliff = compute_lifecycle_telemetry(
        ret_profile,
        buckets,
        cash_flow,
        real_return=0.05,
        volatility=0.12,
        decumulation=cliff_breach_decum,
    )
    s3_cliff = tel_cliff["all_stages"]["3"]
    assert s3_cliff["aca_estimated_annual_subsidy"] == 0.0
    assert s3_cliff["aca_estimated_net_premium"] == pytest.approx(18_000.0, abs=0.01)

    # 3c. Mixed-age couple (Person 1 age 66 on Medicare, Person 2 age 60 on ACA) scales ACA premium to 1 enrollee.
    mixed_ret_profile = {
        **ret_profile,
        DecumulationKeys.AGE: 66,
        DecumulationKeys.BIRTH_YEAR: cur_yr - 66,
        DecumulationKeys.SPOUSE_AGE: 60,
    }
    mixed_sub_1p, mixed_oop_1p = calculate_aca_subsidy(
        magi=52_000.0,
        household_size=2,
        state="CO",
        market_premium=9_000.0,
    )
    mixed_decum = {
        DecumulationKeys.TRAJECTORY: [
            {
                DecumulationKeys.YEAR: cur_yr,
                DecumulationKeys.AGE: 66,
                DecumulationKeys.SPOUSE_AGE: 60,
                DecumulationKeys.ACTUAL_CONVERSION: 0.0,
                DecumulationKeys.MAGI: 52_000.0,
                DecumulationKeys.ACA_MAGI: 52_000.0,
                DecumulationKeys.MARGINAL_RATE: 0.12,
            }
        ],
        DecumulationKeys.RETIREMENT_YEAR_1: {
            DecumulationKeys.YEAR: cur_yr,
            DecumulationKeys.AGE: 66,
            DecumulationKeys.SPOUSE_AGE: 60,
            DecumulationKeys.ACTUAL_CONVERSION: 0.0,
            DecumulationKeys.MAGI: 52_000.0,
            DecumulationKeys.ACA_MAGI: 52_000.0,
            DecumulationKeys.MARGINAL_RATE: 0.12,
        },
    }
    tel_mixed = compute_lifecycle_telemetry(
        mixed_ret_profile,
        buckets,
        cash_flow,
        real_return=0.05,
        volatility=0.12,
        decumulation=mixed_decum,
    )
    assert tel_mixed["all_stages"]["3"]["aca_estimated_annual_subsidy"] == pytest.approx(
        round(mixed_sub_1p, 2), abs=0.01
    )
    assert tel_mixed["all_stages"]["3"]["aca_estimated_net_premium"] == pytest.approx(
        round(mixed_oop_1p, 2), abs=0.01
    )

    # 4. Staggered older-spouse RMD while Person 1 works + working-to-retirement seam orientation
    older_spouse_profile = {
        DecumulationKeys.AGE: 58,
        DecumulationKeys.RETIREMENT_AGE: 60,
        DecumulationKeys.PLAN_END_AGE: 82,
        DecumulationKeys.IS_RETIRED: False,
        DecumulationKeys.FILING_STATUS: "married_filing_jointly",
        DecumulationKeys.HAS_PARTNER: True,
        DecumulationKeys.SPOUSE_AGE: 74,
        DecumulationKeys.SPOUSE_RETIREMENT_AGE: 65,
        DecumulationKeys.SPOUSE_IS_RETIRED: True,
        DecumulationKeys.STARTING_NET_PAY_ANNUAL: 140_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 36_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.SPOUSE_SS_ANNUAL_FRA: 32_000.0,
        DecumulationKeys.SPOUSE_SS_CLAIM_AGE: 67,
        DecumulationKeys.HOUSEHOLD_SIZE: 2,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 16_800.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 140_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 140_000.0,
        DecumulationKeys.ENABLE_SEPP: True,
        DecumulationKeys.SPENDING_POLICY: DecumulationKeys.SPENDING_POLICY_DYNAMIC,
    }
    older_spouse_buckets = {
        DecumulationKeys.TRAD_BAL: 900_000.0,
        DecumulationKeys.PERSON_1_TRAD_BAL: 300_000.0,
        DecumulationKeys.PERSON_2_TRAD_BAL: 600_000.0,
        DecumulationKeys.YOUNGER_SPOUSE_TRAD_SHARE: 300_000.0 / 900_000.0,
        DecumulationKeys.ROTH_BAL: 250_000.0,
        DecumulationKeys.TAXABLE_BAL: 200_000.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 120_000.0,
        DecumulationKeys.CASH_BAL: 50_000.0,
        "liquid_net_worth": 1_400_000.0,
    }
    staggered_res = simulate_retirement_decumulation(
        profile=older_spouse_profile,
        buckets=older_spouse_buckets,
        base_annual_spend=85_000.0,
        capex_schedule=[],
        mc_runs=20,
    )
    assert staggered_res[DecumulationKeys.TRAJECTORY][0][DecumulationKeys.AGE] == 58
    assert staggered_res[DecumulationKeys.TRAJECTORY][0][DecumulationKeys.SPOUSE_AGE] == 74
    assert staggered_res[DecumulationKeys.TRAJECTORY][0][DecumulationKeys.FORCED_RMD] > 0.0
    assert staggered_res[DecumulationKeys.RETIREMENT_YEAR_1][DecumulationKeys.AGE] == 60
    assert staggered_res[DecumulationKeys.RETIREMENT_YEAR_1][DecumulationKeys.SPOUSE_AGE] == 76

    # Verify SECURE 2.0 explicit `birth_year=1959` (RMD start 73) parity between
    # `simulate_retirement_decumulation` and `compute_lifecycle_telemetry` even when
    # completed integer `age` implies `current_year - age >= 1960`
    cur_yr = eastern_today().year
    age_dec_1959 = max(66, cur_yr - 1960)
    dec_1959_profile = {
        DecumulationKeys.AGE: age_dec_1959,
        DecumulationKeys.BIRTH_YEAR: 1959,
        DecumulationKeys.RETIREMENT_AGE: age_dec_1959,
        DecumulationKeys.PLAN_END_AGE: 76,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.FILING_STATUS: "single",
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 0.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 60_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 60_000.0,
        DecumulationKeys.SS_ANNUAL_FRA: 0.0,
    }
    dec_1959_res = simulate_retirement_decumulation(
        profile=dec_1959_profile,
        buckets=older_spouse_buckets,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        enable_roth_conversions=False,
        mc_runs=20,
    )
    traj_by_age = {
        step[DecumulationKeys.AGE]: step for step in dec_1959_res[DecumulationKeys.TRAJECTORY]
    }
    if 73 in traj_by_age:
        assert traj_by_age[73][DecumulationKeys.FORCED_RMD] > 0.0
    if 74 in traj_by_age:
        assert traj_by_age[74][DecumulationKeys.FORCED_RMD] > 0.0




def test_aca_headroom_uses_aca_magi_and_missing_inputs_raise(tmp_db_path: Path):
    """
    M-3: Stage 3 ACA cliff headroom and the subsidy fallback use the canonical `aca_magi`
    (100% of Social Security), not the reporting `magi` that flips to the IRMAA basis at 65+.
    M-5: the planning context raises on missing inputs instead of applying silent defaults.
    D5: the Roth heir multiplier uses the shared legacy tax rate (default 0.24).
    """
    from ebenezer.finance.tax_engine import calculate_fpl, roth_inheritance_value_factor

    buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    cash_flow = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
    base_profile = get_user_profile(db_path=tmp_db_path)
    cur_yr = eastern_today().year
    K = DecumulationKeys
    prof = {
        **base_profile,
        K.AGE: 66,
        K.BIRTH_YEAR: cur_yr - 66,
        K.RETIREMENT_AGE: 62,
        K.IS_RETIRED: True,
        K.HAS_PARTNER: True,
        K.FILING_STATUS: "married_filing_jointly",
        K.SPOUSE_AGE: 62,
        K.SPOUSE_RETIREMENT_AGE: 60,
        K.SPOUSE_IS_RETIRED: True,
        K.HOUSEHOLD_SIZE: 2,
        K.ACA_BENCHMARK_PREMIUM: 18_000.0,
    }
    reporting_magi, aca_magi = 50_000.0, 70_000.0  # SS makes the two coordinates diverge
    decum = {
        K.TRAJECTORY: [],
        K.RETIREMENT_YEAR_1: {
            K.YEAR: cur_yr, K.AGE: 66, K.SPOUSE_AGE: 62, K.ACTUAL_CONVERSION: 0.0,
            K.MAGI: reporting_magi, K.ACA_MAGI: aca_magi, K.MARGINAL_RATE: 0.12,
        },
    }
    tel = compute_lifecycle_telemetry(
        prof, buckets, cash_flow, real_return=0.05, volatility=0.12, decumulation=decum
    )
    win = tel["all_stages"]["3"]["bellman_roth_conversion_window"]
    cliff = calculate_fpl(2, "CO") * 4.0
    assert win["planned_magi"] == pytest.approx(reporting_magi)
    assert win["planned_aca_magi"] == pytest.approx(aca_magi)
    assert win["aca_cliff_headroom"] == pytest.approx(round(cliff - aca_magi, 2), abs=0.01)
    exp_mult = roth_inheritance_value_factor(0.05, 0.24, years=10)
    assert tel["all_stages"]["5"]["roth_10yr_inheritance_multiplier"] == pytest.approx(
        round(exp_mult, 3), abs=1e-3
    )

    from ebenezer.finance.decumulation import build_planning_context

    for missing in (K.STATE, K.STATE_TAX_RATE, K.ACA_BENCHMARK_PREMIUM, K.PRIOR_2YR_MAGI, K.PRIOR_1YR_MAGI):
        bad = {k: v for k, v in prof.items() if k != missing}
        with pytest.raises(ValueError, match=missing):
            build_planning_context(bad, buckets, current_year=cur_yr)
    bad_b = {k: v for k, v in buckets.items() if k != K.TAXABLE_BASIS_TOTAL}
    with pytest.raises(ValueError, match=K.TAXABLE_BASIS_TOTAL):
        build_planning_context(prof, bad_b, current_year=cur_yr)


def test_empty_db_zero_magi_legacy_tax_and_prior_dec31_rmd_base(tmp_path: Path):
    """
    Verifies Ebenezer Money profile defaults and Stage 5 RMD base:
      1. Brand-new SQLite database does not fabricate $145,000 prior MAGI (`prior_2yr_magi == 0.0`,
         `prior_1yr_magi == 0.0`), defaults `legacy_tax_rate == 0.24`, and defaults
         `employer_plan_bal == 0.0` / `spouse_employer_plan_bal == 0.0`.
      2. Stage 5 RMD base uses start-of-year (prior Dec-31) Traditional balance rather than
         shrinking after a mid-year `rmd` withdrawal, and respects `employer_plan_bal` while working.
    """
    from ebenezer.finance.tax_engine import get_rmd_factor, roth_inheritance_value_factor
    from ebenezer.database import (
        create_account,
        create_transaction,
        init_database,
        update_user_profile,
    )
    from ebenezer.market_data import ensure_market_data_seeded

    db_file = tmp_path / "phase2_wc.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)

    fresh_prof = get_user_profile(db_path=db_file)
    assert fresh_prof["prior_2yr_magi"] == 0.0
    assert fresh_prof["prior_1yr_magi"] == 0.0
    assert fresh_prof["legacy_tax_rate"] == pytest.approx(0.24)
    assert "employer_plan_bal" not in fresh_prof
    assert "spouse_employer_plan_bal" not in fresh_prof

    cur_yr = eastern_today().year
    prior_yr = cur_yr - 1
    ira_acct = create_account(
        name="Rollover IRA", account_type="traditional", owner="person_1", db_path=db_file
    )
    emp_acct = create_account(
        name="Workplace 401k",
        account_type="traditional",
        owner="person_1",
        is_employer_plan=True,
        db_path=db_file,
    )
    # Deposit $200,000 into Rollover IRA + $65,000 into Workplace 401k on prior Nov 15 -> prior Dec-31 total is $265,000.
    create_transaction(
        account_id=ira_acct["id"],
        posted_date=f"{prior_yr}-11-15",
        tx_type="opening_cash",
        payee="Opening IRA Cash",
        amount=200_000.0,
        db_path=db_file,
    )
    create_transaction(
        account_id=emp_acct["id"],
        posted_date=f"{prior_yr}-11-15",
        tx_type="opening_cash",
        payee="Opening 401k Cash",
        amount=65_000.0,
        db_path=db_file,
    )
    # Withdraw $5,000 RMD in current year -> live balance drops to $260,000, but RMD base stays $265,000!
    create_transaction(
        account_id=ira_acct["id"],
        posted_date=f"{cur_yr}-01-10",
        tx_type="cash_out",
        payee="Partial RMD Withdrawal",
        amount=-5_000.0,
        category="rmd",
        db_path=db_file,
    )

    prof_73 = update_user_profile(
        {
            "birth_year": cur_yr - 74,
            "retirement_age": 76,
            "is_retired": False,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "legacy_tax_rate": 0.32,
        },
        db_path=db_file,
    )
    assert prof_73["legacy_tax_rate"] == pytest.approx(0.32)

    buckets = compute_portfolio_buckets(db_path=db_file)
    cash_flow = compute_register_cash_flow_telemetry(db_path=db_file)
    assert buckets["trad_bal"] == pytest.approx(260_000.0)
    assert buckets["prior_year_end_person_1_trad_bal"] == pytest.approx(265_000.0)
    assert buckets["derived_p1_employer_plan_bal"] == pytest.approx(65_000.0)
    assert cash_flow["rmd_withdrawn_ytd"] == pytest.approx(5_000.0)

    # Working owner with $65k in current employer plan: RMD base = $265,000 - $65,000 = $200,000!
    tel_working = compute_lifecycle_telemetry(prof_73, buckets, cash_flow, real_return=0.05)
    s5_work = tel_working["all_stages"]["5"]
    expected_work_rmd = 200_000.0 / get_rmd_factor(74)
    assert s5_work["required_rmd_dollars"] == pytest.approx(expected_work_rmd, abs=0.05)
    assert s5_work["rmd_remaining_to_withdraw"] == pytest.approx(expected_work_rmd - 5_000.0, abs=0.05)
    assert s5_work["roth_10yr_inheritance_multiplier"] == pytest.approx(
        round(float(roth_inheritance_value_factor(0.05, 0.32, years=10)), 3), abs=1e-3
    )

    # Once retired, employer_plan_bal is no longer exempt -> RMD base is full $265,000 prior Dec-31 balance!
    prof_ret = update_user_profile({"is_retired": True}, db_path=db_file)
    tel_ret = compute_lifecycle_telemetry(prof_ret, buckets, cash_flow, real_return=0.05)
    expected_ret_rmd = 265_000.0 / get_rmd_factor(74)
    assert tel_ret["all_stages"]["5"]["required_rmd_dollars"] == pytest.approx(expected_ret_rmd, abs=0.05)

    # Decumulation Year 0 forced_rmd uses Stage 5's prior Dec-31 RMD base ($265k) minus the $5,000 RMD already withdrawn YTD!
    dec_ret = simulate_retirement_decumulation(
        profile=prof_ret,
        buckets=buckets,
        base_annual_spend=50_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=10,
    )
    assert dec_ret[DecumulationKeys.TRAJECTORY][0][DecumulationKeys.FORCED_RMD] == pytest.approx(
        expected_ret_rmd - 5_000.0, abs=0.05
    )


def test_working_ss_earnings_test_and_multi_account_rollover_dec31_rmd_base(tmp_path: Path):
    """
    Verifies:
      1. `compute_register_cash_flow_telemetry` passes `(gross_ss, age, ss_claim_age, earned_income)`
         in the right parameter order to `calculate_payable_ss_with_earnings_test` so working
         seniors >= FRA receive 100% of Social Security and working early claimants (62..66) have
         the exact $1-for-$2 SSA earnings test applied.
      2. `compute_portfolio_buckets` does not double-count an in-year rollover transfer from an
         existing Traditional IRA into a newly opened Traditional IRA when computing
         `prior_year_end_trad_bal`.
    """
    from ebenezer.finance.tax_engine import adjust_ss_benefit_for_claim_age
    from ebenezer.database import (
        create_account,
        create_transaction,
        init_database,
        update_user_profile,
    )
    from ebenezer.market_data import ensure_market_data_seeded

    db_file = tmp_path / "phase2_ss_rollover.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)

    cur_yr = eastern_today().year
    # 1a. Working at age 68 (>= FRA 67): 100% of $36,000 SS paid despite $100,000 salary
    update_user_profile(
        {
            "birth_year": cur_yr - 68,
            "retirement_age": 70,
            "is_retired": False,
            "starting_net_pay_annual": 100_000.0,
            "starting_spending_annual": 60_000.0,
            "ss_annual_fra": 36_000.0,
            "ss_claim_age": 67,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
        },
        db_path=db_file,
    )
    cf_fra = compute_register_cash_flow_telemetry(db_path=db_file)
    assert cf_fra["inflow_breakdown"]["ss_and_pension_income"] == pytest.approx(36_000.0, abs=0.05)

    # 1b. Working at age 64 (< FRA 67) claiming at 62 with $33,360 net pay ($44,480 gross wages): $10,000 withheld
    update_user_profile(
        {
            "birth_year": cur_yr - 64,
            "retirement_age": 67,
            "is_retired": False,
            "starting_net_pay_annual": 33_360.0,
            "ss_annual_fra": 36_000.0,
            "ss_claim_age": 62,
        },
        db_path=db_file,
    )
    cf_early = compute_register_cash_flow_telemetry(db_path=db_file)
    gross_62 = adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, 62) * 12.0
    assert cf_early["inflow_breakdown"]["ss_and_pension_income"] == pytest.approx(
        gross_62 - 10_000.0, abs=0.05
    )

    # 2. Multi-account Traditional rollover in current year must NOT double-count prior Dec-31 base
    cur_yr = eastern_today().year
    prior_yr = cur_yr - 1
    ira_1 = create_account(name="IRA 1", account_type="traditional", owner="person_1", db_path=db_file)
    ira_2 = create_account(name="IRA 2", account_type="traditional", owner="person_1", db_path=db_file)
    create_transaction(
        account_id=ira_1["id"],
        posted_date=f"{prior_yr}-06-15",
        tx_type="opening_cash",
        payee="Prior IRA Opening",
        amount=300_000.0,
        db_path=db_file,
    )
    create_transaction(
        account_id=ira_1["id"],
        posted_date=f"{cur_yr}-02-01",
        tx_type="transfer",
        transfer_account_id=ira_2["id"],
        payee="Direct IRA Rollover",
        amount=-100_000.0,
        category="transfer",
        db_path=db_file,
    )
    buckets = compute_portfolio_buckets(db_path=db_file)
    assert buckets["trad_bal"] == pytest.approx(300_000.0, abs=0.05)
    assert buckets["prior_year_end_trad_bal"] == pytest.approx(300_000.0, abs=0.05)
    assert buckets["prior_year_end_person_1_trad_bal"] == pytest.approx(300_000.0, abs=0.05)
