"""
Unit, API, and DOM Tests for Issues #10 & #21:
  - Issue #10: Dynamic relative return cushions (-10% rel, -20% rel, -30% rel of CAGR) alongside
    absolute cushions (0%, -1%, -2%), plus `ebenezer.finance.sor_engine` early-retirement
    sequence-of-returns shock scenarios wired into Projections.
  - Issue #21: Coordinated 3-panel `#projections` visualizer (Panel 1: Wealth Cones & After-Tax
    Wealth; Panel 2: Account Composition Over Time; Panel 3: Annual Strategy Flows & Taxes
    honoring real vs. nominal dollars), plus Stage 3 (Rule 72(t) SEPP & SWR matrix),
    Stage 4 (Social Security claiming ages 62-70 with COLA & tax impacts), and Stage 5
    (SECURE 2.0 RMD schedule) interactive calculators.
"""
from ebenezer.finance.date_utils import eastern_today

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from tests._gui_dom_harness import (
    _run_node_gui_scenario,
    live_gui_server,
)
from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DecumulationKeys,
    VALID_RETURN_HAIRCUTS,
)
from ebenezer.database import (
    get_user_profile,
    init_database,
    update_user_profile,
)
from ebenezer.finance.core import apply_return_haircut
from ebenezer.finance.decumulation import (
    evaluate_early_retirement_sorr_scenarios,
    simulate_retirement_decumulation,
)
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives
from ebenezer.finance.sor_engine import simulate_monte_carlo_paths
from ebenezer.finance.tax_engine import (
    adjust_ss_benefit_for_claim_age,
    calculate_federal_tax,
    calculate_sepp_schedule,
    calculate_state_tax,
    calculate_taxable_ss,
    get_rmd_factor,
    get_rmd_start_age,
    roth_inheritance_value_factor,
)
from ebenezer.main import app

__all__ = ["live_gui_server"]


def _build_retired_profile_and_buckets(age: int = 63, trad_bal: float = 900_000.0):
    cur_yr = eastern_today().year
    K = DecumulationKeys
    profile = {
        K.PERSON_1_NAME: "Alex",
        K.PERSON_2_NAME: "Sam",
        K.AGE: age,
        K.RETIREMENT_AGE: 58,
        K.PLAN_END_AGE: 92,
        K.BIRTH_YEAR: cur_yr - age,
        K.IS_RETIRED: True,
        K.SS_ANNUAL_FRA: 36_000.0,
        K.SS_CLAIM_AGE: 67,
        K.PENSION_ANNUAL: 0.0,
        K.PENSION_START_AGE: 65,
        K.PENSION_END_AGE: 92,
        K.HAS_PARTNER: True,
        K.SPOUSE_AGE: age - 2,
        K.SPOUSE_RETIREMENT_AGE: 58,
        K.SPOUSE_IS_RETIRED: True,
        K.SPOUSE_BIRTH_YEAR: cur_yr - (age - 2),
        K.SPOUSE_SS_ANNUAL_FRA: 24_000.0,
        K.SPOUSE_SS_CLAIM_AGE: 65,
        K.SPOUSE_PENSION_ANNUAL: 0.0,
        K.SPOUSE_PENSION_START_AGE: 65,
        K.SPOUSE_PENSION_END_AGE: 92,
        K.FILING_STATUS: "married_filing_jointly",
        K.HOUSEHOLD_SIZE: 2,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 4.4,
        K.ACA_BENCHMARK_PREMIUM: 18_000.0,
        K.PRIOR_2YR_MAGI: 85_000.0,
        K.PRIOR_1YR_MAGI: 85_000.0,
        K.LEGACY_TAX_RATE: 0.24,
        K.ENABLE_SEPP: False,
        K.INFLATION_RATE: 0.025,
        K.SPENDING_POLICY: "fixed",
    }
    p1_trad = round(trad_bal * 0.6, 2)
    p2_trad = round(trad_bal - p1_trad, 2)
    buckets = {
        K.TRAD_BAL: trad_bal,
        K.PERSON_1_TRAD_BAL: p1_trad,
        K.PERSON_2_TRAD_BAL: p2_trad,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: p1_trad,
        K.PRIOR_YEAR_END_PERSON_2_TRAD_BAL: p2_trad,
        K.YOUNGER_SPOUSE_TRAD_SHARE: round(p2_trad / trad_bal, 4) if trad_bal > 0 else 0.0,
        K.ROTH_BAL: 250_000.0,
        K.TAXABLE_BAL: 350_000.0,
        K.CASH_BAL: 50_000.0,
        K.TAXABLE_BASIS_TOTAL: 210_000.0,
        "liquid_net_worth": trad_bal + 650_000.0,
        K.OVERALL_ALLOCATION: {
            K.STOCK_PCT: 60.0,
            K.BOND_PCT: 30.0,
            K.CASH_PCT: 10.0,
        },
    }
    cash_flow = {
        "true_normalized_annual_run_rate": 80_000.0,
        "core_annual_spend": 80_000.0,
        "annual_savings": 0.0,
        "savings_rate_pct": 0.0,
        "rmd_withdrawn_ytd": 0.0,
    }
    return profile, buckets, cash_flow


# ---------------------------------------------------------------------------
# 1. Issue #10: Relative & Absolute Return Cushions
# ---------------------------------------------------------------------------

def test_relative_and_absolute_return_cushion_math_and_portfolio_wiring(tmp_db_path: Path):
    # Direct mathematical verification: 8% CAGR with -20% relative cushion -> 6.4% CAGR
    eff_20, delta_20, mode_20, lbl_20 = apply_return_haircut(0.08, "-20% rel")
    assert eff_20 == pytest.approx(0.064, abs=1e-9)
    assert delta_20 == pytest.approx(-0.016, abs=1e-9)
    assert mode_20 == "relative"
    assert "-20% of CAGR" in lbl_20

    eff_10, delta_10, mode_10, _ = apply_return_haircut(0.08, "-10% rel")
    assert eff_10 == pytest.approx(0.072, abs=1e-9)
    assert delta_10 == pytest.approx(-0.008, abs=1e-9)
    assert mode_10 == "relative"

    eff_30, delta_30, mode_30, _ = apply_return_haircut(0.08, "-30% rel")
    assert eff_30 == pytest.approx(0.056, abs=1e-9)
    assert delta_30 == pytest.approx(-0.024, abs=1e-9)
    assert mode_30 == "relative"

    # Negative CAGR must become more conservative (never less negative)
    eff_neg, delta_neg, _, _ = apply_return_haircut(-0.02, "-20% rel")
    assert eff_neg == pytest.approx(-0.024, abs=1e-9)
    assert delta_neg == pytest.approx(-0.004, abs=1e-9)

    # Absolute cushion unchanged
    eff_abs, delta_abs, mode_abs, _ = apply_return_haircut(0.08, "-2%")
    assert eff_abs == pytest.approx(0.06, abs=1e-9)
    assert delta_abs == pytest.approx(-0.02, abs=1e-9)
    assert mode_abs == "absolute"

    assert {"0%", "-1%", "-2%", "-10% rel", "-20% rel", "-30% rel"}.issubset(set(VALID_RETURN_HAIRCUTS))

    # Portfolio adapter integration
    w = {"VTI": 0.60, "BND": 0.40}
    res_base = evaluate_portfolio_vs_alternatives(
        actual_weights=w,
        return_haircut_label="0%",
        initial_balance=1_000_000.0,
        annual_cash_flow=-40_000.0,
        horizon_years=25,
        mc_runs=100,
        db_path=tmp_db_path,
    )
    res_rel20 = evaluate_portfolio_vs_alternatives(
        actual_weights=w,
        return_haircut_label="-20% rel",
        initial_balance=1_000_000.0,
        annual_cash_flow=-40_000.0,
        horizon_years=25,
        mc_runs=100,
        db_path=tmp_db_path,
    )
    badge = res_rel20["sample_basis_badge"]
    raw_cagr = res_base["sample_basis_badge"]["historical_cagr_pct"]
    expected_eff = round((raw_cagr / 100.0) * 0.80 * 100.0, 2)
    assert badge["applied_return_haircut_label"] == "-20% rel"
    assert badge["applied_return_haircut_mode"] == "relative"
    assert badge["effective_projection_cagr_pct"] == pytest.approx(expected_eff, abs=0.02)
    assert (
        res_rel20["monte_carlo_actual"]["terminal_median_wealth"]
        < res_base["monte_carlo_actual"]["terminal_median_wealth"]
    )


def test_profile_api_accepts_relative_cushions_and_rejects_invalid(tmp_db_path: Path):
    init_database(db_path=tmp_db_path)
    for valid_hc in ("-10% rel", "-20% rel", "-30% rel", "-1%", "-2%", "0%"):
        updated = update_user_profile({"return_haircut": valid_hc}, db_path=tmp_db_path)
        assert updated["return_haircut"] == valid_hc
        assert get_user_profile(db_path=tmp_db_path)["return_haircut"] == valid_hc

    with pytest.raises(ValueError, match="Invalid return_haircut"):
        update_user_profile({"return_haircut": "-3%"}, db_path=tmp_db_path)

    with TestClient(app) as client:
        resp_ok = client.patch("/api/profile", json={"return_haircut": "-20% rel"})
        assert resp_ok.status_code == 200
        assert resp_ok.json()["return_haircut"] == "-20% rel"

        resp_bad = client.patch("/api/profile", json={"return_haircut": "-3%"})
        assert resp_bad.status_code == 400


# ---------------------------------------------------------------------------
# 2. Issue #10: `ebenezer.finance.sor_engine` Sequence-of-Returns Shocks
# ---------------------------------------------------------------------------

def test_sor_engine_early_retirement_shocks_reduce_survival_and_wealth():
    cur_yr = eastern_today().year
    sorr = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=1_200_000.0,
        annual_spend=66_000.0,
        retirement_age=60,
        start_year=cur_yr,
        horizon_years=30,
        real_return=0.055,
        volatility=0.14,
        ss_benefit=28_000.0,
        ss_start_age=67,
        spending_policy="fixed",
        mc_runs=100,
    )
    by_id = {s["id"]: s for s in sorr["scenarios"]}
    assert set(by_id) == {"none", "early_bear_2yr", "severe_crash_3yr", "lost_decade_5yr"}

    # Baseline matches direct call to ebenezer.finance.sor_engine.simulate_monte_carlo_paths
    hist_df, _ = simulate_monte_carlo_paths(
        initial_balance=1_200_000.0,
        real_return=5.5,
        stdev=14.0,
        duration=30,
        runs=100,
        mode="Retirement",
        swr=(66_000.0 / 1_200_000.0) * 100.0,
        retirement_age=60,
        ss_benefit=28_000.0,
        ss_start_age=67,
        pension_amount=0.0,
        pension_start_age=0,
        pension_end_age=95,
        swr_adjustment=0.0,
        change_cap_upper=CALC_DEFAULT_CHANGE_CAP_UPPER,
        change_cap_lower=CALC_DEFAULT_CHANGE_CAP_LOWER,
        withdrawal_floor=CALC_DEFAULT_WITHDRAWAL_FLOOR,
    )
    expected_base_surv = round(float((hist_df.iloc[-1].to_numpy(dtype=float) > 1000.0).mean()) * 100.0, 1)
    assert by_id["none"]["survival_rate_pct"] == pytest.approx(expected_base_surv, abs=0.1)

    # Dynamic policy SORR parity matches direct simulate_monte_carlo_paths with custom guardrail inputs
    sorr_dyn = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=1_200_000.0,
        annual_spend=66_000.0,
        retirement_age=60,
        start_year=cur_yr,
        horizon_years=30,
        real_return=0.055,
        volatility=0.14,
        ss_benefit=28_000.0,
        ss_start_age=67,
        spending_policy="dynamic",
        mc_runs=100,
        swr_adjustment=120.0,
        change_cap_upper=18.0,
        change_cap_lower=12.0,
        withdrawal_floor=70.0,
    )
    by_id_dyn = {s["id"]: s for s in sorr_dyn["scenarios"]}
    hist_dyn, _ = simulate_monte_carlo_paths(
        initial_balance=1_200_000.0,
        real_return=5.5,
        stdev=14.0,
        duration=30,
        runs=100,
        mode="Retirement",
        swr=(66_000.0 / 1_200_000.0) * 100.0,
        retirement_age=60,
        ss_benefit=28_000.0,
        ss_start_age=67,
        pension_amount=0.0,
        pension_start_age=0,
        pension_end_age=95,
        swr_adjustment=120.0,
        change_cap_upper=18.0,
        change_cap_lower=12.0,
        withdrawal_floor=70.0,
    )
    expected_dyn_surv = round(float((hist_dyn.iloc[-1].to_numpy(dtype=float) > 1000.0).mean()) * 100.0, 1)
    assert by_id_dyn["none"]["survival_rate_pct"] == pytest.approx(expected_dyn_surv, abs=0.1)
    assert by_id_dyn["none"]["median_terminal_wealth"] != by_id["none"]["median_terminal_wealth"]

    # Severe early-retirement sequence shocks strictly degrade survival and median terminal wealth
    assert by_id["severe_crash_3yr"]["survival_rate_pct"] <= by_id["early_bear_2yr"]["survival_rate_pct"]
    assert by_id["severe_crash_3yr"]["survival_rate_pct"] < by_id["none"]["survival_rate_pct"]
    assert by_id["early_bear_2yr"]["median_terminal_wealth"] < by_id["none"]["median_terminal_wealth"]

    # At a 4.0% withdrawal rate, early_bear_2yr retains positive median wealth while severe_crash_3yr drops further
    sorr_4pct = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=1_200_000.0,
        annual_spend=48_000.0,
        retirement_age=60,
        start_year=cur_yr,
        horizon_years=30,
        real_return=0.055,
        volatility=0.14,
        ss_benefit=28_000.0,
        ss_start_age=67,
        spending_policy="fixed",
        mc_runs=100,
    )
    by_id_4 = {s["id"]: s for s in sorr_4pct["scenarios"]}
    assert by_id_4["early_bear_2yr"]["median_terminal_wealth"] > 0.0
    assert (
        by_id_4["severe_crash_3yr"]["median_terminal_wealth"]
        < by_id_4["early_bear_2yr"]["median_terminal_wealth"]
        < by_id_4["none"]["median_terminal_wealth"]
    )

    # Zero-wealth edge case degrades gracefully without raising
    empty_sorr = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=0.0,
        annual_spend=40_000.0,
        retirement_age=60,
        start_year=cur_yr,
        horizon_years=25,
        real_return=0.05,
        volatility=0.12,
    )
    assert all(s["survival_rate_pct"] == 0.0 for s in empty_sorr["scenarios"])


def test_decumulation_payload_exposes_sorr_scenarios_and_after_tax_bal():
    profile, buckets, cash_flow = _build_retired_profile_and_buckets(age=63, trad_bal=900_000.0)
    res = simulate_retirement_decumulation(
        profile=profile,
        buckets=buckets,
        base_annual_spend=cash_flow["core_annual_spend"],
        capex_schedule=[],
        real_return=0.055,
        volatility=0.12,
        enable_roth_conversions=True,
        mc_runs=80,
    )
    assert "sorr_scenarios" in res
    assert len(res["sorr_scenarios"]["scenarios"]) == 4
    first_row = res[DecumulationKeys.TRAJECTORY][0]
    assert "after_tax_bal" in first_row
    heir_factor = roth_inheritance_value_factor(0.055, 0.24, years=10)
    expected_after_tax = round(
        first_row[DecumulationKeys.TRAD_BAL] * (1.0 - 0.24)
        + first_row[DecumulationKeys.ROTH_BAL] * heir_factor
        + first_row[DecumulationKeys.TAXABLE_BAL],
        2,
    )
    assert first_row["after_tax_bal"] == pytest.approx(expected_after_tax, abs=0.05)
    last_row = res[DecumulationKeys.TRAJECTORY][-1]
    assert last_row["after_tax_bal"] == pytest.approx(
        res[DecumulationKeys.SUMMARY]["terminal_wealth_optimal"], abs=0.05
    )


# ---------------------------------------------------------------------------
# 3. Issue #21: Stage 3, 4, 5 Backend Ground-Truth Calculators
# ---------------------------------------------------------------------------

def test_stage_3_4_5_calculators_match_statutory_ground_truth():
    profile, buckets, cash_flow = _build_retired_profile_and_buckets(age=56, trad_bal=800_000.0)
    life = compute_lifecycle_telemetry(
        profile=profile,
        buckets=buckets,
        cash_flow=cash_flow,
        real_return=0.055,
        volatility=0.12,
    )
    all_stages = life["all_stages"]

    # Stage 3: SEPP Rule 72(t) matrix + Early-Retirement SWR matrix (per-owner non-pooling)
    s3 = all_stages["3"]
    sepp_mat = s3["sepp_matrix"]
    assert sepp_mat["eval_age"] == 54  # younger sub-60 spouse in household
    assert len(sepp_mat["by_owner"]) == 2
    p1_sepp_bal = next(o["balance"] for o in sepp_mat["by_owner"] if o["age"] == 56)
    p2_sepp_bal = next(o["balance"] for o in sepp_mat["by_owner"] if o["age"] == 54)
    assert p1_sepp_bal + p2_sepp_bal == pytest.approx(sepp_mat["eval_balance"], abs=0.02)
    entry_5pct = sepp_mat["by_key"]["single_life:5pct"]
    expected_sepp_1 = calculate_sepp_schedule(
        balance=p1_sepp_bal,
        age=56,
        interest_rate=0.05,
        table_name="single_life",
        target_annual_distribution=sepp_mat["target_annual_distribution"],
    )
    expected_sepp_2 = calculate_sepp_schedule(
        balance=p2_sepp_bal,
        age=54,
        interest_rate=0.05,
        table_name="single_life",
        target_annual_distribution=sepp_mat["target_annual_distribution"],
    )
    by_m = {m["id"]: m for m in entry_5pct["methods"]}
    for m_id in ("fixed_amortization", "fixed_annuitization", "rmd"):
        assert by_m[m_id]["annual_payout"] == pytest.approx(
            expected_sepp_1["methods"][m_id]["annual_distribution"]
            + expected_sepp_2["methods"][m_id]["annual_distribution"],
            abs=0.04,
        )

    swr_mat = s3["early_retirement_swr_matrix"]
    assert swr_mat["durations"] == [25, 30, 35, 40, 45]
    assert len(swr_mat["rows"]) == 6

    # Stage 4: Social Security claiming age table (62-70) with COLA & IRC §86 / Fed / State tax
    s4 = all_stages["4"]
    ss_mat = s4["ss_claim_matrix"]
    assert "by_cola" not in ss_mat
    assert "real" in ss_mat["by_mode"] and "nominal" in ss_mat["by_mode"]
    rows_real = ss_mat["by_mode"]["real"]
    rows_nom = ss_mat["by_mode"]["nominal"]
    assert [r["claim_age"] for r in rows_real] == list(range(62, 71))
    row_62 = next(r for r in rows_real if r["claim_age"] == 62)
    row_67 = next(r for r in rows_real if r["claim_age"] == 67)
    row_70 = next(r for r in rows_real if r["claim_age"] == 70)
    assert row_62["starting_annual_benefit"] < row_67["starting_annual_benefit"] < row_70["starting_annual_benefit"]
    # Two-person independent ages with Partner 2's configured SPOUSE_SS_CLAIM_AGE (65) held constant across rows 62..70:
    sp_configured_65 = adjust_ss_benefit_for_claim_age(24_000.0 / 12.0, 65) * 12.0
    assert row_62["starting_annual_benefit"] == pytest.approx(
        adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, 62) * 12.0 + sp_configured_65,
        abs=0.05,
    )
    assert row_67["starting_annual_benefit"] == pytest.approx(
        adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, 67) * 12.0 + sp_configured_65,
        abs=0.05,
    )
    assert row_67["pct_of_fra"] == pytest.approx(100.0, abs=0.05)
    assert row_70["starting_annual_benefit"] == pytest.approx(
        adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, 70) * 12.0 + sp_configured_65,
        abs=0.05,
    )

    cur_yr = eastern_today().year
    claim_70_yr = cur_yr + (70 - 56)
    expected_taxable_70 = calculate_taxable_ss(
        other_income=ss_mat["summary_by_mode"]["real"]["other_income_assumed"],
        ss_benefit=row_70["starting_annual_benefit"],
        filing_status="married_filing_jointly",
        tax_year=claim_70_yr,
        inflation_rate=0.025,
    )
    expected_taxable_pct_70 = (expected_taxable_70 / row_70["starting_annual_benefit"]) * 100.0
    assert row_70["taxable_ss_pct"] == pytest.approx(expected_taxable_pct_70, abs=0.15)
    base_fed, _ = calculate_federal_tax(
        ordinary_income=ss_mat["summary_by_mode"]["real"]["other_income_assumed"],
        ss_benefit=0.0,
        filing_status="married_filing_jointly",
        num_seniors=2,
        tax_year=claim_70_yr,
        inflation_rate=0.025,
    )
    base_st = calculate_state_tax(
        ordinary_income=ss_mat["summary_by_mode"]["real"]["other_income_assumed"],
        state_tax_rate=4.4,
        state="CO",
        ss_benefit=0.0,
        filing_status="married_filing_jointly",
        num_seniors=2,
        age=67,
        tax_year=claim_70_yr,
        inflation_rate=0.025,
    )
    fed_70, _ = calculate_federal_tax(
        ordinary_income=ss_mat["summary_by_mode"]["real"]["other_income_assumed"],
        ss_benefit=row_70["starting_annual_benefit"],
        filing_status="married_filing_jointly",
        num_seniors=2,
        tax_year=claim_70_yr,
        inflation_rate=0.025,
    )
    st_70 = calculate_state_tax(
        ordinary_income=ss_mat["summary_by_mode"]["real"]["other_income_assumed"],
        state_tax_rate=4.4,
        state="CO",
        ss_benefit=row_70["starting_annual_benefit"],
        filing_status="married_filing_jointly",
        num_seniors=2,
        age=70,
        tax_year=claim_70_yr,
        inflation_rate=0.025,
    )
    assert row_70["estimated_annual_tax"] == pytest.approx(
        max(0.0, (fed_70 - base_fed) + (st_70 - base_st)), abs=0.1
    )

    # Nominal COLA increases age-75 benefit and pre-claim starting benefit vs 0% Real mode
    row_67_nom = next(r for r in rows_nom if r["claim_age"] == 67)
    assert row_67_nom["starting_annual_benefit"] == pytest.approx(
        row_67["starting_annual_benefit"] * (1.025 ** (67 - 56)), abs=0.05
    )
    assert row_67_nom["benefit_at_75_with_cola"] > row_67["benefit_at_75_with_cola"]

    # Stage 4 P0-15 explicit pre-62 high-inflation nominal PIA COLA & claim-year IRC s.86 oracle (age 55, 8% inflation)
    K = DecumulationKeys
    prof_55 = {
        **profile,
        K.HAS_PARTNER: False,
        K.FILING_STATUS: "single",
        K.HOUSEHOLD_SIZE: 1,
        K.AGE: 55,
        K.BIRTH_YEAR: cur_yr - 55,
        K.RETIREMENT_AGE: 55,
        K.IS_RETIRED: True,
        K.SS_ANNUAL_FRA: 30_000.0,
        K.SS_CLAIM_AGE: 67,
        K.INFLATION_RATE: 0.08,
        K.PENSION_ANNUAL: 0.0,
    }
    buckets_55 = {
        **buckets,
        K.TRAD_BAL: 100_000.0,
        K.PERSON_1_TRAD_BAL: 100_000.0,
        K.PERSON_2_TRAD_BAL: 0.0,
        K.TAXABLE_BAL: 50_000.0,
        K.TAXABLE_BASIS_TOTAL: 50_000.0,
    }
    lc_55 = compute_lifecycle_telemetry(
        profile=prof_55,
        buckets=buckets_55,
        cash_flow={
            "true_normalized_annual_run_rate": 45_000.0,
            "core_annual_spend": 45_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.12,
    )
    ss_55_mat = lc_55["all_stages"]["4"]["ss_claim_matrix"]
    r55_62_real = next(r for r in ss_55_mat["by_mode"]["real"] if r["claim_age"] == 62)
    r55_62_nom = next(r for r in ss_55_mat["by_mode"]["nominal"] if r["claim_age"] == 62)
    r55_70_real = next(r for r in ss_55_mat["by_mode"]["real"] if r["claim_age"] == 70)
    r55_70_nom = next(r for r in ss_55_mat["by_mode"]["nominal"] if r["claim_age"] == 70)
    assert r55_62_nom["starting_annual_benefit"] == pytest.approx(
        r55_62_real["starting_annual_benefit"] * (1.08 ** (62 - 55)), abs=0.05
    )
    assert r55_70_nom["starting_annual_benefit"] == pytest.approx(
        r55_70_real["starting_annual_benefit"] * (1.08 ** (70 - 55)), abs=0.05
    )
    assert r55_62_nom["benefit_at_75_with_cola"] == pytest.approx(
        r55_62_real["benefit_at_75_with_cola"] * (1.08 ** (75 - 55)), abs=0.05
    )
    assert r55_62_nom["pct_of_fra"] == pytest.approx(r55_62_real["pct_of_fra"], abs=0.05)
    assert r55_70_nom["net_after_tax_annual"] > r55_62_nom["net_after_tax_annual"]

    # Stage 3 P1-20: Method 2 alignment in ytd_tax_action_tracker + Person 1 <-> Person 2 swap symmetry in sepp_matrix
    prof_sepp = {
        **profile,
        K.AGE: 56,
        K.BIRTH_YEAR: cur_yr - 56,
        K.RETIREMENT_AGE: 54,
        K.SPOUSE_AGE: 54,
        K.SPOUSE_BIRTH_YEAR: cur_yr - 54,
        K.SPOUSE_RETIREMENT_AGE: 52,
        K.ENABLE_SEPP: True,
    }
    buckets_sepp_a = {
        **buckets,
        K.TRAD_BAL: 800_000.0,
        K.PERSON_1_TRAD_BAL: 480_000.0,
        K.PERSON_2_TRAD_BAL: 320_000.0,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 480_000.0,
        K.PRIOR_YEAR_END_PERSON_2_TRAD_BAL: 320_000.0,
    }
    lc_sepp_a = compute_lifecycle_telemetry(
        profile=prof_sepp,
        buckets=buckets_sepp_a,
        cash_flow={
            "true_normalized_annual_run_rate": 60_000.0,
            "core_annual_spend": 60_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.12,
    )
    tracker_a = lc_sepp_a["ytd_tax_action_tracker"]
    sepp_mat_a = lc_sepp_a["all_stages"]["3"]["sepp_matrix"]
    sched_p1 = calculate_sepp_schedule(
        480_000.0, 56, table_name="single_life", interest_rate=0.05
    )
    sched_p2 = calculate_sepp_schedule(
        320_000.0, 54, table_name="single_life", interest_rate=0.05
    )
    expected_m2 = round(
        sched_p1["methods"]["fixed_amortization"]["annual_distribution"]
        + sched_p2["methods"]["fixed_amortization"]["annual_distribution"],
        2,
    )
    sepp_items_a = {
        it["owner"]: it["target_amount"]
        for it in tracker_a["items"]
        if it["action_type"] == "sepp_distribution"
    }
    assert sepp_items_a["person_1"] == pytest.approx(
        sched_p1["methods"]["fixed_amortization"]["annual_distribution"], abs=0.05
    )
    assert sepp_items_a["person_2"] == pytest.approx(
        sched_p2["methods"]["fixed_amortization"]["annual_distribution"], abs=0.05
    )
    sepp_total_a = sum(sepp_items_a.values())
    assert sepp_total_a == pytest.approx(expected_m2, abs=0.05)
    assert sepp_total_a < (
        sched_p1["methods"]["fixed_annuitization"]["annual_distribution"]
        + sched_p2["methods"]["fixed_annuitization"]["annual_distribution"]
    )
    assert len(sepp_mat_a["by_owner"]) == 2

    # Swap Person 1 and Person 2 balances & ages -> identical household sepp_matrix total & tracker limit
    prof_sepp_b = {
        **prof_sepp,
        K.AGE: 54,
        K.BIRTH_YEAR: cur_yr - 54,
        K.RETIREMENT_AGE: 52,
        K.SPOUSE_AGE: 56,
        K.SPOUSE_BIRTH_YEAR: cur_yr - 56,
        K.SPOUSE_RETIREMENT_AGE: 54,
    }
    buckets_sepp_b = {
        **buckets_sepp_a,
        K.PERSON_1_TRAD_BAL: 320_000.0,
        K.PERSON_2_TRAD_BAL: 480_000.0,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 320_000.0,
        K.PRIOR_YEAR_END_PERSON_2_TRAD_BAL: 480_000.0,
    }
    lc_sepp_b = compute_lifecycle_telemetry(
        profile=prof_sepp_b,
        buckets=buckets_sepp_b,
        cash_flow={
            "true_normalized_annual_run_rate": 60_000.0,
            "core_annual_spend": 60_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.12,
    )
    sepp_items_b = {
        it["owner"]: it["target_amount"]
        for it in lc_sepp_b["ytd_tax_action_tracker"]["items"]
        if it["action_type"] == "sepp_distribution"
    }
    assert sepp_items_b["person_1"] == pytest.approx(sepp_items_a["person_2"], abs=0.05)
    assert sepp_items_b["person_2"] == pytest.approx(sepp_items_a["person_1"], abs=0.05)
    assert sum(sepp_items_b.values()) == pytest.approx(sepp_total_a, abs=0.05)
    assert lc_sepp_b["all_stages"]["3"]["sepp_matrix"]["by_key"]["single_life:5pct"]["methods"][1]["annual_payout"] == pytest.approx(
        sepp_mat_a["by_key"]["single_life:5pct"]["methods"][1]["annual_payout"], abs=0.05
    )

    # Stage 5: SECURE 2.0 RMD schedule table (strictly optimal & no_conversions)
    s5 = all_stages["5"]
    expected_rmd_start = get_rmd_start_age(profile[DecumulationKeys.BIRTH_YEAR])
    assert s5["rmd_start_age"] == expected_rmd_start
    assert set(s5["rmd_schedule_scenarios"].keys()) == {"optimal", "no_conversions"}
    rmd_no_conv = s5["rmd_schedule_scenarios"]["no_conversions"]
    assert len(rmd_no_conv) >= 10
    first_rmd_row = rmd_no_conv[0]
    assert first_rmd_row["age"] == expected_rmd_start
    assert first_rmd_row["irs_factor"] == pytest.approx(get_rmd_factor(expected_rmd_start), abs=0.05)

    # P1-23: projected_first_rmd_dollars matches Row 1 in Real and Nominal modes
    assert s5["projected_first_rmd_dollars"] == pytest.approx(
        s5["rmd_schedule_scenarios"]["optimal"][0]["required_rmd"], abs=0.01
    )
    assert s5["projected_first_rmd_no_conversions_dollars"] == pytest.approx(
        s5["rmd_schedule_scenarios"]["no_conversions"][0]["required_rmd"], abs=0.01
    )
    lc_nom = compute_lifecycle_telemetry(
        profile={**profile, K.PROJECTION_DOLLARS_MODE: "nominal"},
        buckets=buckets,
        cash_flow={
            "true_normalized_annual_run_rate": 65_000.0,
            "core_annual_spend": 65_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.12,
    )
    s5_nom = lc_nom["all_stages"]["5"]
    assert s5_nom["projected_first_rmd_dollars"] == pytest.approx(
        s5_nom["nominal_rmd_schedule_scenarios"]["optimal"][0]["required_rmd"], abs=0.01
    )
    assert s5_nom["projected_first_rmd_no_conversions_dollars"] == pytest.approx(
        s5_nom["nominal_rmd_schedule_scenarios"]["no_conversions"][0]["required_rmd"], abs=0.01
    )


# ---------------------------------------------------------------------------
# 4. Issues #10 & #21: Live Browser DOM, 3-Panel Visualizer & Stage 3-5 Controls
# ---------------------------------------------------------------------------

def test_projections_3panel_visualizer_relative_cushions_sorr_and_stage_calculators_dom(
    live_gui_server: str, tmp_path: Path
):
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};

        async function setStageView(stageVal) {
          await appFetch("/api/profile", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ stage_override: stageVal }),
          });
          await win.WC.api.refreshDashboard({ resetDirtyForms: true });
          await doc.flush();
        }

        // Navigate to Projections
        await goTab(doc, "projections");

        // 1. Verify 1 + 2 Projections Plotly mosaic mounted with cross-linked zoom
        checks.mosaicWrapperPresent = Boolean(doc.getElementById("projections-mosaic"));
        const coneEl = doc.getElementById("decum-cone-chart");
        const bucketsEl = doc.getElementById("decum-buckets-chart");
        const cashflowsEl = doc.getElementById("decum-cashflows-chart");
        const coneInit = coneEl?.__plotlyCall;
        const bucketsInit = bucketsEl?.__plotlyCall;
        const cashflowsInit = cashflowsEl?.__plotlyCall;

        const outerBandTrace = coneInit?.traces?.find((t) => t.name === "10th–90th pct range");
        const innerBandTrace = coneInit?.traces?.find((t) => t.name === "25th–75th pct core band");
        const upper90Helper = coneInit?.traces?.find((t) => t.name === "90th pct upper");
        const upper75Helper = coneInit?.traces?.find((t) => t.name === "75th pct upper");

        checks.panel1ConePresent = Boolean(
          coneInit &&
          !coneInit.layout?.title &&
          String(doc.getElementById("decum-cone-title")?.textContent || "").includes("Portfolio Projection Cone & Tax Scenario") &&
          Array.isArray(coneInit.layout?.yaxis?.range) &&
          coneInit.layout.yaxis.range.length === 2 &&
          coneInit.layout?.yaxis?.type === "log" &&
          coneInit.layout?.hovermode === "x unified" &&
          coneInit.layout?.showlegend === true &&
          !coneInit.names.includes("$1,000 Survival Floor") &&
          !coneInit.names.includes("90th pct (strong market)") &&
          coneInit.names.includes("10th–90th pct range") &&
          coneInit.names.includes("25th–75th pct core band") &&
          outerBandTrace?.line?.width === 0 &&
          innerBandTrace?.line?.width === 0 &&
          outerBandTrace?.fillcolor !== innerBandTrace?.fillcolor &&
          upper90Helper?.showlegend === false &&
          String(upper90Helper?.hovertemplate || "").includes("90th pct:") &&
          upper75Helper?.showlegend === false &&
          String(upper75Helper?.hovertemplate || "").includes("75th pct:") &&
          coneInit.names.includes("After-Tax Heir Wealth") &&
          coneInit.names.includes("Modeled Conversion Plan") &&
          coneInit.names.includes("No-Conversion Baseline")
        );
        checks.panel2BucketsLineOnly = Boolean(
          bucketsInit &&
          !bucketsInit.layout?.title &&
          doc.getElementById("decum-buckets-title")?.textContent === "Account Balances Over Time" &&
          bucketsInit.layout?.showlegend === true &&
          bucketsInit.names.includes("Traditional (Pre-Tax)") &&
          bucketsInit.names.includes("Roth + HSA (Tax-Free)") &&
          bucketsInit.names.includes("Taxable Brokerage") &&
          bucketsInit.traces.every((t) => !t.stackgroup && !t.fill)
        );
        checks.panel3CashflowsPresent = Boolean(
          cashflowsInit &&
          !cashflowsInit.layout?.title &&
          doc.getElementById("decum-cashflows-title")?.textContent === "Annual Roth Conversions, RMDs & Tax/Healthcare Cost" &&
          cashflowsInit.layout?.barmode === "group" &&
          cashflowsInit.layout?.showlegend === true &&
          cashflowsInit.traces.some((t) => t.type === "bar" && t.name === "Roth Conversions") &&
          cashflowsInit.traces.some((t) => t.type === "bar" && t.name === "Required RMDs") &&
          cashflowsInit.traces.some((t) => t.name === "Total Taxes Paid") &&
          cashflowsInit.traces.some((t) => t.name === "Healthcare + IRMAA (Net)")
        );

        coneEl.emitPlotly("plotly_relayout", { "xaxis.range": [2030, 2045] });
        await doc.flush();
        checks.mosaicRelayoutCrossLinked = Boolean(
          (bucketsEl.__plotlyRelayouts || []).some(
            (u) => JSON.stringify(u["xaxis.range"]) === JSON.stringify([2030, 2045])
          ) &&
          (cashflowsEl.__plotlyRelayouts || []).some(
            (u) => JSON.stringify(u["xaxis.range"]) === JSON.stringify([2030, 2045])
          )
        );

        // 2. Verify global Settings #prof-dollars-mode updates Panel 1-3, Scorecard, and Stage 4 SS table
        checks.redundantControlsRemoved =
          doc.querySelector("[data-proj-dollars]") === null &&
          doc.getElementById("stage4-ss-cola-select") === null;

        const realTaxTrace = cashflowsInit?.traces?.find((t) => t.name === "Total Taxes Paid");
        const realTradTrace = bucketsInit?.traces?.find((t) => t.name === "Traditional (Pre-Tax)");
        const realRothTrace = bucketsInit?.traces?.find((t) => t.name === "Roth + HSA (Tax-Free)");
        const realTaxLast = realTaxTrace ? Number(realTaxTrace.y[realTaxTrace.y.length - 1]) : 0;
        const realTradPeak = realTradTrace ? Math.max(...realTradTrace.y.map(Number)) : 0;
        const realRothLast = realRothTrace ? Number(realRothTrace.y[realRothTrace.y.length - 1]) : 0;

        await goTab(doc, "settings");
        const dollarsSel = doc.getElementById("prof-dollars-mode");
        dollarsSel.value = "nominal";
        dollarsSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        await goTab(doc, "projections");

        const nomCone = doc.getElementById("decum-cone-chart")?.__plotlyCall;
        const nomBuckets = doc.getElementById("decum-buckets-chart")?.__plotlyCall;
        const nomCashflows = doc.getElementById("decum-cashflows-chart")?.__plotlyCall;
        const nomTaxTrace = nomCashflows?.traces?.find((t) => t.name === "Total Taxes Paid");
        const nomTradTrace = nomBuckets?.traces?.find((t) => t.name === "Traditional (Pre-Tax)");
        const nomRothTrace = nomBuckets?.traces?.find((t) => t.name === "Roth + HSA (Tax-Free)");
        const nomTaxLast = nomTaxTrace ? Number(nomTaxTrace.y[nomTaxTrace.y.length - 1]) : 0;
        const nomTradPeak = nomTradTrace ? Math.max(...nomTradTrace.y.map(Number)) : 0;
        const nomRothLast = nomRothTrace ? Number(nomRothTrace.y[nomRothTrace.y.length - 1]) : 0;
        const scorecardWrapText =
          doc.querySelector("table.scorecard-table")?.closest(".sub-card-section")?.querySelector("h3")?.textContent || "";
        checks.nominalScalesPanel2And3 =
          Boolean(nomCone) &&
          (realTaxLast === 0 || nomTaxLast > realTaxLast) &&
          (realTradPeak === 0 || nomTradPeak > realTradPeak) &&
          (realRothLast === 0 || nomRothLast > realRothLast) &&
          String(doc.getElementById("decum-cone-title")?.textContent || "").includes("Future Nominal $") &&
          scorecardWrapText.includes("Future Nominal $");

        // Verify Stage 4 SS table reflects Nominal mode before restoring Real mode
        await setStageView(4);
        const ssHostNom = doc.querySelector('[data-stage-calculator="stage4-ss-claiming"]')?.innerHTML || "";
        checks.stage4NominalHeaderAndCola =
          ssHostNom.includes("Future Nominal $") && ssHostNom.includes("%/yr COLA");

        await goTab(doc, "settings");
        const dollarsSelReset = doc.getElementById("prof-dollars-mode");
        dollarsSelReset.value = "real";
        dollarsSelReset.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        await goTab(doc, "projections");

        // 3. Issue #10: Select relative -20% cushion in #haircut-select & verify Assumed Return popover
        const hcSel = doc.getElementById("haircut-select");
        const hasRelativeOptions =
          hcSel.querySelector('option[value="-10% rel"]') !== null &&
          hcSel.querySelector('option[value="-20% rel"]') !== null &&
          hcSel.querySelector('option[value="-30% rel"]') !== null;
        checks.hasRelativeCushionOptions = hasRelativeOptions;

        hcSel.value = "-20% rel";
        hcSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const infoBtn = doc.querySelector('button[popovertarget="proj-return-basis-popover"]');
        const popText = doc.getElementById("proj-return-basis-popover")?.textContent || "";
        checks.relativeCushionAppliedInCallout =
          Boolean(infoBtn) &&
          popText.includes("-20% CAGR stress") &&
          popText.includes("Inflation assumption:");

        // 4. Issue #10: SORR scenarios inside #projections-schedule-accordion + #sorr-shock-select overlay
        const sorrTableText =
          doc.querySelector('#projections-schedule-accordion [aria-label="Early retirement sequence risk scenarios"]')?.textContent || "";
        checks.sorrTableRendered =
          sorrTableText.includes("Early Bear") &&
          sorrTableText.includes("Severe Crash") &&
          sorrTableText.includes("5-Year Stagnation");

        const sorrSel = doc.getElementById("sorr-shock-select");
        sorrSel.value = "severe_crash_3yr";
        sorrSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const coneSorr = doc.getElementById("decum-cone-chart")?.__plotlyCall;
        checks.sorrOverlayRendered =
          doc.querySelector('[data-callout="sorr-shock"]') !== null &&
          Boolean(coneSorr && coneSorr.names.some((n) => n.includes("Severe Crash")));

        // 5. Issue #21: Stage 3 SWR Matrix strictly above collapsed #sepp-accordion
        await setStageView(3);
        const gridHtml = doc.getElementById("dashboard-grid")?.innerHTML || "";
        const swrIdx = gridHtml.indexOf('data-stage-calculator="stage3-swr-matrix"');
        const seppIdx = gridHtml.indexOf('id="sepp-accordion"');
        checks.stage3SwrAboveSepp = swrIdx !== -1 && seppIdx !== -1 && swrIdx < seppIdx;

        const seppAccBefore = doc.getElementById("sepp-accordion");
        checks.stage3SeppCollapsedByDefault = Boolean(
          seppAccBefore && !seppAccBefore.hasAttribute("open") && !seppAccBefore.open
        );

        const seppToggle = doc.getElementById("stage3-enable-sepp-toggle");
        seppToggle.checked = true;
        seppToggle.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const seppAccOpen = doc.getElementById("sepp-accordion");
        checks.stage3SeppOpensOnToggle = Boolean(
          seppAccOpen && seppAccOpen.hasAttribute("open") && seppAccOpen.open
        );

        const seppHostBefore = doc.querySelector('[data-stage-calculator="stage3-sepp-swr"]')?.innerHTML || "";
        const seppRateSel = doc.getElementById("stage3-sepp-rate-select");
        seppRateSel.value = "2pct";
        seppRateSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const seppTableSel = doc.getElementById("stage3-sepp-table-select");
        seppTableSel.value = "uniform_lifetime";
        seppTableSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const seppHostAfter = doc.querySelector('[data-stage-calculator="stage3-sepp-swr"]')?.innerHTML || "";
        checks.stage3SeppMutated = seppHostBefore !== seppHostAfter;
        checks.stage3SwrMatrixRendered =
          doc.querySelector('[data-stage-calculator="stage3-swr-matrix"]') !== null;

        const seppToggleReset = doc.getElementById("stage3-enable-sepp-toggle");
        seppToggleReset.checked = false;
        seppToggleReset.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        // 6. Issue #21 & P0-15: Stage 4 Social Security Claiming Age Table (62-70 driven by global Real/Nominal mode)
        await setStageView(4);
        const ssHostReal = doc.querySelector('[data-stage-calculator="stage4-ss-claiming"]')?.innerHTML || "";
        const s4Mat = win.WC.state.payload?.widgets?.lifecycle_telemetry?.all_stages?.["4"]?.ss_claim_matrix || {};
        const fmtUsd0 = (v) =>
          new Intl.NumberFormat("en-US", {
            style: "currency",
            currency: "USD",
            maximumFractionDigits: 0,
          }).format(Math.round(Number(v || 0)));
        const r62Real = (s4Mat.by_mode?.real || []).find((r) => Number(r.claim_age) === 62);
        checks.stage4SsTableHas62And70 =
          ssHostReal.includes("Age 62") &&
          ssHostReal.includes("Age 70") &&
          ssHostReal.includes("Today's Real $") &&
          doc.getElementById("stage4-ss-cola-select") === null &&
          Boolean(r62Real && ssHostReal.includes(`${fmtUsd0(r62Real.starting_annual_benefit)}/yr`));

        // 7. Issue #21, P1-23 & P1-30: Stage 5 SECURE 2.0 RMD Schedule Table, headline parity, Nominal mode, & CSV export overrides
        await setStageView(5);
        const rmdHostBefore = doc.querySelector('[data-stage-calculator="stage5-rmd-schedule"]')?.innerHTML || "";
        const rmdNoConvBtn = doc.querySelector('[data-rmd-tax-mode="no_conversions"]');
        rmdNoConvBtn.click();
        await doc.flush();
        const rmdHostAfter = doc.querySelector('[data-stage-calculator="stage5-rmd-schedule"]')?.innerHTML || "";
        const firstRmdHeadlineRealMatch = rmdHostAfter.match(/Baseline first RMD:\s*<strong>([^<]+)<\/strong>/);
        const firstRmdRow1RealMatch = rmdHostAfter.match(/<tbody>[\s\S]*?<tr>[\s\S]*?<td class="num-col"><strong>([^<]+)<\/strong><\/td>/);
        checks.stage5RmdTableRendered =
          rmdHostAfter.includes("SECURE 2.0") &&
          doc.getElementById("stage5-rmd-growth-select") === null;
        checks.stage5RmdScenarioMutated = rmdHostBefore !== rmdHostAfter;
        checks.stage5HeadlineMatchesRow1Real = Boolean(
          firstRmdHeadlineRealMatch &&
          firstRmdRow1RealMatch &&
          firstRmdHeadlineRealMatch[1] === firstRmdRow1RealMatch[1]
        );

        // Switch global Settings to Nominal -> verify Stage 4 Nominal cells & Stage 5 Headline vs Row 1 & drop "(Today's $)" on Baseline first RMD
        await goTab(doc, "settings");
        const dollarsSelNom2 = doc.getElementById("prof-dollars-mode");
        dollarsSelNom2.value = "nominal";
        dollarsSelNom2.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        await goTab(doc, "projections");

        await setStageView(4);
        const ssHostNom2 = doc.querySelector('[data-stage-calculator="stage4-ss-claiming"]')?.innerHTML || "";
        const s4MatNom2 = win.WC.state.payload?.widgets?.lifecycle_telemetry?.all_stages?.["4"]?.ss_claim_matrix || {};
        const r62Nom2 = (s4MatNom2.by_mode?.nominal || []).find((r) => Number(r.claim_age) === 62);
        checks.stage4NominalCellMatchesPayload = Boolean(
          r62Nom2 && ssHostNom2.includes(`${fmtUsd0(r62Nom2.starting_annual_benefit)}/yr`)
        );

        await setStageView(5);
        const rmdNoConvBtnNom = doc.querySelector('[data-rmd-tax-mode="no_conversions"]');
        rmdNoConvBtnNom.click();
        await doc.flush();
        const rmdHostNom = doc.querySelector('[data-stage-calculator="stage5-rmd-schedule"]')?.innerHTML || "";
        const firstRmdHeadlineNomMatch = rmdHostNom.match(/Baseline first RMD:\s*<strong>([^<]+)<\/strong>/);
        const firstRmdRow1NomMatch = rmdHostNom.match(/<tbody>[\s\S]*?<tr>[\s\S]*?<td class="num-col"><strong>([^<]+)<\/strong><\/td>/);
        checks.stage5HeadlineMatchesRow1NomAndNoTodaysLabel = Boolean(
          rmdHostNom.includes("Future Nominal $") &&
          !rmdHostNom.includes("Baseline first RMD (Today's $)") &&
          firstRmdHeadlineNomMatch &&
          firstRmdRow1NomMatch &&
          firstRmdHeadlineNomMatch[1] === firstRmdRow1NomMatch[1]
        );

        // P1-30: Set toolbar overrides + click #btn-export-projections-csv in Stage 5 No-Conversion Nominal mode
        const basisSelCsv = doc.getElementById("retirement-basis-select");
        basisSelCsv.value = "sp500_buy_hold";
        basisSelCsv.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const goalSelCsv = doc.getElementById("optimization-goal-select");
        goalSelCsv.value = "self";
        goalSelCsv.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        let capturedCsvUrl = null;
        let capturedCsvFilename = null;
        const origDownloadCsv = win.WC.api.downloadCsv;
        win.WC.api.downloadCsv = async (url, filename) => {
          capturedCsvUrl = url;
          capturedCsvFilename = filename;
          return origDownloadCsv.call(win.WC.api, url, filename);
        };
        const exportCsvBtn = doc.getElementById("btn-export-projections-csv");
        exportCsvBtn.click();
        await doc.flush();
        const csvParams = capturedCsvUrl ? new URLSearchParams(capturedCsvUrl.split("?")[1] || "") : null;
        checks.csvExportForwardsOverridesAndStage5NoConv = Boolean(
          csvParams &&
          csvParams.get("tax_mode") === "no_conversions" &&
          csvParams.get("dollars_mode") === "nominal" &&
          csvParams.get("return_haircut") === "-20% rel" &&
          csvParams.get("retirement_return_basis") === "sp500_buy_hold" &&
          csvParams.get("optimization_goal") === "self" &&
          String(capturedCsvFilename || "").includes("no_conversions_nominal")
        );

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )

    assert res["httpErrors"] == []
    for k, val in res["checks"].items():
        assert val is True, f"Check {k!r} failed: got {val!r}"


def test_stage2_and_stage3_swr_matrices_honor_flexible_spending_and_percentage_floor(
    tmp_db_path: Path,
):
    """
    Verifies Stage 2 (`swr_readiness_matrix`) and Stage 3 (`early_retirement_swr_matrix`)
    precompute paired `fixed_rows` and `dynamic_rows` using `SwrMatrixInput.withdrawal_floor_pct`,
    default `rows` to `user_profile.spending_policy`, and show strictly higher 5.0% SWR survival
    under flexible withdrawals (`swr_adjustment=80`, `withdrawal_floor=70`) than fixed real withdrawals.
    """
    from ebenezer.database import compute_portfolio_buckets, get_user_profile, init_database
    from ebenezer.finance.lifecycle import compute_lifecycle_telemetry

    init_database(db_path=tmp_db_path)
    base_prof = get_user_profile(db_path=tmp_db_path)
    empty_buckets = compute_portfolio_buckets(db_path=tmp_db_path)
    cur_yr = eastern_today().year
    base_buckets = {
        **empty_buckets,
        "liquid_net_worth": 1_500_000.0,
        "trad_bal": 900_000.0,
        "person_1_trad_bal": 900_000.0,
        "person_2_trad_bal": 0.0,
        "roth_bal": 300_000.0,
        "taxable_bal": 250_000.0,
        "taxable_basis_total": 200_000.0,
        "taxable_basis_pct": 80.0,
        "cash_bal": 50_000.0,
        "overall_allocation": {"stock_pct": 70.0, "bond_pct": 25.0, "cash_pct": 5.0},
    }
    cash_flow = {
        "true_normalized_annual_run_rate": 60_000.0,
        "core_annual_spend": 60_000.0,
        "annual_savings": 25_000.0,
        "savings_rate_pct": 25.0,
    }

    # 1. Stage 3 under spending_policy = "dynamic"
    prof_dyn = {
        **base_prof,
        "birth_year": cur_yr - 55,
        "age": 55,
        "retirement_age": 55,
        "plan_end_age": 95,
        "is_retired": True,
        "has_partner": False,
        "filing_status": "single",
        "household_size": 1,
        "state": "CO",
        "state_tax_rate": 4.4,
        "swr_target_pct": 4.0,
        "spending_policy": "dynamic",
        "swr_adjustment": 80.0,
        "change_cap_upper": 5.0,
        "change_cap_lower": 10.0,
        "withdrawal_floor": 70.0,
        "mc_runs": 200,
    }
    lc_s3_dyn = compute_lifecycle_telemetry(
        profile=prof_dyn,
        buckets=base_buckets,
        cash_flow=cash_flow,
        real_return=0.045,
        volatility=0.14,
    )
    er_mat_dyn = lc_s3_dyn["active_stage_telemetry"]["early_retirement_swr_matrix"]
    assert er_mat_dyn["spending_policy"] == "dynamic"
    assert er_mat_dyn["rows"] == er_mat_dyn["dynamic_rows"]
    assert er_mat_dyn["guardrail_params"]["withdrawal_floor_pct"] == 70.0

    fix_5pct = next(r for r in er_mat_dyn["fixed_rows"] if abs(r["swr_pct"] - 5.0) < 0.01)
    dyn_5pct = next(r for r in er_mat_dyn["dynamic_rows"] if abs(r["swr_pct"] - 5.0) < 0.01)
    assert dyn_5pct["survival_by_duration"]["35"] > fix_5pct["survival_by_duration"]["35"]
    assert dyn_5pct["survival_by_duration"]["40"] > fix_5pct["survival_by_duration"]["40"]

    # 2. Stage 2 under spending_policy = "fixed" vs "dynamic"
    prof_s2_fix = {
        **prof_dyn,
        "is_retired": False,
        "age": 52,
        "birth_year": cur_yr - 52,
        "retirement_age": 55,
        "spending_policy": "fixed",
    }
    lc_s2_fix = compute_lifecycle_telemetry(
        profile=prof_s2_fix,
        buckets=base_buckets,
        cash_flow=cash_flow,
        real_return=0.045,
        volatility=0.14,
    )
    s2_mat_fix = lc_s2_fix["accumulation_calculators"]["swr_readiness_matrix"]
    assert s2_mat_fix["spending_policy"] == "fixed"
    assert s2_mat_fix["rows"] == s2_mat_fix["fixed_rows"]

    s2_fix_5pct = next(r for r in s2_mat_fix["fixed_rows"] if abs(r["swr_pct"] - 5.0) < 0.01)
    s2_dyn_5pct = next(r for r in s2_mat_fix["dynamic_rows"] if abs(r["swr_pct"] - 5.0) < 0.01)
    assert s2_dyn_5pct["survival_by_duration"]["40"] > s2_fix_5pct["survival_by_duration"]["40"]

