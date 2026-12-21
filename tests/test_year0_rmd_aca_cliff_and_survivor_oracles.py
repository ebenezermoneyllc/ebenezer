"""
Hermetic Unit & Mathematical Oracle Tests for Sub-batch 2A-4:
  - P0-2: Year-0 YTD personal RMDs ($24,752.48 at Age 80), Beneficiary IRA RMDs ($15,000),
    ACA §36B 400% FPL cliff-aware Roth conversions ($55,000 YTD vs. $63,840 Single cliff),
    and Rule 72(t) SEPP distributions ($24,000 YTD) across register buckets, Bellman DP,
    naive trajectories, stochastic cones, and `ytd_tax_action_tracker`.
  - P0-4 & P1-16: Forward 3:1 (`SCHD`) and reverse 1:2 `stock_split` continuity across
    `compute_actual_portfolio_returns` and `compute_net_worth_history` (leaving unadjusted
    manual/archive prices untouched), plus executable balance clamping on depleted benchmarks.
  - P1-10, P1-11, P1-12, P1-13, P1-15, P2-6, P2-7, P2-8:
    * 22-year spouse age gap (`P1=74, P2=52` and `P1=52, P2=74`) `beneficiary_birth_year_for`.
    * Asymmetric `plan_end_age` surviving-spouse QCD & RMD in `solve_beneficiary_window_4d`.
    * SEPP + older-spouse QCD outflow accounting and single-recapture invariant.
    * 2-person SORR Social Security age-gap claiming & survivor step-down.
    * $0 liquid portfolio funded 100% by SS + pension (100.0% survival + 1..4-yr horizon arrays).
    * Stage 4 fixed Partner-2 SS claiming table (`100.0%` at Age 67), mixed-age `eff_seniors == 1`
      IRMAA preview, nominal Stage 4 configured summary, and Stage 5 after-tax `safe_spending_ceiling`.
    * Negatively amortizing 24% APR credit card `payment_below_interest == True` and
      `payoff_source == "retirement_lump_sum"`.
  - P1-17, P1-18, P2-9, B-Port-5:
    * `simulate_backtest` quick-buy `< N`-day warm-up (`0` false `PENDING_BUY` alerts or duplicate
      `INTEREST` flushes), entry-day open-to-close rally `peak_price`, and `QUICK_BUY -> BUY`
      promotion-bar trailing stop.
    * `ks == 1` guard in `calculate_exit_trigger_floor`.
    * Pre-sale `[-30d, 0)` Roth IRA purchase before full Taxable loss sale in `wash_sale_engine`
      plus `first_clear_date == sale_date + 31d`.
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import pandas as pd
import pytest

from ebenezer.config import (
    STRATEGY_BUY_AND_HOLD,
    STRATEGY_MA,
    ColumnNames,
    DecumulationKeys,
)
from ebenezer.models import ExitReason, StrategyParams, TradeType
from ebenezer.database import (
    compute_net_worth_history,
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_transaction,
    get_db_connection,
    init_database,
    update_user_profile,
)
from ebenezer.finance.actual_returns_engine import compute_actual_portfolio_returns
from ebenezer.finance.decumulation import (
    evaluate_early_retirement_sorr_scenarios,
    simulate_retirement_decumulation,
)
from ebenezer.finance.decumulation_models import (
    BeneficiaryAccountSpec,
    TaxPlanningProfile,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.liability_engine import LiabilityAccountSpec, build_liability_payoff_plan
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.tax_engine import (
    OwnerSeppSchedule,
    adjust_ss_benefit_for_claim_age,
    calculate_beneficiary_rmd_divisor,
    calculate_federal_tax,
    calculate_fpl,
    calculate_sepp_schedule,
    calculate_survivor_ss_benefit,
    evaluate_owner_sepp_step,
    get_irmaa_tier_cost,
    get_rmd_factor,
)
from ebenezer.finance.trade_engine import calculate_exit_trigger_floor, simulate_backtest
from ebenezer.finance.wash_sale_engine import compute_wash_sale_exposure
from ebenezer.market_data import ensure_market_data_seeded
from ebenezer.ticker_metadata import build_post_date_split_adjustments


def _seed_flat_benchmarks(
    db_path: Path,
    start_dt: date,
    end_dt: date,
    spy_px: float = 500.0,
    agg_px: float = 100.0,
) -> List[str]:
    """Seeds weekday `source='eod'` flat benchmark bars across `[start_dt - 45d, end_dt]`."""
    cur = start_dt - timedelta(days=60)
    b_dates: List[str] = []
    rows = []
    while cur <= end_dt:
        if cur.weekday() < 5:
            d_iso = cur.isoformat()
            if cur >= start_dt:
                b_dates.append(d_iso)
            rows.append(("SPY", d_iso, spy_px, spy_px, spy_px, 0.04, "eod"))
            rows.append(("AGG", d_iso, agg_px, agg_px, agg_px, 0.04, "eod"))
        cur += timedelta(days=1)
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices
                (ticker, price_date, open_price, close_price, adj_close, rf_rate, source)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return b_dates


# =============================================================================
# 1. P0-2 — Year-0 YTD RMDs, Inherited RMDs, ACA Roth Conversions & 72(t) SEPP
# =============================================================================


def test_p0_2_year0_ytd_personal_rmd_beneficiary_rmd_aca_roth_conversion_and_sepp_oracles(
    tmp_path: Path,
) -> None:
    cur_yr = eastern_today().year
    K = DecumulationKeys

    # --- A. Age-80 Single retiree with full $24,752.48 YTD RMD already withdrawn ---
    db_rmd = tmp_path / "p02_age80_rmd.db"
    init_database(db_path=db_rmd)
    ensure_market_data_seeded(db_path=db_rmd)
    update_user_profile(
        {
            "person_1_name": "Eleanor",
            "birth_year": cur_yr - 80,
            "is_retired": True,
            "retirement_age": 65,
            "plan_end_age": 90,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "state": "TX",
            "state_tax_rate": 0.0,
            "ss_annual_fra": 0.0,
            "pension_annual": 0.0,
            "prior_2yr_magi": 40_000.0,
            "prior_1yr_magi": 40_000.0,
            "do_conversions": False,
            "mc_runs": 50,
        },
        db_path=db_rmd,
    )
    ira_80 = create_account("Traditional IRA", "traditional", owner="person_1", db_path=db_rmd)
    chk_80 = create_account("Checking", "checking", owner="person_1", db_path=db_rmd)
    create_transaction(
        ira_80["id"],
        f"{cur_yr - 1}-12-15",
        "Prior Year IRA",
        500_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_rmd,
    )
    create_transaction(
        chk_80["id"],
        f"{cur_yr - 1}-12-15",
        "Cash Reserve",
        100_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_rmd,
    )
    full_rmd_80 = round(500_000.0 / get_rmd_factor(80), 2)
    assert full_rmd_80 == pytest.approx(24_752.48, abs=0.01)

    create_transaction(
        ira_80["id"],
        f"{cur_yr}-01-02",
        "Annual RMD Transfer",
        -full_rmd_80,
        tx_type="transfer",
        category="rmd",
        transfer_account_id=chk_80["id"],
        db_path=db_rmd,
    )

    buckets_80 = compute_portfolio_buckets(db_path=db_rmd, as_of_date=f"{cur_yr}-12-31")
    assert buckets_80[K.PERSON_1_RMD_WITHDRAWN_YTD] == pytest.approx(24_752.48, abs=0.01)
    assert buckets_80[K.TRAD_BAL] == pytest.approx(500_000.0 - 24_752.48, abs=0.01)

    cf_80 = compute_register_cash_flow_telemetry(db_path=db_rmd, buckets=buckets_80)
    prof_80 = {
        "person_1_name": "Eleanor",
        "age": 80,
        "birth_year": cur_yr - 80,
        "is_retired": True,
        "retirement_age": 65,
        "plan_end_age": 90,
        "has_partner": False,
        "filing_status": "single",
        "household_size": 1,
        "state": "TX",
        "state_tax_rate": 0.0,
        "ss_annual_fra": 0.0,
        "ss_claim_age": 67,
        "pension_annual": 0.0,
        "aca_benchmark_premium": 0.0,
        "prior_2yr_magi": 40_000.0,
        "prior_1yr_magi": 40_000.0,
        "legacy_tax_rate": 0.22,
        "do_conversions": False,
        "mc_runs": 50,
    }
    dec_80 = simulate_retirement_decumulation(
        profile=prof_80,
        buckets=buckets_80,
        base_annual_spend=20_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=50,
        cash_flow=cf_80,
        db_path=db_rmd,
    )
    yr0_80 = dec_80[K.TRAJECTORY][0]
    naive_yr0_80 = dec_80[K.NAIVE_TRAJECTORY][0]
    # Zero second forced RMD withdrawn from live $475,247.52 IRA in Year 0!
    assert yr0_80[K.FORCED_RMD] == pytest.approx(0.0, abs=0.02)
    assert naive_yr0_80[K.FORCED_RMD] == pytest.approx(0.0, abs=0.02)
    # Yet Year-0 Form 1040 ordinary income & federal tax DO include the $24,752.48 YTD RMD!
    assert yr0_80[K.AGI] >= 24_752.48 - 0.05
    expected_fed_80, _ = calculate_federal_tax(
        ordinary_income=yr0_80[K.AGI] - yr0_80[K.REALIZED_LTCG],
        capital_gains=yr0_80[K.REALIZED_LTCG],
        taxable_interest=0.0,
        filing_status="single",
        num_seniors=1,
        tax_year=cur_yr,
    )
    assert yr0_80[K.FED_TAX] == pytest.approx(expected_fed_80, abs=0.05)
    assert expected_fed_80 > 0.0

    # --- B. Inherited Traditional IRA with $15,000 YTD RMD offset in Year 0 ---
    db_inh = tmp_path / "p02_inherited_rmd.db"
    init_database(db_path=db_inh)
    ensure_market_data_seeded(db_path=db_inh)
    b_div = calculate_beneficiary_rmd_divisor(
        rule="ten_year_annual_rmd",
        tax_year=cur_yr,
        beneficiary_birth_year=cur_yr - 58,
        death_year=cur_yr - 2,
        final_year=cur_yr + 8,
    )
    assert b_div is not None and b_div > 1.0
    prior_inh_bal = round(15_000.0 * b_div, 2)
    inh_acct = create_account(
        "Inherited Parent IRA",
        "traditional",
        owner="person_1",
        is_inherited=True,
        inherited_rule="ten_year_annual_rmd",
        inherited_death_year=cur_yr - 2,
        inherited_final_year=cur_yr + 8,
        db_path=db_inh,
    )
    chk_inh = create_account("Checking", "checking", owner="person_1", db_path=db_inh)
    create_transaction(
        inh_acct["id"],
        f"{cur_yr - 1}-12-10",
        "Opening Inherited IRA",
        prior_inh_bal,
        tx_type="opening_cash",
        category="opening",
        db_path=db_inh,
    )
    create_transaction(
        chk_inh["id"],
        f"{cur_yr - 1}-12-10",
        "Cash Buffer",
        120_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_inh,
    )
    create_transaction(
        inh_acct["id"],
        f"{cur_yr}-01-02",
        "Inherited RMD Taken YTD",
        -15_000.0,
        tx_type="transfer",
        category="rmd",
        transfer_account_id=chk_inh["id"],
        db_path=db_inh,
    )
    buckets_inh = compute_portfolio_buckets(db_path=db_inh, as_of_date=f"{cur_yr}-12-31")
    cf_inh = compute_register_cash_flow_telemetry(db_path=db_inh, buckets=buckets_inh)
    prof_inh = {
        **prof_80,
        "age": 58,
        "birth_year": cur_yr - 58,
        "retirement_age": 58,
        "do_conversions": False,
    }
    dec_inh = simulate_retirement_decumulation(
        profile=prof_inh,
        buckets=buckets_inh,
        base_annual_spend=25_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=50,
        cash_flow=cf_inh,
        db_path=db_inh,
    )
    bf_yr0 = dec_inh[K.TRAJECTORY][0]["beneficiary_flows"][0]
    assert bf_yr0["mandatory_rmd"] == pytest.approx(0.0, abs=0.05)
    assert dec_inh[K.TRAJECTORY][0][K.AGI] >= 15_000.0 - 0.05

    lc_inh = compute_lifecycle_telemetry(
        profile=prof_inh,
        buckets=buckets_inh,
        cash_flow=cf_inh,
        decumulation=dec_inh,
        db_path=db_inh,
    )
    ben_tr = next(
        it for it in lc_inh["ytd_tax_action_tracker"]["items"] if it["action_type"] == "beneficiary_rmd"
    )
    assert ben_tr["mandatory_rmd"] == pytest.approx(15_000.0, abs=0.05)
    assert ben_tr["ytd_amount"] == pytest.approx(15_000.0, abs=0.05)
    assert ben_tr["remaining_amount"] == pytest.approx(bf_yr0["total_draw"], abs=0.05)

    # --- C. Age-60 Single retiree with $55,000 YTD Roth conversion below $63,840 400% FPL cliff ---
    cliff_single = calculate_fpl(1, "CO") * 4.0
    assert cliff_single == pytest.approx(63_840.0, abs=1.0)

    prof_60 = {
        **prof_80,
        "age": 60,
        "birth_year": cur_yr - 60,
        "retirement_age": 60,
        "state": "CO",
        "state_tax_rate": 4.4,
        "aca_benchmark_premium": 14_400.0,
        "do_conversions": True,
    }
    buckets_60: Dict[str, object] = {
        K.TRAD_BAL: 545_000.0,
        K.PERSON_1_TRAD_BAL: 545_000.0,
        K.PERSON_2_TRAD_BAL: 0.0,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 600_000.0,
        K.PRIOR_YEAR_END_PERSON_2_TRAD_BAL: 0.0,
        K.ROTH_BAL: 155_000.0,
        K.TAXABLE_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: 0.0,
        K.CASH_BAL: 250_000.0,
        K.PERSON_1_ROTH_CONVERTED_YTD: 55_000.0,
        K.ROTH_CONVERTED_YTD: 55_000.0,
        "liquid_net_worth": 950_000.0,
        "total_net_worth": 950_000.0,
        K.BUCKET_ALLOCATIONS: {
            K.TAXABLE: {K.STOCK_PCT: 0.0, K.BOND_PCT: 0.0, K.CASH_PCT: 100.0},
        },
    }
    cf_60 = {
        "true_normalized_annual_run_rate": 38_000.0,
        "core_annual_spend": 38_000.0,
        "annual_savings": 0.0,
        "savings_rate_pct": 0.0,
        K.PERSON_1_ROTH_CONVERTED_YTD: 55_000.0,
        "roth_converted_ytd": 55_000.0,
    }
    dec_60 = simulate_retirement_decumulation(
        profile=prof_60,
        buckets=buckets_60,
        base_annual_spend=38_000.0,
        capex_schedule=[],
        real_return=0.055,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=50,
        cash_flow=cf_60,
        db_path=db_rmd,
    )
    yr0_60 = dec_60[K.TRAJECTORY][0]
    # Total Year-0 conversion (YTD $55k + remaining modeled conversion) stays under $63,840 cliff!
    assert yr0_60[K.ACTUAL_CONVERSION] <= (cliff_single - 55_000.0) + 1.0
    assert yr0_60[K.ACA_MAGI] < cliff_single
    assert yr0_60[K.ACA_SUBSIDY] > 0.0
    assert yr0_60[K.AGI] >= 55_000.0 - 0.05

    lc_60 = compute_lifecycle_telemetry(
        profile=prof_60,
        buckets=buckets_60,
        cash_flow=cf_60,
        decumulation=dec_60,
        db_path=db_rmd,
    )
    conv_tr = next(
        it for it in lc_60["ytd_tax_action_tracker"]["items"] if it["action_type"] == "roth_conversion"
    )
    assert conv_tr["ytd_amount"] == pytest.approx(55_000.0, abs=0.05)
    assert conv_tr["remaining_amount"] == pytest.approx(yr0_60[K.ACTUAL_CONVERSION], abs=0.05)
    assert conv_tr["target_amount"] == pytest.approx(
        55_000.0 + yr0_60[K.ACTUAL_CONVERSION], abs=0.05
    )
    assert conv_tr["target_amount"] <= cliff_single + 1.0

    # --- D. Age-52 retiree with $24,000 YTD sepp_distribution not double-drawn or busted ---
    sepp_full_52 = float(
        calculate_sepp_schedule(550_000.0, 52, interest_rate=0.05)["methods"][
            "fixed_amortization"
        ]["annual_distribution"]
    )
    assert sepp_full_52 > 24_000.0
    prof_52 = {
        **prof_80,
        "age": 52,
        "birth_year": cur_yr - 52,
        "retirement_age": 52,
        "enable_sepp": True,
        "do_conversions": False,
    }
    buckets_52: Dict[str, object] = {
        K.TRAD_BAL: 526_000.0,
        K.PERSON_1_TRAD_BAL: 526_000.0,
        K.PERSON_2_TRAD_BAL: 0.0,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 550_000.0,
        K.PRIOR_YEAR_END_PERSON_2_TRAD_BAL: 0.0,
        K.ROTH_BAL: 50_000.0,
        K.TAXABLE_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: 0.0,
        K.CASH_BAL: 200_000.0,
        K.PERSON_1_SEPP_WITHDRAWN_YTD: 24_000.0,
        K.SEPP_WITHDRAWN_YTD: 24_000.0,
        "liquid_net_worth": 776_000.0,
        "total_net_worth": 776_000.0,
    }
    cf_52 = {
        "true_normalized_annual_run_rate": 32_000.0,
        "core_annual_spend": 32_000.0,
        "annual_savings": 0.0,
        "savings_rate_pct": 0.0,
        K.PERSON_1_SEPP_WITHDRAWN_YTD: 24_000.0,
        "sepp_withdrawn_ytd": 24_000.0,
    }
    dec_52 = simulate_retirement_decumulation(
        profile=prof_52,
        buckets=buckets_52,
        base_annual_spend=32_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.10,
        enable_roth_conversions=False,
        mc_runs=50,
        cash_flow=cf_52,
        db_path=db_rmd,
    )
    yr0_52 = dec_52[K.TRAJECTORY][0]
    # Remaining Year-0 SEPP draw from live $526k IRA is (sepp_full_52 - $24,000), with $0 penalty!
    assert yr0_52[K.PENALTY] == pytest.approx(0.0, abs=0.05)
    assert yr0_52[K.W_TRAD] == pytest.approx(sepp_full_52 - 24_000.0, abs=5.0)
    assert yr0_52[K.AGI] >= sepp_full_52 - 5.0


# =============================================================================
# 2. P0-4 & P1-16 — Stock-Split EOD Continuity & Benchmark Depletion Clamping
# =============================================================================


def test_p0_4_and_p1_16_stock_split_eod_continuity_and_benchmark_depletion_clamping(
    tmp_path: Path,
) -> None:
    end_dt = eastern_today() - timedelta(days=5)
    while end_dt.weekday() >= 5:
        end_dt -= timedelta(days=1)
    start_dt = end_dt - timedelta(days=90)
    while start_dt.weekday() >= 5:
        start_dt -= timedelta(days=1)
    split_dt = start_dt + timedelta(days=45)
    while split_dt.weekday() >= 5:
        split_dt += timedelta(days=1)

    # --- 1. Forward 3:1 SCHD split: 100 sh @ $76.21 -> 3:1 split -> 300 sh @ $27.72 = $8,316.00 ---
    db_fwd = tmp_path / "p04_schd_fwd.db"
    init_database(db_path=db_fwd)
    b_dates = _seed_flat_benchmarks(db_fwd, start_dt, end_dt)
    schd_rows = []
    for d_iso in b_dates:
        if d_iso < split_dt.isoformat():
            # Yahoo backward split-adjusted close: $76.21 / 3 = $25.403333 on start, drifting smoothly
            unsplit_px = 76.21 if d_iso == b_dates[0] else 78.00
            c_px = round(unsplit_px / 3.0, 6)
        else:
            c_px = 27.72 if d_iso == b_dates[-1] else 26.50
        schd_rows.append(("SCHD", d_iso, c_px, c_px, c_px, 0.04, "eod"))
    with get_db_connection(db_path=db_fwd, write=True) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices
                (ticker, price_date, open_price, close_price, adj_close, rf_rate, source)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            schd_rows,
        )

    acct_f = create_account("Taxable SCHD", "taxable", owner="person_1", db_path=db_fwd)
    create_transaction(
        acct_f["id"],
        b_dates[0],
        "Deposit",
        7_621.00,
        tx_type="opening_cash",
        category="opening",
        db_path=db_fwd,
    )
    create_transaction(
        acct_f["id"],
        b_dates[0],
        "Buy 100 SCHD",
        -7_621.00,
        tx_type="buy",
        category="investment",
        ticker="SCHD",
        shares_delta=100.0,
        price_per_share=76.21,
        db_path=db_fwd,
    )
    create_transaction(
        acct_f["id"],
        split_dt.isoformat(),
        "SCHD 3:1 Stock Split",
        0.0,
        tx_type="stock_split",
        category="investment",
        ticker="SCHD",
        shares_delta=200.0,
        db_path=db_fwd,
    )

    ret_f = compute_actual_portfolio_returns(db_path=db_fwd, as_of_date=b_dates[-1])
    port_m_f = ret_f["all_accounts"]["windows"]["max"]["comparison"][0]
    assert port_m_f["starting_value"] == pytest.approx(7_621.00, abs=0.02)
    assert port_m_f["ending_value"] == pytest.approx(8_316.00, abs=0.02)
    assert port_m_f["dollar_gain"] == pytest.approx(695.00, abs=0.02)
    assert port_m_f["twr_pct"] == pytest.approx(9.12, abs=0.02)
    assert port_m_f["max_drawdown_pct"] > -5.0

    nw_f = compute_net_worth_history(db_path=db_fwd)
    # Pre-split points must reflect ~$7,621..$7,800 (zero -66.7% phantom drop to $2,540!)
    assert nw_f["total_net_worth"][0] == pytest.approx(7_621.00, abs=0.05)
    assert min(nw_f["total_net_worth"]) >= 7_620.00

    # --- 2. Reverse 1:2 split (`RSPLT`: 100 sh @ $5.00 -> 50 sh @ $11.00 = $550.00, +$50 / +10%) ---
    db_rev = tmp_path / "p04_reverse_split.db"
    init_database(db_path=db_rev)
    _seed_flat_benchmarks(db_rev, start_dt, end_dt)
    rev_rows = [
        (
            "RSPLT",
            d_iso,
            10.0 if d_iso < split_dt.isoformat() else 11.0,
            10.0 if d_iso < split_dt.isoformat() else 11.0,
            10.0 if d_iso < split_dt.isoformat() else 11.0,
            0.04,
            "eod",
        )
        for d_iso in b_dates
    ]
    with get_db_connection(db_path=db_rev, write=True) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices
                (ticker, price_date, open_price, close_price, adj_close, rf_rate, source)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rev_rows,
        )
    acct_r = create_account("Taxable Reverse", "taxable", owner="person_1", db_path=db_rev)
    create_transaction(
        acct_r["id"],
        b_dates[0],
        "Deposit",
        500.00,
        tx_type="opening_cash",
        category="opening",
        db_path=db_rev,
    )
    create_transaction(
        acct_r["id"],
        b_dates[0],
        "Buy 100 RSPLT",
        -500.00,
        tx_type="buy",
        category="investment",
        ticker="RSPLT",
        shares_delta=100.0,
        price_per_share=5.00,
        db_path=db_rev,
    )
    create_transaction(
        acct_r["id"],
        split_dt.isoformat(),
        "RSPLT 1:2 Reverse Split",
        0.0,
        tx_type="stock_split",
        category="investment",
        ticker="RSPLT",
        shares_delta=-50.0,
        db_path=db_rev,
    )
    ret_r = compute_actual_portfolio_returns(db_path=db_rev, as_of_date=b_dates[-1])
    port_m_r = ret_r["all_accounts"]["windows"]["max"]["comparison"][0]
    assert port_m_r["starting_value"] == pytest.approx(500.00, abs=0.02)
    assert port_m_r["ending_value"] == pytest.approx(550.00, abs=0.02)
    assert port_m_r["dollar_gain"] == pytest.approx(50.00, abs=0.02)
    assert port_m_r["twr_pct"] == pytest.approx(10.00, abs=0.02)
    nw_r = compute_net_worth_history(db_path=db_rev)
    assert nw_r["total_net_worth"][0] == pytest.approx(500.00, abs=0.05)

    # Verify unadjusted manual/archive prices ($76.21 pre-split -> $27.72 post-split) stay untouched
    unadj_map = build_post_date_split_adjustments(
        [
            {
                "account_id": 1,
                "p_date": b_dates[0],
                "tx_type": "buy",
                "ticker": "CITFD",
                "shares_delta": 100.0,
                "price_per_share": 76.21,
                "amount": -7_621.0,
            },
            {
                "account_id": 1,
                "p_date": split_dt.isoformat(),
                "tx_type": "stock_split",
                "ticker": "CITFD",
                "shares_delta": 200.0,
                "price_per_share": 0.0,
                "amount": 0.0,
            },
        ],
        {"CITFD": [b_dates[0], split_dt.isoformat(), b_dates[-1]]},
        {"CITFD": [76.21, 26.00, 27.72]},
    )
    assert unadj_map == {}

    # --- 3. P1-16: Flat 0.0% SPY benchmark clamping when actual portfolio profits are withdrawn ---
    db_clamp = tmp_path / "p1_16_bench_clamp.db"
    init_database(db_path=db_clamp)
    _seed_flat_benchmarks(db_clamp, start_dt, end_dt, spy_px=500.0, agg_px=100.0)
    mid_idx = len(b_dates) // 2
    win_rows = [
        (
            "WINR",
            d_iso,
            100.0 if idx < mid_idx else 200.0,
            100.0 if idx < mid_idx else 200.0,
            100.0 if idx < mid_idx else 200.0,
            0.04,
            "eod",
        )
        for idx, d_iso in enumerate(b_dates)
    ]
    with get_db_connection(db_path=db_clamp, write=True) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices
                (ticker, price_date, open_price, close_price, adj_close, rf_rate, source)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            win_rows,
        )
    acct_c = create_account("Winner Brokerage", "taxable", owner="person_1", db_path=db_clamp)
    create_transaction(
        acct_c["id"],
        b_dates[0],
        "Initial Deposit",
        10_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_clamp,
    )
    create_transaction(
        acct_c["id"],
        b_dates[0],
        "Buy 100 WINR",
        -10_000.0,
        tx_type="buy",
        category="investment",
        ticker="WINR",
        shares_delta=100.0,
        price_per_share=100.0,
        db_path=db_clamp,
    )
    # Sell 75 shares @ $200 = $15,000 and withdraw -$15,000 (exceeding flat SPY's $10,000 balance!)
    create_transaction(
        acct_c["id"],
        b_dates[mid_idx + 1],
        "Sell 75 WINR",
        15_000.0,
        tx_type="sell",
        category="investment",
        ticker="WINR",
        shares_delta=-75.0,
        price_per_share=200.0,
        db_path=db_clamp,
    )
    create_transaction(
        acct_c["id"],
        b_dates[mid_idx + 1],
        "Withdraw Profits",
        -15_000.0,
        tx_type="cash_out",
        category="transfer_out",
        db_path=db_clamp,
    )
    ret_c = compute_actual_portfolio_returns(db_path=db_clamp, as_of_date=b_dates[-1])
    comp_c = ret_c["all_accounts"]["windows"]["max"]["comparison"]
    port_c, spy_c, c60_c = comp_c[0], comp_c[1], comp_c[2]
    assert port_c["dollar_gain"] == pytest.approx(10_000.0, abs=0.02)
    for b_m in (spy_c, c60_c):
        assert b_m["starting_value"] == pytest.approx(10_000.0, abs=0.02)
        assert b_m["net_contributions"] == pytest.approx(-10_000.0, abs=0.02)
        assert b_m["ending_value"] == pytest.approx(0.0, abs=0.02)
        assert b_m["dollar_gain"] == pytest.approx(0.0, abs=0.02)
        assert b_m["ending_value"] == pytest.approx(
            b_m["starting_value"] + b_m["net_contributions"] + b_m["dollar_gain"], abs=0.02
        )
        assert b_m["twr_pct"] == pytest.approx(0.0, abs=0.02)
        assert b_m["xirr_pct"] == pytest.approx(0.0, abs=0.02)


# =============================================================================
# 3. P1-10, P1-11, P2-6 — Beneficiary Birth Year, Survivor 4D QCD/RMD & SEPP
# =============================================================================


def test_p1_10_p1_11_p2_6_beneficiary_birth_year_survivor_4d_qcd_and_sepp_single_recapture() -> None:
    cur_yr = eastern_today().year

    # --- P2-6: 22-year spouse age gap both ways (`P1=74, P2=52` and `P1=52, P2=74`) ---
    prof_p1_older = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        state="CO",
        household_size=2,
        spouse_age_diff=-22,
        birth_year=cur_yr - 74,
        spouse_birth_year=cur_yr - 52,
        primary_is_person_2=False,
    )
    assert prof_p1_older.beneficiary_birth_year_for("person_1") == cur_yr - 74
    assert prof_p1_older.beneficiary_birth_year_for("person_2") == cur_yr - 52

    prof_p2_older = TaxPlanningProfile(
        filing_status="married_filing_jointly",
        state="CO",
        household_size=2,
        spouse_age_diff=-22,
        birth_year=cur_yr - 74,
        spouse_birth_year=cur_yr - 52,
        primary_is_person_2=True,
    )
    # When P2 is older (primary_is_person_2=True), self.birth_year holds P2 (74) and spouse_birth_year holds P1 (52)
    assert prof_p2_older.beneficiary_birth_year_for("person_2") == cur_yr - 74
    assert prof_p2_older.beneficiary_birth_year_for("person_1") == cur_yr - 52

    # --- P1-10: Asymmetric plan_end_age surviving spouse QCD & RMD inside 4D Beneficiary window ---
    ben_spec = BeneficiaryAccountSpec(
        account_id=101,
        name="Inherited IRA",
        owner="person_2",
        tax_type="traditional",
        rule="ten_year_no_annual",
        death_year=cur_yr - 6,
        final_year=cur_yr + 4,
        prior_year_end_bal=80_000.0,
        beneficiary_birth_year=cur_yr - 75,
    )
    # P1=76, P2=75 at Year 0; P1 dies at primary_end_age=76, so at Year 1 (index 1) P2 (age 76) is sole survivor!
    opt_4d_rows = run_tube_solve_withdrawal(
        trad_bal=300_000.0,
        roth_bal=50_000.0,
        cash_bal=100_000.0,
        target_spend=40_000.0,
        retirement_age=76,
        final_age=84,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        spouse_age_diff=-1,
        younger_spouse_trad_share=0.50,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        market_premium=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - 76,
        spouse_birth_year=cur_yr - 75,
        primary_end_age=76,
        spouse_end_age=84,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((101, 80_000.0),),
        initial_ben_rmd_bases=((101, 80_000.0),),
        age_qcd_schedule={76: (0.0, 0.0), 77: (0.0, 10_000.0)},
        do_conversions=False,
    )
    naive_4d_rows = simulate_naive_bridge_withdrawal(
        trad_bal=300_000.0,
        roth_bal=50_000.0,
        cash_bal=100_000.0,
        target_spend=40_000.0,
        retirement_age=76,
        final_age=84,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        spouse_age_diff=-1,
        younger_spouse_trad_share=0.50,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        market_premium=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - 76,
        spouse_birth_year=cur_yr - 75,
        primary_end_age=76,
        spouse_end_age=84,
        beneficiary_specs=(ben_spec,),
        initial_ben_balances=((101, 80_000.0),),
        initial_ben_rmd_bases=((101, 80_000.0),),
        age_qcd_schedule={76: (0.0, 0.0), 77: (0.0, 10_000.0)},
    )
    # At index 1 (survivor P2 age 76), planned_qcd_2 ($10,000) is credited to surviving P2 and offsets P2's RMD!
    assert opt_4d_rows[1].qcd_distribution == pytest.approx(10_000.0, abs=1.0)
    assert opt_4d_rows[1].personal_forced_rmd == pytest.approx(
        naive_4d_rows[1].personal_forced_rmd, abs=10.0
    )

    # --- P1-11: SEPP single-recapture invariant & QCD outflow inclusion ---
    sched_0 = OwnerSeppSchedule(
        start_age=52,
        annual_amount=20_000.0,
        prior_exempt_total=40_000.0,
        busted=False,
    )
    # Year 1: withdraw $35,000 (> $20,000 SEPP) -> busts schedule & charges 10% recapture on $40k + 10% on $35k = $7,500
    pen_y1, s1 = evaluate_owner_sepp_step(
        schedule=sched_0,
        owner_age=54,
        owner_voluntary_trad_draw=35_000.0,
        owner_avail_after_rmd=400_000.0,
    )
    assert s1 is not None and s1.busted is True
    assert pen_y1 == pytest.approx(4_000.0 + 3_500.0, abs=0.01)

    # Year 2 & Year 3 (already busted!): $0 withdrawal -> $0 penalty (recapture NEVER charged a second time!)
    pen_y2, s2 = evaluate_owner_sepp_step(
        schedule=s1,
        owner_age=55,
        owner_voluntary_trad_draw=0.0,
        owner_avail_after_rmd=365_000.0,
    )
    assert pen_y2 == pytest.approx(0.0, abs=0.01)
    assert s2 is not None and s2.busted is True
    # Even if $5,000 is drawn in Year 3 after bust, ONLY 10% on $5,000 ($500) is charged — zero second $4,000 recapture!
    pen_y3, _ = evaluate_owner_sepp_step(
        schedule=s2,
        owner_age=56,
        owner_voluntary_trad_draw=5_000.0,
        owner_avail_after_rmd=365_000.0,
    )
    assert pen_y3 == pytest.approx(500.0, abs=0.01)

    # Verify QCD outflow counts toward acct_outflow in evaluate_owner_sepp_step & advance_owner_sepp_schedules
    sched_intact = OwnerSeppSchedule(start_age=55, annual_amount=20_000.0)
    pen_qcd, s_qcd_bust = evaluate_owner_sepp_step(
        schedule=sched_intact,
        owner_age=56,
        owner_voluntary_trad_draw=20_000.0,
        owner_avail_after_rmd=400_000.0,
        owner_qcd_outflow=5_000.0,
    )
    assert s_qcd_bust is not None and s_qcd_bust.busted is True
    assert pen_qcd > 0.0


# =============================================================================
# 4. P1-12, P1-13, P2-6 — 2-Person SORR SS Survivor & $0-Wealth Pension Retiree
# =============================================================================


def test_p1_12_p1_13_p2_6_sorr_two_person_ss_survivor_and_zero_wealth_pension_retiree() -> None:
    cur_yr = eastern_today().year
    K = DecumulationKeys

    # --- P1-12: 2-person SORR SS age-gap & survivor step-down ---
    # P1 age 62 claims $20,000/yr at 62 and dies at 65; P2 age 60 claims $36,000/yr at 67 and lives to 85.
    sorr_2p = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=500_000.0,
        annual_spend=45_000.0,
        retirement_age=62,
        start_year=cur_yr,
        horizon_years=15,
        real_return=0.0,
        volatility=0.0,
        ss_benefit=20_000.0,
        ss_start_age=62,
        spouse_ss_benefit=36_000.0,
        spouse_ss_start_age=67,
        spouse_age_diff=-2,
        plan_end_age=65,
        spouse_plan_end_age=85,
        mc_runs=20,
    )
    # Compare against flat over-credited $56k from Year 0: 2-person gated + survivor path must have lower terminal wealth
    sorr_over = evaluate_early_retirement_sorr_scenarios(
        initial_wealth=500_000.0,
        annual_spend=45_000.0,
        retirement_age=62,
        start_year=cur_yr,
        horizon_years=15,
        real_return=0.0,
        volatility=0.0,
        ss_benefit=56_000.0,
        ss_start_age=62,
        mc_runs=20,
    )
    base_2p = next(s for s in sorr_2p["scenarios"] if s["id"] == "none")
    base_over = next(s for s in sorr_over["scenarios"] if s["id"] == "none")
    # Years 0..3 (P1=62..65, P2=60..63): only P1's $20k SS is active -> draw $25k/yr x 4 = $100k -> bal = $400k at t=4!
    assert base_2p["p50"][4] == pytest.approx(400_000.0, abs=1.0)
    # Year 4 (P1 dead, P2=64 < 67 claim age): survivor benefit evaluated via calculate_survivor_ss_benefit
    surv_64 = calculate_survivor_ss_benefit(
        survivor_own_benefit=36_000.0,
        survivor_age=64,
        survivor_claim_age=67,
        deceased_benefit=20_000.0,
        widow_start_age=64,
    )
    assert base_2p["p50"][5] == pytest.approx(400_000.0 - max(0.0, 45_000.0 - surv_64), abs=1.0)
    assert base_2p["median_terminal_wealth"] < base_over["median_terminal_wealth"]

    # --- P1-12 + P1-13 + P2-6: $0 liquid portfolio funded 100% by SS + COLA pension ---
    for plan_end in (71, 88):  # Tests both 3-yr (< 5-yr!) horizon and 20-yr horizon!
        prof_zero = {
            K.PERSON_1_NAME: "Jordan",
            K.AGE: 68,
            K.BIRTH_YEAR: cur_yr - 68,
            K.RETIREMENT_AGE: 65,
            K.PLAN_END_AGE: plan_end,
            K.IS_RETIRED: True,
            K.HAS_PARTNER: False,
            K.FILING_STATUS: "single",
            K.HOUSEHOLD_SIZE: 1,
            K.STATE: "TX",
            K.STATE_TAX_RATE: 0.0,
            K.SS_ANNUAL_FRA: 36_000.0,
            K.SS_CLAIM_AGE: 67,
            K.PENSION_ANNUAL: 30_000.0,
            K.PENSION_START_AGE: 65,
            K.PENSION_END_AGE: 95,
            K.PENSION_HAS_COLA: True,
            K.ACA_BENCHMARK_PREMIUM: 0.0,
            K.PRIOR_2YR_MAGI: 50_000.0,
            K.PRIOR_1YR_MAGI: 50_000.0,
            K.LEGACY_TAX_RATE: 0.22,
            K.INFLATION_RATE: 0.025,
            K.SPENDING_POLICY: "fixed",
            K.RETIREMENT_SPEND_MODE: "planned_budget",
            K.PLANNED_RETIREMENT_SPEND: 42_000.0,
        }
        buckets_zero = {
            K.TRAD_BAL: 0.0,
            K.PERSON_1_TRAD_BAL: 0.0,
            K.PERSON_2_TRAD_BAL: 0.0,
            K.ROTH_BAL: 0.0,
            K.TAXABLE_BAL: 0.0,
            K.TAXABLE_BASIS_TOTAL: 0.0,
            K.CASH_BAL: 0.0,
        }
        dec_zero = simulate_retirement_decumulation(
            profile=prof_zero,
            buckets=buckets_zero,
            base_annual_spend=42_000.0,
            capex_schedule=[],
            real_return=0.05,
            volatility=0.10,
            enable_roth_conversions=True,
            mc_runs=30,
        )
        cone_z = dec_zero[K.RETIREMENT_WEALTH_CONE]
        n_ret_expected = plan_end - 68 + 1
        assert len(cone_z["years"]) == n_ret_expected + 1
        assert len(cone_z["spending_years"]) == n_ret_expected
        assert cone_z["survival_rate_pct"] == pytest.approx(100.0, abs=0.1)
        assert cone_z["median_terminal_wealth"] > 0.0
        for s_scen in dec_zero["sorr_scenarios"]["scenarios"]:
            assert s_scen["survival_rate_pct"] == pytest.approx(100.0, abs=0.1)

    # Verify P2-6 naive domination check on a 3-year (< 5-year) horizon
    opt_3y = run_tube_solve_withdrawal(
        trad_bal=300_000.0,
        roth_bal=50_000.0,
        cash_bal=50_000.0,
        target_spend=45_000.0,
        retirement_age=82,
        final_age=85,
        real_return=0.04,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - 82,
        do_conversions=True,
    )
    naive_3y = simulate_naive_bridge_withdrawal(
        trad_bal=300_000.0,
        roth_bal=50_000.0,
        cash_bal=50_000.0,
        target_spend=45_000.0,
        retirement_age=82,
        final_age=85,
        real_return=0.04,
        ss_benefit=24_000.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - 82,
    )
    assert len(opt_3y) == 3
    assert sum(r.shortfall for r in opt_3y) <= sum(r.shortfall for r in naive_3y) + 1.0


# =============================================================================
# 5. P1-15, P2-7, P2-8 — Stage 4 SS/IRMAA, Stage 5 Ceiling & Credit Card Debt
# =============================================================================


def test_p1_15_p2_7_p2_8_stage4_ss_irmaa_stage5_ceiling_and_cc_negative_amortization() -> None:
    cur_yr = eastern_today().year
    K = DecumulationKeys

    # --- P1-15 & P2-7: Mixed-age pre-65 MFJ couple (P1=60, P2=52 -> at P1=65, P2=57 < 65 -> eff_seniors == 1) ---
    prof_mix = {
        K.PERSON_1_NAME: "Alex",
        K.PERSON_2_NAME: "Taylor",
        K.AGE: 60,
        K.BIRTH_YEAR: cur_yr - 60,
        K.RETIREMENT_AGE: 60,
        K.PLAN_END_AGE: 92,
        K.IS_RETIRED: True,
        K.HAS_PARTNER: True,
        K.SPOUSE_AGE: 52,
        K.SPOUSE_BIRTH_YEAR: cur_yr - 52,
        K.SPOUSE_RETIREMENT_AGE: 60,
        K.SPOUSE_IS_RETIRED: False,
        K.FILING_STATUS: "married_filing_jointly",
        K.HOUSEHOLD_SIZE: 2,
        K.STATE: "CO",
        K.STATE_TAX_RATE: 4.4,
        K.SS_ANNUAL_FRA: 36_000.0,
        K.SS_CLAIM_AGE: 68,
        K.SPOUSE_SS_ANNUAL_FRA: 24_000.0,
        K.SPOUSE_SS_CLAIM_AGE: 62,
        K.PENSION_ANNUAL: 0.0,
        K.SPOUSE_PENSION_ANNUAL: 0.0,
        K.ACA_BENCHMARK_PREMIUM: 16_000.0,
        K.PRIOR_2YR_MAGI: 260_000.0,  # Above $212k MFJ Tier-1 IRMAA threshold!
        K.PRIOR_1YR_MAGI: 260_000.0,
        K.LEGACY_TAX_RATE: 0.24,
        K.INFLATION_RATE: 0.03,
        K.SPENDING_POLICY: "fixed",
    }
    buckets_mix = {
        K.TRAD_BAL: 600_000.0,
        K.PERSON_1_TRAD_BAL: 400_000.0,
        K.PERSON_2_TRAD_BAL: 200_000.0,
        K.ROTH_BAL: 200_000.0,
        K.TAXABLE_BAL: 200_000.0,
        K.TAXABLE_BASIS_TOTAL: 200_000.0,
        K.CASH_BAL: 50_000.0,
        "liquid_net_worth": 1_050_000.0,
        "total_net_worth": 1_050_000.0,
    }
    lc_mix = compute_lifecycle_telemetry(
        profile=prof_mix,
        buckets=buckets_mix,
        cash_flow={
            "true_normalized_annual_run_rate": 60_000.0,
            "core_annual_spend": 60_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.11,
    )
    s4_mix = lc_mix["all_stages"]["4"]
    expected_1_senior_irmaa, _ = get_irmaa_tier_cost(260_000.0, "married_filing_jointly", 1)
    expected_2_senior_irmaa, _ = get_irmaa_tier_cost(260_000.0, "married_filing_jointly", 2)
    assert expected_1_senior_irmaa > 0.0
    assert s4_mix["annual_irmaa_surcharge"] == pytest.approx(expected_1_senior_irmaa, abs=0.05)
    assert s4_mix["annual_irmaa_surcharge"] < expected_2_senior_irmaa

    ss_mat_mix = s4_mix["ss_claim_matrix"]
    sp_fixed_62 = adjust_ss_benefit_for_claim_age(24_000.0 / 12.0, 62) * 12.0
    for c_age in (62, 67, 70):
        r_row = next(r for r in ss_mat_mix["by_mode"]["real"] if r["claim_age"] == c_age)
        p1_own = adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, c_age) * 12.0
        # Partner 2 PIA ($24k) > 0.5 * P1 PIA ($18k), so top-up == $0 and Partner 2 is held constant at 62!
        assert r_row["starting_annual_benefit"] == pytest.approx(p1_own + sp_fixed_62, abs=0.05)
        if c_age == 67:
            assert r_row["pct_of_fra"] == pytest.approx(100.0, abs=0.05)

    # Configured ages (P1=68, P2=62) in Real vs Nominal (3%/yr for 68 - 60 = 8 yrs)
    expected_cfg_real = adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, 68) * 12.0 + sp_fixed_62
    assert ss_mat_mix["summary_by_mode"]["real"]["combined_annual_at_configured_ages"] == pytest.approx(
        expected_cfg_real, abs=0.05
    )
    assert ss_mat_mix["summary_by_mode"]["nominal"]["combined_annual_at_configured_ages"] == pytest.approx(
        expected_cfg_real * (1.03**8), abs=0.10
    )

    # --- P2-7: Stage 5 `safe_spending_ceiling` (Age 80, $500k Trad + $500k Roth, CO 4.4% state tax, 4% SWR) ---
    prof_s5 = {
        **prof_mix,
        K.HAS_PARTNER: False,
        K.FILING_STATUS: "single",
        K.HOUSEHOLD_SIZE: 1,
        K.AGE: 80,
        K.BIRTH_YEAR: cur_yr - 80,
        K.SS_ANNUAL_FRA: 24_000.0,
        K.SS_CLAIM_AGE: 67,
        "swr_target_pct": 4.0,
    }
    buckets_s5 = {
        K.TRAD_BAL: 500_000.0,
        K.PERSON_1_TRAD_BAL: 500_000.0,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 500_000.0,
        K.ROTH_BAL: 500_000.0,
        K.TAXABLE_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: 0.0,
        K.CASH_BAL: 0.0,
        "liquid_net_worth": 1_000_000.0,
        "total_net_worth": 1_000_000.0,
    }
    lc_s5 = compute_lifecycle_telemetry(
        profile=prof_s5,
        buckets=buckets_s5,
        cash_flow={
            "true_normalized_annual_run_rate": 40_000.0,
            "core_annual_spend": 40_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.10,
    )
    ceiling_s5 = lc_s5["all_stages"]["5"]["safe_spending_ceiling"]
    gross_rmd_80 = 500_000.0 / get_rmd_factor(80)
    roth_swr_draw = 500_000.0 * 0.04
    # Must deduct tax on Traditional RMD and apply 4.0% SWR (NOT 1/20.2 = 4.95%!) to Roth!
    assert ceiling_s5 < gross_rmd_80 + roth_swr_draw
    assert ceiling_s5 < 1_000_000.0 / get_rmd_factor(80) - 4_500.0
    assert ceiling_s5 > roth_swr_draw + gross_rmd_80 * 0.70

    # --- RAAP Pass 1: Stage 5 `safe_spending_ceiling` with Inherited Traditional IRA ($400k) + Personal Trad ($500k) + Roth ($300k)
    #     must NOT double-count `beneficiary_trad_bal` or wipe out the $12,000/yr (4% * $300k) Roth SWR component! ---
    buckets_s5_inh_real = {
        K.TRAD_BAL: 900_000.0,  # Personal $500k + Inherited $400k (matches compute_portfolio_buckets!)
        K.BENEFICIARY_TRAD_BAL: 400_000.0,
        K.PERSON_1_TRAD_BAL: 500_000.0,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 500_000.0,
        K.ROTH_BAL: 300_000.0,
        K.TAXABLE_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: 0.0,
        K.CASH_BAL: 0.0,
        "liquid_net_worth": 1_200_000.0,
        "total_net_worth": 1_200_000.0,
        K.BENEFICIARY_ACCOUNTS: [
            {
                "account_id": 91,
                "name": "Inherited Trad IRA",
                "owner": "person_1",
                "tax_type": "traditional",
                "inherited_rule": "ten_year_annual_rmd",
                "inherited_death_year": cur_yr - 2,
                "inherited_final_year": cur_yr + 8,
                "balance": 400_000.0,
                "prior_year_end_bal": 400_000.0,
                "ytd_rmd_withdrawn": 0.0,
                "ytd_qcd_distributed": 0.0,
            }
        ],
    }
    buckets_s5_no_roth = {
        **buckets_s5_inh_real,
        K.ROTH_BAL: 0.0,
        "liquid_net_worth": 900_000.0,
        "total_net_worth": 900_000.0,
    }
    lc_s5_inh = compute_lifecycle_telemetry(
        profile=prof_s5,
        buckets=buckets_s5_inh_real,
        cash_flow={
            "true_normalized_annual_run_rate": 40_000.0,
            "core_annual_spend": 40_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.10,
    )
    lc_s5_no_roth = compute_lifecycle_telemetry(
        profile=prof_s5,
        buckets=buckets_s5_no_roth,
        cash_flow={
            "true_normalized_annual_run_rate": 40_000.0,
            "core_annual_spend": 40_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.10,
    )
    # Adding $300k Roth at 4% SWR adds EXACTLY +$12,000.00/yr tax-free to Stage 5 safe_spending_ceiling!
    assert (
        lc_s5_inh["all_stages"]["5"]["safe_spending_ceiling"]
        - lc_s5_no_roth["all_stages"]["5"]["safe_spending_ceiling"]
    ) == pytest.approx(300_000.0 * 0.04, abs=0.05)

    # --- RAAP Pass 2: Retired age-52 single household with $0 personal Trad IRA + $300k Inherited Trad IRA
    #     must NOT treat the Inherited IRA as eligible for Rule 72(t) SEPP or Roth conversion! ---
    prof_s3_inh_only = {
        **prof_s5,
        K.AGE: 52,
        K.BIRTH_YEAR: cur_yr - 52,
        K.RETIREMENT_AGE: 52,
        K.IS_RETIRED: True,
    }
    buckets_s3_inh_only = {
        K.TRAD_BAL: 300_000.0,
        K.BENEFICIARY_TRAD_BAL: 300_000.0,
        K.PERSON_1_TRAD_BAL: 0.0,
        K.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: 0.0,
        K.ROTH_BAL: 0.0,
        K.TAXABLE_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: 0.0,
        K.CASH_BAL: 50_000.0,
        "liquid_net_worth": 350_000.0,
        "total_net_worth": 350_000.0,
        K.BENEFICIARY_ACCOUNTS: [
            {
                "account_id": 92,
                "name": "Inherited Parent Trad IRA",
                "owner": "person_1",
                "tax_type": "traditional",
                "inherited_rule": "ten_year_annual_rmd",
                "inherited_death_year": cur_yr - 2,
                "inherited_final_year": cur_yr + 8,
                "balance": 300_000.0,
                "prior_year_end_bal": 300_000.0,
                "ytd_rmd_withdrawn": 0.0,
                "ytd_qcd_distributed": 0.0,
            }
        ],
    }
    lc_s3_inh_only = compute_lifecycle_telemetry(
        profile=prof_s3_inh_only,
        buckets=buckets_s3_inh_only,
        cash_flow={
            "true_normalized_annual_run_rate": 24_000.0,
            "core_annual_spend": 24_000.0,
            "annual_savings": 0.0,
            "savings_rate_pct": 0.0,
        },
        real_return=0.05,
        volatility=0.10,
    )
    s3_inh = lc_s3_inh_only["all_stages"]["3"]
    assert s3_inh["sepp_max_annual_penalty_free"] == pytest.approx(0.0)
    assert s3_inh["sepp_matrix"]["is_unfunded"] is True
    assert s3_inh["sepp_matrix"]["eval_balance"] == pytest.approx(0.0)
    assert s3_inh["sepp_matrix"]["by_key"] == {}
    assert (
        s3_inh["bellman_roth_conversion_window"]["limiting_corridor_reason"]
        == "No Traditional IRA/401(k) balance available to convert"
    )

    # --- P2-8: Negatively amortizing 24% APR credit card ($200/mo interest vs $100/mo surplus) ---
    cc_plan = build_liability_payoff_plan(
        [
            LiabilityAccountSpec(
                account_id=7,
                name="24% Rewards Card",
                account_type="credit_card",
                balance=-10_000.0,
                apr=0.24,
            )
        ],
        start_year=cur_yr,
        horizon_years=10,
        inflation_rate=0.0,
        net_non_retirement_inflows=61_200.0,
        permanent_core_spend=60_000.0,  # $1,200/yr ($100/mo) < $200/mo card interest!
        retirement_year_offset=5,
    )
    assert cc_plan.has_payment_below_interest is True
    assert cc_plan.debt_free_years is None
    cc_row = cc_plan.per_account_payoff[0]
    assert cc_row["payment_below_interest"] is True
    assert cc_row["payoff_source"] == "retirement_lump_sum"
    assert cc_row["settled_at_retirement"] is True
    assert cc_row["retirement_settlement_calendar_year"] == cur_yr + 5
    assert cc_row["payoff_calendar_year"] is None


# =============================================================================
# 6. P1-17, P1-18, P2-9, B-Port-5 — Trade Engine & Wash-Sale Oracles
# =============================================================================


def test_p1_17_p1_18_p2_9_b_port_5_trade_engine_and_wash_sale_oracles(tmp_path: Path) -> None:
    # --- P2-9: ks == 1 guard in calculate_exit_trigger_floor ---
    df_ma1 = pd.DataFrame(
        {
            ColumnNames.ADJ_OPEN: [100.0, 100.0, 100.0, 100.0, 120.0],
            ColumnNames.ADJ_CLOSE: [100.0, 100.0, 100.0, 100.0, 120.0],
            ColumnNames.RISK_FREE_INTEREST_RATE: [4.0] * 5,
        },
        index=pd.bdate_range("2025-01-02", periods=5),
    )
    params_ma1 = StrategyParams(
        strategy_id=STRATEGY_MA,
        ma_short=1,
        ma_long=5,
        stop_loss=0.0,
    )
    trig_p, trig_t, _ = calculate_exit_trigger_floor(
        df=df_ma1,
        params=params_ma1,
        peak_price=120.0,
        entry_price=100.0,
        current_price=120.0,
        status=1,
    )
    # Exact algebra for 1d vs 5d MA crossover: P_t = (100 + 100 + 100 + 120) / (5 - 1) = 420 / 4 = 105.0!
    assert trig_t == "Trend"
    assert trig_p == pytest.approx(105.0, abs=1e-6)

    # --- P1-17 (1): Quick-buy < N-day warm-up emits 0 false PENDING_BUY alerts & 0 duplicate INTEREST flushes ---
    # ma_long=10 -> fvi=9; 4 consecutive increases fire q_sig_vec at indices 9, 10, 11 while MA2 < MA10:
    # - indices 9..10 have days_since_exit == 1..2 (next day 2..3 < 4): 0 PENDING_BUY & 1 continuous INTEREST row!
    # - index 11 has days_since_exit == 3 (next day 4 >= 4): PENDING_BUY arms cleanly!
    dates_qb = pd.bdate_range("2025-02-03", periods=12)
    closes_qb = [500.0, 500.0, 500.0, 500.0, 90.0, 90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0]
    opens_qb = [500.0, 500.0, 500.0, 500.0, 490.0, 90.0, 90.5, 91.5, 92.5, 93.5, 94.5, 95.5]
    df_qb = pd.DataFrame(
        {
            ColumnNames.ADJ_OPEN: opens_qb,
            ColumnNames.ADJ_CLOSE: closes_qb,
            ColumnNames.RISK_FREE_INTEREST_RATE: [4.0] * len(dates_qb),
        },
        index=dates_qb,
    )
    params_qb = StrategyParams(
        strategy_id=STRATEGY_MA,
        ma_short=2,
        ma_long=10,
        stop_loss=0.90,
        stop_loss_cooldown=0,
        quick_buy_consecutive_days=4,
        quick_buy_stop_loss=0.95,
    )
    # Slice [:11] ends at index 10 (days_since_exit == 2, next day == 3 < 4): 0 PENDING_BUY & 1 INTEREST row!
    df_qb_sub = df_qb.iloc[:11].copy()
    df_qb_sub.attrs["ticker"] = "TEST"
    df_qb_sub.attrs["category"] = "Stock"
    res_warmup = simulate_backtest(
        df=df_qb_sub,
        params=params_qb,
        initial_capital=10_000.0,
    )
    assert res_warmup.latest_signal == 0.0
    assert not any(t.trade_type == TradeType.PENDING_BUY for t in res_warmup.trades)
    interest_rows_warmup = [t for t in res_warmup.trades if t.trade_type == TradeType.INTEREST]
    assert len(interest_rows_warmup) == 1

    # Full 12 bars ends at index 11 (days_since_exit == 3, next day == 4 >= 4): PENDING_BUY arms cleanly!
    df_qb_ready = df_qb.copy()
    df_qb_ready.attrs["ticker"] = "TEST"
    df_qb_ready.attrs["category"] = "Stock"
    res_ready = simulate_backtest(
        df=df_qb_ready,
        params=params_qb,
        initial_capital=10_000.0,
    )
    assert res_ready.latest_signal == 1.0
    assert sum(1 for t in res_ready.trades if t.trade_type == TradeType.PENDING_BUY) == 1
    assert sum(1 for t in res_ready.trades if t.trade_type == TradeType.INTEREST) == 1

    # --- P1-17 (2): Entry-day open-to-close rally updates peak_price immediately ---
    dates_ep = pd.bdate_range("2025-03-03", periods=8)
    params_ep = StrategyParams(
        strategy_id=STRATEGY_MA,
        ma_short=2,
        ma_long=4,
        stop_loss=0.90,
        stop_loss_cooldown=1,
    )
    # Direct single-entry verification: FVI at bar 3 (ma_long=4), bar 3 close=98 (< MA4 -> False),
    # bar 4 close=105 (> MA4 -> True -> pending_entry_buy), bar 5 open=100 -> close=120 (day_of_entry!),
    # bar 6 close=106 (> MA4 so signal stays True, < 120*0.90=108 so STOP must fire!), bar 7 exits at open!
    df_ep_exact = pd.DataFrame(
        {
            ColumnNames.ADJ_OPEN: [100.0, 100.0, 100.0, 99.0, 100.0, 100.0, 118.0, 105.0],
            ColumnNames.ADJ_CLOSE: [100.0, 100.0, 100.0, 98.0, 105.0, 120.0, 106.0, 105.0],
            ColumnNames.RISK_FREE_INTEREST_RATE: [0.0] * 8,
        },
        index=dates_ep,
    )
    df_ep_exact.attrs["ticker"] = "RALLY"
    df_ep_exact.attrs["category"] = "Stock"
    res_ep_exact = simulate_backtest(
        df=df_ep_exact,
        params=params_ep,
        initial_capital=10_000.0,
    )
    comp_ep = [t for t in res_ep_exact.trades if t.trade_type == TradeType.COMPLETED]
    assert len(comp_ep) == 1
    assert comp_ep[0].open_price == pytest.approx(100.0)
    assert comp_ep[0].exit_reason == ExitReason.STOP
    assert comp_ep[0].close_price == pytest.approx(105.0)

    # --- P1-17 (3): SIGNAL_QUICK_BUY -> SIGNAL_BUY promotion bar immediately checks trailing stop ---
    dates_pr = pd.bdate_range("2025-04-01", periods=10)
    df_pr = pd.DataFrame(
        {
            ColumnNames.ADJ_OPEN: [300.0, 300.0, 300.0, 90.0, 90.0, 90.0, 91.0, 100.0, 125.0, 111.0],
            ColumnNames.ADJ_CLOSE: [300.0, 300.0, 300.0, 90.0, 90.0, 90.0, 96.0, 130.0, 112.0, 111.0],
            ColumnNames.RISK_FREE_INTEREST_RATE: [0.0] * 10,
        },
        index=dates_pr,
    )
    df_pr.attrs["ticker"] = "PROMO"
    df_pr.attrs["category"] = "Stock"
    params_pr = StrategyParams(
        strategy_id=STRATEGY_MA,
        ma_short=2,
        ma_long=6,
        stop_loss=0.90,
        stop_loss_cooldown=1,
        quick_buy_days=1,
        quick_buy_threshold=5.0,
        quick_buy_stop_loss=0.95,
        quick_buy_consecutive_days=1,
    )
    res_pr = simulate_backtest(
        df=df_pr,
        params=params_pr,
        initial_capital=10_000.0,
    )
    comp_pr = [t for t in res_pr.trades if t.trade_type == TradeType.COMPLETED]
    assert len(comp_pr) == 1
    assert comp_pr[0].open_price == pytest.approx(100.0)
    assert comp_pr[0].exit_reason == ExitReason.STOP
    assert comp_pr[0].close_price == pytest.approx(111.0)

    # Also sanity-check Buy & Hold has 0 stops
    res_bh = simulate_backtest(
        df=df_pr,
        params=StrategyParams(strategy_id=STRATEGY_BUY_AND_HOLD),
        initial_capital=10_000.0,
    )
    assert res_bh.latest_signal == 1.0

    # --- P1-18 & B-Port-5: Pre-sale [-30d, 0) Roth buy before full Taxable loss sale + first_clear_date ---
    db_ws = tmp_path / "p1_18_wash_sale.db"
    init_database(db_path=db_ws)
    ensure_market_data_seeded(db_path=db_ws)
    as_of_dt = eastern_today() - timedelta(days=5)
    as_of_iso = as_of_dt.isoformat()
    sale_dt = as_of_dt - timedelta(days=25)  # Inside [as_of - 30d, as_of]
    roth_buy_dt = sale_dt - timedelta(days=15)  # as_of - 40d! Before lookback_start_iso, inside [sale - 30d, sale)!
    orig_tax_buy_dt = as_of_dt - timedelta(days=120)

    tax_ws = create_account("Joint Taxable", "taxable", owner="person_1", db_path=db_ws)
    roth_ws = create_account("Person 1 Roth IRA", "roth", owner="person_1", db_path=db_ws)

    create_transaction(
        tax_ws["id"],
        orig_tax_buy_dt.isoformat(),
        "Buy VTI High",
        -30_000.0,
        tx_type="buy",
        category="investment",
        ticker="VTI",
        shares_delta=100.0,
        price_per_share=300.0,
        db_path=db_ws,
    )
    create_transaction(
        roth_ws["id"],
        roth_buy_dt.isoformat(),
        "Roth VTI Contribution Buy",
        -5_000.0,
        tx_type="buy",
        category="investment",
        ticker="VTI",
        shares_delta=20.0,
        price_per_share=250.0,
        db_path=db_ws,
    )
    # Sell ALL 100 VTI shares in Taxable at $240 (-$6,000 realized loss, 0 shares left in Taxable!)
    create_transaction(
        tax_ws["id"],
        sale_dt.isoformat(),
        "Tax-Loss Harvest All VTI",
        24_000.0,
        tx_type="sell",
        category="investment",
        ticker="VTI",
        shares_delta=-100.0,
        price_per_share=240.0,
        db_path=db_ws,
    )

    buckets_ws = compute_portfolio_buckets(db_path=db_ws, as_of_date=as_of_iso)
    ws_out = compute_wash_sale_exposure(
        db_path=db_ws,
        buckets=buckets_ws,
        trade_highlights=[{"ticker": "VTI", "action": "BUY", "signal_changed_today": True}],
        as_of_date=as_of_iso,
    )
    assert len(ws_out["active_cooling_off_windows"]) == 1
    cool_vti = ws_out["active_cooling_off_windows"][0]
    expected_win_end = (sale_dt + timedelta(days=30)).isoformat()
    expected_clear_dt = (sale_dt + timedelta(days=31)).isoformat()
    assert cool_vti["window_ends_date"] == expected_win_end
    assert cool_vti["first_clear_date"] == expected_clear_dt
    assert cool_vti["has_replacement_activity"] is True
    assert cool_vti["has_cross_account_replacement"] is True
    assert "Person 1 Roth IRA" in cool_vti["description"]
    assert (
        f"30-day IRC §1091 window runs through {expected_win_end} inclusive; "
        f"first clear repurchase date is {expected_clear_dt}"
    ) in cool_vti["description"]
    assert ws_out["highlight_flags_by_ticker"]["VTI"]["first_clear_date"] == expected_clear_dt
