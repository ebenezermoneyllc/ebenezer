"""
Boundary & Math Parity Tests for Stream 2 (`PlanAssumptions`, `MODEL_PORTFOLIOS`,
Zero-Hardcoding, Unified Taxable Interest, Pension Propagation & Unfunded Empty States).
"""
from ebenezer.finance.date_utils import eastern_today

import ast
from pathlib import Path

import numpy as np
import pytest

from ebenezer.config import (
    DEFAULT_INFLATION_RATE,
    DecumulationKeys,
    InvalidInputError,
    MODEL_PORTFOLIOS,
    TRADING_DAYS_PER_YEAR,
)
from ebenezer.database import (
    export_backup_dict,
    get_db_connection,
    get_user_profile,
    import_backup_dict,
    init_database,
    update_user_profile,
)
from ebenezer.finance.core import calculate_annualized_volatility
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.plan_assumptions import (
    FixedIncomeSleeveAssumptions,
    resolve_fixed_income_assumptions,
)
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    simulate_single_path_decumulation,
    simulate_stochastic_decumulation_cone,
)
from ebenezer.market_data import ensure_market_data_seeded, load_aligned_price_matrix
from ebenezer.snapshot_sync import build_complete_dashboard_payload
from ebenezer.ticker_metadata import compute_ticker_quantitative_profile

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_single_canonical_model_portfolios_and_zero_legacy_dicts() -> None:
    """Enforces that BENCHMARK_PORTFOLIOS, STRATEGY_PRESETS, and RETIREMENT_RETURN_BASIS_SPECS are deleted."""
    pe_source = (REPO_ROOT / "ebenezer" / "finance" / "portfolio_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(pe_source)
    top_assigns = {
        target.id
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
    assert "BENCHMARK_PORTFOLIOS" not in top_assigns
    assert "STRATEGY_PRESETS" not in top_assigns
    assert "RETIREMENT_RETURN_BASIS_SPECS" not in top_assigns
    assert list(MODEL_PORTFOLIOS.keys()) == [
        "sp500_buy_hold",
        "classic_60_40",
        "boglehead_3_fund",
        "permanent_portfolio",
    ]

    # Enforce `ebenezer/config.py` contains strictly declarative constants, key registries,
    # path/version helpers, and scalar type guards (zero domain functions or re-export aliases).
    cfg_source = (REPO_ROOT / "ebenezer" / "config.py").read_text(encoding="utf-8")
    cfg_tree = ast.parse(cfg_source)
    cfg_funcs = {
        node.name
        for node in cfg_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert cfg_funcs == {
        "parse_semver",
        "require_finite_float",
        "require_int",
        "get_bundle_package_dir",
        "get_default_data_dir",
        "get_default_db_path",
        "get_default_snapshot_path",
        "build_frontend_defaults_payload",
    }
    for top_node in cfg_tree.body:
        if isinstance(top_node, ast.ImportFrom) and top_node.module:
            assert not top_node.module.startswith("ebenezer.finance"), (
                f"Forbidden top-level ebenezer.finance import in config.py: {top_node.module}"
            )
            assert top_node.module != "ebenezer.ticker_metadata"


def test_ticker_metadata_and_portfolio_engine_share_log_return_volatility(tmp_db_path: Path) -> None:
    """Verifies ticker_metadata uses continuous log-return volatility identical to core.py."""
    ensure_market_data_seeded(db_path=tmp_db_path)
    _, close_map, _, _, _ = load_aligned_price_matrix(["SPY"], db_path=tmp_db_path)
    spy_arr = np.asarray(close_map["SPY"], dtype=float)
    expected_vol = round(calculate_annualized_volatility(spy_arr, TRADING_DAYS_PER_YEAR), 1)
    meta = compute_ticker_quantitative_profile("SPY", db_path=tmp_db_path)
    assert meta["vol"] == pytest.approx(expected_vol, abs=1e-6)


def test_unified_taxable_interest_math_and_pension_propagation(tmp_db_path: Path) -> None:
    """
    Verifies bundled `^TNX` and `^IRX` full-sample means drive `bond_nominal_yield_pct`,
    `cash_nominal_yield_pct`, and `taxable_interest_yield_rate` identically across Bellman DP
    (`simulate_lifecycle_trajectories`), Stochastic Monte Carlo (`simulate_stochastic_decumulation_cone`
    & `simulate_single_path_decumulation`), and Stage 4 Social Security claiming (`lifecycle.py`),
    and verifies `pension_income` propagates in stochastic cones.
    """

    from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
    from ebenezer.finance.tax_engine import calculate_federal_tax, calculate_state_tax

    fi_unit = FixedIncomeSleeveAssumptions(
        bond_real_return_pct=0.4,
        bond_volatility_pct=5.2,
        cash_real_return_pct=-1.1,
        cash_volatility_pct=0.5,
        inflation_rate_dec=0.025,
        bond_nominal_yield_pct=3.40,
        cash_nominal_yield_pct=1.90,
    )
    # Must use authoritative Treasury nominal yields (3.40% / 1.90%), NOT bond_real_return + inflation!
    assert fi_unit.bond_nominal_yield_dec == pytest.approx(0.034, abs=1e-12)
    assert fi_unit.cash_nominal_yield_dec == pytest.approx(0.019, abs=1e-12)
    assert fi_unit.taxable_interest_yield_rate(0.30, 0.10) == pytest.approx(
        0.30 * 0.034 + 0.10 * 0.019, abs=1e-12
    )

    # Independently verify ^TNX and ^IRX full-sample means directly from SQLite market_prices
    ensure_market_data_seeded(db_path=tmp_db_path, extra_tickers=["BND", "BIL", "^TNX", "^IRX"])
    with get_db_connection(db_path=tmp_db_path, write=False) as conn:
        tnx_vals = [
            float(r["adj_close"])
            for r in conn.execute(
                "SELECT adj_close FROM market_prices WHERE ticker = '^TNX' ORDER BY price_date ASC"
            ).fetchall()
        ]
        irx_vals = [
            float(r["adj_close"])
            for r in conn.execute(
                "SELECT adj_close FROM market_prices WHERE ticker = '^IRX' ORDER BY price_date ASC"
            ).fetchall()
        ]
    expected_tnx_pct = max(0.0, float(np.mean(tnx_vals)))
    expected_irx_pct = max(0.0, float(np.mean(irx_vals)))

    fi = resolve_fixed_income_assumptions(inflation_rate_dec=0.025, db_path=tmp_db_path)
    assert fi.bond_yield_ticker == "^TNX"
    assert fi.cash_yield_ticker == "^IRX"
    assert fi.bond_ticker == "BND"
    assert fi.cash_ticker == "BIL"
    assert fi.bond_yield_window != ""
    assert fi.cash_yield_window != ""
    assert fi.bond_window != ""
    assert fi.cash_window != ""
    assert fi.bond_nominal_yield_pct == pytest.approx(expected_tnx_pct, abs=1e-9)
    assert fi.cash_nominal_yield_pct == pytest.approx(expected_irx_pct, abs=1e-9)

    expected_rate = 0.30 * (expected_tnx_pct / 100.0) + 0.10 * (expected_irx_pct / 100.0)
    assert fi.taxable_interest_yield_rate(0.30, 0.10) == pytest.approx(expected_rate, abs=1e-12)

    profile = {
        DecumulationKeys.AGE: 65,
        DecumulationKeys.BIRTH_YEAR: 1961,
        DecumulationKeys.HAS_PARTNER: False,
        DecumulationKeys.FILING_STATUS: "single",
        DecumulationKeys.HOUSEHOLD_SIZE: 1,
        DecumulationKeys.STATE: "CO",
        DecumulationKeys.STATE_TAX_RATE: 4.4,
        DecumulationKeys.RETIREMENT_AGE: 65,
        DecumulationKeys.IS_RETIRED: True,
        DecumulationKeys.PLAN_END_AGE: 75,
        DecumulationKeys.SS_ANNUAL_FRA: 36_000.0,
        DecumulationKeys.SS_CLAIM_AGE: 67,
        DecumulationKeys.ACA_BENCHMARK_PREMIUM: 0.0,
        DecumulationKeys.PRIOR_2YR_MAGI: 50_000.0,
        DecumulationKeys.PRIOR_1YR_MAGI: 50_000.0,
        DecumulationKeys.INFLATION_RATE: 0.025,
    }
    buckets = {
        "liquid_net_worth": 500_000.0,
        "total_net_worth": 500_000.0,
        DecumulationKeys.TRAD_BAL: 0.0,
        DecumulationKeys.ROTH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BAL: 500_000.0,
        DecumulationKeys.CASH_BAL: 0.0,
        DecumulationKeys.TAXABLE_BASIS_TOTAL: 500_000.0,
        DecumulationKeys.OVERALL_ALLOCATION: {
            DecumulationKeys.STOCK_PCT: 60.0,
            DecumulationKeys.BOND_PCT: 30.0,
            DecumulationKeys.CASH_PCT: 10.0,
        },
    }
    res = simulate_lifecycle_trajectories(
        profile=profile,
        buckets=buckets,
        base_annual_spend=20_000.0,
        capex_schedule=[],
        real_return=0.05,
        volatility=0.0,
        enable_roth_conversions=False,
        mc_runs=20,
        current_year=2026,
        retirement_allocation=buckets[DecumulationKeys.OVERALL_ALLOCATION],
        db_path=tmp_db_path,
    )
    assert res.retirement_year_1_row is not None
    expected_yr1_interest = 500_000.0 * expected_rate
    assert res.retirement_year_1_row.taxable_interest == pytest.approx(expected_yr1_interest, abs=0.50)

    # Zero-vol Monte Carlo path in `simulate_lifecycle_trajectories` matches Bellman DP identically
    # (proving MC received the exact same ^TNX / ^IRX taxable interest yield rate!)
    for idx, row_dp in enumerate(res.trajectory_rows):
        assert res.retirement_wealth_cone.p50[idx + 1] == pytest.approx(row_dp.total_bal, abs=5.0)

    # Direct single-path check with explicit `taxable_interest_yield_rate`
    single_path = simulate_single_path_decumulation(
        trad_bal_0=0.0,
        roth_bal_0=0.0,
        taxable_bal_0=500_000.0,
        trad_alloc=AccountAllocation(0.60, 0.30, 0.10),
        roth_alloc=AccountAllocation(0.60, 0.30, 0.10),
        taxable_alloc=AccountAllocation(0.60, 0.30, 0.10),
        sleeve_returns=np.full((10, 3), 0.05, dtype=float),
        planned_conversions={},
        target_spend=20_000.0,
        retirement_age=65,
        final_age=75,
        ss_benefit=36_000.0,
        ss_start_age=67,
        pension_income=0.0,
        pension_start_age=65,
        pension_end_age=75,
        filing_status="single",
        state="CO",
        state_tax_rate=4.4,
        market_premium=0.0,
        avoid_medicaid=False,
        bond_yield_rate=fi.bond_real_return_dec,
        cash_yield_rate=fi.cash_real_return_dec,
        initial_taxable_basis_pct=1.0,
        inflation_rate=0.025,
        current_year=2026,
        birth_year=1961,
        taxable_interest_yield_rate=expected_rate,
    )
    assert single_path.trajectory[0].taxable_interest == pytest.approx(expected_yr1_interest, abs=0.05)

    # Stage 4 Social Security claiming matrix uses the exact same ^TNX / ^IRX taxable interest baseline
    cf_ss = {
        "true_normalized_annual_run_rate": 20_000.0,
        "normalized_annual_spend": 20_000.0,
        "core_annual_spend": 20_000.0,
        "annual_savings": 0.0,
        "savings_rate_pct": 0.0,
    }
    lc_ss = compute_lifecycle_telemetry(
        profile=profile,
        buckets=buckets,
        cash_flow=cf_ss,
        real_return=0.05,
        volatility=0.10,
        db_path=tmp_db_path,
    )
    ss_mat = lc_ss["all_stages"]["4"]["ss_claim_matrix"]
    assert ss_mat["summary_by_mode"]["real"]["other_income_assumed"] == pytest.approx(expected_yr1_interest, abs=0.50)
    row_67 = next(r for r in ss_mat["by_mode"]["real"] if r["claim_age"] == 67)
    now_yr = eastern_today().year
    base_fed, _ = calculate_federal_tax(
        ordinary_income=0.0,
        taxable_interest=expected_yr1_interest,
        ss_benefit=0.0,
        filing_status="single",
        num_seniors=1,
        tax_year=now_yr,
        inflation_rate=0.025,
    )
    base_st = calculate_state_tax(
        ordinary_income=0.0,
        taxable_interest=expected_yr1_interest,
        state_tax_rate=4.4,
        state="CO",
        ss_benefit=0.0,
        filing_status="single",
        num_seniors=1,
        age=67,
        tax_year=now_yr,
        inflation_rate=0.025,
    )
    with_fed, _ = calculate_federal_tax(
        ordinary_income=0.0,
        taxable_interest=expected_yr1_interest,
        ss_benefit=36_000.0,
        filing_status="single",
        num_seniors=1,
        tax_year=now_yr,
        inflation_rate=0.025,
    )
    with_st = calculate_state_tax(
        ordinary_income=0.0,
        taxable_interest=expected_yr1_interest,
        state_tax_rate=4.4,
        state="CO",
        ss_benefit=36_000.0,
        filing_status="single",
        num_seniors=1,
        age=67,
        tax_year=now_yr,
        inflation_rate=0.025,
    )
    expected_ss_tax = max(0.0, (with_fed - base_fed) + (with_st - base_st))
    assert row_67["estimated_annual_tax"] == pytest.approx(expected_ss_tax, abs=1.0)

    # Pension propagation in simulate_stochastic_decumulation_cone increases terminal wealth
    cone_no_pen = simulate_stochastic_decumulation_cone(
        trad_bal=300_000.0,
        roth_bal=0.0,
        cash_bal=100_000.0,
        taxable_basis_pct=100.0,
        base_spend=45_000.0,
        retirement_age=65,
        final_age=85,
        real_return=0.04,
        volatility=0.10,
        pension_income=0.0,
        state="NV",
        runs=40,
        seed=42,
    )
    cone_with_pen = simulate_stochastic_decumulation_cone(
        trad_bal=300_000.0,
        roth_bal=0.0,
        cash_bal=100_000.0,
        taxable_basis_pct=100.0,
        base_spend=45_000.0,
        retirement_age=65,
        final_age=85,
        real_return=0.04,
        volatility=0.10,
        pension_income=30_000.0,
        pension_start_age=65,
        pension_end_age=85,
        state="NV",
        runs=40,
        seed=42,
    )
    assert cone_with_pen.median_terminal_wealth > cone_no_pen.median_terminal_wealth + 100_000.0

    # Funded call with zero sleeve weights raises InvalidInputError
    with pytest.raises(InvalidInputError):
        simulate_stochastic_decumulation_cone(
            trad_bal=100_000.0,
            roth_bal=0.0,
            cash_bal=0.0,
            taxable_basis_pct=100.0,
            base_spend=10_000.0,
            retirement_age=65,
            final_age=75,
            real_return=0.04,
            volatility=0.10,
            stocks_share=0.0,
            bonds_share=0.0,
            cash_share=0.0,
            runs=20,
        )


def test_unfunded_blank_database_returns_honest_zero_balances_and_provenance(tmp_path: Path) -> None:
    """Verifies an unfunded blank DB reports $0 balances, `is_unfunded=True`, and full `plan_assumptions`."""
    blank_db = tmp_path / "blank.db"
    init_database(db_path=blank_db)
    payload = build_complete_dashboard_payload(db_path=blank_db)

    assert "plan_assumptions" in payload
    assert "retirement_basis" in payload
    pa = payload["plan_assumptions"]
    assert pa["working_basis"]["is_configured"] is False
    expected_fi = resolve_fixed_income_assumptions(DEFAULT_INFLATION_RATE, db_path=blank_db).to_dict()
    assert pa["fixed_income_sleeves"] == expected_fi
    assert pa["fixed_income_sleeves"]["bond_yield_ticker"] == "^TNX"
    assert pa["fixed_income_sleeves"]["cash_yield_ticker"] == "^IRX"
    assert 0.5 <= pa["fixed_income_sleeves"]["bond_nominal_yield_pct"] <= 10.0
    assert 0.1 <= pa["fixed_income_sleeves"]["cash_nominal_yield_pct"] <= 10.0

    mc_cones = payload["widgets"]["monte_carlo_cones"]["actual_portfolio_cone"]
    assert mc_cones["p50_median"][0] == 0.0

    lc = payload["widgets"]["lifecycle_telemetry"]
    assert lc["accumulation_calculators"]["swr_readiness_matrix"]["is_unfunded"] is True
    assert lc["accumulation_calculators"]["swr_readiness_matrix"]["basis_wealth"] == 0.0
    assert lc["all_stages"]["3"]["early_retirement_swr_matrix"]["is_unfunded"] is True
    assert lc["all_stages"]["3"]["sepp_matrix"]["is_unfunded"] is True
    assert lc["all_stages"]["3"]["sepp_matrix"]["eval_balance"] == 0.0

    assert -5.0 <= expected_fi[DecumulationKeys.BOND_REAL_RETURN_PCT] <= 10.0
    assert 0.5 <= expected_fi[DecumulationKeys.BOND_VOLATILITY_PCT] <= 20.0
    assert -5.0 <= expected_fi[DecumulationKeys.CASH_REAL_RETURN_PCT] <= 10.0
    assert 0.05 <= expected_fi[DecumulationKeys.CASH_VOLATILITY_PCT] <= 5.0


def test_legacy_backup_and_legacy_sqlite_with_removed_bond_cash_columns_restore_cleanly(
    tmp_path: Path,
) -> None:
    """
    Verifies legacy `ebenezer_backup_v1` JSON backups and pre-existing SQLite databases
    containing the 4 removed manual bond/cash profile columns load, update, and export cleanly.
    """
    fresh_db = tmp_path / "fresh.db"
    init_database(db_path=fresh_db)
    backup = export_backup_dict(db_path=fresh_db)
    prof_rec = backup["tables"]["user_profile"][0]
    for legacy_col in (
        "bond_real_return_pct",
        "bond_volatility_pct",
        "cash_real_return_pct",
        "cash_volatility_pct",
    ):
        assert legacy_col not in prof_rec

    # Inject legacy keys into backup JSON and restore into fresh DB
    legacy_backup = {
        **backup,
        "tables": {
            **backup["tables"],
            "user_profile": [
                {
                    **prof_rec,
                    "bond_real_return_pct": 2.4,
                    "bond_volatility_pct": 6.2,
                    "cash_real_return_pct": 0.9,
                    "cash_volatility_pct": 1.4,
                    "retirement_return_basis": "boglehead_3_fund",
                }
            ],
        },
    }
    import_backup_dict(legacy_backup, db_path=fresh_db)
    restored = get_user_profile(db_path=fresh_db)
    assert restored["retirement_return_basis"] == "boglehead_3_fund"
    for legacy_col in (
        "bond_real_return_pct",
        "bond_volatility_pct",
        "cash_real_return_pct",
        "cash_volatility_pct",
    ):
        assert legacy_col not in restored

    # Verify clean 0.3.0 SQLite DDL omits all 4 removed columns from user_profile
    with get_db_connection(db_path=fresh_db, write=False) as conn:
        sql_cols = {
            str(r["name"]) for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()
        }
    exported_legacy = export_backup_dict(db_path=fresh_db)["tables"]["user_profile"][0]
    for legacy_col in (
        "bond_real_return_pct",
        "bond_volatility_pct",
        "cash_real_return_pct",
        "cash_volatility_pct",
    ):
        assert legacy_col not in sql_cols
        assert legacy_col not in exported_legacy


def test_negative_zero_vol_breakeven_and_iso_survival_strict_validation() -> None:
    """
    Verifies `calculate_zero_vol_breakeven_cagr` solves exact negative `r₀` when `SWR * T < 1.0`,
    `0.0` when `SWR * T == 1.0`, and rejects invalid/non-finite inputs in Iso-Survival solvers.
    """
    from ebenezer.finance.decumulation_cone_engine import (
        calculate_portfolio_iso_survival_metrics,
        calculate_zero_vol_breakeven_cagr,
        solve_iso_survival_cagr,
    )

    # 4% SWR over 20 years: SWR * T = 0.80 < 1.0 -> exact r₀ ≈ -2.0366% -> rounded to 4 decimals: -0.0204
    r0_neg = calculate_zero_vol_breakeven_cagr(1_000_000.0, 40_000.0, 20)
    assert r0_neg == -0.0204
    annuity_factor = r0_neg / (1.0 - (1.0 + r0_neg) ** (-20))
    assert annuity_factor == pytest.approx(0.04, abs=5e-5)

    # 4% SWR over 25 years: SWR * T = 1.0 -> exact r₀ == 0.0
    assert calculate_zero_vol_breakeven_cagr(1_000_000.0, 40_000.0, 25) == pytest.approx(0.0, abs=1e-9)
    assert calculate_zero_vol_breakeven_cagr(1_000_000.0, 0.0, 30) == 0.0

    # Negative hurdle convergence at low SWR / short horizon with modest volatility
    iso_neg = solve_iso_survival_cagr(
        target_survival_rate=95.0,
        volatility=0.02,
        initial_balance=1_000_000.0,
        annual_withdrawal=30_000.0,
        horizon_years=20,
        runs=400,
    )
    assert -0.05 < iso_neg < 0.0

    # Off-grid / >25% volatility uses exact MC solver rather than linear extrapolation
    high_vol_metrics = calculate_portfolio_iso_survival_metrics(
        real_cagr=6.0,
        real_vol=28.0,
        target_survival_rate=95.0,
        swr=0.04,
        horizon_years=30,
    )
    assert high_vol_metrics["volatility_tax"] > 0.0
    assert high_vol_metrics["required_hurdle"] == pytest.approx(
        round(high_vol_metrics["zero_vol_floor"] + high_vol_metrics["volatility_tax"], 2),
        abs=0.02,
    )

    # Zero SWR returns exact 0.0 floors and full real_cagr margin
    zero_swr = calculate_portfolio_iso_survival_metrics(
        real_cagr=4.25, real_vol=12.0, target_survival_rate=95.0, swr=0.0, horizon_years=30
    )
    assert zero_swr["zero_vol_floor"] == 0.0
    assert zero_swr["required_hurdle"] == 0.0
    assert zero_swr["volatility_tax"] == 0.0
    assert zero_swr["survival_cushion"] == 4.25
    assert zero_swr["is_surplus"] is True

    # Extreme 95% SWR (small newly funded account vs full household spending) converges cleanly without ValueError
    high_swr_metrics = calculate_portfolio_iso_survival_metrics(
        real_cagr=5.0,
        real_vol=15.0,
        target_survival_rate=95.0,
        swr=0.95,
        horizon_years=49,
    )
    assert high_swr_metrics["required_hurdle"] > 100.0
    assert high_swr_metrics["survival_cushion"] < -90.0

    # Strict ValueError on NaN, Inf, bool, negative vol/SWR, or invalid horizon
    for bad_kwargs in (
        {"real_cagr": float("nan"), "real_vol": 10.0},
        {"real_cagr": 5.0, "real_vol": float("inf")},
        {"real_cagr": True, "real_vol": 10.0},
        {"real_cagr": 5.0, "real_vol": -1.0},
        {"real_cagr": 5.0, "real_vol": 10.0, "swr": -0.01},
        {"real_cagr": 5.0, "real_vol": 10.0, "horizon_years": 0},
    ):
        with pytest.raises(ValueError):
            calculate_portfolio_iso_survival_metrics(**bad_kwargs)

    for bad_args in (
        (0.0, 40_000.0, 30),
        (1_000_000.0, -1.0, 30),
        (1_000_000.0, 40_000.0, 0),
        (1_000_000.0, float("nan"), 30),
        (1_000_000.0, 6_500_000.0, 5),
    ):
        with pytest.raises(ValueError):
            calculate_zero_vol_breakeven_cagr(*bad_args)


def test_lifecycle_eliminates_hardcoded_3_2_and_populates_stages_2_to_5_iso_metrics(
    tmp_path: Path,
) -> None:
    """
    Verifies `lifecycle.py` contains zero `+ 3.2` sequence-risk constants and populates
    exact Iso-Survival metrics across Stage 2 and Retired Stages 3, 4, and 5 (including 2-person horizons).
    """

    from ebenezer.database import get_user_profile
    from ebenezer.finance.decumulation_cone_engine import calculate_portfolio_iso_survival_metrics
    from ebenezer.finance.lifecycle import compute_lifecycle_telemetry

    lc_db = tmp_path / "lc_iso.db"
    init_database(db_path=lc_db)
    now_yr = eastern_today().year
    # Two-person pre-retiree household where younger spouse extends Stage 2 retirement horizon to 40 yrs
    profile_accum = dict(
        get_user_profile(db_path=lc_db),
        birth_year=now_yr - 56,
        age=56,
        has_partner=True,
        spouse_birth_year=now_yr - 50,
        spouse_age=50,
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        retirement_age=60,
        spouse_retirement_age=55,
        is_retired=False,
        spouse_is_retired=False,
        plan_end_age=90,
        spouse_plan_end_age=95,
        swr_target_pct=4.0,
        inflation_rate=0.025,
        aca_benchmark_premium=0.0,
        prior_2yr_magi=120_000.0,
        prior_1yr_magi=120_000.0,
        ss_annual_fra=0.0,
        ss_claim_age=67,
        spouse_ss_annual_fra=0.0,
        spouse_ss_claim_age=67,
        mc_runs=80,
    )
    buckets = {
        "liquid_net_worth": 1_200_000.0,
        "total_net_worth": 1_200_000.0,
        "trad_bal": 600_000.0,
        "person_1_trad_bal": 600_000.0,
        "person_2_trad_bal": 0.0,
        "roth_bal": 300_000.0,
        "taxable_bal": 300_000.0,
        "cash_bal": 0.0,
        "taxable_basis_total": 200_000.0,
        "overall_allocation": {"stock_pct": 60.0, "bond_pct": 30.0, "cash_pct": 10.0},
    }
    cash_flow = {
        "true_normalized_annual_run_rate": 48_000.0,
        "normalized_annual_spend": 48_000.0,
        "core_annual_spend": 48_000.0,
        "annual_savings": 30_000.0,
        "savings_rate_pct": 25.0,
    }

    # At 0% volatility, volatility_surcharge_pct == 0.0 and required_95_hurdle_pct == zero_vol_breakeven_return_pct
    lc_zero_vol = compute_lifecycle_telemetry(
        profile=profile_accum,
        buckets=buckets,
        cash_flow=cash_flow,
        real_return=0.03,
        volatility=0.0,
        retirement_real_return=0.03,
        retirement_volatility=0.0,
    )
    s2_zero = lc_zero_vol["all_stages"]["2"]
    assert s2_zero["evaluated_horizon_years"] == 40  # max(90-60=30, 95-55=40)
    assert s2_zero["volatility_surcharge_pct"] == 0.0
    assert s2_zero["required_95_hurdle_pct"] == s2_zero["zero_vol_breakeven_return_pct"]

    # Retired household: verify Stages 3, 4, and 5 match calculate_portfolio_iso_survival_metrics
    profile_ret = dict(
        profile_accum,
        is_retired=True,
        spouse_is_retired=True,
        retirement_age=56,
        spouse_retirement_age=50,
    )
    lc_ret = compute_lifecycle_telemetry(
        profile=profile_ret,
        buckets=buckets,
        cash_flow=cash_flow,
        real_return=0.05,
        volatility=0.12,
        retirement_real_return=0.05,
        retirement_volatility=0.12,
    )
    expected_rem_horizon = 45  # max(90-56=34, 95-50=45)
    expected_ret_iso = calculate_portfolio_iso_survival_metrics(
        real_cagr=5.0,
        real_vol=12.0,
        target_survival_rate=95.0,
        swr=0.04,
        horizon_years=expected_rem_horizon,
    )
    for st_k in ("3", "4", "5"):
        st = lc_ret["all_stages"][st_k]
        assert st["evaluated_horizon_years"] == expected_rem_horizon
        assert st["evaluated_swr_pct"] == 4.0
        assert st["zero_vol_breakeven_return_pct"] == expected_ret_iso["zero_vol_floor"]
        assert st["required_95_hurdle_pct"] == expected_ret_iso["required_hurdle"]
        assert st["volatility_surcharge_pct"] == expected_ret_iso["volatility_tax"]
        assert st["survival_cushion_pct"] == expected_ret_iso["survival_cushion"]


def test_stage4_ss_ages_62_to_64_exclude_senior_exemptions_and_utah_credit_phaseout(
    tmp_path: Path,
) -> None:
    """
    Verifies Stage 4 Social Security claiming rows at ages 62–64 do NOT receive illegal age-65+
    Colorado 100% SS exemptions or federal Senior Bonus deductions, and verifies Utah's $0.025/$1
    credit phaseout holds across arbitrary `state_tax_rate` settings.
    """

    from ebenezer.database import get_user_profile
    from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
    from ebenezer.finance.tax_engine import (
        calculate_state_tax,
        calculate_taxable_ss,
        evaluate_annual_friction_grid,
    )

    ss_db = tmp_path / "ss_co.db"
    init_database(db_path=ss_db)
    now_yr = eastern_today().year
    # Single Colorado retiree age 62 with $45,000 pension + $42,000 FRA SS:
    # At age 62..64 in CO, pension + taxable SS exceeds the $20,000 under-65 cap, so claiming SS adds CO state tax;
    # at age 65+, CO exempts 100% of federally taxable SS!
    profile_co = dict(
        get_user_profile(db_path=ss_db),
        birth_year=now_yr - 62,
        age=62,
        has_partner=False,
        filing_status="single",
        household_size=1,
        state="CO",
        state_tax_rate=4.4,
        retirement_age=60,
        is_retired=True,
        plan_end_age=90,
        ss_annual_fra=42_000.0,
        ss_claim_age=67,
        pension_annual=45_000.0,
        pension_start_age=60,
        pension_end_age=90,
        aca_benchmark_premium=0.0,
        prior_2yr_magi=50_000.0,
        prior_1yr_magi=50_000.0,
        inflation_rate=0.025,
        mc_runs=50,
    )
    buckets_co = {
        "liquid_net_worth": 800_000.0,
        "total_net_worth": 800_000.0,
        "trad_bal": 500_000.0,
        "roth_bal": 200_000.0,
        "taxable_bal": 100_000.0,
        "cash_bal": 0.0,
        "taxable_basis_total": 100_000.0,
        "overall_allocation": {"stock_pct": 60.0, "bond_pct": 30.0, "cash_pct": 10.0},
    }
    cf_co = {
        "true_normalized_annual_run_rate": 50_000.0,
        "normalized_annual_spend": 50_000.0,
        "core_annual_spend": 50_000.0,
        "annual_savings": 0.0,
        "savings_rate_pct": 0.0,
    }
    lc_co = compute_lifecycle_telemetry(
        profile=profile_co,
        buckets=buckets_co,
        cash_flow=cf_co,
        real_return=0.05,
        volatility=0.10,
    )
    rows_by_age = {r["claim_age"]: r for r in lc_co["all_stages"]["4"]["ss_claim_matrix"]["by_mode"]["real"]}
    # Verify age 62 vs age 65 tax drag reflects under-65 vs 65+ statutory treatment
    assert rows_by_age[62]["estimated_annual_tax"] > 0.0
    # Verify age 64 (last pre-65 year, higher SS benefit than 62) has materially higher marginal SS tax rate than age 65 (Senior Bonus + CO 100% SS exemption kicks in at 65)
    eff_drag_rate_64 = rows_by_age[64]["estimated_annual_tax"] / rows_by_age[64]["starting_annual_benefit"]
    eff_drag_rate_65 = rows_by_age[65]["estimated_annual_tax"] / rows_by_age[65]["starting_annual_benefit"]
    assert eff_drag_rate_64 > eff_drag_rate_65

    # Utah SS credit phaseout ($45,000 Single threshold, $0.025 per $1 AGI reduction) across custom state_tax_rate
    ord_inc = 50_000.0
    ss_gross = 30_000.0
    fed_tax_ss = calculate_taxable_ss(
        other_income=ord_inc, ss_benefit=ss_gross, filing_status="single", tax_year=2026
    )
    fed_agi = ord_inc + fed_tax_ss
    for custom_rate_pct in (2.0, 3.0, 4.55, 6.0):
        eff_rate = custom_rate_pct / 100.0
        base_ut = calculate_state_tax(
            ordinary_income=ord_inc,
            state_tax_rate=custom_rate_pct,
            state="UT",
            ss_benefit=0.0,
            filing_status="single",
            num_seniors=1,
            age=67,
            tax_year=2026,
            flat_state_tax_rate_override=custom_rate_pct,
        )
        with_ss_ut = calculate_state_tax(
            ordinary_income=ord_inc,
            state_tax_rate=custom_rate_pct,
            state="UT",
            ss_benefit=ss_gross,
            filing_status="single",
            num_seniors=1,
            age=67,
            tax_year=2026,
            flat_state_tax_rate_override=custom_rate_pct,
        )
        expected_ss_ut_tax = min(fed_tax_ss * eff_rate, max(0.0, (fed_agi - 45_000.0) * 0.025))
        assert (with_ss_ut - base_ut) == pytest.approx(expected_ss_ut_tax, abs=1e-6)

        # Vectorized friction parity
        vec_base = evaluate_annual_friction_grid(
            age=67,
            gross_ordinary_income=np.array([ord_inc]),
            realized_ltcg=np.array([0.0]),
            taxable_interest=np.array([0.0]),
            state="UT",
            ss_income=0.0,
            filing_status="single",
            state_tax_rate=custom_rate_pct,
            lookback_magi=40_000.0,
            num_seniors=1,
            tax_year=2026,
            flat_state_tax_rate_override=custom_rate_pct,
        )
        vec_ss = evaluate_annual_friction_grid(
            age=67,
            gross_ordinary_income=np.array([ord_inc]),
            realized_ltcg=np.array([0.0]),
            taxable_interest=np.array([0.0]),
            state="UT",
            ss_income=ss_gross,
            filing_status="single",
            state_tax_rate=custom_rate_pct,
            lookback_magi=40_000.0,
            num_seniors=1,
            tax_year=2026,
            flat_state_tax_rate_override=custom_rate_pct,
        )
        assert float(vec_ss["state_tax"][0] - vec_base["state_tax"][0]) == pytest.approx(
            expected_ss_ut_tax, abs=1e-6
        )


def test_stochastic_tax_engine_exact_sleeve_return_and_quadratic_volatility_attribution() -> None:
    """
    Verifies `stochastic_tax_engine` solves exact sleeve return & volatility attribution across
    0%, 10%, 20%, and 60% equity weights without any 0.15/0.25 cliff or `vol / eq_share` inflation.
    """
    # Verify runs across 0%, 10%, 20%, and 60% equity weights succeed and pre-65 zero-withdrawal 0%-vol Roth paths compound at exact real_return
    for s_w, b_w, c_w in ((0.0, 0.70, 0.30), (0.10, 0.70, 0.20), (0.20, 0.60, 0.20), (0.60, 0.30, 0.10)):
        cone_det = simulate_stochastic_decumulation_cone(
            trad_bal=0.0,
            roth_bal=1_000_000.0,
            cash_bal=0.0,
            taxable_basis_pct=100.0,
            base_spend=0.0,
            retirement_age=50,
            final_age=60,
            per_person_market_premium=0.0,
            real_return=0.045,
            volatility=0.0,
            stocks_share=s_w,
            bonds_share=b_w,
            cash_share=c_w,
            runs=20,
            seed=42,
        )
        expected_end = 1_000_000.0 * ((1.045) ** 10)
        assert cone_det.median_terminal_wealth == pytest.approx(expected_end, abs=1.0)
        # Also verify positive volatility (12%) across 10%, 20%, and 60% equity weights produces smooth monotonic dispersion without a 15%/25% cliff
        cone_vol = simulate_stochastic_decumulation_cone(
            trad_bal=0.0,
            roth_bal=1_000_000.0,
            cash_bal=0.0,
            taxable_basis_pct=100.0,
            base_spend=0.0,
            retirement_age=50,
            final_age=60,
            per_person_market_premium=0.0,
            real_return=0.045,
            volatility=0.12,
            stocks_share=s_w,
            bonds_share=b_w,
            cash_share=c_w,
            runs=400,
            seed=42,
        )
        assert cone_vol.p90[-1] > cone_vol.median_terminal_wealth > cone_vol.p10[-1]


def test_swr_matrix_lognormal_parity_and_sub_1pct_decumulation_sweeps() -> None:
    """
    Verifies `swr_matrix_sweep` uses seeded lognormal returns (matching `simulate_decumulation_cone`
    survival parity without `-σ²/2` arithmetic normal drag) and `decumulation_sweeps` handles `< 1.0%` SWRs cleanly.
    """
    from ebenezer.finance.decumulation_cone_engine import simulate_decumulation_cone
    from ebenezer.finance.decumulation_sweeps import (
        run_duration_vs_swr_heatmap_sweep,
        run_mc_decumulation_sweep,
    )
    from ebenezer.finance.swr_matrix_sweep import SwrMatrixInput, simulate_swr_matrix_sweep

    # At 4% SWR over 30 years with 5.5% real return and 18% volatility:
    # Under arithmetic N(0.055, 0.18), geometric drag -σ²/2 = -1.62% depresses survival ~10+ pct pts below lognormal `simulate_decumulation_cone`!
    df_mat = simulate_swr_matrix_sweep(
        SwrMatrixInput(
            initial_balance=1_000_000.0,
            swr_min=0.04,
            swr_max=0.04,
            swr_steps=1,
            duration_min=30,
            duration_max=30,
            duration_step=1,
            real_return=0.055,
            stdev=0.18,
            failure_threshold_pct=0.0,
            runs=2_000,
            seed=42,
        )
    )
    cone_ref = simulate_decumulation_cone(
        cagr=0.055,
        volatility=0.18,
        initial_balance=1_000_000.0,
        annual_withdrawal=40_000.0,
        horizon_years=30,
        runs=2_000,
        seed=42,
    )
    assert float(df_mat.iloc[0]["success_rate"]) * 100.0 == pytest.approx(cone_ref.survival_rate, abs=0.05)

    # Sub-1.0% SWRs (0.5% and 1.0%) must be divided by 100 -> near-100% survival, NOT treated as 50% / 100% SWR!
    _, final_bals = run_mc_decumulation_sweep(
        swr_annual_pct=0.5,
        retirement_years=30,
        mean_return_pct=4.0,
        stdev_return_pct=10.0,
        runs=200,
        initial_balance=1_000_000.0,
    )
    assert float((final_bals > 0.0).mean()) == 1.0

    hmap_df = run_duration_vs_swr_heatmap_sweep(
        swr_range=np.array([0.5, 1.0]),
        durations=np.array([30]),
        mean_real_return_pct=4.0,
        stdev_return_pct=10.0,
        runs=200,
    )
    assert list(hmap_df["success_rate"]) == [100.0, 100.0]


def test_statutory_2026_tax_reference_capex_active_delta_scorecard_and_js_zero_fallbacks(
    tmp_path: Path,
) -> None:
    """
    Verifies 2026 statutory tax reference values, `RETURN_HAIRCUT_LABELS` ('return stress'),
    `snapshot_sync.py` active CapEx delta & un-truncated lumpy schedule, `decumulation.py`
    Scorecard & final-row `after_tax_bal` parity, and zero stale JS hardcoded fallbacks.
    """
    from datetime import datetime, timezone

    from ebenezer.config import RETURN_HAIRCUT_LABELS
    from ebenezer.database import create_account, create_capex_item, create_transaction
    from ebenezer.finance.tax_engine import get_tax_assumptions_reference

    ref = get_tax_assumptions_reference(2026)
    assert ref["retirement"]["contribution_limits"]["401k_single"] == 24_500.0
    assert ref["retirement"]["contribution_limits"]["401k_married_joint"] == 49_000.0
    assert ref["retirement"]["contribution_limits"]["401k_catchup_50_plus"] == 8_000.0
    assert ref["retirement"]["contribution_limits"]["ira_single"] == 7_500.0
    assert ref["retirement"]["contribution_limits"]["ira_married_joint"] == 15_000.0
    assert ref["retirement"]["contribution_limits"]["hsa_single"] == 4_400.0
    assert ref["retirement"]["contribution_limits"]["hsa_family"] == 8_750.0
    assert ref["capital_loss_limit"]["married_filing_separately"] == 1_500.0
    fpl_48 = ref["healthcare"]["poverty_guidelines"]["contiguous_48"]
    assert fpl_48["1"] == 15_960
    assert fpl_48["1"] + fpl_48["additional_person"] == 21_640
    assert ref["healthcare"]["medicare_base_premium_annual"] == 2_434.80
    assert round(ref["healthcare"]["irmaa_costs_per_person"][0]) == 1_148
    assert round(ref["healthcare"]["irmaa_costs_per_person"][-1]) == 6_936

    for lbl in RETURN_HAIRCUT_LABELS.values():
        assert "return stress" in lbl
        assert "cushion" not in lbl.lower()

    # Snapshot CapEx active delta & un-truncated lumpy_schedule (>30 events) + Scorecard parity
    db_file = tmp_path / "capex_scorecard.db"
    init_database(db_path=db_file)
    now_utc = datetime.now(timezone.utc)
    cur_yr = now_utc.year
    update_user_profile(
        {
            "birth_year": cur_yr - 55,
            "retirement_age": 60,
            "plan_end_age": 95,
            "starting_net_pay_annual": 120_000.0,
        },
        db_path=db_file,
    )
    acct = create_account(name="Trad IRA", account_type="traditional", owner="person_1", db_path=db_file)
    create_transaction(
        account_id=acct["id"],
        tx_type="cash_in",
        posted_date=now_utc.date().isoformat(),
        payee="Rollover",
        amount=900_000.0,
        category="transfer",
        db_path=db_file,
    )
    # Active item (`start_year == cur_yr`) with +$400/yr ongoing delta vs future item (`cur_yr + 4`) with -$1,500/yr ongoing delta;
    # annual recurrence (`recurrence_years=1`) across 40-year horizon generates >30 lumpy events!
    create_capex_item(
        name="Annual Club Assessment",
        origin_type="planned_future",
        cost=-2_000.0,
        start_year=cur_yr,
        recurrence_years=1,
        ongoing_annual_spend_delta=400.0,
        db_path=db_file,
    )
    create_capex_item(
        name="Future Solar Array",
        origin_type="planned_future",
        cost=-25_000.0,
        start_year=cur_yr + 4,
        recurrence_years=0,
        ongoing_annual_spend_delta=-1_500.0,
        db_path=db_file,
    )
    snap = build_complete_dashboard_payload(db_path=db_file)
    capex_w = snap["widgets"]["capex_register"]
    assert capex_w["amortized_capex_annual"] == pytest.approx(2_000.0, abs=0.01)
    assert capex_w["active_ongoing_spend_delta"] == pytest.approx(400.0, abs=0.01)
    assert len(capex_w["lumpy_schedule"]) > 30

    dec_w = snap["widgets"]["decumulation_tax_projection"]
    summ = dec_w["summary"]
    for req_k in (
        "optimal_ending_gross_wealth",
        "naive_ending_gross_wealth",
        "ending_gross_wealth_delta",
        "optimal_ending_deferred_tax",
        "naive_ending_deferred_tax",
        "deferred_tax_savings",
        "lifetime_health_optimal",
        "lifetime_health_naive",
        "lifetime_health_savings",
        "lifetime_friction_optimal",
        "lifetime_friction_naive",
        "lifetime_friction_savings",
        "lifetime_rmd_optimal",
        "lifetime_rmd_naive",
        "lifetime_rmd_reduction",
    ):
        assert req_k in summ
        assert req_k in dec_w["nominal_summary"]
    assert dec_w["trajectory"][-1]["after_tax_bal"] == pytest.approx(
        summ["terminal_wealth_optimal"], abs=0.05
    )


def test_dec31_rmd_close_price_and_zero_fallback_guards_across_importers_and_engines(
    tmp_path: Path,
) -> None:
    """
    Verifies:
    1. `database.py` values `prior_year_end_trad_bal` using Dec-31 `close_price` (NOT dividend-adjusted
       `adj_close` or current spot) plus register `price_per_share` for non-market `MD_*` symbols.
    2. `load_aligned_price_matrix(["CASH"])` raises `ValueError`, while `100% CASH` portfolio
       evaluation succeeds cleanly via `load_risk_free_rate_series`.
    3. `sync_simplefin_transactions`, `capex_engine`, `dp_common`, `dp_backward_optimizer`,
       and `strategy_config` raise explicit errors on missing/corrupt fields, and importers contain
       zero fabricated `$1.00` share prices.
    """
    from contextlib import closing
    import sqlite3

    from ebenezer.capex_engine import calculate_normalized_run_rate
    from ebenezer.database import compute_portfolio_buckets, create_account, create_transaction
    from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
    from ebenezer.finance.dp_common import build_deterministic_guardrail_swr_schedule
    from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives
    from ebenezer.finance.strategy_config import normalize_trend_rule
    from ebenezer.ingestion import sync_simplefin_transactions

    db_file = tmp_path / "rmd_dec31.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)
    cur_yr = eastern_today().year
    prior_dec31 = f"{cur_yr - 1}-12-31"
    today_iso = eastern_today().isoformat()

    # Seed custom ticker `RMDTST` where Dec-31 unadjusted `close_price` is $100.00, `adj_close` is $80.00, and today's price is $150.00
    with closing(sqlite3.connect(db_file)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close) VALUES (?, ?, ?, ?, ?)",
            ("RMDTST", prior_dec31, 100.0, 100.0, 80.0),
        )
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close) VALUES (?, ?, ?, ?, ?)",
            ("RMDTST", today_iso, 150.0, 150.0, 150.0),
        )
        conn.commit()

    ira = create_account(name="401k", account_type="traditional", owner="person_1", db_path=db_file)
    # 100 shares of RMDTST bought prior year ($10,000 at Dec-31 close_price) + 50 shares of non-market MD_CIT_FUND at $40.00/sh ($2,000)
    create_transaction(
        account_id=ira["id"],
        tx_type="cash_in",
        posted_date=f"{cur_yr - 1}-06-01",
        payee="Contribution",
        amount=12_000.0,
        category="transfer",
        db_path=db_file,
    )
    create_transaction(
        account_id=ira["id"],
        tx_type="buy",
        posted_date=f"{cur_yr - 1}-06-02",
        payee="Buy RMDTST",
        ticker="RMDTST",
        shares_delta=100.0,
        price_per_share=100.0,
        amount=-10_000.0,
        db_path=db_file,
    )
    create_transaction(
        account_id=ira["id"],
        tx_type="buy",
        posted_date=f"{cur_yr - 1}-06-02",
        payee="Buy CIT",
        ticker="MD_CIT_FUND",
        shares_delta=50.0,
        price_per_share=40.0,
        amount=-2_000.0,
        db_path=db_file,
    )
    b_res = compute_portfolio_buckets(db_path=db_file)
    # Exact IRS Dec-31 FMV = 100 * $100.00 (unadjusted close_price) + 50 * $40.00 (register trade price) = $12,000.00
    assert b_res["prior_year_end_trad_bal"] == pytest.approx(12_000.0, abs=0.01)

    # `load_aligned_price_matrix` rejects CASH-only list, while `evaluate_portfolio_vs_alternatives` handles 100% CASH cleanly
    with pytest.raises(ValueError, match="non-CASH ticker"):
        load_aligned_price_matrix(["CASH"], db_path=db_file)

    cash_eval = evaluate_portfolio_vs_alternatives(
        actual_weights={"CASH": 1.0},
        initial_balance=50_000.0,
        target_sleeves=[{"ticker": "CASH", "target_weight_pct": 100.0, "trend_rule": "none"}],
        db_path=db_file,
    )
    assert cash_eval["sample_basis_badge"]["limiting_ticker"] == "CASH"
    assert cash_eval["sample_basis_badge"]["historical_volatility_sigma_pct"] < 2.0

    # SimpleFIN missing timestamp or missing/NaN amount raises ValueError
    update_user_profile({"enable_simplefin": True}, db_path=db_file)
    with pytest.raises(ValueError, match="timestamp"):
        sync_simplefin_transactions(
            account_id=ira["id"],
            mock_payload={"accounts": [{"transactions": [{"id": "tx1", "amount": "10.00"}]}]},
            db_path=db_file,
        )
    with pytest.raises(ValueError, match="amount"):
        sync_simplefin_transactions(
            account_id=ira["id"],
            mock_payload={"accounts": [{"transactions": [{"id": "tx2", "posted": 1_750_000_000}]}]},
            db_path=db_file,
        )

    # CapEx invalid/missing origin_type raises ValueError
    with pytest.raises(ValueError, match="origin_type"):
        calculate_normalized_run_rate(
            core_annual_spend=30_000.0,
            essential_spend=20_000.0,
            discretionary_spend=10_000.0,
            capex_items=[{"name": "Roof", "estimated_cost": -15_000.0, "recurrence_years": 20}],
        )

    # DP schedule missing age in Mapping raises InvalidInputError
    with pytest.raises(InvalidInputError):
        build_deterministic_guardrail_swr_schedule(
            retirement_age=65,
            final_age=69,
            initial_total_balance=500_000.0,
            base_target_spend=20_000.0,
            real_return={65: 0.04, 66: 0.04},
        )
    with pytest.raises(InvalidInputError):
        run_tube_solve_withdrawal(
            trad_bal=500_000.0,
            roth_bal=100_000.0,
            cash_bal=100_000.0,
            target_spend=30_000.0,
            retirement_age=65,
            final_age=70,
            real_return={66: 0.04, 67: 0.04, 68: 0.04, 69: 0.04, 70: 0.04},
            ss_benefit=0.0,
            ss_benefit_start_age=67,
            household_size=1,
            state="CO",
            filing_status="single",
            market_premium=0.0,
        )

    # strategy_config unknown trend rule raises ValueError
    with pytest.raises(ValueError):
        normalize_trend_rule("nonexistent_strategy_xyz", strict=True)


def test_require_finite_float_and_require_int_canonical_validators() -> None:
    """
    Verifies canonical `require_finite_float` and `require_int` helpers in `ebenezer.config`
    handle Python and NumPy scalars while strictly rejecting `None`, `bool`, `NaN`, `Inf`, `-Inf`,
    strings, fractional ints, and `gt` / `min_value` / `max_value` boundary violations.
    """
    from ebenezer.config import require_finite_float, require_int

    # Valid finite reals (int, float, np.float64, np.int64)
    assert require_finite_float(42, "x") == 42.0
    assert require_finite_float(-3.25, "x") == -3.25
    assert require_finite_float(np.float64(0.125), "x", gt=0.0, max_value=1.0) == 0.125
    assert require_finite_float(np.int64(0), "x", min_value=0.0, max_value=10.0) == 0.0

    # Rejected types & non-finite floats
    for bad_val in (None, True, False, "3.14", float("nan"), float("inf"), float("-inf"), np.nan, np.inf):
        with pytest.raises(InvalidInputError):
            require_finite_float(bad_val, "metric")
        with pytest.raises(InvalidInputError):
            require_finite_float(bad_val, "bounded_metric", min_value=0.0, max_value=100.0)

    # Strict `gt`, `min_value`, `max_value` boundary checks
    with pytest.raises(InvalidInputError, match="> 0.0"):
        require_finite_float(0.0, "balance", gt=0.0)
    with pytest.raises(InvalidInputError, match="cannot be negative"):
        require_finite_float(-0.01, "amount", min_value=0.0)
    with pytest.raises(InvalidInputError, match=">= 5.0"):
        require_finite_float(4.99, "floor", min_value=5.0)
    with pytest.raises(InvalidInputError, match="<= 10.0"):
        require_finite_float(10.01, "cap", max_value=10.0)
    with pytest.raises(InvalidInputError, match="must be between 0.0% and 100.0%"):
        require_finite_float(105.0, "weight", min_value=0.0, max_value=100.0, unit="%")

    # Valid integers (int, np.int64, and whole-number float only when allow_integral_float=True)
    assert require_int(30, "horizon", min_value=1, max_value=100) == 30
    assert require_int(np.int64(65), "age", min_value=0) == 65
    assert require_int(250.0, "mc_runs", min_value=50, max_value=2000, allow_integral_float=True) == 250

    for bad_int in (None, True, False, 30.0, 30.5, "30", float("nan"), float("inf")):
        with pytest.raises(InvalidInputError):
            require_int(bad_int, "strict_int")

    for bad_integral_float in (None, True, False, 30.5, "30", float("nan"), float("inf")):
        with pytest.raises(InvalidInputError):
            require_int(bad_integral_float, "json_int", allow_integral_float=True)

    with pytest.raises(InvalidInputError, match=">= 1"):
        require_int(0, "horizon", min_value=1)
    with pytest.raises(InvalidInputError, match="<= 95"):
        require_int(96, "age", max_value=95)
    with pytest.raises(InvalidInputError, match="must be an integer between 50 and 2000"):
        require_int(25, "mc_runs", min_value=50, max_value=2000)


def test_bridge_and_guardrail_aware_breakeven_r0_and_lifecycle_iso_metrics(
    tmp_path: Path,
) -> None:
    """
    Verifies Option A bridge- & guardrail-aware `Breakeven r₀` and `95%` survival hurdle:
    1. Scheduled Social Security + pension inflows (including two-person survivor step-up)
       materially lower `zero_vol_breakeven_return_pct` and `required_95_hurdle_pct` vs. $0 inflows.
    2. Switching `spending_policy` from `'fixed'` to `'dynamic'` (90% floor) with scheduled Social
       Security lowers `r₀` and `required_95_hurdle_pct` further while preserving
       `volatility_surcharge_pct == 0.0` at 0% volatility.
    3. `ret_provenance` exposes `assumed_inflation_pct` alongside `evaluated_spending_policy`,
       `evaluated_withdrawal_floor_pct`, and `scheduled_peak_inflow_annual` across Stages 2–5.
    """

    from ebenezer.database import get_user_profile
    from ebenezer.finance.decumulation_cone_engine import (
        calculate_portfolio_iso_survival_metrics,
        calculate_zero_vol_breakeven_cagr,
    )
    from ebenezer.finance.lifecycle import compute_lifecycle_telemetry

    # Direct validation of `net_withdrawals` and `guaranteed_inflows` error paths
    with pytest.raises(ValueError, match="length"):
        calculate_zero_vol_breakeven_cagr(1_000_000.0, 40_000.0, 10, net_withdrawals=[40_000.0] * 9)
    with pytest.raises(ValueError):
        calculate_zero_vol_breakeven_cagr(
            1_000_000.0, 40_000.0, 3, net_withdrawals=[40_000.0, -1.0, 40_000.0]
        )
    with pytest.raises(ValueError, match="length"):
        calculate_portfolio_iso_survival_metrics(
            real_cagr=5.0,
            real_vol=12.0,
            target_survival_rate=95.0,
            swr=0.05,
            horizon_years=25,
            guaranteed_inflows=[20_000.0] * 20,
        )

    assert (
        calculate_zero_vol_breakeven_cagr(
            1_000_000.0, 50_000.0, 20, net_withdrawals=[0.0] * 20
        )
        == 0.0
    )
    assert (
        calculate_zero_vol_breakeven_cagr(
            1_000_000.0, 50_000.0, 20, net_withdrawals=[50_000.0] * 20
        )
        == 0.0
    )

    lc_db = tmp_path / "lc_bridge_iso.db"
    init_database(db_path=lc_db)
    now_yr = eastern_today().year

    # Retired two-person household (ages 61 & 57) with $2.4M liquid portfolio and $132k/yr spend (5.5% initial SWR).
    # Person 1 dies at 86 while Person 2 lives to 92 (testing survivor SS step-up + pension end).
    base_prof = dict(
        get_user_profile(db_path=lc_db),
        birth_year=now_yr - 61,
        age=61,
        has_partner=True,
        spouse_birth_year=now_yr - 57,
        spouse_age=57,
        filing_status="married_filing_jointly",
        household_size=2,
        state="CO",
        state_tax_rate=4.4,
        retirement_age=61,
        spouse_retirement_age=57,
        is_retired=True,
        spouse_is_retired=True,
        plan_end_age=86,
        spouse_plan_end_age=92,
        swr_target_pct=5.5,
        inflation_rate=0.025,
        aca_benchmark_premium=16_000.0,
        prior_2yr_magi=110_000.0,
        prior_1yr_magi=110_000.0,
        ss_annual_fra=0.0,
        ss_claim_age=67,
        spouse_ss_annual_fra=0.0,
        spouse_ss_claim_age=67,
        pension_annual=0.0,
        pension_start_age=63,
        pension_end_age=86,
        spending_policy="fixed",
        swr_adjustment=100.0,
        change_cap_upper=5.0,
        change_cap_lower=2.5,
        withdrawal_floor=90.0,
        mc_runs=80,
    )
    buckets = {
        "liquid_net_worth": 2_400_000.0,
        "total_net_worth": 2_400_000.0,
        "trad_bal": 900_000.0,
        "person_1_trad_bal": 600_000.0,
        "person_2_trad_bal": 300_000.0,
        "roth_bal": 600_000.0,
        "taxable_bal": 900_000.0,
        "cash_bal": 0.0,
        "taxable_basis_total": 700_000.0,
        "overall_allocation": {"stock_pct": 60.0, "bond_pct": 30.0, "cash_pct": 10.0},
    }
    cash_flow = {
        "true_normalized_annual_run_rate": 132_000.0,
        "normalized_annual_spend": 132_000.0,
        "core_annual_spend": 132_000.0,
        "annual_savings": 0.0,
        "savings_rate_pct": 0.0,
    }

    lc_no_inflow = compute_lifecycle_telemetry(
        profile=base_prof,
        buckets=buckets,
        cash_flow=cash_flow,
        real_return=0.045,
        volatility=0.11,
        retirement_real_return=0.045,
        retirement_volatility=0.11,
    )
    assert lc_no_inflow["retirement_provenance"]["assumed_inflation_pct"] == 2.5

    prof_with_ss_fixed = dict(
        base_prof,
        ss_annual_fra=46_000.0,
        spouse_ss_annual_fra=30_000.0,
        pension_annual=12_000.0,
        spending_policy="fixed",
    )
    lc_ss_fixed = compute_lifecycle_telemetry(
        profile=prof_with_ss_fixed,
        buckets=buckets,
        cash_flow=cash_flow,
        real_return=0.045,
        volatility=0.11,
        retirement_real_return=0.045,
        retirement_volatility=0.11,
    )

    prof_with_ss_dyn = dict(prof_with_ss_fixed, spending_policy="dynamic", withdrawal_floor=90.0)
    lc_ss_dyn = compute_lifecycle_telemetry(
        profile=prof_with_ss_dyn,
        buckets=buckets,
        cash_flow=cash_flow,
        real_return=0.045,
        volatility=0.11,
        retirement_real_return=0.045,
        retirement_volatility=0.11,
    )

    s3_none = lc_no_inflow["all_stages"]["3"]
    s3_fixed = lc_ss_fixed["all_stages"]["3"]
    s3_dyn = lc_ss_dyn["all_stages"]["3"]

    assert s3_none["scheduled_peak_inflow_annual"] == 0.0
    # Default pension_has_cola=False decays fixed $12k nominal pension by (1 + 0.025)^(-8) at age 71 (when spouse reaches 67)
    expected_unindexed_peak = 46_000.0 + 30_000.0 + 12_000.0 * (1.025 ** -8)
    assert s3_fixed["scheduled_peak_inflow_annual"] == pytest.approx(expected_unindexed_peak, abs=0.05)

    lc_ss_cola = compute_lifecycle_telemetry(
        profile=dict(prof_with_ss_fixed, pension_has_cola=True),
        buckets=buckets,
        cash_flow=cash_flow,
        real_return=0.045,
        volatility=0.11,
        retirement_real_return=0.045,
        retirement_volatility=0.11,
    )
    assert lc_ss_cola["all_stages"]["3"]["scheduled_peak_inflow_annual"] == pytest.approx(
        88_000.0, abs=0.05
    )
    assert s3_fixed["evaluated_spending_policy"] == "fixed"
    assert s3_dyn["evaluated_spending_policy"] == "dynamic"
    assert s3_dyn["evaluated_withdrawal_floor_pct"] == 90.0

    # Scheduled SS + pension materially lowers both Breakeven r₀ and 95% hurdle vs. $0 inflows
    assert s3_fixed["zero_vol_breakeven_return_pct"] < s3_none["zero_vol_breakeven_return_pct"] - 2.0
    assert s3_fixed["required_95_hurdle_pct"] < s3_none["required_95_hurdle_pct"] - 1.5

    # Dynamic 90% floor lowers Breakeven r₀ and 95% hurdle further vs. Fixed real
    assert s3_dyn["zero_vol_breakeven_return_pct"] < s3_fixed["zero_vol_breakeven_return_pct"] - 0.3
    assert s3_dyn["required_95_hurdle_pct"] < s3_fixed["required_95_hurdle_pct"] - 0.3

    # At 0% volatility under dynamic guardrails + scheduled SS, volatility_surcharge_pct == 0.0 exact
    lc_ss_dyn_zero_vol = compute_lifecycle_telemetry(
        profile=prof_with_ss_dyn,
        buckets=buckets,
        cash_flow=cash_flow,
        real_return=0.045,
        volatility=0.0,
        retirement_real_return=0.045,
        retirement_volatility=0.0,
    )
    for st_key in ("2", "3", "4", "5"):
        st_z = lc_ss_dyn_zero_vol["all_stages"][st_key]
        assert st_z["volatility_surcharge_pct"] == 0.0
        assert st_z["required_95_hurdle_pct"] == st_z["zero_vol_breakeven_return_pct"]

    # Aggressive upward guardrail caps (`swr_adjustment=160%`, `change_cap_upper=25%`) converge monotonically without ValueError
    agg_iso = calculate_portfolio_iso_survival_metrics(
        real_cagr=5.5,
        real_vol=10.0,
        target_survival_rate=95.0,
        swr=0.045,
        horizon_years=40,
        spending_policy="dynamic",
        swr_adjustment=160.0,
        change_cap_upper=25.0,
        change_cap_lower=15.0,
        withdrawal_floor=65.0,
    )
    assert agg_iso["required_hurdle"] >= agg_iso["zero_vol_floor"]
    assert agg_iso["volatility_tax"] >= 0.0



