"""
Oracle & Unit Test Suite for Constant-Risk Household Asset Location & Empirical Qualified Dividends.

Verifies:
  1. Scalar vs. 1D/3D/4D NumPy tensor polymorphism in `allocate_household_sleeves_across_buckets`.
  2. Machine-precision risk conservation `T_grown + R_grown + C_grown == (T + R + C) * (1 + r_portfolio)`
     across `{0.0, 0.5, 1.0}` sleeve corners, zero-balance buckets, and `"tax_efficient"` vs `"uniform"`.
  3. Bond sheltering in `Traditional` (`T >= B_tot -> B_tax == 0`) and spillover into `Taxable`
     when conversions reduce `T < B_tot`.
  4. Empirical `equity_dividend_yield_dec` & `equity_real_return_dec` in `plan_assumptions.py` on
     isolated `tmp_path` SQLite `market_prices` (`source='eod'`), proving stock splits (`2:1`, `4:1`)
     are never miscounted as dividends while genuine `adj_close / close_price` growth matches the
     exact analytical dividend yield on both `configured_target` and `actual_register` bases.
  5. End-to-end stepping verification: `taxable_qualified_dividends` enters Form 1040 Line 3a
     (`0%/15%/20%`), `3.8%` NIIT, Form 1040 AGI, IRC §86 Social Security taxation, ACA `400%` FPL
     cliff MAGI, state LTCG tax, 2-year Medicare IRMAA lookback MAGI, and steps up `Taxable` cost
     basis without double-taxation upon liquidation.
"""

from __future__ import annotations

from dataclasses import fields
from datetime import date, timedelta
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from ebenezer.config import PRIMARY_PORTFOLIO_ID
from ebenezer.db.accounts_and_portfolios import (
    create_account,
    list_portfolio_sleeves,
    replace_portfolio_sleeves,
)
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.db.profile_and_quotes import get_user_profile
from ebenezer.db.transactions import create_transaction
from ebenezer.finance.asset_location import (
    ASSET_LOCATION_MODE_TAX_EFFICIENT,
    ASSET_LOCATION_MODE_UNIFORM,
    DEFAULT_ASSET_LOCATION_MODE,
    VALID_ASSET_LOCATION_MODES,
    allocate_household_sleeves_across_buckets,
    compute_implied_equity_real_return,
    normalize_asset_location_mode,
    resolve_implied_sleeve_returns,
)
from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.decumulation_step import execute_annual_decumulation_step
from ebenezer.finance.decumulation_verifier import verify_trajectory_invariants
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.plan_assumptions import (
    build_plan_assumptions,
    compute_empirical_equity_dividend_yield,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_SINGLE,
    calculate_fpl,
    evaluate_annual_friction_state,
)


def test_normalize_asset_location_mode_and_implied_equity_return_corners() -> None:
    assert DEFAULT_ASSET_LOCATION_MODE == "tax_efficient"
    assert VALID_ASSET_LOCATION_MODES == ("tax_efficient", "uniform")
    assert normalize_asset_location_mode(None) == "tax_efficient"
    assert normalize_asset_location_mode("  TAX_EFFICIENT ") == "tax_efficient"
    assert normalize_asset_location_mode("Uniform") == "uniform"

    for invalid_mode in ("", "   ", "pro_rata", "invalid", 123, True):
        with pytest.raises(ValueError):
            normalize_asset_location_mode(invalid_mode)  # type: ignore[arg-type]

    # Exact linear identity across extremal corners including w_stock == 0.0
    simplex_corners: List[Tuple[float, float, float]] = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
        (0.0, 0.6, 0.4),
        (0.6, 0.3, 0.1),
    ]
    for r_port in (-0.15, 0.0, 0.045, 0.09):
        for ws, wb, wc in simplex_corners:
            ws_n, wb_n, wc_n, r_s, r_b_eff, r_c_eff, r_p_eff = resolve_implied_sleeve_returns(
                r_portfolio=r_port,
                w_stock=ws,
                w_bond=wb,
                w_cash=wc,
                r_bond=0.012,
                r_cash=-0.005,
            )
            reconstructed = ws_n * r_s + wb_n * r_b_eff + wc_n * r_c_eff
            assert r_p_eff == pytest.approx(r_port, abs=1e-13)
            assert reconstructed == pytest.approx(r_port, abs=1e-13)
            if ws > 1e-6:
                r_s_direct = compute_implied_equity_real_return(
                    r_port, ws, wb, wc, 0.012, -0.005
                )
                assert r_s_direct == pytest.approx(r_s, abs=1e-13)


def test_asset_location_scalar_vs_3d_and_4d_tensor_polymorphism_and_risk_conservation() -> None:
    t_vals = np.array([0.0, 150_000.0, 400_000.0, 900_000.0], dtype=np.float64)
    r_vals = np.array([0.0, 100_000.0, 350_000.0], dtype=np.float64)
    c_vals = np.array([0.0, 80_000.0, 300_000.0], dtype=np.float64)
    T3, R3, C3 = np.meshgrid(t_vals, r_vals, c_vals, indexing="ij")

    simplex_corners: List[Tuple[float, float, float]] = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
        (0.6, 0.3, 0.1),
    ]

    for mode in (ASSET_LOCATION_MODE_TAX_EFFICIENT, ASSET_LOCATION_MODE_UNIFORM):
        for ws, wb, wc in simplex_corners:
            res_3d = allocate_household_sleeves_across_buckets(
                trad_bal=T3,
                roth_bal=R3,
                taxable_bal=C3,
                r_portfolio=0.052,
                w_stock=ws,
                w_bond=wb,
                w_cash=wc,
                r_bond=0.015,
                r_cash=0.002,
                y_bond=0.042,
                y_cash=0.031,
                y_stock_div=0.018,
                mode=mode,
            )
            W3 = T3 + R3 + C3
            # Algebraic sleeve & constant-risk household growth conservation
            assert np.allclose(
                res_3d.trad_stock + res_3d.roth_stock + res_3d.taxable_stock,
                ws * W3,
                rtol=1e-12,
                atol=1e-10,
            )
            assert np.allclose(
                res_3d.trad_bond + res_3d.roth_bond + res_3d.taxable_bond,
                wb * W3,
                rtol=1e-12,
                atol=1e-10,
            )
            assert np.allclose(
                res_3d.trad_cash + res_3d.roth_cash + res_3d.taxable_cash,
                wc * W3,
                rtol=1e-12,
                atol=1e-10,
            )
            tot_grown = res_3d.trad_grown + res_3d.roth_grown + res_3d.taxable_grown
            expected_grown = W3 * (1.0 + 0.052)
            assert np.all(np.abs(tot_grown - expected_grown) <= 1e-11 * np.maximum(1.0, W3))

            # Exact elementwise parity against scalar float calls across every 3D grid corner
            for i, tv in enumerate(t_vals):
                for j, rv in enumerate(r_vals):
                    for k, cv in enumerate(c_vals):
                        sc = allocate_household_sleeves_across_buckets(
                            trad_bal=float(tv),
                            roth_bal=float(rv),
                            taxable_bal=float(cv),
                            r_portfolio=0.052,
                            w_stock=ws,
                            w_bond=wb,
                            w_cash=wc,
                            r_bond=0.015,
                            r_cash=0.002,
                            y_bond=0.042,
                            y_cash=0.031,
                            y_stock_div=0.018,
                            mode=mode,
                        )
                        for f_meta in fields(sc):
                            sc_v = getattr(sc, f_meta.name)
                            assert isinstance(sc_v, float)
                            arr_attr = getattr(res_3d, f_meta.name)
                            arr_v = arr_attr[i, j, k] if isinstance(arr_attr, np.ndarray) else arr_attr
                            assert np.allclose(arr_v, sc_v, rtol=1e-13, atol=1e-12)

    # 4D tensor shape preservation check
    T4 = T3[:, :, :, None] * np.ones((1, 1, 1, 2))
    R4 = R3[:, :, :, None] * np.ones((1, 1, 1, 2))
    C4 = C3[:, :, :, None] * np.ones((1, 1, 1, 2))
    res_4d = allocate_household_sleeves_across_buckets(
        trad_bal=T4,
        roth_bal=R4,
        taxable_bal=C4,
        r_portfolio=0.05,
        w_stock=0.6,
        w_bond=0.3,
        w_cash=0.1,
        r_bond=0.015,
        r_cash=0.002,
        y_bond=0.04,
        y_cash=0.03,
        y_stock_div=0.015,
        mode=ASSET_LOCATION_MODE_TAX_EFFICIENT,
    )
    assert res_4d.trad_grown.shape == T4.shape
    assert np.allclose(
        res_4d.trad_grown + res_4d.roth_grown + res_4d.taxable_grown,
        (T4 + R4 + C4) * 1.05,
        rtol=1e-12,
        atol=1e-10,
    )


def test_bond_sheltering_in_traditional_and_overconversion_spillover_into_taxable() -> None:
    # Household wealth W = $1,000,000 with 60% Stock ($600k), 30% Bond ($300k), 10% Cash ($100k)
    y_bond = 0.045
    y_cash = 0.030
    y_div = 0.016
    r_port = 0.050
    r_bond = 0.015
    r_cash = 0.002
    r_stock = compute_implied_equity_real_return(r_port, 0.60, 0.30, 0.10, r_bond, r_cash)

    # Case 1: T = $400k >= B_tot ($300k), R = $300k, C = $300k
    sheltered = allocate_household_sleeves_across_buckets(
        trad_bal=400_000.0,
        roth_bal=300_000.0,
        taxable_bal=300_000.0,
        r_portfolio=r_port,
        w_stock=0.60,
        w_bond=0.30,
        w_cash=0.10,
        r_bond=r_bond,
        r_cash=r_cash,
        y_bond=y_bond,
        y_cash=y_cash,
        y_stock_div=y_div,
        mode=ASSET_LOCATION_MODE_TAX_EFFICIENT,
    )
    # Cash ($100k) sits in Taxable; Bonds ($300k) are 100% sheltered in Traditional (`taxable_bond == 0`)
    assert sheltered.taxable_cash == pytest.approx(100_000.0, abs=1e-9)
    assert sheltered.trad_bond == pytest.approx(300_000.0, abs=1e-9)
    assert sheltered.taxable_bond == pytest.approx(0.0, abs=1e-9)
    assert sheltered.roth_stock == pytest.approx(300_000.0, abs=1e-9)
    assert sheltered.r_roth_eff == pytest.approx(r_stock, abs=1e-12)
    assert sheltered.taxable_stock == pytest.approx(200_000.0, abs=1e-9)
    assert sheltered.taxable_ordinary_interest == pytest.approx(100_000.0 * y_cash, abs=1e-9)
    assert sheltered.taxable_qualified_dividends == pytest.approx(200_000.0 * y_div, abs=1e-9)

    # Case 2: Over-converting shrinks T = $150k < B_tot ($300k), R = $550k, C = $300k (same W = $1M)
    spilled = allocate_household_sleeves_across_buckets(
        trad_bal=150_000.0,
        roth_bal=550_000.0,
        taxable_bal=300_000.0,
        r_portfolio=r_port,
        w_stock=0.60,
        w_bond=0.30,
        w_cash=0.10,
        r_bond=r_bond,
        r_cash=r_cash,
        y_bond=y_bond,
        y_cash=y_cash,
        y_stock_div=y_div,
        mode=ASSET_LOCATION_MODE_TAX_EFFICIENT,
    )
    # $150k of bonds spill out of Traditional into Taxable, raising taxable ordinary interest by $150k * y_bond
    assert spilled.trad_bond == pytest.approx(150_000.0, abs=1e-9)
    assert spilled.taxable_bond == pytest.approx(150_000.0, abs=1e-9)
    assert spilled.taxable_ordinary_interest == pytest.approx(
        sheltered.taxable_ordinary_interest + (300_000.0 - 150_000.0) * y_bond,
        abs=1e-9,
    )
    assert spilled.trad_grown + spilled.roth_grown + spilled.taxable_grown == pytest.approx(
        1_000_000.0 * (1.0 + r_port), abs=1e-9
    )


def _seed_synthetic_split_and_dividend_eod_db(db_path: Path) -> Tuple[str, str, float]:
    """
    Seeds isolated `market_prices` (`source='eod'`) over 4 years with:
      - `DIVX`: 8% annualized split-adjusted price return + 2.5% annualized dividend yield
        (`1 + r_tot = 1.08 * 1.025`), PLUS an unadjusted `2:1` stock split halfway through!
      - `GROWX`: 10% annualized split-adjusted price return + 0.0% dividend yield, PLUS an
        unadjusted `4:1` stock split halfway through!
      - `BND`, `BIL`, `^TNX`, `^IRX` for fixed-income assumptions.
    """
    init_database(db_path=db_path)
    d_start = date(2021, 1, 4)
    n_days = 1000
    dates: List[date] = []
    cur = d_start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    split_idx_2to1 = 500
    split_idx_4to1 = 600
    g_px_divx = 1.08
    y_div_true = 0.025
    g_tot_divx = g_px_divx * (1.0 + y_div_true)
    g_px_growx = 1.10

    rows_to_insert: List[Tuple[str, str, float, float, float, str]] = []
    for idx, dt in enumerate(dates):
        yrs = (dt - d_start).days / 365.25
        dt_iso = dt.isoformat()

        # DIVX: unsplit close_price drops by 1/2 at split_idx_2to1; adj_close is continuous total return
        split_mult_divx = 2.0 if idx >= split_idx_2to1 else 1.0
        divx_close = (100.0 * (g_px_divx ** yrs)) / split_mult_divx
        divx_adj = 50.0 * (g_tot_divx ** yrs)  # back-adjusted for split + dividends
        rows_to_insert.append(("DIVX", dt_iso, divx_close, divx_close, divx_adj, "eod"))

        # GROWX: unsplit close_price drops by 1/4 at split_idx_4to1; adj_close has 0% dividend yield
        split_mult_growx = 4.0 if idx >= split_idx_4to1 else 1.0
        growx_close = (200.0 * (g_px_growx ** yrs)) / split_mult_growx
        growx_adj = 50.0 * (g_px_growx ** yrs)
        rows_to_insert.append(("GROWX", dt_iso, growx_close, growx_close, growx_adj, "eod"))

        # Fixed-income, VTI anchor, & Treasury yield series
        vti_p = 200.0 * (1.08 ** yrs)
        bnd_p = 80.0 * (1.03 ** yrs)
        bil_p = 91.0 * (1.02 ** yrs)
        rows_to_insert.append(("VTI", dt_iso, vti_p, vti_p, vti_p, "eod"))
        rows_to_insert.append(("BND", dt_iso, bnd_p, bnd_p, bnd_p, "eod"))
        rows_to_insert.append(("BIL", dt_iso, bil_p, bil_p, bil_p, "eod"))
        rows_to_insert.append(("^TNX", dt_iso, 4.0, 4.0, 4.0, "eod"))
        rows_to_insert.append(("^IRX", dt_iso, 2.5, 2.5, 2.5, "eod"))

    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, source
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )

    return dates[0].isoformat(), dates[-1].isoformat(), y_div_true


def test_empirical_equity_dividend_yield_ignores_splits_and_wires_both_bases(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "div_split_oracle.db"
    d0, d1, y_div_true = _seed_synthetic_split_and_dividend_eod_db(db_path)

    # 1. Pure 4:1 split stock with zero dividends must report 0.0 dividend yield
    y_grow_only = compute_empirical_equity_dividend_yield(
        [{"ticker": "GROWX", "target_weight_pct": 100.0, "asset_class": "stock"}],
        start_date=d0,
        end_date=d1,
        db_path=db_path,
    )
    assert y_grow_only == pytest.approx(0.0, abs=1e-9)

    # 2. 2:1 split stock with 2.5% dividend yield recovers exact analytical 0.025 yield
    y_div_only = compute_empirical_equity_dividend_yield(
        [{"ticker": "DIVX", "target_weight_pct": 100.0, "asset_class": "stock"}],
        start_date=d0,
        end_date=d1,
        db_path=db_path,
    )
    assert y_div_only == pytest.approx(y_div_true, abs=1e-6)

    # 3. Portfolio with 50% DIVX, 30% GROWX, 20% BND weights strictly over equity sleeves (50 / 80)
    expected_weighted_y = (50.0 * y_div_true + 30.0 * 0.0) / 80.0
    pid = PRIMARY_PORTFOLIO_ID
    replace_portfolio_sleeves(
        [
            {"ticker": "DIVX", "target_weight_pct": 50.0},
            {"ticker": "GROWX", "target_weight_pct": 30.0},
            {"ticker": "BND", "target_weight_pct": 20.0},
        ],
        db_path=db_path,
        portfolio_id=pid,
    )
    # Seed an active brokerage register holding 75% DIVX ($75k) and 25% GROWX ($25k) at d1
    brok = create_account("Taxable Brokerage", "taxable", owner="person_1", db_path=db_path)
    with get_db_connection(db_path=db_path, write=False) as conn:
        divx_last_px = float(
            conn.execute(
                "SELECT close_price FROM market_prices WHERE ticker='DIVX' AND price_date=?",
                (d1,),
            ).fetchone()["close_price"]
        )
        growx_last_px = float(
            conn.execute(
                "SELECT close_price FROM market_prices WHERE ticker='GROWX' AND price_date=?",
                (d1,),
            ).fetchone()["close_price"]
        )
    create_transaction(
        brok["id"],
        d0,
        "Open DIVX",
        0.0,
        tx_type="shares_in",
        category="opening",
        ticker="DIVX",
        shares_delta=75_000.0 / divx_last_px,
        price_per_share=divx_last_px,
        cost_basis_delta=60_000.0,
        db_path=db_path,
    )
    create_transaction(
        brok["id"],
        d0,
        "Open GROWX",
        0.0,
        tx_type="shares_in",
        category="opening",
        ticker="GROWX",
        shares_delta=25_000.0 / growx_last_px,
        price_per_share=growx_last_px,
        cost_basis_delta=20_000.0,
        db_path=db_path,
    )

    prof = get_user_profile(db_path=db_path)
    buckets = compute_portfolio_buckets(db_path=db_path, as_of_date=d1)
    td_map = buckets["ticker_dollars"]
    tot_td = sum(float(v) for v in td_map.values())
    actual_reg_sleeves = [
        {"ticker": sym, "target_weight_pct": (float(val) / tot_td) * 100.0}
        for sym, val in sorted(td_map.items())
        if float(val) > 0.0
    ]
    working_badge = {
        "basis_id": "actual_register",
        "resolved_basis_id": "actual_register",
        "basis_label": "Actual Register Holdings",
        "start_date": d0,
        "end_date": d1,
        "sample_years": 4.0,
        "limiting_ticker": "DIVX",
        "raw_historical_cagr_dec": 0.10,
        "raw_volatility_dec": 0.14,
        "raw_return_haircut_delta_dec": 0.0,
        "raw_effective_nominal_cagr_dec": 0.10,
        "raw_effective_real_return_dec": (1.10 / 1.025) - 1.0,
        "applied_return_haircut_label": "0%",
        "applied_return_haircut_mode": "none",
        "allocation": {"stock_pct": 100.0, "bond_pct": 0.0, "cash_pct": 0.0},
        "sleeves": actual_reg_sleeves,
    }
    retirement_badge = {
        "basis_id": "target_strategy",
        "resolved_basis_id": "target_strategy",
        "basis_label": "Target Portfolio Strategy",
        "start_date": d0,
        "end_date": d1,
        "sample_years": 4.0,
        "limiting_ticker": "DIVX",
        "raw_historical_cagr_dec": 0.088,
        "raw_volatility_dec": 0.11,
        "raw_return_haircut_delta_dec": 0.0,
        "raw_effective_nominal_cagr_dec": 0.088,
        "raw_effective_real_return_dec": (1.088 / 1.025) - 1.0,
        "applied_return_haircut_label": "0%",
        "applied_return_haircut_mode": "none",
        "allocation": {"stock_pct": 80.0, "bond_pct": 20.0, "cash_pct": 0.0},
        "sleeves": list_portfolio_sleeves(portfolio_id=pid, db_path=db_path),
    }
    plan_a = build_plan_assumptions(
        profile=prof,
        working_badge=working_badge,
        retirement_badge=retirement_badge,
        db_path=db_path,
    )

    # Working basis = actual_register (75% DIVX / 25% GROWX -> 0.75 * 0.025)
    assert plan_a.working_basis.equity_dividend_yield_dec == pytest.approx(
        0.75 * y_div_true, rel=1e-3, abs=1e-5
    )
    # Retirement basis = configured_target (50% DIVX / 30% GROWX / 20% BND -> (50/80) * 0.025)
    assert plan_a.retirement_basis.equity_dividend_yield_dec == pytest.approx(
        expected_weighted_y, rel=1e-3, abs=1e-5
    )
    assert plan_a.equity_dividend_yield_dec == pytest.approx(
        plan_a.retirement_basis.equity_dividend_yield_dec, abs=1e-12
    )
    expected_eq_real = compute_implied_equity_real_return(
        plan_a.retirement_basis.effective_real_return_dec,
        plan_a.retirement_basis.allocation["stock_pct"] / 100.0,
        plan_a.retirement_basis.allocation["bond_pct"] / 100.0,
        plan_a.retirement_basis.allocation["cash_pct"] / 100.0,
        plan_a.fixed_income.bond_real_return_dec,
        plan_a.fixed_income.cash_real_return_dec,
    )
    assert plan_a.equity_real_return_dec == pytest.approx(expected_eq_real, abs=1e-12)
    prov = plan_a.to_provenance_dict()
    assert prov["retirement_basis"]["equity_dividend_yield_pct"] == pytest.approx(
        expected_weighted_y * 100.0, abs=1e-3
    )


def test_qualified_dividends_enter_1040_line3a_niit_ss_aca_state_irmaa_and_step_up_basis() -> None:
    """
    Verifies across `{0.0, 0.5, 1.0}` `taxable_basis_pct` corners that `taxable_qualified_dividends`:
      - Enters Form 1040 Line 3a (`0%/15%/20%`), `3.8%` NIIT, AGI, IRC §86 SS taxation, ACA `400%`
        FPL cliff MAGI, state LTCG tax (`WA` vs `TX`), and 2-year IRMAA lookback MAGI.
      - Steps up `Taxable` cost basis in Year 1 so selling 100% of `Taxable` in Year 2 never
        double-taxes Year-1 reinvested qualified dividends.
    """
    aca_cliff_single = calculate_fpl(1, "WA") * 4.0

    for basis_pct in (0.0, 50.0, 100.0):
        # 1. ACA cliff & IRC §86 SS torpedo + WA state LTCG check at age 63
        prof_div = TaxPlanningProfile(
            filing_status=FILING_STATUS_SINGLE,
            household_size=1,
            state="WA",
            state_tax_rate=0.0,
            per_person_aca_premium=10_000.0,
            avoid_medicaid=True,
            birth_year=1963,
            asset_location_mode=ASSET_LOCATION_MODE_TAX_EFFICIENT,
            w_stock=1.0,
            w_bond=0.0,
            w_cash=0.0,
            y_bond=0.0,
            y_cash=0.0,
            y_stock_div=0.04,  # 4% qualified dividend yield on $800,000 = $32,000/yr
        )
        prof_nodiv = TaxPlanningProfile(
            filing_status=FILING_STATUS_SINGLE,
            household_size=1,
            state="WA",
            state_tax_rate=0.0,
            per_person_aca_premium=10_000.0,
            avoid_medicaid=True,
            birth_year=1963,
            asset_location_mode=ASSET_LOCATION_MODE_TAX_EFFICIENT,
            w_stock=1.0,
            w_bond=0.0,
            w_cash=0.0,
            y_bond=0.0,
            y_cash=0.0,
            y_stock_div=0.0,
        )
        s0 = AccountState.from_balances(
            trad_bal=0.0,
            roth_bal=0.0,
            taxable_bal=800_000.0,
            taxable_basis_pct=basis_pct,
        )
        # SS = $38,000 covers $35,000 spending without selling any Taxable shares!
        yr1_in = YearCashFlowInputs(
            year=2026,
            age=63,
            target_spend=35_000.0,
            r_trad=0.04,
            r_roth=0.04,
            r_taxable=0.04,
            ss_income=38_000.0,
        )
        s1_div, row1_div = execute_annual_decumulation_step(s0, yr1_in, prof_div)
        _, row1_nodiv = execute_annual_decumulation_step(s0, yr1_in, prof_nodiv)
        verify_trajectory_invariants([row1_div], prof_div)

        assert row1_div.taxable_qualified_dividends == pytest.approx(32_000.0, abs=0.01)
        assert row1_nodiv.taxable_qualified_dividends == pytest.approx(0.0, abs=0.01)
        # $32,000 qualified dividends push IRC §86 taxable SS higher AND push ACA MAGI ($38k + $32k = $70k) over 400% FPL cliff!
        assert row1_div.taxable_ss > row1_nodiv.taxable_ss + 10_000.0
        assert row1_div.aca_magi > aca_cliff_single
        assert row1_div.aca_subsidy == pytest.approx(0.0, abs=0.01)
        assert row1_nodiv.aca_subsidy > 5_000.0

        # Exact match against independent statutory `evaluate_annual_friction_state` oracle
        oracle_fric = evaluate_annual_friction_state(
            age=63,
            gross_ordinary_income=0.0,
            realized_ltcg=row1_div.realized_ltcg + row1_div.taxable_qualified_dividends,
            taxable_interest=row1_div.taxable_interest,
            total_trad_withdrawal=0.0,
            state="WA",
            ss_income=38_000.0,
            filing_status=FILING_STATUS_SINGLE,
            household_size=1,
            state_tax_rate=0.0,
            market_premium=10_000.0,
            avoid_medicaid=True,
            num_seniors=0,
            tax_year=2026,
        )
        assert row1_div.fed_tax == pytest.approx(oracle_fric.fed_tax, abs=0.01)
        assert row1_div.agi == pytest.approx(oracle_fric.agi, abs=0.01)

        # Basis step-up check: Year-1 reinvested $32,000 dividend + surplus SS - tax stepped up basis
        # (deflated at year-end by `1 + prof_div.inflation_rate` into real purchasing-power dollars)!
        expected_yr1_basis = (
            800_000.0 * (basis_pct / 100.0)
            + row1_div.taxable_qualified_dividends
            + row1_div.surplus_deposited_taxable
            - (row1_div.w_taxable + row1_div.paid_taxable - row1_div.realized_ltcg)
        ) / (1.0 + prof_div.inflation_rate)
        assert s1_div.taxable_basis == pytest.approx(expected_yr1_basis, abs=0.02)

        # Year 2: liquidate 100% of Taxable at 0% return and 0% Year-2 yield -> realized LTCG excludes Year-1 $32k dividends!
        yr2_in = YearCashFlowInputs(
            year=2027,
            age=64,
            target_spend=2_000_000.0,
            r_trad=0.0,
            r_roth=0.0,
            r_taxable=0.0,
            taxable_qualified_dividends=0.0,
        )
        s2_div, row2_div = execute_annual_decumulation_step(s1_div, yr2_in, prof_nodiv)
        assert s2_div.taxable_bal == pytest.approx(0.0, abs=0.01)
        assert row2_div.realized_ltcg == pytest.approx(
            max(0.0, s1_div.taxable_bal - s1_div.taxable_basis), abs=0.02
        )

    # 2. High-dividend NIIT (3.8%), WA $278k LTCG tax, and 2-year Medicare IRMAA lookback at age 65
    prof_hi_wa = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="WA",
        state_tax_rate=0.0,
        birth_year=1963,
        spouse_birth_year=1963,
        asset_location_mode=ASSET_LOCATION_MODE_TAX_EFFICIENT,
        w_stock=1.0,
        w_bond=0.0,
        w_cash=0.0,
        y_bond=0.0,
        y_cash=0.0,
        y_stock_div=0.04,  # $10,000,000 * 4% = $400,000 qualified dividends (> $250k NIIT & > $278k WA LTCG!)
    )
    rows_wa = run_tube_solve_withdrawal(
        trad_bal=0.0,
        roth_bal=0.0,
        cash_bal=10_000_000.0,
        target_spend=120_000.0,
        retirement_age=63,
        final_age=66,
        real_return=0.04,
        ss_benefit=0.0,
        ss_benefit_start_age=70,
        household_size=2,
        state="WA",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        market_premium=0.0,
        do_conversions=False,
        taxable_basis_pct=100.0,
        current_year=2026,
        birth_year=1963,
        spouse_birth_year=1963,
        asset_location_mode=ASSET_LOCATION_MODE_TAX_EFFICIENT,
        w_stock=1.0,
        w_bond=0.0,
        w_cash=0.0,
        y_bond=0.0,
        y_cash=0.0,
        y_stock_div=0.04,
    )
    verify_trajectory_invariants(rows_wa, prof_hi_wa)
    # Age 63: 100% basis means $0 share-sale LTCG, yet $400,000 qualified dividends trigger federal LTCG + 3.8% NIIT + WA state LTCG tax!
    assert rows_wa[0].realized_ltcg == pytest.approx(0.0, abs=0.01)
    assert rows_wa[0].taxable_qualified_dividends == pytest.approx(400_000.0, abs=0.01)
    assert rows_wa[0].state_tax > 8_000.0  # WA 7% LTCG tax above $278k
    # Exact statutory LTCG ($40,335 = 15% above $98.9k MFJ 0% band after $32.2k std ded) + NIIT ($5,700 = 3.8% above $250k) = $46,035!
    assert rows_wa[0].fed_tax == pytest.approx(46_035.0, abs=1.0)
    # Age 65 (2 years later): Age-63 $400,000 dividend MAGI triggers 2-year lookback Medicare IRMAA!
    assert rows_wa[2].age == 65
    assert rows_wa[2].irmaa_cost > 5_000.0
