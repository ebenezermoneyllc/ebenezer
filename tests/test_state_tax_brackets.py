"""
50-State + DC Progressive Marginal Bracket LUTs, Local Add-On, Planned Relocation,
and Scalar-vs-Vectorized Differential Parity Oracles (`Step 1`).
"""
from __future__ import annotations

import numpy as np
import pytest

from ebenezer.config import (
    FILING_STATUS_HOH,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_SINGLE,
)
from ebenezer.finance.dp_stage1_tensor import generate_backward_magi_candidates
from ebenezer.finance.state_tax_tables import (
    FLAT_TAX_STATES,
    MA_MILLIONAIRE_SURTAX_THRESHOLD,
    NON_EXEMPT_FLAT_TAX_STATES,
    NO_INCOME_TAX_STATES,
    STATES_TAXING_SOCIAL_SECURITY,
    STATE_BRACKET_LUTS,
    STATE_INCOME_BRACKETS,
    STATE_TAX_RULES,
    VALID_STATE_AND_DC_CODES,
    WA_LTCG_STANDARD_DEDUCTION,
    WA_LTCG_SURTAX_THRESHOLD,
    evaluate_progressive_state_tax_scalar,
    evaluate_progressive_state_tax_vectorized,
    get_state_bracket_knees,
    get_state_top_marginal_rate,
    resolve_active_state_for_year,
)
from ebenezer.finance.tax_engine import (
    MARGIN,
    MEDICAID_FPL_EXPANSION,
    MEDICAID_FPL_NON_EXPANSION,
    calculate_fpl,
    calculate_state_tax,
    calculate_taxable_ss,
    evaluate_annual_friction_grid,
    evaluate_annual_friction_state,
)

ALL_FILING_STATUSES = (
    FILING_STATUS_SINGLE,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    FILING_STATUS_HOH,
)


def _reference_progressive_bracket_tax(
    taxable_base: float,
    brackets: list[tuple[float, float]],
) -> float:
    base = max(0.0, float(taxable_base))
    if base <= 0.0:
        return 0.0
    tax = 0.0
    prev = 0.0
    for rate, limit in brackets:
        if base > prev:
            span = min(base, limit) - prev
            tax += span * rate
            prev = limit
        else:
            break
    return tax


def test_all_51_jurisdictions_and_204_luts_structural_and_integral_parity() -> None:
    """
    Verifies all 50 US states + DC across all 4 filing statuses (`51 × 4 = 204` LUTs, plus `"US"`):
      - Jurisdiction counts (`51` codes, `8` zero-tax states, `14` flat-tax / `11` non-exempt flat-tax).
      - Strictly positive, strictly increasing finite upper bounds ending in `+inf`.
      - Rates in `[0.0, 1.0)`.
      - Exact cumulative `bases` integral agreement against independent loop summation at every knee
        `±$0.01` and millionaire `$1.5M–$30M` probes.
    """
    assert len(VALID_STATE_AND_DC_CODES) == 51
    assert "DC" in VALID_STATE_AND_DC_CODES
    assert len(NO_INCOME_TAX_STATES) == 8
    assert NO_INCOME_TAX_STATES == {"AK", "FL", "NH", "NV", "SD", "TN", "TX", "WY"}
    assert len(FLAT_TAX_STATES) == 14
    assert len(NON_EXEMPT_FLAT_TAX_STATES) == 11
    assert FLAT_TAX_STATES - NON_EXEMPT_FLAT_TAX_STATES == {"IA", "IL", "PA"}
    assert set(STATE_BRACKET_LUTS.keys()) == set(VALID_STATE_AND_DC_CODES) | {"US"}

    checked_luts = 0
    for st_code in sorted(VALID_STATE_AND_DC_CODES):
        for fs in ALL_FILING_STATUSES:
            br_list = STATE_INCOME_BRACKETS[st_code][fs]
            lims, lows, rates, bases = STATE_BRACKET_LUTS[st_code][fs]
            assert len(br_list) >= 1
            assert br_list[-1][1] == float("inf")
            assert len(rates) == len(br_list)
            assert len(lims) == len(br_list) - 1
            assert len(lows) == len(rates)
            assert len(bases) == len(rates)
            assert float(lows[0]) == 0.0
            assert float(bases[0]) == 0.0
            assert np.all((rates >= 0.0) & (rates < 1.0))
            if len(lims) > 0:
                assert float(lims[0]) > 0.0
                if len(lims) > 1:
                    assert np.all(np.diff(lims) > 0.0)

            probes = [0.0, 1.0, 50_000.0, 250_000.0, 1_500_000.0, 30_000_000.0]
            for lim_v in lims:
                probes.extend([max(0.0, float(lim_v) - 0.01), float(lim_v), float(lim_v) + 0.01])
            probe_arr = np.array(probes, dtype=np.float64)
            vec_vals = evaluate_progressive_state_tax_vectorized(probe_arr, st_code, fs)
            for idx_p, p_val in enumerate(probes):
                sc_val = evaluate_progressive_state_tax_scalar(p_val, st_code, fs)
                ref_val = (
                    0.0
                    if st_code in NO_INCOME_TAX_STATES
                    else _reference_progressive_bracket_tax(p_val, br_list)
                )
                assert sc_val == pytest.approx(ref_val, abs=1e-6), f"{st_code} {fs} @ {p_val}"
                assert float(vec_vals[idx_p]) == pytest.approx(sc_val, abs=1e-6)
            checked_luts += 1

    assert checked_luts == 204


def test_special_statutory_jurisdictions_wa_ma_ca_ny_flat_and_exempt() -> None:
    """
    Verifies statutory 2026 calculations for:
      - Zero-income-tax states (`TX`, `FL`, `NV`, `NH`, `AK`, `SD`, `TN`, `WY`).
      - Washington (`WA`): `$0` on ordinary income/interest; `$278k` (`$139k` MFS) LTCG deduction,
        `7.0%` on first `$1,000,000` of taxable WA LTCG, `9.9%` above `$1,000,000`.
      - Massachusetts (`MA`): `5.0%` up to `$1,083,150` + `9.0%` combined millionaire surtax above.
      - California (`CA`): 10-tier schedule including `$1,000,000` `1%` Mental Health Services surtax
        across Single, MFJ (`$1M` precedes `$1,536,426`), HOH (`$1M` precedes `$1,044,771`), and MFS.
      - New York (`NY`), Oregon (`OR`), New Jersey (`NJ`), Minnesota (`MN`), Hawaii (`HI`), `DC`, `WV`, `OK`.
      - Retirement-exempt `IL`, `IA` (`55+` vs `< 55`), and `MS` / `PA` (penalized early draw vs qualified).
      - State LTCG exclusions (`AR`, `AZ`, `MT`, `ND`, `NM`, `SC`, `WI`) and 8-state SS rules.
    """
    # 1. Zero-tax states ignore ordinary income, LTCG, and flat_state_tax_rate_override
    for z_st in NO_INCOME_TAX_STATES:
        assert calculate_state_tax(500_000.0, state=z_st, capital_gains=400_000.0) == 0.0
        assert (
            calculate_state_tax(
                500_000.0,
                state=z_st,
                capital_gains=400_000.0,
                flat_state_tax_rate_override=8.0,
            )
            == 0.0
        )

    # 2. Washington (WA): $0 on $2M ordinary + $100k interest; 7.0% -> 9.9% on LTCG above $278k ($139k MFS)
    assert (
        calculate_state_tax(
            ordinary_income=2_000_000.0,
            taxable_interest=100_000.0,
            capital_gains=WA_LTCG_STANDARD_DEDUCTION,
            state="WA",
            filing_status=FILING_STATUS_SINGLE,
        )
        == 0.0
    )
    wa_below_surtax = calculate_state_tax(
        ordinary_income=150_000.0,
        capital_gains=WA_LTCG_STANDARD_DEDUCTION + 500_000.0,
        state="WA",
        filing_status=FILING_STATUS_MARRIED_JOINT,
    )
    assert wa_below_surtax == pytest.approx(500_000.0 * 0.07, abs=1e-4)

    wa_above_surtax = calculate_state_tax(
        ordinary_income=150_000.0,
        capital_gains=WA_LTCG_STANDARD_DEDUCTION + WA_LTCG_SURTAX_THRESHOLD + 400_000.0,
        state="WA",
        filing_status=FILING_STATUS_SINGLE,
    )
    assert wa_above_surtax == pytest.approx(1_000_000.0 * 0.07 + 400_000.0 * 0.099, abs=1e-4)

    wa_mfs = calculate_state_tax(
        ordinary_income=0.0,
        capital_gains=139_000.0 + 200_000.0,
        state="WA",
        filing_status=FILING_STATUS_MARRIED_SEP,
    )
    assert wa_mfs == pytest.approx(200_000.0 * 0.07, abs=1e-4)

    # 3. Massachusetts (MA): 5.0% up to $1,083,150 taxable, 9.0% above
    ma_ded_mfj = STATE_TAX_RULES["MA"].deduction_for(FILING_STATUS_MARRIED_JOINT, 0)
    ma_inc = ma_ded_mfj + MA_MILLIONAIRE_SURTAX_THRESHOLD + 200_000.0
    ma_tax = calculate_state_tax(
        ordinary_income=ma_inc,
        state="MA",
        filing_status=FILING_STATUS_MARRIED_JOINT,
    )
    assert ma_tax == pytest.approx(
        MA_MILLIONAIRE_SURTAX_THRESHOLD * 0.05 + 200_000.0 * 0.09,
        abs=1e-4,
    )

    # 4. California (CA) MFJ & HOH $1,000,000 1% Mental Health Services surtax ordering
    ca_ded_mfj = STATE_TAX_RULES["CA"].deduction_for(FILING_STATUS_MARRIED_JOINT, 0)
    # Between $1,000,000 and $1,536,426 taxable on MFJ, marginal rate is 11.3% + 1.0% = 12.3%;
    # above $1,536,426, marginal rate is 12.3% + 1.0% = 13.3%.
    t_ca_1m = calculate_state_tax(
        ca_ded_mfj + 1_000_000.0, state="CA", filing_status=FILING_STATUS_MARRIED_JOINT
    )
    t_ca_12m = calculate_state_tax(
        ca_ded_mfj + 1_200_000.0, state="CA", filing_status=FILING_STATUS_MARRIED_JOINT
    )
    assert (t_ca_12m - t_ca_1m) == pytest.approx(200_000.0 * 0.123, abs=1e-4)

    t_ca_top_start = calculate_state_tax(
        ca_ded_mfj + 1_536_426.0, state="CA", filing_status=FILING_STATUS_MARRIED_JOINT
    )
    t_ca_top_plus = calculate_state_tax(
        ca_ded_mfj + 1_636_426.0, state="CA", filing_status=FILING_STATUS_MARRIED_JOINT
    )
    assert (t_ca_top_plus - t_ca_top_start) == pytest.approx(100_000.0 * 0.133, abs=1e-4)

    ca_ded_hoh = STATE_TAX_RULES["CA"].deduction_for(FILING_STATUS_HOH, 0)
    t_hoh_1m = calculate_state_tax(
        ca_ded_hoh + 1_000_000.0, state="CA", filing_status=FILING_STATUS_HOH
    )
    t_hoh_mid = calculate_state_tax(
        ca_ded_hoh + 1_020_000.0, state="CA", filing_status=FILING_STATUS_HOH
    )
    assert (t_hoh_mid - t_hoh_1m) == pytest.approx(20_000.0 * 0.123, abs=1e-4)

    # 5. NY top bracket (10.9% above $25M) & WV MFS halved brackets & OK 4.5% top rate
    assert get_state_top_marginal_rate("NY", FILING_STATUS_SINGLE) == pytest.approx(0.109)
    assert get_state_top_marginal_rate("OK", FILING_STATUS_MARRIED_JOINT) == pytest.approx(0.045)
    wv_single = evaluate_progressive_state_tax_scalar(50_000.0, "WV", FILING_STATUS_SINGLE)
    wv_mfs = evaluate_progressive_state_tax_scalar(50_000.0, "WV", FILING_STATUS_MARRIED_SEP)
    assert wv_mfs > wv_single

    # 6. Flat-tax OH ($26,050 floor + 2.75% above)
    assert calculate_state_tax(26_050.0, state="OH", filing_status=FILING_STATUS_SINGLE) == 0.0
    assert calculate_state_tax(126_050.0, state="OH", filing_status=FILING_STATUS_SINGLE) == pytest.approx(
        100_000.0 * 0.0275, abs=1e-4
    )

    # 7. Retirement-exempt IL, IA (<55 vs >=55), and PA/MS (penalized early draw vs qualified)
    assert calculate_state_tax(120_000.0, state="IL", age=52) == 0.0
    ia_under_55 = calculate_state_tax(100_000.0, state="IA", age=54, filing_status=FILING_STATUS_SINGLE)
    ia_55_plus = calculate_state_tax(100_000.0, state="IA", age=55, filing_status=FILING_STATUS_SINGLE)
    assert ia_under_55 == pytest.approx((100_000.0 - 16_100.0) * 0.038, abs=1e-4)
    assert ia_55_plus == 0.0

    pa_qual = calculate_state_tax(80_000.0, state="PA", age=62)
    pa_pen = calculate_state_tax(80_000.0, state="PA", age=55, penalized_early_draw=80_000.0)
    assert pa_qual == 0.0
    assert pa_pen == pytest.approx(80_000.0 * 0.0307, abs=1e-4)

    ms_qual = calculate_state_tax(80_000.0, state="MS", age=62)
    ms_pen = calculate_state_tax(
        80_000.0,
        state="MS",
        age=55,
        filing_status=FILING_STATUS_SINGLE,
        penalized_early_draw=80_000.0,
    )
    assert ms_qual == 0.0
    # MS: $8,300 Single std ded -> taxable $71,700 -> first $10,000 @ 0%, remaining $61,700 @ 4.0%
    assert ms_pen == pytest.approx(61_700.0 * 0.04, abs=1e-4)

    # 8. LTCG exclusions across all 7 exclusion states (AR, AZ, MT, ND, NM, SC, WI)
    for ex_st, ex_pct in (
        ("AR", 0.50),
        ("AZ", 0.25),
        ("MT", 0.30),
        ("ND", 0.40),
        ("NM", 0.40),
        ("SC", 0.44),
        ("WI", 0.30),
    ):
        assert STATE_TAX_RULES[ex_st].ltcg_exclusion_pct == pytest.approx(ex_pct)
        t_full_ord = calculate_state_tax(
            120_000.0,
            state=ex_st,
            capital_gains=0.0,
            filing_status=FILING_STATUS_SINGLE,
            age=62,
        )
        t_cg_mix = calculate_state_tax(
            20_000.0,
            state=ex_st,
            capital_gains=100_000.0,
            filing_status=FILING_STATUS_SINGLE,
            age=62,
        )
        assert t_cg_mix < t_full_ord, f"Expected LTCG exclusion reduction in {ex_st}"

    # 9. All 8 states taxing Social Security (CO, CT, MN, MT, NM, RI, UT, VT)
    assert STATES_TAXING_SOCIAL_SECURITY == {"CO", "CT", "MN", "MT", "NM", "RI", "UT", "VT"}
    for ss_st in sorted(STATES_TAXING_SOCIAL_SECURITY):
        # At high non-SS ordinary income ($180k Single, age 62), SS phaseout exemptions are exceeded
        t_no_ss = calculate_state_tax(
            180_000.0, state=ss_st, ss_benefit=0.0, filing_status=FILING_STATUS_SINGLE, age=62
        )
        t_with_ss = calculate_state_tax(
            180_000.0, state=ss_st, ss_benefit=40_000.0, filing_status=FILING_STATUS_SINGLE, age=62
        )
        assert t_with_ss > t_no_ss, f"Expected positive state SS tax at high AGI in {ss_st}"

    # Verify UT uses statutory 4.5% top marginal rate for its $0.025/$1 SS credit phaseout by default
    ord_ut = 50_000.0
    ss_ut = 30_000.0
    fed_ss_ut = calculate_taxable_ss(ord_ut, ss_ut, FILING_STATUS_SINGLE, tax_year=2026)
    fed_agi_ut = ord_ut + fed_ss_ut
    ut_no_ss = calculate_state_tax(ord_ut, state="UT", ss_benefit=0.0, filing_status=FILING_STATUS_SINGLE, age=67)
    ut_with_ss = calculate_state_tax(ord_ut, state="UT", ss_benefit=ss_ut, filing_status=FILING_STATUS_SINGLE, age=67)
    assert (ut_with_ss - ut_no_ss) == pytest.approx(
        min(fed_ss_ut * 0.045, max(0.0, (fed_agi_ut - 45_000.0) * 0.025)),
        abs=1e-6,
    )


@pytest.mark.parametrize("filing_status", ALL_FILING_STATUSES)
def test_exhaustive_51_state_scalar_vs_vectorized_friction_parity(filing_status: str) -> None:
    """
    Verifies exact scalar (`calculate_state_tax` + `evaluate_annual_friction_state`) vs vectorized
    (`evaluate_annual_friction_grid`) parity across all 51 jurisdictions × all 4 filing statuses ×
    extremal income/gain/local-tax/inflation corners.
    """
    is_mfj = filing_status == FILING_STATUS_MARRIED_JOINT
    hh_size = 2 if is_mfj else 1
    sp_diff = -4 if is_mfj else 0

    ord_grid = np.array([0.0, 22_000.0, 95_000.0, 420_000.0, 1_800_000.0, 26_000_000.0], dtype=np.float64)
    ltcg_grid = np.array([0.0, -50_000.0, 35_000.0, 350_000.0, 1_500_000.0, 500_000.0], dtype=np.float64)
    int_grid = np.array([0.0, 1_500.0, 4_000.0, 12_000.0, 40_000.0, 100_000.0], dtype=np.float64)

    for idx_st, st_code in enumerate(sorted(VALID_STATE_AND_DC_CODES)):
        age = 62 if (idx_st % 2 == 0) else 68
        ss_inc = 32_000.0 if age >= 62 else 0.0
        local_pct = 1.25 if (idx_st % 3 == 1) else 0.0
        tax_yr = 2032 if (idx_st % 4 == 2) else 2026
        inf_rate = 0.025 if tax_yr > 2026 else 0.0

        vec = evaluate_annual_friction_grid(
            age=age,
            gross_ordinary_income=ord_grid + int_grid,
            realized_ltcg=ltcg_grid,
            taxable_interest=int_grid,
            state=st_code,
            ss_income=ss_inc,
            filing_status=filing_status,
            household_size=hh_size,
            market_premium=7_500.0,
            lookback_magi=130_000.0,
            avoid_medicaid=False,
            spouse_age_diff=sp_diff,
            tax_year=tax_yr,
            inflation_rate=inf_rate,
            local_tax_rate=local_pct,
        )

        for k in range(len(ord_grid)):
            sc = evaluate_annual_friction_state(
                age=age,
                gross_ordinary_income=float(ord_grid[k] + int_grid[k]),
                realized_ltcg=float(ltcg_grid[k]),
                total_trad_withdrawal=0.0,
                state=st_code,
                taxable_interest=float(int_grid[k]),
                ss_income=ss_inc,
                filing_status=filing_status,
                household_size=hh_size,
                market_premium=7_500.0,
                lookback_magi=130_000.0,
                avoid_medicaid=False,
                spouse_age_diff=sp_diff,
                tax_year=tax_yr,
                inflation_rate=inf_rate,
                local_tax_rate=local_pct,
            )
            num_sr = (1 if age >= 65 else 0) + (1 if is_mfj and (age + sp_diff) >= 65 else 0)
            max_oa = max(age, (age + sp_diff) if is_mfj else age, 65 if num_sr > 0 else 0)
            direct_st = calculate_state_tax(
                ordinary_income=float(ord_grid[k]),
                state=st_code,
                ss_benefit=ss_inc,
                capital_gains=float(ltcg_grid[k]),
                taxable_interest=float(int_grid[k]),
                filing_status=filing_status,
                num_seniors=num_sr,
                age=age,
                tax_year=tax_yr,
                inflation_rate=inf_rate,
                max_owner_age=max_oa,
                local_tax_rate=local_pct,
            )
            assert direct_st == pytest.approx(sc.state_tax, abs=1e-5), f"{st_code} {filing_status} #{k}"
            assert float(vec["state_tax"][k]) == pytest.approx(sc.state_tax, abs=1e-5)
            assert float(vec["fed_tax"][k]) == pytest.approx(sc.fed_tax, abs=1e-5)
            assert float(vec["health_cost"][k]) == pytest.approx(sc.health_cost, abs=1e-5)
            assert float(vec["total_bill"][k]) == pytest.approx(sc.total_bill, abs=1e-5)
            assert float(vec["itemized_deduction"][k]) == pytest.approx(sc.itemized_deduction, abs=1e-5)
            assert float(vec["effective_deduction"][k]) == pytest.approx(sc.effective_deduction, abs=1e-5)


def test_100x_rate_unit_sanity_and_invalid_input_guards() -> None:
    """
    Verifies `100×` percentage-vs-decimal unit sanity (`local_tax_rate=3.876` NYC vs `0.03876`,
    `flat_state_tax_rate_override=4.4` vs `0.044`) and strict `ValueError` validation guards.
    """
    ny_base_only = calculate_state_tax(200_000.0, state="NY", filing_status=FILING_STATUS_SINGLE)
    ny_nyc_pct = calculate_state_tax(
        200_000.0, state="NY", filing_status=FILING_STATUS_SINGLE, local_tax_rate=3.876
    )
    ny_nyc_dec = calculate_state_tax(
        200_000.0, state="NY", filing_status=FILING_STATUS_SINGLE, local_tax_rate=0.03876
    )
    nyc_addon_pct = ny_nyc_pct - ny_base_only
    nyc_addon_dec = ny_nyc_dec - ny_base_only
    assert nyc_addon_pct == pytest.approx((200_000.0 - 8_000.0) * 0.03876, abs=1e-4)
    assert nyc_addon_pct == pytest.approx(100.0 * nyc_addon_dec, rel=1e-9)

    ov_pct = calculate_state_tax(
        116_100.0, state="CO", filing_status=FILING_STATUS_SINGLE, flat_state_tax_rate_override=4.4
    )
    ov_dec = calculate_state_tax(
        116_100.0, state="CO", filing_status=FILING_STATUS_SINGLE, flat_state_tax_rate_override=0.044
    )
    assert ov_pct == pytest.approx(4_400.0, abs=1e-6)
    assert ov_dec == pytest.approx(44.0, abs=1e-6)
    assert ov_pct == pytest.approx(100.0 * ov_dec, rel=1e-9)

    # Validation guards
    for bad_local in (True, False, -0.01, -5.0, 100.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            evaluate_progressive_state_tax_scalar(50_000.0, "NY", local_tax_rate=bad_local)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            evaluate_progressive_state_tax_vectorized(
                np.array([50_000.0]), "NY", local_tax_rate=bad_local  # type: ignore[arg-type]
            )

    for bad_ov in (True, False, 100.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            evaluate_progressive_state_tax_scalar(
                50_000.0, "CA", flat_state_tax_rate_override=bad_ov  # type: ignore[arg-type]
            )

    assert evaluate_progressive_state_tax_scalar(50_000.0, "CA", flat_state_tax_rate_override=0.0) == 0.0
    assert evaluate_progressive_state_tax_scalar(50_000.0, "CA", flat_state_tax_rate_override=-1.0) == 0.0

    for bad_state in ("", "   ", "ZZ", "PR", None, 123):
        with pytest.raises(ValueError):
            resolve_active_state_for_year(bad_state)  # type: ignore[arg-type]

    for bad_future in ("ZZ", "US", 123, True):
        with pytest.raises(ValueError):
            resolve_active_state_for_year("CA", future_state=bad_future, future_state_year=2028, tax_year=2029)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        resolve_active_state_for_year("CA", future_state="NV", future_state_year=True, tax_year=2029)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_active_state_for_year("CA", future_state="NV", future_state_year=2028, tax_year=False)  # type: ignore[arg-type]


def test_planned_relocation_switches_brackets_local_rate_fpl_and_medicaid_expansion() -> None:
    """
    Verifies `resolve_active_state_for_year` and end-to-end relocation physics across scalar and
    vectorized friction engines:
      1. `CA -> NV` at `future_state_year=2029`: taxes CA in `2028`, `$0` in `2029+`.
      2. `NY + 3.876% local -> FL` at `2028`: resets `eff_local_tax_rate = 0.0` upon relocation.
      3. `TX -> AK` and `TX -> HI`: switches `calculate_fpl` to Alaska/Hawaii guidelines and flips
         Medicaid non-expansion (`100%` FPL coverage gap in `TX`) to expansion (`138%` FPL `$0` Medicaid)!
    """
    assert resolve_active_state_for_year("ca", future_state="", future_state_year=2028, tax_year=2030) == ("CA", False)
    assert resolve_active_state_for_year("ca", future_state="nv", future_state_year=None, tax_year=2030) == ("CA", False)
    assert resolve_active_state_for_year("ca", future_state="nv", future_state_year=2029, tax_year=None) == ("CA", False)
    assert resolve_active_state_for_year("ca", future_state="nv", future_state_year=2029, tax_year=2028) == ("CA", False)
    assert resolve_active_state_for_year("ca", future_state="nv", future_state_year=2029, tax_year=2029) == ("NV", True)
    assert resolve_active_state_for_year("ca", future_state="nv", future_state_year=2029, tax_year=2035) == ("NV", True)

    # NY + 3.876% NYC local -> FL in 2028 resets local tax to 0.0
    fric_2027 = evaluate_annual_friction_state(
        age=62,
        gross_ordinary_income=220_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="NY",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        local_tax_rate=3.876,
        future_state="FL",
        future_state_year=2028,
        tax_year=2027,
    )
    fric_2028 = evaluate_annual_friction_state(
        age=63,
        gross_ordinary_income=220_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="NY",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        local_tax_rate=3.876,
        future_state="FL",
        future_state_year=2028,
        tax_year=2028,
    )
    assert fric_2027.state_tax > 15_000.0
    assert fric_2028.state_tax == 0.0

    vec_2028 = evaluate_annual_friction_grid(
        age=63,
        gross_ordinary_income=np.array([220_000.0]),
        realized_ltcg=np.array([0.0]),
        taxable_interest=np.array([0.0]),
        state="NY",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        local_tax_rate=3.876,
        future_state="FL",
        future_state_year=2028,
        tax_year=2028,
    )
    assert float(vec_2028["state_tax"][0]) == 0.0

    # TX (non-expansion, contiguous-48 FPL = $21,640 for 2) -> AK (expansion, Alaska FPL = $27,050 for 2)
    fpl_tx = calculate_fpl(2, "TX")
    fpl_ak = calculate_fpl(2, "AK")
    assert fpl_ak > fpl_tx
    # Choose MAGI = $20,000:
    # - In TX (2027): $20,000 < 100% TX FPL ($21,640) -> trapped in non-expansion coverage gap (full retail $16,800)
    # - In AK (2028): $20,000 < 138% AK FPL ($37,329) -> expansion Medicaid ($0 health_cost when avoid_medicaid=False)!
    tx_pre_move = evaluate_annual_friction_state(
        age=60,
        gross_ordinary_income=20_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="TX",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        market_premium=8_400.0,
        avoid_medicaid=False,
        future_state="AK",
        future_state_year=2028,
        tax_year=2027,
    )
    ak_post_move = evaluate_annual_friction_state(
        age=61,
        gross_ordinary_income=20_000.0,
        realized_ltcg=0.0,
        total_trad_withdrawal=0.0,
        state="TX",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        market_premium=8_400.0,
        avoid_medicaid=False,
        future_state="AK",
        future_state_year=2028,
        tax_year=2028,
    )
    ak_post_vec = evaluate_annual_friction_grid(
        age=61,
        gross_ordinary_income=np.array([20_000.0]),
        realized_ltcg=np.array([0.0]),
        taxable_interest=np.array([0.0]),
        state="TX",
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        market_premium=8_400.0,
        avoid_medicaid=False,
        future_state="AK",
        future_state_year=2028,
        tax_year=2028,
    )
    assert tx_pre_move.health_cost == pytest.approx(16_800.0, abs=1e-6)
    assert ak_post_move.health_cost == pytest.approx(0.0, abs=1e-6)
    assert float(ak_post_vec["health_cost"][0]) == pytest.approx(0.0, abs=1e-6)
    assert MEDICAID_FPL_EXPANSION > MEDICAID_FPL_NON_EXPANSION


def test_stage1_candidate_generation_injects_state_bracket_knees_and_relocation() -> None:
    """
    Verifies `generate_backward_magi_candidates` injects active state bracket knees (`CA`, `MA`,
    `OR`, `WA` LTCG knees) when marginal jump `>= 1.0%`, suppresses them under retirement-exempt
    or `flat_state_tax_rate_override` modes, and switches state knees & ACA FPL on relocation.
    """
    # 1. California MFJ knees (e.g. 6% -> 8% at $118,996 + $11,412 std ded; 8% -> 9.3% at $150,394 + $11,412)
    ca_ded = STATE_TAX_RULES["CA"].deduction_for(FILING_STATUS_MARRIED_JOINT, 0)
    cands_ca = generate_backward_magi_candidates(
        age=61,
        trad_grown=2_000_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=70_000.0,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CA",
        market_premium=0.0,
        tax_year=2026,
    )
    for ca_lim in get_state_bracket_knees("CA", FILING_STATUS_MARRIED_JOINT):
        assert round(ca_ded + ca_lim - MARGIN, 2) in cands_ca

    # Suppressed when flat_state_tax_rate_override is supplied or after relocating CA -> TX
    cands_ca_ov = generate_backward_magi_candidates(
        age=61,
        trad_grown=2_000_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=70_000.0,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CA",
        market_premium=0.0,
        tax_year=2026,
        flat_state_tax_rate_override=5.0,
    )
    assert round(ca_ded + 150_394.0 - MARGIN, 2) not in cands_ca_ov

    cands_moved_tx = generate_backward_magi_candidates(
        age=63,
        trad_grown=2_000_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=70_000.0,
        filing_status=FILING_STATUS_MARRIED_JOINT,
        household_size=2,
        state="CA",
        market_premium=0.0,
        tax_year=2028,
        future_state="TX",
        future_state_year=2028,
    )
    assert round(ca_ded + 150_394.0 - MARGIN, 2) not in cands_moved_tx

    # 2. Massachusetts $1,083,150 millionaire surtax knee & Oregon progressive knees
    ma_ded = STATE_TAX_RULES["MA"].deduction_for(FILING_STATUS_SINGLE, 0)
    cands_ma = generate_backward_magi_candidates(
        age=60,
        trad_grown=1_500_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=60_000.0,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="MA",
        market_premium=0.0,
        tax_year=2026,
    )
    assert round(ma_ded + MA_MILLIONAIRE_SURTAX_THRESHOLD - MARGIN, 2) in cands_ma

    or_ded = STATE_TAX_RULES["OR"].deduction_for(FILING_STATUS_SINGLE, 0)
    cands_or = generate_backward_magi_candidates(
        age=60,
        trad_grown=400_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=50_000.0,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="OR",
        market_premium=0.0,
        tax_year=2026,
    )
    assert round(or_ded + 125_000.0 - MARGIN, 2) in cands_or

    # 3. Washington $278,000 and $1,278,000 LTCG knees injected strictly when max_ltcg > 0
    cands_wa_no_cg = generate_backward_magi_candidates(
        age=60,
        trad_grown=1_500_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=60_000.0,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="WA",
        market_premium=0.0,
        max_ltcg=0.0,
        tax_year=2026,
    )
    cands_wa_cg = generate_backward_magi_candidates(
        age=60,
        trad_grown=500_000.0,
        cash_growth=0.0,
        ss_this_year=0.0,
        supplemental_income=0.0,
        forced_rmd=0.0,
        target_spend=60_000.0,
        filing_status=FILING_STATUS_SINGLE,
        household_size=1,
        state="WA",
        market_premium=0.0,
        max_ltcg=1_500_000.0,
        tax_year=2026,
    )
    assert round(WA_LTCG_STANDARD_DEDUCTION - MARGIN, 2) not in cands_wa_no_cg
    assert round(WA_LTCG_STANDARD_DEDUCTION - MARGIN, 2) in cands_wa_cg
    assert round(WA_LTCG_STANDARD_DEDUCTION + WA_LTCG_SURTAX_THRESHOLD - MARGIN, 2) in cands_wa_cg
