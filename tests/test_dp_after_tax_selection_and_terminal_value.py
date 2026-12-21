"""
Phase 1 audit regressions for the household lifecycle engine:
  C1  after-tax strategy selection (the DP path must not be discarded on gross balances),
  M-3 canonical `aca_magi` on `FrictionState` / `AnnualTrajectoryRow`,
  M-5 no silent defaults for missing inputs; separate `prior_1yr_magi`,
  M-4 / D5 one shared terminal-value function and one shared legacy tax rate (default 0.24).
"""
from ebenezer.finance.date_utils import eastern_today


import numpy as np
import pytest

import ebenezer.finance.decumulation_cache as dc
from ebenezer.finance.decumulation_models import DecumulationKeys as K
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories as sim
from ebenezer.finance.working_accumulation_step import resolve_legacy_tax_rate
from ebenezer.finance.tax_engine import (
    DEFAULT_LEGACY_TAX_RATE,
    FILING_STATUS_MARRIED_JOINT as MFJ,
    evaluate_annual_friction_state,
    terminal_after_tax_value,
)

CURRENT_YEAR = eastern_today().year


def _profile(**over):
    prof = {
        K.AGE: 60, K.SPOUSE_AGE: 60, K.BIRTH_YEAR: CURRENT_YEAR - 60, K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 60,
        K.HAS_PARTNER: True, K.FILING_STATUS: MFJ, K.STATE: "CO", K.STATE_TAX_RATE: 4.4,
        K.RETIREMENT_AGE: 60, K.SPOUSE_RETIREMENT_AGE: 60, K.PLAN_END_AGE: 90,
        K.SS_ANNUAL_FRA: 30000.0, K.SPOUSE_SS_ANNUAL_FRA: 20000.0,
        K.SS_CLAIM_AGE: 67, K.SPOUSE_SS_CLAIM_AGE: 67,
        K.ACA_BENCHMARK_PREMIUM: 16800.0, K.PRIOR_2YR_MAGI: 60000.0, K.PRIOR_1YR_MAGI: 60000.0,
        K.SPENDING_POLICY: K.SPENDING_POLICY_FIXED,
    }
    prof.update(over)
    return prof


def _buckets(trad, taxable):
    return {
        K.TRAD_BAL: trad, K.ROTH_BAL: 0.0, K.TAXABLE_BAL: taxable, K.CASH_BAL: 0.0,
        K.TAXABLE_BASIS_TOTAL: taxable,
        K.PERSON_1_TRAD_BAL: trad / 2.0, K.PERSON_2_TRAD_BAL: trad / 2.0,
    }


def _run(trad, taxable, spend, profile=None, buckets=None, rr=0.0):
    return sim(
        profile=profile or _profile(), buckets=buckets or _buckets(trad, taxable),
        base_annual_spend=spend, capex_schedule=[], real_return=rr, volatility=0.1,
        enable_roth_conversions=True, mc_runs=10, current_year=CURRENT_YEAR,
    )


def _after_tax(row, rate):
    return row.trad_bal * (1.0 - rate) + row.roth_bal + row.taxable_bal


# ---------------------------------------------------------------- C1
@pytest.mark.parametrize("trad,taxable,spend", [(1_000_000.0, 100_000.0, 60_000.0),
                                                (1_000_000.0, 300_000.0, 40_000.0)])
def test_c1_dp_path_kept_when_better_after_tax(trad, taxable, spend):
    res = _run(trad, taxable, spend)
    opt_last, naive_last = res.trajectory_rows[-1], res.naive_trajectory_rows[-1]
    # The DP wins after tax even though its gross balance is lower than the naive path.
    assert opt_last.total_bal < naive_last.total_bal
    assert res.trajectory_rows is not res.naive_trajectory_rows
    assert res.summary.total_roth_conversions > 0.0
    opt_at = _after_tax(opt_last, DEFAULT_LEGACY_TAX_RATE)
    naive_at = _after_tax(naive_last, DEFAULT_LEGACY_TAX_RATE)
    assert opt_at > naive_at
    # Alpha is the after-tax gap itself, with no independent max(0, gross gap) rule.
    assert res.summary.optimization_alpha == pytest.approx(opt_at - naive_at, abs=0.02)


def test_c1_alpha_never_negative_and_consistent_when_naive_selected():
    # No Traditional balance: nothing to convert, both paths identical, alpha exactly 0.
    res = _run(0.0, 400_000.0, 30_000.0, buckets=_buckets(0.0, 400_000.0))
    assert res.summary.optimization_alpha == pytest.approx(0.0, abs=0.01)


# ---------------------------------------------------------------- D5 / M-4
def test_default_legacy_rate_is_024_everywhere():
    assert DEFAULT_LEGACY_TAX_RATE == 0.24
    from ebenezer.finance import dp_stage1_tensor
    from ebenezer.finance.decumulation_models import TaxPlanningProfile as P
    assert dp_stage1_tensor.DEFAULT_LEGACY_TAX_RATE == 0.24
    assert resolve_legacy_tax_rate({}) == 0.24
    assert P(filing_status=MFJ, household_size=2, state="CO").legacy_tax_rate == 0.24


def test_legacy_rate_user_setting_is_validated():
    assert resolve_legacy_tax_rate({K.LEGACY_TAX_RATE: 0.30}) == 0.30
    with pytest.raises(ValueError):
        resolve_legacy_tax_rate({K.LEGACY_TAX_RATE: 24.0})  # percent passed by mistake


def test_legacy_rate_reaches_dp_and_comparison(monkeypatch):
    seen = []
    orig = dc.cached_retirement_solve

    def spy(*a, **k):
        seen.append(k["legacy_tax_rate"])
        return orig(*a, **k)

    monkeypatch.setattr(dc, "cached_retirement_solve", spy)
    _run(1_000_000.0, 100_000.0, 60_000.0)
    _run(1_000_000.0, 100_000.0, 60_000.0, profile=_profile(**{K.LEGACY_TAX_RATE: 0.35}))
    assert seen[0] == 0.24 and seen[-1] == 0.35


def test_terminal_after_tax_value_shared_formula_and_bounds():
    v = terminal_after_tax_value(100.0, 50.0, 25.0, 0.24, 1.0)
    assert v == pytest.approx(100.0 * 0.76 + 50.0 + 25.0)
    arr = terminal_after_tax_value(np.array([100.0, 200.0]), np.array([0.0, 10.0]),
                                   np.array([5.0, 5.0]), 0.2, 1.1)
    assert arr[1] == pytest.approx(200.0 * 0.8 + 11.0 + 5.0)
    with pytest.raises(ValueError):
        terminal_after_tax_value(1.0, 1.0, 1.0, 1.5, 1.0)


# ---------------------------------------------------------------- M-3
def test_m3_aca_magi_includes_full_social_security_for_mixed_age_couple():
    # Primary 66 (Medicare + SS), spouse 62 (ACA): reporting `magi` uses the IRMAA coordinate,
    # but `aca_magi` must stay on the §36B basis (100% of Social Security).
    fric = evaluate_annual_friction_state(
        age=66, gross_ordinary_income=20_000.0, ss_income=40_000.0, realized_ltcg=0.0,
        total_trad_withdrawal=0.0, filing_status=MFJ,
        household_size=2, state="CO", state_tax_rate=4.4, market_premium=8_000.0,
        spouse_age_diff=-4, avoid_medicaid=False,
    )
    assert fric.aca_magi == pytest.approx(20_000.0 + 40_000.0)
    assert fric.magi == pytest.approx(fric.agi)  # age >= 65 reporting coordinate
    assert fric.aca_magi > fric.magi + 1.0


def test_m3_trajectory_rows_carry_aca_magi():
    res = _run(1_000_000.0, 100_000.0, 60_000.0)
    for row in res.trajectory_rows:
        assert np.isfinite(row.aca_magi)
        assert row.aca_magi >= row.agi - 1e-6  # ACA MAGI is never below Form 1040 AGI
    assert any(r.aca_magi > r.agi + 1.0 for r in res.trajectory_rows)  # SS years diverge


# ---------------------------------------------------------------- M-5
@pytest.mark.parametrize("key", [K.PRIOR_2YR_MAGI, K.PRIOR_1YR_MAGI, K.ACA_BENCHMARK_PREMIUM,
                                 K.SS_ANNUAL_FRA, K.SPOUSE_SS_ANNUAL_FRA, K.STATE,
                                 K.STATE_TAX_RATE])
def test_m5_missing_profile_input_raises(key):
    prof = _profile()
    del prof[key]
    with pytest.raises(ValueError, match=key):
        _run(1_000_000.0, 100_000.0, 60_000.0, profile=prof)


@pytest.mark.parametrize("key", [K.TAXABLE_BASIS_TOTAL, K.PERSON_1_TRAD_BAL, K.PERSON_2_TRAD_BAL])
def test_m5_missing_bucket_input_raises(key):
    b = _buckets(1_000_000.0, 100_000.0)
    del b[key]
    with pytest.raises(ValueError, match=key):
        _run(0, 0, 60_000.0, buckets=b)


def test_m5_prior_1yr_magi_is_independent_of_prior_2yr_magi():
    # With both years at the same value the lookback is identical for the first two years;
    # a distinct 1-year value must change the second-year IRMAA lookback only.
    base = _run(500_000.0, 100_000.0, 50_000.0,
                profile=_profile(**{K.AGE: 64, K.SPOUSE_AGE: 64, K.RETIREMENT_AGE: 64,
                                    K.SPOUSE_RETIREMENT_AGE: 64, K.BIRTH_YEAR: CURRENT_YEAR - 64,
                                    K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 64}))
    hi = _run(500_000.0, 100_000.0, 50_000.0,
              profile=_profile(**{K.AGE: 64, K.SPOUSE_AGE: 64, K.RETIREMENT_AGE: 64,
                                  K.SPOUSE_RETIREMENT_AGE: 64, K.BIRTH_YEAR: CURRENT_YEAR - 64,
                                  K.SPOUSE_BIRTH_YEAR: CURRENT_YEAR - 64, K.PRIOR_1YR_MAGI: 400_000.0}))
    # Year 2 (age 65) looks back to calendar year-1 = prior_1yr_magi; year 1 does not.
    assert hi.trajectory_rows[0].irmaa_cost == pytest.approx(base.trajectory_rows[0].irmaa_cost)
    assert sum(r.irmaa_cost for r in hi.trajectory_rows[:3]) >= sum(
        r.irmaa_cost for r in base.trajectory_rows[:3]
    )
