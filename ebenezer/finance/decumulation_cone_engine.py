"""
Decumulation Volatility Cone & Iso-Survival Equivalence Simulation Engine for Ebenezer Money.
"""

from collections.abc import Mapping, Sequence
import bisect
import functools
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
import numpy as np

from ebenezer.config import ACCOUNT_TYPE_TRADITIONAL, DecumulationKeys, SURVIVAL_FLOOR_DOLLARS, require_finite_float, require_int
from ebenezer.finance.asset_location import (
    ASSET_LOCATION_MODE_TAX_EFFICIENT, ASSET_LOCATION_MODE_UNIFORM,
    allocate_household_sleeves_across_buckets, normalize_asset_location_mode, resolve_implied_sleeve_returns,
)
from ebenezer.finance.beneficiary_sepp_engine import compute_annual_beneficiary_rmds, compute_personal_qcd_and_rmd_step, resolve_state_top_ltcg_rate
from ebenezer.finance.core import (
    PercentileCone, ZERO_VOL_THRESHOLD, bisect_survival_cagr_with_step_up,
    calculate_volatility_tax, calculate_zero_vol_breakeven_cagr, generate_lognormal_returns,
    normalize_nonneg_sequence, run_historical_monte_carlo_cones, simulate_decumulation_cone,
)
from ebenezer.finance.decumulation_models import AccountState, RetirementSchedules, ScheduleADeductionInputs, TaxPlanningProfile, compute_pre60_5yr_spending_runway, validate_guardrail_params
from ebenezer.finance.dp_beneficiary_window import BeneficiaryWindow4DResult
from ebenezer.finance.dp_common import normalize_spending_policy
from ebenezer.finance.dp_stage1_tensor import deduct_deferred_irmaa_pv_scalar
from ebenezer.finance.state_tax_tables import (
    NO_INCOME_TAX_STATES, STATES_TAXING_SOCIAL_SECURITY, STATE_BRACKET_LUTS, STATE_TAX_RULES,
    WA_LTCG_STANDARD_DEDUCTION, evaluate_progressive_state_tax_scalar, get_state_top_marginal_rate,
    is_state_retirement_income_exempt, resolve_active_state_for_year,
)
from ebenezer.finance.tax_engine import (
    AGE_65_ADD_ON, CAPITAL_GAINS_TAX_BRACKETS, CAPITAL_LOSS_DEDUCTION_LIMIT,
    DEFAULT_LEGACY_TAX_RATE, FEDERAL_INCOME_BRACKETS, FILING_STATUS_HOH,
    FILING_STATUS_MARRIED_JOINT, FILING_STATUS_MARRIED_SEP, IRMAA_COST_PER_PERSON,
    IRMAA_MFS_COST_TIER_INDICES, IRMAA_TIERS, MEDICAID_FPL_EXPANSION,
    MEDICAID_FPL_NON_EXPANSION, MEDICAID_NON_EXPANSION_STATES, MEDICARE_BASE_PREMIUM,
    NIIT_RATE, NIIT_THRESHOLDS, OBBBA_SALT_ANNUAL_INDEX_RATE, OBBBA_SALT_CAP_BASE_2025,
    OBBBA_SALT_END_YEAR, OBBBA_SALT_FLOOR, OBBBA_SALT_PHASEOUT_RATE,
    OBBBA_SALT_PHASEOUT_THRESHOLD_2025, OBBBA_SALT_START_YEAR, OwnerSeppSchedule,
    ROTH_PENALTY_FREE_AGE, SCHEDULE_A_CHARITABLE_AGI_CAP_RATE,
    SCHEDULE_A_MEDICAL_AGI_FLOOR_RATE, SENIOR_AGE, SENIOR_BONUS_AMOUNT, SENIOR_BONUS_END_YEAR,
    SENIOR_BONUS_LIMIT, SENIOR_BONUS_START_YEAR, SOCIAL_SECURITY_COMBINED_INCOME_LIMITS,
    SOCIAL_SECURITY_FULL_RETIREMENT_AGE, STANDARD_DEDUCTION, build_post65_ss_inversion_knots,
    calculate_fpl, calculate_medicaid_magi_threshold, evaluate_annual_friction_state,
    get_joint_life_rmd_factor, get_rmd_start_age, get_statutory_deflator,
    invert_post65_magi_to_non_ss_income, normalize_filing_status,
    progressive_heir_marginal_tax_rate, terminal_after_tax_value,
)

__all__ = [
    "CANONICAL_BENCHMARK_VOL_GRID", "PercentileCone", "Stage1PolicySurface",
    "YearPolicyContext", "ZERO_VOL_THRESHOLD", "calculate_portfolio_iso_survival_metrics",
    "calculate_volatility_tax",
    "calculate_zero_vol_breakeven_cagr", "compute_iso_survival_frontier",
    "generate_lognormal_returns", "get_canonical_benchmark_hurdles",
    "invert_post65_magi_to_non_ss_income", "resolve_closed_loop_full_policy_action",
    "resolve_closed_loop_policy_action",
    "run_historical_monte_carlo_cones", "simulate_decumulation_cone", "solve_iso_survival_cagr",
]


def _simulate_inflow_guardrail_survival_rate(
    cagr: float, volatility: float, initial_balance: float, annual_withdrawal: float,
    horizon_years: int, runs: int, seed: Optional[int], g_vec: Sequence[float], is_dynamic: bool,
    val_adj: float, val_cap_up: float, val_cap_down: float, val_floor: float, has_inflows: bool,
    baseline_swr_override: Optional[float] = None,
) -> float:
    """Vectorized Monte Carlo survival-rate evaluator honoring scheduled inflows and guardrails."""
    returns_matrix = generate_lognormal_returns(
        cagr=cagr, volatility=volatility, horizon_years=horizon_years, runs=runs, seed=seed,
    )
    init_swr = max(0.0, float(baseline_swr_override)) if baseline_swr_override is not None else (annual_withdrawal / initial_balance)
    bal, swr_arr, spend_arr = np.full(runs, initial_balance, dtype=float), np.full(runs, init_swr, dtype=float), np.full(runs, annual_withdrawal, dtype=float)
    alive = np.ones(runs, dtype=bool)
    floor_d = annual_withdrawal * (val_floor / 100.0) if is_dynamic else annual_withdrawal
    fail_thresh = (((0.01 * initial_balance) if not has_inflows else min(0.01 * initial_balance, float(SURVIVAL_FLOOR_DOLLARS))) if (is_dynamic and floor_d <= 0.0) else 0.0)
    adj_scale, cap_down_mult, cap_up_mult = val_adj / 100.0, 1.0 - (val_cap_down / 100.0), 1.0 + (val_cap_up / 100.0)

    for t in range(horizon_years):
        r_t = returns_matrix[:, t]
        draw_t = np.maximum(0.0, spend_arr - g_vec[t])
        bal = bal * (1.0 + r_t) - draw_t
        alive &= bal > fail_thresh
        bal = np.where(alive, bal, 0.0)
        if is_dynamic:
            prop_swr = swr_arr * (1.0 + r_t * adj_scale)
            swr_arr = np.clip(prop_swr, swr_arr * cap_down_mult, swr_arr * cap_up_mult)
            rem_yrs = max(2, horizon_years - t - 1)
            swr_ceil = max(init_swr, min(0.50, max(init_swr * 2.0, 1.0 / rem_yrs)))
            swr_arr = np.minimum(swr_arr, swr_ceil)
            spend_arr = np.where(bal > 0.0, np.maximum(bal * swr_arr, floor_d), floor_d)
    return round(float(np.mean(alive) * 100.0), 2)


def solve_iso_survival_cagr(
    target_survival_rate: float, volatility: float, initial_balance: float,
    annual_withdrawal: float, horizon_years: int, runs: int = 1000, seed: Optional[int] = 42, *,
    guaranteed_inflows: Optional[Sequence[float]] = None, spending_policy: str = "fixed",
    swr_adjustment: float = 0.0, change_cap_upper: float = 5.0, change_cap_lower: float = 2.5,
    withdrawal_floor: float = 100.0,
) -> float:
    """Binary search root-finder locating the CAGR required to achieve `target_survival_rate`."""
    tgt_surv = require_finite_float(target_survival_rate, "target_survival_rate", gt=0.0, max_value=100.0)
    vol_val = require_finite_float(volatility, "volatility", min_value=0.0)
    init_bal = require_finite_float(initial_balance, "initial_balance", gt=0.0)
    ann_wd = require_finite_float(annual_withdrawal, "annual_withdrawal", min_value=0.0)
    horizon = require_int(horizon_years, "horizon_years", min_value=1)
    runs_clean = require_int(runs, "runs", min_value=1)
    norm_policy = normalize_spending_policy(spending_policy)
    val_adj, val_cap_up, val_cap_down, val_floor = validate_guardrail_params(swr_adjustment, change_cap_upper, change_cap_lower, withdrawal_floor)
    g_vec = normalize_nonneg_sequence(guaranteed_inflows, horizon, "guaranteed_inflows") if guaranteed_inflows is not None else [0.0] * horizon
    is_dynamic = norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC and val_adj > 0.0
    has_inflows = guaranteed_inflows is not None and any(g_val > 0.0 for g_val in g_vec)

    if not is_dynamic and not has_inflows:
        if ann_wd == 0.0:
            return 0.0
        if vol_val <= ZERO_VOL_THRESHOLD:
            return calculate_zero_vol_breakeven_cagr(initial_balance=init_bal, annual_withdrawal=ann_wd, horizon_years=horizon)
        return bisect_survival_cagr_with_step_up(
            lambda c_val: simulate_decumulation_cone(
                cagr=c_val, volatility=vol_val, initial_balance=init_bal,
                annual_withdrawal=ann_wd, horizon_years=horizon, runs=runs_clean, seed=seed,
            ).survival_rate,
            tgt_surv, vol_val,
        )

    if ann_wd == 0.0:
        return 0.0
    min_req_spend = ann_wd * (val_floor / 100.0) if is_dynamic else ann_wd
    net_w_floor = [max(0.0, min_req_spend - g_t) for g_t in g_vec]
    if vol_val <= ZERO_VOL_THRESHOLD:
        return calculate_zero_vol_breakeven_cagr(initial_balance=init_bal, annual_withdrawal=min_req_spend, horizon_years=horizon, net_withdrawals=net_w_floor)
    if all(w_val == 0.0 for w_val in net_w_floor) and all(max(0.0, ann_wd - g_t) == 0.0 for g_t in g_vec):
        return 0.0
    return bisect_survival_cagr_with_step_up(
        lambda c_val: _simulate_inflow_guardrail_survival_rate(
            cagr=c_val, volatility=vol_val, initial_balance=init_bal, annual_withdrawal=ann_wd,
            horizon_years=horizon, runs=runs_clean, seed=seed, g_vec=g_vec, is_dynamic=is_dynamic,
            val_adj=val_adj, val_cap_up=val_cap_up, val_cap_down=val_cap_down,
            val_floor=val_floor, has_inflows=has_inflows,
        ),
        tgt_surv, vol_val,
    )


@functools.lru_cache(maxsize=512)
def _cached_iso_survival_cagr(target_survival_rate: float, vol_pct_rounded: float, swr_rounded: float, horizon_years: int, runs: int = 1000) -> float:
    """Memoizes root-found Iso-Survival CAGR (%) for off-grid horizons, SWRs, or volatilities."""
    return float(solve_iso_survival_cagr(target_survival_rate=target_survival_rate, volatility=vol_pct_rounded / 100.0, initial_balance=1_000_000.0, annual_withdrawal=1_000_000.0 * swr_rounded, horizon_years=horizon_years, runs=runs) * 100.0)


@functools.lru_cache(maxsize=512)
def _cached_iso_survival_cagr_with_policy(
    target_survival_rate: float, vol_pct_rounded: float, scaled_wd_rounded: float, horizon_years: int,
    inflows_tuple: Tuple[float, ...], spending_policy: str, swr_adj_rounded: float,
    cap_up_rounded: float, cap_down_rounded: float, floor_rounded: float, runs: int = 1000,
) -> float:
    return float(solve_iso_survival_cagr(target_survival_rate=target_survival_rate, volatility=vol_pct_rounded / 100.0, initial_balance=1_000_000.0, annual_withdrawal=scaled_wd_rounded, horizon_years=horizon_years, runs=runs, guaranteed_inflows=inflows_tuple if inflows_tuple else None, spending_policy=spending_policy, swr_adjustment=swr_adj_rounded, change_cap_upper=cap_up_rounded, change_cap_lower=cap_down_rounded, withdrawal_floor=floor_rounded) * 100.0)


CANONICAL_BENCHMARK_VOL_GRID = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30]


@functools.lru_cache(maxsize=32)
def get_canonical_benchmark_hurdles(target_survival_rate: float, swr: float = 0.04, horizon_years: int = 30) -> List[float]:
    """Computes canonical benchmark hurdle array (%) across `CANONICAL_BENCHMARK_VOL_GRID`."""
    initial_balance, annual_withdrawal = 1_000_000.0, 1_000_000.0 * swr
    return [
        round(solve_iso_survival_cagr(target_survival_rate=target_survival_rate, volatility=vol, initial_balance=initial_balance, annual_withdrawal=annual_withdrawal, horizon_years=horizon_years) * 100.0, 2)
        for vol in CANONICAL_BENCHMARK_VOL_GRID
    ]


def calculate_portfolio_iso_survival_metrics(
    real_cagr: float, real_vol: float, target_survival_rate: float = 99.0, swr: float = 0.04,
    horizon_years: int = 30, *, initial_balance: float = 1_000_000.0,
    annual_withdrawal: Optional[float] = None, guaranteed_inflows: Optional[Sequence[float]] = None,
    spending_policy: str = "fixed", swr_adjustment: float = 0.0, change_cap_upper: float = 5.0,
    change_cap_lower: float = 2.5, withdrawal_floor: float = 100.0,
) -> Dict[str, Any]:
    """Evaluates real portfolio performance against the Iso-Survival Frontier."""
    cagr_clean, vol_clean = require_finite_float(real_cagr, "real_cagr"), require_finite_float(real_vol, "real_vol", min_value=0.0)
    tgt_surv = require_finite_float(target_survival_rate, "target_survival_rate", gt=0.0, max_value=100.0)
    swr_clean, horizon_clean = require_finite_float(swr, "swr", min_value=0.0), require_int(horizon_years, "horizon_years", min_value=1)
    init_bal = require_finite_float(initial_balance, "initial_balance", gt=0.0)
    ann_wd = init_bal * swr_clean if annual_withdrawal is None else require_finite_float(annual_withdrawal, "annual_withdrawal", min_value=0.0)
    norm_policy = normalize_spending_policy(spending_policy)
    val_adj, val_cap_up, val_cap_down, val_floor = validate_guardrail_params(swr_adjustment, change_cap_upper, change_cap_lower, withdrawal_floor)
    g_vec = normalize_nonneg_sequence(guaranteed_inflows, horizon_clean, "guaranteed_inflows") if guaranteed_inflows is not None else [0.0] * horizon_clean
    is_dynamic = norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC and val_adj > 0.0
    has_inflows, eff_swr = (guaranteed_inflows is not None and any(g_val > 0.0 for g_val in g_vec)), (swr_clean if annual_withdrawal is None else (ann_wd / init_bal))
    if (not is_dynamic and not has_inflows and eff_swr == 0.0) or ann_wd == 0.0:
        cz = round(cagr_clean, 2)
        return {"zero_vol_floor": 0.0, "required_hurdle": 0.0, "volatility_tax": 0.0, "survival_cushion": cz, "is_surplus": cz >= 0.0, "status_label": (f"+{cz:.2f}% Surplus" if cz >= 0.0 else f"{cz:.2f}% Deficit")}
    if not is_dynamic and not has_inflows:
        zero_vol_be = calculate_zero_vol_breakeven_cagr(1_000_000.0, 1_000_000.0 * eff_swr, horizon_clean) * 100.0
        vol_arr = np.array(CANONICAL_BENCHMARK_VOL_GRID) * 100.0
        req_hurdle = float(np.interp(vol_clean, vol_arr, np.array(get_canonical_benchmark_hurdles(tgt_surv, eff_swr, horizon_clean)))) if (abs(eff_swr - 0.04) < 1e-6 and horizon_clean == 30 and (abs(tgt_surv - 99.0) < 0.5 or abs(tgt_surv - 95.0) < 0.5) and vol_clean <= float(vol_arr[-1])) else _cached_iso_survival_cagr(tgt_surv, round(vol_clean, 2), round(eff_swr, 5), horizon_clean)
    else:
        min_req_spend = ann_wd * (val_floor / 100.0) if is_dynamic else ann_wd
        zero_vol_be = calculate_zero_vol_breakeven_cagr(init_bal, min_req_spend, horizon_clean, net_withdrawals=[max(0.0, min_req_spend - g_t) for g_t in g_vec]) * 100.0
        scale_f = 1_000_000.0 / init_bal
        req_hurdle = zero_vol_be if (vol_clean / 100.0) <= ZERO_VOL_THRESHOLD else _cached_iso_survival_cagr_with_policy(tgt_surv, round(vol_clean, 2), round(ann_wd * scale_f, 2), horizon_clean, tuple(round(g_val * scale_f, 2) for g_val in g_vec) if has_inflows else (), norm_policy, round(val_adj, 4), round(val_cap_up, 4), round(val_cap_down, 4), round(val_floor, 4))
    vol_tax, cushion = max(0.0, req_hurdle - zero_vol_be), cagr_clean - req_hurdle
    is_surplus = cushion >= 0.0
    return {"zero_vol_floor": round(zero_vol_be, 2), "required_hurdle": round(req_hurdle, 2), "volatility_tax": round(vol_tax, 2), "survival_cushion": round(cushion, 2), "is_surplus": is_surplus, "status_label": (f"+{cushion:.2f}% Surplus" if is_surplus else f"{cushion:.2f}% Deficit")}


def compute_iso_survival_frontier(
    target_survival_rate: float, initial_balance: float, annual_withdrawal: float,
    horizon_years: int, vol_grid: Optional[List[float]] = None, runs: int = 1000, seed: Optional[int] = 42,
) -> List[Dict[str, float]]:
    """Computes the Iso-Survival curve across a spectrum of volatility values."""
    tgt_surv = require_finite_float(target_survival_rate, "target_survival_rate", gt=0.0, max_value=100.0)
    init_bal = require_finite_float(initial_balance, "initial_balance", gt=0.0)
    ann_wd = require_finite_float(annual_withdrawal, "annual_withdrawal", min_value=0.0)
    horizon, runs_clean = require_int(horizon_years, "horizon_years", min_value=1), require_int(runs, "runs", min_value=1)
    if vol_grid is None:
        vol_grid = [0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24]
    zero_vol_cagr = calculate_zero_vol_breakeven_cagr(initial_balance=init_bal, annual_withdrawal=ann_wd, horizon_years=horizon)
    frontier = []
    for vol in vol_grid:
        vol_f = require_finite_float(vol, "vol_grid item", min_value=0.0)
        req_cagr = solve_iso_survival_cagr(target_survival_rate=tgt_surv, volatility=vol_f, initial_balance=init_bal, annual_withdrawal=ann_wd, horizon_years=horizon, runs=runs_clean, seed=seed)
        frontier.append({"volatility": vol_f, "required_cagr": req_cagr, "volatility_tax": round(calculate_volatility_tax(req_cagr, zero_vol_cagr), 4)})
    return frontier


class _FastAxisIndexer:
    """Precomputed O(1) uniform / 2-slope piecewise / bisect fallback 1D grid axis locator."""

    __slots__ = ("pts", "n_m2", "g_min", "g_max", "mode", "inv_step", "knee_idx", "knee_val", "inv_step_hi",)

    def __init__(self, grid: np.ndarray) -> None:
        pts = tuple(float(x) for x in grid)
        n = len(pts)
        if n < 2:
            raise ValueError("Grid axis must contain at least 2 nodes.")
        self.pts, self.n_m2, self.g_min, self.g_max = pts, n - 2, pts[0], pts[-1]
        self.knee_idx, self.knee_val, self.inv_step_hi = 0, 0.0, 0.0
        diffs = [pts[i + 1] - pts[i] for i in range(n - 1)]
        d0 = diffs[0]
        if d0 > 0.0 and all(abs(d - d0) <= 1e-7 * max(1.0, d0) for d in diffs):
            self.mode, self.inv_step = 0, 1.0 / d0
        else:
            k_idx = next((i for i in range(1, len(diffs)) if abs(diffs[i] - d0) > 1e-7 * max(1.0, d0)), -1)
            d1 = diffs[k_idx] if k_idx > 0 else 0.0
            if k_idx > 0 and d0 > 0.0 and d1 > 0.0 and all(abs(diffs[j] - d1) <= 1e-7 * max(1.0, d1) for j in range(k_idx, len(diffs))):
                self.mode, self.inv_step = 1, 1.0 / d0
                self.knee_idx, self.knee_val, self.inv_step_hi = k_idx, pts[k_idx], 1.0 / d1
            else:
                self.mode, self.inv_step = 2, 0.0

    def locate(self, q: float) -> Tuple[int, float]:
        g_min, g_max, pts, n_m2, mode = self.g_min, self.g_max, self.pts, self.n_m2, self.mode
        v = g_min if q <= g_min else (g_max if q >= g_max else q)
        if mode == 0:
            idx = int((v - g_min) * self.inv_step)
        elif mode == 1:
            kv = self.knee_val
            idx = int((v - g_min) * self.inv_step) if v < kv else (self.knee_idx + int((v - kv) * self.inv_step_hi))
        else:
            idx = bisect.bisect_right(pts, v) - 1
        if idx < 0:
            idx = 0
        elif idx > n_m2:
            idx = n_m2
        if v < pts[idx] and idx > 0:
            idx -= 1
        elif v >= pts[idx + 1] and idx < n_m2:
            idx += 1
        x0, x1 = pts[idx], pts[idx + 1]
        return idx, ((v - x0) / (x1 - x0) if x1 > x0 else 0.0)


def _build_fed_ordinary_tuple(norm_fs: str) -> Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]:
    brs = FEDERAL_INCOME_BRACKETS[norm_fs]
    lims, rates = tuple(float(lim) for _r, lim in brs[:-1]), tuple(float(r) for r, _lim in brs)
    lows, bases = (0.0,) + lims, [0.0] * len(rates)
    for idx in range(1, len(rates)):
        bases[idx] = bases[idx - 1] + (lims[idx - 1] - lows[idx - 1]) * rates[idx - 1]
    return lims, lows, rates, tuple(bases)

_PRECOMPILED_FED_LUTS: Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]] = {
    fs_k: _build_fed_ordinary_tuple(fs_k) for fs_k in FEDERAL_INCOME_BRACKETS
}
_PS_MASK_CORNERS: Tuple[Tuple[float, float, float, float, float, float, float, float], ...] = tuple(
    (
        1.0 if (m & 1) else 0.0, 1.0 if (m & 2) else 0.0, 1.0 if (m & 4) else 0.0, 1.0 if (m & 8) else 0.0,
        1.0 if (m & 16) else 0.0, 1.0 if (m & 32) else 0.0, 1.0 if (m & 64) else 0.0, 1.0 if (m & 128) else 0.0,
    )
    for m in range(256)
)


class YearPolicyContext:
    """Per-(age, cal_year) precompiled analytical O(1) statutory constants and exact scalar evaluator."""

    __slots__ = (
        "age", "cal_year", "final_age", "eval_age", "is_mfj", "is_mfs", "eff_fs", "eff_hh",
        "stat_age", "is_u65", "prim_alive", "sp_alive", "is_survivor", "eff_spouse_diff",
        "owner_age_prim", "owner_age_yng", "pen_age_prim", "pen_age_yng",
        "min_pen_age", "max_pen_age", "is_pre60", "n_seniors", "medicare_base_cost",
        "ss_inc", "other_ord_inc", "nontax_in", "sched_spend", "med_outflow",
        "planned_qcd_prim", "planned_qcd_yng", "yr_sched_a", "mkt_prem_hh", "avoid_med",
        "rmd_rate_prim", "rmd_rate_yng", "n_seniors_t2", "eff_fs_t2", "disc_2", "comp_rem",
        "ss_pts", "ss_ms", "fut_sched_spends", "fut_inflows", "uses_sleeve_loc", "active_state", "top_state_cg_rate",
        "irmaa_min_thresh", "irmaa_t2_min_thresh", "discontinuous_magi_cliffs",
        "has_beneficiaries", "enable_sepp", "simple_rmd_ok", "_is_extended_yr",
        "_has_ss", "_ss_t1", "_ss_t2", "_half_ss", "_ss_50_cap", "_ss_85_cap", "_ss_b50",
        "_irmaa_t2_pv", "_cliff_surf_id", "_cliff_mask", "_cell_mode", "_flat_pol_3d", "_flat_val_next",
        "_fast_post60_fn", "_fast_post60_2fn", "_score_post60_cand", "eval_exact_bill_agi_health", "invert_post65_magi", "map_target_magi",
    )

    def __init__(
        self, *, age: int, cal_year: int, final_age: int, mean_real_return: float,
        profile: TaxPlanningProfile, schedules: RetirementSchedules,
    ) -> None:
        self.age, self.cal_year, self.final_age = age, cal_year, final_age
        is_mfj = profile.is_mfj
        self.is_mfj = is_mfj
        raw_fs, eff_hh, stat_age, _stat_by, prim_alive, sp_alive = profile.survivor_status_at(age)
        eff_fs = normalize_filing_status(raw_fs)
        self.eff_fs = eff_fs
        is_mfj_fs, is_mfs = (eff_fs == FILING_STATUS_MARRIED_JOINT), (eff_fs == FILING_STATUS_MARRIED_SEP)
        self.is_mfs, self.eff_hh, self.stat_age, self.is_u65 = is_mfs, eff_hh, stat_age, (stat_age < SENIOR_AGE)
        self.prim_alive, self.sp_alive = prim_alive, sp_alive
        is_survivor = bool(is_mfj and (prim_alive != sp_alive))
        self.is_survivor = is_survivor
        eval_age = stat_age if is_survivor else age
        self.eval_age = eval_age
        self.eff_spouse_diff = profile.eff_spouse_age_diff if (is_mfj and not is_survivor) else 0
        sp_age = profile.spouse_age_at(age)
        oa_p, oa_y = (stat_age if is_survivor else age), (stat_age if is_survivor else (sp_age if sp_age is not None else age))
        self.owner_age_prim, self.owner_age_yng = oa_p, oa_y
        pa_p, pa_y = (ROTH_PENALTY_FREE_AGE if not prim_alive else oa_p), (ROTH_PENALTY_FREE_AGE if (is_mfj and not sp_alive) else oa_y)
        self.pen_age_prim, self.pen_age_yng = pa_p, pa_y
        min_pa = min(pa_p, pa_y) if (is_mfj and not is_survivor) else pa_p
        self.min_pen_age, self.max_pen_age = min_pa, (max(pa_p, pa_y) if (is_mfj and not is_survivor) else pa_p)
        self.is_pre60 = min_pa < ROTH_PENALTY_FREE_AGE

        n_sen = profile.num_seniors_at_age(age)
        med_base = MEDICARE_BASE_PREMIUM * n_sen
        self.n_seniors, self.medicare_base_cost = n_sen, med_base
        ss_inc = schedules.ss_at_age(age, profile)
        self.ss_inc = ss_inc
        self.other_ord_inc = schedules.pension_at_age(age, profile) + schedules.supplemental_at_age(age)
        self.nontax_in, self.sched_spend = schedules.nontaxable_at_age(age), schedules.spend_at_age(age)
        self.med_outflow = max(0.0, float(schedules.medical_at_age(age)))
        qp, qy = schedules.qcd_at_age(age)
        self.planned_qcd_prim, self.planned_qcd_yng = qp, qy
        self.has_beneficiaries, self.enable_sepp = bool(profile.beneficiary_specs), bool(profile.enable_sepp)
        self.simple_rmd_ok = bool(not is_survivor and qp <= 0.0 and qy <= 0.0)
        self.uses_sleeve_loc = bool(profile.uses_sleeve_asset_location and (profile.w_bond > 1e-9 or profile.w_cash > 1e-9))
        self._is_extended_yr = bool(self.has_beneficiaries or self.enable_sepp or self.is_pre60 or not self.simple_rmd_ok or self.uses_sleeve_loc)

        yr_sched_a: Optional[ScheduleADeductionInputs] = profile.schedule_a_for_year(cal_year)
        self.yr_sched_a = yr_sched_a
        mkt_hh = float(profile.per_person_aca_premium) * max(0, eff_hh - n_sen)
        self.mkt_prem_hh, self.avoid_med = mkt_hh, bool(profile.avoid_medicaid)

        both_alive_mfj = bool(is_mfj and prim_alive and sp_alive)
        p_by = int(profile.birth_year) if profile.birth_year is not None else (cal_year - age)
        f_p = get_joint_life_rmd_factor(oa_p, oa_y if both_alive_mfj else None, is_mfj=both_alive_mfj) if (prim_alive and oa_p >= get_rmd_start_age(p_by)) else 0.0
        self.rmd_rate_prim = (1.0 / f_p) if f_p > 0.0 else 0.0
        if is_mfj and sp_alive:
            y_by = int(profile.spouse_birth_year) if profile.spouse_birth_year is not None else (cal_year - oa_y)
            f_y = get_joint_life_rmd_factor(oa_y, oa_p if both_alive_mfj else None, is_mfj=both_alive_mfj) if oa_y >= get_rmd_start_age(y_by) else 0.0
            self.rmd_rate_yng = (1.0 / f_y) if f_y > 0.0 else 0.0
        else:
            self.rmd_rate_yng = 0.0

        if (age + 2) < final_age:
            self.n_seniors_t2, self.eff_fs_t2 = profile.num_seniors_at_age(age + 2), normalize_filing_status(profile.survivor_status_at(age + 2)[0])
        else:
            self.n_seniors_t2, self.eff_fs_t2 = 0, eff_fs
        g1 = max(1e-6, 1.0 + mean_real_return)
        self.disc_2 = g1 * g1
        self.comp_rem = 2.0 * ((1.0 + max(0.0, mean_real_return)) ** max(1, final_age - age - 1))

        inf_rate = float(profile.inflation_rate)
        defl = get_statutory_deflator(tax_year=cal_year, inflation_rate=inf_rate)
        loss_cap = CAPITAL_LOSS_DEDUCTION_LIMIT[eff_fs] / defl
        has_ss = ss_inc > 0.0
        if has_ss:
            t1_b, t2_b = SOCIAL_SECURITY_COMBINED_INCOME_LIMITS[eff_fs]
            ss_t1, ss_t2 = t1_b / defl, t2_b / defl
            half_ss = ss_50_cap = 0.5 * ss_inc
            ss_85_cap, ss_b50 = 0.85 * ss_inc, 0.5 * min(ss_inc, max(0.0, ss_t2 - ss_t1))
            self.ss_pts, self.ss_ms = build_post65_ss_inversion_knots(ss_inc, eff_fs, cal_year, inf_rate)
        else:
            ss_t1 = ss_t2 = half_ss = ss_50_cap = ss_85_cap = ss_b50 = 0.0
            self.ss_pts = self.ss_ms = ()
        self._has_ss, self._ss_t1, self._ss_t2 = has_ss, ss_t1, ss_t2
        self._half_ss, self._ss_50_cap, self._ss_85_cap, self._ss_b50 = half_ss, ss_50_cap, ss_85_cap, ss_b50

        if self.is_pre60:
            aks = [age + k for k in range(1, 5) if (age + k) < final_age]
            self.fut_sched_spends = tuple(schedules.spend_at_age(ak) for ak in aks)
            self.fut_inflows = tuple(schedules.ss_at_age(ak, profile) + schedules.pension_at_age(ak, profile) + schedules.supplemental_at_age(ak) + schedules.nontaxable_at_age(ak) for ak in aks)
        else:
            self.fut_sched_spends = self.fut_inflows = ()

        niit_thresh = NIIT_THRESHOLDS[eff_fs] / defl
        eff_sen_fed = min(n_sen, 2 if is_mfj_fs else 1) if n_sen > 0 else 0
        std_plus_65 = STANDARD_DEDUCTION[eff_fs] + (AGE_65_ADD_ON[eff_fs] * eff_sen_fed if eff_sen_fed > 0 else 0.0)
        sb_active = bool(eff_sen_fed > 0 and not is_mfs and cal_year >= SENIOR_BONUS_START_YEAR and (cal_year <= SENIOR_BONUS_END_YEAR or bool(profile.extend_senior_bonus)))
        sb_max, sb_lim, sb_slope = (((SENIOR_BONUS_AMOUNT * eff_sen_fed) / defl), (SENIOR_BONUS_LIMIT[eff_fs] / defl), (0.06 * eff_sen_fed)) if sb_active else (0.0, 0.0, 0.0)

        mfs_scale = 0.5 if is_mfs else 1.0
        salt_floor = (OBBBA_SALT_FLOOR * mfs_scale) / defl
        salt_obbba = (OBBBA_SALT_START_YEAR <= cal_year <= OBBBA_SALT_END_YEAR) or (cal_year > OBBBA_SALT_END_YEAR and bool(profile.extend_salt_cap))
        if salt_obbba:
            s_idx = (1.0 + OBBBA_SALT_ANNUAL_INDEX_RATE) ** max(0, cal_year - OBBBA_SALT_START_YEAR)
            salt_cap_real, salt_thresh_real = (OBBBA_SALT_CAP_BASE_2025 * mfs_scale * s_idx) / defl, (OBBBA_SALT_PHASEOUT_THRESHOLD_2025 * mfs_scale * s_idx) / defl
        else:
            salt_cap_real, salt_thresh_real = salt_floor, 0.0

        has_sched_a = yr_sched_a is not None
        sa_prop, sa_mort, sa_char, sa_med = (yr_sched_a.property_tax, yr_sched_a.mortgage_interest, yr_sched_a.charitable, yr_sched_a.medical) if yr_sched_a is not None else (0.0, 0.0, 0.0, 0.0)

        f_lims, f_lows, f_rates, f_bases = _PRECOMPILED_FED_LUTS[eff_fs]
        fl0, fl1, fl2, fl3, fl4, fl5 = f_lims
        fw1, fw2, fw3, fw4, fw5, fw6 = f_lows[1], f_lows[2], f_lows[3], f_lows[4], f_lows[5], f_lows[6]
        fr0, fr1, fr2, fr3, fr4, fr5, fr6 = f_rates
        fb1, fb2, fb3, fb4, fb5, fb6 = f_bases[1], f_bases[2], f_bases[3], f_bases[4], f_bases[5], f_bases[6]
        cg_brs = CAPITAL_GAINS_TAX_BRACKETS[eff_fs]
        cg_lim0, cg_lim1 = float(cg_brs[0][1]), float(cg_brs[1][1])

        active_state, relocated = resolve_active_state_for_year(base_state=profile.state, future_state=profile.future_state, future_state_year=profile.future_state_year, tax_year=cal_year)
        self.active_state = active_state
        self.top_state_cg_rate = resolve_state_top_ltcg_rate(active_state, eff_fs, profile)
        evaluate_progressive_state_tax_scalar(0.0, active_state, eff_fs, local_tax_rate=profile.local_tax_rate, flat_state_tax_rate_override=profile.flat_state_tax_rate_override)
        eff_local_pct = 0.0 if (relocated and active_state != profile.state.strip().upper()) else float(profile.local_tax_rate)
        eff_local_dec = (eff_local_pct / 100.0) if eff_local_pct > 0.0 else 0.0
        has_flat_ovr = profile.flat_state_tax_rate_override is not None
        flat_ovr_dec = (max(0.0, float(profile.flat_state_tax_rate_override)) / 100.0) if has_flat_ovr else 0.0

        spouse_age_fr = eval_age + (self.eff_spouse_diff if is_mfj_fs else 0)
        eff_max_oa = max(eval_age, spouse_age_fr if is_mfj_fs else eval_age, SENIOR_AGE if n_sen > 0 else 0)
        eff_sen_st = min(max(0, n_sen if n_sen > 0 else (1 if eval_age >= SENIOR_AGE else 0)), 2 if is_mfj_fs else 1)
        wa_ded = WA_LTCG_STANDARD_DEDUCTION * mfs_scale
        eff_ut_rate = min(1.0, flat_ovr_dec) if has_flat_ovr else get_state_top_marginal_rate("UT", eff_fs)

        ssm, st_ss_a, st_ss_b, st_is_flat, st_flat_rate = 0, 0.0, 0.0, True, 0.0
        st_lims: Tuple[float, ...] = ()
        st_lows: Tuple[float, ...] = ()
        st_rates: Tuple[float, ...] = ()
        st_bases: Tuple[float, ...] = ()
        if (active_state in NO_INCOME_TAX_STATES and (has_flat_ovr or eff_local_dec <= 0.0)) or (has_flat_ovr and flat_ovr_dec <= 0.0):
            st_mode, st_ret_exempt, st_cg_mult, st_ded = 0, False, 1.0, 0.0
        elif active_state == "WA":
            st_mode, st_ret_exempt, st_cg_mult, st_ded = 1, False, 1.0, 0.0
            if has_flat_ovr:
                st_is_flat, st_flat_rate = True, flat_ovr_dec
            else:
                la, lwa, ra, ba = STATE_BRACKET_LUTS["WA"][eff_fs]
                st_lims, st_lows, st_rates, st_bases = tuple(float(x) for x in la), tuple(float(x) for x in lwa), tuple(float(x) for x in ra), tuple(float(x) for x in ba)
                st_is_flat = len(st_lims) == 0
                if st_is_flat:
                    st_flat_rate = st_rates[0] + eff_local_dec
        elif active_state in NO_INCOME_TAX_STATES:
            rule_us = STATE_TAX_RULES["US"]
            st_mode, st_ret_exempt, st_cg_mult, st_ded, st_is_flat, st_flat_rate = 2, False, 1.0 - rule_us.ltcg_exclusion_pct, rule_us.deduction_for(eff_fs, eff_sen_st), True, eff_local_dec
        else:
            rule_st = STATE_TAX_RULES[active_state]
            st_mode, st_ret_exempt, st_cg_mult, st_ded = 3, is_state_retirement_income_exempt(active_state, eff_max_oa), 1.0 - rule_st.ltcg_exclusion_pct, rule_st.deduction_for(eff_fs, eff_sen_st)
            if has_flat_ovr:
                st_is_flat, st_flat_rate = True, flat_ovr_dec
            else:
                la, lwa, ra, ba = STATE_BRACKET_LUTS[active_state][eff_fs]
                st_lims, st_lows, st_rates, st_bases = tuple(float(x) for x in la), tuple(float(x) for x in lwa), tuple(float(x) for x in ra), tuple(float(x) for x in ba)
                st_is_flat = len(st_lims) == 0
                if st_is_flat:
                    st_flat_rate = st_rates[0] + eff_local_dec
            if has_ss and active_state in STATES_TAXING_SOCIAL_SECURITY:
                is_mfj_hoh = eff_fs in (FILING_STATUS_MARRIED_JOINT, FILING_STATUS_HOH)
                if active_state == "CO":
                    ssm, st_ss_a = (0, 0.0) if ((not is_mfj_fs and (eff_sen_st >= 1 or eval_age >= 65)) or (is_mfj_fs and eff_sen_st >= 2)) else ((1, 0.0) if (is_mfj_fs and eff_sen_st == 1) else ((2, 95_000.0 if is_mfj_fs else 75_000.0) if (55 <= eval_age < 65) else (3, 0.0)))
                elif active_state == "CT":
                    ssm, st_ss_a, st_ss_b = 4, (100_000.0 if is_mfj_hoh else 75_000.0), 0.25 * ss_inc
                elif active_state == "MN":
                    ssm, st_ss_a, st_ss_b = 5, (108_320.0 if is_mfj_fs else (54_160.0 if is_mfs else 84_490.0)), 0.10 / (2_000.0 if is_mfs else 4_000.0)
                elif active_state == "NM":
                    ssm, st_ss_a = 6, (150_000.0 if is_mfj_hoh else (75_000.0 if is_mfs else 100_000.0))
                elif active_state == "RI":
                    ssm, st_ss_a = (6, (133_750.0 if is_mfj_fs else 107_000.0)) if (eff_sen_st > 0 or eval_age >= SOCIAL_SECURITY_FULL_RETIREMENT_AGE) else (3, 0.0)
                elif active_state == "VT":
                    ssm, st_ss_a = 7, (65_000.0 if is_mfj_fs else 50_000.0)
                elif active_state == "UT" and eff_ut_rate > 0.0:
                    ssm, st_ss_a, st_ss_b = 8, (75_000.0 if is_mfj_fs else (37_500.0 if is_mfs else 45_000.0)), 0.025 / eff_ut_rate
                elif active_state != "UT":
                    ssm = 3

        tiers_now = IRMAA_TIERS.get(eff_fs, [])
        irmaa_min = float(tiers_now[0]) if (n_sen > 0 and tiers_now) else float("inf")
        self.irmaa_min_thresh = irmaa_min
        if n_sen > 0 and tiers_now:
            eff_sn = min(n_sen, 2 if is_mfj_fs else 1)
            ci_now = IRMAA_MFS_COST_TIER_INDICES if is_mfs else range(len(tiers_now))
            last_n = len(tiers_now) - 1
            irmaa_now_tiers: Tuple[Tuple[float, bool, float], ...] = tuple((float(ln), idx_n == last_n, IRMAA_COST_PER_PERSON[cn] * eff_sn) for idx_n, (ln, cn) in enumerate(zip(tiers_now, ci_now)))
        else:
            irmaa_now_tiers = ()
        has_irmaa_now = bool(irmaa_now_tiers)

        tiers_t2 = IRMAA_TIERS.get(self.eff_fs_t2, [])
        self.irmaa_t2_min_thresh = float(tiers_t2[0]) if (self.n_seniors_t2 > 0 and tiers_t2) else float("inf")
        if self.n_seniors_t2 > 0 and tiers_t2:
            eff_s2 = min(self.n_seniors_t2, 2 if self.eff_fs_t2 == FILING_STATUS_MARRIED_JOINT else 1)
            ci2 = IRMAA_MFS_COST_TIER_INDICES if self.eff_fs_t2 == FILING_STATUS_MARRIED_SEP else range(len(tiers_t2))
            last_2 = len(tiers_t2) - 1
            self._irmaa_t2_pv: Tuple[Tuple[float, bool, float], ...] = tuple((float(l2), idx2 == last_2, IRMAA_COST_PER_PERSON[c2] * eff_s2 / self.disc_2) for idx2, (l2, c2) in enumerate(zip(tiers_t2, ci2)))
        else:
            self._irmaa_t2_pv = ()

        cliffs: List[float] = []
        if mkt_hh > 0.0 and not is_mfs:
            fpl_v = calculate_fpl(eff_hh, active_state)
            aca_inv_fpl, aca_400_lim = 1.0 / fpl_v, 4.0 * fpl_v
            is_non_exp = active_state in MEDICAID_NON_EXPANSION_STATES
            aca_fpl_floor = MEDICAID_FPL_NON_EXPANSION if is_non_exp else MEDICAID_FPL_EXPANSION
            med_zero = (not self.avoid_med) and (not is_non_exp)
            cliffs.extend((calculate_medicaid_magi_threshold(eff_hh, active_state), aca_400_lim))
        else:
            aca_inv_fpl, aca_400_lim, aca_fpl_floor, med_zero = 0.0, 0.0, 0.0, False
        if self.n_seniors_t2 > 0:
            cliffs.extend(float(l2) for l2 in tiers_t2 if math.isfinite(l2))
        self.discontinuous_magi_cliffs: Tuple[float, ...] = tuple(sorted(set(cliffs)))
        self._cliff_surf_id, self._cliff_mask, self._cell_mode = 0, b"", b""
        self._flat_pol_3d: Optional[List[float]] = None
        self._flat_val_next: Optional[List[float]] = None
        bisect_r = bisect.bisect_right
        st_flat_no_ss = bool(st_mode == 3 and st_is_flat and (ssm == 0 or not has_ss))
        simple_std_ded = bool(not has_sched_a and not sb_active)

        def _eval_exact(
            gross_ord: float, ltcg_val: float,
            taxable_interest: float = 0.0, lookback_magi: Optional[float] = None,
        ) -> Tuple[float, float, float]:
            agi_cg = ltcg_val if ltcg_val >= -loss_cap else -loss_cap
            if taxable_interest > 0.0:
                eff_int = taxable_interest
                if gross_ord >= eff_int:
                    non_nii_ord, ord_plus_int = gross_ord - eff_int, gross_ord
                else:
                    non_nii_ord, ord_plus_int = 0.0, eff_int
            else:
                eff_int = 0.0
                non_nii_ord = ord_plus_int = gross_ord if gross_ord > 0.0 else 0.0
            if has_ss:
                comb = gross_ord + agi_cg + half_ss
                t_ss = 0.0 if comb <= ss_t1 else ((ss_50_cap if 0.5 * (comb - ss_t1) > ss_50_cap else 0.5 * (comb - ss_t1)) if comb <= ss_t2 else (ss_85_cap if (ss_b50 + 0.85 * (comb - ss_t2)) > ss_85_cap else (ss_b50 + 0.85 * (comb - ss_t2))))
                agi_val = gross_ord + t_ss + agi_cg
                if ord_plus_int == gross_ord:
                    fed_t_ss, f_agi = t_ss, agi_val
                else:
                    comb_f = ord_plus_int + agi_cg + half_ss
                    fed_t_ss = 0.0 if comb_f <= ss_t1 else ((ss_50_cap if 0.5 * (comb_f - ss_t1) > ss_50_cap else 0.5 * (comb_f - ss_t1)) if comb_f <= ss_t2 else (ss_85_cap if (ss_b50 + 0.85 * (comb_f - ss_t2)) > ss_85_cap else (ss_b50 + 0.85 * (comb_f - ss_t2))))
                    f_agi = ord_plus_int + fed_t_ss + agi_cg
            else:
                t_ss = fed_t_ss = 0.0
                agi_val, f_agi = gross_ord + agi_cg, ord_plus_int + agi_cg

            if st_flat_no_ss:
                st_b0 = (0.0 if st_ret_exempt else non_nii_ord) + eff_int + (agi_cg * st_cg_mult if agi_cg > 0.0 else agi_cg) - st_ded
                s_tax = st_b0 * st_flat_rate if st_b0 > 0.0 else 0.0
            elif st_mode == 0:
                s_tax = 0.0
            elif st_mode == 1:
                st_base = (agi_cg - wa_ded) if agi_cg > wa_ded else 0.0
                if st_base <= 0.0:
                    s_tax = 0.0
                elif st_is_flat:
                    s_tax = st_base * st_flat_rate
                else:
                    si = bisect_r(st_lims, st_base)
                    s_tax = st_bases[si] + (st_base - st_lows[si]) * st_rates[si] + st_base * eff_local_dec
            elif st_mode == 2:
                st_base = non_nii_ord + eff_int + (agi_cg * st_cg_mult if agi_cg > 0.0 else agi_cg) - st_ded
                s_tax = (st_base * st_flat_rate) if st_base > 0.0 else 0.0
            else:
                st_ord = 0.0 if st_ret_exempt else non_nii_ord
                if ssm == 0 or fed_t_ss <= 0.0:
                    st_ss = 0.0
                elif ssm == 3:
                    st_ss = fed_t_ss
                elif ssm == 1:
                    sub_co = 0.5 * fed_t_ss
                    st_ss = fed_t_ss - (20_000.0 if sub_co < 20_000.0 else sub_co)
                    if st_ss < 0.0:
                        st_ss = 0.0
                elif ssm == 2:
                    st_ss = 0.0 if f_agi <= st_ss_a else (fed_t_ss - 20_000.0 if fed_t_ss > 20_000.0 else 0.0)
                elif ssm == 4:
                    st_ss = 0.0 if f_agi < st_ss_a else (st_ss_b if fed_t_ss > st_ss_b else fed_t_ss)
                elif ssm == 5:
                    pct_mn = (f_agi - st_ss_a) * st_ss_b
                    st_ss = 0.0 if f_agi <= st_ss_a else (fed_t_ss * (1.0 if pct_mn >= 1.0 else pct_mn))
                elif ssm == 6:
                    st_ss = 0.0 if f_agi <= st_ss_a else fed_t_ss
                elif ssm == 7:
                    st_ss = 0.0 if f_agi <= st_ss_a else (fed_t_ss if f_agi >= st_ss_a + 10_000.0 else fed_t_ss * ((f_agi - st_ss_a) * 0.0001))
                else:
                    ut_v = (f_agi - st_ss_a) * st_ss_b
                    st_ss = 0.0 if f_agi <= st_ss_a else (fed_t_ss if ut_v > fed_t_ss else ut_v)
                st_base = st_ord + eff_int + st_ss + (agi_cg * st_cg_mult if agi_cg > 0.0 else agi_cg) - st_ded
                if st_base <= 0.0:
                    s_tax = 0.0
                elif st_is_flat:
                    s_tax = st_base * st_flat_rate
                else:
                    si = bisect_r(st_lims, st_base)
                    s_tax = st_bases[si] + (st_base - st_lows[si]) * st_rates[si] + st_base * eff_local_dec

            nii = eff_int + agi_cg
            niit_ex = f_agi - niit_thresh
            niit_tax = (NIIT_RATE * (nii if nii < niit_ex else niit_ex)) if (nii > 0.0 and niit_ex > 0.0) else 0.0

            if simple_std_ded and s_tax <= std_plus_65:
                deduction = std_plus_65
            else:
                if has_sched_a or s_tax > std_plus_65:
                    if not salt_obbba or f_agi <= salt_thresh_real:
                        salt_cap = salt_cap_real
                    else:
                        sc_raw = salt_cap_real - OBBBA_SALT_PHASEOUT_RATE * (f_agi - salt_thresh_real)
                        salt_cap = salt_floor if sc_raw < salt_floor else sc_raw
                    salt_tot = s_tax + sa_prop
                    ded_salt = salt_cap if salt_tot > salt_cap else salt_tot
                    if has_sched_a:
                        pos_agi = f_agi if f_agi > 0.0 else 0.0
                        med_ex = sa_med - SCHEDULE_A_MEDICAL_AGI_FLOOR_RATE * pos_agi
                        char_cap = SCHEDULE_A_CHARITABLE_AGI_CAP_RATE * pos_agi
                        item_ded = ded_salt + sa_mort + (char_cap if sa_char > char_cap else sa_char) + (med_ex if med_ex > 0.0 else 0.0)
                    else:
                        item_ded = ded_salt
                else:
                    item_ded = 0.0
                sr_bonus = 0.0 if not sb_active else (sb_max if f_agi <= sb_lim else max(0.0, sb_max - (f_agi - sb_lim) * sb_slope))
                deduction = (item_ded if item_ded > std_plus_65 else std_plus_65) + sr_bonus
            tot_ord = ord_plus_int + fed_t_ss + (agi_cg if agi_cg < 0.0 else 0.0)
            tax_inc = (tot_ord - deduction) if tot_ord > deduction else 0.0
            if tax_inc <= 0.0:
                ord_tax = 0.0
            elif tax_inc <= fl2:
                ord_tax = (tax_inc * fr0) if tax_inc <= fl0 else ((fb1 + (tax_inc - fw1) * fr1) if tax_inc <= fl1 else (fb2 + (tax_inc - fw2) * fr2))
            elif tax_inc <= fl4:
                ord_tax = (fb3 + (tax_inc - fw3) * fr3) if tax_inc <= fl3 else (fb4 + (tax_inc - fw4) * fr4)
            else:
                ord_tax = (fb5 + (tax_inc - fw5) * fr5) if tax_inc <= fl5 else (fb6 + (tax_inc - fw6) * fr6)

            unused_ded = (deduction - tot_ord) if deduction > tot_ord else 0.0
            tax_cg = (agi_cg - unused_ded) if agi_cg > unused_ded else 0.0
            if tax_cg <= 0.0:
                cg_tax = 0.0
            else:
                top_stack = tax_inc + tax_cg
                if top_stack <= cg_lim0:
                    cg_tax = 0.0
                else:
                    lo_15 = tax_inc if tax_inc > cg_lim0 else cg_lim0
                    hi_15 = top_stack if top_stack < cg_lim1 else cg_lim1
                    cg_tax = (hi_15 - lo_15) * 0.15 if hi_15 > lo_15 else 0.0
                    if top_stack > cg_lim1:
                        cg_tax += (top_stack - (tax_inc if tax_inc > cg_lim1 else cg_lim1)) * 0.20

            hlth = med_base
            if mkt_hh > 0.0:
                if is_mfs:
                    hlth += mkt_hh
                else:
                    aca_m = gross_ord + ss_inc + agi_cg
                    fpl_r = aca_m * aca_inv_fpl
                    if fpl_r < aca_fpl_floor:
                        if not med_zero:
                            hlth += mkt_hh
                    elif fpl_r > 4.0:
                        hlth += mkt_hh
                    else:
                        rate_a = 0.0210 if fpl_r <= 1.33 else ((0.0314 + (fpl_r - 1.33) * (0.0105 / 0.17)) if fpl_r <= 1.50 else ((0.0419 + (fpl_r - 1.50) * 0.0482) if fpl_r <= 2.00 else ((0.0660 + (fpl_r - 2.00) * 0.0368) if fpl_r <= 2.50 else ((0.0844 + (fpl_r - 2.50) * 0.0304) if fpl_r <= 3.00 else 0.0996))))
                        sub = mkt_hh - aca_m * rate_a
                        hlth += (mkt_hh - sub) if sub > 0.0 else mkt_hh

            if has_irmaa_now:
                lb_val = agi_val if lookback_magi is None else lookback_magi
                if lb_val >= irmaa_min:
                    ic_now = 0.0
                    for lim_n, is_last_n, cost_n in irmaa_now_tiers:
                        if (lb_val >= lim_n) if is_last_n else (lb_val > lim_n):
                            ic_now = cost_n
                        else:
                            break
                    hlth += ic_now

            return ord_tax + cg_tax + niit_tax + s_tax + hlth, agi_val, hlth

        self.eval_exact_bill_agi_health = _eval_exact
        pts_loc, ms_loc = self.ss_pts, self.ss_ms
        n_ss_seg = len(pts_loc) - 1
        m0_ss, m_top_ss, ss85 = (ms_loc[0], ms_loc[-1], ss_85_cap) if (has_ss and n_ss_seg > 0) else (0.0, 0.0, 0.0)
        seg_ss = tuple((ms_loc[i], ms_loc[i + 1], pts_loc[i], (pts_loc[i + 1] - pts_loc[i]) / (ms_loc[i + 1] - ms_loc[i]) if (ms_loc[i + 1] - ms_loc[i]) > 1e-12 else 0.0) for i in range(n_ss_seg)) if (has_ss and n_ss_seg > 0) else ()
        ss_n_seg = len(seg_ss)
        ss_ml0, ss_mh0, ss_pl0, ss_sl0 = seg_ss[0] if ss_n_seg >= 1 else (0.0, 0.0, 0.0, 0.0)
        ss_ml1, ss_mh1, ss_pl1, ss_sl1 = seg_ss[1] if ss_n_seg >= 2 else (0.0, 0.0, 0.0, 0.0)
        ss_ml2, _ss_mh2, ss_pl2, ss_sl2 = seg_ss[2] if ss_n_seg >= 3 else (0.0, 0.0, 0.0, 0.0)
        if not has_ss or ss_n_seg <= 0:
            self.invert_post65_magi = lambda tm: (tm if tm > 0.0 else 0.0)
        else:

            def _inv_ss(tm: float) -> float:
                if tm >= m_top_ss:
                    return tm - ss85
                if tm <= m0_ss:
                    return 0.0
                if tm <= ss_mh0:
                    return ss_pl0 + (tm - ss_ml0) * ss_sl0
                if ss_n_seg == 2 or tm <= ss_mh1:
                    return ss_pl1 + (tm - ss_ml1) * ss_sl1
                return ss_pl2 + (tm - ss_ml2) * ss_sl2

            self.invert_post65_magi = _inv_ss

        is_u65_yr, is_pre60_yr = self.is_u65, self.is_pre60
        has_inv_ss_yr = (not is_u65_yr) and has_ss and (ss_n_seg > 0)
        st_top_ub = 0.0 if st_mode == 0 else (st_flat_rate if st_is_flat else (st_rates[-1] + eff_local_dec))
        st_is_simple = st_mode <= 1 or st_ret_exempt
        st_ord_top = 0.0 if st_is_simple else st_top_ub
        ub_ord_hi, ub_cg_r, ub_int_r = fr6 + st_ord_top, 0.238 + st_top_ub, 0.038 + st_top_ub
        irmaa_max_c = irmaa_now_tiers[-1][2] if has_irmaa_now else 0.0
        ss_minus_std = ss_85_cap - std_plus_65
        base_fixed_ub = mkt_hh + med_base + (std_plus_65 - st_ded if std_plus_65 > st_ded else 0.0) * st_ord_top
        ub_quick_fix = base_fixed_ub + irmaa_max_c + (ss_minus_std * ub_ord_hi if ss_minus_std > 0.0 else 0.0)
        est_ss_off = (0.70 * ss_inc if has_ss else 0.0) - std_plus_65
        est_hlth_base = med_base + (mkt_hh * 0.35 if (mkt_hh > 0.0 and not is_mfs) else mkt_hh)

        def _map_target_magi(
            tgt_m: float, max_conv: float, gain_frac: float, c_after_spend: float,
            r_after_spend: float, base_ord: float, base_ltcg: float, bond_int: float,
            lb_magi: Optional[float], avail_hsa: float, rem_med: float, excess_inflow: float,
        ) -> float:
            if is_u65_yr:
                y_tgt = tgt_m - ss_inc
            elif not has_inv_ss_yr:
                y_tgt = tgt_m if tgt_m > 0.0 else 0.0
            elif tgt_m >= m_top_ss:
                y_tgt = tgt_m - ss85
            elif tgt_m <= m0_ss:
                y_tgt = 0.0
            elif tgt_m <= ss_mh0:
                y_tgt = ss_pl0 + (tgt_m - ss_ml0) * ss_sl0
            elif ss_n_seg == 2 or tgt_m <= ss_mh1:
                y_tgt = ss_pl1 + (tgt_m - ss_ml1) * ss_sl1
            else:
                y_tgt = ss_pl2 + (tgt_m - ss_ml2) * ss_sl2
            diff_y = y_tgt - (base_ord + base_ltcg)
            if diff_y <= 1e-2:
                return 0.0
            c_1 = max_conv if diff_y >= max_conv else diff_y
            g_ord_1 = base_ord + c_1
            liq_avail = excess_inflow + c_after_spend + r_after_spend
            max_ltcg_add = c_after_spend * gain_frac
            if (
                c_1 >= diff_y
                and max_ltcg_add > 1e-4
                and base_fixed_ub > (avail_hsa + excess_inflow + 1.0)
                and (
                    is_pre60_yr
                    or liq_avail > (g_ord_1 * ub_ord_hi + ub_quick_fix + (bond_int * ub_int_r if bond_int > 0.0 else 0.0) + ((base_ltcg if base_ltcg > 0.0 else 0.0) + max_ltcg_add) * ub_cg_r)
                )
            ):
                need_liq, need_ltcg = False, True
            else:
                ti_pos = g_ord_1 + ss_minus_std
                if ti_pos <= 0.0:
                    ord_st_ub = 0.0
                else:
                    if ti_pos <= fl2:
                        ord_f_ub = (ti_pos * fr0) if ti_pos <= fl0 else ((fb1 + (ti_pos - fw1) * fr1) if ti_pos <= fl1 else (fb2 + (ti_pos - fw2) * fr2))
                    elif ti_pos <= fl4:
                        ord_f_ub = (fb3 + (ti_pos - fw3) * fr3) if ti_pos <= fl3 else (fb4 + (ti_pos - fw4) * fr4)
                    else:
                        ord_f_ub = (fb5 + (ti_pos - fw5) * fr5) if ti_pos <= fl5 else (fb6 + (ti_pos - fw6) * fr6)
                    ord_st_ub = ord_f_ub + (ti_pos * st_ord_top if st_ord_top > 0.0 else 0.0)
                ic_ub = 0.0 if (not has_irmaa_now or (lb_magi is not None and lb_magi < irmaa_min)) else irmaa_max_c
                bill_ub_0 = (
                    ord_st_ub
                    + (base_ltcg * ub_cg_r if base_ltcg > 0.0 else 0.0)
                    + (bond_int * ub_int_r if bond_int > 0.0 else 0.0)
                    + ((base_fixed_ub + ic_ub - avail_hsa) if (base_fixed_ub + ic_ub) > avail_hsa else 0.0)
                )
                if bill_ub_0 <= excess_inflow and (is_pre60_yr or liq_avail > bill_ub_0):
                    return c_1
                bill_ub = bill_ub_0 + max_ltcg_add * ub_cg_r
                need_liq = (not is_pre60_yr) and (liq_avail <= bill_ub)
                rem_ub = bill_ub - excess_inflow
                max_dc_ub = c_after_spend if rem_ub > c_after_spend else rem_ub
                need_ltcg = gain_frac > 1e-6 and max_dc_ub > 1.0 and (c_1 + max_dc_ub * gain_frac) > diff_y
                if not need_liq and not need_ltcg:
                    return c_1

            inv_h_slp = 1.0 / (1.0 + 0.08 * gain_frac)
            if need_ltcg and c_1 >= diff_y:
                if has_ss:
                    comb_e = y_tgt + half_ss
                    t_ss_e = 0.0 if comb_e <= ss_t1 else ((ss_50_cap if 0.5 * (comb_e - ss_t1) > ss_50_cap else 0.5 * (comb_e - ss_t1)) if comb_e <= ss_t2 else (ss_85_cap if (ss_b50 + 0.85 * (comb_e - ss_t2)) > ss_85_cap else (ss_b50 + 0.85 * (comb_e - ss_t2))))
                else:
                    t_ss_e = 0.0
                ti_e = g_ord_1 + t_ss_e - std_plus_65
                ord_e = (
                    0.0
                    if ti_e <= 0.0
                    else (
                        (ti_e * fr0 if ti_e <= fl0 else ((fb1 + (ti_e - fw1) * fr1) if ti_e <= fl1 else (fb2 + (ti_e - fw2) * fr2)))
                        if ti_e <= fl2
                        else ((fb3 + (ti_e - fw3) * fr3) if ti_e <= fl3 else ((fb4 + (ti_e - fw4) * fr4) if ti_e <= fl4 else (fb5 + (ti_e - fw5) * fr5)))
                    )
                )
                st_e = ((ti_e * st_ord_top) if ti_e > 0.0 else 0.0) if st_ord_top > 0.0 else (bond_int * st_top_ub if bond_int > 0.0 else 0.0)
                hlth_e = (med_base + mkt_hh) if (mkt_hh > 0.0 and (is_mfs or (y_tgt + ss_inc) > aca_400_lim)) else est_hlth_base
                rem_est = ord_e + st_e + (base_ltcg * (0.15 + st_top_ub) if base_ltcg > 0.0 else 0.0) + hlth_e - avail_hsa - excess_inflow
                dc_est = (c_after_spend if rem_est > c_after_spend else rem_est) if rem_est > 0.0 else 0.0
                c_p = diff_y - dc_est * gain_frac
                if c_p < 0.0:
                    c_p = 0.0
                ltcg_p_add = max_ltcg_add if (diff_y - c_p) > max_ltcg_add else (diff_y - c_p)
            else:
                c_p, ltcg_p_add = c_1, 0.0

            tb1, _ag1, hc1 = _eval_exact(base_ord + c_p, base_ltcg + ltcg_p_add, bond_int, lb_magi)
            hcov1 = avail_hsa if (hc1 + rem_med) > avail_hsa else (hc1 + rem_med)
            nb1 = (tb1 - hcov1) if tb1 > hcov1 else 0.0
            if need_liq and (nb1 + (c_1 - c_p) * ub_ord_hi + (max_ltcg_add - ltcg_p_add) * ub_cg_r) > liq_avail + 1.0:
                tot_t_lq = diff_y - max_ltcg_add
                tot_t_lq = 0.0 if tot_t_lq < 0.0 else (max_conv if tot_t_lq > max_conv else tot_t_lq)
                if tot_t_lq != c_p or ltcg_p_add < max_ltcg_add - 1e-2:
                    tb_lq, _agl, hc_lq = _eval_exact(base_ord + tot_t_lq, base_ltcg + max_ltcg_add, bond_int, lb_magi)
                    hcov_lq = avail_hsa if (hc_lq + rem_med) > avail_hsa else (hc_lq + rem_med)
                    nb_lq = (tb_lq - hcov_lq) if tb_lq > hcov_lq else 0.0
                else:
                    nb_lq = nb1
                if nb_lq > liq_avail + 1.0:
                    c_lq = tot_t_lq - (nb_lq - liq_avail)
                    return c_lq if c_lq > 1e-2 else 0.0
            if not need_ltcg:
                return c_1

            rem1 = nb1 - excess_inflow
            dc1 = 0.0 if rem1 <= 0.0 else (c_after_spend if rem1 >= c_after_spend else rem1)
            if c_1 < diff_y:
                if dc1 <= 1e-2:
                    return c_1
                dc_ub_m = dc1 * (1.0 + ub_cg_r * gain_frac) + mkt_hh
                if c_1 + (c_after_spend if dc_ub_m > c_after_spend else dc_ub_m) * gain_frac <= diff_y:
                    return c_1
                tbm, _agm, hcm = _eval_exact(g_ord_1, base_ltcg + dc1 * gain_frac, bond_int, lb_magi)
                hcvm = avail_hsa if (hcm + rem_med) > avail_hsa else (hcm + rem_med)
                remm = ((tbm - hcvm) if tbm > hcvm else 0.0) - excess_inflow
                dcm = 0.0 if remm <= 0.0 else (c_after_spend if remm >= c_after_spend else remm)
                if c_1 + dcm * gain_frac <= diff_y + 0.50:
                    return c_1
                c_p, h_p = c_1, c_1 + dcm * gain_frac - diff_y
                c_2 = diff_y - dcm * gain_frac
            else:
                h_p = c_p + dc1 * gain_frac - diff_y
                if c_p <= 0.0 and h_p >= 0.0:
                    return 0.0
                if c_p > 0.0 and -6_500.0 <= h_p <= 6_500.0:
                    c_1s = (c_p - h_p * inv_h_slp) if dc1 > 0.0 else diff_y
                    return 0.0 if c_1s <= 0.0 else (max_conv if c_1s > max_conv else c_1s)
                c_2 = (c_p - h_p * inv_h_slp) if dc1 > 0.0 else diff_y

            if c_2 < 0.0:
                c_2 = 0.0
            elif c_2 > max_conv:
                c_2 = max_conv
            ltcg_2_add = max_ltcg_add if (diff_y - c_2) > max_ltcg_add else (diff_y - c_2)
            tb2, _ag2, hc2 = _eval_exact(base_ord + c_2, base_ltcg + ltcg_2_add, bond_int, lb_magi)
            hcov2 = avail_hsa if (hc2 + rem_med) > avail_hsa else (hc2 + rem_med)
            nb2 = (tb2 - hcov2) if tb2 > hcov2 else 0.0
            rem2 = nb2 - excess_inflow
            dc2 = 0.0 if rem2 <= 0.0 else (c_after_spend if rem2 >= c_after_spend else rem2)
            h2 = c_2 + dc2 * gain_frac - diff_y
            if c_2 <= 0.0 and h2 >= 0.0:
                return 0.0
            denom = h_p - h2
            c_out = (c_2 - h2 * (c_p - c_2) / denom) if (denom > 1e-9 or denom < -1e-9) else (c_2 - h2 * inv_h_slp)
            return 0.0 if c_out <= 0.0 else (max_conv if c_out > max_conv else c_out)

        self.map_target_magi = _map_target_magi
        self._fast_post60_fn: Any = None
        self._fast_post60_2fn: Any = None
        self._score_post60_cand: Any = None

    def build_cliff_cell_mask(self, surface: "Stage1PolicySurface", age: int) -> bytes:
        sid = id(surface)
        if self._cliff_surf_id == sid:
            return self._cliff_mask
        self._cliff_surf_id = sid
        self._flat_pol_3d = surface._get_flat_policy(age) if age in surface.policy_tables else None
        self._flat_val_next = surface._get_flat_value(age + 1) if (surface.value_tables is not None and (age + 1) < self.final_age and (age + 1) in surface.value_tables) else None
        self._cliff_mask, self._cell_mode = b"", b""
        if age in surface.policy_tables:
            arr = np.ascontiguousarray(surface.policy_tables[age], dtype=np.float64)
            if arr.ndim == 3 and arr.shape[0] >= 2 and arr.shape[1] >= 2 and arr.shape[2] >= 2:
                corners_8 = (arr[:-1, :-1, :-1], arr[:-1, :-1, 1:], arr[:-1, 1:, :-1], arr[:-1, 1:, 1:], arr[1:, :-1, :-1], arr[1:, :-1, 1:], arr[1:, 1:, :-1], arr[1:, 1:, 1:])
                cmin_g, cmax_g = np.minimum.reduce(corners_8), np.maximum.reduce(corners_8)
                cmode = np.where(cmax_g == cmin_g, 2, 0).astype(np.uint8)
                if self.discontinuous_magi_cliffs:
                    jump = (cmax_g - cmin_g) > 10_000.0
                    hit = np.zeros(cmin_g.shape, dtype=bool)
                    for cl in self.discontinuous_magi_cliffs:
                        crossed = jump & (cmax_g > (cl + 3_000.0)) & (cmin_g <= (cl + 100.0))
                        if not np.any(crossed):
                            continue
                        parked = np.zeros(cmin_g.shape, dtype=bool)
                        lo_cl, hi_cl = cl - 2_000.0, cl + 100.0
                        for crn in corners_8:
                            parked |= (crn >= lo_cl) & (crn <= hi_cl)
                        hit |= crossed & parked
                    if np.any(hit):
                        self._cliff_mask = hit.astype(np.uint8).tobytes()
                        cmode = np.where(hit, 1, cmode).astype(np.uint8)
                self._cell_mode = cmode.ravel().tobytes()
        is_fast_elig = bool(not self._is_extended_yr and not surface.uses_sleeve_loc and surface._is_fast_3d and self._flat_pol_3d is not None)
        self._score_post60_cand = _compile_post60_cliff_scorer(self, surface, age) if (is_fast_elig and bool(self._cliff_mask)) else None
        self._fast_post60_fn = _compile_fast_post60_policy_step(self, surface, age, False) if is_fast_elig else None
        self._fast_post60_2fn = _compile_fast_post60_policy_step(self, surface, age, True) if is_fast_elig else None
        return self._cliff_mask

    def corner_parked_below_crossed_cliff(self, c_min_m: float, near_magi: float, tri_magi: float, base_magi: float = 0.0, max_reach_magi: float = float("inf")) -> bool:
        cliffs = self.discontinuous_magi_cliffs
        if not cliffs or (tri_magi - c_min_m) <= 2_000.0:
            return False
        aca_active = self.is_u65 and self.mkt_prem_hh > 0.0
        for cl in cliffs:
            if tri_magi > cl - 1.0 and base_magi <= cl + 100.0 and max_reach_magi > cl - 1.0 and (aca_active or tri_magi <= cl + 28_000.0):
                if ((cl - 2_000.0) <= near_magi <= (cl + 100.0)) or ((cl - 2_000.0) <= c_min_m <= (cl + 100.0)):
                    return True
        return False


class Stage1PolicySurface:
    """Closed-loop Bellman DP 3D (`policy_tables[age]`) & 4D (`win_4d`) policy surface."""

    __slots__ = (
        "grid_trad", "grid_roth", "grid_cash", "policy_tables", "value_tables",
        "trad_spend_tables", "preserve_stepup_tables", "progressive_heir_tax", "include_estate_tax",
        "win_4d", "expiring_ben_trad_ids", "mean_real_return", "inv_mean_gross", "dp_trad_tax_rate",
        "dp_roth_factor", "_ceiling_trad_net_slope", "net_spend_by_age", "reference_trajectory",
        "asset_location_mode", "w_stock", "w_bond", "w_cash", "mean_r_bond", "mean_r_cash",
        "_rs", "uses_sleeve_loc", "_ax_t", "_ax_r", "_ax_c", "_is_fast_3d",
        "_t_min", "_t_max", "_inv_dt", "_nt_m2", "_dt",
        "_r_mode", "_r_min", "_r_max", "_inv_dr", "_r_knee", "_r_knee_idx", "_inv_dr_hi", "_nr_m2", "_nr_m1", "_dr",
        "_c_min", "_c_max", "_inv_dc", "_nc_m2", "_nc_m1", "_dc",
        "_stride_r_3d", "_stride_t_3d", "_grid_pack", "_float_pool", "_flat_policy_3d", "_flat_value_3d", "_flat_aux_3d",
        "_ax_4d_t", "_ax_4d_r", "_ax_4d_c", "_ax_4d_b",
        "_stride_c_4d", "_stride_r_4d", "_stride_t_4d", "_flat_4d_cache",
        "_year_ctx_cache", "_mru_prof", "_mru_sched", "_mru_fage", "_mru_cal_yr0", "_mru_by_age", "_mru_fast_fns", "_mru_fast_2_fns", "_mru_age_yr_map",
    )

    def __init__(
        self, grid_trad: np.ndarray, grid_roth: np.ndarray, grid_cash: np.ndarray,
        policy_tables: Mapping[int, np.ndarray], *,
        value_tables: Optional[Mapping[int, np.ndarray]] = None,
        trad_spend_tables: Optional[Mapping[int, np.ndarray]] = None,
        preserve_stepup_tables: Optional[Mapping[int, np.ndarray]] = None,
        progressive_heir_tax: bool = True,
        include_estate_tax: Optional[bool] = None,
        win_4d: Optional[BeneficiaryWindow4DResult] = None,
        expiring_ben_trad_ids: FrozenSet[int] = frozenset(),
        mean_real_return: float = 0.0, dp_trad_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
        dp_roth_factor: float = 1.0, net_spend_by_age: Optional[Mapping[int, float]] = None,
        reference_trajectory: Optional[Mapping[int, Tuple[Any, ...]]] = None,
        asset_location_mode: str = ASSET_LOCATION_MODE_UNIFORM,
        w_stock: float = 1.0, w_bond: float = 0.0, w_cash: float = 0.0,
        mean_r_bond: float = 0.0, mean_r_cash: float = 0.0,
    ) -> None:
        self.grid_trad, self.grid_roth, self.grid_cash = np.asarray(grid_trad, dtype=np.float64), np.asarray(grid_roth, dtype=np.float64), np.asarray(grid_cash, dtype=np.float64)
        self.policy_tables, self.value_tables, self.win_4d = policy_tables, value_tables, win_4d
        self.trad_spend_tables: Dict[int, np.ndarray] = {int(k): v for k, v in trad_spend_tables.items()} if trad_spend_tables else {}
        self.preserve_stepup_tables: Dict[int, np.ndarray] = {int(k): v for k, v in preserve_stepup_tables.items()} if preserve_stepup_tables else {}
        self.progressive_heir_tax = bool(progressive_heir_tax)
        self.include_estate_tax = include_estate_tax
        self.expiring_ben_trad_ids = frozenset(expiring_ben_trad_ids)
        self.mean_real_return = float(mean_real_return)
        self.inv_mean_gross = 1.0 / max(1e-6, 1.0 + self.mean_real_return)
        self.dp_trad_tax_rate, self.dp_roth_factor = float(dp_trad_tax_rate), float(dp_roth_factor)
        self.net_spend_by_age: Dict[int, float] = {int(k): float(v) for k, v in net_spend_by_age.items()} if net_spend_by_age is not None else {}
        self.reference_trajectory: Optional[Dict[int, Tuple[Any, ...]]] = (
            {
                int(k): (
                    float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]),
                    float(v[5]) if len(v) > 5 else 0.0, bool(v[6]) if len(v) > 6 else False,
                )
                for k, v in reference_trajectory.items()
            }
            if reference_trajectory is not None else None
        )
        norm_loc = normalize_asset_location_mode(asset_location_mode, strict=True)
        self.asset_location_mode = norm_loc
        ws, wb, wk, rs, rb, rk, _rp_eff = resolve_implied_sleeve_returns(
            r_portfolio=self.mean_real_return, w_stock=float(w_stock), w_bond=float(w_bond),
            w_cash=float(w_cash), r_bond=float(mean_r_bond), r_cash=float(mean_r_cash),
        )
        self.w_stock, self.w_bond, self.w_cash, self.mean_r_bond, self.mean_r_cash = ws, wb, wk, rb, rk
        self._rs = rs
        self.uses_sleeve_loc = bool(norm_loc == ASSET_LOCATION_MODE_TAX_EFFICIENT and (wb > 1e-9 or wk > 1e-9))

        self._ax_t, self._ax_r, self._ax_c = _FastAxisIndexer(self.grid_trad), _FastAxisIndexer(self.grid_roth), _FastAxisIndexer(self.grid_cash)
        self._is_fast_3d = bool(self._ax_t.mode == 0 and self._ax_r.mode <= 1 and self._ax_c.mode == 0)
        self._t_min, self._t_max, self._inv_dt, self._nt_m2 = self._ax_t.g_min, self._ax_t.g_max, self._ax_t.inv_step, self._ax_t.n_m2
        self._dt = max(25_000.0, (self._t_max - self._t_min) / max(1, len(self.grid_trad) - 1))
        self._r_mode, self._r_min, self._r_max, self._inv_dr = self._ax_r.mode, self._ax_r.g_min, self._ax_r.g_max, self._ax_r.inv_step
        self._r_knee, self._r_knee_idx, self._inv_dr_hi, self._nr_m2 = self._ax_r.knee_val, self._ax_r.knee_idx, self._ax_r.inv_step_hi, self._ax_r.n_m2
        self._nr_m1 = self._nr_m2 + 1
        self._dr = max(25_000.0, (self._r_max - self._r_min) / max(1, len(self.grid_roth) - 1))
        self._c_min, self._c_max, self._inv_dc, self._nc_m2 = self._ax_c.g_min, self._ax_c.g_max, self._ax_c.inv_step, self._ax_c.n_m2
        self._nc_m1 = self._nc_m2 + 1
        self._dc = max(15_000.0, (self._c_max - self._c_min) / max(1, len(self.grid_cash) - 1))
        self._stride_r_3d, self._stride_t_3d = len(self.grid_cash), len(self.grid_roth) * len(self.grid_cash)
        self._grid_pack = (
            self._t_min, self._t_max, self._inv_dt, self._nt_m2,
            self._r_mode, self._r_min, self._r_max, self._inv_dr, self._r_knee, self._r_knee_idx, self._inv_dr_hi, self._nr_m2, self._nr_m1,
            self._c_min, self._c_max, self._inv_dc, self._nc_m2, self._nc_m1, self._stride_t_3d, self._stride_r_3d,
        )
        self._float_pool: Dict[float, float] = {}
        self._flat_policy_3d: Dict[int, List[float]] = {}
        self._flat_value_3d: Dict[int, List[float]] = {}
        self._flat_aux_3d: Dict[int, Tuple[np.ndarray, List[float]]] = {}
        self._ceiling_trad_net_slope: float = 1.0 - (
            float(progressive_heir_marginal_tax_rate(self._t_max, self.dp_trad_tax_rate))
            if self.progressive_heir_tax
            else self.dp_trad_tax_rate
        )

        if win_4d is not None:
            self._ax_4d_t, self._ax_4d_r = _FastAxisIndexer(win_4d.grid_t), _FastAxisIndexer(win_4d.grid_r)
            self._ax_4d_c, self._ax_4d_b = _FastAxisIndexer(win_4d.grid_c), _FastAxisIndexer(win_4d.grid_b)
            nb4, nc4, nr4 = len(win_4d.grid_b), len(win_4d.grid_c), len(win_4d.grid_r)
            self._stride_c_4d, self._stride_r_4d, self._stride_t_4d = nb4, nc4 * nb4, nr4 * nc4 * nb4
        else:
            self._ax_4d_t = self._ax_4d_r = self._ax_4d_c = self._ax_4d_b = None
            self._stride_c_4d = self._stride_r_4d = self._stride_t_4d = 0
        self._flat_4d_cache: Dict[int, Tuple[np.ndarray, List[float]]] = {}
        self._year_ctx_cache: Dict[Tuple[int, int, int, int, int], YearPolicyContext] = {}
        self._mru_prof: Optional[TaxPlanningProfile] = None
        self._mru_sched: Optional[RetirementSchedules] = None
        self._mru_fage: int = -1
        self._mru_cal_yr0: int = -999999
        self._mru_by_age: List[Optional[YearPolicyContext]] = [None] * 256
        self._mru_fast_fns: List[Any] = [None] * 256
        self._mru_fast_2_fns: List[Any] = [None] * 256
        self._mru_age_yr_map: Dict[Tuple[int, int], YearPolicyContext] = {}

    def mean_inv_gross_buckets(self, pre_trad: float, pre_roth_hsa: float, pre_taxable: float) -> Tuple[float, float, float]:
        """O(1) deterministic Constant-Risk sleeve-location `(1 / (1 + r_mean_*))` divisors."""
        t_val = pre_trad if pre_trad > 0.0 else 0.0
        r_val = pre_roth_hsa if pre_roth_hsa > 0.0 else 0.0
        c_val = pre_taxable if pre_taxable > 0.0 else 0.0
        if (t_val + r_val + c_val) <= 1e-9:
            ig = self.inv_mean_gross
            return ig, ig, ig
        loc = allocate_household_sleeves_across_buckets(
            trad_bal=t_val, roth_bal=r_val, taxable_bal=c_val, r_portfolio=self.mean_real_return,
            w_stock=self.w_stock, w_bond=self.w_bond, w_cash=self.w_cash,
            r_bond=self.mean_r_bond, r_cash=self.mean_r_cash,
            mode=self.asset_location_mode, r_stock_override=self._rs,
        )
        gt = max(1e-6, 1.0 + float(loc.r_trad_eff))
        gr = max(1e-6, 1.0 + float(loc.r_roth_eff))
        gc = max(1e-6, 1.0 + float(loc.r_taxable_eff))
        return 1.0 / gt, 1.0 / gr, 1.0 / gc

    def _get_flat_policy(self, age: int) -> List[float]:
        flat = self._flat_policy_3d.get(age)
        if flat is None:
            pool_get = self._float_pool.setdefault
            raw = np.ascontiguousarray(self.policy_tables[age], dtype=np.float64).ravel().tolist()
            flat = [pool_get(x, x) for x in raw]
            self._flat_policy_3d[age] = flat
        return flat

    def _get_flat_value(self, age: int) -> List[float]:
        flat = self._flat_value_3d.get(age)
        if flat is None:
            if self.value_tables is None or age not in self.value_tables:
                raise KeyError(f"value_tables missing age {age}")
            flat = np.ascontiguousarray(self.value_tables[age], dtype=np.float64).ravel().tolist()
            self._flat_value_3d[age] = flat
        return flat

    def _locate_3d(self, q_trad: float, q_roth: float, q_cash: float) -> Tuple[int, float, int, float, int, float]:
        if self._is_fast_3d:
            t_min, t_max, inv_dt, nt_m2, r_mode, r_min, r_max, inv_dr, r_knee, rk_idx, inv_drh, nr_m2, _nrm1, c_min, c_max, inv_dc, nc_m2, _ncm1, _stt, _str = self._grid_pack
            if q_trad <= t_min:
                it, wt = 0, 0.0
            elif q_trad >= t_max:
                it, wt = nt_m2, 1.0
            else:
                ft = (q_trad - t_min) * inv_dt
                it = int(ft)
                it, wt = (nt_m2, 1.0) if it > nt_m2 else (it, ft - it)
            if q_roth <= r_min:
                ir, wr = 0, 0.0
            elif q_roth >= r_max:
                ir, wr = nr_m2, 1.0
            elif r_mode == 0 or q_roth < r_knee:
                fr = (q_roth - r_min) * inv_dr
                ir = int(fr)
                if r_mode == 1 and ir >= rk_idx:
                    ir, wr = rk_idx - 1, 1.0
                else:
                    ir, wr = (nr_m2, 1.0) if ir > nr_m2 else (ir, fr - ir)
            else:
                fr = rk_idx + (q_roth - r_knee) * inv_drh
                ir = int(fr)
                ir, wr = (nr_m2, 1.0) if ir > nr_m2 else (ir, fr - ir)
            if q_cash <= c_min:
                ic, wc = 0, 0.0
            elif q_cash >= c_max:
                ic, wc = nc_m2, 1.0
            else:
                fc = (q_cash - c_min) * inv_dc
                ic = int(fc)
                ic, wc = (nc_m2, 1.0) if ic > nc_m2 else (ic, fc - ic)
            return it, wt, ir, wr, ic, wc
        it, wt = self._ax_t.locate(q_trad)
        ir, wr = self._ax_r.locate(q_roth)
        ic, wc = self._ax_c.locate(q_cash)
        return it, wt, ir, wr, ic, wc

    def interpolate_value_3d(self, age: int, q_trad: float, q_roth: float, q_cash: float) -> float:
        """Evaluates `value_tables[age]` with linear terminal-slope extrapolation above grid ceilings."""
        flat = self._flat_value_3d.get(age) or self._get_flat_value(age)
        it, wt, ir, wr, ic, wc = self._locate_3d(q_trad, q_roth, q_cash)
        st_t, st_r = self._stride_t_3d, self._stride_r_3d
        b00 = it * st_t + ir * st_r + ic
        b01, b10 = b00 + st_r, b00 + st_t
        b11 = b10 + st_r
        omt, omr = 1.0 - wt, 1.0 - wr
        base_v = (((flat[b00] * omt + flat[b10] * wt) * omr + (flat[b01] * omt + flat[b11] * wt) * wr) * (1.0 - wc) + ((flat[b00 + 1] * omt + flat[b10 + 1] * wt) * omr + (flat[b01 + 1] * omt + flat[b11 + 1] * wt) * wr) * wc)
        if q_trad > self._t_max:
            base_v += (q_trad - self._t_max) * self._ceiling_trad_net_slope
        if q_roth > self._r_max:
            base_v += (q_roth - self._r_max) * self.dp_roth_factor
        if q_cash > self._c_max:
            base_v += q_cash - self._c_max
        return base_v

    def interpolate_aux_3d(self, arr: np.ndarray, q_trad: float, q_roth: float, q_cash: float) -> float:
        """Evaluates an auxiliary 3D policy table (such as `trad_spend_tables[age]` or `preserve_stepup_tables[age]`)."""
        aid = id(arr)
        hit = self._flat_aux_3d.get(aid)
        if hit is not None and hit[0] is arr:
            flat = hit[1]
        else:
            flat = np.ascontiguousarray(arr, dtype=np.float64).ravel().tolist()
            self._flat_aux_3d[aid] = (arr, flat)
        it, wt, ir, wr, ic, wc = self._locate_3d(q_trad, q_roth, q_cash)
        st_t, st_r = self._stride_t_3d, self._stride_r_3d
        b00 = it * st_t + ir * st_r + ic
        b01, b10 = b00 + st_r, b00 + st_t
        b11 = b10 + st_r
        omt, omr = 1.0 - wt, 1.0 - wr
        return (((flat[b00] * omt + flat[b10] * wt) * omr + (flat[b01] * omt + flat[b11] * wt) * wr) * (1.0 - wc) + ((flat[b00 + 1] * omt + flat[b10 + 1] * wt) * omr + (flat[b01 + 1] * omt + flat[b11 + 1] * wt) * wr) * wc)

    def _get_flat_4d(self, arr: np.ndarray) -> List[float]:
        arr_id = id(arr)
        cached = self._flat_4d_cache.get(arr_id)
        if cached is not None and cached[0] is arr:
            return cached[1]
        flat = np.ascontiguousarray(arr, dtype=np.float64).ravel().tolist()
        self._flat_4d_cache[arr_id] = (arr, flat)
        return flat

    def interpolate_ben4d(self, cal_year: int, q_trad: float, q_roth: float, q_cash: float, q_ben: float, table: Optional[np.ndarray] = None) -> float:
        """Evaluates 4D `win_4d` tensor at `(q_trad, q_roth, q_cash, q_ben)` matching `quadrilinear_interpolate_4d`."""
        if self.win_4d is None:
            raise ValueError("Stage1PolicySurface has no 4D Beneficiary window (`win_4d is None`).")
        target_arr = table if table is not None else self.win_4d.policy_ben_vol_tables[cal_year]
        return self.interpolate_ben4d_with_corners(q_trad, q_roth, q_cash, q_ben, target_arr)[0]

    def interpolate_ben4d_with_corners(self, q_trad: float, q_roth: float, q_cash: float, q_ben: float, table: np.ndarray) -> Tuple[float, float, float, float]:
        """Returns `(quad_val, near_val, corner_min, corner_max)` across the 16 4D cell corners."""
        if self._ax_4d_t is None or self._ax_4d_r is None or self._ax_4d_c is None or self._ax_4d_b is None:
            raise ValueError("Stage1PolicySurface has no 4D Beneficiary window.")
        flat = self._get_flat_4d(table)
        it, wt = self._ax_4d_t.locate(q_trad)
        ir, wr = self._ax_4d_r.locate(q_roth)
        ic, wc = self._ax_4d_c.locate(q_cash)
        ib, wb = self._ax_4d_b.locate(q_ben)
        st_t, st_r, st_c = self._stride_t_4d, self._stride_r_4d, self._stride_c_4d
        b000 = it * st_t + ir * st_r + ic * st_c + ib
        b001, b010, b100 = b000 + st_c, b000 + st_r, b000 + st_t
        b011, b101, b110 = b010 + st_c, b100 + st_c, b100 + st_r
        b111 = b110 + st_c
        corners = (flat[b000], flat[b000 + 1], flat[b001], flat[b001 + 1], flat[b010], flat[b010 + 1], flat[b011], flat[b011 + 1], flat[b100], flat[b100 + 1], flat[b101], flat[b101 + 1], flat[b110], flat[b110 + 1], flat[b111], flat[b111 + 1])
        omt, omr, omc = 1.0 - wt, 1.0 - wr, 1.0 - wc
        v0 = (((corners[0] * omt + corners[8] * wt) * omr + (corners[4] * omt + corners[12] * wt) * wr) * omc + ((corners[2] * omt + corners[10] * wt) * omr + (corners[6] * omt + corners[14] * wt) * wr) * wc)
        v1 = (((corners[1] * omt + corners[9] * wt) * omr + (corners[5] * omt + corners[13] * wt) * wr) * omc + ((corners[3] * omt + corners[11] * wt) * omr + (corners[7] * omt + corners[15] * wt) * wr) * wc)
        near_off = (8 if wt >= 0.5 else 0) + (4 if wr >= 0.5 else 0) + (2 if wc >= 0.5 else 0) + (1 if wb >= 0.5 else 0)
        return v0 * (1.0 - wb) + v1 * wb, corners[near_off], min(corners), max(corners)

    def get_year_context(self, age: int, cal_year: int, final_age: int, profile: TaxPlanningProfile, schedules: RetirementSchedules) -> YearPolicyContext:
        if self._mru_prof is profile and self._mru_sched is schedules and self._mru_fage == final_age:
            hit = self._mru_age_yr_map.get((age, cal_year))
            if hit is not None:
                return hit
        key = (id(profile), id(schedules), age, cal_year, final_age)
        ctx = self._year_ctx_cache.get(key)
        if ctx is None:
            ctx = YearPolicyContext(age=age, cal_year=cal_year, final_age=final_age, mean_real_return=self.mean_real_return, profile=profile, schedules=schedules)
            ctx.build_cliff_cell_mask(self, age)
            self._year_ctx_cache[key] = ctx
        elif ctx._cliff_surf_id != id(self):
            ctx.build_cliff_cell_mask(self, age)
        if self._mru_prof is not profile or self._mru_sched is not schedules or self._mru_fage != final_age or self._mru_cal_yr0 != (cal_year - age):
            self._mru_prof, self._mru_sched, self._mru_fage, self._mru_cal_yr0 = profile, schedules, final_age, cal_year - age
            self._mru_by_age, self._mru_fast_fns, self._mru_fast_2_fns = [None] * 256, [None] * 256, [None] * 256
            if 0 <= age < 256:
                self._mru_by_age[age], self._mru_fast_fns[age], self._mru_fast_2_fns[age] = ctx, ctx._fast_post60_fn, ctx._fast_post60_2fn
            self._mru_age_yr_map = {(age, cal_year): ctx}
        else:
            if 0 <= age < 256:
                self._mru_by_age[age], self._mru_fast_fns[age], self._mru_fast_2_fns[age] = ctx, ctx._fast_post60_fn, ctx._fast_post60_2fn
            self._mru_age_yr_map[(age, cal_year)] = ctx
        return ctx


def _eval_settled_fric_exact(
    conv_amt: float, yctx: YearPolicyContext, base_ord: float, base_ltcg: float,
    bond_int: float, lookback_magi: Optional[float], avail_hsa: float, rem_med: float,
    excess_inflow: float, c_after_spend: float, gain_frac: float,
    sepp_ctx: Optional[Tuple[Any, ...]] = None,
) -> Tuple[float, float, float, float]:
    """Evaluates statutory friction + 1-step secondary LTCG fixed point: `(agi, health_cost, net_bill, paid_taxable)`."""
    g_ord = base_ord + conv_amt
    if sepp_ctx is None:
        ev = yctx.eval_exact_bill_agi_health
        tb1, agi1, hc1 = ev(g_ord, base_ltcg, bond_int, lookback_magi)
        hcov1 = avail_hsa if (hc1 + rem_med) > avail_hsa else (hc1 + rem_med)
        nb1 = (tb1 - hcov1) if tb1 > hcov1 else 0.0
        rem1 = nb1 - excess_inflow
        dc1 = 0.0 if rem1 <= 0.0 else (c_after_spend if rem1 >= c_after_spend else rem1)
        if dc1 <= 1e-2 or gain_frac <= 1e-6:
            return agi1, hc1, nb1, dc1
        tb2, agi2, hc2 = ev(g_ord, base_ltcg + dc1 * gain_frac, bond_int, lookback_magi)
        hcov2 = avail_hsa if (hc2 + rem_med) > avail_hsa else (hc2 + rem_med)
        nb2 = (tb2 - hcov2) if tb2 > hcov2 else 0.0
        rem2 = nb2 - excess_inflow
        return agi2, hc2, nb2, (0.0 if rem2 <= 0.0 else (c_after_spend if rem2 >= c_after_spend else rem2))

    profile, rem_p_conv, rem_y_conv, sepp_req_p, sepp_req_y, eff_p_sepp, eff_y_sepp, t_p_after_rmd, t_y_after_rmd, sepp_ytd_p, sepp_ytd_y = sepp_ctx
    c_p = min(rem_p_conv, conv_amt) if yctx.pen_age_prim >= yctx.pen_age_yng else max(0.0, conv_amt - rem_y_conv)
    c_y = max(0.0, conv_amt - c_p)

    def _sepp_step(ltcg_v: float) -> Tuple[float, float, float, float]:
        fr = evaluate_annual_friction_state(
            age=yctx.eval_age, gross_ordinary_income=g_ord, realized_ltcg=ltcg_v, total_trad_withdrawal=sepp_req_p + sepp_req_y,
            state=profile.state, taxable_interest=bond_int, ss_income=yctx.ss_inc, filing_status=yctx.eff_fs,
            household_size=yctx.eff_hh, state_tax_rate=profile.state_tax_rate, market_premium=profile.per_person_aca_premium,
            lookback_magi=lookback_magi, avoid_medicaid=yctx.avoid_med, num_seniors=yctx.n_seniors, enable_sepp=profile.enable_sepp,
            spouse_age_diff=yctx.eff_spouse_diff, tax_year=yctx.cal_year, extend_senior_bonus=profile.extend_senior_bonus,
            primary_sepp_schedule=eff_p_sepp, spouse_sepp_schedule=eff_y_sepp, w_primary_voluntary=sepp_req_p,
            w_younger_voluntary=sepp_req_y, c_primary=c_p, c_younger=c_y, primary_avail_after_rmd=t_p_after_rmd,
            younger_avail_after_rmd=t_y_after_rmd, primary_owner_age=yctx.pen_age_prim, younger_owner_age=yctx.pen_age_yng,
            inflation_rate=profile.inflation_rate, primary_sepp_ytd=sepp_ytd_p, younger_sepp_ytd=sepp_ytd_y,
            local_tax_rate=profile.local_tax_rate, flat_state_tax_rate_override=profile.flat_state_tax_rate_override,
            future_state=profile.future_state, future_state_year=profile.future_state_year, schedule_a=yctx.yr_sched_a, extend_salt_cap=profile.extend_salt_cap,
        )
        nb_r = max(0.0, fr.total_bill - min(avail_hsa, fr.health_cost + rem_med))
        return fr.agi, fr.health_cost, nb_r, min(c_after_spend, max(0.0, nb_r - excess_inflow))

    agi1, hc1, nb1, dc1 = _sepp_step(base_ltcg)
    return (agi1, hc1, nb1, dc1) if (dc1 <= 1e-2 or gain_frac <= 1e-6) else _sepp_step(base_ltcg + dc1 * gain_frac)


def _clamp_pre60_runway_exact(
    c_in: float, older_60p_cap: float, pre_conv_liquid_runway: float, b_5yr_path: float,
    yctx: YearPolicyContext, base_ord: float, base_ltcg: float, bond_int: float,
    lookback_magi: Optional[float], avail_hsa: float, rem_med: float,
    excess_inflow: float, c_after_spend: float, gain_frac: float,
    sepp_ctx: Optional[Tuple[Any, ...]] = None,
) -> float:
    """Clamps `< 60` conversions so post-conversion liquid + seasoned Roth runway `>= B_5yr(age)`."""
    if c_in <= older_60p_cap + 1e-2:
        return c_in
    rem_run = pre_conv_liquid_runway - b_5yr_path
    avail_tax_budget = min(pre_conv_liquid_runway, (rem_run if rem_run > 0.0 else 0.0) + older_60p_cap)
    if avail_tax_budget <= 1.0:
        return older_60p_cap if c_in >= older_60p_cap else c_in
    if avail_tax_budget > (c_in * 0.58 + yctx.mkt_prem_hh + 1_000.0):
        return c_in
    nb_base = _eval_settled_fric_exact(older_60p_cap, yctx, base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx)[2]
    used_by_60p = max(0.0, nb_base - _eval_settled_fric_exact(0.0, yctx, base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx)[2]) if older_60p_cap > 1e-2 else 0.0
    rem_u60_budget = max(0.0, min(pre_conv_liquid_runway - used_by_60p, avail_tax_budget - used_by_60p))
    if rem_u60_budget <= 1.0:
        return older_60p_cap if c_in >= older_60p_cap else c_in
    inc_hi = max(0.0, _eval_settled_fric_exact(c_in, yctx, base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx)[2] - nb_base)
    if inc_hi <= rem_u60_budget:
        return c_in
    c_1 = older_60p_cap + (c_in - older_60p_cap) * (rem_u60_budget / max(1e-6, inc_hi))
    inc_1 = max(0.0, _eval_settled_fric_exact(c_1, yctx, base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx)[2] - nb_base)
    lo, inc_lo, hi, inc_h = (c_1, inc_1, c_in, inc_hi) if inc_1 <= rem_u60_budget else (older_60p_cap, 0.0, c_1, inc_1)
    if (hi - lo) <= 10.0:
        return lo
    c_2 = lo + (hi - lo) * max(0.0, min(0.95, (rem_u60_budget - inc_lo) / max(1e-6, inc_h - inc_lo)))
    inc_2 = max(0.0, _eval_settled_fric_exact(c_2, yctx, base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx)[2] - nb_base)
    return c_2 if inc_2 <= rem_u60_budget else lo


def _score_candidate_1step_exact(
    c_cand: float, use_4d_val: bool, surface: Stage1PolicySurface, acct_state: AccountState,
    yctx: YearPolicyContext, age: int, cal_year: int, final_age: int,
    base_ord: float, base_ltcg: float, bond_int: float, lookback_magi: Optional[float],
    avail_hsa: float, rem_med: float, excess_inflow: float, c_after_spend: float,
    r_after_spend: float, avail_seasoned_roth: float, gain_frac: float, max_conv: float,
    older_60p_cap: float, b_5yr_path: float, hor_5yr: int, t_post_mand: float,
    rem_ben_trad: float, rem_exp_ben: float, eff_ben_vol: float, w_b_extra: float,
    sepp_ctx: Optional[Tuple[Any, ...]] = None,
) -> float:
    """1-step Bellman continuation value scorer for cliff-straddling DP grid cells."""
    fast_sc = yctx._score_post60_cand
    if fast_sc is not None and not use_4d_val and sepp_ctx is None and not yctx._is_extended_yr:
        return fast_sc(
            c_cand, base_ord, base_ltcg, bond_int, lookback_magi,
            avail_hsa, rem_med, excess_inflow, c_after_spend, r_after_spend,
            gain_frac, max_conv, t_post_mand,
        )
    fc_agi, fc_hlth, nbc, paid_c = _eval_settled_fric_exact(
        c_cand, yctx, base_ord, base_ltcg, bond_int, lookback_magi,
        avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx,
    )
    unpaid = (nbc - excess_inflow) if nbc > excess_inflow else 0.0
    rem_unp = (unpaid - paid_c) if unpaid > paid_c else 0.0
    paid_r = r_after_spend if r_after_spend < rem_unp else rem_unp
    rem_unp -= paid_r
    unseasoned_r_dip = max(0.0, paid_r - avail_seasoned_roth) if yctx.is_pre60 else 0.0
    gross_t_pay = rem_unp / max(0.25, 1.0 - surface.dp_trad_tax_rate)
    if gross_t_pay > max(0.0, max_conv - c_cand) + 1.0 or (c_cand > 1e-2 and gross_t_pay > 1e-2 and yctx.is_pre60):
        return -1e18

    next_c = (c_after_spend - paid_c) + ((excess_inflow - nbc) if excess_inflow > nbc else 0.0)
    hsa_used = avail_hsa if (fc_hlth + rem_med) > avail_hsa else (fc_hlth + rem_med)
    next_r = (r_after_spend - paid_r) + c_cand + (avail_hsa - hsa_used)
    next_t = max(0.0, t_post_mand - c_cand - gross_t_pay)

    pv_drag = 0.10 * unseasoned_r_dip
    t2_pv_tbl = yctx._irmaa_t2_pv
    if t2_pv_tbl and fc_agi >= yctx.irmaa_t2_min_thresh:
        ic2_pv = 0.0
        for lim_t2, is_last_t2, pv_t2 in t2_pv_tbl:
            if (fc_agi >= lim_t2) if is_last_t2 else (fc_agi > lim_t2):
                ic2_pv = pv_t2
            else:
                break
        pv_drag += ic2_pv
    if b_5yr_path > 1e-6 and (c_cand > older_60p_cap or acct_state.unseasoned_conversions):
        existing_u_win = sum(amt for cyr, amt in acct_state.unseasoned_conversions if ((cal_year + hor_5yr) - int(cyr)) < 5)
        tot_u = max(0.0, existing_u_win - unseasoned_r_dip) + max(0.0, c_cand - older_60p_cap)
        if tot_u > 1e-6:
            post_seasoned = max(0.0, avail_seasoned_roth - paid_r) + min(c_cand, older_60p_cap)
            pv_drag += 0.10 * min(tot_u, max(0.0, b_5yr_path - (next_c + post_seasoned)))

    if pv_drag > 0.0:
        if next_c >= pv_drag:
            eff_t, eff_r, eff_c, irmaa_unf = next_t, next_r, next_c - pv_drag, 0.0
        else:
            eff_t, eff_r, eff_c, irmaa_unf = deduct_deferred_irmaa_pv_scalar(next_t, next_r, next_c, pv_drag, surface.dp_trad_tax_rate)
    else:
        eff_t, eff_r, eff_c, irmaa_unf = next_t, next_r, next_c, 0.0

    win_4d = surface.win_4d
    if use_4d_val and win_4d is not None:
        next_b_exp = max(0.0, rem_exp_ben - eff_ben_vol)
        if (cal_year + 1) in win_4d.v_4d_tables:
            return surface.interpolate_ben4d(cal_year + 1, eff_t, eff_r, eff_c, next_b_exp, table=win_4d.v_4d_tables[cal_year + 1]) - 2.0 * irmaa_unf
        if surface.value_tables is not None and (age + 1) in surface.value_tables:
            return surface.interpolate_value_3d(age + 1, eff_t, eff_r, eff_c) + next_b_exp * surface._ceiling_trad_net_slope - yctx.comp_rem * irmaa_unf
    if (age + 1) < final_age and (yctx._flat_val_next is not None or (surface.value_tables is not None and (age + 1) in surface.value_tables)):
        return surface.interpolate_value_3d(age + 1, eff_t, eff_r, eff_c) - yctx.comp_rem * irmaa_unf
    rem_other_ben_t = max(0.0, rem_ben_trad - eff_ben_vol - w_b_extra)
    return float(
        terminal_after_tax_value(
            eff_t + rem_other_ben_t, eff_r, eff_c, surface.dp_trad_tax_rate, surface.dp_roth_factor,
            is_mfj=yctx.is_mfj, progressive_heir_tax=surface.progressive_heir_tax,
            include_estate_tax=surface.include_estate_tax,
        )
    ) - 2.0 * irmaa_unf


def _map_single_target_magi(
    tgt_m: float, base_magi: float, base_y: float, max_conv: float, gain_frac: float,
    c_after_spend: float, r_after_spend: float, yctx: YearPolicyContext,
    base_ord: float, base_ltcg: float, bond_int: float, lookback_magi: Optional[float],
    avail_hsa: float, rem_med: float, excess_inflow: float,
    sepp_ctx: Optional[Tuple[Any, ...]] = None,
) -> float:
    """Maps `target_magi` to `planned_conversion` via canonical `yctx.map_target_magi` (or SEPP-aware exact fallback)."""
    if tgt_m <= base_magi + 1.0:
        return 0.0
    if sepp_ctx is None:
        return yctx.map_target_magi(
            tgt_m, max_conv, gain_frac, c_after_spend, r_after_spend,
            base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow,
        )
    y_tgt = (tgt_m - yctx.ss_inc) if yctx.is_u65 else yctx.invert_post65_magi(tgt_m)
    diff_y = y_tgt - base_y
    if diff_y <= 1e-2:
        return 0.0
    c_init = max_conv if diff_y >= max_conv else diff_y
    liq_avail = excess_inflow + c_after_spend + r_after_spend
    need_liq_chk = not yctx.is_pre60
    need_ltcg_chk = gain_frac > 1e-6 and c_after_spend > 1.0
    _agt, _hct, nb_t, dcc = _eval_settled_fric_exact(c_init, yctx, base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx)
    if need_liq_chk and nb_t > liq_avail + 1.0:
        paid_t = nb_t - liq_avail
        rem_room, avail_pt = diff_y - c_after_spend * gain_frac - paid_t, max_conv - paid_t
        return 0.0 if (rem_room <= 1e-2 or avail_pt <= 1e-2) else (avail_pt if rem_room >= avail_pt else rem_room)
    if not need_ltcg_chk or (base_y + c_init + dcc * gain_frac) <= y_tgt + 0.50:
        return c_init
    yc = base_y + c_init + dcc * gain_frac
    dc0 = _eval_settled_fric_exact(0.0, yctx, base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx)[3]
    y0 = base_y + dc0 * gain_frac
    if y0 >= y_tgt:
        return 0.0
    c_sec = min(c_init, c_init * (y_tgt - y0) / (yc - y0))
    if c_sec <= 1e-2:
        return 0.0
    dcs = _eval_settled_fric_exact(c_sec, yctx, base_ord, base_ltcg, bond_int, lookback_magi, avail_hsa, rem_med, excess_inflow, c_after_spend, gain_frac, sepp_ctx)[3]
    ys = base_y + c_sec + dcs * gain_frac
    return max(0.0, c_sec - (ys - y_tgt)) if ys > y_tgt else c_sec


def _resolve_extended_closed_loop_action(
    surface: Stage1PolicySurface, acct_state: AccountState, yctx: YearPolicyContext,
    age: int, cal_year: int, final_age: int, profile: TaxPlanningProfile, schedules: RetirementSchedules,
    r_trad: float, r_roth: float, r_taxable: float, lookback_magi: float,
    current_year_spend: float, annual_bond_cash_income: float, annual_qual_div_income: float,
    prim_sepp: Optional[OwnerSeppSchedule], sp_sepp: Optional[OwnerSeppSchedule],
    do_conversions: bool, det_ben_trad_start_bals: Optional[Mapping[int, float]],
    is_year0: bool, yr0_ytd_overrides: Optional[Mapping[str, Any]],
) -> Tuple[float, float, float, bool]:
    """Handles closed-loop years involving pre-60 `B_5yr`, 4D/inherited IRAs, SEPP, Year-0 YTD, sleeve location, or §1014 step-up."""
    tp_0, ty_0 = acct_state.trad_primary_bal, acct_state.trad_younger_bal
    pre_trad, pre_roth, pre_hsa, pre_taxable = tp_0 + ty_0, acct_state.roth_bal, acct_state.hsa_bal, acct_state.taxable_bal
    g_trad, g_roth = 1.0 + r_trad, 1.0 + r_roth
    t_grown_tot, r_only_grown = max(0.0, pre_trad * g_trad), max(0.0, pre_roth * g_roth)
    h_grown = max(0.0, pre_hsa * g_roth) if pre_hsa > 0.0 else 0.0
    rh_grown, x_grown_pre_nt = r_only_grown + h_grown, max(0.0, pre_taxable * (1.0 + r_taxable))

    ref_entry = surface.reference_trajectory.get(age) if surface.reference_trajectory is not None else None
    ref_d_norm = 999.0
    if ref_entry is not None:
        ref_tg, ref_rg, ref_cg, ref_conv, ref_bv = ref_entry[:5]
        ref_tw = float(ref_entry[5]) if len(ref_entry) > 5 else 0.0
        ref_ps = bool(ref_entry[6]) if len(ref_entry) > 6 else False
        dt_r, dr_r, dc_r = abs(t_grown_tot - ref_tg), abs(rh_grown - ref_rg), abs(x_grown_pre_nt - ref_cg)
        if dt_r <= 1.0 and dr_r <= 1.0 and dc_r <= 1.0 and (not yctx.has_beneficiaries or abs(current_year_spend - yctx.sched_spend) <= 1.0):
            return (ref_conv if do_conversions else 0.0), ref_bv, (ref_tw if do_conversions else 0.0), (ref_ps if do_conversions else False)
        ref_d_norm = max(dt_r * (1.0 / surface._dt), dr_r * (1.0 / surface._dr), dc_r * (1.0 / surface._dc))

    if surface.uses_sleeve_loc:
        inv_g_trad, inv_g_roth, inv_g_tax = surface.mean_inv_gross_buckets(pre_trad, pre_roth + pre_hsa, pre_taxable)
        q_trad, q_roth, q_cash = t_grown_tot * inv_g_trad, rh_grown * inv_g_roth, x_grown_pre_nt * inv_g_tax
    elif yctx.uses_sleeve_loc:
        loc_mean = allocate_household_sleeves_across_buckets(
            trad_bal=pre_trad, roth_bal=pre_roth + pre_hsa, taxable_bal=pre_taxable,
            r_portfolio=surface.mean_real_return, w_stock=profile.w_stock, w_bond=profile.w_bond,
            w_cash=profile.w_cash, r_bond=profile.r_bond, r_cash=profile.r_cash,
            y_bond=profile.y_bond or 0.0, y_cash=profile.y_cash or 0.0,
            y_stock_div=profile.y_stock_div, mode=profile.asset_location_mode,
        )
        inv_g_trad = 1.0 / max(1e-6, 1.0 + float(loc_mean.r_trad_eff))
        q_trad, q_roth, q_cash = t_grown_tot * inv_g_trad, rh_grown / max(1e-6, 1.0 + float(loc_mean.r_roth_eff)), x_grown_pre_nt / max(1e-6, 1.0 + float(loc_mean.r_taxable_eff))
    else:
        inv_g_trad = surface.inv_mean_gross
        q_trad, q_roth, q_cash = t_grown_tot * inv_g_trad, rh_grown * inv_g_trad, x_grown_pre_nt * inv_g_trad

    x_grown_chk = x_grown_pre_nt + yctx.nontax_in
    h_min_ext = (0.85 * max(0.0, surface.dp_roth_factor - 1.0)) / (0.238 + yctx.top_state_cg_rate)
    one_m_hmin_ext = 0.0 if h_min_ext >= 1.0 else (1.0 - h_min_ext)
    has_app_tax_mc = bool(
        do_conversions
        and not yctx.is_pre60
        and one_m_hmin_ext > 0.0
        and x_grown_chk * one_m_hmin_ext > (max(0.0, acct_state.taxable_basis) + annual_bond_cash_income + annual_qual_div_income + yctx.nontax_in + 1.0)
    )
    cl_preserve_stepup = bool(
        has_app_tax_mc
        and age in surface.preserve_stepup_tables
        and surface.interpolate_aux_3d(surface.preserve_stepup_tables[age], q_trad, q_roth, q_cash) >= 0.5
    )
    raw_tw_s1 = (
        surface.interpolate_aux_3d(surface.trad_spend_tables[age], q_trad, q_roth, q_cash)
        if (has_app_tax_mc and not yctx.is_pre60 and age in surface.trad_spend_tables)
        else 0.0
    )
    cl_trad_spend = 0.0

    ben_mand_rmd = ben_roth_mand = rem_ben_trad = rem_ben_roth = rem_exp_ben = eff_ben_vol = 0.0
    use_4d_conv = False
    c4_tri = c4_near = c4_min = c4_max = 0.0
    yr0_kw = yr0_ytd_overrides if (is_year0 and yr0_ytd_overrides) else {}
    apply_ytd = bool(yr0_kw.get("apply_ytd_offsets", False))
    ben_ovr = yr0_kw.get("ben_rmd_base_overrides")
    p_sepp_ytd, y_sepp_ytd = float(yr0_kw.get("primary_sepp_ytd", 0.0)), float(yr0_kw.get("younger_sepp_ytd", 0.0))
    ord_ytd = float(yr0_kw.get("realized_ordinary_income_ytd", 0.0)) if (is_year0 and apply_ytd) else 0.0

    if yctx.has_beneficiaries:
        ben_yr_off = 0 if (is_year0 and (apply_ytd or ben_ovr is not None)) else 1
        ben_records, ben_mand_rmd, ben_roth_mand = compute_annual_beneficiary_rmds(state=acct_state, profile=profile, tax_year=cal_year, r_trad=r_trad, r_roth=r_roth, ben_rmd_base_overrides=(ben_ovr if is_year0 else None), year_offset=ben_yr_off)
        exp_ids = surface.expiring_ben_trad_ids
        cur_exp_grown = 0.0
        for rec in ben_records:
            if rec.spec.tax_type == ACCOUNT_TYPE_TRADITIONAL:
                rem_ben_trad += rec.rem_bal
            elif rec.spec.tax_type == ACCOUNT_TYPE_ROTH:
                rem_ben_roth += rec.rem_bal
            if rec.spec.account_id in exp_ids:
                cur_exp_grown += rec.grown_bal
                if not rec.is_final_year:
                    rem_exp_ben += rec.rem_bal
        win_4d = surface.win_4d
        if win_4d is not None and cal_year in win_4d.policy_ben_vol_tables:
            q_ben_eff = cur_exp_grown * inv_g_trad
            if rem_exp_ben > 1e-2:
                raw_bv_4d = surface.interpolate_ben4d(cal_year, q_trad, q_roth, q_cash, q_ben_eff)
                eff_ben_vol = min(rem_exp_ben, max(max(0.0, rem_exp_ben - win_4d.max_end_ben_by_year.get(cal_year, float("inf"))), raw_bv_4d))
            if do_conversions and cal_year in win_4d.policy_conv_tables:
                use_4d_conv = True
                c4_tri, c4_near, c4_min, c4_max = surface.interpolate_ben4d_with_corners(q_trad, q_roth, q_cash, q_ben_eff, win_4d.policy_conv_tables[cal_year])
        else:
            raw_bv = schedules.ben_trad_withdrawal_at_age(age)
            eff_ben_vol = min(rem_ben_trad, max(0.0, raw_bv * (acct_state.ben_trad_bal / det_ben_trad_start_bals[age]))) if (raw_bv > 0.0 and det_ben_trad_start_bals is not None and age in det_ben_trad_start_bals and det_ben_trad_start_bals[age] > 1e-6) else min(rem_ben_trad, max(0.0, raw_bv))

    if not do_conversions or t_grown_tot <= 1e-2:
        return 0.0, eff_ben_vol, 0.0, cl_preserve_stepup
    flat_p = yctx._flat_pol_3d
    if not use_4d_conv and flat_p is None:
        if age not in surface.policy_tables:
            return 0.0, eff_ben_vol, 0.0, cl_preserve_stepup
        flat_p = surface._get_flat_policy(age)
        yctx._flat_pol_3d = flat_p

    is_mfj = yctx.is_mfj
    start_p, start_y = (tp_0, ty_0) if is_mfj else (pre_trad, 0.0)
    tp_g, ty_g = max(0.0, start_p * g_trad), max(0.0, start_y * g_trad)
    if not yr0_kw and yctx.simple_rmd_ok:
        rmd_p = min(tp_g, start_p * yctx.rmd_rate_prim) if yctx.rmd_rate_prim > 0.0 else 0.0
        rmd_y = min(ty_g, start_y * yctx.rmd_rate_yng) if yctx.rmd_rate_yng > 0.0 else 0.0
        qcd_fallback, t_p_after_rmd, t_y_after_rmd = 0.0, tp_g - rmd_p, ty_g - rmd_y
    else:
        _aq_p, _aq_y, qcd_fallback, rmd_p, rmd_y, t_p_after_rmd, t_y_after_rmd = compute_personal_qcd_and_rmd_step(
            t_primary_grown=tp_g, t_younger_grown=ty_g, eff_start_prim=start_p, eff_start_yng=start_y,
            age=age, spouse_age=(yctx.owner_age_yng if is_mfj else None), profile=profile,
            planned_qcd_primary=yctx.planned_qcd_prim, planned_qcd_younger=yctx.planned_qcd_yng,
            primary_qcd_ytd=float(yr0_kw.get("primary_qcd_ytd", 0.0)), younger_qcd_ytd=float(yr0_kw.get("younger_qcd_ytd", 0.0)),
            primary_rmd_ytd=float(yr0_kw.get("primary_rmd_ytd", 0.0)), younger_rmd_ytd=float(yr0_kw.get("younger_rmd_ytd", 0.0)),
            primary_emp_rmd_ytd=yr0_kw.get("primary_emp_rmd_ytd"), younger_emp_rmd_ytd=yr0_kw.get("younger_emp_rmd_ytd"),
            primary_roth_converted_ytd=float(yr0_kw.get("primary_roth_converted_ytd", 0.0)), younger_roth_converted_ytd=float(yr0_kw.get("younger_roth_converted_ytd", 0.0)),
            primary_sepp_ytd=p_sepp_ytd, younger_sepp_ytd=y_sepp_ytd,
            primary_rmd_base_override=yr0_kw.get("primary_rmd_base_override"), younger_rmd_base_override=yr0_kw.get("younger_rmd_base_override"),
            primary_emp_rmd_base_override=yr0_kw.get("primary_emp_rmd_base_override"), younger_emp_rmd_base_override=yr0_kw.get("younger_emp_rmd_base_override"),
            apply_ytd_offsets=(is_year0 and apply_ytd),
        )
    personal_rmd = rmd_p + rmd_y

    if yctx.enable_sepp and (prim_sepp is not None or sp_sepp is not None):
        eff_p_sepp, eff_y_sepp = (prim_sepp if yctx.prim_alive else None), (sp_sepp if (is_mfj and yctx.sp_alive) else None)
        sepp_req_p = eff_p_sepp.required_distribution(yctx.owner_age_prim, t_p_after_rmd, ytd_withdrawn=p_sepp_ytd) if eff_p_sepp is not None else 0.0
        sepp_req_y = eff_y_sepp.required_distribution(yctx.owner_age_yng, t_y_after_rmd, ytd_withdrawn=y_sepp_ytd) if eff_y_sepp is not None else 0.0
        prim_locked = bool(eff_p_sepp is not None and not eff_p_sepp.busted and eff_p_sepp.is_in_lock_in(yctx.owner_age_prim))
        yng_locked = bool(eff_y_sepp is not None and not eff_y_sepp.busted and eff_y_sepp.is_in_lock_in(yctx.owner_age_yng))
        rem_p_conv, rem_y_conv = (0.0 if prim_locked else max(0.0, t_p_after_rmd - sepp_req_p)), (0.0 if (not is_mfj or yng_locked) else max(0.0, t_y_after_rmd - sepp_req_y))
        sepp_ctx: Optional[Tuple[Any, ...]] = (profile, rem_p_conv, rem_y_conv, sepp_req_p, sepp_req_y, eff_p_sepp, eff_y_sepp, t_p_after_rmd, t_y_after_rmd, p_sepp_ytd, y_sepp_ytd)
    else:
        sepp_req_p = sepp_req_y = 0.0
        rem_p_conv, rem_y_conv, sepp_ctx = t_p_after_rmd, (t_y_after_rmd if is_mfj else 0.0), None

    max_conv = rem_p_conv + rem_y_conv
    if max_conv <= 1e-2:
        return 0.0, eff_ben_vol, 0.0, cl_preserve_stepup

    x_grown = x_grown_pre_nt + yctx.nontax_in
    gain_frac = max(0.0, 1.0 - (max(0.0, acct_state.taxable_basis) + annual_bond_cash_income + annual_qual_div_income + yctx.nontax_in) / x_grown) if x_grown > 1e-9 else 0.0
    cash_in = yctx.ss_inc + yctx.other_ord_inc + personal_rmd + ben_mand_rmd + eff_ben_vol + ben_roth_mand + sepp_req_p + sepp_req_y
    w_hsa_med_spend = min(h_grown, yctx.med_outflow)
    rem_med_out, avail_hsa = yctx.med_outflow - w_hsa_med_spend, h_grown - w_hsa_med_spend
    diff_sp_0 = (current_year_spend + qcd_fallback) - (cash_in + w_hsa_med_spend)
    proactive_tw_extra = 0.0
    if raw_tw_s1 > (personal_rmd + sepp_req_p + sepp_req_y + 1.0) and diff_sp_0 > 1.0 and not yctx.is_pre60:
        max_reasonable_tw = personal_rmd + sepp_req_p + sepp_req_y + min(max_conv, diff_sp_0 / 0.55 + yctx.mkt_prem_hh + 2_500.0)
        cl_trad_spend = round(min(max_reasonable_tw, raw_tw_s1), 2)
        proactive_tw_extra = max(0.0, cl_trad_spend - personal_rmd - sepp_req_p - sepp_req_y)
        max_conv = max(0.0, max_conv - proactive_tw_extra)
        cl_preserve_stepup = True
    diff_sp = diff_sp_0 - proactive_tw_extra
    if diff_sp > 0.0:
        excess_inflow = 0.0
        if cl_preserve_stepup and not yctx.is_pre60 and (r_only_grown > 0.0 or rem_ben_roth > 0.0):
            w_r_spend = min(r_only_grown, diff_sp)
            rem_need, r_after_spend = diff_sp - w_r_spend, r_only_grown - w_r_spend
            rem_need -= min(rem_ben_roth, rem_need)
            w_c_spend = min(x_grown, rem_need)
            rem_need, c_after_spend = rem_need - w_c_spend, x_grown - w_c_spend
        else:
            w_c_spend = min(x_grown, diff_sp)
            rem_need, c_after_spend = diff_sp - w_c_spend, x_grown - w_c_spend
            w_r_spend = min(r_only_grown, rem_need)
            rem_need, r_after_spend = rem_need - w_r_spend, r_only_grown - w_r_spend
            rem_need -= min(rem_ben_roth, rem_need)
        w_b_extra = min(max(0.0, rem_ben_trad - eff_ben_vol), rem_need)
        rem_need -= w_b_extra
        if rem_need > 1e-2:
            if yctx.is_pre60 or rem_need >= max_conv - 1.0:
                return 0.0, eff_ben_vol, cl_trad_spend, cl_preserve_stepup
            w_t_spend = proactive_tw_extra + rem_need
            max_conv -= rem_need
        else:
            w_t_spend = proactive_tw_extra
    else:
        excess_inflow, w_c_spend, w_r_spend, w_b_extra, w_t_spend, c_after_spend, r_after_spend = -diff_sp, 0.0, 0.0, 0.0, proactive_tw_extra, x_grown, r_only_grown

    has_u60_converter, older_60p_cap, b_5yr_path, hor_5yr = False, max_conv, 0.0, 0
    if yctx.is_pre60:
        older_60p_cap = (rem_p_conv if yctx.pen_age_prim >= ROTH_PENALTY_FREE_AGE else 0.0) + (rem_y_conv if (is_mfj and not yctx.is_survivor and yctx.pen_age_yng >= ROTH_PENALTY_FREE_AGE) else 0.0)
        if acct_state.roth_contrib_basis is None and not acct_state.unseasoned_conversions:
            avail_seasoned_pre = pre_roth
        else:
            matured_u = sum(c_amt for c_yr, c_amt in acct_state.unseasoned_conversions if (cal_year - int(c_yr)) >= 5 or (yctx.max_pen_age >= ROTH_PENALTY_FREE_AGE and (yctx.max_pen_age - (cal_year - int(c_yr))) < ROTH_PENALTY_FREE_AGE))
            avail_seasoned_pre = max(0.0, float(acct_state.roth_contrib_basis or 0.0)) + matured_u
        avail_seasoned_roth = min(r_after_spend, max(0.0, avail_seasoned_pre - w_r_spend))
        pre_conv_liquid_runway = c_after_spend + excess_inflow + avail_seasoned_roth
        if older_60p_cap <= 1e-2 and pre_conv_liquid_runway <= 1.0:
            return 0.0, eff_ben_vol, cl_trad_spend, cl_preserve_stepup
        active_u60_age = yctx.max_pen_age if yctx.max_pen_age < ROTH_PENALTY_FREE_AGE else yctx.min_pen_age
        has_u60_converter = active_u60_age < ROTH_PENALTY_FREE_AGE
        if has_u60_converter:
            hor_5yr = max(0, min(5, 60 - active_u60_age) - 1)
            if hor_5yr > 0:
                if abs(current_year_spend - yctx.sched_spend) <= 1.0 or yctx.sched_spend <= 1.0:
                    b_5yr_path = compute_pre60_5yr_spending_runway(age, final_age, active_u60_age, surface.net_spend_by_age)
                else:
                    sp_scale = current_year_spend / yctx.sched_spend
                    b_5yr_path = sum(max(0.0, yctx.fut_sched_spends[idx_f] * sp_scale - yctx.fut_inflows[idx_f]) for idx_f in range(min(hor_5yr, len(yctx.fut_sched_spends))))
    else:
        avail_seasoned_roth, pre_conv_liquid_runway = r_after_spend, c_after_spend + excess_inflow + r_after_spend

    base_ord = yctx.other_ord_inc + personal_rmd + ben_mand_rmd + eff_ben_vol + w_b_extra + w_t_spend + sepp_req_p + sepp_req_y + ord_ytd + annual_bond_cash_income
    base_ltcg = w_c_spend * gain_frac + annual_qual_div_income
    base_y = base_ord + base_ltcg
    if yctx.is_u65:
        base_magi = base_y + yctx.ss_inc
    elif not yctx._has_ss:
        base_magi = base_y
    else:
        comb_bm = base_y + yctx._half_ss
        base_magi = base_y + (0.0 if comb_bm <= yctx._ss_t1 else (min(yctx._ss_50_cap, 0.5 * (comb_bm - yctx._ss_t1)) if comb_bm <= yctx._ss_t2 else min(yctx._ss_85_cap, yctx._ss_b50 + 0.85 * (comb_bm - yctx._ss_t2))))
    t_post_mand = t_p_after_rmd + t_y_after_rmd - sepp_req_p - sepp_req_y - w_t_spend

    if use_4d_conv:
        c_tri_4d = min(max_conv, max(0.0, c4_tri))
        if has_u60_converter and c_tri_4d > older_60p_cap + 1e-2:
            c_tri_4d = _clamp_pre60_runway_exact(c_tri_4d, older_60p_cap, pre_conv_liquid_runway, b_5yr_path, yctx, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, gain_frac, sepp_ctx)
        if (c4_max - c4_min) > 2_000.0 and surface.win_4d is not None:
            dedup_4d: List[float] = []
            for raw_c4 in (0.0, c4_min, c4_near, c_tri_4d):
                c4 = c_tri_4d if raw_c4 is c_tri_4d else min(max_conv, max(0.0, raw_c4))
                if raw_c4 is not c_tri_4d and has_u60_converter and c4 > older_60p_cap + 1e-2:
                    c4 = _clamp_pre60_runway_exact(c4, older_60p_cap, pre_conv_liquid_runway, b_5yr_path, yctx, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, gain_frac, sepp_ctx)
                if not any(-50.0 <= (c4 - ex4) <= 50.0 for ex4 in dedup_4d):
                    dedup_4d.append(c4)
            if len(dedup_4d) >= 2:
                best_c4 = max(dedup_4d, key=lambda dc4: _score_candidate_1step_exact(dc4, True, surface, acct_state, yctx, age, cal_year, final_age, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, r_after_spend, avail_seasoned_roth, gain_frac, max_conv, older_60p_cap, b_5yr_path, hor_5yr, t_post_mand, rem_ben_trad, rem_exp_ben, eff_ben_vol, w_b_extra, sepp_ctx))
                return max(0.0, round(best_c4, 2)), eff_ben_vol, cl_trad_spend, cl_preserve_stepup
        return max(0.0, round(c_tri_4d, 2)), eff_ben_vol, cl_trad_spend, cl_preserve_stepup

    if ref_entry is not None and ref_d_norm <= 0.20:
        c_rn = min(max_conv, max(0.0, float(ref_entry[3])))
        if has_u60_converter and c_rn > older_60p_cap + 1e-2:
            c_rn = _clamp_pre60_runway_exact(c_rn, older_60p_cap, pre_conv_liquid_runway, b_5yr_path, yctx, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, gain_frac, sepp_ctx)
        return (0.0 if c_rn <= 0.0 else int(c_rn * 100.0 + 0.5) * 0.01), eff_ben_vol, cl_trad_spend, cl_preserve_stepup

    c_ref_mid: Optional[float] = None
    if ref_entry is not None and ref_d_norm < 0.75:
        c_rm = min(max_conv, max(0.0, float(ref_entry[3])))
        if has_u60_converter and c_rm > older_60p_cap + 1e-2:
            c_rm = _clamp_pre60_runway_exact(c_rm, older_60p_cap, pre_conv_liquid_runway, b_5yr_path, yctx, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, gain_frac, sepp_ctx)
        c_ref_mid = c_rm

    assert flat_p is not None
    it, wt, ir, wr, ic, wc = surface._locate_3d(q_trad, q_roth, q_cash)
    st_t, st_r = surface._stride_t_3d, surface._stride_r_3d
    b00 = it * st_t + ir * st_r + ic
    b01, b10 = b00 + st_r, b00 + st_t
    b11 = b10 + st_r
    c000, c001, c010, c011, c100, c101, c110, c111 = flat_p[b00], flat_p[b00 + 1], flat_p[b01], flat_p[b01 + 1], flat_p[b10], flat_p[b10 + 1], flat_p[b11], flat_p[b11 + 1]
    omt, omr = 1.0 - wt, 1.0 - wr
    tri_magi = (((c000 * omt + c100 * wt) * omr + (c010 * omt + c110 * wt) * wr) * (1.0 - wc) + ((c001 * omt + c101 * wt) * omr + (c011 * omt + c111 * wt) * wr) * wc)
    map_ex_ext, map_r_ext = (excess_inflow + r_after_spend, 0.0) if (cl_preserve_stepup and not yctx.is_pre60) else (excess_inflow, r_after_spend)
    cmask = yctx._cliff_mask
    if cmask and cmask[(it * surface._nr_m1 + ir) * surface._nc_m1 + ic]:
        c_min_m = min(c000, c001, c010, c011, c100, c101, c110, c111)
        near_magi = flat_p[(b10 if wt >= 0.5 else b00) + (st_r if wr >= 0.5 else 0) + (1 if wc >= 0.5 else 0)]
        has_cont_val = (yctx._flat_val_next is not None) or (surface.value_tables is not None and (age + 1) in surface.value_tables) or ((age + 1) >= final_age)
        max_reach_m = base_magi + max_conv * (1.85 if (yctx._has_ss and not yctx.is_u65) else 1.0) + c_after_spend * gain_frac
        if has_cont_val and yctx.corner_parked_below_crossed_cliff(c_min_m, near_magi, tri_magi, base_magi, max_reach_m):
            tms = (c_min_m, tri_magi) if (abs(near_magi - c_min_m) <= 250.0 or abs(near_magi - tri_magi) <= 250.0) else (c_min_m, near_magi, tri_magi)
            refined_cands: List[float] = [0.0] if c_min_m <= base_magi + 50.0 else []
            for tm in tms:
                c_m = 0.0 if tm <= base_magi + 1.0 else _map_single_target_magi(tm, base_magi, base_y, max_conv, gain_frac, c_after_spend, map_r_ext, yctx, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, map_ex_ext, sepp_ctx)
                if has_u60_converter and c_m > older_60p_cap + 1e-2:
                    c_m = _clamp_pre60_runway_exact(c_m, older_60p_cap, pre_conv_liquid_runway, b_5yr_path, yctx, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, gain_frac, sepp_ctx)
                if not any(-50.0 <= (c_m - ex_m) <= 50.0 for ex_m in refined_cands):
                    refined_cands.append(c_m)
            if c_ref_mid is not None and not any(-50.0 <= (c_ref_mid - ex_r) <= 50.0 for ex_r in refined_cands):
                refined_cands.append(c_ref_mid)
            if len(refined_cands) >= 2:
                best_c = max(refined_cands, key=lambda rc: _score_candidate_1step_exact(rc, False, surface, acct_state, yctx, age, cal_year, final_age, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, r_after_spend, avail_seasoned_roth, gain_frac, max_conv, older_60p_cap, b_5yr_path, hor_5yr, t_post_mand, rem_ben_trad, rem_exp_ben, eff_ben_vol, w_b_extra, sepp_ctx))
                return (0.0 if best_c <= 0.0 else int(best_c * 100.0 + 0.5) * 0.01), eff_ben_vol, cl_trad_spend, cl_preserve_stepup

    c_final = _map_single_target_magi(tri_magi, base_magi, base_y, max_conv, gain_frac, c_after_spend, map_r_ext, yctx, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, map_ex_ext, sepp_ctx)
    if has_u60_converter and c_final > older_60p_cap + 1e-2:
        c_final = _clamp_pre60_runway_exact(c_final, older_60p_cap, pre_conv_liquid_runway, b_5yr_path, yctx, base_ord, base_ltcg, annual_bond_cash_income, lookback_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, gain_frac, sepp_ctx)
    return (0.0 if c_final <= 0.0 else int(c_final * 100.0 + 0.5) * 0.01), eff_ben_vol, cl_trad_spend, cl_preserve_stepup


def _compile_post60_cliff_scorer(yctx: YearPolicyContext, surface: Stage1PolicySurface, age: int) -> Any:
    """Compiles a canonical fast O(1) 1-step continuation scorer shared by `_step_post60` and `_score_candidate_1step_exact`."""
    v_next = yctx._flat_val_next
    age_p1 = age + 1
    has_v_next = age_p1 < yctx.final_age and (v_next is not None or (surface.value_tables is not None and age_p1 in surface.value_tables))
    if has_v_next and v_next is None:
        v_next = surface._get_flat_value(age_p1)
        yctx._flat_val_next = v_next
    dp_tr, dp_rf = surface.dp_trad_tax_rate, surface.dp_roth_factor
    one_m_tr = 1.0 - dp_tr
    ceil_t_slope = surface._ceiling_trad_net_slope
    prog_heir, inc_est = surface.progressive_heir_tax, surface.include_estate_tax
    inv_gross_pay = 1.0 / (0.25 if one_m_tr < 0.25 else one_m_tr)
    ev_fn, interp_v3 = yctx.eval_exact_bill_agi_health, surface.interpolate_value_3d
    fast_v3 = bool(has_v_next and v_next is not None and surface._is_fast_3d)
    t_min, t_max, inv_dt, nt_m2, r_mode, r_min, r_max, inv_dr, r_knee, rk_idx, inv_drh, nr_m2, _nrm1, c_min, c_max, inv_dc, nc_m2, _ncm1, st_t, st_r = surface._grid_pack
    r_is_2s = r_mode == 1
    t2_pv_tbl, irmaa_t2_min, comp_rem, is_mfj = yctx._irmaa_t2_pv, yctx.irmaa_t2_min_thresh, yctx.comp_rem, yctx.is_mfj

    def _score_cand(
        rc: float, base_ord: float, base_ltcg: float, bond_int: float, lb_magi: Optional[float],
        avail_hsa: float, rem_med: float, excess_inflow: float, c_after_spend: float, r_after_spend: float,
        gain_frac: float, max_conv: float, t_post_mand: float,
    ) -> float:
        g_ord = base_ord + rc
        tb1, fc_agi, fc_hlth = ev_fn(g_ord, base_ltcg, bond_int, lb_magi)
        hcov1 = avail_hsa if (fc_hlth + rem_med) > avail_hsa else (fc_hlth + rem_med)
        nb1 = (tb1 - hcov1) if tb1 > hcov1 else 0.0
        rem1 = nb1 - excess_inflow
        paid_c = 0.0 if rem1 <= 0.0 else (c_after_spend if rem1 >= c_after_spend else rem1)
        if paid_c > 1e-2 and gain_frac > 1e-6:
            tb2, fc_agi, fc_hlth = ev_fn(g_ord, base_ltcg + paid_c * gain_frac, bond_int, lb_magi)
            hcov1 = avail_hsa if (fc_hlth + rem_med) > avail_hsa else (fc_hlth + rem_med)
            nb1 = (tb2 - hcov1) if tb2 > hcov1 else 0.0
            rem1 = nb1 - excess_inflow
            paid_c = 0.0 if rem1 <= 0.0 else (c_after_spend if rem1 >= c_after_spend else rem1)
        unp = rem1 if rem1 > 0.0 else 0.0
        rem_u = (unp - paid_c) if unp > paid_c else 0.0
        paid_r = r_after_spend if r_after_spend < rem_u else rem_u
        gross_tp = (rem_u - paid_r) * inv_gross_pay
        rem_mc = (max_conv - rc) if max_conv > rc else 0.0
        if gross_tp > rem_mc + 1.0:
            return -1e18
        nxt_c = (c_after_spend - paid_c) + ((excess_inflow - nb1) if excess_inflow > nb1 else 0.0)
        nxt_r = (r_after_spend - paid_r) + rc + (avail_hsa - hcov1)
        nxt_t = (t_post_mand - rc - gross_tp) if (t_post_mand - rc) > gross_tp else 0.0
        pv_d = 0.0
        if t2_pv_tbl and fc_agi >= irmaa_t2_min:
            for lim2, last2, pv2 in t2_pv_tbl:
                if (fc_agi >= lim2) if last2 else (fc_agi > lim2):
                    pv_d = pv2
                else:
                    break
        et, er, ec, i_unf = (
            ((nxt_t, nxt_r, nxt_c - pv_d, 0.0) if nxt_c >= pv_d else deduct_deferred_irmaa_pv_scalar(nxt_t, nxt_r, nxt_c, pv_d, dp_tr))
            if pv_d > 0.0
            else (nxt_t, nxt_r, nxt_c, 0.0)
        )
        if fast_v3:
            assert v_next is not None
            if et <= t_min:
                it2, wt2 = 0, 0.0
            elif et >= t_max:
                it2, wt2 = nt_m2, 1.0
            else:
                ft2 = (et - t_min) * inv_dt
                it2 = int(ft2)
                it2, wt2 = (nt_m2, 1.0) if it2 > nt_m2 else (it2, ft2 - it2)
            if er <= r_min:
                ir2, wr2 = 0, 0.0
            elif er >= r_max:
                ir2, wr2 = nr_m2, 1.0
            elif not r_is_2s or er < r_knee:
                fr2 = (er - r_min) * inv_dr
                ir2 = int(fr2)
                ir2, wr2 = (rk_idx - 1, 1.0) if (r_is_2s and ir2 >= rk_idx) else ((nr_m2, 1.0) if ir2 > nr_m2 else (ir2, fr2 - ir2))
            else:
                fr2 = rk_idx + (er - r_knee) * inv_drh
                ir2 = int(fr2)
                ir2, wr2 = (nr_m2, 1.0) if ir2 > nr_m2 else (ir2, fr2 - ir2)
            if ec <= c_min:
                ic2, wc2 = 0, 0.0
            elif ec >= c_max:
                ic2, wc2 = nc_m2, 1.0
            else:
                fc2 = (ec - c_min) * inv_dc
                ic2 = int(fc2)
                ic2, wc2 = (nc_m2, 1.0) if ic2 > nc_m2 else (ic2, fc2 - ic2)
            vb00 = it2 * st_t + ir2 * st_r + ic2
            vb01, vb10 = vb00 + st_r, vb00 + st_t
            vb11 = vb10 + st_r
            omt2, omr2 = 1.0 - wt2, 1.0 - wr2
            sc_v = (((v_next[vb00] * omt2 + v_next[vb10] * wt2) * omr2 + (v_next[vb01] * omt2 + v_next[vb11] * wt2) * wr2) * (1.0 - wc2) + ((v_next[vb00 + 1] * omt2 + v_next[vb10 + 1] * wt2) * omr2 + (v_next[vb01 + 1] * omt2 + v_next[vb11 + 1] * wt2) * wr2) * wc2)
            if et > t_max:
                sc_v += (et - t_max) * ceil_t_slope
            if er > r_max:
                sc_v += (er - r_max) * dp_rf
            if ec > c_max:
                sc_v += ec - c_max
            return sc_v - comp_rem * i_unf
        if has_v_next:
            return interp_v3(age_p1, et, er, ec) - comp_rem * i_unf
        return float(
            terminal_after_tax_value(
                et, er, ec, dp_tr, dp_rf, is_mfj=is_mfj,
                progressive_heir_tax=prog_heir, include_estate_tax=inc_est,
            )
        ) - 2.0 * i_unf

    return _score_cand


def _compile_fast_post60_policy_step(yctx: YearPolicyContext, surface: Stage1PolicySurface, age: int, two_tuple: bool = False) -> Any:
    """Pre-binds scalar constants for post-60 3D policy evaluation (delegating all MAGI/tax math to `yctx.map_target_magi`)."""
    flat_p = yctx._flat_pol_3d
    assert flat_p is not None
    ps_arr_a, tw_arr_a = surface.preserve_stepup_tables.get(age), surface.trad_spend_tables.get(age)
    has_ps, has_tw = (ps_arr_a is not None), (tw_arr_a is not None and bool(np.any(tw_arr_a > 1.0)))
    has_aux = has_ps or has_tw
    if has_aux:
        c_code = np.zeros((surface._nt_m2 + 1, surface._nr_m1, surface._nc_m1), dtype=np.uint8)
        if ps_arr_a is not None:
            pb = (ps_arr_a >= 0.5).astype(np.uint8)
            p0, p1, p2, p3, p4, p5, p6, p7 = pb[:-1, :-1, :-1], pb[:-1, :-1, 1:], pb[:-1, 1:, :-1], pb[:-1, 1:, 1:], pb[1:, :-1, :-1], pb[1:, :-1, 1:], pb[1:, 1:, :-1], pb[1:, 1:, 1:]
            ps_s = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7
            c_code = np.where(ps_s == 8, 1, np.where(ps_s > 0, 2, 0)).astype(np.uint8)
            ps_bits = (p0 | (p1 << 1) | (p2 << 2) | (p3 << 3) | (p4 << 4) | (p5 << 5) | (p6 << 6) | (p7 << 7)).astype(np.uint8).ravel().tobytes()
        else:
            ps_bits = b""
        if has_tw and tw_arr_a is not None:
            tb = tw_arr_a > 1.0
            c_code = np.where(tb[:-1, :-1, :-1] | tb[:-1, :-1, 1:] | tb[:-1, 1:, :-1] | tb[:-1, 1:, 1:] | tb[1:, :-1, :-1] | tb[1:, :-1, 1:] | tb[1:, 1:, :-1] | tb[1:, 1:, 1:], 3, c_code).astype(np.uint8)
        aux_bytes = c_code.ravel().tobytes()
        flat_tw: Optional[List[float]] = np.ascontiguousarray(tw_arr_a, dtype=np.float64).ravel().tolist() if has_tw and tw_arr_a is not None else None
    else:
        aux_bytes, ps_bits, flat_tw = b"", b"", None
    ps_lut = _PS_MASK_CORNERS
    v_next, cmask, cell_modes, score_fn = yctx._flat_val_next, yctx._cliff_mask, yctx._cell_mode, yctx._score_post60_cand
    f_age_c = yctx.final_age
    has_cliff_cont = bool(cmask) and (score_fn is not None) and ((v_next is not None) or (surface.value_tables is not None and (age + 1) in surface.value_tables) or ((age + 1) >= f_age_c))
    t_min, t_max, inv_dt, nt_m2, r_mode, r_min, r_max, inv_dr, r_knee, rk_idx, inv_drh, nr_m2, nr_m1, c_min, c_max, inv_dc, nc_m2, nc_m1, st_t, st_r = surface._grid_pack
    r_is_2s = r_mode == 1
    inv_g, inv_dt_ref, inv_dr_ref, inv_dc_ref = surface.inv_mean_gross, 1.0 / surface._dt, 1.0 / surface._dr, 1.0 / surface._dc
    lim75_t, lim75_r, lim75_c = 0.75 * surface._dt, 0.75 * surface._dr, 0.75 * surface._dc
    ref_e = surface.reference_trajectory.get(age) if surface.reference_trajectory is not None else None
    has_ref = ref_e is not None
    ref_tg, ref_rg, ref_cg, ref_conv, ref_bv = ref_e[:5] if ref_e is not None else (0.0, 0.0, 0.0, 0.0, 0.0)
    ref_tw, ref_ps = (float(ref_e[5]), bool(ref_e[6])) if (ref_e is not None and len(ref_e) > 6) else (0.0, False)
    ref_ret: Any = (ref_conv, ref_bv) if two_tuple else (ref_conv, ref_bv, ref_tw, ref_ps)
    ref_t_lo, ref_t_hi, ref_r_lo, ref_r_hi, ref_c_lo, ref_c_hi = ref_tg - lim75_t, ref_tg + lim75_t, ref_rg - lim75_r, ref_rg + lim75_r, ref_cg - lim75_c, ref_cg + lim75_c
    is_mfj, is_u65, has_ss, mkt_hh = yctx.is_mfj, yctx.is_u65, yctx._has_ss, yctx.mkt_prem_hh
    rr_p, rr_y = yctx.rmd_rate_prim, yctx.rmd_rate_yng
    has_rmd = (rr_p > 0.0) or (rr_y > 0.0)
    same_rmd = has_rmd and ((not is_mfj) or (rr_p == rr_y))
    nontax_in, ss_inc, other_ord, med_out = yctx.nontax_in, yctx.ss_inc, yctx.other_ord_inc, yctx.med_outflow
    base_fixed_in = ss_inc + other_ord
    u65_ss_add = ss_inc if is_u65 else 0.0
    half_ss, ss_t1, ss_t2, ss_50, ss_85, ss_b50 = yctx._half_ss, yctx._ss_t1, yctx._ss_t2, yctx._ss_50_cap, yctx._ss_85_cap, yctx._ss_b50
    ss_mult = 1.85 if (has_ss and not is_u65) else 1.0
    map_fn, cliff_chk = yctx.map_target_magi, yctx.corner_parked_below_crossed_cliff
    h_min_f = (0.85 * max(0.0, surface.dp_roth_factor - 1.0)) / (0.238 + yctx.top_state_cg_rate)
    one_m_hmin = 0.0 if h_min_f >= 1.0 else (1.0 - h_min_f)
    has_eff_aux = has_aux and (one_m_hmin > 0.0)
    need_full_aux = has_eff_aux and (not two_tuple)
    ret_zero: Any = (0.0, 0.0) if two_tuple else (0.0, 0.0, 0.0, False)

    def _step_post60(acct_state: AccountState, r_trad: float, r_roth: float, r_taxable: float, lb_magi: float, cur_spend: float, bond_int: float, qual_div: float) -> Any:
        tp_0, ty_0 = acct_state.trad_primary_bal, acct_state.trad_younger_bal
        pre_trad = tp_0 + ty_0
        t_grown_tot = pre_trad * (1.0 + r_trad)
        if not need_full_aux and t_grown_tot <= 1e-2:
            return ret_zero
        if t_grown_tot < 0.0:
            t_grown_tot = 0.0
        g_roth = 1.0 + r_roth
        r_only_grown = acct_state.roth_bal * g_roth
        if r_only_grown < 0.0:
            r_only_grown = 0.0
        pre_hsa = acct_state.hsa_bal
        if pre_hsa > 0.0:
            h_grown = pre_hsa * g_roth
            if h_grown < 0.0:
                h_grown = 0.0
            rh_grown, w_hsa_med = r_only_grown + h_grown, (h_grown if h_grown < med_out else med_out)
            rem_med_out, avail_hsa = med_out - w_hsa_med, h_grown - w_hsa_med
        else:
            w_hsa_med, avail_hsa, rem_med_out, rh_grown = 0.0, 0.0, med_out, r_only_grown
        x_grown_pre_nt = acct_state.taxable_bal * (1.0 + r_taxable)
        if x_grown_pre_nt < 0.0:
            x_grown_pre_nt = 0.0

        c_ref_mid: Optional[float] = None
        d_norm = 999.0
        if has_ref and (ref_t_lo < t_grown_tot < ref_t_hi) and (ref_r_lo < rh_grown < ref_r_hi) and (ref_c_lo < x_grown_pre_nt < ref_c_hi):
            dt_r = (t_grown_tot - ref_tg) if t_grown_tot >= ref_tg else (ref_tg - t_grown_tot)
            dr_r = (rh_grown - ref_rg) if rh_grown >= ref_rg else (ref_rg - rh_grown)
            dc_r = (x_grown_pre_nt - ref_cg) if x_grown_pre_nt >= ref_cg else (ref_cg - x_grown_pre_nt)
            if dt_r <= 1.0 and dr_r <= 1.0 and dc_r <= 1.0:
                return ref_ret
            dn_t, dn_r, dn_c = dt_r * inv_dt_ref, dr_r * inv_dr_ref, dc_r * inv_dc_ref
            d_norm = dn_t if dn_t >= dn_r else dn_r
            if dn_c > d_norm:
                d_norm = dn_c

        if has_rmd and t_grown_tot > 0.0:
            if same_rmd:
                rmd_tot = pre_trad * rr_p
                personal_rmd = t_grown_tot if rmd_tot > t_grown_tot else rmd_tot
                max_conv = t_grown_tot - personal_rmd
            else:
                g_trad = 1.0 + r_trad
                tp_g, ty_g = (tp_0 * g_trad if tp_0 > 0.0 else 0.0), (ty_0 * g_trad if ty_0 > 0.0 else 0.0)
                rmd_p = (tp_g if tp_0 * rr_p > tp_g else tp_0 * rr_p) if rr_p > 0.0 else 0.0
                rmd_y = (ty_g if ty_0 * rr_y > ty_g else ty_0 * rr_y) if rr_y > 0.0 else 0.0
                personal_rmd, max_conv = rmd_p + rmd_y, (tp_g - rmd_p) + (ty_g - rmd_y)
            if not need_full_aux and max_conv <= 1e-2:
                return ret_zero
        else:
            personal_rmd, max_conv = 0.0, t_grown_tot

        x_grown = x_grown_pre_nt + nontax_in
        diff_sp_0 = cur_spend - (base_fixed_in + personal_rmd + w_hsa_med)

        q_trad, q_roth, q_cash = t_grown_tot * inv_g, rh_grown * inv_g, x_grown_pre_nt * inv_g
        if q_trad <= t_min:
            it, wt = 0, 0.0
        elif q_trad >= t_max:
            it, wt = nt_m2, 1.0
        else:
            ft = (q_trad - t_min) * inv_dt
            it = int(ft)
            it, wt = (nt_m2, 1.0) if it > nt_m2 else (it, ft - it)
        if q_roth <= r_min:
            ir, wr = 0, 0.0
        elif q_roth >= r_max:
            ir, wr = nr_m2, 1.0
        elif not r_is_2s or q_roth < r_knee:
            fr = (q_roth - r_min) * inv_dr
            ir = int(fr)
            ir, wr = (rk_idx - 1, 1.0) if (r_is_2s and ir >= rk_idx) else ((nr_m2, 1.0) if ir > nr_m2 else (ir, fr - ir))
        else:
            fr = rk_idx + (q_roth - r_knee) * inv_drh
            ir = int(fr)
            ir, wr = (nr_m2, 1.0) if ir > nr_m2 else (ir, fr - ir)
        if q_cash <= c_min:
            ic, wc = 0, 0.0
        elif q_cash >= c_max:
            ic, wc = nc_m2, 1.0
        else:
            fc = (q_cash - c_min) * inv_dc
            ic = int(fc)
            ic, wc = (nc_m2, 1.0) if ic > nc_m2 else (ic, fc - ic)

        b00, cell_idx = it * st_t + ir * st_r + ic, (it * nr_m1 + ir) * nc_m1 + ic
        cm_byte = cell_modes[cell_idx] if cell_modes else 0
        amode = aux_bytes[cell_idx] if (has_eff_aux and x_grown > 1.0) else 0
        eff_amode3 = (amode == 3) and (diff_sp_0 > 1.0) and (max_conv > 1e-2)

        if two_tuple and not eff_amode3:
            tot_rx = x_grown + r_only_grown
            if diff_sp_0 > tot_rx + 1e-2:
                w_t_spend = diff_sp_0 - tot_rx
                if w_t_spend >= max_conv - 1.0:
                    return ret_zero
                max_conv -= w_t_spend
            else:
                w_t_spend = 0.0
            if max_conv <= 1e-2:
                return ret_zero
            if d_norm < 0.75:
                rc1 = ref_conv if ref_conv > 0.0 else 0.0
                c_ref_mid = max_conv if rc1 > max_conv else rc1
                if d_norm <= 0.20:
                    return (0.0 if c_ref_mid <= 0.0 else int(c_ref_mid * 100.0 + 0.5) * 0.01, 0.0)
            base_ord = other_ord + personal_rmd + w_t_spend + bond_int
            if cm_byte == 2:
                tri_magi = flat_p[b00]
                if tri_magi <= (base_ord + qual_div + u65_ss_add + 1.0):
                    return ret_zero
                is_cliff_cell, has_tri_w = False, False
                b01 = b10 = b11 = 0
                omt = omr = omc = 0.0
                c000 = c001 = c010 = c011 = c100 = c101 = c110 = c111 = tri_magi
            else:
                b01, b10 = b00 + st_r, b00 + st_t
                b11 = b10 + st_r
                omt, omr, omc = 1.0 - wt, 1.0 - wr, 1.0 - wc
                has_tri_w = True
                c000, c001, c010, c011, c100, c101, c110, c111 = flat_p[b00], flat_p[b00 + 1], flat_p[b01], flat_p[b01 + 1], flat_p[b10], flat_p[b10 + 1], flat_p[b11], flat_p[b11 + 1]
                tri_magi = (((c000 * omt + c100 * wt) * omr + (c010 * omt + c110 * wt) * wr) * omc + ((c001 * omt + c101 * wt) * omr + (c011 * omt + c111 * wt) * wr) * wc)
                is_cliff_cell = has_cliff_cont and (cm_byte == 1)
                if not is_cliff_cell and tri_magi <= (base_ord + qual_div + u65_ss_add + 1.0):
                    return ret_zero
            cl_ps, cl_tw = False, 0.0
            if x_grown > 1e-9:
                tb_raw = acct_state.taxable_basis
                ug_est = x_grown - ((tb_raw if tb_raw > 0.0 else 0.0) + bond_int + qual_div + nontax_in)
                if ug_est > 0.0:
                    gain_frac = ug_est / x_grown
                    if amode and r_only_grown > 0.0 and ug_est > (x_grown * h_min_f + 1.0):
                        if amode == 1:
                            cl_ps = True
                        elif ps_bits:
                            if not has_tri_w:
                                b01, b10 = b00 + st_r, b00 + st_t
                                b11 = b10 + st_r
                                omt, omr, omc = 1.0 - wt, 1.0 - wr, 1.0 - wc
                            p000, p001, p010, p011, p100, p101, p110, p111 = ps_lut[ps_bits[cell_idx]]
                            cl_ps = ((((p000 * omt + p100 * wt) * omr + (p010 * omt + p110 * wt) * wr) * omc + ((p001 * omt + p101 * wt) * omr + (p011 * omt + p111 * wt) * wr) * wc) >= 0.5)
                else:
                    gain_frac = 0.0
            else:
                gain_frac = 0.0
            if diff_sp_0 > 0.0:
                excess_inflow = 0.0
                if diff_sp_0 >= tot_rx:
                    w_c_spend, c_after_spend, r_after_spend = x_grown, 0.0, 0.0
                elif cl_ps and r_only_grown > 0.0:
                    if r_only_grown >= diff_sp_0:
                        w_c_spend, c_after_spend, r_after_spend = 0.0, x_grown, r_only_grown - diff_sp_0
                    else:
                        w_c_spend = diff_sp_0 - r_only_grown
                        c_after_spend, r_after_spend = x_grown - w_c_spend, 0.0
                elif x_grown >= diff_sp_0:
                    w_c_spend, c_after_spend, r_after_spend = diff_sp_0, x_grown - diff_sp_0, r_only_grown
                else:
                    w_c_spend, c_after_spend, r_after_spend = x_grown, 0.0, tot_rx - diff_sp_0
            else:
                excess_inflow, w_c_spend, c_after_spend, r_after_spend = -diff_sp_0, 0.0, x_grown, r_only_grown
        else:
            cl_ps, cl_tw, pro_tw, gain_frac = False, 0.0, 0.0, 0.0
            has_tri_w = False
            b01 = b10 = b11 = 0
            omt = omr = omc = 0.0
            if x_grown > 1e-9:
                tb_raw_0 = acct_state.taxable_basis
                ug_0 = x_grown - ((tb_raw_0 if tb_raw_0 > 0.0 else 0.0) + bond_int + qual_div + nontax_in)
                if ug_0 > 0.0:
                    gain_frac = ug_0 / x_grown
                    if amode and ug_0 > (x_grown * h_min_f + 1.0):
                        if amode == 1:
                            cl_ps = True
                        else:
                            b01, b10 = b00 + st_r, b00 + st_t
                            b11 = b10 + st_r
                            omt, omr, omc = 1.0 - wt, 1.0 - wr, 1.0 - wc
                            has_tri_w = True
                            if ps_bits:
                                p000, p001, p010, p011, p100, p101, p110, p111 = ps_lut[ps_bits[cell_idx]]
                                cl_ps = ((((p000 * omt + p100 * wt) * omr + (p010 * omt + p110 * wt) * wr) * omc + ((p001 * omt + p101 * wt) * omr + (p011 * omt + p111 * wt) * wr) * wc) >= 0.5)
                            if eff_amode3 and flat_tw is not None:
                                raw_tw = (((flat_tw[b00] * omt + flat_tw[b10] * wt) * omr + (flat_tw[b01] * omt + flat_tw[b11] * wt) * wr) * omc + ((flat_tw[b00 + 1] * omt + flat_tw[b10 + 1] * wt) * omr + (flat_tw[b01 + 1] * omt + flat_tw[b11 + 1] * wt) * wr) * wc)
                                if raw_tw > personal_rmd + 1.0:
                                    cap_extra = diff_sp_0 / 0.55 + mkt_hh + 2_500.0
                                    max_rtw = personal_rmd + (max_conv if cap_extra > max_conv else cap_extra)
                                    cl_tw = int((max_rtw if raw_tw > max_rtw else raw_tw) * 100.0 + 0.5) * 0.01
                                    pro_tw = (cl_tw - personal_rmd) if cl_tw > personal_rmd else 0.0
                                    max_conv = (max_conv - pro_tw) if max_conv > pro_tw else 0.0
                                    cl_ps = True
            if max_conv <= 1e-2:
                return ret_zero if two_tuple else (0.0, 0.0, cl_tw, cl_ps)
            diff_sp = diff_sp_0 - pro_tw
            if diff_sp > 0.0:
                excess_inflow = 0.0
                if cl_ps and r_only_grown > 0.0:
                    w_r_spend = r_only_grown if r_only_grown < diff_sp else diff_sp
                    rem_need, r_after_spend = diff_sp - w_r_spend, r_only_grown - w_r_spend
                    w_c_spend = x_grown if x_grown < rem_need else rem_need
                    rem_need, c_after_spend = rem_need - w_c_spend, x_grown - w_c_spend
                else:
                    w_c_spend = x_grown if x_grown < diff_sp else diff_sp
                    rem_need, c_after_spend = diff_sp - w_c_spend, x_grown - w_c_spend
                    w_r_spend = (r_only_grown if r_only_grown < rem_need else rem_need) if rem_need > 0.0 else 0.0
                    rem_need, r_after_spend = rem_need - w_r_spend, r_only_grown - w_r_spend
                if rem_need > 1e-2:
                    if rem_need >= max_conv - 1.0:
                        return ret_zero if two_tuple else (0.0, 0.0, cl_tw, cl_ps)
                    w_t_spend, max_conv = pro_tw + rem_need, max_conv - rem_need
                else:
                    w_t_spend = pro_tw
            else:
                excess_inflow, w_c_spend, w_t_spend, c_after_spend, r_after_spend = -diff_sp, 0.0, pro_tw, x_grown, r_only_grown
            if d_norm < 0.75:
                rc1 = ref_conv if ref_conv > 0.0 else 0.0
                c_ref_mid = max_conv if rc1 > max_conv else rc1
                if d_norm <= 0.20:
                    c_out0 = 0.0 if c_ref_mid <= 0.0 else int(c_ref_mid * 100.0 + 0.5) * 0.01
                    return (c_out0, 0.0) if two_tuple else (c_out0, 0.0, cl_tw, cl_ps)
            if cm_byte == 2:
                tri_magi = flat_p[b00]
                is_cliff_cell = False
                c000 = c001 = c010 = c011 = c100 = c101 = c110 = c111 = tri_magi
            else:
                if not has_tri_w:
                    b01, b10 = b00 + st_r, b00 + st_t
                    b11 = b10 + st_r
                    omt, omr, omc = 1.0 - wt, 1.0 - wr, 1.0 - wc
                c000, c001, c010, c011, c100, c101, c110, c111 = flat_p[b00], flat_p[b00 + 1], flat_p[b01], flat_p[b01 + 1], flat_p[b10], flat_p[b10 + 1], flat_p[b11], flat_p[b11 + 1]
                tri_magi = (((c000 * omt + c100 * wt) * omr + (c010 * omt + c110 * wt) * wr) * omc + ((c001 * omt + c101 * wt) * omr + (c011 * omt + c111 * wt) * wr) * wc)
                is_cliff_cell = has_cliff_cont and (cm_byte == 1)
            base_ord = other_ord + personal_rmd + w_t_spend + bond_int
            if not is_cliff_cell and tri_magi <= (base_ord + qual_div + u65_ss_add + 1.0):
                return ret_zero if two_tuple else (0.0, 0.0, cl_tw, cl_ps)

        base_ltcg = w_c_spend * gain_frac + qual_div
        base_y = base_ord + base_ltcg
        if is_u65:
            base_magi = base_y + ss_inc
        elif not has_ss:
            base_magi = base_y
        else:
            comb_bm = base_y + half_ss
            base_magi = base_y + (0.0 if comb_bm <= ss_t1 else ((ss_50 if 0.5 * (comb_bm - ss_t1) > ss_50 else 0.5 * (comb_bm - ss_t1)) if comb_bm <= ss_t2 else (ss_85 if (ss_b50 + 0.85 * (comb_bm - ss_t2)) > ss_85 else (ss_b50 + 0.85 * (comb_bm - ss_t2)))))

        map_ex, map_r = (excess_inflow + r_after_spend, 0.0) if cl_ps else (excess_inflow, r_after_spend)
        if is_cliff_cell:
            m0 = c000 if c000 <= c001 else c001
            m1 = c010 if c010 <= c011 else c011
            m2 = c100 if c100 <= c101 else c101
            m3 = c110 if c110 <= c111 else c111
            m01 = m0 if m0 <= m1 else m1
            m23 = m2 if m2 <= m3 else m3
            c_min_m = m01 if m01 <= m23 else m23
            if (tri_magi - c_min_m) > 2_000.0 and cliff_chk(c_min_m, (near_magi := flat_p[(b10 if wt >= 0.5 else b00) + (st_r if wr >= 0.5 else 0) + (1 if wc >= 0.5 else 0)]), tri_magi, base_magi, base_magi + max_conv * ss_mult + c_after_spend * gain_frac):
                tms = (c_min_m, tri_magi) if (-250.0 <= (near_magi - c_min_m) <= 250.0 or -250.0 <= (near_magi - tri_magi) <= 250.0) else (c_min_m, near_magi, tri_magi)
                cands: List[float] = [0.0] if c_min_m <= base_magi + 50.0 else []
                for tm in tms:
                    cm = 0.0 if tm <= base_magi + 1.0 else map_fn(tm, max_conv, gain_frac, c_after_spend, map_r, base_ord, base_ltcg, bond_int, lb_magi, avail_hsa, rem_med_out, map_ex)
                    for ex in cands:
                        if -50.0 <= (cm - ex) <= 50.0:
                            break
                    else:
                        cands.append(cm)
                if c_ref_mid is not None:
                    for ex in cands:
                        if -50.0 <= (c_ref_mid - ex) <= 50.0:
                            break
                    else:
                        cands.append(c_ref_mid)
                if len(cands) >= 2:
                    best_c, best_v = cands[0], -1e19
                    for rc in cands:
                        sc = score_fn(rc, base_ord, base_ltcg, bond_int, lb_magi, avail_hsa, rem_med_out, excess_inflow, c_after_spend, r_after_spend, gain_frac, max_conv, max_conv)
                        if sc > best_v:
                            best_v, best_c = sc, rc
                    c_out_cl = 0.0 if best_c <= 0.0 else int(best_c * 100.0 + 0.5) * 0.01
                    return (c_out_cl, 0.0) if two_tuple else (c_out_cl, 0.0, cl_tw, cl_ps)

        if tri_magi <= base_magi + 1.0:
            return ret_zero if two_tuple else (0.0, 0.0, cl_tw, cl_ps)
        c_final = map_fn(tri_magi, max_conv, gain_frac, c_after_spend, map_r, base_ord, base_ltcg, bond_int, lb_magi, avail_hsa, rem_med_out, map_ex)
        c_out_f = 0.0 if c_final <= 0.0 else int(c_final * 100.0 + 0.5) * 0.01
        return (c_out_f, 0.0) if two_tuple else (c_out_f, 0.0, cl_tw, cl_ps)

    return _step_post60


def resolve_closed_loop_full_policy_action(
    surface: Stage1PolicySurface, acct_state: AccountState, age: int, cal_year: int,
    final_age: int, profile: TaxPlanningProfile, schedules: RetirementSchedules,
    r_trad: float, r_roth: float, r_taxable: float, lookback_magi: float,
    current_year_spend: float, annual_bond_cash_income: float, annual_qual_div_income: float,
    prim_sepp: Optional[OwnerSeppSchedule] = None, sp_sepp: Optional[OwnerSeppSchedule] = None,
    do_conversions: bool = True, det_ben_trad_start_bals: Optional[Mapping[int, float]] = None,
    is_year0: bool = False, yr0_ytd_overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[float, float, float, bool]:
    """Resolves closed-loop `(planned_conversion, planned_ben_trad_withdrawal, planned_trad_spend, preserve_stepup)`."""
    if surface._mru_prof is profile and surface._mru_sched is schedules and not is_year0 and do_conversions and surface._mru_cal_yr0 == cal_year - age and surface._mru_fage == final_age:
        if (fn := surface._mru_fast_fns[age]) is not None:
            return fn(acct_state, r_trad, r_roth, r_taxable, lookback_magi, current_year_spend, annual_bond_cash_income, annual_qual_div_income)
    yctx = surface._mru_by_age[age] if (surface._mru_prof is profile and surface._mru_sched is schedules and (cal_year - age) == surface._mru_cal_yr0 and surface._mru_fage == final_age and 0 <= age < 256) else None
    if yctx is None:
        yctx = surface.get_year_context(age, cal_year, final_age, profile, schedules)
    if not is_year0:
        if not do_conversions and not yctx.has_beneficiaries:
            return 0.0, 0.0, 0.0, False
        fn = yctx._fast_post60_fn
        if do_conversions and fn is not None:
            return fn(acct_state, r_trad, r_roth, r_taxable, lookback_magi, current_year_spend, annual_bond_cash_income, annual_qual_div_income)
    return _resolve_extended_closed_loop_action(
        surface, acct_state, yctx, age, cal_year, final_age, profile, schedules,
        r_trad, r_roth, r_taxable, lookback_magi, current_year_spend,
        annual_bond_cash_income, annual_qual_div_income, prim_sepp, sp_sepp,
        do_conversions, det_ben_trad_start_bals, is_year0, yr0_ytd_overrides,
    )


def resolve_closed_loop_policy_action(
    surface: Stage1PolicySurface, acct_state: AccountState, age: int, cal_year: int,
    final_age: int, profile: TaxPlanningProfile, schedules: RetirementSchedules,
    r_trad: float, r_roth: float, r_taxable: float, lookback_magi: float,
    current_year_spend: float, annual_bond_cash_income: float, annual_qual_div_income: float,
    prim_sepp: Optional[OwnerSeppSchedule] = None, sp_sepp: Optional[OwnerSeppSchedule] = None,
    do_conversions: bool = True, det_ben_trad_start_bals: Optional[Mapping[int, float]] = None,
    is_year0: bool = False, yr0_ytd_overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[float, float]:
    """Resolves closed-loop `(planned_conversion, planned_ben_trad_withdrawal)` for one path-year."""
    if not is_year0 and do_conversions and surface._mru_prof is profile and surface._mru_sched is schedules and surface._mru_fage == final_age and surface._mru_cal_yr0 == cal_year - age:
        if (fn2 := surface._mru_fast_2_fns[age]) is not None:
            return fn2(acct_state, r_trad, r_roth, r_taxable, lookback_magi, current_year_spend, annual_bond_cash_income, annual_qual_div_income)
    c_val, bv_val, _tw_val, _ps_val = resolve_closed_loop_full_policy_action(
        surface, acct_state, age, cal_year, final_age, profile, schedules,
        r_trad, r_roth, r_taxable, lookback_magi, current_year_spend,
        annual_bond_cash_income, annual_qual_div_income, prim_sepp, sp_sepp,
        do_conversions, det_ben_trad_start_bals, is_year0, yr0_ytd_overrides,
    )
    return c_val, bv_val
