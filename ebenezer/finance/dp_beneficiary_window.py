"""
Bounded Short-Horizon 4D Bellman Backward-Induction Window for Beneficiary (Inherited) IRAs.

Solves Bellman's equation across `(PersonalTrad, Roth, Taxable, BenTrad)` strictly over the
active `<= 10`-year liquidation window of expiring 10-year Beneficiary Traditional IRAs,
anchored directly onto the existing 3D retirement continuation tensor `V_3d[post_ben_age]`.

Handles non-convex under-65 ACA §36B Premium Tax Credit cliffs (Defer-Past-65, ACA-Ceiling
Smoothing, and Barbell "burn 1-2 years" strategies), 2-year Medicare IRMAA lookbacks
(`age + 2 >= 65`), working-to-retirement transitions, and Earliest-Deadline-First (EDF)
multi-account feasibility caps.

Author: Paul Dunn
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ebenezer.config import OPTIMIZATION_GOAL_SELF, require_finite_float
from ebenezer.progress_tracker import (
    check_progress_cancelled,
    is_dp_progress_enabled,
    update_progress,
)
from ebenezer.finance.asset_location import allocate_household_sleeves_across_buckets
from ebenezer.finance.beneficiary_sepp_engine import compute_personal_qcd_and_rmd_step
from ebenezer.finance.decumulation_models import (
    BeneficiaryAccountSpec,
    TaxPlanningProfile,
)
from ebenezer.finance.dp_common import (
    DP_ENVELOPE_QUANTUM,
    build_stage1_basis_ratio_schedule,
    quantize_dp_ceiling,
    resolve_dp_terminal_valuation,
)
from ebenezer.finance.dp_stage1_tensor import (
    trilinear_interpolate_3d,
    vectorized_trilinear_interp_3d,
)
from ebenezer.finance.state_tax_tables import (
    NO_INCOME_TAX_STATES,
    STATE_TAX_RULES,
    get_state_bracket_knees,
    is_state_retirement_income_exempt,
    resolve_active_state_for_year,
)
from ebenezer.finance.tax_engine import (
    AGE_65_ADD_ON,
    DEFAULT_LEGACY_TAX_RATE,
    FEDERAL_INCOME_BRACKETS,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    IRMAA_TIERS,
    MEDICAID_FPL_EXPANSION,
    MEDICAID_FPL_NON_EXPANSION,
    MEDICAID_NON_EXPANSION_STATES,
    ROTH_PENALTY_FREE_AGE,
    SENIOR_AGE,
    STANDARD_DEDUCTION,
    calculate_beneficiary_rmd_divisor,
    calculate_federal_tax,
    calculate_fpl,
    calculate_state_tax,
    evaluate_annual_friction_grid,
    get_irmaa_tier_cost_vectorized,
    normalize_filing_status,
    progressive_heir_marginal_tax_rate,
    terminal_after_tax_value,
)

__all__ = [
    "BeneficiaryWindow4DResult",
    "WindowYearSpec",
    "compute_beneficiary_4d_grid_bounds",
    "quadrilinear_interpolate_4d",
    "solve_beneficiary_window_4d",
    "vectorized_quadrilinear_interp_4d",
]


@dataclass(frozen=True)
class WindowYearSpec:
    """Deterministic per-year inputs for one year inside the bounded 4D Beneficiary window."""

    cal_year: int
    age: int
    spouse_age: Optional[int]
    is_working: bool
    earned_income: float
    pension_income: float
    ss_income: float
    supplemental_income: float
    nontaxable_inflow: float
    target_spend: float
    r_ret: float
    market_premium: float
    allow_roth_conversion: bool
    filing_status: str
    household_size: int
    num_seniors: int
    lookback_seniors_t2: int
    lookback_fs_t2: str
    irmaa_disc_2: float
    ben_roth_mandatory_payout: float = 0.0
    stretch_ben_trad_rmd: float = 0.0
    stat_age: Optional[int] = None
    primary_rmd_exempt_bal: float = 0.0
    younger_rmd_exempt_bal: float = 0.0
    auto_trad_contrib: float = 0.0
    auto_roth_hsa_contrib: float = 0.0
    planned_qcd_primary: float = 0.0
    planned_qcd_younger: float = 0.0
    primary_qcd_ytd: float = 0.0
    younger_qcd_ytd: float = 0.0
    primary_rmd_ytd: float = 0.0
    younger_rmd_ytd: float = 0.0
    primary_roth_converted_ytd: float = 0.0
    younger_roth_converted_ytd: float = 0.0
    primary_sepp_ytd: float = 0.0
    younger_sepp_ytd: float = 0.0
    primary_rmd_base_override: Optional[float] = None
    younger_rmd_base_override: Optional[float] = None
    primary_emp_rmd_base_override: Optional[float] = None
    younger_emp_rmd_base_override: Optional[float] = None
    primary_emp_rmd_ytd: Optional[float] = None
    younger_emp_rmd_ytd: Optional[float] = None
    realized_ordinary_income_ytd: float = 0.0
    partner_active: Optional[bool] = None
    survivor_is_p2: Optional[bool] = None


@dataclass(frozen=True)
class BeneficiaryWindow4DResult:
    """Outputs of the bounded 4D backward-induction Beneficiary IRA window."""

    start_year: int
    max_ben_final_year: int
    post_ben_year: int
    grid_t: np.ndarray
    grid_r: np.ndarray
    grid_c: np.ndarray
    grid_b: np.ndarray
    v_4d_tables: Dict[int, np.ndarray]
    v_post_3d: np.ndarray
    policy_ben_vol_tables: Dict[int, np.ndarray]
    policy_conv_tables: Dict[int, np.ndarray]
    max_end_ben_by_year: Dict[int, float]


def quadrilinear_interpolate_4d(
    grid_t: np.ndarray,
    grid_r: np.ndarray,
    grid_c: np.ndarray,
    grid_b: np.ndarray,
    values_4d: np.ndarray,
    q_t: float,
    q_r: float,
    q_c: float,
    q_b: float,
) -> float:
    """Evaluates continuous query `(q_t, q_r, q_c, q_b)` inside a 4D value tensor via quadrilinear interpolation."""
    n_t = len(grid_t)
    n_r = len(grid_r)
    n_c = len(grid_c)
    n_b = len(grid_b)

    t_val = max(float(grid_t[0]), min(float(grid_t[-1]), float(q_t)))
    r_val = max(float(grid_r[0]), min(float(grid_r[-1]), float(q_r)))
    c_val = max(float(grid_c[0]), min(float(grid_c[-1]), float(q_c)))
    b_val = max(float(grid_b[0]), min(float(grid_b[-1]), float(q_b)))

    it = min(max(0, int(np.searchsorted(grid_t, t_val, side="right")) - 1), n_t - 2)
    ir = min(max(0, int(np.searchsorted(grid_r, r_val, side="right")) - 1), n_r - 2)
    ic = min(max(0, int(np.searchsorted(grid_c, c_val, side="right")) - 1), n_c - 2)
    ib = min(max(0, int(np.searchsorted(grid_b, b_val, side="right")) - 1), n_b - 2)

    wt = (t_val - grid_t[it]) / (grid_t[it + 1] - grid_t[it]) if grid_t[it + 1] > grid_t[it] else 0.0
    wr = (r_val - grid_r[ir]) / (grid_r[ir + 1] - grid_r[ir]) if grid_r[ir + 1] > grid_r[ir] else 0.0
    wc = (c_val - grid_c[ic]) / (grid_c[ic + 1] - grid_c[ic]) if grid_c[ic + 1] > grid_c[ic] else 0.0
    wb = (b_val - grid_b[ib]) / (grid_b[ib + 1] - grid_b[ib]) if grid_b[ib + 1] > grid_b[ib] else 0.0

    # Interpolate 3D slices at ib and ib + 1, then blend along b
    v0 = (
        (
            (values_4d[it, ir, ic, ib] * (1.0 - wt) + values_4d[it + 1, ir, ic, ib] * wt) * (1.0 - wr)
            + (values_4d[it, ir + 1, ic, ib] * (1.0 - wt) + values_4d[it + 1, ir + 1, ic, ib] * wt) * wr
        )
        * (1.0 - wc)
        + (
            (values_4d[it, ir, ic + 1, ib] * (1.0 - wt) + values_4d[it + 1, ir, ic + 1, ib] * wt) * (1.0 - wr)
            + (values_4d[it, ir + 1, ic + 1, ib] * (1.0 - wt) + values_4d[it + 1, ir + 1, ic + 1, ib] * wt) * wr
        )
        * wc
    )
    v1 = (
        (
            (values_4d[it, ir, ic, ib + 1] * (1.0 - wt) + values_4d[it + 1, ir, ic, ib + 1] * wt) * (1.0 - wr)
            + (values_4d[it, ir + 1, ic, ib + 1] * (1.0 - wt) + values_4d[it + 1, ir + 1, ic, ib + 1] * wt) * wr
        )
        * (1.0 - wc)
        + (
            (values_4d[it, ir, ic + 1, ib + 1] * (1.0 - wt) + values_4d[it + 1, ir, ic + 1, ib + 1] * wt) * (1.0 - wr)
            + (values_4d[it, ir + 1, ic + 1, ib + 1] * (1.0 - wt) + values_4d[it + 1, ir + 1, ic + 1, ib + 1] * wt) * wr
        )
        * wc
    )
    return float(v0 * (1.0 - wb) + v1 * wb)


def vectorized_quadrilinear_interp_4d(
    values_4d: np.ndarray,
    q_t: np.ndarray,
    q_r: np.ndarray,
    q_c: np.ndarray,
    q_b: np.ndarray,
    max_t: float,
    max_r: float,
    max_c: float,
    max_b: float,
    step_t: float,
    step_r: float,
    step_c: float,
    step_b: float,
) -> np.ndarray:
    """Vectorized O(1)-indexing quadrilinear interpolation over uniform 4D grids."""
    n_t, n_r, n_c, n_b = values_4d.shape
    tc = np.clip(q_t, 0.0, max_t)
    rc = np.clip(q_r, 0.0, max_r)
    cc = np.clip(q_c, 0.0, max_c)
    bc = np.clip(q_b, 0.0, max_b)

    it = np.clip((tc / step_t).astype(np.int32), 0, n_t - 2)
    ir = np.clip((rc / step_r).astype(np.int32), 0, n_r - 2)
    ic = np.clip((cc / step_c).astype(np.int32), 0, n_c - 2)
    ib = np.clip((bc / step_b).astype(np.int32), 0, n_b - 2)

    wt = (tc - it * step_t) / step_t
    wr = (rc - ir * step_r) / step_r
    wc = (cc - ic * step_c) / step_c
    wb = (bc - ib * step_b) / step_b

    om_t = 1.0 - wt
    om_r = 1.0 - wr
    om_c = 1.0 - wc

    def _interp_b(b_idx: np.ndarray) -> np.ndarray:
        c00 = values_4d[it, ir, ic, b_idx] * om_t + values_4d[it + 1, ir, ic, b_idx] * wt
        c01 = values_4d[it, ir, ic + 1, b_idx] * om_t + values_4d[it + 1, ir, ic + 1, b_idx] * wt
        c10 = values_4d[it, ir + 1, ic, b_idx] * om_t + values_4d[it + 1, ir + 1, ic, b_idx] * wt
        c11 = values_4d[it, ir + 1, ic + 1, b_idx] * om_t + values_4d[it + 1, ir + 1, ic + 1, b_idx] * wt
        c0 = c00 * om_r + c10 * wr
        c1 = c01 * om_r + c11 * wr
        return c0 * om_c + c1 * wc

    return _interp_b(ib) * (1.0 - wb) + _interp_b(ib + 1) * wb


def _project_edf_account_bounds(
    expiring_trad_specs: Sequence[BeneficiaryAccountSpec],
    init_ben_balances: Dict[int, float],
    year_specs: Sequence[WindowYearSpec],
    profile: TaxPlanningProfile,
    init_rmd_bases: Dict[int, float],
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Projects per-year `(max_end_ben_by_year, eff_mand_rate_by_year)` across expiring 10-year
    Beneficiary Traditional accounts assuming minimum mandatory withdrawals only.
    - `max_end_ben_by_year[yr]` caps ending `B` so intermediate account deadlines are enforced.
    - `eff_mand_rate_by_year[yr]` is the balance-weighted annual Table I RMD fraction in `[0, 1]`.
    """
    sim_bals = {s.account_id: max(0.0, float(init_ben_balances.get(s.account_id, 0.0))) for s in expiring_trad_specs}
    max_end_by_yr: Dict[int, float] = {}
    eff_mand_rate_by_yr: Dict[int, float] = {}

    for idx, ys in enumerate(year_specs):
        cal_yr = ys.cal_year
        tot_start = 0.0
        tot_mand_annual = 0.0
        tot_max_end = 0.0
        for s in expiring_trad_specs:
            sb = sim_bals[s.account_id]
            gb = max(0.0, sb * (1.0 + ys.r_ret))
            ben_by = profile.beneficiary_birth_year_for(s.owner, s.beneficiary_birth_year)
            div = calculate_beneficiary_rmd_divisor(
                rule=s.rule,
                tax_year=cal_yr,
                beneficiary_birth_year=ben_by,
                death_year=s.death_year,
                final_year=s.final_year,
                recalc_spouse=s.recalc_spouse,
                initial_divisor_override=s.initial_divisor_override,
            )
            is_final = bool(s.final_year is not None and cal_yr >= s.final_year)
            if gb <= 1e-9 or div is None:
                mand = 0.0
            elif is_final or div <= 1.0 + 1e-9:
                mand = gb
            else:
                ytd_b_off = (
                    (s.ytd_rmd_withdrawn + s.eligible_ytd_qcd_distributed)
                    if idx == 0
                    else 0.0
                )
                rmd_base = float(init_rmd_bases.get(s.account_id, sb + ytd_b_off)) if idx == 0 else sb
                mand = min(gb, max(0.0, (max(0.0, rmd_base) / div) - ytd_b_off))
                tot_mand_annual += mand
            end_b = 0.0 if is_final else max(0.0, gb - mand)
            sim_bals[s.account_id] = end_b
            tot_start += sb
            tot_max_end += end_b

        max_end_by_yr[cal_yr] = tot_max_end
        eff_mand_rate_by_yr[cal_yr] = (
            min(1.0, tot_mand_annual / tot_start) if tot_start > 1e-6 else 0.0
        )
    return max_end_by_yr, eff_mand_rate_by_yr


def _build_gross_ord_targets_for_year(
    ys: WindowYearSpec,
    profile: TaxPlanningProfile,
) -> List[float]:
    """
    Computes statutory gross ordinary income targets (ACA §36B FPL cliffs, Federal ordinary
    bracket ceilings, and 2-year Medicare IRMAA lookback cliffs) for candidate Beneficiary draws.
    """
    fs = normalize_filing_status(ys.filing_status)
    std_ded = STANDARD_DEDUCTION[fs] + AGE_65_ADD_ON[fs] * ys.num_seniors
    active_st, _ = resolve_active_state_for_year(
        profile.state, profile.future_state, profile.future_state_year, ys.cal_year
    )
    targets: List[float] = []

    # 1. ACA §36B FPL breakpoints (pre-65 years with active ACA marketplace coverage)
    num_aca = max(0, ys.household_size - ys.num_seniors)
    if num_aca > 0 and ys.market_premium > 0.0 and fs != FILING_STATUS_MARRIED_SEP:
        fpl_100 = calculate_fpl(ys.household_size, active_st)
        med_ratio = (
            MEDICAID_FPL_NON_EXPANSION
            if active_st in MEDICAID_NON_EXPANSION_STATES
            else MEDICAID_FPL_EXPANSION
        )
        for mult in (med_ratio + 0.02, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00):
            t_aca = max(0.0, fpl_100 * mult - 50.0 - ys.ss_income)
            targets.append(t_aca)

    # 2. Federal ordinary income bracket ceilings (10%, 12%, 22%, 24%, 32%) — CPI-indexed in 2026 real dollars
    for rate, limit in FEDERAL_INCOME_BRACKETS[fs]:
        if rate > 0.33 or limit == float("inf"):
            continue
        t_brk = max(0.0, std_ded + limit - 50.0 - 0.85 * ys.ss_income)
        targets.append(t_brk)

    # 2b. Active progressive state bracket knees (>= 1.5% marginal jump)
    stat_a = ys.stat_age if ys.stat_age is not None else ys.age
    max_oa = max(
        int(stat_a),
        int(ys.spouse_age) if (fs == FILING_STATUS_MARRIED_JOINT and ys.spouse_age is not None) else int(stat_a),
        SENIOR_AGE if ys.num_seniors > 0 else 0,
    )
    if (
        profile.flat_state_tax_rate_override is None
        and active_st not in NO_INCOME_TAX_STATES
        and active_st not in ("US", "WA")
        and not is_state_retirement_income_exempt(active_st, max_oa)
    ):
        st_rule = STATE_TAX_RULES.get(active_st)
        st_ded = st_rule.deduction_for(fs, ys.num_seniors) if st_rule is not None else 0.0
        for st_lim in get_state_bracket_knees(active_st, fs, min_rate_jump=0.015):
            targets.append(max(0.0, st_ded + st_lim - 50.0 - 0.85 * ys.ss_income))

    # 3. 2-year Medicare IRMAA lookback ceilings (when age + 2 has >= 1 senior)
    if ys.lookback_seniors_t2 > 0:
        lb_fs = normalize_filing_status(ys.lookback_fs_t2)
        for idx_t, tier_lim in enumerate(IRMAA_TIERS.get(lb_fs, ())):
            if idx_t >= 3 or float(tier_lim) == float("inf"):
                continue
            targets.append(max(0.0, float(tier_lim) - 50.0 - 0.85 * ys.ss_income))

    # Deduplicate close targets (within $1,500) to keep action count compact
    sorted_t = sorted(set(round(t, 0) for t in targets if t > 0.0))
    pruned: List[float] = []
    for val in sorted_t:
        if not pruned or (val - pruned[-1]) >= 1_500.0:
            pruned.append(val)
    return pruned


def compute_beneficiary_4d_grid_bounds(
    *,
    year_specs: Sequence[WindowYearSpec],
    expiring_trad_specs: Sequence[BeneficiaryAccountSpec],
    init_trad_bal: float,
    init_roth_bal: float,
    init_cash_bal: float,
    init_ben_balances: Dict[int, float],
    grid_t_3d_max: Optional[float] = None,
    grid_r_3d_max: Optional[float] = None,
    grid_c_3d_max: Optional[float] = None,
    quantize: bool = False,
) -> Tuple[float, float, float, float]:
    """
    Computes `(max_t_4d, max_r_4d, max_c_4d, max_b_4d)` for the bounded 4D Beneficiary window.
    When `quantize=True`, rounds `max_t_4d`, `max_r_4d`, `max_c_4d` upward to `$250,000` quanta
    (clamped to any 3D continuation ceilings) and `max_b_4d` upward to `$25,000` quanta so minor
    register cash/card edits reuse cached 4D value surfaces identically.
    """
    horizon = len(year_specs)
    init_b_tot = sum(
        max(0.0, float(init_ben_balances.get(s.account_id, 0.0))) for s in expiring_trad_specs
    )
    max_r_win = max(0.0, max(float(ys.r_ret) for ys in year_specs)) if year_specs else 0.0
    comp_h = (1.0 + max(0.04, max_r_win)) ** horizon
    max_work_trad_in = sum(
        max(0.0, float(ys.auto_trad_contrib))
        for ys in year_specs
        if ys.is_working and ys.earned_income > 0.0
    )
    max_work_roth_in = sum(
        max(0.0, float(ys.auto_roth_hsa_contrib))
        for ys in year_specs
        if ys.is_working and ys.earned_income > 0.0
    )

    sim_c = max(0.0, float(init_cash_bal))
    peak_c = max(sim_c, max(0.0, float(init_cash_bal)) + init_b_tot)
    for ys in year_specs:
        r_pos = max(0.0, float(ys.r_ret))
        net_g = (
            ys.earned_income
            + ys.pension_income
            + ys.ss_income
            + ys.supplemental_income
            + ys.nontaxable_inflow
            + ys.ben_roth_mandatory_payout
            - ys.target_spend
        )
        sim_c = max(0.0, sim_c * (1.0 + r_pos) + net_g)
        peak_c = max(peak_c, sim_c + init_b_tot * comp_h)

    max_b_4d = max(25_000.0, init_b_tot * comp_h * 1.15)
    max_t_4d = max(50_000.0, (max(0.0, float(init_trad_bal)) + max_work_trad_in) * comp_h * 1.15)
    if grid_t_3d_max is not None:
        max_t_4d = min(max(max_t_4d, max(0.0, float(init_trad_bal)) * 1.25), float(grid_t_3d_max))
    max_r_4d = max(
        50_000.0,
        (max(0.0, float(init_roth_bal)) + max(0.0, float(init_trad_bal)) + max_work_roth_in)
        * comp_h
        * 1.15,
    )
    if grid_r_3d_max is not None:
        max_r_4d = min(
            max(
                max_r_4d,
                (max(0.0, float(init_roth_bal)) + max(0.0, float(init_trad_bal))) * 1.25,
            ),
            float(grid_r_3d_max),
        )
    max_c_4d = max(150_000.0, peak_c * 1.18)
    if grid_c_3d_max is not None:
        max_c_4d = min(
            max(max_c_4d, (max(0.0, float(init_cash_bal)) + init_b_tot) * 1.20),
            float(grid_c_3d_max),
        )

    if quantize:
        max_t_4d = quantize_dp_ceiling(max_t_4d, DP_ENVELOPE_QUANTUM)
        if grid_t_3d_max is not None:
            max_t_4d = min(max_t_4d, float(grid_t_3d_max))
        max_r_4d = quantize_dp_ceiling(max_r_4d, DP_ENVELOPE_QUANTUM)
        if grid_r_3d_max is not None:
            max_r_4d = min(max_r_4d, float(grid_r_3d_max))
        max_c_4d = quantize_dp_ceiling(max_c_4d, DP_ENVELOPE_QUANTUM)
        if grid_c_3d_max is not None:
            max_c_4d = min(max_c_4d, float(grid_c_3d_max))
        max_b_4d = quantize_dp_ceiling(max_b_4d, 25_000.0)

    return float(max_t_4d), float(max_r_4d), float(max_c_4d), float(max_b_4d)


def solve_beneficiary_window_4d(
    *,
    year_specs: Sequence[WindowYearSpec],
    profile: TaxPlanningProfile,
    expiring_trad_specs: Sequence[BeneficiaryAccountSpec],
    init_trad_bal: float,
    init_roth_bal: float,
    init_cash_bal: float,
    init_ben_balances: Dict[int, float],
    init_rmd_bases: Dict[int, float],
    v_3d_post: Optional[np.ndarray],
    grid_t_3d: Optional[np.ndarray],
    grid_r_3d: Optional[np.ndarray],
    grid_c_3d: Optional[np.ndarray],
    legacy_tax_rate: float = DEFAULT_LEGACY_TAX_RATE,
    roth_heir_factor: Optional[float] = None,
    optimization_goal: Optional[str] = None,
    taxable_basis_pct: float = 65.0,
    n_t: int = 11,
    n_r: int = 9,
    n_c: int = 12,
    n_b: int = 21,
    max_t_override: Optional[float] = None,
    max_r_override: Optional[float] = None,
    max_c_override: Optional[float] = None,
    max_b_override: Optional[float] = None,
    initial_roth_contrib_basis: Optional[float] = None,
    net_spend_by_year: Optional[Dict[int, float]] = None,
    retiree_eff_tax_rate: float = 0.0,
    cancel_check: Optional[Callable[[], None]] = None,
    emit_progress: bool = False,
) -> BeneficiaryWindow4DResult:
    """
    Runs vectorized 4D backward induction over `(PersonalTrad, Roth, Taxable, BenTrad)` across
    `year_specs` (at most ~10-11 years), anchoring `V_4d[post_ben_year]` onto `v_3d_post`
    (or terminal after-tax wealth when `v_3d_post` is None).
    """
    if not year_specs:
        raise ValueError("year_specs must be non-empty for solve_beneficiary_window_4d.")

    if optimization_goal is not None:
        eff_goal_4d, dp_trad_tax_rate, resolved_roth_factor = resolve_dp_terminal_valuation(
            float(year_specs[-1].r_ret),
            legacy_tax_rate,
            optimization_goal=optimization_goal,
            retiree_eff_tax_rate=retiree_eff_tax_rate,
        )
        dp_roth_factor = (
            require_finite_float(roth_heir_factor, "roth_heir_factor", min_value=0.0)
            if roth_heir_factor is not None
            else resolved_roth_factor
        )
    else:
        eff_goal_4d = profile.optimization_goal
        dp_trad_tax_rate = float(legacy_tax_rate)
        dp_roth_factor = (
            require_finite_float(roth_heir_factor, "roth_heir_factor", min_value=0.0)
            if roth_heir_factor is not None
            else 1.0
        )
    is_self_4d = eff_goal_4d == OPTIMIZATION_GOAL_SELF

    horizon = len(year_specs)
    start_year = int(year_specs[0].cal_year)
    max_ben_final_year = int(year_specs[-1].cal_year)
    post_ben_year = max_ben_final_year + 1

    raw_max_t, raw_max_r, raw_max_c, raw_max_b = compute_beneficiary_4d_grid_bounds(
        year_specs=year_specs,
        expiring_trad_specs=expiring_trad_specs,
        init_trad_bal=init_trad_bal,
        init_roth_bal=init_roth_bal,
        init_cash_bal=init_cash_bal,
        init_ben_balances=init_ben_balances,
        grid_t_3d_max=(float(grid_t_3d[-1]) if grid_t_3d is not None else None),
        grid_r_3d_max=(float(grid_r_3d[-1]) if grid_r_3d is not None else None),
        grid_c_3d_max=(float(grid_c_3d[-1]) if grid_c_3d is not None else None),
        quantize=False,
    )
    max_t_4d = float(max_t_override) if max_t_override is not None else raw_max_t
    max_r_4d = float(max_r_override) if max_r_override is not None else raw_max_r
    max_c_4d = float(max_c_override) if max_c_override is not None else raw_max_c
    max_b_4d = float(max_b_override) if max_b_override is not None else raw_max_b

    grid_t = np.linspace(0.0, max_t_4d, n_t, dtype=np.float64)
    grid_r = np.linspace(0.0, max_r_4d, n_r, dtype=np.float64)
    grid_c = np.linspace(0.0, max_c_4d, n_c, dtype=np.float64)
    grid_b = np.linspace(0.0, max_b_4d, n_b, dtype=np.float64)

    step_t = float(grid_t[1] - grid_t[0])
    step_r = float(grid_r[1] - grid_r[0])
    step_c = float(grid_c[1] - grid_c[0])
    step_b = float(grid_b[1] - grid_b[0])

    # Build 3D terminal continuation surface V_post_3d(T, R, C) on our 4D's (T, R, C) axes
    has_post_3d_surface = (
        v_3d_post is not None
        and grid_t_3d is not None
        and grid_r_3d is not None
        and grid_c_3d is not None
    )
    T3, R3, C3 = np.meshgrid(grid_t, grid_r, grid_c, indexing="ij")
    if has_post_3d_surface:
        assert (
            v_3d_post is not None
            and grid_t_3d is not None
            and grid_r_3d is not None
            and grid_c_3d is not None
        )
        v_post_3d = np.empty((n_t, n_r, n_c), dtype=np.float64)
        for it in range(n_t):
            for ir in range(n_r):
                for ic in range(n_c):
                    v_post_3d[it, ir, ic] = trilinear_interpolate_3d(
                        grid_trad=grid_t_3d,
                        grid_roth=grid_r_3d,
                        grid_cash=grid_c_3d,
                        values_3d=v_3d_post,
                        q_trad=float(grid_t[it]),
                        q_roth=float(grid_r[ir]),
                        q_cash=float(grid_c[ic]),
                    )
    else:
        v_post_3d = np.asarray(
            terminal_after_tax_value(
                T3,
                R3,
                C3,
                dp_trad_tax_rate,
                dp_roth_factor,
                is_mfj=profile.is_mfj,
                progressive_heir_tax=(not is_self_4d),
                include_estate_tax=(False if is_self_4d else None),
            ),
            dtype=np.float64,
        )

    # Precompute 3D post-surface uniform-step parameters for fast vectorized lookup at k == horizon - 1
    max_end_by_yr, eff_mand_rate_by_yr = _project_edf_account_bounds(
        expiring_trad_specs=expiring_trad_specs,
        init_ben_balances=init_ben_balances,
        year_specs=year_specs,
        profile=profile,
        init_rmd_bases=init_rmd_bases,
    )

    T4, R4, C4, B4 = np.meshgrid(grid_t, grid_r, grid_c, grid_b, indexing="ij")
    base_basis_ratio_4d = max(0.0, float(taxable_basis_pct) / 100.0)
    use_sleeve_loc_4d = profile.uses_sleeve_asset_location
    r_tax_4d_map: Dict[int, float] = {}
    y_int_4d_map: Dict[int, float] = {}
    y_div_4d_map: Dict[int, float] = {}
    rep_c_4d = max(1.0, 0.5 * max_c_4d)
    for ys_b in year_specs:
        cy_b = int(ys_b.cal_year)
        rk_b = float(ys_b.r_ret)
        if use_sleeve_loc_4d:
            rep_l4 = allocate_household_sleeves_across_buckets(
                trad_bal=0.5 * max_t_4d, roth_bal=0.5 * max_r_4d, taxable_bal=rep_c_4d,
                r_portfolio=rk_b, w_stock=profile.w_stock, w_bond=profile.w_bond, w_cash=profile.w_cash,
                r_bond=profile.r_bond, r_cash=profile.r_cash,
                y_bond=profile.y_bond if profile.y_bond is not None else 0.0,
                y_cash=profile.y_cash if profile.y_cash is not None else 0.0,
                y_stock_div=profile.y_stock_div, mode=profile.asset_location_mode,
            )
            r_tax_4d_map[cy_b] = float(rep_l4.r_taxable_eff)
            y_int_4d_map[cy_b] = (
                max(0.0, float(rep_l4.taxable_ordinary_interest) / rep_c_4d)
                if (profile.y_bond is not None or profile.y_cash is not None)
                else profile.effective_taxable_interest_yield_rate(rk_b)
            )
            y_div_4d_map[cy_b] = max(0.0, float(rep_l4.taxable_qualified_dividends) / rep_c_4d)
        else:
            r_tax_4d_map[cy_b] = rk_b
            y_int_4d_map[cy_b] = profile.effective_taxable_interest_yield_rate(rk_b)
            y_div_4d_map[cy_b] = 0.0
    basis_ratio_by_yr_4d = build_stage1_basis_ratio_schedule(
        start_index=start_year, end_index=post_ben_year, initial_basis_ratio=base_basis_ratio_4d,
        real_return=r_tax_4d_map, inflation_rate=profile.inflation_rate,
        y_int_eff=y_int_4d_map, y_div_eff=y_div_4d_map,
    )

    v_4d_tables: Dict[int, np.ndarray] = {}
    policy_ben_vol_tables: Dict[int, np.ndarray] = {}
    policy_conv_tables: Dict[int, np.ndarray] = {}

    v_next_4d: Optional[np.ndarray] = None
    eff_leg_net = max(0.25, 1.0 - max(0.0, min(0.75, float(dp_trad_tax_rate))))
    ceil_b_slope = (
        (1.0 - float(dp_trad_tax_rate))
        if is_self_4d
        else (1.0 - float(progressive_heir_marginal_tax_rate(max_t_4d, dp_trad_tax_rate)))
    )
    eff_net_spend_by_yr: Dict[int, float] = {}
    for ys_n in year_specs:
        eff_net_spend_by_yr[int(ys_n.cal_year)] = max(
            0.0,
            float(ys_n.target_spend)
            - (
                float(ys_n.earned_income)
                + float(ys_n.pension_income)
                + float(ys_n.ss_income)
                + float(ys_n.supplemental_income)
                + float(ys_n.nontaxable_inflow)
                + float(ys_n.ben_roth_mandatory_payout)
                + float(ys_n.stretch_ben_trad_rmd)
            ),
        )
    if net_spend_by_year:
        for yr_k, val_k in net_spend_by_year.items():
            eff_net_spend_by_yr[int(yr_k)] = max(0.0, float(val_k))
    else:
        tail_net = eff_net_spend_by_yr.get(max_ben_final_year, 0.0)
        for extra_y in range(1, 5):
            eff_net_spend_by_yr.setdefault(max_ben_final_year + extra_y, tail_net)

    should_emit_progress = bool(emit_progress or is_dp_progress_enabled())
    for step_idx, k in enumerate(range(horizon - 1, -1, -1), start=1):
        if cancel_check is not None:
            cancel_check()
        check_progress_cancelled()
        if should_emit_progress:
            update_progress(
                f"Refining inherited IRA withdrawal window ({year_specs[k].cal_year})…",
                current=step_idx,
                total=max(1, horizon),
                phase="tax_projection",
            )
        ys = year_specs[k]
        cal_yr = ys.cal_year
        yrs_rem = horizon - k
        r_k = float(ys.r_ret)
        fs_k = normalize_filing_status(ys.filing_status)
        is_mfj_k = fs_k == FILING_STATUS_MARRIED_JOINT
        stat_age_k = ys.stat_age if ys.stat_age is not None else ys.age
        sp_diff_k = (ys.spouse_age - ys.age) if (is_mfj_k and ys.spouse_age is not None) else 0
        yr_sched_a_4d = profile.schedule_a_for_year(cal_yr)
        nontax_add_4d = ys.nontaxable_inflow + ys.ben_roth_mandatory_payout

        if use_sleeve_loc_4d:
            loc_4d = allocate_household_sleeves_across_buckets(
                trad_bal=T4,
                roth_bal=R4,
                taxable_bal=C4,
                r_portfolio=r_k,
                w_stock=profile.w_stock,
                w_bond=profile.w_bond,
                w_cash=profile.w_cash,
                r_bond=profile.r_bond,
                r_cash=profile.r_cash,
                y_bond=profile.y_bond if profile.y_bond is not None else 0.0,
                y_cash=profile.y_cash if profile.y_cash is not None else 0.0,
                y_stock_div=profile.y_stock_div,
                mode=profile.asset_location_mode,
            )
            t_grown = np.maximum(0.0, loc_4d.trad_grown)
            r_grown = np.maximum(0.0, loc_4d.roth_grown)
            c_grown = np.maximum(0.0, loc_4d.taxable_grown) + nontax_add_4d
            if profile.y_bond is not None or profile.y_cash is not None:
                tax_int = np.maximum(0.0, loc_4d.taxable_ordinary_interest)
            else:
                y_rate_4d = profile.effective_taxable_interest_yield_rate(r_k)
                tax_int = np.maximum(0.0, C4 * y_rate_4d) if y_rate_4d > 0.0 else np.zeros_like(C4)
            qual_div_4d: np.ndarray | float = np.maximum(0.0, loc_4d.taxable_qualified_dividends)
        else:
            t_grown = np.maximum(0.0, T4 * (1.0 + r_k))
            r_grown = np.maximum(0.0, R4 * (1.0 + r_k))
            y_rate_4d = profile.effective_taxable_interest_yield_rate(r_k)
            tax_int = np.maximum(0.0, C4 * y_rate_4d) if y_rate_4d > 0.0 else np.zeros_like(C4)
            c_grown = np.maximum(0.0, C4 * (1.0 + r_k)) + nontax_add_4d
            qual_div_4d = 0.0
        c_basis_4d = C4 * basis_ratio_by_yr_4d[cal_yr] + tax_int + qual_div_4d + nontax_add_4d
        gf_4d = np.where(
            c_grown > 1e-9,
            np.clip(1.0 - c_basis_4d / np.maximum(c_grown, 1e-9), 0.0, 1.0),
            0.0,
        )
        b_grown = np.maximum(0.0, B4 * (1.0 + r_k))

        max_pen_age_4d = (
            max(int(stat_age_k), int(ys.spouse_age))
            if (is_mfj_k and ys.spouse_age is not None and ys.partner_active is not False)
            else int(stat_age_k)
        )
        b_5yr_4d = 0.0
        if ys.allow_roth_conversion and max_pen_age_4d < ROTH_PENALTY_FREE_AGE:
            hor_4d = min(5, ROTH_PENALTY_FREE_AGE - max_pen_age_4d) - 1
            for off_4d in range(1, max(0, hor_4d) + 1):
                b_5yr_4d += eff_net_spend_by_yr.get(cal_yr + off_4d, 0.0)

        # Personal IRC §408(d)(8) QCD & SECURE 2.0 RMD approximation on T4 via canonical helper (`DRY-01`)
        yng_sh_4d = (
            max(0.0, min(1.0, float(profile.younger_spouse_trad_share)))
            if profile.is_mfj
            else 0.0
        )
        T1_4d = T4 * (1.0 - yng_sh_4d) if profile.is_mfj else T4
        T2_4d = T4 * yng_sh_4d if profile.is_mfj else np.zeros_like(T4)
        t1_grown_4d = t_grown * (1.0 - yng_sh_4d) if profile.is_mfj else t_grown
        t2_grown_4d = t_grown * yng_sh_4d if profile.is_mfj else np.zeros_like(T4)

        (
            _actual_qcd_1_4d,
            _actual_qcd_2_4d,
            qcd_fallback_4d,
            forced_rmd_1_4d,
            forced_rmd_2_4d,
            t1_after_rmd_4d,
            t2_after_rmd_4d,
        ) = compute_personal_qcd_and_rmd_step(
            t_primary_grown=t1_grown_4d,
            t_younger_grown=t2_grown_4d,
            eff_start_prim=T1_4d,
            eff_start_yng=T2_4d,
            age=ys.age,
            spouse_age=ys.spouse_age,
            profile=profile,
            planned_qcd_primary=ys.planned_qcd_primary,
            planned_qcd_younger=ys.planned_qcd_younger,
            primary_qcd_ytd=ys.primary_qcd_ytd,
            younger_qcd_ytd=ys.younger_qcd_ytd,
            primary_rmd_ytd=ys.primary_rmd_ytd,
            younger_rmd_ytd=ys.younger_rmd_ytd,
            primary_emp_rmd_ytd=ys.primary_emp_rmd_ytd,
            younger_emp_rmd_ytd=ys.younger_emp_rmd_ytd,
            primary_roth_converted_ytd=ys.primary_roth_converted_ytd,
            younger_roth_converted_ytd=ys.younger_roth_converted_ytd,
            primary_sepp_ytd=ys.primary_sepp_ytd,
            younger_sepp_ytd=ys.younger_sepp_ytd,
            primary_rmd_exempt_bal=ys.primary_rmd_exempt_bal,
            younger_rmd_exempt_bal=ys.younger_rmd_exempt_bal,
            primary_rmd_base_override=ys.primary_rmd_base_override,
            younger_rmd_base_override=ys.younger_rmd_base_override,
            primary_emp_rmd_base_override=ys.primary_emp_rmd_base_override,
            younger_emp_rmd_base_override=ys.younger_emp_rmd_base_override,
            partner_active_override=ys.partner_active,
            survivor_is_p2_override=ys.survivor_is_p2,
        )
        personal_rmd = forced_rmd_1_4d + forced_rmd_2_4d
        t_after_rmd = t1_after_rmd_4d + t2_after_rmd_4d

        # Beneficiary mandatory floor + EDF cap
        max_end_k = max_end_by_yr[cal_yr]
        mand_rate_k = eff_mand_rate_by_yr[cal_yr]
        must_empty_all = max_end_k <= 1e-6
        if must_empty_all:
            mand_b = b_grown
        else:
            table1_floor = np.minimum(b_grown, B4 * mand_rate_k)
            edf_floor = np.maximum(0.0, b_grown - max_end_k)
            mand_b = np.minimum(b_grown, np.maximum(table1_floor, edf_floor))
        b_rem = np.maximum(0.0, b_grown - mand_b)

        # Working-year net take-home pay + grossed-up bracket floor (matches execute_pre_retirement_working_step)
        if ys.is_working and ys.earned_income > 0.0:
            gross_wages_k = ys.earned_income / 0.75
            wage_state_k = calculate_state_tax(
                ordinary_income=gross_wages_k,
                state_tax_rate=profile.state_tax_rate,
                state=profile.state,
                filing_status=fs_k,
                num_seniors=ys.num_seniors,
                age=stat_age_k,
                tax_year=cal_yr,
                inflation_rate=profile.inflation_rate,
                non_retirement_ordinary_income=gross_wages_k,
                local_tax_rate=profile.local_tax_rate,
                flat_state_tax_rate_override=profile.flat_state_tax_rate_override,
                future_state=profile.future_state,
                future_state_year=profile.future_state_year,
            )
            wage_fed_k, _ = calculate_federal_tax(
                ordinary_income=gross_wages_k,
                filing_status=fs_k,
                num_seniors=ys.num_seniors,
                tax_year=cal_yr,
                extend_senior_bonus=profile.extend_senior_bonus,
                inflation_rate=profile.inflation_rate,
                state_tax_paid=wage_state_k,
                schedule_a=yr_sched_a_4d,
                extend_salt_cap=profile.extend_salt_cap,
            )
            wage_tax_withheld_k = wage_fed_k + wage_state_k
            pre_tax_c_k = max(0.0, float(ys.auto_trad_contrib))
            roth_c_k = max(0.0, float(ys.auto_roth_hsa_contrib))
        else:
            gross_wages_k = 0.0
            wage_tax_withheld_k = 0.0
            pre_tax_c_k = 0.0
            roth_c_k = 0.0

        base_non_ben_ord = (
            gross_wages_k
            + ys.pension_income
            + ys.supplemental_income
            + personal_rmd
            + ys.stretch_ben_trad_rmd
            + max(0.0, float(ys.realized_ordinary_income_ytd))
            + tax_int
        )

        # Build candidate voluntary Beneficiary draw controls:
        # tuple of (mode, param, conv_target_ord_or_None)
        # mode == "frac": vol_b = b_rem * param
        # mode == "target_ord": vol_b = clip(param - (base_non_ben_ord - pre_tax_c_k + mand_b), 0, b_rem)
        cand_specs: List[Tuple[str, float, Optional[float]]] = []
        if must_empty_all:
            # Final year: 100% of remaining expiring Beneficiary Traditional is mandatory
            cand_specs.append(("frac", 0.0, None))
            if ys.allow_roth_conversion:
                for tgt_ord in _build_gross_ord_targets_for_year(ys, profile):
                    cand_specs.append(("frac", 0.0, tgt_ord))
        else:
            frac_set = sorted(
                set([0.0, round(1.0 / max(1, yrs_rem), 4), 0.25, 0.50, 0.75, 1.0])
            )
            for fr in frac_set:
                cand_specs.append(("frac", fr, None))
            ord_targets = _build_gross_ord_targets_for_year(ys, profile)
            for tgt_ord in ord_targets:
                cand_specs.append(("target_ord", tgt_ord, None))
            if ys.allow_roth_conversion:
                # Allow pairing defer (0% voluntary ben draw) or full burn with personal Roth
                # conversions across all statutory targets (ACA cliffs, Federal brackets, IRMAA)
                for tgt_ord in ord_targets:
                    cand_specs.append(("frac", 0.0, tgt_ord))
                    cand_specs.append(("frac", 1.0, tgt_ord))

        eff_r_trad_4d = loc_4d.r_trad_eff if use_sleeve_loc_4d else r_k
        raw_emp_ex_4d = max(
            0.0,
            float(ys.primary_rmd_exempt_bal) + float(ys.younger_rmd_exempt_bal),
        )
        best_val = np.full(T4.shape, -1e18, dtype=np.float64)
        best_ben_vol = np.zeros(T4.shape, dtype=np.float64)
        best_conv = np.zeros(T4.shape, dtype=np.float64)

        for mode, param, conv_ord_target in cand_specs:
            if mode == "frac":
                vol_b = b_rem * param
            else:
                vol_b = np.clip(param - (base_non_ben_ord + mand_b), 0.0, b_rem)

            next_b = np.maximum(0.0, b_rem - vol_b)
            # Enforce EDF intermediate/final deadline feasibility
            infeasible_edf = next_b > (max_end_k + 1.0)

            ben_draw = mand_b + vol_b
            # Guaranteed + Beneficiary cash available before spending drawdown (earned_income is net take-home pay)
            cash_in_base = (
                ys.earned_income
                + ys.pension_income
                + ys.supplemental_income
                + ys.ss_income
                + personal_rmd
                + ys.stretch_ben_trad_rmd
                + ben_draw
            )
            eff_living_spend_4d = ys.target_spend + qcd_fallback_4d
            cash_needed = np.maximum(0.0, eff_living_spend_4d - cash_in_base)
            excess_cash = np.maximum(0.0, cash_in_base - eff_living_spend_4d)

            # Spending drawdown waterfall: Taxable -> Roth -> Personal Trad
            w_c = np.minimum(c_grown, cash_needed)
            rem_need = cash_needed - w_c
            c_after_spend = c_grown - w_c
            ltcg = w_c * gf_4d + qual_div_4d

            w_r = np.minimum(r_grown, rem_need)
            rem_need = rem_need - w_r
            r_after_spend = r_grown - w_r

            w_t = np.minimum(t_after_rmd, rem_need)
            rem_need = rem_need - w_t
            t_after_spend = t_after_rmd - w_t

            # Intentional simplification (<1% impact): Stage-1 4D Beneficiary DP grid evaluates
            # pre-60 candidate transitions without per-node SEPP lock-in state and uses static
            # schedule spend, while Stage-2 forward replay enforces exact per-owner SEPP, caps,
            # and dynamic guardrails (`< 1%` suboptimality; `$0` statutory leak).
            # Optional personal Roth conversion (strictly from Personal Traditional, never Beneficiary
            # and never active workplace 401(k) balances restricted from in-service distribution)
            if conv_ord_target is not None and ys.allow_roth_conversion:
                conv_want = np.maximum(
                    0.0,
                    conv_ord_target - (base_non_ben_ord + ben_draw + w_t + qual_div_4d),
                )
                if ys.is_working and raw_emp_ex_4d > 0.0:
                    emp_restricted_grown_4d = np.minimum(
                        t_after_spend,
                        np.maximum(0.0, raw_emp_ex_4d * (1.0 + eff_r_trad_4d)),
                    )
                    conv_amt = np.minimum(
                        np.maximum(0.0, t_after_spend - emp_restricted_grown_4d),
                        conv_want,
                    )
                else:
                    conv_amt = np.minimum(t_after_spend, conv_want)
            else:
                conv_amt = np.zeros_like(T4)
            t_after_conv = t_after_spend - conv_amt

            gross_ord = base_non_ben_ord + ben_draw + w_t + conv_amt

            fric = evaluate_annual_friction_grid(
                age=stat_age_k,
                gross_ordinary_income=gross_ord,
                realized_ltcg=ltcg,
                taxable_interest=tax_int,
                state=profile.state,
                ss_income=ys.ss_income,
                filing_status=fs_k,
                household_size=ys.household_size,
                state_tax_rate=profile.state_tax_rate,
                market_premium=ys.market_premium,
                lookback_magi=None,
                avoid_medicaid=(profile.avoid_medicaid and ys.market_premium > 0.0),
                num_seniors=ys.num_seniors,
                enable_sepp=False,
                spouse_age_diff=sp_diff_k,
                tax_year=cal_yr,
                extend_senior_bonus=profile.extend_senior_bonus,
                w_primary_voluntary=w_t,
                w_younger_voluntary=0.0,
                c_primary=conv_amt,
                c_younger=0.0,
                inflation_rate=profile.inflation_rate,
                non_retirement_ordinary_income=gross_wages_k,
                local_tax_rate=profile.local_tax_rate,
                flat_state_tax_rate_override=profile.flat_state_tax_rate_override,
                future_state=profile.future_state,
                future_state_year=profile.future_state_year,
                schedule_a=yr_sched_a_4d,
                extend_salt_cap=profile.extend_salt_cap,
            )
            bill = np.maximum(0.0, fric["total_bill"] - wage_tax_withheld_k)

            # Settle bill from excess_cash -> Taxable (with secondary LTCG) -> Roth -> Personal Trad (grossed up)
            pay_buf = np.minimum(excess_cash, bill)
            unpaid_pre = bill - pay_buf
            pay_c = np.minimum(c_after_spend, unpaid_pre)
            mask_7a_4d = (unpaid_pre > 1e-2) & (c_after_spend > 1e-2) & (gf_4d > 1e-9)
            if np.any(mask_7a_4d):
                g_m = gross_ord[mask_7a_4d]
                l_m = ltcg[mask_7a_4d]
                gf_m = gf_4d[mask_7a_4d]
                rc_m = c_after_spend[mask_7a_4d]
                ec_m = excess_cash[mask_7a_4d]
                ti_m = np.broadcast_to(tax_int, mask_7a_4d.shape)[mask_7a_4d]
                wt_m = w_t[mask_7a_4d]
                cv_m = np.broadcast_to(conv_amt, mask_7a_4d.shape)[mask_7a_4d]
                dc_m = pay_c[mask_7a_4d].copy()
                b_m = bill[mask_7a_4d].copy()
                agi_m = fric["agi"][mask_7a_4d].copy()
                avoid_med_k = profile.avoid_medicaid and ys.market_premium > 0.0
                for _ in range(10):
                    f_m = evaluate_annual_friction_grid(
                        age=stat_age_k,
                        gross_ordinary_income=g_m,
                        realized_ltcg=l_m + dc_m * gf_m,
                        taxable_interest=ti_m,
                        state=profile.state,
                        ss_income=ys.ss_income,
                        filing_status=fs_k,
                        household_size=ys.household_size,
                        state_tax_rate=profile.state_tax_rate,
                        market_premium=ys.market_premium,
                        lookback_magi=None,
                        avoid_medicaid=avoid_med_k,
                        num_seniors=ys.num_seniors,
                        enable_sepp=False,
                        spouse_age_diff=sp_diff_k,
                        tax_year=cal_yr,
                        extend_senior_bonus=profile.extend_senior_bonus,
                        w_primary_voluntary=wt_m,
                        w_younger_voluntary=0.0,
                        c_primary=cv_m,
                        c_younger=0.0,
                        inflation_rate=profile.inflation_rate,
                        non_retirement_ordinary_income=gross_wages_k,
                        local_tax_rate=profile.local_tax_rate,
                        flat_state_tax_rate_override=profile.flat_state_tax_rate_override,
                        future_state=profile.future_state,
                        future_state_year=profile.future_state_year,
                        schedule_a=yr_sched_a_4d,
                        extend_salt_cap=profile.extend_salt_cap,
                    )
                    b_m = np.maximum(0.0, f_m["total_bill"] - wage_tax_withheld_k)
                    agi_m = f_m["agi"]
                    dc_next = np.minimum(rc_m, np.maximum(dc_m, np.maximum(0.0, b_m - ec_m)))
                    if float(np.max(np.abs(dc_next - dc_m))) <= 1e-2:
                        dc_m = dc_next
                        break
                    dc_m = dc_next
                bill = bill.copy()
                bill[mask_7a_4d] = b_m
                fric_agi = fric["agi"].copy()
                fric_agi[mask_7a_4d] = agi_m
                pay_c[mask_7a_4d] = dc_m
            else:
                fric_agi = fric["agi"]

            over_7a_4d = np.maximum(0.0, (excess_cash + pay_c) - bill)
            overshoot_c_4d = np.minimum(pay_c, over_7a_4d)
            paid_c_4d = pay_c - overshoot_c_4d
            pay_buf = np.minimum(excess_cash, np.maximum(0.0, bill - paid_c_4d))
            leftover_buf = excess_cash - pay_buf
            unpaid = np.maximum(0.0, bill - pay_buf - paid_c_4d)
            c_post = c_after_spend - paid_c_4d

            pay_r = np.minimum(r_after_spend, unpaid)
            unpaid = unpaid - pay_r
            r_post = r_after_spend - pay_r

            gross_t_pay = unpaid / eff_leg_net
            pay_t = np.minimum(t_after_conv, gross_t_pay)
            unpaid_final = np.maximum(0.0, gross_t_pay - pay_t) * eff_leg_net
            t_post = t_after_conv - pay_t

            # Working-year external retirement additions (whenever solvent) + Roth conversion credit
            if ys.is_working and ys.earned_income > 0.0:
                is_solvent = (rem_need <= 1e-9) & (unpaid_final <= 1e-9)
                next_t = t_post + np.where(is_solvent, pre_tax_c_k, 0.0)
                next_r = r_post + conv_amt + np.where(is_solvent, roth_c_k, 0.0)
                next_c = c_post + leftover_buf
            else:
                next_t = t_post
                next_r = r_post + conv_amt
                next_c = c_post + leftover_buf

            # Deduct 2-year Medicare IRMAA lookback PV + pre-60 5-year conversion recapture PV
            pv_drag_4d: Optional[np.ndarray] = None
            if ys.lookback_seniors_t2 > 0:
                irmaa_t2 = get_irmaa_tier_cost_vectorized(
                    fric_agi, ys.lookback_fs_t2, ys.lookback_seniors_t2
                )
                pv_drag_4d = irmaa_t2 / max(1e-6, ys.irmaa_disc_2)
            w_roth_4d = w_r + pay_r
            if (
                max_pen_age_4d < ROTH_PENALTY_FREE_AGE
                and k < 5
                and initial_roth_contrib_basis is not None
            ):
                u60_pen_4d = 0.10 * np.maximum(
                    0.0, w_roth_4d - max(0.0, float(initial_roth_contrib_basis))
                )
                pv_drag_4d = u60_pen_4d if pv_drag_4d is None else (pv_drag_4d + u60_pen_4d)
            if conv_ord_target is not None and ys.allow_roth_conversion and b_5yr_4d > 1e-6:
                if initial_roth_contrib_basis is not None:
                    init_rb_rem_4d = np.maximum(
                        0.0, max(0.0, float(initial_roth_contrib_basis)) - w_roth_4d
                    )
                    if k < 5:
                        avail_rb_4d = np.minimum(r_post, init_rb_rem_4d)
                    else:
                        avail_rb_4d = np.minimum(
                            r_post,
                            np.maximum(
                                init_rb_rem_4d,
                                r_post / ((1.0 + max(0.0, float(r_k))) ** 5),
                            ),
                        )
                else:
                    avail_rb_4d = np.maximum(0.0, r_post)
                recap_4d = 0.10 * np.minimum(
                    conv_amt, np.maximum(0.0, b_5yr_4d - (next_c + avail_rb_4d))
                )
                pv_drag_4d = recap_4d if pv_drag_4d is None else (pv_drag_4d + recap_4d)

            if pv_drag_4d is not None:
                take_ic = np.minimum(next_c, pv_drag_4d)
                rem_i = pv_drag_4d - take_ic
                eff_c = next_c - take_ic
                take_ir = np.minimum(next_r, rem_i)
                rem_i = rem_i - take_ir
                eff_r = next_r - take_ir
                gross_it = rem_i / eff_leg_net
                take_it = np.minimum(next_t, gross_it)
                eff_t = next_t - take_it
                irmaa_unfunded = np.maximum(0.0, gross_it - take_it) * eff_leg_net
            else:
                eff_t, eff_r, eff_c = next_t, next_r, next_c
                irmaa_unfunded = 0.0

            # Evaluate continuation value
            if k == horizon - 1 or v_next_4d is None:
                if has_post_3d_surface:
                    cand_val = (
                        vectorized_trilinear_interp_3d(
                            V=v_post_3d,
                            q_t=eff_t,
                            q_r=eff_r,
                            q_c=eff_c,
                            n_t=n_t,
                            n_r=n_r,
                            n_c=n_c,
                            max_t=max_t_4d,
                            max_r=max_r_4d,
                            max_c=max_c_4d,
                            step_t=step_t,
                            step_r=step_r,
                            step_c=step_c,
                        )
                        + next_b * ceil_b_slope
                    )
                else:
                    cand_val = np.asarray(
                        terminal_after_tax_value(
                            eff_t + next_b,
                            eff_r,
                            eff_c,
                            dp_trad_tax_rate,
                            dp_roth_factor,
                            is_mfj=profile.is_mfj,
                            progressive_heir_tax=(not is_self_4d),
                            include_estate_tax=(False if is_self_4d else None),
                        ),
                        dtype=np.float64,
                    )
            else:
                cand_val = vectorized_quadrilinear_interp_4d(
                    values_4d=v_next_4d,
                    q_t=eff_t,
                    q_r=eff_r,
                    q_c=eff_c,
                    q_b=next_b,
                    max_t=max_t_4d,
                    max_r=max_r_4d,
                    max_c=max_c_4d,
                    max_b=max_b_4d,
                    step_t=step_t,
                    step_r=step_r,
                    step_c=step_c,
                    step_b=step_b,
                )

            cand_val = cand_val - 2.0 * irmaa_unfunded
            insolvent = (rem_need > 1.0) | (unpaid_final > 1.0) | infeasible_edf
            cand_val = np.where(insolvent, -1e15, cand_val)

            better = cand_val > best_val
            best_val = np.where(better, cand_val, best_val)
            best_ben_vol = np.where(better, vol_b, best_ben_vol)
            best_conv = np.where(better, conv_amt, best_conv)

        v_4d_tables[cal_yr] = best_val
        policy_ben_vol_tables[cal_yr] = best_ben_vol
        policy_conv_tables[cal_yr] = best_conv
        v_next_4d = best_val

    return BeneficiaryWindow4DResult(
        start_year=start_year,
        max_ben_final_year=max_ben_final_year,
        post_ben_year=post_ben_year,
        grid_t=grid_t,
        grid_r=grid_r,
        grid_c=grid_c,
        grid_b=grid_b,
        v_4d_tables=v_4d_tables,
        v_post_3d=v_post_3d,
        policy_ben_vol_tables=policy_ben_vol_tables,
        policy_conv_tables=policy_conv_tables,
        max_end_ben_by_year=max_end_by_yr,
    )
