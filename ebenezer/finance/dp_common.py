"""
Shared Bellman dynamic programming state helpers and Flexible Spending Guardrails math
for multi-account decumulation optimization.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

from ebenezer.config import (
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    DEFAULT_OPTIMIZATION_GOAL,
    DecumulationKeys,
    InvalidInputError,
    OPTIMIZATION_GOAL_HEIRS,
    OPTIMIZATION_GOAL_ROTH_BEQUEST,
    OPTIMIZATION_GOAL_SELF,
    require_finite_float,
    require_int,
)
from ebenezer.finance.asset_location import (
    ASSET_LOCATION_MODE_TAX_EFFICIENT,
    compute_implied_equity_real_return,
)
from ebenezer.finance.decumulation_models import (
    RetirementSchedules,
    TaxPlanningProfile,
    normalize_optimization_goal,
    validate_guardrail_params,
)
from ebenezer.finance.state_tax_tables import resolve_active_state_for_year
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    MARGIN,
    RMD_FACTORS,
    ROTH_PENALTY_FREE_AGE,
    SENIOR_AGE,
    SINGLE_LIFE_EXPECTANCY,
    OwnerSeppSchedule,
    build_owner_sepp_schedules,
    calculate_beneficiary_rmd_divisor,
    calculate_fpl,
    calculate_senior_bonus,
    get_joint_life_rmd_factor,
    get_rmd_factor,
    get_rmd_start_age,
    get_single_life_expectancy,
    roth_inheritance_value_factor,
)

__all__ = [
    "DP_ENVELOPE_QUANTUM",
    "DP_PRECISION_HIGH",
    "DP_PRECISION_NOT_APPLICABLE",
    "DP_PRECISION_STANDARD",
    "DpPrecisionConfig",
    "FILING_STATUS_MARRIED_JOINT",
    "MARGIN",
    "RMD_FACTORS",
    "ROTH_BEQUEST_TRAD_PENALTY",
    "SENIOR_AGE",
    "SINGLE_LIFE_EXPECTANCY",
    "TightDpGridEnvelopes",
    "VALID_DP_PRECISION_TIERS",
    "build_deterministic_guardrail_swr_schedule",
    "build_stage1_basis_ratio_schedule",
    "calculate_senior_bonus",
    "compute_guardrail_target_spend",
    "compute_next_guardrail_swr",
    "compute_retiree_effective_tax_rate",
    "compute_tight_dp_grid_envelopes",
    "get_registered_dp_tensor_cache_providers",
    "get_rmd_factor",
    "get_rmd_start_age",
    "get_single_life_expectancy",
    "normalize_dp_precision",
    "normalize_spending_policy",
    "quantize_dp_ceiling",
    "register_dp_tensor_cache_providers",
    "resolve_dp_precision_config",
    "resolve_dp_terminal_valuation",
    "resolve_guardrail_year_spend",
]

ROTH_BEQUEST_TRAD_PENALTY: float = 0.99

DP_PRECISION_STANDARD: str = "standard"
DP_PRECISION_HIGH: str = "high"
DP_PRECISION_NOT_APPLICABLE: str = "not_applicable"
VALID_DP_PRECISION_TIERS: Tuple[str, ...] = (DP_PRECISION_STANDARD, DP_PRECISION_HIGH)
DP_ENVELOPE_QUANTUM: float = 250_000.0

_STAGE1_CACHE_PROVIDER: Optional[Callable[..., Tuple[Dict[str, Any], str]]] = None
_BEN4D_CACHE_PROVIDER: Optional[Callable[..., Tuple[Any, str]]] = None


def register_dp_tensor_cache_providers(
    stage1_provider: Optional[Callable[..., Tuple[Dict[str, Any], str]]],
    ben4d_provider: Optional[Callable[..., Tuple[Any, str]]],
) -> None:
    """Registers two-tier Stage-1 3D and 4D Beneficiary cache resolvers without cyclic imports."""
    global _STAGE1_CACHE_PROVIDER, _BEN4D_CACHE_PROVIDER
    _STAGE1_CACHE_PROVIDER = stage1_provider
    _BEN4D_CACHE_PROVIDER = ben4d_provider


def get_registered_dp_tensor_cache_providers() -> Tuple[
    Optional[Callable[..., Tuple[Dict[str, Any], str]]],
    Optional[Callable[..., Tuple[Any, str]]],
]:
    """Returns currently registered `(stage1_provider, ben4d_provider)` callables."""
    return _STAGE1_CACHE_PROVIDER, _BEN4D_CACHE_PROVIDER


def normalize_dp_precision(dp_precision: Optional[str], *, strict: bool = False) -> str:
    """
    Normalizes Bellman DP precision tier to `'standard'` or `'high'`.
    In non-strict mode, `None` or blank whitespace defaults to `'standard'`.
    """
    if dp_precision is None:
        if strict:
            raise InvalidInputError("dp_precision cannot be None when strict=True.")
        return DP_PRECISION_STANDARD
    if isinstance(dp_precision, bool) or not isinstance(dp_precision, str):
        raise InvalidInputError(
            f"dp_precision must be 'standard' or 'high'; got {dp_precision!r}."
        )
    cleaned = dp_precision.strip().lower()
    if not cleaned:
        if strict:
            raise InvalidInputError("dp_precision must be 'standard' or 'high'; got empty string.")
        return DP_PRECISION_STANDARD
    if cleaned in VALID_DP_PRECISION_TIERS:
        return cleaned
    raise InvalidInputError(
        f"Invalid dp_precision {dp_precision!r}; expected 'standard' or 'high'."
    )


def quantize_dp_ceiling(raw_bound: float, quantum: float = DP_ENVELOPE_QUANTUM) -> float:
    """Quantizes a non-negative grid ceiling upward to clean `$250,000` (or `quantum`) steps."""
    val = require_finite_float(raw_bound, "raw_bound", min_value=0.0)
    q_val = require_finite_float(quantum, "quantum", gt=0.0)
    return float(math.ceil(max(val, q_val) / q_val) * q_val)


@dataclass(frozen=True)
class DpPrecisionConfig:
    """Deterministic grid divisions, fine-Roth knee, Stage-2 corridor, and 4D dimensions for a DP tier."""

    tier: str
    trad_divisions: int
    roth_divisions: int
    short_bridge_roth_divisions: int
    short_bridge_min_step_roth: float
    cash_divisions: int
    min_step_conv: float
    min_step_noconv: float
    fine_roth_knee_cap: float
    fine_roth_trigger_step: float
    corridor_half_width: float
    corridor_step_size: float
    ben_4d_dims: Tuple[int, int, int, int]

    def min_step_for(self, do_conversions: bool) -> float:
        return self.min_step_conv if bool(do_conversions) else self.min_step_noconv

    def resolve_trad_step(self, cur_max_trad: float, *, do_conversions: bool) -> float:
        return float(
            max(
                cur_max_trad / float(self.trad_divisions),
                self.min_step_for(do_conversions),
                cur_max_trad / 100.0,
            )
        )

    def resolve_roth_step(
        self,
        cur_max_roth: float,
        *,
        do_conversions: bool,
        is_short_pre65_bridge: bool,
    ) -> float:
        base_step = (
            max(
                cur_max_roth / float(self.short_bridge_roth_divisions),
                self.short_bridge_min_step_roth,
            )
            if is_short_pre65_bridge
            else max(
                cur_max_roth / float(self.roth_divisions),
                self.min_step_for(do_conversions),
            )
        )
        return float(max(base_step, cur_max_roth / 100.0))

    def resolve_cash_step(self, cur_max_cash: float, *, do_conversions: bool) -> float:
        return float(
            max(
                cur_max_cash / float(self.cash_divisions),
                self.min_step_for(do_conversions),
                cur_max_cash / 50.0,
            )
        )

    def resolve_fine_roth_knee(
        self,
        *,
        cur_max_roth: float,
        cur_step_roth: float,
        cur_step_trad: float,
        has_aca_bridge: bool,
        has_meaningful_roth: bool,
    ) -> Tuple[float, float]:
        if not has_aca_bridge or cur_step_roth <= self.fine_roth_trigger_step:
            return 0.0, 0.0
        knee = float(min(cur_max_roth, self.fine_roth_knee_cap))
        if knee <= 0.0:
            return 0.0, 0.0
        if self.tier == DP_PRECISION_HIGH:
            return knee, 5_000.0
        fine_step = 10_000.0 if has_meaningful_roth else max(25_000.0, cur_step_trad / 3.0)
        return knee, float(fine_step)


_STANDARD_PRECISION_CONFIG = DpPrecisionConfig(
    tier=DP_PRECISION_STANDARD,
    trad_divisions=25,
    roth_divisions=25,
    short_bridge_roth_divisions=65,
    short_bridge_min_step_roth=15_000.0,
    cash_divisions=15,
    min_step_conv=25_000.0,
    min_step_noconv=10_000.0,
    fine_roth_knee_cap=150_000.0,
    fine_roth_trigger_step=25_000.0,
    corridor_half_width=35_000.0,
    corridor_step_size=1_000.0,
    ben_4d_dims=(11, 9, 12, 21),
)

_HIGH_PRECISION_CONFIG = DpPrecisionConfig(
    tier=DP_PRECISION_HIGH,
    trad_divisions=42,
    roth_divisions=42,
    short_bridge_roth_divisions=80,
    short_bridge_min_step_roth=10_000.0,
    cash_divisions=25,
    min_step_conv=10_000.0,
    min_step_noconv=5_000.0,
    fine_roth_knee_cap=200_000.0,
    fine_roth_trigger_step=5_000.0,
    corridor_half_width=50_000.0,
    corridor_step_size=250.0,
    ben_4d_dims=(17, 15, 18, 31),
)


def resolve_dp_precision_config(dp_precision: Optional[str] = DP_PRECISION_STANDARD) -> DpPrecisionConfig:
    """Returns the canonical `DpPrecisionConfig` for `'standard'` or `'high'`."""
    norm_tier = normalize_dp_precision(dp_precision, strict=False)
    return _HIGH_PRECISION_CONFIG if norm_tier == DP_PRECISION_HIGH else _STANDARD_PRECISION_CONFIG


@dataclass(frozen=True)
class TightDpGridEnvelopes:
    """Quantized `$250,000` physical per-account 3D grid ceilings and ACA bridge flags."""

    max_trad: float
    max_roth: float
    max_cash: float
    wealth_bound: float
    peak_trad_unconv: float
    peak_roth_reachable: float
    peak_cash_reachable: float
    has_aca_bridge: bool
    is_short_pre65_bridge: bool


def compute_tight_dp_grid_envelopes(
    *,
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    retirement_age: int,
    final_age: int,
    current_year: int,
    real_return: Union[float, Mapping[int, float]],
    profile: TaxPlanningProfile,
    schedules: RetirementSchedules,
    do_conversions: bool,
    spending_policy: str = DecumulationKeys.SPENDING_POLICY_FIXED,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
    initial_ben_balances: Optional[Mapping[int, float]] = None,
    initial_ben_rmd_bases: Optional[Mapping[int, float]] = None,
    initial_primary_sepp: Optional[OwnerSeppSchedule] = None,
    initial_spouse_sepp: Optional[OwnerSeppSchedule] = None,
    initial_primary_rmd_base: Optional[float] = None,
    initial_younger_rmd_base: Optional[float] = None,
    initial_primary_rmd_ytd: float = 0.0,
    initial_younger_rmd_ytd: float = 0.0,
    initial_primary_qcd_ytd: float = 0.0,
    initial_younger_qcd_ytd: float = 0.0,
    initial_primary_sepp_ytd: float = 0.0,
    initial_younger_sepp_ytd: float = 0.0,
) -> TightDpGridEnvelopes:
    """
    Computes tight `$250,000`-quantized per-account reachable upper bounds `(max_trad, max_roth, max_cash)`
    across `[retirement_age, final_age)` so Stage-1 3D nodes concentrate inside physically reachable
    balance regions rather than sharing a single bloated outer `wealth_bound`.
    """
    t_init = max(0.0, float(trad_bal))
    r_init = max(0.0, float(roth_bal))
    c_init = max(0.0, float(cash_bal))
    ret_age = require_int(retirement_age, "retirement_age")
    fin_age = require_int(final_age, "final_age")
    cur_yr = require_int(current_year, "current_year")
    if ret_age >= fin_age:
        raise InvalidInputError(
            f"retirement_age ({ret_age}) must be strictly less than final_age ({fin_age})."
        )

    if isinstance(real_return, Mapping):
        return_map: Optional[Dict[int, float]] = {int(k): float(v) for k, v in real_return.items()}
        scalar_r = float(return_map.get(ret_age, 0.0))
    else:
        return_map = None
        scalar_r = float(real_return)
    r_pos_default = max(0.0, scalar_r)

    is_mfj = profile.filing_status == FILING_STATUS_MARRIED_JOINT
    eff_spouse_age_diff = int(profile.spouse_age_diff) if is_mfj else 0
    eff_yng_share = max(0.0, min(1.0, float(profile.younger_spouse_trad_share))) if is_mfj else 0.0

    init_yng_trad = (t_init * eff_yng_share) if is_mfj else 0.0
    init_prim_trad = max(0.0, t_init - init_yng_trad)

    ben_bal_map: Dict[int, float] = {}
    if profile.beneficiary_specs:
        if initial_ben_balances is not None:
            raw_ben_map = dict(initial_ben_balances)
            for spec in profile.beneficiary_specs:
                ben_bal_map[spec.account_id] = max(0.0, float(raw_ben_map.get(spec.account_id, 0.0)))
        else:
            for spec in profile.beneficiary_specs:
                ben_bal_map[spec.account_id] = max(0.0, float(spec.prior_year_end_bal))
    ben_rmd_base_map: Dict[int, float] = (
        {int(k): max(0.0, float(v)) for k, v in initial_ben_rmd_bases.items()}
        if initial_ben_rmd_bases is not None
        else {s.account_id: max(0.0, float(s.prior_year_end_bal)) for s in profile.beneficiary_specs}
    )
    init_ben_total = sum(ben_bal_map.values())

    init_total_bal = t_init + r_init + c_init + init_ben_total
    norm_policy = normalize_spending_policy(spending_policy)
    use_dynamic_guardrails = bool(
        norm_policy == DecumulationKeys.SPENDING_POLICY_DYNAMIC
        and float(swr_adjustment) > 0.0
        and init_total_bal > 0.0
    )
    val_floor = max(0.0, float(withdrawal_floor))
    withdrawal_floor_dollars = (
        schedules.base_spend * (val_floor / 100.0)
        if (use_dynamic_guardrails and val_floor > 0.0)
        else 0.0
    )

    if profile.enable_sepp:
        built_prim_sepp, built_sp_sepp = build_owner_sepp_schedules(
            trad_primary_bal=init_prim_trad + max(0.0, float(initial_primary_sepp_ytd)),
            primary_age=ret_age,
            trad_younger_bal=init_yng_trad + max(0.0, float(initial_younger_sepp_ytd)),
            spouse_age=profile.spouse_age_at(ret_age),
            enable_sepp=True,
        )
        prim_sepp = initial_primary_sepp if initial_primary_sepp is not None else built_prim_sepp
        sp_sepp = initial_spouse_sepp if initial_spouse_sepp is not None else built_sp_sepp
    else:
        prim_sepp, sp_sepp = None, None

    # 1) Un-converted Traditional trajectory (reduced strictly by mandatory SECURE 2.0 RMDs)
    sim_t_prim_unconv = init_prim_trad
    sim_t_yng_unconv = init_yng_trad
    peak_trad_unconv = t_init

    # 2) Full-conversion Roth & total household wealth trajectory
    sim_t_prim_for_roth = init_prim_trad
    sim_t_yng_for_roth = init_yng_trad
    sim_r_unconv = r_init
    sim_r_conv_max = r_init
    prim_merged_to_roth = False
    yng_merged_to_roth = False
    sim_w = init_total_bal
    peak_w = sim_w
    peak_r = r_init

    # 3) Reachable Taxable / Cash trajectory (covering both immediate and deferred Beneficiary draws,
    # plus IRC §1014 step-up Taxable preservation under `optimization_goal == "heirs"`).
    sim_cash_pooled = c_init + init_ben_total
    sim_cash_deferred = c_init
    sim_ben_deferred = dict(ben_bal_map)
    track_stepup_cash = bool(
        do_conversions
        and profile.optimization_goal == OPTIMIZATION_GOAL_HEIRS
        and (c_init > 0.0 or init_ben_total > 0.0)
    )
    sim_cash_stepup = c_init
    sim_noncash_stepup = t_init + r_init + init_ben_total
    peak_cash_reachable = c_init + init_ben_total

    ytd_off_p0 = max(0.0, float(initial_primary_rmd_ytd) + float(initial_primary_qcd_ytd))
    ytd_off_y0 = (
        max(0.0, float(initial_younger_rmd_ytd) + float(initial_younger_qcd_ytd))
        if is_mfj
        else 0.0
    )
    if not is_mfj:
        ytd_off_p0 += max(0.0, float(initial_younger_rmd_ytd) + float(initial_younger_qcd_ytd))

    for idx, sim_age in enumerate(range(ret_age, fin_age)):
        cal_year = cur_yr + idx
        yr_r = (
            max(0.0, float(return_map.get(sim_age, scalar_r)))
            if return_map is not None
            else r_pos_default
        )
        sim_spouse_age = sim_age + eff_spouse_age_diff
        _eff_fs, eff_hh, stat_age, surv_by, prim_alive, sp_alive = profile.survivor_status_at(
            sim_age
        )
        is_survivor_single = bool(is_mfj and (prim_alive != sp_alive))

        yr_inflow = (
            schedules.ss_at_age(sim_age, profile)
            + schedules.pension_at_age(sim_age, profile)
            + schedules.supplemental_at_age(sim_age)
            + schedules.nontaxable_at_age(sim_age)
        )
        sched_sim_spend = schedules.spend_at_age(sim_age)
        if use_dynamic_guardrails and sim_age > ret_age:
            yr_spend = min(
                sched_sim_spend,
                float(
                    resolve_guardrail_year_spend(
                        withdrawal_floor_dollars, schedules.base_spend, sched_sim_spend
                    )
                ),
            )
        else:
            yr_spend = sched_sim_spend

        # --- Un-converted Traditional RMD step ---
        start_p_u = sim_t_prim_unconv
        start_y_u = sim_t_yng_unconv
        grown_p_u = start_p_u * (1.0 + yr_r)
        grown_y_u = start_y_u * (1.0 + yr_r)

        if is_survivor_single:
            f_surv = (
                get_rmd_factor(stat_age)
                if stat_age >= get_rmd_start_age(surv_by)
                else 0.0
            )
            if idx == 0 and (
                initial_primary_rmd_base is not None or initial_younger_rmd_base is not None
            ):
                ovr_surv = max(0.0, float(initial_primary_rmd_base or start_p_u)) + max(
                    0.0, float(initial_younger_rmd_base or start_y_u)
                )
                base_surv_low = min(start_p_u + start_y_u, ovr_surv)
                base_surv_high = max(start_p_u + start_y_u, ovr_surv)
            else:
                base_surv_low = start_p_u + start_y_u
                base_surv_high = start_p_u + start_y_u
            ytd_surv = (ytd_off_p0 + ytd_off_y0) if idx == 0 else 0.0
            rmd_trad_reduce = (
                min(grown_p_u + grown_y_u, max(0.0, (base_surv_low / f_surv) - ytd_surv))
                if f_surv > 0.0
                else 0.0
            )
            rmd_cash_inflow = (
                min(grown_p_u + grown_y_u, max(0.0, base_surv_high / f_surv))
                if f_surv > 0.0
                else 0.0
            )
            rem_tot_u = max(0.0, (grown_p_u + grown_y_u) - rmd_trad_reduce)
            if (grown_p_u + grown_y_u) > 0.0:
                share_p_u = grown_p_u / (grown_p_u + grown_y_u)
                sim_t_prim_unconv = rem_tot_u * share_p_u
                sim_t_yng_unconv = rem_tot_u - sim_t_prim_unconv
            else:
                sim_t_prim_unconv = 0.0
                sim_t_yng_unconv = 0.0
        else:
            both_alive_mfj = bool(is_mfj and prim_alive and sp_alive)
            p_by = (
                int(profile.birth_year)
                if profile.birth_year is not None
                else (cal_year - sim_age)
            )
            p_rmd_start = get_rmd_start_age(p_by)
            f_p = (
                get_joint_life_rmd_factor(
                    sim_age,
                    sim_spouse_age if both_alive_mfj else None,
                    is_mfj=both_alive_mfj,
                )
                if (prim_alive and sim_age >= p_rmd_start)
                else 0.0
            )
            if idx == 0 and initial_primary_rmd_base is not None:
                ovr_p = max(0.0, float(initial_primary_rmd_base)) + (
                    0.0 if is_mfj else max(0.0, float(initial_younger_rmd_base or 0.0))
                )
                base_p_low = min(start_p_u, ovr_p)
                base_p_high = max(start_p_u, ovr_p)
            else:
                base_p_low = start_p_u
                base_p_high = start_p_u
            rmd_p_low = (
                min(grown_p_u, max(0.0, (base_p_low / f_p) - (ytd_off_p0 if idx == 0 else 0.0)))
                if f_p > 0.0
                else 0.0
            )
            rmd_p_high = (
                min(grown_p_u, max(0.0, base_p_high / f_p))
                if f_p > 0.0
                else 0.0
            )

            if is_mfj and sp_alive:
                y_by = (
                    int(profile.spouse_birth_year)
                    if profile.spouse_birth_year is not None
                    else (cal_year - sim_spouse_age)
                )
                y_rmd_start = get_rmd_start_age(y_by)
                f_y = (
                    get_joint_life_rmd_factor(
                        sim_spouse_age,
                        sim_age if both_alive_mfj else None,
                        is_mfj=both_alive_mfj,
                    )
                    if sim_spouse_age >= y_rmd_start
                    else 0.0
                )
                if idx == 0 and initial_younger_rmd_base is not None:
                    ovr_y = max(0.0, float(initial_younger_rmd_base))
                    base_y_low = min(start_y_u, ovr_y)
                    base_y_high = max(start_y_u, ovr_y)
                else:
                    base_y_low = start_y_u
                    base_y_high = start_y_u
                rmd_y_low = (
                    min(
                        grown_y_u,
                        max(0.0, (base_y_low / f_y) - (ytd_off_y0 if idx == 0 else 0.0)),
                    )
                    if f_y > 0.0
                    else 0.0
                )
                rmd_y_high = (
                    min(grown_y_u, max(0.0, base_y_high / f_y))
                    if f_y > 0.0
                    else 0.0
                )
            else:
                rmd_y_low = 0.0
                rmd_y_high = 0.0

            sim_t_prim_unconv = max(0.0, grown_p_u - rmd_p_low)
            sim_t_yng_unconv = max(0.0, grown_y_u - rmd_y_low)
            rmd_cash_inflow = rmd_p_high + rmd_y_high

        peak_trad_unconv = max(peak_trad_unconv, sim_t_prim_unconv + sim_t_yng_unconv)

        # --- Roth full-conversion & total wealth envelope ---
        prim_locked_env = bool(
            prim_alive
            and prim_sepp is not None
            and not prim_sepp.busted
            and prim_sepp.is_in_lock_in(sim_age)
        )
        yng_locked_env = bool(
            is_mfj
            and sp_alive
            and sp_sepp is not None
            and not sp_sepp.busted
            and sp_sepp.is_in_lock_in(sim_spouse_age)
        )
        prim_can_convert = not prim_locked_env
        yng_can_convert = bool(is_mfj and not yng_locked_env)
        if do_conversions and not prim_merged_to_roth and prim_can_convert:
            sim_r_conv_max += sim_t_prim_for_roth
            prim_merged_to_roth = True
        if do_conversions and is_mfj and not yng_merged_to_roth and yng_can_convert:
            sim_r_conv_max += sim_t_yng_for_roth
            yng_merged_to_roth = True

        yr_r_sleeve_max = (
            max(
                yr_r,
                compute_implied_equity_real_return(
                    yr_r,
                    profile.w_stock,
                    profile.w_bond,
                    profile.w_cash,
                    profile.r_bond,
                    profile.r_cash,
                ),
            )
            if (
                profile.uses_sleeve_asset_location
                and profile.asset_location_mode == ASSET_LOCATION_MODE_TAX_EFFICIENT
            )
            else yr_r
        )
        sim_t_prim_for_roth *= 1.0 + yr_r
        sim_t_yng_for_roth *= 1.0 + yr_r
        sim_r_unconv *= 1.0 + yr_r_sleeve_max
        sim_r_conv_max *= 1.0 + yr_r_sleeve_max

        yr_qcd_tot = schedules.total_qcd_at_age(sim_age)
        sim_w = max(0.0, sim_w * (1.0 + yr_r) + yr_inflow - yr_spend - yr_qcd_tot)
        peak_w = max(peak_w, sim_w)
        yr_r_bound = min(sim_w, sim_r_conv_max if do_conversions else sim_r_unconv)
        peak_r = max(peak_r, yr_r_bound)

        # --- Taxable / Cash reachable envelope ---
        sepp_cash_yr = 0.0
        if prim_locked_env and prim_sepp is not None:
            sepp_cash_yr += float(prim_sepp.annual_amount)
        if yng_locked_env and sp_sepp is not None:
            sepp_cash_yr += float(sp_sepp.annual_amount)

        any_living_under_60 = bool(
            (prim_alive and sim_age < ROTH_PENALTY_FREE_AGE)
            or (is_mfj and sp_alive and sim_spouse_age < ROTH_PENALTY_FREE_AGE)
        )
        active_st_env, _ = resolve_active_state_for_year(
            profile.state, profile.future_state, profile.future_state_year, cal_year
        )
        pre60_bridge_headroom = (
            max(0.0, 4.0 * float(calculate_fpl(eff_hh, active_st_env)) - yr_inflow)
            if (do_conversions and any_living_under_60)
            else 0.0
        )

        ben_mandatory_yr = 0.0
        if sim_ben_deferred:
            for spec in profile.beneficiary_specs:
                sb = sim_ben_deferred.get(spec.account_id, 0.0)
                if sb <= 1e-9:
                    sim_ben_deferred[spec.account_id] = 0.0
                    continue
                gb = sb * (1.0 + yr_r)
                ben_by = profile.beneficiary_birth_year_for(spec.owner, spec.beneficiary_birth_year)
                div_b = calculate_beneficiary_rmd_divisor(
                    rule=spec.rule,
                    tax_year=cal_year,
                    beneficiary_birth_year=ben_by,
                    death_year=spec.death_year,
                    final_year=spec.final_year,
                    recalc_spouse=spec.recalc_spouse,
                    initial_divisor_override=spec.initial_divisor_override,
                )
                is_final_b = bool(spec.final_year is not None and cal_year >= spec.final_year)
                if div_b is None:
                    mand_b = 0.0
                elif is_final_b or div_b <= 1.0 + 1e-9:
                    mand_b = gb
                else:
                    ytd_b_off = (
                        (spec.ytd_rmd_withdrawn + spec.eligible_ytd_qcd_distributed)
                        if idx == 0
                        else 0.0
                    )
                    rb_b = ben_rmd_base_map.get(spec.account_id, sb + ytd_b_off) if idx == 0 else sb
                    mand_b = min(gb, max(0.0, (max(0.0, rb_b) / div_b) - ytd_b_off))
                sim_ben_deferred[spec.account_id] = max(0.0, gb - mand_b)
                ben_mandatory_yr += mand_b

        eff_cash_spend = max(0.0, yr_spend - pre60_bridge_headroom)
        max_personal_trad_cash = rmd_cash_inflow + sepp_cash_yr
        sim_cash_pooled = min(
            max(sim_w, c_init + init_ben_total),
            max(
                0.0,
                sim_cash_pooled * (1.0 + yr_r_sleeve_max)
                + yr_inflow
                + max_personal_trad_cash
                - eff_cash_spend,
            ),
        )
        sim_cash_deferred = min(
            max(sim_w, c_init + init_ben_total),
            max(
                0.0,
                sim_cash_deferred * (1.0 + yr_r_sleeve_max)
                + yr_inflow
                + ben_mandatory_yr
                + max_personal_trad_cash
                - eff_cash_spend,
            ),
        )
        rem_ben_deferred = sum(sim_ben_deferred.values())
        if track_stepup_cash:
            nc_grown = sim_noncash_stepup * (1.0 + yr_r_sleeve_max)
            mand_nc_to_cash = min(nc_grown, rmd_cash_inflow + sepp_cash_yr + ben_mandatory_yr)
            nc_after_mand = max(0.0, nc_grown - mand_nc_to_cash - yr_qcd_tot)
            net_spend_need = max(0.0, yr_spend - yr_inflow - mand_nc_to_cash)
            nc_spend_cover = min(nc_after_mand, net_spend_need)
            sim_noncash_stepup = max(0.0, nc_after_mand - nc_spend_cover)
            cash_spill = max(0.0, net_spend_need - nc_spend_cover)
            excess_mand_in = max(0.0, yr_inflow + mand_nc_to_cash - yr_spend)
            sim_cash_stepup = min(
                max(sim_w, c_init + init_ben_total),
                max(0.0, sim_cash_stepup * (1.0 + yr_r_sleeve_max) + excess_mand_in - cash_spill),
            )
        peak_cash_reachable = max(
            peak_cash_reachable,
            sim_cash_pooled,
            sim_cash_deferred + rem_ben_deferred,
            sim_cash_stepup if track_stepup_cash else 0.0,
        )

    wealth_bound = quantize_dp_ceiling(
        max(peak_w * 1.60, init_total_bal * 1.60, DP_ENVELOPE_QUANTUM)
    )
    max_trad = quantize_dp_ceiling(
        max(peak_trad_unconv * 1.20, t_init * 1.25, DP_ENVELOPE_QUANTUM)
    )
    max_roth = quantize_dp_ceiling(
        min(wealth_bound, max(peak_r * 1.25, r_init * 1.35, DP_ENVELOPE_QUANTUM))
    )
    max_cash = quantize_dp_ceiling(
        min(
            wealth_bound,
            max(
                peak_cash_reachable * 1.30,
                (c_init + init_ben_total) * 1.40,
                DP_ENVELOPE_QUANTUM,
            ),
        )
    )

    min_partner_start_age = (
        min(ret_age, ret_age + eff_spouse_age_diff) if is_mfj else ret_age
    )
    has_aca_bridge = bool(
        do_conversions
        and (float(profile.per_person_aca_premium) > 0.0)
        and (min_partner_start_age < SENIOR_AGE)
    )
    is_short_pre65_bridge = bool(has_aca_bridge and (fin_age <= SENIOR_AGE + 2))

    return TightDpGridEnvelopes(
        max_trad=max_trad,
        max_roth=max_roth,
        max_cash=max_cash,
        wealth_bound=wealth_bound,
        peak_trad_unconv=peak_trad_unconv,
        peak_roth_reachable=peak_r,
        peak_cash_reachable=peak_cash_reachable,
        has_aca_bridge=has_aca_bridge,
        is_short_pre65_bridge=is_short_pre65_bridge,
    )


def compute_retiree_effective_tax_rate(rows: Sequence[Any]) -> float:
    """
    Computes the household's baseline retirement effective income tax rate
    `min(0.37, max(0.0, sum(fed_tax + state_tax) / sum(magi)))` across `rows`
    (`0.0` when `rows` is empty or `sum(magi) <= 1.0`).
    """
    if not rows:
        return 0.0
    total_inc_tax = 0.0
    total_magi = 0.0
    for r in rows:
        if isinstance(r, Mapping):
            fed = float(r[DecumulationKeys.FED_TAX])
            st = float(r[DecumulationKeys.STATE_TAX])
            mg = float(r[DecumulationKeys.MAGI])
        else:
            fed = float(r.fed_tax)
            st = float(r.state_tax)
            mg = float(r.magi)
        total_inc_tax += fed + st
        total_magi += mg
    if total_magi <= 1.0:
        return 0.0
    return float(min(0.37, max(0.0, total_inc_tax / total_magi)))


def build_stage1_basis_ratio_schedule(
    start_index: int,
    end_index: int,
    initial_basis_ratio: float,
    real_return: Union[float, Mapping[int, float]],
    inflation_rate: float = 0.0,
    *,
    y_int_eff: Union[float, Mapping[int, float]] = 0.0,
    y_div_eff: Union[float, Mapping[int, float]] = 0.0,
) -> Dict[int, float]:
    """
    Builds a scale-invariant 1D Taxable cost-basis ratio schedule `b_ratio[idx]` across
    `[start_index, end_index)` evolving reinvested taxable yield and real-dollar basis deflation:
        `b_next = (b_curr + y_int_eff + y_div_eff) / (max(1e-6, 1 + r_tax_eff) * (1 + max(0, pi)))`
    Capped at `1.0` when `r_tax_eff >= 0.0 and b_curr <= 1.0`, while preserving underwater
    IRC §1012 cost basis (`> 1.0`) across negative-return drawdowns (`r_tax_eff < 0.0`).
    """
    s_idx = require_int(start_index, "start_index")
    e_idx = require_int(end_index, "end_index")
    if s_idx >= e_idx:
        raise InvalidInputError(
            f"start_index ({s_idx}) must be strictly less than end_index ({e_idx})."
        )
    b_cur = require_finite_float(initial_basis_ratio, "initial_basis_ratio", min_value=0.0)
    inf_val = require_finite_float(inflation_rate, "inflation_rate")
    inf_fac = 1.0 + max(0.0, inf_val)

    def _lookup_step_val(src: Union[float, Mapping[int, float]], idx: int, label: str, *, min_v: Optional[float] = None) -> float:
        if isinstance(src, Mapping):
            if idx not in src:
                raise InvalidInputError(f"{label} mapping is missing required index {idx}.")
            return require_finite_float(src[idx], f"{label}[{idx}]", min_value=min_v)
        return require_finite_float(src, label, min_value=min_v)

    schedule: Dict[int, float] = {s_idx: float(b_cur)}
    for idx in range(s_idx, e_idx - 1):
        r_k = _lookup_step_val(real_return, idx, "real_return")
        yi_k = _lookup_step_val(y_int_eff, idx, "y_int_eff", min_v=0.0)
        yd_k = _lookup_step_val(y_div_eff, idx, "y_div_eff", min_v=0.0)
        denom = max(1e-6, 1.0 + r_k) * inf_fac
        b_next = max(0.0, (b_cur + yi_k + yd_k) / denom)
        if r_k >= 0.0 and b_cur <= 1.0:
            b_next = min(1.0, b_next)
        b_cur = b_next
        schedule[idx + 1] = float(b_cur)
    return schedule


def resolve_dp_terminal_valuation(
    real_return: float,
    legacy_tax_rate: float,
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL,
    *,
    retiree_eff_tax_rate: float = 0.0,
) -> Tuple[str, float, float]:
    """
    Resolves Bellman DP terminal valuation parameters `(eff_goal, dp_trad_tax_rate, dp_roth_factor)`.

    - `'self'` (Option A): `dp_trad_tax_rate = retiree_eff_tax_rate`, `dp_roth_factor = 1.0`
      (maximizes Ending Spendable Value net of the retiree's own baseline retirement effective
      income tax rate with `1.0x` Roth, zero post-death heir bonus, and zero estate tax).
    - `'heirs'`: `dp_trad_tax_rate = legacy_tax_rate`, `dp_roth_factor = roth_inheritance_value_factor(...)`.
    - `'roth_bequest'`: `dp_trad_tax_rate = max(legacy_tax_rate, ROTH_BEQUEST_TRAD_PENALTY)`,
      `dp_roth_factor = roth_inheritance_value_factor(...)`.
    """
    eff_goal = normalize_optimization_goal(optimization_goal, strict=True)
    r_val = require_finite_float(real_return, "real_return", gt=-1.0)
    leg_val = require_finite_float(
        legacy_tax_rate, "legacy_tax_rate", min_value=0.0, max_value=1.0
    )
    ret_val = require_finite_float(
        retiree_eff_tax_rate, "retiree_eff_tax_rate", min_value=0.0, max_value=1.0
    )
    if eff_goal == OPTIMIZATION_GOAL_SELF:
        return eff_goal, ret_val, 1.0
    if eff_goal == OPTIMIZATION_GOAL_ROTH_BEQUEST:
        dp_trad_tax_rate = max(leg_val, ROTH_BEQUEST_TRAD_PENALTY)
        dp_roth_factor = float(roth_inheritance_value_factor(r_val, dp_trad_tax_rate, years=10))
        return eff_goal, dp_trad_tax_rate, dp_roth_factor
    dp_trad_tax_rate = leg_val
    dp_roth_factor = float(roth_inheritance_value_factor(r_val, dp_trad_tax_rate, years=10))
    return eff_goal, dp_trad_tax_rate, dp_roth_factor


def _require_finite_scalar(value: object, label: str, *, non_negative: bool = False) -> float:
    return require_finite_float(value, label, min_value=0.0 if non_negative else None)


def normalize_spending_policy(spending_policy: str) -> str:
    """
    Normalizes a spending policy identifier to canonical `'fixed'` or `'dynamic'`.
    Raises `InvalidInputError` (`ValueError`) on empty, non-string, or unrecognized values.
    """
    if not isinstance(spending_policy, str) or not spending_policy.strip():
        raise InvalidInputError(
            f"spending_policy must be a non-empty string; got {spending_policy!r}."
        )
    cleaned = spending_policy.strip().lower()
    if cleaned in {DecumulationKeys.SPENDING_POLICY_DYNAMIC, "guardrails", "dynamic_guardrails"}:
        return DecumulationKeys.SPENDING_POLICY_DYNAMIC
    if cleaned == DecumulationKeys.SPENDING_POLICY_FIXED:
        return DecumulationKeys.SPENDING_POLICY_FIXED
    raise InvalidInputError(
        f"Invalid spending_policy {spending_policy!r}; expected 'fixed' or 'dynamic'."
    )


def compute_next_guardrail_swr(
    current_swr: float,
    portfolio_return: float,
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
) -> float:
    """
    Updates the annual guardrail withdrawal rate `current_swr` after observing real
    `portfolio_return`:
      `proposed_swr = current_swr * (1 + portfolio_return * (swr_adjustment / 100))`
    clamped to `[current_swr * (1 - change_cap_lower / 100), current_swr * (1 + change_cap_upper / 100)]`.
    """
    swr_val = _require_finite_scalar(current_swr, "current_swr", non_negative=True)
    ret_val = _require_finite_scalar(portfolio_return, "portfolio_return", non_negative=False)
    val_adj, val_cap_up, val_cap_down, _ = validate_guardrail_params(
        swr_adjustment,
        change_cap_upper,
        change_cap_lower,
        CALC_DEFAULT_WITHDRAWAL_FLOOR,
    )
    adj_factor = max(0.0, val_adj / 100.0)
    if adj_factor <= 0.0 or swr_val <= 0.0:
        return swr_val

    cap_up = val_cap_up / 100.0
    cap_down = val_cap_down / 100.0
    proposed_swr = swr_val * (1.0 + ret_val * adj_factor)
    upper_bound = swr_val * (1.0 + cap_up)
    lower_bound = swr_val * (1.0 - cap_down)
    return float(max(lower_bound, min(proposed_swr, upper_bound)))


def compute_guardrail_target_spend(
    portfolio_balance: Union[float, np.ndarray],
    current_swr: float,
    withdrawal_floor_dollars: float,
) -> Union[float, np.ndarray]:
    """
    Computes baseline guardrail withdrawal `max(portfolio_balance * current_swr, withdrawal_floor_dollars)`
    for either a scalar portfolio balance or a NumPy tensor of balances.
    """
    swr_val = _require_finite_scalar(current_swr, "current_swr", non_negative=True)
    floor_val = _require_finite_scalar(
        withdrawal_floor_dollars, "withdrawal_floor_dollars", non_negative=True
    )
    if isinstance(portfolio_balance, np.ndarray):
        if not np.all(np.isfinite(portfolio_balance)):
            raise InvalidInputError("portfolio_balance array must contain only finite values.")
        if np.any(portfolio_balance < -1e-9):
            raise InvalidInputError("portfolio_balance array cannot contain negative balances.")
        return np.maximum(np.maximum(0.0, portfolio_balance) * swr_val, floor_val)

    bal_val = _require_finite_scalar(portfolio_balance, "portfolio_balance", non_negative=True)
    return float(max(bal_val * swr_val, floor_val))


def resolve_guardrail_year_spend(
    year_target_spend: Union[float, np.ndarray],
    base_target_spend: float,
    scheduled_spend: float,
) -> Union[float, np.ndarray]:
    """
    Combines dynamic guardrail `year_target_spend` with per-age scheduled / CapEx spending
    `scheduled_spend` relative to `base_target_spend`:
      - When `scheduled_spend >= base_target_spend` or `base_target_spend <= 0`:
        adds the real-dollar purchase/ongoing delta `(scheduled_spend - base_target_spend)`.
      - When `scheduled_spend < base_target_spend` and `base_target_spend > 0`:
        scales proportionally by `(scheduled_spend / base_target_spend)`.
    """
    base_val = _require_finite_scalar(base_target_spend, "base_target_spend", non_negative=True)
    sched_val = _require_finite_scalar(scheduled_spend, "scheduled_spend", non_negative=True)
    if isinstance(year_target_spend, np.ndarray):
        if not np.all(np.isfinite(year_target_spend)):
            raise InvalidInputError("year_target_spend array must contain only finite values.")
        if np.any(year_target_spend < -1e-9):
            raise InvalidInputError("year_target_spend array cannot contain negative amounts.")
        clean_year = np.maximum(0.0, year_target_spend)
        if sched_val >= base_val or base_val <= 0.0:
            return np.maximum(0.0, clean_year + (sched_val - base_val))
        return np.maximum(0.0, clean_year * (sched_val / base_val))

    yr_val = _require_finite_scalar(year_target_spend, "year_target_spend", non_negative=True)
    if sched_val >= base_val or base_val <= 0.0:
        return max(0.0, yr_val + (sched_val - base_val))
    return max(0.0, yr_val * (sched_val / base_val))


def build_deterministic_guardrail_swr_schedule(
    retirement_age: int,
    final_age: int,
    initial_total_balance: float,
    base_target_spend: float,
    real_return: Union[float, Mapping[int, float]],
    swr_adjustment: float = CALC_DEFAULT_SWR_ADJUSTMENT,
    change_cap_upper: float = CALC_DEFAULT_CHANGE_CAP_UPPER,
    change_cap_lower: float = CALC_DEFAULT_CHANGE_CAP_LOWER,
    withdrawal_floor: float = CALC_DEFAULT_WITHDRAWAL_FLOOR,
) -> Dict[int, float]:
    """
    Builds the deterministic per-age withdrawal rate map `swr_by_age` across `[retirement_age, final_age)`
    evolving from `base_swr = base_target_spend / initial_total_balance` along `real_return`.
    """
    ret_age = require_int(retirement_age, "retirement_age")
    fin_age = require_int(final_age, "final_age")
    if ret_age < 0 or ret_age >= fin_age:
        raise InvalidInputError(
            f"retirement_age ({ret_age}) must be non-negative and strictly less than final_age ({fin_age})."
        )

    init_bal = _require_finite_scalar(
        initial_total_balance, "initial_total_balance", non_negative=True
    )
    base_spend = _require_finite_scalar(base_target_spend, "base_target_spend", non_negative=True)
    val_adj, val_cap_up, val_cap_down, _ = validate_guardrail_params(
        swr_adjustment,
        change_cap_upper,
        change_cap_lower,
        withdrawal_floor,
    )

    if isinstance(real_return, Mapping):
        ret_map: Dict[int, float] = {}
        for k, v in real_return.items():
            age_k = require_int(k, "real_return age key")
            ret_map[age_k] = _require_finite_scalar(v, f"real_return[{k}]", non_negative=False)
        if ret_age not in ret_map:
            raise InvalidInputError(
                f"real_return mapping is missing required retirement_age ({ret_age})."
            )
        missing_ages = [a for a in range(ret_age, fin_age - 1) if a not in ret_map]
        if missing_ages:
            raise InvalidInputError(
                f"real_return mapping is missing required retirement schedule age(s): {missing_ages}."
            )
        fallback_r = ret_map[ret_age]
    else:
        ret_map = {}
        fallback_r = _require_finite_scalar(real_return, "real_return", non_negative=False)

    current_swr = (base_spend / init_bal) if init_bal > 0.0 else 0.0
    swr_by_age: Dict[int, float] = {ret_age: current_swr}
    for age in range(ret_age, fin_age - 1):
        yr_r = ret_map[age] if isinstance(real_return, Mapping) else fallback_r
        current_swr = compute_next_guardrail_swr(
            current_swr=current_swr,
            portfolio_return=yr_r,
            swr_adjustment=val_adj,
            change_cap_upper=val_cap_up,
            change_cap_lower=val_cap_down,
        )
        swr_by_age[age + 1] = current_swr
    return swr_by_age
