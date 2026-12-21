"""
Single-Source Plan Return, Volatility & Fixed-Income Sleeve Assumptions (`PlanAssumptions`).

Computes portfolio nominal CAGR, Fisher real return, and continuous log-return annualized
volatility ONCE at full 64-bit precision per basis (`working_basis` and `retirement_basis`),
alongside automatically derived market-grounded fixed-income assumptions:
  - Taxable ordinary interest yields (`^TNX` 10-Year Treasury and `^IRX` 13-Week T-Bill full-sample
    historical means), shared identically by Bellman DP, Naive baseline, Stochastic Monte Carlo,
    and Stage 4 Social Security claiming calculators.
  - Fixed-income sleeve real return & continuous log-return volatility (`BND` and `BIL` full-sample
    empirical history net of `inflation_rate_dec`).

All downstream engines (`portfolio_engine`, `snapshot_sync`, `time_to_fi_engine`, `lifecycle`,
`decumulation_step`, `dp_stage1_tensor`, `stochastic_tax_engine`, `decumulation`) consume these
pre-computed assumptions verbatim without re-deriving, double-rounding, or applying divergent
volatility clamps. Rounding occurs strictly at UI display formatting boundaries.
"""

from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ebenezer.config import (
    ASSET_CLASS_BOND,
    ASSET_CLASS_CASH,
    ASSET_CLASS_STOCK,
    CALC_MAX_REAL_RETURN,
    CALC_MAX_VOLATILITY,
    CALC_MIN_INFLATION_RATE,
    CALC_MIN_REAL_RETURN,
    CALC_MIN_VOLATILITY,
    DEFAULT_DO_CONVERSIONS,
    DEFAULT_EXTEND_SENIOR_BONUS,
    DEFAULT_INFLATION_RATE,
    DEFAULT_MC_SEED,
    DEFAULT_OPTIMIZATION_GOAL,
    DecumulationKeys,
    MODEL_PORTFOLIOS,
    PRIMARY_PORTFOLIO_ID,
    TRADING_DAYS_PER_YEAR,
    get_default_db_path,
)
from ebenezer.finance.asset_location import compute_implied_equity_real_return
from ebenezer.finance.core import calculate_annualized_volatility, calculate_cagr
from ebenezer.finance.decumulation_models import (
    normalize_optimization_goal,
    resolve_advanced_simulation_params,
)
from ebenezer.finance.strategy_config import validate_and_merge_trend_strategies

EMPIRICAL_BOND_SLEEVE_TICKER: str = "BND"
EMPIRICAL_CASH_SLEEVE_TICKER: str = "BIL"
EMPIRICAL_BOND_YIELD_TICKER: str = "^TNX"
EMPIRICAL_CASH_YIELD_TICKER: str = "^IRX"
_EMPIRICAL_FI_TICKERS: Tuple[str, ...] = (
    EMPIRICAL_BOND_SLEEVE_TICKER,
    EMPIRICAL_CASH_SLEEVE_TICKER,
    EMPIRICAL_BOND_YIELD_TICKER,
    EMPIRICAL_CASH_YIELD_TICKER,
)
_EMPIRICAL_FI_LOCK = threading.Lock()
_EMPIRICAL_FI_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_EMPIRICAL_FI_CACHE_MAXSIZE: int = 32


@dataclass(frozen=True)
class FixedIncomeSleeveAssumptions:
    """
    Canonical market-grounded fixed-income sleeve return, volatility, and taxable nominal
    Treasury yield assumptions shared identically by Bellman backward induction
    (`dp_stage1_tensor`), Naive baseline (`decumulation_step`), stochastic Monte Carlo
    retirement cones (`stochastic_tax_engine`), and Stage 4 Social Security tables (`lifecycle`).
    """

    bond_real_return_pct: float
    bond_volatility_pct: float
    cash_real_return_pct: float
    cash_volatility_pct: float
    inflation_rate_dec: float
    bond_nominal_yield_pct: float
    cash_nominal_yield_pct: float
    bond_ticker: str = EMPIRICAL_BOND_SLEEVE_TICKER
    cash_ticker: str = EMPIRICAL_CASH_SLEEVE_TICKER
    bond_window: str = ""
    cash_window: str = ""
    bond_yield_ticker: str = EMPIRICAL_BOND_YIELD_TICKER
    cash_yield_ticker: str = EMPIRICAL_CASH_YIELD_TICKER
    bond_yield_window: str = ""
    cash_yield_window: str = ""

    @property
    def bond_real_return_dec(self) -> float:
        return self.bond_real_return_pct / 100.0

    @property
    def bond_volatility_dec(self) -> float:
        return self.bond_volatility_pct / 100.0

    @property
    def cash_real_return_dec(self) -> float:
        return self.cash_real_return_pct / 100.0

    @property
    def cash_volatility_dec(self) -> float:
        return self.cash_volatility_pct / 100.0

    @property
    def bond_nominal_yield_dec(self) -> float:
        return max(0.0, self.bond_nominal_yield_pct / 100.0)

    @property
    def cash_nominal_yield_dec(self) -> float:
        return max(0.0, self.cash_nominal_yield_pct / 100.0)

    def taxable_interest_yield_rate(self, bond_share: float, cash_share: float) -> float:
        """
        Unified nominal taxable interest yield rate (Form 1040 Line 2b) derived from bundled
        Treasury yields (`^TNX` for bonds and `^IRX` for cash), applied identically across
        Bellman DP (`dp_stage1_tensor`), Naive baseline, Monte Carlo (`stochastic_tax_engine`),
        and Stage 4 Social Security calculators (`lifecycle`).
        """
        b_w = max(0.0, min(1.0, float(bond_share)))
        c_w = max(0.0, min(1.0, float(cash_share)))
        tot = b_w + c_w
        if tot > 1.0:
            b_w /= tot
            c_w /= tot
        return b_w * self.bond_nominal_yield_dec + c_w * self.cash_nominal_yield_dec

    def to_dict(self) -> Dict[str, Any]:
        return {
            DecumulationKeys.BOND_REAL_RETURN_PCT: round(self.bond_real_return_pct, 2),
            DecumulationKeys.BOND_VOLATILITY_PCT: round(self.bond_volatility_pct, 2),
            DecumulationKeys.BOND_NOMINAL_YIELD_PCT: round(self.bond_nominal_yield_dec * 100.0, 2),
            DecumulationKeys.CASH_REAL_RETURN_PCT: round(self.cash_real_return_pct, 2),
            DecumulationKeys.CASH_VOLATILITY_PCT: round(self.cash_volatility_pct, 2),
            DecumulationKeys.CASH_NOMINAL_YIELD_PCT: round(self.cash_nominal_yield_dec * 100.0, 2),
            "bond_ticker": self.bond_ticker,
            "cash_ticker": self.cash_ticker,
            "bond_window": self.bond_window,
            "cash_window": self.cash_window,
            "bond_yield_ticker": self.bond_yield_ticker,
            "cash_yield_ticker": self.cash_yield_ticker,
            "bond_yield_window": self.bond_yield_window,
            "cash_yield_window": self.cash_yield_window,
        }


@dataclass(frozen=True)
class BasisAssumptions:
    """
    Full-precision return and log-return volatility assumptions for a single portfolio basis
    (`working_basis` or `retirement_basis`), computed once from the empirical price matrix.
    """

    basis_id: str
    resolved_basis_id: str
    basis_label: str
    is_configured: bool
    historical_nominal_cagr_dec: float
    historical_volatility_dec: float
    return_haircut_label: str
    return_haircut_mode: str
    return_haircut_delta_dec: float
    effective_nominal_cagr_dec: float
    inflation_rate_dec: float
    effective_real_return_dec: float
    allocation: Dict[str, float]
    sample_basis_badge: Dict[str, Any]
    equity_dividend_yield_dec: float = 0.0
    equity_real_return_dec: float = 0.0


@dataclass(frozen=True)
class PlanAssumptions:
    """
    Single authoritative container of derived and user-configured simulation parameters
    for a household dashboard evaluation.
    """

    working_basis: BasisAssumptions
    retirement_basis: BasisAssumptions
    fixed_income: FixedIncomeSleeveAssumptions
    inflation_rate_dec: float
    mc_runs: int
    mc_seed: int
    slippage_rate_dec: float
    do_conversions: bool
    extend_senior_bonus: bool
    effective_investing_strategies: Dict[str, Dict[str, Any]]
    optimization_goal: str = DEFAULT_OPTIMIZATION_GOAL

    @property
    def equity_dividend_yield_dec(self) -> float:
        return float(self.retirement_basis.equity_dividend_yield_dec)

    @property
    def equity_real_return_dec(self) -> float:
        return float(self.retirement_basis.equity_real_return_dec)

    def to_provenance_dict(self) -> Dict[str, Any]:
        """Serializes user-verifiable provenance for all consolidated return, volatility & tax inputs."""
        return {
            "working_basis": {
                "basis_id": self.working_basis.basis_id,
                "resolved_basis_id": self.working_basis.resolved_basis_id,
                "basis_label": self.working_basis.basis_label,
                "is_configured": self.working_basis.is_configured,
                "historical_nominal_cagr_pct": round(self.working_basis.historical_nominal_cagr_dec * 100.0, 4),
                "effective_nominal_cagr_pct": round(self.working_basis.effective_nominal_cagr_dec * 100.0, 4),
                "effective_real_return_pct": round(self.working_basis.effective_real_return_dec * 100.0, 4),
                "equity_dividend_yield_pct": round(self.working_basis.equity_dividend_yield_dec * 100.0, 4),
                "equity_real_return_pct": round(self.working_basis.equity_real_return_dec * 100.0, 4),
                "volatility_sigma_pct": round(self.working_basis.historical_volatility_dec * 100.0, 4),
                "return_haircut_label": self.working_basis.return_haircut_label,
                "allocation": dict(self.working_basis.allocation),
                "start_date": self.working_basis.sample_basis_badge.get("start_date", ""),
                "end_date": self.working_basis.sample_basis_badge.get("end_date", ""),
                "sample_years": self.working_basis.sample_basis_badge.get("sample_years", 0.0),
                "limiting_ticker": self.working_basis.sample_basis_badge.get("limiting_ticker", ""),
            },
            "retirement_basis": {
                "basis_id": self.retirement_basis.basis_id,
                "resolved_basis_id": self.retirement_basis.resolved_basis_id,
                "basis_label": self.retirement_basis.basis_label,
                "is_configured": self.retirement_basis.is_configured,
                "historical_nominal_cagr_pct": round(self.retirement_basis.historical_nominal_cagr_dec * 100.0, 4),
                "effective_nominal_cagr_pct": round(self.retirement_basis.effective_nominal_cagr_dec * 100.0, 4),
                "effective_real_return_pct": round(self.retirement_basis.effective_real_return_dec * 100.0, 4),
                "equity_dividend_yield_pct": round(self.retirement_basis.equity_dividend_yield_dec * 100.0, 4),
                "equity_real_return_pct": round(self.retirement_basis.equity_real_return_dec * 100.0, 4),
                "volatility_sigma_pct": round(self.retirement_basis.historical_volatility_dec * 100.0, 4),
                "return_haircut_label": self.retirement_basis.return_haircut_label,
                "allocation": dict(self.retirement_basis.allocation),
                "start_date": self.retirement_basis.sample_basis_badge.get("start_date", ""),
                "end_date": self.retirement_basis.sample_basis_badge.get("end_date", ""),
                "sample_years": self.retirement_basis.sample_basis_badge.get("sample_years", 0.0),
                "limiting_ticker": self.retirement_basis.sample_basis_badge.get("limiting_ticker", ""),
            },
            "fixed_income_sleeves": self.fixed_income.to_dict(),
            "inflation_rate_pct": round(self.inflation_rate_dec * 100.0, 2),
            "mc_runs": self.mc_runs,
            "mc_seed": self.mc_seed,
            "slippage_rate_pct": round(self.slippage_rate_dec * 100.0, 3),
            "do_conversions": self.do_conversions,
            "extend_senior_bonus": self.extend_senior_bonus,
            "optimization_goal": self.optimization_goal,
        }


def validate_physical_return_and_volatility(
    real_return_dec: float,
    volatility_dec: float,
) -> Tuple[float, float]:
    """
    Validates full-precision decimal real return and annualized log-volatility against
    canonical physical bounds (`CALC_MIN_*`..`CALC_MAX_*`) without artificial `1.0%` floors.
    """
    min_r = CALC_MIN_REAL_RETURN / 100.0
    max_r = CALC_MAX_REAL_RETURN / 100.0
    min_v = CALC_MIN_VOLATILITY / 100.0
    max_v = CALC_MAX_VOLATILITY / 100.0
    r_clean = max(min_r, min(max_r, float(real_return_dec)))
    v_clean = max(min_v, min(max_v, float(volatility_dec)))
    return r_clean, v_clean


def _compute_ticker_dividend_yield_from_bars(
    bars: Sequence[Tuple[str, float, float]],
) -> Optional[float]:
    """
    Computes empirical annualized dividend yield `(1 + r_tot_nom) / (1 + r_price_nom) - 1`
    over `bars = [(price_date, close_price, adj_close), ...]`, adjusting raw `close_price`
    when unadjusted stock splits appear relative to continuous `adj_close`.
    """
    if len(bars) < 2:
        return None
    d0, c0, a0 = bars[0]
    d1, c1, a1 = bars[-1]
    if c0 <= 0.0 or a0 <= 0.0 or c1 <= 0.0 or a1 <= 0.0:
        return None
    try:
        span_days = (date.fromisoformat(d1[:10]) - date.fromisoformat(d0[:10])).days
    except ValueError:
        return None
    if span_days <= 0:
        return None
    years = span_days / 365.25

    cum_split_factor = 1.0
    from ebenezer.ticker_metadata import match_canonical_split_ratio

    for idx in range(1, len(bars)):
        prev_c, prev_a = bars[idx - 1][1], bars[idx - 1][2]
        cur_c, cur_a = bars[idx][1], bars[idx][2]
        if prev_c <= 0.0 or prev_a <= 0.0 or cur_c <= 0.0 or cur_a <= 0.0:
            continue
        rc = cur_c / prev_c
        ra = cur_a / prev_a
        if (rc <= 0.69 or rc >= 1.45) and ra > 0.0:
            sp_mult = match_canonical_split_ratio(ra / rc)
            if sp_mult is not None:
                cum_split_factor *= sp_mult

    one_plus_r_tot = (a1 / a0) ** (1.0 / years)
    one_plus_r_px = ((c1 * cum_split_factor) / c0) ** (1.0 / years)
    if not (math.isfinite(one_plus_r_tot) and math.isfinite(one_plus_r_px)) or one_plus_r_px <= 1e-9:
        return 0.0
    return max(0.0, float(one_plus_r_tot / one_plus_r_px - 1.0))


def compute_empirical_equity_dividend_yield(
    sleeves: Sequence[Mapping[str, Any]],
    *,
    start_date: str = "",
    end_date: str = "",
    db_path: Optional[Union[str, Path]] = None,
) -> float:
    """
    Computes the equity-sleeve-weighted empirical annualized dividend yield over `[start_date, end_date]`
    (or the common EOD overlap window when `start_date`/`end_date` are empty) from `market_prices`
    (`COALESCE(source, 'eod') = 'eod'`), ignoring fixed-income and cash sleeves.
    """
    from ebenezer.ticker_metadata import infer_ticker_asset_class

    eq_weights: Dict[str, float] = {}
    all_window_syms_set: set[str] = set()
    for s in sleeves:
        sym = str(s.get("ticker") or "").strip().upper()
        w = float(s.get("target_weight_pct", s.get("weight", 0.0)) or 0.0)
        if not sym or sym == "CASH" or sym.startswith("^") or w <= 0.0:
            continue
        all_window_syms_set.add(sym)
        explicit_cls = s.get("asset_class") if s.get("asset_class") is not None else None
        if infer_ticker_asset_class(sym, explicit_cls) == ASSET_CLASS_STOCK:
            eq_weights[sym] = eq_weights.get(sym, 0.0) + w

    if not eq_weights:
        return 0.0

    win_start_in = str(start_date or "")[:10]
    win_end_in = str(end_date or "")[:10]
    need_common_overlap = len(win_start_in) != 10 or len(win_end_in) != 10
    syms = sorted(all_window_syms_set) if need_common_overlap else sorted(eq_weights.keys())
    resolved_path = Path(db_path) if db_path is not None else get_default_db_path()
    bars_by_sym: Dict[str, List[Tuple[str, float, float]]] = {sym: [] for sym in syms}

    used_db = False
    if resolved_path.is_file() and resolved_path.stat().st_size > 0:
        from ebenezer.db.connection import get_db_connection
        from ebenezer.market_data import (
            ensure_market_data_seeded,
            is_offline_market_mode,
            seed_offline_market_data_if_available,
        )

        with get_db_connection(db_path=resolved_path, write=False) as conn:
            has_mp = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_prices'"
            ).fetchone()
            if has_mp is not None:
                used_db = True
                ph = ",".join("?" for _ in syms)
                cnt_rows = conn.execute(
                    f"""
                    SELECT ticker, COUNT(*) AS cnt
                    FROM market_prices
                    WHERE ticker IN ({ph})
                      AND COALESCE(source, 'eod') = 'eod'
                    GROUP BY ticker
                    """,
                    syms,
                ).fetchall()
                cnt_map = {str(r["ticker"]).upper(): int(r["cnt"] or 0) for r in cnt_rows}

        if used_db and any(cnt_map.get(sym, 0) < 2 for sym in syms):
            if is_offline_market_mode():
                seed_offline_market_data_if_available(db_path=resolved_path, extra_tickers=syms)
            else:
                ensure_market_data_seeded(db_path=resolved_path, extra_tickers=syms)

        if used_db:
            ph = ",".join("?" for _ in syms)
            sql_params: List[Any] = list(syms)
            date_clauses = ""
            if len(win_start_in) == 10:
                date_clauses += " AND price_date >= ?"
                sql_params.append(win_start_in)
            if len(win_end_in) == 10:
                date_clauses += " AND price_date <= ?"
                sql_params.append(win_end_in)
            with get_db_connection(db_path=resolved_path, write=False) as conn:
                mp_rows = conn.execute(
                    f"""
                    SELECT ticker, price_date, close_price, COALESCE(adj_close, close_price) AS adj_c
                    FROM market_prices
                    WHERE ticker IN ({ph})
                      AND COALESCE(source, 'eod') = 'eod'
                      {date_clauses}
                    ORDER BY ticker ASC, price_date ASC
                    """,
                    sql_params,
                ).fetchall()
            for r in mp_rows:
                t_sym = str(r["ticker"]).upper()
                dt_s = str(r["price_date"])[:10]
                cl_v = float(r["close_price"] or 0.0)
                aj_v = float(r["adj_c"] or 0.0)
                if t_sym in bars_by_sym and cl_v > 0.0 and aj_v > 0.0 and math.isfinite(cl_v) and math.isfinite(aj_v):
                    bars_by_sym[t_sym].append((dt_s, cl_v, aj_v))

    if not used_db:
        from ebenezer.market_data import get_offline_eod_bundle

        bundle = get_offline_eod_bundle()
        tickers_map = (bundle or {}).get("tickers", {})
        for sym in syms:
            for bar in tickers_map.get(sym) or ():
                dt_s = str(bar[0])[:10]
                if len(win_start_in) == 10 and dt_s < win_start_in:
                    continue
                if len(win_end_in) == 10 and dt_s > win_end_in:
                    continue
                cl_v = float(bar[2])
                aj_v = float(bar[3])
                if cl_v > 0.0 and aj_v > 0.0 and math.isfinite(cl_v) and math.isfinite(aj_v):
                    bars_by_sym[sym].append((dt_s, cl_v, aj_v))

    populated_eq_syms = [sym for sym in sorted(eq_weights.keys()) if len(bars_by_sym.get(sym, ())) >= 2]
    if not populated_eq_syms:
        return 0.0

    populated_window_syms = [sym for sym, b_list in bars_by_sym.items() if len(b_list) >= 2]
    if len(win_start_in) != 10 or len(win_end_in) != 10:
        eff_start = (
            win_start_in
            if len(win_start_in) == 10
            else max(bars_by_sym[sym][0][0] for sym in populated_window_syms)
        )
        eff_end = (
            win_end_in
            if len(win_end_in) == 10
            else min(bars_by_sym[sym][-1][0] for sym in populated_window_syms)
        )
    else:
        eff_start = win_start_in
        eff_end = win_end_in

    if eff_start >= eff_end:
        return 0.0

    weighted_div = 0.0
    valid_weight = 0.0
    for sym in populated_eq_syms:
        sliced = [b for b in bars_by_sym[sym] if eff_start <= b[0] <= eff_end]
        y_sym = _compute_ticker_dividend_yield_from_bars(sliced)
        if y_sym is not None:
            w_sym = eq_weights[sym]
            weighted_div += w_sym * y_sym
            valid_weight += w_sym

    return float(weighted_div / valid_weight) if valid_weight > 0.0 else 0.0


def _resolve_badge_equity_sleeves(
    badge: Mapping[str, Any],
    resolved_basis_id: str,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Resolves sleeve dictionaries `[{"ticker": ..., "target_weight_pct": ...}]` for `badge`."""
    raw_sleeves = badge.get("sleeves")
    if isinstance(raw_sleeves, (list, tuple)) and raw_sleeves:
        return [dict(s) for s in raw_sleeves if isinstance(s, Mapping)]

    if resolved_basis_id in MODEL_PORTFOLIOS:
        return [dict(s) for s in MODEL_PORTFOLIOS[resolved_basis_id].get("sleeves", ())]

    resolved_path = Path(db_path) if db_path is not None else get_default_db_path()
    if resolved_path.is_file() and resolved_path.stat().st_size > 0:
        from ebenezer.db.connection import get_db_connection

        if resolved_basis_id == "target_strategy":
            with get_db_connection(db_path=resolved_path, write=False) as conn:
                has_ps = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='portfolio_sleeves'"
                ).fetchone()
                if has_ps is not None:
                    ps_rows = conn.execute(
                        """
                        SELECT ticker, target_weight_pct
                        FROM portfolio_sleeves
                        WHERE target_weight_pct > 0
                        ORDER BY sort_order ASC, id ASC
                        """
                    ).fetchall()
                    if ps_rows:
                        return [
                            {
                                "ticker": str(r["ticker"]).strip().upper(),
                                "target_weight_pct": float(r["target_weight_pct"]),
                            }
                            for r in ps_rows
                        ]

        if resolved_basis_id in ("actual_register", "actual_holdings", "target_strategy"):
            from ebenezer.db.buckets_and_history import compute_portfolio_buckets

            with get_db_connection(db_path=resolved_path, write=False) as conn:
                has_accts = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='accounts'"
                ).fetchone()
            if has_accts is not None:
                b_res = compute_portfolio_buckets(db_path=resolved_path)
                td = b_res.get("ticker_dollars") or {}
                if td:
                    return [
                        {"ticker": str(sym).strip().upper(), "target_weight_pct": float(val)}
                        for sym, val in td.items()
                        if float(val or 0.0) > 0.0 and str(sym).strip().upper() != "CASH"
                    ]
    return []


def _compute_sleeves_allocation_pct(
    sleeves: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, float]]:
    from ebenezer.ticker_metadata import infer_ticker_asset_class

    s_w = b_w = c_w = 0.0
    for s in sleeves:
        sym = str(s.get("ticker") or "").strip().upper()
        w = max(0.0, float(s.get("target_weight_pct", s.get("weight", 0.0)) or 0.0))
        if not sym or w <= 0.0:
            continue
        cls = infer_ticker_asset_class(sym, s.get("asset_class"))
        if cls == ASSET_CLASS_BOND:
            b_w += w
        elif cls == ASSET_CLASS_CASH:
            c_w += w
        else:
            s_w += w
    tot = s_w + b_w + c_w
    if tot <= 1e-12:
        return None
    return {
        DecumulationKeys.STOCK_PCT: (s_w / tot) * 100.0,
        DecumulationKeys.BOND_PCT: (b_w / tot) * 100.0,
        DecumulationKeys.CASH_PCT: (c_w / tot) * 100.0,
    }


def resolve_default_lifecycle_location_inputs(
    profile: Mapping[str, Any],
    buckets: Mapping[str, Any],
    *,
    effectively_retired: bool,
    working_allocation: Optional[Dict[str, float]] = None,
    retirement_allocation: Optional[Dict[str, float]] = None,
    working_equity_dividend_yield: Optional[float] = None,
    retirement_equity_dividend_yield: Optional[float] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[
    Optional[Dict[str, float]],
    Optional[Dict[str, float]],
    Optional[float],
    Optional[float],
]:
    """
    Resolves `(working_allocation, retirement_allocation, working_equity_dividend_yield, retirement_equity_dividend_yield)`
    from `db_path` whenever omitted by standalone callers of `simulate_retirement_decumulation` /
    `simulate_lifecycle_trajectories`, preserving exact `$0.00` parity with `snapshot_sync.py`.
    """
    if (
        db_path is None
        or (
            working_allocation is not None
            and retirement_allocation is not None
            and working_equity_dividend_yield is not None
            and retirement_equity_dividend_yield is not None
        )
    ):
        return (
            working_allocation,
            retirement_allocation,
            working_equity_dividend_yield,
            retirement_equity_dividend_yield,
        )

    resolved_path = Path(db_path)
    if not resolved_path.is_file() or resolved_path.stat().st_size <= 0:
        return (
            working_allocation,
            retirement_allocation,
            working_equity_dividend_yield,
            retirement_equity_dividend_yield,
        )

    from ebenezer.db.connection import get_db_connection

    work_sleeves: List[Dict[str, Any]] = []
    saved_by_id: Dict[int, List[Dict[str, Any]]] = {}
    with get_db_connection(db_path=resolved_path, write=False) as conn:
        has_ps = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='portfolio_sleeves'"
        ).fetchone()
        if has_ps is not None:
            ps_rows = conn.execute(
                """
                SELECT ticker, target_weight_pct
                FROM portfolio_sleeves
                WHERE portfolio_id = ?
                  AND target_weight_pct > 0
                ORDER BY sort_order ASC, id ASC
                """,
                (PRIMARY_PORTFOLIO_ID,),
            ).fetchall()
            work_sleeves = [
                {
                    "ticker": str(r["ticker"]).strip().upper(),
                    "target_weight_pct": float(r["target_weight_pct"]),
                }
                for r in ps_rows
            ]
        has_ss = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='saved_strategies'"
        ).fetchone()
        if has_ss is not None:
            for sr in conn.execute("SELECT id, sleeves_json FROM saved_strategies").fetchall():
                try:
                    parsed_s = json.loads(str(sr["sleeves_json"] or "[]"))
                except (ValueError, TypeError):
                    parsed_s = []
                if isinstance(parsed_s, list) and parsed_s:
                    saved_by_id[int(sr["id"])] = [
                        dict(it) for it in parsed_s if isinstance(it, Mapping)
                    ]

    if not work_sleeves:
        td = buckets.get("ticker_dollars") or {}
        cash_b = max(0.0, float(buckets.get(DecumulationKeys.CASH_BAL, 0.0) or 0.0))
        reg_items: List[Dict[str, Any]] = [
            {"ticker": str(sym).strip().upper(), "target_weight_pct": float(val)}
            for sym, val in td.items()
            if float(val or 0.0) > 0.0 and str(sym).strip().upper() != "CASH"
        ]
        if cash_b > 0.0:
            reg_items.append({"ticker": "CASH", "target_weight_pct": cash_b})
        tot_reg = sum(float(x["target_weight_pct"]) for x in reg_items)
        if tot_reg > 0.0:
            work_sleeves = [
                {
                    "ticker": x["ticker"],
                    "target_weight_pct": (float(x["target_weight_pct"]) / tot_reg) * 100.0,
                }
                for x in reg_items
            ]

    raw_ret_basis = str(profile.get("retirement_return_basis", "auto") or "auto").strip()
    if raw_ret_basis == "auto":
        resolved_ret_id = "target_strategy" if effectively_retired else "classic_60_40"
    elif raw_ret_basis in MODEL_PORTFOLIOS or raw_ret_basis == "target_strategy":
        resolved_ret_id = raw_ret_basis
    elif raw_ret_basis.startswith("saved:"):
        try:
            sid = int(raw_ret_basis.split(":", 1)[1])
        except ValueError:
            sid = -1
        resolved_ret_id = f"saved:{sid}" if sid in saved_by_id else (
            "target_strategy" if effectively_retired else "classic_60_40"
        )
    else:
        resolved_ret_id = "target_strategy" if effectively_retired else "classic_60_40"

    if resolved_ret_id in MODEL_PORTFOLIOS:
        ret_sleeves = [dict(s) for s in MODEL_PORTFOLIOS[resolved_ret_id].get("sleeves", ())]
    elif resolved_ret_id.startswith("saved:"):
        ret_sleeves = list(saved_by_id.get(int(resolved_ret_id.split(":", 1)[1]), work_sleeves))
    else:
        ret_sleeves = list(work_sleeves)

    out_w_alloc = (
        working_allocation
        if working_allocation is not None
        else _compute_sleeves_allocation_pct(work_sleeves)
    )
    out_r_alloc = (
        retirement_allocation
        if retirement_allocation is not None
        else _compute_sleeves_allocation_pct(ret_sleeves)
    )
    out_w_div = (
        working_equity_dividend_yield
        if working_equity_dividend_yield is not None
        else (
            compute_empirical_equity_dividend_yield(work_sleeves, db_path=resolved_path)
            if work_sleeves
            else 0.0
        )
    )
    out_r_div = (
        retirement_equity_dividend_yield
        if retirement_equity_dividend_yield is not None
        else (
            compute_empirical_equity_dividend_yield(ret_sleeves, db_path=resolved_path)
            if ret_sleeves
            else 0.0
        )
    )
    return out_w_alloc, out_r_alloc, out_w_div, out_r_div


def build_basis_assumptions_from_badge(
    badge: Mapping[str, Any],
    inflation_rate_dec: float,
    *,
    is_configured: bool = True,
    fixed_income: Optional[FixedIncomeSleeveAssumptions] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> BasisAssumptions:
    """
    Constructs `BasisAssumptions` from a portfolio/retirement `sample_basis_badge`, preferring
    exact unrounded `raw_*` fields produced by `portfolio_engine` so downstream simulations
    never suffer intermediate percentage rounding drift.
    """
    raw_hist_cagr = badge.get("raw_historical_cagr_dec")
    if raw_hist_cagr is None:
        raw_hist_cagr = float(badge.get("historical_cagr_pct", 0.0)) / 100.0
    else:
        raw_hist_cagr = float(raw_hist_cagr)

    raw_vol = badge.get("raw_volatility_dec")
    if raw_vol is None:
        raw_vol = float(badge.get("historical_volatility_sigma_pct", 0.0)) / 100.0
    else:
        raw_vol = float(raw_vol)

    raw_eff_nom = badge.get("raw_effective_nominal_cagr_dec")
    if raw_eff_nom is None:
        raw_eff_nom = float(badge.get("effective_projection_cagr_pct", 0.0)) / 100.0
    else:
        raw_eff_nom = float(raw_eff_nom)

    raw_delta = badge.get("raw_return_haircut_delta_dec")
    if raw_delta is None:
        raw_delta = float(badge.get("applied_return_haircut_pct", 0.0)) / 100.0
    else:
        raw_delta = float(raw_delta)

    inf_clean = max(CALC_MIN_INFLATION_RATE, float(inflation_rate_dec))
    raw_eff_real = badge.get("raw_effective_real_return_dec")
    if raw_eff_real is None:
        raw_eff_real = (1.0 + raw_eff_nom) / (1.0 + inf_clean) - 1.0
    else:
        raw_eff_real = float(raw_eff_real)

    eff_real_valid, vol_valid = validate_physical_return_and_volatility(raw_eff_real, raw_vol)
    alloc_in = badge.get("allocation") or {}
    s_pct = float(alloc_in.get(DecumulationKeys.STOCK_PCT, 0.0))
    b_pct = float(alloc_in.get(DecumulationKeys.BOND_PCT, 0.0))
    c_pct = float(alloc_in.get(DecumulationKeys.CASH_PCT, 0.0))
    alloc_clean = {
        DecumulationKeys.STOCK_PCT: s_pct,
        DecumulationKeys.BOND_PCT: b_pct,
        DecumulationKeys.CASH_PCT: c_pct,
    }
    resolved_id = str(badge.get("resolved_basis_id", badge.get("basis_id", "target_strategy")))

    raw_eq_div = badge.get("raw_equity_dividend_yield_dec")
    if raw_eq_div is not None:
        eq_div_dec = max(0.0, float(raw_eq_div))
    elif s_pct > 1e-6 and bool(is_configured):
        sleeves_for_div = _resolve_badge_equity_sleeves(badge, resolved_id, db_path=db_path)
        eq_div_dec = compute_empirical_equity_dividend_yield(
            sleeves_for_div,
            start_date="",
            end_date=str(badge.get("end_date", "") or ""),
            db_path=db_path,
        )
    else:
        eq_div_dec = 0.0

    r_bond_dec = fixed_income.bond_real_return_dec if fixed_income is not None else 0.0
    r_cash_dec = fixed_income.cash_real_return_dec if fixed_income is not None else 0.0
    eq_real_dec = compute_implied_equity_real_return(
        r_portfolio=eff_real_valid,
        w_stock=s_pct / 100.0,
        w_bond=b_pct / 100.0,
        w_cash=c_pct / 100.0,
        r_bond=r_bond_dec,
        r_cash=r_cash_dec,
    )

    return BasisAssumptions(
        basis_id=str(badge.get("basis_id", "target_strategy")),
        resolved_basis_id=resolved_id,
        basis_label=str(badge.get("basis_label", "Target Portfolio Strategy")),
        is_configured=bool(is_configured),
        historical_nominal_cagr_dec=raw_hist_cagr,
        historical_volatility_dec=vol_valid,
        return_haircut_label=str(badge.get("applied_return_haircut_label", "0%")),
        return_haircut_mode=str(badge.get("applied_return_haircut_mode", "none")),
        return_haircut_delta_dec=raw_delta,
        effective_nominal_cagr_dec=raw_eff_nom,
        inflation_rate_dec=inf_clean,
        effective_real_return_dec=eff_real_valid,
        allocation=alloc_clean,
        sample_basis_badge=dict(badge),
        equity_dividend_yield_dec=eq_div_dec,
        equity_real_return_dec=eq_real_dec,
    )


def _compute_price_sleeve_stats(
    ticker: str,
    dates: list[str],
    closes: np.ndarray,
) -> Tuple[float, float, str]:
    """Computes full-precision nominal CAGR (decimal), annualized log-vol (%), and window string."""
    if len(closes) < 30 or closes[0] <= 0.0:
        raise ValueError(
            f"Fixed-income sleeve ticker '{ticker}' has insufficient empirical price history "
            f"({len(closes)} days; minimum 30)."
        )
    # Intentional simplification (<1% impact): BND and BIL fixed-income history annualizes via
    # bar_count / 252.0 trading days rather than calendar days / 365.25 (-0.31 bps on BND, -0.17 bps on BIL).
    yrs = max(1.0 / TRADING_DAYS_PER_YEAR, len(closes) / float(TRADING_DAYS_PER_YEAR))
    nom_cagr_dec = calculate_cagr(float(closes[-1]), float(closes[0]), yrs)
    vol_pct = calculate_annualized_volatility(closes, TRADING_DAYS_PER_YEAR)
    window = f"{dates[0]} – {dates[-1]} ({yrs:.1f} yrs)"
    return float(nom_cagr_dec), float(vol_pct), window


def _compute_yield_index_stats(
    ticker: str,
    dates: list[str],
    yields_pct: np.ndarray,
) -> Tuple[float, str]:
    """Computes full-sample historical mean yield (%) and window string for `^TNX` / `^IRX`."""
    if len(yields_pct) < 30:
        raise ValueError(
            f"Treasury yield ticker '{ticker}' has insufficient empirical history "
            f"({len(yields_pct)} days; minimum 30)."
        )
    mean_pct = max(0.0, float(np.mean(yields_pct)))
    yrs = max(1.0 / TRADING_DAYS_PER_YEAR, len(yields_pct) / float(TRADING_DAYS_PER_YEAR))
    window = f"{dates[0]} – {dates[-1]} ({yrs:.1f} yrs)"
    return mean_pct, window


def _compute_raw_fixed_income_from_offline_bundle() -> Dict[str, Any]:
    """Computes empirical `BND`/`BIL` and `^TNX`/`^IRX` stats from the active offline EOD bundle."""
    from ebenezer.market_data import get_offline_eod_bundle

    offline_bundle = get_offline_eod_bundle()
    if offline_bundle is None:
        raise ValueError(
            "Fixed-income closing market prices ('BND', 'BIL', '^TNX', '^IRX') have not been downloaded yet."
        )
    tickers_map = offline_bundle.get("tickers", {})
    cache_key: Tuple[Any, ...] = (
        "__offline_bundle__",
        tuple(
            (sym, len(tickers_map.get(sym) or ()), str((tickers_map.get(sym) or [[""]])[-1][0]))
            for sym in _EMPIRICAL_FI_TICKERS
        ),
    )
    with _EMPIRICAL_FI_LOCK:
        cached = _EMPIRICAL_FI_CACHE.get(cache_key)
        if cached is not None:
            return cached

    raw_out: Dict[str, Any] = {}

    for sym, cagr_k, vol_k, win_k in (
        (EMPIRICAL_BOND_SLEEVE_TICKER, "bnd_nom_cagr_dec", "bnd_vol_pct", "bnd_window"),
        (EMPIRICAL_CASH_SLEEVE_TICKER, "bil_nom_cagr_dec", "bil_vol_pct", "bil_window"),
    ):
        bars = tickers_map.get(sym) or []
        dates: list[str] = []
        vals: list[float] = []
        for bar in bars:
            op = float(bar[1])
            acl = float(bar[3])
            if op > 0.0 and acl > 0.0 and math.isfinite(acl):
                dates.append(str(bar[0]))
                vals.append(acl)
        nom_cagr_dec, vol_pct, window = _compute_price_sleeve_stats(
            sym, dates, np.asarray(vals, dtype=float)
        )
        raw_out[cagr_k] = nom_cagr_dec
        raw_out[vol_k] = vol_pct
        raw_out[win_k] = window

    for sym, mean_k, win_k in (
        (EMPIRICAL_BOND_YIELD_TICKER, "tnx_mean_pct", "tnx_window"),
        (EMPIRICAL_CASH_YIELD_TICKER, "irx_mean_pct", "irx_window"),
    ):
        bars = tickers_map.get(sym) or []
        dates_y: list[str] = []
        vals_y: list[float] = []
        for bar in bars:
            acl = float(bar[3])
            if math.isfinite(acl):
                dates_y.append(str(bar[0]))
                vals_y.append(acl)
        mean_pct, window = _compute_yield_index_stats(
            sym, dates_y, np.asarray(vals_y, dtype=float)
        )
        raw_out[mean_k] = mean_pct
        raw_out[win_k] = window

    with _EMPIRICAL_FI_LOCK:
        if len(_EMPIRICAL_FI_CACHE) >= _EMPIRICAL_FI_CACHE_MAXSIZE:
            _EMPIRICAL_FI_CACHE.clear()
        _EMPIRICAL_FI_CACHE[cache_key] = raw_out
    return raw_out


def _query_db_fi_signature(conn: sqlite3.Connection) -> Dict[str, Tuple[int, str, str, float]]:
    """Returns per-ticker `(count, min_date, max_date, rounded_sum)` signature from `market_prices`."""
    rows = conn.execute(
        """
        SELECT ticker, COUNT(*) AS cnt, MIN(price_date) AS min_dt,
               MAX(price_date) AS max_dt, SUM(adj_close) AS sum_adj
        FROM market_prices
        WHERE ticker IN ('BND', 'BIL', '^TNX', '^IRX')
          AND COALESCE(source, 'eod') = 'eod'
        GROUP BY ticker
        """
    ).fetchall()
    sig: Dict[str, Tuple[int, str, str, float]] = {}
    for r in rows:
        t = str(r["ticker"]).upper()
        cnt = int(r["cnt"] or 0)
        min_dt = str(r["min_dt"] or "")
        max_dt = str(r["max_dt"] or "")
        sum_adj = round(float(r["sum_adj"] or 0.0), 4)
        sig[t] = (cnt, min_dt, max_dt, sum_adj)
    return sig


def _load_empirical_fixed_income_raw(
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Loads and caches empirical fixed-income sleeve stats (`BND`, `BIL`) and full-sample
    Treasury yield means (`^TNX`, `^IRX`) from SQLite `market_prices` (auto-seeding when
    needed), or directly from the bundled EOD dataset when no SQLite database exists yet.
    """
    resolved_path = Path(db_path) if db_path is not None else get_default_db_path()
    if not resolved_path.is_file() or resolved_path.stat().st_size == 0:
        return _compute_raw_fixed_income_from_offline_bundle()

    from ebenezer.db.connection import get_db_connection
    from ebenezer.market_data import (
        ensure_market_data_seeded,
        is_offline_market_mode,
        seed_offline_market_data_if_available,
    )

    with get_db_connection(db_path=resolved_path, write=False) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_prices'"
        ).fetchone()
        if not has_table:
            return _compute_raw_fixed_income_from_offline_bundle()
        sig = _query_db_fi_signature(conn)

    if any(sig.get(t, (0, "", "", 0.0))[0] < 30 for t in _EMPIRICAL_FI_TICKERS):
        if is_offline_market_mode():
            seed_offline_market_data_if_available(
                db_path=resolved_path, extra_tickers=list(_EMPIRICAL_FI_TICKERS)
            )
        else:
            ensure_market_data_seeded(
                db_path=resolved_path, extra_tickers=list(_EMPIRICAL_FI_TICKERS)
            )
        with get_db_connection(db_path=resolved_path, write=False) as conn:
            sig = _query_db_fi_signature(conn)

    sig_tuple = tuple((t, sig.get(t, (0, "", "", 0.0))) for t in _EMPIRICAL_FI_TICKERS)
    cache_key: Tuple[Any, ...] = (str(resolved_path.resolve()), sig_tuple)
    with _EMPIRICAL_FI_LOCK:
        cached = _EMPIRICAL_FI_CACHE.get(cache_key)
        if cached is not None:
            return cached

    with get_db_connection(db_path=resolved_path, write=False) as conn:
        rows = conn.execute(
            """
            SELECT ticker, price_date, open_price, adj_close
            FROM market_prices
            WHERE ticker IN ('BND', 'BIL', '^TNX', '^IRX')
              AND COALESCE(source, 'eod') = 'eod'
            ORDER BY price_date ASC
            """
        ).fetchall()

    sleeve_dates: Dict[str, list[str]] = {
        EMPIRICAL_BOND_SLEEVE_TICKER: [],
        EMPIRICAL_CASH_SLEEVE_TICKER: [],
    }
    sleeve_vals: Dict[str, list[float]] = {
        EMPIRICAL_BOND_SLEEVE_TICKER: [],
        EMPIRICAL_CASH_SLEEVE_TICKER: [],
    }
    yield_dates: Dict[str, list[str]] = {
        EMPIRICAL_BOND_YIELD_TICKER: [],
        EMPIRICAL_CASH_YIELD_TICKER: [],
    }
    yield_vals: Dict[str, list[float]] = {
        EMPIRICAL_BOND_YIELD_TICKER: [],
        EMPIRICAL_CASH_YIELD_TICKER: [],
    }

    for r in rows:
        sym = str(r["ticker"]).upper()
        dt = str(r["price_date"])
        op = float(r["open_price"])
        acl = float(r["adj_close"])
        if sym in sleeve_vals:
            if op > 0.0 and acl > 0.0 and math.isfinite(acl):
                sleeve_dates[sym].append(dt)
                sleeve_vals[sym].append(acl)
        elif sym in yield_vals:
            if math.isfinite(acl):
                yield_dates[sym].append(dt)
                yield_vals[sym].append(acl)

    bnd_nom_cagr_dec, bnd_vol_pct, bnd_window = _compute_price_sleeve_stats(
        EMPIRICAL_BOND_SLEEVE_TICKER,
        sleeve_dates[EMPIRICAL_BOND_SLEEVE_TICKER],
        np.asarray(sleeve_vals[EMPIRICAL_BOND_SLEEVE_TICKER], dtype=float),
    )
    bil_nom_cagr_dec, bil_vol_pct, bil_window = _compute_price_sleeve_stats(
        EMPIRICAL_CASH_SLEEVE_TICKER,
        sleeve_dates[EMPIRICAL_CASH_SLEEVE_TICKER],
        np.asarray(sleeve_vals[EMPIRICAL_CASH_SLEEVE_TICKER], dtype=float),
    )
    tnx_mean_pct, tnx_window = _compute_yield_index_stats(
        EMPIRICAL_BOND_YIELD_TICKER,
        yield_dates[EMPIRICAL_BOND_YIELD_TICKER],
        np.asarray(yield_vals[EMPIRICAL_BOND_YIELD_TICKER], dtype=float),
    )
    irx_mean_pct, irx_window = _compute_yield_index_stats(
        EMPIRICAL_CASH_YIELD_TICKER,
        yield_dates[EMPIRICAL_CASH_YIELD_TICKER],
        np.asarray(yield_vals[EMPIRICAL_CASH_YIELD_TICKER], dtype=float),
    )

    raw_out: Dict[str, Any] = {
        "bnd_nom_cagr_dec": bnd_nom_cagr_dec,
        "bnd_vol_pct": bnd_vol_pct,
        "bnd_window": bnd_window,
        "bil_nom_cagr_dec": bil_nom_cagr_dec,
        "bil_vol_pct": bil_vol_pct,
        "bil_window": bil_window,
        "tnx_mean_pct": tnx_mean_pct,
        "tnx_window": tnx_window,
        "irx_mean_pct": irx_mean_pct,
        "irx_window": irx_window,
    }
    with _EMPIRICAL_FI_LOCK:
        if len(_EMPIRICAL_FI_CACHE) >= _EMPIRICAL_FI_CACHE_MAXSIZE:
            _EMPIRICAL_FI_CACHE.clear()
        _EMPIRICAL_FI_CACHE[cache_key] = raw_out
    return raw_out


def resolve_fixed_income_assumptions(
    inflation_rate_dec: float = DEFAULT_INFLATION_RATE,
    db_path: Optional[Union[str, Path]] = None,
) -> FixedIncomeSleeveAssumptions:
    """
    Automatically derives market-grounded `FixedIncomeSleeveAssumptions` from bundled/SQLite
    empirical history (`BND`/`BIL` for real returns & continuous log-vol; `^TNX`/`^IRX`
    full-sample historical means for taxable ordinary bond/cash interest yields).
    """
    inf_clean = max(CALC_MIN_INFLATION_RATE, float(inflation_rate_dec))
    raw = _load_empirical_fixed_income_raw(db_path=db_path)
    bond_real_dec = (1.0 + float(raw["bnd_nom_cagr_dec"])) / (1.0 + inf_clean) - 1.0
    cash_real_dec = (1.0 + float(raw["bil_nom_cagr_dec"])) / (1.0 + inf_clean) - 1.0
    return FixedIncomeSleeveAssumptions(
        bond_real_return_pct=bond_real_dec * 100.0,
        bond_volatility_pct=float(raw["bnd_vol_pct"]),
        cash_real_return_pct=cash_real_dec * 100.0,
        cash_volatility_pct=float(raw["bil_vol_pct"]),
        inflation_rate_dec=inf_clean,
        bond_nominal_yield_pct=float(raw["tnx_mean_pct"]),
        cash_nominal_yield_pct=float(raw["irx_mean_pct"]),
        bond_ticker=EMPIRICAL_BOND_SLEEVE_TICKER,
        cash_ticker=EMPIRICAL_CASH_SLEEVE_TICKER,
        bond_window=str(raw["bnd_window"]),
        cash_window=str(raw["bil_window"]),
        bond_yield_ticker=EMPIRICAL_BOND_YIELD_TICKER,
        cash_yield_ticker=EMPIRICAL_CASH_YIELD_TICKER,
        bond_yield_window=str(raw["tnx_window"]),
        cash_yield_window=str(raw["irx_window"]),
    )


def resolve_fixed_income_assumptions_from_profile(
    profile: Mapping[str, Any],
    db_path: Optional[Union[str, Path]] = None,
) -> Tuple[FixedIncomeSleeveAssumptions, Dict[str, Any]]:
    """Resolves market-grounded `FixedIncomeSleeveAssumptions` and validated advanced params from `user_profile`."""
    adv = resolve_advanced_simulation_params(profile)
    raw_inf = profile.get(DecumulationKeys.INFLATION_RATE)
    inf_dec = max(
        CALC_MIN_INFLATION_RATE,
        float(DEFAULT_INFLATION_RATE if raw_inf is None else raw_inf),
    )
    fi = resolve_fixed_income_assumptions(inflation_rate_dec=inf_dec, db_path=db_path)
    return fi, adv


def build_plan_assumptions(
    profile: Mapping[str, Any],
    working_badge: Mapping[str, Any],
    retirement_badge: Mapping[str, Any],
    *,
    working_is_configured: bool = True,
    retirement_is_configured: bool = True,
    db_path: Optional[Union[str, Path]] = None,
) -> PlanAssumptions:
    """Builds the canonical `PlanAssumptions` object from `profile` and resolved basis badges."""
    fi, adv = resolve_fixed_income_assumptions_from_profile(profile, db_path=db_path)
    _, merged_strats = validate_and_merge_trend_strategies(
        profile.get(DecumulationKeys.TREND_STRATEGY_OVERRIDES), strict=False
    )
    raw_do_conv = profile.get(DecumulationKeys.DO_CONVERSIONS)
    do_conv = DEFAULT_DO_CONVERSIONS if raw_do_conv is None else bool(raw_do_conv)
    raw_ext_sb = profile.get(DecumulationKeys.EXTEND_SENIOR_BONUS)
    ext_sb = DEFAULT_EXTEND_SENIOR_BONUS if raw_ext_sb is None else bool(raw_ext_sb)
    opt_goal = normalize_optimization_goal(
        profile.get(DecumulationKeys.OPTIMIZATION_GOAL), strict=False
    )

    w_basis = build_basis_assumptions_from_badge(
        working_badge,
        fi.inflation_rate_dec,
        is_configured=working_is_configured,
        fixed_income=fi,
        db_path=db_path,
    )
    r_basis = build_basis_assumptions_from_badge(
        retirement_badge,
        fi.inflation_rate_dec,
        is_configured=retirement_is_configured,
        fixed_income=fi,
        db_path=db_path,
    )
    return PlanAssumptions(
        working_basis=w_basis,
        retirement_basis=r_basis,
        fixed_income=fi,
        inflation_rate_dec=fi.inflation_rate_dec,
        mc_runs=int(adv[DecumulationKeys.MC_RUNS]),
        mc_seed=DEFAULT_MC_SEED,
        slippage_rate_dec=float(adv[DecumulationKeys.SLIPPAGE_RATE_PCT]) / 100.0,
        do_conversions=do_conv,
        extend_senior_bonus=ext_sb,
        effective_investing_strategies=merged_strats,
        optimization_goal=opt_goal,
    )
