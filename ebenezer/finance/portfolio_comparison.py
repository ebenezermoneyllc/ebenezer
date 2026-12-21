"""
Multi-Portfolio Comparison, Allocation Drift, Preset/Basis Catalog & Backtest Series Builders.

Leaf comparison sub-engine (`ebenezer.finance.portfolio_engine -> ebenezer.finance.portfolio_comparison`)
with zero cyclic or deferred imports:
  - Target sleeve asset-class mix & rule summary formatters
  - Signal-adjusted allocation drift table (`build_allocation_drift_table`) & trade highlights
  - Full-cycle and zoomed backtest comparison series builders (`finalize_portfolio_comparison_stats`,
    `build_backtest_window_series`)
  - Preset / saved-strategy `Retirement Basis` selector (`resolve_retirement_return_basis_selection`)
  - Multi-portfolio comparison table, cold-boot cards, and wash-sale / actual-returns attachment builders
"""

from datetime import date, datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

import numpy as np

from ebenezer.config import (
    BACKTEST_INDEX_BASE_DOLLARS,
    DEFAULT_MARKET_POLL_INTERVAL,
    DEFAULT_RETIREMENT_RETURN_BASIS,
    DecumulationKeys,
    MODEL_PORTFOLIOS,
    PRIMARY_PORTFOLIO_ID,
    RETURN_HAIRCUT_LABELS,
    TRADING_DAYS_PER_YEAR,
    VALID_RETURN_HAIRCUTS,
    get_default_db_path,
)
from ebenezer.db.accounts_and_portfolios import list_saved_strategies
from ebenezer.db.connection import get_db_connection
from ebenezer.finance.actual_returns_engine import compute_actual_portfolio_returns
from ebenezer.finance.allocation_drift import (
    build_allocation_drift_table,
    build_trade_highlights,
    reconcile_row_tax_bucket_fields,
)
from ebenezer.finance.core import (
    calculate_annualized_volatility,
    calculate_cagr,
    calculate_drawdown,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_time_in_market,
)
from ebenezer.finance.corporate_action_guard import detect_suspect_corporate_actions
from ebenezer.finance.strategy_config import (
    build_model_portfolio_presets,
    format_short_rule_label,
    format_signal_status,
    format_trend_rule_label,
    normalize_portfolio_strategy_source,
    normalize_retirement_return_basis,
    normalize_trend_rule,
    resolve_sleeve_defensive_ticker,
    summarize_portfolio_rule_label,
    validate_and_merge_trend_strategies,
)
from ebenezer.finance.wash_sale_engine import compute_wash_sale_exposure
from ebenezer.ticker_metadata import (
    compute_sleeves_asset_allocation,
    load_ticker_metadata,
)

__all__ = [
    "attach_wash_sale_and_actual_returns_to_portfolios",
    "build_allocation_drift_table",
    "build_backtest_window_series",
    "build_cold_boot_portfolio_comparison",
    "build_synced_portfolio_comparison_entry",
    "build_trade_highlights",
    "compute_sleeves_asset_allocation",
    "finalize_portfolio_comparison_stats",
    "format_short_rule_label",
    "format_signal_status",
    "format_trend_rule_label",
    "model_portfolio_sleeves",
    "reconcile_row_tax_bucket_fields",
    "resolve_retirement_return_basis_selection",
    "resolve_sleeve_defensive_ticker",
    "summarize_portfolio_rule_label",
]



def compute_calendar_years_elapsed(eval_dates: List[str]) -> float:
    """Computes calendar years elapsed from first to last ISO date with a 1-day minimum floor."""
    if not eval_dates:
        raise ValueError("eval_dates cannot be empty.")
    start_d = date.fromisoformat(eval_dates[0][:10])
    end_d = date.fromisoformat(eval_dates[-1][:10])
    return max(1.0 / 365.25, float((end_d - start_d).days) / 365.25)


def finalize_portfolio_comparison_stats(
    *,
    name: str,
    weights_out: Dict[str, float],
    summary_rule_label: str,
    eval_dates: List[str],
    eval_ret: np.ndarray,
    eval_exp: np.ndarray,
    eval_rf_mean: float,
    limiting_sym: str,
    target_start_date: str,
    target_end_date: str,
    target_idx_slice: List[int],
    target_sampled_dates: List[str],
    is_target: bool = False,
) -> Dict[str, Any]:
    """
    Computes full-resolution daily `cagr`, `volatility_sigma`, `max_drawdown`, `sharpe_ratio`,
    `sortino_ratio`, and `time_in_market` alongside UI-sampled equity/drawdown/exposure curves.
    """
    if not eval_dates:
        raise ValueError("eval_dates cannot be empty.")
    n_eval = len(eval_dates)
    years_elapsed = compute_calendar_years_elapsed(eval_dates)
    eq_curve = np.ones(n_eval, dtype=float) * 100.0
    if n_eval > 1:
        eq_curve[1:] = 100.0 * np.cumprod(1.0 + eval_ret[1:])
    dd_curve = calculate_drawdown(eq_curve) * 100.0
    exp_pct_curve = np.clip(eval_exp, 0.0, 1.0) * 100.0

    cagr_dec = calculate_cagr(float(eq_curve[-1]), 100.0, years_elapsed)
    vol_pct = calculate_annualized_volatility(eq_curve, TRADING_DAYS_PER_YEAR)
    max_dd_dec = calculate_max_drawdown(eq_curve)
    sharpe = calculate_sharpe_ratio(
        eval_ret[1:] if n_eval > 1 else eval_ret,
        risk_free_rate=eval_rf_mean,
        periods_per_year=TRADING_DAYS_PER_YEAR,
    )
    sortino = calculate_sortino_ratio(
        eval_ret[1:] if n_eval > 1 else eval_ret,
        risk_free_rate=eval_rf_mean,
        periods_per_year=TRADING_DAYS_PER_YEAR,
    )
    tim_pct = calculate_time_in_market(eval_exp)

    if is_target:
        idx_slice = target_idx_slice
    else:
        eval_pos_by_date = {d: i for i, d in enumerate(eval_dates)}
        sampled_candidates = [d for d in target_sampled_dates if d in eval_pos_by_date]
        if not sampled_candidates or sampled_candidates[0] != eval_dates[0]:
            sampled_candidates = [eval_dates[0]] + sampled_candidates
        if sampled_candidates[-1] != eval_dates[-1]:
            sampled_candidates.append(eval_dates[-1])
        if len(sampled_candidates) < 2 and n_eval >= 2:
            b_stride = max(1, n_eval // 600)
            idx_slice = list(range(0, n_eval, b_stride))
            if idx_slice[-1] != n_eval - 1:
                idx_slice.append(n_eval - 1)
        else:
            idx_slice = [eval_pos_by_date[d] for d in sampled_candidates]

    is_truncated = (
        not is_target
        and (eval_dates[0] > target_start_date or eval_dates[-1] < target_end_date)
    )
    window_note = ""
    if not is_target:
        if eval_dates[0] > target_start_date:
            window_note = (
                f"Starts {eval_dates[0]} ({years_elapsed:.1f} yrs; limited by {limiting_sym})"
            )
        elif eval_dates[-1] < target_end_date:
            window_note = f"Ends {eval_dates[-1]} ({years_elapsed:.1f} yrs)"

    index_scale = BACKTEST_INDEX_BASE_DOLLARS / 100.0
    return {
        "name": name,
        "weights": weights_out,
        "trend_rule": summary_rule_label,
        "cagr": round(cagr_dec * 100.0, 2),
        "volatility_sigma": round(vol_pct, 2),
        "max_drawdown": round(max_dd_dec * 100.0, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "time_in_market": round(tim_pct, 1),
        "window_start": eval_dates[0],
        "window_end": eval_dates[-1],
        "sample_years": round(float(years_elapsed), 2),
        "limiting_ticker": limiting_sym,
        "is_truncated_window": bool(is_truncated),
        "window_note": window_note,
        "sampled_dates": [eval_dates[i] for i in idx_slice],
        "equity_curve": [round(float(eq_curve[i]), 2) for i in idx_slice],
        "growth_of_10000": [round(float(eq_curve[i]) * index_scale, 2) for i in idx_slice],
        "drawdown_curve": [round(float(dd_curve[i]), 2) for i in idx_slice],
        "exposure_curve": [round(float(exp_pct_curve[i]), 2) for i in idx_slice],
        "_raw_cagr_dec": float(cagr_dec),
        "_raw_vol_dec": float(vol_pct) / 100.0,
    }


def build_backtest_window_series(
    *,
    name: str,
    is_target: bool,
    weights_out: Dict[str, float],
    summary_rule_label: str,
    eval_dates: List[str],
    eval_ret: np.ndarray,
    eval_exp: np.ndarray,
    eval_rf_mean: float,
    limiting_sym: str,
    target_start_date: str,
    target_end_date: str,
) -> Dict[str, Any]:
    """Builds a full-resolution rebased `$10,000` backtest comparison series over `eval_dates`."""
    if not eval_dates:
        raise ValueError("eval_dates cannot be empty.")
    n_eval = len(eval_dates)
    years_elapsed = compute_calendar_years_elapsed(eval_dates)

    eq_curve = np.ones(n_eval, dtype=float) * BACKTEST_INDEX_BASE_DOLLARS
    if n_eval > 1:
        eq_curve[1:] = BACKTEST_INDEX_BASE_DOLLARS * np.cumprod(1.0 + eval_ret[1:])
    dd_curve = calculate_drawdown(eq_curve) * 100.0
    exp_pct_curve = np.clip(eval_exp, 0.0, 1.0) * 100.0

    cagr_dec = calculate_cagr(float(eq_curve[-1]), float(eq_curve[0]), years_elapsed)
    vol_pct = calculate_annualized_volatility(eq_curve, TRADING_DAYS_PER_YEAR)
    max_dd_dec = calculate_max_drawdown(eq_curve)
    ret_slice = eval_ret[1:] if n_eval > 1 else eval_ret
    sharpe = calculate_sharpe_ratio(
        ret_slice,
        risk_free_rate=eval_rf_mean,
        periods_per_year=TRADING_DAYS_PER_YEAR,
    )
    sortino = calculate_sortino_ratio(
        ret_slice,
        risk_free_rate=eval_rf_mean,
        periods_per_year=TRADING_DAYS_PER_YEAR,
    )
    tim_pct = calculate_time_in_market(np.clip(eval_exp, 0.0, 1.0))

    is_truncated = (
        not is_target
        and (eval_dates[0] > target_start_date or eval_dates[-1] < target_end_date)
    )
    return {
        "name": name,
        "is_target": bool(is_target),
        "weights": weights_out,
        "trend_rule": summary_rule_label,
        "window_start": eval_dates[0],
        "window_end": eval_dates[-1],
        "sample_years": round(float(years_elapsed), 2),
        "limiting_ticker": limiting_sym,
        "is_truncated_window": bool(is_truncated),
        "dates": list(eval_dates),
        "growth_of_10000": [round(float(v), 2) for v in eq_curve],
        "drawdown_pct": [round(float(v), 2) for v in dd_curve],
        "exposure_pct": [round(float(v), 2) for v in exp_pct_curve],
        "metrics": {
            "cagr": round(cagr_dec * 100.0, 2),
            "volatility_sigma": round(vol_pct, 2),
            "max_drawdown": round(max_dd_dec * 100.0, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "time_in_market": round(tim_pct, 1),
        },
    }


def model_portfolio_sleeves(spec_id: str) -> List[Dict[str, Any]]:
    """Returns Buy & Hold sleeves for a canonical `MODEL_PORTFOLIOS[spec_id]` template."""
    if spec_id not in MODEL_PORTFOLIOS:
        raise ValueError(f"Unknown model portfolio '{spec_id}'.")
    spec = MODEL_PORTFOLIOS[spec_id]
    return [
        {
            "ticker": str(s["ticker"]),
            "target_weight_pct": float(s["target_weight_pct"]),
            "trend_rule": "none",
        }
        for s in spec["sleeves"]
    ]


def resolve_retirement_return_basis_selection(
    retirement_return_basis: Optional[str] = DEFAULT_RETIREMENT_RETURN_BASIS,
    *,
    effectively_retired: bool = False,
    target_sleeves: Optional[List[Dict[str, Any]]] = None,
    saved_strategies: Optional[List[Dict[str, Any]]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Resolves `(basis_id, resolved_basis_id, basis_label, is_auto, used_deleted_saved_fallback, chosen_sleeves, options)`
    without requiring empirical EOD price history, so cold-boot UI dropdowns remain populated.
    """
    basis_id = normalize_retirement_return_basis(retirement_return_basis, strict=False)
    is_auto = basis_id == "auto"

    if saved_strategies is not None:
        raw_saved = list(saved_strategies)
    elif db_path is not None:
        raw_saved = list_saved_strategies(db_path=db_path)
    else:
        raw_saved = []

    parsed_saved: List[Dict[str, Any]] = []
    for st in raw_saved:
        if not isinstance(st, dict):
            continue
        sid = str(st.get("id") or "").strip()
        sname = str(st.get("name") or "").strip()
        sl_list = st.get("sleeves")
        if sl_list is None and st.get("sleeves_json"):
            try:
                sl_list = json.loads(str(st["sleeves_json"]))
            except Exception:
                sl_list = []
        if sid and sname and isinstance(sl_list, list) and sl_list:
            parsed_saved.append({"id": sid, "name": sname, "sleeves": sl_list})

    auto_opt_label = (
        "Auto (Target Portfolio Strategy — Retired)"
        if effectively_retired
        else "Auto (Classic 60/40 — Pre-Retirement)"
    )
    options: List[Dict[str, str]] = [{"id": "auto", "label": auto_opt_label}]
    for spec_id in (
        "classic_60_40",
        "boglehead_3_fund",
        "permanent_portfolio",
        "sp500_buy_hold",
    ):
        options.append(
            {
                "id": spec_id,
                "label": str(MODEL_PORTFOLIOS[spec_id]["option_label"]),
            }
        )
    options.append({"id": "target_strategy", "label": "Target Portfolio Strategy"})
    for st in parsed_saved:
        options.append({"id": f"saved:{st['id']}", "label": f"Saved: {st['name']}"})

    if is_auto:
        resolved_basis_id = "target_strategy" if effectively_retired else "classic_60_40"
    else:
        resolved_basis_id = basis_id

    used_deleted_saved_fallback = False
    chosen_sleeves: List[Dict[str, Any]]
    basis_label: str

    if resolved_basis_id.startswith("saved:"):
        want_sid = resolved_basis_id[6:]
        found_saved = next((st for st in parsed_saved if st["id"] == want_sid), None)
        if found_saved is not None:
            basis_label = f"Saved: {found_saved['name']}"
            chosen_sleeves = [
                {
                    "ticker": str(s["ticker"]).strip().upper(),
                    "target_weight_pct": float(s["target_weight_pct"]),
                    "trend_rule": normalize_trend_rule(str(s.get("trend_rule", "none")), strict=False),
                    "defensive_ticker": str(s.get("defensive_ticker") or "CASH").strip().upper() or "CASH",
                }
                for s in found_saved["sleeves"]
                if float(s.get("target_weight_pct", 0.0)) > 0.0
            ]
        else:
            used_deleted_saved_fallback = True
            resolved_basis_id = "classic_60_40"
            basis_label = str(MODEL_PORTFOLIOS["classic_60_40"]["basis_label"])
            chosen_sleeves = model_portfolio_sleeves("classic_60_40")
    elif resolved_basis_id == "target_strategy":
        cleaned_tgt = [
            {
                "ticker": str(s["ticker"]).strip().upper(),
                "target_weight_pct": float(s["target_weight_pct"]),
                "trend_rule": normalize_trend_rule(str(s.get("trend_rule", "none")), strict=False),
                "defensive_ticker": str(s.get("defensive_ticker") or "CASH").strip().upper() or "CASH",
            }
            for s in (target_sleeves or [])
            if float(s.get("target_weight_pct", 0.0)) > 0.0
        ]
        chosen_sleeves = cleaned_tgt
        basis_label = "Target Portfolio Strategy" if cleaned_tgt else "No Target Sleeves Configured"
    else:
        spec_key = resolved_basis_id if resolved_basis_id in MODEL_PORTFOLIOS else "classic_60_40"
        spec = MODEL_PORTFOLIOS[spec_key]
        resolved_basis_id = str(spec["id"])
        basis_label = str(spec["basis_label"])
        chosen_sleeves = model_portfolio_sleeves(spec_key)

    return {
        "basis_id": basis_id,
        "resolved_basis_id": resolved_basis_id,
        "basis_label": basis_label,
        "is_auto": is_auto,
        "used_deleted_saved_fallback": used_deleted_saved_fallback,
        "chosen_sleeves": chosen_sleeves,
        "options": options,
    }


def build_cold_boot_portfolio_comparison(
    resolved_inputs: List[Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], bool]],
    *,
    active_sweep: str,
    return_haircut_label: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Constructs `0`-EOD cold-boot (`requires_initial_eod_sync: True`) multi-portfolio comparison
    entries, per-portfolio payloads, and `primary_eval` without network or EOD price dependencies.
    """
    clean_hc = return_haircut_label if return_haircut_label in VALID_RETURN_HAIRCUTS else "0%"
    presets_list = list(build_model_portfolio_presets().values())
    empty_cone = {
        "requires_initial_eod_sync": True,
        "years": [],
        "p10": [],
        "p25": [],
        "p50": [],
        "p75": [],
        "p90": [],
    }
    portfolios_comparison: List[Dict[str, Any]] = []
    portfolios_data: Dict[str, Dict[str, Any]] = {}
    primary_eval: Optional[Dict[str, Any]] = None

    for p, p_bucket, eff_sleeves, is_user_def in resolved_inputs:
        pid = str(p["id"])
        p_liq = max(0.0, float(p_bucket.get("liquid_balance", 0.0)))
        raw_tc_d = p_bucket.get("today_change_dollars")
        raw_tc_p = p_bucket.get("today_change_pct")
        tc_d = None if raw_tc_d is None else float(raw_tc_d)
        tc_p = None if raw_tc_p is None else float(raw_tc_p)

        eff_actual_reg_weights = (
            p_bucket.get("actual_register_weights")
            if p_bucket.get("actual_register_weights") is not None
            else {}
        )
        allocation_drift = build_allocation_drift_table(
            sleeves=eff_sleeves,
            latest_signals={},
            rule_details_map={},
            actual_register_weights=eff_actual_reg_weights,
            ticker_dollars=p_bucket.get("ticker_dollars", {}),
            liquid_net_worth=p_liq,
            is_user_defined=is_user_def or bool(eff_sleeves),
            prev_signals={},
            ticker_dollars_by_bucket=p_bucket.get("ticker_dollars_by_bucket"),
            defensive_sweep_ticker=active_sweep,
        )
        user_rule_summary = (
            summarize_portfolio_rule_label(eff_sleeves) if eff_sleeves else "Not Configured"
        )
        sample_basis_badge = {
            "requires_initial_eod_sync": True,
            "basis_id": "target_strategy",
            "resolved_basis_id": "target_strategy",
            "basis_label": (
                "Target Portfolio Strategy" if eff_sleeves else "No Target Sleeves Configured"
            ),
            "is_unfunded": not bool(eff_sleeves),
            "window_label": "Closing prices not yet downloaded",
            "start_date": "",
            "end_date": "",
            "sample_years": 0.0,
            "limiting_ticker": "UNSYNCED",
            "historical_cagr_pct": None,
            "historical_volatility_sigma_pct": None,
            "applied_return_haircut_label": clean_hc,
            "applied_return_haircut_mode": "none",
            "applied_return_haircut_display": RETURN_HAIRCUT_LABELS["0%"],
            "applied_return_haircut_pct": None,
            "effective_projection_cagr_pct": None,
            "effective_real_return_pct": None,
            "raw_historical_cagr_dec": None,
            "raw_volatility_dec": None,
            "raw_return_haircut_delta_dec": None,
            "raw_effective_nominal_cagr_dec": None,
            "raw_effective_real_return_dec": None,
            "trend_rule": user_rule_summary,
            "defensive_sweep_ticker": active_sweep,
            "allocation": compute_sleeves_asset_allocation(eff_sleeves),
        }
        target_sleeves_out = [
            {
                "ticker": s["ticker"],
                "raw_defensive_ticker": str(s.get("defensive_ticker") or "").strip().upper(),
                "defensive_ticker": resolve_sleeve_defensive_ticker(
                    s,
                    active_sweep,
                    "none"
                    if s["ticker"] in ("CASH", "BIL")
                    else normalize_trend_rule(s["trend_rule"], strict=False),
                ),
                "target_weight_pct": round(float(s["target_weight_pct"]), 2),
                "trend_rule": normalize_trend_rule(s["trend_rule"], strict=False),
                "trend_rule_label": format_trend_rule_label(s["trend_rule"]),
                "rule_details": "",
                "prev_signal": 1.0,
                "prev_signal_pct": 100.0,
                "latest_signal": 1.0,
                "latest_signal_pct": 100.0,
                "signal_changed_today": False,
                "delta_exposure_pct": 0.0,
            }
            for s in eff_sleeves
        ]
        p_strat_src = normalize_portfolio_strategy_source(p.get("strategy_source"), strict=False)
        p_eval = {
            "requires_initial_eod_sync": True,
            "is_unconfigured_portfolio": not bool(eff_sleeves),
            "strategy_source": p_strat_src,
            "defensive_sweep_ticker": active_sweep,
            "sample_basis_badge": sample_basis_badge,
            "target_sleeves": target_sleeves_out,
            "strategy_presets": presets_list,
            "allocation_drift": allocation_drift,
            "trade_highlights": [],
            "portfolios": [],
            "monte_carlo_actual": dict(empty_cone),
            "monte_carlo_classic_60_40": dict(empty_cone),
            "backtestable_tickers": list(p_bucket.get("backtestable_tickers") or []),
        }
        comp_entry = {
            "id": pid,
            "name": str(p["name"]),
            "strategy_source": p_strat_src,
            "is_primary": bool(p.get("is_primary")),
            "sort_order": int(p.get("sort_order", 0)),
            "version": int(p.get("version", 1)),
            "requires_initial_eod_sync": True,
            "account_ids": (
                list(p_bucket["account_ids"])
                if "account_ids" in p_bucket
                else list(p.get("account_ids") or [])
            ),
            "trad_bal": float(p_bucket.get("trad_bal", 0.0)),
            "roth_bal": float(p_bucket.get("roth_bal", 0.0)),
            "hsa_bal": float(p_bucket.get("hsa_bal", 0.0)),
            "taxable_bal": float(p_bucket.get("taxable_bal", 0.0)),
            "cash_bal": float(p_bucket.get("cash_bal", 0.0)),
            "invested_value": float(p_bucket.get("invested_value", 0.0)),
            "liquid_balance": p_liq,
            "total_cost_basis": float(p_bucket.get("total_cost_basis", 0.0)),
            "today_change_dollars": tc_d,
            "today_change_pct": tc_p,
            "total_unrealized_gain": float(p_bucket.get("total_unrealized_gain", 0.0)),
            "total_unrealized_gain_pct": float(p_bucket.get("total_unrealized_gain_pct", 0.0)),
            "overall_allocation": p_bucket.get(
                "overall_allocation",
                {"stock_pct": 0.0, "bond_pct": 0.0, "cash_pct": 100.0},
            ),
            "trend_rule": user_rule_summary,
            "cagr": None,
            "volatility_sigma": None,
            "max_drawdown": None,
            "sharpe_ratio": None,
            "sortino_ratio": None,
            "time_in_market": None,
            "sample_years": 0.0,
            "window_start": "",
            "window_end": "",
            "limiting_ticker": "UNSYNCED",
            "trade_highlights_count": 0,
        }
        portfolios_comparison.append(comp_entry)
        portfolios_data[pid] = {
            **p_eval,
            "id": pid,
            "name": str(p["name"]),
            "strategy_source": p_strat_src,
            "is_primary": bool(p.get("is_primary")),
            "sort_order": int(p.get("sort_order", 0)),
            "version": int(p.get("version", 1)),
            "account_ids": comp_entry["account_ids"],
            "liquid_balance": p_liq,
            "invested_value": comp_entry["invested_value"],
            "today_change_dollars": tc_d,
            "today_change_pct": tc_p,
            "total_unrealized_gain": comp_entry["total_unrealized_gain"],
            "total_unrealized_gain_pct": comp_entry["total_unrealized_gain_pct"],
            "overall_allocation": comp_entry["overall_allocation"],
            "positions": list(p_bucket.get("positions") or []),
            "backtestable_tickers": list(p_bucket.get("backtestable_tickers") or []),
        }
        if pid == PRIMARY_PORTFOLIO_ID or (primary_eval is None and bool(p.get("is_primary"))):
            primary_eval = p_eval

    return portfolios_comparison, portfolios_data, primary_eval


def build_synced_portfolio_comparison_entry(
    port: Dict[str, Any],
    p_bucket: Dict[str, Any],
    p_eval: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Builds `(comp_entry, portfolio_data_entry)` for an EOD-synced Named Tracked Portfolio."""
    pid = str(port["id"])
    p_liq = max(0.0, float(p_bucket.get("liquid_balance", 0.0)))
    raw_tc_d = p_bucket.get("today_change_dollars")
    raw_tc_p = p_bucket.get("today_change_pct")
    tc_d = None if raw_tc_d is None else float(raw_tc_d)
    tc_p = None if raw_tc_p is None else float(raw_tc_p)
    target_row = p_eval["portfolios"][0]
    p_strat_src = normalize_portfolio_strategy_source(
        port.get("strategy_source", p_eval.get("strategy_source", "")),
        strict=False,
    )
    comp_entry = {
        "id": pid,
        "name": str(port["name"]),
        "strategy_source": p_strat_src,
        "is_primary": bool(port.get("is_primary")),
        "sort_order": int(port.get("sort_order", 0)),
        "version": int(port.get("version", 1)),
        "requires_initial_eod_sync": False,
        "account_ids": (
            list(p_bucket["account_ids"])
            if "account_ids" in p_bucket
            else list(port.get("account_ids") or [])
        ),
        "trad_bal": float(p_bucket.get("trad_bal", 0.0)),
        "roth_bal": float(p_bucket.get("roth_bal", 0.0)),
        "hsa_bal": float(p_bucket.get("hsa_bal", 0.0)),
        "taxable_bal": float(p_bucket.get("taxable_bal", 0.0)),
        "cash_bal": float(p_bucket.get("cash_bal", 0.0)),
        "invested_value": float(p_bucket.get("invested_value", 0.0)),
        "liquid_balance": p_liq,
        "total_cost_basis": float(p_bucket.get("total_cost_basis", 0.0)),
        "today_change_dollars": tc_d,
        "today_change_pct": tc_p,
        "total_unrealized_gain": float(p_bucket.get("total_unrealized_gain", 0.0)),
        "total_unrealized_gain_pct": float(p_bucket.get("total_unrealized_gain_pct", 0.0)),
        "overall_allocation": p_bucket.get(
            "overall_allocation",
            {"stock_pct": 0.0, "bond_pct": 0.0, "cash_pct": 100.0},
        ),
        "trend_rule": target_row["trend_rule"],
        "cagr": target_row["cagr"],
        "volatility_sigma": target_row["volatility_sigma"],
        "max_drawdown": target_row["max_drawdown"],
        "sharpe_ratio": target_row["sharpe_ratio"],
        "sortino_ratio": target_row["sortino_ratio"],
        "time_in_market": target_row["time_in_market"],
        "sample_years": target_row["sample_years"],
        "window_start": target_row["window_start"],
        "window_end": target_row["window_end"],
        "limiting_ticker": target_row["limiting_ticker"],
        "trade_highlights_count": len(p_eval["trade_highlights"]),
    }
    portfolio_data_entry = {
        **p_eval,
        "id": pid,
        "name": str(port["name"]),
        "strategy_source": p_strat_src,
        "is_primary": bool(port.get("is_primary")),
        "sort_order": int(port.get("sort_order", 0)),
        "version": int(port.get("version", 1)),
        "account_ids": comp_entry["account_ids"],
        "liquid_balance": p_liq,
        "invested_value": comp_entry["invested_value"],
        "today_change_dollars": comp_entry["today_change_dollars"],
        "today_change_pct": comp_entry["today_change_pct"],
        "total_unrealized_gain": comp_entry["total_unrealized_gain"],
        "total_unrealized_gain_pct": comp_entry["total_unrealized_gain_pct"],
        "overall_allocation": comp_entry["overall_allocation"],
        "positions": list(p_bucket.get("positions") or []),
        "backtestable_tickers": list(p_bucket.get("backtestable_tickers") or []),
    }
    return comp_entry, portfolio_data_entry


def _collect_portfolio_rules_by_ticker(
    port_entry: Optional[Mapping[str, Any]],
    port_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Set[str]]:
    rules_by_sym: Dict[str, Set[str]] = {}
    if isinstance(port_entry, Mapping):
        for s in port_entry.get("target_sleeves") or ():
            if not isinstance(s, Mapping):
                continue
            sym = str(s.get("ticker") or "").strip().upper()
            if sym and sym != "CASH":
                eff_r = (
                    "none"
                    if sym == "BIL"
                    else normalize_trend_rule(s.get("trend_rule", "none"), strict=False)
                )
                rules_by_sym.setdefault(sym, set()).add(eff_r)
        for dr_row in (port_entry.get("allocation_drift") or {}).get("rows") or ():
            if isinstance(dr_row, Mapping):
                sym_dr = str(dr_row.get("ticker") or "").strip().upper()
                if sym_dr and sym_dr != "CASH":
                    rules_by_sym.setdefault(sym_dr, set()).add("none")
        for hl in port_entry.get("trade_highlights") or ():
            if isinstance(hl, Mapping):
                sym_hl = str(hl.get("ticker") or "").strip().upper()
                if sym_hl and sym_hl != "CASH":
                    rules_by_sym.setdefault(sym_hl, set()).add("none")
        for pos in port_entry.get("positions") or ():
            if isinstance(pos, Mapping):
                sym_p = str(pos.get("ticker") or "").strip().upper()
                if sym_p and sym_p != "CASH":
                    rules_by_sym.setdefault(sym_p, set()).add("none")
    if isinstance(port_meta, Mapping):
        for s in port_meta.get("sleeves") or ():
            if not isinstance(s, Mapping):
                continue
            if float(s.get("target_weight_pct", 0.0) or 0.0) <= 0.0:
                continue
            sym = str(s.get("ticker") or "").strip().upper()
            if sym and sym != "CASH":
                eff_r = (
                    "none"
                    if sym == "BIL"
                    else normalize_trend_rule(s.get("trend_rule", "none"), strict=False)
                )
                rules_by_sym.setdefault(sym, set()).add(eff_r)
    return rules_by_sym


def attach_wash_sale_and_actual_returns_to_portfolios(
    *,
    portfolios: List[Dict[str, Any]],
    buckets: Dict[str, Any],
    portfolios_data: Dict[str, Dict[str, Any]],
    primary_eval: Optional[Dict[str, Any]],
    db_path: Optional[Union[str, Path]] = None,
    as_of_date: Optional[str] = None,
    investing_strategies: Optional[Mapping[str, Any]] = None,
    market_poll_interval: Optional[str] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Computes `actual_returns`, 30-day IRC §1091 `wash_sale_exposure`, and stateless
    `corporate_action_warning` flags across portfolios and `primary_eval`.
    """
    eff_as_of = as_of_date or (str(buckets.get("as_of_date") or "")[:10] or None)
    actual_returns = compute_actual_portfolio_returns(
        db_path=db_path, portfolios=portfolios, as_of_date=eff_as_of
    )

    eff_poll_interval = market_poll_interval
    eff_inv_strategies = investing_strategies
    resolved_db = Path(db_path) if db_path is not None else get_default_db_path()
    if (
        (eff_poll_interval is None or eff_inv_strategies is None)
        and resolved_db.is_file()
        and resolved_db.stat().st_size > 0
    ):
        with get_db_connection(db_path=resolved_db, write=False) as rconn:
            has_up = rconn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_profile'"
            ).fetchone()
            if has_up is not None:
                p_cols = {
                    str(r["name"]) for r in rconn.execute("PRAGMA table_info(user_profile)").fetchall()
                }
                want_cols = [
                    c
                    for c in ("market_poll_interval", DecumulationKeys.TREND_STRATEGY_OVERRIDES)
                    if c in p_cols
                ]
                if want_cols:
                    p_row = rconn.execute(
                        f"SELECT {', '.join(want_cols)} FROM user_profile WHERE id = 1"
                    ).fetchone()
                    if p_row is not None:
                        if eff_poll_interval is None and "market_poll_interval" in want_cols:
                            eff_poll_interval = str(
                                p_row["market_poll_interval"] or DEFAULT_MARKET_POLL_INTERVAL
                            ).strip()
                        if (
                            eff_inv_strategies is None
                            and DecumulationKeys.TREND_STRATEGY_OVERRIDES in want_cols
                        ):
                            _, eff_inv_strategies = validate_and_merge_trend_strategies(
                                p_row[DecumulationKeys.TREND_STRATEGY_OVERRIDES],
                                strict=False,
                            )
    if eff_poll_interval is None:
        eff_poll_interval = DEFAULT_MARKET_POLL_INTERVAL
    if eff_inv_strategies is None:
        _, eff_inv_strategies = validate_and_merge_trend_strategies(None, strict=False)

    try:
        shared_ticker_meta: Optional[Mapping[str, Any]] = load_ticker_metadata()
    except Exception:
        shared_ticker_meta = None

    wash_sale_by_pid: Dict[str, Dict[str, Any]] = {}
    corp_warnings_by_pid: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for p in portfolios:
        pid = str(p["id"])
        p_data = portfolios_data.get(pid)
        if p_data is None:
            continue
        ws_res = compute_wash_sale_exposure(
            db_path=db_path,
            buckets=buckets,
            allocation_drift=p_data.get("allocation_drift"),
            trade_highlights=p_data.get("trade_highlights"),
            portfolio_positions=p_data.get("positions"),
            as_of_date=eff_as_of,
        )
        p_rules_by_sym = _collect_portfolio_rules_by_ticker(p_data, p)
        p_corp_warnings = detect_suspect_corporate_actions(
            p_rules_by_sym.keys(),
            rules_by_ticker=p_rules_by_sym,
            investing_strategies=eff_inv_strategies,
            market_poll_interval=eff_poll_interval,
            db_path=db_path,
            now_utc=now_utc,
            ticker_metadata=shared_ticker_meta,
        )
        wash_sale_by_pid[pid] = ws_res
        corp_warnings_by_pid[pid] = p_corp_warnings
        p_data["wash_sale_exposure"] = ws_res
        p_data["actual_returns"] = {
            "as_of_date": actual_returns["as_of_date"],
            "portfolio": (actual_returns["by_portfolio"].get(pid) or actual_returns["empty_scope"]),
            "all_accounts": actual_returns["all_accounts"],
            "by_portfolio": actual_returns["by_portfolio"],
            "empty_scope": actual_returns["empty_scope"],
        }
        hl_flags = ws_res["highlight_flags_by_ticker"]
        for hl in p_data.get("trade_highlights") or []:
            sym_hl = str(hl.get("ticker") or "").strip().upper()
            hl["wash_sale_flag"] = hl_flags.get(sym_hl)
            hl["corporate_action_warning"] = p_corp_warnings.get(sym_hl)
        dr_flags = ws_res["sleeve_flags_by_ticker"]
        for dr_row in (p_data.get("allocation_drift") or {}).get("rows") or []:
            sym_dr = str(dr_row.get("ticker") or "").strip().upper()
            dr_row["wash_sale_flag"] = dr_flags.get(sym_dr)
            dr_row["corporate_action_warning"] = (
                None if sym_dr == "CASH" else p_corp_warnings.get(sym_dr)
            )
        pos_flags = ws_res["position_flags_by_key"]
        for pos_row in p_data.get("positions") or []:
            pkey = f"{int(pos_row['account_id'])}:{str(pos_row['ticker']).strip().upper()}"
            pos_row["wash_sale_flag"] = pos_flags.get(pkey)

    if primary_eval is not None:
        prim_pid = str(primary_eval.get("id") or PRIMARY_PORTFOLIO_ID)
        primary_ws = wash_sale_by_pid.get(prim_pid) or (
            next(iter(wash_sale_by_pid.values()))
            if wash_sale_by_pid
            else compute_wash_sale_exposure(db_path=db_path, buckets=buckets, as_of_date=eff_as_of)
        )
        if prim_pid in corp_warnings_by_pid:
            primary_corp = corp_warnings_by_pid[prim_pid]
        elif corp_warnings_by_pid:
            primary_corp = next(iter(corp_warnings_by_pid.values()))
        else:
            prim_rules = _collect_portfolio_rules_by_ticker(primary_eval, None)
            primary_corp = detect_suspect_corporate_actions(
                prim_rules.keys(),
                rules_by_ticker=prim_rules,
                investing_strategies=eff_inv_strategies,
                market_poll_interval=eff_poll_interval,
                db_path=db_path,
                now_utc=now_utc,
                ticker_metadata=shared_ticker_meta,
            )
        primary_eval["wash_sale_exposure"] = primary_ws
        primary_eval["actual_returns"] = {
            "as_of_date": actual_returns["as_of_date"],
            "portfolio": (actual_returns["by_portfolio"].get(prim_pid) or actual_returns["empty_scope"]),
            "all_accounts": actual_returns["all_accounts"],
            "by_portfolio": actual_returns["by_portfolio"],
            "empty_scope": actual_returns["empty_scope"],
        }
        hl_flags_p = primary_ws["highlight_flags_by_ticker"]
        for hl in primary_eval.get("trade_highlights") or []:
            sym_hl = str(hl.get("ticker") or "").strip().upper()
            hl["wash_sale_flag"] = hl_flags_p.get(sym_hl)
            hl["corporate_action_warning"] = primary_corp.get(sym_hl)
        dr_flags_p = primary_ws["sleeve_flags_by_ticker"]
        for dr_row in (primary_eval.get("allocation_drift") or {}).get("rows") or []:
            sym_dr = str(dr_row.get("ticker") or "").strip().upper()
            dr_row["wash_sale_flag"] = dr_flags_p.get(sym_dr)
            dr_row["corporate_action_warning"] = (
                None if sym_dr == "CASH" else primary_corp.get(sym_dr)
            )

    return actual_returns
