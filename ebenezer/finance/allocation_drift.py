"""
Signal-Adjusted Portfolio Allocation Drift (`Summary` & `By Tax Bucket`) & Trade Highlights Builders.
"""

from typing import Any, Dict, List, Mapping, Optional, Tuple

from ebenezer.config import (
    ACCOUNT_TYPE_HSA,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TAXABLE,
    ACCOUNT_TYPE_TRADITIONAL,
    ASSET_CLASS_CASH,
    DEFAULT_DEFENSIVE_SWEEP_TICKER,
)
from ebenezer.finance.strategy_config import (
    format_short_rule_label,
    format_signal_status,
    format_trend_rule_label,
    normalize_defensive_sweep_ticker,
    normalize_trend_rule,
    resolve_sleeve_defensive_ticker,
)
from ebenezer.ticker_metadata import (
    infer_ticker_asset_class,
    load_ticker_metadata,
)

__all__ = [
    "build_allocation_drift_table",
    "build_trade_highlights",
    "reconcile_row_tax_bucket_fields",
]


_PORTFOLIO_TAX_BUCKET_KEYS: Tuple[str, ...] = (
    ACCOUNT_TYPE_TAXABLE,
    ACCOUNT_TYPE_TRADITIONAL,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_HSA,
)

def reconcile_row_tax_bucket_fields(
    raw_bucket_dollars: Optional[Dict[str, float]],
    act_dollars: float,
    liq_nw: float,
) -> Dict[str, float]:
    """
    Formats cent-reconciled `taxable_dollars`, `traditional_dollars`, `roth_dollars`, `hsa_dollars`
    and their portfolio-wide `*_weight_pct` shares. Emits `0.0` when `raw_bucket_dollars` is `None`.
    """
    if raw_bucket_dollars is None:
        return {
            "taxable_dollars": 0.0,
            "traditional_dollars": 0.0,
            "roth_dollars": 0.0,
            "hsa_dollars": 0.0,
            "taxable_weight_pct": 0.0,
            "traditional_weight_pct": 0.0,
            "roth_weight_pct": 0.0,
            "hsa_weight_pct": 0.0,
        }

    rounded_map = {
        bk: round(max(0.0, float(raw_bucket_dollars.get(bk, 0.0))), 2)
        for bk in _PORTFOLIO_TAX_BUCKET_KEYS
    }
    act_rounded = round(max(0.0, float(act_dollars)), 2)
    sum_b = round(sum(rounded_map.values()), 2)
    residual = round(act_rounded - sum_b, 2)
    if 0.0 < abs(residual) <= 0.05 and sum_b > 0.0:
        largest_bk = max(_PORTFOLIO_TAX_BUCKET_KEYS, key=lambda bk_k: rounded_map[bk_k])
        rounded_map[largest_bk] = round(max(0.0, rounded_map[largest_bk] + residual), 2)

    return {
        "taxable_dollars": rounded_map[ACCOUNT_TYPE_TAXABLE],
        "traditional_dollars": rounded_map[ACCOUNT_TYPE_TRADITIONAL],
        "roth_dollars": rounded_map[ACCOUNT_TYPE_ROTH],
        "hsa_dollars": rounded_map[ACCOUNT_TYPE_HSA],
        "taxable_weight_pct": (
            round((rounded_map[ACCOUNT_TYPE_TAXABLE] / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0
        ),
        "traditional_weight_pct": (
            round((rounded_map[ACCOUNT_TYPE_TRADITIONAL] / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0
        ),
        "roth_weight_pct": (
            round((rounded_map[ACCOUNT_TYPE_ROTH] / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0
        ),
        "hsa_weight_pct": (
            round((rounded_map[ACCOUNT_TYPE_HSA] / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0
        ),
    }


def build_allocation_drift_table(
    sleeves: List[Dict[str, Any]],
    latest_signals: Dict[Tuple[str, str], float],
    rule_details_map: Dict[Tuple[str, str], str],
    actual_register_weights: Dict[str, float],
    ticker_dollars: Dict[str, float],
    liquid_net_worth: float,
    is_user_defined: bool,
    prev_signals: Optional[Dict[Tuple[str, str], float]] = None,
    ticker_dollars_by_bucket: Optional[Dict[str, Dict[str, float]]] = None,
    defensive_sweep_ticker: str = DEFAULT_DEFENSIVE_SWEEP_TICKER,
    corporate_action_warnings: Optional[Mapping[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Constructs the Target Strategy vs. Today's Trend Signal vs. Actual Register Allocation
    comparison table, explicitly separating defensive trend-rule cash from uninvested drift
    and optionally breaking actual dollars down across `Taxable`, `Traditional`, `Roth`, and `HSA`.
    When `ticker_dollars` is omitted, `actual_register_weights` accepts `0..1` fractions
    (summing to `<= 1.0`) or `0..100` percentage weights (summing to `> 1.5`).
    """
    active_sweep = normalize_defensive_sweep_ticker(defensive_sweep_ticker, strict=False)
    warnings_map: Mapping[str, Dict[str, Any]] = corporate_action_warnings or {}
    liq_nw = max(0.0, float(liquid_net_worth))
    eff_prev_map = prev_signals if prev_signals is not None else latest_signals
    has_bucket_breakdown = ticker_dollars_by_bucket is not None
    reg_w_sum = sum(float(v) for v in actual_register_weights.values() if float(v) > 0.0)
    reg_w_scale = 1.0 if reg_w_sum > 1.5 else 100.0

    sleeve_rows: List[Dict[str, Any]] = []
    covered_tickers = set()
    defensive_cash_from_signals_pct = 0.0
    explicit_cash_target_pct = 0.0
    grouped_by_ticker: Dict[str, Dict[str, Any]] = {}
    ticker_order: List[str] = []
    swept_target_by_sym: Dict[str, float] = {}
    cash_sweep_syms: List[str] = []

    try:
        ticker_meta = load_ticker_metadata()
    except Exception:
        ticker_meta = {}

    def _is_cash_equiv_sym(sym_str: str) -> bool:
        s = sym_str.strip().upper()
        if s == "CASH":
            return True
        if s in ticker_meta and str(ticker_meta[s].get("class", "")).strip().lower() == "cash":
            return True
        return infer_ticker_asset_class(s) == ASSET_CLASS_CASH

    explicit_non_cash_syms = {
        str(it["ticker"]).strip().upper()
        for it in sleeves
        if str(it["ticker"]).strip().upper() != "CASH"
    }

    for item in sleeves:
        sym = str(item["ticker"]).strip().upper()
        w_pct = float(item["target_weight_pct"])
        rule = normalize_trend_rule(str(item.get("trend_rule", "none")), strict=False)
        if sym == "CASH":
            explicit_cash_target_pct += w_pct
            covered_tickers.add("CASH")
            continue

        covered_tickers.add(sym)
        eff_rule = "none" if sym == "BIL" else rule
        def_sym = resolve_sleeve_defensive_ticker(item, active_sweep, eff_rule)
        latest_sig = float(latest_signals.get((sym, eff_rule), 1.0))
        prev_sig = float(eff_prev_map.get((sym, eff_rule), latest_sig))
        sig_adj_w_pct = w_pct * latest_sig
        prev_sig_adj_w_pct = w_pct * prev_sig
        def_w_pct = w_pct * (1.0 - latest_sig)
        if def_sym in explicit_non_cash_syms:
            swept_target_by_sym[def_sym] = swept_target_by_sym.get(def_sym, 0.0) + def_w_pct
        elif _is_cash_equiv_sym(def_sym):
            defensive_cash_from_signals_pct += def_w_pct
            if def_w_pct > 0.05 and def_sym not in cash_sweep_syms:
                cash_sweep_syms.append(def_sym)
        elif def_w_pct > 0.005:
            swept_target_by_sym[def_sym] = swept_target_by_sym.get(def_sym, 0.0) + def_w_pct
            covered_tickers.add(def_sym)

        if sym not in grouped_by_ticker:
            grouped_by_ticker[sym] = {
                "target_weight_pct": 0.0,
                "sig_adj_w_pct": 0.0,
                "prev_sig_adj_w_pct": 0.0,
                "rules": set(),
                "defensive_tickers": set(),
            }
            ticker_order.append(sym)
        grouped_by_ticker[sym]["target_weight_pct"] += w_pct
        grouped_by_ticker[sym]["sig_adj_w_pct"] += sig_adj_w_pct
        grouped_by_ticker[sym]["prev_sig_adj_w_pct"] += prev_sig_adj_w_pct
        grouped_by_ticker[sym]["rules"].add(eff_rule)
        grouped_by_ticker[sym]["defensive_tickers"].add(def_sym)

    def _actual_w_and_d(sym_code: str) -> Tuple[float, float]:
        act_d_val = float(ticker_dollars.get(sym_code, 0.0))
        act_w_val = (
            (act_d_val / liq_nw) * 100.0
            if (liq_nw > 0.0 and ticker_dollars)
            else float(actual_register_weights.get(sym_code, 0.0)) * reg_w_scale
        )
        if liq_nw > 0.0 and not ticker_dollars:
            act_d_val = (act_w_val / 100.0) * liq_nw
        return act_w_val, act_d_val

    for sym in ticker_order:
        grp = grouped_by_ticker[sym]
        w_pct = float(grp["target_weight_pct"])
        sig_adj_w_pct = float(grp["sig_adj_w_pct"])
        prev_sig_adj_w_pct = float(grp["prev_sig_adj_w_pct"])
        extra_swept_w = float(swept_target_by_sym.pop(sym, 0.0))
        total_sig_adj_w_pct = sig_adj_w_pct + extra_swept_w
        eff_sig = (sig_adj_w_pct / w_pct) if w_pct > 0.0 else 1.0
        eff_prev_sig = (prev_sig_adj_w_pct / w_pct) if w_pct > 0.0 else 1.0
        sig_changed = abs(eff_sig - eff_prev_sig) > 1e-4
        delta_exp_pct = round((eff_sig - eff_prev_sig) * 100.0, 2) if sig_changed else 0.0
        def_set = grp["defensive_tickers"]
        row_def_ticker = next(iter(def_set)) if len(def_set) == 1 else " / ".join(sorted(def_set))

        rules_set = grp["rules"]
        if len(rules_set) == 1:
            eff_rule = next(iter(rules_set))
            rule_label = format_trend_rule_label(eff_rule)
            status_label = format_signal_status(eff_rule, eff_sig)
            rule_details = rule_details_map.get((sym, eff_rule), "")
        else:
            ordered_r = [r for r in ("MMA", "SMA", "MA", "none") if r in rules_set]
            eff_rule = " / ".join(format_short_rule_label(r) for r in ordered_r)
            rule_label = eff_rule
            status_label = f"Blended ({eff_sig * 100.0:.0f}% invested)"
            rule_details = "Multiple rules combined on same ticker"
        if extra_swept_w > 0.05:
            status_label = f"{status_label} · +{extra_swept_w:.1f}% risk-off sweep"

        act_w_pct, act_dollars = _actual_w_and_d(sym)
        sig_target_dollars = (total_sig_adj_w_pct / 100.0) * liq_nw
        row_bucket_fields = reconcile_row_tax_bucket_fields(
            ticker_dollars_by_bucket.get(sym, {}) if ticker_dollars_by_bucket is not None else None,
            act_dollars=act_dollars,
            liq_nw=liq_nw,
        )

        sleeve_rows.append(
            {
                "ticker": sym,
                "asset_class": infer_ticker_asset_class(sym),
                "defensive_ticker": row_def_ticker,
                "is_cash_reserve": False,
                "is_unmapped_holding": False,
                "trend_rule": eff_rule,
                "trend_rule_label": rule_label,
                "rule_details": rule_details,
                "target_weight_pct": round(w_pct, 2),
                "prev_signal": round(eff_prev_sig, 4),
                "prev_signal_pct": round(eff_prev_sig * 100.0, 1),
                "latest_signal": round(eff_sig, 4),
                "latest_signal_pct": round(eff_sig * 100.0, 1),
                "signal_changed_today": bool(sig_changed),
                "delta_exposure_pct": delta_exp_pct,
                "signal_status_label": status_label,
                "signal_adjusted_weight_pct": round(total_sig_adj_w_pct, 2),
                "actual_weight_pct": round(act_w_pct, 2),
                "actual_dollars": round(act_dollars, 2),
                "signal_target_dollars": round(sig_target_dollars, 2),
                "drift_pct": round(act_w_pct - total_sig_adj_w_pct, 2),
                "drift_dollars": round(act_dollars - sig_target_dollars, 2),
                "corporate_action_warning": warnings_map.get(sym),
                **row_bucket_fields,
            }
        )

    for def_sym, swept_w in swept_target_by_sym.items():
        if swept_w <= 0.005:
            continue
        act_w_pct, act_dollars = _actual_w_and_d(def_sym)
        sig_target_dollars = (swept_w / 100.0) * liq_nw
        sweep_buckets = reconcile_row_tax_bucket_fields(
            ticker_dollars_by_bucket.get(def_sym, {}) if ticker_dollars_by_bucket is not None else None,
            act_dollars=act_dollars,
            liq_nw=liq_nw,
        )
        sleeve_rows.append(
            {
                "ticker": def_sym,
                "asset_class": infer_ticker_asset_class(def_sym),
                "defensive_ticker": def_sym,
                "is_cash_reserve": False,
                "is_unmapped_holding": False,
                "trend_rule": "none",
                "trend_rule_label": "Defensive Sweep Target",
                "rule_details": f"Risk-off sweep destination ({def_sym})",
                "target_weight_pct": 0.0,
                "prev_signal": 1.0,
                "prev_signal_pct": 100.0,
                "latest_signal": 1.0,
                "latest_signal_pct": 100.0,
                "signal_changed_today": False,
                "delta_exposure_pct": 0.0,
                "signal_status_label": f"Includes {swept_w:.1f}% risk-off sweep ({def_sym})",
                "signal_adjusted_weight_pct": round(swept_w, 2),
                "actual_weight_pct": round(act_w_pct, 2),
                "actual_dollars": round(act_dollars, 2),
                "signal_target_dollars": round(sig_target_dollars, 2),
                "drift_pct": round(act_w_pct - swept_w, 2),
                "drift_dollars": round(act_dollars - sig_target_dollars, 2),
                "corporate_action_warning": warnings_map.get(def_sym),
                **sweep_buckets,
            }
        )

    all_actual_syms = sorted(set(actual_register_weights.keys()) | set(ticker_dollars.keys()))
    unconfigured_cash_syms = {
        sym for sym in all_actual_syms if sym.strip().upper() not in covered_tickers and _is_cash_equiv_sym(sym)
    }

    total_cash_target_today_pct = explicit_cash_target_pct + defensive_cash_from_signals_pct
    cash_contrib_syms = set(unconfigured_cash_syms)
    if "CASH" in ticker_dollars:
        cash_contrib_syms.add("CASH")
    act_cash_dollars = sum(float(ticker_dollars.get(s, 0.0)) for s in cash_contrib_syms)

    if liq_nw > 0.0 and ticker_dollars:
        act_cash_w_pct = (act_cash_dollars / liq_nw) * 100.0
    else:
        act_cash_w_pct = sum(
            float(actual_register_weights.get(s, 0.0)) * reg_w_scale
            for s in unconfigured_cash_syms
        )
        if "CASH" in actual_register_weights and "CASH" not in unconfigured_cash_syms:
            act_cash_w_pct += float(actual_register_weights.get("CASH", 0.0)) * reg_w_scale

    if liq_nw > 0.0 and not ticker_dollars:
        act_cash_dollars = (act_cash_w_pct / 100.0) * liq_nw
    cash_target_dollars = (total_cash_target_today_pct / 100.0) * liq_nw

    if total_cash_target_today_pct > 0.005 or act_cash_w_pct > 0.005:
        raw_cash_buckets: Optional[Dict[str, float]] = None
        if ticker_dollars_by_bucket is not None:
            raw_cash_buckets = {bk: 0.0 for bk in _PORTFOLIO_TAX_BUCKET_KEYS}
            for s_cash in cash_contrib_syms:
                b_src = ticker_dollars_by_bucket.get(s_cash) or {}
                for bk in _PORTFOLIO_TAX_BUCKET_KEYS:
                    raw_cash_buckets[bk] += float(b_src.get(bk, 0.0))
        cash_bucket_fields = reconcile_row_tax_bucket_fields(
            raw_cash_buckets,
            act_dollars=act_cash_dollars,
            liq_nw=liq_nw,
        )
        sweep_lbl = " / ".join(cash_sweep_syms) if cash_sweep_syms else active_sweep
        cash_note = (
            f"Includes {defensive_cash_from_signals_pct:.1f}% risk-off sweep ({sweep_lbl})"
            if defensive_cash_from_signals_pct > 0.05
            else "Uninvested register cash"
        )
        sleeve_rows.append(
            {
                "ticker": "CASH",
                "asset_class": ASSET_CLASS_CASH,
                "defensive_ticker": "CASH",
                "is_cash_reserve": True,
                "is_unmapped_holding": False,
                "trend_rule": "none",
                "trend_rule_label": "Cash / Defensive Reserve",
                "rule_details": "Uninvested & trend-rule defensive cash",
                "target_weight_pct": round(explicit_cash_target_pct, 2),
                "prev_signal": 1.0,
                "prev_signal_pct": 100.0,
                "latest_signal": 1.0,
                "latest_signal_pct": 100.0,
                "signal_changed_today": False,
                "delta_exposure_pct": 0.0,
                "signal_status_label": cash_note,
                "signal_adjusted_weight_pct": round(total_cash_target_today_pct, 2),
                "actual_weight_pct": round(act_cash_w_pct, 2),
                "actual_dollars": round(act_cash_dollars, 2),
                "signal_target_dollars": round(cash_target_dollars, 2),
                "drift_pct": round(act_cash_w_pct - total_cash_target_today_pct, 2),
                "drift_dollars": round(act_cash_dollars - cash_target_dollars, 2),
                "corporate_action_warning": None,
                **cash_bucket_fields,
            }
        )

    for sym in all_actual_syms:
        clean_sym = sym.strip().upper()
        if clean_sym in covered_tickers or clean_sym == "CASH" or clean_sym in unconfigured_cash_syms:
            continue
        act_d = float(ticker_dollars.get(clean_sym, 0.0))
        act_w = (
            (act_d / liq_nw) * 100.0
            if (liq_nw > 0.0 and ticker_dollars)
            else float(actual_register_weights.get(clean_sym, 0.0)) * reg_w_scale
        )
        if act_w <= 0.01 and act_d <= 0.01:
            continue
        if liq_nw > 0.0 and not ticker_dollars:
            act_d = (act_w / 100.0) * liq_nw
        unmapped_bucket_fields = reconcile_row_tax_bucket_fields(
            ticker_dollars_by_bucket.get(clean_sym, {}) if ticker_dollars_by_bucket is not None else None,
            act_dollars=act_d,
            liq_nw=liq_nw,
        )
        sleeve_rows.append(
            {
                "ticker": clean_sym,
                "asset_class": infer_ticker_asset_class(clean_sym),
                "defensive_ticker": "CASH",
                "is_cash_reserve": False,
                "is_unmapped_holding": True,
                "trend_rule": "none",
                "trend_rule_label": "Not in Target Strategy",
                "rule_details": "Open holding not included in target sleeves",
                "target_weight_pct": 0.0,
                "prev_signal": 0.0,
                "prev_signal_pct": 0.0,
                "latest_signal": 0.0,
                "latest_signal_pct": 0.0,
                "signal_changed_today": False,
                "delta_exposure_pct": 0.0,
                "signal_status_label": "Held outside target strategy",
                "signal_adjusted_weight_pct": 0.0,
                "actual_weight_pct": round(act_w, 2),
                "actual_dollars": round(act_d, 2),
                "signal_target_dollars": 0.0,
                "drift_pct": round(act_w, 2),
                "drift_dollars": round(act_d, 2),
                "corporate_action_warning": warnings_map.get(clean_sym),
                **unmapped_bucket_fields,
            }
        )

    tot_taxable_d = round(sum(float(r["taxable_dollars"]) for r in sleeve_rows), 2)
    tot_trad_d = round(sum(float(r["traditional_dollars"]) for r in sleeve_rows), 2)
    tot_roth_d = round(sum(float(r["roth_dollars"]) for r in sleeve_rows), 2)
    tot_hsa_d = round(sum(float(r["hsa_dollars"]) for r in sleeve_rows), 2)
    tot_actual_d = round(sum(float(r["actual_dollars"]) for r in sleeve_rows), 2)
    tot_sig_target_d = round(sum(float(r["signal_target_dollars"]) for r in sleeve_rows), 2)
    tot_sig_target_w = round(sum(float(r["signal_adjusted_weight_pct"]) for r in sleeve_rows), 2)
    tot_actual_w = (
        round((tot_actual_d / liq_nw) * 100.0, 2)
        if liq_nw > 0.0
        else round(sum(float(r["actual_weight_pct"]) for r in sleeve_rows), 2)
    )

    bucket_totals = {
        "has_bucket_breakdown": has_bucket_breakdown,
        "taxable_dollars": tot_taxable_d,
        "traditional_dollars": tot_trad_d,
        "roth_dollars": tot_roth_d,
        "hsa_dollars": tot_hsa_d,
        "taxable_weight_pct": round((tot_taxable_d / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0,
        "traditional_weight_pct": round((tot_trad_d / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0,
        "roth_weight_pct": round((tot_roth_d / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0,
        "hsa_weight_pct": round((tot_hsa_d / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0,
        "actual_total_dollars": tot_actual_d,
        "actual_total_weight_pct": tot_actual_w,
        "signal_target_total_dollars": tot_sig_target_d,
        "signal_target_total_weight_pct": tot_sig_target_w,
    }

    by_asset_class: List[Dict[str, Any]] = []
    for cls_key, cls_label in (("stock", "Stocks"), ("bond", "Bonds"), ("cash", "Cash")):
        cls_rows = [r for r in sleeve_rows if str(r.get("asset_class") or "stock") == cls_key]
        c_tgt_w = round(sum(float(r["target_weight_pct"]) for r in cls_rows), 2)
        c_sig_w = round(sum(float(r["signal_adjusted_weight_pct"]) for r in cls_rows), 2)
        c_sig_d = round(sum(float(r["signal_target_dollars"]) for r in cls_rows), 2)
        c_act_d = round(sum(float(r["actual_dollars"]) for r in cls_rows), 2)
        c_act_w = (
            round((c_act_d / liq_nw) * 100.0, 2)
            if liq_nw > 0.0
            else round(sum(float(r["actual_weight_pct"]) for r in cls_rows), 2)
        )
        c_tax_d = round(sum(float(r["taxable_dollars"]) for r in cls_rows), 2)
        c_trd_d = round(sum(float(r["traditional_dollars"]) for r in cls_rows), 2)
        c_rth_d = round(sum(float(r["roth_dollars"]) for r in cls_rows), 2)
        c_hsa_d = round(sum(float(r["hsa_dollars"]) for r in cls_rows), 2)
        by_asset_class.append(
            {
                "asset_class": cls_key,
                "label": cls_label,
                "target_weight_pct": c_tgt_w,
                "signal_adjusted_weight_pct": c_sig_w,
                "signal_target_dollars": c_sig_d,
                "taxable_dollars": c_tax_d,
                "traditional_dollars": c_trd_d,
                "roth_dollars": c_rth_d,
                "hsa_dollars": c_hsa_d,
                "taxable_weight_pct": round((c_tax_d / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0,
                "traditional_weight_pct": round((c_trd_d / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0,
                "roth_weight_pct": round((c_rth_d / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0,
                "hsa_weight_pct": round((c_hsa_d / liq_nw) * 100.0, 2) if liq_nw > 0.0 else 0.0,
                "actual_dollars": c_act_d,
                "actual_weight_pct": c_act_w,
                "drift_dollars": round(c_act_d - c_sig_d, 2),
                "drift_pct": round(c_act_w - c_sig_w, 2),
            }
        )

    max_abs_drift = max((abs(float(r["drift_pct"])) for r in sleeve_rows), default=0.0)
    return {
        "is_user_defined": bool(is_user_defined),
        "defensive_sweep_ticker": active_sweep,
        "liquid_net_worth": round(liq_nw, 2),
        "defensive_cash_from_signals_pct": round(defensive_cash_from_signals_pct, 2),
        "max_abs_drift_pct": round(max_abs_drift, 2),
        "needs_rebalance": max_abs_drift >= 5.0,
        "bucket_totals": bucket_totals,
        "by_asset_class": by_asset_class,
        "rows": sleeve_rows,
    }


def build_trade_highlights(
    allocation_drift: Dict[str, Any],
    as_of_date: str,
) -> List[Dict[str, Any]]:
    """Extracts sleeves whose `t + 1` trend exposure changed on the latest settled bar."""
    liq_nw = float(allocation_drift.get("liquid_net_worth", 0.0))
    highlights: List[Dict[str, Any]] = []
    for row in allocation_drift.get("rows", []):
        if not row.get("signal_changed_today"):
            continue
        prev_sig = float(row["prev_signal"])
        latest_sig = float(row["latest_signal"])
        w_pct = float(row["target_weight_pct"])
        delta_dollars = round((latest_sig - prev_sig) * (w_pct / 100.0) * liq_nw, 2)
        highlights.append(
            {
                "ticker": row["ticker"],
                "defensive_ticker": row.get("defensive_ticker", "CASH"),
                "trend_rule": row["trend_rule"],
                "trend_rule_label": row["trend_rule_label"],
                "rule_details": row["rule_details"],
                "target_weight_pct": w_pct,
                "prev_signal": row["prev_signal"],
                "prev_signal_pct": row["prev_signal_pct"],
                "latest_signal": row["latest_signal"],
                "latest_signal_pct": row["latest_signal_pct"],
                "signal_changed_today": True,
                "delta_exposure_pct": row["delta_exposure_pct"],
                "signal_adjusted_weight_pct": row["signal_adjusted_weight_pct"],
                "signal_target_dollars": row["signal_target_dollars"],
                "delta_target_dollars": delta_dollars,
                "signal_status_label": row["signal_status_label"],
                "action": "BUY" if latest_sig > prev_sig else "SELL",
                "as_of_date": as_of_date,
                "corporate_action_warning": row.get("corporate_action_warning"),
            }
        )
    return highlights
