"""
Register Cash-Flow Telemetry, Checking Cushion, Debt Service & Cash-Flow Sankey.
"""

from datetime import date, datetime, timedelta
import logging
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from ebenezer.capex_engine import calculate_normalized_run_rate
from ebenezer.config import (
    ACCOUNT_OWNER_JOINT, ACCOUNT_OWNER_PERSON_1, ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_TYPE_CREDIT_CARD, ACCOUNT_TYPE_HSA, ACCOUNT_TYPE_LOAN,
    ACCOUNT_TYPE_ROTH, ACCOUNT_TYPE_TRADITIONAL, CANONICAL_SEED_CATEGORY_MAP,
    CASH_ACCOUNT_TYPES,
    DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS, DEFAULT_ITEMIZED_DEDUCTION_MODE,
    DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT, DEFAULT_PERSON_1_AGE,
    DEFAULT_PERSON_2_AGE, DEFAULT_RETIREMENT_AGE_USER,
    DEFAULT_RETIREMENT_SPEND_MODE, DecumulationKeys, FLOW_GROUP_DISCRETIONARY,
    FLOW_GROUP_EARNED_INCOME, FLOW_GROUP_ESSENTIAL, FLOW_GROUP_NON_RECURRING,
    FLOW_GROUP_OTHER_INFLOW, FLOW_GROUP_PENSION_ANNUITY,
    FLOW_GROUP_RETIREMENT_CONTRIBUTION, FLOW_GROUP_SOCIAL_SECURITY,
    FLOW_GROUP_YIELD_INCOME, INCOME_CATEGORY_FLOW_GROUPS,
    ITEMIZED_DEDUCTION_MODE_CUSTOM_OVERRIDE, LIABILITY_ACCOUNT_TYPES,
    SPENDING_CATEGORY_FLOW_GROUPS, TAX_GROUP_CHARITABLE, TAX_GROUP_MEDICAL,
    TAX_GROUP_PROPERTY_TAX, TAX_SHELTERED_ACCOUNT_TYPES,
    TX_TYPE_BALANCE_ADJUSTMENT, TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT,
    TX_TYPE_OPENING_CASH, TX_TYPE_SHARES_IN, TX_TYPE_TRANSFER,
)
from ebenezer.finance.date_utils import add_years_clamped, user_today
from ebenezer.finance.decumulation_models import (
    normalize_retirement_spend_mode, resolve_partner_work_horizon,
    validate_bootstrap_threshold_months,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT, adjust_ss_benefit_for_claim_age,
    calculate_payable_ss_with_earnings_test, calculate_spousal_ss_top_up,
    compute_real_pension_at_age, fold_single_filer_owner_amounts,
    normalize_filing_status, resolve_effective_has_partner,
    resolve_effective_individual_owner,
)
from ebenezer.db.buckets_and_history import (
    compute_portfolio_buckets, compute_ytd_retirement_distributions_in_conn,
)
from ebenezer.db.categories_and_payees import (
    default_spend_tier_for_category, format_category_display_label,
    is_untouched_seed_category_rule_row, list_category_rules,
    normalize_spending_or_system_category, resolve_category_rule_entry,
)
from ebenezer.db.connection import (
    get_db_connection, list_capex_items, resolve_clamped_inflation_rate, validate_iso_date,
)
from ebenezer.db.profile_and_quotes import get_user_profile, normalize_itemized_deduction_mode
from ebenezer.db.transactions import load_splits_by_tx_ids

logger = logging.getLogger(__name__)

def _effective_spending_flow_group(
    cat_key: str,
    rules_by_cat: Optional[Mapping[str, Mapping[str, Any]]],
) -> str:
    fg = str(resolve_category_rule_entry(cat_key, rules_by_cat or {})["flow_group"])
    if fg in SPENDING_CATEGORY_FLOW_GROUPS:
        return fg
    return FLOW_GROUP_ESSENTIAL if cat_key == "interest" else default_spend_tier_for_category(cat_key)


def _build_sankey_period_payload(
    period_key: str,
    period_label: str,
    start_date: str,
    end_date: str,
    inflows: Dict[str, float],
    cat_spend: Dict[str, float],
    rules_by_cat: Dict[str, Dict[str, Any]],
    prorate_factor: float = 1.0,
    loan_payments: float = 0.0,
    top_payees: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Constructs a balanced Cash-Flow Sankey structure for `period_key` (`last_12m`, `ytd`,
    or `last_calendar_year`) with pre-computed Top-N views (`5`, `8`, `12`, `15`) so the
    JavaScript renderer performs zero financial arithmetic.
    """
    taxes_paid = round(float(cat_spend.get("taxes", 0.0)), 2)
    loan_paid = round(max(0.0, float(loan_payments)), 2)
    non_tax_cats: List[Dict[str, Any]] = []
    for c_key, raw_amt in cat_spend.items():
        if c_key == "taxes" or raw_amt <= 0.005:
            continue
        amt = round(float(raw_amt), 2)
        rule = rules_by_cat.get(c_key)
        tier = _effective_spending_flow_group(c_key, rules_by_cat)
        ann_max = float(rule["annual_max_dollars"]) if (rule and rule.get("annual_max_dollars") is not None) else None
        eff_max = round(ann_max * prorate_factor, 2) if ann_max is not None else None
        over_max = round(max(0.0, amt - eff_max), 2) if (eff_max is not None and amt > eff_max) else 0.0
        non_tax_cats.append(
            {
                "category_key": c_key,
                "label": format_category_display_label(c_key, (rule or {}).get("display_name")),
                "amount": amt,
                "spend_tier": tier,
                "annual_max_dollars": ann_max,
                "period_max_dollars": eff_max,
                "over_max_dollars": over_max,
                "is_over_max": bool(over_max > 0.0),
            }
        )
    non_tax_cats.sort(key=lambda x: (-float(x["amount"]), str(x["category_key"])))

    tax_rule = rules_by_cat.get("taxes")
    tax_ann_max = (
        float(tax_rule["annual_max_dollars"])
        if (tax_rule and tax_rule.get("annual_max_dollars") is not None)
        else None
    )
    tax_eff_max = round(tax_ann_max * prorate_factor, 2) if tax_ann_max is not None else None
    tax_over_max = (
        round(max(0.0, taxes_paid - tax_eff_max), 2)
        if (tax_eff_max is not None and taxes_paid > tax_eff_max)
        else 0.0
    )

    in_earned = round(max(0.0, float(inflows.get("earned_salary", 0.0))), 2)
    in_ret_contrib = round(
        max(0.0, float(inflows.get("external_retirement_contributions", 0.0))), 2
    )
    in_ss = round(max(0.0, float(inflows.get("social_security", 0.0))), 2)
    in_pen = round(max(0.0, float(inflows.get("pension", 0.0))), 2)
    in_yield = round(max(0.0, float(inflows.get("taxable_yield", 0.0))), 2)
    in_other = round(max(0.0, float(inflows.get("other_inflows", 0.0))), 2)

    total_inflows = round(
        in_earned + in_ret_contrib + in_ss + in_pen + in_yield + in_other, 2
    )
    total_cat_spend = round(sum(float(x["amount"]) for x in non_tax_cats), 2)
    total_outflows = round(total_cat_spend + taxes_paid + loan_paid, 2)

    principal_draw = round(max(0.0, total_outflows - total_inflows), 2)
    net_savings = round(max(0.0, total_inflows - total_outflows), 2)
    hub_total = round(max(total_inflows, total_outflows), 2)

    source_nodes_base = [
        ("earned_salary", "Earned Salary", in_earned, "bucket:earned"),
        (
            "external_retirement_contributions",
            "Payroll Retirement Contributions",
            in_ret_contrib,
            "contribution",
        ),
        ("social_security", "Social Security", in_ss, "social_security"),
        ("pension", "Pension", in_pen, "pension"),
        ("taxable_yield", "Taxable Dividends & Interest", in_yield, "bucket:taxable_yield"),
        ("other_inflows", "Other Cash Inflows", in_other, "other_inflow"),
        ("principal_draw", "Principal Draw", principal_draw, ""),
    ]
    active_sources = [
        {"key": k, "label": lbl, "amount": amt, "filter_category": fcat}
        for k, lbl, amt, fcat in source_nodes_base
        if amt > 0.005
    ]

    grouped_by_parent: Dict[str, List[Dict[str, Any]]] = {}
    for item in non_tax_cats:
        p_key = str(item["category_key"]).split(":", 1)[0].strip()
        grouped_by_parent.setdefault(p_key, []).append(item)

    rollup_categories: List[Dict[str, Any]] = []
    for parent_key, group in grouped_by_parent.items():
        amount = round(sum(float(c["amount"]) for c in group), 2)
        parent_rule = rules_by_cat.get(parent_key)
        parent_label = format_category_display_label(
            parent_key, (parent_rule or {}).get("display_name")
        )
        if parent_rule is not None and str(parent_rule.get("flow_group") or "") in (
            FLOW_GROUP_ESSENTIAL,
            FLOW_GROUP_DISCRETIONARY,
        ):
            p_tier = str(parent_rule["flow_group"])
        else:
            distinct_tiers = {str(c["spend_tier"]) for c in group}
            if len(distinct_tiers) == 1:
                p_tier = next(iter(distinct_tiers))
            else:
                tier_subtotals: Dict[str, float] = {}
                for c in group:
                    t_name = str(c["spend_tier"])
                    tier_subtotals[t_name] = round(
                        tier_subtotals.get(t_name, 0.0) + float(c["amount"]), 2
                    )
                max_sub = max(tier_subtotals.values())
                tied_tiers = [t for t, sub in tier_subtotals.items() if abs(sub - max_sub) < 1e-9]
                def_tier = default_spend_tier_for_category(parent_key)
                p_tier = def_tier if def_tier in tied_tiers else sorted(tied_tiers)[0]

        if parent_rule is not None and parent_rule.get("annual_max_dollars") is not None:
            p_ann_max: Optional[float] = float(parent_rule["annual_max_dollars"])
            p_eff_max: Optional[float] = round(p_ann_max * prorate_factor, 2)
            p_own_over = round(max(0.0, amount - p_eff_max), 2) if amount > p_eff_max else 0.0
        else:
            p_ann_max = None
            p_eff_max = None
            p_own_over = 0.0

        children_over = round(
            sum(float(c["over_max_dollars"]) for c in group if c["category_key"] != parent_key),
            2,
        )
        over_max_dollars = max(p_own_over, children_over)
        is_over_max = bool(over_max_dollars > 0.0)

        has_subcategories = any(":" in str(c["category_key"]) for c in group)
        subcategories: List[Dict[str, Any]] = (
            [
                {
                    "category_key": str(c["category_key"]),
                    "label": str(c["label"]),
                    "amount": float(c["amount"]),
                    "is_over_max": bool(c["is_over_max"]),
                    "over_max_dollars": float(c["over_max_dollars"]),
                }
                for c in sorted(
                    group,
                    key=lambda x: (-float(x["amount"]), str(x["category_key"])),
                )
            ]
            if has_subcategories
            else []
        )
        rollup_categories.append(
            {
                "category_key": parent_key,
                "label": parent_label,
                "amount": amount,
                "spend_tier": p_tier,
                "annual_max_dollars": p_ann_max,
                "period_max_dollars": p_eff_max,
                "over_max_dollars": over_max_dollars,
                "is_over_max": is_over_max,
                "has_subcategories": has_subcategories,
                "subcategories": subcategories,
                "filter_category": f"parent:{parent_key}" if has_subcategories else parent_key,
            }
        )
    rollup_categories.sort(key=lambda x: (-float(x["amount"]), str(x["category_key"])))

    def _build_topn_views_for(
        cat_rows: List[Dict[str, Any]],
        *,
        include_rollup_meta: bool,
    ) -> Dict[str, Dict[str, Any]]:
        out_views: Dict[str, Dict[str, Any]] = {}
        for top_n in (5, 8, 12, 15):
            head_cats = cat_rows[:top_n]
            tail_cats = cat_rows[top_n:]
            dest_items: List[Dict[str, Any]] = []
            for item in head_cats:
                lbl = (
                    f"{item['label']} (Over max +${item['over_max_dollars']:,.0f})"
                    if item["is_over_max"]
                    else item["label"]
                )
                dest_entry: Dict[str, Any] = {
                    "key": item["category_key"],
                    "label": lbl,
                    "base_label": item["label"],
                    "amount": item["amount"],
                    "spend_tier": item["spend_tier"],
                    "annual_max_dollars": item["annual_max_dollars"],
                    "over_max_dollars": item["over_max_dollars"],
                    "is_over_max": item["is_over_max"],
                    "filter_category": (
                        item["filter_category"] if include_rollup_meta else item["category_key"]
                    ),
                }
                if include_rollup_meta:
                    dest_entry["has_subcategories"] = bool(item.get("has_subcategories"))
                    dest_entry["subcategories"] = list(item.get("subcategories") or [])
                dest_items.append(dest_entry)
            if tail_cats:
                other_amt = round(sum(float(x["amount"]) for x in tail_cats), 2)
                other_over = round(sum(float(x["over_max_dollars"]) for x in tail_cats), 2)
                other_lbl = f"Other ({len(tail_cats)} categories)"
                if other_over > 0.0:
                    other_lbl = f"{other_lbl} (Over max +${other_over:,.0f})"
                dest_items.append(
                    {
                        "key": "other_grouped",
                        "label": other_lbl,
                        "base_label": f"Other ({len(tail_cats)} categories)",
                        "amount": other_amt,
                        "spend_tier": "mixed",
                        "annual_max_dollars": None,
                        "over_max_dollars": other_over,
                        "is_over_max": bool(other_over > 0.0),
                        "filter_category": "",
                    }
                )
            if taxes_paid > 0.005:
                tax_lbl = (
                    f"Taxes (Over max +${tax_over_max:,.0f})"
                    if tax_over_max > 0.0
                    else "Taxes"
                )
                dest_items.append(
                    {
                        "key": "taxes",
                        "label": tax_lbl,
                        "base_label": "Taxes",
                        "amount": taxes_paid,
                        "spend_tier": _effective_spending_flow_group("taxes", rules_by_cat),
                        "annual_max_dollars": tax_ann_max,
                        "over_max_dollars": tax_over_max,
                        "is_over_max": bool(tax_over_max > 0.0),
                        "filter_category": "taxes",
                    }
                )
            if loan_paid > 0.005:
                dest_items.append(
                    {
                        "key": "loan_payments",
                        "label": "Loan Payments (Principal & P&I)",
                        "base_label": "Loan Payments (Principal & P&I)",
                        "amount": loan_paid,
                        "spend_tier": "essential",
                        "annual_max_dollars": None,
                        "over_max_dollars": 0.0,
                        "is_over_max": False,
                        "filter_category": "",
                    }
                )
            if net_savings > 0.005:
                dest_items.append(
                    {
                        "key": "net_savings",
                        "label": "Net Additions to Savings",
                        "base_label": "Net Additions to Savings",
                        "amount": net_savings,
                        "spend_tier": "savings",
                        "annual_max_dollars": None,
                        "over_max_dollars": 0.0,
                        "is_over_max": False,
                        "filter_category": "",
                    }
                )
            out_views[str(top_n)] = {
                "sources": active_sources,
                "destinations": dest_items,
                "hub_total": hub_total,
            }
        return out_views

    views = _build_topn_views_for(non_tax_cats, include_rollup_meta=False)
    rollup_views = _build_topn_views_for(rollup_categories, include_rollup_meta=True)

    over_max_count = sum(1 for x in non_tax_cats if x["is_over_max"]) + (1 if tax_over_max > 0.0 else 0)
    payload: Dict[str, Any] = {
        "period_key": period_key,
        "period_label": period_label,
        "start_date": start_date,
        "end_date": end_date,
        "sources": active_sources,
        "total_inflows": total_inflows,
        "total_outflows": total_outflows,
        "principal_draw": principal_draw,
        "net_savings": net_savings,
        "hub_total": hub_total,
        "over_max_count": over_max_count,
        "categories": non_tax_cats,
        "rollup_categories": rollup_categories,
        "taxes_paid": taxes_paid,
        "loan_payments": loan_paid,
        "views": views,
        "rollup_views": rollup_views,
    }
    if top_payees is not None:
        payload["top_payees"] = top_payees
    return payload


def resolve_household_paycheck_weights(
    profile: Mapping[str, Any],
    *,
    has_partner: bool,
    p1_retired: bool,
    p2_retired: bool,
) -> Tuple[float, float]:
    """Returns `(p1_weight, p2_weight)` for splitting joint/bootstrap net pay across partners."""
    p1_joint_share = max(
        0.0,
        min(
            1.0,
            float(
                profile.get(
                    DecumulationKeys.JOINT_PAYCHECK_P1_SHARE_PCT,
                    DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT,
                )
            )
            / 100.0,
        ),
    )
    if not has_partner or p2_retired:
        return (0.0 if p1_retired else 1.0), 0.0
    if p1_retired:
        return 0.0, 1.0
    return p1_joint_share, 1.0 - p1_joint_share


def accumulate_cash_leg_into(
    leg_amt: float,
    leg_cat: str,
    acct_type_s: str,
    inflows_dict: Dict[str, float],
    cat_outflows_dict: Dict[str, float],
    cat_credits_dict: Dict[str, float],
    rules_by_cat: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> bool:
    """
    Classifies a single cash transaction/split leg via SQLite `category_rules.flow_group`
    into `inflows_dict` or expense outflows/credits. Returns `True` when the leg hits a
    spendable expense category.
    """
    fg = str(resolve_category_rule_entry(leg_cat, rules_by_cat or {})["flow_group"])
    if leg_amt > 0.0:
        if acct_type_s in TAX_SHELTERED_ACCOUNT_TYPES:
            return False
        if fg == FLOW_GROUP_EARNED_INCOME:
            inflows_dict["earned_salary"] += leg_amt
        elif fg == FLOW_GROUP_SOCIAL_SECURITY:
            inflows_dict["social_security"] += leg_amt
        elif fg == FLOW_GROUP_PENSION_ANNUITY:
            inflows_dict["pension"] += leg_amt
        elif fg == FLOW_GROUP_YIELD_INCOME:
            inflows_dict["taxable_yield"] += leg_amt
        elif fg == FLOW_GROUP_OTHER_INFLOW:
            inflows_dict["other_inflows"] += leg_amt
        elif fg in SPENDING_CATEGORY_FLOW_GROUPS:
            cat_credits_dict[leg_cat] = cat_credits_dict.get(leg_cat, 0.0) + leg_amt
            return True
        return False
    if leg_amt < 0.0 and fg == FLOW_GROUP_EARNED_INCOME:
        if acct_type_s not in TAX_SHELTERED_ACCOUNT_TYPES:
            inflows_dict["earned_salary"] += leg_amt
        return False
    if leg_amt < 0.0 and (fg in SPENDING_CATEGORY_FLOW_GROUPS or leg_cat == "interest"):
        cat_outflows_dict[leg_cat] = cat_outflows_dict.get(leg_cat, 0.0) + abs(leg_amt)
        return True
    return False


def _is_external_ret_contrib_category(
    cat_key: str,
    rules_by_cat: Optional[Mapping[str, Mapping[str, Any]]],
) -> bool:
    fg = str(resolve_category_rule_entry(cat_key, rules_by_cat or {})["flow_group"])
    return fg in (FLOW_GROUP_RETIREMENT_CONTRIBUTION, FLOW_GROUP_EARNED_INCOME)


def _extract_row_cash_flow_events(
    r: Mapping[str, Any],
    splits_for_row: Sequence[Mapping[str, Any]],
    *,
    all_loan_acct_ids: Set[int],
    all_acct_types_by_id: Mapping[int, str],
    linked_capex_tx_ids: Set[int],
    rules_by_cat: Optional[Mapping[str, Mapping[str, Any]]] = None,
    open_loan_acct_ids: Optional[Set[int]] = None,
    open_accts_info: Optional[Mapping[int, Mapping[str, Any]]] = None,
) -> Tuple[
    float,
    float,
    float,
    List[Tuple[int, float]],
    List[int],
    List[Tuple[float, str, str, bool]],
]:
    """
    Canonical per-row register cash-flow event extractor (`DRY-14`, `MF-25`, `MF-30`) shared across
    `_compute_sankey_for_window` and `compute_register_cash_flow_telemetry`:
      - Returns `(loan_payment_amt, ext_ret_contrib_total, excluded_capex_amt, workplace_xfers,
        linked_open_loan_aids, cash_legs)`.
      - Counts loan principal/P&I transfers across all `ACCOUNT_TYPE_LOAN` accounts (including
        paid-off loans during historical windows) while strictly excluding `Liability -> Liability`
        refinance rollovers (`src_xfer_type in LIABILITY_ACCOUNT_TYPES`).
    """
    tx_id = int(r["id"])
    aid = int(r["account_id"])
    tx_t = str(r["tx_type"] or TX_TYPE_CASH_OUT).strip().lower()
    acct_type = str(r["acct_type"] or "").strip().lower()
    acct_is_inherited = bool(r["acct_is_inherited"])
    amt = float(r["amount"])
    sh_d = float(r["shares_delta"] or 0.0)
    raw_cat = str(r["category"] or "").strip()
    cat = normalize_spending_or_system_category(raw_cat, "") if raw_cat else ""
    memo_str = (
        str(r["memo"] or "").strip()
        if ("memo" in r if isinstance(r, dict) else "memo" in r.keys())
        else ""
    )

    loan_payment_amt = 0.0
    if (
        aid in all_loan_acct_ids
        and amt > 0.0
        and (
            tx_t == TX_TYPE_TRANSFER
            or r["transfer_account_id"] is not None
            or r["transfer_tx_id"] is not None
        )
    ):
        cp_aid = (
            r["cp_account_id"]
            if ("cp_account_id" in r if isinstance(r, dict) else "cp_account_id" in r.keys())
            else None
        )
        src_xfer_aid = (
            int(r["transfer_account_id"])
            if r["transfer_account_id"] is not None
            else (int(cp_aid) if cp_aid is not None else None)
        )
        src_xfer_type = all_acct_types_by_id.get(src_xfer_aid, "") if src_xfer_aid is not None else ""
        if src_xfer_type not in LIABILITY_ACCOUNT_TYPES:
            loan_payment_amt = amt

    is_ext_ret_row = (
        not acct_is_inherited
        and acct_type in (ACCOUNT_TYPE_TRADITIONAL, ACCOUNT_TYPE_ROTH, ACCOUNT_TYPE_HSA)
        and r["transfer_account_id"] is None
        and r["transfer_tx_id"] is None
        and tx_t != TX_TYPE_TRANSFER
    )

    ext_ret_total = 0.0
    excluded_capex = 0.0
    workplace_xfers: List[Tuple[int, float]] = []
    linked_open_loans: List[int] = []
    cash_legs: List[Tuple[float, str, str, bool]] = []

    if int(r["is_split"] or 0) == 1:
        if tx_id in linked_capex_tx_ids:
            if amt < 0.0:
                excluded_capex = abs(amt)
            return loan_payment_amt, 0.0, excluded_capex, workplace_xfers, linked_open_loans, cash_legs

        linked_any_loan = any(
            sp.get("transfer_account_id") is not None
            and int(sp["transfer_account_id"]) in all_loan_acct_ids
            and float(sp["amount"]) < 0.0
            for sp in splits_for_row
        )
        if open_loan_acct_ids and acct_type not in LIABILITY_ACCOUNT_TYPES:
            linked_open_loans = [
                int(sp["transfer_account_id"])
                for sp in splits_for_row
                if sp.get("transfer_account_id") is not None
                and int(sp["transfer_account_id"]) in open_loan_acct_ids
                and float(sp["amount"]) < 0.0
            ]
        for sp in splits_for_row:
            sp_amt = float(sp["amount"])
            raw_sp_cat = str(sp["category"] or "").strip()
            sp_cat = normalize_spending_or_system_category(raw_sp_cat, "") if raw_sp_cat else ""
            sp_memo = str(sp.get("memo") or "").strip()
            if (
                sp_amt < 0.0
                and sp_cat == "interest"
                and (linked_any_loan or acct_type in (ACCOUNT_TYPE_CREDIT_CARD, ACCOUNT_TYPE_LOAN))
            ):
                sp_cat = "interest_expense"
            if (
                sp["transfer_account_id"] is not None
                or sp.get("transfer_tx_id") is not None
                or sp_cat == "transfer"
            ):
                if (
                    sp["transfer_account_id"] is not None
                    and acct_type in CASH_ACCOUNT_TYPES
                    and sp_amt < 0.0
                ):
                    workplace_xfers.append((int(sp["transfer_account_id"]), abs(sp_amt)))
                continue
            is_sp_ext = (
                is_ext_ret_row
                and tx_t == TX_TYPE_CASH_IN
                and sp_amt > 0.0
                and _is_external_ret_contrib_category(sp_cat, rules_by_cat)
            )
            if is_sp_ext:
                ext_ret_total += sp_amt
            if sp_cat == "capex":
                if sp_amt < 0.0:
                    excluded_capex += abs(sp_amt)
                continue
            if tx_t in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
                cash_legs.append((sp_amt, sp_cat, sp_memo, is_sp_ext))
        return (
            loan_payment_amt,
            ext_ret_total,
            excluded_capex,
            workplace_xfers,
            linked_open_loans,
            cash_legs,
        )

    if is_ext_ret_row and _is_external_ret_contrib_category(cat, rules_by_cat):
        if tx_t == TX_TYPE_CASH_IN and amt > 0.0:
            ext_ret_total = amt
        elif tx_t == TX_TYPE_SHARES_IN and sh_d > 0.0:
            cb_d = float(r["cost_basis_delta"] or 0.0)
            ext_ret_total = cb_d if cb_d > 0.0 else (sh_d * float(r["price_per_share"] or 0.0))

    if tx_id in linked_capex_tx_ids or cat == "capex":
        if amt < 0.0:
            excluded_capex = abs(amt)
        return loan_payment_amt, ext_ret_total, excluded_capex, workplace_xfers, linked_open_loans, cash_legs

    if (
        open_accts_info is not None
        and amt > 0.0
        and not acct_is_inherited
        and acct_type in (ACCOUNT_TYPE_TRADITIONAL, ACCOUNT_TYPE_ROTH)
        and r["transfer_account_id"] is not None
        and int(r["transfer_account_id"]) in open_accts_info
        and open_accts_info[int(r["transfer_account_id"])]["account_type"] in CASH_ACCOUNT_TYPES
    ):
        workplace_xfers.append((aid, amt))

    if tx_t in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
        if amt < 0.0 and cat == "interest" and acct_type in (ACCOUNT_TYPE_CREDIT_CARD, ACCOUNT_TYPE_LOAN):
            cat = "interest_expense"
        cash_legs.append((amt, cat, memo_str, ext_ret_total > 0.0))

    return loan_payment_amt, ext_ret_total, excluded_capex, workplace_xfers, linked_open_loans, cash_legs


DEBT_INTEREST_CATEGORIES = frozenset(
    {
        "interest",
        "interest_expense",
        "loan_interest",
        "mortgage_interest",
        "credit_card_interest",
        "finance_charge",
        "finance_charges",
    }
)
_LOAN_PAYEE_KEYWORDS: Tuple[str, ...] = (
    "mortgage",
    "student loan",
    "auto loan",
    "car loan",
    "heloc",
    "nelnet",
    "mohela",
    "aidvantage",
    "navient",
    "loan payment",
)


def is_debt_interest_leg(category_lower: str, payee_text: str, memo_text: str = "") -> bool:
    if category_lower in DEBT_INTEREST_CATEGORIES:
        return True
    combined = f"{payee_text} {memo_text}".strip().lower()
    return "interest" in combined or "finance charge" in combined


def _is_loan_expense_candidate_payee(payee_text: str, memo_text: str = "") -> bool:
    combined = f"{payee_text} {memo_text}".strip().lower()
    if any(excl in combined for excl in ("escrow", "property tax", "hoa", "homeowner")):
        if not any(kw in combined for kw in ("mortgage", "loan")):
            return False
    return any(kw in combined for kw in _LOAN_PAYEE_KEYWORDS)


def _build_calendar_month_windows(ref_dt: date, count: int = 24) -> List[Tuple[str, str, str, str]]:
    """Returns `count` chronological `(YYYY-MM, Mon YYYY[ MTD], start_iso, end_iso)` buckets ending at `ref_dt`."""
    month_names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    total_m = ref_dt.year * 12 + (ref_dt.month - 1)
    out: List[Tuple[str, str, str, str]] = []
    for m_idx in range(total_m - count + 1, total_m + 1):
        yr = m_idx // 12
        mo = (m_idx % 12) + 1
        start_d = date(yr, mo, 1)
        cal_end = date(yr, 12, 31) if mo == 12 else (date(yr, mo + 1, 1) - timedelta(days=1))
        is_cur = yr == ref_dt.year and mo == ref_dt.month
        end_d = min(ref_dt, cal_end) if is_cur else cal_end
        lbl = f"{month_names[mo - 1]} {yr}" + (" MTD" if (is_cur and end_d < cal_end) else "")
        out.append((f"{yr:04d}-{mo:02d}", lbl, start_d.isoformat(), end_d.isoformat()))
    return out


def _build_calendar_quarter_windows(ref_dt: date, count: int = 12) -> List[Tuple[str, str, str, str]]:
    """Returns `count` chronological `(YYYY-QN, QN YYYY[ QTD], start_iso, end_iso)` buckets ending at `ref_dt`."""
    cur_q = (ref_dt.month - 1) // 3
    total_q = ref_dt.year * 4 + cur_q
    out: List[Tuple[str, str, str, str]] = []
    for q_idx in range(total_q - count + 1, total_q + 1):
        yr = q_idx // 4
        q_zero = q_idx % 4
        q_num = q_zero + 1
        s_mo = q_zero * 3 + 1
        e_mo = s_mo + 2
        start_d = date(yr, s_mo, 1)
        cal_end = date(yr, 12, 31) if e_mo == 12 else (date(yr, e_mo + 1, 1) - timedelta(days=1))
        is_cur = yr == ref_dt.year and q_zero == cur_q
        end_d = min(ref_dt, cal_end) if is_cur else cal_end
        lbl = f"Q{q_num} {yr}" + (" QTD" if (is_cur and end_d < cal_end) else "")
        out.append((f"{yr:04d}-Q{q_num}", lbl, start_d.isoformat(), end_d.isoformat()))
    return out


def _record_payee_leg_into(
    payee_map: Dict[str, Dict[str, Any]],
    raw_payee_s: str,
    leg_amt: float,
    leg_cat: str,
    rules_by_cat: Dict[str, Dict[str, Any]],
) -> None:
    """Accumulates a spendable cash transaction/split leg into `payee_map`."""
    fg = str(resolve_category_rule_entry(leg_cat, rules_by_cat)["flow_group"])
    if not (fg in SPENDING_CATEGORY_FLOW_GROUPS or (leg_cat == "interest" and leg_amt < 0.0)):
        return
    if _effective_spending_flow_group(leg_cat, rules_by_cat) == FLOW_GROUP_NON_RECURRING:
        return
    clean_p = str(raw_payee_s or "").strip() or "Unspecified Payee"
    rec = payee_map.get(clean_p)
    if rec is None:
        rec = {"out": 0.0, "cr": 0.0, "cnt": 0, "cats": {}}
        payee_map[clean_p] = rec
    if leg_amt < 0.0:
        abs_v = abs(leg_amt)
        rec["out"] += abs_v
        rec["cnt"] += 1
        rec["cats"][leg_cat] = rec["cats"].get(leg_cat, 0.0) + abs_v
    elif leg_amt > 0.0:
        rec["cr"] += leg_amt


def _build_top_payees_list(
    payee_map: Dict[str, Dict[str, Any]],
    cat_spend: Dict[str, float],
    rules_by_cat: Dict[str, Dict[str, Any]],
    *,
    limit: int = 15,
) -> List[Dict[str, Any]]:
    """Builds the refund-netted, descending-spend top payees list for a period."""
    p_items: List[Dict[str, Any]] = []
    tot_pk_spend = sum(float(v) for v in cat_spend.values())
    for p_name, rec in payee_map.items():
        net_p = round(max(0.0, float(rec["out"]) - float(rec["cr"])), 2)
        if net_p <= 0.005:
            continue
        cats_dict = rec["cats"]
        prim_cat = (
            max(cats_dict.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if cats_dict
            else "essential"
        )
        prim_lbl = format_category_display_label(
            prim_cat, (rules_by_cat.get(prim_cat) or {}).get("display_name")
        )
        share_pct = round((net_p / tot_pk_spend) * 100.0, 1) if tot_pk_spend > 0.0 else 0.0
        p_items.append(
            {
                "payee": p_name,
                "spend_dollars": net_p,
                "tx_count": max(1, int(rec["cnt"])),
                "primary_category": prim_cat,
                "primary_category_label": prim_lbl,
                "share_of_spend_pct": share_pct,
            }
        )
    p_items.sort(key=lambda x: (-float(x["spend_dollars"]), str(x["payee"]).lower()))
    return p_items[:limit]


def _compute_sankey_for_window(
    conn: sqlite3.Connection,
    start_date: str,
    end_date: str,
    *,
    linked_capex_tx_ids: Set[int],
    rules_by_cat: Dict[str, Dict[str, Any]],
    period_key: str = "custom",
    period_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Computes an untruncated Cash-Flow Sankey payload strictly over `[start_date, end_date]`."""
    norm_start = validate_iso_date(start_date, "start_date")
    norm_end = validate_iso_date(end_date, "end_date")
    if norm_start is None or norm_end is None:
        raise ValueError("start_date and end_date are required.")
    if norm_start > norm_end:
        raise ValueError("start_date cannot be after end_date.")

    all_acct_types_win = {
        int(ar["id"]): str(ar["account_type"] or "").strip().lower()
        for ar in conn.execute("SELECT id, account_type FROM accounts").fetchall()
    }
    all_loan_ids_win = {
        aid_k for aid_k, at_v in all_acct_types_win.items() if at_v == ACCOUNT_TYPE_LOAN
    }

    tx_rows = conn.execute(
        """
        SELECT t.*,
               a.account_type AS acct_type,
               a.is_inherited AS acct_is_inherited,
               (SELECT t_cp.account_id FROM transactions t_cp WHERE t_cp.id = t.transfer_tx_id) AS cp_account_id
        FROM transactions t
        JOIN accounts a ON a.id = t.account_id
        WHERE SUBSTR(t.posted_date, 1, 10) >= ?
          AND SUBSTR(t.posted_date, 1, 10) <= ?
          AND COALESCE(t.reconcile_status, 'active') != 'superseded'
        ORDER BY t.posted_date DESC
        """,
        (norm_start, norm_end),
    ).fetchall()
    split_ids = [int(r["id"]) for r in tx_rows if int(r["is_split"] or 0) == 1]
    splits_by_tx = load_splits_by_tx_ids(conn, split_ids, acct_names={})

    inflows: Dict[str, float] = {
        "earned_salary": 0.0,
        "external_retirement_contributions": 0.0,
        "social_security": 0.0,
        "pension": 0.0,
        "taxable_yield": 0.0,
        "other_inflows": 0.0,
    }
    cat_outflows: Dict[str, float] = {}
    cat_credits: Dict[str, float] = {}
    observed_cats: Set[str] = set()
    payee_map: Dict[str, Dict[str, Any]] = {}
    loan_payments_win = 0.0

    for r in tx_rows:
        acct_type = str(r["acct_type"] or "").strip().lower()
        payee_str = str(r["payee"] or "").strip()
        loan_pay_r, ext_ret_r, _, _, _, cash_legs_r = _extract_row_cash_flow_events(
            r,
            splits_by_tx.get(int(r["id"]), []),
            all_loan_acct_ids=all_loan_ids_win,
            all_acct_types_by_id=all_acct_types_win,
            linked_capex_tx_ids=linked_capex_tx_ids,
            rules_by_cat=rules_by_cat,
        )
        loan_payments_win += loan_pay_r
        inflows["external_retirement_contributions"] += ext_ret_r
        for leg_amt, leg_cat, _, _ in cash_legs_r:
            if accumulate_cash_leg_into(
                leg_amt, leg_cat, acct_type, inflows, cat_outflows, cat_credits, rules_by_cat
            ):
                observed_cats.add(leg_cat)
                _record_payee_leg_into(payee_map, payee_str, leg_amt, leg_cat, rules_by_cat)
    inflows["earned_salary"] = max(0.0, inflows["earned_salary"])

    cat_spend: Dict[str, float] = {}
    for cat in sorted(observed_cats):
        if _effective_spending_flow_group(cat, rules_by_cat) == FLOW_GROUP_NON_RECURRING:
            continue
        net_amt = round(max(0.0, cat_outflows.get(cat, 0.0) - cat_credits.get(cat, 0.0)), 2)
        if net_amt > 0.005:
            cat_spend[cat] = net_amt

    eff_label = period_label or f"{norm_start} to {norm_end}"
    win_days = max(1, (date.fromisoformat(norm_end) - date.fromisoformat(norm_start)).days + 1)
    prorate_factor = (
        1.0 if period_key in ("last_12m", "last_calendar_year") else (win_days / 365.25)
    )
    return _build_sankey_period_payload(
        period_key=period_key,
        period_label=eff_label,
        start_date=norm_start,
        end_date=norm_end,
        inflows=inflows,
        cat_spend=cat_spend,
        rules_by_cat=rules_by_cat,
        prorate_factor=prorate_factor,
        loan_payments=loan_payments_win,
        top_payees=_build_top_payees_list(payee_map, cat_spend, rules_by_cat),
    )


def compute_overview_sankey(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Computes the Cash-Flow Sankey payload over `[start_date, end_date]` (defaulting to Last 12 Months)."""
    norm_end = validate_iso_date(end_date, "end_date")
    norm_start = validate_iso_date(start_date, "start_date")

    user_tz = (
        get_user_profile(db_path=db_path, now_utc=now_utc).get(DecumulationKeys.USER_TIMEZONE)
        if norm_end is None
        else None
    )
    end_dt = date.fromisoformat(norm_end) if norm_end is not None else user_today(user_tz, now_utc)
    start_dt = (
        date.fromisoformat(norm_start)
        if norm_start is not None
        else (add_years_clamped(end_dt, -1) + timedelta(days=1))
    )
    if start_dt > end_dt:
        raise ValueError("start_date cannot be after end_date.")

    capex_items = list_capex_items(db_path=db_path, now_utc=now_utc)
    cat_rules_list = list_category_rules(db_path=db_path)
    rules_by_cat: Dict[str, Dict[str, Any]] = {
        normalize_spending_or_system_category(str(r["category_key"]), ""): r
        for r in cat_rules_list
    }
    linked_capex_tx_ids = {
        int(item["linked_transaction_id"])
        for item in capex_items
        if item.get("linked_transaction_id") is not None and not bool(item.get("is_retired"))
    }

    with get_db_connection(db_path=db_path, write=False) as conn:
        return _compute_sankey_for_window(
            conn,
            start_dt.isoformat(),
            end_dt.isoformat(),
            linked_capex_tx_ids=linked_capex_tx_ids,
            rules_by_cat=rules_by_cat,
            period_key="custom" if (norm_start or norm_end) else "last_12m",
            period_label=None if (norm_start or norm_end) else "Last 12 months",
        )


def compute_register_cash_flow_telemetry(
    db_path: Optional[Union[str, Path]] = None,
    reference_date: Optional[str] = None,
    *,
    profile: Optional[Dict[str, Any]] = None,
    buckets: Optional[Dict[str, Any]] = None,
    capex_items: Optional[List[Dict[str, Any]]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Computes Trailing 12-Month cash inflows broken down into 4 transparent categories
    (strictly excluding internal dividends/interest inside `traditional`, `roth`, and `hsa` accounts),
    user-customizable Essential vs. Discretionary vs. Ignored spend (`category_rules`),
    phase-aware Savings Rate vs. Net Portfolio Withdrawal Rate, True Normalized Annual Run-Rate,
    and multi-period Cash-Flow Sankey diagrams (`last_12m`, `ytd`, `last_calendar_year`).
    """
    profile = dict(profile) if profile is not None else get_user_profile(db_path=db_path, now_utc=now_utc)
    user_tz = str(profile.get(DecumulationKeys.USER_TIMEZONE) or "America/New_York")
    ref_dt = (
        datetime.strptime(reference_date[:10], "%Y-%m-%d").date()
        if reference_date
        else user_today(user_tz, now_utc)
    )
    ref_iso = ref_dt.isoformat()
    cutoff_date = (add_years_clamped(ref_dt, -1) + timedelta(days=1)).isoformat()
    ytd_start = f"{ref_dt.year}-01-01"
    last_cal_year = ref_dt.year - 1
    last_cal_start = f"{last_cal_year}-01-01"
    last_cal_end = f"{last_cal_year}-12-31"
    five_yr_start = f"{max(1900, ref_dt.year - 4)}-01-01"
    earliest_query_date = min(cutoff_date, last_cal_start, five_yr_start)
    current_year_prefix = f"{ref_dt.year}-"

    month_windows = _build_calendar_month_windows(ref_dt, count=24)
    quarter_windows = _build_calendar_quarter_windows(ref_dt, count=12)
    year_windows: List[Tuple[str, str, str, str]] = [
        (
            f"{yr:04d}",
            f"{yr} YTD" if yr == ref_dt.year else f"{yr}",
            f"{yr:04d}-01-01",
            ref_iso if yr == ref_dt.year else f"{yr:04d}-12-31",
        )
        for yr in range(max(1900, ref_dt.year - 4), ref_dt.year + 1)
    ]

    buckets = dict(buckets) if buckets is not None else compute_portfolio_buckets(db_path=db_path, profile=profile, now_utc=now_utc)
    liquid_net_worth = float(buckets["liquid_net_worth"])
    capex_items = list(capex_items) if capex_items is not None else list_capex_items(db_path=db_path, now_utc=now_utc)
    cat_rules_list = list_category_rules(db_path=db_path)
    rules_by_cat: Dict[str, Dict[str, Any]] = {
        normalize_spending_or_system_category(str(r["category_key"]), ""): r
        for r in cat_rules_list
    }
    linked_capex_tx_ids = {
        int(item["linked_transaction_id"])
        for item in capex_items
        if item.get("linked_transaction_id") is not None and not bool(item.get("is_retired"))
    }
    norm_fs = normalize_filing_status(
        str(profile.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT))
    )
    has_partner = resolve_effective_has_partner(
        norm_fs, profile.get(DecumulationKeys.HAS_PARTNER, True)
    )
    raw_p1_by_cf = profile.get("birth_year")
    p1_by_cf_opt = int(raw_p1_by_cf) if raw_p1_by_cf is not None else None
    p1_age_cf = (
        (ref_dt.year - p1_by_cf_opt)
        if p1_by_cf_opt is not None
        else int(profile.get("age") or 40)
    )
    raw_p2_by_cf = profile.get("spouse_birth_year")
    p2_by_cf_opt = (
        int(raw_p2_by_cf) if (has_partner and raw_p2_by_cf is not None) else None
    )
    p2_age_cf = (
        (
            (ref_dt.year - p2_by_cf_opt)
            if p2_by_cf_opt is not None
            else int(profile.get("spouse_age") or p1_age_cf)
        )
        if has_partner
        else p1_age_cf
    )

    with get_db_connection(db_path=db_path, write=False) as conn:
        earliest_cf_row = conn.execute(
            """
            SELECT MIN(SUBSTR(t.posted_date, 1, 10)) AS min_cf_date
            FROM transactions t
            JOIN accounts a ON a.id = t.account_id
            WHERE COALESCE(t.reconcile_status, 'active') != 'superseded'
              AND SUBSTR(t.posted_date, 1, 10) <= ?
              AND EB_LOWER(TRIM(t.category)) != 'opening'
              AND (
                  (
                      t.tx_type IN ('cash_in', 'cash_out')
                      AND NOT (
                          EB_LOWER(TRIM(a.account_type)) IN ('traditional', 'roth', 'hsa')
                          AND t.amount > 0
                          AND COALESCE(t.is_split, 0) = 0
                          AND EB_NORM_CAT(COALESCE(t.category, '')) NOT IN (
                              SELECT category_key FROM category_rules
                              WHERE flow_group IN ('retirement_contribution', 'retirement_distribution', 'earned_income')
                          )
                      )
                  )
                  OR (
                      t.tx_type = 'shares_in'
                      AND EB_NORM_CAT(COALESCE(t.category, '')) IN (
                          SELECT category_key FROM category_rules
                          WHERE flow_group IN ('retirement_contribution', 'earned_income')
                      )
                  )
                  OR (
                      EB_LOWER(TRIM(a.account_type)) = 'loan'
                      AND t.amount > 0
                      AND (
                          t.tx_type = 'transfer'
                          OR t.transfer_account_id IS NOT NULL
                          OR t.transfer_tx_id IS NOT NULL
                      )
                  )
              )
            """,
            (ref_iso,),
        ).fetchone()
        acct_cash_rows = conn.execute(
            """
            SELECT a.id,
                   a.name,
                   a.account_type,
                   a.owner,
                   a.apy_yield,
                   COALESCE(a.is_closed, 0) AS is_closed,
                   COALESCE(a.is_employer_plan, 0) AS is_employer_plan,
                   COALESCE(a.is_inherited, 0) AS is_inherited,
                   COALESCE(SUM(CASE
                       WHEN t.id IS NOT NULL
                        AND COALESCE(t.reconcile_status, 'active') != 'superseded'
                        AND SUBSTR(t.posted_date, 1, 10) <= ?
                       THEN t.amount ELSE 0.0 END), 0.0) AS cash_balance,
                   SUM(CASE
                       WHEN t.id IS NOT NULL
                        AND COALESCE(t.reconcile_status, 'active') != 'superseded'
                        AND t.tx_type NOT IN (?, ?)
                       THEN 1 ELSE 0 END) AS non_opening_tx_count
            FROM accounts a
            LEFT JOIN transactions t ON t.account_id = a.id
            GROUP BY a.id
            ORDER BY a.id ASC
            """,
            (ref_iso, TX_TYPE_OPENING_CASH, TX_TYPE_BALANCE_ADJUSTMENT),
        ).fetchall()
        tx_rows = conn.execute(
            """
            SELECT t.*,
                   a.account_type AS acct_type,
                   a.owner AS acct_owner,
                   a.is_inherited AS acct_is_inherited,
                   COALESCE(a.is_employer_plan, 0) AS acct_is_employer_plan,
                   (SELECT t_cp.account_id FROM transactions t_cp WHERE t_cp.id = t.transfer_tx_id) AS cp_account_id
            FROM transactions t
            JOIN accounts a ON a.id = t.account_id
            WHERE SUBSTR(t.posted_date, 1, 10) >= ?
              AND SUBSTR(t.posted_date, 1, 10) <= ?
              AND COALESCE(t.reconcile_status, 'active') != 'superseded'
            ORDER BY t.posted_date DESC
            """,
            (earliest_query_date, ref_iso),
        ).fetchall()
        split_tx_ids_in_window = [int(r["id"]) for r in tx_rows if int(r["is_split"] or 0) == 1]
        splits_by_tx = load_splits_by_tx_ids(conn, split_tx_ids_in_window, acct_names={})
        ytd_ret_cf = compute_ytd_retirement_distributions_in_conn(
            conn,
            ytd_start_iso=ytd_start,
            as_of_iso=ref_iso,
            has_partner=has_partner,
            p1_age=p1_age_cf,
            p2_age=p2_age_cf,
            p1_birth_year=p1_by_cf_opt,
            p2_birth_year=p2_by_cf_opt,
        )
        cat_tx_counts_total = {
            str(cr["ck"]): int(cr["total_cnt"] or 0)
            for cr in conn.execute(
                """
                SELECT ck, SUM(cnt) AS total_cnt
                FROM (
                    SELECT EB_NORM_CAT(category) AS ck, COUNT(*) AS cnt
                    FROM transactions
                    WHERE COALESCE(is_split, 0) = 0
                      AND COALESCE(reconcile_status, 'active') != 'superseded'
                      AND TRIM(COALESCE(category, '')) != ''
                    GROUP BY EB_NORM_CAT(category)
                    UNION ALL
                    SELECT EB_NORM_CAT(ts.category) AS ck, COUNT(*) AS cnt
                    FROM transaction_splits ts
                    JOIN transactions t ON t.id = ts.transaction_id
                    WHERE COALESCE(t.is_split, 0) = 1
                      AND COALESCE(t.reconcile_status, 'active') != 'superseded'
                      AND ts.transfer_account_id IS NULL
                      AND TRIM(COALESCE(ts.category, '')) != ''
                    GROUP BY EB_NORM_CAT(ts.category)
                )
                WHERE ck != ''
                GROUP BY ck
                """
            ).fetchall()
        }

    min_cf_iso = str(earliest_cf_row["min_cf_date"] or "").strip()[:10] if earliest_cf_row else ""
    if min_cf_iso:
        earliest_cf_dt = datetime.strptime(min_cf_iso, "%Y-%m-%d").date()
        register_history_days = max(1, (ref_dt - earliest_cf_dt).days + 1)
        register_history_months = round(
            max(12.0, register_history_days / 30.4375)
            if register_history_days >= 350
            else (register_history_days / 30.4375),
            1,
        )
    else:
        register_history_days = 0
        register_history_months = 0.0

    open_accts_info: Dict[int, Dict[str, Any]] = {}
    open_liab_accts_by_id: Dict[int, Dict[str, Any]] = {}
    open_loan_accts: Dict[int, Dict[str, Any]] = {}
    all_loan_acct_ids: Set[int] = set()
    all_acct_types_by_id: Dict[int, str] = {}
    open_workplace_ret_accts: List[Dict[str, Any]] = []
    open_checking_cash_list: List[float] = []
    open_pure_cash_list: List[float] = []
    any_non_opening_bank_activity = False

    for ar in acct_cash_rows:
        aid_i = int(ar["id"])
        is_cl = bool(ar["is_closed"])
        at_s = str(ar["account_type"] or "").strip().lower()
        ow_s = resolve_effective_individual_owner(ar["owner"], has_partner)
        all_acct_types_by_id[aid_i] = at_s
        if at_s == ACCOUNT_TYPE_LOAN:
            all_loan_acct_ids.add(aid_i)
        is_emp_p = bool(ar["is_employer_plan"]) and not bool(ar["is_inherited"])
        c_bal = float(ar["cash_balance"] or 0.0)
        non_open_cnt = int(ar["non_opening_tx_count"] or 0)
        raw_apy_f = float(ar["apy_yield"] or 0.0)
        apr_pct = round(raw_apy_f * 100.0 if raw_apy_f <= 1.0 else raw_apy_f, 2)
        if not is_cl:
            info_obj = {
                "id": aid_i,
                "name": str(ar["name"]),
                "account_type": at_s,
                "owner": ow_s,
                "is_employer_plan": is_emp_p,
                "apy_yield": raw_apy_f,
                "apr_pct": apr_pct,
                "cash_balance": round(c_bal, 2),
                "non_opening_tx_count": non_open_cnt,
            }
            open_accts_info[aid_i] = info_obj
            if at_s in CASH_ACCOUNT_TYPES and non_open_cnt > 0:
                any_non_opening_bank_activity = True
            if at_s == "checking":
                open_checking_cash_list.append(c_bal)
            elif at_s == "cash":
                open_pure_cash_list.append(c_bal)
            if at_s in LIABILITY_ACCOUNT_TYPES:
                open_liab_accts_by_id[aid_i] = info_obj
            if at_s == ACCOUNT_TYPE_LOAN and c_bal < -0.005:
                open_loan_accts[aid_i] = info_obj
            if is_emp_p and at_s in (ACCOUNT_TYPE_TRADITIONAL, ACCOUNT_TYPE_ROTH):
                open_workplace_ret_accts.append(info_obj)

    reg_earned_12m = 0.0
    reg_earned_p1_12m = 0.0
    reg_earned_p2_12m = 0.0
    reg_earned_joint_12m = 0.0
    reg_ss_pension_12m = 0.0
    reg_taxable_yield_12m = 0.0
    reg_other_one_off_12m = 0.0
    excluded_sheltered_yield_12m = 0.0

    essential_spend = 0.0
    discretionary_spend = 0.0
    ignored_spend_12m = 0.0
    excluded_capex_outlays = 0.0
    rmd_withdrawn_ytd = float(ytd_ret_cf[DecumulationKeys.RMD_WITHDRAWN_YTD])
    person_1_rmd_withdrawn_ytd = float(ytd_ret_cf[DecumulationKeys.PERSON_1_RMD_WITHDRAWN_YTD])
    person_2_rmd_withdrawn_ytd = float(ytd_ret_cf[DecumulationKeys.PERSON_2_RMD_WITHDRAWN_YTD])
    person_1_emp_rmd_withdrawn_ytd = float(ytd_ret_cf["person_1_emp_rmd_withdrawn_ytd"])
    person_2_emp_rmd_withdrawn_ytd = float(ytd_ret_cf["person_2_emp_rmd_withdrawn_ytd"])
    beneficiary_rmd_withdrawn_ytd = float(
        ytd_ret_cf[DecumulationKeys.BENEFICIARY_RMD_WITHDRAWN_YTD]
    )
    qcd_ytd = float(ytd_ret_cf[DecumulationKeys.QCD_YTD])
    person_1_qcd_ytd = float(ytd_ret_cf[DecumulationKeys.PERSON_1_QCD_YTD])
    person_2_qcd_ytd = float(ytd_ret_cf[DecumulationKeys.PERSON_2_QCD_YTD])
    beneficiary_qcd_ytd = float(ytd_ret_cf[DecumulationKeys.BENEFICIARY_QCD_YTD])
    ineligible_employer_plan_qcd_ytd = float(ytd_ret_cf["ineligible_employer_plan_qcd_ytd"])
    under_age_qcd_ytd = float(ytd_ret_cf["under_age_qcd_ytd"])
    over_cap_qcd_ytd = float(ytd_ret_cf["over_cap_qcd_ytd"])
    person_1_non_rmd_trad_withdrawn_ytd = float(ytd_ret_cf["person_1_non_rmd_trad_withdrawn_ytd"])
    person_2_non_rmd_trad_withdrawn_ytd = float(ytd_ret_cf["person_2_non_rmd_trad_withdrawn_ytd"])
    roth_converted_ytd = float(ytd_ret_cf[DecumulationKeys.ROTH_CONVERTED_YTD])
    person_1_roth_converted_ytd = float(ytd_ret_cf[DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD])
    person_2_roth_converted_ytd = float(ytd_ret_cf[DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD])
    sepp_withdrawn_ytd = float(ytd_ret_cf[DecumulationKeys.SEPP_WITHDRAWN_YTD])
    person_1_sepp_withdrawn_ytd = float(ytd_ret_cf[DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD])
    person_2_sepp_withdrawn_ytd = float(ytd_ret_cf[DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD])

    auto_trad_contrib_12m = 0.0
    auto_trad_contrib_p1_12m = 0.0
    auto_trad_contrib_p2_12m = 0.0
    auto_roth_hsa_contrib_12m = 0.0
    auto_roth_hsa_contrib_p1_12m = 0.0
    auto_roth_hsa_contrib_p2_12m = 0.0
    workplace_plan_funded_12m_by_acct_id: Dict[int, float] = {}

    def _record_sheltered_contrib_12m(acct_id_i: int, acct_t_s: str, owner_s: str, contrib_amt: float) -> None:
        nonlocal auto_trad_contrib_12m, auto_trad_contrib_p1_12m, auto_trad_contrib_p2_12m
        nonlocal auto_roth_hsa_contrib_12m, auto_roth_hsa_contrib_p1_12m, auto_roth_hsa_contrib_p2_12m
        workplace_plan_funded_12m_by_acct_id[acct_id_i] = (
            workplace_plan_funded_12m_by_acct_id.get(acct_id_i, 0.0) + contrib_amt
        )
        if acct_t_s == ACCOUNT_TYPE_TRADITIONAL:
            auto_trad_contrib_12m += contrib_amt
            if owner_s == ACCOUNT_OWNER_PERSON_2:
                auto_trad_contrib_p2_12m += contrib_amt
            else:
                auto_trad_contrib_p1_12m += contrib_amt
        else:
            auto_roth_hsa_contrib_12m += contrib_amt
            if owner_s == ACCOUNT_OWNER_PERSON_2:
                auto_roth_hsa_contrib_p2_12m += contrib_amt
            else:
                auto_roth_hsa_contrib_p1_12m += contrib_amt

    def _empty_inflow_bucket() -> Dict[str, float]:
        return {
            "earned_salary": 0.0, "external_retirement_contributions": 0.0,
            "social_security": 0.0, "pension": 0.0, "taxable_yield": 0.0, "other_inflows": 0.0,
        }

    period_keys = ("last_12m", "ytd", "last_calendar_year")
    period_inflows: Dict[str, Dict[str, float]] = {pk: _empty_inflow_bucket() for pk in period_keys}
    period_cat_spend: Dict[str, Dict[str, float]] = {pk: {} for pk in period_keys}
    cat_outflows: Dict[str, Dict[str, float]] = {pk: {} for pk in period_keys}
    cat_credits: Dict[str, Dict[str, float]] = {pk: {} for pk in period_keys}
    raw_cat_totals_12m: Dict[str, float] = {}
    raw_cat_totals_ytd: Dict[str, float] = {}
    raw_cat_totals_last_yr: Dict[str, float] = {}
    cat_inflows_by_period: Dict[str, Dict[str, float]] = {pk: {} for pk in period_keys}
    non_sheltered_out_12m: Dict[str, float] = {}
    non_sheltered_cr_12m: Dict[str, float] = {}
    observed_expense_cats: Set[str] = set()
    cat_tx_counts_12m: Dict[str, int] = {}

    ts_month_keys = {k for k, _, _, _ in month_windows}
    ts_quarter_keys = {k for k, _, _, _ in quarter_windows}
    ts_year_keys = {k for k, _, _, _ in year_windows}

    ts_inflows: Dict[str, Dict[str, Dict[str, float]]] = {
        "monthly": {k: _empty_inflow_bucket() for k, _, _, _ in month_windows},
        "quarterly": {k: _empty_inflow_bucket() for k, _, _, _ in quarter_windows},
        "annual": {k: _empty_inflow_bucket() for k, _, _, _ in year_windows},
    }
    ts_cat_out: Dict[str, Dict[str, Dict[str, float]]] = {
        "monthly": {k: {} for k, _, _, _ in month_windows},
        "quarterly": {k: {} for k, _, _, _ in quarter_windows},
        "annual": {k: {} for k, _, _, _ in year_windows},
    }
    ts_cat_cr: Dict[str, Dict[str, Dict[str, float]]] = {
        "monthly": {k: {} for k, _, _, _ in month_windows},
        "quarterly": {k: {} for k, _, _, _ in quarter_windows},
        "annual": {k: {} for k, _, _, _ in year_windows},
    }
    ts_loan_paid: Dict[str, Dict[str, float]] = {
        "monthly": {k: 0.0 for k, _, _, _ in month_windows},
        "quarterly": {k: 0.0 for k, _, _, _ in quarter_windows},
        "annual": {k: 0.0 for k, _, _, _ in year_windows},
    }
    period_loan_payments: Dict[str, float] = {
        "last_12m": 0.0,
        "ytd": 0.0,
        "last_calendar_year": 0.0,
    }

    # Top payees accumulators: period -> payee_display -> {"out": float, "cr": float, "cnt": int, "cats": Dict[str, float]}
    payee_accum: Dict[str, Dict[str, Dict[str, Any]]] = {
        "last_12m": {},
        "ytd": {},
        "last_calendar_year": {},
    }

    # Debt service trailing 12M accumulators
    loan_xfer_12m_by_aid: Dict[int, float] = {aid: 0.0 for aid in open_loan_accts}
    sibling_loan_int_12m_by_aid: Dict[int, float] = {aid: 0.0 for aid in open_loan_accts}
    direct_liab_interest_12m = 0.0
    loan_expense_candidates_12m: Dict[str, Dict[str, Any]] = {}

    def _record_payee_leg(
        raw_payee_s: str,
        leg_amt: float,
        leg_cat: str,
        periods_for_row: List[str],
    ) -> None:
        if not periods_for_row:
            return
        for pk in periods_for_row:
            _record_payee_leg_into(payee_accum[pk], raw_payee_s, leg_amt, leg_cat, rules_by_cat)

    def _record_ts_leg(
        leg_amt: float,
        leg_cat: str,
        acct_type_s: str,
        m_key: str,
        q_key: str,
        y_key: str,
    ) -> None:
        for gran, b_key in (("monthly", m_key), ("quarterly", q_key), ("annual", y_key)):
            if b_key in ts_inflows[gran]:
                    accumulate_cash_leg_into(
                        leg_amt,
                        leg_cat,
                        acct_type_s,
                        ts_inflows[gran][b_key],
                        ts_cat_out[gran][b_key],
                        ts_cat_cr[gran][b_key],
                        rules_by_cat,
                    )

    def _record_earned_12m_by_owner(amt: float, acct_owner_s: str) -> None:
        nonlocal reg_earned_12m, reg_earned_p1_12m, reg_earned_p2_12m, reg_earned_joint_12m
        reg_earned_12m += amt
        if acct_owner_s == ACCOUNT_OWNER_PERSON_2:
            reg_earned_p2_12m += amt
        elif acct_owner_s == ACCOUNT_OWNER_JOINT:
            reg_earned_joint_12m += amt
        else:
            reg_earned_p1_12m += amt

    def _accumulate_cash_leg(
        leg_amt: float,
        leg_cat: str,
        acct_type_s: str,
        acct_owner_s: str,
        in_12m_flag: bool,
        periods: List[str],
        m_key: str,
        q_key: str,
        y_key: str,
        parent_payee: str,
        is_ext_ret_contrib: bool = False,
    ) -> None:
        nonlocal reg_ss_pension_12m, reg_taxable_yield_12m
        nonlocal reg_other_one_off_12m, excluded_sheltered_yield_12m
        _record_ts_leg(leg_amt, leg_cat, acct_type_s, m_key, q_key, y_key)
        if leg_amt > 0.0 and acct_type_s in TAX_SHELTERED_ACCOUNT_TYPES:
            if in_12m_flag and not is_ext_ret_contrib:
                excluded_sheltered_yield_12m += leg_amt
            return

        for pk in periods:
            accumulate_cash_leg_into(
                leg_amt,
                leg_cat,
                acct_type_s,
                period_inflows[pk],
                cat_outflows[pk],
                cat_credits[pk],
                rules_by_cat,
            )

        leg_fg = str(resolve_category_rule_entry(leg_cat, rules_by_cat)["flow_group"])
        is_spendable_leg = False
        is_income_leg = False
        if leg_amt > 0.0:
            if leg_fg == FLOW_GROUP_EARNED_INCOME:
                is_income_leg = True
                if in_12m_flag:
                    _record_earned_12m_by_owner(leg_amt, acct_owner_s)
            elif leg_fg in (FLOW_GROUP_SOCIAL_SECURITY, FLOW_GROUP_PENSION_ANNUITY):
                is_income_leg = True
                if in_12m_flag:
                    reg_ss_pension_12m += leg_amt
            elif leg_fg == FLOW_GROUP_YIELD_INCOME:
                is_income_leg = True
                if in_12m_flag:
                    reg_taxable_yield_12m += leg_amt
            elif leg_fg == FLOW_GROUP_OTHER_INFLOW:
                is_income_leg = True
                if in_12m_flag:
                    reg_other_one_off_12m += leg_amt
            elif leg_fg in SPENDING_CATEGORY_FLOW_GROUPS:
                is_spendable_leg = True
        elif leg_amt < 0.0:
            if leg_fg == FLOW_GROUP_EARNED_INCOME:
                if acct_type_s not in TAX_SHELTERED_ACCOUNT_TYPES:
                    is_income_leg = True
                    if in_12m_flag:
                        _record_earned_12m_by_owner(leg_amt, acct_owner_s)
            elif leg_fg in SPENDING_CATEGORY_FLOW_GROUPS or leg_cat == "interest":
                is_spendable_leg = True

        if is_income_leg:
            for pk in periods:
                cat_inflows_by_period[pk][leg_cat] = (
                    cat_inflows_by_period[pk].get(leg_cat, 0.0) + leg_amt
                )
            if in_12m_flag:
                cat_tx_counts_12m[leg_cat] = cat_tx_counts_12m.get(leg_cat, 0) + 1
        elif is_spendable_leg:
            observed_expense_cats.add(leg_cat)
            if in_12m_flag:
                cat_tx_counts_12m[leg_cat] = cat_tx_counts_12m.get(leg_cat, 0) + 1
                if acct_type_s not in TAX_SHELTERED_ACCOUNT_TYPES:
                    if leg_amt < 0.0:
                        non_sheltered_out_12m[leg_cat] = (
                            non_sheltered_out_12m.get(leg_cat, 0.0) + abs(leg_amt)
                        )
                    elif leg_amt > 0.0:
                        non_sheltered_cr_12m[leg_cat] = (
                            non_sheltered_cr_12m.get(leg_cat, 0.0) + leg_amt
                        )
            _record_payee_leg(parent_payee, leg_amt, leg_cat, periods)

    open_loan_ids_set = set(open_loan_accts.keys())
    for r in tx_rows:
        tx_id = int(r["id"])
        aid = int(r["account_id"])
        acct_type = str(r["acct_type"] or "").strip().lower()
        raw_acct_owner = str(r["acct_owner"] or ACCOUNT_OWNER_PERSON_1).strip().lower()
        acct_owner = (
            raw_acct_owner
            if (has_partner and raw_acct_owner == ACCOUNT_OWNER_JOINT)
            else resolve_effective_individual_owner(raw_acct_owner, has_partner)
        )
        eff_indiv_owner = resolve_effective_individual_owner(raw_acct_owner, has_partner)
        p_date = str(r["posted_date"])[:10]
        payee_str = str(r["payee"] or "").strip()

        y_key = p_date[:4]
        m_key = p_date[:7]
        try:
            mo_num = int(p_date[5:7])
            q_key = f"{y_key}-Q{((mo_num - 1) // 3) + 1}"
        except ValueError:
            q_key = ""

        in_12m = p_date >= cutoff_date
        in_ytd = p_date.startswith(current_year_prefix)
        in_last_yr = last_cal_start <= p_date <= last_cal_end

        active_periods: List[str] = []
        if in_12m:
            active_periods.append("last_12m")
        if in_ytd:
            active_periods.append("ytd")
        if in_last_yr:
            active_periods.append("last_calendar_year")

        (
            loan_pay_r,
            ext_ret_r,
            excl_capex_r,
            wp_xfers_r,
            linked_open_loans_r,
            cash_legs_r,
        ) = _extract_row_cash_flow_events(
            r,
            splits_by_tx.get(tx_id, []),
            all_loan_acct_ids=all_loan_acct_ids,
            all_acct_types_by_id=all_acct_types_by_id,
            linked_capex_tx_ids=linked_capex_tx_ids,
            rules_by_cat=rules_by_cat,
            open_loan_acct_ids=open_loan_ids_set,
            open_accts_info=open_accts_info,
        )

        if loan_pay_r > 0.0:
            if in_12m and aid in open_loan_accts:
                loan_xfer_12m_by_aid[aid] = loan_xfer_12m_by_aid.get(aid, 0.0) + loan_pay_r
            for pk in active_periods:
                period_loan_payments[pk] += loan_pay_r
            if m_key in ts_month_keys:
                ts_loan_paid["monthly"][m_key] += loan_pay_r
            if q_key in ts_quarter_keys:
                ts_loan_paid["quarterly"][q_key] += loan_pay_r
            if y_key in ts_year_keys:
                ts_loan_paid["annual"][y_key] += loan_pay_r

        if ext_ret_r > 0.0:
            if in_12m:
                _record_sheltered_contrib_12m(aid, acct_type, eff_indiv_owner, ext_ret_r)
            for pk in active_periods:
                period_inflows[pk]["external_retirement_contributions"] += ext_ret_r
            for gran, b_key in (("monthly", m_key), ("quarterly", q_key), ("annual", y_key)):
                if b_key in ts_inflows[gran]:
                    ts_inflows[gran][b_key]["external_retirement_contributions"] += ext_ret_r

        if in_12m and excl_capex_r > 0.0:
            excluded_capex_outlays += excl_capex_r

        if in_12m and wp_xfers_r:
            for tgt_aid_w, wp_amt_w in wp_xfers_r:
                workplace_plan_funded_12m_by_acct_id[tgt_aid_w] = (
                    workplace_plan_funded_12m_by_acct_id.get(tgt_aid_w, 0.0) + wp_amt_w
                )

        for leg_amt, leg_cat, leg_memo, is_leg_ext in cash_legs_r:
            leg_fg_chk = str(resolve_category_rule_entry(leg_cat, rules_by_cat)["flow_group"])
            if in_12m and leg_amt < 0.0 and (leg_fg_chk in SPENDING_CATEGORY_FLOW_GROUPS or leg_cat == "interest"):
                if _effective_spending_flow_group(leg_cat, rules_by_cat) != FLOW_GROUP_NON_RECURRING:
                    if linked_open_loans_r and is_debt_interest_leg(leg_cat, payee_str, leg_memo):
                        share_each = abs(leg_amt) / len(linked_open_loans_r)
                        for l_aid in linked_open_loans_r:
                            sibling_loan_int_12m_by_aid[l_aid] = (
                                sibling_loan_int_12m_by_aid.get(l_aid, 0.0) + share_each
                            )
                    elif acct_type in (ACCOUNT_TYPE_CREDIT_CARD, ACCOUNT_TYPE_LOAN) and is_debt_interest_leg(
                        leg_cat, payee_str, leg_memo
                    ):
                        direct_liab_interest_12m += abs(leg_amt)
                    elif acct_type in CASH_ACCOUNT_TYPES and _is_loan_expense_candidate_payee(
                        payee_str, leg_memo
                    ):
                        cand_rec = loan_expense_candidates_12m.setdefault(
                            payee_str or "Loan Payment",
                            {"payee": payee_str or "Loan Payment", "dollars": 0.0, "count": 0},
                        )
                        cand_rec["dollars"] += abs(leg_amt)
                        cand_rec["count"] += 1
            _accumulate_cash_leg(
                leg_amt,
                leg_cat,
                acct_type,
                acct_owner,
                in_12m,
                active_periods,
                m_key,
                q_key,
                y_key,
                payee_str,
                is_ext_ret_contrib=is_leg_ext,
            )

    for pk in period_inflows:
        period_inflows[pk]["earned_salary"] = max(0.0, period_inflows[pk]["earned_salary"])

    for cat in sorted(observed_expense_cats):
        out_12m = cat_outflows["last_12m"].get(cat, 0.0)
        cr_12m = cat_credits["last_12m"].get(cat, 0.0)
        net_12m = round(max(0.0, out_12m - cr_12m), 2)
        raw_cat_totals_12m[cat] = net_12m

        out_ytd = cat_outflows["ytd"].get(cat, 0.0)
        cr_ytd = cat_credits["ytd"].get(cat, 0.0)
        raw_cat_totals_ytd[cat] = round(max(0.0, out_ytd - cr_ytd), 2)

        out_lyr = cat_outflows["last_calendar_year"].get(cat, 0.0)
        cr_lyr = cat_credits["last_calendar_year"].get(cat, 0.0)
        raw_cat_totals_last_yr[cat] = round(max(0.0, out_lyr - cr_lyr), 2)

        eff_tier = _effective_spending_flow_group(cat, rules_by_cat)

        if eff_tier == FLOW_GROUP_NON_RECURRING:
            ignored_spend_12m += net_12m
        elif eff_tier == FLOW_GROUP_DISCRETIONARY:
            discretionary_spend += net_12m
        else:
            essential_spend += net_12m

        for pk in ("last_12m", "ytd", "last_calendar_year"):
            out_pk = cat_outflows[pk].get(cat, 0.0)
            cr_pk = cat_credits[pk].get(cat, 0.0)
            net_pk = round(max(0.0, out_pk - cr_pk), 2)
            if eff_tier != FLOW_GROUP_NON_RECURRING and net_pk > 0.005:
                period_cat_spend[pk][cat] = net_pk

    essential_spend = round(essential_spend, 2)
    discretionary_spend = round(discretionary_spend, 2)
    ignored_spend_12m = round(ignored_spend_12m, 2)
    auto_core_spend = round(essential_spend + discretionary_spend, 2)

    if not has_partner:
        reg_earned_p1_12m, reg_earned_p2_12m = fold_single_filer_owner_amounts(
            False, reg_earned_p1_12m, reg_earned_p2_12m, reg_earned_joint_12m
        )
        reg_earned_joint_12m = 0.0

    p1_age = max(18, min(120, int(profile.get(DecumulationKeys.AGE, DEFAULT_PERSON_1_AGE))))
    p2_age = max(18, min(120, int(profile.get(DecumulationKeys.SPOUSE_AGE, DEFAULT_PERSON_2_AGE))))
    p1_ret_age_cfg = max(
        18, min(120, int(profile.get(DecumulationKeys.RETIREMENT_AGE, DEFAULT_RETIREMENT_AGE_USER)))
    )
    p2_ret_age_cfg = max(
        18,
        min(
            120,
            int(profile.get(DecumulationKeys.SPOUSE_RETIREMENT_AGE, DEFAULT_RETIREMENT_AGE_USER)),
        ),
    )
    p1_horizon = resolve_partner_work_horizon(
        p1_age,
        p1_ret_age_cfg,
        bool(profile.get(DecumulationKeys.IS_RETIRED, False)),
    )
    p1_retired = bool(p1_horizon["effectively_retired"])
    if has_partner:
        p2_horizon = resolve_partner_work_horizon(
            p2_age,
            p2_ret_age_cfg,
            bool(profile.get(DecumulationKeys.SPOUSE_IS_RETIRED, False)),
        )
        p2_retired = bool(p2_horizon["effectively_retired"])
    else:
        p2_retired = True
    is_retired_plan = p1_retired and p2_retired
    prof_inf = resolve_clamped_inflation_rate(profile.get(DecumulationKeys.INFLATION_RATE))

    bootstrap_threshold_months = validate_bootstrap_threshold_months(
        profile.get(DecumulationKeys.BOOTSTRAP_THRESHOLD_MONTHS, DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS),
        strict=False,
    )
    threshold_days = {0: 0, 3: 90, 6: 180, 12: 350}[bootstrap_threshold_months]
    bootstrap_eligible = bool(bootstrap_threshold_months > 0 and register_history_days < threshold_days)

    starting_net_pay = max(
        0.0, float(profile.get(DecumulationKeys.STARTING_NET_PAY_ANNUAL, 0.0) or 0.0)
    )
    starting_trad_contrib = max(
        0.0, float(profile.get(DecumulationKeys.STARTING_TRAD_CONTRIB_ANNUAL, 0.0) or 0.0)
    )
    starting_roth_hsa_contrib = max(
        0.0, float(profile.get(DecumulationKeys.STARTING_ROTH_HSA_CONTRIB_ANNUAL, 0.0) or 0.0)
    )
    starting_spending = max(
        0.0, float(profile.get(DecumulationKeys.STARTING_SPENDING_ANNUAL, 0.0) or 0.0)
    )
    eff_boot_net_pay = 0.0 if is_retired_plan else starting_net_pay
    eff_boot_trad_contrib = 0.0 if is_retired_plan else starting_trad_contrib
    eff_boot_roth_hsa_contrib = 0.0 if is_retired_plan else starting_roth_hsa_contrib
    has_starting_estimates = (
        eff_boot_net_pay > 0.0
        or eff_boot_trad_contrib > 0.0
        or eff_boot_roth_hsa_contrib > 0.0
        or starting_spending > 0.0
    )

    boot_p1_weight, boot_p2_weight = resolve_household_paycheck_weights(
        profile,
        has_partner=has_partner,
        p1_retired=p1_retired,
        p2_retired=p2_retired,
    )

    boot_p1_pay = starting_net_pay * boot_p1_weight
    boot_p2_pay = starting_net_pay * boot_p2_weight

    # Active current-age Social Security & Pension from profile (strictly for Day-1 0-history bootstrap)
    active_profile_ss = 0.0
    active_profile_pension = 0.0
    p1_ss_claim = int(profile.get(DecumulationKeys.SS_CLAIM_AGE, 67))
    p1_ss_fra = max(0.0, float(profile.get(DecumulationKeys.SS_ANNUAL_FRA, 0.0)))
    gross_p1_ss = (
        adjust_ss_benefit_for_claim_age(p1_ss_fra / 12.0, p1_ss_claim) * 12.0
        if p1_ss_fra > 0.0
        else 0.0
    )
    if p1_age >= p1_ss_claim and gross_p1_ss > 0.0:
        active_profile_ss += calculate_payable_ss_with_earnings_test(
            gross_p1_ss, p1_age, p1_ss_claim, earned_income=(boot_p1_pay / 0.75)
        )
    p1_pen_start = int(profile.get(DecumulationKeys.PENSION_START_AGE, 65))
    p1_pen_end = int(profile.get(DecumulationKeys.PENSION_END_AGE, 95))
    p1_pen_cola = bool(profile.get(DecumulationKeys.PENSION_HAS_COLA, False))
    if (
        p1_retired
        and p1_pen_start <= p1_age < p1_pen_end
        and float(profile.get(DecumulationKeys.PENSION_ANNUAL, 0.0)) > 0.0
    ):
        active_profile_pension += compute_real_pension_at_age(
            float(profile.get(DecumulationKeys.PENSION_ANNUAL, 0.0)),
            p1_age,
            p1_pen_start,
            p1_pen_end,
            has_cola=p1_pen_cola,
            inflation_rate=prof_inf,
            anchor_age=p1_age,
        )

    if has_partner:
        p2_ss_claim = int(profile.get(DecumulationKeys.SPOUSE_SS_CLAIM_AGE, 67))
        p2_ss_fra = max(0.0, float(profile.get(DecumulationKeys.SPOUSE_SS_ANNUAL_FRA, 0.0)))
        gross_p2_ss = (
            adjust_ss_benefit_for_claim_age(p2_ss_fra / 12.0, p2_ss_claim) * 12.0
            if p2_ss_fra > 0.0
            else 0.0
        )
        if p2_age >= p2_ss_claim and gross_p2_ss > 0.0:
            active_profile_ss += calculate_payable_ss_with_earnings_test(
                gross_p2_ss, p2_age, p2_ss_claim, earned_income=(boot_p2_pay / 0.75)
            )
        top_ss_1, top_ss_2 = calculate_spousal_ss_top_up(
            age_1=p1_age,
            claim_age_1=p1_ss_claim,
            own_benefit_1=gross_p1_ss,
            pia_1=p1_ss_fra,
            age_2=p2_age,
            claim_age_2=p2_ss_claim,
            own_benefit_2=gross_p2_ss,
            pia_2=p2_ss_fra,
        )
        if top_ss_1 > 0.0:
            active_profile_ss += calculate_payable_ss_with_earnings_test(
                top_ss_1, p1_age, p1_ss_claim, earned_income=(boot_p1_pay / 0.75)
            )
        if top_ss_2 > 0.0:
            active_profile_ss += calculate_payable_ss_with_earnings_test(
                top_ss_2, p2_age, p2_ss_claim, earned_income=(boot_p2_pay / 0.75)
            )
        p2_pen_start = int(profile.get(DecumulationKeys.SPOUSE_PENSION_START_AGE, 65))
        p2_pen_end = int(profile.get(DecumulationKeys.SPOUSE_PENSION_END_AGE, 95))
        p2_pen_cola = bool(profile.get(DecumulationKeys.SPOUSE_PENSION_HAS_COLA, False))
        if (
            p2_retired
            and p2_pen_start <= p2_age < p2_pen_end
            and float(profile.get(DecumulationKeys.SPOUSE_PENSION_ANNUAL, 0.0)) > 0.0
        ):
            active_profile_pension += compute_real_pension_at_age(
                float(profile.get(DecumulationKeys.SPOUSE_PENSION_ANNUAL, 0.0)),
                p2_age,
                p2_pen_start,
                p2_pen_end,
                has_cola=p2_pen_cola,
                inflation_rate=prof_inf,
                anchor_age=p2_age,
            )
    active_profile_ss_pension = active_profile_ss + active_profile_pension

    retirement_spend_mode = normalize_retirement_spend_mode(
        profile.get(DecumulationKeys.RETIREMENT_SPEND_MODE, DEFAULT_RETIREMENT_SPEND_MODE),
        strict=False,
    )
    planned_retirement_spend = max(
        0.0, float(profile.get(DecumulationKeys.PLANNED_RETIREMENT_SPEND, 0.0) or 0.0)
    )

    # All-or-nothing cash-flow state machine
    if bootstrap_eligible and (
        has_starting_estimates or (register_history_days == 0 and active_profile_ss_pension > 0.0)
    ):
        cash_flow_source = "starting_estimates"
        annualization_factor = 1.0
        eff_p1_earned = 0.0 if p1_retired else boot_p1_pay
        eff_p2_earned = 0.0 if (not has_partner or p2_retired) else boot_p2_pay
        eff_joint_earned = 0.0
        earned_income = eff_p1_earned + eff_p2_earned
        eff_trad_contrib = 0.0 if is_retired_plan else starting_trad_contrib
        eff_trad_contrib_p1 = eff_trad_contrib * boot_p1_weight
        eff_trad_contrib_p2 = eff_trad_contrib * boot_p2_weight
        eff_roth_hsa_contrib = 0.0 if is_retired_plan else starting_roth_hsa_contrib
        eff_roth_hsa_contrib_p1 = eff_roth_hsa_contrib * boot_p1_weight
        eff_roth_hsa_contrib_p2 = eff_roth_hsa_contrib * boot_p2_weight
        ss_and_pension_income = active_profile_ss_pension if register_history_days == 0 else 0.0
        taxable_yield_income = 0.0
        other_one_off_inflows = 0.0
        effective_core_spend = starting_spending
        eff_essential = round(starting_spending * 0.70, 2)
        eff_discretionary = round(starting_spending - eff_essential, 2)
        loan_scale_factor = 1.0
    elif register_history_days == 0:
        cash_flow_source = "empty"
        annualization_factor = 1.0
        eff_p1_earned = 0.0
        eff_p2_earned = 0.0
        eff_joint_earned = 0.0
        earned_income = 0.0
        eff_trad_contrib = 0.0
        eff_trad_contrib_p1 = 0.0
        eff_trad_contrib_p2 = 0.0
        eff_roth_hsa_contrib = 0.0
        eff_roth_hsa_contrib_p1 = 0.0
        eff_roth_hsa_contrib_p2 = 0.0
        ss_and_pension_income = 0.0
        taxable_yield_income = 0.0
        other_one_off_inflows = 0.0
        effective_core_spend = 0.0
        eff_essential = 0.0
        eff_discretionary = 0.0
        loan_scale_factor = 1.0
    else:
        if (
            bootstrap_threshold_months in (3, 6)
            and threshold_days <= register_history_days < 350
        ):
            cash_flow_source = "register_annualized"
            annualization_factor = 365.25 / max(30, register_history_days)
        else:
            cash_flow_source = "register_12m"
            annualization_factor = 1.0
        eff_p1_earned = max(0.0, reg_earned_p1_12m * annualization_factor)
        eff_p2_earned = max(0.0, reg_earned_p2_12m * annualization_factor)
        eff_joint_earned = max(0.0, reg_earned_joint_12m * annualization_factor)
        earned_income = max(0.0, reg_earned_12m * annualization_factor)
        eff_trad_contrib = auto_trad_contrib_12m * annualization_factor
        eff_trad_contrib_p1 = auto_trad_contrib_p1_12m * annualization_factor
        eff_trad_contrib_p2 = auto_trad_contrib_p2_12m * annualization_factor
        eff_roth_hsa_contrib = auto_roth_hsa_contrib_12m * annualization_factor
        eff_roth_hsa_contrib_p1 = auto_roth_hsa_contrib_p1_12m * annualization_factor
        eff_roth_hsa_contrib_p2 = auto_roth_hsa_contrib_p2_12m * annualization_factor
        ss_and_pension_income = reg_ss_pension_12m * annualization_factor
        taxable_yield_income = reg_taxable_yield_12m * annualization_factor
        other_one_off_inflows = reg_other_one_off_12m
        eff_essential = round(essential_spend * annualization_factor, 2)
        eff_discretionary = round(discretionary_spend * annualization_factor, 2)
        effective_core_spend = round(eff_essential + eff_discretionary, 2)
        loan_scale_factor = annualization_factor

    raw_pt_12m, raw_ch_12m, raw_md_12m = 0.0, 0.0, 0.0
    for cat in sorted(observed_expense_cats):
        if _effective_spending_flow_group(cat, rules_by_cat) == FLOW_GROUP_NON_RECURRING or cat == "qcd":
            continue
        ns_net = round(max(0.0, non_sheltered_out_12m.get(cat, 0.0) - non_sheltered_cr_12m.get(cat, 0.0)), 2)
        if ns_net <= 0.005:
            continue
        cat_tg = str(resolve_category_rule_entry(cat, rules_by_cat)["tax_group"])
        if cat_tg == TAX_GROUP_PROPERTY_TAX:
            raw_pt_12m += ns_net
        elif cat_tg == TAX_GROUP_CHARITABLE:
            raw_ch_12m += ns_net
        elif cat_tg == TAX_GROUP_MEDICAL:
            raw_md_12m += ns_net
    reg_prop_tax_12m = round(raw_pt_12m * annualization_factor, 2)
    reg_charitable_12m = round(raw_ch_12m * annualization_factor, 2)
    reg_medical_12m = round(raw_md_12m * annualization_factor, 2)
    sa_mode = normalize_itemized_deduction_mode(
        profile.get(DecumulationKeys.ITEMIZED_DEDUCTION_MODE, DEFAULT_ITEMIZED_DEDUCTION_MODE),
        strict=False,
    )
    s_pt = max(0.0, float(profile.get(DecumulationKeys.STARTING_PROPERTY_TAX_ANNUAL, 0.0) or 0.0))
    s_mi = max(0.0, float(profile.get(DecumulationKeys.STARTING_MORTGAGE_INTEREST_ANNUAL, 0.0) or 0.0))
    s_ch = max(0.0, float(profile.get(DecumulationKeys.STARTING_CHARITABLE_ANNUAL, 0.0) or 0.0))
    s_md = max(0.0, float(profile.get(DecumulationKeys.STARTING_MEDICAL_ANNUAL, 0.0) or 0.0))
    o_pt = max(0.0, float(profile.get(DecumulationKeys.OVERRIDE_PROPERTY_TAX_ANNUAL, 0.0) or 0.0))
    o_mi = max(0.0, float(profile.get(DecumulationKeys.OVERRIDE_MORTGAGE_INTEREST_ANNUAL, 0.0) or 0.0))
    o_ch = max(0.0, float(profile.get(DecumulationKeys.OVERRIDE_CHARITABLE_ANNUAL, 0.0) or 0.0))
    o_md = max(0.0, float(profile.get(DecumulationKeys.OVERRIDE_MEDICAL_ANNUAL, 0.0) or 0.0))
    use_sa_start = cash_flow_source == "starting_estimates" or (
        cash_flow_source == "empty" and bootstrap_eligible
    )
    if sa_mode == ITEMIZED_DEDUCTION_MODE_CUSTOM_OVERRIDE:
        eff_sa_pt, eff_sa_ch, eff_sa_md, eff_sa_src = o_pt, o_ch, o_md, "custom_override"
    elif use_sa_start:
        eff_sa_pt, eff_sa_ch, eff_sa_md, eff_sa_src = s_pt, s_ch, s_md, "starting_estimates"
    else:
        eff_sa_pt, eff_sa_ch, eff_sa_md, eff_sa_src = (
            reg_prop_tax_12m, reg_charitable_12m, reg_medical_12m, cash_flow_source
        )
    schedule_a_deductions = {
        "mode": sa_mode, "source": eff_sa_src,
        "register_property_tax_annual": reg_prop_tax_12m,
        "register_charitable_annual": reg_charitable_12m,
        "register_medical_annual": reg_medical_12m,
        "property_tax_annual": round(eff_sa_pt, 2),
        "charitable_annual": round(eff_sa_ch, 2),
        "medical_annual": round(eff_sa_md, 2),
        "starting_property_tax_annual": round(s_pt, 2),
        "starting_mortgage_interest_annual": round(s_mi, 2),
        "starting_charitable_annual": round(s_ch, 2),
        "starting_medical_annual": round(s_md, 2),
        "override_property_tax_annual": round(o_pt, 2),
        "override_mortgage_interest_annual": round(o_mi, 2),
        "override_charitable_annual": round(o_ch, 2),
        "override_medical_annual": round(o_md, 2),
    }

    # Optional in-memory ephemeral What-If net take-home pay scaling (zero DB persistence)
    if profile.get("_ephemeral_net_take_home_pay") is not None and not is_retired_plan:
        eph_pay = max(0.0, float(profile["_ephemeral_net_take_home_pay"]))
        if earned_income > 0.0:
            pay_scale = eph_pay / earned_income
            eff_p1_earned *= pay_scale
            eff_p2_earned *= pay_scale
            eff_joint_earned *= pay_scale
        else:
            eff_p1_earned = eph_pay * boot_p1_weight
            eff_p2_earned = eph_pay * boot_p2_weight
            eff_joint_earned = 0.0
        earned_income = eph_pay

    run_rate_info = calculate_normalized_run_rate(
        core_annual_spend=effective_core_spend,
        essential_spend=eff_essential,
        discretionary_spend=eff_discretionary,
        capex_items=capex_items,
        current_year=ref_dt.year,
    )

    starter_cats = {
        "housing", "groceries", "utilities", "healthcare", "insurance",
        "taxes", "dining", "travel", "shopping", "entertainment",
    }
    recorded_or_ruled = (
        observed_expense_cats
        | set(cat_tx_counts_total.keys())
        | set(raw_cat_totals_12m.keys())
        | set(cat_inflows_by_period["last_12m"].keys())
        | set(rules_by_cat.keys())
    )
    all_cat_keys = sorted(recorded_or_ruled if recorded_or_ruled else starter_cats)
    has_deleted_seed_rule = bool(rules_by_cat) and not set(CANONICAL_SEED_CATEGORY_MAP).issubset(
        rules_by_cat
    )
    category_summary: List[Dict[str, Any]] = []
    for c_key in all_cat_keys:
        rule = rules_by_cat.get(c_key)
        resolved = resolve_category_rule_entry(c_key, rules_by_cat)
        eff_fg = str(resolved["flow_group"])
        eff_tg = str(resolved["tax_group"])
        is_sys = bool(int(resolved.get("is_system") or 0) == 1)
        ann_max = (
            float(rule["annual_max_dollars"])
            if (rule and rule.get("annual_max_dollars") is not None and eff_fg in SPENDING_CATEGORY_FLOW_GROUPS)
            else None
        )
        sp_12m = round(float(raw_cat_totals_12m.get(c_key, 0.0)), 2)
        sp_ytd = round(float(raw_cat_totals_ytd.get(c_key, 0.0)), 2)
        sp_lyr = round(float(raw_cat_totals_last_yr.get(c_key, 0.0)), 2)
        inf_12m = round(max(0.0, float(cat_inflows_by_period["last_12m"].get(c_key, 0.0))), 2)
        inf_ytd = round(max(0.0, float(cat_inflows_by_period["ytd"].get(c_key, 0.0))), 2)
        inf_lyr = round(max(0.0, float(cat_inflows_by_period["last_calendar_year"].get(c_key, 0.0))), 2)
        over_12m = (
            round(max(0.0, sp_12m - ann_max), 2)
            if (eff_fg in (FLOW_GROUP_ESSENTIAL, FLOW_GROUP_DISCRETIONARY) and ann_max is not None and sp_12m > ann_max)
            else 0.0
        )
        category_summary.append(
            {
                "category_key": c_key,
                "display_name": str((rule or {}).get("display_name") or ""),
                "label": format_category_display_label(c_key, (rule or {}).get("display_name")),
                "flow_group": eff_fg,
                "tax_group": eff_tg,
                "is_system": is_sys,
                "has_custom_rule": bool(
                    (rule is not None and not is_untouched_seed_category_rule_row(rule))
                    or has_deleted_seed_rule
                ),
                "annual_max_dollars": ann_max,
                "spend_12m": sp_12m,
                "spend_ytd": sp_ytd,
                "spend_last_calendar_year": sp_lyr,
                "inflow_12m": inf_12m,
                "inflow_ytd": inf_ytd,
                "inflow_last_calendar_year": inf_lyr,
                "tx_count_12m": int(cat_tx_counts_12m.get(c_key, 0)),
                "tx_count_total": int(cat_tx_counts_total.get(c_key, 0)),
                "over_max_12m_dollars": over_12m,
                "is_over_max": bool(over_12m > 0.0),
                "version": int(rule["version"]) if rule else 0,
            }
        )
    category_summary.sort(
        key=lambda x: (
            0 if x["flow_group"] in SPENDING_CATEGORY_FLOW_GROUPS else (1 if x["flow_group"] in INCOME_CATEGORY_FLOW_GROUPS else 2),
            -float(x["spend_12m"] if x["flow_group"] in SPENDING_CATEGORY_FLOW_GROUPS else x["inflow_12m"]),
            str(x["label"]),
        )
    )

    if cash_flow_source == "starting_estimates":
        sankey_12m_inflows = {
            "earned_salary": earned_income,
            "external_retirement_contributions": eff_trad_contrib + eff_roth_hsa_contrib,
            "social_security": active_profile_ss if register_history_days == 0 else 0.0,
            "pension": active_profile_pension if register_history_days == 0 else 0.0,
            "taxable_yield": 0.0,
            "other_inflows": 0.0,
        }
        sankey_12m_cat_spend: Dict[str, float] = {}
        if eff_essential > 0.005:
            sankey_12m_cat_spend["essential"] = eff_essential
        if eff_discretionary > 0.005:
            sankey_12m_cat_spend["discretionary"] = eff_discretionary
        sankey_12m_label = "Starting estimates (annual)"
        sankey_12m_loans = round(period_loan_payments["last_12m"], 2)
    elif cash_flow_source == "register_annualized":
        sankey_12m_inflows = {
            "earned_salary": earned_income,
            "external_retirement_contributions": eff_trad_contrib + eff_roth_hsa_contrib,
            "social_security": period_inflows["last_12m"]["social_security"] * annualization_factor,
            "pension": period_inflows["last_12m"]["pension"] * annualization_factor,
            "taxable_yield": taxable_yield_income,
            "other_inflows": period_inflows["last_12m"]["other_inflows"],
        }
        sankey_12m_cat_spend = {
            ck: round(val * annualization_factor, 2)
            for ck, val in period_cat_spend["last_12m"].items()
        }
        sankey_12m_label = f"Annualized ({register_history_months:.1f} mos)"
        sankey_12m_loans = round(period_loan_payments["last_12m"] * annualization_factor, 2)
    else:
        sankey_12m_inflows = dict(period_inflows["last_12m"])
        if profile.get("_ephemeral_net_take_home_pay") is not None and not is_retired_plan:
            sankey_12m_inflows["earned_salary"] = earned_income
        sankey_12m_cat_spend = period_cat_spend["last_12m"]
        sankey_12m_label = "Last 12 months"
        sankey_12m_loans = period_loan_payments["last_12m"]

    sankey_by_period = {
        "last_12m": _build_sankey_period_payload(
            period_key="last_12m",
            period_label=sankey_12m_label,
            start_date=cutoff_date,
            end_date=ref_iso,
            inflows=sankey_12m_inflows,
            cat_spend=sankey_12m_cat_spend,
            rules_by_cat=rules_by_cat,
            prorate_factor=1.0,
            loan_payments=sankey_12m_loans,
        ),
        "ytd": _build_sankey_period_payload(
            period_key="ytd",
            period_label="Year to date",
            start_date=ytd_start,
            end_date=ref_iso,
            inflows=period_inflows["ytd"],
            cat_spend=period_cat_spend["ytd"],
            rules_by_cat=rules_by_cat,
            prorate_factor=min(
                1.0, max(1, (ref_dt - date.fromisoformat(ytd_start)).days + 1) / 365.25
            ),
            loan_payments=period_loan_payments["ytd"],
        ),
        "last_calendar_year": _build_sankey_period_payload(
            period_key="last_calendar_year",
            period_label=f"Last calendar year ({last_cal_year})",
            start_date=last_cal_start,
            end_date=last_cal_end,
            inflows=period_inflows["last_calendar_year"],
            cat_spend=period_cat_spend["last_calendar_year"],
            rules_by_cat=rules_by_cat,
            prorate_factor=1.0,
            loan_payments=period_loan_payments["last_calendar_year"],
        ),
    }

    # Build Multi-Year Cash-Flow Timeseries (Monthly 24m, Quarterly 12q, Annual up to 5y)
    ts_category_totals_all: Dict[str, float] = {}

    def _serialize_ts_series(
        gran: str,
        win_defs: List[Tuple[str, str, str, str]],
        *,
        trim_leading_empty: bool = False,
    ) -> List[Dict[str, Any]]:
        buckets_out: List[Dict[str, Any]] = []
        for p_key, p_lbl, s_iso, e_iso in win_defs:
            inf_raw = ts_inflows[gran][p_key]
            inf_clean = {k: round(max(0.0, float(v)), 2) for k, v in inf_raw.items()}
            tot_in = round(sum(inf_clean.values()), 2)

            out_raw = ts_cat_out[gran][p_key]
            cr_raw = ts_cat_cr[gran][p_key]
            seen_c = sorted(set(out_raw.keys()) | set(cr_raw.keys()))
            spend_by_cat: Dict[str, float] = {}
            taxes_b = 0.0
            for c_k in seen_c:
                if _effective_spending_flow_group(c_k, rules_by_cat) == FLOW_GROUP_NON_RECURRING:
                    continue
                net_c = round(max(0.0, out_raw.get(c_k, 0.0) - cr_raw.get(c_k, 0.0)), 2)
                if net_c <= 0.005:
                    continue
                if c_k == "taxes":
                    taxes_b = net_c
                else:
                    spend_by_cat[c_k] = net_c
                    ts_category_totals_all[c_k] = ts_category_totals_all.get(c_k, 0.0) + net_c

            loan_b = round(max(0.0, float(ts_loan_paid[gran][p_key])), 2)
            tot_cat = round(sum(spend_by_cat.values()), 2)
            tot_spend = round(tot_cat + taxes_b + loan_b, 2)
            net_cf_b = round(tot_in - tot_spend, 2)
            buckets_out.append(
                {
                    "period_key": p_key,
                    "period_label": p_lbl,
                    "start_date": s_iso,
                    "end_date": e_iso,
                    "total_inflows": tot_in,
                    "inflows_by_source": inf_clean,
                    "total_spending": tot_spend,
                    "spending_by_category": spend_by_cat,
                    "taxes_paid": taxes_b,
                    "loan_payments": loan_b,
                    "net_cash_flow": net_cf_b,
                }
            )
        if trim_leading_empty and len(buckets_out) > 1:
            first_active = next(
                (
                    idx
                    for idx, b in enumerate(buckets_out)
                    if b["total_inflows"] > 0.005 or b["total_spending"] > 0.005
                ),
                len(buckets_out) - 1,
            )
            buckets_out = buckets_out[first_active:]
        return buckets_out

    monthly_series = _serialize_ts_series("monthly", month_windows, trim_leading_empty=False)
    quarterly_series = _serialize_ts_series("quarterly", quarter_windows, trim_leading_empty=False)
    annual_series = _serialize_ts_series("annual", year_windows, trim_leading_empty=True)

    sorted_ts_cats = sorted(
        ts_category_totals_all.keys(),
        key=lambda ck: (-ts_category_totals_all[ck], ck),
    )
    ts_category_meta = [
        {
            "category_key": ck,
            "label": format_category_display_label(ck, (rules_by_cat.get(ck) or {}).get("display_name")),
            "spend_tier": _effective_spending_flow_group(ck, rules_by_cat),
        }
        for ck in sorted_ts_cats
    ]
    cash_flow_timeseries = {
        "monthly": monthly_series,
        "quarterly": quarterly_series,
        "annual": annual_series,
        "category_meta": ts_category_meta,
    }

    # Build Top Payees across last_12m, ytd, and last_calendar_year (Top 15)
    top_payees: Dict[str, List[Dict[str, Any]]] = {
        pk: _build_top_payees_list(payee_accum[pk], period_cat_spend[pk], rules_by_cat)
        for pk in ("last_12m", "ytd", "last_calendar_year")
    }

    # Build Checking Cushion (Checking settled cash vs empirical monthly outflow μ_mo + 2*σ_mo)
    if open_checking_cash_list:
        has_checking_acct = True
        checking_source = "checking"
        checking_cash = round(max(0.0, sum(open_checking_cash_list)), 2)
    elif open_pure_cash_list:
        has_checking_acct = True
        checking_source = "cash"
        checking_cash = round(max(0.0, sum(open_pure_cash_list)), 2)
    else:
        has_checking_acct = False
        checking_source = "none"
        checking_cash = 0.0

    is_final_month_incomplete = (ref_dt + timedelta(days=1)).month == ref_dt.month
    completed_12_bars = (
        monthly_series[-13:-1]
        if (is_final_month_incomplete and len(monthly_series) >= 2)
        else monthly_series[-12:]
    )
    completed_active_outflows = [
        float(b["total_spending"])
        for b in completed_12_bars
        if float(b["total_spending"]) > 0.005
    ]
    if is_final_month_incomplete and completed_active_outflows:
        active_mo_outflows = completed_active_outflows
    else:
        trailing_12_month_bars = monthly_series[-12:]
        active_mo_outflows = [
            float(b["total_spending"])
            for b in trailing_12_month_bars
            if float(b["total_spending"]) > 0.005
        ]
    active_mo_count = len(active_mo_outflows)
    if active_mo_count > 0:
        mu_mo = sum(active_mo_outflows) / active_mo_count
        var_mo = sum((x - mu_mo) ** 2 for x in active_mo_outflows) / active_mo_count
        std_mo = math.sqrt(max(0.0, var_mo))
        peak_mo = max(active_mo_outflows)
        target_cushion = (mu_mo + 2.0 * std_mo) if active_mo_count >= 3 else (1.5 * mu_mo)
        mos_cov = round(checking_cash / mu_mo, 1) if mu_mo > 0.0 else 0.0
    else:
        mu_mo = 0.0
        std_mo = 0.0
        peak_mo = 0.0
        target_cushion = 0.0
        mos_cov = 0.0

    checking_cushion = {
        "has_checking_account": has_checking_acct,
        "checking_account_source": checking_source,
        "checking_cash_dollars": checking_cash,
        "monthly_outflow_mean": round(mu_mo, 2),
        "monthly_outflow_std": round(std_mo, 2),
        "peak_monthly_outflow": round(peak_mo, 2),
        "active_months_count": active_mo_count,
        "target_cushion_dollars": round(target_cushion, 2),
        "months_covered": mos_cov,
        "cushion_surplus_or_gap": round(checking_cash - target_cushion, 2),
    }

    # Build Pure-Register Debt Service & Accounting Prompts
    recurring_loan_cands = sorted(
        [c for c in loan_expense_candidates_12m.values() if int(c["count"]) >= 2],
        key=lambda c: (-float(c["dollars"]), str(c["payee"]).lower()),
    )
    top_loan_cand = recurring_loan_cands[0] if recurring_loan_cands else None

    loan_transfers_by_acct_out: Dict[str, Dict[str, Any]] = {}
    annual_loan_pay_by_acct_out: Dict[str, float] = {}
    unlinked_loan_accounts: List[Dict[str, Any]] = []
    committed_loan_transfers_12m = 0.0
    total_sibling_loan_int_12m = 0.0

    for l_aid, l_info in sorted(open_loan_accts.items()):
        raw_p_xfer = max(0.0, loan_xfer_12m_by_aid.get(l_aid, 0.0)) * loan_scale_factor
        raw_sib_int = max(0.0, sibling_loan_int_12m_by_aid.get(l_aid, 0.0)) * loan_scale_factor
        p_xfer_val = round(raw_p_xfer, 2)
        sib_int_val = round(raw_sib_int, 2)
        ann_pay_val = round(p_xfer_val + sib_int_val, 2)
        committed_loan_transfers_12m += p_xfer_val
        total_sibling_loan_int_12m += sib_int_val
        loan_transfers_by_acct_out[str(l_aid)] = {
            "account_id": l_aid,
            "account_name": l_info["name"],
            "balance_dollars": l_info["cash_balance"],
            "apr_pct": l_info["apr_pct"],
            "principal_or_pi_transfer_12m": p_xfer_val,
            "sibling_loan_interest_12m": sib_int_val,
            "annual_payment": ann_pay_val,
        }
        annual_loan_pay_by_acct_out[str(l_aid)] = ann_pay_val
        if ann_pay_val <= 0.005:
            has_reg_act = bool(l_info["non_opening_tx_count"] > 0 or any_non_opening_bank_activity)
            cand_hint_s = str(top_loan_cand["payee"]) if top_loan_cand is not None else ""
            cand_dlrs = round(float(top_loan_cand["dollars"]) * loan_scale_factor, 2) if top_loan_cand is not None else 0.0
            unlinked_loan_accounts.append(
                {
                    "account_id": l_aid,
                    "account_name": l_info["name"],
                    "balance_dollars": l_info["cash_balance"],
                    "apr_pct": l_info["apr_pct"],
                    "has_any_register_activity": has_reg_act,
                    "candidate_payee_hint": cand_hint_s,
                    "candidate_annual_dollars": cand_dlrs,
                }
            )

    committed_loan_transfers_12m = round(committed_loan_transfers_12m, 2)
    temporary_debt_interest_12m = round(
        (direct_liab_interest_12m * loan_scale_factor) + total_sibling_loan_int_12m,
        2,
    )

    missing_loan_account_prompt: Optional[Dict[str, Any]] = None
    if not open_loan_accts and top_loan_cand is not None and cash_flow_source != "starting_estimates":
        cand_p = str(top_loan_cand["payee"])
        cand_d = round(float(top_loan_cand["dollars"]) * loan_scale_factor, 2)
        cand_n = int(top_loan_cand["count"])
        missing_loan_account_prompt = {
            "prompt_type": "missing_loan_account",
            "payee_hint": cand_p,
            "annual_dollars": cand_d,
            "tx_count": cand_n,
            "message": (
                f"Detected {cand_n} recurring '{cand_p}' payments (${cand_d:,.0f}/yr) without an open Loan account. "
                "Add a Loan account and record payments as Checking → Loan transfers to project your debt-free date."
            ),
        }

    debt_service_12m = {
        "loan_transfers_by_account_id": loan_transfers_by_acct_out,
        "annual_loan_payment_by_account_id": annual_loan_pay_by_acct_out,
        "committed_loan_transfers_12m": committed_loan_transfers_12m,
        "sibling_loan_interest_12m": round(total_sibling_loan_int_12m, 2),
        "temporary_debt_interest_12m": temporary_debt_interest_12m,
        "unlinked_loan_accounts": unlinked_loan_accounts,
        "missing_loan_account_prompt": missing_loan_account_prompt,
    }

    missing_retirement_contrib_prompt: Optional[Dict[str, Any]] = None
    if (
        cash_flow_source in ("register_12m", "register_annualized")
        and not is_retired_plan
        and earned_income > 0.0
        and open_workplace_ret_accts
    ):
        uncontributed_accts: List[Dict[str, Any]] = []
        for w_acct in open_workplace_ret_accts:
            w_owner = str(w_acct["owner"])
            owner_working = (
                (not p2_retired) if (has_partner and w_owner == ACCOUNT_OWNER_PERSON_2) else (not p1_retired)
            )
            if not owner_working:
                continue
            if workplace_plan_funded_12m_by_acct_id.get(int(w_acct["id"]), 0.0) <= 0.005:
                uncontributed_accts.append(
                    {
                        "account_id": int(w_acct["id"]),
                        "account_name": str(w_acct["name"]),
                        "account_type": str(w_acct["account_type"]),
                        "owner": w_owner,
                    }
                )
        if uncontributed_accts:
            names_joined = ", ".join(f"'{a['account_name']}'" for a in uncontributed_accts)
            missing_retirement_contrib_prompt = {
                "prompt_type": "missing_workplace_contributions",
                "accounts": uncontributed_accts,
                "message": (
                    f"No trailing 12-month contributions recorded in open workplace plan {names_joined}. "
                    "Record payroll 401(k) or Roth additions in that account register so projections include them."
                ),
            }

    raw_ext_ret_eff = eff_trad_contrib + eff_roth_hsa_contrib
    ext_ret_contrib = (
        raw_ext_ret_eff
        if (not is_retired_plan and (earned_income > 0.0 or raw_ext_ret_eff > 0.0))
        else 0.0
    )
    trailing_income = (
        reg_earned_12m
        + auto_trad_contrib_12m
        + auto_roth_hsa_contrib_12m
        + reg_ss_pension_12m
        + reg_taxable_yield_12m
    )
    effective_income = (
        earned_income + ext_ret_contrib + ss_and_pension_income + taxable_yield_income
    )

    normalized_run_rate = float(run_rate_info["true_normalized_annual_run_rate"])
    has_open_negative_liability = any(
        float(li["cash_balance"]) < -0.005 for li in open_liab_accts_by_id.values()
    )
    permanent_core_annual_spend = round(
        max(
            0.0,
            float(run_rate_info["core_annual_spend"])
            - (temporary_debt_interest_12m if has_open_negative_liability else 0.0),
        ),
        2,
    )
    total_committed_outlay = normalized_run_rate + committed_loan_transfers_12m
    annual_savings = max(0.0, effective_income - total_committed_outlay)
    savings_rate_pct = (
        ((effective_income - total_committed_outlay) / effective_income) * 100.0
        if effective_income > 0.0
        else 0.0
    )

    show_savings_rate = bool(not is_retired_plan and (earned_income > 0.0 or ext_ret_contrib > 0.0))
    portfolio_funding_dollars = max(0.0, total_committed_outlay - earned_income - ss_and_pension_income)
    net_portfolio_drawdown = max(0.0, total_committed_outlay - effective_income)
    portfolio_yield_used_dollars = max(0.0, portfolio_funding_dollars - net_portfolio_drawdown)
    net_withdrawal_rate_pct = (
        (portfolio_funding_dollars / liquid_net_worth) * 100.0
        if liquid_net_worth > 0.0
        else 0.0
    )
    swr_target_pct = float(profile.get("swr_target_pct", 4.0))

    return {
        "cash_flow_source": cash_flow_source,
        "register_history_days": int(register_history_days),
        "register_history_months": round(float(register_history_months), 1),
        "bootstrap_threshold_months": int(bootstrap_threshold_months),
        "bootstrap_eligible": bool(bootstrap_eligible),
        "annualization_factor": round(float(annualization_factor), 6),
        "retirement_spend_mode": retirement_spend_mode,
        "planned_retirement_spend": round(planned_retirement_spend, 2),
        "is_retired_plan": is_retired_plan,
        "show_savings_rate": show_savings_rate,
        "trailing_12m_income": round(trailing_income, 2),
        "reg_earned_12m": round(reg_earned_12m, 2),
        "reg_earned_p1_12m": round(eff_p1_earned, 2),
        "reg_earned_p2_12m": round(eff_p2_earned, 2),
        "reg_earned_joint_12m": round(eff_joint_earned, 2),
        "auto_trad_contrib_12m": round(eff_trad_contrib, 2),
        "auto_trad_contrib_p1_12m": round(eff_trad_contrib_p1, 2),
        "auto_trad_contrib_p2_12m": round(eff_trad_contrib_p2, 2),
        "auto_roth_hsa_contrib_12m": round(eff_roth_hsa_contrib, 2),
        "auto_roth_hsa_contrib_p1_12m": round(eff_roth_hsa_contrib_p1, 2),
        "auto_roth_hsa_contrib_p2_12m": round(eff_roth_hsa_contrib_p2, 2),
        "effective_annual_income": round(effective_income, 2),
        "inflow_breakdown": {
            "earned_income": round(earned_income, 2),
            "external_retirement_contributions_12m": round(ext_ret_contrib, 2),
            "ss_and_pension_income": round(ss_and_pension_income, 2),
            "taxable_yield_income": round(taxable_yield_income, 2),
            "other_one_off_inflows": round(other_one_off_inflows, 2),
            "excluded_sheltered_yield_12m": round(excluded_sheltered_yield_12m, 2),
            "total_recurring_inflows": round(effective_income, 2),
        },
        "auto_derived_core_spend": round(auto_core_spend, 2),
        "excluded_capex_spikes_12m": round(excluded_capex_outlays, 2),
        "ignored_non_recurring_spend_12m": round(ignored_spend_12m, 2),
        "annual_savings": round(annual_savings, 2),
        "savings_rate_pct": round(savings_rate_pct, 2),
        "portfolio_funding_dollars": round(portfolio_funding_dollars, 2),
        "portfolio_yield_used_dollars": round(portfolio_yield_used_dollars, 2),
        "net_portfolio_drawdown": round(net_portfolio_drawdown, 2),
        "net_withdrawal_rate_pct": round(net_withdrawal_rate_pct, 2),
        "swr_target_pct": round(swr_target_pct, 2),
        "liquid_net_worth": round(liquid_net_worth, 2),
        "rmd_withdrawn_ytd": round(rmd_withdrawn_ytd, 2),
        "person_1_rmd_withdrawn_ytd": round(person_1_rmd_withdrawn_ytd, 2),
        "person_2_rmd_withdrawn_ytd": round(person_2_rmd_withdrawn_ytd, 2),
        "person_1_emp_rmd_withdrawn_ytd": round(person_1_emp_rmd_withdrawn_ytd, 2),
        "person_2_emp_rmd_withdrawn_ytd": round(person_2_emp_rmd_withdrawn_ytd, 2),
        "beneficiary_rmd_withdrawn_ytd": round(beneficiary_rmd_withdrawn_ytd, 2),
        "qcd_ytd": round(qcd_ytd, 2),
        "person_1_qcd_ytd": round(person_1_qcd_ytd, 2),
        "person_2_qcd_ytd": round(person_2_qcd_ytd, 2),
        "beneficiary_qcd_ytd": round(beneficiary_qcd_ytd, 2),
        "ineligible_employer_plan_qcd_ytd": round(ineligible_employer_plan_qcd_ytd, 2),
        "under_age_qcd_ytd": round(under_age_qcd_ytd, 2),
        "over_cap_qcd_ytd": round(over_cap_qcd_ytd, 2),
        "person_1_non_rmd_trad_withdrawn_ytd": round(person_1_non_rmd_trad_withdrawn_ytd, 2),
        "person_2_non_rmd_trad_withdrawn_ytd": round(person_2_non_rmd_trad_withdrawn_ytd, 2),
        "roth_converted_ytd": round(roth_converted_ytd, 2),
        "person_1_roth_converted_ytd": round(person_1_roth_converted_ytd, 2),
        "person_2_roth_converted_ytd": round(person_2_roth_converted_ytd, 2),
        "sepp_withdrawn_ytd": round(sepp_withdrawn_ytd, 2),
        "person_1_sepp_withdrawn_ytd": round(person_1_sepp_withdrawn_ytd, 2),
        "person_2_sepp_withdrawn_ytd": round(person_2_sepp_withdrawn_ytd, 2),
        "missing_retirement_contrib_prompt": missing_retirement_contrib_prompt,
        "category_summary": category_summary,
        "sankey_by_period": sankey_by_period,
        "cash_flow_timeseries": cash_flow_timeseries,
        "top_payees": top_payees,
        "checking_cushion": checking_cushion,
        "debt_service_12m": debt_service_12m,
        "schedule_a_deductions": schedule_a_deductions,
        "permanent_core_annual_spend": permanent_core_annual_spend,
        **run_rate_info,
    }
