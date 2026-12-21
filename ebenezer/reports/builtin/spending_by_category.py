"""
Built-In Spending & Income by Category Report (`report_id = "spending_by_category"`).

Reads `v_cashflow_entries` via `ebenezer.reports.builtin.cashflow_query` and enforces `$0.01`
category parity with `ebenezer.db.cashflow_telemetry.compute_overview_sankey` across itemized
subcategories, `Parent: Subcategory` rollups, prorated category caps, and cash inflow sources.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

from ebenezer.config import (
    FLOW_GROUP_DISCRETIONARY,
    FLOW_GROUP_EARNED_INCOME,
    FLOW_GROUP_ESSENTIAL,
    FLOW_GROUP_NON_RECURRING,
    FLOW_GROUP_OTHER_INFLOW,
    FLOW_GROUP_PENSION_ANNUITY,
    FLOW_GROUP_SOCIAL_SECURITY,
    FLOW_GROUP_YIELD_INCOME,
    SPENDING_CATEGORY_FLOW_GROUPS,
    TAX_SHELTERED_ACCOUNT_TYPES,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
)
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.reports.builtin.cashflow_query import (
    NormalizedCashflowLeg,
    accumulate_report_cash_leg_into,
    default_spend_tier_for_category,
    detect_excluded_hidden_accounts_warning,
    fetch_cashflow_legs,
    format_report_category_label,
    get_cashflow_available_years,
    load_category_rules_map,
    load_household_owner_context,
    resolve_category_rule_entry,
    resolve_report_date_window,
    resolve_selected_accounts,
)
from ebenezer.reports.contract import (
    ReportChartSeriesSpec,
    ReportChartSpec,
    ReportColumnSpec,
    ReportDefinition,
    ReportFilterSpec,
    validate_and_normalize_report_filters,
)

ROLLUP_SUBCATEGORIES = "subcategories"
ROLLUP_PARENTS = "parent_categories"
FLOW_VIEW_SPENDING = "spending"
FLOW_VIEW_INCOME = "income"
FLOW_VIEW_ALL = "all"

SPENDING_BY_CATEGORY_NOTICE: str = (
    "Informational register summary only — spending categories reflect recorded outflows net of "
    "category refunds and credits (paired transfers and internal retirement yield excluded). "
    "When 'Include Big Purchases' is unchecked, linked one-time Big Purchases are excluded to "
    "match your everyday Overview run-rate."
)

INFLOW_SOURCE_SPECS: Tuple[Tuple[str, str], ...] = (
    ("earned_salary", "Earned Salary"),
    ("external_retirement_contributions", "Payroll Retirement Contributions"),
    ("social_security", "Social Security"),
    ("pension", "Pension"),
    ("taxable_yield", "Taxable Dividends & Interest"),
    ("other_inflows", "Other Cash Inflows"),
)


def _classify_inflow_bucket_for_leg(
    leg: NormalizedCashflowLeg,
    rules_by_cat: Mapping[str, Mapping[str, Any]],
    *,
    include_capex: bool,
) -> Optional[str]:
    if leg.account_type in TAX_SHELTERED_ACCOUNT_TYPES:
        return None
    if include_capex and leg.is_linked_capex_windfall and leg.leg_amount > 0.0:
        return "other_inflows"
    fg = str(resolve_category_rule_entry(leg.category_key, rules_by_cat)["flow_group"])
    if leg.leg_amount > 0.0:
        if fg == FLOW_GROUP_EARNED_INCOME:
            return "earned_salary"
        if fg == FLOW_GROUP_SOCIAL_SECURITY:
            return "social_security"
        if fg == FLOW_GROUP_PENSION_ANNUITY:
            return "pension"
        if fg == FLOW_GROUP_YIELD_INCOME:
            return "taxable_yield"
        if fg == FLOW_GROUP_OTHER_INFLOW:
            return "other_inflows"
        return None
    if leg.leg_amount < 0.0 and fg == FLOW_GROUP_EARNED_INCOME:
        return "earned_salary"
    return None


def _build_spending_rows(
    *,
    observed_cats: Set[str],
    cat_outflows: Mapping[str, float],
    cat_credits: Mapping[str, float],
    cat_counts: Mapping[str, int],
    rules_by_cat: Mapping[str, Mapping[str, Any]],
    prorate_factor: float,
    rollup_mode: str,
) -> List[Dict[str, Any]]:
    sub_rows_non_tax: List[Dict[str, Any]] = []
    tax_row: Optional[Dict[str, Any]] = None

    for c_key in sorted(observed_cats):
        rule = rules_by_cat.get(c_key)
        resolved_fg = str(resolve_category_rule_entry(c_key, rules_by_cat)["flow_group"])
        raw_tier = (
            resolved_fg
            if resolved_fg in SPENDING_CATEGORY_FLOW_GROUPS
            else (FLOW_GROUP_ESSENTIAL if c_key == "interest" else default_spend_tier_for_category(c_key))
        )
        if raw_tier == FLOW_GROUP_NON_RECURRING:
            continue
        gross_out = round(float(cat_outflows.get(c_key, 0.0)), 2)
        credits_in = round(float(cat_credits.get(c_key, 0.0)), 2)
        net_amt = round(max(0.0, float(cat_outflows.get(c_key, 0.0)) - float(cat_credits.get(c_key, 0.0))), 2)
        if net_amt <= 0.005:
            continue

        ann_max = (
            float(rule["annual_max_dollars"])
            if (rule is not None and rule.get("annual_max_dollars") is not None)
            else None
        )
        eff_cap = round(ann_max * prorate_factor, 2) if ann_max is not None else None
        over_cap = round(max(0.0, net_amt - eff_cap), 2) if eff_cap is not None else None

        parent_key = c_key.split(":", 1)[0].strip()
        parent_rule = rules_by_cat.get(parent_key)
        parent_lbl = format_report_category_label(
            parent_key, (parent_rule or {}).get("display_name")
        )
        cat_lbl = format_report_category_label(c_key, (rule or {}).get("display_name"))
        tier_badge = (
            "Taxes"
            if c_key == "taxes"
            else ("Discretionary" if raw_tier == "discretionary" else "Essential")
        )
        entry = {
            "category_key": c_key,
            "category_label": cat_lbl,
            "parent_group": "Taxes" if c_key == "taxes" else parent_lbl,
            "spend_tier": tier_badge,
            "raw_spend_tier": raw_tier,
            "tx_count": max(1, int(cat_counts.get(c_key, 0))),
            "gross_outflow": gross_out,
            "refunds_credits": credits_in,
            "net_amount": net_amt,
            "share_pct": 0.0,
            "period_cap": eff_cap,
            "over_cap": over_cap,
        }
        if c_key == "taxes":
            tax_row = entry
        else:
            sub_rows_non_tax.append(entry)

    if rollup_mode == ROLLUP_PARENTS:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for item in sub_rows_non_tax:
            p_key = str(item["category_key"]).split(":", 1)[0].strip()
            grouped.setdefault(p_key, []).append(item)

        rolled: List[Dict[str, Any]] = []
        for parent_key, group in grouped.items():
            amount = round(sum(float(c["net_amount"]) for c in group), 2)
            gross_sum = round(sum(float(c["gross_outflow"]) for c in group), 2)
            cred_sum = round(sum(float(c["refunds_credits"]) for c in group), 2)
            cnt_sum = sum(int(c["tx_count"]) for c in group)
            parent_rule = rules_by_cat.get(parent_key)
            parent_label = format_report_category_label(
                parent_key, (parent_rule or {}).get("display_name")
            )
            if parent_rule is not None and str(parent_rule.get("flow_group") or "") in (
                FLOW_GROUP_ESSENTIAL,
                FLOW_GROUP_DISCRETIONARY,
            ):
                p_raw_tier = str(parent_rule["flow_group"])
            else:
                distinct_tiers = {str(c["raw_spend_tier"]) for c in group}
                if len(distinct_tiers) == 1:
                    p_raw_tier = next(iter(distinct_tiers))
                else:
                    tier_subtotals: Dict[str, float] = {}
                    for c in group:
                        t_name = str(c["raw_spend_tier"])
                        tier_subtotals[t_name] = round(
                            tier_subtotals.get(t_name, 0.0) + float(c["net_amount"]), 2
                        )
                    max_sub = max(tier_subtotals.values())
                    tied = [t for t, sub in tier_subtotals.items() if abs(sub - max_sub) < 1e-9]
                    def_tier = default_spend_tier_for_category(parent_key)
                    p_raw_tier = def_tier if def_tier in tied else sorted(tied)[0]

            if parent_rule is not None and parent_rule.get("annual_max_dollars") is not None:
                p_cap: Optional[float] = round(
                    float(parent_rule["annual_max_dollars"]) * prorate_factor, 2
                )
                p_own_over = round(max(0.0, amount - p_cap), 2)
                children_over = round(
                    sum(
                        float(c["over_cap"] or 0.0)
                        for c in group
                        if c["category_key"] != parent_key
                    ),
                    2,
                )
                p_over: Optional[float] = max(p_own_over, children_over)
            else:
                p_cap = None
                any_child_capped = any(
                    c["period_cap"] is not None
                    for c in group
                    if c["category_key"] != parent_key
                )
                p_over = (
                    round(
                        sum(
                            float(c["over_cap"] or 0.0)
                            for c in group
                            if c["category_key"] != parent_key
                        ),
                        2,
                    )
                    if any_child_capped
                    else None
                )

            rolled.append(
                {
                    "category_key": parent_key,
                    "category_label": parent_label,
                    "parent_group": parent_label,
                    "spend_tier": "Discretionary" if p_raw_tier == "discretionary" else "Essential",
                    "raw_spend_tier": p_raw_tier,
                    "tx_count": cnt_sum,
                    "gross_outflow": gross_sum,
                    "refunds_credits": cred_sum,
                    "net_amount": amount,
                    "share_pct": 0.0,
                    "period_cap": p_cap,
                    "over_cap": p_over,
                }
            )
        spend_rows = rolled
    else:
        spend_rows = list(sub_rows_non_tax)

    if tax_row is not None:
        spend_rows.append(tax_row)

    spend_rows.sort(key=lambda r: (-float(r["net_amount"]), str(r["category_key"])))
    total_spend = round(sum(float(r["net_amount"]) for r in spend_rows), 2)
    for r in spend_rows:
        r["share_pct"] = (
            round((float(r["net_amount"]) / total_spend) * 100.0, 1)
            if total_spend > 0.0
            else 0.0
        )
    return spend_rows


def _build_spending_charts(
    *,
    spend_rows: List[Dict[str, Any]],
    income_rows: List[Dict[str, Any]],
    flow_view: str,
) -> List[Dict[str, Any]]:
    source_rows = income_rows if flow_view == FLOW_VIEW_INCOME else spend_rows
    if not source_rows:
        return []

    head = source_rows[:12]
    tail = source_rows[12:]
    data_rows: List[Dict[str, Any]] = [
        {
            "category_label": str(r["category_label"]),
            "net_amount": round(float(r["net_amount"]), 2),
        }
        for r in head
    ]
    if tail:
        other_amt = round(sum(float(r["net_amount"]) for r in tail), 2)
        if other_amt > 0.005:
            data_rows.append(
                {
                    "category_label": "Other Categories",
                    "net_amount": other_amt,
                }
            )

    is_inc = flow_view == FLOW_VIEW_INCOME
    spec = ReportChartSpec(
        chart_id="spending_by_category_top",
        title="Income by Source" if is_inc else "Top Spending Categories (Net of Refunds)",
        chart_type="bar",
        allowed_chart_types=("bar", "pie"),
        x_key="category_label",
        y_format="currency",
        series=(
            ReportChartSeriesSpec(
                key="net_amount",
                label="Net Inflows" if is_inc else "Net Spending",
                viz_group="cash_flow",
                viz_token="earned_salary" if is_inc else "essential",
            ),
        ),
        data_rows=tuple(data_rows),
    )
    return [spec.to_dict()]


def run_spending_by_category_report(
    filters: Optional[Mapping[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Executes the Spending & Income by Category report against `v_cashflow_entries`."""
    init_database(db_path=db_path)
    validated = validate_and_normalize_report_filters(SPENDING_BY_CATEGORY_REPORT, filters)

    rollup_mode = str(validated.get("rollup_mode") or ROLLUP_SUBCATEGORIES)
    flow_view = str(validated.get("flow_view") or FLOW_VIEW_SPENDING)
    include_capex = bool(validated.get("include_capex", False))
    rules_by_cat = load_category_rules_map(db_path=db_path)

    with get_db_connection(db_path=db_path, write=False) as conn:
        ctx = load_household_owner_context(conn)
        available_years, _ = get_cashflow_available_years(conn=conn)
        window = resolve_report_date_window(
            validated, user_tz=ctx.user_timezone, default_period="last_12m"
        )
        selected_ids, filtered_ids = resolve_selected_accounts(
            ctx, validated.get("account_ids"), owner_filter="all"
        )
        excluded_hidden, hidden_warning = detect_excluded_hidden_accounts_warning(
            conn,
            ctx,
            selected_account_ids=selected_ids,
            window=window,
            owner_filter="all",
        )
        legs = fetch_cashflow_legs(
            conn, ctx, account_ids=filtered_ids, window=window, rules_by_cat=rules_by_cat
        )

    inflows: Dict[str, float] = {k: 0.0 for k, _ in INFLOW_SOURCE_SPECS}
    inflow_gross_in: Dict[str, float] = {k: 0.0 for k, _ in INFLOW_SOURCE_SPECS}
    inflow_neg_adj: Dict[str, float] = {k: 0.0 for k, _ in INFLOW_SOURCE_SPECS}
    inflow_counts: Dict[str, int] = {k: 0 for k, _ in INFLOW_SOURCE_SPECS}

    cat_outflows: Dict[str, float] = {}
    cat_credits: Dict[str, float] = {}
    cat_counts: Dict[str, int] = {}
    observed_cats: Set[str] = set()

    for leg in legs:
        if leg.external_retirement_contrib > 0.0:
            inflows["external_retirement_contributions"] += leg.external_retirement_contrib
            inflow_gross_in["external_retirement_contributions"] += leg.external_retirement_contrib
            inflow_counts["external_retirement_contributions"] += 1

        if not include_capex and leg.is_capex_excluded_candidate:
            continue

        if leg.tx_type not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
            continue

        is_spend = accumulate_report_cash_leg_into(
            leg,
            inflows,
            cat_outflows,
            cat_credits,
            include_capex=include_capex,
            rules_by_cat=rules_by_cat,
        )
        if is_spend:
            observed_cats.add(leg.category_key)
            cat_counts[leg.category_key] = cat_counts.get(leg.category_key, 0) + 1
        else:
            b_key = _classify_inflow_bucket_for_leg(
                leg, rules_by_cat, include_capex=include_capex
            )
            if b_key is not None:
                inflow_counts[b_key] += 1
                if leg.leg_amount > 0.0:
                    inflow_gross_in[b_key] += leg.leg_amount
                elif leg.leg_amount < 0.0:
                    inflow_neg_adj[b_key] += abs(leg.leg_amount)

    inflows["earned_salary"] = max(0.0, inflows["earned_salary"])

    spend_rows = _build_spending_rows(
        observed_cats=observed_cats,
        cat_outflows=cat_outflows,
        cat_credits=cat_credits,
        cat_counts=cat_counts,
        rules_by_cat=rules_by_cat,
        prorate_factor=window.prorate_factor,
        rollup_mode=rollup_mode,
    )

    income_rows: List[Dict[str, Any]] = []
    for k, lbl in INFLOW_SOURCE_SPECS:
        amt = round(max(0.0, float(inflows.get(k, 0.0))), 2)
        if amt <= 0.005:
            continue
        income_rows.append(
            {
                "category_key": k,
                "category_label": lbl,
                "parent_group": "Income",
                "spend_tier": "Income",
                "tx_count": max(1, int(inflow_counts.get(k, 0))),
                "gross_outflow": round(float(inflow_neg_adj.get(k, 0.0)), 2),
                "refunds_credits": round(float(inflow_gross_in.get(k, amt)), 2),
                "net_amount": amt,
                "share_pct": 0.0,
                "period_cap": None,
                "over_cap": None,
            }
        )
    income_rows.sort(key=lambda r: (-float(r["net_amount"]), str(r["category_key"])))
    total_income = round(sum(float(r["net_amount"]) for r in income_rows), 2)
    for r in income_rows:
        r["share_pct"] = (
            round((float(r["net_amount"]) / total_income) * 100.0, 1)
            if total_income > 0.0
            else 0.0
        )

    if flow_view == FLOW_VIEW_SPENDING:
        output_rows = spend_rows
    elif flow_view == FLOW_VIEW_INCOME:
        output_rows = income_rows
    else:
        output_rows = [*income_rows, *spend_rows]

    total_spend = round(sum(float(r["net_amount"]) for r in spend_rows), 2)
    subtotals: List[Dict[str, Any]] = []
    for tier_name in ("Essential", "Discretionary", "Taxes", "Income"):
        tier_items = [r for r in output_rows if r["spend_tier"] == tier_name]
        if not tier_items:
            continue
        tier_net = round(sum(float(r["net_amount"]) for r in tier_items), 2)
        denom = total_income if tier_name == "Income" else total_spend
        subtotals.append(
            {
                "key": tier_name.lower(),
                "label": tier_name,
                "tx_count": sum(int(r["tx_count"]) for r in tier_items),
                "gross_outflow": round(sum(float(r["gross_outflow"]) for r in tier_items), 2),
                "refunds_credits": round(sum(float(r["refunds_credits"]) for r in tier_items), 2),
                "net_amount": tier_net,
                "share_pct": round((tier_net / denom) * 100.0, 1) if denom > 0.0 else 0.0,
            }
        )

    total_tx_cnt = sum(int(r["tx_count"]) for r in output_rows)
    total_gross = round(sum(float(r["gross_outflow"]) for r in output_rows), 2)
    total_credits = round(sum(float(r["refunds_credits"]) for r in output_rows), 2)
    total_net = round(sum(float(r["net_amount"]) for r in output_rows), 2)
    explicit_cap_rows = [r for r in spend_rows if r["period_cap"] is not None]
    over_eval_rows = [
        r for r in spend_rows if r["period_cap"] is not None or r["over_cap"] is not None
    ]
    over_cap_rows = [r for r in over_eval_rows if float(r["over_cap"] or 0.0) > 0.0]

    is_combined_flow = flow_view == FLOW_VIEW_ALL
    totals: Dict[str, Any] = {
        "label": "Grand Total",
        "transaction_count": total_tx_cnt,
        "tx_count": total_tx_cnt,
        "gross_outflow": None if is_combined_flow else total_gross,
        "refunds_credits": None if is_combined_flow else total_credits,
        "net_amount": None if is_combined_flow else total_net,
        "share_pct": 100.0 if (output_rows and not is_combined_flow) else None,
        "period_cap": (
            round(sum(float(r["period_cap"]) for r in explicit_cap_rows), 2)
            if (explicit_cap_rows and flow_view != FLOW_VIEW_INCOME)
            else None
        ),
        "over_cap": (
            round(sum(float(r["over_cap"] or 0.0) for r in over_eval_rows), 2)
            if (over_eval_rows and flow_view != FLOW_VIEW_INCOME)
            else None
        ),
    }

    ess_tot = round(
        sum(float(r["net_amount"]) for r in spend_rows if r["spend_tier"] == "Essential"), 2
    )
    disc_tot = round(
        sum(float(r["net_amount"]) for r in spend_rows if r["spend_tier"] == "Discretionary"), 2
    )
    net_cash_flow_val = round(total_income - total_spend, 2)
    if is_combined_flow:
        summary_cards = [
            {
                "key": "total_inflows",
                "label": "Total Income",
                "value": total_income,
                "format": "currency",
                "subtext": window.period_label,
            },
            {
                "key": "total_spending",
                "label": "Total Spending",
                "value": total_spend,
                "format": "currency",
                "subtext": f"Essential ${ess_tot:,.0f} · Discretionary ${disc_tot:,.0f}",
            },
            {
                "key": "net_cash_flow",
                "label": "Net Cash Flow",
                "value": net_cash_flow_val,
                "format": "currency",
                "tone": (
                    "positive"
                    if net_cash_flow_val > 0.004
                    else ("negative" if net_cash_flow_val < -0.004 else "neutral")
                ),
                "subtext": "Total Income minus Category Spending",
            },
            {
                "key": "cap_status",
                "label": "Categories Over Cap",
                "value": len(over_cap_rows),
                "format": "count",
                "subtext": (
                    f"{len(over_cap_rows)} over cap"
                    if over_cap_rows
                    else f"{len(spend_rows)} active spending categories"
                ),
                "tone": "warning" if over_cap_rows else "neutral",
            },
        ]
    else:
        summary_cards = [
            {
                "key": "total_spending",
                "label": "Net Category Spending",
                "value": total_spend,
                "format": "currency",
                "subtext": window.period_label,
            },
            {
                "key": "essential_spending",
                "label": "Essential Spend",
                "value": ess_tot,
                "format": "currency",
                "subtext": f"{round((ess_tot / total_spend) * 100.0, 1) if total_spend > 0 else 0.0}% of spending",
            },
            {
                "key": "discretionary_spending",
                "label": "Discretionary Spend",
                "value": disc_tot,
                "format": "currency",
                "subtext": f"{round((disc_tot / total_spend) * 100.0, 1) if total_spend > 0 else 0.0}% of spending",
            },
            {
                "key": "total_inflows",
                "label": "Cash Inflows",
                "value": total_income,
                "format": "currency",
                "subtext": (
                    f"{len(over_cap_rows)} over cap"
                    if over_cap_rows
                    else f"{len(spend_rows)} active categories"
                ),
                "tone": "warning" if over_cap_rows else "neutral",
            },
        ]

    warnings: List[Dict[str, Any]] = []
    if hidden_warning is not None:
        warnings.append(hidden_warning)

    charts = _build_spending_charts(
        spend_rows=spend_rows,
        income_rows=income_rows,
        flow_view=flow_view,
    )

    return {
        "report_id": "spending_by_category",
        "columns": [c.to_dict() for c in SPENDING_BY_CATEGORY_REPORT.columns],
        "rows": output_rows,
        "subtotals": subtotals,
        "totals": totals,
        "summary_cards": summary_cards,
        "warnings": warnings,
        "excluded_hidden_accounts": excluded_hidden,
        "charts": charts,
        "applied_filters": {
            "calendar_year": window.resolved_period,
            "start_date": window.start_date,
            "end_date": window.end_date,
            "account_ids": selected_ids,
            "rollup_mode": rollup_mode,
            "flow_view": flow_view,
            "include_capex": include_capex,
            "available_years": available_years,
        },
        "notice": SPENDING_BY_CATEGORY_NOTICE,
    }


SPENDING_BY_CATEGORY_REPORT = ReportDefinition(
    report_id="spending_by_category",
    title="Spending & Income by Category",
    subtitle="Refund-netted spending, prorated category caps, and cash inflows from your register",
    category="Cash Flow & Spending",
    description=(
        "Summarizes everyday spending net of category refunds alongside prorated category caps, "
        "Essential vs. Discretionary tier subtotals, and cash inflow sources."
    ),
    notice=SPENDING_BY_CATEGORY_NOTICE,
    filters=(
        ReportFilterSpec(
            key="calendar_year",
            label="Date Range",
            filter_type="calendar_year",
            default="last_12m",
            options=(
                {"value": "last_12m", "label": "Last 12 Months"},
                {"value": "ytd", "label": "Year to Date"},
                {"value": "all", "label": "All Years"},
                {"value": "custom", "label": "Custom dates"},
            ),
        ),
        ReportFilterSpec(key="start_date", label="Start Date", filter_type="date", default=None),
        ReportFilterSpec(key="end_date", label="End Date", filter_type="date", default=None),
        ReportFilterSpec(
            key="account_ids",
            label="Accounts",
            filter_type="account_multi",
            default=None,
            include_closed_accounts=True,
        ),
        ReportFilterSpec(
            key="rollup_mode",
            label="Category Grouping",
            filter_type="select",
            default=ROLLUP_SUBCATEGORIES,
            options=(
                {"value": ROLLUP_SUBCATEGORIES, "label": "Subcategories (Itemized)"},
                {"value": ROLLUP_PARENTS, "label": "Parent Categories (Rolled Up)"},
            ),
        ),
        ReportFilterSpec(
            key="flow_view",
            label="Cash-Flow View",
            filter_type="select",
            default=FLOW_VIEW_SPENDING,
            options=(
                {"value": FLOW_VIEW_SPENDING, "label": "Spending (Net of Refunds)"},
                {"value": FLOW_VIEW_INCOME, "label": "Income & Cash Inflows"},
                {"value": FLOW_VIEW_ALL, "label": "Spending & Income Combined"},
            ),
        ),
        ReportFilterSpec(
            key="include_capex",
            label="Include Big Purchases",
            filter_type="boolean",
            default=False,
        ),
    ),
    columns=(
        ReportColumnSpec(key="category_label", label="Category", col_type="text", align="left"),
        ReportColumnSpec(key="parent_group", label="Parent Group", col_type="text", align="left"),
        ReportColumnSpec(key="spend_tier", label="Tier", col_type="badge", align="left"),
        ReportColumnSpec(key="tx_count", label="Entries", col_type="number", align="right"),
        ReportColumnSpec(
            key="gross_outflow", label="Gross Outflow", col_type="currency", align="right"
        ),
        ReportColumnSpec(
            key="refunds_credits", label="Refunds / Inflows", col_type="currency", align="right"
        ),
        ReportColumnSpec(key="net_amount", label="Net Amount", col_type="currency", align="right"),
        ReportColumnSpec(key="share_pct", label="Share", col_type="percent", align="right"),
        ReportColumnSpec(key="period_cap", label="Period Cap", col_type="currency", align="right"),
        ReportColumnSpec(key="over_cap", label="Over Cap", col_type="currency", align="right"),
    ),
    default_display_mode="both",
    default_chart_type="bar",
    allowed_chart_types=("bar", "pie"),
    supports_csv=True,
    runner=run_spending_by_category_report,
)

REPORT = SPENDING_BY_CATEGORY_REPORT

__all__ = [
    "FLOW_VIEW_ALL",
    "FLOW_VIEW_INCOME",
    "FLOW_VIEW_SPENDING",
    "REPORT",
    "ROLLUP_PARENTS",
    "ROLLUP_SUBCATEGORIES",
    "SPENDING_BY_CATEGORY_NOTICE",
    "SPENDING_BY_CATEGORY_REPORT",
    "run_spending_by_category_report",
]
