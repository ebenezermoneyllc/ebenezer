"""
Built-In Spending & Recurring Activity by Payee Report (`report_id = "payee_summary"`).

Aggregates `v_cashflow_entries` across merchants/payees with refund netting, repeat-entry
filtering (`min_tx_count`), untruncated table and CSV export, and `$0.01` Top-15 parity with
`ebenezer.db.cashflow_telemetry.compute_overview_sankey(...)["top_payees"]`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Union

from ebenezer.config import (
    FLOW_GROUP_ESSENTIAL,
    FLOW_GROUP_NON_RECURRING,
    SPENDING_CATEGORY_FLOW_GROUPS,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
)
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.reports.builtin.cashflow_query import (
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

PAYEE_SUMMARY_NOTICE: str = (
    "Informational register summary only — lists 100% of matching payees with spending net of "
    "merchant refunds (non-recurring excluded categories and paired transfers excluded). Set Minimum "
    "Entries to 3 or higher to isolate recurring bills, subscriptions, and repeat merchants."
)


def run_payee_summary_report(
    filters: Optional[Mapping[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Executes the untruncated Spending & Recurring Activity by Payee report."""
    init_database(db_path=db_path)
    validated = validate_and_normalize_report_filters(PAYEE_SUMMARY_REPORT, filters)

    raw_min_cnt = validated.get("min_tx_count")
    min_tx_count = max(1, int(math.ceil(float(raw_min_cnt if raw_min_cnt is not None else 1))))
    payee_search = str(validated.get("payee_search") or "").strip()
    search_low = payee_search.lower()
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

    inflows_sink: Dict[str, float] = {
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

    for leg in legs:
        if not include_capex and leg.is_capex_excluded_candidate:
            continue
        if leg.tx_type not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
            continue
        if not accumulate_report_cash_leg_into(
            leg,
            inflows_sink,
            cat_outflows,
            cat_credits,
            include_capex=include_capex,
            rules_by_cat=rules_by_cat,
        ):
            continue

        observed_cats.add(leg.category_key)
        resolved_fg = str(resolve_category_rule_entry(leg.category_key, rules_by_cat)["flow_group"])
        eff_tier = (
            resolved_fg
            if resolved_fg in SPENDING_CATEGORY_FLOW_GROUPS
            else (FLOW_GROUP_ESSENTIAL if leg.category_key == "interest" else default_spend_tier_for_category(leg.category_key))
        )
        if eff_tier == FLOW_GROUP_NON_RECURRING:
            continue

        clean_payee = leg.payee or "Unspecified Payee"
        rec = payee_map.get(clean_payee)
        if rec is None:
            rec = {
                "out": 0.0,
                "cr": 0.0,
                "cnt": 0,
                "cats": {},
                "last_date": leg.posted_date,
            }
            payee_map[clean_payee] = rec
        elif leg.posted_date > str(rec["last_date"]):
            rec["last_date"] = leg.posted_date

        if leg.leg_amount < 0.0:
            abs_v = abs(leg.leg_amount)
            rec["out"] += abs_v
            rec["cnt"] += 1
            rec["cats"][leg.category_key] = rec["cats"].get(leg.category_key, 0.0) + abs_v
        elif leg.leg_amount > 0.0:
            rec["cr"] += leg.leg_amount

    total_window_cat_spend = 0.0
    for c_key in sorted(observed_cats):
        resolved_fg = str(resolve_category_rule_entry(c_key, rules_by_cat)["flow_group"])
        eff_tier = (
            resolved_fg
            if resolved_fg in SPENDING_CATEGORY_FLOW_GROUPS
            else (FLOW_GROUP_ESSENTIAL if c_key == "interest" else default_spend_tier_for_category(c_key))
        )
        if eff_tier == FLOW_GROUP_NON_RECURRING:
            continue
        net_c = round(max(0.0, cat_outflows.get(c_key, 0.0) - cat_credits.get(c_key, 0.0)), 2)
        if net_c > 0.005:
            total_window_cat_spend += net_c

    sum_all_positive_payee_net_spend = round(
        sum(
            net_val
            for rec in payee_map.values()
            if (net_val := round(max(0.0, float(rec["out"]) - float(rec["cr"])), 2)) > 0.005
        ),
        2,
    )
    share_denom = max(total_window_cat_spend, sum_all_positive_payee_net_spend)

    output_rows: List[Dict[str, Any]] = []
    for p_name, rec in payee_map.items():
        net_p = round(max(0.0, float(rec["out"]) - float(rec["cr"])), 2)
        if net_p <= 0.005:
            continue
        tx_cnt = max(1, int(rec["cnt"]))
        if tx_cnt < min_tx_count:
            continue
        if search_low and search_low not in p_name.lower():
            continue

        cats_dict: Dict[str, float] = rec["cats"]
        prim_cat = (
            max(cats_dict.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if cats_dict
            else "essential"
        )
        prim_lbl = format_report_category_label(
            prim_cat, (rules_by_cat.get(prim_cat) or {}).get("display_name")
        )
        raw_share = (
            round((net_p / share_denom) * 100.0, 1)
            if share_denom > 0.0
            else 0.0
        )
        share_pct = min(100.0, max(0.0, raw_share))
        output_rows.append(
            {
                "payee": p_name,
                "primary_category": prim_lbl,
                "primary_category_key": prim_cat,
                "tx_count": tx_cnt,
                "gross_spend": round(float(rec["out"]), 2),
                "refunds_credits": round(float(rec["cr"]), 2),
                "net_spend": net_p,
                "avg_tx_amount": round(net_p / tx_cnt, 2),
                "last_posted_date": str(rec["last_date"]),
                "share_pct": share_pct,
            }
        )

    output_rows.sort(key=lambda r: (-float(r["net_spend"]), str(r["payee"]).lower()))

    total_tx_cnt = sum(int(r["tx_count"]) for r in output_rows)
    total_gross = round(sum(float(r["gross_spend"]) for r in output_rows), 2)
    total_credits = round(sum(float(r["refunds_credits"]) for r in output_rows), 2)
    total_net = round(sum(float(r["net_spend"]) for r in output_rows), 2)
    total_share = (
        round((total_net / share_denom) * 100.0, 1)
        if (output_rows and share_denom > 0.0)
        else (0.0 if output_rows else None)
    )

    totals: Dict[str, Any] = {
        "label": "Grand Total",
        "transaction_count": total_tx_cnt,
        "tx_count": total_tx_cnt,
        "gross_spend": total_gross,
        "refunds_credits": total_credits,
        "net_spend": total_net,
        "avg_tx_amount": round(total_net / total_tx_cnt, 2) if total_tx_cnt > 0 else None,
        "share_pct": min(100.0, max(0.0, total_share)) if total_share is not None else None,
    }

    recurring_cnt = sum(1 for r in output_rows if int(r["tx_count"]) >= 3)
    top_payee_lbl = str(output_rows[0]["payee"]) if output_rows else "—"
    top_payee_amt = float(output_rows[0]["net_spend"]) if output_rows else 0.0

    summary_cards = [
        {
            "key": "matched_payees",
            "label": "Active Payees",
            "value": len(output_rows),
            "format": "count",
            "subtext": f"{total_tx_cnt:,} entries in {window.period_label}",
        },
        {
            "key": "total_net_spend",
            "label": "Net Payee Spend",
            "value": total_net,
            "format": "currency",
            "subtext": f"Net of ${total_credits:,.2f} refunds",
        },
        {
            "key": "top_payee",
            "label": "Largest Payee",
            "value": top_payee_amt if output_rows else None,
            "format": "currency",
            "subtext": top_payee_lbl,
        },
        {
            "key": "recurring_payees",
            "label": "Repeat Payees (3+ Entries)",
            "value": recurring_cnt,
            "format": "count",
            "subtext": "Candidates for recurring bills",
        },
    ]

    charts: List[Dict[str, Any]] = []
    if output_rows:
        head = output_rows[:15]
        tail = output_rows[15:]
        chart_rows: List[Dict[str, Any]] = [
            {
                "payee": str(r["payee"]),
                "net_spend": float(r["net_spend"]),
            }
            for r in head
        ]
        if tail:
            other_spend = round(sum(float(r["net_spend"]) for r in tail), 2)
            if other_spend > 0.005:
                chart_rows.append(
                    {
                        "payee": "Other Payees",
                        "net_spend": other_spend,
                    }
                )
        spec = ReportChartSpec(
            chart_id="payee_summary_top15",
            title="Top 15 Payees by Net Spend",
            chart_type="bar",
            allowed_chart_types=("bar", "pie"),
            x_key="payee",
            y_format="currency",
            series=(
                ReportChartSeriesSpec(
                    key="net_spend",
                    label="Net Spend",
                    viz_group="cash_flow",
                    viz_token="discretionary",
                ),
            ),
            data_rows=tuple(chart_rows),
        )
        charts = [spec.to_dict()]

    warnings: List[Dict[str, Any]] = []
    if hidden_warning is not None:
        warnings.append(hidden_warning)

    return {
        "report_id": "payee_summary",
        "columns": [c.to_dict() for c in PAYEE_SUMMARY_REPORT.columns],
        "rows": output_rows,
        "subtotals": [],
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
            "min_tx_count": min_tx_count,
            "payee_search": payee_search,
            "include_capex": include_capex,
            "available_years": available_years,
        },
        "notice": PAYEE_SUMMARY_NOTICE,
    }


PAYEE_SUMMARY_REPORT = ReportDefinition(
    report_id="payee_summary",
    title="Spending & Recurring Activity by Payee",
    subtitle="Refund-netted merchant spending, repeat frequency, and primary expense categories",
    category="Cash Flow & Spending",
    description=(
        "Lists 100% of matching payees sorted by net spend with primary expense categories, "
        "entry counts, average spend per entry, and a Top-15 chart breakdown."
    ),
    notice=PAYEE_SUMMARY_NOTICE,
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
            key="min_tx_count",
            label="Minimum Entries",
            filter_type="number",
            default=1,
            min_value=1,
            max_value=10000,
        ),
        ReportFilterSpec(
            key="payee_search",
            label="Payee Search",
            filter_type="text",
            default="",
            placeholder="Filter merchant name…",
        ),
        ReportFilterSpec(
            key="include_capex",
            label="Include Big Purchases",
            filter_type="boolean",
            default=False,
        ),
    ),
    columns=(
        ReportColumnSpec(key="payee", label="Payee", col_type="text", align="left"),
        ReportColumnSpec(
            key="primary_category", label="Primary Category", col_type="text", align="left"
        ),
        ReportColumnSpec(key="tx_count", label="Entries", col_type="number", align="right"),
        ReportColumnSpec(key="gross_spend", label="Gross Spend", col_type="currency", align="right"),
        ReportColumnSpec(
            key="refunds_credits", label="Refunds / Credits", col_type="currency", align="right"
        ),
        ReportColumnSpec(key="net_spend", label="Net Spend", col_type="currency", align="right"),
        ReportColumnSpec(
            key="avg_tx_amount", label="Avg per Entry", col_type="currency", align="right"
        ),
        ReportColumnSpec(key="last_posted_date", label="Last Date", col_type="date", align="left"),
        ReportColumnSpec(key="share_pct", label="Share of Spend", col_type="percent", align="right"),
    ),
    default_display_mode="both",
    default_chart_type="bar",
    allowed_chart_types=("bar", "pie"),
    supports_csv=True,
    runner=run_payee_summary_report,
)

REPORT = PAYEE_SUMMARY_REPORT

__all__ = [
    "PAYEE_SUMMARY_NOTICE",
    "PAYEE_SUMMARY_REPORT",
    "REPORT",
    "run_payee_summary_report",
]
