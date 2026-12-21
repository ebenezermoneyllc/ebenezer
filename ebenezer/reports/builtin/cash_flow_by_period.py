"""
Built-In Income, Spending & Savings Over Time Report (`report_id = "cash_flow_by_period"`).

Aggregates `v_cashflow_entries` and companion loan principal / P&I transfers across monthly,
quarterly, or annual chronological buckets with Essential, Discretionary, and Taxes & Loan
Payments breakdowns and factual period savings rates.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from ebenezer.config import (
    FLOW_GROUP_DISCRETIONARY,
    FLOW_GROUP_ESSENTIAL,
    FLOW_GROUP_NON_RECURRING,
    SPENDING_CATEGORY_FLOW_GROUPS,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
)
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.reports.builtin.cashflow_query import (
    VALID_OWNER_FILTER_VALUES,
    accumulate_report_cash_leg_into,
    default_spend_tier_for_category,
    detect_excluded_hidden_accounts_warning,
    fetch_cashflow_legs,
    fetch_loan_payment_transfers,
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

GRANULARITY_MONTHLY = "monthly"
GRANULARITY_QUARTERLY = "quarterly"
GRANULARITY_ANNUAL = "annual"

MONTH_ABBRS: Tuple[str, ...] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

CASH_FLOW_BY_PERIOD_NOTICE: str = (
    "Informational register summary only — inflows include earned salary, payroll retirement "
    "contributions, Social Security, pension, taxable dividends/interest, and other cash inflows. "
    "Outflows combine Essential and Discretionary spending (net of period refunds) plus taxes "
    "and Checking-to-Loan principal/P&I payments."
)


def _empty_inflows() -> Dict[str, float]:
    return {
        "earned_salary": 0.0,
        "external_retirement_contributions": 0.0,
        "social_security": 0.0,
        "pension": 0.0,
        "taxable_yield": 0.0,
        "other_inflows": 0.0,
    }


def _period_key_for_iso_date(iso_dt: str, granularity: str) -> str:
    yr = iso_dt[:4]
    if granularity == GRANULARITY_ANNUAL:
        return yr
    mo = int(iso_dt[5:7])
    if granularity == GRANULARITY_QUARTERLY:
        return f"{yr}-Q{((mo - 1) // 3) + 1}"
    return f"{yr}-{mo:02d}"


def _build_chronological_buckets(
    start_dt: date,
    end_dt: date,
    *,
    today_dt: date,
    granularity: str,
) -> List[Tuple[str, str]]:
    if start_dt > end_dt:
        return []
    buckets: List[Tuple[str, str]] = []
    if granularity == GRANULARITY_MONTHLY:
        start_m = start_dt.year * 12 + (start_dt.month - 1)
        end_m = end_dt.year * 12 + (end_dt.month - 1)
        for m_idx in range(start_m, end_m + 1):
            yr = m_idx // 12
            mo = (m_idx % 12) + 1
            cal_end = date(yr, 12, 31) if mo == 12 else (date(yr, mo + 1, 1) - timedelta(days=1))
            is_partial_cur = (yr == today_dt.year and mo == today_dt.month and end_dt < cal_end)
            lbl = f"{MONTH_ABBRS[mo - 1]} {yr:04d}" + (" MTD" if is_partial_cur else "")
            buckets.append((f"{yr:04d}-{mo:02d}", lbl))
        return buckets

    if granularity == GRANULARITY_QUARTERLY:
        start_q = start_dt.year * 4 + ((start_dt.month - 1) // 3)
        end_q = end_dt.year * 4 + ((end_dt.month - 1) // 3)
        cur_q = (today_dt.month - 1) // 3
        for q_idx in range(start_q, end_q + 1):
            yr = q_idx // 4
            q_zero = q_idx % 4
            q_num = q_zero + 1
            e_mo = q_zero * 3 + 3
            cal_end = date(yr, 12, 31) if e_mo == 12 else (date(yr, e_mo + 1, 1) - timedelta(days=1))
            is_partial_cur = (yr == today_dt.year and q_zero == cur_q and end_dt < cal_end)
            lbl = f"Q{q_num} {yr:04d}" + (" QTD" if is_partial_cur else "")
            buckets.append((f"{yr:04d}-Q{q_num}", lbl))
        return buckets

    for yr in range(start_dt.year, end_dt.year + 1):
        is_partial_cur = (yr == today_dt.year and end_dt < date(yr, 12, 31))
        lbl = f"{yr:04d} YTD" if is_partial_cur else f"{yr:04d}"
        buckets.append((f"{yr:04d}", lbl))
    return buckets


def run_cash_flow_by_period_report(
    filters: Optional[Mapping[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Executes the Income, Spending & Savings Over Time report."""
    init_database(db_path=db_path)
    validated = validate_and_normalize_report_filters(CASH_FLOW_BY_PERIOD_REPORT, filters)

    granularity = str(validated.get("granularity") or GRANULARITY_MONTHLY)
    owner_filter = str(validated.get("owner") or "all").strip().lower()
    if owner_filter not in VALID_OWNER_FILTER_VALUES:
        raise ValueError(f"Unsupported owner filter: {owner_filter!r}")
    include_capex = bool(validated.get("include_capex", False))
    rules_by_cat = load_category_rules_map(db_path=db_path)

    with get_db_connection(db_path=db_path, write=False) as conn:
        ctx = load_household_owner_context(conn)
        available_years, _ = get_cashflow_available_years(conn=conn)
        window = resolve_report_date_window(
            validated, user_tz=ctx.user_timezone, default_period="last_12m"
        )
        selected_ids, filtered_ids = resolve_selected_accounts(
            ctx, validated.get("account_ids"), owner_filter=owner_filter
        )
        excluded_hidden, hidden_warning = detect_excluded_hidden_accounts_warning(
            conn,
            ctx,
            selected_account_ids=selected_ids,
            window=window,
            owner_filter=owner_filter,
        )
        legs = fetch_cashflow_legs(
            conn, ctx, account_ids=filtered_ids, window=window, rules_by_cat=rules_by_cat
        )
        loan_xfers = fetch_loan_payment_transfers(
            conn, ctx, account_ids=filtered_ids, window=window
        )

    active_legs = [
        leg
        for leg in legs
        if leg.external_retirement_contrib > 0.0
        or (
            (include_capex or not leg.is_capex_excluded_candidate)
            and leg.tx_type in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT)
        )
    ]

    today_dt = date.fromisoformat(window.today_iso)
    if not active_legs and not loan_xfers:
        bucket_defs: List[Tuple[str, str]] = []
    else:
        if window.start_date is not None:
            start_dt = date.fromisoformat(window.start_date)
        else:
            observed_dates = [leg.posted_date for leg in active_legs] + [
                str(xf["posted_date"]) for xf in loan_xfers
            ]
            start_dt = date.fromisoformat(min(observed_dates))
        end_dt = date.fromisoformat(window.query_end_date)
        bucket_defs = _build_chronological_buckets(
            start_dt, end_dt, today_dt=today_dt, granularity=granularity
        )

    b_inflows: Dict[str, Dict[str, float]] = {pk: _empty_inflows() for pk, _ in bucket_defs}
    b_cat_out: Dict[str, Dict[str, float]] = {pk: {} for pk, _ in bucket_defs}
    b_cat_cr: Dict[str, Dict[str, float]] = {pk: {} for pk, _ in bucket_defs}
    b_loans: Dict[str, float] = {pk: 0.0 for pk, _ in bucket_defs}
    b_tx_cnt: Dict[str, int] = {pk: 0 for pk, _ in bucket_defs}

    for leg in legs:
        pk = _period_key_for_iso_date(leg.posted_date, granularity)
        if pk not in b_inflows:
            continue
        counted = False
        if leg.external_retirement_contrib > 0.0:
            b_inflows[pk]["external_retirement_contributions"] += leg.external_retirement_contrib
            counted = True
        if not include_capex and leg.is_capex_excluded_candidate:
            if counted:
                b_tx_cnt[pk] += 1
            continue
        if leg.tx_type in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
            before_inf = sum(b_inflows[pk].values())
            hit_spend = accumulate_report_cash_leg_into(
                leg,
                b_inflows[pk],
                b_cat_out[pk],
                b_cat_cr[pk],
                include_capex=include_capex,
                rules_by_cat=rules_by_cat,
            )
            after_inf = sum(b_inflows[pk].values())
            if hit_spend or abs(after_inf - before_inf) > 1e-9:
                counted = True
        if counted:
            b_tx_cnt[pk] += 1

    for xf in loan_xfers:
        pk = _period_key_for_iso_date(str(xf["posted_date"]), granularity)
        if pk in b_loans:
            b_loans[pk] += float(xf["amount"])
            b_tx_cnt[pk] += 1

    output_rows: List[Dict[str, Any]] = []
    for pk, plabel in bucket_defs:
        inf_clean = {k: round(max(0.0, float(v)), 2) for k, v in b_inflows[pk].items()}
        tot_in = round(sum(inf_clean.values()), 2)

        ess_b = 0.0
        disc_b = 0.0
        taxes_b = 0.0
        seen_cats = sorted(set(b_cat_out[pk].keys()) | set(b_cat_cr[pk].keys()))
        for c_key in seen_cats:
            resolved_fg = str(resolve_category_rule_entry(c_key, rules_by_cat)["flow_group"])
            tier = (
                resolved_fg
                if resolved_fg in SPENDING_CATEGORY_FLOW_GROUPS
                else (FLOW_GROUP_ESSENTIAL if c_key == "interest" else default_spend_tier_for_category(c_key))
            )
            if tier == FLOW_GROUP_NON_RECURRING:
                continue
            net_c = round(
                max(0.0, b_cat_out[pk].get(c_key, 0.0) - b_cat_cr[pk].get(c_key, 0.0)), 2
            )
            if net_c <= 0.005:
                continue
            if c_key == "taxes":
                taxes_b += net_c
            elif tier == FLOW_GROUP_DISCRETIONARY:
                disc_b += net_c
            else:
                ess_b += net_c

        ess_b = round(ess_b, 2)
        disc_b = round(disc_b, 2)
        loan_b = round(max(0.0, b_loans[pk]), 2)
        taxes_and_debt_b = round(taxes_b + loan_b, 2)
        tot_out = round(ess_b + disc_b + taxes_and_debt_b, 2)
        net_cf = round(tot_in - tot_out, 2)
        sav_rate = round((net_cf / tot_in) * 100.0, 1) if tot_in > 0.0 else None

        output_rows.append(
            {
                "period_key": pk,
                "period_label": plabel,
                "inflows": tot_in,
                "essential_spend": ess_b,
                "discretionary_spend": disc_b,
                "taxes_and_debt": taxes_and_debt_b,
                "total_outflows": tot_out,
                "net_cash_flow": net_cf,
                "savings_rate_pct": sav_rate,
            }
        )

    tot_inflows = round(sum(float(r["inflows"]) for r in output_rows), 2)
    tot_ess = round(sum(float(r["essential_spend"]) for r in output_rows), 2)
    tot_disc = round(sum(float(r["discretionary_spend"]) for r in output_rows), 2)
    tot_tax_debt = round(sum(float(r["taxes_and_debt"]) for r in output_rows), 2)
    tot_outflows = round(sum(float(r["total_outflows"]) for r in output_rows), 2)
    tot_net_cf = round(tot_inflows - tot_outflows, 2)
    tot_sav_pct = round((tot_net_cf / tot_inflows) * 100.0, 1) if tot_inflows > 0.0 else None
    total_periods = len(output_rows)

    totals: Dict[str, Any] = {
        "label": "Grand Total",
        "transaction_count": total_periods,
        "inflows": tot_inflows,
        "essential_spend": tot_ess,
        "discretionary_spend": tot_disc,
        "taxes_and_debt": tot_tax_debt,
        "total_outflows": tot_outflows,
        "net_cash_flow": tot_net_cf,
        "savings_rate_pct": tot_sav_pct,
    }

    summary_cards = [
        {
            "key": "total_inflows",
            "label": "Total Inflows",
            "value": tot_inflows,
            "format": "currency",
            "subtext": f"{total_periods} {'period' if total_periods == 1 else 'periods'} ({window.period_label})",
        },
        {
            "key": "total_outflows",
            "label": "Total Outflows",
            "value": tot_outflows,
            "format": "currency",
            "subtext": "Essential + Discretionary + Taxes & Loans",
        },
        {
            "key": "net_cash_flow",
            "label": "Net Cash Flow",
            "value": tot_net_cf,
            "format": "currency",
            "tone": "positive" if tot_net_cf > 0.004 else ("negative" if tot_net_cf < -0.004 else "neutral"),
            "subtext": "Inflows minus Total Outflows",
        },
        {
            "key": "savings_rate_pct",
            "label": "Overall Savings Rate",
            "value": tot_sav_pct,
            "format": "percent",
            "subtext": "Blank when inflows are $0",
        },
    ]

    charts: List[Dict[str, Any]] = []
    if output_rows:
        overview_chart = ReportChartSpec(
            chart_id="cash_flow_inflows_vs_outflows",
            title="Inflows, Total Outflows & Net Cash Flow",
            chart_type="grouped_bar",
            allowed_chart_types=("grouped_bar", "stacked_bar", "line"),
            x_key="period_label",
            y_format="currency",
            series=(
                ReportChartSeriesSpec(
                    key="inflows",
                    label="Inflows",
                    viz_group="cash_flow",
                    viz_token="earned_salary",
                ),
                ReportChartSeriesSpec(
                    key="total_outflows",
                    label="Total Outflows",
                    viz_group="cash_flow",
                    viz_token="discretionary",
                ),
                ReportChartSeriesSpec(
                    key="net_cash_flow",
                    label="Net Cash Flow",
                    viz_group="cash_flow",
                    viz_token="net_savings",
                ),
            ),
            data_rows=tuple(
                {
                    "period_label": str(r["period_label"]),
                    "inflows": float(r["inflows"]),
                    "total_outflows": float(r["total_outflows"]),
                    "net_cash_flow": float(r["net_cash_flow"]),
                }
                for r in output_rows
            ),
        )
        tier_chart = ReportChartSpec(
            chart_id="cash_flow_outflow_tiers",
            title="Outflow Breakdown by Tier",
            chart_type="stacked_bar",
            allowed_chart_types=("grouped_bar", "stacked_bar", "line"),
            x_key="period_label",
            y_format="currency",
            series=(
                ReportChartSeriesSpec(
                    key="essential_spend",
                    label="Essential Spend",
                    viz_group="cash_flow",
                    viz_token="essential",
                ),
                ReportChartSeriesSpec(
                    key="discretionary_spend",
                    label="Discretionary Spend",
                    viz_group="cash_flow",
                    viz_token="discretionary",
                ),
                ReportChartSeriesSpec(
                    key="taxes_and_debt",
                    label="Taxes & Loan Payments",
                    viz_group="cash_flow",
                    viz_token="taxes_paid",
                ),
            ),
            data_rows=tuple(
                {
                    "period_label": str(r["period_label"]),
                    "essential_spend": float(r["essential_spend"]),
                    "discretionary_spend": float(r["discretionary_spend"]),
                    "taxes_and_debt": float(r["taxes_and_debt"]),
                }
                for r in output_rows
            ),
        )
        charts = [overview_chart.to_dict(), tier_chart.to_dict()]

    warnings: List[Dict[str, Any]] = []
    if hidden_warning is not None:
        warnings.append(hidden_warning)

    return {
        "report_id": "cash_flow_by_period",
        "columns": [c.to_dict() for c in CASH_FLOW_BY_PERIOD_REPORT.columns],
        "rows": output_rows,
        "subtotals": [],
        "totals": totals,
        "summary_cards": summary_cards,
        "warnings": warnings,
        "excluded_hidden_accounts": excluded_hidden,
        "charts": charts,
        "applied_filters": {
            "granularity": granularity,
            "calendar_year": window.resolved_period,
            "start_date": window.start_date,
            "end_date": window.end_date,
            "account_ids": selected_ids,
            "owner": owner_filter,
            "include_capex": include_capex,
            "available_years": available_years,
        },
        "notice": CASH_FLOW_BY_PERIOD_NOTICE,
    }


CASH_FLOW_BY_PERIOD_REPORT = ReportDefinition(
    report_id="cash_flow_by_period",
    title="Income, Spending & Savings Over Time",
    subtitle="Periodic cash inflows, tiered spending, taxes and loan payments, and savings rate",
    category="Cash Flow & Spending",
    description=(
        "Tracks chronological cash inflows, Essential vs. Discretionary spending, taxes and "
        "loan principal/P&I payments, net cash flow, and period savings rates across monthly, "
        "quarterly, or annual buckets."
    ),
    notice=CASH_FLOW_BY_PERIOD_NOTICE,
    filters=(
        ReportFilterSpec(
            key="granularity",
            label="Granularity",
            filter_type="select",
            default=GRANULARITY_MONTHLY,
            options=(
                {"value": GRANULARITY_MONTHLY, "label": "Monthly"},
                {"value": GRANULARITY_QUARTERLY, "label": "Quarterly"},
                {"value": GRANULARITY_ANNUAL, "label": "Annual"},
            ),
        ),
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
            key="owner",
            label="Account Owner",
            filter_type="select",
            default="all",
            options=(
                {"value": "all", "label": "All Owners"},
                {"value": "person_1", "label": "Person 1"},
                {"value": "person_2", "label": "Person 2"},
                {"value": "joint", "label": "Joint"},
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
        ReportColumnSpec(key="period_label", label="Period", col_type="text", align="left"),
        ReportColumnSpec(key="inflows", label="Inflows", col_type="currency", align="right"),
        ReportColumnSpec(
            key="essential_spend", label="Essential Spend", col_type="currency", align="right"
        ),
        ReportColumnSpec(
            key="discretionary_spend",
            label="Discretionary Spend",
            col_type="currency",
            align="right",
        ),
        ReportColumnSpec(
            key="taxes_and_debt",
            label="Taxes & Loan Payments",
            col_type="currency",
            align="right",
        ),
        ReportColumnSpec(
            key="total_outflows", label="Total Outflows", col_type="currency", align="right"
        ),
        ReportColumnSpec(
            key="net_cash_flow", label="Net Cash Flow", col_type="currency", align="right"
        ),
        ReportColumnSpec(
            key="savings_rate_pct", label="Savings Rate", col_type="percent", align="right"
        ),
    ),
    default_display_mode="both",
    default_chart_type="grouped_bar",
    allowed_chart_types=("grouped_bar", "stacked_bar", "line"),
    supports_csv=True,
    runner=run_cash_flow_by_period_report,
)

REPORT = CASH_FLOW_BY_PERIOD_REPORT

__all__ = [
    "CASH_FLOW_BY_PERIOD_NOTICE",
    "CASH_FLOW_BY_PERIOD_REPORT",
    "GRANULARITY_ANNUAL",
    "GRANULARITY_MONTHLY",
    "GRANULARITY_QUARTERLY",
    "REPORT",
    "run_cash_flow_by_period_report",
]
