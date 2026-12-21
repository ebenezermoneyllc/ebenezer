"""
Built-In Tax Deductions, Yield & Retirement Activity Report
(`report_id = "tax_deductions_and_contributions"`).

Aggregates annual tax-preparation register activity across Schedule A itemized categories
(strictly separating IRA QCDs from charitable deductions and separating Form 8889 tax-free HSA
medical disbursements from out-of-pocket medical outlays), deductible mortgage interest,
retirement & HSA contributions (external payroll/in-kind + Cash -> IRA/Roth/HSA transfers),
canonical retirement distributions/Roth conversions/QCDs (`evaluate_retirement_distribution_row`),
and taxable brokerage / bank dividends & interest (including taxable DRIP `reinvest_div`).
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_TYPE_HSA,
    ACCOUNT_TYPE_LOAN,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TAXABLE,
    ACCOUNT_TYPE_TRADITIONAL,
    FLOW_GROUP_YIELD_INCOME,
    INCOME_CATEGORY_FLOW_GROUPS,
    LIMIT_QCD_PER_PERSON_2026,
    QCD_ELIGIBLE_AGE,
    RECONCILE_STATUS_SUPERSEDED,
    SPENDING_CATEGORY_FLOW_GROUPS,
    TAX_GROUP_ADJUSTMENTS_AND_CREDITS,
    TAX_GROUP_CHARITABLE,
    TAX_GROUP_CHILDCARE_2441,
    TAX_GROUP_EDUCATION_8863_529,
    TAX_GROUP_FEDERAL_INCOME_TAX,
    TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA,
    TAX_GROUP_MEDICAL,
    TAX_GROUP_MORTGAGE_INTEREST,
    TAX_GROUP_PROPERTY_TAX,
    TAX_GROUP_SCHED_C_BUSINESS,
    TAX_GROUP_SCHED_E_RENTAL,
    TAX_GROUP_STATE_LOCAL_TAX,
    TAX_SHELTERED_ACCOUNT_TYPES,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_REINVEST_DIV,
)
from ebenezer.db.buckets_and_history import (
    build_ytd_share_unit_price_resolver,
    evaluate_retirement_distribution_row,
)
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.db.transactions import load_splits_by_tx_ids
from ebenezer.reports.builtin.cashflow_query import (
    HouseholdOwnerContext,
    ReportDateWindow,
    VALID_OWNER_FILTER_VALUES,
    detect_excluded_hidden_accounts_warning,
    fetch_cashflow_legs,
    fetch_retirement_contribution_transfers,
    format_account_type_label,
    format_owner_display_label,
    format_report_category_label,
    get_cashflow_available_years,
    is_debt_interest_leg,
    load_category_rules_map,
    load_household_owner_context,
    normalize_spending_or_system_category,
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

GROUP_SCHED_A_CHARITY = "Schedule A — Charitable Giving"
GROUP_SCHED_A_MEDICAL = "Schedule A — Medical & Healthcare"
GROUP_HSA_MEDICAL_8889 = "HSA Medical Disbursements (Form 8889)"
GROUP_SCHED_A_TAXES = "Schedule A — Property & State/Local Taxes"
GROUP_SCHED_A_MORTGAGE = "Schedule A — Mortgage Interest"
GROUP_FEDERAL_TAXES = "Federal Income & Estimated Taxes (Form 1040 / 1040-ES)"
GROUP_FORM_8606_BASIS = "Non-Deductible Traditional IRA Basis (Form 8606)"
GROUP_RET_CONTRIBS = "Retirement & HSA Contributions"
GROUP_RET_DISTS = "Retirement Distributions, Roth Conversions & QCDs"
GROUP_TAXABLE_YIELD = "Taxable Brokerage Dividends & Interest"
GROUP_SCHED_C_BUSINESS = "Schedule C — Self-Employment & Business"
GROUP_SCHED_E_RENTAL = "Schedule E — Rental Property & Royalties"
GROUP_CREDITS_AND_ADJUSTMENTS = "Tax Credits, Education & Adjustments (Forms 2441 / 8863 / Schedule 1)"

ORDERED_TAX_GROUPS: Tuple[str, ...] = (
    GROUP_SCHED_A_CHARITY,
    GROUP_SCHED_A_MEDICAL,
    GROUP_HSA_MEDICAL_8889,
    GROUP_SCHED_A_TAXES,
    GROUP_SCHED_A_MORTGAGE,
    GROUP_FEDERAL_TAXES,
    GROUP_FORM_8606_BASIS,
    GROUP_RET_CONTRIBS,
    GROUP_RET_DISTS,
    GROUP_TAXABLE_YIELD,
    GROUP_SCHED_C_BUSINESS,
    GROUP_SCHED_E_RENTAL,
    GROUP_CREDITS_AND_ADJUSTMENTS,
)

SCHEDULE_A_GROUP_SET = frozenset(
    {
        GROUP_SCHED_A_CHARITY,
        GROUP_SCHED_A_MEDICAL,
        GROUP_SCHED_A_TAXES,
        GROUP_SCHED_A_MORTGAGE,
    }
)

TAX_PREP_NOTICE: str = (
    "Informational register summary for tax preparation only — not tax or legal advice. "
    "Verify deductible amounts, AGI floors, SALT caps, mortgage debt limits, contribution "
    "eligibility, and official Forms 1098, 1099-DIV, 1099-INT, 1099-R, 5498, 8606, and 8889 "
    "with your tax preparer or custodian statements before filing."
)


def _schedule_a_tax_note_for_rule(tax_group: str, eff_cat_key: str) -> Optional[str]:
    """Builds the Schedule A SALT / property-tax note strictly from `category_rules.tax_group`."""
    if tax_group == TAX_GROUP_PROPERTY_TAX:
        return "Recorded property or real estate tax outlay (Schedule A SALT cap rules apply)."
    if tax_group == TAX_GROUP_STATE_LOCAL_TAX:
        if eff_cat_key == "taxes":
            return (
                "General non-retirement tax outlay — may include non-deductible federal income or "
                "FICA taxes alongside state/local taxes; verify deductible SALT portion before filing."
            )
        return "Recorded state or local tax outlay (Schedule A SALT cap rules apply)."
    return None


def _collect_retirement_distribution_rows(
    conn: sqlite3.Connection,
    ctx: HouseholdOwnerContext,
    *,
    account_ids: Sequence[int],
    window: ReportDateWindow,
) -> List[Dict[str, Any]]:
    if not account_ids:
        return []
    if window.start_date is not None and window.start_date > window.query_end_date:
        return []

    ph = ",".join("?" for _ in account_ids)
    where_parts = [
        f"t.account_id IN ({ph})",
        "COALESCE(t.reconcile_status, 'active') != ?",
        "SUBSTR(t.posted_date, 1, 10) <= ?",
        "(COALESCE(t.is_split, 0) = 1 OR UPPER(TRIM(COALESCE(t.category, ''))) IN ('RMD', 'QCD', 'ROTH_CONVERSION', 'SEPP_DISTRIBUTION'))",
    ]
    params: List[Any] = [*[int(a) for a in account_ids], RECONCILE_STATUS_SUPERSEDED, window.query_end_date]
    if window.start_date is not None:
        where_parts.append("SUBSTR(t.posted_date, 1, 10) >= ?")
        params.append(window.start_date)

    dist_rows = conn.execute(
        f"""
        SELECT t.id, t.account_id, SUBSTR(t.posted_date, 1, 10) AS posted_date,
               t.is_split, t.tx_type, t.amount, t.ticker, t.shares_delta,
               t.price_per_share, t.cost_basis_delta, t.fee, t.category,
               t.transfer_tx_id, a.account_type, a.owner,
               COALESCE(a.is_inherited, 0) AS is_inherited,
               COALESCE(a.is_employer_plan, 0) AS is_employer_plan
        FROM transactions t
        JOIN accounts a ON a.id = t.account_id
        WHERE {' AND '.join(where_parts)}
        ORDER BY SUBSTR(t.posted_date, 1, 10) ASC, t.id ASC
        """,
        params,
    ).fetchall()
    if not dist_rows:
        return []

    split_ids = [int(r["id"]) for r in dist_rows if int(r["is_split"] or 0) == 1]
    splits_map = load_splits_by_tx_ids(conn, split_ids, acct_names={})
    share_px_fn = build_ytd_share_unit_price_resolver(conn, dist_rows, window.query_end_date)

    rem_qcd_cap: Dict[Tuple[str, str], float] = {}
    buckets: Dict[Tuple[int, str], Dict[str, Any]] = {}

    def _add_dist(aid: int, subtype_key: str, cat_label: str, amt: float, note: str) -> None:
        if amt <= 0.005:
            return
        b_key = (aid, subtype_key)
        rec = buckets.get(b_key)
        if rec is None:
            rec = {
                "account_id": aid,
                "category_label": cat_label,
                "tx_count": 0,
                "amount": 0.0,
                "notes_set": [],
            }
            buckets[b_key] = rec
        rec["tx_count"] += 1
        rec["amount"] += amt
        if note and note not in rec["notes_set"]:
            rec["notes_set"].append(note)

    for r in dist_rows:
        aid = int(r["account_id"])
        acct_info = ctx.accounts_by_id.get(aid)
        if acct_info is None:
            continue
        acct_type = acct_info["account_type"]
        indiv_owner = acct_info["individual_owner"]
        is_inh = bool(acct_info["is_inherited"])
        is_emp = bool(acct_info["is_employer_plan"]) and not is_inh
        tx_yr = str(r["posted_date"])[:4]
        yr_int = int(tx_yr) if tx_yr.isdigit() else window.today_year

        if indiv_owner == ACCOUNT_OWNER_PERSON_2 and ctx.person_2_birth_year is not None:
            owner_age = max(18, min(120, yr_int - ctx.person_2_birth_year))
        elif indiv_owner == ACCOUNT_OWNER_PERSON_2:
            owner_age = ctx.person_2_age
        else:
            owner_age = max(18, min(120, yr_int - ctx.person_1_birth_year))

        summary = evaluate_retirement_distribution_row(
            r,
            splits_map.get(int(r["id"]), []),
            account_type=acct_type,
            is_inherited=is_inh,
            is_employer_plan=is_emp,
            owner_age=owner_age,
            share_unit_price_fn=share_px_fn,
        )

        if summary.rmd > 0.0:
            rmd_note = (
                "Beneficiary IRA RMD outflow (Form 1099-R)."
                if is_inh
                else "Traditional IRA / workplace plan RMD outflow (includes any tax-withholding split leg)."
            )
            _add_dist(aid, "rmd", "Required Minimum Distribution (RMD)", summary.rmd, rmd_note)

        if summary.raw_qcd > 0.0:
            cap_key = (tx_yr, indiv_owner)
            rem_cap = rem_qcd_cap.get(cap_key, float(LIMIT_QCD_PER_PERSON_2026))
            allowed_qcd = min(summary.eligible_qcd, rem_cap)
            rem_qcd_cap[cap_key] = max(0.0, rem_cap - allowed_qcd)
            over_cap_qcd = max(0.0, summary.eligible_qcd - allowed_qcd)

            if allowed_qcd > 0.0:
                _add_dist(
                    aid,
                    "qcd_eligible",
                    "Qualified Charitable Distribution (QCD)",
                    allowed_qcd,
                    (
                        f"Direct IRA charitable transfer within IRS ${LIMIT_QCD_PER_PERSON_2026:,.0f} "
                        "per-owner annual QCD limit (excluded from Schedule A)."
                    ),
                )

            if summary.ineligible_employer_qcd > 0.0:
                _add_dist(
                    aid,
                    "qcd_ineligible_employer",
                    "QCD Reclassified as Taxable (Workplace Plan)",
                    summary.ineligible_employer_qcd,
                    "Employer 401(k)/workplace plans cannot issue direct QCDs; treated as taxable distribution.",
                )
            if summary.under_age_qcd > 0.0:
                _add_dist(
                    aid,
                    "qcd_under_age",
                    "QCD Reclassified as Taxable (Under Age 70.5)",
                    summary.under_age_qcd,
                    f"Owner age ({owner_age}) is under IRS QCD eligibility age ({QCD_ELIGIBLE_AGE}); treated as taxable distribution.",
                )
            if over_cap_qcd > 0.0:
                _add_dist(
                    aid,
                    "qcd_over_cap",
                    "QCD Excess Over Annual Limit (Taxable)",
                    over_cap_qcd,
                    f"Exceeds IRS ${LIMIT_QCD_PER_PERSON_2026:,.0f} per-owner annual QCD limit; excess treated as taxable distribution.",
                )

        if summary.roth_conversion > 0.0:
            _add_dist(
                aid,
                "roth_conversion",
                "Roth Conversion",
                summary.roth_conversion,
                "Taxable conversion from Traditional IRA to Roth account (Form 1099-R / Form 8606).",
            )

        if summary.sepp_distribution > 0.0:
            _add_dist(
                aid,
                "sepp_distribution",
                "Rule 72(t) SEPP Distribution",
                summary.sepp_distribution,
                "Substantially Equal Periodic Payment distribution from Traditional IRA.",
            )

    rows_out: List[Dict[str, Any]] = []
    for (_, _), rec in buckets.items():
        aid = int(rec["account_id"])
        acct_info = ctx.accounts_by_id[aid]
        amt = round(float(rec["amount"]), 2)
        if amt <= 0.005:
            continue
        rows_out.append(
            {
                "tax_group": GROUP_RET_DISTS,
                "category_label": str(rec["category_label"]),
                "account_name": acct_info["display_name"],
                "account_type": format_account_type_label(acct_info["account_type"]),
                "owner": format_owner_display_label(acct_info["individual_owner"], ctx),
                "tx_count": int(rec["tx_count"]),
                "amount": amt,
                "notes": " ".join(rec["notes_set"]),
            }
        )
    rows_out.sort(key=lambda r: (-float(r["amount"]), str(r["category_label"]), str(r["account_name"])))
    return rows_out


def run_tax_deductions_and_contributions_report(
    filters: Optional[Mapping[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Executes the Tax Deductions, Yield & Retirement Activity report."""
    init_database(db_path=db_path)
    validated = validate_and_normalize_report_filters(TAX_DEDUCTIONS_REPORT, filters)

    owner_filter = str(validated.get("owner") or "all").strip().lower()
    if owner_filter not in VALID_OWNER_FILTER_VALUES:
        raise ValueError(f"Unsupported owner filter: {owner_filter!r}")
    rules_by_cat = load_category_rules_map(db_path=db_path)

    with get_db_connection(db_path=db_path, write=False) as conn:
        ctx = load_household_owner_context(conn)
        available_years, today_year = get_cashflow_available_years(conn=conn)
        window = resolve_report_date_window(
            validated,
            user_tz=ctx.user_timezone,
            default_period=str(today_year),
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
        contrib_xfers = fetch_retirement_contribution_transfers(
            conn, ctx, account_ids=selected_ids, window=window
        )
        dist_rows = _collect_retirement_distribution_rows(
            conn, ctx, account_ids=filtered_ids, window=window
        )

    # Accumulators keyed by (tax_group_label, account_id, cat_label, owner_key, note_str)
    outlay_accum: Dict[Tuple[str, int, str, str, str], Dict[str, Any]] = {}
    positive_accum: Dict[Tuple[str, int, str, str, str], Dict[str, Any]] = {}
    receipt_accum: Dict[Tuple[str, int, str, str, str], Dict[str, Any]] = {}

    def _record_outlay(
        group_name: str,
        aid: int,
        cat_label: str,
        owner_key: str,
        leg_amt: float,
        note: str,
    ) -> None:
        b_key = (group_name, aid, cat_label, owner_key, note)
        rec = outlay_accum.get(b_key)
        if rec is None:
            rec = {"out": 0.0, "cr": 0.0, "cnt": 0}
            outlay_accum[b_key] = rec
        if leg_amt < 0.0:
            rec["out"] += abs(leg_amt)
            rec["cnt"] += 1
        elif leg_amt > 0.0:
            rec["cr"] += leg_amt

    def _record_positive(
        group_name: str,
        aid: int,
        cat_label: str,
        owner_key: str,
        amt: float,
        note: str,
    ) -> None:
        if amt <= 0.005:
            return
        b_key = (group_name, aid, cat_label, owner_key, note)
        rec = positive_accum.get(b_key)
        if rec is None:
            rec = {"amt": 0.0, "cnt": 0}
            positive_accum[b_key] = rec
        rec["amt"] += amt
        rec["cnt"] += 1

    def _record_receipt(
        group_name: str,
        aid: int,
        cat_label: str,
        owner_key: str,
        leg_amt: float,
        note: str,
    ) -> None:
        b_key = (group_name, aid, cat_label, owner_key, note)
        rec = receipt_accum.get(b_key)
        if rec is None:
            rec = {"in": 0.0, "out": 0.0, "cnt": 0}
            receipt_accum[b_key] = rec
        if leg_amt > 0.0:
            rec["in"] += leg_amt
            rec["cnt"] += 1
        elif leg_amt < 0.0:
            rec["out"] += abs(leg_amt)

    for leg in legs:
        raw_norm = (
            normalize_spending_or_system_category(leg.raw_category, "")
            if leg.raw_category
            else ""
        )
        cat_key = leg.category_key
        lookup_cat = raw_norm or cat_key
        rule_entry = resolve_category_rule_entry(lookup_cat, rules_by_cat)
        cat_fg = str(rule_entry["flow_group"])
        cat_tg = str(rule_entry["tax_group"])
        cat_disp = format_report_category_label(
            lookup_cat,
            (rules_by_cat.get(lookup_cat) or {}).get("display_name") or str(rule_entry.get("display_name") or ""),
        )

        # External retirement & HSA contributions (cash_in + shares_in), separating Form 8606 non-deductible IRA basis
        if leg.external_retirement_contrib > 0.0:
            is_form_8606_direct = (
                cat_tg == TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA
                and leg.account_type == ACCOUNT_TYPE_TRADITIONAL
                and not leg.is_inherited
                and not leg.is_employer_plan
            )
            if is_form_8606_direct:
                _record_positive(
                    GROUP_FORM_8606_BASIS,
                    leg.account_id,
                    cat_disp,
                    leg.individual_owner,
                    leg.external_retirement_contrib,
                    "After-tax non-deductible Traditional IRA contribution — track per-spouse basis on IRS Form 8606.",
                )
            else:
                _record_positive(
                    GROUP_RET_CONTRIBS,
                    leg.account_id,
                    cat_disp,
                    leg.individual_owner,
                    leg.external_retirement_contrib,
                    "External payroll or in-kind contribution recorded directly in retirement/HSA register.",
                )

        # Taxable brokerage DRIP reinvested dividends (`reinvest_div`)
        if leg.tx_type == TX_TYPE_REINVEST_DIV and leg.account_type == ACCOUNT_TYPE_TAXABLE:
            drip_amt = (
                leg.cost_basis_delta
                if leg.cost_basis_delta > 0.0
                else (
                    abs(leg.leg_amount)
                    if abs(leg.leg_amount) > 0.0
                    else (abs(leg.shares_delta) * max(0.0, leg.price_per_share) + max(0.0, leg.fee))
                )
            )
            _record_positive(
                GROUP_TAXABLE_YIELD,
                leg.account_id,
                "Reinvested Dividends (DRIP)",
                leg.effective_owner,
                drip_amt,
                "Taxable reinvested dividend (Form 1099-DIV); internal IRA/Roth/HSA yield is excluded.",
            )
            continue

        if leg.tx_type not in (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT):
            continue

        # Taxable brokerage & bank cash dividends / interest (`flow_group == 'yield_income'`)
        if (
            leg.tx_type == TX_TYPE_CASH_IN
            and leg.leg_amount > 0.0
            and cat_fg == FLOW_GROUP_YIELD_INCOME
            and leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES
        ):
            note_yield = (
                "Taxable brokerage dividend/interest cash inflow (Form 1099-DIV / 1099-INT)."
                if leg.account_type == ACCOUNT_TYPE_TAXABLE
                else "Bank / cash interest inflow (Form 1099-INT)."
            )
            _record_positive(
                GROUP_TAXABLE_YIELD,
                leg.account_id,
                cat_disp,
                leg.effective_owner,
                leg.leg_amount,
                note_yield,
            )
            continue

        # Schedule C — Self-Employment & Business (gross receipts vs deductible business expenses)
        if cat_tg == TAX_GROUP_SCHED_C_BUSINESS and leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES:
            if cat_fg in INCOME_CATEGORY_FLOW_GROUPS:
                _record_receipt(
                    GROUP_SCHED_C_BUSINESS,
                    leg.account_id,
                    cat_disp,
                    leg.effective_owner,
                    leg.leg_amount,
                    "Schedule C self-employment / business gross receipts (reconcile against Forms 1099-NEC / 1099-K).",
                )
            elif cat_fg in SPENDING_CATEGORY_FLOW_GROUPS:
                _record_outlay(
                    GROUP_SCHED_C_BUSINESS,
                    leg.account_id,
                    cat_disp,
                    leg.effective_owner,
                    leg.leg_amount,
                    "Schedule C self-employment / business expense outlay (net of category refunds).",
                )
            continue

        # Schedule E — Rental Property & Royalties (gross rental receipts vs rental expenses)
        if cat_tg == TAX_GROUP_SCHED_E_RENTAL and leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES:
            if cat_fg in INCOME_CATEGORY_FLOW_GROUPS:
                _record_receipt(
                    GROUP_SCHED_E_RENTAL,
                    leg.account_id,
                    cat_disp,
                    leg.effective_owner,
                    leg.leg_amount,
                    "Schedule E rental property or royalty gross receipts.",
                )
            elif cat_fg in SPENDING_CATEGORY_FLOW_GROUPS:
                _record_outlay(
                    GROUP_SCHED_E_RENTAL,
                    leg.account_id,
                    cat_disp,
                    leg.effective_owner,
                    leg.leg_amount,
                    "Schedule E rental property expense outlay (net of category refunds).",
                )
            continue

        # Schedule A — Charitable Giving (strictly excluding IRA QCDs and sheltered accounts)
        if (
            cat_tg == TAX_GROUP_CHARITABLE
            and cat_key != "qcd"
            and raw_norm != "qcd"
            and leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES
        ):
            _record_outlay(
                GROUP_SCHED_A_CHARITY,
                leg.account_id,
                cat_disp,
                leg.effective_owner,
                leg.leg_amount,
                "Out-of-pocket charitable gift in non-retirement account (IRA QCDs reported separately).",
            )
            continue

        # Schedule A Medical & Healthcare vs HSA Form 8889 Medical Disbursements
        if cat_tg == TAX_GROUP_MEDICAL:
            if leg.account_type == ACCOUNT_TYPE_HSA:
                _record_outlay(
                    GROUP_HSA_MEDICAL_8889,
                    leg.account_id,
                    cat_disp,
                    leg.individual_owner,
                    leg.leg_amount,
                    "Tax-free HSA medical disbursement (Form 8889); excluded from Schedule A itemized medical deductions.",
                )
            elif leg.account_type not in (ACCOUNT_TYPE_TRADITIONAL, ACCOUNT_TYPE_ROTH):
                _record_outlay(
                    GROUP_SCHED_A_MEDICAL,
                    leg.account_id,
                    cat_disp,
                    leg.effective_owner,
                    leg.leg_amount,
                    "Out-of-pocket non-HSA medical outlay (Schedule A deduction subject to IRS AGI floor).",
                )
            continue

        # Federal Income & Estimated Taxes (Form 1040 / 1040-ES — strictly excluded from Schedule A SALT)
        if cat_tg == TAX_GROUP_FEDERAL_INCOME_TAX and leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES:
            _record_outlay(
                GROUP_FEDERAL_TAXES,
                leg.account_id,
                cat_disp,
                leg.effective_owner,
                leg.leg_amount,
                "Federal income, payroll, or Form 1040-ES estimated tax payment (non-deductible on Schedule A).",
            )
            continue

        # Schedule A — Property & State/Local Taxes (non-sheltered accounts)
        if leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES:
            tax_note = _schedule_a_tax_note_for_rule(cat_tg, lookup_cat)
            if tax_note is not None:
                _record_outlay(
                    GROUP_SCHED_A_TAXES,
                    leg.account_id,
                    cat_disp,
                    leg.effective_owner,
                    leg.leg_amount,
                    tax_note,
                )
                continue

        # Tax Credits, Education & Adjustments (Form 2441 / Form 8863 / 529 / Schedule 1)
        if (
            cat_tg in (
                TAX_GROUP_CHILDCARE_2441,
                TAX_GROUP_EDUCATION_8863_529,
                TAX_GROUP_ADJUSTMENTS_AND_CREDITS,
            )
            and leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES
        ):
            if cat_tg == TAX_GROUP_CHILDCARE_2441:
                cred_note = "Child or dependent care outlay — review IRS Form 2441 credit or dependent-care FSA eligibility."
            elif cat_tg == TAX_GROUP_EDUCATION_8863_529:
                cred_note = "Education or tuition outlay — review IRS Form 8863 credits or 529 qualified education rules."
            else:
                cred_note = "Above-the-line Schedule 1 adjustment or tax-credit candidate outlay (verify statutory limits)."
            _record_outlay(
                GROUP_CREDITS_AND_ADJUSTMENTS,
                leg.account_id,
                cat_disp,
                leg.effective_owner,
                leg.leg_amount,
                cred_note,
            )
            continue

        # Schedule A — Mortgage Interest
        is_deductible_mort_leg = (
            leg.account_type not in TAX_SHELTERED_ACCOUNT_TYPES
            and (
                cat_tg == TAX_GROUP_MORTGAGE_INTEREST
                or (
                    leg.account_type == ACCOUNT_TYPE_LOAN
                    and leg.is_deductible_mortgage
                    and is_debt_interest_leg(cat_key, leg.payee, leg.leg_memo)
                )
                or (
                    leg.has_sibling_deductible_mortgage_transfer
                    and is_debt_interest_leg(cat_key, leg.payee, leg.leg_memo)
                )
            )
        )
        if is_deductible_mort_leg:
            mort_lbl = (
                cat_disp
                if cat_tg == TAX_GROUP_MORTGAGE_INTEREST
                else f"{cat_disp} (Deductible Mortgage)"
            )
            _record_outlay(
                GROUP_SCHED_A_MORTGAGE,
                leg.account_id,
                mort_lbl,
                leg.effective_owner,
                leg.leg_amount,
                "Deductible home mortgage interest recorded in register (verify against Form 1098).",
            )

    # Cash -> non-inherited Traditional/Roth/HSA contribution transfers (including Form 8606 non-deductible IRA transfers)
    for xf in contrib_xfers:
        dest_owner = str(xf["individual_owner"])
        if owner_filter != "all" and dest_owner != owner_filter:
            continue
        xf_cat = str(xf.get("category_key") or "transfer")
        xf_tg = str(resolve_category_rule_entry(xf_cat, rules_by_cat)["tax_group"])
        is_form_8606_xfer = (
            xf_tg == TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA
            and str(xf["dest_account_type"]) == ACCOUNT_TYPE_TRADITIONAL
            and not bool(xf.get("dest_is_employer_plan"))
        )
        if is_form_8606_xfer:
            _record_positive(
                GROUP_FORM_8606_BASIS,
                int(xf["dest_account_id"]),
                "Non-Deductible IRA Transfer Contribution (Form 8606)",
                dest_owner,
                float(xf["amount"]),
                f"After-tax cash transfer from {xf['source_account_name']} into personal Traditional IRA — track per-spouse basis on IRS Form 8606.",
            )
        else:
            _record_positive(
                GROUP_RET_CONTRIBS,
                int(xf["dest_account_id"]),
                "Transfer Contribution from Cash Account",
                dest_owner,
                float(xf["amount"]),
                f"Cash transfer from {xf['source_account_name']} into non-inherited retirement/HSA account.",
            )

    rows_by_group: Dict[str, List[Dict[str, Any]]] = {g: [] for g in ORDERED_TAX_GROUPS}

    for (g_name, aid, cat_lbl, ow_key, note), rec in outlay_accum.items():
        net_amt = round(max(0.0, float(rec["out"]) - float(rec["cr"])), 2)
        if net_amt <= 0.005:
            continue
        acct_info = ctx.accounts_by_id[aid]
        rows_by_group[g_name].append(
            {
                "tax_group": g_name,
                "category_label": cat_lbl,
                "account_name": acct_info["display_name"],
                "account_type": format_account_type_label(acct_info["account_type"]),
                "owner": format_owner_display_label(ow_key, ctx),
                "tx_count": max(1, int(rec["cnt"])),
                "amount": net_amt,
                "notes": note,
            }
        )

    for (g_name, aid, cat_lbl, ow_key, note), rec in positive_accum.items():
        amt = round(float(rec["amt"]), 2)
        if amt <= 0.005:
            continue
        acct_info = ctx.accounts_by_id[aid]
        rows_by_group[g_name].append(
            {
                "tax_group": g_name,
                "category_label": cat_lbl,
                "account_name": acct_info["display_name"],
                "account_type": format_account_type_label(acct_info["account_type"]),
                "owner": format_owner_display_label(ow_key, ctx),
                "tx_count": max(1, int(rec["cnt"])),
                "amount": amt,
                "notes": note,
            }
        )

    for (g_name, aid, cat_lbl, ow_key, note), rec in receipt_accum.items():
        net_rcpt = round(max(0.0, float(rec["in"]) - float(rec["out"])), 2)
        if net_rcpt <= 0.005:
            continue
        acct_info = ctx.accounts_by_id[aid]
        rows_by_group[g_name].append(
            {
                "tax_group": g_name,
                "category_label": cat_lbl,
                "account_name": acct_info["display_name"],
                "account_type": format_account_type_label(acct_info["account_type"]),
                "owner": format_owner_display_label(ow_key, ctx),
                "tx_count": max(1, int(rec["cnt"])),
                "amount": net_rcpt,
                "notes": note,
            }
        )

    rows_by_group[GROUP_RET_DISTS].extend(dist_rows)

    output_rows: List[Dict[str, Any]] = []
    subtotals: List[Dict[str, Any]] = []
    for g_name in ORDERED_TAX_GROUPS:
        g_rows = rows_by_group[g_name]
        if not g_rows:
            continue
        g_rows.sort(
            key=lambda r: (-float(r["amount"]), str(r["category_label"]), str(r["account_name"]))
        )
        output_rows.extend(g_rows)
        subtotals.append(
            {
                "key": g_name,
                "label": g_name,
                "tx_count": sum(int(r["tx_count"]) for r in g_rows),
                "amount": round(sum(float(r["amount"]) for r in g_rows), 2),
            }
        )

    total_tx_cnt = sum(int(r["tx_count"]) for r in output_rows)
    total_amount = round(sum(float(r["amount"]) for r in output_rows), 2)
    sched_a_total = round(
        sum(float(r["amount"]) for r in output_rows if r["tax_group"] in SCHEDULE_A_GROUP_SET), 2
    )
    contrib_total = round(
        sum(float(r["amount"]) for r in rows_by_group[GROUP_RET_CONTRIBS])
        + sum(float(r["amount"]) for r in rows_by_group[GROUP_FORM_8606_BASIS]),
        2,
    )
    dist_total = round(
        sum(float(r["amount"]) for r in rows_by_group[GROUP_RET_DISTS]), 2
    )
    yield_total = round(
        sum(float(r["amount"]) for r in rows_by_group[GROUP_TAXABLE_YIELD]), 2
    )

    totals: Dict[str, Any] = {
        "label": "Grand Total",
        "transaction_count": total_tx_cnt,
        "tx_count": total_tx_cnt,
        "amount": total_amount,
    }

    summary_cards = [
        {
            "key": "schedule_a_candidates",
            "label": "Schedule A Candidate Outlays",
            "value": sched_a_total,
            "format": "currency",
            "subtext": "Charity + Non-HSA Medical + SALT + Mortgage Interest",
        },
        {
            "key": "retirement_hsa_contributions",
            "label": "Retirement & HSA Contributions",
            "value": contrib_total,
            "format": "currency",
            "subtext": "Payroll, in-kind, and cash-funded contributions",
        },
        {
            "key": "retirement_distributions",
            "label": "IRA Distributions, Conversions & QCDs",
            "value": dist_total,
            "format": "currency",
            "subtext": "RMDs, Roth conversions, Rule 72(t) SEPP, and QCDs",
        },
        {
            "key": "taxable_yield",
            "label": "Taxable Dividends & Interest",
            "value": yield_total,
            "format": "currency",
            "subtext": "Includes taxable DRIP; excludes IRA/Roth/HSA yield",
        },
    ]

    charts: List[Dict[str, Any]] = []
    if subtotals:
        spec = ReportChartSpec(
            chart_id="tax_prep_groups_chart",
            title="Recorded Activity by Tax Preparation Group",
            chart_type="bar",
            allowed_chart_types=("bar", "grouped_bar"),
            x_key="tax_group",
            y_format="currency",
            series=(
                ReportChartSeriesSpec(
                    key="amount",
                    label="Recorded Amount",
                    viz_group="cash_flow",
                    viz_token="taxable_yield",
                ),
            ),
            data_rows=tuple(
                {
                    "tax_group": str(st["label"]),
                    "amount": float(st["amount"]),
                }
                for st in subtotals
            ),
        )
        charts = [spec.to_dict()]

    warnings: List[Dict[str, Any]] = []
    if hidden_warning is not None:
        warnings.append(hidden_warning)

    return {
        "report_id": "tax_deductions_and_contributions",
        "columns": [c.to_dict() for c in TAX_DEDUCTIONS_REPORT.columns],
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
            "owner": owner_filter,
            "available_years": available_years,
        },
        "notice": TAX_PREP_NOTICE,
    }


TAX_DEDUCTIONS_REPORT = ReportDefinition(
    report_id="tax_deductions_and_contributions",
    title="Tax Deductions, Yield & Retirement Activity",
    subtitle="Annual Schedule A itemized outlays, HSA disbursements, retirement contributions/distributions, and taxable yield",
    category="Tax & Ledger",
    description=(
        "Organizes annual tax-preparation activity across Schedule A charitable, medical, SALT, "
        "and mortgage-interest outlays, Form 8889 HSA disbursements, retirement and HSA "
        "contributions, IRA distributions/Roth conversions/QCDs, and taxable dividends & interest."
    ),
    notice=TAX_PREP_NOTICE,
    filters=(
        ReportFilterSpec(
            key="calendar_year",
            label="Tax / Calendar Year",
            filter_type="calendar_year",
            default=None,
            options=(
                {"value": "ytd", "label": "Year to Date"},
                {"value": "last_12m", "label": "Last 12 Months"},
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
    ),
    columns=(
        ReportColumnSpec(key="tax_group", label="Tax Group", col_type="text", align="left"),
        ReportColumnSpec(
            key="category_label", label="Category / Activity", col_type="text", align="left"
        ),
        ReportColumnSpec(key="account_name", label="Account", col_type="text", align="left"),
        ReportColumnSpec(key="account_type", label="Account Type", col_type="text", align="left"),
        ReportColumnSpec(key="owner", label="Owner", col_type="text", align="left"),
        ReportColumnSpec(key="tx_count", label="Entries", col_type="number", align="right"),
        ReportColumnSpec(key="amount", label="Amount", col_type="currency", align="right"),
        ReportColumnSpec(key="notes", label="Tax Prep Notes", col_type="text", align="left"),
    ),
    default_display_mode="table",
    default_chart_type="bar",
    allowed_chart_types=("bar", "grouped_bar"),
    supports_csv=True,
    runner=run_tax_deductions_and_contributions_report,
)

REPORT = TAX_DEDUCTIONS_REPORT

__all__ = [
    "GROUP_CREDITS_AND_ADJUSTMENTS",
    "GROUP_FEDERAL_TAXES",
    "GROUP_FORM_8606_BASIS",
    "GROUP_HSA_MEDICAL_8889",
    "GROUP_RET_CONTRIBS",
    "GROUP_RET_DISTS",
    "GROUP_SCHED_A_CHARITY",
    "GROUP_SCHED_A_MEDICAL",
    "GROUP_SCHED_A_MORTGAGE",
    "GROUP_SCHED_A_TAXES",
    "GROUP_SCHED_C_BUSINESS",
    "GROUP_SCHED_E_RENTAL",
    "GROUP_TAXABLE_YIELD",
    "ORDERED_TAX_GROUPS",
    "REPORT",
    "TAX_DEDUCTIONS_REPORT",
    "TAX_PREP_NOTICE",
    "run_tax_deductions_and_contributions_report",
]
