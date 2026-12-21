#!/usr/bin/env python3
"""
Standalone Plotly chart generator for Ebenezer Money guide:
"Roth vs. Traditional IRA (Part 1): Why Marginal vs. Effective Tax Rates Matter"
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_FILING_JOINTLY,
    FILING_STATUS_SINGLE,
    SOCIAL_SECURITY_WAGE_BASE,
    STANDARD_DEDUCTION,
    adjust_ss_benefit_for_claim_age,
    calculate_aime,
    calculate_federal_tax,
    calculate_pia_from_aime,
    get_marginal_tax_rate,
)
from scripts.guides._chart_helpers import (
    BUCKET_ROTH,
    BUCKET_TAXABLE,
    BUCKET_TRADITIONAL,
    FLOW_SOCIAL_SECURITY,
    FLOW_TAXES,
    base_layout,
    parse_guide_cli_args,
)

SLUG = "roth-vs-traditional-ira-part-1-marginal-vs-effective-tax"
GUIDE_DATA_DIR = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG


def _career_fra_ss_annual(career_income: float) -> float:
    """Computes annual FRA (age 67) Social Security benefit for a 35-year career at `career_income`."""
    capped_wage = min(float(career_income), SOCIAL_SECURITY_WAGE_BASE)
    aime = calculate_aime([capped_wage] * 35)
    pia = calculate_pia_from_aime(aime)
    return float(adjust_ss_benefit_for_claim_age(pia, claim_age=67) * 12.0)


def _effective_rate_pct(gross_ordinary: float, filing_status: str, ss_benefit: float = 0.0) -> float:
    if gross_ordinary <= 0.0 and ss_benefit <= 0.0:
        return 0.0
    fed_tax, _ = calculate_federal_tax(
        ordinary_income=gross_ordinary,
        ss_benefit=ss_benefit,
        filing_status=filing_status,
    )
    if ss_benefit > 0.0:
        base_tax_ss_only, _ = calculate_federal_tax(
            ordinary_income=0.0,
            ss_benefit=ss_benefit,
            filing_status=filing_status,
        )
        incremental_tax = max(0.0, fed_tax - base_tax_ss_only)
        return round((incremental_tax / gross_ordinary) * 100.0, 2) if gross_ordinary > 0.0 else 0.0
    return round((fed_tax / gross_ordinary) * 100.0, 2)


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds interactive Plotly chart specifications for Guide 1."""
    _ = end_date
    incomes: List[int] = list(range(0, 502_500, 2_500))

    single_marg: List[float] = []
    single_eff: List[float] = []
    mfj_marg: List[float] = []
    mfj_eff: List[float] = []

    for inc in incomes:
        inc_f = float(inc)
        s_m = round(get_marginal_tax_rate(inc_f, FILING_STATUS_SINGLE) * 100.0, 2) if inc > 0 else 0.0
        m_m = (
            round(get_marginal_tax_rate(inc_f, FILING_STATUS_MARRIED_FILING_JOINTLY) * 100.0, 2)
            if inc > 0
            else 0.0
        )
        s_std = STANDARD_DEDUCTION[FILING_STATUS_SINGLE]
        m_std = STANDARD_DEDUCTION[FILING_STATUS_MARRIED_FILING_JOINTLY]
        if inc_f <= s_std:
            s_m = 0.0
        if inc_f <= m_std:
            m_m = 0.0
        single_marg.append(s_m)
        single_eff.append(_effective_rate_pct(inc_f, FILING_STATUS_SINGLE))
        mfj_marg.append(m_m)
        mfj_eff.append(_effective_rate_pct(inc_f, FILING_STATUS_MARRIED_FILING_JOINTLY))

    std_single = int(STANDARD_DEDUCTION[FILING_STATUS_SINGLE])
    std_mfj = int(STANDARD_DEDUCTION[FILING_STATUS_MARRIED_FILING_JOINTLY])

    chart_rates = {
        "title": "2026 Federal Marginal vs. Effective Tax Rates by Gross Income",
        "subtitle": (
            f"Single (${std_single:,} standard deduction) and Married Filing Jointly "
            f"(${std_mfj:,} standard deduction) ordinary income brackets"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Single — Marginal Rate",
                "x": incomes,
                "y": single_marg,
                "line": {"color": FLOW_TAXES, "width": 2, "dash": "dash", "shape": "hv"},
                "hovertemplate": "$%{x:,.0f}: %{y:.1f}%<extra>Single Marginal</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Single — Effective Rate",
                "x": incomes,
                "y": single_eff,
                "line": {"color": BUCKET_TAXABLE, "width": 2.8},
                "hovertemplate": "$%{x:,.0f}: %{y:.1f}%<extra>Single Effective</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Married Joint — Marginal Rate",
                "x": incomes,
                "y": mfj_marg,
                "line": {"color": BUCKET_TRADITIONAL, "width": 2, "dash": "dash", "shape": "hv"},
                "hovertemplate": "$%{x:,.0f}: %{y:.1f}%<extra>Married Marginal</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Married Joint — Effective Rate",
                "x": incomes,
                "y": mfj_eff,
                "line": {"color": BUCKET_ROTH, "width": 2.8},
                "hovertemplate": "$%{x:,.0f}: %{y:.1f}%<extra>Married Effective</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Gross Ordinary Income ($)", "tickprefix": "$", "tickformat": ",.0f"},
            yaxis={"title": "Federal Tax Rate (%)", "ticksuffix": "%", "range": [0, 38]},
        ),
    }

    # Chart 2: Spendable Dollars Kept per $100 of Pre-Tax Savings When Replacing 100% of Career Income
    tier_incomes = [60_000, 85_000, 115_000, 150_000, 200_000, 275_000]
    tier_labels = [f"${inc // 1000}k" for inc in tier_incomes]
    roth_keep_pct: List[float] = []
    trad_keep_pct: List[float] = []
    trad_with_ss_keep_pct: List[float] = []

    for inc in tier_incomes:
        inc_f = float(inc)
        m_rate = get_marginal_tax_rate(inc_f, FILING_STATUS_SINGLE) * 100.0 if inc_f > std_single else 0.0
        e_rate = _effective_rate_pct(inc_f, FILING_STATUS_SINGLE, ss_benefit=0.0)
        ss_career = _career_fra_ss_annual(inc_f)
        ira_gap_draw = max(0.0, inc_f - ss_career)
        # Intentional simplification (<1% impact): evaluates permanent base $16,100 Single standard deduction
        # (num_seniors=0) to isolate progressive brackets + IRC §86 Social Security phase-in without temporary
        # 2025-2028 Senior Bonus; permanent §63(f) $2,050 age-65 add-on shifts $115k spendable cash by +0.78%.
        e_rate_ss = _effective_rate_pct(ira_gap_draw, FILING_STATUS_SINGLE, ss_benefit=ss_career)
        roth_keep_pct.append(round(100.0 - m_rate, 2))
        trad_keep_pct.append(round(100.0 - e_rate, 2))
        trad_with_ss_keep_pct.append(round(100.0 - e_rate_ss, 2))

    chart_spendable = {
        "title": "Spendable Dollars Kept per $100 of Pre-Tax Savings (Single Filer)",
        "subtitle": (
            "Replacing 100% of career income in retirement: Roth (taxed at career marginal rate) "
            "vs. Traditional IRA (early retirement $0 SS vs. age 67+ with career FRA Social Security)"
        ),
        "data": [
            {
                "type": "bar",
                "name": "Roth IRA (Taxed at Career Marginal Rate)",
                "x": tier_labels,
                "y": roth_keep_pct,
                "marker": {"color": BUCKET_ROTH},
                "hovertemplate": "%{x} income: $%{y:.1f} kept per $100<extra>Roth IRA</extra>",
            },
            {
                "type": "bar",
                "name": "Traditional IRA (Early Retirement, $0 SS)",
                "x": tier_labels,
                "y": trad_keep_pct,
                "marker": {"color": BUCKET_TRADITIONAL},
                "hovertemplate": "%{x} target: $%{y:.1f} kept per $100<extra>Traditional Only</extra>",
            },
            {
                "type": "bar",
                "name": "Traditional IRA (Age 67+ With FRA Social Security)",
                "x": tier_labels,
                "y": trad_with_ss_keep_pct,
                "marker": {"color": FLOW_SOCIAL_SECURITY},
                "hovertemplate": "%{x} target: $%{y:.1f} kept per $100<extra>Traditional + FRA SS</extra>",
            },
        ],
        "layout": {
            **base_layout(
                xaxis={"title": "Career & Target Retirement Gross Income (Single Filer)"},
                yaxis={"title": "After-Tax Spendable Dollars per $100 ($)", "tickprefix": "$", "range": [55, 100]},
            ),
            "barmode": "group",
        },
    }

    # Chart 3: 30-Year Log-Scale Compounding ($115,000 Single Earner, Equal Out-of-Pocket Effort)
    career_inc = 115_000.0
    career_marg = get_marginal_tax_rate(career_inc, FILING_STATUS_SINGLE)  # 0.22
    annual_pretax_save = 10_000.0
    annual_roth_save = annual_pretax_save * (1.0 - career_marg)  # $7,800
    real_return = 0.07
    swr = 0.05

    years = list(range(0, 31))
    trad_pretax_curve: List[float] = []
    trad_aftertax_curve: List[float] = []
    roth_curve: List[float] = []

    trad_bal = 25_000.0
    roth_bal = round(25_000.0 * (1.0 - career_marg), 2)

    for yr in years:
        if yr > 0:
            trad_bal = trad_bal * (1.0 + real_return) + annual_pretax_save
            roth_bal = roth_bal * (1.0 + real_return) + annual_roth_save
        annual_draw = trad_bal * swr
        eff_pct = _effective_rate_pct(annual_draw, FILING_STATUS_SINGLE)
        net_trad_val = trad_bal * (1.0 - eff_pct / 100.0)
        trad_pretax_curve.append(round(trad_bal, 2))
        trad_aftertax_curve.append(round(net_trad_val, 2))
        roth_curve.append(round(roth_bal, 2))

    chart_compounding = {
        "title": "30-Year Real Wealth Growth on Equal Take-Home Pay Effort ($115,000 Earner)",
        "subtitle": (
            f"Investing $10,000/yr pre-tax into Traditional vs. ${annual_roth_save:,.0f}/yr after "
            f"{career_marg * 100:.0f}% marginal tax into Roth at 7.0% real return (log scale)"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Traditional IRA — Pre-Tax Balance",
                "x": years,
                "y": trad_pretax_curve,
                "line": {"color": BUCKET_TRADITIONAL, "width": 2.4},
                "hovertemplate": "Year %{x}: $%{y:,.0f}<extra>Traditional Pre-Tax</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Traditional IRA — Net Spendable Value (5% Draw Effective Tax)",
                "x": years,
                "y": trad_aftertax_curve,
                "line": {"color": FLOW_SOCIAL_SECURITY, "width": 2.8},
                "hovertemplate": "Year %{x}: $%{y:,.0f}<extra>Traditional After-Tax</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Roth IRA — Tax-Free Balance",
                "x": years,
                "y": roth_curve,
                "line": {"color": BUCKET_ROTH, "width": 2.4, "dash": "dash"},
                "hovertemplate": "Year %{x}: $%{y:,.0f}<extra>Roth Tax-Free</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Years Invested", "dtick": 5},
            yaxis={"title": "Real Portfolio Value ($)", "tickprefix": "$", "type": "log"},
        ),
    }

    return {
        "marginal_vs_effective_rates": chart_rates,
        "spendable_retirement_income_comparison": chart_spendable,
        "equal_effort_30yr_compounding": chart_compounding,
    }


def main() -> None:
    end_date = parse_guide_cli_args("Generate charts for Roth vs. Traditional IRA (Part 1).")
    charts = build_charts(end_date=end_date)
    GUIDE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GUIDE_DATA_DIR / "charts.json"
    out_path.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(charts)} charts to {out_path}")


if __name__ == "__main__":
    main()
