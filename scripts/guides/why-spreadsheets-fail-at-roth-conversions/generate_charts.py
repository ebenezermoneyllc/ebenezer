#!/usr/bin/env python3
"""
Standalone Plotly chart generator for Ebenezer Money guide:
"Why Retirement Spreadsheets Fail at Multi-Year Roth Conversions"

Compares four retirement withdrawal and conversion approaches across ACA (60–64),
Medicare IRMAA 2-year lookback (63 -> 65+), and RMD (75+) milestones using:
1. `ebenezer.finance.naive_decumulation.simulate_naive_bridge_withdrawal`
   (Taxable-First Spreadsheet / $0 Early Conversions)
2. Uniform federal bracket sweep maximizing pre-tax ending portfolio balance (`T + R + C`) via
   `execute_annual_decumulation_step` (Single-Bracket Planner — Pre-Tax Balance Goal)
3. 1-year-at-a-time 22%-bracket fill evaluated via `execute_annual_decumulation_step`
   (1-Year-at-a-Time Spreadsheet — Fill 22% Bracket)
4. `ebenezer.finance.dp_backward_optimizer.run_tube_solve_withdrawal`
   (Full-Lifetime Backward Plan)
"""

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ebenezer.config import DEFAULT_INFLATION_RATE
from ebenezer.finance.decumulation_models import (
    AccountState,
    AnnualTrajectoryRow,
    RetirementSchedules,
    TaxPlanningProfile,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step,
    execute_depleted_year_step,
)
from ebenezer.finance.dp_backward_optimizer import (
    map_target_magi_to_planned_conversion,
    run_tube_solve_withdrawal,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.tax_engine import (
    AGE_65_ADD_ON,
    DEFAULT_TAX_YEAR,
    FEDERAL_INCOME_BRACKETS,
    FILING_STATUS_MARRIED_FILING_JOINTLY,
    IRMAA_TIERS,
    SENIOR_AGE,
    STANDARD_DEDUCTION,
    calculate_fpl,
    calculate_senior_bonus,
    roth_inheritance_value_factor,
    terminal_after_tax_value,
)
from scripts.guides._chart_helpers import (
    CONE_NAIVE_PLAN,
    CONE_OPTIMAL_PLAN,
    CONE_P10_LINE,
    CONE_P50_MEDIAN,
    FLOW_HEALTHCARE,
    FLOW_ROTH_CONVERSION,
    base_layout,
    parse_guide_cli_args,
)

SLUG = "why-spreadsheets-fail-at-roth-conversions"
GUIDE_DATA_DIR = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG


def _federal_bracket_ceiling_magi(taxable_limit: float, age: int, cal_year: int) -> float:
    """
    Computes the exact MFJ gross-income ceiling for a federal ordinary-income bracket limit
    (`taxable_limit`) at `age` and `cal_year`, including age-65+ standard deduction add-ons
    and any active statutory senior bonus deduction.
    """
    fs = FILING_STATUS_MARRIED_FILING_JOINTLY
    num_seniors = 2 if age >= SENIOR_AGE else 0
    std = float(STANDARD_DEDUCTION[fs]) + num_seniors * float(AGE_65_ADD_ON[fs])
    prelim_magi = std + float(taxable_limit)
    s_bonus = float(calculate_senior_bonus(prelim_magi, fs, num_seniors, tax_year=cal_year))
    return std + s_bonus + float(taxable_limit)


def _simulate_uniform_bracket_ceiling(
    ceiling_magi: float,
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    target_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    ss_benefit: float,
    ss_start_age: int,
    market_premium: float,
    inflation_rate: float,
    taxable_basis_pct: float = 75.0,
    taxable_bracket_limit: Optional[float] = None,
) -> List[AnnualTrajectoryRow]:
    """
    Simulates a pre-RMD rule that converts Traditional IRA up to one uniform
    gross-income ceiling (`ceiling_magi`, or exact age-aware federal bracket top when
    `taxable_bracket_limit` is provided) every year before age 75 using
    `execute_annual_decumulation_step` for exact Form 1040, state, ACA, and IRMAA accounting.
    """
    birth_year = DEFAULT_TAX_YEAR - retirement_age
    profile = TaxPlanningProfile(
        filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
        state="CO",
        household_size=2,
        spouse_age_diff=0,
        younger_spouse_trad_share=0.0,
        per_person_aca_premium=market_premium,
        avoid_medicaid=True,
        cash_percent_cash=0.5,
        state_tax_rate=0.0,
        inflation_rate=inflation_rate,
        birth_year=birth_year,
        spouse_birth_year=birth_year,
    )
    schedules = RetirementSchedules(
        base_spend=target_spend,
        ss_benefit=ss_benefit,
        ss_start_age=ss_start_age,
    )
    state = AccountState.from_balances(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        taxable_bal=cash_bal,
        taxable_basis_pct=taxable_basis_pct,
        is_mfj=True,
    )

    rows: List[AnnualTrajectoryRow] = []
    agi_history: Dict[int, float] = {}

    for age in range(retirement_age, final_age):
        cal_year = DEFAULT_TAX_YEAR + (age - retirement_age)
        lb_magi = agi_history.get(age - 2)

        if state.total_bal <= 1e-6 and rows and rows[-1].depleted:
            dep_in = schedules.build_year_inputs(
                year=cal_year,
                age=age,
                profile=profile,
                r_trad=real_return,
                r_roth=real_return,
                r_taxable=real_return,
                lookback_magi=lb_magi,
            )
            state, dep_row = execute_depleted_year_step(dep_in, profile)
            rows.append(dep_row)
            agi_history[age] = dep_row.agi
            continue

        base_in = schedules.build_year_inputs(
            year=cal_year,
            age=age,
            profile=profile,
            r_trad=real_return,
            r_roth=real_return,
            r_taxable=real_return,
            lookback_magi=lb_magi,
            planned_conversion=0.0,
        )
        base_state, base_row = execute_annual_decumulation_step(state, base_in, profile)
        year_ceiling_magi = (
            _federal_bracket_ceiling_magi(taxable_bracket_limit, age, cal_year)
            if taxable_bracket_limit is not None
            else ceiling_magi
        )
        if base_row.depleted or age >= 75 or year_ceiling_magi <= 0.0:
            rows.append(base_row)
            agi_history[age] = base_row.agi
            state = base_state
            continue

        planned_conv = map_target_magi_to_planned_conversion(
            year_ceiling_magi,
            state,
            base_in,
            profile,
            baseline_row=base_row,
            enforce_penalty_free_age=True,
        )
        if planned_conv > 1.0:
            conv_in = schedules.build_year_inputs(
                year=cal_year,
                age=age,
                profile=profile,
                r_trad=real_return,
                r_roth=real_return,
                r_taxable=real_return,
                lookback_magi=lb_magi,
                planned_conversion=planned_conv,
            )
            cand_state, cand_row = execute_annual_decumulation_step(state, conv_in, profile)
            if not cand_row.depleted:
                state, base_row = cand_state, cand_row
            else:
                state = base_state
        else:
            state = base_state

        rows.append(base_row)
        agi_history[age] = base_row.agi

    return rows


def _simulate_uniform_bracket_sweep_gross_estate(
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    target_spend: float,
    retirement_age: int,
    final_age: int,
    real_return: float,
    ss_benefit: float,
    ss_start_age: int,
    market_premium: float,
    inflation_rate: float,
    taxable_basis_pct: float = 75.0,
) -> Tuple[str, List[AnnualTrajectoryRow]]:
    """
    Simulates a uniform bracket-sweep planner with a gross nominal estate objective
    (`T_end + R_end + C_end`, assigning $0 of embedded heir tax to Traditional IRAs):
    sweeps `0%` and every finite federal ordinary bracket ceiling across ages 60–74
    and selects whichever single ceiling produces the highest gross ending balance.
    """
    candidates: List[Tuple[str, Optional[float]]] = [("0%", None)]
    for rate, lim in FEDERAL_INCOME_BRACKETS[FILING_STATUS_MARRIED_FILING_JOINTLY]:
        if math.isfinite(lim):
            candidates.append((f"{int(round(rate * 100))}%", float(lim)))

    best_gross = -1.0
    best_label = "0%"
    best_rows: List[AnnualTrajectoryRow] = []

    for label, taxable_lim in candidates:
        rows = _simulate_uniform_bracket_ceiling(
            ceiling_magi=0.0,
            trad_bal=trad_bal,
            roth_bal=roth_bal,
            cash_bal=cash_bal,
            target_spend=target_spend,
            retirement_age=retirement_age,
            final_age=final_age,
            real_return=real_return,
            ss_benefit=ss_benefit,
            ss_start_age=ss_start_age,
            market_premium=market_premium,
            inflation_rate=inflation_rate,
            taxable_basis_pct=taxable_basis_pct,
            taxable_bracket_limit=taxable_lim,
        )
        last = rows[-1]
        gross_end = float(last.trad_bal + last.roth_bal + last.taxable_bal)
        if gross_end > best_gross:
            best_gross = gross_end
            best_label = label
            best_rows = rows

    return best_label, best_rows


def compute_spreadsheet_comparison() -> Dict[str, Any]:
    """
    Runs Taxable-First ($0 Conv), Single-Bracket Planner (Pre-Tax Balance Goal),
    1-Year-at-a-Time 22%-Fill, and Full-Lifetime Backward Plan across Ages 60–95 on identical inputs.
    """
    trad_bal = 1_800_000.0
    roth_bal = 0.0
    cash_bal = 350_000.0
    target_spend = 105_000.0
    retirement_age = 60
    final_age = 95
    real_return = 0.05
    ss_benefit = 72_000.0
    ss_start_age = 67
    market_premium = 14_000.0
    inflation_rate = float(DEFAULT_INFLATION_RATE)
    taxable_basis_pct = 75.0

    common = {
        "trad_bal": trad_bal,
        "roth_bal": roth_bal,
        "cash_bal": cash_bal,
        "target_spend": target_spend,
        "retirement_age": retirement_age,
        "final_age": final_age,
        "real_return": real_return,
        "ss_benefit": ss_benefit,
        "ss_benefit_start_age": ss_start_age,
        "household_size": 2,
        "state": "CO",
        "state_tax_rate": 0.0,
        "filing_status": FILING_STATUS_MARRIED_FILING_JOINTLY,
        "market_premium": market_premium,
        "spouse_age_diff": 0,
        "cash_percent_cash": 0.5,
        "taxable_basis_pct": taxable_basis_pct,
        "inflation_rate": inflation_rate,
    }

    naive_rows = simulate_naive_bridge_withdrawal(avoid_medicaid=True, **common)

    bracket_22_taxable_limit = float(
        FEDERAL_INCOME_BRACKETS[FILING_STATUS_MARRIED_FILING_JOINTLY][2][1]
    )
    one_year_22_rows = _simulate_uniform_bracket_ceiling(
        ceiling_magi=0.0,
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=real_return,
        ss_benefit=ss_benefit,
        ss_start_age=ss_start_age,
        market_premium=market_premium,
        inflation_rate=inflation_rate,
        taxable_basis_pct=taxable_basis_pct,
        taxable_bracket_limit=bracket_22_taxable_limit,
    )
    sweep_bracket_label, sweep_rows = _simulate_uniform_bracket_sweep_gross_estate(
        trad_bal=trad_bal,
        roth_bal=roth_bal,
        cash_bal=cash_bal,
        target_spend=target_spend,
        retirement_age=retirement_age,
        final_age=final_age,
        real_return=real_return,
        ss_benefit=ss_benefit,
        ss_start_age=ss_start_age,
        market_premium=market_premium,
        inflation_rate=inflation_rate,
        taxable_basis_pct=taxable_basis_pct,
    )
    dp_rows = run_tube_solve_withdrawal(
        avoid_medicaid_for_non_seniors=True,
        do_conversions=True,
        silent=True,
        **common,
    )

    legacy_rate = 0.24
    heir_factor = float(roth_inheritance_value_factor(real_return, legacy_rate, years=10))

    def _after_tax_end(rows: List[AnnualTrajectoryRow]) -> float:
        last = rows[-1]
        return round(
            float(
                terminal_after_tax_value(
                    last.trad_bal,
                    last.roth_bal,
                    last.taxable_bal,
                    legacy_rate,
                    heir_factor,
                )
            ),
            2,
        )

    return {
        "naive": naive_rows,
        "sweep": sweep_rows,
        "sweep_bracket_label": sweep_bracket_label,
        "one_year_22": one_year_22_rows,
        "dp": dp_rows,
        "after_tax_naive": _after_tax_end(naive_rows),
        "after_tax_sweep": _after_tax_end(sweep_rows),
        "after_tax_one_year_22": _after_tax_end(one_year_22_rows),
        "after_tax_dp": _after_tax_end(dp_rows),
        "legacy_rate": legacy_rate,
        "heir_factor": heir_factor,
        "fpl_400": float(calculate_fpl(2, "CO") * 4.0),
        "irmaa_tier1": float(IRMAA_TIERS[FILING_STATUS_MARRIED_FILING_JOINTLY][0]),
    }


def build_charts(end_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Builds 3 interactive Plotly chart specifications comparing the four conversion methods."""
    _ = end_date
    data = compute_spreadsheet_comparison()
    naive = data["naive"]
    sweep = data["sweep"]
    sweep_label = data["sweep_bracket_label"]
    one_year_22 = data["one_year_22"]
    dp = data["dp"]
    ages = [r.age for r in dp]
    pre65_ages = [a for a in ages if a < SENIOR_AGE]

    # Chart 1: MAGI Trajectory Across ACA (60–64), IRMAA Lookback (63+), and RMD (75+) Cliffs
    fpl_400_line = [data["fpl_400"]] * len(pre65_ages)
    irmaa_t1_line = [data["irmaa_tier1"]] * len(ages)

    chart_magi = {
        "title": "Annual MAGI Trajectory Across ACA, Medicare IRMAA, and RMD Milestones",
        "subtitle": (
            f"$1.80M Traditional + $350k Taxable retiring at age 60 in Colorado ($105k/yr spend, $72k SS at 67) "
            f"against 400% FPL (${data['fpl_400']:,.0f}) and IRMAA Tier 1 (${data['irmaa_tier1']:,.0f})"
        ),
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Taxable-First Spreadsheet ($0 Early Conversions)",
                "x": ages,
                "y": [round(float(r.magi), 2) for r in naive],
                "line": {"color": CONE_NAIVE_PLAN, "width": 2.4},
                "hovertemplate": "Age %{x}: $%{y:,.0f} MAGI<extra>Taxable-First ($0 Conv)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Single-Bracket Planner (Pre-Tax Balance Goal)",
                "x": ages,
                "y": [round(float(r.magi), 2) for r in sweep],
                "line": {"color": CONE_P50_MEDIAN, "width": 2.4, "dash": "dashdot"},
                "hovertemplate": f"Age %{{x}}: $%{{y:,.0f}} MAGI<extra>Single-Bracket ({sweep_label})</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "1-Year-at-a-Time Spreadsheet (Fill 22% Bracket)",
                "x": ages,
                "y": [round(float(r.magi), 2) for r in one_year_22],
                "line": {"color": CONE_P10_LINE, "width": 2.2, "dash": "dash"},
                "hovertemplate": "Age %{x}: $%{y:,.0f} MAGI<extra>1-Year 22% Fill</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Full-Lifetime Backward Plan",
                "x": ages,
                "y": [round(float(r.magi), 2) for r in dp],
                "line": {"color": CONE_OPTIMAL_PLAN, "width": 2.8},
                "hovertemplate": "Age %{x}: $%{y:,.0f} MAGI<extra>Full-Lifetime Backward</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"IRMAA Tier 1 Cliff (${data['irmaa_tier1']:,.0f} MFJ)",
                "x": ages,
                "y": irmaa_t1_line,
                "line": {"color": FLOW_ROTH_CONVERSION, "width": 1.5, "dash": "dot"},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>IRMAA Tier 1</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"ACA 400% FPL Cliff (${data['fpl_400']:,.0f} Pre-65)",
                "x": pre65_ages,
                "y": fpl_400_line,
                "line": {"color": FLOW_HEALTHCARE, "width": 1.8, "dash": "dot"},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>400% FPL Cliff</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Retiree Age", "dtick": 5},
            yaxis={"title": "Annual MAGI ($)", "tickprefix": "$", "tickformat": ",.0f"},
        ),
    }

    # Chart 2: Cumulative Federal + State Tax and Net Healthcare Outlays Over Retirement
    def _cum_outlays(rows: List[AnnualTrajectoryRow]) -> List[float]:
        running = 0.0
        out: List[float] = []
        for r in rows:
            running += float(r.total_friction)
            out.append(round(running, 2))
        return out

    chart_outlays = {
        "title": "Cumulative Federal + State Tax and Net Healthcare Outlays (Ages 60–95)",
        "subtitle": "1-year-at-a-time 22% fills forfeit pre-65 ACA credits; $0 conversions and pre-tax balance plans pay steep age-75+ RMD and IRMAA bills",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Taxable-First Spreadsheet ($0 Early Conversions)",
                "x": ages,
                "y": _cum_outlays(naive),
                "line": {"color": CONE_NAIVE_PLAN, "width": 2.4},
                "hovertemplate": "Age %{x}: $%{y:,.0f} cumulative<extra>Taxable-First ($0 Conv)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Single-Bracket Planner (Pre-Tax Balance Goal)",
                "x": ages,
                "y": _cum_outlays(sweep),
                "line": {"color": CONE_P50_MEDIAN, "width": 2.4, "dash": "dashdot"},
                "hovertemplate": f"Age %{{x}}: $%{{y:,.0f}} cumulative<extra>Single-Bracket ({sweep_label})</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "1-Year-at-a-Time Spreadsheet (Fill 22% Bracket)",
                "x": ages,
                "y": _cum_outlays(one_year_22),
                "line": {"color": CONE_P10_LINE, "width": 2.2, "dash": "dash"},
                "hovertemplate": "Age %{x}: $%{y:,.0f} cumulative<extra>1-Year 22% Fill</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Full-Lifetime Backward Plan",
                "x": ages,
                "y": _cum_outlays(dp),
                "line": {"color": CONE_OPTIMAL_PLAN, "width": 2.8},
                "hovertemplate": "Age %{x}: $%{y:,.0f} cumulative<extra>Full-Lifetime Backward</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Retiree Age", "dtick": 5},
            yaxis={"title": "Cumulative Tax + Healthcare Paid ($)", "tickprefix": "$", "tickformat": ",.0f"},
        ),
    }

    # Chart 3: After-Tax Liquidated Portfolio Value Trajectory (Ages 60–95, Log Scale)
    legacy_rate = float(data["legacy_rate"])
    heir_factor = float(data["heir_factor"])

    def _after_tax_curve(rows: List[AnnualTrajectoryRow]) -> List[float]:
        return [
            round(
                float(
                    terminal_after_tax_value(
                        r.trad_bal,
                        r.roth_bal,
                        r.taxable_bal,
                        legacy_rate,
                        heir_factor,
                    )
                ),
                2,
            )
            for r in rows
        ]

    chart_wealth = {
        "title": "After-Tax Portfolio Value Trajectory Through Age 95",
        "subtitle": "Valuing remaining Traditional balances net of progressive 10-year SECURE 2.0 heir tax (24% base) and Roth with 10-year tax-free compounding (log scale)",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Taxable-First Spreadsheet ($0 Early Conversions)",
                "x": ages,
                "y": _after_tax_curve(naive),
                "line": {"color": CONE_NAIVE_PLAN, "width": 2.3, "dash": "dot"},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>Taxable-First ($0 Conv)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Single-Bracket Planner (Pre-Tax Balance Goal)",
                "x": ages,
                "y": _after_tax_curve(sweep),
                "line": {"color": CONE_P50_MEDIAN, "width": 2.4, "dash": "dashdot"},
                "hovertemplate": f"Age %{{x}}: $%{{y:,.0f}}<extra>Single-Bracket ({sweep_label})</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "1-Year-at-a-Time Spreadsheet (Fill 22% Bracket)",
                "x": ages,
                "y": _after_tax_curve(one_year_22),
                "line": {"color": CONE_P10_LINE, "width": 2.2, "dash": "dash"},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>1-Year 22% Fill</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Full-Lifetime Backward Plan",
                "x": ages,
                "y": _after_tax_curve(dp),
                "line": {"color": CONE_OPTIMAL_PLAN, "width": 2.8},
                "hovertemplate": "Age %{x}: $%{y:,.0f}<extra>Full-Lifetime Backward</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Retiree Age", "dtick": 5},
            yaxis={"title": "Net After-Tax Estate Value ($)", "tickprefix": "$", "type": "log"},
        ),
    }

    return {
        "magi_across_aca_irmaa_rmd_cliffs": chart_magi,
        "cumulative_tax_and_healthcare_outlays": chart_outlays,
        "after_tax_wealth_trajectories": chart_wealth,
    }


def main() -> None:
    end_date = parse_guide_cli_args(
        "Generate charts for Why Retirement Spreadsheets Fail at Multi-Year Roth Conversions."
    )
    charts = build_charts(end_date=end_date)
    GUIDE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GUIDE_DATA_DIR / "charts.json"
    out_path.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(charts)} charts to {out_path}")


if __name__ == "__main__":
    main()
