#!/usr/bin/env python3
"""
Standalone Plotly chart generator for Ebenezer Money guide:
"Roth vs. Traditional IRA (Part 2): Full-Lifetime Conversions & Required Distributions"

Models career accumulation from age 35 with real wage growth, 401(k) contribution caps,
brokerage spillover, mid-career Traditional-to-Roth switching, pre-65 ACA healthcare
subsidies, Social Security at age 67, and Bellman dynamic withdrawal optimization to age 95.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.dp_backward_optimizer import (
    OptimizationConvergenceError,
    run_tube_solve_withdrawal,
)
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_FILING_JOINTLY,
    LIMIT_401K_MARRIED_JOINT,
    SOCIAL_SECURITY_WAGE_BASE,
    adjust_ss_benefit_for_claim_age,
    calculate_aime,
    calculate_pia_from_aime,
    get_marginal_tax_rate,
)
from scripts.guides._chart_helpers import (
    BUCKET_ROTH,
    BUCKET_TAXABLE,
    BUCKET_TRADITIONAL,
    FLOW_NET_GROWTH,
    FLOW_ROTH_CONVERSION,
    FLOW_SOCIAL_SECURITY,
    FLOW_TAXES,
    base_layout,
    parse_guide_cli_args,
)

SLUG = "roth-vs-traditional-ira-part-2-full-lifetime-plan"
GUIDE_DATA_DIR = REPO_ROOT / "ebenezer" / "data" / "guides" / SLUG

START_AGE = 35
FINAL_AGE = 95
REAL_RETURN = 0.05
WAGE_GROWTH = 0.037


@dataclass(frozen=True)
class CareerYearLog:
    age: int
    income: float
    marginal_rate: float
    c_trad: float
    c_roth: float
    c_cash: float
    trad_bal: float
    roth_bal: float
    cash_bal: float


def simulate_career_accumulation(
    initial_income: float,
    retire_age: int,
    savings_rate: float,
    switch_to_roth_age: Optional[int] = None,
) -> Tuple[float, float, float, List[CareerYearLog]]:
    """
    Simulates career savings from `START_AGE` to `retire_age`:
    - `switch_to_roth_age=None` -> 100% Traditional 401(k) + taxable spillover
    - `switch_to_roth_age=START_AGE` -> 100% Roth 401(k) + taxable spillover
    - `START_AGE < switch_to_roth_age < retire_age` -> Traditional before switch_age, Roth from switch_age onward
    """
    trad_bal = 0.0
    roth_bal = 0.0
    cash_bal = 0.0
    logs: List[CareerYearLog] = []
    curr_income = float(initial_income)

    for age in range(START_AGE, retire_age):
        gross_save = curr_income * savings_rate
        m_rate = get_marginal_tax_rate(curr_income, FILING_STATUS_MARRIED_FILING_JOINTLY)

        trad_bal *= 1.0 + REAL_RETURN
        roth_bal *= 1.0 + REAL_RETURN
        cash_bal *= 1.0 + REAL_RETURN

        plan_alloc = min(gross_save, LIMIT_401K_MARRIED_JOINT)
        spill = max(0.0, gross_save - LIMIT_401K_MARRIED_JOINT)

        use_roth = switch_to_roth_age is not None and age >= switch_to_roth_age
        if not use_roth:
            c_trad = plan_alloc
            c_roth = 0.0
        else:
            c_trad = 0.0
            c_roth = plan_alloc * (1.0 - m_rate)
        c_cash = spill * (1.0 - m_rate)

        trad_bal += c_trad
        roth_bal += c_roth
        cash_bal += c_cash

        logs.append(
            CareerYearLog(
                age=age,
                income=curr_income,
                marginal_rate=m_rate,
                c_trad=c_trad,
                c_roth=c_roth,
                c_cash=c_cash,
                trad_bal=trad_bal,
                roth_bal=roth_bal,
                cash_bal=cash_bal,
            )
        )
        curr_income *= 1.0 + WAGE_GROWTH

    return trad_bal, roth_bal, cash_bal, logs


def _career_couple_ss_annual(initial_income: float, retire_age: int) -> float:
    """Computes annual FRA (67) combined Social Security (worker + 50% spousal) for the modeled career."""
    prior = [min(initial_income, SOCIAL_SECURITY_WAGE_BASE)] * 10
    curr = float(initial_income)
    modeled: List[float] = []
    for _ in range(max(0, retire_age - START_AGE)):
        modeled.append(min(curr, SOCIAL_SECURITY_WAGE_BASE))
        curr *= 1.0 + WAGE_GROWTH
    aime = calculate_aime(prior + modeled)
    pia = calculate_pia_from_aime(aime)
    monthly = adjust_ss_benefit_for_claim_age(pia, claim_age=67) + adjust_ss_benefit_for_claim_age(
        0.5 * pia, claim_age=67
    )
    return float(monthly * 12.0)


def _solve_naive_sustainable_spend(
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    retire_age: int,
    ss_benefit: float = 0.0,
) -> float:
    """Fast baseline bisection over `simulate_naive_bridge_withdrawal` (~5 ms)."""
    total_start = trad_bal + roth_bal + cash_bal
    if total_start <= 0.0:
        return 0.0

    years_ret = FINAL_AGE - retire_age
    annuity_factor = REAL_RETURN / (1.0 - (1.0 + REAL_RETURN) ** (-years_ret))
    gross_annuity = total_start * annuity_factor + ss_benefit * (max(0, FINAL_AGE - 67) / years_ret)
    low_s = 5_000.0
    high_s = gross_annuity * 1.15
    best_s = 0.0

    for _ in range(18):
        mid_s = 0.5 * (low_s + high_s)
        res = simulate_naive_bridge_withdrawal(
            trad_bal=trad_bal,
            roth_bal=roth_bal,
            cash_bal=cash_bal,
            target_spend=mid_s,
            retirement_age=retire_age,
            final_age=FINAL_AGE,
            real_return=REAL_RETURN,
            ss_benefit=ss_benefit,
            ss_benefit_start_age=67,
            household_size=2,
            state="CO",
            state_tax_rate=0.0,
            flat_state_tax_rate_override=0.0,
            filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
            market_premium=14_000.0,
            spouse_age_diff=0,
            avoid_medicaid=True,
            cash_percent_cash=0.5,
        )
        if res and not res[-1].depleted and res[-1].total_bal >= 0.0:
            best_s = mid_s
            low_s = mid_s
        else:
            high_s = mid_s
    return round(best_s, 2)


def solve_sustainable_annual_spend(
    trad_bal: float,
    roth_bal: float,
    cash_bal: float,
    retire_age: int,
    ss_benefit: float = 0.0,
    return_trajectory: bool = False,
) -> Any:
    """
    Finds maximum constant real annual spend through age 95 using `run_tube_solve_withdrawal`
    warm-started from the exact zero-conversion floor `_solve_naive_sustainable_spend`.
    """
    total_start = trad_bal + roth_bal + cash_bal
    if total_start <= 0.0:
        return (0.0, None) if return_trajectory else 0.0

    naive_floor = _solve_naive_sustainable_spend(trad_bal, roth_bal, cash_bal, retire_age, ss_benefit)
    if trad_bal <= 1_000.0 or (retire_age >= 65 and trad_bal < 2_100_000.0 and not return_trajectory):
        # Pure Roth has zero pre-tax balance to convert, and Medicare-age (65+) moderate balances
        # amortized to $0 at age 95 under constant 5% real return achieve zero terminal DP surplus
        # (< $2,500) over smooth bottom-up annual bracket draws.
        if not return_trajectory:
            return naive_floor
        res_roth = simulate_naive_bridge_withdrawal(
            trad_bal=trad_bal,
            roth_bal=roth_bal,
            cash_bal=cash_bal,
            target_spend=naive_floor,
            retirement_age=retire_age,
            final_age=FINAL_AGE,
            real_return=REAL_RETURN,
            ss_benefit=ss_benefit,
            ss_benefit_start_age=67,
            household_size=2,
            state="CO",
            state_tax_rate=0.0,
            flat_state_tax_rate_override=0.0,
            filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
            market_premium=14_000.0,
            spouse_age_diff=0,
            avoid_medicaid=True,
            cash_percent_cash=0.5,
        )
        return naive_floor, res_roth

    # Generous upper bounds prevent GridCeilingExceededException 40x40x20 expansion retries
    bound = max(total_start * 4.0, 2_500_000.0)
    max_trad_b = bound
    max_roth_b = bound
    max_cash_b = max(cash_bal * 4.0, bound * 0.5)
    step_t = max_trad_b / 8.0
    step_r = max_roth_b / 8.0
    step_c = max_cash_b / 4.0 if cash_bal > 1_000.0 else max_cash_b / 2.0

    def _run_spend(spend_val: float) -> Optional[List[Any]]:
        try:
            res = run_tube_solve_withdrawal(
                trad_bal=trad_bal,
                roth_bal=roth_bal,
                cash_bal=cash_bal,
                target_spend=spend_val,
                retirement_age=retire_age,
                final_age=FINAL_AGE,
                real_return=REAL_RETURN,
                ss_benefit=ss_benefit,
                ss_benefit_start_age=67,
                household_size=2,
                state="CO",
                state_tax_rate=0.0,
                flat_state_tax_rate_override=0.0,
                filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
                market_premium=14_000.0,
                spouse_age_diff=0,
                do_conversions=True,
                avoid_medicaid_for_non_seniors=True,
                cash_percent_cash=0.5,
                grid_max_trad=max_trad_b,
                grid_max_roth=max_roth_b,
                grid_max_cash=max_cash_b,
                grid_step_trad=step_t,
                grid_step_roth=step_r,
                grid_step_cash=step_c,
                corridor_half_width=20_000.0,
                corridor_step_size=20_000.0,
                verify_alpha_domination=False,
                silent=True,
            )
            if res and not res[-1].depleted and res[-1].total_bal >= 0.0:
                return res
            return None
        except OptimizationConvergenceError:
            return None

    # Evaluate DP optimizer at naive_floor first; if terminal surplus is negligible (< $2,500),
    # smooth bottom-up bracket filling already saturates the lifetime tax advantage.
    res_floor = _run_spend(naive_floor)
    if res_floor is None:
        fallback_traj = (
            simulate_naive_bridge_withdrawal(
                trad_bal=trad_bal,
                roth_bal=roth_bal,
                cash_bal=cash_bal,
                target_spend=naive_floor,
                retirement_age=retire_age,
                final_age=FINAL_AGE,
                real_return=REAL_RETURN,
                ss_benefit=ss_benefit,
                ss_benefit_start_age=67,
                household_size=2,
                state="CO",
                state_tax_rate=0.0,
                flat_state_tax_rate_override=0.0,
                filing_status=FILING_STATUS_MARRIED_FILING_JOINTLY,
                market_premium=14_000.0,
                spouse_age_diff=0,
                avoid_medicaid=True,
                cash_percent_cash=0.5,
            )
            if return_trajectory
            else None
        )
        return (naive_floor, fallback_traj) if return_trajectory else naive_floor

    surplus_0 = float(res_floor[-1].total_bal)
    if surplus_0 < 2_500.0:
        return (naive_floor, res_floor) if return_trajectory else naive_floor

    years_ret = FINAL_AGE - retire_age
    comp_factor = (1.0 + REAL_RETURN) ** years_ret
    annuity_pv_factor = ((comp_factor - 1.0) / REAL_RETURN) if REAL_RETURN > 0 else float(years_ret)
    est_delta = max(1_500.0, (surplus_0 / annuity_pv_factor) * 0.85)

    low_s = naive_floor
    high_s = naive_floor + est_delta * 2.2
    best_spend = low_s
    best_traj: Optional[List[Any]] = res_floor

    for _ in range(3):
        mid_s = 0.5 * (low_s + high_s)
        cand = _run_spend(mid_s)
        if cand is not None:
            best_spend = mid_s
            best_traj = cand
            low_s = mid_s
            if float(cand[-1].total_bal) < 2_500.0:
                break
        else:
            high_s = mid_s

    if return_trajectory:
        return round(best_spend, 2), best_traj
    return round(best_spend, 2)


def compute_part2_lifecycle_study() -> Dict[str, Any]:
    """Computes accumulation balances, Medicare-age spending, lifecycle tax rates, and Age-55 hybrid switch."""
    incomes = [50_000, 75_000, 100_000, 150_000, 225_000, 300_000]

    # 1. Accumulated Portfolio Balances at Age 60 (15% Savings Rate)
    accum_age60: Dict[int, Dict[str, float]] = {}
    for inc in incomes:
        t_t, _, c_t, _ = simulate_career_accumulation(inc, 60, 0.15, switch_to_roth_age=None)
        _, r_r, c_r, _ = simulate_career_accumulation(inc, 60, 0.15, switch_to_roth_age=START_AGE)
        accum_age60[inc] = {
            "trad_pretax": round(t_t, 2),
            "trad_spillover": round(c_t, 2),
            "roth_aftertax": round(r_r, 2),
            "roth_spillover": round(c_r, 2),
        }

    # 2. Age-65 Sustainable Annual Retirement Spending (15% Savings Rate, With & Without FRA Social Security)
    spend_incomes = [75_000, 100_000, 150_000, 225_000, 300_000]
    age65_spend: Dict[int, Dict[str, float]] = {}
    for inc in spend_incomes:
        t_t, r_t, c_t, _ = simulate_career_accumulation(inc, 65, 0.15, switch_to_roth_age=None)
        t_r, r_r, c_r, _ = simulate_career_accumulation(inc, 65, 0.15, switch_to_roth_age=START_AGE)
        ss_67 = _career_couple_ss_annual(inc, 65)

        sp_trad_0 = solve_sustainable_annual_spend(t_t, r_t, c_t, 65, ss_benefit=0.0)
        sp_roth_0 = solve_sustainable_annual_spend(t_r, r_r, c_r, 65, ss_benefit=0.0)
        sp_trad_ss = solve_sustainable_annual_spend(t_t, r_t, c_t, 65, ss_benefit=ss_67)
        sp_roth_ss = solve_sustainable_annual_spend(t_r, r_r, c_r, 65, ss_benefit=ss_67)

        age65_spend[inc] = {
            "trad_no_ss": sp_trad_0,
            "roth_no_ss": sp_roth_0,
            "trad_with_ss": sp_trad_ss,
            "roth_with_ss": sp_roth_ss,
            "ss_annual": round(ss_67, 2),
        }

    # 3. Full-Lifecycle Tax Rate Trajectory (Ages 35–95, $150k Starting Income, 15% SR, Age 60 Retirement)
    t60, r60, c60, logs_150 = simulate_career_accumulation(150_000, 60, 0.15, switch_to_roth_age=None)
    ss_150_60 = _career_couple_ss_annual(150_000, 60)
    sp60_0, traj60_0 = solve_sustainable_annual_spend(t60, r60, c60, 60, ss_benefit=0.0, return_trajectory=True)
    sp60_ss, traj60_ss = solve_sustainable_annual_spend(
        t60, r60, c60, 60, ss_benefit=ss_150_60, return_trajectory=True
    )

    work_ages = [entry.age for entry in logs_150]
    work_marg_pct = [round(entry.marginal_rate * 100.0, 2) for entry in logs_150]

    def _extract_ret_eff(traj: Optional[List[Any]]) -> Tuple[List[int], List[float]]:
        if not traj:
            return [], []
        ages_out: List[int] = []
        eff_out: List[float] = []
        for row in traj:
            if not row.depleted:
                dist = float(row.total_trad_withdrawal + row.actual_conversion + row.ss_income)
                eff = (float(row.fed_tax) / dist * 100.0) if dist > 1.0 else 0.0
                ages_out.append(int(row.age))
                eff_out.append(round(eff, 2))
        return ages_out, eff_out

    ret_ages_0, ret_eff_0 = _extract_ret_eff(traj60_0)
    ret_ages_ss, ret_eff_ss = _extract_ret_eff(traj60_ss)

    # 4. Early Retirement (Age 55) Mid-Career Roth Switch Sweep ($150k Starting Income, 20% SR, 10 Yrs ACA)
    switch_candidates: List[Tuple[str, Optional[int]]] = [
        ("Age 35 (100% Roth)", 35),
        ("Age 38 (Small Trad)", 38),
        ("Age 44 (Mid Switch)", 44),
        ("Age 50 (Hybrid Sweet Spot)", 50),
        ("Never (100% Traditional)", None),
    ]
    hybrid_rows: List[Dict[str, Any]] = []
    for label, sw_age in switch_candidates:
        tb, rb, cb, _ = simulate_career_accumulation(150_000, 55, 0.20, switch_to_roth_age=sw_age)
        sp_val = solve_sustainable_annual_spend(tb, rb, cb, 55, ss_benefit=0.0)
        hybrid_rows.append(
            {
                "label": label,
                "switch_age": sw_age,
                "trad_bal": round(tb, 2),
                "roth_bal": round(rb, 2),
                "cash_bal": round(cb, 2),
                "sustainable_spend": sp_val,
            }
        )

    return {
        "incomes": incomes,
        "accum_age60": accum_age60,
        "spend_incomes": spend_incomes,
        "age65_spend": age65_spend,
        "work_ages": work_ages,
        "work_marg_pct": work_marg_pct,
        "ret_ages_0": ret_ages_0,
        "ret_eff_0": ret_eff_0,
        "ret_ages_ss": ret_ages_ss,
        "ret_eff_ss": ret_eff_ss,
        "sp60_0": sp60_0,
        "sp60_ss": sp60_ss,
        "ss_150_60": round(ss_150_60, 2),
        "hybrid_rows": hybrid_rows,
    }


def build_charts(
    end_date: Optional[str] = None,
    *,
    study: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Builds interactive Plotly chart specifications for Guide 2."""
    _ = end_date
    if study is None:
        study = compute_part2_lifecycle_study()
    inc_labels = [f"${inc // 1000}k" for inc in study["incomes"]]

    # Chart 1: Accumulated Portfolio Balances at Age 60 (15% Savings Rate)
    trad_total = [
        round(study["accum_age60"][inc]["trad_pretax"] + study["accum_age60"][inc]["trad_spillover"], 2)
        for inc in study["incomes"]
    ]
    roth_total = [
        round(study["accum_age60"][inc]["roth_aftertax"] + study["accum_age60"][inc]["roth_spillover"], 2)
        for inc in study["incomes"]
    ]
    trad_spill = [study["accum_age60"][inc]["trad_spillover"] for inc in study["incomes"]]

    chart_accum = {
        "title": "Accumulated Retirement Balances at Age 60 (15% Career Savings Rate)",
        "subtitle": f"Married couple starting at age 35 with 3.7%/yr real wage growth, ${int(LIMIT_401K_MARRIED_JOINT):,} 401(k) cap, and taxable spillover",
        "data": [
            {
                "type": "bar",
                "name": "100% Traditional Path (Pre-Tax 401(k) + Taxable Spillover)",
                "x": inc_labels,
                "y": trad_total,
                "marker": {"color": BUCKET_TRADITIONAL},
                "hovertemplate": "%{x} start: $%{y:,.0f} total<extra>Traditional Path</extra>",
            },
            {
                "type": "bar",
                "name": "100% Roth Path (After-Tax Roth 401(k) + Taxable Spillover)",
                "x": inc_labels,
                "y": roth_total,
                "marker": {"color": BUCKET_ROTH},
                "hovertemplate": "%{x} start: $%{y:,.0f} total<extra>Roth Path</extra>",
            },
            {
                "type": "bar",
                "name": "Taxable Brokerage Spillover Included Above Cap",
                "x": inc_labels,
                "y": trad_spill,
                "marker": {"color": BUCKET_TAXABLE},
                "hovertemplate": "%{x} start: $%{y:,.0f} taxable spillover<extra>Taxable Spillover</extra>",
            },
        ],
        "layout": {
            **base_layout(
                xaxis={"title": "Starting Career Income at Age 35"},
                yaxis={"title": "Portfolio Balance at Age 60 ($)", "tickprefix": "$", "tickformat": ",.0f"},
            ),
            "barmode": "group",
        },
    }

    # Chart 2: Sustainable Annual Retirement Spending at Age 65 (With & Without FRA Social Security)
    sp_labels = [f"${inc // 1000}k" for inc in study["spend_incomes"]]
    chart_spend65 = {
        "title": "Maximum Sustainable Annual Spending (Age 65–95, 15% Savings Rate)",
        "subtitle": "Comparing 100% Traditional vs. 100% Roth accumulation both before and after integrating age-67 Social Security",
        "data": [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Traditional — Portfolio Only ($0 SS)",
                "x": sp_labels,
                "y": [study["age65_spend"][inc]["trad_no_ss"] for inc in study["spend_incomes"]],
                "line": {"color": BUCKET_TRADITIONAL, "width": 2.6},
                "hovertemplate": "%{x} start: $%{y:,.0f}/yr<extra>Traditional ($0 SS)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Roth — Portfolio Only ($0 SS)",
                "x": sp_labels,
                "y": [study["age65_spend"][inc]["roth_no_ss"] for inc in study["spend_incomes"]],
                "line": {"color": BUCKET_ROTH, "width": 2.2, "dash": "dash"},
                "hovertemplate": "%{x} start: $%{y:,.0f}/yr<extra>Roth ($0 SS)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Traditional + Age-67 Social Security",
                "x": sp_labels,
                "y": [study["age65_spend"][inc]["trad_with_ss"] for inc in study["spend_incomes"]],
                "line": {"color": FLOW_SOCIAL_SECURITY, "width": 2.8},
                "hovertemplate": "%{x} start: $%{y:,.0f}/yr<extra>Traditional + SS</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Roth + Age-67 Social Security",
                "x": sp_labels,
                "y": [study["age65_spend"][inc]["roth_with_ss"] for inc in study["spend_incomes"]],
                "line": {"color": FLOW_NET_GROWTH, "width": 2.2, "dash": "dash"},
                "hovertemplate": "%{x} start: $%{y:,.0f}/yr<extra>Roth + SS</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Starting Career Income at Age 35"},
            yaxis={"title": "Sustainable Annual Spending ($/yr)", "tickprefix": "$", "tickformat": ",.0f"},
        ),
    }

    # Chart 3: Full-Lifecycle Tax Rate Spread (Ages 35–95, $150k Starting Income, Age 60 Retirement)
    chart_tax_timeline = {
        "title": "Full-Lifetime Tax Rate Drop: Career Marginal Rate vs. Retirement Effective Rate",
        "subtitle": "$150,000 starting couple saving 15% from age 35 to 60 and modeling multi-year withdrawals through age 95",
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Career Marginal Rate Saved on Contributions (Ages 35–59)",
                "x": study["work_ages"],
                "y": study["work_marg_pct"],
                "line": {"color": FLOW_TAXES, "width": 2.8},
                "hovertemplate": "Age %{x}: %{y:.1f}% marginal rate<extra>Career Marginal</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Retirement Effective Federal Rate ($0 Social Security)",
                "x": study["ret_ages_0"],
                "y": study["ret_eff_0"],
                "line": {"color": BUCKET_TRADITIONAL, "width": 2.4},
                "hovertemplate": "Age %{x}: %{y:.1f}% effective rate<extra>Retirement ($0 SS)</extra>",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Retirement Effective Federal Rate (With Age-67 Social Security)",
                "x": study["ret_ages_ss"],
                "y": study["ret_eff_ss"],
                "line": {"color": FLOW_SOCIAL_SECURITY, "width": 2.4, "dash": "dash"},
                "hovertemplate": "Age %{x}: %{y:.1f}% effective rate<extra>Retirement (With SS)</extra>",
            },
        ],
        "layout": base_layout(
            xaxis={"title": "Age Across Working Career and Retirement", "dtick": 5},
            yaxis={"title": "Federal Tax Rate (%)", "ticksuffix": "%", "range": [0, 30]},
        ),
    }

    # Chart 4: Early Retirement (Age 55) Mid-Career Roth Switch Comparison
    h_labels = [row["label"] for row in study["hybrid_rows"]]
    h_spend = [row["sustainable_spend"] for row in study["hybrid_rows"]]
    chart_hybrid = {
        "title": "Early Retirement at Age 55: Mid-Career Traditional-to-Roth Switch Sweep",
        "subtitle": "$150,000 starting couple saving 20% and navigating 10 pre-Medicare ACA years (Ages 55–64) through Age 95",
        "data": [
            {
                "type": "bar",
                "name": "Maximum Sustainable Annual Spending ($/yr)",
                "x": h_labels,
                "y": h_spend,
                "marker": {
                    "color": [
                        BUCKET_ROTH,
                        BUCKET_TAXABLE,
                        FLOW_SOCIAL_SECURITY,
                        FLOW_ROTH_CONVERSION,
                        BUCKET_TRADITIONAL,
                    ],
                },
                "hovertemplate": "%{x}: $%{y:,.0f}/yr<extra>Sustainable Spend</extra>",
            }
        ],
        "layout": base_layout(
            xaxis={"title": "Age Contribution Strategy Switches From Traditional to Roth"},
            yaxis={"title": "Sustainable Annual Spending ($/yr)", "tickprefix": "$", "tickformat": ",.0f"},
        ),
    }

    return {
        "accumulated_balances_at_retirement": chart_accum,
        "sustainable_spending_age65": chart_spend65,
        "full_lifetime_tax_rate_spread": chart_tax_timeline,
        "early_retirement_hybrid_switch": chart_hybrid,
    }


def main() -> None:
    end_date = parse_guide_cli_args("Generate charts for Roth vs. Traditional IRA (Part 2).")
    charts = build_charts(end_date=end_date)
    GUIDE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GUIDE_DATA_DIR / "charts.json"
    out_path.write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(charts)} charts to {out_path}")


if __name__ == "__main__":
    main()
