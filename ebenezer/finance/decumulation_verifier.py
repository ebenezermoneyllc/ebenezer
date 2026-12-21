"""
Independent Double-Entry Accounting & Physical Invariant Oracle for Decumulation Trajectories.

This module intentionally imports ZERO functions from `ebenezer.finance.tax_engine` so that
every trajectory produced by Naive, Bellman DP, Pre-Retirement Working, or Stochastic
Monte Carlo simulation is audited against independent double-entry cash conservation,
per-account roll-forwards, physical/basis bounds, and cross-year continuity.

Author: Paul Dunn
"""

from collections.abc import Sequence
import math
from typing import Optional

from ebenezer.config import ACCOUNT_TYPE_ROTH, ACCOUNT_TYPE_TRADITIONAL, ERROR_VERIFICATION_FAILURE
from ebenezer.finance.decumulation_models import (
    AnnualTrajectoryRow,
    TaxPlanningProfile,
    RetirementSchedules,
)

__all__ = [
    "CONSERVATION_DOLLAR_TOLERANCE",
    "verify_trajectory_invariants",
]

CONSERVATION_DOLLAR_TOLERANCE: float = 0.05


def _assert_finite(value: float, label: str, age: int) -> None:
    if not math.isfinite(value):
        raise ValueError(
            f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Non-finite {label}: {value!r}."
        )


def verify_trajectory_invariants(
    rows: Sequence[AnnualTrajectoryRow],
    profile: TaxPlanningProfile,
    schedules: Optional[RetirementSchedules] = None,
) -> None:
    """
    Audits a sequence of `AnnualTrajectoryRow` records against independent invariants:
      1. Double-entry cash conservation (`sources == uses` on solvent years;
         `actual_spend == min(target_spend, net_cash)` and `actual_conversion == 0` on depleted years).
      2. Per-account roll-forwards (`Traditional`, `Roth`, `Taxable`) across 100% of rows.
      3. Non-negativity, cost-basis ceiling, realized LTCG ceiling, spending accounting,
         two-account Traditional split conservation, and `$0` ending balances on depleted years.
      4. Cross-year balance, partner Traditional split, cost basis, and age continuity across rows.
      5. Optional schedule fidelity when `schedules` is provided (`target_spend`,
         `nontaxable_inflow`, and `pension_income + supplemental_income`).

    Raises `ValueError` prefixed with `ERROR_VERIFICATION_FAILURE` on any violation.
    """
    if not isinstance(profile, TaxPlanningProfile):
        raise ValueError(
            f"{ERROR_VERIFICATION_FAILURE} Expected TaxPlanningProfile; got {type(profile).__name__}."
        )
    if schedules is not None and not isinstance(schedules, RetirementSchedules):
        raise ValueError(
            f"{ERROR_VERIFICATION_FAILURE} Expected RetirementSchedules; got {type(schedules).__name__}."
        )

    tol = CONSERVATION_DOLLAR_TOLERANCE

    for idx, row in enumerate(rows):
        age = row.age

        # Validate finiteness on all numeric attributes
        numeric_fields = (
            ("start_trad_bal", row.start_trad_bal),
            ("start_trad_primary_bal", row.start_trad_primary_bal),
            ("start_trad_younger_bal", row.start_trad_younger_bal),
            ("start_roth_bal", row.start_roth_bal),
            ("start_taxable_bal", row.start_taxable_bal),
            ("start_taxable_basis", row.start_taxable_basis),
            ("r_trad", row.r_trad),
            ("r_roth", row.r_roth),
            ("r_taxable", row.r_taxable),
            ("trad_bal", row.trad_bal),
            ("trad_primary_bal", row.trad_primary_bal),
            ("trad_younger_bal", row.trad_younger_bal),
            ("roth_bal", row.roth_bal),
            ("taxable_bal", row.taxable_bal),
            ("taxable_basis", row.taxable_basis),
            ("total_bal", row.total_bal),
            ("target_spend", row.target_spend),
            ("actual_spend", row.actual_spend),
            ("shortfall", row.shortfall),
            ("ss_income", row.ss_income),
            ("pension_income", row.pension_income),
            ("supplemental_income", row.supplemental_income),
            ("nontaxable_inflow", row.nontaxable_inflow),
            ("taxable_interest", row.taxable_interest),
            ("forced_rmd", row.forced_rmd),
            ("actual_conversion", row.actual_conversion),
            ("w_trad", row.w_trad),
            ("w_primary_trad", row.w_primary_trad),
            ("w_younger_trad", row.w_younger_trad),
            ("w_roth", row.w_roth),
            ("w_taxable", row.w_taxable),
            ("paid_trad", row.paid_trad),
            ("paid_roth", row.paid_roth),
            ("paid_taxable", row.paid_taxable),
            ("taxable_overshoot_redeposit", row.taxable_overshoot_redeposit),
            ("surplus_deposited_taxable", row.surplus_deposited_taxable),
            ("pre_tax_contrib", row.pre_tax_contrib),
            ("roth_contrib", row.roth_contrib),
            ("realized_ltcg", row.realized_ltcg),
            ("magi", row.magi),
            ("aca_magi", row.aca_magi),
            ("agi", row.agi),
            ("taxable_ss", row.taxable_ss),
            ("fed_tax", row.fed_tax),
            ("state_tax", row.state_tax),
            ("penalty", row.penalty),
            ("total_tax", row.total_tax),
            ("health_cost", row.health_cost),
            ("aca_subsidy", row.aca_subsidy),
            ("irmaa_cost", row.irmaa_cost),
            ("total_friction", row.total_friction),
            ("marginal_rate", row.marginal_rate),
            ("start_ben_trad_bal", row.start_ben_trad_bal),
            ("start_ben_roth_bal", row.start_ben_roth_bal),
            ("ben_trad_bal", row.ben_trad_bal),
            ("ben_roth_bal", row.ben_roth_bal),
            ("ben_mandatory_rmd", row.ben_mandatory_rmd),
            ("ben_voluntary_draw", row.ben_voluntary_draw),
            ("ben_roth_draw", row.ben_roth_draw),
            ("liability_bal", row.liability_bal),
            ("debt_payments", row.debt_payments),
            ("start_hsa_bal", row.start_hsa_bal),
            ("hsa_bal", row.hsa_bal),
            ("r_hsa", row.r_hsa),
            ("w_hsa", row.w_hsa),
            ("paid_hsa", row.paid_hsa),
            ("hsa_nonmedical_draw", row.hsa_nonmedical_draw),
            ("hsa_contrib", row.hsa_contrib),
            ("taxable_qualified_dividends", row.taxable_qualified_dividends),
            ("roth_contrib_basis", row.roth_contrib_basis),
            ("roth_recapture_penalty", row.roth_recapture_penalty),
        )
        for label, val in numeric_fields:
            _assert_finite(val, label, age)

        # 3. Physical, non-negativity, basis, and decomposition bounds
        non_neg_fields = (
            ("start_trad_bal", row.start_trad_bal),
            ("start_trad_primary_bal", row.start_trad_primary_bal),
            ("start_trad_younger_bal", row.start_trad_younger_bal),
            ("start_roth_bal", row.start_roth_bal),
            ("start_taxable_bal", row.start_taxable_bal),
            ("start_taxable_basis", row.start_taxable_basis),
            ("start_ben_trad_bal", row.start_ben_trad_bal),
            ("start_ben_roth_bal", row.start_ben_roth_bal),
            ("trad_bal", row.trad_bal),
            ("trad_primary_bal", row.trad_primary_bal),
            ("trad_younger_bal", row.trad_younger_bal),
            ("roth_bal", row.roth_bal),
            ("taxable_bal", row.taxable_bal),
            ("taxable_basis", row.taxable_basis),
            ("ben_trad_bal", row.ben_trad_bal),
            ("ben_roth_bal", row.ben_roth_bal),
            ("total_bal", row.total_bal),
            ("target_spend", row.target_spend),
            ("actual_spend", row.actual_spend),
            ("shortfall", row.shortfall),
            ("ss_income", row.ss_income),
            ("pension_income", row.pension_income),
            ("supplemental_income", row.supplemental_income),
            ("nontaxable_inflow", row.nontaxable_inflow),
            ("taxable_interest", row.taxable_interest),
            ("forced_rmd", row.forced_rmd),
            ("ben_mandatory_rmd", row.ben_mandatory_rmd),
            ("ben_voluntary_draw", row.ben_voluntary_draw),
            ("ben_roth_draw", row.ben_roth_draw),
            ("actual_conversion", row.actual_conversion),
            ("w_trad", row.w_trad),
            ("w_primary_trad", row.w_primary_trad),
            ("w_younger_trad", row.w_younger_trad),
            ("w_roth", row.w_roth),
            ("w_taxable", row.w_taxable),
            ("paid_trad", row.paid_trad),
            ("paid_roth", row.paid_roth),
            ("paid_taxable", row.paid_taxable),
            ("taxable_overshoot_redeposit", row.taxable_overshoot_redeposit),
            ("surplus_deposited_taxable", row.surplus_deposited_taxable),
            ("pre_tax_contrib", row.pre_tax_contrib),
            ("roth_contrib", row.roth_contrib),
            ("realized_ltcg", row.realized_ltcg),
            ("fed_tax", row.fed_tax),
            ("state_tax", row.state_tax),
            ("penalty", row.penalty),
            ("health_cost", row.health_cost),
            ("aca_subsidy", row.aca_subsidy),
            ("irmaa_cost", row.irmaa_cost),
            ("total_friction", row.total_friction),
            ("debt_payments", row.debt_payments),
            ("start_hsa_bal", row.start_hsa_bal),
            ("hsa_bal", row.hsa_bal),
            ("w_hsa", row.w_hsa),
            ("paid_hsa", row.paid_hsa),
            ("hsa_nonmedical_draw", row.hsa_nonmedical_draw),
            ("hsa_contrib", row.hsa_contrib),
            ("taxable_qualified_dividends", row.taxable_qualified_dividends),
            ("roth_contrib_basis", row.roth_contrib_basis),
            ("roth_recapture_penalty", row.roth_recapture_penalty),
        )
        for label, val in non_neg_fields:
            if val < -1e-6:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Negative {label}: {val:.6f}."
                )

        if row.liability_bal > 1e-6:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Positive liability_bal: {row.liability_bal:.6f}."
            )

        if row.taxable_bal <= 1e-9 and row.taxable_basis > 0.01:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Non-zero cost basis ({row.taxable_basis:.2f}) "
                f"on depleted zero-balance taxable account ({row.taxable_bal:.2f})."
            )

        gross_taxable_sold = row.w_taxable + row.paid_taxable + row.taxable_overshoot_redeposit
        if row.realized_ltcg > gross_taxable_sold + 0.01:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Realized LTCG ({row.realized_ltcg:.2f}) "
                f"exceeds gross taxable liquidations ({gross_taxable_sold:.2f})."
            )

        if abs((row.actual_spend + row.shortfall) - row.target_spend) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Spending mismatch: "
                f"actual_spend ({row.actual_spend:.2f}) + shortfall ({row.shortfall:.2f}) != "
                f"target_spend ({row.target_spend:.2f})."
            )

        expected_total_tax = row.fed_tax + row.state_tax + row.penalty
        if abs(row.total_tax - expected_total_tax) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] total_tax ({row.total_tax:.2f}) != "
                f"fed + state + penalty ({expected_total_tax:.2f})."
            )

        expected_total_friction = expected_total_tax + row.health_cost
        if abs(row.total_friction - expected_total_friction) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] total_friction ({row.total_friction:.2f}) != "
                f"fed + state + penalty + health_cost ({expected_total_friction:.2f})."
            )

        if abs((row.start_trad_primary_bal + row.start_trad_younger_bal) - row.start_trad_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Starting two-account Traditional split mismatch: "
                f"primary ({row.start_trad_primary_bal:.2f}) + younger ({row.start_trad_younger_bal:.2f}) != "
                f"start_trad_bal ({row.start_trad_bal:.2f})."
            )

        if abs((row.trad_primary_bal + row.trad_younger_bal) - row.trad_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Two-account Traditional split mismatch: "
                f"primary ({row.trad_primary_bal:.2f}) + younger ({row.trad_younger_bal:.2f}) != "
                f"trad_bal ({row.trad_bal:.2f})."
            )

        if row.ben_mandatory_rmd > row.forced_rmd + tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] ben_mandatory_rmd ({row.ben_mandatory_rmd:.2f}) "
                f"exceeds total forced_rmd ({row.forced_rmd:.2f})."
            )
        _assert_finite(row.qcd_distribution, "qcd_distribution", age)
        if row.qcd_distribution < -1e-6:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Negative qcd_distribution ({row.qcd_distribution:.4f})."
            )

        expected_partner_trad_draws = row.personal_forced_rmd + row.w_trad + row.paid_trad
        if abs((row.w_primary_trad + row.w_younger_trad) - expected_partner_trad_draws) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Two-account Traditional withdrawal mismatch: "
                f"w_primary_trad ({row.w_primary_trad:.2f}) + w_younger_trad ({row.w_younger_trad:.2f}) != "
                f"personal_forced_rmd + w_trad + paid_trad ({expected_partner_trad_draws:.2f})."
            )

        expected_total_bal = (
            row.trad_bal
            + row.roth_bal
            + row.hsa_bal
            + row.taxable_bal
            + row.ben_trad_bal
            + row.ben_roth_bal
        )
        if abs(expected_total_bal - row.total_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] total_bal ({row.total_bal:.2f}) != "
                f"trad + roth + hsa + taxable + ben_trad + ben_roth ({expected_total_bal:.2f})."
            )
        if row.hsa_nonmedical_draw > (row.w_hsa + row.paid_hsa) + tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] hsa_nonmedical_draw ({row.hsa_nonmedical_draw:.2f}) "
                f"exceeds total HSA withdrawal ({row.w_hsa + row.paid_hsa:.2f})."
            )
        if row.roth_recapture_penalty > row.penalty + tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] roth_recapture_penalty ({row.roth_recapture_penalty:.2f}) "
                f"exceeds total penalty ({row.penalty:.2f})."
            )

        # 1. Double-Entry Cash Conservation (`sources == uses` on solvent rows; exact spend ceiling on depleted rows)
        # Note: `start_taxable_bal * (1 + r_taxable)` already embeds reinvested bond/cash yield;
        # `taxable_interest` sets ordinary-income tax character and basis step-up, not a separate external cash inflow.
        # Note: `row.forced_rmd == row.personal_forced_rmd + row.ben_mandatory_rmd`.
        # Direct IRC §408(d)(8) `qcd_distribution` flows from IRA principal directly to charity (`$0` MAGI)
        # and is counted on both sides (`sources` and `row.actual_spend`).
        sources = (
            row.ss_income
            + row.pension_income
            + row.supplemental_income
            + row.nontaxable_inflow
            + row.forced_rmd
            + row.qcd_distribution
            + row.w_trad
            + row.paid_trad
            + row.ben_voluntary_draw
            + row.ben_roth_draw
            + row.w_roth
            + row.paid_roth
            + row.w_hsa
            + row.paid_hsa
            + row.w_taxable
            + row.paid_taxable
        )
        uses = (
            row.actual_spend
            + row.fed_tax
            + row.state_tax
            + row.penalty
            + row.health_cost
            + row.surplus_deposited_taxable
            + row.pre_tax_contrib
            + row.roth_contrib
            + row.hsa_contrib
            + row.debt_payments
        )

        if row.depleted:
            if (
                row.trad_bal > 1e-6
                or row.roth_bal > 1e-6
                or row.hsa_bal > 1e-6
                or row.taxable_bal > 1e-6
                or row.taxable_basis > 1e-6
                or row.ben_trad_bal > 1e-6
                or row.ben_roth_bal > 1e-6
            ):
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Depleted row retains non-zero ending balance: "
                    f"trad={row.trad_bal:.2f}, roth={row.roth_bal:.2f}, hsa={row.hsa_bal:.2f}, "
                    f"taxable={row.taxable_bal:.2f}, ben_trad={row.ben_trad_bal:.2f}, ben_roth={row.ben_roth_bal:.2f}."
                )
            if row.actual_conversion > 1e-6:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Depleted row recorded voluntary conversion "
                    f"({row.actual_conversion:.4f}) instead of preserving solvency."
                )
            avail_for_spend = max(
                0.0,
                sources
                - row.total_friction
                - row.surplus_deposited_taxable
                - row.pre_tax_contrib
                - row.roth_contrib
                - row.hsa_contrib
                - row.debt_payments,
            )
            expected_dep_spend = min(row.target_spend, avail_for_spend)
            if abs(row.actual_spend - expected_dep_spend) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Depleted cash accounting failure: "
                    f"actual_spend ({row.actual_spend:.4f}) != min(target_spend, net_cash) ({expected_dep_spend:.4f})."
                )
        else:
            if row.shortfall > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Solvent row reports positive shortfall "
                    f"({row.shortfall:.2f})."
                )
            if abs(sources - uses) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Cash conservation failure: "
                    f"sources ({sources:.4f}) != uses ({uses:.4f}), diff={sources - uses:.4f}."
                )

        # 2. Per-Account Roll-Forwards (enforced on ALL rows, both solvent and depleted)
        grown_trad = max(0.0, row.start_trad_bal * (1.0 + row.r_trad))
        expected_trad = (
            grown_trad
            + row.pre_tax_contrib
            - row.personal_forced_rmd
            - row.qcd_distribution
            - row.actual_conversion
            - row.w_trad
            - row.paid_trad
        )
        if abs(expected_trad - row.trad_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Traditional roll-forward failure: "
                f"expected ({expected_trad:.4f}) != actual ({row.trad_bal:.4f})."
            )

        grown_ben_trad = max(0.0, row.start_ben_trad_bal * (1.0 + row.r_trad))
        expected_ben_trad = max(0.0, grown_ben_trad - row.ben_mandatory_rmd - row.ben_voluntary_draw)
        if abs(expected_ben_trad - row.ben_trad_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Traditional roll-forward failure: "
                f"expected ({expected_ben_trad:.4f}) != actual ({row.ben_trad_bal:.4f})."
            )

        grown_ben_roth = max(0.0, row.start_ben_roth_bal * (1.0 + row.r_roth))
        expected_ben_roth = max(0.0, grown_ben_roth - row.ben_roth_draw)
        if abs(expected_ben_roth - row.ben_roth_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Roth roll-forward failure: "
                f"expected ({expected_ben_roth:.4f}) != actual ({row.ben_roth_bal:.4f})."
            )

        spec_by_id = {s.account_id: s for s in profile.beneficiary_specs}
        if row.beneficiary_flows:
            sum_bt_start = 0.0
            sum_br_start = 0.0
            sum_bt_end = 0.0
            sum_br_end = 0.0
            sum_bt_mand = 0.0
            sum_bt_vol = 0.0
            sum_br_draw = 0.0
            for bf in row.beneficiary_flows:
                _assert_finite(bf.start_bal, f"beneficiary[{bf.account_id}].start_bal", age)
                _assert_finite(bf.mandatory_rmd, f"beneficiary[{bf.account_id}].mandatory_rmd", age)
                _assert_finite(bf.voluntary_draw, f"beneficiary[{bf.account_id}].voluntary_draw", age)
                _assert_finite(bf.total_draw, f"beneficiary[{bf.account_id}].total_draw", age)
                _assert_finite(bf.end_bal, f"beneficiary[{bf.account_id}].end_bal", age)
                if (
                    bf.start_bal < -1e-6
                    or bf.mandatory_rmd < -1e-6
                    or bf.voluntary_draw < -1e-6
                    or bf.end_bal < -1e-6
                ):
                    raise ValueError(
                        f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Negative Beneficiary IRA flow "
                        f"on account {bf.account_id}."
                    )
                if abs((bf.mandatory_rmd + bf.voluntary_draw) - bf.total_draw) > tol:
                    raise ValueError(
                        f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary account {bf.account_id} "
                        f"total_draw ({bf.total_draw:.2f}) != mandatory + voluntary ({bf.mandatory_rmd + bf.voluntary_draw:.2f})."
                    )
                r_acct = row.r_trad if bf.tax_type == ACCOUNT_TYPE_TRADITIONAL else row.r_roth
                exp_bf_end = max(0.0, bf.start_bal * (1.0 + r_acct) - bf.mandatory_rmd - bf.voluntary_draw)
                if abs(exp_bf_end - bf.end_bal) > tol:
                    raise ValueError(
                        f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary account {bf.account_id} "
                        f"roll-forward failure: expected ({exp_bf_end:.4f}) != actual ({bf.end_bal:.4f})."
                    )
                spec = spec_by_id.get(bf.account_id)
                if spec is not None and spec.final_year is not None and row.year >= spec.final_year:
                    if bf.end_bal > 0.01:
                        raise ValueError(
                            f"{ERROR_VERIFICATION_FAILURE} [Age {age}, Year {row.year}] Beneficiary account "
                            f"{bf.account_id} ('{bf.name}') missed Year-10 final_year={spec.final_year} "
                            f"liquidation deadline with end_bal={bf.end_bal:.2f}."
                        )
                if bf.tax_type == ACCOUNT_TYPE_ROTH:
                    sum_br_start += bf.start_bal
                    sum_br_end += bf.end_bal
                    sum_br_draw += bf.total_draw
                else:
                    sum_bt_start += bf.start_bal
                    sum_bt_end += bf.end_bal
                    sum_bt_mand += bf.mandatory_rmd
                    sum_bt_vol += bf.voluntary_draw

            if abs(sum_bt_start - row.start_ben_trad_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Traditional start sum mismatch."
                )
            if abs(sum_br_start - row.start_ben_roth_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Roth start sum mismatch."
                )
            if abs(sum_bt_end - row.ben_trad_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Traditional end sum mismatch."
                )
            if abs(sum_br_end - row.ben_roth_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Roth end sum mismatch."
                )
            if abs(sum_bt_mand - row.ben_mandatory_rmd) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary mandatory RMD sum mismatch."
                )
            if abs(sum_bt_vol - row.ben_voluntary_draw) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary voluntary draw sum mismatch."
                )
            if abs(sum_br_draw - row.ben_roth_draw) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Roth draw sum mismatch."
                )

        grown_roth = max(0.0, row.start_roth_bal * (1.0 + row.r_roth))
        expected_roth = (
            grown_roth
            + row.actual_conversion
            + row.roth_contrib
            - row.w_roth
            - row.paid_roth
        )
        if abs(expected_roth - row.roth_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Roth roll-forward failure: "
                f"expected ({expected_roth:.4f}) != actual ({row.roth_bal:.4f})."
            )

        grown_hsa = max(0.0, row.start_hsa_bal * (1.0 + row.r_hsa))
        expected_hsa = max(0.0, grown_hsa + row.hsa_contrib - row.w_hsa - row.paid_hsa)
        if abs(expected_hsa - row.hsa_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] HSA roll-forward failure: "
                f"expected ({expected_hsa:.4f}) != actual ({row.hsa_bal:.4f})."
            )

        grown_taxable = max(0.0, row.start_taxable_bal * (1.0 + row.r_taxable))
        expected_taxable = (
            grown_taxable
            + row.surplus_deposited_taxable
            - row.w_taxable
            - row.paid_taxable
        )
        if abs(expected_taxable - row.taxable_bal) > tol:
            raise ValueError(
                f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Taxable roll-forward failure: "
                f"expected ({expected_taxable:.4f}) != actual ({row.taxable_bal:.4f})."
            )

        # 4. Cross-Year Continuity
        if idx > 0:
            prev = rows[idx - 1]
            if row.age != prev.age + 1:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Non-sequential age transition: "
                    f"{prev.age} -> {row.age}."
                )
            if abs(row.start_trad_bal - prev.trad_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Traditional continuity failure: "
                    f"start ({row.start_trad_bal:.4f}) != prev end ({prev.trad_bal:.4f})."
                )
            if abs(row.start_trad_primary_bal - prev.trad_primary_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Primary Traditional continuity failure: "
                    f"start ({row.start_trad_primary_bal:.4f}) != prev end ({prev.trad_primary_bal:.4f})."
                )
            if abs(row.start_trad_younger_bal - prev.trad_younger_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Younger Traditional continuity failure: "
                    f"start ({row.start_trad_younger_bal:.4f}) != prev end ({prev.trad_younger_bal:.4f})."
                )
            if abs(row.start_roth_bal - prev.roth_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Roth continuity failure: "
                    f"start ({row.start_roth_bal:.4f}) != prev end ({prev.roth_bal:.4f})."
                )
            if abs(row.start_hsa_bal - prev.hsa_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] HSA continuity failure: "
                    f"start ({row.start_hsa_bal:.4f}) != prev end ({prev.hsa_bal:.4f})."
                )
            if abs(row.start_taxable_bal - prev.taxable_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Taxable continuity failure: "
                    f"start ({row.start_taxable_bal:.4f}) != prev end ({prev.taxable_bal:.4f})."
                )
            if abs(row.start_taxable_basis - prev.taxable_basis) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Taxable basis continuity failure: "
                    f"start ({row.start_taxable_basis:.4f}) != prev end ({prev.taxable_basis:.4f})."
                )
            if abs(row.start_ben_trad_bal - prev.ben_trad_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Traditional continuity failure: "
                    f"start ({row.start_ben_trad_bal:.4f}) != prev end ({prev.ben_trad_bal:.4f})."
                )
            if abs(row.start_ben_roth_bal - prev.ben_roth_bal) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary Roth continuity failure: "
                    f"start ({row.start_ben_roth_bal:.4f}) != prev end ({prev.ben_roth_bal:.4f})."
                )
            if row.beneficiary_flows and prev.beneficiary_flows:
                prev_bf_map = {bf.account_id: bf.end_bal for bf in prev.beneficiary_flows}
                for bf in row.beneficiary_flows:
                    if bf.account_id in prev_bf_map and abs(bf.start_bal - prev_bf_map[bf.account_id]) > tol:
                        raise ValueError(
                            f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Beneficiary account {bf.account_id} "
                            f"continuity failure: start ({bf.start_bal:.4f}) != prev end ({prev_bf_map[bf.account_id]:.4f})."
                        )

        if not row.depleted and row.pre_tax_contrib <= 1e-6:
            grown_prim = max(0.0, row.start_trad_primary_bal * (1.0 + row.r_trad))
            grown_yng = max(0.0, row.start_trad_younger_bal * (1.0 + row.r_trad))
            if row.trad_primary_bal > max(0.0, grown_prim - row.w_primary_trad) + tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Primary Traditional balance ({row.trad_primary_bal:.2f}) "
                    f"exceeds grown primary less primary withdrawals ({max(0.0, grown_prim - row.w_primary_trad):.2f})."
                )
            if row.trad_younger_bal > max(0.0, grown_yng - row.w_younger_trad) + tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Younger Traditional balance ({row.trad_younger_bal:.2f}) "
                    f"exceeds grown younger less younger withdrawals ({max(0.0, grown_yng - row.w_younger_trad):.2f})."
                )
            max_combined_post_qcd = max(
                0.0,
                grown_prim + grown_yng - row.w_primary_trad - row.w_younger_trad - row.qcd_distribution,
            )
            if (row.trad_primary_bal + row.trad_younger_bal) > max_combined_post_qcd + tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Combined Traditional balance "
                    f"({row.trad_primary_bal + row.trad_younger_bal:.2f}) exceeds post-QCD ceiling ({max_combined_post_qcd:.2f})."
                )

        # 5. Schedule Fidelity (when explicit RetirementSchedules is supplied)
        if schedules is not None:
            sched_spend = schedules.spend_at_age(age) + schedules.total_qcd_at_age(age)
            if abs(row.target_spend - sched_spend) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Scheduled target_spend mismatch: "
                    f"row ({row.target_spend:.4f}) != schedule ({sched_spend:.4f})."
                )
            sched_nontax = schedules.nontaxable_at_age(age)
            if abs(row.nontaxable_inflow - sched_nontax) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Scheduled nontaxable_inflow mismatch: "
                    f"row ({row.nontaxable_inflow:.4f}) != schedule ({sched_nontax:.4f})."
                )
            sched_other = schedules.pension_at_age(age, profile) + schedules.supplemental_at_age(age)
            actual_other = row.pension_income + row.supplemental_income
            if not row.depleted and abs(actual_other - sched_other) > tol:
                raise ValueError(
                    f"{ERROR_VERIFICATION_FAILURE} [Age {age}] Scheduled supplemental/pension mismatch: "
                    f"row ({actual_other:.4f}) != schedule ({sched_other:.4f})."
                )
