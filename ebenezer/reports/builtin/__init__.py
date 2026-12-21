"""Built-in starter reports shipped with Ebenezer Money."""

from __future__ import annotations

from typing import Tuple

BUILTIN_REPORT_MODULES: Tuple[str, ...] = (
    "ebenezer.reports.builtin.spending_by_category",
    "ebenezer.reports.builtin.cash_flow_by_period",
    "ebenezer.reports.builtin.payee_summary",
    "ebenezer.reports.builtin.tax_deductions_and_contributions",
    "ebenezer.reports.builtin.capital_gains",
)

__all__ = ["BUILTIN_REPORT_MODULES"]
