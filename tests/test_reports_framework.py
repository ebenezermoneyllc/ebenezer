"""
Hermetic tests for `ebenezer/reports/` contract, visual token hygiene, built-in registry discovery,
CSV export sanitization, and static AST hygiene.
"""

from __future__ import annotations

import ast
import csv
import io
import math
from pathlib import Path

import pytest

from ebenezer.reports import (
    ReportChartSeriesSpec,
    ReportChartSpec,
    ReportColumnSpec,
    ReportDefinition,
    ReportFilterSpec,
    canonical_viz_group_key,
    discover_reports,
    export_report_csv,
    get_report_by_id,
    resolve_viz_color,
    validate_and_normalize_report_filters,
)
from ebenezer.text_keys import sanitize_csv_text_cell
from ebenezer.viz_config import SEMANTIC_TOKENS, TAX_BUCKET_TOKENS


REPO_ROOT = Path(__file__).resolve().parent.parent


def _dummy_runner(filters: dict, db_path: Path | None) -> dict:
    _ = db_path
    return {
        "rows": [{"name": filters.get("label", "OK"), "amount": 12.5}],
        "subtotals": [],
        "totals": {"label": "Grand Total", "amount": 12.5},
        "charts": [],
        "applied_filters": filters,
    }


def test_viz_token_resolution_rejects_unknown_and_non_hex() -> None:
    assert resolve_viz_color("semantic", "green") == SEMANTIC_TOKENS["green"]
    assert resolve_viz_color("tax_buckets", "taxable") == TAX_BUCKET_TOKENS["taxable"]
    assert resolve_viz_color("cones", "p50_median") == resolve_viz_color("wealth_cone", "p50_median")
    assert canonical_viz_group_key("cones") == "wealth_cone"
    assert resolve_viz_color("strategy_slots", "slot_1") == "#006ba2"

    with pytest.raises(ValueError, match="Unknown viz_group"):
        resolve_viz_color("not_a_group", "green")
    with pytest.raises(ValueError, match="Unknown viz_token"):
        resolve_viz_color("semantic", "not_a_token")
    with pytest.raises(ValueError, match="Unknown viz_token"):
        resolve_viz_color("semantic", "#188038")
    with pytest.raises(ValueError, match="non-hex"):
        resolve_viz_color("wealth_cone", "band_outer_alpha")
    with pytest.raises(ValueError, match="non-hex"):
        resolve_viz_color("semantic", "shadow_xs")


def test_contract_validation_rejects_bad_definitions_and_non_finite_charts() -> None:
    with pytest.raises(ValueError, match="Invalid report_id"):
        ReportDefinition(
            report_id="Bad-ID",
            title="Test",
            subtitle="Sub",
            runner=_dummy_runner,
        )

    with pytest.raises(ValueError, match="default_chart_type"):
        ReportDefinition(
            report_id="valid_id",
            title="Test",
            subtitle="Sub",
            default_chart_type="pie",
            allowed_chart_types=("bar",),
            runner=_dummy_runner,
        )

    with pytest.raises(ValueError, match="duplicate filter key"):
        ReportDefinition(
            report_id="dup_filter",
            title="Test",
            subtitle="Sub",
            filters=(
                ReportFilterSpec(key="yr", label="Year", filter_type="calendar_year"),
                ReportFilterSpec(key="yr", label="Year 2", filter_type="calendar_year"),
            ),
            runner=_dummy_runner,
        )

    with pytest.raises(ValueError, match="duplicate column key"):
        ReportDefinition(
            report_id="dup_col",
            title="Test",
            subtitle="Sub",
            columns=(
                ReportColumnSpec(key="amt", label="Amount", col_type="currency", align="right"),
                ReportColumnSpec(key="amt", label="Amount 2", col_type="currency", align="right"),
            ),
            runner=_dummy_runner,
        )

    with pytest.raises(ValueError, match="must be finite"):
        ReportChartSpec(
            chart_id="c1",
            title="Chart",
            chart_type="bar",
            allowed_chart_types=("bar",),
            x_key="cat",
            series=(ReportChartSeriesSpec(key="v", label="Val", viz_group="semantic", viz_token="accent"),),
            data_rows=({"cat": "A", "v": math.nan},),
        )


def test_filter_validation_and_normalization() -> None:
    rep = ReportDefinition(
        report_id="filter_test",
        title="Filter Test",
        subtitle="Sub",
        filters=(
            ReportFilterSpec(key="calendar_year", label="Year", filter_type="calendar_year", default="all"),
            ReportFilterSpec(key="start_date", label="Start", filter_type="date"),
            ReportFilterSpec(key="end_date", label="End", filter_type="date"),
            ReportFilterSpec(key="account_ids", label="Accounts", filter_type="account_multi"),
            ReportFilterSpec(
                key="method",
                label="Method",
                filter_type="select",
                default="fifo",
                options=({"value": "fifo", "label": "FIFO"}, {"value": "lifo", "label": "LIFO"}),
            ),
            ReportFilterSpec(key="flag", label="Flag", filter_type="boolean", default=False),
            ReportFilterSpec(
                key="threshold",
                label="Threshold",
                filter_type="number",
                default=0.0,
                min_value=0.0,
                max_value=1000.0,
            ),
            ReportFilterSpec(key="note", label="Note", filter_type="text", default=""),
        ),
        runner=_dummy_runner,
    )

    clean = validate_and_normalize_report_filters(
        rep,
        {
            "calendar_year": 2025,
            "start_date": "2025-01-01",
            "end_date": "2025-12-31",
            "account_ids": [3, 1, 3],
            "method": "lifo",
            "flag": "true",
            "threshold": 250,
            "note": "  hello  ",
        },
    )
    assert clean == {
        "calendar_year": "2025",
        "start_date": "2025-01-01",
        "end_date": "2025-12-31",
        "account_ids": [3, 1],
        "method": "lifo",
        "flag": True,
        "threshold": 250.0,
        "note": "hello",
    }

    with pytest.raises(ValueError, match="Unknown filter key"):
        validate_and_normalize_report_filters(rep, {"bogus": 1})
    with pytest.raises(ValueError, match="cannot be after end_date"):
        validate_and_normalize_report_filters(
            rep, {"start_date": "2026-05-01", "end_date": "2026-04-01"}
        )
    with pytest.raises(ValueError, match="not a valid calendar date"):
        validate_and_normalize_report_filters(rep, {"start_date": "2026-02-30"})
    with pytest.raises(ValueError, match="must be finite"):
        validate_and_normalize_report_filters(rep, {"threshold": float("nan")})
    with pytest.raises(ValueError, match="not bool"):
        validate_and_normalize_report_filters(rep, {"threshold": True})
    with pytest.raises(ValueError, match="cannot be a boolean"):
        validate_and_normalize_report_filters(rep, {"calendar_year": True})
    with pytest.raises(ValueError, match="must be one of"):
        validate_and_normalize_report_filters(rep, {"method": "invalid_opt"})
    with pytest.raises(ValueError, match="must be > 0"):
        validate_and_normalize_report_filters(rep, {"account_ids": [0]})


def test_csv_export_sanitization_none_money_and_totals_match() -> None:
    assert sanitize_csv_text_cell("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert sanitize_csv_text_cell("+cmd") == "'+cmd"
    assert sanitize_csv_text_cell("-100") == "'-100"
    assert sanitize_csv_text_cell("@evil") == "'@evil"
    assert sanitize_csv_text_cell("  =1+1") == "'  =1+1"
    assert sanitize_csv_text_cell("Normal Ticker") == "Normal Ticker"
    assert sanitize_csv_text_cell(None) == ""

    rep = ReportDefinition(
        report_id="csv_check",
        title="CSV Check",
        subtitle="Sub",
        columns=(
            ReportColumnSpec(key="account", label="Account", col_type="text"),
            ReportColumnSpec(key="price_paid", label="Price Paid", col_type="currency", align="right"),
            ReportColumnSpec(key="price_sold", label="Price Sold", col_type="currency", align="right"),
            ReportColumnSpec(key="gain_loss", label="Gain / Loss", col_type="currency", align="right"),
            ReportColumnSpec(key="internal_only", label="Hidden", col_type="text", include_in_csv=False),
        ),
        runner=_dummy_runner,
    )
    result = {
        "rows": [
            {
                "account": '=HYPERLINK("http://evil")',
                "price_paid": 100.0,
                "price_sold": 150.25,
                "gain_loss": 50.25,
                "internal_only": "secret",
            },
            {
                "account": "Roth IRA",
                "price_paid": None,
                "price_sold": 200.0,
                "gain_loss": None,
                "internal_only": "secret",
            },
        ],
        "subtotals": [
            {"label": "Taxable", "price_paid": 100.0, "price_sold": 150.25, "gain_loss": 50.25},
        ],
        "totals": {"label": "Grand Total", "price_paid": 100.0, "price_sold": 350.25, "gain_loss": 50.25},
    }
    csv_text = export_report_csv(rep, result)
    assert "Hidden" not in csv_text
    assert "secret" not in csv_text
    parsed = list(csv.reader(io.StringIO(csv_text)))
    assert parsed[0] == ["Account", "Price Paid", "Price Sold", "Gain / Loss"]
    assert parsed[1] == ['\'=HYPERLINK("http://evil")', "100.00", "150.25", "50.25"]
    assert parsed[2] == ["Roth IRA", "", "200.00", ""]
    assert parsed[3] == ["Subtotal — Taxable", "100.00", "150.25", "50.25"]
    assert parsed[4] == ["Grand Total", "100.00", "350.25", "50.25"]


def test_builtin_report_discovery_and_lookup() -> None:
    snap = discover_reports()
    assert snap.ordered_ids == (
        "spending_by_category",
        "cash_flow_by_period",
        "payee_summary",
        "tax_deductions_and_contributions",
        "capital_gains",
    )
    cg = get_report_by_id("capital_gains")
    assert cg.module_relpath == "ebenezer/reports/builtin/capital_gains.py"
    meta = cg.to_metadata_dict()
    assert "source" not in meta
    assert "custom_filename" not in meta

    with pytest.raises(LookupError, match="Unknown report_id"):
        get_report_by_id("unknown_report")


def test_reports_static_ast_hygiene() -> None:
    assert not (REPO_ROOT / "ebenezer" / "custom").exists()

    for py_path in sorted((REPO_ROOT / "ebenezer" / "reports").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "__file__":
                raise AssertionError(f"Raw __file__ forbidden in {py_path}:{node.lineno}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "get_bundle_package_dir":
                    raise AssertionError(
                        f"get_bundle_package_dir() forbidden in {py_path}:{node.lineno}"
                    )
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Import):
                        for alias in sub.names:
                            if alias.name.startswith("ebenezer"):
                                raise AssertionError(
                                    f"Deferred import forbidden in {py_path}:{sub.lineno}"
                                )
                    elif isinstance(sub, ast.ImportFrom) and (sub.module or "").startswith("ebenezer"):
                        raise AssertionError(
                            f"Deferred import forbidden in {py_path}:{sub.lineno}"
                        )
