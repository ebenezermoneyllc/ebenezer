"""
Declarative Built-In Reports Package for Ebenezer Money.
"""

from __future__ import annotations

from ebenezer.reports.contract import (
    VALID_CHART_TYPES,
    VALID_CHART_Y_FORMATS,
    VALID_COLUMN_TYPES,
    VALID_DISPLAY_MODES,
    VALID_FILTER_TYPES,
    VALID_VIZ_GROUPS,
    ReportChartSeriesSpec,
    ReportChartSpec,
    ReportColumnSpec,
    ReportDefinition,
    ReportExecutionResult,
    ReportFilterSpec,
    canonical_viz_group_key,
    export_report_csv,
    resolve_viz_color,
    validate_and_normalize_report_filters,
)
from ebenezer.reports.registry import (
    RegisteredReport,
    ReportRegistrySnapshot,
    discover_reports,
    get_report_by_id,
    run_report_by_id,
)

__all__ = [
    "RegisteredReport",
    "ReportChartSeriesSpec",
    "ReportChartSpec",
    "ReportColumnSpec",
    "ReportDefinition",
    "ReportExecutionResult",
    "ReportFilterSpec",
    "ReportRegistrySnapshot",
    "VALID_CHART_TYPES",
    "VALID_CHART_Y_FORMATS",
    "VALID_COLUMN_TYPES",
    "VALID_DISPLAY_MODES",
    "VALID_FILTER_TYPES",
    "VALID_VIZ_GROUPS",
    "canonical_viz_group_key",
    "discover_reports",
    "export_report_csv",
    "get_report_by_id",
    "resolve_viz_color",
    "run_report_by_id",
    "validate_and_normalize_report_filters",
]
