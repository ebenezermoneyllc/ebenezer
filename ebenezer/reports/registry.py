"""
Built-In Declarative Report Discovery & Execution Registry.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ebenezer.reports.builtin import BUILTIN_REPORT_MODULES
from ebenezer.reports.contract import (
    ReportChartSpec,
    ReportDefinition,
    ReportExecutionResult,
    resolve_viz_color,
    validate_and_normalize_report_filters,
)


@dataclass(frozen=True)
class RegisteredReport:
    """Discovered built-in report entry paired with its module provenance."""

    definition: ReportDefinition
    module_name: str
    module_relpath: str

    def to_metadata_dict(self) -> Dict[str, Any]:
        meta = self.definition.to_metadata_dict()
        meta["module_name"] = self.module_name
        meta["module_relpath"] = self.module_relpath
        return meta


@dataclass(frozen=True)
class ReportRegistrySnapshot:
    """Immutable snapshot of discovered built-in reports."""

    reports: Dict[str, RegisteredReport]
    ordered_ids: Tuple[str, ...]


def _extract_reports_from_module(mod: Any, mod_label: str) -> List[ReportDefinition]:
    found: List[ReportDefinition] = []
    seen_ids: set[str] = set()

    def _add(item: Any) -> None:
        if not isinstance(item, ReportDefinition):
            raise TypeError(
                f"{mod_label} exported non-ReportDefinition object: {type(item).__name__}."
            )
        if item.report_id in seen_ids:
            raise ValueError(
                f"{mod_label} defines duplicate report_id '{item.report_id}'."
            )
        seen_ids.add(item.report_id)
        found.append(item)

    raw_single = getattr(mod, "REPORT", None)
    if raw_single is not None:
        _add(raw_single)

    raw_many = getattr(mod, "REPORTS", None)
    if raw_many is not None:
        if isinstance(raw_many, (str, bytes)):
            raise TypeError(f"{mod_label}.REPORTS must be a sequence of ReportDefinition objects.")
        for item in raw_many:
            _add(item)

    get_reports_fn = getattr(mod, "get_reports", None)
    if get_reports_fn is not None:
        if not callable(get_reports_fn):
            raise TypeError(f"{mod_label}.get_reports must be callable.")
        dynamic_items = get_reports_fn()
        if isinstance(dynamic_items, (str, bytes)):
            raise TypeError(
                f"{mod_label}.get_reports() must return a sequence of ReportDefinition objects."
            )
        for item in dynamic_items:
            _add(item)

    return found


def discover_reports() -> ReportRegistrySnapshot:
    """Discovers built-in reports declared in `BUILTIN_REPORT_MODULES`."""
    reports: Dict[str, RegisteredReport] = {}
    ordered_ids: List[str] = []

    for mod_name in BUILTIN_REPORT_MODULES:
        mod = importlib.import_module(mod_name)
        mod_stem = mod_name.rsplit(".", 1)[-1]
        mod_relpath = f"ebenezer/reports/builtin/{mod_stem}.py"
        for rep in _extract_reports_from_module(mod, mod_name):
            if rep.report_id in reports:
                raise ValueError(f"Duplicate built-in report_id '{rep.report_id}'.")
            reports[rep.report_id] = RegisteredReport(
                definition=rep,
                module_name=mod_name,
                module_relpath=mod_relpath,
            )
            ordered_ids.append(rep.report_id)

    return ReportRegistrySnapshot(
        reports=reports,
        ordered_ids=tuple(ordered_ids),
    )


def get_report_by_id(report_id: str) -> RegisteredReport:
    """Returns the `RegisteredReport` for `report_id`, raising `LookupError` if unknown."""
    clean_id = str(report_id or "").strip()
    snapshot = discover_reports()
    entry = snapshot.reports.get(clean_id)
    if entry is None:
        raise LookupError(f"Unknown report_id '{report_id}'.")
    return entry


def _normalize_chart_payloads(raw_charts: Any) -> List[Dict[str, Any]]:
    if not raw_charts:
        return []
    out: List[Dict[str, Any]] = []
    for ch in raw_charts:
        if isinstance(ch, ReportChartSpec):
            out.append(ch.to_dict())
            continue
        if not isinstance(ch, Mapping):
            raise TypeError(f"Chart entry must be a dict or ReportChartSpec, got {type(ch).__name__}.")
        chart_dict = dict(ch)
        series_out: List[Dict[str, Any]] = []
        for ser in chart_dict.get("series") or ():
            ser_dict = dict(ser)
            if "viz_group" in ser_dict and "viz_token" in ser_dict:
                ser_dict["color"] = resolve_viz_color(
                    str(ser_dict["viz_group"]),
                    str(ser_dict["viz_token"]),
                )
            else:
                raise ValueError("Report chart series must specify 'viz_group' and 'viz_token'.")
            series_out.append(ser_dict)
        chart_dict["series"] = series_out
        out.append(chart_dict)
    return out


def run_report_by_id(
    report_id: str,
    raw_filters: Optional[Mapping[str, Any]] = None,
    *,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Validates filter inputs, executes the report runner, validates chart token hygiene,
    and returns a normalized `ReportExecutionResult`-shaped payload dictionary.
    """
    entry = get_report_by_id(report_id)
    report_def = entry.definition
    validated_filters = validate_and_normalize_report_filters(report_def, raw_filters)
    raw_result = report_def.runner(validated_filters, db_path)
    if isinstance(raw_result, ReportExecutionResult):
        payload = raw_result.to_dict()
    elif isinstance(raw_result, Mapping):
        payload = dict(raw_result)
    else:
        raise TypeError(
            f"Report '{report_def.report_id}' runner must return a dict or ReportExecutionResult."
        )

    payload.setdefault("report_id", report_def.report_id)
    payload.setdefault("columns", [c.to_dict() for c in report_def.columns])
    payload.setdefault("rows", [])
    payload.setdefault("subtotals", [])
    payload.setdefault("totals", {})
    payload.setdefault("summary_cards", [])
    payload.setdefault("warnings", [])
    payload["charts"] = _normalize_chart_payloads(payload.get("charts"))
    payload.setdefault("applied_filters", validated_filters)
    payload.setdefault("notice", report_def.notice)
    return payload


__all__ = [
    "RegisteredReport",
    "ReportRegistrySnapshot",
    "discover_reports",
    "get_report_by_id",
    "run_report_by_id",
]
