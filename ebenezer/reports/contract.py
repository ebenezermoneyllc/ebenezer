"""
Declarative Python Report Contract, Visual Token Validation, Filter Normalization & CSV Serializer.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
import io
import math
import numbers
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ebenezer.text_keys import sanitize_csv_text_cell
from ebenezer.viz_config import (
    ASSET_CLASS_TOKENS,
    CASH_FLOW_TOKENS,
    CONE_TOKENS,
    SEMANTIC_TOKENS,
    STRATEGY_SLOT_TOKENS,
    TAX_BUCKET_TOKENS,
    build_viz_config_payload,
)

VALID_DISPLAY_MODES: Tuple[str, ...] = ("table", "chart", "both")
VALID_FILTER_TYPES: Tuple[str, ...] = (
    "calendar_year",
    "date",
    "account_multi",
    "select",
    "boolean",
    "number",
    "text",
)
VALID_COLUMN_TYPES: Tuple[str, ...] = (
    "text",
    "date",
    "currency",
    "number",
    "percent",
    "badge",
    "flag",
)
VALID_CHART_TYPES: Tuple[str, ...] = ("bar", "grouped_bar", "stacked_bar", "line", "pie")
VALID_VIZ_GROUPS: Tuple[str, ...] = (
    "semantic",
    "tax_buckets",
    "asset_classes",
    "cash_flow",
    "strategy_slots",
    "wealth_cone",
    "cones",
)
VALID_CHART_Y_FORMATS: Tuple[str, ...] = ("currency", "number", "percent")

VALID_REPORT_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
VALID_FILTER_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

DEFAULT_REPORT_TEXT_MAX_LEN = 200
DEFAULT_MIN_YEAR = 1900
DEFAULT_MAX_YEAR = 2200

_VIZ_GROUP_TABLES: Dict[str, Mapping[str, Any]] = {
    "semantic": SEMANTIC_TOKENS,
    "tax_buckets": TAX_BUCKET_TOKENS,
    "asset_classes": ASSET_CLASS_TOKENS,
    "cash_flow": CASH_FLOW_TOKENS,
    "strategy_slots": STRATEGY_SLOT_TOKENS,
    "wealth_cone": CONE_TOKENS,
    "cones": CONE_TOKENS,
}


def canonical_viz_group_key(viz_group: str) -> str:
    """Maps a declarative `viz_group` to its canonical `WC.viz()` payload key."""
    clean = str(viz_group or "").strip()
    if clean not in VALID_VIZ_GROUPS:
        raise ValueError(
            f"Unknown viz_group {viz_group!r}; expected one of {VALID_VIZ_GROUPS}."
        )
    if clean == "cones":
        return "wealth_cone"
    return clean


def resolve_viz_color(viz_group: str, viz_token: str) -> str:
    """
    Resolves `(viz_group, viz_token)` strictly against `ebenezer/viz_config.py` tokens.
    Raises `ValueError` on unknown groups, unknown tokens, or non-hex values.
    """
    group_key = str(viz_group or "").strip()
    token_key = str(viz_token or "").strip()
    if group_key not in _VIZ_GROUP_TABLES:
        raise ValueError(
            f"Unknown viz_group {viz_group!r}; expected one of {VALID_VIZ_GROUPS}."
        )

    payload_snapshot = build_viz_config_payload()
    canonical_group = canonical_viz_group_key(group_key)
    table = _VIZ_GROUP_TABLES[group_key]
    if token_key not in table:
        raise ValueError(
            f"Unknown viz_token {viz_token!r} in viz_group {viz_group!r}."
        )
    resolved = table[token_key]
    if not isinstance(resolved, str) or not _HEX_COLOR_RE.match(resolved.strip()):
        raise ValueError(
            f"Token ({viz_group!r}, {viz_token!r}) resolved to non-hex value {resolved!r}."
        )

    if canonical_group == "strategy_slots":
        if resolved not in payload_snapshot["strategy_slots"]:
            raise ValueError(f"Strategy slot token {viz_token!r} out of sync with viz_config payload.")
    elif payload_snapshot.get(canonical_group, {}).get(token_key) != resolved:
        raise ValueError(
            f"Token ({viz_group!r}, {viz_token!r}) out of sync with build_viz_config_payload()."
        )
    return resolved


@dataclass(frozen=True)
class ReportFilterSpec:
    """Declarative definition of a user-configurable report filter."""

    key: str
    label: str
    filter_type: str
    default: Any = None
    options: Tuple[Dict[str, str], ...] = ()
    placeholder: str = ""
    help_text: str = ""
    required: bool = False
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    include_closed_accounts: bool = True
    allowed_account_types: Tuple[str, ...] = ()
    default_account_types: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not VALID_FILTER_KEY_RE.match(self.key):
            raise ValueError(
                f"Invalid filter key {self.key!r}; expected lowercase snake_case identifier."
            )
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"Filter '{self.key}' requires a non-empty label.")
        if self.filter_type not in VALID_FILTER_TYPES:
            raise ValueError(
                f"Filter '{self.key}' has invalid filter_type {self.filter_type!r}; "
                f"expected one of {VALID_FILTER_TYPES}."
            )
        for bound_name, bound_val in (("min_value", self.min_value), ("max_value", self.max_value)):
            if bound_val is not None:
                if isinstance(bound_val, bool) or not isinstance(bound_val, numbers.Real):
                    raise ValueError(f"Filter '{self.key}' {bound_name} must be a finite number.")
                if not math.isfinite(float(bound_val)):
                    raise ValueError(f"Filter '{self.key}' {bound_name} must be finite.")
        if (
            self.min_value is not None
            and self.max_value is not None
            and float(self.min_value) > float(self.max_value)
        ):
            raise ValueError(f"Filter '{self.key}' min_value cannot exceed max_value.")
        for opt in self.options:
            if not isinstance(opt, Mapping) or "value" not in opt or "label" not in opt:
                raise ValueError(
                    f"Filter '{self.key}' options entries must be dicts with 'value' and 'label'."
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "filter_type": self.filter_type,
            "default": self.default,
            "options": [dict(opt) for opt in self.options],
            "placeholder": self.placeholder,
            "help_text": self.help_text,
            "required": self.required,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "include_closed_accounts": self.include_closed_accounts,
            "allowed_account_types": list(self.allowed_account_types),
            "default_account_types": list(self.default_account_types),
        }


@dataclass(frozen=True)
class ReportColumnSpec:
    """Declarative table and CSV column definition."""

    key: str
    label: str
    col_type: str = "text"
    align: str = "left"
    include_in_csv: bool = True
    sortable: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("ReportColumnSpec.key must be non-empty.")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"Column '{self.key}' requires a non-empty label.")
        if self.col_type not in VALID_COLUMN_TYPES:
            raise ValueError(
                f"Column '{self.key}' has invalid col_type {self.col_type!r}; "
                f"expected one of {VALID_COLUMN_TYPES}."
            )
        if self.align not in ("left", "right"):
            raise ValueError(f"Column '{self.key}' align must be 'left' or 'right'.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "col_type": self.col_type,
            "align": self.align,
            "include_in_csv": self.include_in_csv,
            "sortable": self.sortable,
        }


@dataclass(frozen=True)
class ReportChartSeriesSpec:
    """Declarative chart series bound strictly to an `ebenezer/viz_config.py` color token."""

    key: str
    label: str
    viz_group: str
    viz_token: str
    stack_group: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("ReportChartSeriesSpec.key must be non-empty.")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"Chart series '{self.key}' requires a non-empty label.")
        resolve_viz_color(self.viz_group, self.viz_token)

    def to_dict(self) -> Dict[str, Any]:
        color_hex = resolve_viz_color(self.viz_group, self.viz_token)
        return {
            "key": self.key,
            "label": self.label,
            "viz_group": canonical_viz_group_key(self.viz_group),
            "viz_token": self.viz_token,
            "color": color_hex,
            "stack_group": self.stack_group,
        }


@dataclass(frozen=True)
class ReportChartSpec:
    """Declarative chart payload specification validated against `viz_config.py` tokens."""

    chart_id: str
    title: str
    chart_type: str
    allowed_chart_types: Tuple[str, ...]
    x_key: str
    y_format: str = "currency"
    x_title: str = ""
    y_title: str = ""
    series: Tuple[ReportChartSeriesSpec, ...] = ()
    data_rows: Tuple[Dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.chart_id, str) or not self.chart_id.strip():
            raise ValueError("ReportChartSpec.chart_id must be non-empty.")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError(f"Chart '{self.chart_id}' requires a non-empty title.")
        if not self.allowed_chart_types:
            raise ValueError(f"Chart '{self.chart_id}' allowed_chart_types cannot be empty.")
        for ct in self.allowed_chart_types:
            if ct not in VALID_CHART_TYPES:
                raise ValueError(f"Chart '{self.chart_id}' has unsupported chart type {ct!r}.")
        if self.chart_type not in self.allowed_chart_types:
            raise ValueError(
                f"Chart '{self.chart_id}' chart_type {self.chart_type!r} must be in {self.allowed_chart_types}."
            )
        if self.y_format not in VALID_CHART_Y_FORMATS:
            raise ValueError(
                f"Chart '{self.chart_id}' y_format {self.y_format!r} must be in {VALID_CHART_Y_FORMATS}."
            )
        if not isinstance(self.x_key, str) or not self.x_key.strip():
            raise ValueError(f"Chart '{self.chart_id}' x_key must be non-empty.")
        for s in self.series:
            if not isinstance(s, ReportChartSeriesSpec):
                raise TypeError("ReportChartSpec.series items must be ReportChartSeriesSpec.")
        for idx, row in enumerate(self.data_rows):
            if not isinstance(row, Mapping):
                raise TypeError(f"Chart '{self.chart_id}' data_rows[{idx}] must be a mapping.")
            for k, v in row.items():
                if isinstance(v, float) and not math.isfinite(v):
                    raise ValueError(
                        f"Chart '{self.chart_id}' data_rows[{idx}][{k!r}] must be finite."
                    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chart_id": self.chart_id,
            "title": self.title,
            "chart_type": self.chart_type,
            "allowed_chart_types": list(self.allowed_chart_types),
            "x_key": self.x_key,
            "y_format": self.y_format,
            "x_title": self.x_title,
            "y_title": self.y_title,
            "series": [s.to_dict() for s in self.series],
            "data_rows": [dict(r) for r in self.data_rows],
        }


@dataclass(frozen=True)
class ReportExecutionResult:
    """Structured output returned by running a `ReportDefinition`."""

    report_id: str
    columns: List[Dict[str, Any]]
    rows: List[Dict[str, Any]]
    subtotals: List[Dict[str, Any]]
    totals: Dict[str, Any]
    summary_cards: List[Dict[str, Any]]
    warnings: List[Dict[str, Any]]
    charts: List[Dict[str, Any]]
    applied_filters: Dict[str, Any]
    notice: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "columns": [dict(c) for c in self.columns],
            "rows": [dict(r) for r in self.rows],
            "subtotals": [dict(s) for s in self.subtotals],
            "totals": dict(self.totals),
            "summary_cards": [dict(c) for c in self.summary_cards],
            "warnings": [dict(w) for w in self.warnings],
            "charts": [dict(c) for c in self.charts],
            "applied_filters": dict(self.applied_filters),
            "notice": self.notice,
        }


@dataclass(frozen=True)
class ReportDefinition:
    """Declarative specification for a built-in or custom user report."""

    report_id: str
    title: str
    subtitle: str
    runner: Callable[[Dict[str, Any], Optional[Path]], Any]
    category: str = "Tax & Ledger"
    description: str = ""
    notice: str = ""
    filters: Tuple[ReportFilterSpec, ...] = ()
    columns: Tuple[ReportColumnSpec, ...] = ()
    default_display_mode: str = "table"
    default_chart_type: str = "grouped_bar"
    allowed_chart_types: Tuple[str, ...] = ("bar", "grouped_bar", "stacked_bar", "line", "pie")
    supports_csv: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.report_id, str) or not VALID_REPORT_ID_RE.match(self.report_id):
            raise ValueError(
                f"Invalid report_id {self.report_id!r}; must match ^[a-z][a-z0-9_]{{1,63}}$."
            )
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError(f"Report '{self.report_id}' requires a non-empty title.")
        if not isinstance(self.subtitle, str):
            raise ValueError(f"Report '{self.report_id}' subtitle must be a string.")
        if not callable(self.runner):
            raise TypeError(f"Report '{self.report_id}' runner must be callable.")
        if self.default_display_mode not in VALID_DISPLAY_MODES:
            raise ValueError(
                f"Report '{self.report_id}' default_display_mode {self.default_display_mode!r} "
                f"must be one of {VALID_DISPLAY_MODES}."
            )
        if not self.allowed_chart_types:
            raise ValueError(f"Report '{self.report_id}' allowed_chart_types cannot be empty.")
        for ct in self.allowed_chart_types:
            if ct not in VALID_CHART_TYPES:
                raise ValueError(
                    f"Report '{self.report_id}' has invalid chart type {ct!r} in allowed_chart_types."
                )
        if self.default_chart_type not in self.allowed_chart_types:
            raise ValueError(
                f"Report '{self.report_id}' default_chart_type {self.default_chart_type!r} "
                f"must be in allowed_chart_types {self.allowed_chart_types}."
            )

        seen_filter_keys: set[str] = set()
        for f in self.filters:
            if not isinstance(f, ReportFilterSpec):
                raise TypeError(f"Report '{self.report_id}' filters must be ReportFilterSpec instances.")
            if f.key in seen_filter_keys:
                raise ValueError(f"Report '{self.report_id}' has duplicate filter key '{f.key}'.")
            seen_filter_keys.add(f.key)

        seen_col_keys: set[str] = set()
        for c in self.columns:
            if not isinstance(c, ReportColumnSpec):
                raise TypeError(f"Report '{self.report_id}' columns must be ReportColumnSpec instances.")
            if c.key in seen_col_keys:
                raise ValueError(f"Report '{self.report_id}' has duplicate column key '{c.key}'.")
            seen_col_keys.add(c.key)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "title": self.title,
            "subtitle": self.subtitle,
            "category": self.category,
            "description": self.description,
            "notice": self.notice,
            "filters": [f.to_dict() for f in self.filters],
            "columns": [c.to_dict() for c in self.columns],
            "default_display_mode": self.default_display_mode,
            "default_chart_type": self.default_chart_type,
            "allowed_chart_types": list(self.allowed_chart_types),
            "supports_csv": self.supports_csv,
        }


def _validate_iso_date_str(raw: Any, field_name: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Filter '{field_name}' must be an ISO YYYY-MM-DD date string.")
    clean = raw.strip()
    if not _ISO_DATE_RE.match(clean):
        raise ValueError(f"Filter '{field_name}' must be formatted as YYYY-MM-DD; got {raw!r}.")
    try:
        date.fromisoformat(clean)
    except ValueError as exc:
        raise ValueError(f"Filter '{field_name}' is not a valid calendar date: {raw!r}.") from exc
    return clean


def _validate_single_filter_value(spec: ReportFilterSpec, raw: Any) -> Any:
    ftype = spec.filter_type

    if ftype == "calendar_year":
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if spec.required:
                raise ValueError(f"Filter '{spec.key}' is required.")
            return spec.default
        if isinstance(raw, bool):
            raise ValueError(f"Filter '{spec.key}' cannot be a boolean.")
        if isinstance(raw, str):
            clean = raw.strip().lower()
            if clean in ("all", "custom"):
                return clean
            if clean in ("last_12m", "ytd"):
                allowed_opt_vals = (
                    {str(opt["value"]).strip().lower() for opt in spec.options}
                    if spec.options
                    else set()
                )
                if not spec.options or clean in allowed_opt_vals:
                    return clean
                raise ValueError(
                    f"Filter '{spec.key}' does not allow {raw!r} for this report."
                )
            if not re.fullmatch(r"\d{4}", clean):
                raise ValueError(
                    f"Filter '{spec.key}' must be 'all', 'custom', 'last_12m', 'ytd', or a 4-digit year; got {raw!r}."
                )
            yr_int = int(clean)
        elif isinstance(raw, numbers.Integral):
            yr_int = int(raw)
        else:
            raise ValueError(f"Filter '{spec.key}' must be a 4-digit year, 'all', or 'custom'.")
        min_yr = int(spec.min_value) if spec.min_value is not None else DEFAULT_MIN_YEAR
        max_yr = int(spec.max_value) if spec.max_value is not None else DEFAULT_MAX_YEAR
        if not (min_yr <= yr_int <= max_yr):
            raise ValueError(
                f"Filter '{spec.key}' year {yr_int} must be between {min_yr} and {max_yr}."
            )
        return str(yr_int)

    if ftype == "date":
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if spec.required:
                raise ValueError(f"Filter '{spec.key}' is required.")
            return None
        return _validate_iso_date_str(raw, spec.key)

    if ftype == "account_multi":
        if raw is None:
            if spec.required:
                raise ValueError(f"Filter '{spec.key}' is required.")
            return None
        if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple, set)):
            raise ValueError(f"Filter '{spec.key}' must be a list of positive integer account IDs.")
        clean_ids: List[int] = []
        seen_ids: set[int] = set()
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, numbers.Integral):
                raise ValueError(
                    f"Filter '{spec.key}' account IDs must be integers; got {item!r}."
                )
            aid = int(item)
            if aid <= 0:
                raise ValueError(f"Filter '{spec.key}' account IDs must be > 0; got {aid}.")
            if aid not in seen_ids:
                seen_ids.add(aid)
                clean_ids.append(aid)
        if spec.required and not clean_ids:
            raise ValueError(f"Filter '{spec.key}' requires at least one account ID.")
        return clean_ids

    if ftype == "select":
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if spec.required and spec.default is None:
                raise ValueError(f"Filter '{spec.key}' is required.")
            val = spec.default
        else:
            if isinstance(raw, bool):
                raise ValueError(f"Filter '{spec.key}' cannot be a boolean.")
            val = str(raw).strip()
        if val is not None and spec.options:
            allowed_vals = {str(opt["value"]) for opt in spec.options}
            if str(val) not in allowed_vals:
                raise ValueError(
                    f"Filter '{spec.key}' value {val!r} must be one of {sorted(allowed_vals)}."
                )
        return val

    if ftype == "boolean":
        if raw is None:
            if spec.required and spec.default is None:
                raise ValueError(f"Filter '{spec.key}' is required.")
            return bool(spec.default) if spec.default is not None else False
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
        if isinstance(raw, numbers.Integral) and int(raw) in (0, 1):
            return bool(int(raw))
        raise ValueError(f"Filter '{spec.key}' must be a boolean; got {raw!r}.")

    if ftype == "number":
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if spec.required and spec.default is None:
                raise ValueError(f"Filter '{spec.key}' is required.")
            return spec.default
        if isinstance(raw, bool):
            raise ValueError(f"Filter '{spec.key}' must be a finite number, not bool.")
        if isinstance(raw, str):
            try:
                num_val = float(raw.strip())
            except ValueError as exc:
                raise ValueError(f"Filter '{spec.key}' must be numeric; got {raw!r}.") from exc
        elif isinstance(raw, numbers.Real):
            num_val = float(raw)
        else:
            raise ValueError(f"Filter '{spec.key}' must be a finite number; got {raw!r}.")
        if not math.isfinite(num_val):
            raise ValueError(f"Filter '{spec.key}' must be finite; got {raw!r}.")
        if spec.min_value is not None and num_val < float(spec.min_value):
            raise ValueError(
                f"Filter '{spec.key}' ({num_val}) must be >= {spec.min_value}."
            )
        if spec.max_value is not None and num_val > float(spec.max_value):
            raise ValueError(
                f"Filter '{spec.key}' ({num_val}) must be <= {spec.max_value}."
            )
        return num_val

    # ftype == "text"
    if raw is None:
        if spec.required and not spec.default:
            raise ValueError(f"Filter '{spec.key}' is required.")
        return "" if spec.default is None else str(spec.default)
    if not isinstance(raw, str):
        raise ValueError(f"Filter '{spec.key}' must be a text string.")
    clean_text = raw.strip()
    if spec.required and not clean_text:
        raise ValueError(f"Filter '{spec.key}' cannot be empty.")
    max_len = int(spec.max_value) if spec.max_value is not None else DEFAULT_REPORT_TEXT_MAX_LEN
    if len(clean_text) > max_len:
        raise ValueError(
            f"Filter '{spec.key}' exceeds maximum length of {max_len} characters."
        )
    return clean_text


def validate_and_normalize_report_filters(
    report_def: ReportDefinition,
    raw_filters: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validates user-supplied filter values against `report_def.filters`, rejecting unknown keys,
    non-finite numbers, invalid ISO dates, `start_date > end_date`, and out-of-range options.
    """
    if raw_filters is None:
        incoming: Mapping[str, Any] = {}
    elif isinstance(raw_filters, Mapping):
        incoming = raw_filters
    else:
        raise ValueError("filters must be a JSON object / mapping.")

    spec_by_key = {f.key: f for f in report_def.filters}
    unknown_keys = sorted(set(incoming.keys()) - set(spec_by_key.keys()))
    if unknown_keys:
        raise ValueError(f"Unknown filter key(s) for report '{report_def.report_id}': {unknown_keys}.")

    normalized: Dict[str, Any] = {}
    for spec in report_def.filters:
        if spec.key in incoming:
            normalized[spec.key] = _validate_single_filter_value(spec, incoming[spec.key])
        else:
            normalized[spec.key] = _validate_single_filter_value(spec, spec.default)

    cal_spec = spec_by_key.get("calendar_year")
    raw_cal_in = incoming.get("calendar_year") if "calendar_year" in incoming else None
    cal_was_omitted = raw_cal_in is None or (
        isinstance(raw_cal_in, str) and not raw_cal_in.strip()
    )
    if (
        cal_spec is not None
        and cal_was_omitted
        and (normalized.get("start_date") is not None or normalized.get("end_date") is not None)
    ):
        allowed_cal = (
            {str(opt["value"]).strip().lower() for opt in cal_spec.options}
            if cal_spec.options
            else set()
        )
        if not cal_spec.options or "custom" in allowed_cal:
            normalized["calendar_year"] = "custom"

    start_val = normalized.get("start_date")
    end_val = normalized.get("end_date")
    if isinstance(start_val, str) and isinstance(end_val, str) and start_val > end_val:
        raise ValueError(f"start_date ({start_val}) cannot be after end_date ({end_val}).")

    return normalized


def _format_csv_cell(val: Any, col_type: str) -> str:
    if val is None or val == "":
        return ""
    if col_type == "currency":
        if isinstance(val, bool) or not isinstance(val, numbers.Real):
            return sanitize_csv_text_cell(val)
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite currency value in CSV export: {val!r}")
        return f"{fv:.2f}"
    if col_type == "number":
        if isinstance(val, bool) or not isinstance(val, numbers.Real):
            return sanitize_csv_text_cell(val)
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite numeric value in CSV export: {val!r}")
        if isinstance(val, numbers.Integral):
            return str(int(val))
        return f"{fv:.6f}".rstrip("0").rstrip(".") or "0"
    if col_type == "percent":
        if isinstance(val, bool) or not isinstance(val, numbers.Real):
            return sanitize_csv_text_cell(val)
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite percent value in CSV export: {val!r}")
        return f"{fv:.2f}%"
    if isinstance(val, (list, tuple)):
        joined = "; ".join(str(item) for item in val if item is not None and str(item) != "")
        return sanitize_csv_text_cell(joined)
    return sanitize_csv_text_cell(val)


def export_report_csv(
    report_def: ReportDefinition,
    result: Mapping[str, Any],
) -> str:
    """
    Serializes a report execution payload into UTF-8 CSV using formula-injection protection
    (`ebenezer.text_keys.sanitize_csv_text_cell`), blank `""` for missing/`None` currency cells,
    and appended subtotal and grand-total rows matching UI totals 1-to-1.
    """
    if not report_def.supports_csv:
        raise ValueError(f"Report '{report_def.report_id}' does not support CSV export.")

    csv_cols: List[Tuple[str, str, str]] = []
    if report_def.columns:
        for col in report_def.columns:
            if col.include_in_csv:
                csv_cols.append((col.key, col.label, col.col_type))
    else:
        for raw_col in result.get("columns") or []:
            if raw_col.get("include_in_csv", True):
                csv_cols.append(
                    (
                        str(raw_col["key"]),
                        str(raw_col.get("label") or raw_col["key"]),
                        str(raw_col.get("col_type") or "text"),
                    )
                )

    if not csv_cols:
        raise ValueError(f"Report '{report_def.report_id}' has no CSV-exportable columns.")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([sanitize_csv_text_cell(label) for _, label, _ in csv_cols])

    rows = result.get("rows") or []
    for row in rows:
        writer.writerow(
            [_format_csv_cell(row.get(col_key), col_type) for col_key, _, col_type in csv_cols]
        )

    subtotals = result.get("subtotals") or []
    for sub in subtotals:
        raw_label = str(sub.get("label") or "Subtotal")
        sub_label = raw_label if raw_label.lower().startswith("subtotal") else f"Subtotal — {raw_label}"
        sub_row: List[str] = [sanitize_csv_text_cell(sub_label)]
        for col_key, _, col_type in csv_cols[1:]:
            sub_row.append(_format_csv_cell(sub.get(col_key), col_type))
        writer.writerow(sub_row)

    totals = result.get("totals") or {}
    if totals and (rows or totals.get("transaction_count") or totals.get("price_sold") is not None):
        tot_label = str(totals.get("label") or "Grand Total")
        tot_row: List[str] = [sanitize_csv_text_cell(tot_label)]
        for col_key, _, col_type in csv_cols[1:]:
            tot_row.append(_format_csv_cell(totals.get(col_key), col_type))
        writer.writerow(tot_row)

    return buf.getvalue()
