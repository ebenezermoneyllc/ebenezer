"""
SQLite WAL Repository for Built-In Report Presets (`report_configs`).

Provides atomic row-level reads, upserts, and deletes under `DB_WRITE_LOCK`, optimistic
concurrency (`expected_version` -> `ConflictError`), strict finite JSON validation, and
`state_revision` bumping.
"""

import json
import numbers
from pathlib import Path
import sqlite3
from typing import Any, Dict, Mapping, Optional, Union

from ebenezer.db.backup_validators import parse_strict_json_str
from ebenezer.db.connection import (
    REPORT_ID_RE,
    VALID_REPORT_CHART_TYPES,
    VALID_REPORT_DISPLAY_MODES,
    ConflictError,
    bump_state_revision,
    get_db_connection,
    utc_now_iso,
    validate_report_chart_type,
    validate_report_display_mode,
    validate_report_id,
)

__all__ = [
    "REPORT_ID_RE",
    "VALID_REPORT_CHART_TYPES",
    "VALID_REPORT_DISPLAY_MODES",
    "delete_report_config",
    "get_report_config",
    "list_report_configs",
    "upsert_report_config",
    "validate_report_chart_type",
    "validate_report_display_mode",
    "validate_report_id",
]

_CONFIG_SELECT_COLS = (
    "report_id, is_hidden, default_display_mode, default_chart_type, "
    "saved_filters_json, sort_order, version, updated_at"
)


def _validate_expected_version(expected_version: Any) -> Optional[int]:
    if expected_version is None:
        return None
    if isinstance(expected_version, bool) or not isinstance(expected_version, numbers.Integral):
        raise ValueError("expected_version must be an integer >= 1.")
    ver = int(expected_version)
    if ver < 1:
        raise ValueError("expected_version must be an integer >= 1.")
    return ver


def _serialize_strict_json_mapping(raw_mapping: Any, field_name: str) -> str:
    if not isinstance(raw_mapping, Mapping):
        raise ValueError(f"{field_name} must be a JSON object mapping.")
    try:
        return json.dumps(dict(raw_mapping), allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain finite JSON-serializable values: {exc}") from exc


def _parse_strict_json_object(raw_json: Any, context_label: str) -> Dict[str, Any]:
    if not isinstance(raw_json, str):
        raise ValueError(f"{context_label} must be a JSON string.")
    try:
        parsed = parse_strict_json_str(raw_json)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{context_label} contains invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{context_label} must decode to a JSON object.")
    return parsed


def _hydrate_config_row(row: sqlite3.Row) -> Dict[str, Any]:
    report_id = str(row["report_id"])
    saved_filters = _parse_strict_json_object(
        row["saved_filters_json"],
        f"report_configs({report_id}).saved_filters_json",
    )
    return {
        "report_id": report_id,
        "is_hidden": bool(row["is_hidden"]),
        "default_display_mode": str(row["default_display_mode"]),
        "default_chart_type": str(row["default_chart_type"]),
        "saved_filters": saved_filters,
        "sort_order": int(row["sort_order"]),
        "version": int(row["version"]),
        "updated_at": str(row["updated_at"]),
    }


def list_report_configs(
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Returns all `report_configs` rows keyed by `report_id`."""
    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            f"SELECT {_CONFIG_SELECT_COLS} FROM report_configs ORDER BY sort_order ASC, report_id ASC"
        ).fetchall()
        out: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            hydrated = _hydrate_config_row(row)
            out[hydrated["report_id"]] = hydrated
        return out


def get_report_config(
    report_id: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
    """Returns a single `report_configs` row for `report_id`, or `None` if absent."""
    clean_id = validate_report_id(report_id)
    with get_db_connection(db_path=db_path, write=False) as conn:
        row = conn.execute(
            f"SELECT {_CONFIG_SELECT_COLS} FROM report_configs WHERE report_id = ?",
            (clean_id,),
        ).fetchone()
        return _hydrate_config_row(row) if row is not None else None


def upsert_report_config(
    report_id: str,
    *,
    is_hidden: Optional[bool] = None,
    default_display_mode: Optional[str] = None,
    default_chart_type: Optional[str] = None,
    saved_filters: Optional[Mapping[str, Any]] = None,
    sort_order: Optional[int] = None,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Atomically inserts or updates a `report_configs` row under `DB_WRITE_LOCK`.
    Enforces `expected_version` (`None` required when row does not yet exist; matching
    integer on updates -> `ConflictError`), increments `version`, and bumps `state_revision`.
    """
    clean_id = validate_report_id(report_id)
    exp_ver = _validate_expected_version(expected_version)

    hidden_int: Optional[int] = None
    if is_hidden is not None:
        if isinstance(is_hidden, bool):
            hidden_int = 1 if is_hidden else 0
        elif isinstance(is_hidden, numbers.Integral) and int(is_hidden) in (0, 1):
            hidden_int = int(is_hidden)
        else:
            raise ValueError("is_hidden must be a boolean or 0/1.")

    mode_clean = (
        validate_report_display_mode(default_display_mode)
        if default_display_mode is not None
        else None
    )
    chart_clean = (
        validate_report_chart_type(default_chart_type)
        if default_chart_type is not None
        else None
    )
    filters_json = (
        _serialize_strict_json_mapping(saved_filters, "saved_filters")
        if saved_filters is not None
        else None
    )

    sort_order_int: Optional[int] = None
    if sort_order is not None:
        if isinstance(sort_order, bool) or not isinstance(sort_order, numbers.Integral):
            raise ValueError("sort_order must be an integer between 0 and 10000.")
        sort_order_int = int(sort_order)
        if sort_order_int < 0 or sort_order_int > 10000:
            raise ValueError("sort_order must be between 0 and 10000.")

    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        existing = conn.execute(
            f"SELECT {_CONFIG_SELECT_COLS} FROM report_configs WHERE report_id = ?",
            (clean_id,),
        ).fetchone()

        if existing is None:
            if exp_ver is not None:
                raise ConflictError(
                    f"Version conflict on report_configs({clean_id}): "
                    f"expected version {exp_ver}, but no config row exists yet."
                )
            conn.execute(
                """
                INSERT INTO report_configs (
                    report_id, is_hidden, default_display_mode, default_chart_type,
                    saved_filters_json, sort_order, version, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    clean_id,
                    hidden_int if hidden_int is not None else 0,
                    mode_clean if mode_clean is not None else "table",
                    chart_clean if chart_clean is not None else "grouped_bar",
                    filters_json if filters_json is not None else "{}",
                    sort_order_int if sort_order_int is not None else 100,
                    now,
                ),
            )
        else:
            curr_ver = int(existing["version"])
            if exp_ver is not None and curr_ver != exp_ver:
                raise ConflictError(
                    f"Version conflict on report_configs({clean_id}): "
                    f"expected {exp_ver}, found {curr_ver}."
                )
            conn.execute(
                """
                UPDATE report_configs
                SET is_hidden = ?,
                    default_display_mode = ?,
                    default_chart_type = ?,
                    saved_filters_json = ?,
                    sort_order = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE report_id = ?
                """,
                (
                    hidden_int if hidden_int is not None else int(existing["is_hidden"]),
                    mode_clean if mode_clean is not None else str(existing["default_display_mode"]),
                    chart_clean if chart_clean is not None else str(existing["default_chart_type"]),
                    filters_json if filters_json is not None else str(existing["saved_filters_json"]),
                    sort_order_int if sort_order_int is not None else int(existing["sort_order"]),
                    now,
                    clean_id,
                ),
            )

        bump_state_revision("upsert_report_config", conn=conn)
        row = conn.execute(
            f"SELECT {_CONFIG_SELECT_COLS} FROM report_configs WHERE report_id = ?",
            (clean_id,),
        ).fetchone()
        assert row is not None
        return _hydrate_config_row(row)


def delete_report_config(
    report_id: str,
    *,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Atomically deletes a `report_configs` row under `DB_WRITE_LOCK`, enforcing
    `expected_version` -> `ConflictError` when present and bumping `state_revision` on deletion.
    """
    clean_id = validate_report_id(report_id)
    exp_ver = _validate_expected_version(expected_version)
    with get_db_connection(db_path=db_path, write=True) as conn:
        existing = conn.execute(
            "SELECT version FROM report_configs WHERE report_id = ?",
            (clean_id,),
        ).fetchone()
        if existing is None:
            return False
        curr_ver = int(existing["version"])
        if exp_ver is not None and curr_ver != exp_ver:
            raise ConflictError(
                f"Version conflict on report_configs({clean_id}): "
                f"expected {exp_ver}, found {curr_ver}."
            )
        cur = conn.execute(
            "DELETE FROM report_configs WHERE report_id = ?",
            (clean_id,),
        )
        if cur.rowcount > 0:
            bump_state_revision("delete_report_config", conn=conn)
            return True
        return False
