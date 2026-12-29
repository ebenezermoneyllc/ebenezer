"""
SQLite WAL Repository for Social Security Claiming Age Optimization Sweeps (`ss_claiming_sweeps`).

Persists full `status='complete'` heatmaps and resumable `status='partial'` checkpoints per
`optimization_goal` (`'heirs'`, `'self'`, `'roth_bequest'`) under `DB_WRITE_LOCK` with strict
finite JSON validation. Incremental partial checkpoints avoid mid-stream `state_revision` thrashing,
while cancelled partial saves and `complete` promotions bump `state_revision` once atomically.
"""

import json
import numbers
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from ebenezer.db.backup_validators import parse_strict_json_str
from ebenezer.db.connection import (
    bump_state_revision,
    get_db_connection,
    utc_now_iso,
)

VALID_SS_SWEEP_GOALS: Tuple[str, ...] = ("heirs", "self", "roth_bequest")
VALID_SS_SWEEP_STATUSES: Tuple[str, ...] = ("complete", "partial")
VALID_SS_SWEEP_PRECISIONS: Tuple[str, ...] = ("standard", "high")

__all__ = [
    "VALID_SS_SWEEP_GOALS",
    "VALID_SS_SWEEP_PRECISIONS",
    "VALID_SS_SWEEP_STATUSES",
    "delete_ss_sweep_record",
    "get_saved_ss_sweeps",
    "upsert_ss_sweep_record",
]

_SWEEP_SELECT_COLS = (
    "optimization_goal, status, anchor_c1, anchor_c2, has_partner, "
    "include_corner_scouts, dp_precision, eligible_count, completed_count, "
    "as_of_local_date, computed_at, source_state_revision, "
    "inputs_snapshot_json, cells_json"
)


def _validate_goal(raw_goal: Any) -> str:
    if isinstance(raw_goal, bool) or not isinstance(raw_goal, str):
        raise ValueError(f"optimization_goal must be one of {VALID_SS_SWEEP_GOALS}.")
    clean = raw_goal.strip().lower()
    if clean not in VALID_SS_SWEEP_GOALS:
        raise ValueError(f"Invalid optimization_goal {raw_goal!r}. Expected one of {VALID_SS_SWEEP_GOALS}.")
    return clean


def _validate_status(raw_status: Any, *, allow_all: bool = False) -> str:
    allowed = (*VALID_SS_SWEEP_STATUSES, "all") if allow_all else VALID_SS_SWEEP_STATUSES
    if isinstance(raw_status, bool) or not isinstance(raw_status, str):
        raise ValueError(f"status must be one of {allowed}.")
    clean = raw_status.strip().lower()
    if clean not in allowed:
        raise ValueError(f"Invalid status {raw_status!r}. Expected one of {allowed}.")
    return clean


def _validate_precision(raw_precision: Any) -> str:
    if isinstance(raw_precision, bool) or not isinstance(raw_precision, str):
        raise ValueError(f"dp_precision must be one of {VALID_SS_SWEEP_PRECISIONS}.")
    clean = raw_precision.strip().lower()
    if clean not in VALID_SS_SWEEP_PRECISIONS:
        raise ValueError(f"Invalid dp_precision {raw_precision!r}. Expected one of {VALID_SS_SWEEP_PRECISIONS}.")
    return clean


def _validate_claim_age(raw_age: Any, label: str, *, allow_none: bool = False) -> Optional[int]:
    if raw_age is None:
        if allow_none:
            return None
        raise ValueError(f"{label} is required.")
    if isinstance(raw_age, bool) or not isinstance(raw_age, numbers.Integral):
        raise ValueError(f"{label} must be an integer between 62 and 70.")
    age_int = int(raw_age)
    if age_int < 62 or age_int > 70:
        raise ValueError(f"{label} ({age_int}) must be between 62 and 70.")
    return age_int


def _validate_int_range(raw_val: Any, label: str, lo: int, hi: int) -> int:
    if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Integral):
        raise ValueError(f"{label} must be an integer between {lo} and {hi}.")
    iv = int(raw_val)
    if iv < lo or iv > hi:
        raise ValueError(f"{label} ({iv}) must be between {lo} and {hi}.")
    return iv


def _serialize_strict_json_object(raw_mapping: Any, field_name: str) -> str:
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


def _hydrate_sweep_row(row: sqlite3.Row) -> Dict[str, Any]:
    goal = str(row["optimization_goal"])
    status = str(row["status"])
    ctx_prefix = f"ss_claiming_sweeps({goal},{status})"
    return {
        "optimization_goal": goal,
        "status": status,
        "anchor_c1": int(row["anchor_c1"]),
        "anchor_c2": int(row["anchor_c2"]) if row["anchor_c2"] is not None else None,
        "has_partner": bool(row["has_partner"]),
        "include_corner_scouts": bool(row["include_corner_scouts"]),
        "dp_precision": str(row["dp_precision"]),
        "eligible_count": int(row["eligible_count"]),
        "completed_count": int(row["completed_count"]),
        "as_of_local_date": str(row["as_of_local_date"]),
        "computed_at": str(row["computed_at"]),
        "source_state_revision": int(row["source_state_revision"]),
        "inputs_snapshot": _parse_strict_json_object(
            row["inputs_snapshot_json"], f"{ctx_prefix}.inputs_snapshot_json"
        ),
        "cells": _parse_strict_json_object(
            row["cells_json"], f"{ctx_prefix}.cells_json"
        ),
    }


def _table_exists(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'ss_claiming_sweeps'"
        ).fetchone()
        is not None
    )


def get_saved_ss_sweeps(
    db_path: Optional[Union[str, Path]] = None,
    *,
    optimization_goal: Optional[str] = None,
) -> Dict[str, Dict[str, Optional[Dict[str, Any]]]]:
    """
    Returns saved `ss_claiming_sweeps` rows grouped by `optimization_goal` -> `{'complete', 'partial'}`.
    Gracefully returns empty slots on unmigrated read-only databases (e.g., `--mcp` mode).
    """
    goals: Tuple[str, ...] = (
        (_validate_goal(optimization_goal),)
        if optimization_goal is not None
        else VALID_SS_SWEEP_GOALS
    )
    out: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {
        g: {"complete": None, "partial": None} for g in goals
    }
    if db_path is not None and str(db_path) != ":memory:" and not str(db_path).startswith("file:"):
        p = Path(db_path)
        if not p.is_file() or p.stat().st_size == 0:
            return out

    with get_db_connection(db_path=db_path, write=False) as conn:
        if not _table_exists(conn):
            return out
        if optimization_goal is not None:
            rows = conn.execute(
                f"SELECT {_SWEEP_SELECT_COLS} FROM ss_claiming_sweeps WHERE optimization_goal = ?",
                (goals[0],),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT {_SWEEP_SELECT_COLS} FROM ss_claiming_sweeps "
                "ORDER BY optimization_goal ASC, status ASC"
            ).fetchall()
        for row in rows:
            hydrated = _hydrate_sweep_row(row)
            g_key = hydrated["optimization_goal"]
            s_key = hydrated["status"]
            if g_key in out and s_key in ("complete", "partial"):
                out[g_key][s_key] = hydrated
    return out


def upsert_ss_sweep_record(
    *,
    optimization_goal: str,
    status: str,
    anchor_c1: int,
    anchor_c2: Optional[int],
    has_partner: bool,
    include_corner_scouts: bool,
    dp_precision: str,
    eligible_count: int,
    completed_count: int,
    as_of_local_date: str,
    source_state_revision: int,
    inputs_snapshot: Mapping[str, Any],
    cells: Mapping[str, Any],
    computed_at: Optional[str] = None,
    bump_revision: Optional[bool] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Atomically upserts a `status='partial'` or `status='complete'` row in `ss_claiming_sweeps`
    under `DB_WRITE_LOCK`.

    - Incremental `status='partial'` saves default to `bump_revision=False` and never overwrite
      an existing `status='complete'` row.
    - Cancelled/stopped `status='partial'` saves pass `bump_revision=True` to increment
      `state_revision` once.
    - `status='complete'` promotions atomically upsert `(goal, 'complete')`, delete any
      `(goal, 'partial')` draft, and bump `state_revision` (`bump_revision=True` default).
    """
    clean_goal = _validate_goal(optimization_goal)
    clean_status = _validate_status(status)
    clean_c1 = _validate_claim_age(anchor_c1, "anchor_c1", allow_none=False)
    assert clean_c1 is not None
    has_partner_bool = bool(has_partner)
    clean_c2 = (
        _validate_claim_age(anchor_c2, "anchor_c2", allow_none=False)
        if has_partner_bool
        else None
    )
    if not has_partner_bool and anchor_c2 is not None:
        raise ValueError("anchor_c2 must be None when has_partner is False.")
    clean_prec = _validate_precision(dp_precision)
    clean_elig = _validate_int_range(eligible_count, "eligible_count", 1, 81)
    clean_comp = _validate_int_range(completed_count, "completed_count", 0, 81)
    if clean_comp > clean_elig:
        raise ValueError(
            f"completed_count ({clean_comp}) cannot exceed eligible_count ({clean_elig})."
        )
    if isinstance(source_state_revision, bool) or not isinstance(
        source_state_revision, numbers.Integral
    ):
        raise ValueError("source_state_revision must be an integer >= 0.")
    clean_rev = max(0, int(source_state_revision))
    clean_as_of = str(as_of_local_date or "").strip()[:10]
    if len(clean_as_of) != 10:
        raise ValueError("as_of_local_date must be an ISO YYYY-MM-DD date string.")

    snapshot_json = _serialize_strict_json_object(inputs_snapshot, "inputs_snapshot")
    cells_json = _serialize_strict_json_object(cells, "cells")
    eff_computed_at = str(computed_at or "").strip() or utc_now_iso()
    should_bump = (clean_status == "complete") if bump_revision is None else bool(bump_revision)

    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            """
            INSERT INTO ss_claiming_sweeps (
                optimization_goal, status, anchor_c1, anchor_c2, has_partner,
                include_corner_scouts, dp_precision, eligible_count, completed_count,
                as_of_local_date, computed_at, source_state_revision,
                inputs_snapshot_json, cells_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(optimization_goal, status) DO UPDATE SET
                anchor_c1 = excluded.anchor_c1,
                anchor_c2 = excluded.anchor_c2,
                has_partner = excluded.has_partner,
                include_corner_scouts = excluded.include_corner_scouts,
                dp_precision = excluded.dp_precision,
                eligible_count = excluded.eligible_count,
                completed_count = excluded.completed_count,
                as_of_local_date = excluded.as_of_local_date,
                computed_at = excluded.computed_at,
                source_state_revision = excluded.source_state_revision,
                inputs_snapshot_json = excluded.inputs_snapshot_json,
                cells_json = excluded.cells_json
            """,
            (
                clean_goal,
                clean_status,
                clean_c1,
                clean_c2,
                1 if has_partner_bool else 0,
                1 if bool(include_corner_scouts) else 0,
                clean_prec,
                clean_elig,
                clean_comp,
                clean_as_of,
                eff_computed_at,
                clean_rev,
                snapshot_json,
                cells_json,
            ),
        )
        if clean_status == "complete":
            conn.execute(
                "DELETE FROM ss_claiming_sweeps WHERE optimization_goal = ? AND status = 'partial'",
                (clean_goal,),
            )
        if should_bump:
            bump_state_revision(f"upsert_ss_sweep_{clean_status}", conn=conn)

        row = conn.execute(
            f"SELECT {_SWEEP_SELECT_COLS} FROM ss_claiming_sweeps "
            "WHERE optimization_goal = ? AND status = ?",
            (clean_goal, clean_status),
        ).fetchone()
        assert row is not None
        return _hydrate_sweep_row(row)


def delete_ss_sweep_record(
    *,
    optimization_goal: Optional[str] = None,
    status: str = "all",
    bump_revision: bool = True,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Atomically deletes matching `ss_claiming_sweeps` rows under `DB_WRITE_LOCK`,
    optionally bumping `state_revision` when at least one row is removed.
    """
    clean_goal = _validate_goal(optimization_goal) if optimization_goal is not None else None
    clean_status = _validate_status(status, allow_all=True)

    clauses: List[str] = []
    params: List[Any] = []
    if clean_goal is not None:
        clauses.append("optimization_goal = ?")
        params.append(clean_goal)
    if clean_status != "all":
        clauses.append("status = ?")
        params.append(clean_status)
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_db_connection(db_path=db_path, write=True) as conn:
        cur = conn.execute(f"DELETE FROM ss_claiming_sweeps{where_sql}", params)
        deleted = cur.rowcount > 0
        if deleted and bump_revision:
            bump_state_revision("delete_ss_sweep_record", conn=conn)
        return deleted
