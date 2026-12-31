"""
Argument Validators, Privacy Redaction Filter & Read-Only Datafile Resolver for MCP.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from ebenezer.config import get_default_data_dir
from ebenezer.datafile_manager import (
    ACTIVE_DATAFILE_METADATA_FILENAME,
    DATAFILES_SUBDIR,
    ensure_demo_datafile,
    get_datafiles_status_readonly,
    is_demo_datafile_slug,
    list_bundled_samples,
    list_datafiles,
    load_bundled_sample_dict,
    validate_datafile_slug,
)
from ebenezer.db.connection import (
    is_mcp_writable_db_file,
    mcp_demo_write_scope,
    mcp_first_boot_scope,
)
from ebenezer.market_data import (
    compute_market_price_freshness,
    ensure_market_data_seeded,
    is_offline_market_mode,
    yahoo_live_requests_allowed,
)

_FOUR_PLUS_DIGITS_RE = re.compile(r"\d{4,}")

_HOST_PATH_KEYS = frozenset({
    "db_path",
    "active_db_path",
    "resolved_path",
    "data_dir",
    "file_path",
    "local_snapshot_path",
    "gdrive_synced_to",
})

_REDACT_STRIP_KEYS = frozenset({
    "gdrive_sync_path",
    "simplefin_access_url",
    "simplefin_org_name",
    "simplefin_account_id",
    "payee",
    "memo",
    "external_id",
    "raw_statement_fingerprint",
    "raw_statement_payee",
    "_raw_statement_payee",
    "_raw_action",
    "raw_value",
    "fingerprint",
    "notes",
    "payee_suggestions",
    "payee_search",
    "top_payees",
})

_MASK_4PLUS_STR_KEYS = frozenset({
    "name",
    "account_name",
    "counterpart_account_name",
    "institution",
    "funding_account_name",
    "display_name",
    "description",
    "label",
    "due_account_name",
    "message",
    "subtext",
    "md_id",
})

_MASK_4PLUS_STR_LIST_KEYS = frozenset({
    "events",
    "qcd_events",
    "capex_events",
    "accounts_created",
    "accounts_to_create",
    "warnings",
    "reasons",
})


@dataclass(frozen=True)
class McpContext:
    """Immutable runtime context for the local MCP stdio server."""

    redact_details: bool = False


def mask_digits_4plus(text: str) -> str:
    """Uniformly masks every run of 4+ consecutive digits to `'••••'` (zero trailing-4 leaks)."""
    return _FOUR_PLUS_DIGITS_RE.sub("••••", str(text))


def redact_payload(obj: Any, *, redact_details: bool) -> Any:
    """
    Deep-copies and sanitizes MCP response structures:
      - Always strips host filesystem paths (`db_path`, `active_db_path`, etc.).
      - When `redact_details=True`, masks `person_1_name` / `person_2_name`, strips
        `capex_items.notes`, `payee_rules`, `gdrive_sync_path`, `payee`, `memo`,
        `external_id`, and `raw_statement_fingerprint`, and uniformly masks all 4+-digit
        runs in names/descriptions to `'••••'` while keeping every numeric amount exact.
    """
    if isinstance(obj, dict):
        is_top_payee_card = obj.get("key") == "top_payee"
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            k_str = str(k)
            if k_str in _HOST_PATH_KEYS:
                continue
            if redact_details:
                if k_str in _REDACT_STRIP_KEYS:
                    continue
                if is_top_payee_card and k_str == "subtext":
                    out[k_str] = "[redacted]"
                    continue
                if k_str == "person_1_name":
                    out[k_str] = "Person 1"
                    continue
                if k_str == "person_2_name":
                    out[k_str] = "Person 2"
                    continue
                if k_str == "payee_rules":
                    out["payee_rules"] = []
                    out["payee_rules_redacted"] = True
                    continue
                if k_str in _MASK_4PLUS_STR_KEYS and isinstance(v, str):
                    out[k_str] = mask_digits_4plus(v)
                    continue
                if k_str in _MASK_4PLUS_STR_LIST_KEYS and isinstance(v, list):
                    out[k_str] = [mask_digits_4plus(item) if isinstance(item, str) else redact_payload(item, redact_details=True) for item in v]
                    continue
            out[k_str] = redact_payload(v, redact_details=redact_details)
        return out
    if isinstance(obj, list):
        return [redact_payload(item, redact_details=redact_details) for item in obj]
    if isinstance(obj, tuple):
        return [redact_payload(item, redact_details=redact_details) for item in obj]
    return obj


def validate_finite_args(value: Any, label: str = "arguments") -> Any:
    """Recursively verifies that all numeric inputs in `value` are finite (no NaN/Infinity)."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains non-finite value {value!r}.")
        return value
    if isinstance(value, dict):
        for k, v in value.items():
            validate_finite_args(v, f"{label}.{k}")
        return value
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            validate_finite_args(item, f"{label}[{idx}]")
        return value
    return value


def reject_unknown_arg_keys(args: Mapping[str, Any], allowed_keys: Iterable[str]) -> None:
    allowed = set(allowed_keys)
    unknown = sorted(str(k) for k in args.keys() if k not in allowed)
    if unknown:
        raise ValueError(f"Unsupported argument(s): {unknown}. Allowed: {sorted(allowed)}.")


def require_optional_str(
    args: Mapping[str, Any],
    key: str,
    *,
    default: Optional[str] = None,
    max_len: int = 512,
    allow_empty: bool = False,
) -> Optional[str]:
    if key not in args or args[key] is None:
        return default
    raw = args[key]
    if not isinstance(raw, str):
        raise ValueError(f"'{key}' must be a string.")
    clean = raw.strip()
    if not clean and not allow_empty:
        raise ValueError(f"'{key}' cannot be empty.")
    if len(clean) > max_len:
        raise ValueError(f"'{key}' exceeds maximum length of {max_len} characters.")
    return clean


def require_required_str(
    args: Mapping[str, Any],
    key: str,
    *,
    min_len: int = 1,
    max_len: int = 512,
) -> str:
    val = require_optional_str(args, key, default=None, max_len=max_len, allow_empty=False)
    if val is None or len(val) < min_len:
        raise ValueError(f"'{key}' is required (minimum {min_len} character(s)).")
    return val


def require_optional_bool(args: Mapping[str, Any], key: str, *, default: bool = False) -> bool:
    if key not in args or args[key] is None:
        return default
    raw = args[key]
    if not isinstance(raw, bool):
        raise ValueError(f"'{key}' must be a boolean.")
    return raw


def require_optional_int(
    args: Mapping[str, Any],
    key: str,
    *,
    default: Optional[int] = None,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
    required: bool = False,
) -> Optional[int]:
    if key not in args or args[key] is None:
        if required:
            raise ValueError(f"'{key}' is required and must be an integer.")
        return default
    raw = args[key]
    if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
        raise ValueError(f"'{key}' must be an integer (got {raw!r}).")
    val = int(raw)
    if min_val is not None and val < min_val:
        raise ValueError(f"'{key}' ({val}) must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{key}' ({val}) must be <= {max_val}.")
    return val


def require_optional_float(
    args: Mapping[str, Any],
    key: str,
    *,
    default: Optional[float] = None,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> Optional[float]:
    if key not in args or args[key] is None:
        return default
    raw = args[key]
    if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
        raise ValueError(f"'{key}' must be a finite number (got {raw!r}).")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"'{key}' must be finite.")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{key}' ({val}) must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{key}' ({val}) must be <= {max_val}.")
    return val


def compact_ss_sweep_cell_for_mcp(cell: Any) -> Optional[Dict[str, Any]]:
    """Extracts a compact Social Security claiming cell summary preserving all `$0.01` KPIs."""
    if not isinstance(cell, Mapping):
        return None
    real_s = cell.get("real") if isinstance(cell.get("real"), Mapping) else {}
    nom_s = cell.get("nominal") if isinstance(cell.get("nominal"), Mapping) else {}
    return {
        "key": cell.get("key"),
        "c1": cell.get("c1"),
        "c2": cell.get("c2"),
        "crossover_age_vs_anchor": cell.get("crossover_age_vs_anchor"),
        "real": {
            "objective_value": real_s.get("objective_value"),
            "lifetime_spend_optimal": real_s.get("lifetime_spend_optimal"),
            "ending_objective_value": real_s.get("ending_objective_value"),
            "terminal_wealth_optimal": real_s.get("terminal_wealth_optimal"),
            "retiree_spendable_optimal": real_s.get("retiree_spendable_optimal"),
            "lifetime_tax_optimal": real_s.get("lifetime_tax_optimal"),
            "solvency_passed": real_s.get("solvency_passed"),
            "depleted_age": real_s.get("depleted_age"),
        },
        "nominal_objective_value": nom_s.get("objective_value"),
    }


def summarize_ss_sweep_slot_for_mcp(rec: Any) -> Optional[Dict[str, Any]]:
    """Summarizes a hydrated `complete` or `partial` Social Security sweep record for MCP."""
    if not isinstance(rec, Mapping):
        return None
    top_cells = [
        c_comp
        for c_raw in list(rec.get("top_cells") or [])[:5]
        if (c_comp := compact_ss_sweep_cell_for_mcp(c_raw)) is not None
    ]
    return {
        "status": rec.get("status"),
        "anchor_c1": rec.get("anchor_c1"),
        "anchor_c2": rec.get("anchor_c2"),
        "anchor_key": rec.get("anchor_key"),
        "has_partner": rec.get("has_partner"),
        "dp_precision": rec.get("dp_precision"),
        "eligible_count": rec.get("eligible_count"),
        "completed_count": rec.get("completed_count"),
        "as_of_local_date": rec.get("as_of_local_date"),
        "computed_at": rec.get("computed_at"),
        "staleness_diff": rec.get("staleness_diff"),
        "anchor_cell": compact_ss_sweep_cell_for_mcp(rec.get("anchor_cell")),
        "best_cell_real": compact_ss_sweep_cell_for_mcp(rec.get("best_cell_real")),
        "delta_best_vs_anchor_real": rec.get("delta_best_vs_anchor_real"),
        "top_cells": top_cells,
    }


def seed_mcp_writable_eod_if_needed(
    slug: str,
    db_path: Path,
    *,
    extra_tickers: Optional[Sequence[str]] = None,
) -> None:
    """
    Seeds settled EOD prices onto any MCP-writable SQLite datafile (`created_via_mcp == 1`)
    when an offline EOD fixture is present or outbound Yahoo Finance requests are permitted.
    Never touches non-MCP user datafiles and never raises on offline/air-gapped network errors.
    """
    if not is_mcp_writable_db_file(db_path):
        return
    if not is_offline_market_mode() and not yahoo_live_requests_allowed():
        return
    clean_extra: list[str] = []
    seen_tickers: set[str] = set()
    for t in extra_tickers or ():
        if isinstance(t, str):
            clean_t = t.strip().upper()
            if clean_t and clean_t != "CASH" and clean_t not in seen_tickers:
                seen_tickers.add(clean_t)
                clean_extra.append(clean_t)
    try:
        ensure_market_data_seeded(
            db_path=db_path,
            extra_tickers=clean_extra or None,
            strict_extra_tickers=False,
        )
    except Exception:
        pass


def _ensure_mcp_data_dir_initialized_if_empty(*, force_multi_file_init: bool = False) -> Path:
    data_dir = get_default_data_dir()
    env_db_path = os.environ.get("EBENEZER_DB_PATH", "").strip()
    multi_enabled = os.environ.get("EBENEZER_MULTI_FILE_ENABLED", "").strip() == "1"
    if (
        not force_multi_file_init
        and env_db_path
        and not multi_enabled
        and not (data_dir / ACTIVE_DATAFILE_METADATA_FILENAME).exists()
    ):
        return data_dir
    files_dir = (data_dir / DATAFILES_SUBDIR).resolve(strict=False)
    has_db = files_dir.is_dir() and any(
        p.is_file() and p.stat().st_size > 0 for p in files_dir.glob("*.db")
    )
    if not has_db:
        with mcp_first_boot_scope():
            list_datafiles()
    return data_dir


def materialize_or_refresh_mcp_demo_datafile(
    sample_or_slug: str = "demo_data",
    *,
    switch_active: bool = False,
    extra_tickers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Materializes or refreshes one of the 6 bundled `demo_*` sample scenarios under
    `<data_dir>/files/demo_*.db` inside `mcp_demo_write_scope` without mutating user datafiles.
    """
    clean_sample, target_slug, sample_dict = load_bundled_sample_dict(sample_or_slug)
    data_dir = _ensure_mcp_data_dir_initialized_if_empty(force_multi_file_init=True)
    files_dir = (data_dir / DATAFILES_SUBDIR).resolve(strict=False)
    target_db_path = (files_dir / f"{target_slug}.db").resolve(strict=False)
    with mcp_demo_write_scope(target_db_path):
        ensured = ensure_demo_datafile(
            sample_dict,
            sample_name=clean_sample,
            switch_to=bool(switch_active),
            created_via_mcp=True,
        )
    resolved_demo_db = Path(str(ensured["datafile"]["db_path"]))
    seed_mcp_writable_eod_if_needed(target_slug, resolved_demo_db, extra_tickers=extra_tickers)
    freshness = compute_market_price_freshness(db_path=resolved_demo_db)
    return {
        "datafile_slug": target_slug,
        "sample_name": clean_sample,
        "datafile": ensured["datafile"],
        "active_slug": ensured["active_slug"],
        "switch_active": bool(switch_active),
        "row_counts": ensured["row_counts"],
        "market_price_freshness": freshness,
        "user_datafile_mutated": False,
    }


def resolve_datafile_db_path(datafile_slug: Optional[str] = None) -> Tuple[str, Path]:
    """
    Resolves `(slug, db_path)` read-only via `get_datafiles_status_readonly()`, lazily
    materializing and seeding isolated bundled `demo_*` scenarios on first read while never
    creating empty user SQLite files or changing `active_slug`.
    """
    _ensure_mcp_data_dir_initialized_if_empty(force_multi_file_init=False)
    status = get_datafiles_status_readonly()
    files = status.get("files") or []
    if datafile_slug is None or not str(datafile_slug).strip():
        slug = str(status["active_slug"])
        db_path = Path(str(status["active_db_path"]))
        if not db_path.is_file():
            raise FileNotFoundError(f"SQLite database for datafile '{slug}' does not exist on disk.")
        if is_mcp_writable_db_file(db_path):
            seed_mcp_writable_eod_if_needed(slug, db_path)
        return slug, db_path

    clean_slug = validate_datafile_slug(str(datafile_slug).strip())
    matched = next((f for f in files if f.get("slug") == clean_slug), None)
    if matched is not None:
        db_path = Path(str(matched["db_path"]))
        if db_path.is_file():
            if is_mcp_writable_db_file(db_path):
                seed_mcp_writable_eod_if_needed(clean_slug, db_path)
            return clean_slug, db_path

    bundled_slugs = [str(s["datafile_slug"]) for s in list_bundled_samples()]
    if is_demo_datafile_slug(clean_slug) and clean_slug in bundled_slugs:
        mat = materialize_or_refresh_mcp_demo_datafile(clean_slug, switch_active=False)
        target_db_path = Path(str(mat["datafile"]["db_path"]))
        if not target_db_path.is_file():
            raise FileNotFoundError(f"SQLite database for demo datafile '{clean_slug}' could not be created.")
        return clean_slug, target_db_path

    available = [str(f.get("slug")) for f in files if f.get("slug")]
    unloaded_demos = [s for s in bundled_slugs if s not in available]
    raise FileNotFoundError(
        f"Datafile '{clean_slug}' does not exist. Available on-disk slugs: {available}. "
        f"Bundled demo slugs (auto-loaded on first read): {unloaded_demos}."
    )
