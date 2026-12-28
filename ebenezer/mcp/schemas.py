"""
Argument Validators, Privacy Redaction Filter & Read-Only Datafile Resolver for MCP.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from pathlib import Path
import re
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from ebenezer.datafile_manager import get_datafiles_status_readonly, validate_datafile_slug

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


def build_mcp_tool_annotations(
    title: str,
    *,
    read_only: bool = True,
    idempotent: bool = True,
) -> Dict[str, Any]:
    """Builds standard MCP tool annotations declaring local non-destructive safety hints."""
    return {
        "title": title,
        "readOnlyHint": bool(read_only),
        "destructiveHint": False,
        "idempotentHint": bool(idempotent),
        "openWorldHint": False,
    }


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


def resolve_datafile_db_path(datafile_slug: Optional[str] = None) -> Tuple[str, Path]:
    """
    Resolves `(slug, db_path)` read-only via `get_datafiles_status_readonly()` without
    creating empty SQLite files on disk.
    """
    status = get_datafiles_status_readonly()
    files = status.get("files") or []
    if datafile_slug is None or not str(datafile_slug).strip():
        slug = str(status["active_slug"])
        db_path = Path(str(status["active_db_path"]))
    else:
        clean_slug = validate_datafile_slug(str(datafile_slug).strip())
        matched = next((f for f in files if f.get("slug") == clean_slug), None)
        if matched is None:
            available = [str(f.get("slug")) for f in files]
            raise FileNotFoundError(
                f"Datafile '{clean_slug}' does not exist. Available slugs: {available}."
            )
        slug = clean_slug
        db_path = Path(str(matched["db_path"]))
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database for datafile '{slug}' does not exist on disk.")
    return slug, db_path
