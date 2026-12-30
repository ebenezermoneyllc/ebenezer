"""
MCP Read-Only Import Diagnostic & Dry-Run Validation Tools (2 Tools).
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ebenezer.config import get_default_data_dir
from ebenezer.db.backup_validators import migrate_backup_dict
from ebenezer.import_diagnostics import build_zero_pii_import_diagnostic
from ebenezer.ingestion import (
    decode_uploaded_statement_bytes,
    inspect_csv_headers_and_preview,
    parse_and_validate_csv_rows,
)
from ebenezer.mcp.schemas import (
    McpContext,
    redact_payload,
    reject_unknown_arg_keys,
    require_optional_int,
    require_optional_str,
    require_required_str,
    resolve_datafile_db_path,
    validate_finite_args,
)
from ebenezer.moneydance_import import (
    is_moneydance_json_dict,
    preview_backup_import_dict,
)
from ebenezer.ofx_parser import build_ofx_canonical_batch, extract_ofx_statement_metadata
from ebenezer.quicken_import import preview_quicken_import_text

_MAX_IMPORT_FILE_BYTES: int = 64 * 1024 * 1024  # 64 MiB

_BLOCKED_SENSITIVE_EXTENSIONS = frozenset({
    ".db",
    ".sqlite",
    ".sqlite3",
    ".db-wal",
    ".db-shm",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".env",
    ".pyc",
})

_VALID_FORMAT_HINTS = (
    "auto",
    "csv",
    "tsv",
    "ofx",
    "qfx",
    "quicken",
    "json",
    "moneydance",
    "ebenezer_backup",
)

IMPORT_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "diagnose_statement_file",
        "title": "Diagnose External Bank or Brokerage Export File Structure",
        "annotations": {
            "title": "Diagnose External Bank or Brokerage Export File Structure",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Inspect an external local bank or brokerage export file (CSV, TSV, OFX/QFX, Quicken CSV, JSON, or "
            "magic-byte .xls/.xlsx/.pdf up to 64 MiB) and return a zero-PII structural summary (detected format, "
            "encoding, column headers, date/amount shapes, and conversion guidance) without exposing personal "
            "values or touching SQLite. Use this to map unfamiliar statement headers or troubleshoot unrecognized "
            "export formats with zero PII exposure; to dry-run full row-by-row parsing, duplicate counts, and "
            "line-level parser errors, use validate_import_file instead. Blocks symlinks, '..' traversal, "
            "dot-directories, sensitive extensions, and files inside the Ebenezer data directory."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["file_path"],
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Filesystem path to an external statement export file (<= 64 MiB) outside dot-directories and the Ebenezer data directory.",
                },
            },
        },
    },
    {
        "name": "validate_import_file",
        "title": "Dry-Run Parse & Validate External Statement or Backup File",
        "annotations": {
            "title": "Dry-Run Parse & Validate External Statement or Backup File",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "description": (
            "Dry-run parse and validate an external CSV, TSV, OFX/QFX, Quicken CSV, Moneydance JSON, or "
            "ebenezer_backup_v1 JSON file with zero SQLite writes, returning valid status, parsed_row_count, "
            "date_range, tx_type_counts, warnings, and line-level parser errors. Use this to verify an export "
            "file parses cleanly before importing it in the UI; for a zero-PII header-only structural check on "
            "an unfamiliar CSV or legacy .xls/.xlsx/.pdf file use diagnose_statement_file, and to reconcile "
            "already-imported register rows use preview_account_reconcile. Rejects legacy QIF/QTX files and "
            "enforces the 64 MiB path sandbox excluding dot-directories and internal Ebenezer datafiles."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["file_path"],
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Filesystem path to the external CSV, TSV, OFX/QFX, Quicken, Moneydance, or ebenezer_backup_v1 file (<= 64 MiB).",
                },
                "datafile_slug": {
                    "type": "string",
                    "description": "Optional household datafile slug used for read-only account lookup or duplicate-fingerprint preview (defaults to active datafile).",
                },
                "account_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional target account ID from list_accounts for single-account CSV/OFX dry-run validation.",
                },
                "format_hint": {
                    "type": "string",
                    "enum": list(_VALID_FORMAT_HINTS),
                    "default": "auto",
                    "description": "Parser format override ('auto' infers format from magic bytes, headers, and file extension).",
                },
                "column_mapping": {
                    "type": "object",
                    "description": "Optional explicit CSV/TSV column mapping (such as {'date': 'Post Date', 'amount': 'Amount', 'payee': 'Description'}).",
                },
            },
        },
    },
]


def _resolve_safe_import_file_path(raw_path: str) -> Path:
    """
    Validates external file access for `diagnose_statement_file` / `validate_import_file`:
      - Expands `~` user home prefixes safely before sandbox checks
      - Blocks dot-prefixed segments (`part.startswith('.')`) and `..` traversal
      - Blocks symlinks
      - Blocks paths inside `get_default_data_dir()` or active `EBENEZER_DB_PATH` directory
      - Blocks sensitive DB/key/env extensions
      - Enforces regular file and size <= 64 MiB
    """
    if "\x00" in raw_path:
        raise PermissionError("Invalid null byte in file_path.")
    raw_pre = Path(raw_path)
    if any(part == ".." for part in raw_pre.parts):
        raise PermissionError(
            "Access denied: file_path cannot contain '..' traversal segments."
        )
    raw_obj = raw_pre.expanduser()
    if any(part == ".." or part.startswith(".") for part in raw_obj.parts):
        raise PermissionError(
            "Access denied: file_path cannot contain dot-prefixed or '..' path segments."
        )
    if raw_obj.is_symlink():
        raise PermissionError("Access denied: symlinked statement files are not permitted.")
    if not raw_obj.exists():
        raise FileNotFoundError(f"Statement file '{raw_obj.name}' does not exist.")
    resolved = raw_obj.resolve(strict=True)
    if any(part.startswith(".") for part in resolved.parts):
        raise PermissionError(
            "Access denied: resolved path cannot contain dot-prefixed components."
        )

    data_dir = get_default_data_dir().resolve(strict=False)
    if resolved == data_dir or resolved.is_relative_to(data_dir):
        raise PermissionError(
            "Access denied: reading internal Ebenezer data directory files via import diagnostics is forbidden."
        )
    env_db = os.environ.get("EBENEZER_DB_PATH", "").strip()
    if env_db:
        env_db_parent = Path(env_db).resolve(strict=False).parent
        if resolved == Path(env_db).resolve(strict=False) or resolved.is_relative_to(env_db_parent):
            raise PermissionError(
                "Access denied: reading active SQLite database directory files via import diagnostics is forbidden."
            )

    low_name = resolved.name.lower()
    if resolved.suffix.lower() in _BLOCKED_SENSITIVE_EXTENSIONS or low_name.endswith((".db-wal", ".db-shm")):
        raise PermissionError(
            f"Access denied: extension '{resolved.suffix}' is not permitted for statement inspection."
        )
    if not resolved.is_file():
        raise ValueError("file_path must refer to a regular file.")
    size_bytes = resolved.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Statement file '{resolved.name}' is empty (0 bytes).")
    if size_bytes > _MAX_IMPORT_FILE_BYTES:
        raise ValueError(
            f"Statement file '{resolved.name}' ({size_bytes} bytes) exceeds 64 MiB limit."
        )
    return resolved


def _detect_magic_format(raw_bytes: bytes) -> Optional[str]:
    """Inspects file magic bytes before trusting extensions."""
    head = raw_bytes[:64]
    if head.startswith(b"SQLite format 3\x00"):
        return "sqlite_db"
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return "xls_ole2"
    if head.startswith(b"PK\x03\x04"):
        return "xlsx_zip"
    return None


def _read_sandboxed_bytes(raw_path: str) -> Tuple[Path, bytes, Optional[str]]:
    resolved = _resolve_safe_import_file_path(raw_path)
    raw_bytes = resolved.read_bytes()
    if len(raw_bytes) > _MAX_IMPORT_FILE_BYTES:
        raise ValueError("Statement file exceeds 64 MiB limit.")
    magic = _detect_magic_format(raw_bytes)
    if magic == "sqlite_db":
        raise PermissionError(
            "Access denied: SQLite database files cannot be inspected by statement import tools."
        )
    return resolved, raw_bytes, magic


def _infer_text_format(text: str, filename: str, hint: str) -> str:
    low = filename.lower()
    stripped = text.lstrip()
    if low.endswith((".qif", ".qtx")) or stripped.startswith("!Type:") or stripped.startswith("!Account"):
        raise ValueError(
            "Legacy QIF/QTX files are not supported; export CSV/TSV or OFX/QFX from your institution instead."
        )
    if hint != "auto":
        if hint in ("csv", "tsv"):
            return "csv"
        if hint in ("ofx", "qfx"):
            return "ofx"
        if hint == "quicken":
            return "quicken"
        if hint in ("json", "moneydance", "ebenezer_backup"):
            return "json"
    if low.endswith(".json") or stripped.startswith("{"):
        return "json"
    if low.endswith((".ofx", ".qfx")) or "<OFX>" in text[:4096].upper() or "OFXHEADER:" in text[:1024].upper():
        return "ofx"
    return "csv"


def _summarize_canonical_batch(batch: Any, *, default_account_count: int = 0) -> Dict[str, Any]:
    rows = getattr(batch, "rows", ()) or ()
    acct_names = {
        str(getattr(r, "account_name", "") or "").strip().lower()
        for r in rows
        if str(getattr(r, "account_name", "") or "").strip()
    }
    dates = sorted(
        str(getattr(r, "posted_date", "") or "")
        for r in rows
        if str(getattr(r, "posted_date", "") or "")
    )
    tx_counts = dict(sorted(Counter(str(getattr(r, "tx_type", "") or "") for r in rows).items()))
    return {
        "parsed_row_count": len(rows),
        "account_count": len(acct_names) if acct_names else default_account_count,
        "date_range": {"start": dates[0], "end": dates[-1]} if dates else None,
        "tx_type_counts": tx_counts,
    }


def build_import_tool_handlers(ctx: McpContext) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """Builds `diagnose_statement_file` and `validate_import_file` handlers."""

    def handle_diagnose_statement_file(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(args, ("file_path",))
        raw_path = require_required_str(args, "file_path", min_len=1, max_len=2048)
        resolved, raw_bytes, magic = _read_sandboxed_bytes(raw_path)

        if magic in ("pdf", "xls_ole2", "xlsx_zip"):
            labels = {
                "pdf": "PDF binary document (%PDF-)",
                "xls_ole2": "Legacy Excel OLE2 binary workbook (.xls)",
                "xlsx_zip": "Excel OpenXML ZIP workbook (.xlsx)",
            }
            advice = {
                "pdf": "Download a CSV, TSV, OFX, or QFX transaction export from your bank/brokerage instead of PDF.",
                "xls_ole2": "Save/export the worksheet as UTF-8 CSV or download OFX/QFX from your institution.",
                "xlsx_zip": "Save/export the worksheet as UTF-8 CSV (.csv) or TSV (.tsv) before importing.",
            }
            return {
                "filename": resolved.name,
                "size_bytes": len(raw_bytes),
                "detected_format": magic,
                "supported_directly": False,
                "zero_pii_diagnostic": (
                    f"Detected {labels[magic]} via magic bytes. {advice[magic]}"
                ),
            }

        text, encoding = decode_uploaded_statement_bytes(raw_bytes, filename=resolved.name)
        fmt = _infer_text_format(text, resolved.name, "auto")
        json_obj: Any = None
        if fmt == "json":
            try:
                json_obj = json.loads(text)
            except json.JSONDecodeError:
                json_obj = None

        diag = build_zero_pii_import_diagnostic(
            raw_text=text,
            raw_bytes=raw_bytes,
            json_payload=json_obj,
            filename=resolved.name,
            detected_encoding=encoding,
        )
        return {
            "filename": resolved.name,
            "size_bytes": len(raw_bytes),
            "detected_encoding": encoding,
            "detected_format": fmt,
            "supported_directly": True,
            "zero_pii_diagnostic": diag,
        }

    def handle_validate_import_file(args: Dict[str, Any]) -> Dict[str, Any]:
        validate_finite_args(args)
        reject_unknown_arg_keys(
            args,
            ("file_path", "datafile_slug", "account_id", "format_hint", "column_mapping"),
        )
        raw_path = require_required_str(args, "file_path", min_len=1, max_len=2048)
        slug_arg = require_optional_str(args, "datafile_slug", default=None, max_len=128)
        account_id = require_optional_int(args, "account_id", default=None, min_val=1)
        format_hint = (
            require_optional_str(args, "format_hint", default="auto", max_len=32) or "auto"
        ).lower()
        if format_hint not in _VALID_FORMAT_HINTS:
            raise ValueError(
                f"Invalid 'format_hint' {format_hint!r}. Expected one of {list(_VALID_FORMAT_HINTS)}."
            )
        col_map = args.get("column_mapping")
        if col_map is not None and not isinstance(col_map, dict):
            raise ValueError("'column_mapping' must be a JSON object if provided.")

        resolved, raw_bytes, magic = _read_sandboxed_bytes(raw_path)
        if magic in ("pdf", "xls_ole2", "xlsx_zip"):
            raise ValueError(
                f"Unsupported binary file format '{magic}' for '{resolved.name}'. Export UTF-8 CSV, OFX/QFX, QIF, or JSON."
            )

        db_path: Optional[Path] = None
        resolved_slug: Optional[str] = None
        if slug_arg is not None:
            resolved_slug, db_path = resolve_datafile_db_path(slug_arg)
        else:
            try:
                resolved_slug, db_path = resolve_datafile_db_path(None)
            except FileNotFoundError:
                if account_id is not None:
                    raise
                db_path = None
                resolved_slug = None

        text, encoding = decode_uploaded_statement_bytes(raw_bytes, filename=resolved.name)
        fmt = _infer_text_format(text, resolved.name, format_hint)

        out: Dict[str, Any] = {
            "dry_run": True,
            "writes_performed": 0,
            "filename": resolved.name,
            "datafile_slug": resolved_slug,
            "detected_encoding": encoding,
            "detected_format": fmt,
        }

        if fmt == "csv":
            header_preview = inspect_csv_headers_and_preview(
                text,
                account_id=account_id,
                column_mapping=col_map,
                db_path=db_path,
            )
            batch, headers, mapping, preview_rows, line_errors, warnings, delimiter, preamble = (
                parse_and_validate_csv_rows(
                    text,
                    account_id=account_id,
                    column_mapping=col_map,
                    db_path=db_path,
                )
            )
            batch_stats = _summarize_canonical_batch(
                batch,
                default_account_count=1 if (account_id is not None and len(batch.rows) > 0) else 0,
            )
            out.update({
                "valid": len(line_errors) == 0 and len(batch.rows) > 0,
                "delimiter": delimiter,
                "preamble_rows_skipped": preamble,
                "headers": headers,
                "resolved_mapping": mapping,
                **batch_stats,
                "line_error_count": len(line_errors),
                "line_errors": line_errors[:25],
                "warnings": warnings[:25],
                "preview_rows": preview_rows[:10],
                "header_preview": header_preview.get("warnings"),
            })
        elif fmt == "ofx":
            meta = extract_ofx_statement_metadata(text)
            batch, batch_meta = build_ofx_canonical_batch(text, allow_empty_transactions=True)
            batch_stats = _summarize_canonical_batch(batch, default_account_count=1)
            out.update({
                "valid": True,
                "statement_metadata": meta,
                "batch_metadata": batch_meta,
                **batch_stats,
            })
        elif fmt == "quicken":
            q_prev = preview_quicken_import_text(text)
            q_rows = q_prev.get("transactions") or []
            q_accts = q_prev.get("accounts") or []
            q_dates = sorted(
                str(r.get("posted_date") or r.get("date") or "")
                for r in q_rows
                if isinstance(r, dict) and (r.get("posted_date") or r.get("date"))
            )
            q_tx_counts = dict(
                sorted(
                    Counter(
                        str(r.get("tx_type") or "")
                        for r in q_rows
                        if isinstance(r, dict) and r.get("tx_type")
                    ).items()
                )
            )
            out.update({
                "valid": bool(q_prev.get("ok", True)) and int(q_prev.get("transaction_count") or len(q_rows)) >= 0,
                "parsed_row_count": int(q_prev.get("transaction_count") or len(q_rows)),
                "account_count": int(q_prev.get("account_count") or len(q_accts)),
                "date_range": q_prev.get("date_range") or ({"start": q_dates[0], "end": q_dates[-1]} if q_dates else None),
                "tx_type_counts": q_prev.get("tx_type_counts") or q_tx_counts,
                "quicken_preview": q_prev,
            })
        else:  # json (moneydance or ebenezer_backup_v1)
            parsed_json = json.loads(text)
            if not isinstance(parsed_json, dict):
                raise ValueError("JSON import root must be a JSON object.")
            if format_hint == "moneydance" or is_moneydance_json_dict(parsed_json):
                bk_prev = preview_backup_import_dict(parsed_json, source_format="moneydance")
                json_kind = "moneydance"
            else:
                migrated = migrate_backup_dict(parsed_json)
                bk_prev = preview_backup_import_dict(migrated)
                json_kind = "ebenezer_backup"
            bk_counts = bk_prev.get("counts") or bk_prev
            out.update({
                "json_kind": json_kind,
                "valid": True,
                "parsed_row_count": int(bk_counts.get("transaction_count") or bk_counts.get("transactions") or 0),
                "account_count": int(bk_counts.get("account_count") or len(bk_prev.get("accounts") or [])),
                "date_range": bk_prev.get("date_range"),
                "tx_type_counts": bk_prev.get("tx_type_counts") or {},
                "backup_preview": bk_prev,
            })

        return redact_payload(out, redact_details=ctx.redact_details)

    return {
        "diagnose_statement_file": handle_diagnose_statement_file,
        "validate_import_file": handle_validate_import_file,
    }
