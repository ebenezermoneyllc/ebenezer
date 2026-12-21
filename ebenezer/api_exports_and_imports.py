"""
CSV Export, Backup/Archive/Sample & Read-Only Statement/SimpleFIN Import Routes for Ebenezer Money.

Registered onto `FastAPI` via `register_exports_and_imports_routes(app, runtime_ns=...)`
with strictly one-way imports (`ebenezer.main -> ebenezer.api_exports_and_imports`).
Collaborator lookups check `runtime_ns` at request time so unit tests monkeypatching
`ebenezer.main.<collaborator>` intercept identically without cyclic imports.
"""

import asyncio
import base64
import csv
import inspect
import io
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from ebenezer.config import (
    BACKUP_DEFAULT_MAX_UPLOAD_MB,
    DecumulationKeys,
    PRIMARY_PORTFOLIO_ID,
    TRANSACTIONS_MAX_UPLOAD_BYTES,
    get_bundle_package_dir,
)
from ebenezer.datafile_manager import (
    create_datafile,
    delete_datafile,
    get_datafiles_status_readonly,
    import_sqlite_datafile,
    is_demo_datafile_slug,
    resolve_active_db_path,
    switch_datafile,
)
from ebenezer.db.accounts_and_portfolios import compute_account_ledgers, get_portfolio
from ebenezer.db.backup_io import export_backup_dict, import_backup_dict
from ebenezer.db.backup_validators import parse_strict_json_str
from ebenezer.db.connection import DB_WRITE_LOCK, init_database
from ebenezer.db.profile_and_quotes import get_user_profile
from ebenezer.db.transactions import query_transactions
from ebenezer.finance.decumulation_models import normalize_projection_dollars_mode
from ebenezer.import_diagnostics import SUPPORT_EMAIL, build_zero_pii_import_diagnostic
from ebenezer.ingestion import (
    CSVValidationError,
    ZERO_PII_AI_CONVERTER_PROMPT,
    decode_uploaded_statement_bytes,
    disconnect_simplefin_credentials,
    import_csv_transactions,
    import_ofx_transactions,
    inspect_csv_headers_and_preview,
    preview_simplefin_accounts,
    sync_simplefin_transactions,
)
from ebenezer.market_data import seed_offline_market_data_if_available
from ebenezer.models import (
    BackupImportRequest,
    CSVPreviewRequest,
    SimplefinPreviewRequest,
    SimplefinSyncRequest,
)
from ebenezer.moneydance_import import preview_backup_import_dict
from ebenezer.quicken_import import convert_quicken_to_backup_dict, preview_quicken_import_text
from ebenezer.progress_tracker import OperationCancelledError, progress_scope
from ebenezer.snapshot_sync import (
    build_complete_dashboard_payload,
    clear_dashboard_payload_cache,
)
from ebenezer.text_keys import sanitize_csv_text_cell
from ebenezer.tx_type_inference import infer_cash_tx_type

logger = logging.getLogger("ebenezer")

PACKAGE_DIR = get_bundle_package_dir()
SAMPLES_DIR = PACKAGE_DIR / "data" / "samples"
_SAMPLE_NAME_RE = re.compile(r"^[a-z0-9_]{1,64}$")

TX_MAX_UPLOAD_BYTES: int = TRANSACTIONS_MAX_UPLOAD_BYTES

__all__ = [
    "BACKUP_DEFAULT_MAX_UPLOAD_MB",
    "PayloadTooLargeError",
    "SAMPLES_DIR",
    "TX_MAX_UPLOAD_BYTES",
    "read_bounded_request_body",
    "read_bounded_upload_file",
    "register_exports_and_imports_routes",
    "resolve_backup_max_upload_bytes",
]


class PayloadTooLargeError(HTTPException):
    """Raised with HTTP 413 when a request body or uploaded file exceeds its byte cap."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=413, detail=detail)


def resolve_backup_max_upload_bytes() -> int:
    """Resolves `EBENEZER_MAX_UPLOAD_MB` per request, defaulting to `BACKUP_DEFAULT_MAX_UPLOAD_MB` (256 MiB)."""
    raw = os.environ.get("EBENEZER_MAX_UPLOAD_MB")
    if raw is None or not raw.strip():
        return BACKUP_DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
    try:
        mb = float(raw.strip())
    except (ValueError, OverflowError):
        return BACKUP_DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
    if not math.isfinite(mb) or mb <= 0.0:
        return BACKUP_DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
    return max(1, int(mb * 1024 * 1024))


def _payload_too_large_exc(max_bytes: int) -> PayloadTooLargeError:
    logger.warning("Rejected upload exceeding %d-byte ceiling.", max_bytes)
    return PayloadTooLargeError(
        detail=f"Request body exceeds maximum allowed size of {max_bytes:,} bytes.",
    )


async def read_bounded_request_body(request: Request, max_bytes: int) -> bytes:
    """Streams `request.stream()` with a strict cumulative `max_bytes` ceiling."""
    raw_cl = request.headers.get("content-length")
    if raw_cl:
        try:
            if int(raw_cl) > max_bytes:
                raise _payload_too_large_exc(max_bytes)
        except ValueError:
            pass
    chunks: List[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise _payload_too_large_exc(max_bytes)
        chunks.append(chunk)
    return b"".join(chunks)


async def read_bounded_upload_file(upload_file: Any, max_bytes: int) -> bytes:
    """Reads an uploaded file in chunks with a strict cumulative `max_bytes` ceiling."""
    raw_size = getattr(upload_file, "size", None)
    if isinstance(raw_size, int) and raw_size > max_bytes:
        raise _payload_too_large_exc(max_bytes)
    chunks: List[bytes] = []
    total = 0
    chunk_size = 65536
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise _payload_too_large_exc(max_bytes)
        chunks.append(chunk)
    return b"".join(chunks)


def _resolve_dep(runtime_ns: Any, attr_name: str, default_val: Any) -> Any:
    if runtime_ns is not None and hasattr(runtime_ns, attr_name):
        return getattr(runtime_ns, attr_name)
    return default_val


def _resolve_db_path_from_ns(runtime_ns: Any) -> Path:
    resolver = _resolve_dep(runtime_ns, "resolve_active_db_path", resolve_active_db_path)
    return resolver()


def _decode_b64_payload(raw_b64: str, max_bytes: Optional[int] = None) -> bytes:
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError("Provide non-empty valid base64 'raw_bytes_b64'.")
    clean_b64 = raw_b64.strip()
    if max_bytes is not None:
        approx_max_b64 = ((max_bytes + 2) // 3) * 4 + 1024
        if len(clean_b64) > approx_max_b64:
            raise _payload_too_large_exc(max_bytes)
    try:
        decoded = base64.b64decode(clean_b64, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid base64 encoding in 'raw_bytes_b64'.") from exc
    if len(decoded) < 1:
        raise ValueError("Provide non-empty valid base64 'raw_bytes_b64'.")
    if max_bytes is not None and len(decoded) > max_bytes:
        raise _payload_too_large_exc(max_bytes)
    return decoded


def _parse_optional_json_form_field(form: Any, key: str, expected_type: type) -> Any:
    raw_val = form.get(key)
    if raw_val is None:
        return None
    if not isinstance(raw_val, str):
        raise ValueError(f"Form field '{key}' must be a JSON string.")
    clean = raw_val.strip()
    if not clean:
        return None
    try:
        parsed = parse_strict_json_str(clean)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid {key}: {exc}") from exc
    if not isinstance(parsed, expected_type):
        raise ValueError(f"Invalid {key}: expected {expected_type.__name__}.")
    return parsed


_BACKUP_ENVELOPE_KEYS = (
    "import_mode",
    "preserve_category_rules",
    "new_datafile_name",
    "selected_account_ids",
    "account_overrides",
    "filename",
    "raw_bytes_b64",
    "raw_text",
)


def _validate_backup_import_envelope(state_payload: Dict[str, Any]) -> BackupImportRequest:
    envelope_slice: Dict[str, Any] = {
        k: state_payload[k] for k in _BACKUP_ENVELOPE_KEYS if k in state_payload
    }
    if (
        "payload" in state_payload
        and "tables" not in state_payload
        and "all_items" not in state_payload
    ):
        raw_inner = state_payload["payload"]
        envelope_slice["payload"] = {} if isinstance(raw_inner, dict) else raw_inner
    try:
        return BackupImportRequest.model_validate(envelope_slice)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = first.get("loc") or ()
        field_name = str(loc[0]) if loc else "body"
        msg = str(first.get("msg") or str(exc))
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, ") :]
        else:
            msg = f"Invalid '{field_name}': {msg}"
        raise ValueError(msg) from exc


def _fmt_csv_money(val: Any) -> str:
    if val is None or val == "":
        return ""
    return f"{float(val):.2f}"


def _fmt_csv_shares(val: Any) -> str:
    if val is None or val == "":
        return ""
    fv = float(val)
    if abs(fv) <= 1e-12:
        return ""
    formatted = f"{fv:.6f}".rstrip("0").rstrip(".")
    return formatted or "0"


def _csv_attachment_response(rows: List[List[Any]], filename: str) -> Response:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerows(rows)
    return Response(
        content=buf.getvalue().encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


def register_exports_and_imports_routes(
    app: FastAPI,
    runtime_ns: Any = None,
) -> Dict[str, Any]:
    """
    Mounts bundled sample, backup/archive preview & import, statement/SimpleFIN import,
    and CSV export routes onto `app` and returns the registered route callables.
    """

    @app.get("/api/samples")
    def api_list_samples():
        """Lists bundled sample files (plain `ebenezer_backup_v1` JSON, identical in format to a user export)."""
        samples_dir: Path = _resolve_dep(runtime_ns, "SAMPLES_DIR", SAMPLES_DIR)
        samples: List[Dict[str, Any]] = []
        for path in sorted(samples_dir.glob("*.json")):
            meta = json.loads(path.read_text(encoding="utf-8")).get("meta", {})
            raw_hl = meta.get("highlights")
            highlights = (
                [str(h).strip() for h in raw_hl if str(h).strip()]
                if isinstance(raw_hl, list)
                else ([str(raw_hl).strip()] if raw_hl and str(raw_hl).strip() else [])
            )
            samples.append(
                {
                    "name": path.stem,
                    "display_name": str(meta.get("display_name") or path.stem),
                    "title": str(meta.get("title") or meta.get("display_name") or path.stem),
                    "stage_badge": str(meta.get("stage_badge") or ""),
                    "household_summary": str(meta.get("household_summary") or ""),
                    "net_worth_summary": str(meta.get("net_worth_summary") or ""),
                    "highlights": highlights,
                    "description": str(meta.get("description") or ""),
                    "sort_order": int(meta.get("sort_order", 999)),
                    "reference_date": meta.get("reference_date"),
                }
            )
        samples.sort(key=lambda s: (int(s["sort_order"]), str(s["name"])))
        return {"samples": samples}

    @app.get("/api/samples/{sample_name}")
    def api_get_sample(sample_name: str):
        """Returns one bundled sample file; load it through `/api/backup/import`."""
        if not _SAMPLE_NAME_RE.match(sample_name):
            raise HTTPException(status_code=404, detail="Unknown sample dataset.")
        samples_dir: Path = _resolve_dep(runtime_ns, "SAMPLES_DIR", SAMPLES_DIR)
        path = samples_dir / f"{sample_name}.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Unknown sample dataset.")
        return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))

    @app.get("/api/backup/export")
    def api_export_backup():
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        export_fn = _resolve_dep(runtime_ns, "export_backup_dict", export_backup_dict)
        df_status_fn = _resolve_dep(
            runtime_ns, "get_datafiles_status_readonly", get_datafiles_status_readonly
        )
        init_fn(db_path=db_path)
        state_dict = export_fn(db_path=db_path)
        df_info = df_status_fn()
        slug = df_info.get("active_slug") or "my_household"
        dl_name = (
            "ebenezer_backup.json"
            if slug == "my_household"
            else f"{slug}_ebenezer_backup.json"
        )
        return JSONResponse(
            content=state_dict,
            headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
        )

    @app.post("/api/backup/preview-import")
    async def api_preview_backup_import(request: Request):
        """
        Inspects a JSON archive, `ebenezer_backup_v1` backup, or Quicken/multi-account CSV/TSV
        (multipart `file`, `{"raw_bytes_b64": "...", "filename": "..."}`, or `{"raw_text": "..."}`)
        without mutating SQLite and returns the full account manifest.
        """
        diag_json_payload: Any = None
        diag_raw_text: Optional[str] = None
        diag_raw_bytes: Optional[bytes] = None
        diag_filename: str = ""
        diag_encoding: str = ""
        diag_channel: str = "backup_preview"

        decode_bytes_fn = _resolve_dep(
            runtime_ns, "decode_uploaded_statement_bytes", decode_uploaded_statement_bytes
        )
        preview_backup_fn = _resolve_dep(
            runtime_ns, "preview_backup_import_dict", preview_backup_import_dict
        )
        preview_quicken_fn = _resolve_dep(
            runtime_ns, "preview_quicken_import_text", preview_quicken_import_text
        )

        try:
            max_backup_bytes = resolve_backup_max_upload_bytes()
            ctype = str(request.headers.get("content-type") or "").lower()
            raw_bytes_in: Optional[bytes] = None
            orig_filename: str = ""
            detected_encoding: Optional[str] = None
            decoded_text: Optional[str] = None
            state_payload: Any = None

            if "multipart/form-data" in ctype:
                form = await request.form(max_part_size=max_backup_bytes)
                raw_fn = form.get("filename")
                if raw_fn is not None and not isinstance(raw_fn, str):
                    raise ValueError("'filename' must be a string.")
                raw_file = form.get("file")
                if raw_file is not None and hasattr(raw_file, "read"):
                    raw_bytes_in = await read_bounded_upload_file(raw_file, max_backup_bytes)
                    orig_filename = str(getattr(raw_file, "filename", None) or raw_fn or "")
                    decoded_text, detected_encoding = decode_bytes_fn(
                        raw_bytes_in, filename=orig_filename
                    )
                elif form.get("raw_text") is not None and not isinstance(form.get("raw_text"), str):
                    raise ValueError("'raw_text' must be a string.")
                elif isinstance(form.get("raw_text"), str) and str(form.get("raw_text")).strip():
                    orig_filename = str(raw_fn or "")
                    decoded_text = str(form.get("raw_text"))
                    raw_bytes_in = decoded_text.encode("utf-8")
                    if len(raw_bytes_in) > max_backup_bytes:
                        raise _payload_too_large_exc(max_backup_bytes)
                    detected_encoding = "utf-8"
                else:
                    raise ValueError("Provide a backup/archive file or raw_text to preview.")
            else:
                raw_body = await read_bounded_request_body(request, max_backup_bytes)
                try:
                    state_payload = parse_strict_json_str(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise RequestValidationError(
                        [{"loc": ("body",), "msg": f"Invalid JSON payload: {exc}", "type": "value_error"}]
                    ) from exc
                if not isinstance(state_payload, dict):
                    raise RequestValidationError(
                        [{"loc": ("body",), "msg": "Input should be a valid dictionary", "type": "dict_type"}]
                    )
                diag_json_payload = state_payload
                _validate_backup_import_envelope(state_payload)
                if isinstance(state_payload.get("raw_bytes_b64"), str):
                    raw_bytes_in = _decode_b64_payload(
                        state_payload["raw_bytes_b64"], max_bytes=max_backup_bytes
                    )
                    orig_filename = str(state_payload.get("filename") or "")
                    decoded_text, detected_encoding = decode_bytes_fn(
                        raw_bytes_in, filename=orig_filename
                    )
                elif isinstance(state_payload.get("raw_text"), str):
                    return await asyncio.to_thread(
                        preview_quicken_fn, state_payload["raw_text"].lstrip("\ufeff")
                    )
                else:
                    unwrapped = (
                        state_payload["payload"]
                        if (
                            isinstance(state_payload.get("payload"), dict)
                            and "tables" not in state_payload
                            and "all_items" not in state_payload
                        )
                        else state_payload
                    )
                    return await asyncio.to_thread(preview_backup_fn, unwrapped)

            clean_text = (decoded_text or "").lstrip("\ufeff")
            diag_filename = orig_filename
            diag_encoding = detected_encoding or ""
            looks_json = orig_filename.lower().endswith(".json") or clean_text.lstrip().startswith("{")
            if looks_json:
                try:
                    parsed_json = parse_strict_json_str(clean_text)
                except (json.JSONDecodeError, ValueError) as exc:
                    diag_raw_text = clean_text
                    diag_raw_bytes = raw_bytes_in
                    diag_json_payload = {"raw_text": clean_text}
                    raise ValueError(f"Invalid JSON archive: {exc}") from exc
                if not isinstance(parsed_json, dict):
                    diag_json_payload = {"payload": parsed_json}
                    raise ValueError("JSON archive must decode to a JSON object.")
                diag_json_payload = parsed_json
                diag_raw_text = None
                diag_raw_bytes = None
                unwrapped = (
                    parsed_json["payload"]
                    if (
                        isinstance(parsed_json.get("payload"), dict)
                        and "tables" not in parsed_json
                        and "all_items" not in parsed_json
                    )
                    else parsed_json
                )
                res = await asyncio.to_thread(preview_backup_fn, unwrapped)
            else:
                diag_channel = "quicken_csv"
                diag_raw_text = clean_text
                diag_raw_bytes = raw_bytes_in
                diag_json_payload = {"raw_text": clean_text}
                res = await asyncio.to_thread(preview_quicken_fn, clean_text)

            if detected_encoding:
                res["detected_encoding"] = detected_encoding
            return res
        except ValueError as exc:
            logger.info("Backup preview validation error: %s", exc)
            diag = build_zero_pii_import_diagnostic(
                raw_text=diag_raw_text,
                raw_bytes=diag_raw_bytes,
                json_payload=diag_json_payload,
                filename=diag_filename,
                detected_encoding=diag_encoding,
                channel=diag_channel,
                error_message=str(exc),
            )
            return JSONResponse(
                status_code=400,
                content={
                    "detail": str(exc),
                    "diagnostic_report": diag,
                    "support_email": SUPPORT_EMAIL,
                },
            )

    @app.post("/api/backup/import")
    async def api_import_backup(
        request: Request,
        preserve_category_rules: bool = False,
    ):
        """
        Imports a `ebenezer_backup_v1` backup, Moneydance `.json` archive, or Quicken CSV/TSV
        (multipart `file`, JSON `raw_bytes_b64` + `filename`, `raw_text`, `payload`, or raw dict)
        supporting `import_mode` in `{"replace", "replace_accounts", "merge", "new_file"}`
        and `preserve_category_rules` (`False` by default on `replace_accounts`).
        """
        diag_json_payload: Any = None
        diag_raw_text: Optional[str] = None
        diag_raw_bytes: Optional[bytes] = None
        diag_filename: str = ""
        diag_encoding: str = ""
        diag_channel: str = "backup_import"

        decode_bytes_fn = _resolve_dep(
            runtime_ns, "decode_uploaded_statement_bytes", decode_uploaded_statement_bytes
        )
        convert_quicken_fn = _resolve_dep(
            runtime_ns, "convert_quicken_to_backup_dict", convert_quicken_to_backup_dict
        )

        try:
            max_backup_bytes = resolve_backup_max_upload_bytes()
            ctype = str(request.headers.get("content-type") or "").lower()
            selected_ids = None
            overrides = None
            import_mode = "replace"
            new_datafile_name: Optional[str] = None
            eff_preserve_cat_rules = bool(preserve_category_rules)

            raw_bytes_in: Optional[bytes] = None
            orig_filename: str = ""
            detected_encoding: Optional[str] = None
            decoded_text: Optional[str] = None
            raw_dict: Any = None

            if "multipart/form-data" in ctype:
                form = await request.form(max_part_size=max_backup_bytes)
                raw_fn = form.get("filename")
                raw_pcr_form = form.get("preserve_category_rules")
                parsed_pcr_bool: Optional[bool] = None
                if raw_pcr_form is not None:
                    if not isinstance(raw_pcr_form, str):
                        raise ValueError("'preserve_category_rules' must be a boolean.")
                    if raw_pcr_form.strip() != "":
                        pcr_s = raw_pcr_form.strip().lower()
                        if pcr_s in ("true", "1", "yes"):
                            parsed_pcr_bool = True
                        elif pcr_s in ("false", "0", "no"):
                            parsed_pcr_bool = False
                        else:
                            raise ValueError("'preserve_category_rules' must be a boolean.")
                raw_sel = _parse_optional_json_form_field(form, "selected_account_ids_json", list)
                if raw_sel is None:
                    raw_sel = _parse_optional_json_form_field(form, "selected_account_ids", list)
                raw_ovr = _parse_optional_json_form_field(form, "account_overrides_json", dict)
                if raw_ovr is None:
                    raw_ovr = _parse_optional_json_form_field(form, "account_overrides", dict)
                env_req = _validate_backup_import_envelope(
                    {
                        "import_mode": form.get("import_mode"),
                        "new_datafile_name": form.get("new_datafile_name"),
                        "filename": raw_fn,
                        "preserve_category_rules": parsed_pcr_bool,
                        "selected_account_ids": raw_sel,
                        "account_overrides": raw_ovr,
                    }
                )
                import_mode = env_req.import_mode
                new_datafile_name = env_req.new_datafile_name
                selected_ids = env_req.selected_account_ids
                overrides = env_req.account_overrides
                if env_req.preserve_category_rules is not None:
                    eff_preserve_cat_rules = env_req.preserve_category_rules

                raw_file = form.get("file")
                if raw_file is not None and hasattr(raw_file, "read"):
                    raw_bytes_in = await read_bounded_upload_file(raw_file, max_backup_bytes)
                    orig_filename = str(getattr(raw_file, "filename", None) or raw_fn or "")
                    decoded_text, detected_encoding = decode_bytes_fn(
                        raw_bytes_in, filename=orig_filename
                    )
                elif form.get("raw_text") is not None and not isinstance(form.get("raw_text"), str):
                    raise ValueError("'raw_text' must be a string.")
                elif isinstance(form.get("raw_text"), str) and str(form.get("raw_text")).strip():
                    orig_filename = str(raw_fn or "")
                    decoded_text = str(form.get("raw_text"))
                    raw_bytes_in = decoded_text.encode("utf-8")
                    if len(raw_bytes_in) > max_backup_bytes:
                        raise _payload_too_large_exc(max_backup_bytes)
                    detected_encoding = "utf-8"
                else:
                    raise ValueError("Provide a backup/archive file or raw_text to import.")
            else:
                raw_body = await read_bounded_request_body(request, max_backup_bytes)
                try:
                    state_payload = parse_strict_json_str(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise RequestValidationError(
                        [{"loc": ("body",), "msg": f"Invalid JSON payload: {exc}", "type": "value_error"}]
                    ) from exc
                if not isinstance(state_payload, dict):
                    raise RequestValidationError(
                        [{"loc": ("body",), "msg": "Input should be a valid dictionary", "type": "dict_type"}]
                    )
                diag_json_payload = state_payload
                env_req = _validate_backup_import_envelope(state_payload)
                if env_req.preserve_category_rules is not None:
                    eff_preserve_cat_rules = env_req.preserve_category_rules
                selected_ids = env_req.selected_account_ids
                overrides = env_req.account_overrides
                import_mode = env_req.import_mode
                new_datafile_name = env_req.new_datafile_name

                if env_req.raw_bytes_b64 is not None:
                    raw_bytes_in = _decode_b64_payload(
                        env_req.raw_bytes_b64, max_bytes=max_backup_bytes
                    )
                    orig_filename = str(env_req.filename or "")
                    decoded_text, detected_encoding = decode_bytes_fn(
                        raw_bytes_in, filename=orig_filename
                    )
                elif env_req.raw_text is not None:
                    raw_dict = await asyncio.to_thread(
                        convert_quicken_fn,
                        env_req.raw_text.lstrip("\ufeff"),
                        selected_account_ids=selected_ids,
                        account_overrides=overrides,
                    )
                    selected_ids = None
                    overrides = None
                elif (
                    isinstance(state_payload.get("payload"), dict)
                    and "tables" not in state_payload
                    and "all_items" not in state_payload
                ):
                    raw_dict = state_payload["payload"]
                else:
                    raw_dict = state_payload

            if decoded_text is not None:
                clean_text = decoded_text.lstrip("\ufeff")
                diag_filename = orig_filename
                diag_encoding = detected_encoding or ""
                looks_json = orig_filename.lower().endswith(".json") or clean_text.lstrip().startswith("{")
                if looks_json:
                    try:
                        parsed_json = parse_strict_json_str(clean_text)
                    except (json.JSONDecodeError, ValueError) as exc:
                        diag_raw_text = clean_text
                        diag_raw_bytes = raw_bytes_in
                        diag_json_payload = {"raw_text": clean_text}
                        raise ValueError(f"Invalid JSON archive: {exc}") from exc
                    if not isinstance(parsed_json, dict):
                        diag_json_payload = {"payload": parsed_json}
                        raise ValueError("JSON archive must decode to a JSON object.")
                    diag_json_payload = parsed_json
                    diag_raw_text = None
                    diag_raw_bytes = None
                    if (
                        isinstance(parsed_json.get("payload"), dict)
                        and "tables" not in parsed_json
                        and "all_items" not in parsed_json
                    ):
                        raw_dict = parsed_json["payload"]
                    else:
                        raw_dict = parsed_json
                else:
                    diag_channel = "quicken_csv"
                    diag_raw_text = clean_text
                    diag_raw_bytes = raw_bytes_in
                    diag_json_payload = {"raw_text": clean_text}
                    raw_dict = await asyncio.to_thread(
                        convert_quicken_fn,
                        clean_text,
                        selected_account_ids=selected_ids,
                        account_overrides=overrides,
                    )
                    selected_ids = None
                    overrides = None

            def _execute_backup_import() -> Dict[str, Any]:
                df_status_fn = _resolve_dep(
                    runtime_ns, "get_datafiles_status_readonly", get_datafiles_status_readonly
                )
                is_demo_fn = _resolve_dep(runtime_ns, "is_demo_datafile_slug", is_demo_datafile_slug)
                create_df_fn = _resolve_dep(runtime_ns, "create_datafile", create_datafile)
                switch_df_fn = _resolve_dep(runtime_ns, "switch_datafile", switch_datafile)
                delete_df_fn = _resolve_dep(runtime_ns, "delete_datafile", delete_datafile)
                import_backup_fn = _resolve_dep(runtime_ns, "import_backup_dict", import_backup_dict)
                seed_market_fn = _resolve_dep(
                    runtime_ns,
                    "seed_offline_market_data_if_available",
                    seed_offline_market_data_if_available,
                )

                with DB_WRITE_LOCK:
                    prev_df_status = df_status_fn()
                    prev_slug = str(prev_df_status.get("active_slug") or "")
                    prev_db = _resolve_db_path_from_ns(runtime_ns)
                    created_df_info: Optional[Dict[str, Any]] = None
                    created_slug = ""
                    if import_mode == "new_file":
                        eff_name = str(new_datafile_name or "").strip() or "Imported Data File"
                        seed_prof = (
                            prev_db if (prev_db.is_file() and not is_demo_fn(prev_slug)) else None
                        )
                        created_df_info = create_df_fn(
                            display_name=eff_name,
                            switch_to=False,
                            seed_market_from_db=prev_db if prev_db.is_file() else None,
                            seed_profile_from_db=seed_prof,
                        )
                        created_meta = created_df_info.get("datafile") or {}
                        created_slug = str(created_meta.get("slug") or "")
                        target_db = Path(
                            created_meta.get("db_path") or created_df_info["active_db_path"]
                        )
                        eff_db_mode = "replace"
                    else:
                        target_db = prev_db
                        eff_db_mode = import_mode

                    try:
                        row_counts = import_backup_fn(
                            raw_dict,
                            db_path=target_db,
                            selected_account_ids=selected_ids,
                            account_overrides=overrides,
                            import_mode=eff_db_mode,
                            preserve_category_rules=eff_preserve_cat_rules,
                        )
                        seed_market_fn(db_path=target_db)
                        if created_slug:
                            switched_state = switch_df_fn(created_slug)
                            switched_entry = next(
                                (
                                    f
                                    for f in (switched_state.get("files") or [])
                                    if f.get("slug") == created_slug
                                ),
                                created_df_info.get("datafile") if created_df_info else None,
                            )
                            created_df_info = {**switched_state, "datafile": switched_entry}
                    except Exception:
                        if created_df_info is not None:
                            if prev_slug and prev_slug != created_slug:
                                try:
                                    cur_active = str((df_status_fn().get("active_slug")) or "")
                                    if cur_active == created_slug:
                                        switch_df_fn(prev_slug)
                                except Exception:
                                    logger.warning(
                                        "Failed to restore active datafile '%s' during new_file rollback.",
                                        prev_slug,
                                    )
                            if created_slug:
                                try:
                                    delete_df_fn(created_slug)
                                except Exception:
                                    logger.warning(
                                        "Failed to delete orphaned datafile '%s' during new_file rollback.",
                                        created_slug,
                                    )
                        raise

                    out: Dict[str, Any] = {
                        "imported": True,
                        "import_mode": import_mode,
                        "preserve_category_rules": eff_preserve_cat_rules,
                        "row_counts": row_counts,
                        "datafiles": df_status_fn(),
                    }
                    if detected_encoding:
                        out["detected_encoding"] = detected_encoding
                    if created_df_info is not None:
                        out["datafile"] = created_df_info.get("datafile")
                    return out

            return await asyncio.to_thread(_execute_backup_import)
        except ValueError as exc:
            logger.info("Backup JSON import validation error: %s", exc)
            diag = build_zero_pii_import_diagnostic(
                raw_text=diag_raw_text,
                raw_bytes=diag_raw_bytes,
                json_payload=diag_json_payload,
                filename=diag_filename,
                detected_encoding=diag_encoding,
                channel=diag_channel,
                error_message=str(exc),
            )
            return JSONResponse(
                status_code=400,
                content={
                    "detail": str(exc),
                    "diagnostic_report": diag,
                    "support_email": SUPPORT_EMAIL,
                },
            )

    @app.post("/api/datafiles/import-db")
    async def api_import_sqlite_datafile(request: Request):
        max_backup_bytes = resolve_backup_max_upload_bytes()
        import_db_fn = _resolve_dep(
            runtime_ns, "import_sqlite_datafile", import_sqlite_datafile
        )
        seed_market_fn = _resolve_dep(
            runtime_ns,
            "seed_offline_market_data_if_available",
            seed_offline_market_data_if_available,
        )
        try:
            ctype = str(request.headers.get("content-type") or "").lower()
            raw_bytes_in: Optional[bytes] = None
            orig_filename = "household.db"
            raw_display_name: Optional[str] = None

            if "multipart/form-data" in ctype:
                try:
                    form = await request.form(max_part_size=max_backup_bytes)
                except Exception as exc:
                    det_l = str(getattr(exc, "detail", "") or "").lower()
                    if getattr(exc, "status_code", None) == 400 and (
                        "maximum size" in det_l or "exceeded" in det_l or "too large" in det_l
                    ):
                        raise _payload_too_large_exc(max_backup_bytes) from exc
                    raise
                raw_file = form.get("file")
                if raw_file is None or not hasattr(raw_file, "read"):
                    raise ValueError("Provide an Ebenezer Money SQLite data file (.db) to open.")
                raw_bytes_in = await read_bounded_upload_file(raw_file, max_backup_bytes)
                orig_filename = str(
                    getattr(raw_file, "filename", None) or form.get("filename") or "household.db"
                ).strip() or "household.db"
                raw_dn = form.get("display_name")
                if raw_dn is not None:
                    if not isinstance(raw_dn, str):
                        raise ValueError("'display_name' must be a string.")
                    if raw_dn.strip():
                        raw_display_name = raw_dn.strip()
            else:
                raw_body = await read_bounded_request_body(request, max_backup_bytes)
                try:
                    body_dict = parse_strict_json_str(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise RequestValidationError(
                        [{"loc": ("body",), "msg": f"Invalid JSON payload: {exc}", "type": "value_error"}]
                    ) from exc
                if not isinstance(body_dict, dict):
                    raise RequestValidationError(
                        [{"loc": ("body",), "msg": "Input should be a valid dictionary", "type": "dict_type"}]
                    )
                raw_b64 = body_dict.get("raw_bytes_b64")
                if not isinstance(raw_b64, str) or not raw_b64.strip():
                    raise ValueError("Provide non-empty valid base64 'raw_bytes_b64'.")
                raw_bytes_in = _decode_b64_payload(raw_b64, max_bytes=max_backup_bytes)
                raw_fn = body_dict.get("filename")
                if raw_fn is not None and not isinstance(raw_fn, str):
                    raise ValueError("'filename' must be a string.")
                orig_filename = str(raw_fn or "household.db").strip() or "household.db"
                raw_dn = body_dict.get("display_name")
                if raw_dn is not None:
                    if not isinstance(raw_dn, str):
                        raise ValueError("'display_name' must be a string.")
                    if raw_dn.strip():
                        raw_display_name = raw_dn.strip()

            def _run_db_import() -> Dict[str, Any]:
                with progress_scope(
                    "datafile_import",
                    "Opening Ebenezer Money data file…",
                    current=1,
                    total=2,
                ):
                    res = import_db_fn(
                        raw_bytes_in,
                        filename=orig_filename,
                        display_name=raw_display_name,
                        switch_to=True,
                    )
                    active_db_str = str(res.get("active_db_path") or "")
                    if active_db_str:
                        seed_market_fn(db_path=Path(active_db_str))
                    clear_dashboard_payload_cache()
                    return res

            return await asyncio.to_thread(_run_db_import)
        except PayloadTooLargeError:
            raise
        except RequestValidationError:
            raise
        except ValueError as exc:
            logger.info("SQLite datafile import validation error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/transactions/simplefin-credentials")
    def api_delete_simplefin_credentials(clear_mappings: bool = False):
        disconnect_fn = _resolve_dep(
            runtime_ns, "disconnect_simplefin_credentials", disconnect_simplefin_credentials
        )
        return disconnect_fn(
            clear_account_mappings=clear_mappings,
            db_path=_resolve_db_path_from_ns(runtime_ns),
        )

    @app.post("/api/transactions/preview-csv")
    async def api_preview_csv_transactions(request: Request):
        clean_csv_text = ""
        raw_bytes_in: Optional[bytes] = None
        orig_filename = "statement.csv"
        detected_encoding = "utf-8"

        decode_bytes_fn = _resolve_dep(
            runtime_ns, "decode_uploaded_statement_bytes", decode_uploaded_statement_bytes
        )
        inspect_csv_fn = _resolve_dep(
            runtime_ns, "inspect_csv_headers_and_preview", inspect_csv_headers_and_preview
        )

        try:
            ctype = str(request.headers.get("content-type") or "").lower()
            acct_opt: Optional[int] = None
            col_mapping: Optional[Dict[str, Any]] = None

            if "multipart/form-data" in ctype:
                try:
                    form = await request.form(max_part_size=TX_MAX_UPLOAD_BYTES)
                except Exception as exc:
                    det_l = str(getattr(exc, "detail", "") or "").lower()
                    if getattr(exc, "status_code", None) == 400 and (
                        "maximum size" in det_l or "exceeded" in det_l or "too large" in det_l
                    ):
                        raise _payload_too_large_exc(TX_MAX_UPLOAD_BYTES) from exc
                    raise
                raw_aid = form.get("account_id")
                if raw_aid is not None and str(raw_aid).strip() != "":
                    aid_str = str(raw_aid).strip()
                    if not re.fullmatch(r"-?\d+", aid_str):
                        raise RequestValidationError(
                            [{"loc": ("body", "account_id"), "msg": "account_id must be an integer.", "type": "int_parsing"}]
                        )
                    aid_val = int(aid_str)
                    if aid_val > 0:
                        acct_opt = aid_val

                col_mapping = _parse_optional_json_form_field(form, "column_mapping_json", dict)
                if col_mapping is None:
                    col_mapping = _parse_optional_json_form_field(form, "column_mapping", dict)
                if col_mapping is not None:
                    for mk, mv in col_mapping.items():
                        if mv is not None and not isinstance(mv, (str, bool)):
                            raise ValueError(f"Invalid column_mapping value for '{mk}'.")

                raw_file = form.get("file")
                if raw_file is not None and hasattr(raw_file, "read"):
                    raw_bytes_in = await read_bounded_upload_file(
                        raw_file, TX_MAX_UPLOAD_BYTES
                    )
                    orig_filename = (
                        str(getattr(raw_file, "filename", None) or form.get("filename") or "statement.csv").strip()
                        or "statement.csv"
                    )
                    decoded, detected_encoding = decode_bytes_fn(
                        raw_bytes_in, filename=orig_filename
                    )
                    clean_csv_text = decoded.lstrip("\ufeff")
                else:
                    raw_txt_field = (
                        form.get("csv_text") if form.get("csv_text") is not None else form.get("raw_text")
                    )
                    if not isinstance(raw_txt_field, str) or len(raw_txt_field) < 1:
                        raise RequestValidationError(
                            [{"loc": ("body",), "msg": "Provide non-empty 'file', 'csv_text', or 'raw_text'.", "type": "value_error"}]
                        )
                    orig_filename = str(form.get("filename") or "statement.csv").strip() or "statement.csv"
                    clean_csv_text = raw_txt_field.lstrip("\ufeff")
                    raw_bytes_in = clean_csv_text.encode("utf-8")
                    if len(raw_bytes_in) > TX_MAX_UPLOAD_BYTES:
                        raise _payload_too_large_exc(TX_MAX_UPLOAD_BYTES)
                    detected_encoding = "utf-8"
            else:
                raw_body = await read_bounded_request_body(
                    request, TX_MAX_UPLOAD_BYTES
                )
                try:
                    req = CSVPreviewRequest.model_validate_json(raw_body)
                except ValidationError as exc:
                    raise RequestValidationError(exc.errors()) from exc
                acct_opt = req.account_id if (req.account_id is not None and req.account_id > 0) else None
                col_mapping = req.column_mapping
                orig_filename = (req.filename or "statement.csv").strip() or "statement.csv"
                if req.raw_bytes_b64 is not None:
                    raw_bytes_in = _decode_b64_payload(
                        req.raw_bytes_b64, max_bytes=TX_MAX_UPLOAD_BYTES
                    )
                    decoded, detected_encoding = decode_bytes_fn(
                        raw_bytes_in, filename=orig_filename
                    )
                    clean_csv_text = decoded.lstrip("\ufeff")
                else:
                    clean_csv_text = (req.csv_text or "").lstrip("\ufeff")
                    raw_bytes_in = clean_csv_text.encode("utf-8")
                    if len(raw_bytes_in) > TX_MAX_UPLOAD_BYTES:
                        raise _payload_too_large_exc(TX_MAX_UPLOAD_BYTES)
                    detected_encoding = "utf-8"

            preview_res = await asyncio.to_thread(
                inspect_csv_fn,
                csv_text=clean_csv_text,
                account_id=acct_opt,
                column_mapping=col_mapping,
                db_path=_resolve_db_path_from_ns(runtime_ns),
            )
            preview_res["detected_encoding"] = detected_encoding
            preview_res["support_email"] = SUPPORT_EMAIL
            if not preview_res.get("valid"):
                preview_res["diagnostic_report"] = build_zero_pii_import_diagnostic(
                    raw_text=clean_csv_text,
                    raw_bytes=raw_bytes_in,
                    filename=orig_filename,
                    detected_encoding=detected_encoding,
                    channel="csv",
                    error_message="CSV preview reported column mapping or row validation errors.",
                    line_errors=preview_res.get("line_errors"),
                    resolved_mapping=preview_res.get("resolved_mapping"),
                    preamble_rows_skipped=int(preview_res.get("preamble_rows_skipped") or 0),
                )
            else:
                preview_res["diagnostic_report"] = ""
            return preview_res
        except CSVValidationError as exc:
            logger.info("CSV preview validation error: %s", exc)
            diag = build_zero_pii_import_diagnostic(
                raw_text=clean_csv_text,
                raw_bytes=raw_bytes_in,
                filename=orig_filename,
                detected_encoding=detected_encoding,
                channel="csv",
                error_message=str(exc),
                line_errors=exc.line_errors,
                resolved_mapping=exc.resolved_mapping,
                preamble_rows_skipped=exc.preamble_rows_skipped,
            )
            return JSONResponse(
                status_code=400,
                content={
                    "detail": str(exc),
                    "line_errors": exc.line_errors,
                    "zero_pii_ai_prompt": ZERO_PII_AI_CONVERTER_PROMPT,
                    "diagnostic_report": diag,
                    "support_email": SUPPORT_EMAIL,
                },
            )
        except ValueError as exc:
            logger.info("CSV preview validation error: %s", exc)
            diag = build_zero_pii_import_diagnostic(
                raw_text=clean_csv_text,
                raw_bytes=raw_bytes_in,
                filename=orig_filename,
                detected_encoding=detected_encoding,
                channel="csv",
                error_message=str(exc),
            )
            return JSONResponse(
                status_code=400,
                content={
                    "detail": str(exc),
                    "diagnostic_report": diag,
                    "support_email": SUPPORT_EMAIL,
                },
            )

    @app.post("/api/transactions/import-file")
    async def api_import_transaction_file(request: Request):
        decode_bytes_fn = _resolve_dep(
            runtime_ns, "decode_uploaded_statement_bytes", decode_uploaded_statement_bytes
        )
        import_ofx_fn = _resolve_dep(
            runtime_ns, "import_ofx_transactions", import_ofx_transactions
        )
        import_csv_fn = _resolve_dep(
            runtime_ns, "import_csv_transactions", import_csv_transactions
        )

        try:
            form = await request.form(max_part_size=TX_MAX_UPLOAD_BYTES)
        except Exception as exc:
            det_l = str(getattr(exc, "detail", "") or "").lower()
            if getattr(exc, "status_code", None) == 400 and (
                "maximum size" in det_l or "exceeded" in det_l or "too large" in det_l
            ):
                raise _payload_too_large_exc(TX_MAX_UPLOAD_BYTES) from exc
            raise

        account_id = 0
        raw_aid = form.get("account_id")
        if raw_aid is not None and str(raw_aid).strip() != "":
            aid_str = str(raw_aid).strip()
            if not re.fullmatch(r"-?\d+", aid_str):
                raise RequestValidationError(
                    [{"loc": ("body", "account_id"), "msg": "account_id must be an integer.", "type": "int_parsing"}]
                )
            account_id = int(aid_str)

        raw_file_field = form.get("file")
        file: Optional[Any] = (
            raw_file_field if (raw_file_field is not None and hasattr(raw_file_field, "read")) else None
        )
        raw_text_field = form.get("raw_text")
        if raw_text_field is not None and not isinstance(raw_text_field, str):
            raise RequestValidationError(
                [{"loc": ("body", "raw_text"), "msg": "raw_text must be a string.", "type": "string_type"}]
            )
        raw_text: Optional[str] = raw_text_field
        raw_fn_field = form.get("filename")
        filename: Optional[str] = str(raw_fn_field) if raw_fn_field is not None else None
        raw_cm_field = form.get("column_mapping_json")
        column_mapping_json: Optional[str] = (
            str(raw_cm_field) if raw_cm_field is not None else None
        )
        raw_sm_field = form.get("save_mapping")
        save_mapping = str(raw_sm_field or "").strip().lower() in ("1", "true", "yes", "on")

        if file is not None:
            raw_bytes = await read_bounded_upload_file(file, TX_MAX_UPLOAD_BYTES)
            orig_filename = getattr(file, "filename", None) or filename or ""
            text, detected_encoding = decode_bytes_fn(raw_bytes, filename=orig_filename)
        elif raw_text is not None and raw_text.strip():
            orig_filename = (filename or "pasted_transactions.csv").strip() or "pasted_transactions.csv"
            raw_bytes = raw_text.encode("utf-8")
            if len(raw_bytes) > TX_MAX_UPLOAD_BYTES:
                raise _payload_too_large_exc(TX_MAX_UPLOAD_BYTES)
            text = raw_text.lstrip("\ufeff")
            detected_encoding = "utf-8"
        else:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": "Provide a statement file or pasted spreadsheet / CSV text.",
                    "support_email": SUPPORT_EMAIL,
                },
            )
        fname = orig_filename.lower()
        parsed_mapping: Optional[Dict[str, str]] = None
        if column_mapping_json and column_mapping_json.strip():
            try:
                loaded_map = parse_strict_json_str(column_mapping_json)
                if not isinstance(loaded_map, dict):
                    raise ValueError("column_mapping_json must decode to a JSON object.")
                parsed_mapping = {str(k): ("" if v is None else str(v)) for k, v in loaded_map.items()}
            except (json.JSONDecodeError, ValueError) as exc:
                err_msg = f"Invalid column_mapping_json: {exc}"
                logger.info("Import file mapping JSON error: %s", err_msg)
                diag = build_zero_pii_import_diagnostic(
                    raw_text=text,
                    raw_bytes=raw_bytes,
                    filename=orig_filename,
                    detected_encoding=detected_encoding,
                    error_message=err_msg,
                )
                return JSONResponse(
                    status_code=400,
                    content={
                        "detail": err_msg,
                        "diagnostic_report": diag,
                        "support_email": SUPPORT_EMAIL,
                    },
                )

        upper_probe = text[:4096].upper()
        is_ofx_payload = (
            fname.endswith((".ofx", ".qfx"))
            or "<OFX" in upper_probe
            or "<STMTTRN" in upper_probe
            or "<INVTRANLIST" in upper_probe
        )

        try:
            if is_ofx_payload:
                if account_id <= 0:
                    raise ValueError("Select a target account before importing an OFX or QFX statement.")
                ofx_res = await asyncio.to_thread(
                    import_ofx_fn,
                    account_id=account_id,
                    ofx_text=text,
                    db_path=_resolve_db_path_from_ns(runtime_ns),
                )
                ofx_res["detected_encoding"] = detected_encoding
                return ofx_res
            csv_res = await asyncio.to_thread(
                import_csv_fn,
                account_id=account_id if account_id > 0 else None,
                csv_text=text,
                column_mapping=parsed_mapping,
                save_mapping=bool(save_mapping),
                db_path=_resolve_db_path_from_ns(runtime_ns),
            )
            csv_res["detected_encoding"] = detected_encoding
            return csv_res
        except CSVValidationError as exc:
            logger.info("CSV import validation failure (%d row errors)", len(exc.line_errors))
            diag = build_zero_pii_import_diagnostic(
                raw_text=text,
                raw_bytes=raw_bytes,
                filename=orig_filename,
                detected_encoding=detected_encoding,
                channel="csv",
                error_message=str(exc),
                line_errors=exc.line_errors,
                resolved_mapping=exc.resolved_mapping,
                preamble_rows_skipped=exc.preamble_rows_skipped,
            )
            return JSONResponse(
                status_code=400,
                content={
                    "detail": str(exc),
                    "line_errors": exc.line_errors,
                    "zero_pii_ai_prompt": ZERO_PII_AI_CONVERTER_PROMPT,
                    "diagnostic_report": diag,
                    "support_email": SUPPORT_EMAIL,
                },
            )
        except ValueError as exc:
            logger.info("Statement file import validation error: %s", exc)
            diag = build_zero_pii_import_diagnostic(
                raw_text=text,
                raw_bytes=raw_bytes,
                filename=orig_filename,
                detected_encoding=detected_encoding,
                channel="ofx" if is_ofx_payload else "csv",
                error_message=str(exc),
            )
            return JSONResponse(
                status_code=400,
                content={
                    "detail": str(exc),
                    "diagnostic_report": diag,
                    "support_email": SUPPORT_EMAIL,
                },
            )

    @app.get("/api/export/transactions.csv")
    def api_export_transactions_csv(
        account_id: Optional[int] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        bucket: Optional[str] = Query(default=None),
        search: Optional[str] = None,
        include_superseded: bool = False,
        include_closed: bool = Query(default=True),
    ):
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        query_tx_fn = _resolve_dep(runtime_ns, "query_transactions", query_transactions)
        ledgers_fn = _resolve_dep(runtime_ns, "compute_account_ledgers", compute_account_ledgers)
        init_fn(db_path=db_path)
        norm_category = category
        if norm_category is not None and norm_category.strip().lower().startswith("exact:"):
            norm_category = norm_category.strip()[len("exact:") :].strip()
        try:
            all_txs: List[Dict[str, Any]] = []
            offset = 0
            page_size = 5000
            accepts_ledger = False
            try:
                sig = inspect.signature(query_tx_fn)
                accepts_ledger = "ledger" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_ledger = False
            shared_ledger = ledgers_fn(db_path=db_path) if accepts_ledger else None
            while True:
                extra_kw: Dict[str, Any] = {"ledger": shared_ledger} if accepts_ledger else {}
                page = query_tx_fn(
                    account_id=account_id,
                    start_date=start_date,
                    end_date=end_date,
                    category=norm_category,
                    bucket=bucket,
                    search=search,
                    include_superseded=include_superseded,
                    include_closed=include_closed,
                    limit=page_size,
                    offset=offset,
                    db_path=db_path,
                    **extra_kw,
                )
                batch = page.get("transactions") or []
                all_txs.extend(batch)
                if not page.get("truncated") or not batch:
                    break
                offset += len(batch)
        except ValueError as exc:
            logger.info("Validation error on transactions CSV export: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        header = [
            "Date", "Account", "Account_Type", "Type", "Payee", "Category",
            "Transfer_Account", "Split", "Ticker", "Shares", "Price", "Fee",
            "Amount", "Running_Cash", "Reconciled", "Status", "Memo", "External_ID",
        ]
        csv_rows: List[List[Any]] = [header]
        for tx in all_txs:
            date_cell = sanitize_csv_text_cell(str(tx.get("posted_date") or "")[:10])
            acct_cell = sanitize_csv_text_cell(tx.get("account_name") or "")
            acct_type_cell = sanitize_csv_text_cell(tx.get("account_type") or "")
            payee_cell = sanitize_csv_text_cell(tx.get("payee") or "")
            reconciled_cell = "yes" if bool(tx.get("reconciled")) else "no"
            status_cell = sanitize_csv_text_cell(tx.get("reconcile_status") or "active")
            ext_id_cell = sanitize_csv_text_cell(tx.get("external_id") or "")
            splits = list(tx.get("splits") or [])
            if bool(tx.get("is_split")) and splits:
                num_legs = len(splits)
                parent_memo = str(tx.get("memo") or "").strip()
                for leg_idx, leg in enumerate(splits, start=1):
                    leg_type = (
                        "transfer"
                        if leg.get("transfer_account_id") is not None
                        else infer_cash_tx_type(
                            float(leg.get("amount") or 0.0), zero_is_cash_out=True
                        )
                    )
                    leg_memo = str(leg.get("memo") or "").strip()
                    combined_memo = (
                        f"{parent_memo} — {leg_memo}"
                        if (parent_memo and leg_memo and parent_memo != leg_memo)
                        else (leg_memo or parent_memo)
                    )
                    running_cash_cell = (
                        _fmt_csv_money(tx.get("running_cash"))
                        if (leg_idx == num_legs and tx.get("running_cash") is not None)
                        else ""
                    )
                    csv_rows.append(
                        [
                            date_cell,
                            acct_cell,
                            acct_type_cell,
                            sanitize_csv_text_cell(leg_type),
                            payee_cell,
                            sanitize_csv_text_cell(leg.get("category") or ""),
                            sanitize_csv_text_cell(leg.get("counterpart_account_name") or ""),
                            sanitize_csv_text_cell(f"{leg_idx}/{num_legs}"),
                            "",
                            "",
                            "",
                            "",
                            _fmt_csv_money(leg.get("amount", 0.0)),
                            running_cash_cell,
                            reconciled_cell,
                            status_cell,
                            sanitize_csv_text_cell(combined_memo),
                            ext_id_cell,
                        ]
                    )
            else:
                ticker_str = str(tx.get("ticker") or "").strip()
                has_sec = bool(ticker_str and ticker_str.upper() != "CASH")
                csv_rows.append(
                    [
                        date_cell,
                        acct_cell,
                        acct_type_cell,
                        sanitize_csv_text_cell(tx.get("tx_type") or ""),
                        payee_cell,
                        sanitize_csv_text_cell(tx.get("category") or ""),
                        sanitize_csv_text_cell(tx.get("counterpart_account_name") or ""),
                        "",
                        sanitize_csv_text_cell(ticker_str),
                        _fmt_csv_shares(tx.get("shares_delta")) if has_sec else "",
                        f"{float(tx.get('price_per_share') or 0.0):.4f}".rstrip("0").rstrip(".")
                        if has_sec and float(tx.get("price_per_share") or 0.0) != 0.0
                        else "",
                        _fmt_csv_money(tx.get("fee"))
                        if has_sec and float(tx.get("fee") or 0.0) != 0.0
                        else "",
                        _fmt_csv_money(tx.get("amount", 0.0)),
                        _fmt_csv_money(tx.get("running_cash"))
                        if tx.get("running_cash") is not None
                        else "",
                        reconciled_cell,
                        status_cell,
                        sanitize_csv_text_cell(tx.get("memo") or ""),
                        ext_id_cell,
                    ]
                )
        return _csv_attachment_response(csv_rows, "ebenezer_transactions.csv")

    @app.get("/api/export/positions.csv")
    def api_export_positions_csv(
        portfolio_id: Optional[str] = None,
        account_id: Optional[int] = None,
    ):
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        ledgers_fn = _resolve_dep(runtime_ns, "compute_account_ledgers", compute_account_ledgers)
        get_port_fn = _resolve_dep(runtime_ns, "get_portfolio", get_portfolio)
        init_fn(db_path=db_path)
        ledgers = ledgers_fn(db_path=db_path)
        positions = [
            p for p in (ledgers.get("positions") or []) if not bool(p.get("is_closed", False))
        ]
        clean_pid = str(portfolio_id or "").strip()
        if clean_pid and clean_pid.lower() != "all":
            if not get_port_fn(clean_pid, db_path=db_path):
                raise HTTPException(status_code=400, detail=f"Portfolio '{clean_pid}' not found.")
            positions = [
                p
                for p in positions
                if (str(p.get("portfolio_id") or "").strip() or PRIMARY_PORTFOLIO_ID) == clean_pid
            ]
        if account_id is not None and int(account_id) > 0:
            positions = [p for p in positions if int(p.get("account_id") or 0) == int(account_id)]

        header = [
            "Account", "Account_Type", "Owner", "Portfolio_ID", "Ticker",
            "Asset_Class", "Shares", "Avg_Cost", "Cost_Basis", "Last_Price",
            "Market_Value", "Day_Change", "Day_Change_Pct", "Unrealized_Gain", "Unrealized_Gain_Pct",
        ]
        csv_rows: List[List[Any]] = [header]
        for p in positions:
            csv_rows.append(
                [
                    sanitize_csv_text_cell(p.get("account_name") or ""),
                    sanitize_csv_text_cell(p.get("account_type") or ""),
                    sanitize_csv_text_cell(p.get("owner") or ""),
                    sanitize_csv_text_cell(p.get("portfolio_id") or PRIMARY_PORTFOLIO_ID),
                    sanitize_csv_text_cell(p.get("ticker") or ""),
                    sanitize_csv_text_cell(p.get("asset_class") or ""),
                    _fmt_csv_shares(p.get("shares")) or "0",
                    f"{float(p.get('avg_cost_per_share') or 0.0):.4f}",
                    _fmt_csv_money(p.get("cost_basis_total", 0.0)),
                    f"{float(p.get('live_price') or 0.0):.4f}",
                    _fmt_csv_money(p.get("market_value", 0.0)),
                    _fmt_csv_money(p.get("day_change_dollars")),
                    "" if p.get("day_change_pct") is None else f"{float(p.get('day_change_pct')):.2f}",
                    _fmt_csv_money(p.get("unrealized_gain", 0.0)),
                    f"{float(p.get('unrealized_gain_pct') or 0.0):.2f}",
                ]
            )
        return _csv_attachment_response(csv_rows, "ebenezer_positions.csv")

    @app.get("/api/export/projections-schedule.csv")
    def api_export_projections_schedule_csv(
        tax_mode: str = "optimal",
        dollars_mode: Optional[str] = None,
        optimization_goal: Optional[str] = Query(default=None),
        retirement_planning_mode: Optional[str] = Query(default=None),
        retirement_return_basis: Optional[str] = Query(default=None),
        return_haircut: Optional[str] = Query(default=None),
        dp_precision: Optional[str] = Query(default=None),
    ):
        clean_tax = str(tax_mode or "optimal").strip().lower()
        if clean_tax == "naive":
            clean_tax = "no_conversions"
        if clean_tax not in ("optimal", "no_conversions"):
            raise HTTPException(
                status_code=400,
                detail="Invalid tax_mode. Expected 'optimal' or 'no_conversions'.",
            )

        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        get_prof_fn = _resolve_dep(runtime_ns, "get_user_profile", get_user_profile)
        build_dash_fn = _resolve_dep(
            runtime_ns, "build_complete_dashboard_payload", build_complete_dashboard_payload
        )
        init_fn(db_path=db_path)
        if dollars_mode is not None and str(dollars_mode).strip() != "":
            try:
                eff_dollars = normalize_projection_dollars_mode(dollars_mode, strict=True)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            prof = get_prof_fn(db_path=db_path)
            eff_dollars = normalize_projection_dollars_mode(
                prof.get(DecumulationKeys.PROJECTION_DOLLARS_MODE), strict=False
            )

        raw_overrides: Dict[str, Any] = {}
        if optimization_goal is not None:
            raw_overrides["optimization_goal"] = optimization_goal
        if retirement_planning_mode is not None:
            raw_overrides["retirement_planning_mode"] = retirement_planning_mode
        if retirement_return_basis is not None:
            raw_overrides["retirement_return_basis"] = retirement_return_basis
        if return_haircut is not None:
            raw_overrides["return_haircut"] = return_haircut
        if dp_precision is not None:
            raw_overrides["dp_precision"] = dp_precision
        try:
            payload = build_dash_fn(
                db_path=db_path,
                profile_overrides=raw_overrides or None,
            )
        except OperationCancelledError as exc:
            logger.info("Projections schedule CSV export cancelled cooperatively: %s", exc)
            return JSONResponse(
                status_code=200,
                content={"cancelled": True},
                headers={"Cache-Control": "no-store"},
            )
        except ValueError as exc:
            logger.info("Validation error on projections CSV export query overrides: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        decum = payload["widgets"]["decumulation_tax_projection"]
        if eff_dollars == "nominal":
            traj = (
                decum.get("nominal_trajectory")
                if clean_tax == "optimal"
                else decum.get("nominal_naive_trajectory")
            ) or []
        else:
            traj = (
                decum.get("trajectory")
                if clean_tax == "optimal"
                else decum.get("naive_trajectory")
            ) or []

        header = [
            "Year", "Age", "Spouse_Age", "Spending_Target", "Actual_Spend", "Unfunded_Shortfall",
            "SS_Income", "Pension_Income", "Forced_RMD", "QCD_Distribution", "Beneficiary_Draw", "Roth_Conversion",
            "Trad_Withdrawal", "Taxable_Withdrawal", "Roth_Withdrawal", "MAGI", "Federal_Tax",
            "State_Tax", "Healthcare_Net_Cost", "ACA_Subsidy", "Medicare_IRMAA", "Total_Tax",
            "Total_Tax_And_Friction", "Marginal_Rate_Pct", "Trad_Balance", "Roth_Balance",
            "Taxable_Balance", "Beneficiary_Balance", "Liability_Balance", "Total_Portfolio", "After_Tax_Wealth",
        ]
        csv_rows: List[List[Any]] = [header]
        for r in traj:
            sp_age = r.get(DecumulationKeys.SPOUSE_AGE)
            ben_bal = float(r.get("ben_trad_bal") or 0.0) + float(
                r.get("ben_roth_bal") or 0.0
            )
            ben_draw = float(r.get(DecumulationKeys.BENEFICIARY_TOTAL_DRAW) or 0.0) + float(
                r.get(DecumulationKeys.BENEFICIARY_ROTH_DRAW) or 0.0
            )
            csv_rows.append(
                [
                    int(r.get(DecumulationKeys.YEAR, 0)),
                    int(r.get(DecumulationKeys.AGE, 0)),
                    int(sp_age) if sp_age is not None else "",
                    _fmt_csv_money(r.get(DecumulationKeys.TARGET_SPEND, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.ACTUAL_SPEND, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.SHORTFALL, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.SS_INCOME, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.PENSION_INCOME, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.FORCED_RMD, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.QCD_DISTRIBUTION, 0.0)),
                    _fmt_csv_money(ben_draw),
                    _fmt_csv_money(r.get(DecumulationKeys.ACTUAL_CONVERSION, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.W_TRAD, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.W_TAXABLE, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.W_ROTH, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.MAGI, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.FED_TAX, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.STATE_TAX, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.HEALTH_COST, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.ACA_SUBSIDY, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.IRMAA_COST, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.TOTAL_TAX, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.TOTAL_FRICTION, 0.0)),
                    f"{float(r.get(DecumulationKeys.MARGINAL_RATE) or 0.0) * 100.0:.2f}",
                    _fmt_csv_money(r.get(DecumulationKeys.TRAD_BAL, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.ROTH_BAL, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.TAXABLE_BAL, 0.0)),
                    _fmt_csv_money(ben_bal),
                    _fmt_csv_money(r.get(DecumulationKeys.LIABILITY_BAL, 0.0)),
                    _fmt_csv_money(r.get(DecumulationKeys.TOTAL_BAL, 0.0)),
                    _fmt_csv_money(r.get("after_tax_bal", 0.0)),
                ]
            )
        return _csv_attachment_response(
            csv_rows,
            f"ebenezer_projections_{clean_tax}_{eff_dollars}.csv",
        )

    @app.post("/api/transactions/preview-simplefin")
    def api_preview_simplefin(req: SimplefinPreviewRequest):
        preview_sfin_fn = _resolve_dep(
            runtime_ns, "preview_simplefin_accounts", preview_simplefin_accounts
        )
        try:
            return preview_sfin_fn(
                setup_token=req.setup_token,
                mock_payload=req.mock_payload,
                db_path=_resolve_db_path_from_ns(runtime_ns),
            )
        except ValueError as exc:
            logger.info("SimpleFIN preview validation error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/transactions/import-simplefin")
    def api_import_simplefin(req: SimplefinSyncRequest):
        sync_sfin_fn = _resolve_dep(
            runtime_ns, "sync_simplefin_transactions", sync_simplefin_transactions
        )
        try:
            return sync_sfin_fn(
                account_id=req.account_id,
                access_url=req.access_url,
                setup_token=req.setup_token,
                mock_payload=req.mock_payload,
                account_mappings=req.account_mappings,
                start_date=req.start_date,
                db_path=_resolve_db_path_from_ns(runtime_ns),
            )
        except ValueError as exc:
            logger.info("SimpleFIN import validation error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "api_list_samples": api_list_samples,
        "api_get_sample": api_get_sample,
        "api_export_backup": api_export_backup,
        "api_preview_backup_import": api_preview_backup_import,
        "api_import_backup": api_import_backup,
        "api_import_sqlite_datafile": api_import_sqlite_datafile,
        "api_delete_simplefin_credentials": api_delete_simplefin_credentials,
        "api_preview_csv_transactions": api_preview_csv_transactions,
        "api_import_transaction_file": api_import_transaction_file,
        "api_export_transactions_csv": api_export_transactions_csv,
        "api_export_positions_csv": api_export_positions_csv,
        "api_export_projections_schedule_csv": api_export_projections_schedule_csv,
        "api_preview_simplefin": api_preview_simplefin,
        "api_import_simplefin": api_import_simplefin,
    }
