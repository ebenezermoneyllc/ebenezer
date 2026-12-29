"""
FastAPI Web Application & Local SQLite API for Ebenezer Money.

Serves:
  - 7-Tab Browser Dashboard (`GET /`) backed by local SQLite WAL
  - Runtime Config (`GET /api/runtime-config`) & Empirical EOD Price Feed (`GET /api/market-feed/eod`)
  - Atomic Row-Level CRUD APIs with optimistic concurrency (`409 Conflict` on stale `expected_version`),
    Target Portfolio Strategy (`GET /api/portfolio/strategy`, `PUT /api/portfolio/strategy`),
    Backup & Archive Preview / Selective Import (`POST /api/backup/preview-import`, `POST /api/backup/import`),
    CSV/TSV column-mapped preview & atomic validation (`POST /api/transactions/preview-csv`, `POST /api/transactions/import-file`),
    live revision checks (`GET /api/state/revision`), SSE (`GET /api/events/stream`), and Snapshot Sync (`POST /api/snapshot/export`).
"""

import asyncio
from contextlib import asynccontextmanager
import html
import ipaddress
import json
import logging
import math
import mimetypes
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ebenezer.api_profile_and_rules import register_profile_and_rules_routes
from ebenezer.api_reports import register_reports_routes
from ebenezer.api_ss_sweep import register_ss_sweep_routes
from ebenezer.network_access import (
    AUTH_UNLOCK_MAX_BODY_BYTES,
    NonLoopbackAuthMiddleware,
    STRICT_CONTENT_SECURITY_POLICY,
    get_active_listener_binding,
    register_network_access_routes,
)
from ebenezer.server_control import SERVER_BOOT_ID
from ebenezer.api_exports_and_imports import (
    PayloadTooLargeError,
    SAMPLES_DIR,
    TX_MAX_UPLOAD_BYTES,
    register_exports_and_imports_routes,
    resolve_backup_max_upload_bytes,
)
from ebenezer.config import (
    APP_LICENSE,
    APP_NAME,
    APP_VERSION,
    PRIMARY_PORTFOLIO_ID,
    STATUTORY_TAX_MODEL_YEAR,
    build_frontend_defaults_payload,
    get_bundle_package_dir,
    get_default_snapshot_path,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    create_account,
    create_portfolio,
    delete_account,
    delete_portfolio,
    get_portfolio,
    list_accounts,
    list_portfolio_sleeves,
    list_portfolios,
    replace_portfolio_sleeves,
    update_account,
    update_portfolio,
)
from ebenezer.db.backup_io import export_backup_dict, import_backup_dict
from ebenezer.db.buckets_and_history import compute_net_worth_history
from ebenezer.db.capex_repository import (
    complete_capex_item,
    create_capex_item,
    delete_capex_item,
    list_capex_items,
    update_capex_item,
)
from ebenezer.db.cashflow_telemetry import compute_overview_sankey
from ebenezer.db.categories_and_payees import (
    apply_category_consolidation,
)
from ebenezer.db.connection import (
    ConflictError,
    DatabaseVersionError,
    bump_state_revision,
    checkpoint_database_wal,
    get_db_connection,
    get_external_source_flags,
    get_system_state,
    init_database,
    update_polling_timestamp,
)
from ebenezer.db.profile_and_quotes import get_user_profile, update_user_profile
from ebenezer.db.opening_and_restore import restore_transaction, set_account_opening_setup
from ebenezer.db.reconcile_and_capex import preview_account_reconcile, reconcile_account
from ebenezer.db.transactions import (
    build_inline_transaction_patch_result,
    create_transaction,
    delete_transaction,
    query_transactions,
    update_transaction,
)
from ebenezer.db.transactions_bulk_and_onboarding import (
    bulk_delete_transactions,
    bulk_update_transactions,
)
from ebenezer.datafile_manager import (
    get_datafiles_status_readonly,
    resolve_active_db_path,
)
from ebenezer.import_diagnostics import SUPPORT_EMAIL
from ebenezer.ingestion import (
    decode_uploaded_statement_bytes,
    disconnect_simplefin_credentials,
    import_csv_transactions,
    import_ofx_transactions,
    inspect_csv_headers_and_preview,
    preview_simplefin_accounts,
    sync_simplefin_transactions,
)
from ebenezer.finance.portfolio_engine import (
    collect_sleeves_required_eod_tickers,
    evaluate_portfolio_backtest_window,
    evaluate_portfolio_trade_history,
)
from ebenezer.guides_loader import CANONICAL_GUIDE_TRACKS, get_guide, list_guides
from ebenezer.legal_pages import get_legal_page, list_legal_pages, list_legal_pages_with_html
from ebenezer.logging_setup import (
    configure_diagnostic_logging,
    install_credential_redacting_filters,
)
from ebenezer.market_data import (
    YahooRateLimitError,
    backfill_historical_register_prices,
    download_yahoo_eod_bars,
    ensure_market_data_seeded,
    fetch_fred_latest_rf_by_month,
    get_historical_tb3ms_rf_by_month,
    get_offline_eod_bundle,
    is_background_polling_disabled,
    is_offline_market_mode,
    refresh_all_market_data,
    seed_offline_market_data_if_available,
)
from ebenezer.models import (
    AccountCreateRequest,
    AccountOpeningSetupRequest,
    AccountReconcilePreviewRequest,
    AccountReconcileRequest,
    AccountUpdateRequest,
    CapExItemCompleteRequest,
    CapExItemCreateRequest,
    CapExItemUpdateRequest,
    PollTriggerRequest,
    PortfolioCreateRequest,
    PortfolioStrategyUpdateRequest,
    PortfolioUpdateRequest,
    TransactionBulkDeleteRequest,
    TransactionBulkUpdateRequest,
    TransactionCreateRequest,
    TransactionRestoreRequest,
    TransactionUpdateRequest,
    VALID_POLL_TRIGGER_TYPES,
)
from ebenezer.moneydance_import import preview_backup_import_dict
from ebenezer.progress_tracker import (
    OperationCancelledError,
    get_progress_snapshot,
    request_progress_cancel,
)
from ebenezer.quicken_import import convert_quicken_to_backup_dict, preview_quicken_import_text
from ebenezer.scheduler import evaluate_and_run_due_polls
from ebenezer.secrets_store import (
    has_simplefin_access_url,
    resolve_datafile_slug_for_db_path,
    scrub_url_credentials,
)
from ebenezer.snapshot_sync import (
    DashboardPrewarmSupersededError,
    build_accounts_register_state_payload,
    build_complete_dashboard_payload,
    export_dashboard_snapshot,
)
from ebenezer.viz_config import CONE_TOKENS, build_viz_config_payload, render_viz_css_vars

logger = logging.getLogger("ebenezer")

_QUIET_REVISION_ROUTE = "/api/state/revision"
_QUIET_POLL_ROUTES = frozenset({_QUIET_REVISION_ROUTE, "/api/progress"})
_UVICORN_ACCESS_LINE_RE = re.compile(r'"([A-Z]+)\s+([^\s"]+)\s+HTTP/[^"]+"\s+(\d{3})\b')


class _QuietRevisionPollAccessFilter(logging.Filter):
    """
    Downgrades routine `< 400` `GET /api/state/revision` and `GET /api/progress` poll records
    on `uvicorn.access` from `INFO` to `DEBUG`, suppressing console noise at `--log-level info`
    while emitting them under `--log-level debug` and keeping `>= 400` errors at `INFO`.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        method_s = ""
        full_path_s = ""
        status_code: Optional[int] = None

        args = record.args
        if isinstance(args, tuple) and len(args) >= 5:
            method_s = str(args[1] or "").strip().upper()
            full_path_s = str(args[2] or "").strip()
            try:
                status_code = int(args[4])
            except (TypeError, ValueError):
                status_code = None
        else:
            msg = record.getMessage()
            match = _UVICORN_ACCESS_LINE_RE.search(msg)
            if match:
                method_s = match.group(1).upper()
                full_path_s = match.group(2)
                status_code = int(match.group(3))

        if method_s == "GET" and status_code is not None and status_code < 400:
            path_only = full_path_s.split("?", 1)[0].rstrip("/") or "/"
            if path_only in _QUIET_POLL_ROUTES:
                record.levelno = logging.DEBUG
                record.levelname = "DEBUG"
                return logging.getLogger("uvicorn.access").isEnabledFor(logging.DEBUG)
        return True


def install_uvicorn_access_log_filters() -> None:
    """Idempotently attaches `_QuietRevisionPollAccessFilter` to `uvicorn.access`."""
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(flt, _QuietRevisionPollAccessFilter) for flt in access_logger.filters):
        access_logger.addFilter(_QuietRevisionPollAccessFilter())


install_uvicorn_access_log_filters()
install_credential_redacting_filters()

PACKAGE_DIR = get_bundle_package_dir()
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"
BRAND_DIR = STATIC_DIR / "brand"
FAVICON_ICO_PATH = BRAND_DIR / "favicon.ico"
# Python < 3.13 has no `.webmanifest` entry; register it so `/static/brand/site.webmanifest`
# keeps its spec MIME type under `X-Content-Type-Options: nosniff` on every runtime.
mimetypes.add_type("application/manifest+json", ".webmanifest")


def _resolve_db_path() -> Path:
    return resolve_active_db_path()


def _resolve_snapshot_path() -> Path:
    return get_default_snapshot_path()


def build_runtime_config_payload(mode: str = "local") -> Dict[str, Any]:
    eff_mode = str(mode or "local")
    return {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "statutory_tax_model_year": STATUTORY_TAX_MODEL_YEAR,
        "license": APP_LICENSE,
        "support_email": SUPPORT_EMAIL,
        "mode": eff_mode,
        "viz_config": build_viz_config_payload(),
        "defaults": build_frontend_defaults_payload(),
        "legal_pages": list_legal_pages_with_html(),
    }


_APP_SHUTDOWN_EVENT = threading.Event()


def signal_app_shutdown() -> None:
    """Signals long-lived streaming endpoints (`/api/events/stream`) to exit promptly on shutdown."""
    _APP_SHUTDOWN_EVENT.set()


def clear_app_shutdown() -> None:
    _APP_SHUTDOWN_EVENT.clear()


def is_app_shutting_down() -> bool:
    return _APP_SHUTDOWN_EVENT.is_set()


def _checkpoint_active_db_on_shutdown() -> Optional[Tuple[int, int, int]]:
    return checkpoint_database_wal(db_path=_resolve_db_path())


@asynccontextmanager
async def lifespan(app: FastAPI):
    clear_app_shutdown()
    install_uvicorn_access_log_filters()
    install_credential_redacting_filters()
    configure_diagnostic_logging(strict=False)
    db_ready = False
    try:
        db_path = _resolve_db_path()
        init_database(db_path=db_path)
        seed_offline_market_data_if_available(db_path=db_path)
        db_ready = True
    except DatabaseVersionError as exc:
        logger.warning(
            "Active database schema version mismatch at startup (serving upgrade notice): %s",
            scrub_url_credentials(str(exc)),
        )

    stop_event = asyncio.Event()
    in_flight_threads: set[asyncio.Task[Any]] = set()

    def _on_bg_worker_done(done_task: asyncio.Task[Any]) -> None:
        in_flight_threads.discard(done_task)
        if not done_task.cancelled():
            try:
                done_task.exception()
            except BaseException:
                pass

    async def _run_bg_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        worker: asyncio.Task[Any] = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
        in_flight_threads.add(worker)
        worker.add_done_callback(_on_bg_worker_done)
        return await asyncio.shield(worker)

    async def _background_poll_loop():
        if not is_offline_market_mode():
            try:
                await asyncio.sleep(0.5)
                if not stop_event.is_set() and not is_offline_market_mode():
                    await _run_bg_thread(evaluate_and_run_due_polls, db_path=_resolve_db_path())
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("Initial cold-boot market poll warning: %s", exc)

        while not stop_event.is_set():
            try:
                await asyncio.sleep(60.0)
                if not stop_event.is_set():
                    await _run_bg_thread(evaluate_and_run_due_polls, db_path=_resolve_db_path())
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Background polling cycle warning: %s", exc)

    async def _startup_prewarm() -> None:
        try:
            await _run_bg_thread(
                build_complete_dashboard_payload,
                db_path=_resolve_db_path(),
                abort_on_revision_change=True,
            )
        except DashboardPrewarmSupersededError:
            pass
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.info("Startup dashboard prewarm skipped: %s", exc)

    spawn_bg = db_ready and not is_background_polling_disabled()
    prewarm_task: Optional[asyncio.Task[None]] = (
        asyncio.create_task(_startup_prewarm()) if spawn_bg else None
    )
    poll_task: Optional[asyncio.Task[None]] = (
        asyncio.create_task(_background_poll_loop()) if spawn_bg else None
    )
    if get_active_listener_binding()[0] is None:
        logging.getLogger("uvicorn.error").info(
            "%s v%s ready. Open http://127.0.0.1:8080 in your browser "
            "(under Docker, run `docker exec ebenezer python -m ebenezer --print-passcode` or read ~/.ebenezer/secrets.json; stop with `docker compose down`).",
            APP_NAME,
            APP_VERSION,
        )
    try:
        yield
    finally:
        signal_app_shutdown()
        stop_event.set()
        bg_tasks = [task for task in (prewarm_task, poll_task) if task is not None]
        for task in bg_tasks:
            if not task.done():
                task.cancel()
        if bg_tasks:
            await asyncio.gather(*bg_tasks, return_exceptions=True)
        if in_flight_threads:
            await asyncio.gather(*tuple(in_flight_threads), return_exceptions=True)
        try:
            await asyncio.to_thread(_checkpoint_active_db_on_shutdown)
        except Exception as exc:
            logger.warning(
                "Skipped shutdown SQLite WAL checkpoint: %s",
                scrub_url_credentials(str(exc)),
            )


app = FastAPI(
    title=APP_NAME,
    description=(
        "Local-first personal finance register, target portfolio trend analysis, "
        "and retirement & tax planning."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)


def _sanitize_validation_value(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return repr(val)
    if isinstance(val, dict):
        return {k: _sanitize_validation_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_validation_value(item) for item in val]
    return val


@app.exception_handler(RequestValidationError)
async def _request_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    sanitized_errors = _sanitize_validation_value(exc.errors())
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(sanitized_errors)},
    )


def _render_database_version_upgrade_html(safe_message: str) -> str:
    escaped_msg = html.escape(safe_message, quote=True)
    escaped_app = html.escape(APP_NAME, quote=True)
    escaped_ver = html.escape(APP_VERSION, quote=True)
    css_vars = render_viz_css_vars()
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Database Version Mismatch — {escaped_app}</title>
  <style>
    {css_vars}
    body {{
      margin: 0;
      padding: 2rem 1.25rem;
      font-family: var(--eb-font-sans);
      background: var(--eb-surface-muted);
      color: var(--eb-text-main);
      line-height: 1.55;
    }}
    main {{
      max-width: 42rem;
      margin: 2rem auto;
      padding: 1.75rem 2rem;
      background: var(--eb-surface);
      border: 1px solid var(--eb-border);
      border-radius: var(--eb-radius-card);
    }}
    .eyebrow {{
      display: inline-block;
      padding: 0.2rem 0.55rem;
      font-size: 0.8125rem;
      font-weight: 600;
      color: var(--eb-amber-text);
      background: var(--eb-amber-soft);
      border: 1px solid var(--eb-amber-border);
      border-radius: var(--eb-radius-control);
      margin-bottom: 0.75rem;
    }}
    h1 {{
      margin: 0 0 0.75rem;
      font-size: 1.375rem;
    }}
    .detail-box {{
      margin: 1rem 0;
      padding: 0.875rem 1rem;
      background: var(--eb-surface-muted);
      border: 1px solid var(--eb-border);
      border-radius: var(--eb-radius-control);
      font-family: var(--eb-font-mono);
      font-size: 0.875rem;
      word-break: break-word;
    }}
    ul {{
      margin: 0.75rem 0 0;
      padding-left: 1.25rem;
    }}
    li {{
      margin-bottom: 0.5rem;
    }}
    .meta {{
      margin-top: 1.25rem;
      font-size: 0.8125rem;
      color: var(--eb-text-muted);
    }}
  </style>
</head>
<body>
  <main role="alert">
    <div class="eyebrow">Database Version Conflict (HTTP 409)</div>
    <h1>{escaped_app} Upgrade or Data File Recovery Required</h1>
    <p>
      The active local SQLite data file is incompatible with running software version
      <strong>v{escaped_ver}</strong>. {escaped_app} stopped before modifying your file so no data is lost.
    </p>
    <div class="detail-box">{escaped_msg}</div>
    <p><strong>Next steps:</strong></p>
    <ul>
      <li>
        <strong>If this file was saved by a newer {escaped_app} release:</strong> install and open the
        newer {escaped_app} version so your household register loads without downgrading.
      </li>
      <li>
        <strong>If this file uses an older pre-0.10.0 schema:</strong> archive or move the older
        <code>.db</code> file aside, relaunch {escaped_app} <strong>v{escaped_ver}</strong>, and import
        your <code>ebenezer_backup_v1</code> JSON backup.
      </li>
    </ul>
    <div class="meta">Running build: {escaped_app} v{escaped_ver}</div>
  </main>
</body>
</html>"""


def _request_prefers_json_error(request: Request) -> bool:
    req_path = request.url.path
    if req_path == "/api" or req_path.startswith("/api/"):
        return True
    accept = (request.headers.get("accept") or "").lower()
    if "application/json" in accept and "text/html" not in accept:
        return True
    return False


@app.exception_handler(DatabaseVersionError)
async def _database_version_exception_handler(
    request: Request, exc: DatabaseVersionError
) -> Response:
    req_path = request.url.path
    req_method = str(request.scope.get("method") or "GET").upper()
    safe_msg = scrub_url_credentials(str(exc)).strip() or (
        f"Active SQLite database schema is incompatible with {APP_NAME} v{APP_VERSION}."
    )
    logger.warning(
        "Database schema version conflict on %s %s: %s",
        req_method,
        req_path,
        safe_msg,
    )
    if _request_prefers_json_error(request):
        resp: Response = JSONResponse(
            status_code=409,
            content={
                "detail": safe_msg,
                "error_code": "database_version_mismatch",
                "app_version": APP_VERSION,
            },
            headers={"Cache-Control": "no-store"},
        )
    else:
        resp = HTMLResponse(
            status_code=409,
            content=_render_database_version_upgrade_html(safe_msg),
            headers={"Cache-Control": "no-store"},
        )
    return _attach_response_security_headers(request, resp)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    error_id = os.urandom(4).hex()
    req_path = request.url.path
    req_method = str(request.scope.get("method") or "GET").upper()
    configure_diagnostic_logging(strict=False)
    logger.error(
        "Unhandled internal error [error_id=%s] on %s %s",
        error_id,
        req_method,
        req_path,
        exc_info=exc,
    )
    resp = JSONResponse(
        status_code=500,
        content={
            "detail": (
                f"An unexpected internal error occurred (error ID: {error_id}). "
                "Check ebenezer.log for local diagnostics."
            ),
            "error_id": error_id,
        },
        headers={"Cache-Control": "no-store"},
    )
    _attach_response_security_headers(request, resp)
    return resp


def _resolve_effective_request_scheme(request: Request) -> str:
    """
    Resolves the effective transport scheme (`'http'` or `'https'`), honoring `X-Forwarded-Proto`
    strictly when `EBENEZER_TRUST_PROXY_HEADERS` is enabled and ignoring Uvicorn's default
    loopback `ProxyHeadersMiddleware` `scope['scheme']` rewrite when proxy headers are untrusted.
    """
    raw_xfp = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    if trust_proxy_headers_enabled() and raw_xfp in ("http", "https"):
        return raw_xfp
    if raw_xfp and not (request.scope.get("extensions") or {}).get("tls"):
        return "http"
    try:
        url_scheme = (request.url.scheme or "").strip().lower()
    except Exception:
        url_scheme = ""
    if url_scheme not in ("http", "https"):
        scope_scheme = str(request.scope.get("scheme") or "http").strip().lower()
        url_scheme = scope_scheme if scope_scheme in ("http", "https") else "http"
    return url_scheme


def _is_trustworthy_origin(request: Request) -> bool:
    """
    Determines if the request origin is a secure context / trustworthy origin under W3C / WHATWG specs
    (HTTPS, localhost, 127.0.0.1/8, ::1, or .localhost).
    Cross-Origin-Opener-Policy (COOP) is ignored with console errors on untrustworthy origins (e.g. LAN HTTP).
    """
    if _resolve_effective_request_scheme(request) == "https":
        return True

    host = ""
    try:
        host = request.url.hostname or ""
    except Exception:
        server = request.scope.get("server")
        if server and isinstance(server, (list, tuple)) and len(server) > 0:
            host = str(server[0])
    host = host.lower()
    if host in ("localhost", "127.0.0.1", "::1", "[::1]") or host.endswith(".localhost"):
        return True
    if host.startswith("127."):
        return True
    return False


class _SSESafeGZipMiddleware:
    """
    ASGI GZip middleware wrapper that bypasses Server-Sent Events (`/api/events/stream`
    or `Accept: text/event-stream`) so SSE frames flush immediately without gzip buffering,
    while compressing large HTML, JSON, CSS, and JS payloads over LAN/Tailscale.
    """

    def __init__(self, app: Any, minimum_size: int = 1000, compresslevel: int = 6) -> None:
        self._raw_app = app
        self._gzip_app = GZipMiddleware(
            app,
            minimum_size=minimum_size,
            compresslevel=compresslevel,
        )

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            path = str(scope.get("path") or "")
            if path in ("/api/events/stream", "/api/projections/ss-sweep/stream") or path.startswith(
                ("/api/events/stream/", "/api/projections/ss-sweep/stream/")
            ):
                await self._raw_app(scope, receive, send)
                return
            for header_name, header_val in scope.get("headers") or ():
                if (
                    header_name.lower() == b"accept"
                    and b"text/event-stream" in header_val.lower()
                ):
                    await self._raw_app(scope, receive, send)
                    return
        await self._gzip_app(scope, receive, send)


def _is_loopback_hostname(raw_host: str) -> bool:
    host = str(raw_host or "").strip().lower()
    if not host:
        return False
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if "%" in host:
        host = host.split("%", 1)[0]
    if host == "localhost":
        return True
    if (
        host.endswith(".localhost")
        and len(host) > len(".localhost")
        and not host.startswith(".")
        and ".." not in host
    ):
        return True
    try:
        ip_obj = ipaddress.ip_address(host)
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            return ip_obj.ipv4_mapped.is_loopback
        return ip_obj.is_loopback
    except ValueError:
        return False


def _is_valid_loopback_host_target(raw_host: str) -> bool:
    """
    Validates parsed `Host` header hostnames arriving on a loopback listener:
    accepts `localhost`, `*.localhost`, loopback IPs (`127.0.0.0/8`, `::1`), and
    non-routable local wildcard bind literals (`0.0.0.0`, `::`) that POSIX kernels
    route to `127.0.0.1` / `::1` when opening `http://0.0.0.0:PORT` locally.
    """
    if _is_loopback_hostname(raw_host):
        return True
    host = str(raw_host or "").strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if "%" in host:
        host = host.split("%", 1)[0]
    try:
        ip_obj = ipaddress.ip_address(host)
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            return ip_obj.ipv4_mapped.is_unspecified
        return ip_obj.is_unspecified
    except ValueError:
        return False


def _host_header_is_valid_loopback(raw_host: str) -> bool:
    clean = str(raw_host or "").strip()
    if not clean or "@" in clean or "," in clean or any(ch.isspace() for ch in clean):
        return False
    if any(sep in clean for sep in ("/", "\\", "?", "#")):
        return False
    if not clean.startswith("[") and clean.count(":") > 1:
        try:
            ip_obj = ipaddress.ip_address(clean)
            if isinstance(ip_obj, ipaddress.IPv6Address):
                if ip_obj.ipv4_mapped is not None:
                    return ip_obj.ipv4_mapped.is_loopback or ip_obj.ipv4_mapped.is_unspecified
                return ip_obj.is_loopback or ip_obj.is_unspecified
            return False
        except ValueError:
            return False
    try:
        parsed = urlsplit(f"//{clean}")
        if parsed.username is not None or parsed.password is not None:
            return False
        if parsed.path or parsed.query or parsed.fragment:
            return False
        _ = parsed.port
        hostname = (parsed.hostname or "").strip().lower()
    except ValueError:
        return False
    return _is_valid_loopback_host_target(hostname)


def _origin_matches_request_host(origin_str: str, request: Request) -> bool:
    """
    Validates that a browser `Origin` header matches the target `Host` (`scheme://hostname:port`),
    normalizing default `:80` (`http`) and `:443` (`https`) ports and rejecting `"null"`.
    """
    clean_orig = str(origin_str or "").strip()
    if not clean_orig or clean_orig.lower() == "null":
        return False
    try:
        parsed_orig = urlsplit(clean_orig)
        if parsed_orig.username is not None or parsed_orig.password is not None:
            return False
        orig_scheme = (parsed_orig.scheme or "").lower()
        orig_host = (parsed_orig.hostname or "").lower()
        if orig_scheme not in ("http", "https") or not orig_host:
            return False
        orig_port = (
            parsed_orig.port
            if parsed_orig.port is not None
            else (443 if orig_scheme == "https" else 80)
        )
    except ValueError:
        return False

    raw_host = (request.headers.get("host") or "").strip()
    if not raw_host:
        return False
    try:
        parsed_req = urlsplit(f"//{raw_host}")
        if "@" in raw_host or parsed_req.username is not None or parsed_req.password is not None:
            return False
        req_host = (parsed_req.hostname or "").lower()
        if not req_host:
            return False
        req_scheme = _resolve_effective_request_scheme(request)
        req_port = (
            parsed_req.port
            if parsed_req.port is not None
            else (443 if req_scheme == "https" else 80)
        )
    except ValueError:
        return False

    return orig_scheme == req_scheme and orig_host == req_host and orig_port == req_port


def _merge_vary_header(existing_vary: Optional[str], required_tokens: Tuple[str, ...]) -> str:
    tokens = [t.strip() for t in (existing_vary or "").split(",") if t.strip()]
    seen_lower = {t.lower() for t in tokens}
    for req_tok in required_tokens:
        if req_tok.lower() not in seen_lower:
            tokens.append(req_tok)
            seen_lower.add(req_tok.lower())
    return ", ".join(tokens)


def trust_proxy_headers_enabled() -> bool:
    """Returns `True` when `EBENEZER_TRUST_PROXY_HEADERS` is set to `'1'`, `'true'`, or `'yes'`."""
    return os.environ.get("EBENEZER_TRUST_PROXY_HEADERS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _resolve_upload_body_cap(req_path: str, req_method: str) -> Optional[int]:
    if req_method not in ("POST", "PUT", "PATCH"):
        return None
    if req_path == "/api/auth/unlock":
        return AUTH_UNLOCK_MAX_BODY_BYTES
    if req_path == "/api/transactions" or req_path.startswith("/api/transactions/"):
        return TX_MAX_UPLOAD_BYTES
    if (
        req_path == "/api/backup"
        or req_path.startswith("/api/backup/")
        or req_path == "/api/datafiles/import-db"
    ):
        return resolve_backup_max_upload_bytes()
    return None


class _StreamingBodyCapMiddleware:
    """
    Pure ASGI streaming upload-body cap middleware registered inside `apply_security_headers`
    so oversized `/api/transactions/*` and `/api/backup/*` payloads fail with `HTTP 413`
    (preserving security headers) before FastAPI `Form`/`UploadFile` or `request.body()` buffers RAM.
    """

    def __init__(self, app_inner: Any) -> None:
        self.app = app_inner

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        req_path = str(scope.get("path") or "")
        req_method = str(scope.get("method") or "GET").upper()
        limit_bytes = _resolve_upload_body_cap(req_path, req_method)
        if limit_bytes is None:
            await self.app(scope, receive, send)
            return

        for hdr_name, hdr_val in scope.get("headers") or ():
            if hdr_name.lower() == b"content-length":
                try:
                    cl_val = int(hdr_val.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    cl_val = -1
                if cl_val > limit_bytes:
                    logger.warning(
                        "Rejected %s %s with Content-Length=%d exceeding %d-byte limit.",
                        req_method,
                        req_path,
                        cl_val,
                        limit_bytes,
                    )
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Request body exceeds maximum allowed size of {limit_bytes:,} bytes."
                            )
                        },
                    )
                    await resp(scope, receive, send)
                    return
                break

        total_bytes = 0
        exceeded = False
        response_started = False

        async def bounded_receive() -> Dict[str, Any]:
            nonlocal total_bytes, exceeded
            msg = await receive()
            if msg.get("type") == "http.request":
                chunk = msg.get("body") or b""
                total_bytes += len(chunk)
                if total_bytes > limit_bytes:
                    exceeded = True
                    logger.warning(
                        "Rejected streaming %s %s after %d bytes (limit %d bytes).",
                        req_method,
                        req_path,
                        total_bytes,
                        limit_bytes,
                    )
                    raise PayloadTooLargeError(
                        detail=f"Request body exceeds maximum allowed size of {limit_bytes:,} bytes."
                    )
            return msg

        async def guard_send(message: Dict[str, Any]) -> None:
            nonlocal response_started
            if exceeded:
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, bounded_receive, guard_send)
        except PayloadTooLargeError:
            pass

        if exceeded and not response_started:
            resp = JSONResponse(
                status_code=413,
                content={
                    "detail": (
                        f"Request body exceeds maximum allowed size of {limit_bytes:,} bytes."
                    )
                },
            )
            await resp(scope, receive, send)


# Register upload cap and non-loopback passcode gate before `apply_security_headers`
# so `apply_security_headers` wraps both and attaches strict CSP + frame/origin headers.
app.add_middleware(_StreamingBodyCapMiddleware)
app.add_middleware(
    NonLoopbackAuthMiddleware,
    trust_proxy_headers_fn=trust_proxy_headers_enabled,
)


def _attach_response_security_headers(request: Request, response: Response) -> Response:
    req_path = request.url.path
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=(), microphone=()")
    if _is_trustworthy_origin(request):
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin-allow-popups")
    response.headers.setdefault(
        "Content-Security-Policy",
        STRICT_CONTENT_SECURITY_POLICY,
    )
    if response.status_code < 400:
        if req_path.startswith("/static/vendor/"):
            response.headers.setdefault("Cache-Control", "public, max-age=604800")
        elif req_path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        elif req_path in ("/api/events/stream", "/api/projections/ss-sweep/stream"):
            response.headers.setdefault("Cache-Control", "no-cache")
        elif req_path == "/api" or req_path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.middleware("http")
async def apply_security_headers(request: Request, call_next):
    req_path = request.url.path
    req_method = str(request.scope.get("method") or "GET").upper()
    server = request.scope.get("server")
    server_host = (
        str(server[0]).strip()
        if isinstance(server, (list, tuple)) and len(server) > 0 and server[0]
        else ""
    )
    raw_host_hdr = (request.headers.get("host") or "").strip()
    is_mutating_api = req_method in ("POST", "PUT", "PATCH", "DELETE") and (
        req_path == "/api" or req_path.startswith("/api/")
    )
    if (
        not trust_proxy_headers_enabled()
        and _is_loopback_hostname(server_host)
        and not _host_header_is_valid_loopback(raw_host_hdr)
    ):
        logger.warning(
            "Blocked untrusted Host header on loopback listener %s %s (Host=%r, server=%r)",
            req_method,
            req_path,
            raw_host_hdr,
            server,
        )
        response = JSONResponse(
            status_code=403,
            content={"detail": "Untrusted Host header blocked on loopback listener."},
            headers={"Vary": "Host"},
        )
    elif is_mutating_api:
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        origin_hdr = (request.headers.get("origin") or "").strip()
        if sec_fetch_site not in ("", "same-origin", "none") or (
            origin_hdr != "" and not _origin_matches_request_host(origin_hdr, request)
        ):
            logger.warning(
                "Blocked cross-origin %s %s (Origin=%r, Sec-Fetch-Site=%r, Host=%r)",
                req_method,
                req_path,
                origin_hdr,
                sec_fetch_site,
                request.headers.get("host"),
            )
            response = JSONResponse(
                status_code=403,
                content={"detail": "Cross-origin state-mutating request blocked."},
                headers={"Vary": "Origin, Sec-Fetch-Site"},
            )
        else:
            response = await call_next(request)
            response.headers["Vary"] = _merge_vary_header(
                response.headers.get("Vary"), ("Origin", "Sec-Fetch-Site")
            )
    else:
        response = await call_next(request)

    return _attach_response_security_headers(request, response)


# Register GZip outside `apply_security_headers` so security and Cache-Control headers
# are attached before compression and preserved on both compressed and uncompressed responses.
app.add_middleware(_SSESafeGZipMiddleware, minimum_size=1000, compresslevel=6)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ---------------------------------------------------------------------------
# HTML UI Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index_page(request: Request):
    runtime_cfg = build_runtime_config_payload()
    viz_cfg = runtime_cfg["viz_config"]
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    payload = build_complete_dashboard_payload(db_path=db_path, include_projections=False)
    payload["datafiles"] = get_datafiles_status_readonly()
    initial_json = json.dumps(payload).replace("</", "<\\/")

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "initial_payload_json": initial_json,
            "runtime_config_json": json.dumps(runtime_cfg).replace("</", "<\\/"),
            "viz_css_vars": render_viz_css_vars(),
            "viz_config_json": json.dumps(viz_cfg).replace("</", "<\\/"),
            "theme_color": CONE_TOKENS["p50_median"],
            "tax_model_year": STATUTORY_TAX_MODEL_YEAR,
            "app_version": APP_VERSION,
        },
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon_ico():
    """Serves the generated multi-size icon (`scripts/build_brand_assets.py` → `static/brand/favicon.ico`)."""
    if not FAVICON_ICO_PATH.is_file():
        raise HTTPException(status_code=404, detail="favicon.ico has not been generated")
    return Response(
        content=FAVICON_ICO_PATH.read_bytes(),
        media_type="image/x-icon",
        headers={"Cache-Control": "public, max-age=86400"},
    )


# ---------------------------------------------------------------------------
# Runtime Configuration & Empirical EOD Market Feed
# ---------------------------------------------------------------------------
@app.get("/api/runtime-config")
def api_get_runtime_config():
    return build_runtime_config_payload()


@app.get("/api/viz-config")
def api_get_viz_config():
    return build_viz_config_payload()


def _load_sqlite_eod_bars_by_ticker(
    db_path: Path,
    requested_tickers: Optional[List[str]] = None,
) -> Tuple[Dict[str, List[List[Any]]], Dict[str, float]]:
    """
    Loads authoritative SQLite `market_prices` (`WHERE COALESCE(source, 'eod') = 'eod'`)
    ahead of static bundled bars, plus monthly `rf_rate` observations keyed by `YYYY-MM`.
    """
    bars_by_ticker: Dict[str, List[List[Any]]] = {}
    rf_by_month: Dict[str, float] = {}
    if not (db_path.is_file() and db_path.stat().st_size > 0):
        return bars_by_ticker, rf_by_month

    with get_db_connection(db_path=db_path, write=False) as conn:
        if requested_tickers:
            placeholders = ",".join("?" for _ in requested_tickers)
            rows = conn.execute(
                f"""
                SELECT ticker, price_date, open_price, close_price, adj_close, rf_rate
                FROM market_prices
                WHERE ticker IN ({placeholders})
                  AND COALESCE(source, 'eod') = 'eod'
                ORDER BY ticker ASC, price_date ASC
                """,
                tuple(requested_tickers),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT ticker, price_date, open_price, close_price, adj_close, rf_rate
                FROM market_prices
                WHERE UPPER(TRIM(ticker)) != 'CASH'
                  AND COALESCE(source, 'eod') = 'eod'
                ORDER BY ticker ASC, price_date ASC
                """
            ).fetchall()

    for r in rows:
        sym = str(r["ticker"]).strip().upper()
        dt_str = str(r["price_date"])
        bars_by_ticker.setdefault(sym, []).append(
            [
                dt_str,
                float(r["open_price"]),
                float(r["close_price"]),
                float(r["adj_close"]),
            ]
        )
        rf_val = r["rf_rate"]
        if len(dt_str) >= 7 and rf_val is not None:
            rf_f = float(rf_val)
            if math.isfinite(rf_f):
                rf_by_month[dt_str[:7]] = round(rf_f, 5)
    return bars_by_ticker, rf_by_month


@app.get("/api/market-feed/eod")
def api_get_empirical_eod_feed(
    tickers: Optional[str] = Query(default=None),
):
    db_path = _resolve_db_path()
    base_rf = get_historical_tb3ms_rf_by_month()
    offline_bundle = get_offline_eod_bundle() if is_offline_market_mode() else None
    offline_map: Dict[str, List[List[Any]]] = (
        dict(offline_bundle.get("tickers", {})) if offline_bundle is not None else {}
    )
    offline_rf: Dict[str, float] = (
        dict(offline_bundle.get("rf_by_month", {})) if offline_bundle is not None else {}
    )

    if not tickers or not tickers.strip():
        sqlite_map, sqlite_rf = _load_sqlite_eod_bars_by_ticker(db_path)
        merged_tickers: Dict[str, List[List[Any]]] = {**offline_map, **sqlite_map}
        merged_rf: Dict[str, float] = {**base_rf, **offline_rf, **sqlite_rf}
        max_dt = str(offline_bundle.get("max_end_date") or "") if offline_bundle is not None else ""
        for sym, rows in merged_tickers.items():
            if not sym.startswith("^") and rows:
                last_dt = str(rows[-1][0])[:10]
                if last_dt > str(max_dt):
                    max_dt = last_dt
        return JSONResponse(
            content={
                "source": (
                    str(offline_bundle.get("source") or "empirical_eod")
                    if offline_bundle is not None
                    else "empirical_eod"
                ),
                "max_end_date": max_dt,
                "rf_by_month": merged_rf,
                "tickers": merged_tickers,
            },
            headers={"Cache-Control": "no-cache"},
        )

    requested = sorted(
        {
            part.strip().upper()
            for part in tickers.split(",")
            if part.strip() and part.strip().upper() != "CASH"
        }
    )
    if not requested:
        raise HTTPException(status_code=400, detail="Provide at least one non-CASH ticker symbol.")

    sqlite_map, sqlite_rf = _load_sqlite_eod_bars_by_ticker(db_path, requested)
    rf_by_month = fetch_fred_latest_rf_by_month(
        {**base_rf, **offline_rf, **sqlite_rf},
    )
    selected_tickers: Dict[str, List[List[Any]]] = {}

    try:
        for sym in requested:
            if sqlite_map.get(sym):
                selected_tickers[sym] = sqlite_map[sym]
            elif sym in offline_map:
                selected_tickers[sym] = offline_map[sym]
            else:
                yahoo_rows = download_yahoo_eod_bars(sym, rf_by_month)
                selected_tickers[sym] = [
                    [dt_str, adj_open, close_p, adj_close]
                    for (_sym, dt_str, adj_open, close_p, adj_close, _rf) in yahoo_rows
                ]
    except YahooRateLimitError as exc:
        logger.warning("Empirical market feed rate-limited (%s): %s", requested, exc)
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Empirical market feed ticker error (%s): %s", requested, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(
        content={
            "source": "empirical_eod",
            "rf_by_month": rf_by_month,
            "tickers": selected_tickers,
        },
        headers={"Cache-Control": "no-cache"},
    )


# ---------------------------------------------------------------------------
# Multi-Client Concurrency State Revision & SSE Stream
# ---------------------------------------------------------------------------
@app.get("/api/state/revision")
def api_get_state_revision():
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    st = get_system_state(db_path=db_path)
    df_info = get_datafiles_status_readonly()
    return {
        **st,
        "app_version": APP_VERSION,
        "active_datafile_slug": df_info["active_slug"],
        "server_boot_id": SERVER_BOOT_ID,
    }


@app.get("/api/progress")
async def api_get_progress() -> JSONResponse:
    return JSONResponse(content=get_progress_snapshot(), headers={"Cache-Control": "no-store"})


@app.post("/api/progress/cancel")
async def api_cancel_progress() -> JSONResponse:
    cancelled = request_progress_cancel()
    return JSONResponse(
        content={"cancelled": cancelled, **get_progress_snapshot()},
        headers={"Cache-Control": "no-store"},
    )


def _read_sse_revision_tick(
    last_initialized_db: Optional[Path],
) -> Tuple[Path, Dict[str, Any], str]:
    cur_db = _resolve_db_path()
    if last_initialized_db is None or cur_db != last_initialized_db:
        init_database(db_path=cur_db)
    st = get_system_state(db_path=cur_db)
    df_info = get_datafiles_status_readonly()
    st_out = {**st, "active_datafile_slug": df_info["active_slug"]}
    curr_sig = f"{df_info['active_slug']}:{int(st['state_revision'])}"
    return cur_db, st_out, curr_sig


@app.get("/api/events/stream")
async def api_events_stream(request: Request):
    """Server-Sent Events (SSE) stream notifying connected devices when `state_revision` increments."""
    first_db, first_st_out, first_sig = await asyncio.to_thread(_read_sse_revision_tick, None)

    async def _event_generator():
        last_sig = first_sig
        last_initialized_db: Optional[Path] = first_db
        if not is_app_shutting_down() and not await request.is_disconnected():
            yield f"data: {json.dumps(first_st_out)}\n\n"
        for _ in range(1, 300):
            for _ in range(10):
                if is_app_shutting_down():
                    return
                await asyncio.sleep(0.1)
            if is_app_shutting_down() or await request.is_disconnected():
                break
            try:
                cur_db, st_out, curr_sig = await asyncio.to_thread(
                    _read_sse_revision_tick, last_initialized_db
                )
            except DatabaseVersionError as exc:
                logger.warning(
                    "Closing SSE stream after active database version conflict: %s",
                    scrub_url_credentials(str(exc)),
                )
                break
            last_initialized_db = cur_db
            if curr_sig != last_sig:
                last_sig = curr_sig
                yield f"data: {json.dumps(st_out)}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Full Dashboard Payload, Datafiles, Backup Preview/Export/Import, Samples & Snapshot Sync
# ---------------------------------------------------------------------------
@app.get("/api/dashboard")
def api_get_dashboard(
    optimization_goal: Optional[str] = Query(default=None),
    retirement_planning_mode: Optional[str] = Query(default=None),
    retirement_return_basis: Optional[str] = Query(default=None),
    return_haircut: Optional[str] = Query(default=None),
    dp_precision: Optional[str] = Query(default=None),
    prewarm: bool = Query(default=False),
    include_projections: bool = Query(default=True),
):
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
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
    proj_kw: Dict[str, Any] = {"include_projections": False} if not include_projections else {}
    try:
        payload = build_complete_dashboard_payload(
            db_path=db_path,
            profile_overrides=raw_overrides or None,
            abort_on_revision_change=bool(prewarm),
            **proj_kw,
        )
        df_status = get_datafiles_status_readonly()
        cur_db = _resolve_db_path()
        if cur_db.resolve() != db_path.resolve():
            if prewarm:
                return {"superseded": True, "prewarmed": False}
            init_database(db_path=cur_db)
            payload = build_complete_dashboard_payload(
                db_path=cur_db,
                profile_overrides=raw_overrides or None,
                abort_on_revision_change=False,
                **proj_kw,
            )
            df_status = get_datafiles_status_readonly()
    except DashboardPrewarmSupersededError:
        return {"superseded": True, "prewarmed": False}
    except OperationCancelledError as exc:
        logger.info("Dashboard build cancelled cooperatively: %s", exc)
        return JSONResponse(
            status_code=200,
            content={"cancelled": True},
            headers={"Cache-Control": "no-store"},
        )
    except ValueError as exc:
        logger.info("Validation error on dashboard query overrides: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload["datafiles"] = df_status
    return payload


register_profile_and_rules_routes(app, runtime_ns=sys.modules[__name__])
register_reports_routes(app, runtime_ns=sys.modules[__name__])
register_ss_sweep_routes(app, runtime_ns=sys.modules[__name__])
register_exports_and_imports_routes(app, runtime_ns=sys.modules[__name__])


@app.post("/api/poll/trigger")
def api_trigger_poll(
    poll_type: Optional[VALID_POLL_TRIGGER_TYPES] = Query(default=None),
    req: Optional[PollTriggerRequest] = Body(default=None),
):
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    eff_poll = poll_type if poll_type is not None else (req.poll_type if req is not None else "both")
    force_mkt = eff_poll in ("market", "both")
    force_proj = eff_poll in ("projection", "both")
    try:
        return evaluate_and_run_due_polls(
            force_market=force_mkt,
            force_projection=force_proj,
            db_path=db_path,
            snapshot_path=_resolve_snapshot_path(),
        )
    except ValueError as exc:
        logger.warning("Poll trigger validation error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/market-data/refresh")
def api_refresh_market_data():
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    try:
        rev_before = int(get_system_state(db_path=db_path)["state_revision"])
        market_res = refresh_all_market_data(
            db_path=db_path, full_refresh=True, bump_revision=False
        )
        from ebenezer.ticker_metadata import generate_or_refresh_ticker_metadata
        metadata_res = generate_or_refresh_ticker_metadata(db_path=db_path)
        sfin_res = None
        ext_flags = get_external_source_flags(db_path=db_path)
        slug = resolve_datafile_slug_for_db_path(db_path=db_path)
        if ext_flags.get("enable_simplefin") and has_simplefin_access_url(slug):
            with get_db_connection(db_path=db_path, write=False) as rconn:
                has_mapped = rconn.execute(
                    """
                    SELECT 1 FROM accounts
                    WHERE COALESCE(is_closed, 0) = 0
                      AND simplefin_account_id IS NOT NULL
                      AND TRIM(simplefin_account_id) != ''
                    LIMIT 1
                    """
                ).fetchone()
            if has_mapped is not None:
                try:
                    sfin_res = sync_simplefin_transactions(db_path=db_path, slug=slug)
                except Exception as exc:
                    logger.warning("SimpleFIN sync warning during manual refresh: %s", exc)
        rev_after = int(get_system_state(db_path=db_path)["state_revision"])
        all_online_failed = bool(
            not is_offline_market_mode()
            and not market_res.get("refreshed_tickers")
            and (
                market_res.get("rate_limited")
                or market_res.get("network_unreachable")
                or market_res.get("failed_tickers")
            )
        )
        should_stamp_poll = bool(
            (
                not market_res.get("disabled")
                and not market_res.get("rate_limited")
                and not market_res.get("network_unreachable")
                and not all_online_failed
            )
            or sfin_res is not None
        )
        if should_stamp_poll:
            state = update_polling_timestamp(
                "market",
                db_path=db_path,
                bump_revision=(rev_after == rev_before),
            )
        else:
            if market_res.get("updated") and rev_after == rev_before:
                bump_state_revision("refresh_all_market_data", db_path=db_path)
            state = get_system_state(db_path=db_path)
        return {
            "refreshed": should_stamp_poll,
            "rate_limited": bool(market_res.get("rate_limited", False)),
            "network_unreachable": bool(market_res.get("network_unreachable", False)),
            "market_data": market_res,
            "simplefin": sfin_res,
            "ticker_metadata_count": len(metadata_res),
            "state_revision": state["state_revision"],
            "last_market_poll_at": state["last_market_poll_at"],
        }
    except ValueError as exc:
        logger.warning("Market-data refresh validation error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/market-data/backfill-historical")
def api_backfill_historical_market_data(retry_unavailable: bool = False):
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    try:
        backfill_res = backfill_historical_register_prices(
            db_path=db_path,
            retry_unavailable=retry_unavailable,
        )
    except ValueError as exc:
        logger.info("Historical market price backfill rejected: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if backfill_res.get("backfilled_tickers"):
        from ebenezer.ticker_metadata import generate_or_refresh_ticker_metadata

        generate_or_refresh_ticker_metadata(
            db_path=db_path,
            extra_tickers=backfill_res["backfilled_tickers"],
        )
    state = get_system_state(db_path=db_path)
    return {
        **backfill_res,
        "state_revision": state["state_revision"],
    }


@app.post("/api/portfolio/refresh")
def api_refresh_portfolios():
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    try:
        state_after = update_polling_timestamp("projection", db_path=db_path)
        snap_info = export_dashboard_snapshot(
            db_path=db_path,
            snapshot_path=_resolve_snapshot_path(),
        )
        return {
            "refreshed": True,
            "snapshot": snap_info,
            "state_revision": state_after["state_revision"],
            "last_projection_poll_at": state_after["last_projection_poll_at"],
        }
    except ValueError as exc:
        logger.warning("Portfolio refresh validation error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/snapshot/export")
def api_export_snapshot(
    gdrive_sync_path: Optional[str] = None,
    expected_version: Optional[int] = Query(default=None),
):
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    try:
        if gdrive_sync_path is not None:
            prof_after = update_user_profile(
                {"gdrive_sync_path": gdrive_sync_path},
                expected_version=expected_version,
                db_path=db_path,
            )
        else:
            prof_after = get_user_profile(db_path=db_path)
            if expected_version is not None and int(prof_after["version"]) != int(expected_version):
                raise ConflictError(
                    f"Version conflict on user_profile: expected {expected_version}, found {prof_after['version']}"
                )
        snap_res = export_dashboard_snapshot(
            db_path=db_path,
            snapshot_path=_resolve_snapshot_path(),
            gdrive_override_path=gdrive_sync_path,
        )
        return {
            **snap_res,
            "user_profile_version": int(prof_after["version"]),
        }
    except ConflictError as exc:
        logger.warning("Optimistic concurrency conflict on snapshot export: %s", exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on snapshot export: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------

@app.get("/api/overview/sankey")
def api_get_overview_sankey(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):
    try:
        return compute_overview_sankey(
            start_date=start_date,
            end_date=end_date,
            db_path=_resolve_db_path(),
        )
    except ValueError as exc:
        logger.info("Validation error on overview sankey query: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/overview/net-worth-history")
def api_get_overview_net_worth_history():
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    return compute_net_worth_history(db_path=db_path)


@app.get("/api/portfolios")
def api_list_portfolios():
    return {"portfolios": list_portfolios(db_path=_resolve_db_path())}


@app.post("/api/portfolios", status_code=201)
def api_create_portfolio(req: PortfolioCreateRequest):
    try:
        return create_portfolio(
            name=req.name,
            clone_from_portfolio_id=req.clone_from_portfolio_id,
            sort_order=req.sort_order,
            account_ids=req.account_ids,
            db_path=_resolve_db_path(),
        )
    except ValueError as exc:
        logger.info("Validation error on create_portfolio: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/portfolios/{portfolio_id}")
def api_update_portfolio(portfolio_id: str, req: PortfolioUpdateRequest):
    try:
        updates = req.model_dump(exclude_unset=True)
        exp_ver = updates.pop("expected_version", None)
        return update_portfolio(
            portfolio_id=portfolio_id,
            updates=updates,
            expected_version=exp_ver,
            db_path=_resolve_db_path(),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        logger.info("Optimistic concurrency conflict on portfolio update (%s): %s", portfolio_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on portfolio update (%s): %s", portfolio_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/portfolios/{portfolio_id}")
def api_delete_portfolio(
    portfolio_id: str,
    expected_version: Optional[int] = Query(default=None),
):
    try:
        deleted = delete_portfolio(
            portfolio_id=portfolio_id,
            expected_version=expected_version,
            db_path=_resolve_db_path(),
        )
    except ConflictError as exc:
        logger.info("Optimistic concurrency conflict on portfolio delete (%s): %s", portfolio_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on portfolio delete (%s): %s", portfolio_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Portfolio '{portfolio_id}' not found.")
    return {"deleted": True, "id": portfolio_id}


def _execute_replace_portfolio_strategy(
    portfolio_id: str,
    req: PortfolioStrategyUpdateRequest,
    *,
    verify_exists: bool,
    include_portfolio_id: bool,
) -> Dict[str, Any]:
    db_path = _resolve_db_path()
    try:
        if verify_exists and not get_portfolio(portfolio_id, db_path=db_path):
            raise LookupError(f"Portfolio '{portfolio_id}' not found.")
        sleeve_dicts = [s.model_dump() for s in req.sleeves]
        non_cash = collect_sleeves_required_eod_tickers(sleeve_dicts, db_path=db_path)
        if non_cash:
            ensure_market_data_seeded(db_path=db_path, extra_tickers=non_cash)
        saved = replace_portfolio_sleeves(
            sleeve_dicts,
            db_path=db_path,
            portfolio_id=portfolio_id,
            expected_version=req.expected_version,
            strategy_source=req.strategy_source,
        )
        updated_port = get_portfolio(portfolio_id, db_path=db_path)
        out: Dict[str, Any] = {
            "sleeves": saved,
            "strategy_source": str(updated_port.get("strategy_source") or "") if updated_port else "",
            "portfolio_version": int(updated_port["version"]) if updated_port else 1,
        }
        if include_portfolio_id:
            out = {"portfolio_id": portfolio_id, **out}
        return out
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        logger.warning(
            "Optimistic concurrency conflict on portfolio strategy update (%s): %s",
            portfolio_id,
            exc,
        )
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Portfolio strategy validation error (%s): %s", portfolio_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put("/api/portfolios/{portfolio_id}/strategy")
def api_replace_named_portfolio_strategy(portfolio_id: str, req: PortfolioStrategyUpdateRequest):
    return _execute_replace_portfolio_strategy(
        portfolio_id,
        req,
        verify_exists=True,
        include_portfolio_id=True,
    )


@app.get("/api/portfolio/strategy")
def api_get_portfolio_strategy(portfolio_id: str = Query(default=PRIMARY_PORTFOLIO_ID)):
    db_path = _resolve_db_path()
    port = get_portfolio(portfolio_id, db_path=db_path)
    if not port:
        raise HTTPException(status_code=404, detail=f"Portfolio '{portfolio_id}' not found.")
    return {
        "sleeves": list_portfolio_sleeves(portfolio_id=portfolio_id, db_path=db_path),
        "strategy_source": str(port.get("strategy_source") or ""),
    }


@app.put("/api/portfolio/strategy")
def api_replace_portfolio_strategy(req: PortfolioStrategyUpdateRequest):
    return _execute_replace_portfolio_strategy(
        PRIMARY_PORTFOLIO_ID,
        req,
        verify_exists=False,
        include_portfolio_id=False,
    )


@app.get("/api/portfolio/backtest")
def api_get_portfolio_backtest(
    start: Optional[str] = Query(default=None),
    end: Optional[str] = Query(default=None),
    portfolio_id: Optional[str] = Query(default=None),
    defensive_sweep_ticker: Optional[str] = Query(default=None),
):
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    try:
        payload = evaluate_portfolio_backtest_window(
            portfolio_id=portfolio_id,
            start_date=start,
            end_date=end,
            defensive_sweep_ticker=defensive_sweep_ticker,
            db_path=db_path,
        )
    except LookupError as exc:
        logger.info("Portfolio backtest lookup missed (%s): %s", portfolio_id, exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Portfolio backtest validation error (%s, %s..%s): %s", portfolio_id, start, end, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        content=payload,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/portfolio/trades")
def api_get_portfolio_trades(
    portfolio_id: Optional[str] = Query(default=None),
    defensive_sweep_ticker: Optional[str] = Query(default=None),
):
    db_path = _resolve_db_path()
    init_database(db_path=db_path)
    try:
        payload = evaluate_portfolio_trade_history(
            portfolio_id=portfolio_id,
            defensive_sweep_ticker=defensive_sweep_ticker,
            db_path=db_path,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})



# Accounts & Holdings Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/accounts")
def api_list_accounts():
    return list_accounts(db_path=_resolve_db_path())


@app.post("/api/accounts")
def api_create_account(req: AccountCreateRequest):
    try:
        return create_account(
            name=req.name,
            account_type=req.account_type,
            owner=req.owner,
            is_closed=req.is_closed,
            portfolio_id=req.portfolio_id,
            institution=req.institution,
            apy_yield=req.apy_yield,
            notes=req.notes,
            csv_column_mapping=req.csv_column_mapping,
            is_employer_plan=req.is_employer_plan,
            is_deductible_mortgage=req.is_deductible_mortgage,
            simplefin_account_id=req.simplefin_account_id,
            is_inherited=req.is_inherited,
            inherited_rule=req.inherited_rule,
            inherited_final_year=req.inherited_final_year,
            inherited_death_year=req.inherited_death_year,
            inherited_recalc_spouse=req.inherited_recalc_spouse,
            inherited_initial_divisor=req.inherited_initial_divisor,
            db_path=_resolve_db_path(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/accounts/{account_id}")
def api_update_account(account_id: int, req: AccountUpdateRequest):
    try:
        updates = req.model_dump(exclude_unset=True)
        exp_ver = updates.pop("expected_version", None)
        return update_account(account_id, updates, expected_version=exp_ver, db_path=_resolve_db_path())
    except ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/accounts/{account_id}")
def api_delete_account(
    account_id: int,
    expected_version: Optional[int] = Query(default=None),
):
    try:
        deleted = delete_account(
            account_id,
            expected_version=expected_version,
            db_path=_resolve_db_path(),
        )
    except ConflictError as exc:
        logger.warning("Optimistic concurrency conflict on account delete (%s): %s", account_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found.")
    return {"deleted": True, "id": account_id}




@app.get("/api/accounts/register-state")
def api_get_accounts_register_state(lightweight: bool = Query(default=False)):
    return build_accounts_register_state_payload(
        db_path=_resolve_db_path(), include_transactions_preview=not bool(lightweight)
    )


@app.post("/api/accounts/{account_id}/opening-setup")
def api_set_account_opening_setup(account_id: int, req: AccountOpeningSetupRequest):
    try:
        positions = (
            [p.model_dump() for p in req.opening_positions]
            if req.opening_positions is not None
            else None
        )
        return set_account_opening_setup(
            account_id=account_id,
            as_of_date=req.as_of_date,
            opening_cash_balance=req.opening_cash_balance,
            opening_positions=positions,
            expected_version=req.expected_version,
            db_path=_resolve_db_path(),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        logger.info("Optimistic concurrency conflict on account opening setup (%s): %s", account_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on account opening setup (%s): %s", account_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/accounts/{account_id}/reconcile/preview")
def api_preview_account_reconcile(
    account_id: int,
    req: Optional[AccountReconcilePreviewRequest] = Body(default=None),
):
    payload = req or AccountReconcilePreviewRequest()
    try:
        targets = (
            [t.model_dump() for t in payload.target_positions]
            if payload.target_positions is not None
            else None
        )
        overrides = (
            [o.model_dump() for o in payload.pair_overrides]
            if payload.pair_overrides is not None
            else None
        )
        cat_overrides = (
            [c.model_dump() for c in payload.category_overrides]
            if payload.category_overrides is not None
            else None
        )
        return preview_account_reconcile(
            account_id=account_id,
            window_start=payload.window_start,
            window_end=payload.window_end,
            as_of_date=payload.as_of_date,
            statement_opening_balance=payload.statement_opening_balance,
            target_cash_balance=payload.target_cash_balance,
            target_positions=targets,
            insert_balance_adjustment=payload.insert_balance_adjustment,
            pair_overrides=overrides,
            category_overrides=cat_overrides,
            unpair_tx_ids=payload.unpair_tx_ids,
            keep_pending_tx_ids=payload.keep_pending_tx_ids,
            supersede_tx_ids=payload.supersede_tx_ids,
            db_path=_resolve_db_path(),
        )
    except ValueError as exc:
        logger.info("Validation error on account reconcile preview (%s): %s", account_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/accounts/{account_id}/reconcile")
def api_reconcile_account(account_id: int, req: AccountReconcileRequest):
    try:
        targets = (
            [t.model_dump() for t in req.target_positions]
            if req.target_positions is not None
            else None
        )
        overrides = (
            [o.model_dump() for o in req.pair_overrides]
            if req.pair_overrides is not None
            else None
        )
        cat_overrides = (
            [c.model_dump() for c in req.category_overrides]
            if req.category_overrides is not None
            else None
        )
        return reconcile_account(
            account_id=account_id,
            target_cash_balance=req.target_cash_balance,
            target_positions=targets,
            as_of_date=req.as_of_date,
            use_opening_date=req.use_opening_date,
            mark_existing_reconciled=req.mark_existing_reconciled,
            window_start=req.window_start,
            window_end=req.window_end,
            statement_opening_balance=req.statement_opening_balance,
            insert_balance_adjustment=req.insert_balance_adjustment,
            pair_overrides=overrides,
            category_overrides=cat_overrides,
            unpair_tx_ids=req.unpair_tx_ids,
            keep_pending_tx_ids=req.keep_pending_tx_ids,
            supersede_tx_ids=req.supersede_tx_ids,
            expected_version=req.expected_version,
            db_path=_resolve_db_path(),
        )
    except ConflictError as exc:
        logger.info("Optimistic concurrency conflict on account reconcile (%s): %s", account_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on account reconcile (%s): %s", account_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Unified Account Register & Read-Only Ingestion Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/transactions")
def api_list_transactions(
    account_id: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    category: Optional[str] = None,
    bucket: Optional[str] = None,
    search: Optional[str] = None,
    include_superseded: bool = False,
    include_closed: bool = True,
    offset: int = 0,
    limit: int = 250,
    sort_by: str = Query(default="date"),
    sort_dir: str = Query(default="desc"),
):
    try:
        return query_transactions(
            account_id=account_id, start_date=start_date, end_date=end_date,
            category=category, bucket=bucket, search=search,
            include_superseded=include_superseded, include_closed=include_closed,
            limit=limit, offset=offset, max_limit=5000,
            sort_by=sort_by, sort_dir=sort_dir, db_path=_resolve_db_path(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/transactions/bulk-update")
def api_bulk_update_transactions(req: TransactionBulkUpdateRequest):
    try:
        return bulk_update_transactions(
            transaction_ids=req.transaction_ids,
            category=req.category,
            expected_versions=req.expected_versions,
            db_path=_resolve_db_path(),
        )
    except ConflictError as exc:
        logger.warning("Optimistic concurrency conflict on bulk_update_transactions: %s", exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on bulk_update_transactions: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/transactions/bulk-delete")
def api_bulk_delete_transactions(req: TransactionBulkDeleteRequest):
    try:
        return bulk_delete_transactions(
            transaction_ids=req.transaction_ids,
            expected_versions=req.expected_versions,
            db_path=_resolve_db_path(),
        )
    except ConflictError as exc:
        logger.warning("Optimistic concurrency conflict on bulk_delete_transactions: %s", exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on bulk_delete_transactions: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/transactions")
def api_create_transaction(req: TransactionCreateRequest):
    try:
        return create_transaction(
            account_id=req.account_id, posted_date=req.posted_date, tx_type=req.tx_type,
            payee=req.payee, amount=req.amount, category=req.category, ticker=req.ticker,
            asset_class=req.asset_class, shares_delta=req.shares_delta,
            price_per_share=req.price_per_share, fee=req.fee,
            cost_basis_delta=req.cost_basis_delta, transfer_account_id=req.transfer_account_id,
            splits=[s.model_dump() for s in req.splits] if req.splits is not None else None,
            reconciled=req.reconciled, memo=req.memo, external_id=req.external_id,
            recurrence_years=req.recurrence_years,
            capex_link=req.capex_link.model_dump() if req.capex_link is not None else None,
            db_path=_resolve_db_path(),
        )
    except ValueError as exc:
        logger.info("Validation error on create_transaction: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/transactions/{transaction_id}")
def api_update_transaction(
    transaction_id: int,
    req: TransactionUpdateRequest,
    inline: bool = Query(default=False),
):
    db_path = _resolve_db_path()
    try:
        updates = req.model_dump(exclude_unset=True)
        exp_ver = updates.pop("expected_version", None)
        prev_acct_id: Optional[int] = None
        if inline and "account_id" in updates:
            with get_db_connection(db_path=db_path, write=False) as rconn:
                prev_row = rconn.execute(
                    "SELECT account_id FROM transactions WHERE id = ?",
                    (transaction_id,),
                ).fetchone()
                if prev_row is not None:
                    prev_acct_id = int(prev_row["account_id"])
        updated = update_transaction(
            transaction_id, updates, expected_version=exp_ver, db_path=db_path
        )
        if inline:
            return build_inline_transaction_patch_result(
                transaction_id,
                db_path=db_path,
                updated_tx=updated,
                previous_account_id=prev_acct_id,
            )
        return updated
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        logger.warning("Optimistic concurrency conflict on transaction %s: %s", transaction_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on transaction %s update: %s", transaction_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/transactions/{transaction_id}")
def api_delete_transaction(
    transaction_id: int,
    expected_version: Optional[int] = Query(default=None),
):
    try:
        deleted = delete_transaction(
            transaction_id,
            expected_version=expected_version,
            db_path=_resolve_db_path(),
        )
    except ConflictError as exc:
        logger.warning("Optimistic concurrency conflict on transaction delete (%s): %s", transaction_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found.")
    return {"deleted": True, "id": transaction_id}


@app.post("/api/transactions/{transaction_id}/restore")
def api_restore_transaction(
    transaction_id: int,
    req: Optional[TransactionRestoreRequest] = Body(default=None),
):
    try:
        return restore_transaction(
            transaction_id=transaction_id,
            expected_version=req.expected_version if req is not None else None,
            db_path=_resolve_db_path(),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        logger.info("Optimistic concurrency conflict on transaction restore (%s): %s", transaction_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on transaction restore (%s): %s", transaction_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc



# Unified CapEx & Major Purchases Register Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/capex")
def api_list_capex():
    return list_capex_items(db_path=_resolve_db_path())


@app.post("/api/capex")
def api_create_capex(req: CapExItemCreateRequest):
    try:
        return create_capex_item(
            name=req.name,
            origin_type=req.origin_type,
            cost=req.cost,
            start_year=req.start_year,
            recurrence_years=req.recurrence_years,
            ongoing_annual_spend_delta=req.ongoing_annual_spend_delta,
            end_year=req.end_year,
            max_cycles=req.max_cycles,
            linked_transaction_id=req.linked_transaction_id,
            is_retired=req.is_retired,
            notes=req.notes,
            funding_source=req.funding_source,
            owner=req.owner,
            target_date=req.target_date,
            created_date=req.created_date,
            funding_account_id=req.funding_account_id,
            db_path=_resolve_db_path(),
        )
    except ValueError as exc:
        logger.info("Validation error on CapEx create: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/capex/{item_id}")
def api_update_capex(item_id: int, req: CapExItemUpdateRequest):
    try:
        updates = req.model_dump(exclude_unset=True)
        exp_ver = updates.pop("expected_version", None)
        return update_capex_item(item_id, updates, expected_version=exp_ver, db_path=_resolve_db_path())
    except ConflictError as exc:
        logger.info("Optimistic concurrency conflict on CapEx update (%s): %s", item_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on CapEx update (%s): %s", item_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/capex/{item_id}/complete")
def api_complete_capex(item_id: int, req: Optional[CapExItemCompleteRequest] = Body(default=None)):
    payload = req or CapExItemCompleteRequest()
    try:
        return complete_capex_item(
            item_id=item_id,
            linked_transaction_id=payload.linked_transaction_id,
            completed_date=payload.completed_date,
            expected_version=payload.expected_version,
            db_path=_resolve_db_path(),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        logger.warning("Optimistic concurrency conflict on CapEx complete (%s): %s", item_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.info("Validation error on CapEx complete (%s): %s", item_id, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/capex/{item_id}")
def api_delete_capex(
    item_id: int,
    expected_version: Optional[int] = Query(default=None),
):
    try:
        deleted = delete_capex_item(
            item_id,
            expected_version=expected_version,
            db_path=_resolve_db_path(),
        )
    except ConflictError as exc:
        logger.warning("Optimistic concurrency conflict on CapEx delete (%s): %s", item_id, exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"CapEx item {item_id} not found.")
    return {"deleted": True, "id": item_id}


# ---------------------------------------------------------------------------
# Curated Financial Guides Library Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/guides")
def api_list_guides():
    return {
        "tracks": list(CANONICAL_GUIDE_TRACKS),
        "guides": list_guides(),
    }


@app.get("/api/guides/{slug:path}")
def api_get_guide(slug: str):
    try:
        return get_guide(slug)
    except (KeyError, ValueError) as exc:
        logger.info("Guide lookup missed (%s): %s", slug, exc)
        raise HTTPException(status_code=404, detail=f"Guide '{slug}' not found.") from exc


# ---------------------------------------------------------------------------
# Informational & Legal Pages Endpoints (`About`, `Privacy`, `Terms`, `Disclaimer`)
# ---------------------------------------------------------------------------
@app.get("/api/legal")
def api_list_legal_pages():
    return {"pages": list_legal_pages()}


@app.get("/api/legal/{slug:path}")
def api_get_legal_page(slug: str):
    try:
        return get_legal_page(slug)
    except (KeyError, ValueError) as exc:
        logger.info("Legal page lookup missed (%s): %s", slug, exc)
        raise HTTPException(status_code=404, detail=f"Legal page '{slug}' not found.") from exc


register_network_access_routes(
    app,
    trust_proxy_headers_fn=trust_proxy_headers_enabled,
    resolve_scheme_fn=_resolve_effective_request_scheme,
)


__all__ = [
    "SAMPLES_DIR",
    "app",
    "apply_category_consolidation",
    "apply_security_headers",
    "compute_account_ledgers",
    "convert_quicken_to_backup_dict",
    "decode_uploaded_statement_bytes",
    "disconnect_simplefin_credentials",
    "export_backup_dict",
    "import_backup_dict",
    "import_csv_transactions",
    "import_ofx_transactions",
    "install_uvicorn_access_log_filters",
    "inspect_csv_headers_and_preview",
    "preview_backup_import_dict",
    "preview_quicken_import_text",
    "preview_simplefin_accounts",
    "seed_offline_market_data_if_available",
    "sync_simplefin_transactions",
    "trust_proxy_headers_enabled",
]
