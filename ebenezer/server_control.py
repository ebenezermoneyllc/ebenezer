"""
Desktop server lifecycle controls (`POST /api/server/restart` on loopback or passcode-authenticated
remote sessions, loopback-only `POST /api/server/stop`) and windowless startup-error logging.
"""

from __future__ import annotations

import contextlib
import ctypes
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import traceback
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple, Union

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from ebenezer.config import APP_NAME, get_default_data_dir
from ebenezer.logging_setup import resolve_diagnostic_log_path
from ebenezer.secrets_store import (
    ensure_private_directory,
    harden_private_file_permissions,
    scrub_url_credentials,
)

logger = logging.getLogger("ebenezer")

SERVER_BOOT_ID: str = secrets.token_hex(12)
LAUNCHER_STDERR_LOG_FILENAME: str = "launcher-stderr.log"

_DESKTOP_LIFECYCLE_LOCK = threading.RLock()
_DESKTOP_STOP_HANDLER: Optional[Callable[[], bool]] = None
_DESKTOP_RESTART_HANDLER: Optional[Callable[[], bool]] = None


def register_desktop_lifecycle_handlers(
    *,
    stop_fn: Callable[[], bool],
    restart_fn: Callable[[], bool],
) -> None:
    """Registers active local desktop Stop/Restart handlers for loopback Settings controls."""
    global _DESKTOP_STOP_HANDLER, _DESKTOP_RESTART_HANDLER
    with _DESKTOP_LIFECYCLE_LOCK:
        _DESKTOP_STOP_HANDLER = stop_fn
        _DESKTOP_RESTART_HANDLER = restart_fn


def clear_desktop_lifecycle_handlers() -> None:
    """Clears active local desktop Stop/Restart handlers on shutdown."""
    global _DESKTOP_STOP_HANDLER, _DESKTOP_RESTART_HANDLER
    with _DESKTOP_LIFECYCLE_LOCK:
        _DESKTOP_STOP_HANDLER = None
        _DESKTOP_RESTART_HANDLER = None


def get_mcp_setup_info(*, is_local_request: bool) -> Optional[Dict[str, Any]]:
    """Returns loopback-only local MCP client setup metadata, or `None` for non-local sessions."""
    if not bool(is_local_request):
        return None
    python_cmd = str(Path(os.path.abspath(sys.executable))) if sys.executable else "python3"
    is_frozen = bool(getattr(sys, "frozen", False))
    local_args = ["--mcp"] if is_frozen else ["-m", "ebenezer", "--mcp"]
    image_ref = "ghcr.io/ebenezermoneyllc/ebenezer:latest"
    return {
        "server_name": "ebenezer-money",
        "python_command": python_cmd,
        "is_frozen": is_frozen,
        "docker_container_name": "ebenezer",
        "docker_volume": "ebenezer_data:/data",
        "docker_image": image_ref,
        "default_redact_details": True,
        "redact_flag": "--mcp-redact-details",
        "launch_modes": {
            "local_venv": {
                "label": "Local Python (.venv)",
                "command": python_cmd,
                "args": local_args,
            },
            "docker_exec": {
                "label": "Running Docker container (docker exec -i)",
                "command": "docker",
                "args": ["exec", "-i", "ebenezer", "python", "-m", "ebenezer", "--mcp"],
            },
            "docker_run_standalone": {
                "label": "Standalone Docker (docker run -i --rm)",
                "command": "docker",
                "args": [
                    "run",
                    "-i",
                    "--rm",
                    "-v",
                    "ebenezer_data:/data",
                    image_ref,
                    "python",
                    "-m",
                    "ebenezer",
                    "--mcp",
                ],
            },
        },
    }


def get_desktop_lifecycle_status(
    *,
    is_local_request: bool,
    data_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Returns server-control and loopback diagnostic-log capabilities for the current request."""
    with _DESKTOP_LIFECYCLE_LOCK:
        managed = bool(_DESKTOP_STOP_HANDLER is not None and _DESKTOP_RESTART_HANDLER is not None)
    can_restart = bool(managed)
    can_stop = bool(managed and is_local_request)
    log_path_str: Optional[str] = None
    if is_local_request:
        with contextlib.suppress(OSError, ValueError):
            log_path_str = str(resolve_diagnostic_log_path(data_dir=data_dir))
    return {
        "managed_by_desktop": managed,
        "is_local_request": bool(is_local_request),
        "can_restart": can_restart,
        "can_stop": can_stop,
        "can_view_logs": bool(is_local_request and log_path_str is not None),
        "diagnostic_log_path": log_path_str,
        "server_boot_id": SERVER_BOOT_ID,
        "mcp_setup": get_mcp_setup_info(is_local_request=bool(is_local_request)),
    }


def _tail_private_text_lines(file_path: Path, *, max_lines: int, max_bytes: int) -> List[str]:
    """Reads up to `max_lines` scrubbed UTF-8 lines from the tail of a non-symlink log file."""
    if file_path.is_symlink() or not file_path.exists() or not file_path.is_file():
        return []
    with open(file_path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        if size <= 0:
            return []
        offset = max(0, size - max(1024, int(max_bytes)))
        fh.seek(offset, os.SEEK_SET)
        raw = fh.read()
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if offset > 0 and len(lines) > 1:
        lines = lines[1:]
    return [scrub_url_credentials(line) for line in lines[-max(1, int(max_lines)) :]]


def read_recent_diagnostic_log(
    *,
    data_dir: Optional[Union[str, Path]] = None,
    max_lines: int = 120,
) -> Dict[str, Any]:
    """Reads and scrubs recent lines from `<data_dir>/logs/ebenezer.log` and `launcher-stderr.log`."""
    safe_lines = max(10, min(1000, int(max_lines)))
    log_path = resolve_diagnostic_log_path(data_dir=data_dir)
    stderr_path = log_path.parent / LAUNCHER_STDERR_LOG_FILENAME
    main_lines = _tail_private_text_lines(log_path, max_lines=safe_lines, max_bytes=512 * 1024)
    stderr_lines = _tail_private_text_lines(
        stderr_path,
        max_lines=min(60, safe_lines),
        max_bytes=128 * 1024,
    )
    sections: List[str] = []
    if main_lines:
        sections.append("\n".join(main_lines))
    if stderr_lines:
        sections.append(f"--- {LAUNCHER_STDERR_LOG_FILENAME} ---\n" + "\n".join(stderr_lines))
    content = (
        "\n\n".join(sections)
        if sections
        else f"No diagnostic log entries recorded yet at {log_path}."
    )
    return {
        "log_path": str(log_path),
        "stderr_log_path": str(stderr_path) if stderr_lines else None,
        "line_count": len(main_lines) + len(stderr_lines),
        "content": scrub_url_credentials(content),
    }


def open_private_stderr_log(log_path: Union[str, Path]) -> Optional[BinaryIO]:
    """Opens a fresh `0o600` non-symlink log file for the current detached child's stderr."""
    target = Path(log_path)
    if target.is_symlink() or target.parent.is_symlink() or target.parent.parent.is_symlink():
        return None
    try:
        ensure_private_directory(target.parent)
        fh = open(target, "wb")
        harden_private_file_permissions(target)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        fh.write(f"{stamp} INFO [ebenezer.launcher] Starting detached {APP_NAME} process\n".encode("utf-8"))
        fh.flush()
        return fh
    except (OSError, ValueError):
        return None


def spawn_detached_replacement(
    target_exe: Path,
    *,
    host: Optional[str],
    port: int,
    log_level: str,
    env: Dict[str, str],
    is_python_module: bool = False,
    stderr_log_path: Optional[Path] = None,
) -> Optional[int]:
    """Spawns a detached replacement Ebenezer Money server (frozen binary or `python -m ebenezer`)."""
    cmd = [str(target_exe), "-m", "ebenezer"] if is_python_module else [str(target_exe)]
    if host:
        cmd.extend(["--host", host])
    cmd.extend(["--port", str(port), "--no-browser", "--log-level", log_level])

    stderr_fh = open_private_stderr_log(stderr_log_path) if stderr_log_path is not None else None
    popen_kw: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": stderr_fh if stderr_fh is not None else subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if sys.platform == "win32":
        popen_kw["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
    else:
        popen_kw["start_new_session"] = True
    try:
        child = subprocess.Popen(cmd, **popen_kw)
        logger.info(
            "Spawned updated %s process (pid=%d, host=%s, port=%d, module=%s).",
            APP_NAME,
            child.pid,
            host or "config",
            port,
            is_python_module,
        )
        return int(child.pid)
    except OSError as exc:
        logger.warning("Failed to spawn updated %s binary at %s: %s", APP_NAME, target_exe, exc)
        return None
    finally:
        if stderr_fh is not None:
            with contextlib.suppress(OSError):
                stderr_fh.close()


def create_desktop_lifecycle_callbacks(
    *,
    stop_event: threading.Event,
    on_exit: Callable[[], None],
    respawn_box: List[Optional[Path]],
    respawn_is_module_box: List[bool],
    raw_watched_exe: Optional[Path],
    current_pid: int,
    lifecycle_timers: List[threading.Timer],
    delay_s: float = 0.15,
) -> Tuple[Callable[[], bool], Callable[[], bool]]:
    """Builds serialized `(stop_fn, restart_fn)` callbacks for `ebenezer.desktop.run_desktop`."""
    guard = threading.Lock()
    triggered = [False]

    def _trigger(*, restart: bool) -> bool:
        with guard:
            if triggered[0] or stop_event.is_set():
                return False
            triggered[0] = True
            if restart:
                if raw_watched_exe is not None and raw_watched_exe.is_file():
                    respawn_box[0] = raw_watched_exe
                    respawn_is_module_box[0] = False
                else:
                    respawn_box[0] = Path(os.path.abspath(sys.executable))
                    respawn_is_module_box[0] = not bool(getattr(sys, "frozen", False))
            else:
                respawn_box[0] = None
                respawn_is_module_box[0] = False
            logger.info(
                "Accepted %s request for %s desktop server (pid=%d).",
                "restart" if restart else "stop",
                APP_NAME,
                current_pid,
            )
            timer = threading.Timer(max(0.01, float(delay_s)), on_exit)
            timer.daemon = True
            lifecycle_timers.append(timer)
            timer.start()
            return True

    return (lambda: _trigger(restart=False), lambda: _trigger(restart=True))


def run_with_windowless_error_capture(
    entry_fn: Callable[[], int],
    *,
    data_dir: Optional[Union[str, Path]] = None,
) -> int:
    """Runs `entry_fn`, logging unexpected crashes to `launcher-stderr.log` on windowless launches."""
    try:
        return int(entry_fn())
    except (SystemExit, KeyboardInterrupt):
        raise
    except BaseException as exc:
        record_windowless_startup_failure(exc, data_dir=data_dir)
        return 1


def record_windowless_startup_failure(
    exc: BaseException,
    *,
    data_dir: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Logs unexpected startup errors with UTC timestamp to `0o600` `logs/launcher-stderr.log`."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    tb_text = f"{stamp} CRITICAL [ebenezer.launcher] Startup failure:\n{scrub_url_credentials(raw_tb)}"
    base_dir = Path(os.path.expanduser(str(data_dir))) if data_dir is not None else get_default_data_dir()
    log_path: Optional[Path] = None
    if not base_dir.is_symlink():
        cand_dir = base_dir / "logs"
        cand_file = cand_dir / LAUNCHER_STDERR_LOG_FILENAME
        if not cand_dir.is_symlink() and not cand_file.is_symlink():
            with contextlib.suppress(OSError, ValueError):
                ensure_private_directory(base_dir)
                ensure_private_directory(cand_dir)
                cand_file.write_text(tb_text, encoding="utf-8")
                harden_private_file_permissions(cand_file)
                log_path = cand_file

    err_stream = getattr(sys, "stderr", None)
    stderr_ok = bool(err_stream is not None and not getattr(err_stream, "closed", False) and hasattr(err_stream, "write"))
    if stderr_ok:
        with contextlib.suppress(OSError):
            err_stream.write(tb_text)
            err_stream.flush()
    elif sys.platform == "win32":
        with contextlib.suppress(Exception):
            summary = f"Ebenezer Money could not start:\n\n{type(exc).__name__}: {exc}"
            if log_path is not None:
                summary += f"\n\nFull error log:\n{log_path}"
            ctypes.windll.user32.MessageBoxW(0, summary, "Ebenezer Money — Startup Error", 0x10)
    return log_path


def register_server_control_routes(
    app: FastAPI,
    *,
    is_direct_loopback_fn: Callable[[Request], bool],
) -> None:
    """Registers `POST /api/server/restart` (loopback + authenticated remote) and loopback-only `POST /api/server/stop`."""

    def _dispatch_lifecycle_action(request: Request, action: str) -> JSONResponse:
        if action == "stop" and not bool(is_direct_loopback_fn(request)):
            logger.warning(
                "Rejected non-loopback POST /api/server/stop request (client=%r).",
                request.scope.get("client"),
            )
            raise HTTPException(
                status_code=403,
                detail="Server stop is allowed only from the host computer (127.0.0.1).",
            )
        with _DESKTOP_LIFECYCLE_LOCK:
            handler = _DESKTOP_RESTART_HANDLER if action == "restart" else _DESKTOP_STOP_HANDLER
        if handler is None:
            logger.info(
                "Rejected POST /api/server/%s because server is not managed by local desktop launcher.",
                action,
            )
            raise HTTPException(
                status_code=409,
                detail=(
                    "Server controls are available only when Ebenezer Money is launched locally "
                    "via python -m ebenezer (not Docker or external uvicorn)."
                ),
            )
        if not handler():
            logger.info("Rejected duplicate POST /api/server/%s while shutdown/restart is active.", action)
            raise HTTPException(
                status_code=409,
                detail="A server stop or restart is already in progress.",
            )
        msg = (
            "Restarting Ebenezer Money server…"
            if action == "restart"
            else "Stopping Ebenezer Money server…"
        )
        return JSONResponse(
            status_code=202,
            content={
                "accepted": True,
                "action": action,
                "previous_boot_id": SERVER_BOOT_ID,
                "message": msg,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/server/restart")
    def api_server_restart(request: Request) -> JSONResponse:
        return _dispatch_lifecycle_action(request, "restart")

    @app.post("/api/server/stop")
    def api_server_stop(request: Request) -> JSONResponse:
        return _dispatch_lifecycle_action(request, "stop")

    @app.get("/api/diagnostics/log", response_model=None)
    def api_diagnostics_log(
        request: Request,
        lines: int = Query(default=120, ge=10, le=1000),
        download: bool = Query(default=False),
    ) -> Union[JSONResponse, PlainTextResponse]:
        if not bool(is_direct_loopback_fn(request)):
            logger.warning(
                "Rejected non-loopback GET /api/diagnostics/log request (client=%r).",
                request.scope.get("client"),
            )
            raise HTTPException(
                status_code=403,
                detail="Diagnostic logs are accessible only from the host computer (127.0.0.1).",
            )
        payload = read_recent_diagnostic_log(max_lines=lines)
        if download:
            return PlainTextResponse(
                content=str(payload["content"]) + "\n",
                media_type="text/plain; charset=utf-8",
                headers={
                    "Content-Disposition": 'attachment; filename="ebenezer-diagnostic.log"',
                    "Cache-Control": "no-store",
                },
            )
        return JSONResponse(
            status_code=200,
            content=payload,
            headers={"Cache-Control": "no-store"},
        )
