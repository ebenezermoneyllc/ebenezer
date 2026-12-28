"""Native local-first desktop launcher for Ebenezer Money (`python -m ebenezer` / `ebenezer.desktop`)."""

from __future__ import annotations

import argparse, atexit, contextlib, ctypes, errno, http.client, json, logging, multiprocessing
import os, signal, socket, stat, sys, threading, time, urllib.error, urllib.request, webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

if sys.platform == "win32":
    import msvcrt
    fcntl = None  # type: ignore[assignment]
else:
    import fcntl
    msvcrt = None  # type: ignore[assignment]

import uvicorn
from ebenezer.config import APP_NAME, APP_VERSION, POSIX_PRIVATE_FILE_MODE, get_default_data_dir
from ebenezer.db.connection import utc_now_iso
from ebenezer.logging_setup import (
    build_uvicorn_log_config, configure_diagnostic_logging,
    install_credential_redacting_filters, resolve_diagnostic_log_path,
    stream_is_writable, stream_supports_ansi,
)
from ebenezer.main import app, install_uvicorn_access_log_filters, signal_app_shutdown, trust_proxy_headers_enabled
from ebenezer.mcp.server import run_mcp_stdio_server
from ebenezer.network_access import resolve_desktop_bind_host, set_active_listener_binding
from ebenezer.server_control import (
    clear_desktop_lifecycle_handlers, create_desktop_lifecycle_callbacks,
    register_desktop_lifecycle_handlers, run_with_windowless_error_capture, spawn_detached_replacement,
)
from ebenezer.secrets_store import (
    atomic_write_private_text, ensure_private_directory,
    get_network_access_credentials_record, harden_private_file_permissions, scrub_url_credentials,
)

logger = logging.getLogger("ebenezer")

DEFAULT_DESKTOP_HOST: str = "127.0.0.1"
DEFAULT_DESKTOP_PORT: int = 8080
LOCK_FILENAME: str = "ebenezer.lock"
RUNTIME_INSTANCE_FILENAME: str = "runtime_instance.json"
WINDOWS_SHUTDOWN_EVENT_PREFIX: str = "Local\\EbenezerMoneyShutdown_"
LIVE_INSTANCE_PROBE_TIMEOUT_S: float = 2.0
LIVE_INSTANCE_POLL_INTERVAL_S: float = 0.05
READINESS_TIMEOUT_S: float = 15.0
READINESS_POLL_INTERVAL_S: float = 0.05
VALID_LOG_LEVELS: Tuple[str, ...] = ("critical", "error", "warning", "info", "debug")
_DESKTOP_SIGNAL_NUMS: Tuple[int, ...] = tuple(
    sig for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)) if sig is not None
)
__all__ = [
    "DEFAULT_DESKTOP_HOST", "DEFAULT_DESKTOP_PORT", "LIVE_INSTANCE_POLL_INTERVAL_S", "LIVE_INSTANCE_PROBE_TIMEOUT_S",
    "LOCK_FILENAME", "LockResolutionResult", "READINESS_POLL_INTERVAL_S", "READINESS_TIMEOUT_S",
    "RUNTIME_INSTANCE_FILENAME", "RuntimeInstanceInfo", "SingleInstanceLock", "VALID_LOG_LEVELS",
    "WINDOWS_SHUTDOWN_EVENT_PREFIX", "bind_listener_socket", "build_arg_parser", "build_browser_url", "build_sanitized_respawn_env", "main", "normalize_bind_host",
    "open_browser_url", "probe_ebenezer_revision", "read_runtime_instance_file", "remove_runtime_instance_file",
    "resolve_running_instance_or_acquire_lock", "run_desktop", "validate_runtime_browser_url",
    "wait_for_readiness_and_open_browser", "write_runtime_instance_file",
]


def _is_lock_contention_error(exc: OSError) -> bool:
    if isinstance(exc, BlockingIOError) or getattr(exc, "winerror", None) in (32, 33):
        return True
    return exc.errno in (
        errno.EACCES, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN), getattr(errno, "EDEADLK", -1), 13, 36
    )


class SingleInstanceLock:
    """Non-blocking exclusive OS file lock on `<data_dir>/ebenezer.lock` (never unlinked on release)."""

    def __init__(self, data_dir: Optional[Union[str, Path]] = None) -> None:
        self.data_dir: Path = Path(data_dir) if data_dir is not None else get_default_data_dir()
        self.lock_path: Path = self.data_dir / LOCK_FILENAME
        self._fd: Optional[int] = None
        self._guard = threading.RLock()

    @property
    def is_acquired(self) -> bool: return self._fd is not None

    def try_acquire(self) -> bool:
        with self._guard:
            if self._fd is not None: return True
            ensure_private_directory(self.data_dir, symlink_error_cls=ValueError, symlink_message=f"Desktop data directory '{self.data_dir}' cannot be a symbolic link.")
            if self.lock_path.is_symlink(): raise ValueError(f"Refusing to open symlinked lock file '{self.lock_path}'.")
            extra_flag = getattr(os, "O_BINARY", 0) if sys.platform == "win32" else getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR | extra_flag, POSIX_PRIVATE_FILE_MODE)
            except OSError as exc:
                if self.lock_path.is_symlink() or exc.errno in (getattr(errno, "ELOOP", -1), getattr(errno, "EMLINK", -1)):
                    raise ValueError(f"Refusing to open symlinked lock file '{self.lock_path}'.") from exc
                raise
            try:
                os.set_inheritable(fd, False)
                harden_private_file_permissions(self.lock_path)
                if sys.platform == "win32":
                    if msvcrt is None: raise RuntimeError("Windows msvcrt locking module is unavailable.")
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    if fcntl is None: raise RuntimeError("POSIX fcntl locking module is unavailable.")
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except Exception as exc:
                with contextlib.suppress(OSError): os.close(fd)
                if isinstance(exc, OSError) and _is_lock_contention_error(exc): return False
                raise
            self._fd = fd
            return True

    def release(self) -> None:
        with self._guard:
            if self._fd is None: return
            fd, self._fd = self._fd, None
            with contextlib.suppress(OSError):
                if sys.platform == "win32" and msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                elif fcntl is not None: fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError): os.close(fd)

    def __enter__(self) -> SingleInstanceLock: return self
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: self.release()


@dataclass(frozen=True)
class RuntimeInstanceInfo:
    """Immutable runtime discovery metadata stored in `<data_dir>/runtime_instance.json`."""
    pid: int
    bind_host: str
    browser_url: str
    port: int
    started_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bind_host": self.bind_host, "browser_url": self.browser_url,
            "pid": self.pid, "port": self.port, "started_at": self.started_at,
        }


def _require_valid_port(port: Any, *, allow_zero: bool = False) -> int:
    min_port = 0 if allow_zero else 1
    if not isinstance(port, int) or isinstance(port, bool) or not (min_port <= port <= 65535):
        raise ValueError(f"Port must be an integer between {min_port} and 65535; got {port!r}.")
    return port

def normalize_bind_host(bind_host: str) -> str:
    """Validates a bind host string and strips surrounding IPv6 `[...]` brackets for `socket.bind`."""
    if not isinstance(bind_host, str): raise ValueError(f"bind_host must be a string; got {bind_host!r}.")
    raw = bind_host.strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw) or any(s in raw for s in ("@", "/", "\\", "?", "#")):
        raise ValueError(f"Invalid bind_host {bind_host!r}.")
    if raw.startswith("[") or raw.endswith("]"):
        if not (raw.startswith("[") and raw.endswith("]")): raise ValueError(f"Mismatched IPv6 brackets in bind_host {bind_host!r}.")
        clean = raw[1:-1].strip()
        if not clean or ":" not in clean: raise ValueError(f"Invalid bracketed IPv6 bind_host {bind_host!r}.")
        return clean
    return raw

def validate_runtime_browser_url(browser_url: str, expected_port: int) -> str:
    """Validates a local runtime browser URL before writing or invoking `webbrowser.open`."""
    valid_port = _require_valid_port(expected_port, allow_zero=False)
    if not isinstance(browser_url, str) or not browser_url: raise ValueError("browser_url must be a non-empty string.")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in browser_url) or "@" in browser_url or "\\" in browser_url:
        raise ValueError("browser_url must not contain whitespace, control chars, credentials, or backslashes.")
    parsed = urlsplit(browser_url)
    if parsed.scheme not in ("http", "https") or parsed.username is not None or parsed.password is not None or not parsed.hostname:
        raise ValueError(f"Invalid browser_url scheme or authority: {browser_url!r}.")
    if parsed.port != valid_port: raise ValueError(f"browser_url port ({parsed.port!r}) does not match expected port {valid_port}.")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("browser_url must not contain subpaths, query parameters, or fragments.")
    return browser_url

def build_browser_url(bind_host: str, port: int) -> str:
    """Builds a routable browser URL, mapping `0.0.0.0` -> `127.0.0.1` and `::` -> `[::1]`."""
    valid_port, clean_host = _require_valid_port(port, allow_zero=False), normalize_bind_host(bind_host)
    lower_host = clean_host.lower()
    url_host = "127.0.0.1" if lower_host == "0.0.0.0" else ("[::1]" if lower_host in ("::", "::1") else (f"[{clean_host}]" if ":" in clean_host else clean_host))
    return validate_runtime_browser_url(f"http://{url_host}:{valid_port}", valid_port)

def _validate_runtime_instance_fields(pid: Any, bind_host: Any, browser_url: Any, port: Any, started_at: Any) -> RuntimeInstanceInfo:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise ValueError(f"RuntimeInstanceInfo.pid must be a positive integer; got {pid!r}.")
    valid_port, clean_host = _require_valid_port(port, allow_zero=False), normalize_bind_host(bind_host)
    valid_url = validate_runtime_browser_url(browser_url, valid_port)
    if not isinstance(started_at, str) or not started_at.strip():
        raise ValueError("RuntimeInstanceInfo.started_at must be a non-empty ISO-8601 string.")
    return RuntimeInstanceInfo(pid=pid, bind_host=clean_host, browser_url=valid_url, port=valid_port, started_at=started_at.strip())

def _check_non_symlink_runtime_paths(data_dir: Union[str, Path]) -> Tuple[Path, Path]:
    base_dir = Path(data_dir)
    if base_dir.is_symlink(): raise ValueError(f"Desktop data directory '{base_dir}' cannot be a symbolic link.")
    target = base_dir / RUNTIME_INSTANCE_FILENAME
    if target.is_symlink(): raise ValueError(f"Refusing to access symlinked runtime metadata file '{target}'.")
    return base_dir, target

def write_runtime_instance_file(data_dir: Union[str, Path], info: RuntimeInstanceInfo) -> Path:
    """Atomically writes `0o600` `<data_dir>/runtime_instance.json`, rejecting symlinks."""
    normalized = _validate_runtime_instance_fields(info.pid, info.bind_host, info.browser_url, info.port, info.started_at)
    base_dir = ensure_private_directory(Path(data_dir), symlink_error_cls=ValueError, symlink_message=f"Desktop data directory '{data_dir}' cannot be a symbolic link.")
    target = base_dir / RUNTIME_INSTANCE_FILENAME
    return atomic_write_private_text(target, json.dumps(normalized.to_dict(), indent=2, sort_keys=True) + "\n", symlink_error_cls=ValueError, symlink_message=f"Refusing to write symlinked runtime metadata file '{target}'.")

def read_runtime_instance_file(data_dir: Union[str, Path]) -> Optional[RuntimeInstanceInfo]:
    """Reads and validates `<data_dir>/runtime_instance.json`, returning `None` if missing/corrupt."""
    _, target = _check_non_symlink_runtime_paths(data_dir)
    if not target.exists() or not target.is_file(): return None
    harden_private_file_permissions(target)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict): return None
        return _validate_runtime_instance_fields(payload.get("pid"), payload.get("bind_host"), payload.get("browser_url"), payload.get("port"), payload.get("started_at"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None

def remove_runtime_instance_file(data_dir: Union[str, Path], *, expected_pid: Optional[int] = None) -> bool:
    """Unlinks `<data_dir>/runtime_instance.json`, preserving valid records owned by a foreign PID."""
    base_dir, target = _check_non_symlink_runtime_paths(data_dir)
    if not target.exists(): return False
    if expected_pid is not None:
        existing = read_runtime_instance_file(base_dir)
        if existing is not None and existing.pid != expected_pid: return False
        if existing is None:
            raw_payload: Any = None
            with contextlib.suppress(OSError, UnicodeDecodeError, ValueError):
                raw_payload = json.loads(target.read_text(encoding="utf-8"))
            raw_pid = raw_payload.get("pid") if isinstance(raw_payload, dict) else None
            if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0 and raw_pid != expected_pid:
                return False
    with contextlib.suppress(FileNotFoundError):
        target.unlink()
        return True
    return False


def _parse_revision_probe_payload(status_code: int, body_bytes: bytes) -> Tuple[bool, Optional[str]]:
    try: payload = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError): return False, None
    if not isinstance(payload, dict) or not isinstance(payload.get("app_version"), str) or not payload["app_version"].strip():
        return False, None
    clean_ver = payload["app_version"].strip()
    if status_code == 200:
        rev = payload.get("state_revision")
        return (True, clean_ver) if (isinstance(rev, int) and not isinstance(rev, bool)) else (False, None)
    is_known_err = (status_code == 409 and payload.get("error_code") == "database_version_mismatch") or (status_code == 401 and payload.get("error_code") == "passcode_required")
    return (True, clean_ver) if is_known_err else (False, None)

class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blocks HTTP 3xx redirects during local instance `/api/state/revision` probes."""
    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None: return None

def _probe_ebenezer_revision_detail(browser_url: str, *, timeout: float = 0.5) -> Tuple[bool, Optional[str]]:
    """Probes `GET <browser_url>/api/state/revision` returning `(is_live, running_app_version)`."""
    try:
        parsed = urlsplit(browser_url)
        validate_runtime_browser_url(browser_url, parsed.port if parsed.port is not None else -1)
    except ValueError: return False, None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    req = urllib.request.Request(f"{browser_url.rstrip('/')}/api/state/revision", headers={"Accept": "application/json"}, method="GET")
    try:
        with opener.open(req, timeout=max(0.05, float(timeout))) as resp:
            return _parse_revision_probe_payload(int(getattr(resp, "status", 200)), resp.read(65536))
    except urllib.error.HTTPError as http_exc:
        err_body = b""
        try:
            if http_exc.code in (401, 409):
                with contextlib.suppress(OSError, http.client.HTTPException): err_body = http_exc.read(65536)
        finally:
            with contextlib.suppress(OSError): http_exc.close()
        return _parse_revision_probe_payload(http_exc.code, err_body) if http_exc.code in (401, 409) else (False, None)
    except (OSError, ValueError, urllib.error.URLError, http.client.HTTPException):
        return False, None

def probe_ebenezer_revision(browser_url: str, *, timeout: float = 0.5) -> bool:
    """Probes `GET <browser_url>/api/state/revision` bypassing proxies and refusing 3xx redirects."""
    return _probe_ebenezer_revision_detail(browser_url, timeout=timeout)[0]

def open_browser_url(url: str, *, opener: Optional[Callable[[str], Any]] = None) -> bool:
    """Validates `url` and opens it in the system browser, logging warnings on headless hosts."""
    parsed = urlsplit(url)
    validate_runtime_browser_url(url, parsed.port if parsed.port is not None else -1)
    target_opener = opener if opener is not None else webbrowser.open
    try: return bool(target_opener(url))
    except (OSError, webbrowser.Error) as exc:
        logger.warning("Could not open system browser (%s): %s", scrub_url_credentials(url), scrub_url_credentials(str(exc)))
        return False

@dataclass(frozen=True)
class LockResolutionResult:
    """Outcome of single-instance lock contention and live-instance discovery."""
    acquired_lock: Optional[SingleInstanceLock]
    exit_code: int
    handed_off_to: Optional[RuntimeInstanceInfo]
    recovered_stale_metadata: bool

def _running_instance_needs_upgrade_restart(info: RuntimeInstanceInfo, running_app_version: Optional[str]) -> bool:
    """Returns `True` when a live background daemon runs an older `APP_VERSION` or predates a replaced frozen binary."""
    if running_app_version and running_app_version.strip() != APP_VERSION: return True
    if getattr(sys, "frozen", False):
        with contextlib.suppress(OSError, ValueError):
            exe_mtime = Path(sys.executable).stat().st_mtime
            iso_raw = info.started_at.strip()
            started_dt = datetime.fromisoformat(iso_raw[:-1] + "+00:00" if iso_raw.endswith("Z") else iso_raw)
            if started_dt.tzinfo is None: started_dt = started_dt.replace(tzinfo=timezone.utc)
            if started_dt.timestamp() < exe_mtime - 2.0: return True
    return False

def _request_running_instance_shutdown(pid: int) -> bool:
    """Requests graceful Uvicorn + SQLite WAL checkpoint shutdown of an older verified Ebenezer Money daemon."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0 or pid == os.getpid(): return False
    if sys.platform == "win32":
        with contextlib.suppress(OSError):
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenEventW.argtypes, k32.OpenEventW.restype = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p], ctypes.c_void_p
            k32.SetEvent.argtypes, k32.SetEvent.restype = [ctypes.c_void_p], ctypes.c_int
            k32.CloseHandle.argtypes, k32.CloseHandle.restype = [ctypes.c_void_p], ctypes.c_int
            handle = k32.OpenEventW(0x0002, 0, f"{WINDOWS_SHUTDOWN_EVENT_PREFIX}{pid}")
            if handle:
                try:
                    if k32.SetEvent(handle): return True
                finally: k32.CloseHandle(handle)
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except ProcessLookupError: return True
    except OSError as exc:
        logger.warning("Could not signal stale %s instance (pid=%d) for upgrade restart: %s", APP_NAME, pid, exc)
        return False


def resolve_running_instance_or_acquire_lock(
    data_dir: Union[str, Path], *, no_browser: bool = False, probe_timeout_s: float = LIVE_INSTANCE_PROBE_TIMEOUT_S,
    poll_interval_s: float = LIVE_INSTANCE_POLL_INTERVAL_S, browser_opener: Optional[Callable[[str], Any]] = None,
    probe_fn: Callable[..., bool] = probe_ebenezer_revision,
) -> LockResolutionResult:
    """Acquires `ebenezer.lock` (cleaning stale metadata), restarts outdated daemons on upgrade, or hands off."""
    base_dir, lock = Path(data_dir), SingleInstanceLock(data_dir)

    def _clean_stale_under_lock() -> LockResolutionResult:
        try: recovered = remove_runtime_instance_file(base_dir, expected_pid=None)
        except Exception:
            lock.release()
            raise
        if recovered: logger.info("Recovered stale %s after acquiring single-instance lock.", RUNTIME_INSTANCE_FILENAME)
        return LockResolutionResult(lock, 0, None, recovered)

    if lock.try_acquire(): return _clean_stale_under_lock()
    deadline, step_sleep = time.monotonic() + max(0.05, float(probe_timeout_s)), max(0.005, float(poll_interval_s))
    signaled_upgrade_pid: Optional[int] = None
    while True:
        if lock.try_acquire(): return _clean_stale_under_lock()
        remaining, info = deadline - time.monotonic(), read_runtime_instance_file(base_dir)
        if info is not None and signaled_upgrade_pid != info.pid:
            req_timeout = min(0.5, max(0.05, remaining)) if remaining > 0.0 else 0.05
            is_live, running_ver = (
                _probe_ebenezer_revision_detail(info.browser_url, timeout=req_timeout)
                if probe_fn is probe_ebenezer_revision
                else (bool(probe_fn(info.browser_url, timeout=req_timeout)), None)
            )
            if is_live:
                if probe_fn is probe_ebenezer_revision and _running_instance_needs_upgrade_restart(info, running_ver):
                    logger.info("Detected older running %s instance (pid=%d, running_version=%s, target_version=%s); restarting daemon.", APP_NAME, info.pid, running_ver or "unknown", APP_VERSION)
                    if _request_running_instance_shutdown(info.pid):
                        signaled_upgrade_pid = info.pid
                        deadline = max(deadline, time.monotonic() + max(8.0, float(probe_timeout_s)))
                    else:
                        if not no_browser: open_browser_url(info.browser_url, opener=browser_opener)
                        return LockResolutionResult(None, 0, info, False)
                else:
                    logger.info("Detected running %s instance (pid=%d, url=%s); handing off.", APP_NAME, info.pid, scrub_url_credentials(info.browser_url))
                    if not no_browser: open_browser_url(info.browser_url, opener=browser_opener)
                    return LockResolutionResult(None, 0, info, False)
        remaining_after = deadline - time.monotonic()
        if remaining_after <= 0.0: break
        time.sleep(min(step_sleep, remaining_after))
    if lock.try_acquire(): return _clean_stale_under_lock()
    safe_warn = scrub_url_credentials(f"Another {APP_NAME} process holds '{base_dir / LOCK_FILENAME}' without responding on /api/state/revision within {float(probe_timeout_s):.1f}s; refusing second instance.")
    has_console_or_lastresort = (not logger.handlers and not logging.getLogger().handlers) or any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for lg in (logger, logging.getLogger()) for h in lg.handlers)
    logger.warning("%s", safe_warn)
    if not has_console_or_lastresort and stream_is_writable(sys.stderr):
        with contextlib.suppress(OSError):
            sys.stderr.write(f"{safe_warn}\n")
            sys.stderr.flush()
    return LockResolutionResult(None, 1, None, False)


def bind_listener_socket(
    bind_host: str = DEFAULT_DESKTOP_HOST, preferred_port: int = DEFAULT_DESKTOP_PORT
) -> Tuple[socket.socket, int]:
    """Pre-binds a non-inheritable TCP listener socket, falling back to `port=0` when occupied."""
    valid_port = _require_valid_port(preferred_port, allow_zero=True)
    clean_host = normalize_bind_host(bind_host)
    family = socket.AF_INET6 if ":" in clean_host else socket.AF_INET

    def _new_sock() -> socket.socket:
        s = socket.socket(family, socket.SOCK_STREAM)
        try:
            s.set_inheritable(False)
            if sys.platform == "win32":
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    s.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE"), 1)
            else:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            return s
        except Exception:
            s.close()
            raise

    sock = _new_sock()
    try:
        sock.bind((clean_host, valid_port))
        actual_port = int(sock.getsockname()[1])
    except OSError as exc:
        sock.close()
        is_busy = getattr(exc, "winerror", None) in (10048, 10013) or exc.errno in (errno.EADDRINUSE, errno.EACCES)
        if valid_port == 0 or not is_busy:
            raise
        sock = _new_sock()
        try:
            sock.bind((clean_host, 0))
        except Exception:
            sock.close()
            raise
        actual_port = int(sock.getsockname()[1])
        logger.info("Preferred port %d on %s is occupied (%s); fell back to port %d.", valid_port, clean_host, scrub_url_credentials(str(exc)), actual_port)
    try:
        sock.setblocking(False)
    except Exception:
        sock.close()
        raise
    return sock, actual_port


def wait_for_readiness_and_open_browser(
    browser_url: str, stop_event: threading.Event, *,
    timeout_s: float = READINESS_TIMEOUT_S, poll_interval_s: float = READINESS_POLL_INTERVAL_S,
    probe_fn: Callable[..., bool] = probe_ebenezer_revision, browser_opener: Optional[Callable[[str], Any]] = None,
) -> bool:
    """Polls `/api/state/revision` until ready (or `stop_event` fires) and opens `browser_url` once."""
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    step_sleep = max(0.005, float(poll_interval_s))
    while not stop_event.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            logger.warning("Timed out waiting %.1fs for %s readiness.", float(timeout_s), scrub_url_credentials(browser_url))
            return False
        if probe_fn(browser_url, timeout=min(0.5, max(0.05, remaining))):
            return False if stop_event.is_set() else open_browser_url(browser_url, opener=browser_opener)
        remaining_after = deadline - time.monotonic()
        if remaining_after <= 0.0 or stop_event.wait(timeout=min(step_sleep, remaining_after)):
            break
    return False


class _DesktopUvicornServer(uvicorn.Server):
    """Traps `SIGINT`/`SIGTERM` cleanly without `signal.raise_signal` terminating `finally:` cleanup."""
    def __init__(self, config: uvicorn.Config, *, stop_event: threading.Event) -> None:
        super().__init__(config=config)
        self._desktop_stop_event = stop_event

    def handle_exit(self, sig: int, frame: Any) -> None:
        self._desktop_stop_event.set()
        signal_app_shutdown()
        self.force_exit = True if self.should_exit else self.force_exit
        self.should_exit = True

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        original_handlers = {sig: signal.signal(sig, self.handle_exit) for sig in _DESKTOP_SIGNAL_NUMS}
        try: yield
        finally:
            for sig, handler in original_handlers.items(): signal.signal(sig, handler)

def _path_within_dir(raw_path: str, base_dir: Path) -> bool:
    clean = str(raw_path or "").strip()
    if not clean: return False
    with contextlib.suppress(OSError, ValueError):
        return Path(os.path.expanduser(clean)).resolve().is_relative_to(base_dir.resolve())
    return False

def _start_windows_shutdown_watcher(pid: int, stop_event: threading.Event, on_shutdown: Callable[[], None]) -> Optional[threading.Thread]:
    if sys.platform != "win32": return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateEventW.argtypes, k32.CreateEventW.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p], ctypes.c_void_p
    k32.WaitForSingleObject.argtypes, k32.WaitForSingleObject.restype = [ctypes.c_void_p, ctypes.c_uint32], ctypes.c_uint32
    k32.CloseHandle.argtypes, k32.CloseHandle.restype = [ctypes.c_void_p], ctypes.c_int
    handle = k32.CreateEventW(None, 1, 0, f"{WINDOWS_SHUTDOWN_EVENT_PREFIX}{pid}")
    if not handle: return None
    def _watch() -> None:
        try:
            while not stop_event.is_set():
                if k32.WaitForSingleObject(handle, 100) == 0:
                    on_shutdown()
                    return
        finally:
            with contextlib.suppress(OSError): k32.CloseHandle(handle)
    watcher = threading.Thread(target=_watch, name="ebenezer-win-shutdown", daemon=True)
    watcher.start()
    return watcher


def _stat_regular_executable_sig(exe_path: Path) -> Optional[Tuple[int, int, int, int]]:
    st = os.stat(exe_path)
    return (int(st.st_dev), int(st.st_ino), int(st.st_mtime_ns), int(st.st_size)) if stat.S_ISREG(st.st_mode) else None


def _replacement_binary_ready_sig(exe_path: Path) -> Optional[Tuple[int, int, int]]:
    try: st = os.stat(exe_path)
    except OSError: return None
    if not stat.S_ISREG(st.st_mode) or not os.access(exe_path, os.X_OK): return None
    if exe_path.parent.name == "MacOS" and exe_path.parent.parent.name == "Contents":
        cdir = exe_path.parent.parent
        if not (cdir / "Info.plist").is_file() or not (cdir / "Resources").is_dir(): return None
    return (int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))


def build_sanitized_respawn_env(
    base_env: Optional[Dict[str, str]] = None, *, is_frozen: Optional[bool] = None
) -> Dict[str, str]:
    """Strips PyInstaller `_MEI*`/`_PYI_*` variables (and frozen loader overrides) for clean child boot."""
    src = dict(os.environ if base_env is None else base_env)
    frozen_flag = bool(getattr(sys, "frozen", False)) if is_frozen is None else bool(is_frozen)
    clean = {k: v for k, v in src.items() if not (k.startswith("_MEI") or k.startswith("_PYI_"))}
    if frozen_flag:
        for k in ("PYTHONHOME", "PYTHONPATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "LD_LIBRARY_PATH"):
            clean.pop(k, None)
    return clean


def _start_binary_lifecycle_watcher(
    target_exe: Path, startup_sig: Tuple[int, int, int, int], stop_event: threading.Event,
    *, watch_interval_s: float, settle_s: float, respawn_box: List[Optional[Path]],
    on_shutdown: Callable[[], None],
) -> threading.Thread:
    poll_s, eff_settle_s = max(0.02, float(watch_interval_s)), max(0.02, float(settle_s))

    def _safe_sig() -> Optional[Tuple[int, int, int, int]]:
        with contextlib.suppress(OSError): return _stat_regular_executable_sig(target_exe)
        return None

    def _watch() -> None:
        while not stop_event.wait(timeout=poll_s):
            try:
                cur_sig = _stat_regular_executable_sig(target_exe)
                is_missing = cur_sig is None
            except (FileNotFoundError, NotADirectoryError):
                cur_sig, is_missing = None, True
            except OSError:
                continue

            if is_missing:
                win_s = max(0.25, eff_settle_s * 1.5)
                miss_dl, slice_s = time.monotonic() + win_s, min(0.05, max(0.01, win_s / 6.0))
                cur_sig = None
                while time.monotonic() < miss_dl:
                    if stop_event.wait(timeout=min(slice_s, max(0.005, miss_dl - time.monotonic()))): return
                    cur_sig = _safe_sig()
                    if cur_sig is not None: break
                if stop_event.is_set(): return
                if cur_sig is None: cur_sig = _safe_sig()
                if cur_sig is None:
                    logger.info("Installed %s binary at %s was removed; shutting down server.", APP_NAME, target_exe)
                    on_shutdown()
                    return
                if cur_sig == startup_sig: continue

            if cur_sig != startup_sig:
                settle_dl, prev_ready, settled = time.monotonic() + 15.0, _replacement_binary_ready_sig(target_exe), False
                while time.monotonic() < settle_dl:
                    if stop_event.wait(timeout=min(eff_settle_s, max(0.01, settle_dl - time.monotonic()))): return
                    now_ready = _replacement_binary_ready_sig(target_exe)
                    if now_ready is not None and prev_ready == now_ready:
                        cur_full = _safe_sig()
                        if cur_full is not None and cur_full != startup_sig:
                            settled = True
                            break
                    prev_ready = now_ready
                if stop_event.is_set(): return
                if settled:
                    respawn_box[0] = target_exe
                    logger.info("Detected in-place update of %s at %s; restarting onto new binary.", APP_NAME, target_exe)
                    on_shutdown()
                    return

    watcher = threading.Thread(target=_watch, name="ebenezer-binary-lifecycle", daemon=True)
    watcher.start()
    return watcher


def run_desktop(
    *, host: Optional[str] = None, port: int = DEFAULT_DESKTOP_PORT, no_browser: bool = False,
    log_level: str = "info", data_dir: Optional[Union[str, Path]] = None,
    probe_timeout_s: float = LIVE_INSTANCE_PROBE_TIMEOUT_S, poll_interval_s: float = LIVE_INSTANCE_POLL_INTERVAL_S,
    readiness_timeout_s: float = READINESS_TIMEOUT_S, readiness_poll_interval_s: float = READINESS_POLL_INTERVAL_S,
    browser_opener: Optional[Callable[[str], Any]] = None, probe_fn: Callable[..., bool] = probe_ebenezer_revision,
    server_factory: Optional[Callable[[uvicorn.Config, threading.Event], uvicorn.Server]] = None,
    watched_executable_path: Optional[Union[str, Path]] = None,
    binary_watch_interval_s: float = 2.0,
    binary_settle_s: float = 0.8,
) -> int:
    """Runs the single-instance Ebenezer Money desktop process and returns its POSIX exit status."""
    norm_level_lower = str(log_level or "info").strip().lower()
    if norm_level_lower not in VALID_LOG_LEVELS: raise ValueError(f"log_level must be one of {VALID_LOG_LEVELS}; got {log_level!r}.")
    resolved_data_dir = Path(os.path.expanduser(str(data_dir))) if data_dir is not None else get_default_data_dir()
    configure_diagnostic_logging(data_dir=resolved_data_dir, level=getattr(logging, norm_level_lower.upper(), logging.INFO), strict=False)
    explicit_host_override = host is not None or bool(os.environ.get("HOST", "").strip())
    eff_host = host if host is not None else (os.environ.get("HOST", "").strip() or resolve_desktop_bind_host(data_dir=resolved_data_dir)[0])
    norm_level_upper, clean_host, valid_port = norm_level_lower.upper(), normalize_bind_host(eff_host), _require_valid_port(port, allow_zero=True)
    resolution = resolve_running_instance_or_acquire_lock(resolved_data_dir, no_browser=no_browser, probe_timeout_s=probe_timeout_s, poll_interval_s=poll_interval_s, browser_opener=browser_opener, probe_fn=probe_fn)
    lock = resolution.acquired_lock
    if lock is None: return resolution.exit_code

    scoped_env_keys = ("EBENEZER_DATA_DIR", "EBENEZER_DB_PATH", "EBENEZER_SNAPSHOT_PATH")
    saved_env: Optional[Dict[str, Optional[str]]] = None
    if data_dir is not None:
        saved_env = {k: os.environ.get(k) for k in scoped_env_keys}
        os.environ["EBENEZER_DATA_DIR"] = str(resolved_data_dir)
        for dep_key in ("EBENEZER_DB_PATH", "EBENEZER_SNAPSHOT_PATH"):
            if dep_key in os.environ and not _path_within_dir(os.environ[dep_key], resolved_data_dir): os.environ.pop(dep_key, None)

    current_pid, stop_event = os.getpid(), threading.Event()
    bound_sock: Optional[socket.socket] = None
    companion_lb_sock: Optional[socket.socket] = None
    actual_port: Optional[int] = None
    readiness_thread: Optional[threading.Thread] = None
    win_shutdown_thread: Optional[threading.Thread] = None
    binary_watch_thread: Optional[threading.Thread] = None
    respawn_box: List[Optional[Path]] = [None]
    respawn_is_module_box: List[bool] = [False]
    lifecycle_timers: List[threading.Timer] = []
    cleaned_up, is_main_thread, saved_handlers = False, (threading.current_thread() is threading.main_thread()), {}

    raw_watched_exe: Optional[Path] = None
    if watched_executable_path is not None:
        raw_watched_exe = Path(os.path.abspath(os.path.expanduser(str(watched_executable_path))))
    elif getattr(sys, "frozen", False) and sys.executable:
        raw_watched_exe = Path(os.path.abspath(sys.executable))
    watched_startup_sig: Optional[Tuple[int, int, int, int]] = None
    if raw_watched_exe is not None:
        with contextlib.suppress(OSError):
            watched_startup_sig = _stat_regular_executable_sig(raw_watched_exe)

    def _cleanup_runtime_state() -> None:
        nonlocal cleaned_up
        if cleaned_up: return
        cleaned_up = True
        stop_event.set()
        clear_desktop_lifecycle_handlers()
        for tmr in lifecycle_timers:
            with contextlib.suppress(Exception): tmr.cancel()
        set_active_listener_binding(None, None)
        for bg_thr in (readiness_thread, win_shutdown_thread, binary_watch_thread):
            if bg_thr is not None and bg_thr.is_alive() and threading.current_thread() is not bg_thr: bg_thr.join(timeout=1.0)
        for s_close in (bound_sock, companion_lb_sock):
            if s_close is not None:
                with contextlib.suppress(OSError): s_close.close()
        if lock.is_acquired:
            with contextlib.suppress(OSError, ValueError): remove_runtime_instance_file(resolved_data_dir, expected_pid=current_pid)
            lock.release()
        if saved_env is not None:
            for env_key, prev_val in saved_env.items():
                os.environ.pop(env_key, None) if prev_val is None else os.environ.__setitem__(env_key, prev_val)

    atexit.register(_cleanup_runtime_state)
    try:
        bound_sock, actual_port = bind_listener_socket(clean_host, valid_port)
        set_active_listener_binding(clean_host, actual_port)
        browser_url = build_browser_url(clean_host, actual_port)
        if clean_host not in ("127.0.0.1", "0.0.0.0", "localhost") and ":" not in clean_host and not clean_host.startswith("127."):
            with contextlib.suppress(OSError):
                cand_lb, lb_port = bind_listener_socket("127.0.0.1", actual_port)
                if lb_port == actual_port:
                    companion_lb_sock = cand_lb
                    browser_url = build_browser_url("127.0.0.1", actual_port)
                else:
                    cand_lb.close()
        uvicorn_cfg = uvicorn.Config(
            app=app, host=clean_host, port=actual_port, workers=1,
            log_config=build_uvicorn_log_config(data_dir=resolved_data_dir, log_level=norm_level_upper),
            log_level=norm_level_lower, use_colors=stream_supports_ansi(sys.stderr),
            proxy_headers=trust_proxy_headers_enabled(), timeout_graceful_shutdown=3.0,
        )
        uvicorn_cfg.load()
        install_uvicorn_access_log_filters()
        install_credential_redacting_filters()
        server = server_factory(uvicorn_cfg, stop_event) if server_factory is not None else _DesktopUvicornServer(uvicorn_cfg, stop_event=stop_event)
        if is_main_thread and hasattr(server, "handle_exit"):
            for sig in _DESKTOP_SIGNAL_NUMS:
                saved_handlers[sig] = signal.signal(sig, server.handle_exit)
        if hasattr(server, "handle_exit"):
            stop_cb, restart_cb = create_desktop_lifecycle_callbacks(
                stop_event=stop_event, on_exit=lambda: server.handle_exit(signal.SIGTERM, None),
                respawn_box=respawn_box, respawn_is_module_box=respawn_is_module_box,
                raw_watched_exe=raw_watched_exe, current_pid=current_pid, lifecycle_timers=lifecycle_timers,
            )
            register_desktop_lifecycle_handlers(stop_fn=stop_cb, restart_fn=restart_cb)
            win_shutdown_thread = _start_windows_shutdown_watcher(current_pid, stop_event, lambda: server.handle_exit(signal.SIGTERM, None))
            if raw_watched_exe is not None and watched_startup_sig is not None:
                binary_watch_thread = _start_binary_lifecycle_watcher(
                    raw_watched_exe, watched_startup_sig, stop_event,
                    watch_interval_s=binary_watch_interval_s, settle_s=binary_settle_s,
                    respawn_box=respawn_box, on_shutdown=lambda: server.handle_exit(signal.SIGTERM, None),
                )
        write_runtime_instance_file(resolved_data_dir, RuntimeInstanceInfo(pid=current_pid, bind_host=clean_host, browser_url=browser_url, port=actual_port, started_at=utc_now_iso()))
        logger.info("%s desktop server listening on %s (pid=%d)", APP_NAME, scrub_url_credentials(browser_url), current_pid)
        if not no_browser:
            readiness_thread = threading.Thread(target=wait_for_readiness_and_open_browser, args=(browser_url, stop_event), name="ebenezer-readiness-browser", daemon=True, kwargs={"timeout_s": readiness_timeout_s, "poll_interval_s": readiness_poll_interval_s, "probe_fn": probe_fn, "browser_opener": browser_opener})
            readiness_thread.start()
        server.run(sockets=[bound_sock, *([companion_lb_sock] if companion_lb_sock is not None else [])])
    finally:
        _cleanup_runtime_state()
        atexit.unregister(_cleanup_runtime_state)
        for sig, prev_handler in saved_handlers.items():
            with contextlib.suppress(OSError, ValueError):
                signal.signal(sig, prev_handler)
    respawn_target = respawn_box[0]
    if respawn_target is not None and actual_port is not None and respawn_target.is_file() and os.access(respawn_target, os.X_OK):
        child_env = build_sanitized_respawn_env()
        if data_dir is not None:
            child_env["EBENEZER_DATA_DIR"] = str(resolved_data_dir)
            for dep_key in ("EBENEZER_DB_PATH", "EBENEZER_SNAPSHOT_PATH"):
                if dep_key in child_env and not _path_within_dir(child_env[dep_key], resolved_data_dir):
                    child_env.pop(dep_key, None)
        spawn_detached_replacement(respawn_target, host=clean_host if explicit_host_override else None, port=actual_port, log_level=norm_level_lower, env=child_env, is_python_module=bool(respawn_is_module_box[0]), stderr_log_path=resolved_data_dir / "logs" / "launcher-stderr.log")
    return 0


def _parse_port_arg(raw_value: str) -> int:
    try:
        parsed = int(str(raw_value).strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid port {raw_value!r}: expected integer 0..65535.") from exc
    if not (0 <= parsed <= 65535):
        raise argparse.ArgumentTypeError(f"Port {parsed} out of range (expected 0..65535).")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for `python -m ebenezer` / `ebenezer.desktop`."""
    env_host = os.environ.get("HOST", "").strip() or resolve_desktop_bind_host(warn_on_fallback=False)[0]
    raw_env_port = os.environ.get("PORT", "").strip()
    try:
        default_port = _parse_port_arg(raw_env_port) if raw_env_port else DEFAULT_DESKTOP_PORT
    except argparse.ArgumentTypeError as exc:
        raise ValueError(str(exc)) from exc
    raw_env_level = os.environ.get("EBENEZER_LOG_LEVEL", "").strip().lower()
    default_level = raw_env_level if raw_env_level in VALID_LOG_LEVELS else "info"
    parser = argparse.ArgumentParser(prog="ebenezer", description=f"{APP_NAME} local-first desktop launcher.")
    parser.add_argument("--host", default=env_host, help=f"TCP bind host (default: {DEFAULT_DESKTOP_HOST!r}).")
    parser.add_argument("--port", type=_parse_port_arg, default=default_port, help="Preferred TCP port (0..65535).")
    parser.add_argument("--no-browser", action="store_true", help="Skip automatic system web browser launch.")
    parser.add_argument("--log-level", type=lambda s: str(s).strip().lower(), choices=VALID_LOG_LEVELS, default=default_level, help="Diagnostic and Uvicorn log verbosity (default: 'info').")
    parser.add_argument("--log-path", action="store_true", help="Print the local diagnostic log file path (ebenezer.log) and exit.")
    parser.add_argument("--print-passcode", action="store_true", help="Print the local/Docker network access passcode from secrets.json (initializing if absent) and exit.")
    parser.add_argument("--mcp", action="store_true", help="Run the read-only local Model Context Protocol (MCP) server over stdio.")
    parser.add_argument("--mcp-redact-details", action="store_true", help="Mask household names, 4+ digit account identifiers, payees, and memos in --mcp output.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -m ebenezer` and frozen desktop binaries."""
    multiprocessing.freeze_support()
    eff_argv = list(argv) if argv is not None else sys.argv[1:]
    host_overridden = bool(os.environ.get("HOST", "").strip()) or any(a == "--host" or a.startswith("--host=") for a in eff_argv)
    args = build_arg_parser().parse_args(eff_argv)
    if bool(getattr(args, "mcp", False)):
        return run_mcp_stdio_server(redact_details=bool(getattr(args, "mcp_redact_details", False)))
    if bool(getattr(args, "log_path", False)):
        log_file = resolve_diagnostic_log_path()
        if stream_is_writable(sys.stdout):
            sys.stdout.write(f"{log_file}\n")
            sys.stdout.flush()
        return 0
    if bool(getattr(args, "print_passcode", False)):
        passcode, _, _ = get_network_access_credentials_record()
        if stream_is_writable(sys.stdout):
            sys.stdout.write(f"{passcode}\n")
            sys.stdout.flush()
        return 0
    return run_with_windowless_error_capture(lambda: run_desktop(host=args.host if host_overridden else None, port=args.port, no_browser=bool(args.no_browser), log_level=args.log_level))


if __name__ == "__main__":
    raise SystemExit(main())
