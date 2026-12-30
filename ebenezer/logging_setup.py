"""
Windowless-safe `0o600` rotating Zero-PII diagnostic logging setup for Ebenezer Money.

Configures `<data_dir>/logs/ebenezer.log` (`2 MiB × 3` backups, `0o600`), automatic credential
redaction (`scrub_url_credentials`), and UTC ISO-8601 Uvicorn log formatters safe under `None` streams.
"""

from __future__ import annotations

import io
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple, Union

import uvicorn.logging as _uvicorn_logging

from ebenezer.config import POSIX_PRIVATE_FILE_MODE, get_default_data_dir
from ebenezer.secrets_store import (
    ensure_private_directory,
    harden_private_file_permissions,
    scrub_url_credentials,
)

LOG_SUBDIR: str = "logs"
DIAGNOSTIC_LOG_FILENAME: str = "ebenezer.log"
DIAGNOSTIC_LOG_MAX_BYTES: int = 2 * 1024 * 1024
DIAGNOSTIC_LOG_BACKUP_COUNT: int = 3
DIAGNOSTIC_LOG_FORMAT: str = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
DIAGNOSTIC_LOG_DATEFMT: str = "%Y-%m-%dT%H:%M:%SZ"

_MANAGED_LOGGER_NAMES: Tuple[str, ...] = (
    "ebenezer",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "httpx",
    "httpcore",
)
_LOGGING_LOCK = threading.RLock()

__all__ = [
    "CredentialRedactingFilter",
    "DIAGNOSTIC_LOG_BACKUP_COUNT",
    "DIAGNOSTIC_LOG_FILENAME",
    "DIAGNOSTIC_LOG_MAX_BYTES",
    "LOG_SUBDIR",
    "PrivateRotatingFileHandler",
    "UtcUvicornAccessFormatter",
    "UtcUvicornDefaultFormatter",
    "ZeroPiiLogFormatter",
    "build_uvicorn_log_config",
    "close_diagnostic_file_handlers",
    "configure_diagnostic_logging",
    "install_credential_redacting_filters",
    "prune_broken_null_stream_handlers",
    "resolve_diagnostic_log_path",
    "stream_is_writable",
    "stream_supports_ansi",
]


def stream_is_writable(stream: Any) -> bool:
    """Returns `True` when `stream` is a non-`None`, open, writable stream object."""
    if stream is None:
        return False
    if bool(getattr(stream, "closed", False)):
        return False
    return callable(getattr(stream, "write", None))


def stream_supports_ansi(stream: Any) -> bool:
    """Returns `True` when `stream` supports ANSI colors (safe when `stream` is `None`)."""
    if not stream_is_writable(stream):
        return False
    isatty_fn = getattr(stream, "isatty", None)
    if not callable(isatty_fn):
        return False
    try:
        return bool(isatty_fn())
    except (AttributeError, OSError, ValueError):
        return False


def _validate_non_symlink_log_targets(log_path: Path, backup_count: int) -> None:
    if log_path.is_symlink():
        raise ValueError(f"Refusing to write diagnostic log to symbolic link '{log_path}'.")
    for idx in range(1, max(0, int(backup_count)) + 1):
        backup_path = Path(f"{log_path}.{idx}")
        if backup_path.is_symlink():
            raise ValueError(
                f"Refusing to rotate diagnostic log across symbolic link '{backup_path}'."
            )


def resolve_diagnostic_log_path(
    data_dir: Optional[Union[str, Path]] = None,
    *,
    backup_count: int = DIAGNOSTIC_LOG_BACKUP_COUNT,
) -> Path:
    """
    Ensures `<data_dir>` and `<data_dir>/logs` exist as private `0o700` non-symlink
    directories and returns `<data_dir>/logs/ebenezer.log`.
    """
    base_dir = Path(data_dir) if data_dir is not None else get_default_data_dir()
    ensure_private_directory(
        base_dir,
        symlink_error_cls=ValueError,
        symlink_message=f"Diagnostic log data directory '{base_dir}' cannot be a symbolic link.",
    )
    logs_dir = ensure_private_directory(
        base_dir / LOG_SUBDIR,
        symlink_error_cls=ValueError,
        symlink_message=f"Diagnostic logs directory '{base_dir / LOG_SUBDIR}' cannot be a symbolic link.",
    )
    log_path = logs_dir / DIAGNOSTIC_LOG_FILENAME
    _validate_non_symlink_log_targets(log_path, backup_count)
    return log_path


def _scrub_arg_value(val: Any) -> Any:
    if isinstance(val, str):
        return scrub_url_credentials(val)
    if not isinstance(val, (int, float, bool, type(None))):
        raw = str(val)
        scrubbed = scrub_url_credentials(raw)
        if scrubbed != raw:
            return scrubbed
    return val


class CredentialRedactingFilter(logging.Filter):
    """
    Scrubs embedded URL userinfo credentials, SimpleFIN `/claim/<token>` paths, secret query
    parameters, and `Authorization` tokens from `LogRecord` messages and format arguments while
    preserving tuple arity and numeric status codes required by Uvicorn's `AccessFormatter`.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = scrub_url_credentials(record.msg)
        elif record.msg is not None:
            raw_msg = str(record.msg)
            scrubbed_msg = scrub_url_credentials(raw_msg)
            if scrubbed_msg != raw_msg:
                record.msg = scrubbed_msg

        args = record.args
        if isinstance(args, tuple) and args:
            record.args = tuple(_scrub_arg_value(item) for item in args)
        elif isinstance(args, dict) and args:
            record.args = {k: _scrub_arg_value(v) for k, v in args.items()}

        if isinstance(record.exc_text, str) and record.exc_text:
            record.exc_text = scrub_url_credentials(record.exc_text)
        return True


class ZeroPiiLogFormatter(logging.Formatter):
    """UTC ISO-8601 diagnostic formatter scrubbing credentials across messages and tracebacks."""

    converter = time.gmtime

    def __init__(
        self,
        fmt: str = DIAGNOSTIC_LOG_FORMAT,
        datefmt: str = DIAGNOSTIC_LOG_DATEFMT,
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)

    def formatException(self, ei: Any) -> str:
        return scrub_url_credentials(super().formatException(ei))

    def formatStack(self, stack_info: str) -> str:
        return scrub_url_credentials(super().formatStack(stack_info))

    def format(self, record: logging.LogRecord) -> str:
        return scrub_url_credentials(super().format(record))


class UtcUvicornDefaultFormatter(_uvicorn_logging.DefaultFormatter):
    """UTC ISO-8601 Uvicorn `DefaultFormatter` scrubbing credentials across messages."""
    converter = time.gmtime
    def format(self, record: logging.LogRecord) -> str: return scrub_url_credentials(super().format(record))


class UtcUvicornAccessFormatter(_uvicorn_logging.AccessFormatter):
    """UTC ISO-8601 Uvicorn `AccessFormatter` scrubbing credentials across request lines."""
    converter = time.gmtime
    def format(self, record: logging.LogRecord) -> str: return scrub_url_credentials(super().format(record))


class PrivateRotatingFileHandler(RotatingFileHandler):
    """
    `RotatingFileHandler` (`2 MiB × 3` backups) enforcing `0o700` parent directory permissions,
    atomic `0o600` POSIX file creation (`O_NOFOLLOW`), and `0o600` backup hardening on rollover.
    """

    def __init__(
        self,
        filename: Union[str, os.PathLike[str]],
        mode: str = "a",
        maxBytes: int = DIAGNOSTIC_LOG_MAX_BYTES,
        backupCount: int = DIAGNOSTIC_LOG_BACKUP_COUNT,
        encoding: Optional[str] = "utf-8",
        delay: bool = False,
        errors: Optional[str] = "replace",
    ) -> None:
        target = Path(filename)
        self.maxBytes = int(maxBytes)
        self.backupCount = int(backupCount)
        ensure_private_directory(
            target.parent,
            symlink_error_cls=ValueError,
            symlink_message=f"Diagnostic logs directory '{target.parent}' cannot be a symbolic link.",
        )
        _validate_non_symlink_log_targets(target, backupCount)
        super().__init__(
            filename=str(target),
            mode=mode,
            maxBytes=int(maxBytes),
            backupCount=int(backupCount),
            encoding=encoding or "utf-8",
            delay=delay,
            errors=errors,
        )
        harden_private_file_permissions(self.baseFilename)

    def _open(self) -> io.TextIOWrapper:
        target = Path(self.baseFilename)
        ensure_private_directory(
            target.parent,
            symlink_error_cls=ValueError,
            symlink_message=f"Diagnostic logs directory '{target.parent}' cannot be a symbolic link.",
        )
        _validate_non_symlink_log_targets(target, self.backupCount)
        if sys.platform != "win32":
            flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(self.baseFilename, flags, POSIX_PRIVATE_FILE_MODE)
            try:
                stream = os.fdopen(
                    fd,
                    "a",
                    encoding=self.encoding or "utf-8",
                    errors=self.errors or "replace",
                )
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            harden_private_file_permissions(self.baseFilename)
            return stream
        stream = super()._open()
        harden_private_file_permissions(self.baseFilename)
        return stream

    def doRollover(self) -> None:
        target = Path(self.baseFilename)
        _validate_non_symlink_log_targets(target, self.backupCount)
        super().doRollover()
        harden_private_file_permissions(target)
        for idx in range(1, max(0, int(self.backupCount)) + 1):
            harden_private_file_permissions(f"{self.baseFilename}.{idx}")


def install_credential_redacting_filters() -> None:
    """Idempotently attaches `CredentialRedactingFilter` to app, Uvicorn, and HTTP client loggers."""
    prefixes = tuple(f"{n}." for n in _MANAGED_LOGGER_NAMES)
    extra = [k for k, v in list(logging.root.manager.loggerDict.items()) if isinstance(v, logging.Logger) and k.startswith(prefixes)]
    for name in (*_MANAGED_LOGGER_NAMES, *extra):
        lg = logging.getLogger(name)
        if not any(isinstance(flt, CredentialRedactingFilter) for flt in lg.filters):
            lg.addFilter(CredentialRedactingFilter())


def prune_broken_null_stream_handlers() -> None:
    """
    Removes plain `logging.StreamHandler` instances whose `.stream` is `None` (such as
    default `stdout`/`stderr` handlers under `PyInstaller --windowed`) so `.emit()` never
    attempts `None.write(...)`.
    """
    for name in ("", *_MANAGED_LOGGER_NAMES):
        lg = logging.getLogger(name) if name else logging.getLogger()
        kept = []
        for handler in list(lg.handlers):
            if (
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
                and not stream_is_writable(getattr(handler, "stream", None))
            ):
                continue
            kept.append(handler)
        if len(kept) != len(lg.handlers):
            lg.handlers = kept


def close_diagnostic_file_handlers() -> None:
    """Closes and detaches all `PrivateRotatingFileHandler` instances from managed loggers."""
    with _LOGGING_LOCK:
        seen_handlers = []
        for name in ("", *_MANAGED_LOGGER_NAMES):
            lg = logging.getLogger(name) if name else logging.getLogger()
            remaining = []
            for handler in list(lg.handlers):
                if isinstance(handler, PrivateRotatingFileHandler):
                    if handler not in seen_handlers:
                        seen_handlers.append(handler)
                else:
                    remaining.append(handler)
            if len(remaining) != len(lg.handlers):
                lg.handlers = remaining
        for handler in seen_handlers:
            try:
                handler.close()
            except OSError:
                pass


def configure_diagnostic_logging(
    data_dir: Optional[Union[str, Path]] = None,
    *,
    level: int = logging.INFO,
    strict: bool = True,
) -> Optional[Path]:
    """
    Configures (or retargets when `EBENEZER_DATA_DIR` changes) a single shared `0o600`
    `PrivateRotatingFileHandler` (`<data_dir>/logs/ebenezer.log`, `2 MiB × 3` backups)
    across `ebenezer` and `uvicorn` loggers, preserving `ebenezer` propagation for
    pytest `caplog` compatibility and pruning null streams in windowless mode.
    """
    with _LOGGING_LOCK:
        install_credential_redacting_filters()
        prune_broken_null_stream_handlers()
        try:
            log_path = resolve_diagnostic_log_path(data_dir=data_dir)
        except (OSError, RuntimeError, ValueError):
            if strict:
                raise
            return None

        target_resolved_str = os.path.abspath(str(log_path))
        reusable_handler: Optional[PrivateRotatingFileHandler] = None
        stale_handlers = []

        for name in ("ebenezer", "uvicorn", "uvicorn.error"):
            lg = logging.getLogger(name)
            kept = []
            for handler in list(lg.handlers):
                if isinstance(handler, PrivateRotatingFileHandler):
                    if (
                        os.path.abspath(handler.baseFilename) == target_resolved_str
                        and log_path.is_file()
                        and not log_path.is_symlink()
                    ):
                        reusable_handler = handler
                        if name in ("ebenezer", "uvicorn"):
                            kept.append(handler)
                    else:
                        if handler not in stale_handlers:
                            stale_handlers.append(handler)
                else:
                    kept.append(handler)
            lg.handlers = kept

        for stale in stale_handlers:
            try:
                stale.close()
            except OSError:
                pass

        if reusable_handler is None:
            reusable_handler = PrivateRotatingFileHandler(
                filename=log_path,
                maxBytes=DIAGNOSTIC_LOG_MAX_BYTES,
                backupCount=DIAGNOSTIC_LOG_BACKUP_COUNT,
            )
            reusable_handler.setFormatter(ZeroPiiLogFormatter())
            reusable_handler.addFilter(CredentialRedactingFilter())
        else:
            harden_private_file_permissions(log_path)

        for target_logger_name in ("ebenezer", "uvicorn"):
            t_logger = logging.getLogger(target_logger_name)
            if reusable_handler not in t_logger.handlers:
                t_logger.addHandler(reusable_handler)

        wc_logger = logging.getLogger("ebenezer")
        if wc_logger.level == logging.NOTSET:
            wc_logger.setLevel(level)

        return log_path


def build_uvicorn_log_config(
    data_dir: Optional[Union[str, Path]] = None,
    *,
    log_level: str = "INFO",
) -> Dict[str, Any]:
    """
    Builds a `logging.config.dictConfig` mapping compatible with `uvicorn.Config(log_config=...)`
    that boots cleanly when `sys.stdout` and `sys.stderr` are `None` (`PyInstaller --windowed`),
    sets explicit boolean `use_colors` flags so Uvicorn never calls `None.isatty()`, and routes
    diagnostics to `<data_dir>/logs/ebenezer.log` (`0o600`, `2 MiB × 3` backups).
    """
    log_path = resolve_diagnostic_log_path(data_dir=data_dir)
    norm_level = str(log_level or "INFO").strip().upper() or "INFO"
    stderr_writable = stream_is_writable(sys.stderr)
    stdout_writable = stream_is_writable(sys.stdout)

    default_handler: Dict[str, Any] = (
        {
            "formatter": "default",
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stderr",
            "filters": ["redact_credentials"],
        }
        if stderr_writable
        else {"class": "logging.NullHandler"}
    )
    access_handler: Dict[str, Any] = (
        {
            "formatter": "access",
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stdout",
            "filters": ["redact_credentials"],
        }
        if stdout_writable
        else {"class": "logging.NullHandler"}
    )

    return {
        "version": 1,
        "disable_existing_loggers": False,
        "filters": {
            "redact_credentials": {
                "()": "ebenezer.logging_setup.CredentialRedactingFilter",
            },
        },
        "formatters": {
            "default": {
                "()": "ebenezer.logging_setup.UtcUvicornDefaultFormatter",
                "fmt": "%(asctime)s %(levelprefix)s %(message)s",
                "datefmt": DIAGNOSTIC_LOG_DATEFMT,
                "use_colors": stream_supports_ansi(sys.stderr),
            },
            "access": {
                "()": "ebenezer.logging_setup.UtcUvicornAccessFormatter",
                "fmt": '%(asctime)s %(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
                "datefmt": DIAGNOSTIC_LOG_DATEFMT,
                "use_colors": stream_supports_ansi(sys.stdout),
            },
            "diagnostic": {
                "()": "ebenezer.logging_setup.ZeroPiiLogFormatter",
                "fmt": DIAGNOSTIC_LOG_FORMAT,
                "datefmt": DIAGNOSTIC_LOG_DATEFMT,
            },
        },
        "handlers": {
            "default": default_handler,
            "access": access_handler,
            "diagnostic_file": {
                "()": "ebenezer.logging_setup.PrivateRotatingFileHandler",
                "filename": str(log_path),
                "maxBytes": DIAGNOSTIC_LOG_MAX_BYTES,
                "backupCount": DIAGNOSTIC_LOG_BACKUP_COUNT,
                "formatter": "diagnostic",
                "filters": ["redact_credentials"],
            },
        },
        "loggers": {
            "uvicorn": {
                "handlers": ["default", "diagnostic_file"],
                "level": norm_level,
                "propagate": False,
            },
            "uvicorn.error": {
                "level": norm_level,
            },
            "uvicorn.access": {
                "handlers": ["access"],
                "level": norm_level,
                "propagate": False,
            },
            "ebenezer": {
                "handlers": ["diagnostic_file"],
                "level": norm_level,
                "propagate": True,
            },
        },
    }
