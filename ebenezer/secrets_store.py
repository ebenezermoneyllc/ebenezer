"""
Cross-platform local credential store (`<data_dir>/secrets.json`) and canonical
POSIX `0o700` / `0o600` local storage permission helpers for Ebenezer Money.

Stores optional read-only SimpleFIN Bridge Access URLs outside `ebenezer.db`,
`GET /api/dashboard`, `dashboard_snapshot.json`, and `ebenezer_backup_v1` JSON
exports, keyed by household datafile slug:
- macOS / Linux / Docker: atomic temp-file write + `os.replace` with `0o600`
  owner-only POSIX permissions and `0o700` private directory permissions.
- Windows (`sys.platform == "win32"`): Win32 DPAPI (`CryptProtectData` /
  `CryptUnprotectData` with `CRYPTPROTECT_UI_FORBIDDEN = 0x1`) via stdlib
  `ctypes.windll.crypt32` and `ctypes.windll.kernel32.LocalFree`.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import sys
import tempfile
import threading
from typing import Any, Dict, Optional, Tuple, Union
from urllib.parse import urlsplit

from ebenezer.config import (
    POSIX_PRIVATE_DIR_MODE,
    POSIX_PRIVATE_FILE_MODE,
    get_default_data_dir,
)

logger = logging.getLogger(__name__)

CRYPTPROTECT_UI_FORBIDDEN = 0x1
SECRETS_FILENAME = "secrets.json"
DEFAULT_SECRET_SLUG = "my_household"
SLUG_VALID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SECRETS_LOCK = threading.RLock()

_URL_CRED_RE = re.compile(r"(https?://)([^/\s?#@]+)@", re.IGNORECASE)
_CLAIM_PATH_TOKEN_RE = re.compile(r"(/claim/)([^\s'\"<>?#]+)", re.IGNORECASE)
_QUERY_SECRET_PARAM_RE = re.compile(
    r"([?&](?:api_key|apikey|access_token|token|passcode|password)=)([^&\s'\"<>#]+)",
    re.IGNORECASE,
)
_AUTH_HEADER_SECRET_RE = re.compile(
    r"(\bAuthorization\s*:\s*(?:Bearer|Basic)\s+)([^\s'\"<>,;]+)",
    re.IGNORECASE,
)
_SECRET_KV_RE = re.compile(
    r"(\b(?:eb_access_session|passcode|signing_secret|signing_secret_hex)=)([^\s'\"<>;,&]+)",
    re.IGNORECASE,
)
_SECRET_JSON_RE = re.compile(
    r"([\"'](?:passcode|signing_secret|signing_secret_hex)[\"']\s*:\s*[\"'])([^\"']+)([\"'])",
    re.IGNORECASE,
)

PASSCODE_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
PASSCODE_GROUP_COUNT = 3
PASSCODE_GROUP_LEN = 4
PASSCODE_MIN_ALNUM_LEN = PASSCODE_GROUP_COUNT * PASSCODE_GROUP_LEN
MIN_CUSTOM_PASSCODE_LENGTH = 8
MAX_CUSTOM_PASSCODE_LENGTH = 128
SIGNING_SECRET_HEX_LEN = 64


def scrub_url_credentials(text: str) -> str:
    """
    Replaces embedded `https://user:pass@host` or `https://token@host` authority credentials,
    SimpleFIN `/claim/<token>` paths, secret query parameters (`api_key=`, `token=`, etc.),
    `Authorization: Bearer/Basic` tokens, and `eb_access_session` / passcode / signing-secret
    fields in diagnostic log and error strings.
    """

    def _mask_authority(match: re.Match[str]) -> str:
        scheme = match.group(1)
        userinfo = match.group(2)
        return f"{scheme}***:***@" if ":" in userinfo else f"{scheme}***@"

    clean = _URL_CRED_RE.sub(_mask_authority, str(text or ""))
    clean = _CLAIM_PATH_TOKEN_RE.sub(r"\1***", clean)
    clean = _QUERY_SECRET_PARAM_RE.sub(r"\1***", clean)
    clean = _AUTH_HEADER_SECRET_RE.sub(r"\1***", clean)
    clean = _SECRET_KV_RE.sub(r"\1***", clean)
    clean = _SECRET_JSON_RE.sub(r"\1***\3", clean)
    return clean


def _paths_match(a: Path, b: Path) -> bool:
    if a == b:
        return True
    if a.is_symlink() or b.is_symlink():
        return False
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def ensure_private_directory(
    dir_path: Union[str, Path],
    *,
    symlink_error_cls: type[Exception] = ValueError,
    symlink_message: Optional[str] = None,
) -> Path:
    """
    Ensures `dir_path` exists as a non-symlink directory and enforces `0o700`
    owner-only permissions on POSIX platforms.
    """
    p = Path(dir_path)
    err_msg = symlink_message or f"Directory '{p}' cannot be a symbolic link."
    if p.is_symlink():
        raise symlink_error_cls(err_msg)
    p.mkdir(mode=POSIX_PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    if p.is_symlink():
        raise symlink_error_cls(err_msg)
    if sys.platform != "win32":
        st = p.lstat()
        if (st.st_mode & 0o777) != POSIX_PRIVATE_DIR_MODE:
            try:
                os.chmod(str(p), POSIX_PRIVATE_DIR_MODE)
            except PermissionError:
                if not (hasattr(os, "geteuid") and st.st_uid != os.geteuid()):
                    raise
    return p


def ensure_parent_directory_for_private_file(file_path: Union[str, Path]) -> Path:
    """
    Ensures the parent directory of `file_path` exists, enforcing `0o700` when creating a new
    directory or targeting Ebenezer Money's `<data_dir>` / `<data_dir>/files` while leaving
    permissions untouched on pre-existing external user folders (such as `gdrive_sync_path`).
    """
    parent = Path(file_path).parent
    default_dir = get_default_data_dir()
    default_files_dir = default_dir / "files"
    if default_dir.is_symlink():
        same_sym_root = parent == default_dir or parent == default_files_dir
        if not same_sym_root:
            try:
                canon_sym = default_dir.parent.resolve() / default_dir.name
                if parent.is_symlink():
                    same_sym_root = (parent.parent.resolve() / parent.name) == canon_sym
                elif parent.name == "files" and parent.parent.is_symlink():
                    same_sym_root = (
                        parent.parent.parent.resolve() / parent.parent.name
                    ) == canon_sym
            except OSError:
                same_sym_root = False
        if same_sym_root:
            raise ValueError(f"Directory '{default_dir}' cannot be a symbolic link.")
    parent_is_new = not parent.exists() and not parent.is_symlink()
    is_default_dir = _paths_match(parent, default_dir)
    is_default_files_dir = _paths_match(parent, default_files_dir)
    if parent_is_new or is_default_dir or is_default_files_dir:
        if is_default_files_dir:
            ensure_private_directory(default_dir)
        ensure_private_directory(parent)
    else:
        parent.mkdir(parents=True, exist_ok=True)
    return parent


def harden_private_file_permissions(file_path: Union[str, Path]) -> None:
    """
    Enforces `0o600` owner-only permissions on a regular file on POSIX platforms,
    never traversing symbolic links and ignoring missing or transient sidecar files.
    """
    if sys.platform == "win32":
        return
    raw = str(file_path)
    if not raw or raw == ":memory:" or raw.startswith("file:"):
        return
    p = Path(file_path)
    try:
        st = p.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return
    if (st.st_mode & 0o777) != POSIX_PRIVATE_FILE_MODE:
        try:
            os.chmod(str(p), POSIX_PRIVATE_FILE_MODE)
        except FileNotFoundError:
            return
        except PermissionError:
            if not (hasattr(os, "geteuid") and st.st_uid != os.geteuid()):
                raise


def harden_sqlite_file_permissions(db_path: Union[str, Path]) -> None:
    """Enforces `0o600` owner-only POSIX permissions on `db_path` and any `-wal`, `-shm`, or `-journal` sidecars."""
    harden_private_file_permissions(db_path)
    for suffix in ("-wal", "-shm", "-journal"):
        harden_private_file_permissions(f"{db_path}{suffix}")


def atomic_write_private_bytes(
    target_path: Union[str, Path],
    data: bytes,
    *,
    symlink_error_cls: type[Exception] = ValueError,
    symlink_message: Optional[str] = None,
) -> Path:
    """
    Atomically writes `data` to `target_path` via a `0o600` sibling `mkstemp` file,
    `os.fsync`, and `os.replace`, refusing symbolic-link targets.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("atomic_write_private_bytes requires bytes input.")
    target = Path(target_path)
    err_msg = symlink_message or f"Refusing to overwrite symlinked file '{target}'."
    if target.is_symlink():
        raise symlink_error_cls(err_msg)
    parent = ensure_parent_directory_for_private_file(target)
    if target.is_symlink():
        raise symlink_error_cls(err_msg)

    raw_bytes = bytes(data)
    tmp_fd: Optional[int] = None
    tmp_name: Optional[str] = None
    try:
        fd, tmp_path_str = tempfile.mkstemp(
            prefix=f".{target.stem}_",
            suffix=".tmp",
            dir=str(parent),
        )
        tmp_fd = fd
        tmp_name = tmp_path_str
        harden_private_file_permissions(tmp_path_str)
        view = memoryview(raw_bytes)
        written_total = 0
        while written_total < len(view):
            written_total += os.write(fd, view[written_total:])
        os.fsync(fd)
        os.close(fd)
        tmp_fd = None
        if target.is_symlink():
            raise symlink_error_cls(err_msg)
        os.replace(tmp_path_str, str(target))
        tmp_name = None
        harden_private_file_permissions(target)
    finally:
        if tmp_fd is not None:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if tmp_name is not None and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return target


def atomic_write_private_text(
    target_path: Union[str, Path],
    text: str,
    *,
    encoding: str = "utf-8",
    symlink_error_cls: type[Exception] = ValueError,
    symlink_message: Optional[str] = None,
) -> Path:
    """Atomically writes `text` (encoded as `encoding`) to `target_path` with `0o600` POSIX permissions."""
    if not isinstance(text, str):
        raise TypeError("atomic_write_private_text requires str input.")
    return atomic_write_private_bytes(
        target_path,
        text.encode(encoding),
        symlink_error_cls=symlink_error_cls,
        symlink_message=symlink_message,
    )


class _UnreadableSecretsPayloadError(ValueError):
    """Raised when secrets.json exists (not symlinked) but cannot be parsed or decrypted."""


class DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_uint32),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def use_windows_dpapi() -> bool:
    """Return True when running on native Windows (`win32`)."""
    return sys.platform == "win32"


def _configure_win32_dpapi_prototypes(crypt32: Any, kernel32: Any) -> None:
    """
    Configure explicit 64-bit-safe `argtypes` and `restype` declarations on Win32
    `CryptProtectData`, `CryptUnprotectData`, and `LocalFree` handles so 64-bit
    `HLOCAL` / `DATA_BLOB*` pointers above `0xFFFFFFFF` are never truncated to 32-bit `c_int`.
    """
    protect_fn = getattr(crypt32, "CryptProtectData", None)
    if protect_fn is not None:
        try:
            protect_fn.argtypes = [
                ctypes.POINTER(DATA_BLOB),
                ctypes.c_wchar_p,
                ctypes.POINTER(DATA_BLOB),
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(DATA_BLOB),
            ]
            protect_fn.restype = ctypes.c_int
        except (AttributeError, TypeError):
            pass

    unprotect_fn = getattr(crypt32, "CryptUnprotectData", None)
    if unprotect_fn is not None:
        try:
            unprotect_fn.argtypes = [
                ctypes.POINTER(DATA_BLOB),
                ctypes.c_void_p,
                ctypes.POINTER(DATA_BLOB),
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(DATA_BLOB),
            ]
            unprotect_fn.restype = ctypes.c_int
        except (AttributeError, TypeError):
            pass

    local_free_fn = getattr(kernel32, "LocalFree", None)
    if local_free_fn is not None:
        try:
            local_free_fn.argtypes = [ctypes.c_void_p]
            local_free_fn.restype = ctypes.c_void_p
        except (AttributeError, TypeError):
            pass


def dpapi_protect_bytes(
    plaintext: bytes,
    *,
    crypt32: Any = None,
    kernel32: Any = None,
) -> bytes:
    """
    Encrypt `plaintext` using Win32 `CryptProtectData` (`CRYPTPROTECT_UI_FORBIDDEN`).
    Accepts injectable `crypt32` and `kernel32` handles for deterministic POSIX unit tests.
    """
    if not isinstance(plaintext, (bytes, bytearray)):
        raise TypeError("dpapi_protect_bytes requires bytes input.")
    raw = bytes(plaintext)
    if crypt32 is None or kernel32 is None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            raise RuntimeError("Win32 ctypes.windll is unavailable on this platform.")
        crypt32 = crypt32 or windll.crypt32
        kernel32 = kernel32 or windll.kernel32
    _configure_win32_dpapi_prototypes(crypt32, kernel32)

    in_buf = ctypes.create_string_buffer(raw, len(raw)) if len(raw) > 0 else ctypes.create_string_buffer(1)
    in_blob = DATA_BLOB(
        len(raw),
        ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_char)) if len(raw) > 0 else ctypes.POINTER(ctypes.c_char)(),
    )
    out_blob = DATA_BLOB(0, ctypes.POINTER(ctypes.c_char)())

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise RuntimeError("Win32 CryptProtectData failed to encrypt SimpleFIN credentials.")

    try:
        if int(out_blob.cbData) == 0 or not bool(out_blob.pbData):
            return b""
        return ctypes.string_at(out_blob.pbData, int(out_blob.cbData))
    finally:
        if bool(out_blob.pbData):
            ptr_arg = (
                ctypes.cast(out_blob.pbData, ctypes.c_void_p)
                if isinstance(out_blob.pbData, ctypes._Pointer)
                else out_blob.pbData
            )
            kernel32.LocalFree(ptr_arg)


def dpapi_unprotect_bytes(
    ciphertext: bytes,
    *,
    crypt32: Any = None,
    kernel32: Any = None,
) -> bytes:
    """
    Decrypt `ciphertext` using Win32 `CryptUnprotectData` (`CRYPTPROTECT_UI_FORBIDDEN`).
    Accepts injectable `crypt32` and `kernel32` handles for deterministic POSIX unit tests.
    """
    if not isinstance(ciphertext, (bytes, bytearray)):
        raise TypeError("dpapi_unprotect_bytes requires bytes input.")
    raw = bytes(ciphertext)
    if crypt32 is None or kernel32 is None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            raise RuntimeError("Win32 ctypes.windll is unavailable on this platform.")
        crypt32 = crypt32 or windll.crypt32
        kernel32 = kernel32 or windll.kernel32
    _configure_win32_dpapi_prototypes(crypt32, kernel32)

    in_buf = ctypes.create_string_buffer(raw, len(raw)) if len(raw) > 0 else ctypes.create_string_buffer(1)
    in_blob = DATA_BLOB(
        len(raw),
        ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_char)) if len(raw) > 0 else ctypes.POINTER(ctypes.c_char)(),
    )
    out_blob = DATA_BLOB(0, ctypes.POINTER(ctypes.c_char)())

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise RuntimeError("Win32 CryptUnprotectData failed to decrypt SimpleFIN credentials.")

    try:
        if int(out_blob.cbData) == 0 or not bool(out_blob.pbData):
            return b""
        return ctypes.string_at(out_blob.pbData, int(out_blob.cbData))
    finally:
        if bool(out_blob.pbData):
            ptr_arg = (
                ctypes.cast(out_blob.pbData, ctypes.c_void_p)
                if isinstance(out_blob.pbData, ctypes._Pointer)
                else out_blob.pbData
            )
            kernel32.LocalFree(ptr_arg)


def _is_public_ip(ip_obj: Union[ipaddress.IPv4Address, ipaddress.IPv6Address]) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None and not _is_public_ip(ip_obj.ipv4_mapped):
            return False
        if ip_obj.sixtofour is not None and not _is_public_ip(ip_obj.sixtofour):
            return False
        if ip_obj.teredo is not None:
            for teredo_ip in ip_obj.teredo:
                if not _is_public_ip(teredo_ip):
                    return False
    return bool(
        ip_obj.is_global
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_unspecified
        and not ip_obj.is_reserved
    )


def _parse_ip_literal(host: str) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def validate_simplefin_https_url(url: str, *, resolve_dns: bool = False) -> str:
    """
    Validates that `url` is a strict `https://` SimpleFIN endpoint targeting a public host
    (permitting embedded `user:pass@` or `token@` userinfo, optional valid port, and optional
    DNS resolution check via `resolve_dns=True`). Raises `ValueError` on invalid or SSRF targets.
    """
    if not isinstance(url, str):
        raise ValueError("SimpleFIN URL must be a string.")
    clean = url.strip()
    if not clean:
        raise ValueError("SimpleFIN URL cannot be empty.")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in clean):
        raise ValueError("SimpleFIN URL cannot contain whitespace or control characters.")
    try:
        parsed = urlsplit(clean)
    except ValueError as exc:
        raise ValueError(f"Invalid SimpleFIN URL: {exc}") from exc

    if (parsed.scheme or "").lower() != "https":
        raise ValueError("SimpleFIN URL must use https://.")
    if not parsed.netloc or "\\" in parsed.netloc:
        raise ValueError("SimpleFIN URL must include a valid hostname.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in SimpleFIN URL: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Invalid port in SimpleFIN URL: {port}.")

    raw_host = parsed.hostname
    if not raw_host:
        raise ValueError("SimpleFIN URL must include a valid hostname.")
    host = raw_host.strip().rstrip(".").lower()
    if not host or "%" in host:
        raise ValueError("SimpleFIN URL must include a valid public hostname.")
    if (
        host == "localhost"
        or host.endswith(".localhost")
        or host == "local"
        or host.endswith(".local")
        or host == "internal"
        or host.endswith(".internal")
        or host.endswith(".localdomain")
        or host.endswith(".home.arpa")
    ):
        raise ValueError(f"Refusing non-public SimpleFIN hostname '{host}'.")

    literal_ip = _parse_ip_literal(host)
    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise ValueError(f"Refusing non-public SimpleFIN IP address '{literal_ip}'.")
    else:
        if "." not in host:
            raise ValueError(f"Refusing non-public SimpleFIN hostname '{host}'.")
        if resolve_dns:
            target_port = port if port is not None else 443
            try:
                addr_infos = socket.getaddrinfo(host, target_port, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise ValueError(f"Failed to resolve SimpleFIN host '{host}': {exc}") from exc
            if not addr_infos:
                raise ValueError(f"Could not resolve SimpleFIN host '{host}'.")
            for _, _, _, _, sockaddr in addr_infos:
                ip_raw = str(sockaddr[0]).split("%", 1)[0]
                try:
                    resolved_ip = ipaddress.ip_address(ip_raw)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid resolved IP '{ip_raw}' for SimpleFIN host '{host}'."
                    ) from exc
                if not _is_public_ip(resolved_ip):
                    raise ValueError(
                        f"Refusing SimpleFIN host '{host}' resolving to non-public IP '{resolved_ip}'."
                    )
    return clean


def _resolve_base_data_dir(data_dir: Optional[Union[str, Path]] = None) -> Path:
    base = Path(data_dir) if data_dir is not None else get_default_data_dir()
    return ensure_private_directory(
        base,
        symlink_error_cls=RuntimeError,
        symlink_message="Refusing to store secrets inside a symlinked data directory.",
    )


def _validate_slug(slug: str) -> str:
    clean = str(slug or "").strip().lower()
    if not SLUG_VALID_RE.match(clean):
        raise ValueError(f"Invalid datafile slug for secrets_store: {slug!r}")
    return clean


def _resolve_active_db_path_readonly(
    data_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Read-only lookup of the active datafile SQLite path without initializing or mutating disk,
    keeping `secrets_store` decoupled from `datafile_manager` and `database`.
    """
    base_dir = Path(data_dir) if data_dir is not None else get_default_data_dir()
    if base_dir.exists() and base_dir.is_symlink():
        raise ValueError("Data directory cannot be a symbolic link.")
    env_db_raw = os.environ.get("EBENEZER_DB_PATH", "").strip()
    multi_enabled = os.environ.get("EBENEZER_MULTI_FILE_ENABLED", "").strip() == "1"
    meta_path = base_dir / "active_datafile.json"
    if meta_path.is_symlink():
        raise ValueError("Active datafile metadata file cannot be a symbolic link.")
    if data_dir is None and env_db_raw and not multi_enabled and not meta_path.exists():
        return Path(env_db_raw)
    if meta_path.exists():
        try:
            parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt or unreadable active_datafile.json: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("active_datafile.json root must be a JSON object.")
        active_slug = str(parsed.get("active_slug") or "").strip().lower()
        if not SLUG_VALID_RE.match(active_slug):
            raise ValueError(f"Invalid active_slug '{active_slug}' in active_datafile.json.")
        return base_dir / "files" / f"{active_slug}.db"
    return base_dir / "files" / f"{DEFAULT_SECRET_SLUG}.db"


def resolve_datafile_slug_for_db_path(
    db_path: Optional[Union[str, Path]] = None,
    data_dir: Optional[Union[str, Path]] = None,
) -> str:
    """
    Resolve the canonical credential-store slug for `db_path`:
    - `<data_dir>/files/<slug>.db` -> `<slug>`
    - Active `EBENEZER_DB_PATH` (or `db_path=None` under `EBENEZER_DB_PATH`) -> `my_household`
    - Standalone explicit SQLite file path -> deterministic `db_<sha256[:16]>` slug so separate
      test databases in the same directory never collide.
    """
    env_db_raw = os.environ.get("EBENEZER_DB_PATH", "").strip()
    if db_path is None:
        actual_db = _resolve_active_db_path_readonly(data_dir=data_dir)
    else:
        actual_db = Path(db_path)

    if actual_db.parent.name == "files" and actual_db.suffix.lower() == ".db":
        stem = actual_db.stem.strip().lower()
        if SLUG_VALID_RE.match(stem):
            return stem

    resolved_actual = actual_db.resolve()
    if env_db_raw:
        if Path(env_db_raw).resolve() == resolved_actual:
            return DEFAULT_SECRET_SLUG

    digest = hashlib.sha256(str(resolved_actual).encode("utf-8")).hexdigest()[:16]
    return f"db_{digest}"


def normalize_access_passcode_input(raw_passcode: str) -> str:
    """
    Normalizes a user-submitted or stored local access passcode by stripping whitespace
    and grouping separators (`-`, `–`, `—`, `_`) and uppercasing ASCII characters.
    """
    if not isinstance(raw_passcode, str):
        return ""
    cleaned = re.sub(r"[\s\-–—_]+", "", raw_passcode).upper()
    return cleaned


def generate_formatted_access_passcode() -> str:
    """
    Generates a high-entropy 12-character unambiguous alphanumeric passcode formatted
    in 3 groups of 4 (`XXXX-XXXX-XXXX`, 60 bits of entropy over `PASSCODE_ALPHABET`).
    """
    groups = [
        "".join(secrets.choice(PASSCODE_ALPHABET) for _ in range(PASSCODE_GROUP_LEN))
        for _ in range(PASSCODE_GROUP_COUNT)
    ]
    return "-".join(groups)


def validate_custom_access_passcode(raw_passcode: str) -> str:
    """
    Validates a user-chosen local access passcode (`8..128` printable characters after
    trimming outer whitespace), rejecting control characters.
    """
    if not isinstance(raw_passcode, str):
        raise ValueError("Passcode must be a string.")
    clean = raw_passcode.strip()
    if len(clean) < MIN_CUSTOM_PASSCODE_LENGTH:
        raise ValueError(
            f"Passcode must be at least {MIN_CUSTOM_PASSCODE_LENGTH} characters."
        )
    if len(clean) > MAX_CUSTOM_PASSCODE_LENGTH:
        raise ValueError(
            f"Passcode must be {MAX_CUSTOM_PASSCODE_LENGTH} characters or fewer."
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in clean):
        raise ValueError("Passcode cannot contain control characters.")
    return clean


def _validate_stored_network_auth(raw_obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw_obj, dict):
        return None
    raw_secret_hex = str(raw_obj.get("signing_secret_hex") or "").strip().lower()
    if len(raw_secret_hex) != SIGNING_SECRET_HEX_LEN:
        return None
    try:
        secret_bytes = bytes.fromhex(raw_secret_hex)
    except ValueError:
        return None
    if len(secret_bytes) != 32:
        return None

    is_custom = bool(raw_obj.get("is_custom", False))
    if is_custom:
        raw_pass_val = raw_obj.get("passcode")
        if not isinstance(raw_pass_val, str):
            return None
        try:
            clean_passcode = validate_custom_access_passcode(raw_pass_val)
        except ValueError:
            return None
    else:
        clean_passcode = str(raw_obj.get("passcode") or "").strip().upper()
        norm_passcode = normalize_access_passcode_input(clean_passcode)
        if (
            len(norm_passcode) < PASSCODE_MIN_ALNUM_LEN
            or not norm_passcode.isascii()
            or not norm_passcode.isalnum()
        ):
            return None

    return {
        "passcode": clean_passcode,
        "signing_secret_hex": raw_secret_hex,
        "is_custom": is_custom,
    }


def _read_secrets_doc_unlocked(
    base_dir: Path,
) -> Tuple[Dict[str, str], Optional[Dict[str, Any]]]:
    secrets_path = base_dir / SECRETS_FILENAME
    if secrets_path.is_symlink():
        raise RuntimeError("Refusing to read symlinked secrets.json file.")
    if not secrets_path.exists():
        return {}, None
    harden_private_file_permissions(secrets_path)

    try:
        raw_text = secrets_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise _UnreadableSecretsPayloadError("Corrupt secrets.json encoding.") from exc
    if not raw_text.strip():
        return {}, None
    try:
        outer = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise _UnreadableSecretsPayloadError("Corrupt secrets.json payload.") from exc
    if not isinstance(outer, dict):
        raise _UnreadableSecretsPayloadError("Invalid secrets.json root object.")

    fmt = str(outer.get("format") or "posix_0600_v1").strip()
    if fmt == "win32_dpapi_v1":
        b64_val = outer.get("payload_b64")
        if not isinstance(b64_val, str) or not b64_val.strip():
            raise _UnreadableSecretsPayloadError("Missing payload_b64 in win32_dpapi_v1 secrets.json.")
        try:
            raw_cipher = base64.b64decode(b64_val.strip().encode("ascii"), validate=True)
            decrypted = dpapi_unprotect_bytes(raw_cipher)
            inner = json.loads(decrypted.decode("utf-8"))
        except (ValueError, UnicodeError, RuntimeError, json.JSONDecodeError) as exc:  # binascii.Error is a ValueError
            raise _UnreadableSecretsPayloadError(
                f"Cannot decrypt win32_dpapi_v1 secrets.json payload: {exc}"
            ) from exc
        if not isinstance(inner, dict):
            raise _UnreadableSecretsPayloadError("Invalid decrypted secrets.json payload.")
        raw_map = inner.get("simplefin", {})
        raw_network_auth = inner.get("network_auth")
    elif fmt == "posix_0600_v1":
        raw_map = outer.get("simplefin", {})
        raw_network_auth = outer.get("network_auth")
    else:
        raise _UnreadableSecretsPayloadError(f"Unsupported secrets.json format '{fmt}'.")

    if not isinstance(raw_map, dict):
        raise _UnreadableSecretsPayloadError("Invalid simplefin map in secrets.json.")

    out: Dict[str, str] = {}
    for k, v in raw_map.items():
        ks = str(k or "").strip().lower()
        vs = str(v or "").strip()
        if SLUG_VALID_RE.match(ks) and vs:
            out[ks] = vs
    return out, _validate_stored_network_auth(raw_network_auth)


def _read_secrets_map_unlocked(base_dir: Path) -> Dict[str, str]:
    smap, _ = _read_secrets_doc_unlocked(base_dir)
    return smap


def _write_secrets_doc_unlocked(
    base_dir: Path,
    simplefin_map: Dict[str, str],
    network_auth: Optional[Dict[str, Any]] = None,
) -> None:
    secrets_path = base_dir / SECRETS_FILENAME
    if secrets_path.is_symlink():
        raise RuntimeError("Refusing to overwrite symlinked secrets.json file.")

    clean_map = {
        _validate_slug(k): str(v).strip()
        for k, v in sorted(simplefin_map.items())
        if str(v or "").strip()
    }
    valid_net_auth = _validate_stored_network_auth(network_auth)
    inner_payload: Dict[str, Any] = {"simplefin": clean_map}
    if valid_net_auth is not None:
        inner_payload["network_auth"] = valid_net_auth

    if use_windows_dpapi():
        inner_bytes = json.dumps(inner_payload, sort_keys=True).encode("utf-8")
        enc_bytes = dpapi_protect_bytes(inner_bytes)
        outer_doc: Dict[str, Any] = {
            "version": 1,
            "format": "win32_dpapi_v1",
            "payload_b64": base64.b64encode(enc_bytes).decode("ascii"),
        }
    else:
        outer_doc = {
            "version": 1,
            "format": "posix_0600_v1",
            **inner_payload,
        }

    encoded = (json.dumps(outer_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    ensure_private_directory(
        base_dir,
        symlink_error_cls=RuntimeError,
        symlink_message="Refusing to store secrets inside a symlinked data directory.",
    )
    atomic_write_private_bytes(
        secrets_path,
        encoded,
        symlink_error_cls=RuntimeError,
        symlink_message="Refusing to overwrite symlinked secrets.json file.",
    )


def get_simplefin_access_url(
    slug: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> str:
    """Return the saved SimpleFIN Access URL for `slug`, or `""` if not configured."""
    clean_slug = _validate_slug(slug)
    with SECRETS_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        smap = _read_secrets_map_unlocked(base_dir)
        return smap.get(clean_slug, "")


def has_simplefin_access_url(
    slug: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> bool:
    """Return True if a non-empty SimpleFIN Access URL is stored for `slug`."""
    try:
        return bool(get_simplefin_access_url(slug, data_dir=data_dir))
    except _UnreadableSecretsPayloadError as exc:
        logger.warning(
            "SimpleFIN secrets store for slug '%s' is corrupt or undecryptable (%s); treating credentials as unset.",
            slug,
            exc,
        )
        return False


def set_simplefin_access_url(
    slug: str,
    url: Optional[str],
    data_dir: Optional[Union[str, Path]] = None,
) -> None:
    """Persist `url` for `slug` inside `<data_dir>/secrets.json`."""
    clean_slug = _validate_slug(slug)
    if url is None:
        clear_simplefin_access_url(clean_slug, data_dir=data_dir)
        return
    if not isinstance(url, str):
        raise ValueError("SimpleFIN Access URL must be a string.")
    clean_url = url.strip()
    if not clean_url:
        clear_simplefin_access_url(clean_slug, data_dir=data_dir)
        return
    clean_url = validate_simplefin_https_url(clean_url, resolve_dns=False)

    with SECRETS_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        try:
            smap, net_auth = _read_secrets_doc_unlocked(base_dir)
        except _UnreadableSecretsPayloadError as exc:
            logger.warning(
                "Resetting corrupt or undecryptable SimpleFIN secrets store before writing slug '%s': %s",
                clean_slug,
                exc,
            )
            smap = {}
            net_auth = None
        smap[clean_slug] = clean_url
        _write_secrets_doc_unlocked(base_dir, smap, net_auth)


def clear_simplefin_access_url(
    slug: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> bool:
    """Remove any stored SimpleFIN Access URL for `slug`. Returns True if removed."""
    clean_slug = _validate_slug(slug)
    with SECRETS_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        secrets_path = base_dir / SECRETS_FILENAME
        if secrets_path.is_symlink():
            raise RuntimeError("Refusing to clear symlinked secrets.json file.")
        if not secrets_path.exists():
            return False
        try:
            smap, net_auth = _read_secrets_doc_unlocked(base_dir)
        except _UnreadableSecretsPayloadError as exc:
            logger.warning(
                "Resetting corrupt or undecryptable SimpleFIN secrets store '%s': %s",
                secrets_path,
                exc,
            )
            _write_secrets_doc_unlocked(base_dir, {}, None)
            return True
        if clean_slug not in smap:
            return False
        del smap[clean_slug]
        _write_secrets_doc_unlocked(base_dir, smap, net_auth)
        return True


def get_network_access_credentials_record(
    data_dir: Optional[Union[str, Path]] = None,
) -> Tuple[str, bytes, bool]:
    """
    Returns `(passcode, signing_secret_bytes, is_custom)` from `<data_dir>/secrets.json`,
    auto-generating high-entropy credentials (`0o600` POSIX / Win32 DPAPI) if not yet initialized.
    """
    with SECRETS_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        try:
            smap, net_auth = _read_secrets_doc_unlocked(base_dir)
        except _UnreadableSecretsPayloadError as exc:
            logger.warning(
                "Resetting corrupt or undecryptable secrets.json before initializing network access credentials: %s",
                exc,
            )
            smap = {}
            net_auth = None

        if net_auth is not None:
            return (
                str(net_auth["passcode"]),
                bytes.fromhex(str(net_auth["signing_secret_hex"])),
                bool(net_auth.get("is_custom", False)),
            )

        new_auth: Dict[str, Any] = {
            "passcode": generate_formatted_access_passcode(),
            "signing_secret_hex": secrets.token_hex(32),
            "is_custom": False,
        }
        _write_secrets_doc_unlocked(base_dir, smap, new_auth)
        return (
            str(new_auth["passcode"]),
            bytes.fromhex(str(new_auth["signing_secret_hex"])),
            False,
        )


def set_custom_network_access_passcode(
    raw_passcode: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> Tuple[str, bytes]:
    """
    Persists a user-chosen access passcode (`8..128` printable characters) and rotates the
    256-bit HMAC signing secret in `<data_dir>/secrets.json` (preserving SimpleFIN credentials),
    immediately invalidating previously issued non-loopback session cookies.
    """
    clean_passcode = validate_custom_access_passcode(raw_passcode)
    with SECRETS_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        try:
            smap, _ = _read_secrets_doc_unlocked(base_dir)
        except _UnreadableSecretsPayloadError as exc:
            logger.warning(
                "Resetting corrupt or undecryptable secrets.json before saving custom network access passcode: %s",
                exc,
            )
            smap = {}

        new_auth: Dict[str, Any] = {
            "passcode": clean_passcode,
            "signing_secret_hex": secrets.token_hex(32),
            "is_custom": True,
        }
        _write_secrets_doc_unlocked(base_dir, smap, new_auth)
        return clean_passcode, bytes.fromhex(str(new_auth["signing_secret_hex"]))


def regenerate_network_access_passcode(
    data_dir: Optional[Union[str, Path]] = None,
) -> Tuple[str, bytes]:
    """
    Rotates both the local access passcode (`XXXX-XXXX-XXXX`) and 256-bit HMAC signing secret
    in `<data_dir>/secrets.json` (preserving SimpleFIN credentials), immediately invalidating
    all previously issued non-loopback session cookies.
    """
    with SECRETS_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        try:
            smap, _ = _read_secrets_doc_unlocked(base_dir)
        except _UnreadableSecretsPayloadError as exc:
            logger.warning(
                "Resetting corrupt or undecryptable secrets.json before regenerating network access passcode: %s",
                exc,
            )
            smap = {}

        new_auth: Dict[str, Any] = {
            "passcode": generate_formatted_access_passcode(),
            "signing_secret_hex": secrets.token_hex(32),
            "is_custom": False,
        }
        _write_secrets_doc_unlocked(base_dir, smap, new_auth)
        return str(new_auth["passcode"]), bytes.fromhex(str(new_auth["signing_secret_hex"]))
