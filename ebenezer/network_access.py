"""
Opt-in Tailscale / LAN network binding preferences (`<data_dir>/network_config.json`),
stdlib local interface IPv4 auto-detection, HMAC-SHA256 non-loopback passcode session
authentication, sliding-window brute-force throttling, and strict CSP constants.
"""

from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import hashlib
import hmac
import ipaddress
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import ValidationError

from ebenezer.config import APP_VERSION, get_default_data_dir
from ebenezer.models import (
    AuthUnlockRequest,
    NetworkAccessUpdateRequest,
    NetworkPasscodeUpdateRequest,
)
from ebenezer.secrets_store import (
    atomic_write_private_text,
    ensure_private_directory,
    get_network_access_credentials_record,
    harden_private_file_permissions,
    normalize_access_passcode_input,
    regenerate_network_access_passcode,
    set_custom_network_access_passcode,
)
from ebenezer.server_control import get_desktop_lifecycle_status, register_server_control_routes
from ebenezer.viz_config import render_viz_css_vars

logger = logging.getLogger(__name__)

STRICT_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

NETWORK_CONFIG_FILENAME = "network_config.json"
RUNTIME_INSTANCE_FILENAME = "runtime_instance.json"
VALID_NETWORK_BIND_MODES: Tuple[str, ...] = ("loopback", "tailscale", "lan")
DEFAULT_NETWORK_BIND_MODE = "loopback"
RESTART_NETWORK_BINDING_BADGE_TEXT = "Restart Ebenezer Money to apply new network binding"
MASKED_PASSCODE_DISPLAY = "••••-••••-••••"

TAILSCALE_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
TAILSCALE_MAGICDNS_IP = ipaddress.IPv4Address("100.100.100.100")

AUTH_SESSION_COOKIE_NAME = "eb_access_session"
AUTH_SESSION_MAX_AGE_SECONDS = 30 * 86400
AUTH_UNLOCK_MAX_BODY_BYTES = 4096
AUTH_RATE_LIMIT_MAX_FAILURES = 5
AUTH_RATE_LIMIT_WINDOW_SECONDS = 300.0
AUTH_RATE_LIMIT_MAX_TRACKED_KEYS = 4096

_IFF_UP = 0x1
_VIRTUAL_BRIDGE_IF_PREFIXES: Tuple[str, ...] = (
    "docker",
    "br-",
    "veth",
    "virbr",
    "cni",
    "podman",
    "vboxnet",
    "vmnet",
)
_EXEMPT_STATIC_GET_PATHS = frozenset(
    {
        "/favicon.ico",
        "/static/brand/apple-touch-icon.png",
        "/static/brand/favicon-16.png",
        "/static/brand/favicon-32.png",
        "/static/brand/favicon.ico",
        "/static/brand/favicon.svg",
        "/static/brand/icon-192.png",
        "/static/brand/icon-512.png",
        "/static/brand/icon-maskable-512.png",
        "/static/brand/site.webmanifest",
        "/static/brand/ebenezer-mark.svg",
        "/static/css/styles.css",
        "/static/js/eb_auth_unlock.js",
    }
)

NETWORK_CONFIG_LOCK = threading.RLock()
_ACTIVE_LISTENER_LOCK = threading.RLock()
_ACTIVE_LISTENER_HOST: Optional[str] = None
_ACTIVE_LISTENER_PORT: Optional[int] = None


@dataclass(frozen=True)
class NetworkConfig:
    """Persisted desktop network binding preference outside SQLite and backups."""

    bind_mode: str = DEFAULT_NETWORK_BIND_MODE


def normalize_network_bind_mode(raw_mode: Any, *, strict: bool = True) -> str:
    """Validates `bind_mode` against `{'loopback', 'tailscale', 'lan'}`."""
    if isinstance(raw_mode, str):
        clean = raw_mode.strip().lower()
        if clean in VALID_NETWORK_BIND_MODES:
            return clean
    if strict:
        raise ValueError(
            f"Invalid network bind_mode {raw_mode!r}. Expected one of {list(VALID_NETWORK_BIND_MODES)}."
        )
    return DEFAULT_NETWORK_BIND_MODE


def _resolve_network_data_dir(data_dir: Optional[Union[str, Path]] = None) -> Path:
    base = Path(data_dir) if data_dir is not None else get_default_data_dir()
    if base.is_symlink():
        raise RuntimeError("Refusing to access network_config.json inside a symlinked data directory.")
    return base


def read_network_config(data_dir: Optional[Union[str, Path]] = None) -> NetworkConfig:
    """
    Reads `<data_dir>/network_config.json`, enforcing `0o600` POSIX permissions and
    falling back safely to `'loopback'` (`127.0.0.1`) when absent or corrupt.
    """
    with NETWORK_CONFIG_LOCK:
        base_dir = _resolve_network_data_dir(data_dir)
        cfg_path = base_dir / NETWORK_CONFIG_FILENAME
        if cfg_path.is_symlink():
            raise RuntimeError("Refusing to read symlinked network_config.json file.")
        if not cfg_path.exists():
            return NetworkConfig(bind_mode=DEFAULT_NETWORK_BIND_MODE)
        harden_private_file_permissions(cfg_path)
        try:
            raw_text = cfg_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text) if raw_text.strip() else {}
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning(
                "Unreadable or corrupt %s (%s); defaulting safely to loopback binding.",
                cfg_path,
                exc,
            )
            return NetworkConfig(bind_mode=DEFAULT_NETWORK_BIND_MODE)
        if not isinstance(parsed, dict):
            logger.warning(
                "Invalid JSON root in %s; defaulting safely to loopback binding.",
                cfg_path,
            )
            return NetworkConfig(bind_mode=DEFAULT_NETWORK_BIND_MODE)
        raw_mode = parsed.get("bind_mode", DEFAULT_NETWORK_BIND_MODE)
        if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in VALID_NETWORK_BIND_MODES:
            logger.warning(
                "Unsupported bind_mode %r in %s; defaulting safely to loopback binding.",
                raw_mode,
                cfg_path,
            )
            return NetworkConfig(bind_mode=DEFAULT_NETWORK_BIND_MODE)
        return NetworkConfig(bind_mode=raw_mode.strip().lower())


def write_network_config(
    bind_mode: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> NetworkConfig:
    """Atomically persists `bind_mode` in `0o600` `<data_dir>/network_config.json`."""
    clean_mode = normalize_network_bind_mode(bind_mode, strict=True)
    with NETWORK_CONFIG_LOCK:
        base_dir = ensure_private_directory(
            _resolve_network_data_dir(data_dir),
            symlink_error_cls=RuntimeError,
            symlink_message="Refusing to write network_config.json inside a symlinked data directory.",
        )
        cfg_path = base_dir / NETWORK_CONFIG_FILENAME
        payload = json.dumps({"version": 1, "bind_mode": clean_mode}, indent=2, sort_keys=True) + "\n"
        atomic_write_private_text(
            cfg_path,
            payload,
            symlink_error_cls=RuntimeError,
            symlink_message="Refusing to overwrite symlinked network_config.json file.",
        )
        return NetworkConfig(bind_mode=clean_mode)


def is_tailscale_cgnat_ipv4(raw_ip: Union[str, ipaddress.IPv4Address]) -> bool:
    """Returns True for Tailscale CGNAT (`100.64.0.0/10`) IPv4s excluding MagicDNS (`100.100.100.100`)."""
    try:
        ip_obj = raw_ip if isinstance(raw_ip, ipaddress.IPv4Address) else ipaddress.IPv4Address(str(raw_ip))
    except ValueError:
        return False
    return bool(ip_obj in TAILSCALE_CGNAT_NETWORK and ip_obj != TAILSCALE_MAGICDNS_IP)


def is_lan_private_ipv4(raw_ip: Union[str, ipaddress.IPv4Address]) -> bool:
    """Returns True for RFC 1918 private LAN IPv4s (`10/8`, `172.16/12`, `192.168/16`), excluding loopback/CGNAT."""
    try:
        ip_obj = raw_ip if isinstance(raw_ip, ipaddress.IPv4Address) else ipaddress.IPv4Address(str(raw_ip))
    except ValueError:
        return False
    return bool(
        ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_unspecified
        and ip_obj not in TAILSCALE_CGNAT_NETWORK
    )


class _PosixIfAddrs(ctypes.Structure):
    pass


_PosixIfAddrs._fields_ = [
    ("ifa_next", ctypes.POINTER(_PosixIfAddrs)),
    ("ifa_name", ctypes.c_char_p),
    ("ifa_flags", ctypes.c_uint),
    ("ifa_addr", ctypes.c_void_p),
    ("ifa_netmask", ctypes.c_void_p),
    ("ifa_ifu", ctypes.c_void_p),
    ("ifa_data", ctypes.c_void_p),
]


def _list_posix_getifaddrs_ipv4s() -> List[Tuple[str, str]]:
    if sys.platform == "win32":
        return []
    try:
        libc = ctypes.CDLL(None)
        getifaddrs = libc.getifaddrs
        freeifaddrs = libc.freeifaddrs
    except (OSError, AttributeError):
        return []

    getifaddrs.argtypes = [ctypes.POINTER(ctypes.POINTER(_PosixIfAddrs))]
    getifaddrs.restype = ctypes.c_int
    freeifaddrs.argtypes = [ctypes.POINTER(_PosixIfAddrs)]
    freeifaddrs.restype = None

    head = ctypes.POINTER(_PosixIfAddrs)()
    if getifaddrs(ctypes.byref(head)) != 0 or not bool(head):
        return []

    bsd_sockaddr = sys.platform == "darwin" or "bsd" in sys.platform.lower()
    results: List[Tuple[str, str]] = []
    try:
        cur = head
        while bool(cur):
            entry = cur.contents
            if (int(entry.ifa_flags) & _IFF_UP) and entry.ifa_addr:
                raw_sa = ctypes.string_at(entry.ifa_addr, 8)
                sa_family = (
                    int(raw_sa[1])
                    if bsd_sockaddr
                    else int.from_bytes(raw_sa[0:2], sys.byteorder)
                )
                if sa_family == socket.AF_INET:
                    ifname = (entry.ifa_name or b"").decode("utf-8", errors="replace").strip()
                    ip_str = socket.inet_ntop(socket.AF_INET, raw_sa[4:8])
                    results.append((ifname, ip_str))
            cur = entry.ifa_next
    finally:
        freeifaddrs(head)
    return results


def _probe_fallback_interface_ipv4s() -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    for probe_label, target_ip in (
        ("tailscale_probe", "100.100.100.100"),
        ("lan_probe", "192.0.2.1"),
        ("lan_probe_alt", "198.51.100.1"),
    ):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect((target_ip, 80))
                local_ip = str(sock.getsockname()[0]).strip()
                if local_ip:
                    found.append((probe_label, local_ip))
        except OSError:
            continue
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip_str = str(info[4][0]).strip()
            if ip_str:
                found.append(("host", ip_str))
    except OSError:
        pass
    return found


def list_local_interface_ipv4s() -> List[Tuple[str, str]]:
    """
    Enumerates active local `(interface_name, ipv4_str)` pairs using stdlib POSIX
    `getifaddrs` with a non-transmitting UDP routing-table fallback for Windows.
    """
    entries = _list_posix_getifaddrs_ipv4s()
    if entries:
        return entries
    return _probe_fallback_interface_ipv4s()


def detect_local_network_addresses(
    interface_entries: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, List[str]]:
    """
    Classifies local interface IPv4s into deterministic `tailscale_ips` (`100.64.0.0/10`)
    and `lan_ips` (RFC 1918 private LAN, preferring physical Wi-Fi/Ethernet over container bridges).
    """
    raw_entries = list(interface_entries) if interface_entries is not None else list_local_interface_ipv4s()
    ts_candidates: List[Tuple[int, int, str]] = []
    lan_candidates: List[Tuple[int, int, int, str]] = []

    for idx, (ifname_raw, ip_raw) in enumerate(raw_entries):
        ifname = str(ifname_raw or "").strip().lower()
        try:
            ip_obj = ipaddress.IPv4Address(str(ip_raw).strip())
        except ValueError:
            continue
        ip_str = str(ip_obj)
        if is_tailscale_cgnat_ipv4(ip_obj):
            if_rank = 0 if ifname.startswith(("tailscale", "utun", "ts")) else 1
            ts_candidates.append((if_rank, idx, ip_str))
        elif is_lan_private_ipv4(ip_obj):
            is_virtual = 1 if ifname.startswith(_VIRTUAL_BRIDGE_IF_PREFIXES) else 0
            if ip_obj in ipaddress.IPv4Network("192.168.0.0/16"):
                subnet_rank = 0
            elif ip_obj in ipaddress.IPv4Network("10.0.0.0/8"):
                subnet_rank = 1
            else:
                subnet_rank = 2
            lan_candidates.append((is_virtual, subnet_rank, idx, ip_str))

    ts_candidates.sort()
    lan_candidates.sort()

    tailscale_ips: List[str] = []
    for _, _, ip_str in ts_candidates:
        if ip_str not in tailscale_ips:
            tailscale_ips.append(ip_str)

    lan_ips: List[str] = []
    for _, _, _, ip_str in lan_candidates:
        if ip_str not in lan_ips:
            lan_ips.append(ip_str)

    return {
        "tailscale_ips": tailscale_ips,
        "lan_ips": lan_ips,
    }


def resolve_desktop_bind_host(
    data_dir: Optional[Union[str, Path]] = None,
    *,
    interface_entries: Optional[Sequence[Tuple[str, str]]] = None,
    warn_on_fallback: bool = True,
) -> Tuple[str, str, bool]:
    """
    Resolves `(bind_host, configured_bind_mode, fell_back_to_loopback)` from
    `<data_dir>/network_config.json` when `--host` and `HOST` are not explicitly overridden.
    Falls back safely to `127.0.0.1` if `bind_mode == 'tailscale'` and no Tailscale interface is active.
    """
    cfg = read_network_config(data_dir=data_dir)
    if cfg.bind_mode == "loopback":
        return "127.0.0.1", "loopback", False
    if cfg.bind_mode == "lan":
        return "0.0.0.0", "lan", False
    detected = detect_local_network_addresses(interface_entries=interface_entries)
    ts_ips = detected["tailscale_ips"]
    if ts_ips:
        return ts_ips[0], "tailscale", False
    if warn_on_fallback:
        logger.warning(
            "Configured network bind_mode is 'tailscale', but no active Tailscale CGNAT interface "
            "(100.64.0.0/10) was detected; falling back safely to 127.0.0.1."
        )
    return "127.0.0.1", "tailscale", True


def set_active_listener_binding(host: Optional[str], port: Optional[int]) -> None:
    """Records or clears the active TCP listener `(bind_host, port)` for the current process."""
    global _ACTIVE_LISTENER_HOST, _ACTIVE_LISTENER_PORT
    with _ACTIVE_LISTENER_LOCK:
        _ACTIVE_LISTENER_HOST = str(host).strip() if host else None
        _ACTIVE_LISTENER_PORT = int(port) if (port is not None and int(port) > 0) else None


def get_active_listener_binding() -> Tuple[Optional[str], Optional[int]]:
    """Returns the recorded in-process `(bind_host, port)` if set."""
    with _ACTIVE_LISTENER_LOCK:
        return _ACTIVE_LISTENER_HOST, _ACTIVE_LISTENER_PORT


def classify_bind_host_mode(raw_host: str) -> str:
    """Maps a bound listener host string (`127.0.0.1`, `100.x.y.z`, `0.0.0.0`, etc.) to a bind mode."""
    clean = str(raw_host or "").strip().strip("[]").lower()
    if not clean or clean == "localhost":
        return "loopback"
    if clean in ("0.0.0.0", "::"):
        return "lan"
    try:
        ip_obj = ipaddress.ip_address(clean.split("%", 1)[0])
    except ValueError:
        return "custom"
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if ip_obj.is_loopback:
        return "loopback"
    if isinstance(ip_obj, ipaddress.IPv4Address):
        if is_tailscale_cgnat_ipv4(ip_obj):
            return "tailscale"
        if is_lan_private_ipv4(ip_obj):
            return "lan"
    return "custom"


def _read_same_pid_runtime_binding(
    data_dir: Optional[Union[str, Path]] = None,
) -> Tuple[Optional[str], Optional[int]]:
    base_dir = Path(data_dir) if data_dir is not None else get_default_data_dir()
    if base_dir.is_symlink():
        return None, None
    meta_path = base_dir / RUNTIME_INSTANCE_FILENAME
    if not meta_path.is_file() or meta_path.is_symlink():
        return None, None
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    if parsed.get("pid") != os.getpid():
        return None, None
    bind_host = str(parsed.get("bind_host") or "").strip() or None
    raw_port = parsed.get("port")
    port = int(raw_port) if isinstance(raw_port, int) and not isinstance(raw_port, bool) and 1 <= raw_port <= 65535 else None
    return bind_host, port


def resolve_active_listener_status(
    request: Optional[Request] = None,
    data_dir: Optional[Union[str, Path]] = None,
) -> Tuple[str, int, str]:
    """Resolves `(active_bind_host, active_port, active_bind_mode)` for the running server."""
    mem_host, mem_port = get_active_listener_binding()
    rt_host, rt_port = _read_same_pid_runtime_binding(data_dir=data_dir)
    env_host = os.environ.get("HOST", "").strip() or None
    env_port_raw = os.environ.get("PORT", "").strip()
    env_port: Optional[int] = None
    if env_port_raw.isdigit():
        parsed_env_port = int(env_port_raw)
        if 1 <= parsed_env_port <= 65535:
            env_port = parsed_env_port

    req_host: Optional[str] = None
    req_port: Optional[int] = None
    if request is not None:
        server_tuple = request.scope.get("server")
        if isinstance(server_tuple, (tuple, list)) and len(server_tuple) >= 2:
            raw_srv_host = str(server_tuple[0] or "").strip()
            if raw_srv_host and raw_srv_host != "testserver":
                req_host = raw_srv_host
            raw_srv_port = server_tuple[1]
            if (
                isinstance(raw_srv_port, int)
                and not isinstance(raw_srv_port, bool)
                and 1 <= raw_srv_port <= 65535
                and raw_srv_host != "testserver"
            ):
                req_port = raw_srv_port

    active_host = mem_host or rt_host or env_host or req_host or "127.0.0.1"
    active_port = mem_port or rt_port or env_port or req_port or 8080
    return active_host, active_port, classify_bind_host_mode(active_host)


def _derive_session_hmac_key(
    stored_passcode: str,
    signing_secret: bytes,
    *,
    is_custom: bool = False,
) -> bytes:
    canonical = (
        stored_passcode.strip()
        if is_custom
        else normalize_access_passcode_input(stored_passcode)
    )
    return hmac.new(
        signing_secret,
        b"eb_session_key_v1:" + canonical.encode("utf-8"),
        hashlib.sha256,
    ).digest()


def verify_access_passcode(
    submitted_passcode: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Verifies `submitted_passcode` in constant time (`hmac.compare_digest` over HMAC-SHA256
    digests), matching exact trimmed strings for user-set passcodes and grouped/ungrouped
    case-insensitive strings for auto-generated `XXXX-XXXX-XXXX` passcodes.
    """
    stored_passcode, signing_secret, is_custom = get_network_access_credentials_record(
        data_dir=data_dir
    )
    if is_custom:
        norm_submitted = submitted_passcode.strip() if isinstance(submitted_passcode, str) else ""
        norm_stored = stored_passcode.strip()
    else:
        norm_submitted = normalize_access_passcode_input(submitted_passcode)
        norm_stored = normalize_access_passcode_input(stored_passcode)
    submitted_mac = hmac.new(
        signing_secret, norm_submitted.encode("utf-8"), hashlib.sha256
    ).digest()
    expected_mac = hmac.new(
        signing_secret, norm_stored.encode("utf-8"), hashlib.sha256
    ).digest()
    matched = hmac.compare_digest(submitted_mac, expected_mac)
    return bool(norm_submitted) and matched


def issue_session_cookie_token(
    data_dir: Optional[Union[str, Path]] = None,
    *,
    now_ts: Optional[int] = None,
    max_age_seconds: int = AUTH_SESSION_MAX_AGE_SECONDS,
) -> str:
    """Mints an HMAC-SHA256 signed session cookie token bound to the active passcode & secret."""
    stored_passcode, signing_secret, is_custom = get_network_access_credentials_record(
        data_dir=data_dir
    )
    key = _derive_session_hmac_key(stored_passcode, signing_secret, is_custom=is_custom)
    issued_at = int(time.time()) if now_ts is None else int(now_ts)
    expires_at = issued_at + max(1, int(max_age_seconds))
    nonce_hex = secrets.token_hex(16)
    payload = f"v1.{issued_at}.{expires_at}.{nonce_hex}"
    sig_hex = hmac.new(key, payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig_hex}"


def verify_session_cookie_token(
    raw_token: Optional[str],
    data_dir: Optional[Union[str, Path]] = None,
    *,
    now_ts: Optional[int] = None,
) -> bool:
    """
    Validates an HMAC-SHA256 signed session cookie token in constant time.
    Immediately returns False when the local access passcode or signing secret is updated.
    """
    if not isinstance(raw_token, str) or not raw_token or len(raw_token) > 256:
        return False
    parts = raw_token.strip().split(".")
    if len(parts) != 5:
        return False
    ver, issued_raw, expires_raw, nonce_hex, sig_hex = parts
    if ver != "v1" or not issued_raw.isdigit() or not expires_raw.isdigit():
        return False
    if len(nonce_hex) != 32 or len(sig_hex) != 64:
        return False
    try:
        bytes.fromhex(nonce_hex)
        bytes.fromhex(sig_hex)
    except ValueError:
        return False
    issued_at = int(issued_raw)
    expires_at = int(expires_raw)
    now_val = int(time.time()) if now_ts is None else int(now_ts)
    if issued_at > now_val + 60 or now_val >= expires_at:
        return False

    try:
        stored_passcode, signing_secret, is_custom = get_network_access_credentials_record(
            data_dir=data_dir
        )
    except RuntimeError:
        return False
    key = _derive_session_hmac_key(stored_passcode, signing_secret, is_custom=is_custom)
    payload = f"{ver}.{issued_raw}.{expires_raw}.{nonce_hex}"
    expected_sig = hmac.new(key, payload.encode("ascii"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig_hex.lower(), expected_sig.lower())


def extract_cookie_from_headers(
    headers: Sequence[Tuple[bytes, bytes]],
    cookie_name: str = AUTH_SESSION_COOKIE_NAME,
) -> Optional[str]:
    """Extracts `cookie_name` from raw ASGI `Cookie` headers without failing on unrelated cookies."""
    for raw_k, raw_v in headers:
        if raw_k.lower() != b"cookie":
            continue
        text = raw_v.decode("latin-1", errors="ignore")
        for chunk in text.split(";"):
            part = chunk.strip()
            if not part or "=" not in part:
                continue
            k, v = part.split("=", 1)
            if k.strip() == cookie_name:
                val = v.strip()
                if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
                    val = val[1:-1]
                return val
    return None


class SlidingWindowRateLimiter:
    """Per-IP sliding-window brute-force throttle for `POST /api/auth/unlock`."""

    def __init__(
        self,
        *,
        max_failures: int = AUTH_RATE_LIMIT_MAX_FAILURES,
        window_seconds: float = AUTH_RATE_LIMIT_WINDOW_SECONDS,
        max_tracked_keys: int = AUTH_RATE_LIMIT_MAX_TRACKED_KEYS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_failures = max(1, int(max_failures))
        self._window_seconds = max(1.0, float(window_seconds))
        self._max_tracked_keys = max(16, int(max_tracked_keys))
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: Dict[str, Deque[float]] = {}

    def _prune_key_unlocked(self, key: str, now: float) -> Deque[float]:
        q = self._failures.get(key)
        if q is None:
            return deque()
        cutoff = now - self._window_seconds
        while q and q[0] <= cutoff:
            q.popleft()
        if not q:
            self._failures.pop(key, None)
        return q

    def check(self, client_key: str) -> Tuple[bool, int]:
        """Returns `(allowed, retry_after_seconds)`."""
        key = str(client_key or "unknown")
        with self._lock:
            now = float(self._clock())
            q = self._prune_key_unlocked(key, now)
            if len(q) >= self._max_failures:
                retry_after = max(1, int(round((q[0] + self._window_seconds) - now + 0.499999)))
                return False, retry_after
            return True, 0

    def record_failure(self, client_key: str) -> int:
        """Records a failed authentication attempt and returns the current window failure count."""
        key = str(client_key or "unknown")
        with self._lock:
            now = float(self._clock())
            if key not in self._failures and len(self._failures) >= self._max_tracked_keys:
                cutoff = now - self._window_seconds
                expired = [k for k, dq in self._failures.items() if not dq or dq[-1] <= cutoff]
                for exp_k in expired:
                    self._failures.pop(exp_k, None)
                if len(self._failures) >= self._max_tracked_keys:
                    oldest_key = min(
                        self._failures.items(),
                        key=lambda kv: kv[1][-1] if kv[1] else 0.0,
                    )[0]
                    self._failures.pop(oldest_key, None)
            q = self._prune_key_unlocked(key, now)
            if key not in self._failures:
                q = deque()
                self._failures[key] = q
            q.append(now)
            return len(q)

    def clear(self, client_key: str) -> None:
        with self._lock:
            self._failures.pop(str(client_key or "unknown"), None)

    def reset_all(self) -> None:
        with self._lock:
            self._failures.clear()


_UNLOCK_RATE_LIMITER = SlidingWindowRateLimiter()


def get_unlock_rate_limiter() -> SlidingWindowRateLimiter:
    return _UNLOCK_RATE_LIMITER


def reset_unlock_rate_limiter() -> None:
    _UNLOCK_RATE_LIMITER.reset_all()


def is_direct_loopback_client_addr(client: Any) -> bool:
    """Returns True strictly for direct loopback socket endpoints (`127.0.0.0/8`, `::1`, or Starlette TestClient)."""
    if not isinstance(client, (tuple, list)) or len(client) < 2:
        return False
    raw_host = str(client[0] or "").strip()
    raw_port = client[1]
    if not raw_host:
        return False
    if raw_host == "testclient" and raw_port == 50000:
        return True
    try:
        ip_obj = ipaddress.ip_address(raw_host.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return bool(ip_obj.ipv4_mapped.is_loopback)
    return bool(ip_obj.is_loopback)


def is_direct_loopback_request(scope: MappingLike, trust_proxy_headers: bool) -> bool:
    """
    Direct loopback client sockets require zero passcode ONLY when `trust_proxy_headers` is False.
    When `EBENEZER_TRUST_PROXY_HEADERS=1`, all requests require session authentication.
    """
    if trust_proxy_headers:
        return False
    if "client" not in scope:
        return is_direct_loopback_client_addr(scope.get("server"))
    return is_direct_loopback_client_addr(scope.get("client"))


MappingLike = Dict[str, Any]


def resolve_rate_limit_client_key(request: Request, trust_proxy_headers: bool) -> str:
    """Resolves the per-IP throttle bucket key, ignoring forwarded headers unless explicitly trusted."""
    if trust_proxy_headers:
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            first_hop = xff.split(",", 1)[0].strip()
            if first_hop:
                return first_hop[:128]
        xri = request.headers.get("x-real-ip", "").strip()
        if xri:
            return xri[:128]
    client = request.scope.get("client")
    if isinstance(client, (tuple, list)) and client and client[0]:
        return str(client[0]).strip()[:128]
    return "unknown"


def render_passcode_unlock_html() -> str:
    """
    Renders a minimal self-contained CSP-compliant HTML passcode prompt with zero inline
    executable `<script>` tags, loading `/static/css/styles.css` and `/static/js/eb_auth_unlock.js`.
    """
    viz_vars = render_viz_css_vars()
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Unlock Ebenezer Money</title>
    <link rel="icon" href="/favicon.ico" sizes="48x48">
    <link rel="icon" type="image/svg+xml" href="/static/brand/favicon.svg">
    <style id="eb-viz-tokens">{viz_vars}</style>
    <link rel="stylesheet" href="/static/css/styles.css">
</head>
<body class="eb-unlock-body">
    <main class="eb-unlock-shell">
        <section class="card eb-unlock-card" aria-labelledby="eb-unlock-heading">
            <div class="eb-unlock-brand">
                <img src="/static/brand/ebenezer-mark.svg" alt="" width="36" height="36" aria-hidden="true">
                <div>
                    <h1 id="eb-unlock-heading" class="eb-unlock-title">Ebenezer Money Network Access</h1>
                    <p class="eb-unlock-subtitle">Enter the local access passcode to open this household planner over Tailscale or LAN.</p>
                </div>
            </div>
            <form id="eb-unlock-form" method="post" action="/api/auth/unlock" novalidate>
                <div class="form-group">
                    <label for="eb-unlock-passcode-input">Local Access Passcode</label>
                    <div class="eb-unlock-input-row">
                        <input
                            type="password"
                            id="eb-unlock-passcode-input"
                            name="passcode"
                            autocomplete="current-password"
                            autocapitalize="off"
                            autocorrect="off"
                            spellcheck="false"
                            required
                            maxlength="128"
                            placeholder="Enter access passcode"
                            aria-describedby="eb-unlock-help eb-unlock-error"
                        >
                        <button
                            type="button"
                            id="btn-eb-unlock-toggle-visibility"
                            class="btn btn-sm"
                            aria-label="Show passcode"
                            aria-pressed="false"
                        >Show</button>
                    </div>
                </div>
                <p id="eb-unlock-help" class="eb-unlock-help">
                    On the host computer running Ebenezer Money, open <strong>Settings → External Data Sources &amp; Update Schedule → Network Access &amp; Passcode</strong> to reveal or copy the passcode. Under Docker, read <code>network_auth.passcode</code> from <code>~/.ebenezer/secrets.json</code> (or run <code>docker compose exec ebenezer python -c "from ebenezer.secrets_store import get_network_access_credentials_record; print(get_network_access_credentials_record()[0])"</code>).
                </p>
                <div id="eb-unlock-error" class="eb-unlock-error" role="alert" aria-live="assertive" hidden></div>
                <div class="eb-unlock-actions">
                    <button type="submit" id="btn-eb-unlock-submit" class="btn btn-primary">Unlock Ebenezer Money</button>
                </div>
            </form>
        </section>
    </main>
    <script src="/static/js/eb_auth_unlock.js" defer></script>
</body>
</html>
"""


class NonLoopbackAuthMiddleware:
    """
    Pure ASGI non-loopback authentication gate:
    - Direct loopback sockets (`127.0.0.0/8` or `::1` when `not trust_proxy_headers_fn()`) pass
      through with zero passcode prompt.
    - All non-loopback sockets (Tailscale, LAN `0.0.0.0`, Docker bridge, or `EBENEZER_TRUST_PROXY_HEADERS=1`)
      must present a valid HMAC-SHA256 `eb_access_session` cookie issued by `POST /api/auth/unlock`.
    - Unauthenticated non-loopback `GET /` serves the CSP-compliant passcode prompt HTML page;
      all unauthenticated non-loopback `/api/*` routes (including exports and SSE) return `HTTP 401`.
    """

    def __init__(
        self,
        app: Any,
        *,
        trust_proxy_headers_fn: Callable[[], bool],
    ) -> None:
        self.app = app
        self._trust_proxy_headers_fn = trust_proxy_headers_fn

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        trust_proxy = bool(self._trust_proxy_headers_fn())
        if is_direct_loopback_request(scope, trust_proxy):
            await self.app(scope, receive, send)
            return

        headers: Sequence[Tuple[bytes, bytes]] = scope.get("headers") or ()
        cookie_token = extract_cookie_from_headers(headers, AUTH_SESSION_COOKIE_NAME)
        if verify_session_cookie_token(cookie_token):
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method") or "GET").upper()
        path = str(scope.get("path") or "/")

        if method == "POST" and path == "/api/auth/unlock":
            await self.app(scope, receive, send)
            return

        if method in ("GET", "HEAD") and path in _EXEMPT_STATIC_GET_PATHS:
            await self.app(scope, receive, send)
            return

        if method in ("GET", "HEAD") and path == "/":
            if method == "GET":
                try:
                    get_network_access_credentials_record()
                except Exception as exc:
                    logger.warning("Could not pre-initialize network access credentials: %s", exc)
            html_body = "" if method == "HEAD" else render_passcode_unlock_html()
            resp: Response = HTMLResponse(
                content=html_body,
                status_code=200,
                headers={"Cache-Control": "no-store"},
            )
            await resp(scope, receive, send)
            return

        api_resp = JSONResponse(
            status_code=401,
            content={
                "detail": "Authentication required for non-loopback network access.",
                "error_code": "passcode_required",
                "app_version": APP_VERSION,
            },
            headers={"Cache-Control": "no-store"},
        )
        await api_resp(scope, receive, send)


def build_network_access_status_payload(
    request: Optional[Request] = None,
    *,
    resolve_scheme_fn: Optional[Callable[[Request], str]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    interface_entries: Optional[Sequence[Tuple[str, str]]] = None,
    trust_proxy_headers: bool = False,
) -> Dict[str, Any]:
    """Builds the `GET / PUT /api/network-access` telemetry payload for Settings."""
    _, _, is_custom = get_network_access_credentials_record(data_dir=data_dir)
    cfg = read_network_config(data_dir=data_dir)
    detected = detect_local_network_addresses(interface_entries=interface_entries)
    active_host, active_port, active_bind_mode = resolve_active_listener_status(
        request=request,
        data_dir=data_dir,
    )
    scheme = "http"
    if request is not None and resolve_scheme_fn is not None:
        scheme = "https" if resolve_scheme_fn(request) == "https" else "http"

    ts_ips = detected["tailscale_ips"]
    lan_ips = detected["lan_ips"]
    tailscale_url = f"{scheme}://{ts_ips[0]}:{active_port}" if ts_ips else None
    lan_url = f"{scheme}://{lan_ips[0]}:{active_port}" if lan_ips else None
    loopback_url = f"http://127.0.0.1:{active_port}"
    restart_required = bool(cfg.bind_mode != active_bind_mode)

    return {
        "bind_mode": cfg.bind_mode,
        "active_bind_mode": active_bind_mode,
        "active_bind_host": active_host,
        "active_port": active_port,
        "restart_required": restart_required,
        "restart_badge_text": RESTART_NETWORK_BINDING_BADGE_TEXT if restart_required else "",
        "tailscale_detected": bool(ts_ips),
        "tailscale_ips": ts_ips,
        "tailscale_url": tailscale_url,
        "lan_detected": bool(lan_ips),
        "lan_ips": lan_ips,
        "lan_url": lan_url,
        "loopback_url": loopback_url,
        "has_passcode": True,
        "passcode_is_custom": is_custom,
        "passcode_masked": MASKED_PASSCODE_DISPLAY,
        "server_control": get_desktop_lifecycle_status(
            is_local_request=(
                True
                if request is None
                else is_direct_loopback_request(request.scope, bool(trust_proxy_headers))
            ),
            data_dir=data_dir,
        ),
    }


async def _parse_unlock_passcode_from_request(request: Request) -> Tuple[str, bool]:
    """
    Parses `(passcode, is_form_submission)` from JSON or `application/x-www-form-urlencoded`
    request bodies without requiring third-party multipart form parsers.
    """
    content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    raw_body = await request.body()
    if len(raw_body) > AUTH_UNLOCK_MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Unlock payload exceeds maximum size.")

    if content_type == "application/x-www-form-urlencoded":
        try:
            form_map = parse_qs(raw_body.decode("utf-8"), keep_blank_values=True, strict_parsing=False)
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=422, detail="Invalid UTF-8 form encoding.") from exc
        raw_vals = form_map.get("passcode") or []
        raw_passcode = raw_vals[0] if raw_vals else ""
        try:
            parsed_req = AuthUnlockRequest(passcode=raw_passcode)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="Passcode is required.") from exc
        return parsed_req.passcode, True

    try:
        json_obj = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Invalid JSON request body.") from exc
    if not isinstance(json_obj, dict):
        raise HTTPException(status_code=422, detail="Unlock payload must be a JSON object.")
    try:
        parsed_req = AuthUnlockRequest(**json_obj)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    return parsed_req.passcode, False


def register_network_access_routes(
    app: FastAPI,
    *,
    trust_proxy_headers_fn: Callable[[], bool],
    resolve_scheme_fn: Callable[[Request], str],
) -> None:
    """Registers `/api/auth/*` and `/api/network-access*` endpoints on `app`."""

    @app.post("/api/auth/unlock")
    async def api_auth_unlock(request: Request) -> Response:
        trust_proxy = bool(trust_proxy_headers_fn())
        client_key = resolve_rate_limit_client_key(request, trust_proxy)
        limiter = get_unlock_rate_limiter()
        allowed, retry_after = limiter.check(client_key)
        if not allowed:
            logger.warning(
                "Throttled non-loopback passcode unlock attempt from %s (retry_after=%ds).",
                client_key,
                retry_after,
            )
            return JSONResponse(
                status_code=429,
                content={
                    "detail": f"Too many failed passcode attempts. Try again in {retry_after} seconds.",
                    "error_code": "rate_limited",
                    "retry_after_seconds": retry_after,
                },
                headers={
                    "Retry-After": str(retry_after),
                    "Cache-Control": "no-store",
                },
            )

        submitted_passcode, is_form = await _parse_unlock_passcode_from_request(request)
        if not verify_access_passcode(submitted_passcode):
            failures = limiter.record_failure(client_key)
            logger.warning(
                "Rejected invalid non-loopback access passcode from %s (window_failures=%d).",
                client_key,
                failures,
            )
            return JSONResponse(
                status_code=401,
                content={
                    "detail": "Invalid access passcode.",
                    "error_code": "invalid_passcode",
                },
                headers={"Cache-Control": "no-store"},
            )

        limiter.clear(client_key)
        token = issue_session_cookie_token()
        is_https = resolve_scheme_fn(request) == "https"
        accept_hdr = (request.headers.get("accept") or "").lower()
        if is_form and "text/html" in accept_hdr and "application/json" not in accept_hdr:
            resp: Response = RedirectResponse(
                url="/",
                status_code=303,
                headers={"Cache-Control": "no-store"},
            )
        else:
            resp = JSONResponse(
                status_code=200,
                content={"authenticated": True},
                headers={"Cache-Control": "no-store"},
            )
        resp.set_cookie(
            key=AUTH_SESSION_COOKIE_NAME,
            value=token,
            max_age=AUTH_SESSION_MAX_AGE_SECONDS,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )
        return resp

    @app.post("/api/auth/logout")
    def api_auth_logout(request: Request) -> JSONResponse:
        is_https = resolve_scheme_fn(request) == "https"
        resp = JSONResponse(
            status_code=200,
            content={"authenticated": False},
            headers={"Cache-Control": "no-store"},
        )
        resp.delete_cookie(
            key=AUTH_SESSION_COOKIE_NAME,
            path="/",
            httponly=True,
            samesite="lax",
            secure=is_https,
        )
        return resp

    @app.get("/api/network-access")
    def api_get_network_access(request: Request) -> JSONResponse:
        payload = build_network_access_status_payload(
            request=request,
            resolve_scheme_fn=resolve_scheme_fn,
            trust_proxy_headers=bool(trust_proxy_headers_fn()),
        )
        return JSONResponse(
            status_code=200,
            content=payload,
            headers={"Cache-Control": "no-store"},
        )

    @app.put("/api/network-access")
    def api_update_network_access(
        req: NetworkAccessUpdateRequest,
        request: Request,
    ) -> JSONResponse:
        write_network_config(req.bind_mode)
        payload = build_network_access_status_payload(
            request=request,
            resolve_scheme_fn=resolve_scheme_fn,
            trust_proxy_headers=bool(trust_proxy_headers_fn()),
        )
        return JSONResponse(
            status_code=200,
            content=payload,
            headers={"Cache-Control": "no-store"},
        )

    register_server_control_routes(
        app,
        is_direct_loopback_fn=lambda req: is_direct_loopback_request(
            req.scope, bool(trust_proxy_headers_fn())
        ),
    )

    @app.get("/api/network-access/passcode")
    def api_reveal_network_access_passcode() -> JSONResponse:
        passcode, _, is_custom = get_network_access_credentials_record()
        return JSONResponse(
            status_code=200,
            content={"passcode": passcode, "is_custom": is_custom},
            headers={"Cache-Control": "no-store"},
        )

    @app.put("/api/network-access/passcode")
    def api_set_custom_network_access_passcode(
        req: NetworkPasscodeUpdateRequest,
    ) -> JSONResponse:
        try:
            saved_passcode, _ = set_custom_network_access_passcode(req.passcode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        reset_unlock_rate_limiter()
        logger.info("Saved custom local network access passcode and invalidated active non-loopback sessions.")
        return JSONResponse(
            status_code=200,
            content={"passcode": saved_passcode, "is_custom": True, "updated": True},
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/network-access/passcode/regenerate")
    def api_regenerate_network_access_passcode() -> JSONResponse:
        new_passcode, _ = regenerate_network_access_passcode()
        reset_unlock_rate_limiter()
        logger.info("Regenerated local network access passcode and invalidated active non-loopback sessions.")
        return JSONResponse(
            status_code=200,
            content={"passcode": new_passcode, "is_custom": False, "regenerated": True},
            headers={"Cache-Control": "no-store"},
        )
