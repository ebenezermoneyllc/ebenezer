"""
Hermetic Network Binding, Passcode & Strict CSP Verification Suite:
  1. `0o600` `<data_dir>/network_config.json` read/write, symlink & corrupt-payload safety,
     and strict isolation outside SQLite, `GET /api/dashboard`, `gdrive_sync_path`, and
     `ebenezer_backup_v1` exports/imports.
  2. Stdlib local interface IPv4 auto-detection (Tailscale CGNAT `100.64.0.0/10` excluding
     MagicDNS `100.100.100.100`, RFC 1918 LAN sorting physical interfaces ahead of container
     bridges) and `ebenezer/desktop.py` bind-host precedence (`--host` > `HOST` > `network_config.json`,
     with safe fallback to `127.0.0.1` when `tailscale` has no active interface, plus `401`
     `passcode_required` readiness/handoff probing).
  3. High-entropy local access passcode (`XXXX-XXXX-XXXX`) + 256-bit signing secret in
     `<data_dir>/secrets.json` (`0o600` POSIX + mocked Win32 DPAPI round-trip), preserving
     `simplefin` credentials and scrubbing cookies/passcodes/signing secrets in logs.
  4. Non-loopback ASGI authentication middleware (`NonLoopbackAuthMiddleware`), `POST /api/auth/unlock`
     (`hmac.compare_digest` + `HttpOnly; SameSite=Lax` + `Secure` on HTTPS), per-IP sliding-window
     brute-force throttling (`HTTP 429` + `Retry-After`), zero-inline-script HTML unlock prompt on
     unauthenticated non-loopback `GET /`, `HTTP 401` on all unauthenticated non-loopback `/api/*`
     (including CSV/backup exports and `/api/events/stream` SSE), and immediate cookie invalidation
     when the passcode is regenerated.
  5. Settings UI (`eb_settings_network.js`) 1-click Reveal / Hide / Copy / Regenerate passcode controls,
     copyable Tailscale & LAN URLs, and `"Restart Ebenezer Money to apply new network binding"` badge.
  6. Headless Google Chrome strict CSP (`STRICT_CONTENT_SECURITY_POLICY`) verification across all 7 tabs,
     Plotly SVG chart renders, guide reader charts, and the non-loopback unlock + regeneration flow across
     `375x812` and `1440x960` viewports (`0` CSP violations, `0` JS/console errors, `0` horizontal overflow).
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import httpx
import pytest

import uvicorn

from sample_fixtures import load_sample_file
from tests._gui_dom_harness import _run_node_gui_scenario
from tests.e2e._cdp_helper import (
    CdpBrowser,
    DESKTOP_VIEWPORT,
    MOBILE_VIEWPORT,
    ViewportSpec,
    find_chrome_binary,
    find_node_binary,
)
from ebenezer import database, desktop, market_data, network_access, secrets_store
from ebenezer.db.connection import get_db_connection
from ebenezer.db.profile_and_quotes import validate_gdrive_sync_path
from ebenezer.logging_setup import close_diagnostic_file_handlers
from ebenezer.main import app, lifespan

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. `0o600` `network_config.json` Persistence, Symlink Safety & Backup Isolation
# ---------------------------------------------------------------------------


def test_network_config_0600_persistence_corrupt_fallback_and_backup_isolation(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "net_cfg_data"
    assert network_access.read_network_config(data_dir=data_dir).bind_mode == "loopback"

    for mode in ("tailscale", "lan", "loopback"):
        saved = network_access.write_network_config(mode, data_dir=data_dir)
        assert saved.bind_mode == mode
        assert network_access.read_network_config(data_dir=data_dir).bind_mode == mode

    cfg_file = data_dir / network_access.NETWORK_CONFIG_FILENAME
    assert cfg_file.is_file()
    if sys.platform != "win32":
        assert (data_dir.lstat().st_mode & 0o777) == 0o700
        assert (cfg_file.lstat().st_mode & 0o777) == 0o600

    with pytest.raises(ValueError, match="Invalid network bind_mode"):
        network_access.write_network_config("public_wan", data_dir=data_dir)

    # Corrupt JSON / non-dict / unsupported bind_mode all fall back safely to loopback (never LAN)
    for bad_text in ("{corrupt_json", "[]", '{"bind_mode": "0.0.0.0"}', '{"bind_mode": 123}'):
        cfg_file.write_text(bad_text, encoding="utf-8")
        assert network_access.read_network_config(data_dir=data_dir).bind_mode == "loopback"

    # Symlinked `network_config.json` and symlinked `<data_dir>` are rejected
    cfg_file.unlink()
    outside = tmp_path / "outside.json"
    outside.write_text('{"bind_mode": "lan"}', encoding="utf-8")
    cfg_file.symlink_to(outside)
    with pytest.raises(RuntimeError, match="symlinked network_config.json"):
        network_access.read_network_config(data_dir=data_dir)
    with pytest.raises(RuntimeError, match="symlinked network_config.json"):
        network_access.write_network_config("lan", data_dir=data_dir)
    cfg_file.unlink()

    sym_dir = tmp_path / "sym_data_dir"
    sym_dir.symlink_to(data_dir)
    with pytest.raises(RuntimeError, match="symlinked data directory"):
        network_access.read_network_config(data_dir=sym_dir)
    with pytest.raises(RuntimeError, match="symlinked data directory"):
        network_access.write_network_config("lan", data_dir=sym_dir)

    # Protected filename blocked in `gdrive_sync_path`
    ext_sync_dir = tmp_path / "external_sync"
    ext_sync_dir.mkdir()
    with pytest.raises(ValueError, match="protected Ebenezer Money file"):
        validate_gdrive_sync_path(str(ext_sync_dir / "network_config.json"), data_dir=data_dir)
    with pytest.raises(ValueError, match="protected Ebenezer Money file"):
        validate_gdrive_sync_path(str(ext_sync_dir / "runtime_instance.json"), data_dir=data_dir)

    # Complete isolation from SQLite, `/api/dashboard`, and `ebenezer_backup_v1` archives
    network_access.write_network_config("tailscale", data_dir=data_dir)
    passcode, _, _ = secrets_store.get_network_access_credentials_record(data_dir=data_dir)
    db_path = data_dir / "files" / "my_household.db"
    database.init_database(db_path=db_path)
    backup_doc = database.export_backup_dict(db_path=db_path)
    backup_raw = json.dumps(backup_doc)
    assert "network_config" not in backup_raw
    assert "bind_mode" not in backup_raw
    assert passcode not in backup_raw

    with get_db_connection(db_path=db_path, write=False) as conn:
        table_names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        ]
    assert "network_config" not in table_names

    # Restoring a backup never resets or alters `network_config.json`
    database.import_backup_dict(backup_doc, db_path=db_path, import_mode="replace")
    assert network_access.read_network_config(data_dir=data_dir).bind_mode == "tailscale"


# ---------------------------------------------------------------------------
# 2. Stdlib Tailscale / LAN Auto-Detection & `desktop.py` Bind Precedence
# ---------------------------------------------------------------------------


def test_stdlib_interface_detection_and_desktop_bind_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # CGNAT & RFC 1918 boundary checks
    assert network_access.is_tailscale_cgnat_ipv4("100.64.0.1") is True
    assert network_access.is_tailscale_cgnat_ipv4("100.110.147.64") is True
    assert network_access.is_tailscale_cgnat_ipv4("100.127.255.254") is True
    assert network_access.is_tailscale_cgnat_ipv4("100.100.100.100") is False  # MagicDNS excluded
    assert network_access.is_tailscale_cgnat_ipv4("100.63.255.255") is False
    assert network_access.is_tailscale_cgnat_ipv4("100.128.0.1") is False
    assert network_access.is_tailscale_cgnat_ipv4("192.168.1.10") is False

    assert network_access.is_lan_private_ipv4("192.168.12.106") is True
    assert network_access.is_lan_private_ipv4("10.0.1.25") is True
    assert network_access.is_lan_private_ipv4("172.16.4.9") is True
    assert network_access.is_lan_private_ipv4("127.0.0.1") is False
    assert network_access.is_lan_private_ipv4("169.254.10.20") is False
    assert network_access.is_lan_private_ipv4("100.90.1.2") is False

    # Physical Wi-Fi/Ethernet interfaces sort ahead of Docker/container bridges
    synthetic_ifaces = [
        ("lo0", "127.0.0.1"),
        ("docker0", "172.17.0.1"),
        ("en0", "192.168.1.44"),
        ("utun3", "100.100.100.100"),
        ("utun4", "100.95.22.11"),
        ("en1", "10.0.0.9"),
    ]
    detected = network_access.detect_local_network_addresses(interface_entries=synthetic_ifaces)
    assert detected["tailscale_ips"] == ["100.95.22.11"]
    assert detected["lan_ips"] == ["192.168.1.44", "10.0.0.9", "172.17.0.1"]

    # Live host stdlib interface enumeration executes without subprocesses or errors
    live_ifaces = network_access.list_local_interface_ipv4s()
    assert isinstance(live_ifaces, list)
    for if_name, ip_val in live_ifaces:
        assert isinstance(if_name, str)
        socket.inet_aton(ip_val)

    # Desktop bind resolution & safe fallback when Tailscale interface is inactive
    d_dir = tmp_path / "desktop_net"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(d_dir))
    monkeypatch.delenv("HOST", raising=False)

    assert network_access.resolve_desktop_bind_host(
        data_dir=d_dir, interface_entries=synthetic_ifaces
    ) == ("127.0.0.1", "loopback", False)

    network_access.write_network_config("lan", data_dir=d_dir)
    assert network_access.resolve_desktop_bind_host(
        data_dir=d_dir, interface_entries=synthetic_ifaces
    ) == ("0.0.0.0", "lan", False)
    assert desktop.build_arg_parser().parse_args([]).host == "0.0.0.0"

    # Explicit `HOST` env var and `--host` CLI argument override `network_config.json`
    monkeypatch.setenv("HOST", "127.0.0.1")
    assert desktop.build_arg_parser().parse_args([]).host == "127.0.0.1"
    monkeypatch.delenv("HOST", raising=False)
    assert desktop.build_arg_parser().parse_args(["--host", "127.0.0.2"]).host == "127.0.0.2"

    # `bind_mode == "tailscale"` binds detected Tailscale IP, or falls back safely to `127.0.0.1`
    network_access.write_network_config("tailscale", data_dir=d_dir)
    assert network_access.resolve_desktop_bind_host(
        data_dir=d_dir, interface_entries=synthetic_ifaces
    ) == ("100.95.22.11", "tailscale", False)

    caplog.set_level(logging.WARNING)
    no_ts_ifaces = [("lo0", "127.0.0.1"), ("en0", "192.168.1.44")]
    assert network_access.resolve_desktop_bind_host(
        data_dir=d_dir, interface_entries=no_ts_ifaces
    ) == ("127.0.0.1", "tailscale", True)
    assert "falling back safely to 127.0.0.1" in caplog.text

    # Live `run_desktop` with `host=None`, `bind_mode == "tailscale"` and no Tailscale interface falls back to 127.0.0.1
    monkeypatch.setattr(network_access, "list_local_interface_ipv4s", lambda: no_ts_ifaces)
    opened: List[str] = []
    srv_holder: List[uvicorn.Server] = []

    def _srv_factory(cfg: uvicorn.Config, stop_ev: threading.Event) -> uvicorn.Server:
        srv = desktop._DesktopUvicornServer(cfg, stop_event=stop_ev)
        srv_holder.append(srv)
        return srv

    def _stop_opener(url: str) -> bool:
        opened.append(url)
        srv_holder[0].should_exit = True
        return True

    try:
        rc = desktop.run_desktop(
            host=None,
            port=0,
            no_browser=False,
            data_dir=d_dir,
            browser_opener=_stop_opener,
            server_factory=_srv_factory,
        )
    finally:
        close_diagnostic_file_handlers()
    assert rc == 0
    assert len(opened) == 1 and opened[0].startswith("http://127.0.0.1:")


# ---------------------------------------------------------------------------
# 3. `secrets.json` Passcode + Signing Secret, SimpleFIN Coexistence & Win32 DPAPI
# ---------------------------------------------------------------------------


def test_secrets_store_passcode_coexistence_win32_dpapi_and_log_scrub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sec_dir = tmp_path / "secrets_ws3"
    sf_url = "https://user_tok:secret_pw@beta-bridge.simplefin.org/simplefin"
    secrets_store.set_simplefin_access_url("my_household", sf_url, data_dir=sec_dir)

    code1, secret1, is_custom1 = secrets_store.get_network_access_credentials_record(data_dir=sec_dir)
    assert is_custom1 is False
    assert re.fullmatch(r"[2-9A-HJ-NP-Z]{4}-[2-9A-HJ-NP-Z]{4}-[2-9A-HJ-NP-Z]{4}", code1)
    assert len(secret1) == 32

    # Idempotent when already initialized, and SimpleFIN credentials remain intact
    code1_again, secret1_again, _ = secrets_store.get_network_access_credentials_record(
        data_dir=sec_dir
    )
    assert code1_again == code1
    assert secret1_again == secret1
    assert secrets_store.get_simplefin_access_url("my_household", data_dir=sec_dir) == sf_url

    # Updating or adding SimpleFIN credentials preserves `network_auth`
    sf_url_2 = "https://second_tok:pw2@beta-bridge.simplefin.org/simplefin"
    secrets_store.set_simplefin_access_url("second_household", sf_url_2, data_dir=sec_dir)
    assert secrets_store.get_network_access_credentials_record(data_dir=sec_dir) == (
        code1,
        secret1,
        False,
    )

    # Regenerating rotates BOTH passcode and signing secret while preserving SimpleFIN credentials
    code2, secret2 = secrets_store.regenerate_network_access_passcode(data_dir=sec_dir)
    assert code2 != code1
    assert secret2 != secret1
    assert secrets_store.get_simplefin_access_url("my_household", data_dir=sec_dir) == sf_url
    assert secrets_store.get_simplefin_access_url("second_household", data_dir=sec_dir) == sf_url_2

    # Clearing SimpleFIN credentials preserves `network_auth`
    assert secrets_store.clear_simplefin_access_url("second_household", data_dir=sec_dir) is True
    assert secrets_store.get_network_access_credentials_record(data_dir=sec_dir) == (
        code2,
        secret2,
        False,
    )

    if sys.platform != "win32":
        assert ((sec_dir / "secrets.json").lstat().st_mode & 0o777) == 0o600

    # Mocked Win32 DPAPI round-trip preserves both `simplefin` and `network_auth`
    dpapi_dir = tmp_path / "dpapi_ws3"
    xor_mask = 0x5A
    monkeypatch.setattr(secrets_store, "use_windows_dpapi", lambda: True)
    monkeypatch.setattr(
        secrets_store,
        "dpapi_protect_bytes",
        lambda raw: bytes(b ^ xor_mask for b in raw),
    )
    monkeypatch.setattr(
        secrets_store,
        "dpapi_unprotect_bytes",
        lambda enc: bytes(b ^ xor_mask for b in enc),
    )
    secrets_store.set_simplefin_access_url("my_household", sf_url, data_dir=dpapi_dir)
    win_code, win_secret, _ = secrets_store.get_network_access_credentials_record(
        data_dir=dpapi_dir
    )
    raw_dpapi_text = (dpapi_dir / "secrets.json").read_text(encoding="utf-8")
    assert '"format": "win32_dpapi_v1"' in raw_dpapi_text
    assert win_code not in raw_dpapi_text
    assert sf_url not in raw_dpapi_text
    assert secrets_store.get_simplefin_access_url("my_household", data_dir=dpapi_dir) == sf_url
    assert secrets_store.get_network_access_credentials_record(data_dir=dpapi_dir) == (
        win_code,
        win_secret,
        False,
    )

    # Credential log scrubber redacts cookies, passcodes, and signing secrets without mangling error codes
    dirty_log = (
        f'Cookie: eb_access_session=v1.1.2.abcd.ef01 payload={{"passcode": "{code2}", '
        f'"signing_secret_hex": "{secret2.hex()}", "error_code": "passcode_required"}} '
        f"passcode={code2}"
    )
    scrubbed = secrets_store.scrub_url_credentials(dirty_log)
    assert code2 not in scrubbed
    assert secret2.hex() not in scrubbed
    assert "eb_access_session=***" in scrubbed
    assert '"passcode": "***"' in scrubbed
    assert '"signing_secret_hex": "***"' in scrubbed
    assert '"error_code": "passcode_required"' in scrubbed


# ---------------------------------------------------------------------------
# 4. Non-Loopback Auth Middleware, `POST /api/auth/unlock`, Throttling & Invalidation
# ---------------------------------------------------------------------------


def _make_scoped_client(
    client_addr: Optional[Tuple[str, int]],
    *,
    base_url: str = "http://100.90.10.20:8080",
) -> httpx.AsyncClient:
    """Builds an ASGI httpx client injecting a deterministic `scope['client']` socket tuple."""

    class _ClientOverrideApp:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
            patched = dict(scope)
            patched["client"] = client_addr
            await self._inner(patched, receive, send)

    transport = httpx.ASGITransport(app=_ClientOverrideApp(app))
    return httpx.AsyncClient(transport=transport, base_url=base_url)


def test_non_loopback_middleware_unlock_throttling_exports_sse_and_regeneration(
    empty_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async def _exercise() -> None:
        # 1. Direct loopback sockets (`127.0.0.1`, `127.0.1.1`, `::1`, `::ffff:127.0.0.1`) require zero passcode
        for lb_host, lb_base in (
            ("127.0.0.1", "http://127.0.0.1:8080"),
            ("127.0.1.1", "http://127.0.1.1:8080"),
            ("::1", "http://[::1]:8080"),
            ("::ffff:127.0.0.1", "http://127.0.0.1:8080"),
        ):
            async with _make_scoped_client((lb_host, 54321), base_url=lb_base) as lb_client:
                r_root = await lb_client.get("/")
                assert r_root.status_code == 200
                assert "dashboard-grid" in r_root.text
                assert r_root.headers["content-security-policy"] == network_access.STRICT_CONTENT_SECURITY_POLICY
                r_rev = await lb_client.get("/api/state/revision")
                assert r_rev.status_code == 200
                assert "state_revision" in r_rev.json()

        # 2. All non-loopback sockets (Tailscale, LAN, Docker bridge, IPv4-mapped LAN, None) require passcode
        for remote_addr, remote_base in (
            (("100.110.147.64", 51000), "http://100.110.147.64:8080"),
            (("192.168.1.50", 51001), "http://192.168.1.50:8080"),
            (("172.17.0.2", 51002), "http://172.17.0.2:8080"),
            (("::ffff:192.168.1.50", 51003), "http://192.168.1.50:8080"),
            (None, "http://192.168.1.50:8080"),
        ):
            async with _make_scoped_client(remote_addr, base_url=remote_base) as rem_client:
                # GET / serves minimal self-contained CSP-compliant passcode prompt with zero inline <script>
                r_prompt = await rem_client.get("/")
                assert r_prompt.status_code == 200
                assert r_prompt.headers["content-security-policy"] == network_access.STRICT_CONTENT_SECURITY_POLICY
                assert 'id="eb-unlock-form"' in r_prompt.text
                assert "dashboard-grid" not in r_prompt.text
                assert '<script src="/static/js/eb_auth_unlock.js" defer></script>' in r_prompt.text
                for m in re.finditer(r"<script\b([^>]*)>(.*?)</script\s*>", r_prompt.text, re.I | re.S):
                    assert "src=" in m.group(1) and m.group(2).strip() == ""

                # Static assets required by the unlock prompt load cleanly; internal JS modules & dot-dot paths return 401
                assert (await rem_client.get("/static/css/styles.css")).status_code == 200
                assert (await rem_client.get("/static/js/eb_auth_unlock.js")).status_code == 200
                assert (await rem_client.get("/static/brand/ebenezer-mark.svg")).status_code == 200
                assert (await rem_client.get("/static/brand/favicon.svg")).status_code == 200
                assert (await rem_client.get("/static/js/tab_settings.js")).status_code == 401
                raw_traversal_req = rem_client.build_request("GET", "http://192.168.1.50:8080/")
                raw_traversal_req.url = httpx.URL(
                    "http://192.168.1.50:8080",
                    raw_path=b"/static/brand/../js/tab_settings.js",
                )
                assert (await rem_client.send(raw_traversal_req)).status_code == 401

                # Every `/api/*` endpoint (including CSV/backup exports, SSE, and `/api/network-access*`) returns 401
                for protected_path in (
                    "/api/dashboard",
                    "/api/profile",
                    "/api/state/revision",
                    "/api/network-access",
                    "/api/network-access/passcode",
                    "/api/backup/export",
                    "/api/export/transactions.csv",
                    "/api/export/positions.csv",
                    "/api/export/projections-schedule.csv",
                    "/api/events/stream",
                ):
                    r_api = await rem_client.get(protected_path)
                    assert r_api.status_code == 401, f"{protected_path} must return 401 for {remote_addr}"
                    assert r_api.json()["error_code"] == "passcode_required"
                    assert r_api.headers["content-security-policy"] == network_access.STRICT_CONTENT_SECURITY_POLICY

        # 3. Valid unlock (case-insensitive / ungrouped), cookie flags, sibling cookies, and regeneration invalidation
        passcode, _, _ = secrets_store.get_network_access_credentials_record()
        ungrouped_lower = passcode.replace("-", "").lower()

        async with _make_scoped_client(("100.88.1.9", 52000), base_url="http://100.88.1.9:8080") as ts_client:
            # Cross-origin POST /api/auth/unlock is blocked with 403 by apply_security_headers before rate limiter
            bad_origin = await ts_client.post(
                "/api/auth/unlock",
                json={"passcode": "wrong"},
                headers={"Origin": "https://evil.example"},
            )
            assert bad_origin.status_code == 403

            # Oversized body (> 4096 bytes) rejected with 413 by _StreamingBodyCapMiddleware
            oversized = await ts_client.post(
                "/api/auth/unlock",
                content=b'{"passcode":"' + (b"A" * 5000) + b'"}',
                headers={
                    "Content-Type": "application/json",
                    "Origin": "http://100.88.1.9:8080",
                },
            )
            assert oversized.status_code == 413

            # Valid unlock over plain HTTP Tailscale sets HttpOnly; SameSite=Lax (without Secure)
            ok_unlock = await ts_client.post(
                "/api/auth/unlock",
                json={"passcode": ungrouped_lower},
                headers={"Origin": "http://100.88.1.9:8080"},
            )
            assert ok_unlock.status_code == 200
            assert ok_unlock.json() == {"authenticated": True}
            set_cookie_hdr = ok_unlock.headers.get("set-cookie", "")
            assert "eb_access_session=" in set_cookie_hdr
            assert "HttpOnly" in set_cookie_hdr
            assert "SameSite=lax" in set_cookie_hdr or "SameSite=Lax" in set_cookie_hdr
            assert "Secure" not in set_cookie_hdr

            # Authenticated Tailscale session accesses GET /, /api/dashboard, CSV exports, and backups
            r_home_ok = await ts_client.get("/")
            assert r_home_ok.status_code == 200 and "dashboard-grid" in r_home_ok.text
            assert (await ts_client.get("/api/dashboard")).status_code == 200
            assert (await ts_client.get("/api/backup/export")).status_code == 200
            assert (await ts_client.get("/api/export/transactions.csv")).status_code == 200

            # Tampered cookie signature is rejected immediately
            real_cookie = ts_client.cookies.get(network_access.AUTH_SESSION_COOKIE_NAME)
            assert real_cookie is not None
            tampered = real_cookie[:-4] + ("0000" if not real_cookie.endswith("0000") else "ffff")
            async with _make_scoped_client(("100.88.1.9", 52001), base_url="http://100.88.1.9:8080") as bad_cookie_client:
                bad_cookie_client.headers["Cookie"] = f"other=[malformed:val]; eb_access_session={tampered}"
                assert (await bad_cookie_client.get("/api/dashboard")).status_code == 401
                bad_cookie_client.headers["Cookie"] = f"other=[malformed:val]; eb_access_session={real_cookie}"
                assert (await bad_cookie_client.get("/api/dashboard")).status_code == 200

            # Regenerating the passcode from loopback immediately invalidates active Tailscale cookies
            async with _make_scoped_client(("127.0.0.1", 53000), base_url="http://127.0.0.1:8080") as host_client:
                regen_resp = await host_client.post(
                    "/api/network-access/passcode/regenerate",
                    headers={"Origin": "http://127.0.0.1:8080"},
                )
                assert regen_resp.status_code == 200
                new_passcode = regen_resp.json()["passcode"]
                assert new_passcode != passcode

            assert (await ts_client.get("/api/dashboard")).status_code == 401
            assert (await ts_client.get("/api/events/stream")).status_code == 401
            r_locked_again = await ts_client.get("/")
            assert r_locked_again.status_code == 200 and 'id="eb-unlock-form"' in r_locked_again.text

            # Old passcode no longer unlocks; new passcode unlocks
            assert (
                await ts_client.post(
                    "/api/auth/unlock",
                    json={"passcode": passcode},
                    headers={"Origin": "http://100.88.1.9:8080"},
                )
            ).status_code == 401
            assert (
                await ts_client.post(
                    "/api/auth/unlock",
                    json={"passcode": new_passcode},
                    headers={"Origin": "http://100.88.1.9:8080"},
                )
            ).status_code == 200
            assert (await ts_client.get("/api/dashboard")).status_code == 200

        # 4. Per-IP sliding-window brute-force throttling (5 failures -> HTTP 429 + Retry-After)
        network_access.reset_unlock_rate_limiter()
        current_code, _, _ = secrets_store.get_network_access_credentials_record()
        async with _make_scoped_client(("192.168.1.77", 54000), base_url="http://192.168.1.77:8080") as attacker:
            for idx in range(network_access.AUTH_RATE_LIMIT_MAX_FAILURES):
                # Spoofing X-Forwarded-For when EBENEZER_TRUST_PROXY_HEADERS is unset must NOT bypass per-IP bucket
                fail_r = await attacker.post(
                    "/api/auth/unlock",
                    json={"passcode": f"WRONG-{idx}"},
                    headers={
                        "Origin": "http://192.168.1.77:8080",
                        "X-Forwarded-For": f"203.0.113.{idx + 1}",
                    },
                )
                assert fail_r.status_code == 401

            # 6th attempt returns HTTP 429 even if submitting the valid passcode during cooldown
            throttled_r = await attacker.post(
                "/api/auth/unlock",
                json={"passcode": current_code},
                headers={"Origin": "http://192.168.1.77:8080"},
            )
            assert throttled_r.status_code == 429
            assert throttled_r.json()["error_code"] == "rate_limited"
            assert int(throttled_r.headers["Retry-After"]) >= 1

        # Distinct LAN client IP is unaffected by `192.168.1.77` throttle
        async with _make_scoped_client(("192.168.1.88", 54001), base_url="http://192.168.1.88:8080") as neighbor:
            ok_neighbor = await neighbor.post(
                "/api/auth/unlock",
                json={"passcode": current_code},
                headers={"Origin": "http://192.168.1.88:8080"},
            )
            assert ok_neighbor.status_code == 200

        # 5. `EBENEZER_TRUST_PROXY_HEADERS=1` requires passcode even on 127.0.0.1 socket and sets `Secure` on HTTPS
        monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
        async with _make_scoped_client(("127.0.0.1", 55000), base_url="http://127.0.0.1:8080") as proxy_client:
            assert (
                await proxy_client.get(
                    "/api/dashboard",
                    headers={"Host": "ebenezer.tailnet.ts.net", "X-Forwarded-Proto": "https"},
                )
            ).status_code == 401
            https_unlock = await proxy_client.post(
                "/api/auth/unlock",
                json={"passcode": current_code},
                headers={
                    "Host": "ebenezer.tailnet.ts.net",
                    "Origin": "https://ebenezer.tailnet.ts.net",
                    "X-Forwarded-Proto": "https",
                },
            )
            assert https_unlock.status_code == 200
            assert "Secure" in https_unlock.headers.get("set-cookie", "")
            assert "HttpOnly" in https_unlock.headers.get("set-cookie", "")

        # 6. User-settable custom passcode (`PUT /api/network-access/passcode`) enforces >= 8 chars,
        #    preserves mixed case/symbols, invalidates prior sessions, and unlocks cleanly.
        monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
        async with _make_scoped_client(("127.0.0.1", 56000), base_url="http://127.0.0.1:8080") as lb_cfg:
            too_short = await lb_cfg.put(
                "/api/network-access/passcode",
                json={"passcode": "short7"},
                headers={"Origin": "http://127.0.0.1:8080"},
            )
            assert too_short.status_code == 400
            assert "at least 8 characters" in too_short.json()["detail"]

            custom_set = await lb_cfg.put(
                "/api/network-access/passcode",
                json={"passcode": "MyHome-Tailscale-2026!"},
                headers={"Origin": "http://127.0.0.1:8080"},
            )
            assert custom_set.status_code == 200
            assert custom_set.json() == {
                "passcode": "MyHome-Tailscale-2026!",
                "is_custom": True,
                "updated": True,
            }

        async with _make_scoped_client(("100.88.1.9", 56001), base_url="http://100.88.1.9:8080") as ts_custom:
            # Wrong case fails for custom passcodes; exact custom passcode unlocks
            assert (
                await ts_custom.post(
                    "/api/auth/unlock",
                    json={"passcode": "myhome-tailscale-2026!"},
                    headers={"Origin": "http://100.88.1.9:8080"},
                )
            ).status_code == 401
            assert (
                await ts_custom.post(
                    "/api/auth/unlock",
                    json={"passcode": "MyHome-Tailscale-2026!"},
                    headers={"Origin": "http://100.88.1.9:8080"},
                )
            ).status_code == 200
            assert (await ts_custom.get("/api/dashboard")).status_code == 200

    asyncio.run(_exercise())


# ---------------------------------------------------------------------------
# 5. Settings Network Access & Passcode UI Controls (Node DOM Harness)
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_settings_network_access_ui_controls_and_restart_badge(
    live_gui_server: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        network_access,
        "list_local_interface_ipv4s",
        lambda: [("lo0", "127.0.0.1"), ("utun4", "100.105.12.34"), ("en0", "192.168.1.88")],
    )
    snap = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, nav, httpErrors } = await bootAppPage("#settings");
        await doc.flush();

        const modeSel = doc.getElementById("network-bind-mode-select");
        const restartBadge = doc.getElementById("network-restart-badge");
        const activeBadge = doc.getElementById("network-active-listener-badge");
        const passDisp = doc.getElementById("network-passcode-display");
        const revealBtn = doc.getElementById("btn-network-passcode-reveal");
        const saveBtn = doc.getElementById("btn-network-passcode-save");
        const copyBtn = doc.getElementById("btn-network-passcode-copy");
        const regenBtn = doc.getElementById("btn-network-passcode-regenerate");
        const tsDisp = doc.getElementById("network-tailscale-url-display");
        const copyTsBtn = doc.getElementById("btn-copy-tailscale-url");
        const lanDisp = doc.getElementById("network-lan-url-display");
        const copyLanBtn = doc.getElementById("btn-copy-lan-url");
        const serverRestartBtn = doc.getElementById("btn-server-restart");
        const serverStopBtn = doc.getElementById("btn-server-stop");
        const serverHint = doc.getElementById("server-control-hint");

        const initial = {
          mode: modeSel.value,
          restartHidden: Boolean(restartBadge.hidden),
          activeText: activeBadge.textContent,
          passType: passDisp.type,
          passVal: passDisp.value,
          tsUrl: tsDisp.value,
          lanUrl: lanDisp.value,
          tsDisabled: Boolean(copyTsBtn.disabled),
          lanDisabled: Boolean(copyLanBtn.disabled),
          serverRestartDisabled: Boolean(serverRestartBtn.disabled),
          serverStopDisabled: Boolean(serverStopBtn.disabled),
          serverHintText: serverHint.textContent,
        };

        // Switch bind_mode -> tailscale: restart badge appears
        modeSel.value = "tailscale";
        modeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const afterTailscale = {
          restartHidden: Boolean(restartBadge.hidden),
          restartText: restartBadge.textContent,
        };

        // Switch back -> loopback: restart badge hides again
        modeSel.value = "loopback";
        modeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const afterLoopbackHidden = Boolean(restartBadge.hidden);

        // Reveal -> Hide -> Copy -> Regenerate passcode
        revealBtn.click();
        await doc.flush();
        const revealed = {
          type: passDisp.type,
          value: passDisp.value,
          btnText: revealBtn.textContent,
        };

        revealBtn.click();
        await doc.flush();
        const hiddenAgain = {
          type: passDisp.type,
          value: passDisp.value,
          btnText: revealBtn.textContent,
        };

        copyBtn.click();
        await doc.flush();
        const copiedPasscode = nav.clipboard.copiedText;

        copyTsBtn.click();
        await doc.flush();
        const copiedTsUrl = nav.clipboard.copiedText;

        copyLanBtn.click();
        await doc.flush();
        const copiedLanUrl = nav.clipboard.copiedText;

        regenBtn.click();
        await doc.flush();
        const regenerated = {
          type: passDisp.type,
          value: passDisp.value,
        };

        // User types and saves a custom memorable passcode (8+ chars)
        passDisp.value = "MyMemorablePass2026!";
        passDisp.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        saveBtn.click();
        await doc.flush();
        const savedCustom = {
          type: passDisp.type,
          value: passDisp.value,
          statusText: doc.getElementById("network-passcode-status").textContent,
        };

        // Exercise remote Tailscale desktop Restart Server lockout warning (when bind_mode === "loopback")
        const confirmDlg = doc.getElementById("confirm-delete-dialog");
        const confirmCancelBtn = doc.getElementById("btn-cancel-confirm-delete");
        const confirmOkBtn = doc.getElementById("btn-confirm-delete-entity");
        const confirmMsgEl = doc.getElementById("confirm-delete-message");
        const origFetchJsonRef = win.WC.api.fetchJson;
        win.WC.api.fetchJson = async (url, opts) => {
          if (url === "/api/network-access" && (!opts || !opts.method)) {
            return {
              bind_mode: "loopback",
              active_bind_host: "100.105.12.34",
              active_port: 8080,
              active_bind_mode: "tailscale",
              restart_required: true,
              passcode_masked: "••••-••••-••••",
              server_control: {
                managed_by_desktop: true,
                is_local_request: false,
                can_restart: true,
                can_stop: false,
                can_view_logs: false,
                diagnostic_log_path: null,
                server_boot_id: "remote-boot",
                mcp_setup: null,
              },
            };
          }
          return origFetchJsonRef(url, opts);
        };
        await win.WC.ui.refreshSettingsNetworkAccess();
        await doc.flush();
        win.WC.api.fetchJson = origFetchJsonRef;
        const remoteDesktopState = {
          restartDisabled: Boolean(serverRestartBtn.disabled),
          stopDisabled: Boolean(serverStopBtn.disabled),
          hintText: serverHint.textContent,
        };
        serverRestartBtn.click();
        await new Promise((r) => setTimeout(r, 10));
        const remoteLockoutWarningText = confirmMsgEl ? confirmMsgEl.textContent : "";
        confirmCancelBtn.click();
        await doc.flush();

        // Exercise Restart Server (cancelled via native dialog) and Stop Server (confirmed via mock fetch)
        serverRestartBtn.disabled = false;
        serverStopBtn.disabled = false;
        serverRestartBtn.click();
        await new Promise((r) => setTimeout(r, 10));
        const restartDialogOpen = Boolean(confirmDlg.open);
        confirmCancelBtn.click();
        await doc.flush();

        const serverApiPosts = [];
        const origFetchJson = win.WC.api.fetchJson;
        win.WC.api.fetchJson = async (url, opts) => {
          if (String(url).startsWith("/api/server/")) {
            serverApiPosts.push({ url, method: opts && opts.method });
            return { accepted: true, action: "stop", previous_boot_id: "test-boot" };
          }
          return origFetchJson(url, opts);
        };
        serverStopBtn.click();
        await new Promise((r) => setTimeout(r, 10));
        confirmOkBtn.click();
        await doc.flush();
        const afterStop = {
          posts: serverApiPosts,
          restartDisabled: Boolean(serverRestartBtn.disabled),
          stopDisabled: Boolean(serverStopBtn.disabled),
          statusHidden: Boolean(doc.getElementById("server-control-status").hidden),
          statusText: doc.getElementById("server-control-status").textContent,
        };

        process.stdout.write(JSON.stringify({
          initial,
          afterTailscale,
          afterLoopbackHidden,
          revealed,
          hiddenAgain,
          copiedPasscode,
          copiedTsUrl,
          copiedLanUrl,
          regenerated,
          savedCustom,
          remoteDesktopState,
          remoteLockoutWarningText,
          restartDialogOpen,
          afterStop,
          httpErrors,
        }));
        """,
    )
    assert snap["httpErrors"] == []
    assert snap["initial"]["mode"] == "loopback"
    assert snap["initial"]["restartHidden"] is True
    assert "127.0.0.1:" in snap["initial"]["activeText"]
    assert snap["initial"]["passType"] == "password"
    assert snap["initial"]["passVal"] == "••••-••••-••••"
    assert snap["initial"]["tsUrl"].startswith("http://100.105.12.34:")
    assert snap["initial"]["lanUrl"].startswith("http://192.168.1.88:")
    assert snap["initial"]["tsDisabled"] is False
    assert snap["initial"]["lanDisabled"] is False
    assert snap["initial"]["serverRestartDisabled"] is True
    assert snap["initial"]["serverStopDisabled"] is True
    assert "Managed externally" in snap["initial"]["serverHintText"]
    assert snap["restartDialogOpen"] is True
    assert snap["remoteDesktopState"]["restartDisabled"] is False
    assert snap["remoteDesktopState"]["stopDisabled"] is True
    assert "Stop Server is allowed only on the host computer" in snap["remoteDesktopState"]["hintText"]
    assert "disconnect this remote session" in snap["remoteLockoutWarningText"]
    assert snap["afterStop"]["posts"] == [{"url": "/api/server/stop", "method": "POST"}]
    assert snap["afterStop"]["restartDisabled"] is True
    assert snap["afterStop"]["stopDisabled"] is True
    assert snap["afterStop"]["statusHidden"] is False
    assert "server stopped" in snap["afterStop"]["statusText"].lower()

    assert snap["afterTailscale"] == {
        "restartHidden": False,
        "restartText": "Restart Ebenezer Money to apply new network binding",
    }
    assert snap["afterLoopbackHidden"] is True

    assert snap["revealed"]["type"] == "text"
    assert snap["revealed"]["btnText"] == "Hide"
    assert re.fullmatch(
        r"[2-9A-HJ-NP-Z]{4}-[2-9A-HJ-NP-Z]{4}-[2-9A-HJ-NP-Z]{4}",
        snap["revealed"]["value"],
    )
    assert snap["hiddenAgain"] == {
        "type": "password",
        "value": "••••-••••-••••",
        "btnText": "Reveal",
    }
    assert snap["copiedPasscode"] == snap["revealed"]["value"]
    assert snap["copiedTsUrl"] == snap["initial"]["tsUrl"]
    assert snap["copiedLanUrl"] == snap["initial"]["lanUrl"]
    assert snap["regenerated"]["type"] == "text"
    assert snap["regenerated"]["value"] != snap["revealed"]["value"]
    assert re.fullmatch(
        r"[2-9A-HJ-NP-Z]{4}-[2-9A-HJ-NP-Z]{4}-[2-9A-HJ-NP-Z]{4}",
        snap["regenerated"]["value"],
    )
    assert snap["savedCustom"]["value"] == "MyMemorablePass2026!"
    assert "Saved custom access passcode" in snap["savedCustom"]["statusText"]


# ---------------------------------------------------------------------------
# 6. Headless Chrome Strict CSP (7 Tabs + Plotly) & Non-Loopback Unlock Flow
# ---------------------------------------------------------------------------


def _start_threaded_uvicorn(
    *,
    expect_ready_statuses: Tuple[int, ...] = (200,),
) -> Tuple[uvicorn.Server, threading.Thread, str]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", workers=1)
    srv = uvicorn.Server(cfg)
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        try:
            with opener.open(f"{base_url}/api/state/revision", timeout=0.5) as resp:
                if int(resp.status) in expect_ready_statuses:
                    return srv, th, base_url
        except urllib.error.HTTPError as exc:
            exc.close()
            if int(exc.code) in expect_ready_statuses:
                return srv, th, base_url
        except OSError:
            pass
        time.sleep(0.05)
    srv.should_exit = True
    th.join(timeout=3.0)
    raise RuntimeError(f"Timed out starting Uvicorn on {base_url}")


@pytest.mark.gui
def test_headless_chrome_strict_csp_6_tabs_plotly_and_non_loopback_unlock_flow(
    empty_db_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not find_chrome_binary() or not find_node_binary():
        pytest.skip("Headless Google Chrome and Node.js are required for browser CSP verification.")

    load_sample_file("demo_data", db_path=empty_db_path)
    market_data.ensure_market_data_seeded(db_path=empty_db_path)

    viewports: Tuple[ViewportSpec, ...] = (MOBILE_VIEWPORT, DESKTOP_VIEWPORT)

    # Part A: Loopback 7-tab + Plotly + Guide chart sweep under strict CSP across 375x812 & 1440x960
    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
    srv_lb, th_lb, base_lb = _start_threaded_uvicorn(expect_ready_statuses=(200,))
    browser_lb = CdpBrowser(base_lb, tmp_path / "chrome_lb")
    try:
        browser_lb.start()
        for vp in viewports:
            browser_lb.set_viewport(vp)
            browser_lb.goto("/#overview", reload=True)
            browser_lb.assert_clean(f"loopback boot {vp.width}x{vp.height}")

            for tab_id, expect_plotly in (
                ("overview", True),
                ("accounts", False),
                ("portfolios", True),
                ("projections", True),
                ("reports", False),
                ("guides", False),
                ("settings", False),
            ):
                browser_lb.eval_js(
                    f"document.querySelector('[data-app-tab=\"{tab_id}\"]').click()"
                )
                browser_lb.wait_idle()
                if expect_plotly:
                    browser_lb.wait_for(
                        "document.querySelectorAll('.js-plotly-plot svg.main-svg').length > 0",
                        timeout_s=20.0,
                        desc=f"Plotly SVG render on {tab_id} at {vp.width}x{vp.height}",
                    )
                if tab_id == "guides":
                    has_guide_btn = bool(
                        browser_lb.eval_js(
                            "Boolean(document.querySelector('[data-open-guide-slug]'))"
                        )
                    )
                    if has_guide_btn:
                        browser_lb.eval_js(
                            "document.querySelector('[data-open-guide-slug]').click()"
                        )
                        browser_lb.wait_idle()
                        browser_lb.wait_for(
                            "Boolean(document.querySelector('.guide-article-body'))",
                            timeout_s=15.0,
                            desc=f"Guide reader open at {vp.width}x{vp.height}",
                        )
                if tab_id == "settings":
                    browser_lb.wait_for(
                        "Boolean(document.getElementById('network-bind-mode-select'))",
                        timeout_s=10.0,
                        desc="Settings network controls rendered",
                    )
                    hint_box = browser_lb.eval_js(
                        """(() => {
                            const r = document.getElementById('network-passcode-hint').getBoundingClientRect();
                            return { w: Math.round(r.width), h: Math.round(r.height) };
                        })()"""
                    )
                    assert hint_box["w"] >= 200 and hint_box["h"] <= 95, (
                        f"Network Access text crushed at {vp.width}x{vp.height}: {hint_box}"
                    )

                metrics = browser_lb.eval_js(
                    """(() => ({
                        scrollWidth: document.documentElement.scrollWidth,
                        innerWidth: window.innerWidth,
                        cspViolations: window.__wcCspViolations || [],
                    }))()"""
                )
                assert metrics["cspViolations"] == [], (
                    f"CSP violations on {tab_id} ({vp.width}x{vp.height}): {metrics['cspViolations']}"
                )
                assert int(metrics["scrollWidth"]) <= vp.width, (
                    f"Horizontal overflow on {tab_id} ({vp.width}x{vp.height}): "
                    f"scrollWidth={metrics['scrollWidth']} > {vp.width}"
                )
                browser_lb.assert_clean(f"tab {tab_id} {vp.width}x{vp.height}")
    finally:
        browser_lb.close()
        srv_lb.should_exit = True
        th_lb.join(timeout=5.0)

    # Part B: Non-loopback passcode unlock + regeneration invalidation flow across 375x812 & 1440x960
    monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
    srv_nl, th_nl, base_nl = _start_threaded_uvicorn(expect_ready_statuses=(401,))
    try:
        for vp in viewports:
            network_access.reset_unlock_rate_limiter()
            passcode, _, _ = secrets_store.get_network_access_credentials_record()
            browser_nl = CdpBrowser(base_nl, tmp_path / f"chrome_nl_{vp.width}")
            try:
                browser_nl.start()
                browser_nl.set_viewport(vp)
                browser_nl.goto("/", wait_ready=False)
                browser_nl.wait_for(
                    "document.readyState === 'complete' && Boolean(document.getElementById('eb-unlock-form'))",
                    timeout_s=15.0,
                    desc=f"Unlock form ready at {vp.width}x{vp.height}",
                )
                unlock_metrics = browser_nl.eval_js(
                    """(() => ({
                        scrollWidth: document.documentElement.scrollWidth,
                        cspViolations: window.__wcCspViolations || [],
                        inputType: document.getElementById('eb-unlock-passcode-input').type,
                    }))()"""
                )
                assert unlock_metrics["cspViolations"] == []
                assert unlock_metrics["inputType"] == "password"
                assert int(unlock_metrics["scrollWidth"]) <= vp.width
                browser_nl.assert_clean(f"unlock load {vp.width}x{vp.height}")

                # Toggle Show / Hide passcode button
                browser_nl.eval_js(
                    "document.getElementById('btn-eb-unlock-toggle-visibility').click()"
                )
                assert (
                    browser_nl.eval_js(
                        "document.getElementById('eb-unlock-passcode-input').type"
                    )
                    == "text"
                )
                browser_nl.eval_js(
                    "document.getElementById('btn-eb-unlock-toggle-visibility').click()"
                )
                assert (
                    browser_nl.eval_js(
                        "document.getElementById('eb-unlock-passcode-input').type"
                    )
                    == "password"
                )

                # Invalid passcode displays inline alert without CSP or JS errors
                with browser_nl.allow_http_errors(statuses=[401], url_contains="/api/auth/unlock"):
                    browser_nl.eval_js(
                        """(() => {
                            const inp = document.getElementById('eb-unlock-passcode-input');
                            inp.value = 'WRONG-PASS-CODE';
                            document.getElementById('btn-eb-unlock-submit').click();
                        })()"""
                    )
                    browser_nl.wait_for(
                        "!document.getElementById('eb-unlock-error').hidden",
                        timeout_s=10.0,
                        desc="Invalid passcode error alert visible",
                    )
                err_msg = browser_nl.eval_js(
                    "document.getElementById('eb-unlock-error').textContent"
                )
                assert "Invalid access passcode" in err_msg

                # Valid passcode unlocks session cookie (`HttpOnly` hidden from `document.cookie`) and loads app
                browser_nl.eval_js(
                    f"""(() => {{
                        const inp = document.getElementById('eb-unlock-passcode-input');
                        inp.value = {json.dumps(passcode)};
                        document.getElementById('btn-eb-unlock-submit').click();
                    }})()"""
                )
                browser_nl.wait_for(
                    "Boolean(window.WC) && Boolean(document.getElementById('dashboard-grid')) "
                    "&& document.getElementById('dashboard-grid').children.length > 0",
                    timeout_s=30.0,
                    desc=f"Authenticated dashboard ready at {vp.width}x{vp.height}",
                )
                browser_nl.wait_idle()
                browser_nl._dismiss_onboarding_if_open()
                assert "eb_access_session" not in str(browser_nl.eval_js("document.cookie"))
                assert browser_nl.eval_js("window.__wcCspViolations || []") == []
                browser_nl.assert_clean(f"post-unlock dashboard {vp.width}x{vp.height}")

                # Navigate to Settings and regenerate passcode -> session cookie invalidated on reload
                browser_nl.eval_js(
                    "document.querySelector('[data-app-tab=\"settings\"]').click()"
                )
                browser_nl.wait_idle()
                browser_nl.eval_js(
                    "document.getElementById('btn-network-passcode-regenerate').click()"
                )
                browser_nl.wait_for(
                    "document.getElementById('network-passcode-display').type === 'text'",
                    timeout_s=10.0,
                    desc="Regenerated passcode revealed",
                )
                browser_nl.assert_clean(f"post-regenerate {vp.width}x{vp.height}")

                browser_nl.goto("/", wait_ready=False, reload=True)
                browser_nl.wait_for(
                    "Boolean(document.getElementById('eb-unlock-form'))",
                    timeout_s=15.0,
                    desc="Reload after passcode regeneration returns to unlock prompt",
                )
                assert browser_nl.eval_js("window.__wcCspViolations || []") == []
                browser_nl.assert_clean(f"re-locked after regenerate {vp.width}x{vp.height}")
            finally:
                browser_nl.close()
    finally:
        srv_nl.should_exit = True
        th_nl.join(timeout=5.0)


def test_docker_first_run_unlock_initializes_secrets_and_logs_readiness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Verifies that a fresh Docker / standalone ASGI startup:
      1. Logs a non-secret readiness message pointing to `http://127.0.0.1:8080`,
         `~/.ebenezer/secrets.json`, and `docker compose down`.
      2. Initializes `<data_dir>/secrets.json` (`0o600` on POSIX) upon the first unauthenticated
         non-loopback `GET /` (Docker bridge `172.17.0.2`), renders Docker lookup guidance on the
         unlock page without leaking the passcode, and unlocks immediately with that passcode.
    """
    data_dir = tmp_path / "docker_first_run"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")
    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
    network_access.reset_unlock_rate_limiter()
    network_access.set_active_listener_binding(None, None)

    secrets_path = data_dir / "secrets.json"
    assert not secrets_path.exists()

    async def _run_check() -> None:
        with caplog.at_level(logging.INFO, logger="uvicorn.error"):
            async with lifespan(app):
                pass
        assert any(
            "http://127.0.0.1:8080" in rec.message
            and "--print-passcode" in rec.message
            and "~/.ebenezer/secrets.json" in rec.message
            and "docker compose down" in rec.message
            for rec in caplog.records
        )

        # First unauthenticated Docker bridge GET / initializes secrets.json and renders Docker guidance
        async with _make_scoped_client(("172.17.0.2", 52010), base_url="http://127.0.0.1:8080") as client:
            r_prompt = await client.get("/")
            assert r_prompt.status_code == 200
            assert secrets_path.is_file()
            if sys.platform != "win32":
                assert (secrets_path.lstat().st_mode & 0o777) == 0o600
            persisted_passcode, _, _ = secrets_store.get_network_access_credentials_record(data_dir=data_dir)
            assert "--print-passcode" in r_prompt.text
            assert "~/.ebenezer/secrets.json" in r_prompt.text
            assert "Network Access &amp; Passcode" in r_prompt.text
            assert persisted_passcode not in r_prompt.text
            assert all(persisted_passcode not in rec.message for rec in caplog.records)

            r_unlock = await client.post("/api/auth/unlock", json={"passcode": persisted_passcode})
            assert r_unlock.status_code == 200
            assert r_unlock.json() == {"authenticated": True}
            assert (await client.get("/api/state/revision")).status_code == 200

    asyncio.run(_run_check())
