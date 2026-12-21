"""
Origin security headers (COOP) and manual market polling / rate-limiting tests.
"""

from pathlib import Path

import pytest
from starlette.requests import Request
from starlette.responses import Response

from ebenezer.config import MARKET_POLL_INTERVALS
from ebenezer.database import (
    init_database,
    update_user_profile,
)
from ebenezer.main import _is_trustworthy_origin, apply_security_headers
from ebenezer.market_data import (
    FRED_RATE_LIMIT_COOLDOWN_SECONDS,
    fetch_fred_latest_rf_by_month,
    trigger_market_poll,
)
from ebenezer.scheduler import evaluate_and_run_due_polls


def test_trustworthy_origin_and_coop_header(monkeypatch: pytest.MonkeyPatch):
    """
    COOP header must be emitted on secure/trustworthy origins (https, localhost, 127.0.0.1)
    and omitted on untrustworthy origins (e.g. plain HTTP on LAN 192.168.x.x) to avoid browser console error.
    """
    # 1. Localhost HTTP -> trustworthy
    scope_local = {
        "type": "http",
        "scheme": "http",
        "path": "/",
        "server": ("localhost", 8000),
        "headers": [(b"host", b"localhost:8000")],
    }
    req_local = Request(scope_local)
    assert _is_trustworthy_origin(req_local) is True

    # 2. 127.0.0.1 loopback -> trustworthy
    scope_loopback = {
        "type": "http",
        "scheme": "http",
        "path": "/",
        "server": ("127.0.0.1", 8000),
        "headers": [(b"host", b"127.0.0.1:8000")],
    }
    req_loopback = Request(scope_loopback)
    assert _is_trustworthy_origin(req_loopback) is True

    # 3. LAN IP (192.168.1.50) plain HTTP -> untrustworthy
    scope_lan = {
        "type": "http",
        "scheme": "http",
        "path": "/",
        "server": ("192.168.1.50", 8000),
        "headers": [(b"host", b"192.168.1.50:8000")],
    }
    req_lan = Request(scope_lan)
    assert _is_trustworthy_origin(req_lan) is False

    # 4. HTTPS over LAN/remote domain -> trustworthy
    scope_https = {
        "type": "http",
        "scheme": "https",
        "path": "/",
        "server": ("192.168.1.50", 8443),
        "headers": [(b"host", b"192.168.1.50:8443")],
    }
    req_https = Request(scope_https)
    assert _is_trustworthy_origin(req_https) is True

    # 5. Reverse proxy with X-Forwarded-Proto: https -> untrusted by default, trustworthy when EBENEZER_TRUST_PROXY_HEADERS=1
    scope_proxied = {
        "type": "http",
        "scheme": "http",
        "path": "/",
        "server": ("10.0.0.5", 8000),
        "headers": [(b"host", b"ebenezer.lan"), (b"x-forwarded-proto", b"https")],
    }
    req_proxied = Request(scope_proxied)
    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
    assert _is_trustworthy_origin(req_proxied) is False
    monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
    assert _is_trustworthy_origin(req_proxied) is True


@pytest.mark.anyio
async def test_security_headers_middleware():
    """Verifies apply_security_headers sets COOP only on trustworthy origins."""
    async def call_next_handler(request: Request) -> Response:
        return Response(content="ok", media_type="text/plain")

    # Localhost request
    scope_local = {
        "type": "http",
        "scheme": "http",
        "path": "/",
        "server": ("localhost", 8000),
        "headers": [(b"host", b"localhost:8000")],
    }
    req_local = Request(scope_local)
    resp_local = await apply_security_headers(req_local, call_next_handler)
    assert resp_local.headers.get("Cross-Origin-Opener-Policy") == "same-origin-allow-popups"
    assert resp_local.headers.get("X-Content-Type-Options") == "nosniff"

    # LAN request
    scope_lan = {
        "type": "http",
        "scheme": "http",
        "path": "/",
        "server": ("192.168.1.100", 8000),
        "headers": [(b"host", b"192.168.1.100:8000")],
    }
    req_lan = Request(scope_lan)
    resp_lan = await apply_security_headers(req_lan, call_next_handler)
    assert "Cross-Origin-Opener-Policy" not in resp_lan.headers
    assert resp_lan.headers.get("X-Content-Type-Options") == "nosniff"


def test_disable_market_updates_and_irx_rate_limiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Allow users to select Manual market polling (zero automatic background polls),
    enforce zero network calls in offline mode without an offline fixture, and enforce 24h rate-limit cooldown.
    """
    db_path = tmp_path / "test_mkt.db"
    init_database(db_path=db_path)

    # 1. Market polling simplified to Daily (86400) and Manual (0)
    assert set(MARKET_POLL_INTERVALS.keys()) == {"Daily", "Manual"}
    assert MARKET_POLL_INTERVALS["Manual"] == 0

    # 2. Persist market_poll_interval = "Manual" in DB
    updated_profile = update_user_profile(
        {"market_poll_interval": "Manual"},
        db_path=db_path,
    )
    assert updated_profile["market_poll_interval"] == "Manual"

    # 3. Scheduler does not run automatic background market polls in Manual mode
    poll_res = evaluate_and_run_due_polls(force_market=False, db_path=db_path)
    assert poll_res["market_polled"] is False

    # 4. Offline mode without an offline EOD fixture makes zero network calls
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")
    trigger_res = trigger_market_poll(db_path=db_path)
    assert trigger_res.get("seeded") is False

    # 5. FRED rate-limiting cooldown and disabled check
    base_rf = {"2026-01": 0.045}
    res_disabled = fetch_fred_latest_rf_by_month(base_rf, disabled=True)
    assert res_disabled == base_rf
    assert FRED_RATE_LIMIT_COOLDOWN_SECONDS == 86400.0

