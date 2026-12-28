"""Tests for `POST /api/server/restart` (loopback + authenticated remote) and loopback-only `POST /api/server/stop` controls."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple

from fastapi.testclient import TestClient
import pytest

from ebenezer import desktop
from ebenezer.main import app
from ebenezer.network_access import (
    AUTH_SESSION_COOKIE_NAME,
    issue_session_cookie_token,
)
from ebenezer.server_control import (
    SERVER_BOOT_ID,
    clear_desktop_lifecycle_handlers,
    record_windowless_startup_failure,
    register_desktop_lifecycle_handlers,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, Any]]:
    req_headers = {"Accept": "application/json", **(headers or {})}
    req = urllib.request.Request(url, headers=req_headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=3.0) as resp:
            body = resp.read().decode("utf-8")
            return int(resp.status), json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        return int(exc.code), json.loads(body) if body.strip() else {}


def _wait_for_live_instance(
    proc: subprocess.Popen[str],
    data_dir: Path,
    *,
    timeout_s: float = 15.0,
) -> desktop.RuntimeInstanceInfo:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2.0)
            raise AssertionError(
                f"Desktop subprocess exited early (rc={proc.returncode}).\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        info = desktop.read_runtime_instance_file(data_dir)
        if info is not None and desktop.probe_ebenezer_revision(info.browser_url, timeout=0.5):
            return info
        time.sleep(0.05)
    raise AssertionError(f"Desktop subprocess did not become ready within {timeout_s}s.")


def _terminate_pid_safely(pid: Optional[int], data_dir: Path) -> None:
    if pid is None or pid <= 0:
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        lock = desktop.SingleInstanceLock(data_dir)
        if lock.try_acquire():
            lock.release()
            return
        time.sleep(0.05)
    with contextlib.suppress(ProcessLookupError, OSError):
        os.kill(pid, signal.SIGKILL)


def test_server_control_capabilities_and_security_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_desktop_lifecycle_handlers()
    client = TestClient(app)

    # 1. `/api/state/revision` exposes canonical `server_boot_id`
    rev_resp = client.get("/api/state/revision")
    assert rev_resp.status_code == 200
    assert rev_resp.json()["server_boot_id"] == SERVER_BOOT_ID

    # 2. Externally managed runtime (Docker / standalone uvicorn) reports disabled controls and 409
    net_unmanaged = client.get("/api/network-access")
    assert net_unmanaged.status_code == 200
    ctrl_unmanaged = net_unmanaged.json()["server_control"]
    assert ctrl_unmanaged["managed_by_desktop"] is False
    assert ctrl_unmanaged["is_local_request"] is True
    assert ctrl_unmanaged["can_restart"] is False
    assert ctrl_unmanaged["can_stop"] is False
    assert ctrl_unmanaged["server_boot_id"] == SERVER_BOOT_ID

    assert client.post("/api/server/restart").status_code == 409
    assert client.post("/api/server/stop").status_code == 409

    # 3. Registered desktop lifecycle handlers enable controls on direct loopback only
    calls: list[str] = []
    allow_trigger = {"ok": True}

    def fake_stop() -> bool:
        if not allow_trigger["ok"]:
            return False
        calls.append("stop")
        return True

    def fake_restart() -> bool:
        if not allow_trigger["ok"]:
            return False
        calls.append("restart")
        return True

    register_desktop_lifecycle_handlers(stop_fn=fake_stop, restart_fn=fake_restart)
    try:
        net_managed = client.get("/api/network-access")
        assert net_managed.status_code == 200
        ctrl_managed = net_managed.json()["server_control"]
        assert ctrl_managed["managed_by_desktop"] is True
        assert ctrl_managed["is_local_request"] is True
        assert ctrl_managed["can_restart"] is True
        assert ctrl_managed["can_stop"] is True

        # Cross-origin browser request blocked by security middleware (403) before reaching handler
        csrf_resp = client.post(
            "/api/server/stop",
            headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        assert csrf_resp.status_code == 403
        assert calls == []

        # Non-loopback unauthenticated session blocked (401); authenticated session allows restart (202) but blocks stop/logs/mcp (403)
        monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
        assert client.post("/api/server/restart").status_code == 401
        assert client.post("/api/server/stop").status_code == 401
        assert calls == []

        token = issue_session_cookie_token()
        remote_headers = {"Cookie": f"{AUTH_SESSION_COOKIE_NAME}={token}"}
        net_remote = client.get("/api/network-access", headers=remote_headers)
        assert net_remote.status_code == 200
        ctrl_remote = net_remote.json()["server_control"]
        assert ctrl_remote["is_local_request"] is False
        assert ctrl_remote["can_restart"] is True
        assert ctrl_remote["can_stop"] is False
        assert ctrl_remote["can_view_logs"] is False
        assert ctrl_remote["diagnostic_log_path"] is None
        assert ctrl_remote["mcp_setup"] is None

        assert client.post("/api/server/stop", headers=remote_headers).status_code == 403
        assert client.get("/api/diagnostics/log", headers=remote_headers).status_code == 403
        assert calls == []

        remote_csrf_restart = client.post(
            "/api/server/restart",
            headers={**remote_headers, "Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        assert remote_csrf_restart.status_code == 403
        assert calls == []

        remote_restart_resp = client.post("/api/server/restart", headers=remote_headers)
        assert remote_restart_resp.status_code == 202
        assert remote_restart_resp.json()["accepted"] is True
        assert remote_restart_resp.json()["action"] == "restart"
        assert calls == ["restart"]
        calls.clear()

        # Direct loopback succeeds (202 Accepted) and duplicate trigger returns 409 Conflict
        monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
        restart_resp = client.post("/api/server/restart")
        assert restart_resp.status_code == 202
        assert restart_resp.headers.get("cache-control") == "no-store"
        assert restart_resp.json()["accepted"] is True
        assert restart_resp.json()["action"] == "restart"
        assert restart_resp.json()["previous_boot_id"] == SERVER_BOOT_ID
        assert calls == ["restart"]

        stop_resp = client.post("/api/server/stop")
        assert stop_resp.status_code == 202
        assert stop_resp.json()["accepted"] is True
        assert stop_resp.json()["action"] == "stop"
        assert calls == ["restart", "stop"]

        allow_trigger["ok"] = False
        assert client.post("/api/server/restart").status_code == 409
        assert client.post("/api/server/stop").status_code == 409
    finally:
        clear_desktop_lifecycle_handlers()


def test_live_desktop_server_restart_and_stop_end_to_end(tmp_path: Path) -> None:
    """
    Launches a real `python -m ebenezer` process, triggers `POST /api/server/restart` to verify
    clean WAL shutdown + detached source-module respawn onto the same port with a new `server_boot_id`,
    then triggers `POST /api/server/stop` to verify clean exit and lock release.
    """
    data_dir = tmp_path / "live_server_control"
    env = os.environ.copy()
    env["EBENEZER_DATA_DIR"] = str(data_dir)
    env["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
    env.pop("EBENEZER_DB_PATH", None)
    env.pop("EBENEZER_SNAPSHOT_PATH", None)
    env.pop("HOST", None)
    env.pop("PORT", None)

    proc = subprocess.Popen(
        [sys.executable, "-m", "ebenezer", "--port", "0", "--no-browser"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    restarted_pid: Optional[int] = None
    try:
        info1 = _wait_for_live_instance(proc, data_dir)
        st_net, net1 = _http_json(f"{info1.browser_url}/api/network-access")
        assert st_net == 200
        assert net1["server_control"]["can_restart"] is True
        assert net1["server_control"]["can_stop"] is True

        st_rev1, rev1 = _http_json(f"{info1.browser_url}/api/state/revision")
        assert st_rev1 == 200
        boot_id_1 = str(rev1["server_boot_id"])
        assert boot_id_1

        # Trigger 1-click Restart Server
        st_rst, rst_body = _http_json(
            f"{info1.browser_url}/api/server/restart",
            method="POST",
            headers={"Origin": info1.browser_url, "Sec-Fetch-Site": "same-origin"},
        )
        assert st_rst == 202
        assert rst_body["previous_boot_id"] == boot_id_1

        # Original process exits cleanly (rc == 0)
        assert proc.wait(timeout=10.0) == 0

        # Wait for detached restarted server on the same port with new PID and new boot_id
        info2: Optional[desktop.RuntimeInstanceInfo] = None
        boot_id_2 = ""
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            cand = desktop.read_runtime_instance_file(data_dir)
            if cand is not None and cand.pid != info1.pid:
                restarted_pid = cand.pid
                with contextlib.suppress(Exception):
                    code, rev2 = _http_json(f"{cand.browser_url}/api/state/revision")
                    if code == 200 and rev2.get("server_boot_id") and rev2["server_boot_id"] != boot_id_1:
                        info2 = cand
                        boot_id_2 = str(rev2["server_boot_id"])
                        break
            time.sleep(0.05)

        assert info2 is not None, "Restarted desktop server did not come online within 15s"
        assert info2.pid != info1.pid
        assert info2.port == info1.port
        assert boot_id_2 != boot_id_1

        # Trigger Stop Server on the restarted instance
        st_stop, stop_body = _http_json(
            f"{info2.browser_url}/api/server/stop",
            method="POST",
            headers={"Origin": info2.browser_url, "Sec-Fetch-Site": "same-origin"},
        )
        assert st_stop == 202
        assert stop_body["action"] == "stop"

        # Wait for single-instance lock release and runtime_instance.json cleanup
        stop_deadline = time.monotonic() + 10.0
        lock_released = False
        while time.monotonic() < stop_deadline:
            lk = desktop.SingleInstanceLock(data_dir)
            if lk.try_acquire():
                lk.release()
                lock_released = True
                break
            time.sleep(0.05)

        assert lock_released is True
        assert desktop.read_runtime_instance_file(data_dir) is None
        restarted_pid = None
    finally:
        if proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5.0)
        _terminate_pid_safely(restarted_pid, data_dir)


def test_main_entrypoint_records_startup_failure_log_and_rejects_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "startup_err_data"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setattr(sys, "stderr", None)

    try:
        raise RuntimeError("simulated syntax or import failure")
    except RuntimeError as exc:
        log_path = record_windowless_startup_failure(exc)

    assert log_path is not None
    assert log_path == data_dir / "logs" / "launcher-stderr.log"
    content = log_path.read_text(encoding="utf-8")
    assert "simulated syntax or import failure" in content
    first_line = content.splitlines()[0]
    assert first_line.endswith("Z CRITICAL [ebenezer.launcher] Startup failure:")
    if sys.platform != "win32":
        assert stat.S_IMODE(log_path.stat().st_mode) == 0o600

    # Symlinked data_dir must be refused cleanly
    if sys.platform != "win32":
        sym_dir = tmp_path / "symlink_data"
        sym_dir.symlink_to(data_dir)
        monkeypatch.setenv("EBENEZER_DATA_DIR", str(sym_dir))
        assert record_windowless_startup_failure(ValueError("blocked")) is None


def test_diagnostics_log_endpoint_loopback_guard_redaction_and_cli_log_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "diag_log_data"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
    client = TestClient(app)

    # 1. Empty state before any entries exist
    empty_resp = client.get("/api/diagnostics/log?lines=50")
    assert empty_resp.status_code == 200
    assert empty_resp.headers.get("cache-control") == "no-store"
    empty_json = empty_resp.json()
    expected_log_path = str(data_dir / "logs" / "ebenezer.log")
    assert empty_json["log_path"] == expected_log_path
    assert empty_json["line_count"] == 0
    assert "No diagnostic log entries recorded yet" in empty_json["content"]

    # 2. Populate ebenezer.log + launcher-stderr.log with credentials that must be scrubbed
    logs_dir = data_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "ebenezer.log").write_text(
        "2026-12-21T08:00:00Z INFO [ebenezer] Syncing https://user1:MySecretPass99@beta-bridge.simplefin.org/simplefin/accounts\n"
        "2026-12-21T08:00:01Z ERROR [ebenezer] Claim failed for https://bridge.simplefin.org/simplefin/claim/ SuperTokenXYZ\n"
        "2026-12-21T08:00:02Z INFO [ebenezer] Server ready on http://127.0.0.1:8080\n",
        encoding="utf-8",
    )
    (logs_dir / "launcher-stderr.log").write_text(
        "Traceback: RuntimeError at https://admin:TopSecret77@internal.local/path\n",
        encoding="utf-8",
    )

    resp = client.get("/api/diagnostics/log?lines=25")
    assert resp.status_code == 200
    body = resp.json()
    assert body["log_path"] == expected_log_path
    assert body["stderr_log_path"] == str(logs_dir / "launcher-stderr.log")
    assert body["line_count"] == 4
    assert "Server ready on http://127.0.0.1:8080" in body["content"]
    assert "--- launcher-stderr.log ---" in body["content"]
    assert "MySecretPass99" not in body["content"]
    assert "TopSecret77" not in body["content"]

    # Attachment download mode (`?download=1`)
    dl_resp = client.get("/api/diagnostics/log?lines=25&download=1")
    assert dl_resp.status_code == 200
    assert dl_resp.headers.get("cache-control") == "no-store"
    assert 'attachment; filename="ebenezer-diagnostic.log"' in (
        dl_resp.headers.get("content-disposition") or ""
    )
    assert "MySecretPass99" not in dl_resp.text
    assert "Server ready on http://127.0.0.1:8080" in dl_resp.text

    # Loopback `/api/network-access` exposes `diagnostic_log_path` & `can_view_logs: True`
    net_local = client.get("/api/network-access").json()["server_control"]
    assert net_local["can_view_logs"] is True
    assert net_local["diagnostic_log_path"] == expected_log_path

    # 3. Non-loopback authenticated session: hides host path (`None`) and blocks `/api/diagnostics/log` (`403`)
    monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
    token = issue_session_cookie_token()
    remote_headers = {"Cookie": f"{AUTH_SESSION_COOKIE_NAME}={token}"}
    net_remote = client.get("/api/network-access", headers=remote_headers).json()["server_control"]
    assert net_remote["can_view_logs"] is False
    assert net_remote["diagnostic_log_path"] is None
    assert client.get("/api/diagnostics/log", headers=remote_headers).status_code == 403
    assert client.get("/api/diagnostics/log?download=1", headers=remote_headers).status_code == 403

    # 4. `python -m ebenezer --log-path` prints exact path and exits 0 even while SingleInstanceLock is held
    held_lock = desktop.SingleInstanceLock(data_dir)
    assert held_lock.try_acquire() is True
    try:
        cli_out = io.StringIO()
        monkeypatch.setattr(sys, "stdout", cli_out)
        rc = desktop.main(["--log-path"])
        assert rc == 0
        assert cli_out.getvalue().strip() == expected_log_path
    finally:
        held_lock.release()
