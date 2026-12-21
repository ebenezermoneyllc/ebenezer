"""
Hermetic Desktop Launcher & Single-Instance Lock Oracles (`ebenezer/desktop.py` & `ebenezer/__main__.py`):
  1. Cross-OS `SingleInstanceLock` (`fcntl.flock` multi-process contention, normal & `SIGKILL` release,
     non-inheritable FD across child processes, `0o700`/`0o600` POSIX modes, symlink rejection, and
     deterministic Windows `msvcrt.locking` `LK_NBLCK`/`LK_UNLCK` unit coverage).
  2. `0o600` `runtime_instance.json` schema, host-to-URL mapping (`0.0.0.0` -> `127.0.0.1`, `::` -> `[::1]`,
     IPv6 brackets, Tailscale IPv4), PID-checked removal, and tampered-URL security rejection.
  3. Stale-lock & corrupt-metadata recovery after crash/power loss.
  4. Live-instance `< 2.0 s` handoff (proxy-bypassed `/api/state/revision` probe, `--no-browser` vs.
     browser-opener invocation, mid-startup retry, mid-window lock release, and hung-holder exit `1`).
  5. Default `127.0.0.1:8080` binding, occupied-port ephemeral fallback (`0`-EOD cold-boot `HTTP 200`),
     and Win32 `SO_EXCLUSIVEADDRUSE` (zero `SO_REUSEADDR`) socket configuration.
  6. Readiness browser polling, `HTTP 409` `DatabaseVersionError` upgrade-page readiness & handoff, and
     windowless (`sys.stdout = None`, `sys.stderr = None`) live desktop execution.
  7. Live `python -m ebenezer --no-browser` subprocess `SIGTERM` and `SIGINT` exit `0`,
     `runtime_instance.json` cleanup under held lock, and `PRAGMA wal_checkpoint(TRUNCATE)` `0`-byte `.db-wal`
     verification with persisted writes intact.
"""

from __future__ import annotations

import contextlib
import errno
import http.server
import json
import os
from pathlib import Path
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import pytest
import uvicorn

from ebenezer.config import APP_VERSION
from ebenezer.database import get_db_connection, init_database
import ebenezer.__main__ as wc_cli_entry
import ebenezer.desktop as desktop
from ebenezer.logging_setup import close_diagnostic_file_handlers
import ebenezer.main as wc_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def _hermetic_subprocess_env(data_dir: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["EBENEZER_DATA_DIR"] = str(data_dir)
    env.pop("EBENEZER_DB_PATH", None)
    env["EBENEZER_SNAPSHOT_PATH"] = str(data_dir / "dashboard_snapshot.json")
    env["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
    env["EBENEZER_OFFLINE_EOD_PATH"] = ""
    env["EBENEZER_DISABLE_BACKGROUND_POLLING"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env.pop("HOST", None)
    env.pop("PORT", None)
    return env


def _http_json_request(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 5.0,
) -> Tuple[int, Dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    body_bytes: Optional[bytes] = None
    if payload is not None:
        body_bytes = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8")
            return int(exc.code), json.loads(raw) if raw else {}
        finally:
            exc.close()


def _wait_for_live_desktop_instance(
    proc: subprocess.Popen[str],
    data_dir: Path,
    *,
    timeout_s: float = 12.0,
) -> desktop.RuntimeInstanceInfo:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            out, err = proc.communicate(timeout=2.0)
            raise AssertionError(
                f"Desktop subprocess exited prematurely with code {rc}:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        info = desktop.read_runtime_instance_file(data_dir)
        if info is not None and desktop.probe_ebenezer_revision(info.browser_url, timeout=0.5):
            return info
        time.sleep(0.05)
    proc.kill()
    out, err = proc.communicate(timeout=2.0)
    raise AssertionError(
        f"Timed out waiting for desktop instance readiness in {data_dir}:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    )


def _terminate_proc_safely(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# Group 1: Cross-OS Lock Semantics & Symlink / Permission Hardening
# ---------------------------------------------------------------------------


def test_posix_single_instance_lock_multiprocess_contention_sigkill_and_fd_inheritance(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "lock_data"
    holder_script = (
        "import sys, time\n"
        "from ebenezer.desktop import SingleInstanceLock\n"
        "lk = SingleInstanceLock(sys.argv[1])\n"
        "assert lk.try_acquire() is True\n"
        "sys.stdout.write('LOCKED\\n'); sys.stdout.flush()\n"
        "if sys.argv[2] == 'wait_stdin':\n"
        "    sys.stdin.readline()\n"
        "    lk.release()\n"
        "else:\n"
        "    time.sleep(30.0)\n"
    )
    env = _hermetic_subprocess_env(data_dir)

    # 1. Contention while held + immediate release on normal exit
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_script, str(data_dir), "wait_stdin"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "LOCKED"

        contender = desktop.SingleInstanceLock(data_dir)
        t0 = time.monotonic()
        assert contender.try_acquire() is False
        assert (time.monotonic() - t0) < 0.15
        assert contender.is_acquired is False

        if sys.platform != "win32":
            assert (data_dir.lstat().st_mode & 0o777) == 0o700
            assert ((data_dir / desktop.LOCK_FILENAME).lstat().st_mode & 0o777) == 0o600

        assert holder.stdin is not None
        holder.stdin.write("release\n")
        holder.stdin.flush()
        assert holder.wait(timeout=5.0) == 0
    finally:
        _terminate_proc_safely(holder)

    # Lock file remains on disk (never unlinked) and can be acquired immediately
    assert (data_dir / desktop.LOCK_FILENAME).is_file()
    parent_lock = desktop.SingleInstanceLock(data_dir)
    assert parent_lock.try_acquire() is True

    # Child process spawned while parent holds lock must NOT inherit the lock FD
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdout.write('UP\\n'); sys.stdout.flush(); sys.stdin.readline()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert sleeper.stdout is not None
        assert sleeper.stdout.readline().strip() == "UP"
        parent_lock.release()
        assert parent_lock.is_acquired is False

        # Even while `sleeper` is still running, another process can acquire `ebenezer.lock`
        probe_child = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from ebenezer.desktop import SingleInstanceLock; "
                "lk = SingleInstanceLock(sys.argv[1]); assert lk.try_acquire() is True; lk.release()",
                str(data_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe_child.returncode == 0, probe_child.stderr
    finally:
        _terminate_proc_safely(sleeper)

    # 2. Kernel releases flock immediately on SIGKILL crash
    crash_holder = subprocess.Popen(
        [sys.executable, "-c", holder_script, str(data_dir), "sleep"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert crash_holder.stdout is not None
        assert crash_holder.stdout.readline().strip() == "LOCKED"
        assert desktop.SingleInstanceLock(data_dir).try_acquire() is False
        crash_holder.kill()
        crash_holder.wait(timeout=5.0)
    finally:
        _terminate_proc_safely(crash_holder)

    after_kill = desktop.SingleInstanceLock(data_dir)
    assert after_kill.try_acquire() is True
    after_kill.release()
    after_kill.release()  # Idempotent second release


def test_windows_msvcrt_locking_unit_contract_and_symlink_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: List[Tuple[str, int, int]] = []
    locked_fds: set[int] = set()

    class _FakeMsvcrt:
        LK_NBLCK = 2
        LK_UNLCK = 0

        @staticmethod
        def locking(fd: int, mode: int, nbytes: int) -> None:
            pos = os.lseek(fd, 0, os.SEEK_CUR)
            calls.append(("lock" if mode == 2 else "unlock", pos, nbytes))
            if mode == 2:
                if locked_fds:
                    err = OSError(errno.EACCES, "Permission denied")
                    err.winerror = 33  # type: ignore[attr-defined]
                    raise err
                locked_fds.add(fd)
            elif mode == 0:
                locked_fds.discard(fd)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(desktop, "msvcrt", _FakeMsvcrt)

    win_dir = tmp_path / "win_data"
    lk1 = desktop.SingleInstanceLock(win_dir)
    assert lk1.try_acquire() is True
    assert lk1.try_acquire() is True  # Idempotent when already held
    assert calls == [("lock", 0, 1)]

    lk2 = desktop.SingleInstanceLock(win_dir)
    assert lk2.try_acquire() is False
    assert calls == [("lock", 0, 1), ("lock", 0, 1)]

    lk1.release()
    assert calls[-1] == ("unlock", 0, 1)
    assert lk2.try_acquire() is True
    lk2.release()

    # Symlink rejection on `<data_dir>`, `ebenezer.lock`, and `runtime_instance.json`
    monkeypatch.undo()
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)

    with pytest.raises(ValueError, match="symbolic link"):
        desktop.SingleInstanceLock(sym_dir).try_acquire()

    target_file = tmp_path / "outside.txt"
    target_file.write_text("x", encoding="utf-8")
    (real_dir / desktop.LOCK_FILENAME).symlink_to(target_file)
    with pytest.raises(ValueError, match="symlinked lock file"):
        desktop.SingleInstanceLock(real_dir).try_acquire()
    (real_dir / desktop.LOCK_FILENAME).unlink()

    sample_info = desktop.RuntimeInstanceInfo(
        pid=12345,
        bind_host="127.0.0.1",
        browser_url="http://127.0.0.1:8080",
        port=8080,
        started_at="2026-12-08T00:00:00Z",
    )
    (real_dir / desktop.RUNTIME_INSTANCE_FILENAME).symlink_to(target_file)
    with pytest.raises(ValueError, match="symlink"):
        desktop.write_runtime_instance_file(real_dir, sample_info)
    with pytest.raises(ValueError, match="symlink"):
        desktop.read_runtime_instance_file(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        desktop.remove_runtime_instance_file(real_dir)


# ---------------------------------------------------------------------------
# Group 2: `runtime_instance.json` Contract, URL Mapping & Security Guard
# ---------------------------------------------------------------------------


def test_runtime_instance_json_permissions_url_mapping_and_tampered_url_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify promoted `trust_proxy_headers_enabled` single-owner contract
    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)
    assert wc_main.trust_proxy_headers_enabled() is False
    for truthy in ("1", "true", "TRUE", " yes "):
        monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", truthy)
        assert wc_main.trust_proxy_headers_enabled() is True
    monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "0")
    assert wc_main.trust_proxy_headers_enabled() is False

    # Host-to-browser-URL canonical mapping
    assert desktop.build_browser_url("127.0.0.1", 8080) == "http://127.0.0.1:8080"
    assert desktop.build_browser_url("0.0.0.0", 8080) == "http://127.0.0.1:8080"
    assert desktop.build_browser_url("localhost", 9090) == "http://localhost:9090"
    assert desktop.build_browser_url("100.64.12.34", 8080) == "http://100.64.12.34:8080"
    assert desktop.build_browser_url("::1", 8080) == "http://[::1]:8080"
    assert desktop.build_browser_url("[::1]", 8080) == "http://[::1]:8080"
    assert desktop.build_browser_url("::", 8080) == "http://[::1]:8080"
    assert desktop.build_browser_url("[::]", 8080) == "http://[::1]:8080"
    assert desktop.build_browser_url("fd00::1234", 8181) == "http://[fd00::1234]:8181"

    # Malicious / tampered URLs must be rejected by both `validate_runtime_browser_url` and `open_browser_url`
    for bad_url in (
        "javascript:alert(1)",
        "file:///etc/passwd",
        "ftp://127.0.0.1:8080",
        "http://user:pass@127.0.0.1:8080",
        "http://token@127.0.0.1:8080",
        "http://127.0.0.1",
        "http://127.0.0.1:70000",
        "http://127.0.0.1:8080/api/backup/export",
        "http://127.0.0.1:8080?redirect=evil",
        "http://127.0.0.1:8080#frag",
        "http://127.0.0.1:8080\n",
        "http://127.0.0.1:8080 --evil",
    ):
        with pytest.raises(ValueError):
            desktop.validate_runtime_browser_url(bad_url, 8080)
        with pytest.raises(ValueError):
            desktop.open_browser_url(bad_url, opener=lambda _u: True)

    # Port mismatch against expected_port must also be rejected
    with pytest.raises(ValueError, match="expected port 8080"):
        desktop.validate_runtime_browser_url("http://127.0.0.1:9999", 8080)

    data_dir = tmp_path / "meta_dir"
    info = desktop.RuntimeInstanceInfo(
        pid=4242,
        bind_host="127.0.0.1",
        browser_url="http://127.0.0.1:8080",
        port=8080,
        started_at="2026-12-08T01:02:03Z",
    )
    written_path = desktop.write_runtime_instance_file(data_dir, info)
    assert written_path == data_dir / desktop.RUNTIME_INSTANCE_FILENAME
    if sys.platform != "win32":
        assert (written_path.lstat().st_mode & 0o777) == 0o600
    raw_dict = json.loads(written_path.read_text(encoding="utf-8"))
    assert set(raw_dict.keys()) == {"pid", "bind_host", "browser_url", "port", "started_at"}
    assert desktop.read_runtime_instance_file(data_dir) == info

    # Foreign PID must never delete an active owner's valid runtime_instance.json
    assert desktop.remove_runtime_instance_file(data_dir, expected_pid=9999) is False
    assert written_path.is_file()
    assert desktop.remove_runtime_instance_file(data_dir, expected_pid=4242) is True
    assert not written_path.exists()

    # Tampered URL on disk returns None from `read_runtime_instance_file` without crashing
    written_path.write_text(
        json.dumps(
            {
                "pid": 4242,
                "bind_host": "127.0.0.1",
                "browser_url": "file:///System/Applications/Calculator.app",
                "port": 8080,
                "started_at": "2026-12-08T01:02:03Z",
            }
        ),
        encoding="utf-8",
    )
    assert desktop.read_runtime_instance_file(data_dir) is None


# ---------------------------------------------------------------------------
# Group 3: Stale-Lock & Corrupt-Metadata Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stale_payload",
    [
        json.dumps(
            {
                "pid": 999991,
                "bind_host": "127.0.0.1",
                "browser_url": "http://127.0.0.1:59999",
                "port": 59999,
                "started_at": "2026-01-01T00:00:00Z",
            }
        ),
        '{"pid": 888, "browser_url": "http://127.0.0.1:8080", TRUNCATED',
    ],
)
def test_stale_lock_and_corrupt_metadata_recovery(tmp_path: Path, stale_payload: str) -> None:
    data_dir = tmp_path / "stale_case"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / desktop.LOCK_FILENAME).write_bytes(b"")
    meta_file = data_dir / desktop.RUNTIME_INSTANCE_FILENAME
    meta_file.write_text(stale_payload, encoding="utf-8")

    observed_during_run: List[desktop.RuntimeInstanceInfo] = []

    class _ImmediateExitServer(uvicorn.Server):
        def run(self, sockets: Optional[List[socket.socket]] = None) -> None:
            info = desktop.read_runtime_instance_file(data_dir)
            assert info is not None
            observed_during_run.append(info)
            for s in sockets or []:
                assert s.fileno() >= 0

    try:
        rc = desktop.run_desktop(
            host="127.0.0.1",
            port=0,
            no_browser=True,
            data_dir=data_dir,
            server_factory=lambda cfg, _ev: _ImmediateExitServer(cfg),
        )
    finally:
        close_diagnostic_file_handlers()

    assert rc == 0
    assert len(observed_during_run) == 1
    assert observed_during_run[0].pid == os.getpid()
    assert observed_during_run[0].port > 0
    assert not meta_file.exists()
    log_text = (data_dir / "logs" / "ebenezer.log").read_text(encoding="utf-8")
    assert "Recovered stale runtime_instance.json" in log_text


# ---------------------------------------------------------------------------
# Group 4: Live-Instance Handoff (`<= 2.0 s`), Mid-Boot Retry & Hung-Holder Safety
# ---------------------------------------------------------------------------


def test_live_instance_handoff_proxy_bypass_midboot_retry_and_hung_holder_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "handoff_data"
    env = _hermetic_subprocess_env(data_dir)

    primary = subprocess.Popen(
        [sys.executable, "-m", "ebenezer", "--no-browser", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        primary_info = _wait_for_live_desktop_instance(primary, data_dir)

        # 1. In-process handoff with poisoned HTTP_PROXY proves ProxyHandler({}) bypasses proxies
        #    and invokes browser opener once within < 2.0 s.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        opened_urls: List[str] = []
        t0 = time.monotonic()
        try:
            rc_handoff = desktop.run_desktop(
                data_dir=data_dir,
                no_browser=False,
                browser_opener=lambda u: (opened_urls.append(u), True)[1],
            )
        finally:
            close_diagnostic_file_handlers()
        elapsed = time.monotonic() - t0
        assert rc_handoff == 0
        assert elapsed <= 2.0
        assert opened_urls == [primary_info.browser_url]
        assert desktop.read_runtime_instance_file(data_dir) == primary_info

        # 2. Subprocess second launch with `--no-browser` exits 0 cleanly without altering primary
        second = subprocess.run(
            [sys.executable, "-m", "ebenezer", "--no-browser", "--port", "0"],
            env=env,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        assert second.returncode == 0, second.stderr
        assert desktop.read_runtime_instance_file(data_dir) == primary_info

        primary.send_signal(signal.SIGTERM)
        assert primary.wait(timeout=10.0) == 0
    finally:
        _terminate_proc_safely(primary)

    # 3. Mid-startup retry: holder acquires lock first, then writes runtime_instance.json 200 ms later
    mid_dir = tmp_path / "midboot_data"

    class _RevisionHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/state/revision":
                body = json.dumps({"state_revision": 7, "app_version": APP_VERSION}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    stub_httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RevisionHandler)
    stub_port = int(stub_httpd.server_address[1])
    httpd_thread = threading.Thread(target=stub_httpd.serve_forever, daemon=True)
    httpd_thread.start()

    delayed_holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import os, sys, time\n"
                "from ebenezer.desktop import RuntimeInstanceInfo, SingleInstanceLock, write_runtime_instance_file\n"
                "d, port = sys.argv[1], int(sys.argv[2])\n"
                "lk = SingleInstanceLock(d); assert lk.try_acquire()\n"
                "sys.stdout.write('HELD\\n'); sys.stdout.flush()\n"
                "time.sleep(0.20)\n"
                "write_runtime_instance_file(d, RuntimeInstanceInfo("
                "pid=os.getpid(), bind_host='127.0.0.1', browser_url=f'http://127.0.0.1:{port}', "
                "port=port, started_at='2026-12-08T00:00:00Z'))\n"
                "sys.stdin.readline(); lk.release()\n"
            ),
            str(mid_dir),
            str(stub_port),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_hermetic_subprocess_env(mid_dir),
    )
    try:
        assert delayed_holder.stdout is not None
        assert delayed_holder.stdout.readline().strip() == "HELD"
        mid_opened: List[str] = []
        res_mid = desktop.resolve_running_instance_or_acquire_lock(
            mid_dir,
            no_browser=False,
            probe_timeout_s=2.0,
            poll_interval_s=0.03,
            browser_opener=lambda u: (mid_opened.append(u), True)[1],
        )
        assert res_mid.exit_code == 0
        assert res_mid.acquired_lock is None
        assert res_mid.handed_off_to is not None and res_mid.handed_off_to.port == stub_port
        assert mid_opened == [f"http://127.0.0.1:{stub_port}"]
    finally:
        stub_httpd.shutdown()
        stub_httpd.server_close()
        _terminate_proc_safely(delayed_holder)

    # 4. Hung-holder safety: OS lock held while `/api/state/revision` never responds -> exit 1
    hung_dir = tmp_path / "hung_data"
    closed_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    closed_sock.bind(("127.0.0.1", 0))
    dead_port = int(closed_sock.getsockname()[1])
    closed_sock.close()

    hung_holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import os, sys\n"
                "from ebenezer.desktop import RuntimeInstanceInfo, SingleInstanceLock, write_runtime_instance_file\n"
                "d, port = sys.argv[1], int(sys.argv[2])\n"
                "lk = SingleInstanceLock(d); assert lk.try_acquire()\n"
                "write_runtime_instance_file(d, RuntimeInstanceInfo("
                "pid=os.getpid(), bind_host='127.0.0.1', browser_url=f'http://127.0.0.1:{port}', "
                "port=port, started_at='2026-12-08T00:00:00Z'))\n"
                "sys.stdout.write('HUNG_READY\\n'); sys.stdout.flush()\n"
                "sys.stdin.readline(); lk.release()\n"
            ),
            str(hung_dir),
            str(dead_port),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_hermetic_subprocess_env(hung_dir),
    )
    try:
        assert hung_holder.stdout is not None
        assert hung_holder.stdout.readline().strip() == "HUNG_READY"
        owner_meta_before = desktop.read_runtime_instance_file(hung_dir)
        assert owner_meta_before is not None and owner_meta_before.pid == hung_holder.pid

        try:
            rc_hung = desktop.run_desktop(
                data_dir=hung_dir,
                no_browser=True,
                probe_timeout_s=0.35,
                poll_interval_s=0.05,
            )
        finally:
            close_diagnostic_file_handlers()

        assert rc_hung == 1
        # Hung holder's runtime_instance.json must NOT be deleted by the failed contender
        assert desktop.read_runtime_instance_file(hung_dir) == owner_meta_before
        hung_log = (hung_dir / "logs" / "ebenezer.log").read_text(encoding="utf-8")
        assert "refusing second instance" in hung_log
    finally:
        _terminate_proc_safely(hung_holder)


# ---------------------------------------------------------------------------
# Group 5: Default `127.0.0.1:8080`, Occupied-Port Ephemeral Fallback & Win32 Socket Opts
# ---------------------------------------------------------------------------


def test_default_8080_constants_occupied_port_fallback_and_win32_exclusive_addr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert desktop.DEFAULT_DESKTOP_HOST == "127.0.0.1"
    assert desktop.DEFAULT_DESKTOP_PORT == 8080
    assert wc_cli_entry.main is desktop.main

    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    parsed_defaults = desktop.build_arg_parser().parse_args([])
    assert parsed_defaults.host == "127.0.0.1"
    assert parsed_defaults.port == 8080
    assert parsed_defaults.no_browser is False

    # Occupy a loopback port and verify both unit `bind_listener_socket` and live subprocess fallback
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(5)
    occupied_port = int(blocker.getsockname()[1])

    try:
        fallback_sock, fallback_port = desktop.bind_listener_socket("127.0.0.1", occupied_port)
        try:
            assert fallback_port > 0 and fallback_port != occupied_port
            assert fallback_sock.get_inheritable() is False
            assert fallback_sock.getblocking() is False
        finally:
            fallback_sock.close()

        # Live subprocess `--port <occupied_port>` falls back to free ephemeral port and serves 0-EOD HTTP 200
        fb_dir = tmp_path / "fallback_live"
        proc = subprocess.Popen(
            [sys.executable, "-m", "ebenezer", "--no-browser", "--port", str(occupied_port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_hermetic_subprocess_env(fb_dir),
        )
        try:
            info = _wait_for_live_desktop_instance(proc, fb_dir)
            assert info.port != occupied_port and info.port > 0
            status_dash, dash_json = _http_json_request(f"{info.browser_url}/api/dashboard")
            assert status_dash == 200
            assert dash_json["market_price_freshness"]["requires_initial_eod_sync"] is True
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=10.0) == 0
        finally:
            _terminate_proc_safely(proc)
    finally:
        blocker.close()

    # Win32 `SO_EXCLUSIVEADDRUSE` (and zero `SO_REUSEADDR`) verification
    sockopt_calls: List[Tuple[int, int, int]] = []

    class _FakeWinSocket:
        def __init__(self, family: int, sock_type: int) -> None:
            self.family = family
            self.sock_type = sock_type
            self.inheritable = True
            self.blocking = True
            self.bound_port = 0

        def set_inheritable(self, flag: bool) -> None:
            self.inheritable = flag

        def setsockopt(self, level: int, optname: int, value: int) -> None:
            sockopt_calls.append((level, optname, value))

        def bind(self, addr: Tuple[str, int]) -> None:
            if addr[1] == 8080:
                err = OSError(errno.EACCES, "Port excluded on Windows")
                err.winerror = 10013  # type: ignore[attr-defined]
                raise err
            self.bound_port = 54321

        def getsockname(self) -> Tuple[str, int]:
            return ("127.0.0.1", self.bound_port)

        def setblocking(self, flag: bool) -> None:
            self.blocking = flag

        def close(self) -> None:
            return

    fake_excl_const = -5
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(socket, "SO_EXCLUSIVEADDRUSE", fake_excl_const, raising=False)
    monkeypatch.setattr(socket, "socket", _FakeWinSocket)

    win_sock, win_port = desktop.bind_listener_socket("127.0.0.1", 8080)
    assert win_port == 54321
    assert win_sock.inheritable is False  # type: ignore[attr-defined]
    assert win_sock.blocking is False  # type: ignore[attr-defined]
    assert sockopt_calls == [
        (socket.SOL_SOCKET, fake_excl_const, 1),
        (socket.SOL_SOCKET, fake_excl_const, 1),
    ]
    assert all(opt != socket.SO_REUSEADDR for _, opt, _ in sockopt_calls)


# ---------------------------------------------------------------------------
# Group 6: Readiness Browser Polling, `HTTP 409` `DatabaseVersionError` & Windowless Mode
# ---------------------------------------------------------------------------


def test_readiness_browser_polling_db_version_409_and_windowless_null_streams(
    tmp_path: Path,
) -> None:
    # 1. Readiness poller waits across transient False probes before opening browser strictly once
    attempts = {"count": 0}
    opened: List[str] = []
    stop_ev = threading.Event()

    def _delayed_probe(url: str, *, timeout: float = 0.5) -> bool:
        assert timeout > 0.0
        attempts["count"] += 1
        return attempts["count"] >= 3

    assert (
        desktop.wait_for_readiness_and_open_browser(
            "http://127.0.0.1:8080",
            stop_ev,
            timeout_s=2.0,
            poll_interval_s=0.01,
            probe_fn=_delayed_probe,
            browser_opener=lambda u: (opened.append(u), True)[1],
        )
        is True
    )
    assert attempts["count"] == 3
    assert opened == ["http://127.0.0.1:8080"]

    # 2. Incompatible future SQLite schema (`99.0.0`) serves HTTP 409 `database_version_mismatch`
    #    which `probe_ebenezer_revision` recognizes so users see the HTML recovery page.
    mismatch_dir = tmp_path / "mismatch_data"
    files_dir = mismatch_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    mismatch_db = files_dir / "my_household.db"
    init_database(db_path=mismatch_db)
    with contextlib.closing(sqlite3.connect(str(mismatch_db))) as raw_conn:
        raw_conn.execute("UPDATE system_state SET app_version = '99.0.0' WHERE id = 1")
        raw_conn.commit()

    mismatch_proc = subprocess.Popen(
        [sys.executable, "-m", "ebenezer", "--no-browser", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_hermetic_subprocess_env(mismatch_dir),
    )
    try:
        m_info = _wait_for_live_desktop_instance(mismatch_proc, mismatch_dir)
        status_rev, rev_payload = _http_json_request(f"{m_info.browser_url}/api/state/revision")
        assert status_rev == 409
        assert rev_payload["error_code"] == "database_version_mismatch"

        # Verify `GET /` serves the standalone HTML upgrade page and second-launch handoff opens it
        html_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        html_req = urllib.request.Request(f"{m_info.browser_url}/", headers={"Accept": "text/html"})
        with pytest.raises(urllib.error.HTTPError) as html_exc_info:
            html_opener.open(html_req, timeout=5.0)
        try:
            assert html_exc_info.value.code == 409
            upgrade_html = html_exc_info.value.read().decode("utf-8")
            assert "Database Version Conflict" in upgrade_html
        finally:
            html_exc_info.value.close()

        handoff_urls: List[str] = []
        handoff_res = desktop.resolve_running_instance_or_acquire_lock(
            mismatch_dir,
            no_browser=False,
            browser_opener=lambda u: (handoff_urls.append(u), True)[1],
        )
        assert handoff_res.exit_code == 0
        assert handoff_urls == [m_info.browser_url]

        mismatch_proc.send_signal(signal.SIGTERM)
        assert mismatch_proc.wait(timeout=10.0) == 0
    finally:
        _terminate_proc_safely(mismatch_proc)

    # 3. Windowless (`sys.stdout = None`, `sys.stderr = None`) live desktop boot & clean SIGTERM exit 0
    winless_dir = tmp_path / "windowless_data"
    winless_proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "sys.stdout = None\n"
                "sys.stderr = None\n"
                "from ebenezer.desktop import main\n"
                "raise SystemExit(main(['--no-browser', '--port', '0']))\n"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_hermetic_subprocess_env(winless_dir),
    )
    try:
        w_info = _wait_for_live_desktop_instance(winless_proc, winless_dir)
        st_code, rt_cfg = _http_json_request(f"{w_info.browser_url}/api/runtime-config")
        assert st_code == 200 and rt_cfg["app_version"] == APP_VERSION
        log_file = winless_dir / "logs" / "ebenezer.log"
        assert log_file.is_file()
        if sys.platform != "win32":
            assert (log_file.lstat().st_mode & 0o777) == 0o600
        winless_proc.send_signal(signal.SIGTERM)
        assert winless_proc.wait(timeout=10.0) == 0
        assert not (winless_dir / desktop.RUNTIME_INSTANCE_FILENAME).exists()
    finally:
        _terminate_proc_safely(winless_proc)


# ---------------------------------------------------------------------------
# Group 7: `SIGTERM` & `SIGINT` Clean Teardown, `PRAGMA wal_checkpoint(TRUNCATE)` & Freeze
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stop_sig", [signal.SIGTERM, signal.SIGINT])
def test_live_desktop_sigterm_and_sigint_clean_teardown_and_wal_truncate(
    tmp_path: Path, stop_sig: signal.Signals
) -> None:
    data_dir = tmp_path / f"sig_{stop_sig.name.lower()}"
    env = _hermetic_subprocess_env(data_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", "ebenezer", "--no-browser", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        info = _wait_for_live_desktop_instance(proc, data_dir)
        status_create, created = _http_json_request(
            f"{info.browser_url}/api/accounts",
            method="POST",
            payload={
                "name": f"Desktop {stop_sig.name} Checking",
                "account_type": "checking",
                "owner": "person_1",
                "institution": "Local Bank",
            },
            headers={
                "Origin": info.browser_url,
                "Host": f"127.0.0.1:{info.port}",
            },
        )
        assert status_create == 200, created

        proc.send_signal(stop_sig)
        rc = proc.wait(timeout=10.0)
        assert rc == 0
    finally:
        _terminate_proc_safely(proc)

    # `runtime_instance.json` deleted and `ebenezer.lock` unlocked
    assert not (data_dir / desktop.RUNTIME_INSTANCE_FILENAME).exists()
    check_lock = desktop.SingleInstanceLock(data_dir)
    assert check_lock.try_acquire() is True
    check_lock.release()

    # `.db-wal` checkpointed and truncated to 0 bytes with account persisted in `.db`
    db_files = list((data_dir / "files").glob("*.db"))
    assert len(db_files) == 1
    db_file = db_files[0]
    wal_file = Path(f"{db_file}-wal")
    assert not wal_file.exists() or wal_file.stat().st_size == 0

    with get_db_connection(db_path=db_file, write=False) as conn:
        names = [r[0] for r in conn.execute("SELECT name FROM accounts").fetchall()]
    assert f"Desktop {stop_sig.name} Checking" in names


def test_midwindow_lock_release_default_port_fallback_and_live_readiness_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Lock released mid-window while contending -> contender acquires lock and cleans stale metadata
    rel_dir = tmp_path / "mid_release"
    rel_dir.mkdir(parents=True, exist_ok=True)
    (rel_dir / desktop.RUNTIME_INSTANCE_FILENAME).write_text("CORRUPT_STALE", encoding="utf-8")
    transient_holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys, time\n"
                "from ebenezer.desktop import SingleInstanceLock\n"
                "lk = SingleInstanceLock(sys.argv[1]); assert lk.try_acquire()\n"
                "sys.stdout.write('LOCKED\\n'); sys.stdout.flush()\n"
                "time.sleep(0.18); lk.release()\n"
            ),
            str(rel_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_hermetic_subprocess_env(rel_dir),
    )
    try:
        assert transient_holder.stdout is not None
        assert transient_holder.stdout.readline().strip() == "LOCKED"
        res = desktop.resolve_running_instance_or_acquire_lock(
            rel_dir,
            no_browser=True,
            probe_timeout_s=2.0,
            poll_interval_s=0.03,
        )
        try:
            assert res.acquired_lock is not None and res.acquired_lock.is_acquired
            assert res.exit_code == 0
            assert res.recovered_stale_metadata is True
            assert not (rel_dir / desktop.RUNTIME_INSTANCE_FILENAME).exists()
        finally:
            if res.acquired_lock is not None:
                res.acquired_lock.release()
    finally:
        _terminate_proc_safely(transient_holder)

    # 2. DEFAULT_DESKTOP_PORT occupied -> live `run_desktop` (with `no_browser=False`) falls back
    #    to free ephemeral port, spawns background readiness thread, opens browser once, and stops cleanly.
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(5)
    occupied_default = int(blocker.getsockname()[1])
    monkeypatch.setattr(desktop, "DEFAULT_DESKTOP_PORT", occupied_default)
    monkeypatch.delenv("PORT", raising=False)
    assert desktop.build_arg_parser().parse_args([]).port == occupied_default

    live_dir = tmp_path / "live_readiness_fallback"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(live_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(live_dir / "snap.json"))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    opened_urls: List[str] = []
    server_holder: List[uvicorn.Server] = []

    def _make_srv(cfg: uvicorn.Config, stop_ev: threading.Event) -> uvicorn.Server:
        srv = desktop._DesktopUvicornServer(cfg, stop_event=stop_ev)
        server_holder.append(srv)
        return srv

    def _opener_stopping_server(url: str) -> bool:
        opened_urls.append(url)
        assert server_holder
        server_holder[0].should_exit = True
        return True

    try:
        rc = desktop.run_desktop(
            host="127.0.0.1",
            port=desktop.DEFAULT_DESKTOP_PORT,
            no_browser=False,
            data_dir=live_dir,
            browser_opener=_opener_stopping_server,
            server_factory=_make_srv,
        )
    finally:
        blocker.close()
        close_diagnostic_file_handlers()

    assert rc == 0
    assert len(opened_urls) == 1
    assert opened_urls[0].startswith("http://127.0.0.1:")
    assert opened_urls[0] != f"http://127.0.0.1:{occupied_default}"
    assert not (live_dir / desktop.RUNTIME_INSTANCE_FILENAME).exists()


def test_probe_rejects_3xx_redirects_and_explicit_data_dir_isolates_sqlite_from_ambient_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Regression tests for redirect blocking and explicit data_dir SQLite isolation:
      1. `probe_ebenezer_revision` refuses to follow HTTP 301/302/303/307/308 redirects off-origin.
      2. `run_desktop(data_dir=dir_b)` scopes `EBENEZER_DATA_DIR` / `EBENEZER_DB_PATH` /
         `EBENEZER_SNAPSHOT_PATH` to `dir_b` while running (so `lifespan` never mutates `dir_a`
         without holding `dir_a/ebenezer.lock`) and restores `os.environ` on teardown.
    """
    import http.server

    redirect_target_hits: List[str] = []

    class _TargetRevisionHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            redirect_target_hits.append(self.path)
            body = json.dumps({"state_revision": 7, "app_version": "0.9.0"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    target_httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TargetRevisionHandler)
    target_port = int(target_httpd.server_address[1])
    target_thread = threading.Thread(target=target_httpd.serve_forever, daemon=True)
    target_thread.start()

    try:
        for redirect_code in (301, 302, 307, 308):

            class _RedirectorHandler(http.server.BaseHTTPRequestHandler):
                code = redirect_code

                def do_GET(self) -> None:
                    self.send_response(self.code)
                    self.send_header(
                        "Location", f"http://127.0.0.1:{target_port}/api/state/revision"
                    )
                    self.end_headers()

                def log_message(self, format: str, *args: Any) -> None:
                    return

            redir_httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectorHandler)
            redir_port = int(redir_httpd.server_address[1])
            redir_thread = threading.Thread(target=redir_httpd.serve_forever, daemon=True)
            redir_thread.start()
            try:
                assert (
                    desktop.probe_ebenezer_revision(
                        f"http://127.0.0.1:{redir_port}", timeout=0.5
                    )
                    is False
                )
                assert redirect_target_hits == []
            finally:
                redir_httpd.shutdown()
                redir_httpd.server_close()
                redir_thread.join(timeout=2.0)
    finally:
        target_httpd.shutdown()
        target_httpd.server_close()
        target_thread.join(timeout=2.0)

    # 2. Explicit `data_dir=dir_b` isolation when ambient `os.environ` points to `dir_a`
    dir_a = tmp_path / "ambient_dir_a"
    dir_b = tmp_path / "explicit_dir_b"
    dir_a.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(dir_a))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(dir_a / "ambient_leak.db"))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(dir_a / "ambient_snap.json"))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    srv_ref: List[uvicorn.Server] = []

    def _capture_srv(cfg: uvicorn.Config, stop_ev: threading.Event) -> uvicorn.Server:
        srv = desktop._DesktopUvicornServer(cfg, stop_event=stop_ev)
        srv_ref.append(srv)
        return srv

    def _stop_on_open(_url: str) -> bool:
        assert srv_ref
        srv_ref[0].should_exit = True
        return True

    try:
        rc_iso = desktop.run_desktop(
            host="127.0.0.1",
            port=0,
            no_browser=False,
            data_dir=dir_b,
            browser_opener=_stop_on_open,
            server_factory=_capture_srv,
        )
    finally:
        close_diagnostic_file_handlers()

    assert rc_iso == 0
    assert not (dir_a / "ambient_leak.db").exists()
    assert not (dir_a / "files").exists()
    assert not (dir_a / "logs").exists()
    assert (dir_b / "files" / "my_household.db").is_file()
    assert (dir_b / "logs" / "ebenezer.log").is_file()
    assert os.environ.get("EBENEZER_DATA_DIR") == str(dir_a)
    assert os.environ.get("EBENEZER_DB_PATH") == str(dir_a / "ambient_leak.db")
    assert os.environ.get("EBENEZER_SNAPSHOT_PATH") == str(dir_a / "ambient_snap.json")


def test_resolve_running_instance_restarts_outdated_daemon_on_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    When an older background daemon holds `ebenezer.lock` (e.g. `0.10.0` still running after
    replacing `/Applications/Ebenezer Money.app` with `0.10.1`), `resolve_running_instance_or_acquire_lock`
    gracefully terminates the stale process, waits for WAL checkpoint + lock release, and acquires
    the lock instead of handing off to stale in-memory Python bytecode.
    """
    upgrade_dir = tmp_path / "upgrade_handoff_data"
    env = _hermetic_subprocess_env(upgrade_dir)
    stale_proc = subprocess.Popen(
        [sys.executable, "-m", "ebenezer", "--no-browser", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        stale_info = _wait_for_live_desktop_instance(stale_proc, upgrade_dir)
        # Patch-rolled-back DB (`system_state.app_version = '0.10.98'` on disk under running `APP_VERSION`)
        # must still report running process `APP_VERSION` on `/api/state/revision` and hand off cleanly
        # without an infinite self-restart loop.
        monkeypatch.setenv("EBENEZER_DATA_DIR", str(upgrade_dir))
        monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
        active_db_path = wc_main._resolve_db_path()
        with get_db_connection(db_path=active_db_path, write=True) as conn:
            conn.execute("UPDATE system_state SET app_version = '0.10.98' WHERE id = 1")
            conn.commit()
        rev_code, rev_body = _http_json_request(f"{stale_info.browser_url}/api/state/revision")
        assert rev_code == 200
        assert rev_body["app_version"] == APP_VERSION
        handoff_same = desktop.resolve_running_instance_or_acquire_lock(
            upgrade_dir,
            no_browser=True,
            probe_timeout_s=2.0,
            poll_interval_s=0.03,
        )
        assert handoff_same.exit_code == 0
        assert handoff_same.acquired_lock is None
        assert handoff_same.handed_off_to == stale_info
        assert stale_proc.poll() is None

        # Simulate launching a newer binary (`0.10.99`) while `stale_proc` (`APP_VERSION`) holds lock
        monkeypatch.setattr(desktop, "APP_VERSION", "0.10.99")
        opened_urls: List[str] = []
        res = desktop.resolve_running_instance_or_acquire_lock(
            upgrade_dir,
            no_browser=False,
            probe_timeout_s=2.0,
            poll_interval_s=0.03,
            browser_opener=lambda u: (opened_urls.append(u), True)[1],
        )
        try:
            assert res.exit_code == 0
            assert res.handed_off_to is None
            assert res.acquired_lock is not None and res.acquired_lock.is_acquired is True
            assert opened_urls == []
            assert stale_proc.wait(timeout=10.0) == 0
        finally:
            if res.acquired_lock is not None:
                res.acquired_lock.release()
    finally:
        _terminate_proc_safely(stale_proc)

    # Also verify frozen binary mtime comparison detects same-SemVer replaced `.app` bundles
    fake_exe = tmp_path / "FakeEbenezerBin"
    fake_exe.write_bytes(b"binary")
    exe_mtime = fake_exe.stat().st_mtime
    monkeypatch.setattr(desktop, "APP_VERSION", APP_VERSION)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    older_started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(exe_mtime - 60.0))
    newer_started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(exe_mtime + 10.0))
    info_old = desktop.RuntimeInstanceInfo(
        pid=999991, bind_host="127.0.0.1", browser_url="http://127.0.0.1:8080", port=8080, started_at=older_started
    )
    info_new = desktop.RuntimeInstanceInfo(
        pid=999991, bind_host="127.0.0.1", browser_url="http://127.0.0.1:8080", port=8080, started_at=newer_started
    )
    assert desktop._running_instance_needs_upgrade_restart(info_old, APP_VERSION) is True
    assert desktop._running_instance_needs_upgrade_restart(info_new, APP_VERSION) is False


def test_binary_watcher_trash_removal_clean_shutdown_preserves_sqlite_data(
    tmp_path: Path,
) -> None:
    """
    Moving a running desktop binary / `.app` bundle to Trash causes the background server
    to shut down cleanly (`exit_code == 0`), checkpoint SQLite WAL, remove `runtime_instance.json`,
    release `ebenezer.lock`, leave user SQLite data untouched, and spawn zero replacement processes.
    """
    # Unit-check PyInstaller `_MEI*` / `_PYI_*` environment scrubbing before respawn
    poisoned_env = {
        "PATH": "/usr/bin:/bin",
        "_MEIPASS2": "/var/folders/xx/_MEI99999",
        "_MEI_INTERNAL": "1",
        "_PYI_ARCHIVE_FILE": "/Applications/Ebenezer Money.app/Contents/MacOS/Ebenezer Money",
        "PYTHONHOME": "/tmp/pyhome",
        "PYTHONPATH": "/tmp/pypath",
        "DYLD_LIBRARY_PATH": "/tmp/dyld",
        "DYLD_FALLBACK_LIBRARY_PATH": "/tmp/dyld_fb",
        "LD_LIBRARY_PATH": "/tmp/ld",
        "EBENEZER_DATA_DIR": str(tmp_path),
    }
    clean_frozen_env = desktop.build_sanitized_respawn_env(poisoned_env, is_frozen=True)
    assert "_MEIPASS2" not in clean_frozen_env
    assert "_MEI_INTERNAL" not in clean_frozen_env
    assert "_PYI_ARCHIVE_FILE" not in clean_frozen_env
    for loader_k in (
        "PYTHONHOME",
        "PYTHONPATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "LD_LIBRARY_PATH",
    ):
        assert loader_k not in clean_frozen_env
    assert clean_frozen_env["EBENEZER_DATA_DIR"] == str(tmp_path)

    clean_unfrozen_env = desktop.build_sanitized_respawn_env(poisoned_env, is_frozen=False)
    assert "_MEIPASS2" not in clean_unfrozen_env
    assert clean_unfrozen_env["PYTHONPATH"] == "/tmp/pypath"

    data_dir = tmp_path / "trash_lifecycle_data"
    fake_app = tmp_path / "Applications" / "Ebenezer Money.app"
    contents_dir = fake_app / "Contents"
    (contents_dir / "MacOS").mkdir(parents=True, exist_ok=True)
    (contents_dir / "Resources").mkdir(parents=True, exist_ok=True)
    (contents_dir / "Info.plist").write_text("<plist/>", encoding="utf-8")
    fake_bin = contents_dir / "MacOS" / "Ebenezer Money"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    if sys.platform != "win32":
        fake_bin.chmod(0o755)
    trash_dir = tmp_path / ".Trash"
    trash_dir.mkdir(parents=True, exist_ok=True)

    runner_code = (
        "import sys\n"
        "from ebenezer.desktop import run_desktop\n"
        "raise SystemExit(run_desktop(\n"
        "    host='127.0.0.1',\n"
        "    port=0,\n"
        "    no_browser=True,\n"
        "    watched_executable_path=sys.argv[1],\n"
        "    binary_watch_interval_s=0.05,\n"
        "    binary_settle_s=0.1,\n"
        "))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", runner_code, str(fake_bin)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_hermetic_subprocess_env(data_dir),
    )
    try:
        info = _wait_for_live_desktop_instance(proc, data_dir)
        st_create, created = _http_json_request(
            f"{info.browser_url}/api/accounts",
            method="POST",
            payload={
                "name": "Trash Safe Checking",
                "account_type": "checking",
                "owner": "person_1",
                "institution": "Local Credit Union",
            },
            headers={
                "Origin": info.browser_url,
                "Host": f"127.0.0.1:{info.port}",
            },
        )
        assert st_create == 200, created

        # Move `.app` bundle to `.Trash` (just like macOS Finder "Move to Trash")
        os.replace(fake_app, trash_dir / "Ebenezer Money.app")
        assert not fake_bin.exists()

        rc = proc.wait(timeout=10.0)
        assert rc == 0
    finally:
        _terminate_proc_safely(proc)

    # Verify clean teardown, zero replacement daemon, unlocked `ebenezer.lock`, and intact SQLite data
    time.sleep(0.25)
    assert not (data_dir / desktop.RUNTIME_INSTANCE_FILENAME).exists()
    assert desktop.probe_ebenezer_revision(info.browser_url, timeout=0.25) is False
    lk = desktop.SingleInstanceLock(data_dir)
    assert lk.try_acquire() is True
    lk.release()

    db_files = list((data_dir / "files").glob("*.db"))
    assert len(db_files) == 1
    wal_file = Path(f"{db_files[0]}-wal")
    assert not wal_file.exists() or wal_file.stat().st_size == 0
    with get_db_connection(db_path=db_files[0], write=False) as conn:
        names = [r[0] for r in conn.execute("SELECT name FROM accounts").fetchall()]
    assert "Trash Safe Checking" in names

    log_txt = (data_dir / "logs" / "ebenezer.log").read_text(encoding="utf-8")
    assert "was removed; shutting down server" in log_txt


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable #! script replacement oracle")
def test_binary_watcher_inplace_finder_replace_hot_respawns_same_port(
    tmp_path: Path,
) -> None:
    """
    Atomically replacing an active desktop executable (`os.replace(new_bin, fake_bin)`, changing
    `st_ino` as in macOS Finder 'Replace') gracefully checkpoints and shuts down the old PID (`exit 0`),
    strips `_MEI*`/`_PYI_*` variables, and spawns the new binary detached onto the SAME TCP port
    with `--no-browser`, writing the new PID to `runtime_instance.json` and serving `200 OK`.
    """
    data_dir = tmp_path / "hot_respawn_data"
    fake_app = tmp_path / "Applications" / "Ebenezer Money.app"
    contents_dir = fake_app / "Contents"
    (contents_dir / "MacOS").mkdir(parents=True, exist_ok=True)
    (contents_dir / "Resources").mkdir(parents=True, exist_ok=True)
    (contents_dir / "Info.plist").write_text("<plist/>", encoding="utf-8")
    fake_bin = contents_dir / "MacOS" / "Ebenezer Money"
    marker_path = tmp_path / "v2_respawn_marker.json"

    v1_script = (
        f"#!{sys.executable}\n"
        "import sys\n"
        "from ebenezer.desktop import build_arg_parser, run_desktop\n"
        "args = build_arg_parser().parse_args()\n"
        f"raise SystemExit(run_desktop(host=args.host, port=args.port, no_browser=bool(args.no_browser), log_level=args.log_level, watched_executable_path={str(fake_bin)!r}, binary_watch_interval_s=0.05, binary_settle_s=0.1))\n"
    )
    fake_bin.write_text(v1_script, encoding="utf-8")
    fake_bin.chmod(0o755)
    orig_inode = fake_bin.stat().st_ino

    env = _hermetic_subprocess_env(data_dir)
    env["_MEIPASS2"] = "/var/folders/poisoned/_MEI_OLD_BOOTLOADER"
    env["_PYI_SPLASH_IPC"] = "12345"

    proc_v1 = subprocess.Popen(
        [str(fake_bin), "--host", "127.0.0.1", "--port", "0", "--no-browser"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    respawned_pid: Optional[int] = None
    try:
        old_info = _wait_for_live_desktop_instance(proc_v1, data_dir)
        old_pid = old_info.pid
        orig_port = old_info.port

        st_create, created = _http_json_request(
            f"{old_info.browser_url}/api/accounts",
            method="POST",
            payload={
                "name": "Pre-Replace Checking",
                "account_type": "checking",
                "owner": "person_1",
                "institution": "Local Bank",
            },
            headers={
                "Origin": old_info.browser_url,
                "Host": f"127.0.0.1:{orig_port}",
            },
        )
        assert st_create == 200, created

        # Hold an open `/api/events/stream` SSE connection (simulating an open browser tab)
        # to verify cooperative SSE shutdown prevents Uvicorn's 300s streaming wait on replace/SIGTERM.
        sse_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        sse_resp = sse_opener.open(f"{old_info.browser_url}/api/events/stream", timeout=5.0)
        try:
            first_sse_line = sse_resp.readline().decode("utf-8")
            assert first_sse_line.startswith("data: "), f"Unexpected initial SSE frame: {first_sse_line!r}"

            # Stage v2 executable and atomically replace `fake_bin` (changing `st_ino`)
            v2_script = (
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys\n"
                f"pathlib.Path({str(marker_path)!r}).write_text(json.dumps({{\n"
                "    'pid': os.getpid(),\n"
                "    'argv': sys.argv[1:],\n"
                "    'has_meipass2': '_MEIPASS2' in os.environ,\n"
                "    'has_pyi_splash': '_PYI_SPLASH_IPC' in os.environ,\n"
                "}), encoding='utf-8')\n"
                "from ebenezer.desktop import main\n"
                "raise SystemExit(main())\n"
            )
            staged_v2 = tmp_path / "Ebenezer_v2_staged"
            staged_v2.write_text(v2_script, encoding="utf-8")
            staged_v2.chmod(0o755)
            t_replace = time.monotonic()
            os.replace(staged_v2, fake_bin)
            assert fake_bin.stat().st_ino != orig_inode

            # Old v1 server shuts down promptly (`< 5.0s`, exit 0) despite open SSE browser stream
            assert proc_v1.wait(timeout=5.0) == 0
            assert (time.monotonic() - t_replace) < 5.0
        finally:
            with contextlib.suppress(OSError):
                sse_resp.close()

        # Wait for detached v2 server to acquire `ebenezer.lock`, bind `orig_port`, and serve `/api/state/revision`
        new_info: Optional[desktop.RuntimeInstanceInfo] = None
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            cand = desktop.read_runtime_instance_file(data_dir)
            if cand is not None and cand.pid != old_pid:
                if desktop.probe_ebenezer_revision(cand.browser_url, timeout=0.5):
                    new_info = cand
                    respawned_pid = cand.pid
                    break
            time.sleep(0.05)

        assert new_info is not None, "Detached replacement server did not come online within 12s"
        assert new_info.pid != old_pid
        assert new_info.port == orig_port
        assert new_info.browser_url == old_info.browser_url

        rev_code, rev_payload = _http_json_request(f"{new_info.browser_url}/api/state/revision")
        assert rev_code == 200
        assert rev_payload["app_version"] == APP_VERSION

        acct_code, accts_payload = _http_json_request(f"{new_info.browser_url}/api/accounts")
        assert acct_code == 200
        assert any(a["name"] == "Pre-Replace Checking" for a in accts_payload)

        assert marker_path.is_file()
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        assert marker["pid"] == new_info.pid
        assert "--no-browser" in marker["argv"]
        assert "--port" in marker["argv"]
        assert marker["argv"][marker["argv"].index("--port") + 1] == str(orig_port)
        assert marker["has_meipass2"] is False
        assert marker["has_pyi_splash"] is False
    finally:
        _terminate_proc_safely(proc_v1)
        if respawned_pid is not None:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.kill(respawned_pid, signal.SIGTERM)
            stop_dl = time.monotonic() + 10.0
            while time.monotonic() < stop_dl:
                lk = desktop.SingleInstanceLock(data_dir)
                if lk.try_acquire():
                    lk.release()
                    break
                time.sleep(0.05)
            else:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.kill(respawned_pid, signal.SIGKILL)
