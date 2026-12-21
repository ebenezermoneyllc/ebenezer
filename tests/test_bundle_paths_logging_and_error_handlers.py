"""
Hermetic Bundle Paths, Logging & Error Handler Oracles:
  1. Single-owner `get_bundle_package_dir()` (`sys._MEIPASS` frozen bundle separation across all 9 readers).
  2. Cross-OS `get_default_data_dir()` resolution (`darwin`, `win32` `%LOCALAPPDATA%` + fallback, `linux`,
     and `EBENEZER_DATA_DIR` override preserving `./run.sh` and `tests/conftest.py` isolation).
  3. `0o600` rotating Zero-PII diagnostic logging (`<data_dir>/logs/ebenezer.log`, `2 MiB × 3` backups,
     symlink rejection, credential redaction via `scrub_url_credentials`, and Uvicorn `AccessFormatter`
     5-tuple compatibility).
  4. Windowless `PyInstaller --windowed` (`sys.stdout = None`, `sys.stderr = None`) live Uvicorn boot
     without `isatty()` or `None.write` crashes.
  5. Global `DatabaseVersionError` (`HTTP 409` JSON on `/api/*`, token-styled HTML upgrade notice on `GET /`,
     logged at `WARNING` with zero `ERROR` logs) and sanitized `Exception` (`HTTP 500` JSON with 8-hex
     `error_id`, zero internal paths/tracebacks in HTTP response, scrubbed traceback logged to `ebenezer.log`).
  6. `lifespan` shutdown cancellation await (`asyncio.gather`) and `PRAGMA wal_checkpoint(TRUNCATE)`
     executed under `DB_WRITE_LOCK`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, List

from fastapi.testclient import TestClient
import pytest
import uvicorn

from ebenezer.config import (
    APP_NAME,
    APP_VERSION,
    get_bundle_package_dir,
    get_default_data_dir,
    get_default_db_path,
    get_default_snapshot_path,
)
from ebenezer.database import (
    DB_WRITE_LOCK,
    checkpoint_database_wal,
    get_db_connection,
    init_database,
)
from ebenezer.logging_setup import (
    CredentialRedactingFilter,
    DIAGNOSTIC_LOG_BACKUP_COUNT,
    DIAGNOSTIC_LOG_FILENAME,
    DIAGNOSTIC_LOG_MAX_BYTES,
    LOG_SUBDIR,
    PrivateRotatingFileHandler,
    ZeroPiiLogFormatter,
    close_diagnostic_file_handlers,
    configure_diagnostic_logging,
    resolve_diagnostic_log_path,
    stream_is_writable,
    stream_supports_ansi,
)
import ebenezer.main as wc_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_get_bundle_package_dir_honors_sys_meipass_and_unfrozen_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_unfrozen = (REPO_ROOT / "ebenezer").resolve()
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert get_bundle_package_dir() == expected_unfrozen

    for blank_val in (None, "", "   "):
        monkeypatch.setattr(sys, "_MEIPASS", blank_val, raising=False)
        assert get_bundle_package_dir() == expected_unfrozen

    fake_meipass = tmp_path / "_MEI_frozen_extract"
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_meipass), raising=False)
    assert get_bundle_package_dir() == fake_meipass / "ebenezer"

    monkeypatch.setattr(sys, "_MEIPASS", fake_meipass, raising=False)
    assert get_bundle_package_dir() == fake_meipass / "ebenezer"

    # Custom PathLike returning blank `__fspath__` and bytes PathLike handling
    class _BlankPathLike:
        def __fspath__(self) -> str:
            return "   "

    monkeypatch.setattr(sys, "_MEIPASS", _BlankPathLike(), raising=False)
    assert get_bundle_package_dir() == expected_unfrozen

    monkeypatch.setattr(sys, "_MEIPASS", os.fsencode(str(fake_meipass)), raising=False)
    assert get_bundle_package_dir() == fake_meipass / "ebenezer"

    # PyInstaller 6.x macOS `.app` bundle layout (`Contents/Frameworks` -> `Contents/Resources/ebenezer`)
    app_contents = tmp_path / "Ebenezer Money.app" / "Contents"
    frameworks_dir = app_contents / "Frameworks"
    resources_pkg = app_contents / "Resources" / "ebenezer"
    frameworks_dir.mkdir(parents=True, exist_ok=True)
    resources_pkg.mkdir(parents=True, exist_ok=True)
    (frameworks_dir / "ebenezer").symlink_to(Path("..") / "Resources" / "ebenezer")
    monkeypatch.setattr(sys, "_MEIPASS", str(frameworks_dir), raising=False)
    assert get_bundle_package_dir() == resources_pkg
    assert not get_bundle_package_dir().is_symlink()


def test_all_9_asset_readers_load_exclusively_from_frozen_meipass_bundle(tmp_path: Path) -> None:
    """
    Stages Python `.py` sources in `code_only_root/ebenezer/` with `data/`, `templates/`, and
    `static/` completely removed from `code_only_root`, while placing read-only bundled assets ONLY
    inside `meipass_root/ebenezer/{data,templates,static}`. Verifies all 9 bundled asset readers
    boot and serve cleanly via `sys._MEIPASS` with zero fallback to `__file__`.
    """
    code_only_root = tmp_path / "code_only_root"
    meipass_root = tmp_path / "meipass_bundle"
    user_data_dir = tmp_path / "mutable_user_data"
    user_data_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        REPO_ROOT / "ebenezer",
        code_only_root / "ebenezer",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "data", "templates", "static"),
    )
    assert not (code_only_root / "ebenezer" / "data").exists()
    assert not (code_only_root / "ebenezer" / "templates").exists()
    assert not (code_only_root / "ebenezer" / "static").exists()

    (meipass_root / "ebenezer").mkdir(parents=True, exist_ok=True)
    for asset_dir in ("data", "templates", "static"):
        shutil.copytree(
            REPO_ROOT / "ebenezer" / asset_dir,
            meipass_root / "ebenezer" / asset_dir,
        )

    probe_script = """
import pathlib, sqlite3, sys
meipass = pathlib.Path(sys.argv[1])
code_root = pathlib.Path(sys.argv[2])
data_dir = pathlib.Path(sys.argv[3])
repo_root = pathlib.Path(sys.argv[4]).resolve()
sys._MEIPASS = str(meipass)
sys.path = [str(code_root)] + [
    p for p in sys.path if pathlib.Path(p or ".").resolve() != repo_root
]

import ebenezer.config as cfg
import ebenezer.main as m
import ebenezer.guides_loader as gl
import ebenezer.legal_pages as lp
import ebenezer.api_exports_and_imports as aei
import ebenezer.datafile_manager as dfm
import ebenezer.market_data as md
import ebenezer.ticker_metadata as tm
import ebenezer.finance.historical_data as hd
from ebenezer.finance.strategy_config import load_default_investing_strategies
from fastapi.testclient import TestClient

assert pathlib.Path(cfg.__file__).resolve().is_relative_to(code_root.resolve())
expected_pkg = meipass / "ebenezer"
assert cfg.get_bundle_package_dir() == expected_pkg

# Verify all 8 module-level path constants point into sys._MEIPASS
assert cfg.STRATEGY_CONFIG_PATH == expected_pkg / "data" / "strategies.json"
assert m.TEMPLATES_DIR == expected_pkg / "templates"
assert m.STATIC_DIR == expected_pkg / "static"
assert gl.DEFAULT_GUIDES_DIR == expected_pkg / "data" / "guides"
assert lp.DEFAULT_LEGAL_DIR == expected_pkg / "data" / "legal"
assert aei.SAMPLES_DIR == expected_pkg / "data" / "samples"
assert md.PRE2000_TB3MS_JSON_PATH == expected_pkg / "data" / "pre2000_tb3ms_yields.json"
assert tm.BUNDLED_METADATA_PATH == expected_pkg / "data" / "ticker_metadata.json"
assert hd.SP500_TOP10_CONSTITUENTS_PATH == expected_pkg / "data" / "sp500_historical_top10_constituents.json"

# Exercise each reader against the frozen bundle
assert len(load_default_investing_strategies()) >= 3
assert len(md.get_historical_tb3ms_rf_by_month()) > 500
assert "SPY" in tm.load_ticker_metadata()
assert set(hd.load_sp500_top10_constituents()["snapshots"]) >= {"2005", "2010", "2015", "2020"}
assert len(gl.list_guides()) >= 10
assert len(lp.list_legal_pages_with_html()) == 4

# Exercise 9th reader: datafile_manager._rebuild_incompatible_demo_datafile_if_needed
files_dir = data_dir / "files"
files_dir.mkdir(parents=True, exist_ok=True)
stale_demo_db = files_dir / "demo_household.db"
conn = sqlite3.connect(str(stale_demo_db))
conn.execute("CREATE TABLE system_state (id INTEGER PRIMARY KEY, app_version TEXT)")
conn.execute("INSERT INTO system_state (id, app_version) VALUES (1, '0.8.0')")
conn.commit()
conn.close()
(data_dir / "active_datafile.json").write_text(
    '{"active_slug": "demo_household", "files": [{"slug": "demo_household", "display_name": "Demo: Household"}]}',
    encoding="utf-8",
)
resolved_demo = dfm.resolve_active_db_path(data_dir=data_dir)
assert resolved_demo == stale_demo_db

with TestClient(m.app) as client:
    assert client.get("/").status_code == 200
    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/static/css/styles.css").status_code == 200
    assert client.get("/api/runtime-config").status_code == 200
    assert client.get("/api/guides").status_code == 200
    assert client.get("/api/legal").status_code == 200
    assert client.get("/api/samples").status_code == 200
    dash = client.get("/api/dashboard")
    assert dash.status_code == 200
    assert len(dash.json()["widgets"]["account_registers"]["accounts"]) >= 3
"""
    env = dict(os.environ)
    env["EBENEZER_DATA_DIR"] = str(user_data_dir)
    env.pop("EBENEZER_DB_PATH", None)
    env["EBENEZER_SNAPSHOT_PATH"] = str(user_data_dir / "dashboard_snapshot.json")
    env["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
    env["EBENEZER_OFFLINE_EOD_PATH"] = ""
    env["EBENEZER_DISABLE_BACKGROUND_POLLING"] = "1"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            probe_script,
            str(meipass_root),
            str(code_only_root),
            str(user_data_dir),
            str(REPO_ROOT),
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Frozen _MEIPASS probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_get_default_data_dir_cross_platform_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.delenv("EBENEZER_SNAPSHOT_PATH", raising=False)

    # 1. Explicit EBENEZER_DATA_DIR wins across all OS platforms (`./run.sh` and `tests/conftest.py`)
    explicit_dir = tmp_path / "explicit_override"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(explicit_dir))
    for plat in ("darwin", "win32", "linux"):
        monkeypatch.setattr(sys, "platform", plat)
        assert get_default_data_dir() == explicit_dir
        assert get_default_db_path() == explicit_dir / "ebenezer.db"
        assert get_default_snapshot_path() == explicit_dir / "dashboard_snapshot.json"

    # Tilde expansion on explicit EBENEZER_DATA_DIR
    monkeypatch.setenv("EBENEZER_DATA_DIR", "~/.ebenezer")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert get_default_data_dir() == fake_home / ".ebenezer"

    # 2. Unset / blank EBENEZER_DATA_DIR resolves to OS user-data directories
    for unset_mode in ("unset", "blank"):
        if unset_mode == "unset":
            monkeypatch.delenv("EBENEZER_DATA_DIR", raising=False)
        else:
            monkeypatch.setenv("EBENEZER_DATA_DIR", "   ")

        # macOS (`darwin`): ~/Library/Application Support/Ebenezer Money
        monkeypatch.setattr(sys, "platform", "darwin")
        assert get_default_data_dir() == fake_home / "Library" / "Application Support" / APP_NAME

        # Windows (`win32`) with %LOCALAPPDATA% set
        fake_local_appdata = tmp_path / "win_local_appdata"
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", str(fake_local_appdata))
        assert get_default_data_dir() == fake_local_appdata / APP_NAME

        # Windows (`win32`) fallback when %LOCALAPPDATA% is unset
        fake_win_profile = tmp_path / "win_user_profile"
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        monkeypatch.setenv("USERPROFILE", str(fake_win_profile))
        assert get_default_data_dir() == fake_win_profile / "AppData" / "Local" / APP_NAME

        # Linux / POSIX: ~/.ebenezer
        monkeypatch.setattr(sys, "platform", "linux")
        assert get_default_data_dir() == fake_home / ".ebenezer"


def test_rotating_0o600_zero_pii_diagnostic_log_permissions_rollover_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_data_dir = tmp_path / "diag_data"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(log_data_dir))

    try:
        log_path = configure_diagnostic_logging(data_dir=log_data_dir)
        assert log_path == log_data_dir / LOG_SUBDIR / DIAGNOSTIC_LOG_FILENAME
        assert log_path.is_file()
        assert DIAGNOSTIC_LOG_MAX_BYTES == 2 * 1024 * 1024
        assert DIAGNOSTIC_LOG_BACKUP_COUNT == 3

        if sys.platform != "win32":
            assert (log_data_dir.lstat().st_mode & 0o777) == 0o700
            assert ((log_data_dir / LOG_SUBDIR).lstat().st_mode & 0o777) == 0o700
            assert (log_path.lstat().st_mode & 0o777) == 0o600

        # Credential redaction across direct strings, tuple args, Exception args, and tracebacks
        wc_logger = logging.getLogger("ebenezer.ws1_redaction_probe")
        wc_logger.warning(
            "SimpleFIN error at %s and %s",
            "https://my_user:super_secret_pw@beta-bridge.simplefin.org/simplefin/accounts",
            ValueError("Claim failed at https://beta-bridge.simplefin.org/simplefin/claim/ClaimTok987"),
        )
        wc_logger.warning(
            "FRED request failed: https://api.stlouisfed.org/fred/series?api_key=FRED_KEY_ABC123&file_type=json "
            "Authorization: Bearer BEARER_SECRET_XYZ"
        )
        try:
            raise RuntimeError("Sync boom https://raw_tok_555@bridge.simplefin.org/s?token=QTOK_777")
        except RuntimeError as exc:
            wc_logger.error("Caught sync failure", exc_info=exc)

        contents = log_path.read_text(encoding="utf-8")
        for forbidden_secret in (
            "my_user",
            "super_secret_pw",
            "ClaimTok987",
            "FRED_KEY_ABC123",
            "BEARER_SECRET_XYZ",
            "raw_tok_555",
            "QTOK_777",
        ):
            assert forbidden_secret not in contents, f"Leaked credential {forbidden_secret!r} into ebenezer.log"
        assert "https://***:***@beta-bridge.simplefin.org/simplefin/accounts" in contents
        assert "/claim/***" in contents
        assert "api_key=***" in contents
        assert "Authorization: Bearer ***" in contents
        assert "https://***@bridge.simplefin.org/s?token=***" in contents

        # Uvicorn AccessFormatter 5-tuple arity preservation under CredentialRedactingFilter
        access_fmt = uvicorn.logging.AccessFormatter(
            fmt='%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
            use_colors=False,
        )
        rec = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg='%s - "%s %s HTTP/%s" %d',
            args=("127.0.0.1:51234", "GET", "/api/test?api_key=ACCESS_SECRET_321", "1.1", 200),
            exc_info=None,
        )
        assert CredentialRedactingFilter().filter(rec) is True
        formatted_access = access_fmt.format(rec)
        assert "ACCESS_SECRET_321" not in formatted_access
        assert "/api/test?api_key=***" in formatted_access
        assert "200 OK" in formatted_access

        # Rollover verification: 3 backups max (`ebenezer.log.1..3`), all `0o600` on POSIX
        rot_dir = tmp_path / "rollover_dir"
        rot_log = resolve_diagnostic_log_path(data_dir=rot_dir)
        small_handler = PrivateRotatingFileHandler(
            filename=rot_log,
            maxBytes=256,
            backupCount=3,
        )
        small_handler.setFormatter(ZeroPiiLogFormatter())
        rot_logger = logging.getLogger("ebenezer.ws1_rollover_only")
        rot_logger.propagate = False
        rot_logger.setLevel(logging.INFO)
        rot_logger.addHandler(small_handler)
        try:
            for idx in range(30):
                rot_logger.info("Diagnostic rollover line %02d padding=%s", idx, "x" * 60)
        finally:
            rot_logger.removeHandler(small_handler)
            small_handler.close()

        assert rot_log.is_file()
        for b_idx in (1, 2, 3):
            b_file = Path(f"{rot_log}.{b_idx}")
            assert b_file.is_file(), f"Missing expected backup {b_file}"
            if sys.platform != "win32":
                assert (b_file.lstat().st_mode & 0o777) == 0o600
        assert not Path(f"{rot_log}.4").exists()
        if sys.platform != "win32":
            assert (rot_log.lstat().st_mode & 0o777) == 0o600

        # Relative `data_dir` path reuses the same single open handler instance without reopening
        rel_dir = os.path.relpath(str(log_data_dir), os.getcwd())
        handlers_before = [
            h for h in logging.getLogger("ebenezer").handlers if isinstance(h, PrivateRotatingFileHandler)
        ]
        assert len(handlers_before) == 1
        assert configure_diagnostic_logging(data_dir=rel_dir) is not None
        handlers_after = [
            h for h in logging.getLogger("ebenezer").handlers if isinstance(h, PrivateRotatingFileHandler)
        ]
        assert handlers_after == handlers_before

        # Symlink rejection on log file & backup targets
        sym_dir = tmp_path / "sym_check"
        sym_logs = sym_dir / LOG_SUBDIR
        sym_logs.mkdir(parents=True, exist_ok=True)
        decoy = tmp_path / "outside_decoy.log"
        decoy.write_text("decoy", encoding="utf-8")
        (sym_logs / DIAGNOSTIC_LOG_FILENAME).symlink_to(decoy)
        with pytest.raises(ValueError, match="symbolic link"):
            resolve_diagnostic_log_path(data_dir=sym_dir)
    finally:
        close_diagnostic_file_handlers()


def test_windowless_none_stdout_stderr_live_uvicorn_boot(tmp_path: Path) -> None:
    """
    Simulates `PyInstaller --windowed` (`sys.stdout = None`, `sys.stderr = None` BEFORE importing
    `ebenezer.main` or configuring `uvicorn.Config`), booting a live Uvicorn HTTP server on an
    ephemeral loopback port and verifying `HTTP 200` across HTML + API routes and `0o600` file logs.
    """
    assert stream_is_writable(None) is False
    assert stream_supports_ansi(None) is False

    wl_data_dir = tmp_path / "windowless_data"
    wl_data_dir.mkdir(parents=True, exist_ok=True)

    windowless_script = """
import json, pathlib, socket, sys, threading, time, urllib.request

real_stderr = sys.stderr
sys.stdout = None
sys.stderr = None

try:
    import uvicorn
    from ebenezer.logging_setup import build_uvicorn_log_config
    from ebenezer.main import app

    assert sys.stdout is None and sys.stderr is None
    data_dir = pathlib.Path(sys.argv[1])
    log_cfg = build_uvicorn_log_config(data_dir=data_dir)
    assert log_cfg["formatters"]["default"]["use_colors"] is False
    assert log_cfg["formatters"]["access"]["use_colors"] is False
    assert log_cfg["handlers"]["default"]["class"] == "logging.NullHandler"
    assert log_cfg["handlers"]["access"]["class"] == "logging.NullHandler"

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=log_cfg)
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()

    deadline = time.time() + 8.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)
    else:
        raise RuntimeError("Timed out booting windowless Uvicorn server")

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as r_html:
            assert r_html.status == 200
            assert b"Ebenezer Money" in r_html.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state/revision", timeout=5.0) as r_rev:
            assert r_rev.status == 200
            assert int(json.loads(r_rev.read().decode("utf-8"))["state_revision"]) >= 1
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dashboard", timeout=5.0) as r_dash:
            assert r_dash.status == 200
            dash_payload = json.loads(r_dash.read().decode("utf-8"))
            assert "widgets" in dash_payload and "market_price_freshness" in dash_payload
    finally:
        server.should_exit = True
        t.join(timeout=5.0)
except BaseException as exc:
    import traceback
    traceback.print_exc(file=real_stderr)
    sys.exit(1)
"""
    env = dict(os.environ)
    env["EBENEZER_DATA_DIR"] = str(wl_data_dir)
    env.pop("EBENEZER_DB_PATH", None)
    env["EBENEZER_SNAPSHOT_PATH"] = str(wl_data_dir / "dashboard_snapshot.json")
    env["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
    env["EBENEZER_OFFLINE_EOD_PATH"] = ""
    env["EBENEZER_DISABLE_BACKGROUND_POLLING"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    proc = subprocess.run(
        [sys.executable, "-c", windowless_script, str(wl_data_dir)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Windowless Uvicorn boot failed:\n{proc.stderr}"

    log_file = wl_data_dir / LOG_SUBDIR / DIAGNOSTIC_LOG_FILENAME
    assert log_file.is_file()
    if sys.platform != "win32":
        assert (log_file.lstat().st_mode & 0o777) == 0o600
    assert log_file.stat().st_size > 0


def test_global_database_version_error_and_sanitized_500_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    err_data_dir = tmp_path / "err_handler_data"
    err_data_dir.mkdir(parents=True, exist_ok=True)
    bad_db_path = err_data_dir / "future_version_household.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(err_data_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(bad_db_path))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(err_data_dir / "dashboard_snapshot.json"))

    # Seed a non-demo database with a newer schema version (`99.1.0`) so init_database raises DatabaseVersionError
    init_database(db_path=bad_db_path)
    with get_db_connection(db_path=bad_db_path, write=True) as conn:
        conn.execute("UPDATE system_state SET app_version = '99.1.0' WHERE id = 1")

    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="ebenezer"):
            with TestClient(wc_main.app, raise_server_exceptions=False) as client:
                # 1. GET /api/* returns HTTP 409 JSON (logged at WARNING, zero ERROR logs)
                r_api = client.get("/api/dashboard")
                assert r_api.status_code == 409
                assert r_api.headers.get("cache-control") == "no-store"
                assert r_api.headers.get("x-content-type-options") == "nosniff"
                api_body = r_api.json()
                assert api_body["error_code"] == "database_version_mismatch"
                assert api_body["app_version"] == APP_VERSION
                assert "99.1.0" in api_body["detail"]

                # 1b. GET /api/events/stream returns HTTP 409 JSON pre-stream (zero HTTP 200 EOF / ERROR logs)
                r_sse = client.get("/api/events/stream")
                assert r_sse.status_code == 409
                assert r_sse.json()["error_code"] == "database_version_mismatch"

                # 2. GET / returns clear HTTP 409 standalone HTML upgrade notice (token-styled, zero inline JS)
                r_html = client.get("/")
                assert r_html.status_code == 409
                assert "text/html" in (r_html.headers.get("content-type") or "")
                assert r_html.headers.get("cache-control") == "no-store"
                assert r_html.headers.get("x-content-type-options") == "nosniff"
                html_text = r_html.text
                assert "Database Version Conflict (HTTP 409)" in html_text
                assert f"v{APP_VERSION}" in html_text
                assert "99.1.0" in html_text
                assert "<script" not in html_text.lower()
                # Verify zero raw hex colors outside `:root { ... }` and 100% defined CSS custom properties
                root_match = re.search(r":root\s*\{([^}]*)\}", html_text, flags=re.S)
                assert root_match is not None
                defined_vars = set(re.findall(r"(--[a-zA-Z0-9_-]+)\s*:", root_match.group(1)))
                referenced_vars = set(re.findall(r"var\(\s*(--[a-zA-Z0-9_-]+)\s*\)", html_text))
                assert referenced_vars and referenced_vars.issubset(defined_vars), (
                    f"Undefined CSS custom properties in 409 HTML: {sorted(referenced_vars - defined_vars)}"
                )
                style_without_root = re.sub(r":root\s*\{[^}]*\}", "", html_text, flags=re.S)
                assert re.findall(r"#[0-9a-fA-F]{3,8}\b", style_without_root) == []

        # Shutdown on an incompatible `99.1.0` DB must not open `write=True` or checkpoint it
        assert checkpoint_database_wal(db_path=bad_db_path) is None
        assert any(rec.levelno == logging.WARNING for rec in caplog.records)
        assert [rec for rec in caplog.records if rec.levelno >= logging.ERROR] == []

        # 3. Restore valid DB version and inject an unexpected internal exception on an API call
        with get_db_connection(db_path=bad_db_path, write=True) as conn:
            conn.execute("UPDATE system_state SET app_version = ? WHERE id = 1", (APP_VERSION,))

        def _exploding_guides() -> List[Any]:
            raise RuntimeError(
                "INTERNAL_DB_PATH=/Users/secret_person/private_ledger.db "
                "https://secret_tok_888@bridge.simplefin.org/simplefin"
            )

        monkeypatch.setattr(wc_main, "list_guides", _exploding_guides)

        with TestClient(wc_main.app, raise_server_exceptions=False) as client:
            r_500 = client.get("/api/guides")
            assert r_500.status_code == 500
            assert r_500.headers.get("cache-control") == "no-store"
            assert r_500.headers.get("x-content-type-options") == "nosniff"
            assert r_500.headers.get("x-frame-options") == "DENY"
            assert "content-security-policy" in r_500.headers

            raw_500_text = r_500.text
            for leaked in (
                "Traceback",
                "INTERNAL_DB_PATH",
                "/Users/secret_person/private_ledger.db",
                "secret_tok_888",
                "_exploding_guides",
            ):
                assert leaked not in raw_500_text, f"HTTP 500 response leaked internal detail: {leaked!r}"

            err_json = r_500.json()
            error_id = err_json["error_id"]
            assert re.fullmatch(r"[0-9a-f]{8}", error_id) is not None
            assert error_id in err_json["detail"]

        # Full traceback is recorded in ebenezer.log under matching error_id with credentials scrubbed
        log_path = err_data_dir / LOG_SUBDIR / DIAGNOSTIC_LOG_FILENAME
        assert log_path.is_file()
        log_text = log_path.read_text(encoding="utf-8")
        assert f"[error_id={error_id}]" in log_text
        assert "Traceback (most recent call last):" in log_text
        assert "_exploding_guides" in log_text
        assert "secret_tok_888" not in log_text
        assert "https://***@bridge.simplefin.org/simplefin" in log_text
    finally:
        close_diagnostic_file_handlers()


def test_lifespan_awaits_cancelled_background_tasks_and_truncates_wal_under_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wal_dir = tmp_path / "wal_shutdown_data"
    wal_dir.mkdir(parents=True, exist_ok=True)
    db_file = wal_dir / "shutdown_wal.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(wal_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(wal_dir / "dashboard_snapshot.json"))
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "0")

    init_database(db_path=db_file)

    events: List[str] = []
    prewarm_entered = threading.Event()
    real_checkpoint = wc_main.checkpoint_database_wal

    def _slow_prewarm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        prewarm_entered.set()
        time.sleep(0.12)
        events.append("prewarm_thread_finished")
        return {}

    def _spy_checkpoint(db_path: Path | None = None) -> tuple[int, int, int] | None:
        # Acquire & release DB_WRITE_LOCK verification: checkpoint_database_wal acquires DB_WRITE_LOCK
        events.append("checkpoint_called")
        res = real_checkpoint(db_path=db_path)
        events.append("checkpoint_finished")
        return res

    monkeypatch.setattr(wc_main, "build_complete_dashboard_payload", _slow_prewarm)
    monkeypatch.setattr(wc_main, "checkpoint_database_wal", _spy_checkpoint)

    # Hold an idle passive connection (no active transaction) so closing `raw_writer` does not
    # trigger SQLite's last-connection-close auto-checkpoint, leaving real frames in `-wal`
    # until `lifespan` teardown runs `PRAGMA wal_checkpoint(TRUNCATE);`.
    passive_conn = sqlite3.connect(str(db_file))
    passive_conn.execute("SELECT state_revision FROM system_state").fetchall()
    raw_writer = sqlite3.connect(str(db_file))
    raw_writer.execute("PRAGMA journal_mode=WAL;")
    raw_writer.execute("PRAGMA wal_autocheckpoint=0;")

    try:
        with TestClient(wc_main.app) as client:
            assert prewarm_entered.wait(timeout=3.0)
            r_rev = client.get("/api/state/revision")
            assert r_rev.status_code == 200
            raw_writer.execute(
                "UPDATE system_state SET state_revision = state_revision + 1 WHERE id = 1"
            )
            raw_writer.commit()
            raw_writer.close()
            wal_file = Path(f"{db_file}-wal")
            assert wal_file.is_file() and wal_file.stat().st_size > 0
    finally:
        passive_conn.close()
        close_diagnostic_file_handlers()

    # Background task completed/unwound BEFORE shutdown WAL checkpoint executed
    assert events.index("prewarm_thread_finished") < events.index("checkpoint_called")
    assert "checkpoint_finished" in events

    # `-wal` file was checkpointed and truncated to 0 bytes, and committed revision persisted in `.db`
    wal_file = Path(f"{db_file}-wal")
    assert not wal_file.exists() or wal_file.stat().st_size == 0
    with get_db_connection(db_path=db_file, write=False) as vconn:
        rev = int(vconn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()[0])
    assert rev >= 2

    # Verify DB_WRITE_LOCK serialization directly on `checkpoint_database_wal`
    lock_held_on_pragma: List[bool] = []
    real_get_conn = get_db_connection

    from contextlib import contextmanager
    import ebenezer.db.connection as db_conn_mod

    @contextmanager
    def _tracking_conn(db_path: Any = None, write: bool = False):
        with real_get_conn(db_path=db_path, write=write) as c:
            lock_held_on_pragma.append(bool(write and DB_WRITE_LOCK._is_owned()))  # type: ignore[attr-defined]
            yield c

    monkeypatch.setattr(db_conn_mod, "get_db_connection", _tracking_conn)
    cp_tuple = checkpoint_database_wal(db_path=db_file)
    assert cp_tuple is not None and cp_tuple[0] == 0
    assert lock_held_on_pragma == [True]
