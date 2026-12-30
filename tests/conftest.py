"""
Pytest fixtures for Ebenezer Money.
Uses isolated temporary SQLite databases (`tmp_path`) so tests are 100% hermetic.
"""

import os
from pathlib import Path
import shutil
import socket
import threading
import time
from typing import Optional, Tuple

import pytest
import uvicorn
from fastapi.testclient import TestClient

from sample_fixtures import load_sample_file
from tests._gui_dom_harness import live_gui_server as _harness_live_gui_server
from tests.eod_test_fixture import OFFLINE_EOD_FIXTURE_PATH
from ebenezer.database import checkpoint_database_wal, init_database
from ebenezer.finance.date_utils import user_today
from ebenezer.finance.decumulation_cache import BEN4D_HIGH_CACHE, STAGE1_HIGH_CACHE
from ebenezer.finance.historical_data import set_fred_api_key
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded, reset_yahoo_rate_limit_state
from ebenezer.network_access import reset_unlock_rate_limiter, set_active_listener_binding
from ebenezer.progress_tracker import reset_progress_tracker
from ebenezer.scheduler import (
    reset_corporate_action_repoll_state,
    reset_simplefin_poll_state,
)
from ebenezer.secrets_store import harden_sqlite_file_permissions

live_gui_server = _harness_live_gui_server

_WORKER_INITIAL_NY_TODAY_ISO: str = user_today("America/New_York").isoformat()
_EMPTY_DB_TEMPLATE_CACHE: Optional[Tuple[Path, str]] = None
_DEMO_DB_TEMPLATE_CACHE: Optional[Tuple[Path, str]] = None


def _finalize_checkpointed_template(tpl_path: Path) -> None:
    """Runs a `TRUNCATE` WAL checkpoint and guarantees zero `-wal`/`-shm` sidecars remain."""
    ckpt = checkpoint_database_wal(tpl_path)
    assert ckpt is not None and ckpt[0] == 0, f"WAL checkpoint busy on template {tpl_path}: {ckpt}"
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{tpl_path}{suffix}")
        if sidecar.exists():
            if suffix == "-wal":
                assert sidecar.stat().st_size == 0, (
                    f"Expected 0-byte -wal after TRUNCATE checkpoint on {tpl_path}, got {sidecar.stat().st_size}"
                )
            sidecar.unlink()
    assert not Path(f"{tpl_path}-wal").exists() and not Path(f"{tpl_path}-shm").exists()


def _get_or_build_empty_db_template(template_dir: Path, ny_year_str: str) -> Path:
    """Builds and caches a checkpointed empty+EOD-seeded SQLite template once per worker."""
    global _EMPTY_DB_TEMPLATE_CACHE
    if (
        _EMPTY_DB_TEMPLATE_CACHE is not None
        and _EMPTY_DB_TEMPLATE_CACHE[1] == ny_year_str
        and _EMPTY_DB_TEMPLATE_CACHE[0].is_file()
    ):
        return _EMPTY_DB_TEMPLATE_CACHE[0]
    tpl_path = template_dir / f"empty_seeded_{ny_year_str}.db"
    if tpl_path.exists():
        tpl_path.unlink()
    init_database(db_path=tpl_path)
    ensure_market_data_seeded(db_path=tpl_path)
    _finalize_checkpointed_template(tpl_path)
    harden_sqlite_file_permissions(tpl_path)
    _EMPTY_DB_TEMPLATE_CACHE = (tpl_path, ny_year_str)
    return tpl_path


def _get_or_build_demo_db_template(template_dir: Path, ny_today_iso: str) -> Path:
    """Builds and caches a checkpointed demo+EOD-seeded SQLite template once per worker."""
    global _DEMO_DB_TEMPLATE_CACHE
    if (
        _DEMO_DB_TEMPLATE_CACHE is not None
        and _DEMO_DB_TEMPLATE_CACHE[1] == ny_today_iso
        and _DEMO_DB_TEMPLATE_CACHE[0].is_file()
    ):
        return _DEMO_DB_TEMPLATE_CACHE[0]
    empty_tpl = _get_or_build_empty_db_template(template_dir, ny_today_iso[:4])
    demo_tpl_path = template_dir / f"demo_seeded_{ny_today_iso}.db"
    shutil.copyfile(empty_tpl, demo_tpl_path)
    harden_sqlite_file_permissions(demo_tpl_path)
    load_sample_file("demo", db_path=demo_tpl_path)
    ensure_market_data_seeded(db_path=demo_tpl_path)
    _finalize_checkpointed_template(demo_tpl_path)
    harden_sqlite_file_permissions(demo_tpl_path)
    _DEMO_DB_TEMPLATE_CACHE = (demo_tpl_path, ny_today_iso)
    return demo_tpl_path


@pytest.fixture(scope="session")
def _wc_db_template_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped directory holding checkpointed per-worker SQLite templates."""
    return tmp_path_factory.mktemp("_wc_db_templates")


@pytest.fixture(autouse=True)
def _hermetic_test_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantees 100% of tests are isolated from ~/.ebenezer/ebenezer.db and live Yahoo Finance HTTP calls."""
    reset_progress_tracker()
    reset_simplefin_poll_state()
    reset_corporate_action_repoll_state()
    reset_yahoo_rate_limit_state()
    reset_unlock_rate_limiter()
    set_active_listener_binding(None, None)
    set_fred_api_key(None)
    STAGE1_HIGH_CACHE.cache_clear()
    BEN4D_HIGH_CACHE.cache_clear()
    sandbox_dir = tmp_path / "_wc_sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(sandbox_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(sandbox_dir / "test_ebenezer.db"))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(sandbox_dir / "dashboard_snapshot.json"))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(proxy_var, raising=False)


@pytest.fixture(scope="module")
def _module_live_gui_server(tmp_path_factory: pytest.TempPathFactory):
    """Starts one hermetic single-worker FastAPI server per module per xdist worker."""
    mod_dir = tmp_path_factory.mktemp("_wc_mod_gui_server")
    mp = pytest.MonkeyPatch()
    mp.setenv("EBENEZER_DATA_DIR", str(mod_dir))
    mp.setenv("EBENEZER_DB_PATH", str(mod_dir / "mod_gui_ebenezer.db"))
    mp.setenv("EBENEZER_SNAPSHOT_PATH", str(mod_dir / "dashboard_snapshot.json"))
    mp.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    mp.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))
    mp.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 8.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)
    else:
        server.should_exit = True
        thread.join(timeout=5.0)
        mp.undo()
        raise RuntimeError("Timed out starting hermetic module GUI test server.")

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        mp.undo()


@pytest.fixture()
def empty_db_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _wc_db_template_dir: Path,
) -> Path:
    """Sandbox database with zero user rows (a brand-new install)."""
    db_file = tmp_path / "test_ebenezer.db"
    snap_file = tmp_path / "dashboard_snapshot.json"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(snap_file))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))
    curr_ny_today = user_today("America/New_York").isoformat()
    if (
        os.environ.get("EBENEZER_OFFLINE_EOD_PATH") == str(OFFLINE_EOD_FIXTURE_PATH)
        and curr_ny_today == _WORKER_INITIAL_NY_TODAY_ISO
    ):
        tpl = _get_or_build_empty_db_template(_wc_db_template_dir, curr_ny_today[:4])
        shutil.copyfile(tpl, db_file)
        harden_sqlite_file_permissions(db_file)
    else:
        init_database(db_path=db_file)
        ensure_market_data_seeded(db_path=db_file)
    return db_file


@pytest.fixture()
def sample_loader(empty_db_path: Path):
    """Callable `load(name)` that imports a sample fixture file into the sandbox database."""

    def _load(name: str):
        counts = load_sample_file(name, db_path=empty_db_path)
        ensure_market_data_seeded(db_path=empty_db_path)
        return counts

    return _load


@pytest.fixture()
def tmp_db_path(empty_db_path: Path, _wc_db_template_dir: Path) -> Path:
    """Sandbox database preloaded from the shipped demo data file (same path as a user import)."""
    curr_ny_today = user_today("America/New_York").isoformat()
    if (
        os.environ.get("EBENEZER_OFFLINE_EOD_PATH") == str(OFFLINE_EOD_FIXTURE_PATH)
        and curr_ny_today == _WORKER_INITIAL_NY_TODAY_ISO
    ):
        demo_tpl = _get_or_build_demo_db_template(_wc_db_template_dir, curr_ny_today)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{empty_db_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()
        shutil.copyfile(demo_tpl, empty_db_path)
        harden_sqlite_file_permissions(empty_db_path)
    else:
        load_sample_file("demo", db_path=empty_db_path)
        ensure_market_data_seeded(db_path=empty_db_path)
    return empty_db_path


@pytest.fixture()
def api_client(tmp_db_path: Path) -> TestClient:
    with TestClient(app) as client:
        yield client
