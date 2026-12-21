"""
Minimal E2E pytest fixtures relying on root `tests/conftest.py` `_hermetic_test_sandbox`.
"""

from pathlib import Path
from typing import Callable, Dict, Any, Generator
from fastapi.testclient import TestClient
import pytest

from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded
from tests.e2e._cdp_helper import CdpBrowser, LiveAppServer
from tests.e2e._helpers import load_sample_via_http


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]):
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"rep_{rep.when}", rep)


@pytest.fixture()
def e2e_empty_client(empty_db_path: Path) -> Generator[TestClient, None, None]:
    """Opaque-box FastAPI TestClient over a clean, hermetic, market-seeded sandbox DB."""
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def e2e_load_sample(
    e2e_empty_client: TestClient, empty_db_path: Path
) -> Callable[[str, bool], Dict[str, Any]]:
    """Loads any of the 5 committed sample backups through POST /api/backup/import."""

    def _load(name: str, shift_dates: bool = True) -> Dict[str, Any]:
        res = load_sample_via_http(e2e_empty_client, name, shift_dates=shift_dates)
        ensure_market_data_seeded(db_path=empty_db_path)
        return res

    return _load


@pytest.fixture()
def e2e_live_server(empty_db_path: Path) -> Generator[LiveAppServer, None, None]:
    """Single-worker threaded Uvicorn server over the hermetic sandbox DB."""
    srv = LiveAppServer(app).start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture()
def cdp_browser(
    e2e_live_server: LiveAppServer,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> Generator[CdpBrowser, None, None]:
    """
    Headless Chromium CDP controller.
    Stops Chrome *before* Uvicorn shutdown to avoid teardown /api/state/revision races.
    """
    browser = CdpBrowser(e2e_live_server.base_url, tmp_path).start()
    failed_before = getattr(request.node, "rep_call", None)
    try:
        yield browser
    finally:
        # Assert clean only if the test body itself did not already fail
        rep_call = getattr(request.node, "rep_call", failed_before)
        body_failed = bool(rep_call and rep_call.failed)
        try:
            if not body_failed:
                browser.assert_clean("teardown")
        finally:
            browser.close()
