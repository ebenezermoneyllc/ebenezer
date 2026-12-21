"""
Milestone M1 Anti-Regression Suite (`v0.5.0` `defensive_sweep_ticker`):
1. Bundled `SHV` and `TFLO` empirical EOD data (`<= '2026-11-11'`), `ticker_metadata.json`,
   `CORE_BENCHMARK_TICKERS`, and `collect_needed_market_tickers` inclusion.
2. `normalize_defensive_sweep_ticker` validation & `config.py` / `models.py` exposure.
3. Deterministic `0.3.0 -> 0.5.0` and `0.4.0 -> 0.5.0` SQLite schema migrations
   (`.bak.<stored>` snapshot creation, `'BIL'` default, idempotency).
4. `0.3.0` and `0.4.0` `ebenezer_backup_v1` JSON import compatibility & atomic rejection
   of invalid or `< 30`-`'eod'`-bar/`archive_spot`-only sweep tickers.
5. `PATCH /api/profile` validation (`BIL`, `SHV`, `TFLO`, `SHY`, `CASH`, custom `>= 30` `'eod'`,
   `None` omit preservation, `409 Conflict`, `422` schema error, `400` insufficient EOD bars).
"""

from contextlib import closing
from datetime import date, timedelta
import json
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

import ebenezer
from ebenezer.config import (
    APP_VERSION,
    BUILTIN_DEFENSIVE_SWEEP_TICKERS,
    DEFAULT_DEFENSIVE_SWEEP_TICKER,
    DEFAULT_USER_PROFILE,
    build_frontend_defaults_payload,
    parse_semver,
)
from ebenezer.database import (
    export_backup_dict,
    get_db_connection,
    get_system_state,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_accounts,
    update_user_profile,
)
from tests.eod_test_fixture import load_offline_eod_fixture
from ebenezer.finance.strategy_config import normalize_defensive_sweep_ticker
from ebenezer.main import app
from ebenezer.market_data import (
    CORE_BENCHMARK_TICKERS,
    collect_needed_market_tickers,
)
from ebenezer.models import UserProfileResponse, UserProfileUpdateRequest
from ebenezer.ticker_metadata import (
    BUNDLED_METADATA_PATH,
    compute_ticker_quantitative_profile,
)


def _insert_synthetic_eod_bars(
    db_path: Path,
    ticker: str,
    count: int,
    *,
    source: str = "eod",
    start_dt: date = date(2024, 1, 2),
) -> None:
    rows = []
    for idx in range(count):
        dt_iso = (start_dt + timedelta(days=idx)).isoformat()
        px = 100.0 + idx * 0.05
        rows.append((ticker, dt_iso, px, px + 0.1, px + 0.1, 0.04, source))
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def test_bundled_shv_tflo_eod_metadata_and_market_collection(empty_db_path: Path) -> None:
    """Verifies offline fixture SHV/TFLO EOD bars <= max_end_date, TFLO metadata, and ticker collection."""
    bundle = load_offline_eod_fixture()
    assert bundle["max_end_date"] == "2026-11-11"
    tickers_map = bundle["tickers"]

    for sym in ("BIL", "SHV", "TFLO", "SHY", "^IRX"):
        assert sym in tickers_map
        bars = tickers_map[sym]
        assert len(bars) >= 3000
        assert bars[-1][0] == "2026-11-11"
        assert all(str(b[0]) <= "2026-11-11" for b in bars)

    assert tickers_map["SHV"][0][0] == "2007-01-11"
    assert tickers_map["TFLO"][0][0] == "2014-02-04"
    for sym, bars in tickers_map.items():
        assert str(bars[-1][0]) <= "2026-11-11", f"Ticker {sym} exceeded max_end_date"

    meta = json.loads(BUNDLED_METADATA_PATH.read_text(encoding="utf-8"))
    for sym in ("BIL", "SHV", "TFLO"):
        assert sym in meta
        assert meta[sym]["class"] == "Cash"
    assert meta["TFLO"]["name"] == "Short Treasury Floating Rate"

    computed_tflo = compute_ticker_quantitative_profile("TFLO", db_path=empty_db_path)
    assert meta["TFLO"]["vol"] == pytest.approx(float(computed_tflo["vol"]), abs=0.1)
    assert meta["TFLO"]["beta"] == pytest.approx(float(computed_tflo["beta"]), abs=0.02)
    assert meta["TFLO"]["max_dd"] == pytest.approx(float(computed_tflo["max_dd"]), abs=0.1)
    assert meta["TFLO"]["yrs"] == pytest.approx(float(computed_tflo["yrs"]), abs=0.1)

    for sym in ("BIL", "SHV", "TFLO", "SHY"):
        assert sym in CORE_BENCHMARK_TICKERS

    _insert_synthetic_eod_bars(empty_db_path, "SGOV", 35, source="eod")
    update_user_profile({"defensive_sweep_ticker": "SGOV"}, db_path=empty_db_path)
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        needed = collect_needed_market_tickers(conn)
        assert "SGOV" in needed

    update_user_profile({"defensive_sweep_ticker": "CASH"}, db_path=empty_db_path)
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        needed_cash = collect_needed_market_tickers(conn)
        assert "CASH" not in needed_cash


def test_normalize_defensive_sweep_ticker_and_defaults_payload() -> None:
    """Verifies normalizer edge cases, Pydantic models, and frontend defaults payload."""
    assert parse_semver(ebenezer.__version__) >= (0, 10, 0)
    assert APP_VERSION == ebenezer.__version__
    assert DEFAULT_DEFENSIVE_SWEEP_TICKER == "BIL"
    assert BUILTIN_DEFENSIVE_SWEEP_TICKERS == ("BIL", "SHV", "TFLO", "SHY", "CASH")
    assert DEFAULT_USER_PROFILE["defensive_sweep_ticker"] == "BIL"

    defaults_payload = build_frontend_defaults_payload()
    assert defaults_payload["default_defensive_sweep_ticker"] == "BIL"
    assert defaults_payload["builtin_defensive_sweep_tickers"] == ["BIL", "SHV", "TFLO", "SHY", "CASH"]
    assert defaults_payload["default_user_profile"]["defensive_sweep_ticker"] == "BIL"

    assert normalize_defensive_sweep_ticker(" shv ") == "SHV"
    assert normalize_defensive_sweep_ticker("cash") == "CASH"
    assert normalize_defensive_sweep_ticker("brk.b") == "BRK.B"
    assert normalize_defensive_sweep_ticker("^irx") == "^IRX"

    for bad_val in (None, "", "   ", True, False, 42, "MD_999", "037833100", "SPY!", "A" * 17):
        with pytest.raises(ValueError):
            normalize_defensive_sweep_ticker(bad_val, strict=True)
        assert normalize_defensive_sweep_ticker(bad_val, strict=False) == "BIL"

    req_none = UserProfileUpdateRequest(defensive_sweep_ticker=None)
    assert req_none.defensive_sweep_ticker is None
    req_ok = UserProfileUpdateRequest(defensive_sweep_ticker=" tflo ")
    assert req_ok.defensive_sweep_ticker == "TFLO"
    with pytest.raises(ValidationError):
        UserProfileUpdateRequest(defensive_sweep_ticker="MD_BAD")

    resp_default = UserProfileResponse()
    assert resp_default.defensive_sweep_ticker == "BIL"
    with pytest.raises(ValidationError):
        UserProfileResponse(defensive_sweep_ticker="")


def test_clean_080_schema_baseline_rejects_pre_080_db_files(tmp_path: Path) -> None:
    """Verifies 0.10.0+ schema baseline and pre-0.10.0 rejection."""
    from ebenezer.database import DatabaseVersionError

    db_file = tmp_path / "clean_0100.db"
    init_database(db_path=db_file)
    assert get_system_state(db_path=db_file)["app_version"] == APP_VERSION
    assert get_user_profile(db_path=db_file)["defensive_sweep_ticker"] == "BIL"

    for obsolete_ver in ("0.3.0", "0.4.0", "0.5.0", "0.6.0", "0.7.0", "0.8.0", "0.9.0"):
        bad_db = tmp_path / f"legacy_{obsolete_ver}.db"
        init_database(db_path=bad_db)
        with closing(sqlite3.connect(str(bad_db))) as conn:
            conn.execute("UPDATE system_state SET app_version = ? WHERE id = 1", (obsolete_ver,))
            conn.commit()
        with pytest.raises(DatabaseVersionError, match="obsolete pre-0.10.0 schema"):
            init_database(db_path=bad_db)


def test_backup_json_030_040_compat_and_atomic_rejection(
    tmp_path: Path,
    tmp_db_path: Path,
) -> None:
    """Verifies omitted defensive_sweep_ticker defaults to BIL, retired poll intervals fail fast, and invalid sweep tickers abort atomically."""
    omitted_backup = {
        "schema": "ebenezer_backup_v1",
        "app_version": "0.10.0",
        "tables": {
            "user_profile": [{"id": 1, "person_1_name": "Clean User"}],
            "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
            "transactions": [],
        },
    }
    target_db = tmp_path / "restore_omitted.db"
    import_backup_dict(omitted_backup, db_path=target_db)
    prof = get_user_profile(db_path=target_db)
    assert prof["defensive_sweep_ticker"] == "BIL"
    assert prof["market_poll_interval"] == "Daily"
    assert get_system_state(db_path=target_db)["app_version"] == APP_VERSION

    retired_poll_backup = {
        "schema": "ebenezer_backup_v1",
        "app_version": "0.10.0",
        "tables": {
            "user_profile": [{"id": 1, "market_poll_interval": "1h"}],
            "accounts": [],
            "transactions": [],
        },
    }
    with pytest.raises(ValueError, match="Invalid market_poll_interval"):
        import_backup_dict(retired_poll_backup, db_path=tmp_path / "retired_poll.db")

    # Normalized valid backup (" shv ") and "CASH"
    shv_backup = {
        "schema": "ebenezer_backup_v1",
        "app_version": "0.10.0",
        "tables": {
            "user_profile": [{"id": 1, "defensive_sweep_ticker": " shv "}],
            "accounts": [],
            "transactions": [],
        },
    }
    shv_db = tmp_path / "restore_shv.db"
    import_backup_dict(shv_backup, db_path=shv_db)
    assert get_user_profile(db_path=shv_db)["defensive_sweep_ticker"] == "SHV"

    # Export/import round-trip preserves defensive_sweep_ticker and app_version == APP_VERSION
    update_user_profile({"defensive_sweep_ticker": "TFLO"}, db_path=shv_db)
    exported_0100 = export_backup_dict(db_path=shv_db)
    assert exported_0100["app_version"] == APP_VERSION
    assert exported_0100["tables"]["user_profile"][0]["defensive_sweep_ticker"] == "TFLO"
    roundtrip_db = tmp_path / "roundtrip_tflo.db"
    import_backup_dict(exported_0100, db_path=roundtrip_db)
    assert get_user_profile(db_path=roundtrip_db)["defensive_sweep_ticker"] == "TFLO"

    # Atomic rejection: invalid / <30 EOD / archive_spot-only leaves existing DB untouched
    _insert_synthetic_eod_bars(tmp_db_path, "SHORT20", 20, source="eod")
    _insert_synthetic_eod_bars(tmp_db_path, "SPOT40", 40, source="archive_spot")

    before_prof = get_user_profile(db_path=tmp_db_path)
    before_accts = [a["id"] for a in list_accounts(db_path=tmp_db_path)]
    before_rev = int(get_system_state(db_path=tmp_db_path)["state_revision"])

    for bad_sweep in (None, "", True, "MD_FAKE", "037833100", "SHORT20", "SPOT40", "UNBUNDLED1"):
        bad_backup = {
            "schema": "ebenezer_backup_v1",
            "app_version": "0.6.0",
            "tables": {
                "user_profile": [{"id": 1, "defensive_sweep_ticker": bad_sweep}],
                "accounts": [{"id": 999, "name": "Should Not Exist", "account_type": "checking"}],
                "transactions": [],
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(bad_backup, db_path=tmp_db_path)

    assert get_user_profile(db_path=tmp_db_path)["defensive_sweep_ticker"] == before_prof["defensive_sweep_ticker"]
    assert [a["id"] for a in list_accounts(db_path=tmp_db_path)] == before_accts
    assert int(get_system_state(db_path=tmp_db_path)["state_revision"]) == before_rev


def test_patch_api_profile_defensive_sweep_ticker_validation(tmp_db_path: Path) -> None:
    """Verifies PATCH /api/profile validation, None omit preservation, 409 Conflict, 422 & 400."""
    _insert_synthetic_eod_bars(tmp_db_path, "CUSTOM35", 35, source="eod")
    _insert_synthetic_eod_bars(tmp_db_path, "SHORT10", 10, source="eod")
    _insert_synthetic_eod_bars(tmp_db_path, "SPOT50", 50, source="archive_spot")

    with TestClient(app) as client:
        for sym_in, sym_expected in (
            ("BIL", "BIL"),
            (" shv ", "SHV"),
            ("tflo", "TFLO"),
            ("SHY", "SHY"),
            ("cash", "CASH"),
            ("custom35", "CUSTOM35"),
        ):
            r_ok = client.patch("/api/profile", json={"defensive_sweep_ticker": sym_in})
            assert r_ok.status_code == 200, r_ok.text
            assert r_ok.json()["defensive_sweep_ticker"] == sym_expected

        # None preserves existing value ("CUSTOM35")
        r_none = client.patch("/api/profile", json={"defensive_sweep_ticker": None})
        assert r_none.status_code == 200
        assert r_none.json()["defensive_sweep_ticker"] == "CUSTOM35"
        curr_ver = int(r_none.json()["version"])

        # Optimistic concurrency 409 Conflict
        r_409 = client.patch(
            "/api/profile",
            json={"defensive_sweep_ticker": "BIL", "expected_version": curr_ver - 1},
        )
        assert r_409.status_code == 409

        # Schema rejections -> 422
        for bad_schema_val in ("", "   ", True, 123, "MD_SYNTH", "037833100", "BAD$SYM", "UNBUNDLED_XYZ"):
            r_422 = client.patch("/api/profile", json={"defensive_sweep_ticker": bad_schema_val})
            assert r_422.status_code == 422, f"Expected 422 for {bad_schema_val!r}, got {r_422.status_code}"

        # Insufficient EOD bars / archive_spot-only / unbundled offline -> 400
        for bad_eod_val in ("SHORT10", "SPOT50", "UNBUNDLED1"):
            r_400 = client.patch("/api/profile", json={"defensive_sweep_ticker": bad_eod_val})
            assert r_400.status_code == 400, f"Expected 400 for {bad_eod_val!r}, got {r_400.status_code}"

        # Manual polling mode still rejects uncached/insufficient defensive_sweep_ticker with clear error
        r_short_manual = client.patch(
            "/api/profile",
            json={"market_poll_interval": "Manual", "defensive_sweep_ticker": "SHORT10"},
        )
        assert r_short_manual.status_code == 400
        assert "30 empirical EOD bars" in r_short_manual.json()["detail"]

        r_dis = client.patch(
            "/api/profile",
            json={"market_poll_interval": "Manual", "defensive_sweep_ticker": "UNBUNDLED1"},
        )
        assert r_dis.status_code == 400
        assert "UNBUNDLED1" in r_dis.json()["detail"]
