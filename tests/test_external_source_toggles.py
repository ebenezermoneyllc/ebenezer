"""
Unit and API tests for External Data Source Controls (`enable_simplefin`, `Daily`/`Manual`
`market_poll_interval`), legacy `0.3.0–0.5.0` schema/backup migrations, SimpleFIN opt-in
isolation, and offline historical-data network guards (`v0.6.0`).
"""
from ebenezer.finance.date_utils import eastern_today

import base64
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

from curl_cffi import requests as cffi_requests
from fastapi.testclient import TestClient
import pytest

from ebenezer.config import (
    DEFAULT_ENABLE_SIMPLEFIN,
    DEFAULT_MARKET_POLL_INTERVAL,
    MARKET_POLL_INTERVALS,
)
from ebenezer.database import (
    ConflictError,
    DatabaseVersionError,
    create_account,
    export_backup_dict,
    get_user_profile,
    import_backup_dict,
    init_database,
    update_user_profile,
)
import ebenezer.finance.historical_data as historical_data
from ebenezer.ingestion import exchange_simplefin_setup_token, sync_simplefin_transactions
from ebenezer.main import app
import ebenezer.market_data as market_data
from ebenezer.secrets_store import has_simplefin_access_url, resolve_datafile_slug_for_db_path


def test_defaults_and_legacy_schema_and_backup_migrations(tmp_path: Path):
    assert DEFAULT_ENABLE_SIMPLEFIN is False
    assert DEFAULT_MARKET_POLL_INTERVAL == "Daily"
    assert set(MARKET_POLL_INTERVALS.keys()) == {"Daily", "Manual"}

    fresh_db = tmp_path / "fresh.db"
    init_database(db_path=fresh_db)
    prof = get_user_profile(db_path=fresh_db)
    assert "enable_yahoo_finance" not in prof
    assert "enable_treasury_yields" not in prof
    assert prof["enable_simplefin"] is False
    assert prof["market_poll_interval"] == "Daily"

    for invalid_mode in ("Disabled", "15m", "1h", "Every5m"):
        with pytest.raises(ValueError, match="Invalid market_poll_interval"):
            update_user_profile({"market_poll_interval": invalid_mode}, db_path=fresh_db)

    # 1. Pre-0.3.0 SQLite DB lacking `system_state.app_version` raises `DatabaseVersionError` cleanly
    legacy_db = tmp_path / "legacy_upgrade.db"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with closing(sqlite3.connect(str(legacy_db))) as conn:
        conn.executescript(
            f"""
        CREATE TABLE system_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            state_revision INTEGER NOT NULL DEFAULT 1,
            last_mutation_type TEXT NOT NULL DEFAULT 'init',
            last_mutation_at TEXT NOT NULL,
            last_market_poll_at TEXT NOT NULL,
            last_projection_poll_at TEXT NOT NULL
        );
        INSERT INTO system_state VALUES (1, 1, 'init', '{now_iso}', '{now_iso}', '{now_iso}');
        CREATE TABLE user_profile (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            version INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL
        );
        INSERT INTO user_profile (id, updated_at) VALUES (1, '{now_iso}');
        """
        )
        conn.commit()

    with pytest.raises(DatabaseVersionError):
        init_database(db_path=legacy_db)

    # 2. Retired `market_poll_interval` values ('Disabled', '15m', '1h') fail fast with ValueError on backup restore
    for retired_interval in ("Disabled", "15m", "1h"):
        bad_poll_bak = json.loads(json.dumps(export_backup_dict(db_path=fresh_db)))
        bad_poll_bak["tables"]["user_profile"][0]["market_poll_interval"] = retired_interval
        with pytest.raises(ValueError, match="Invalid market_poll_interval"):
            import_backup_dict(bad_poll_bak, db_path=tmp_path / f"bad_poll_{retired_interval}.db")

    # 3. Case-insensitive 'manual'/'daily' normalize cleanly; inline `simplefin_access_url` and legacy yahoo/treasury flags are ignored
    backup = export_backup_dict(db_path=fresh_db)
    backup["tables"]["user_profile"][0]["market_poll_interval"] = "manual"
    backup["tables"]["user_profile"][0].pop("enable_simplefin", None)
    backup["tables"]["user_profile"][0]["simplefin_access_url"] = "https://bridge.simplefin.org/simplefin/abc"

    restored_db = tmp_path / "restored_clean.db"
    import_backup_dict(backup, db_path=restored_db)
    restored_prof = get_user_profile(db_path=restored_db)
    assert restored_prof["market_poll_interval"] == "Manual"
    assert restored_prof["enable_simplefin"] is False
    assert restored_prof["has_simplefin_credentials"] is False

    both_off_bak = json.loads(json.dumps(export_backup_dict(db_path=fresh_db)))
    both_off_bak["tables"]["user_profile"][0].pop("market_poll_interval", None)
    both_off_bak["tables"]["user_profile"][0]["enable_yahoo_finance"] = False
    both_off_bak["tables"]["user_profile"][0]["enable_treasury_yields"] = False
    both_off_db = tmp_path / "restored_omitted_poll.db"
    import_backup_dict(both_off_bak, db_path=both_off_db)
    assert get_user_profile(db_path=both_off_db)["market_poll_interval"] == "Daily"


def test_manual_mode_accepts_register_holdings_while_strategy_sleeves_require_30_eod_bars(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")

    def _forbid_yahoo(*args, **kwargs):
        raise AssertionError(f"Prohibited outbound Yahoo Finance call: {args}")

    monkeypatch.setattr(cffi_requests.Session, "get", _forbid_yahoo)
    monkeypatch.setattr(market_data, "download_ticker_data", _forbid_yahoo)

    with TestClient(app) as client:
        prof0 = client.get("/api/profile").json()
        p_upd = client.patch(
            "/api/profile",
            json={
                "market_poll_interval": "Manual",
                "expected_version": prof0["version"],
            },
        )
        assert p_upd.status_code == 200

        # Seeded ETFs (VTI, BND) work cleanly on strategy, transactions, eod feed, and dashboard
        ok_strat = client.put(
            "/api/portfolio/strategy",
            json={
                "sleeves": [
                    {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "none"},
                    {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
                ]
            },
        )
        assert ok_strat.status_code == 200

        acct = client.post("/api/accounts", json={"name": "Brokerage", "account_type": "taxable"}).json()
        today_iso = eastern_today().isoformat()
        client.post(
            "/api/transactions",
            json={
                "account_id": acct["id"],
                "posted_date": today_iso,
                "tx_type": "opening_cash",
                "payee": "Opening",
                "amount": 10000.0,
            },
        )
        # Register transactions accept ANY syntactically valid symbol (incl. offline/CIT symbols) at register price
        ok_cit_tx = client.post(
            "/api/transactions",
            json={
                "account_id": acct["id"],
                "posted_date": today_iso,
                "tx_type": "buy",
                "payee": "Buy 401k CIT",
                "ticker": "CIT401K2055",
                "shares_delta": 20.0,
                "price_per_share": 50.0,
            },
        )
        assert ok_cit_tx.status_code == 200

        ok_feed = client.get("/api/market-feed/eod?tickers=SPY")
        assert ok_feed.status_code == 200
        assert "SPY" in ok_feed.json()["tickers"]

        # Uncached non-public ticker still fails cleanly (HTTP 400) on portfolio_sleeves, saved_strategies & eod feed
        bad_strat = client.put(
            "/api/portfolio/strategy",
            json={"sleeves": [{"ticker": "ZZZZUNCACHED", "target_weight_pct": 100.0, "trend_rule": "none"}]},
        )
        assert bad_strat.status_code == 400

        bad_saved = client.post(
            "/api/saved-strategies",
            json={
                "name": "Uncached Test",
                "sleeves": [{"ticker": "ZZZZUNCACHED", "target_weight_pct": 100.0, "trend_rule": "none"}],
            },
        )
        assert bad_saved.status_code == 400

        bad_feed = client.get("/api/market-feed/eod?tickers=ZZZZUNCACHED")
        assert bad_feed.status_code == 400

        dash = client.get("/api/dashboard")
        assert dash.status_code == 200
        sync_st = dash.json()["widgets"]["sync_and_polling_status"]
        assert sync_st["market_poll_interval"] == "Manual"
        assert sync_st["enable_simplefin"] is False
        assert "enable_yahoo_finance" not in sync_st
        assert "enable_treasury_yields" not in sync_st


def test_simplefin_and_offline_historical_data_guards(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    chk = create_account("Checking", "checking", db_path=empty_db_path)
    sfin_mock = {
        "accounts": [
            {
                "id": "sfin-1",
                "transactions": [
                    {
                        "id": "tx-1",
                        "posted": eastern_today().isoformat(),
                        "amount": -42.50,
                        "description": "Local Cafe",
                    }
                ],
            }
        ]
    }

    # SimpleFIN defaults to False -> rejected at both Python and HTTP layers
    with pytest.raises(ValueError, match="SimpleFIN Bank Sync is disabled in Settings"):
        sync_simplefin_transactions(chk["id"], mock_payload=sfin_mock, db_path=empty_db_path)

    fake_token = base64.b64encode(b"https://bridge.simplefin.org/simplefin/claim/xyz").decode("ascii")
    with pytest.raises(ValueError, match="SimpleFIN Bank Sync is disabled in Settings"):
        exchange_simplefin_setup_token(fake_token, db_path=empty_db_path)

    with TestClient(app) as client:
        r_blocked = client.post(
            "/api/transactions/import-simplefin",
            json={"account_id": chk["id"], "mock_payload": sfin_mock},
        )
        assert r_blocked.status_code == 400
        assert r_blocked.json()["detail"] == "SimpleFIN Bank Sync is disabled in Settings."

        prof = client.get("/api/profile").json()
        client.patch(
            "/api/profile",
            json={"enable_simplefin": True, "expected_version": prof["version"]},
        )
        r_allowed = client.post(
            "/api/transactions/import-simplefin",
            json={"account_id": chk["id"], "mock_payload": sfin_mock},
        )
        assert r_allowed.status_code == 200
        assert r_allowed.json()["imported_count"] == 1

    # Verify historical_data.py honors EBENEZER_OFFLINE_MARKET_DATA=1 with zero network calls
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    historical_data.clear_historical_memory_cache()

    with patch.object(historical_data.httpx, "Client", side_effect=AssertionError("FRED HTTP blocked")):
        with pytest.raises(ValueError, match="EBENEZER_OFFLINE_MARKET_DATA=1"):
            historical_data.load_fred_public_data("CPIAUCNS")
        with pytest.raises(ValueError, match="EBENEZER_OFFLINE_MARKET_DATA=1"):
            historical_data.load_shiller_dataset()

    with patch.object(historical_data, "download_ticker_data", side_effect=AssertionError("Yahoo blocked")):
        with pytest.raises(ValueError, match="EBENEZER_OFFLINE_MARKET_DATA=1"):
            historical_data.load_sp500_raw_data()
        with pytest.raises(ValueError, match="EBENEZER_OFFLINE_MARKET_DATA=1"):
            historical_data.load_nikkei_raw_data()
        with pytest.raises(ValueError, match="EBENEZER_OFFLINE_MARKET_DATA=1"):
            historical_data.update_shiller_monthly_dividends()


def test_backup_import_simplefin_validation_no_auto_enable_and_post_commit_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_dir = tmp_path / "data_sfin_bak"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)

    src_db = data_dir / "src.db"
    init_database(db_path=src_db)
    base_bak = export_backup_dict(db_path=src_db)

    # 1. Inline `simplefin_access_url` values in backup JSON are ignored with zero `secrets.json` write
    for inline_sfin in (
        "https://user_ok:pass_ok@beta-bridge.simplefin.org/simplefin",
        "http://bridge.simplefin.org/simplefin/abc",
        "https://127.0.0.1/simplefin",
        12345,
    ):
        target_db = data_dir / "ignored_sfin.db"
        init_database(db_path=target_db)
        target_slug = resolve_datafile_slug_for_db_path(db_path=target_db)
        inline_bak = json.loads(json.dumps(base_bak))
        inline_bak["tables"]["user_profile"][0]["enable_simplefin"] = False
        inline_bak["tables"]["user_profile"][0]["simplefin_access_url"] = inline_sfin
        import_backup_dict(inline_bak, db_path=target_db)
        assert not (data_dir / "secrets.json").exists()
        assert has_simplefin_access_url(target_slug, data_dir=data_dir) is False
        assert get_user_profile(db_path=target_db)["enable_simplefin"] is False

    # 2. Failed mid-transaction import (invalid transaction after user_profile) rolls back SQLite & leaves secrets.json untouched
    rollback_db = data_dir / "rollback_sfin.db"
    init_database(db_path=rollback_db)
    rollback_slug = resolve_datafile_slug_for_db_path(db_path=rollback_db)
    fail_bak = json.loads(json.dumps(base_bak))
    fail_bak["tables"]["user_profile"][0]["simplefin_access_url"] = (
        "https://user_rb:pass_rb@beta-bridge.simplefin.org/simplefin"
    )
    fail_bak["tables"]["transactions"] = [{"account_id": None, "posted_date": ""}]
    with pytest.raises(ValueError):
        import_backup_dict(fail_bak, db_path=rollback_db)
    assert not (data_dir / "secrets.json").exists()
    assert has_simplefin_access_url(rollback_slug, data_dir=data_dir) is False

    # 3. Failed update_user_profile (stale expected_version) does not mutate secrets.json
    prof = get_user_profile(db_path=rollback_db)
    with pytest.raises(ConflictError):
        update_user_profile(
            {"simplefin_access_url": "https://user_c:pass_c@beta-bridge.simplefin.org/simplefin"},
            expected_version=int(prof["version"]) + 99,
            db_path=rollback_db,
        )
    assert not (data_dir / "secrets.json").exists()

    # 4. Explicit enable_simplefin=True in backup is honored on user_profile without writing secrets.json
    explicit_db = data_dir / "explicit_sfin.db"
    init_database(db_path=explicit_db)
    good_bak = json.loads(json.dumps(base_bak))
    good_bak["tables"]["user_profile"][0]["enable_simplefin"] = True
    good_bak["tables"]["user_profile"][0]["simplefin_access_url"] = (
        "https://user_ok:pass_ok@beta-bridge.simplefin.org/simplefin"
    )
    import_backup_dict(good_bak, db_path=explicit_db)
    restored = get_user_profile(db_path=explicit_db)
    assert restored["enable_simplefin"] is True
    assert restored["has_simplefin_credentials"] is False
    assert not (data_dir / "secrets.json").exists()
