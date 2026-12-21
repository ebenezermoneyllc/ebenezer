"""
Tax-Year Vintage, Legacy Secret Key Pruning, Yahoo Rate-Limit vs. Network-Unreachable
Status Split, and Legal Disclosure Unit Tests:
  1. Single-source statutory tax-year vintage (`STATUTORY_TAX_MODEL_YEAR == 2026`) and timezone-aware
     `user_today(user_timezone)` rollover at `2026-12-31T23:30:00Z` (`Asia/Tokyo` vs `America/New_York`).
  2. Harmless ignoring/pruning of legacy `fred_api_key` keys in `secrets.json` and HTTP 429 cooldown
     blocking on Yahoo `^IRX` yield refresh.
  3. Separate `"rate_limited"` vs. `"network_unreachable"` status flags in `refresh_intraday_quotes`
     and `backfill_historical_register_prices`.
  4. Plain-English privacy/disclaimer hygiene (`privacy.md`, `about.md`, `disclaimer.md`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import types
from typing import Any

import pytest

from ebenezer.config import STATUTORY_TAX_MODEL_YEAR, get_default_data_dir
from ebenezer.db.accounts_and_portfolios import create_account
from ebenezer.db.profile_and_quotes import update_user_profile
from ebenezer.db.transactions import create_transaction
import ebenezer.finance.date_utils as date_utils
import ebenezer.market_data as market_data
import ebenezer.secrets_store as secrets_store

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_statutory_tax_model_year_and_timezone_rollover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert STATUTORY_TAX_MODEL_YEAR == 2026

    # Timezone boundary check: 2026-12-31T23:30:00Z is already 2027-01-01 in Asia/Tokyo (> 2026)
    # while still 2026-12-31 in America/New_York (== 2026).
    fixed_utc = datetime(2026, 12, 31, 23, 30, 0, tzinfo=timezone.utc)

    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            if tz is None:
                return fixed_utc.replace(tzinfo=None)
            return fixed_utc.astimezone(tz)

    import datetime as _dt_mod

    proxy_attrs = {k: getattr(_dt_mod, k) for k in dir(_dt_mod) if not k.startswith("__")}
    proxy_attrs["datetime"] = _FixedDateTime
    monkeypatch.setattr(date_utils, "datetime", types.SimpleNamespace(**proxy_attrs))

    tokyo_today = date_utils.user_today("Asia/Tokyo")
    ny_today = date_utils.user_today("America/New_York")
    assert tokyo_today.isoformat() == "2027-01-01"
    assert ny_today.isoformat() == "2026-12-31"
    assert (tokyo_today.year > STATUTORY_TAX_MODEL_YEAR) is True
    assert (ny_today.year > STATUTORY_TAX_MODEL_YEAR) is False


def test_legacy_fred_key_pruning_and_irx_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setenv("FRED_API_KEY", "legacy_env_key_must_be_ignored")
    market_data.reset_yahoo_rate_limit_state()

    # 1. Any legacy `"fred_api_key"` key sitting in `secrets.json` is safely ignored and dropped on write
    sec_path = get_default_data_dir() / secrets_store.SECRETS_FILENAME
    sec_path.parent.mkdir(parents=True, exist_ok=True)
    sec_path.write_text(
        json.dumps(
            {
                "version": 1,
                "format": "posix_0600_v1",
                "simplefin": {"my_household": "https://user:pass@beta-bridge.simplefin.org/simplefin"},
                "fred_api_key": "legacy_saved_fred_key",
            }
        ),
        encoding="utf-8",
    )
    assert (
        secrets_store.get_simplefin_access_url("my_household")
        == "https://user:pass@beta-bridge.simplefin.org/simplefin"
    )
    secrets_store.set_simplefin_access_url(
        "my_household", "https://user2:pass2@beta-bridge.simplefin.org/simplefin"
    )
    rewritten_payload = json.loads(sec_path.read_text(encoding="utf-8"))
    assert "fred_api_key" not in rewritten_payload

    # Active Yahoo HTTP 429 cooldown blocks `^IRX` cleanly with 0 network calls
    def _forbid_irx(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("HTTP 429 cooldown gate must block ^IRX download")

    monkeypatch.setattr(market_data, "download_ticker_data", _forbid_irx)
    market_data.reset_fred_rf_cache()
    monkeypatch.setattr(market_data, "_YAHOO_RATE_LIMIT_UNTIL_MONOTONIC", 1e15)
    rf_blocked = market_data.fetch_fred_latest_rf_by_month(
        {"1999-12": 0.052},
        force=True,
        now_utc=datetime(2026, 3, 10, 21, 0, tzinfo=timezone.utc),
    )
    assert rf_blocked == {"1999-12": pytest.approx(0.052)}
    market_data.reset_yahoo_rate_limit_state()


def test_intraday_and_backfill_rate_limited_vs_network_unreachable_split(
    tmp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    monkeypatch.setattr(market_data, "YAHOO_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(market_data, "YAHOO_INTER_TICKER_DELAY_S", 0.0)
    monkeypatch.setattr(market_data, "YAHOO_INTER_TICKER_JITTER_S", 0.0)
    update_user_profile(
        {
            "market_poll_interval_seconds": 300,
            "enable_intraday_quotes": True,
        },
        db_path=tmp_db_path,
    )
    acct = create_account(
        name="Taxable Brokerage", account_type="taxable", owner="person_1", db_path=tmp_db_path
    )
    create_transaction(
        account_id=acct["id"],
        tx_type="buy",
        posted_date="2020-01-15",
        payee="Buy SCHD",
        ticker="SCHD",
        shares_delta=10.0,
        price_per_share=58.0,
        amount=-580.0,
        db_path=tmp_db_path,
    )

    class _DnsFailingYahooSession:
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise ConnectionError("DNS resolution failed for query2.finance.yahoo.com")

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        market_data, "_get_yahoo_session", lambda reset=False: _DnsFailingYahooSession()
    )

    # 1. DNS / offline failure -> `network_unreachable=True`, `rate_limited=False`
    market_data.reset_yahoo_rate_limit_state()
    market_data.clear_intraday_session_cache()
    open_session_utc = datetime(2026, 3, 10, 15, 0, tzinfo=timezone.utc)
    intra_unreach = market_data.refresh_intraday_quotes(
        db_path=tmp_db_path, force=True, tickers=["VTI"], now_utc=open_session_utc
    )
    assert intra_unreach["rate_limited"] is False
    assert intra_unreach["network_unreachable"] is True

    market_data.reset_yahoo_rate_limit_state()
    backfill_unreach = market_data.backfill_historical_register_prices(db_path=tmp_db_path)
    assert backfill_unreach["rate_limited"] is False
    assert backfill_unreach["network_unreachable"] is True

    # 2. HTTP 429 cooldown -> `rate_limited=True`, `network_unreachable=False`
    market_data.reset_yahoo_rate_limit_state()
    monkeypatch.setattr(market_data, "_YAHOO_RATE_LIMIT_UNTIL_MONOTONIC", 1e15)

    intra_rl = market_data.refresh_intraday_quotes(
        db_path=tmp_db_path, force=True, tickers=["VTI"], now_utc=open_session_utc
    )
    assert intra_rl["rate_limited"] is True
    assert intra_rl["network_unreachable"] is False

    backfill_rl = market_data.backfill_historical_register_prices(db_path=tmp_db_path)
    assert backfill_rl["rate_limited"] is True
    assert backfill_rl["network_unreachable"] is False
    market_data.reset_yahoo_rate_limit_state()


def test_legal_privacy_and_disclaimer_disclosures() -> None:
    privacy_text = (REPO_ROOT / "ebenezer" / "data" / "legal" / "privacy.md").read_text(
        encoding="utf-8"
    )
    assert "zero market-data API keys" in privacy_text
    assert "^IRX" in privacy_text
    assert "FRED_API_KEY" not in privacy_text
    assert "DGS3MO" not in privacy_text

    about_text = (REPO_ROOT / "ebenezer" / "data" / "legal" / "about.md").read_text(
        encoding="utf-8"
    )
    assert "DGS3MO" not in about_text
    assert "^IRX" in about_text

    disclaimer_text = (REPO_ROOT / "ebenezer" / "data" / "legal" / "disclaimer.md").read_text(
        encoding="utf-8"
    )
    assert "zero runtime FRED" in disclaimer_text
    assert "not endorsed or certified by the Federal Reserve Bank of St. Louis" in disclaimer_text
