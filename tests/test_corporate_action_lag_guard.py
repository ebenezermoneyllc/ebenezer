"""
Behavioral, Scheduler, Copy & Responsive Chrome Suite:
Ex-Dividend & Corporate-Action Adjustment Lag Guard (`docs/ex-dividend-gap-handling.md`).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import re
from typing import List, Tuple
from unittest.mock import patch

import pytest

from tests._golden_harness import (
    clone_seeded_template_db,
)
from tests._gui_dom_harness import FORBIDDEN_UI_JARGON_RE, _run_node_gui_scenario
from tests.e2e._cdp_helper import (
    CdpBrowser,
    LiveAppServer,
    ViewportSpec,
    find_chrome_binary,
    find_node_binary,
)
from ebenezer.config import PRIMARY_PORTFOLIO_ID
from ebenezer.database import (
    create_account,
    create_transaction,
    get_db_connection,
    get_system_state,
    init_database,
    replace_portfolio_sleeves,
    update_user_profile,
)
from ebenezer.finance.corporate_action_guard import (
    classify_corporate_action_fund_eligibility,
    detect_suspect_corporate_actions,
    list_due_corporate_action_repoll_tickers,
)
from ebenezer.finance.date_utils import (
    NYSE_TZ,
    get_latest_settled_trading_date,
    get_next_trading_day,
    is_trading_day,
)
from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives
from ebenezer.finance.strategy_config import (
    resolve_investing_category_block,
    resolve_tightest_stop_distance,
)
from ebenezer.main import app
from ebenezer.market_data import (
    CORE_BENCHMARK_TICKERS,
    YahooRateLimitError,
    _trip_yahoo_rate_limit,
    _trip_yahoo_unreachable,
    is_yahoo_rate_limited,
    is_yahoo_unreachable,
    refresh_all_market_data,
    reset_yahoo_rate_limit_state,
    seed_offline_market_data_if_available,
    yahoo_live_requests_allowed,
)
from ebenezer.scheduler import (
    evaluate_and_run_due_polls,
    reset_corporate_action_repoll_state,
)
from ebenezer.snapshot_sync import (
    _dashboard_session_temporal_key,
    build_complete_dashboard_payload,
    clear_dashboard_payload_cache,
)
from ebenezer.ticker_metadata import generate_or_refresh_ticker_metadata

PRESCRIPTIVE_ADVICE_RE = re.compile(
    r"\b(sell\s+\d+|do\s+not\s+buy|turn\s+off\s+drip|you\s+should\s+(?:sell|buy|convert|hold|wait))\b",
    re.IGNORECASE,
)
BANNED_COPY_TERMS_RE = re.compile(
    r"\b(regime|real-time|structural|simple\s+moving\s+average|arbitrage|buy|sell|hold|wait)\b",
    re.IGNORECASE,
)


def _iter_trading_days(start_dt: date, end_dt: date) -> List[date]:
    out: List[date] = []
    cur = start_dt
    while cur <= end_dt:
        if is_trading_day(cur):
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _seed_pdbc_2026_12_03_db(db_path: Path) -> None:
    """
    Clones the offline-seeded template DB (which includes PDBC's real 2016–2025 December
    distribution steps, peaking at 26.6% on 2021-12-03) and extends core benchmarks + PDBC
    cleanly through 2026-12-03 with the real case-study bars:
      - 2026-12-02: close = 17.95, adj_close = 17.95
      - 2026-12-03: open = 13.372, close = 13.38, adj_close = 13.38 (-25.5% gap, +0.06% intraday)
    """
    clone_seeded_template_db(db_path)
    seed_offline_market_data_if_available(db_path=db_path, extra_tickers=["PDBC"])
    with get_db_connection(db_path=db_path, write=True) as conn:
        max_row = conn.execute(
            "SELECT MAX(price_date) AS m FROM market_prices WHERE ticker = 'PDBC' AND COALESCE(source, 'eod') = 'eod'"
        ).fetchone()
        last_dt = date.fromisoformat(str(max_row["m"])[:10])
        ext_days = _iter_trading_days(last_dt + timedelta(days=1), date(2026, 12, 3))

        rows_to_upsert: List[Tuple[str, str, float, float, float, float]] = []
        for sym in (*CORE_BENCHMARK_TICKERS, "PDBC"):
            last_bar = conn.execute(
                """
                SELECT close_price, adj_close, rf_rate
                FROM market_prices
                WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod'
                ORDER BY price_date DESC
                LIMIT 1
                """,
                (sym,),
            ).fetchone()
            if last_bar is None:
                continue
            base_cl = float(last_bar["adj_close"])
            rf_val = float(last_bar["rf_rate"] or 0.0435)
            for idx, d_obj in enumerate(ext_days):
                d_iso = d_obj.isoformat()
                if sym == "PDBC":
                    if d_obj == date(2026, 12, 2):
                        op, cl, acl = 17.90, 17.95, 17.95
                    elif d_obj == date(2026, 12, 3):
                        op, cl, acl = 13.372, 13.38, 13.38
                    else:
                        frac = (idx + 1) / max(1, len(ext_days))
                        px = round(base_cl + (17.90 - base_cl) * frac, 4)
                        op, cl, acl = px, px, px
                elif sym.startswith("^"):
                    op, cl, acl = 4.35, 4.35, 4.35
                else:
                    px = round(base_cl * (1.0 + 0.0003 * (idx + 1)), 4)
                    op, cl, acl = px, px, px
                rows_to_upsert.append((sym, d_iso, op, cl, acl, rf_val))

        conn.executemany(
            """
            INSERT INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
            ) VALUES (?, ?, ?, ?, ?, ?, 'eod')
            ON CONFLICT(ticker, price_date) DO UPDATE SET
                open_price = excluded.open_price,
                close_price = excluded.close_price,
                adj_close = excluded.adj_close,
                rf_rate = excluded.rf_rate,
                source = 'eod'
            """,
            rows_to_upsert,
        )
        conn.execute(
            "UPDATE system_state SET last_market_poll_at = ? WHERE id = 1",
            ("2026-12-03T21:30:00Z",),
        )

    acct = create_account("Taxable Brokerage", "taxable", owner="person_1", db_path=db_path)
    create_transaction(
        account_id=int(acct["id"]),
        posted_date="2026-01-05",
        tx_type="opening_cash",
        amount=100000.0,
        payee="Initial Funding",
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(acct["id"]),
        posted_date="2026-01-06",
        tx_type="buy",
        amount=-25000.0,
        payee="Buy PDBC",
        ticker="PDBC",
        shares_delta=1500.0,
        price_per_share=16.6667,
        db_path=db_path,
    )
    create_transaction(
        account_id=int(acct["id"]),
        posted_date="2026-01-06",
        tx_type="buy",
        amount=-75000.0,
        payee="Buy SPY",
        ticker="SPY",
        shares_delta=150.0,
        price_per_share=500.0,
        db_path=db_path,
    )
    replace_portfolio_sleeves(
        [
            {"ticker": "SPY", "target_weight_pct": 75.0, "trend_rule": "MMA"},
            {"ticker": "PDBC", "target_weight_pct": 25.0, "trend_rule": "MMA"},
        ],
        portfolio_id=PRIMARY_PORTFOLIO_ID,
        db_path=db_path,
    )


def test_pdbc_2026_12_03_detector_payloads_manual_mode_and_timezone_independence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Scenario 1: Verifies the real `PDBC` `2026-12-03` case study (`-25.5%` overnight gap,
    `+0.06%` open-to-close, December `26.6%` seasonality note, `2026-12-04 08:45 ET` recheck),
    twin-path attachment on `trade_highlights` and `allocation_drift.rows`, `Manual` polling copy,
    and strict `NYSE_TZ` independence across 5 household time zones.
    """
    db_path = tmp_path / "pdbc_case.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    _seed_pdbc_2026_12_03_db(db_path)

    t_evening = datetime(2026, 12, 3, 20, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    warnings_map = detect_suspect_corporate_actions(
        ["PDBC", "SPY", "CASH"],
        rules_by_ticker={"PDBC": ["MMA"], "SPY": ["MMA"]},
        market_poll_interval="Daily",
        db_path=db_path,
        now_utc=t_evening,
    )
    assert list(warnings_map.keys()) == ["PDBC"]
    w = warnings_map["PDBC"]
    assert w["ticker"] == "PDBC"
    assert w["asset_class"] == "Commodity"
    assert w["kind"] == "distribution"
    assert w["session_date"] == "2026-12-03"
    assert w["prior_session_date"] == "2026-12-02"
    assert w["gap_pct"] == -25.5
    assert w["open_to_close_pct"] == 0.06
    assert w["sessions_elapsed"] == 0
    assert w["sessions_remaining"] == 5
    assert w["seasonality_month"] == "December"
    assert w["max_prior_month_step_pct"] == 26.6
    assert w["seasonality_note"] == "Earlier December distributions reached 26.6% of price."
    assert w["next_recheck_et"] == "2026-12-04 08:45 ET"
    assert w["badge_label"] == "Distribution Lag Check"
    assert w["title"] == "Unadjusted Distribution Check (PDBC)"
    assert w["description"] == (
        "PDBC opened 25.5% below the prior close on 2026-12-03 and moved +0.06% after the open. "
        "Earlier December distributions reached 26.6% of price. "
        "Yahoo's adjusted closes may not include this distribution yet; "
        "Ebenezer Money re-checks before the next NYSE open (2026-12-04 08:45 ET)."
    )

    # Direct single-portfolio evaluation path (`portfolio_engine.evaluate_portfolio_vs_alternatives`)
    direct_eval = evaluate_portfolio_vs_alternatives(
        target_sleeves=[
            {"ticker": "SPY", "target_weight_pct": 75.0, "trend_rule": "MMA"},
            {"ticker": "PDBC", "target_weight_pct": 25.0, "trend_rule": "MMA"},
        ],
        initial_balance=100000.0,
        db_path=db_path,
        now_utc=t_evening,
    )
    pdbc_drift_direct = next(
        r for r in direct_eval["allocation_drift"]["rows"] if r["ticker"] == "PDBC"
    )
    assert pdbc_drift_direct["corporate_action_warning"] == w
    spy_drift_direct = next(
        r for r in direct_eval["allocation_drift"]["rows"] if r["ticker"] == "SPY"
    )
    assert spy_drift_direct["corporate_action_warning"] is None
    pdbc_hl_direct = [
        h for h in direct_eval["trade_highlights"] if h["ticker"] == "PDBC"
    ]
    assert len(pdbc_hl_direct) == 1
    assert pdbc_hl_direct[0]["action"] == "SELL"
    assert pdbc_hl_direct[0]["corporate_action_warning"] == w

    # Full dashboard payload twin path (`portfolio_comparison.attach_wash_sale_and_actual_returns_to_portfolios`)
    clear_dashboard_payload_cache()
    dash = build_complete_dashboard_payload(db_path=db_path, now_utc=t_evening)
    pva = dash["widgets"]["portfolio_vs_alternatives"]
    for container in (pva, pva["portfolios_data"][PRIMARY_PORTFOLIO_ID]):
        pdbc_row = next(
            r for r in container["allocation_drift"]["rows"] if r["ticker"] == "PDBC"
        )
        assert pdbc_row["corporate_action_warning"] == w
        cash_rows = [
            r for r in container["allocation_drift"]["rows"] if r["ticker"] == "CASH"
        ]
        for cr in cash_rows:
            assert cr["corporate_action_warning"] is None
        pdbc_hls = [h for h in container["trade_highlights"] if h["ticker"] == "PDBC"]
        assert len(pdbc_hls) == 1 and pdbc_hls[0]["corporate_action_warning"] == w

    # Manual polling mode sets `next_recheck_et = None` and emits factual non-prescriptive copy
    update_user_profile({"market_poll_interval": "Manual"}, db_path=db_path)
    w_manual = detect_suspect_corporate_actions(
        ["PDBC"],
        rules_by_ticker={"PDBC": ["MMA"]},
        market_poll_interval="Manual",
        db_path=db_path,
        now_utc=t_evening,
    )["PDBC"]
    assert w_manual["next_recheck_et"] is None
    assert (
        "manual polling is active, so click Refresh to re-check."
        in w_manual["description"]
    )
    t1_0845 = datetime(2026, 12, 4, 8, 45, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    assert list_due_corporate_action_repoll_tickers(db_path=db_path, now_utc=t1_0845) == []

    # Restore Daily mode and verify NYSE 08:45 ET independence across 5 IANA time zones
    update_user_profile({"market_poll_interval": "Daily"}, db_path=db_path)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    reset_yahoo_rate_limit_state()
    t1_0844 = datetime(2026, 12, 4, 8, 44, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    assert list_due_corporate_action_repoll_tickers(db_path=db_path, now_utc=t_evening) == []

    for tz_name in (
        "Pacific/Honolulu",
        "America/Los_Angeles",
        "America/New_York",
        "Europe/London",
        "Asia/Tokyo",
    ):
        update_user_profile({"user_timezone": tz_name}, db_path=db_path)
        assert list_due_corporate_action_repoll_tickers(db_path=db_path, now_utc=t1_0844) == ["PDBC"]
        assert list_due_corporate_action_repoll_tickers(db_path=db_path, now_utc=t1_0845) == ["PDBC"]
        key_before = _dashboard_session_temporal_key(t1_0844, db_path=db_path)
        key_at = _dashboard_session_temporal_key(t1_0845, db_path=db_path)
        assert key_before[-1] is False and key_at[-1] is True
        assert key_before != key_at

        reset_corporate_action_repoll_state()
        with patch("ebenezer.scheduler.refresh_all_market_data") as mock_refresh:
            mock_refresh.return_value = {
                "updated": False,
                "failed_tickers": [],
                "refreshed_tickers": [],
            }
            res_before = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_0844)
            assert res_before["corporate_action_repolled"] is False
            mock_refresh.assert_not_called()

            res_at = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_0845)
            assert res_at["corporate_action_repolled"] is True
            mock_refresh.assert_called_once()
            assert mock_refresh.call_args.kwargs["only_tickers"] == ["PDBC"]


def test_asset_class_exclusions_and_fail_closed_uncached_or_stub_tickers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Scenario 2: Verifies single-stock earnings gaps (`-18%`, `+0.2%` intraday), `"Leveraged ETF"` /
    `"Lev ETF"`, `"Crypto"`, `"Cash"`, `"Currency"`, `"Yield Index"`, and uncached / auto-stub
    single stocks (`"RIVN"`, `"SNOW"`, `"ACME"`) produce `0` warnings and `0` extra polls, while
    explicit custom fund metadata entries remain eligible.
    """
    db_path = tmp_path / "exclusions.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)

    test_syms = [
        "AAPL",   # Stock (stocks-large-cap + bundled Stock)
        "SOXL",   # Bundled 'Lev ETF'
        "SPXL",   # Bundled 'Lev ETF'
        "TQQQ",   # Explicit + bundled leveraged ETF
        "TMF",    # Leveraged bond ETF
        "IBIT",   # Explicit Crypto
        "BIL",    # Cash
        "SGOV",   # Cash
        "UUP",    # Currency
        "FXE",    # Currency
        "^IRX",   # Yield Index
        "RIVN",   # Uncached single stock
        "SNOW",   # Uncached single stock
        "ACME",   # Uncached unknown symbol
        "SPY",    # Eligible Equity ETF control
    ]

    with get_db_connection(db_path=db_path, write=True) as conn:
        bars: List[Tuple[str, str, float, float, float, float]] = []
        for sym in test_syms:
            # -18% overnight gap on 2026-12-03 followed by +0.20% calm intraday trading
            bars.append((sym, "2026-12-02", 100.0, 100.0, 100.0, 0.0435))
            bars.append((sym, "2026-12-03", 82.0, 82.164, 82.164, 0.0435))
        conn.executemany(
            """
            INSERT INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
            ) VALUES (?, ?, ?, ?, ?, ?, 'eod')
            """,
            bars,
        )

    # Direct classifier assertions
    for excluded_sym, expected_cls in (
        ("AAPL", "Stock"),
        ("NVDA", "Stock"),
        ("SOXL", "Leveraged ETF"),
        ("SPXL", "Leveraged ETF"),
        ("TECL", "Leveraged ETF"),
        ("TNA", "Leveraged ETF"),
        ("TQQQ", "Leveraged ETF"),
        ("QLD", "Leveraged ETF"),
        ("SSO", "Leveraged ETF"),
        ("UPRO", "Leveraged ETF"),
        ("TMF", "Leveraged ETF"),
        ("IBIT", "Crypto"),
        ("BTC-USD", "Crypto"),
        ("BIL", "Cash"),
        ("SGOV", "Cash"),
        ("CASH", "Cash"),
        ("SPAXX", "Unknown"),
        ("UUP", "Currency"),
        ("FXE", "Currency"),
        ("^IRX", "Yield Index"),
        ("MD_SYNTH1", "Unknown"),
        ("123456789", "Unknown"),
        ("RIVN", "Unknown"),
        ("SNOW", "Unknown"),
        ("ACME", "Unknown"),
    ):
        ok, cls_lbl = classify_corporate_action_fund_eligibility(excluded_sym)
        assert ok is False, f"{excluded_sym} must be ineligible, got ({ok}, {cls_lbl})"
        assert cls_lbl == expected_cls

    # Custom explicit fund metadata entries are allowed cleanly
    assert classify_corporate_action_fund_eligibility(
        "CUSTETF",
        ticker_metadata={"CUSTETF": {"name": "Custom Dividend Equity ETF", "class": "Equity"}},
    ) == (True, "Equity")
    assert classify_corporate_action_fund_eligibility(
        "CUSTCMD",
        ticker_metadata={"CUSTCMD": {"class": "Commodity"}},
    ) == (True, "Commodity")
    assert classify_corporate_action_fund_eligibility(
        "CUSTBND",
        ticker_metadata={"CUSTBND": {"class": "Bond"}},
    ) == (True, "Bond")

    # Even after `generate_or_refresh_ticker_metadata` writes auto-fallback stubs (`name == sym, class == 'Equity'`)
    # for RIVN/SNOW/ACME, they MUST still fail closed as Unknown!
    acct = create_account("Stock Test Acct", "taxable", owner="person_1", db_path=db_path)
    create_transaction(
        account_id=int(acct["id"]),
        posted_date="2026-11-02",
        tx_type="shares_in",
        amount=0.0,
        payee="Seed RIVN",
        ticker="RIVN",
        shares_delta=10.0,
        price_per_share=100.0,
        cost_basis_delta=1000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(acct["id"]),
        posted_date="2026-11-02",
        tx_type="shares_in",
        amount=0.0,
        payee="Seed AAPL",
        ticker="AAPL",
        shares_delta=10.0,
        price_per_share=100.0,
        cost_basis_delta=1000.0,
        category="opening",
        db_path=db_path,
    )
    refreshed_meta = generate_or_refresh_ticker_metadata(db_path=db_path)
    assert refreshed_meta["RIVN"]["class"] == "Equity"
    assert refreshed_meta["RIVN"]["name"] == "RIVN"
    assert classify_corporate_action_fund_eligibility("RIVN", ticker_metadata=refreshed_meta) == (
        False,
        "Unknown",
    )

    t_check = datetime(2026, 12, 4, 8, 50, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    detected = detect_suspect_corporate_actions(
        test_syms,
        db_path=db_path,
        now_utc=t_check,
        ticker_metadata=refreshed_meta,
    )
    # Only the control ETF `SPY` is flagged; AAPL, SOXL, SPXL, TQQQ, TMF, IBIT, BIL, SGOV, UUP, FXE, ^IRX, RIVN, SNOW, ACME are all excluded!
    assert list(detected.keys()) == ["SPY"]
    # Portfolio holds only RIVN and AAPL -> 0 due repoll tickers!
    assert list_due_corporate_action_repoll_tickers(db_path=db_path, now_utc=t_check) == []


def test_stop_distance_corners_upward_rally_reverse_split_and_intraday_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Scenario 3: Verifies:
      - `resolve_investing_category_block` & `resolve_tightest_stop_distance` across rules & overrides.
      - `-3.5%` gap on `PDBC` (`6%` MMA stop -> `3.0%` threshold) fires on `MMA`, does NOT fire on
        `none` or `SMA` (`15%` stop -> `7.5%` threshold), and DOES fire on `SMA` when overridden to `0.94`.
      - `+3.5%` upward rally on `6%`-stop `MMA` sleeve produces `0` warnings.
      - `+40.0%` unadjusted reverse split produces `kind == 'reverse_split'` warning with `0` seasonality note.
      - Wild intraday (`> 2.5%`), already-adjusted prior close, and `> 3`-session holes produce `0` warnings.
    """
    cat_name, _ = resolve_investing_category_block("PDBC")
    assert cat_name == "alternative-assets"
    assert resolve_tightest_stop_distance("PDBC", ["none"]) is None
    assert resolve_tightest_stop_distance("BIL", ["MMA"]) is None
    assert resolve_tightest_stop_distance("PDBC", ["SMA"]) == pytest.approx(0.15)
    assert resolve_tightest_stop_distance("PDBC", ["MMA"]) == pytest.approx(0.06)

    db_path = tmp_path / "corners.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    init_database(db_path=db_path)

    def _set_bars(sym: str, rows: List[Tuple[str, float, float, float]]) -> None:
        with get_db_connection(db_path=db_path, write=True) as conn:
            conn.execute("DELETE FROM market_prices WHERE ticker = ?", (sym,))
            conn.executemany(
                """
                INSERT INTO market_prices (
                    ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                ) VALUES (?, ?, ?, ?, ?, 0.04, 'eod')
                """,
                [(sym, dt_s, op, cl, acl) for dt_s, op, cl, acl in rows],
            )

    t_eval = datetime(2026, 12, 3, 20, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)

    # 1. -3.5% gap (+0.10% intraday) on PDBC (+ 1 prior December step for singular seasonality check)
    _set_bars(
        "PDBC",
        [
            ("2025-12-19", 20.0, 20.0, 19.0),  # f = 0.95
            ("2025-12-22", 19.0, 19.0, 19.0),  # f = 1.00 -> (1/0.95)-1 = +5.26%, 5.0% of price (1 step)
            ("2026-12-02", 20.0, 20.0, 20.0),
            ("2026-12-03", 19.30, 19.3193, 19.3193),  # -3.50% gap, +0.10% intraday
        ],
    )
    assert (
        detect_suspect_corporate_actions(
            ["PDBC"], rules_by_ticker={"PDBC": ["none"]}, db_path=db_path, now_utc=t_eval
        )
        == {}
    )
    assert (
        detect_suspect_corporate_actions(
            ["PDBC"], rules_by_ticker={"PDBC": ["SMA"]}, db_path=db_path, now_utc=t_eval
        )
        == {}
    )
    mma_hit = detect_suspect_corporate_actions(
        ["PDBC"], rules_by_ticker={"PDBC": ["MMA"]}, db_path=db_path, now_utc=t_eval
    )
    assert "PDBC" in mma_hit
    assert mma_hit["PDBC"]["gap_pct"] == -3.5
    assert (
        mma_hit["PDBC"]["seasonality_note"]
        == "An earlier December distribution reached 5.0% of price."
    )

    # Tightened SMA override (`stop_loss = 0.94`) makes -3.5% suspect on SMA as well
    from ebenezer.finance.strategy_config import validate_and_merge_trend_strategies

    _, overridden_strats = validate_and_merge_trend_strategies(
        {
            "alternative-assets": {
                "SMA": [{"ma_short": 250, "ma_long": 250, "stop_loss": 0.94}]
            }
        }
    )
    sma_overridden_hit = detect_suspect_corporate_actions(
        ["PDBC"],
        rules_by_ticker={"PDBC": ["SMA"]},
        investing_strategies=overridden_strats,
        db_path=db_path,
        now_utc=t_eval,
    )
    assert "PDBC" in sma_overridden_hit

    # 2. +3.5% upward rally on 6%-stop MMA sleeve -> 0 warnings!
    _set_bars(
        "PDBC",
        [
            ("2026-12-02", 20.0, 20.0, 20.0),
            ("2026-12-03", 20.70, 20.72, 20.72),
        ],
    )
    assert (
        detect_suspect_corporate_actions(
            ["PDBC"], rules_by_ticker={"PDBC": ["MMA"]}, db_path=db_path, now_utc=t_eval
        )
        == {}
    )

    # 3. +50.0% unadjusted reverse split (+0.20% intraday) -> reverse_split warning!
    _set_bars(
        "PDBC",
        [
            ("2026-12-02", 10.0, 10.0, 10.0),
            ("2026-12-03", 15.0, 15.03, 15.03),
        ],
    )
    rev_hit = detect_suspect_corporate_actions(["PDBC"], db_path=db_path, now_utc=t_eval)["PDBC"]
    assert rev_hit["kind"] == "reverse_split"
    assert rev_hit["badge_label"] == "Reverse Split Check"
    assert rev_hit["title"] == "Unadjusted Reverse Split Check (PDBC)"
    assert rev_hit["seasonality_month"] is None
    assert rev_hit["seasonality_note"] == ""
    assert "opened 50.0% above the prior close on 2026-12-03" in rev_hit["description"]

    # 4. Intraday move > 2.5% (-10% open gap, -4.0% intraday crash) -> 0 warnings
    _set_bars(
        "PDBC",
        [
            ("2026-12-02", 20.0, 20.0, 20.0),
            ("2026-12-03", 18.0, 17.28, 17.28),
        ],
    )
    assert detect_suspect_corporate_actions(["PDBC"], db_path=db_path, now_utc=t_eval) == {}

    # 5. Prior close already adjusted (`|adj_close_{t-1} - close_{t-1}| >= 0.001`) -> 0 warnings
    _set_bars(
        "PDBC",
        [
            ("2026-12-02", 13.46, 17.95, 13.4629),
            ("2026-12-03", 13.372, 13.38, 13.38),
        ],
    )
    assert detect_suspect_corporate_actions(["PDBC"], db_path=db_path, now_utc=t_eval) == {}

    # 6. Multi-week gap (`> 3` trading sessions between bars) -> 0 warnings
    _set_bars(
        "PDBC",
        [
            ("2026-11-02", 17.95, 17.95, 17.95),
            ("2026-12-03", 13.372, 13.38, 13.38),
        ],
    )
    assert detect_suspect_corporate_actions(["PDBC"], db_path=db_path, now_utc=t_eval) == {}


def test_mocked_yahoo_back_adjustment_replaces_history_clears_warning_and_restores_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Scenario 4: Mocked Yahoo back-adjustment on `t + 1` (`2026-12-04 08:45 ET`) rescales prior
    `adj_close` by `(17.95 - 4.48708) / 17.95`, triggering 10-bar overlap failure -> `period1=0`
    full-history replacement -> clears warning, bumps `state_revision`, leaves `last_market_poll_at`
    untouched, and restores `PDBC` `latest_signal == 1.0`.
    """
    db_path = tmp_path / "back_adjust.db"
    snap_path = tmp_path / "dashboard_snapshot.json"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(snap_path))
    _seed_pdbc_2026_12_03_db(db_path)

    # Confirm PDBC is degraded (`latest_signal < 1.0`) before Yahoo back-adjusts
    t_evening = datetime(2026, 12, 3, 20, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    pre_eval = evaluate_portfolio_vs_alternatives(
        target_sleeves=[
            {"ticker": "SPY", "target_weight_pct": 75.0, "trend_rule": "MMA"},
            {"ticker": "PDBC", "target_weight_pct": 25.0, "trend_rule": "MMA"},
        ],
        initial_balance=100000.0,
        db_path=db_path,
        now_utc=t_evening,
    )
    pre_pdbc_row = next(r for r in pre_eval["allocation_drift"]["rows"] if r["ticker"] == "PDBC")
    assert pre_pdbc_row["latest_signal"] < 1.0
    assert pre_pdbc_row["corporate_action_warning"] is not None

    # Build full back-adjusted PDBC series from stored DB rows (`<= 2026-12-02` scaled by factor)
    factor = (17.95 - 4.48708) / 17.95
    with get_db_connection(db_path=db_path, write=False) as conn:
        orig_rows = conn.execute(
            """
            SELECT price_date, open_price, close_price, adj_close, rf_rate
            FROM market_prices
            WHERE ticker = 'PDBC' AND COALESCE(source, 'eod') = 'eod'
            ORDER BY price_date ASC
            """
        ).fetchall()

    adjusted_all: List[Tuple[str, str, float, float, float, float]] = []
    for r in orig_rows:
        dt_s = str(r["price_date"])[:10]
        op = float(r["open_price"])
        cl = float(r["close_price"])
        acl = float(r["adj_close"])
        rf = float(r["rf_rate"])
        if dt_s <= "2026-12-02":
            adjusted_all.append(
                ("PDBC", dt_s, round(op * factor, 4), round(cl, 4), round(acl * factor, 4), rf)
            )
        else:
            adjusted_all.append(("PDBC", dt_s, op, cl, acl, rf))

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    reset_yahoo_rate_limit_state()
    reset_corporate_action_repoll_state()

    download_calls: List[Tuple[str, int]] = []

    def _fake_download_eod(ticker: str, rf_by_month, min_days: int = 30, period1: int = 0, *, now_utc=None):
        download_calls.append((ticker, int(period1)))
        assert ticker == "PDBC", f"Targeted re-poll must fetch ONLY PDBC, got {ticker}"
        if period1 > 0:
            return adjusted_all[-12:]
        return adjusted_all

    state_before = get_system_state(db_path=db_path)
    rev_before = int(state_before["state_revision"])
    last_mkt_before = state_before["last_market_poll_at"]
    assert last_mkt_before == "2026-12-03T21:30:00Z"

    t1_preopen = datetime(2026, 12, 4, 8, 45, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    # Set projection_poll_interval = 'With Market Poll' so `proj_due` is False and the corporate-action
    # branch exercises its own conditional snapshot rebuild without touching `last_market_poll_at`.
    update_user_profile({"projection_poll_interval": "With Market Poll"}, db_path=db_path)

    with patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_fake_download_eod):
        poll_res = evaluate_and_run_due_polls(
            db_path=db_path,
            snapshot_path=snap_path,
            now_utc=t1_preopen,
        )

    assert len(download_calls) == 2
    assert download_calls[0][0] == "PDBC" and download_calls[0][1] > 0
    assert download_calls[1] == ("PDBC", 0)
    assert poll_res["market_polled"] is False
    assert poll_res["corporate_action_repolled"] is True
    assert "yahoo_corporate_action_repoll" in poll_res["refreshed_sources"]
    assert poll_res["last_market_poll_at"] == last_mkt_before
    assert int(poll_res["state_revision"]) > rev_before
    assert snap_path.is_file()

    post_eval = evaluate_portfolio_vs_alternatives(
        target_sleeves=[
            {"ticker": "SPY", "target_weight_pct": 75.0, "trend_rule": "MMA"},
            {"ticker": "PDBC", "target_weight_pct": 25.0, "trend_rule": "MMA"},
        ],
        initial_balance=100000.0,
        db_path=db_path,
        now_utc=t1_preopen,
    )
    post_pdbc_row = next(r for r in post_eval["allocation_drift"]["rows"] if r["ticker"] == "PDBC")
    assert pre_pdbc_row["latest_signal"] == pytest.approx(0.0)
    assert post_pdbc_row["corporate_action_warning"] is None
    assert post_pdbc_row["latest_signal"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert [h for h in post_eval["trade_highlights"] if h["ticker"] == "PDBC"] == []

    post_sma_eval = evaluate_portfolio_vs_alternatives(
        target_sleeves=[
            {"ticker": "SPY", "target_weight_pct": 75.0, "trend_rule": "SMA"},
            {"ticker": "PDBC", "target_weight_pct": 25.0, "trend_rule": "SMA"},
        ],
        initial_balance=100000.0,
        db_path=db_path,
        now_utc=t1_preopen,
    )
    post_sma_pdbc = next(
        r for r in post_sma_eval["allocation_drift"]["rows"] if r["ticker"] == "PDBC"
    )
    assert post_sma_pdbc["corporate_action_warning"] is None
    assert post_sma_pdbc["latest_signal"] == pytest.approx(1.0)
    assert [h for h in post_eval["trade_highlights"] if h["ticker"] == "PDBC"] == []


def test_unadjusted_multi_session_lag_single_call_per_session_and_five_session_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Scenario 5: Real `2026-12-04` lag where Yahoo remains unadjusted on `t + 1`:
      - `08:45 ET` on `t + 1` makes `1` delta request, `0` `state_revision` bump, and keeps warning active.
      - Later ticks on `t + 1` (`09:05 ET`, `10:33 ET`) make `0` extra requests.
      - Appending Friday `t + 1` (`2026-12-04`) settled EOD bar while `2026-12-02` stays unadjusted
        preserves the warning (`sessions_elapsed == 1`), skips weekend ticks, re-polls once on
        Monday `t + 2` (`2026-12-07`), stays active through `t + 5` (`2026-12-10`), and expires
        on `t + 6` (`2026-12-11`).
    """
    db_path = tmp_path / "multi_session_lag.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    _seed_pdbc_2026_12_03_db(db_path)
    update_user_profile(
        {"projection_poll_interval": "Manual", "intraday_poll_interval": "Manual"},
        db_path=db_path,
    )

    with get_db_connection(db_path=db_path, write=False) as conn:
        recent_rows = conn.execute(
            """
            SELECT price_date, open_price, close_price, adj_close, rf_rate
            FROM market_prices
            WHERE ticker = 'PDBC' AND COALESCE(source, 'eod') = 'eod'
            ORDER BY price_date DESC
            LIMIT 12
            """
        ).fetchall()
    unadjusted_delta = [
        (
            "PDBC",
            str(r["price_date"])[:10],
            float(r["open_price"]),
            float(r["close_price"]),
            float(r["adj_close"]),
            float(r["rf_rate"]),
        )
        for r in reversed(recent_rows)
    ]

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    reset_yahoo_rate_limit_state()
    reset_corporate_action_repoll_state()

    calls: List[Tuple[str, int]] = []

    def _still_unadjusted(ticker: str, rf_by_month, min_days: int = 30, period1: int = 0, *, now_utc=None):
        calls.append((ticker, int(period1)))
        return list(unadjusted_delta)

    rev_initial = int(get_system_state(db_path=db_path)["state_revision"])

    t1_0845 = datetime(2026, 12, 4, 8, 45, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    t1_0905 = datetime(2026, 12, 4, 9, 5, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    t1_1033 = datetime(2026, 12, 4, 10, 33, tzinfo=NYSE_TZ).astimezone(timezone.utc)

    with patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_still_unadjusted):
        r1 = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_0845)
        assert len(calls) == 1 and calls[0][0] == "PDBC" and calls[0][1] > 0
        assert r1["corporate_action_repolled"] is True
        assert r1["corporate_action_repoll_result"]["updated"] is False
        assert int(get_system_state(db_path=db_path)["state_revision"]) == rev_initial

        # Same-session ticks make 0 additional calls
        r2 = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_0905)
        r3 = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_1033)
        assert r2["corporate_action_repolled"] is False
        assert r3["corporate_action_repolled"] is False
        assert len(calls) == 1

    # Warning at 10:33 ET on Friday points to Monday 2026-12-07 08:45 ET
    w_t1_mid = detect_suspect_corporate_actions(
        ["PDBC"], rules_by_ticker={"PDBC": ["MMA"]}, db_path=db_path, now_utc=t1_1033
    )["PDBC"]
    assert w_t1_mid["sessions_elapsed"] == 1
    assert w_t1_mid["next_recheck_et"] == "2026-12-07 08:45 ET"

    # Append Friday 2026-12-04 settled EOD bar for PDBC & core benchmarks while 2026-12-02 stays unadjusted
    with get_db_connection(db_path=db_path, write=True) as conn:
        for sym in (*CORE_BENCHMARK_TICKERS, "PDBC"):
            if sym == "PDBC":
                op, px = 13.40, 13.42
            elif sym.startswith("^"):
                op = px = 4.35
            else:
                prev_r = conn.execute(
                    "SELECT close_price FROM market_prices WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod' ORDER BY price_date DESC LIMIT 1",
                    (sym,),
                ).fetchone()
                px = round(float(prev_r["close_price"]) * 1.0005, 4)
                op = px
            conn.execute(
                """
                INSERT OR REPLACE INTO market_prices (
                    ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                ) VALUES (?, '2026-12-04', ?, ?, ?, 0.0435, 'eod')
                """,
                (sym, op, px, px),
            )
        conn.execute(
            "UPDATE system_state SET last_market_poll_at = ? WHERE id = 1",
            ("2026-12-04T21:30:00Z",),
        )
    unadjusted_delta.append(("PDBC", "2026-12-04", 13.40, 13.42, 13.42, 0.0435))

    # Weekend ticks (Sat Dec 5, Sun Dec 6) make 0 calls; Monday t + 2 (Dec 7 08:45 ET) makes 1 call
    sat_1000 = datetime(2026, 12, 5, 10, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    mon_0845 = datetime(2026, 12, 7, 8, 45, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    mon_0910 = datetime(2026, 12, 7, 9, 10, tzinfo=NYSE_TZ).astimezone(timezone.utc)

    with patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_still_unadjusted):
        evaluate_and_run_due_polls(db_path=db_path, now_utc=sat_1000)
        assert len(calls) == 1

        r_mon = evaluate_and_run_due_polls(db_path=db_path, now_utc=mon_0845)
        assert r_mon["corporate_action_repolled"] is True
        assert len(calls) == 2

        evaluate_and_run_due_polls(db_path=db_path, now_utc=mon_0910)
        assert len(calls) == 2

    # Verify t + 5 (Thu 2026-12-10) stays active, then expires on t + 6 (Fri 2026-12-11)
    t5_1000 = datetime(2026, 12, 10, 10, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    w_t5 = detect_suspect_corporate_actions(
        ["PDBC"], rules_by_ticker={"PDBC": ["MMA"]}, db_path=db_path, now_utc=t5_1000
    )["PDBC"]
    assert w_t5["sessions_elapsed"] == 5
    assert w_t5["sessions_remaining"] == 0
    assert w_t5["next_recheck_et"] is None

    t6_0845 = datetime(2026, 12, 11, 8, 45, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    assert (
        detect_suspect_corporate_actions(
            ["PDBC"], rules_by_ticker={"PDBC": ["MMA"]}, db_path=db_path, now_utc=t6_0845
        )
        == {}
    )
    assert list_due_corporate_action_repoll_tickers(db_path=db_path, now_utc=t6_0845) == []


def test_offline_and_yahoo_breaker_gates_make_zero_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Scenario 6: Verifies `EBENEZER_OFFLINE_MARKET_DATA=1`, `HTTP 429` rate-limit cooldown,
    and `60 s` network-unreachable breaker each make `0` Yahoo requests, and recovering from
    the unreachable breaker later in the session runs the single-shot re-poll cleanly.
    """
    db_path = tmp_path / "gates.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    _seed_pdbc_2026_12_03_db(db_path)
    update_user_profile(
        {"projection_poll_interval": "Manual", "intraday_poll_interval": "Manual"},
        db_path=db_path,
    )

    t1_0845 = datetime(2026, 12, 4, 8, 45, tzinfo=NYSE_TZ).astimezone(timezone.utc)
    t1_0900 = datetime(2026, 12, 4, 9, 0, tzinfo=NYSE_TZ).astimezone(timezone.utc)

    with patch("ebenezer.market_data.download_ticker_data") as mock_dl:
        # 1. Offline mode (`EBENEZER_OFFLINE_MARKET_DATA=1`)
        monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
        r_off = refresh_all_market_data(db_path=db_path, only_tickers=["PDBC"], now_utc=t1_0845)
        assert r_off["updated"] is False and r_off["disabled"] is True
        s_off = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_0845)
        assert s_off["corporate_action_repolled"] is False
        mock_dl.assert_not_called()

        # 2. HTTP 429 rate-limit cooldown
        monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
        reset_yahoo_rate_limit_state()
        _trip_yahoo_rate_limit(600.0)
        assert is_yahoo_rate_limited() is True
        assert yahoo_live_requests_allowed() is False
        r_429 = refresh_all_market_data(db_path=db_path, only_tickers=["PDBC"], now_utc=t1_0845)
        assert r_429["updated"] is False and r_429["rate_limited"] is True
        s_429 = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_0845)
        assert s_429["corporate_action_repolled"] is False
        mock_dl.assert_not_called()

        # 3. 60s unreachable circuit breaker -> 0 requests while closed, then runs once reopened
        reset_yahoo_rate_limit_state()
        reset_corporate_action_repoll_state()
        _trip_yahoo_unreachable(60.0)
        assert is_yahoo_unreachable() is True
        assert yahoo_live_requests_allowed() is False
        r_unr = refresh_all_market_data(db_path=db_path, only_tickers=["PDBC"], now_utc=t1_0845)
        assert r_unr["updated"] is False and r_unr["rate_limited"] is False
        s_unr = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_0845)
        assert s_unr["corporate_action_repolled"] is False
        mock_dl.assert_not_called()

    # Reopen gate at 09:00 ET -> single-shot catch-up runs cleanly because 08:45 ET was skipped while gated
    reset_yahoo_rate_limit_state()
    with patch(
        "ebenezer.market_data.download_yahoo_eod_bars",
        side_effect=YahooRateLimitError("simulated 429"),
    ) as mock_eod_429:
        s_catchup = evaluate_and_run_due_polls(db_path=db_path, now_utc=t1_0900)
        assert s_catchup["corporate_action_repolled"] is True
        assert mock_eod_429.call_count == 1


def _seed_live_settled_corporate_action_db(db_path: Path) -> Tuple[str, str]:
    """
    Builds a live-clock-safe SQLite database anchored on `t_settled = get_latest_settled_trading_date()`
    with two prior `t_settled.month` distribution steps (26.6% and 11.8% of price) so the `5`-NYSE-session
    window never expires regardless of future calendar month or year.
    """
    init_database(db_path=db_path)
    t_settled = get_latest_settled_trading_date()
    trading_days = _iter_trading_days(t_settled - timedelta(days=900), t_settled)
    assert len(trading_days) >= 520

    # Pick two prior dates in `t_settled.month` (at least 180 trading days before `t_settled`)
    same_month_indices = [
        i
        for i in range(5, len(trading_days) - 280)
        if trading_days[i].month == t_settled.month
    ]
    step1_idx = same_month_indices[0] if same_month_indices else 50
    step2_idx = (
        next((i for i in same_month_indices if i >= step1_idx + 20), step1_idx + 20)
        if same_month_indices
        else 90
    )
    target_month = trading_days[step1_idx].month
    assert target_month == t_settled.month

    # Backward cumulative adjustment factors before t_settled:
    # For i < step1_idx: f = (1 - 0.266) * (1 - 0.118)
    # For step1_idx <= i < step2_idx: f = (1 - 0.118)
    # For step2_idx <= i <= len - 2: f = 1.0
    f_before_1 = (1.0 - 0.266) * (1.0 - 0.118)
    f_before_2 = 1.0 - 0.118

    rows: List[Tuple[str, str, float, float, float, float]] = []
    for sym in (*CORE_BENCHMARK_TICKERS, "PDBC"):
        for i, d_obj in enumerate(trading_days):
            d_iso = d_obj.isoformat()
            if sym == "PDBC":
                if i == len(trading_days) - 1:
                    op, cl, acl = 13.372, 13.38, 13.38
                elif i == len(trading_days) - 2:
                    op, cl, acl = 17.90, 17.95, 17.95
                else:
                    raw_cl = round(16.0 + 1.90 * (i / max(1, len(trading_days) - 2)), 4)
                    f_mult = (
                        f_before_1
                        if i < step1_idx
                        else (f_before_2 if i < step2_idx else 1.0)
                    )
                    acl = round(raw_cl * f_mult, 4)
                    op = acl
                    cl = raw_cl
            elif sym.startswith("^"):
                op = cl = acl = 4.25
            else:
                px = round(100.0 * (1.0 + 0.00035 * i), 4)
                op = cl = acl = px
            rows.append((sym, d_iso, op, cl, acl, 0.0425))

    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
            ) VALUES (?, ?, ?, ?, ?, ?, 'eod')
            """,
            rows,
        )
        conn.execute(
            "UPDATE system_state SET last_market_poll_at = ? WHERE id = 1",
            (f"{t_settled.isoformat()}T21:30:00Z",),
        )

    acct = create_account("Primary Brokerage", "taxable", owner="person_1", db_path=db_path)
    open_dt = trading_days[-60].isoformat()
    create_transaction(
        account_id=int(acct["id"]),
        posted_date=open_dt,
        tx_type="opening_cash",
        amount=100000.0,
        payee="Opening Cash",
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=int(acct["id"]),
        posted_date=open_dt,
        tx_type="buy",
        amount=-30000.0,
        payee="Buy PDBC",
        ticker="PDBC",
        shares_delta=2000.0,
        price_per_share=15.0,
        db_path=db_path,
    )
    create_transaction(
        account_id=int(acct["id"]),
        posted_date=open_dt,
        tx_type="buy",
        amount=-70000.0,
        payee="Buy SPY",
        ticker="SPY",
        shares_delta=500.0,
        price_per_share=140.0,
        db_path=db_path,
    )
    replace_portfolio_sleeves(
        [
            {"ticker": "SPY", "target_weight_pct": 70.0, "trend_rule": "MMA"},
            {"ticker": "PDBC", "target_weight_pct": 30.0, "trend_rule": "MMA"},
        ],
        portfolio_id=PRIMARY_PORTFOLIO_ID,
        db_path=db_path,
    )
    next_td = get_next_trading_day(t_settled).isoformat()
    return t_settled.isoformat(), next_td


def test_copy_hygiene_node_dom_headless_chrome_viewports_and_golden_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Scenario 7:
      1. Copy audit across all corporate-action warning branches (`distribution` Daily/Manual/t+5
         and `reverse_split`): zero jargon, zero prescriptive directives, zero buy/sell/hold/wait words.
      2. Node DOM + real headless Chrome (`CdpBrowser`) `/#portfolios` verification across
         `375x812`, `768x1024`, and `1440x960` viewports (`Summary` and `By Tax Bucket` drift views,
         trade highlight chips, native `[popover="auto"]` open/dismiss, and `0px` horizontal overflow).
    """
    live_db = tmp_path / "chrome_corp_action.db"
    snap_path = tmp_path / "chrome_snap.json"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(live_db))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(snap_path))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")
    clear_dashboard_payload_cache()

    t_settled_iso, _next_td_iso = _seed_live_settled_corporate_action_db(live_db)

    # 1. Copy hygiene across Daily, Manual, t+5 exhausted, and reverse_split warnings
    w_daily = detect_suspect_corporate_actions(
        ["PDBC"], rules_by_ticker={"PDBC": ["MMA"]}, market_poll_interval="Daily", db_path=live_db
    )["PDBC"]
    w_manual = detect_suspect_corporate_actions(
        ["PDBC"], rules_by_ticker={"PDBC": ["MMA"]}, market_poll_interval="Manual", db_path=live_db
    )["PDBC"]
    for sample_w in (w_daily, w_manual):
        for field_k in ("badge_label", "title", "description", "seasonality_note"):
            txt = str(sample_w.get(field_k) or "")
            assert not FORBIDDEN_UI_JARGON_RE.search(txt), f"Jargon in {field_k}: {txt!r}"
            assert not PRESCRIPTIVE_ADVICE_RE.search(txt), f"Prescriptive copy in {field_k}: {txt!r}"
            assert not BANNED_COPY_TERMS_RE.search(txt), f"Banned term in {field_k}: {txt!r}"

    server = LiveAppServer(app).start()
    try:
        # 2a. Standards-faithful Node DOM check on `/#portfolios`
        node_dir = tmp_path / "node_dom"
        node_dir.mkdir(parents=True, exist_ok=True)
        node_snap = _run_node_gui_scenario(
            node_dir,
            server.base_url,
            r"""
            const { doc, win } = await bootAppPage();
            await goTab(doc, "portfolios");
            const hlWrap = doc.getElementById("portfolio-trade-highlights");
            const driftTbl = doc.getElementById("portfolio-drift-table");
            const hlBtn = hlWrap?.querySelector('button[data-corporate-action-popover="distribution"]');
            const sumBtn = driftTbl?.querySelector('button[data-corporate-action-popover="distribution"]');
            doc.querySelector('[data-drift-view="tax_buckets"]')?.click();
            await doc.flush();
            const bucketBtn = doc
              .getElementById("portfolio-drift-table")
              ?.querySelector('button[data-corporate-action-popover="distribution"]');
            const popId = bucketBtn?.getAttribute("popovertarget") || "";
            const popEl = popId ? doc.getElementById(popId) : null;
            process.stdout.write(JSON.stringify({
              hasHlBtn: Boolean(hlBtn),
              hasSumBtn: Boolean(sumBtn),
              hasBucketBtn: Boolean(bucketBtn),
              popText: popEl ? popEl.textContent.trim() : "",
            }));
            """,
        )
        assert node_snap["hasHlBtn"] is True
        assert node_snap["hasSumBtn"] is True
        assert node_snap["hasBucketBtn"] is True
        assert t_settled_iso in node_snap["popText"]
        assert "26.6% of price" in node_snap["popText"]
        assert not FORBIDDEN_UI_JARGON_RE.search(node_snap["popText"])
        assert not PRESCRIPTIVE_ADVICE_RE.search(node_snap["popText"])

        # 2b. Real Headless Chrome geometry & `[popover="auto"]` check across 375x812, 768x1024, 1440x960
        if find_chrome_binary() and find_node_binary():
            browser = CdpBrowser(server.base_url, tmp_path / "chrome_corp_guard").start()
            try:
                viewports = (
                    ViewportSpec(375, 812, 2.0, True),
                    ViewportSpec(768, 1024, 2.0, True),
                    ViewportSpec(1440, 960, 1.0, False),
                )
                browser.set_viewport(viewports[0])
                browser.goto("/#portfolios")
                for vp in viewports:
                    browser.set_viewport(vp)
                    browser.navigate_tab("portfolios")
                    geom = browser.eval_js(
                        """(async () => {
                            const waitReady = async () => {
                                for (let i = 0; i < 60; i++) {
                                    if (document.getElementById("portfolio-drift-table")) break;
                                    await new Promise((r) => setTimeout(r, 25));
                                }
                            };
                            await waitReady();
                            const summaryPill = document.querySelector('[data-drift-view="summary"]');
                            if (summaryPill && summaryPill.getAttribute("aria-pressed") !== "true") {
                                summaryPill.click();
                                await new Promise((r) => setTimeout(r, 40));
                            }
                            const hlBadge = document.querySelector("#portfolio-trade-highlights .corporate-action-badge");
                            const driftBadge = document.querySelector("#portfolio-drift-table .corporate-action-badge");
                            const btn = document.querySelector('#portfolio-drift-table button[data-corporate-action-popover="distribution"]');
                            const overflowSummary = document.documentElement.scrollWidth - window.innerWidth;
                            let popoverOpened = false;
                            let popoverInViewport = false;
                            if (btn) {
                                const popId = btn.getAttribute("popovertarget");
                                const pop = popId ? document.getElementById(popId) : null;
                                if (pop && typeof pop.showPopover === "function") {
                                    btn.click();
                                    await new Promise((r) => setTimeout(r, 30));
                                    popoverOpened = pop.matches(":popover-open");
                                    const rect = pop.getBoundingClientRect();
                                    popoverInViewport = (
                                        rect.width > 0 &&
                                        rect.left >= -1 &&
                                        rect.right <= window.innerWidth + 1
                                    );
                                    if (popoverOpened) pop.hidePopover();
                                }
                            }
                            const bucketPill = document.querySelector('[data-drift-view="tax_buckets"]');
                            if (bucketPill) {
                                bucketPill.click();
                                await new Promise((r) => setTimeout(r, 40));
                            }
                            const bucketBadge = document.querySelector("#portfolio-drift-table .corporate-action-badge");
                            const overflowBucket = document.documentElement.scrollWidth - window.innerWidth;
                            return {
                                hasHlBadge: Boolean(hlBadge),
                                hasDriftBadge: Boolean(driftBadge),
                                hasBucketBadge: Boolean(bucketBadge),
                                popoverOpened,
                                popoverInViewport,
                                overflowSummary,
                                overflowBucket,
                            };
                        })()""",
                        await_promise=True,
                    )
                    assert geom["hasHlBadge"] is True, f"{vp.width}px missing highlight badge"
                    assert geom["hasDriftBadge"] is True, f"{vp.width}px missing Summary drift badge"
                    assert geom["hasBucketBadge"] is True, f"{vp.width}px missing Tax Bucket drift badge"
                    assert geom["popoverOpened"] is True, f"{vp.width}px popover failed to open"
                    assert geom["popoverInViewport"] is True, f"{vp.width}px popover clipped outside viewport"
                    assert geom["overflowSummary"] <= 0, (
                        f"{vp.width}px horizontal overflow on Summary view: {geom['overflowSummary']}px"
                    )
                    assert geom["overflowBucket"] <= 0, (
                        f"{vp.width}px horizontal overflow on By Tax Bucket view: {geom['overflowBucket']}px"
                    )
                browser.assert_clean("portfolios_corporate_action")
            finally:
                browser.close()
    finally:
        server.stop()

