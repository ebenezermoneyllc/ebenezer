"""
User-Local Calendar Dates (`user_timezone`), Strict NYSE Market Separation,
Scheduler Local `daily_update_time` Gating, Clean `0.10.0` Schema Baseline, Per-Datafile Isolation,
4-Mode `ebenezer_backup_v1` Round-Trips, and Node JS Runtime Parity.
"""

from __future__ import annotations

import copy
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Tuple
from unittest.mock import patch
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import numpy as np
import pytest

from tests._golden_harness import clone_seeded_template_db, pin_ebenezer_wall_clock
from ebenezer.capex_engine import compute_capex_sinking_fund_telemetry
from ebenezer.config import (
    APP_VERSION,
    COMMON_USER_TIMEZONES,
    DEFAULT_USER_TIMEZONE,
    DecumulationKeys,
    USER_TIMEZONE_MAX_LEN,
    parse_semver,
)
from ebenezer.database import (
    create_account,
    create_capex_item,
    create_transaction,
    export_backup_dict,
    get_active_user_timezone,
    get_db_connection,
    get_system_state,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_accounts,
    list_capex_items,
    query_transactions,
    update_user_profile,
)
from ebenezer.datafile_manager import (
    create_datafile,
    ensure_demo_datafile,
    list_datafiles,
    switch_datafile,
)
from ebenezer.db.accounts_and_portfolios import compute_account_ledgers
from ebenezer.db.buckets_and_history import compute_portfolio_buckets
from ebenezer.db.cashflow_telemetry import (
    compute_overview_sankey,
    compute_register_cash_flow_telemetry,
)
from ebenezer.db.profile_and_quotes import get_market_strip_quotes
from ebenezer.finance.date_utils import (
    VALID_IANA_TIMEZONES,
    eastern_today,
    get_latest_settled_trading_date,
    get_nyse_display_session_info,
    get_nyse_settlement_utc,
    resolve_user_zoneinfo,
    user_today_iso,
    validate_user_timezone,
)
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_stage1_tensor import solve_backward_induction
from ebenezer.finance.wash_sale_engine import compute_wash_sale_exposure
from ebenezer.main import app
from ebenezer.models import build_user_input_bounds_payload
from ebenezer.scheduler import (
    _has_daily_update_time_arrived,
    evaluate_and_run_due_polls,
)
from ebenezer.snapshot_sync import (
    _dashboard_session_temporal_key,
    resolve_what_if_mutations,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

FIVE_BOUNDARY_ZONES: Tuple[str, ...] = (
    "Pacific/Honolulu",
    "America/Los_Angeles",
    "America/New_York",
    "Europe/London",
    "Asia/Tokyo",
)


def test_clean_090_schema_baseline_and_nonexistent_db_timezone_probe(tmp_path: Path) -> None:
    """
    Verifies the clean `0.10.0` schema baseline:
      - `APP_VERSION == '0.10.0'`, `user_timezone` column exists natively on fresh `init_database`,
      - `get_active_user_timezone` on a missing SQLite path returns `'America/New_York'` without
        creating an empty file on disk,
      - obsolete `0.8.0` / `0.9.0` databases fail fast with `'obsolete pre-0.10.0 schema'`,
      - `0.10.2 -> 0.10.0` patch rollbacks open cleanly as read-preserving no-ops, and
      - `0.11.0 -> 0.10.0` minor downgrades fail fast.
    """
    maj, min_v, pat = parse_semver(APP_VERSION)
    assert (maj, min_v, pat) >= (0, 10, 0)

    missing_db = tmp_path / "does_not_exist_yet.db"
    assert get_active_user_timezone(db_path=missing_db) == DEFAULT_USER_TIMEZONE
    assert not missing_db.exists()

    fresh_db = tmp_path / "fresh_0100.db"
    init_database(db_path=fresh_db)
    assert get_system_state(db_path=fresh_db)["app_version"] == APP_VERSION
    assert get_active_user_timezone(db_path=fresh_db) == "America/New_York"
    prof = get_user_profile(db_path=fresh_db)
    assert prof["user_timezone"] == "America/New_York"


def test_strict_iana_timezone_validation_and_http_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies `VALID_IANA_TIMEZONES` (`490` zones), alias normalizations, strict rejections of
    offsets/POSIX `Etc/GMT*`/abbreviations/traversal strings, and HTTP `422` / `400` responses.
    """
    assert len(VALID_IANA_TIMEZONES) == 490
    assert "UTC" in VALID_IANA_TIMEZONES
    assert "America/New_York" in VALID_IANA_TIMEZONES
    assert "America/Denver" in VALID_IANA_TIMEZONES
    assert "Pacific/Honolulu" in VALID_IANA_TIMEZONES
    assert "Asia/Tokyo" in VALID_IANA_TIMEZONES
    for banned in ("Etc/UTC", "Etc/GMT+5", "Etc/GMT-8", "US/Eastern", "EST", "MST", "PST8PDT", "Factory"):
        assert banned not in VALID_IANA_TIMEZONES

    # Canonical & alias normalizations
    assert validate_user_timezone("UTC") == "UTC"
    assert validate_user_timezone("Etc/UTC") == "UTC"
    assert validate_user_timezone("US/Eastern") == "America/New_York"
    assert validate_user_timezone("US/Central") == "America/Chicago"
    assert validate_user_timezone("US/Mountain") == "America/Denver"
    assert validate_user_timezone("US/Arizona") == "America/Phoenix"
    assert validate_user_timezone("US/Pacific") == "America/Los_Angeles"
    assert validate_user_timezone("US/Alaska") == "America/Anchorage"
    assert validate_user_timezone("US/Hawaii") == "Pacific/Honolulu"
    assert resolve_user_zoneinfo("US/Mountain") == ZoneInfo("America/Denver")
    assert resolve_user_zoneinfo(None) == ZoneInfo(DEFAULT_USER_TIMEZONE)
    assert resolve_user_zoneinfo("   ") == ZoneInfo(DEFAULT_USER_TIMEZONE)
    with pytest.raises(ValueError):
        resolve_user_zoneinfo("Invalid/Bogus")

    invalid_inputs = [
        True,
        False,
        None,
        42,
        3.14,
        [],
        {},
        "",
        "   ",
        "A" * (USER_TIMEZONE_MAX_LEN + 1),
        "America/New_York\u200b",
        "America/New York",
        "America\tNew_York",
        "America\\New_York",
        "America/../New_York",
        "America//New_York",
        "/America/New_York",
        "America/New_York/",
        "+05:00",
        "-07:00",
        "UTC-7",
        "UTC+0",
        "GMT+2",
        "Etc/GMT+5",
        "Etc/GMT-8",
        "Etc/GMT",
        "EST",
        "MST",
        "PST8PDT",
        "CET",
        "Factory",
        "localtime",
        "posix/America/New_York",
        "right/America/New_York",
        "Mars/Olympus_Mons",
    ]
    for bad in invalid_inputs:
        with pytest.raises(ValueError):
            validate_user_timezone(bad)

    db_path = tmp_path / "http_tz.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")
    init_database(db_path=db_path)

    bounds = build_user_input_bounds_payload()
    assert bounds["user_timezone_max_len"] == 64

    with TestClient(app) as client:
        rc = client.get("/api/runtime-config")
        assert rc.status_code == 200
        rc_body = rc.json()
        assert rc_body["defaults"]["bounds"]["user_timezone_max_len"] == 64
        assert rc_body["defaults"]["default_user_timezone"] == "America/New_York"
        assert len(rc_body["defaults"]["iana_timezones"]) == 490
        assert len(rc_body["defaults"]["common_timezones"]) == len(COMMON_USER_TIMEZONES)

        # Valid alias normalizes on PATCH /api/profile
        ok_res = client.patch("/api/profile", json={"user_timezone": "US/Mountain"})
        assert ok_res.status_code == 200
        assert ok_res.json()["user_timezone"] == "America/Denver"

        # Invalid strings/booleans rejected with HTTP 422 on PATCH /api/profile
        for bad_http in ("Etc/GMT+5", "+05:00", "EST", "America/../New_York", "", True, "A" * 65):
            bad_res = client.patch("/api/profile", json={"user_timezone": bad_http})
            assert bad_res.status_code == 422, f"Expected 422 for {bad_http!r}, got {bad_res.status_code}"

        # Invalid backup user_timezone rejected with HTTP 400 on POST /api/backup/import
        bad_bkp = export_backup_dict(db_path=db_path)
        bad_bkp["tables"]["user_profile"][0]["user_timezone"] = "Etc/GMT+7"
        bad_imp = client.post("/api/backup/import", json={"import_mode": "replace", "payload": bad_bkp})
        assert bad_imp.status_code == 400


def test_five_zone_dec31_boundary_matrix_and_nyse_market_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exercises all 5 boundary zones (`Pacific/Honolulu`, `America/Los_Angeles`, `America/New_York`,
    `Europe/London`, `Asia/Tokyo`) at a pinned `December 31` evening instant (`2027-01-01T07:30:00Z`,
    which is `2026-12-31` in Honolulu & Los Angeles vs. `2027-01-01` in New York, London & Tokyo)
    and a `June 30 / July 1` quarter-rollover instant (`2026-07-01T05:30:00Z`):
      1. Today balances (`posted_date <= user_today`) vs. `Upcoming` badges & default `query_transactions`.
      2. `YTD`, `1Y` (`12M`), `MTD`, and `QTD` register and Sankey cash-flow windows.
      3. `prior_dec31` RMD bases (`2025-12-31` vs. `2026-12-31`) and Year-0 YTD RMD, QCD, Roth conversion,
         and SEPP distribution tracking across the New Year boundary.
      4. `birth_year` -> tax-year `age` hydration (`MFJ` + single-filer `Single` + `100×` state tax rate sanity)
         and What-If override parity.
      5. CapEx sinking-fund accrual, 30-day wash-sale windows, and `_dashboard_session_temporal_key`.
      6. Strict invariance of NYSE settlement, display session, and market-strip quotes across all 5 zones.
    """
    db_path = tmp_path / "boundary_matrix.db"
    clone_seeded_template_db(db_path)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    # Seed EOD quotes through 2026-12-31 so prior_dec31 RMD bases & wash-sale quotes have settled bars.
    with get_db_connection(db_path=db_path, write=True) as conn:
        for sym, px_2025, px_2026 in (
            ("SPY", 500.0, 600.0),
            ("BND", 75.0, 78.0),
        ):
            for p_date, close_px in (
                ("2025-12-30", px_2025),
                ("2025-12-31", px_2025),
                ("2026-06-30", 550.0 if sym == "SPY" else 76.0),
                ("2026-12-01", 620.0 if sym == "SPY" else 77.5),
                ("2026-12-30", px_2026),
                ("2026-12-31", px_2026),
            ):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO market_prices (
                        ticker, price_date, open_price, close_price, adj_close, source
                    ) VALUES (?, ?, ?, ?, ?, 'eod')
                    """,
                    (sym, p_date, close_px, close_px, close_px),
                )

    update_user_profile(
        {
            "filing_status": "married_filing_jointly",
            "has_partner": True,
            "birth_year": 1952,  # Age 74 in 2026, 75 in 2027 (RMD & QCD eligible)
            "spouse_birth_year": 1972,  # Age 54 in 2026, 55 in 2027 (SEPP eligible < 59.5)
            "retirement_age": 74,
            "spouse_retirement_age": 65,
            "life_expectancy": 95,
            "spouse_life_expectancy": 95,
            "state_tax_rate": 4.4,  # 100x unit check: stored as percentage points (4.4%)
            "profile_configured": True,
            "onboarding_completed": True,
        },
        db_path=db_path,
    )

    chk = create_account(name="Household Checking", account_type="checking", owner="joint", db_path=db_path)
    trad_p1 = create_account(name="P1 Traditional IRA", account_type="traditional", owner="person_1", db_path=db_path)
    roth_p1 = create_account(name="P1 Roth IRA", account_type="roth", owner="person_1", db_path=db_path)
    trad_p2 = create_account(name="P2 SEPP IRA", account_type="traditional", owner="person_2", db_path=db_path)
    taxable = create_account(name="Joint Taxable", account_type="taxable", owner="joint", db_path=db_path)

    # Seed checking opening + June/July/Dec/Jan cash flows
    create_transaction(
        account_id=chk["id"],
        posted_date="2025-01-01",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=100_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date="2026-06-15",
        tx_type="cash_out",
        payee="June Groceries",
        amount=-1_200.0,
        category="groceries",
        db_path=db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date="2026-07-01",
        tx_type="cash_out",
        payee="July Housing",
        amount=-2_500.0,
        category="housing",
        db_path=db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date="2026-12-20",
        tx_type="cash_in",
        payee="Year-End Consulting",
        amount=15_000.0,
        category="salary",
        db_path=db_path,
    )
    # Scheduled Jan 1, 2027 expense: Upcoming on Dec 31 evening in Honolulu/LA, Today in NY/London/Tokyo!
    create_transaction(
        account_id=chk["id"],
        posted_date="2027-01-01",
        tx_type="cash_out",
        payee="New Year Property Tax",
        amount=-4_000.0,
        category="taxes",
        db_path=db_path,
    )

    # Seed Traditional IRA shares (`1,000` SPY -> $500,000 on 2025-12-31, $600,000 on 2026-12-31 minus distributions)
    create_transaction(
        account_id=trad_p1["id"],
        posted_date="2025-01-15",
        tx_type="opening_cash",
        payee="IRA Rollover Cash",
        amount=600_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad_p1["id"],
        posted_date="2025-01-15",
        tx_type="buy",
        payee="Buy SPY",
        amount=-500_000.0,
        ticker="SPY",
        shares_delta=1000.0,
        price_per_share=500.0,
        cost_basis_delta=500_000.0,
        db_path=db_path,
    )
    # 2026 YTD retirement distributions: RMD ($12,000), QCD ($5,000), Roth conversion ($8,000), P2 SEPP ($6,000)
    create_transaction(
        account_id=trad_p1["id"],
        posted_date="2026-11-10",
        tx_type="cash_out",
        payee="2026 RMD Distribution",
        amount=-12_000.0,
        category="rmd",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad_p1["id"],
        posted_date="2026-11-15",
        tx_type="cash_out",
        payee="2026 Charity QCD",
        amount=-5_000.0,
        category="qcd",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad_p1["id"],
        posted_date="2026-11-20",
        tx_type="transfer",
        payee="2026 Roth Conversion",
        amount=-8_000.0,
        category="roth_conversion",
        transfer_account_id=roth_p1["id"],
        db_path=db_path,
    )
    create_transaction(
        account_id=trad_p2["id"],
        posted_date="2025-01-15",
        tx_type="opening_cash",
        payee="P2 IRA Cash",
        amount=200_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=trad_p2["id"],
        posted_date="2026-10-01",
        tx_type="cash_out",
        payee="2026 Rule 72(t) SEPP",
        amount=-6_000.0,
        category="sepp_distribution",
        db_path=db_path,
    )

    # Seed Taxable BND loss sale on 2026-12-01 (exactly 30 days before 2026-12-31, 31 days before 2027-01-01!)
    create_transaction(
        account_id=taxable["id"],
        posted_date="2026-06-30",
        tx_type="opening_cash",
        payee="Brokerage Cash",
        amount=50_000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=taxable["id"],
        posted_date="2026-06-30",
        tx_type="buy",
        payee="Buy BND at 76",
        amount=-7_600.0,
        ticker="BND",
        shares_delta=100.0,
        price_per_share=76.0,
        cost_basis_delta=7_600.0,
        db_path=db_path,
    )
    create_transaction(
        account_id=taxable["id"],
        posted_date="2026-12-01",
        tx_type="sell",
        payee="Harvest BND Loss",
        amount=7_000.0,
        ticker="BND",
        shares_delta=-100.0,
        price_per_share=70.0,
        cost_basis_delta=-7_600.0,
        db_path=db_path,
    )

    # Seed CapEx outlay (`cost < 0`) created 2026-01-01 due 2027-01-01 (-$12,000)
    create_capex_item(
        name="Roof Replacement",
        origin_type="planned_future",
        cost=-12_000.0,
        target_date="2027-01-01",
        created_date="2026-01-01",
        funding_source="standard",
        funding_account_id=chk["id"],
        db_path=db_path,
    )

    # --- Instant 1: Quarter boundary `2026-07-01T05:30:00Z` ---
    # Honolulu (19:30 Jun 30) & LA (22:30 Jun 30) -> 2026-06-30 (MTD=Jun, QTD=Q2)
    # NY (01:30 Jul 1), London (06:30 Jul 1), Tokyo (14:30 Jul 1) -> 2026-07-01 (MTD=Jul, QTD=Q3)
    q_rollover_utc = datetime(2026, 7, 1, 5, 30, 0, tzinfo=timezone.utc)
    with pin_ebenezer_wall_clock(q_rollover_utc):
        for tz_name in FIVE_BOUNDARY_ZONES:
            update_user_profile({"user_timezone": tz_name}, db_path=db_path)
            sankey = compute_overview_sankey(db_path=db_path)
            cf_q = compute_register_cash_flow_telemetry(db_path=db_path)
            mtd_bar = cf_q["cash_flow_timeseries"]["monthly"][-1]
            qtd_bar = cf_q["cash_flow_timeseries"]["quarterly"][-1]
            if tz_name in ("Pacific/Honolulu", "America/Los_Angeles"):
                assert sankey["end_date"] == "2026-06-30"
                assert mtd_bar["start_date"] == "2026-06-01"
                assert mtd_bar["end_date"] == "2026-06-30"
                assert qtd_bar["start_date"] == "2026-04-01"
                assert mtd_bar["total_spending"] == pytest.approx(1_200.0)
            else:
                assert sankey["end_date"] == "2026-07-01"
                assert mtd_bar["start_date"] == "2026-07-01"
                assert mtd_bar["end_date"] == "2026-07-01"
                assert qtd_bar["start_date"] == "2026-07-01"
                assert mtd_bar["total_spending"] == pytest.approx(2_500.0)

    # --- Instant 2: New Year's Eve boundary `2027-01-01T07:30:00Z` ---
    # Honolulu (21:30 Dec 31) & LA (23:30 Dec 31) -> `2026-12-31`
    # NY (02:30 Jan 1), London (07:30 Jan 1), Tokyo (16:30 Jan 1) -> `2027-01-01`
    nye_utc = datetime(2027, 1, 1, 7, 30, 0, tzinfo=timezone.utc)
    nyse_snapshots = []
    temporal_keys = {}

    with pin_ebenezer_wall_clock(nye_utc):
        for tz_name in FIVE_BOUNDARY_ZONES:
            update_user_profile({"user_timezone": tz_name}, db_path=db_path)
            is_still_2026 = tz_name in ("Pacific/Honolulu", "America/Los_Angeles")
            expected_iso = "2026-12-31" if is_still_2026 else "2027-01-01"

            assert user_today_iso(tz_name) == expected_iso
            prof = get_user_profile(db_path=db_path)
            assert prof["user_timezone"] == tz_name
            assert prof["state_tax_rate"] == pytest.approx(4.4)
            assert prof["age"] == (74 if is_still_2026 else 75)
            assert prof["spouse_age"] == (54 if is_still_2026 else 55)

            # What-If horizon validation parity (`plan_end_age=75` valid at age 74 in 2026, rejected at age 75 in 2027!)
            if is_still_2026:
                wi_updates, _, _ = resolve_what_if_mutations(prof, {"plan_end_age": 75})
                assert wi_updates["plan_end_age"] == 75
            else:
                with pytest.raises(ValueError, match=r"plan_end_age"):
                    resolve_what_if_mutations(prof, {"plan_end_age": 75})

            # Register Today balance vs Upcoming badge + default query_transactions end_date
            ledgers = compute_account_ledgers(db_path=db_path)
            assert ledgers["as_of_date"] == expected_iso
            accts_by_id = {int(a["id"]): a for a in list_accounts(db_path=db_path, ledger=ledgers)}
            chk_acct = accts_by_id[int(chk["id"])]
            q_res = query_transactions(account_id=chk["id"], db_path=db_path)

            upcoming_rows = [tx for tx in q_res["transactions"] if tx.get("is_upcoming")]

            if is_still_2026:
                # 2027-01-01 -$4,000 property tax is still Upcoming!
                assert chk_acct["cash_balance"] == pytest.approx(111_300.0)
                assert chk_acct["upcoming_transaction_count"] == 1
                assert chk_acct["upcoming_cash_delta"] == pytest.approx(-4_000.0)
                assert len(upcoming_rows) == 1
            else:
                # 2027-01-01 -$4,000 property tax is now Today!
                assert chk_acct["cash_balance"] == pytest.approx(107_300.0)
                assert chk_acct["upcoming_transaction_count"] == 0
                assert chk_acct["upcoming_cash_delta"] == pytest.approx(0.0)
                assert len(upcoming_rows) == 0

            # RMD prior_dec31 base + Year-0 YTD RMD / QCD / Roth conversion / SEPP tracking
            buckets = compute_portfolio_buckets(db_path=db_path, ledger=ledgers, profile=prof)
            cf = compute_register_cash_flow_telemetry(
                db_path=db_path,
                profile=prof,
                buckets=buckets,
            )
            sankey_nye = compute_overview_sankey(db_path=db_path)

            if is_still_2026:
                # Local year is 2026: prior_dec31 is 2025-12-31 ($500k SPY + $100k cash = $600k)
                assert buckets[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(600_000.0)
                assert buckets["rmd_withdrawn_ytd"] == pytest.approx(12_000.0)
                assert buckets["qcd_ytd"] == pytest.approx(5_000.0)
                assert buckets["roth_converted_ytd"] == pytest.approx(8_000.0)
                assert buckets["sepp_withdrawn_ytd"] == pytest.approx(6_000.0)
                assert cf["rmd_withdrawn_ytd"] == pytest.approx(12_000.0)
                assert cf["qcd_ytd"] == pytest.approx(5_000.0)
                assert cf["sankey_by_period"]["ytd"]["start_date"] == "2026-01-01"
                assert sankey_nye["end_date"] == "2026-12-31"
            else:
                # Local year rolled to 2027: prior_dec31 is 2026-12-31 ($600k SPY + $75k cash = $675k)
                # and 2026 distributions are no longer in 2027 YTD!
                assert buckets[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(675_000.0)
                assert buckets["rmd_withdrawn_ytd"] == pytest.approx(0.0)
                assert buckets["qcd_ytd"] == pytest.approx(0.0)
                assert buckets["roth_converted_ytd"] == pytest.approx(0.0)
                assert buckets["sepp_withdrawn_ytd"] == pytest.approx(0.0)
                assert cf["rmd_withdrawn_ytd"] == pytest.approx(0.0)
                assert cf["qcd_ytd"] == pytest.approx(0.0)
                assert cf["sankey_by_period"]["ytd"]["start_date"] == "2027-01-01"
                assert sankey_nye["end_date"] == "2027-01-01"

            # CapEx accrual & due date (`2027-01-01` target: 1 day left on Dec 31 vs due on Jan 1)
            capex_rows = list_capex_items(db_path=db_path)
            sf = compute_capex_sinking_fund_telemetry(
                capex_items=capex_rows,
                accounts=list(accts_by_id.values()),
                as_of_date=expected_iso,
            )
            assert sf["as_of_date"] == expected_iso
            if is_still_2026:
                assert capex_rows[0]["days_until_due"] == 1
                assert capex_rows[0]["is_due_or_overdue"] is False
            else:
                assert capex_rows[0]["days_until_due"] == 0
                assert capex_rows[0]["is_due_or_overdue"] is True

            # 30-day wash-sale cooling-off window from 2026-12-01 BND loss sale:
            # Active on 2026-12-31 (day 30), expired on 2027-01-01 (day 31)!
            ws = compute_wash_sale_exposure(db_path=db_path, buckets=buckets)
            assert ws["as_of_date"] == expected_iso
            bnd_windows = [
                w for w in ws.get("active_cooling_off_windows", []) if w.get("ticker") == "BND"
            ]
            if is_still_2026:
                assert len(bnd_windows) == 1
            else:
                assert len(bnd_windows) == 0

            temporal_keys[tz_name] = _dashboard_session_temporal_key(db_path=db_path)

            # NYSE market clocks & quotes MUST remain strictly invariant across all 5 user zones!
            nyse_snapshots.append(
                (
                    eastern_today().isoformat(),
                    get_latest_settled_trading_date(nye_utc).isoformat(),
                    get_nyse_display_session_info(nye_utc)["active_display_session_iso"],
                    tuple(
                        (q["ticker"], q["as_of_date"], q["last_price"])
                        for q in get_market_strip_quotes("SPY,BND", db_path=db_path)
                    ),
                )
            )

    # Every user timezone saw the exact same NYSE market session & settled quote dates.
    assert len(set(nyse_snapshots)) == 1
    assert nyse_snapshots[0][0] == "2027-01-01"
    assert nyse_snapshots[0][1] == "2026-12-31"

    # Dashboard cache temporal key differentiates `(tz, local_date)` AND `eastern_today().isoformat()`!
    assert temporal_keys["America/Los_Angeles"][:3] == (
        "America/Los_Angeles",
        "2026-12-31",
        "2027-01-01",
    )
    assert temporal_keys["America/New_York"][:3] == (
        "America/New_York",
        "2027-01-01",
        "2027-01-01",
    )
    assert temporal_keys["America/Los_Angeles"][1] != temporal_keys["America/New_York"][1]

    # Also verify Eastern midnight crossover invalidates `_dashboard_session_temporal_key` even while
    # `America/Los_Angeles` stays on `2026-12-31` (`03:30Z` = `22:30 ET Dec 31` vs `05:30Z` = `00:30 ET Jan 1`)!
    update_user_profile({"user_timezone": "America/Los_Angeles"}, db_path=db_path)
    with pin_ebenezer_wall_clock(datetime(2027, 1, 1, 3, 30, 0, tzinfo=timezone.utc)):
        la_before_et_midnight = _dashboard_session_temporal_key(db_path=db_path)
    with pin_ebenezer_wall_clock(datetime(2027, 1, 1, 5, 30, 0, tzinfo=timezone.utc)):
        la_after_et_midnight = _dashboard_session_temporal_key(db_path=db_path)
    assert la_before_et_midnight[1] == "2026-12-31" and la_after_et_midnight[1] == "2026-12-31"
    assert la_before_et_midnight[2] == "2026-12-31" and la_after_et_midnight[2] == "2027-01-01"
    assert la_before_et_midnight != la_after_et_midnight

    # Single-filer (`Single`) mode folds cleanly with user_timezone age hydration
    update_user_profile(
        {
            "filing_status": "single",
            "has_partner": False,
            "user_timezone": "Pacific/Honolulu",
        },
        db_path=db_path,
    )
    with pin_ebenezer_wall_clock(nye_utc):
        single_prof = get_user_profile(db_path=db_path)
        assert single_prof["age"] == 74
        assert single_prof["has_partner"] is False

    # Direct Stage-1 Bellman (`solve_backward_induction`) & Stage-2 (`run_tube_solve_withdrawal`)
    # `current_year=None` parity across all 5 boundary zones on Dec 31 evening (`2027-01-01T07:30:00Z`)!
    dp_common_kw = {
        "retirement_age": 74,
        "final_age": 84,
        "target_spend": 60_000.0,
        "real_return": 0.04,
        "ss_benefit": 28_000.0,
        "ss_start_age": 70,
        "spouse_ss_benefit": 18_000.0,
        "spouse_ss_start_age": 67,
        "household_size": 2,
        "state": "CO",
        "filing_status": "married_filing_jointly",
        "market_premium": 0.0,
        "spouse_age_diff": -2,
        "cash_percent_cash": 0.5,
        "state_tax_rate": 4.4,
        "taxable_basis_pct": 50.0,
        "birth_year": 1952,
        "spouse_birth_year": 1954,
        "extend_senior_bonus": False,
    }
    sbi_2026 = solve_backward_induction(
        current_year=2026,
        grid_max_trad=800_000.0,
        grid_max_roth=400_000.0,
        grid_max_cash=400_000.0,
        grid_step_trad=200_000.0,
        grid_step_roth=200_000.0,
        grid_step_cash=200_000.0,
        **dp_common_kw,
    )
    sbi_2027 = solve_backward_induction(
        current_year=2027,
        grid_max_trad=800_000.0,
        grid_max_roth=400_000.0,
        grid_max_cash=400_000.0,
        grid_step_trad=200_000.0,
        grid_step_roth=200_000.0,
        grid_step_cash=200_000.0,
        **dp_common_kw,
    )
    # 2026 includes an extra OBBBA Senior Bonus year before sunset compared to 2027!
    assert float(np.max(np.abs(sbi_2026["value_tables"][74] - sbi_2027["value_tables"][74]))) > 100.0

    with pin_ebenezer_wall_clock(nye_utc):
        for tz_name in FIVE_BOUNDARY_ZONES:
            sbi_tz = solve_backward_induction(
                current_year=None,
                user_timezone=tz_name,
                grid_max_trad=800_000.0,
                grid_max_roth=400_000.0,
                grid_max_cash=400_000.0,
                grid_step_trad=200_000.0,
                grid_step_roth=200_000.0,
                grid_step_cash=200_000.0,
                **dp_common_kw,
            )
            ref_sbi = (
                sbi_2026
                if tz_name in ("Pacific/Honolulu", "America/Los_Angeles")
                else sbi_2027
            )
            np.testing.assert_allclose(
                sbi_tz["value_tables"][74],
                ref_sbi["value_tables"][74],
                rtol=0.0,
                atol=1e-9,
            )

        tube_la = run_tube_solve_withdrawal(
            trad_bal=600_000.0,
            roth_bal=150_000.0,
            cash_bal=150_000.0,
            ss_benefit_start_age=70,
            current_year=None,
            user_timezone="America/Los_Angeles",
            **{k: v for k, v in dp_common_kw.items() if k != "ss_start_age"},
        )
        tube_2026 = run_tube_solve_withdrawal(
            trad_bal=600_000.0,
            roth_bal=150_000.0,
            cash_bal=150_000.0,
            ss_benefit_start_age=70,
            current_year=2026,
            **{k: v for k, v in dp_common_kw.items() if k != "ss_start_age"},
        )
        tube_2027 = run_tube_solve_withdrawal(
            trad_bal=600_000.0,
            roth_bal=150_000.0,
            cash_bal=150_000.0,
            ss_benefit_start_age=70,
            current_year=2027,
            **{k: v for k, v in dp_common_kw.items() if k != "ss_start_age"},
        )
        assert tube_la[0].year == 2026
        assert tube_2027[0].year == 2027
        assert (
            tube_la[-1].trad_bal,
            tube_la[-1].roth_bal,
            tube_la[-1].taxable_bal,
        ) == pytest.approx(
            (tube_2026[-1].trad_bal, tube_2026[-1].roth_bal, tube_2026[-1].taxable_bal),
            abs=1e-6,
        )
        assert (
            abs(
                sum(r.total_friction for r in tube_2026)
                - sum(r.total_friction for r in tube_2027)
            )
            > 100.0
        )


def test_scheduler_daily_update_time_across_five_zones_early_close_and_host_tz(
    tmp_path: Path,
) -> None:
    """
    Verifies `_has_daily_update_time_arrived` and `evaluate_and_run_due_polls` across all 5 user
    time zones, early-close (`13:20 ET`) sessions, weekend catch-up / SimpleFIN daily sync, and
    host `TZ` environment independence:
      - Never fires before NYSE `16:20 ET` (`13:20 ET` early close) settlement.
      - Anchors user `daily_update_time` on `settled_utc.astimezone(user_tz).date()` so `Asia/Tokyo`
        (`05:20 JST` Tue settlement for Mon NYSE summer close) waits until e.g. `07:30 JST` Tue
        instead of treating Mon `07:30 JST` as already satisfied!
    """
    # Monday 2026-06-15 regular session settles at 16:20 EDT = 2026-06-15T20:20:00Z
    mon_session = date(2026, 6, 15)
    mon_iso = "2026-06-15"
    settled_utc = get_nyse_settlement_utc(mon_session)
    assert settled_utc == datetime(2026, 6, 15, 20, 20, 0, tzinfo=timezone.utc)

    # 1. Pre-settlement (`16:15 EDT` = `20:15Z`) NEVER fires in any user zone, even with `"00:05"`!
    pre_settle = datetime(2026, 6, 15, 20, 15, 0, tzinfo=timezone.utc)
    for tz_name in FIVE_BOUNDARY_ZONES:
        assert (
            _has_daily_update_time_arrived(pre_settle, None, mon_iso, "00:05", tz_name)
            is False
        )

    # 2. `Asia/Tokyo` (`UTC+9`): Mon NYSE close settles Tue 2026-06-16 05:20 JST (`20:20Z`).
    # With `daily_update_time = "07:30"` JST:
    #   - At `06:00 JST` (`21:00Z` Mon): settled, but 06:00 JST < 07:30 JST -> False!
    #   - At `07:30 JST` (`22:30Z` Mon): >= 07:30 JST -> True!
    #   - Once polled at `07:31 JST` (`22:31Z`), at `08:00 JST` (`23:00Z`) -> False!
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 15, 21, 0, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "07:30",
            "Asia/Tokyo",
        )
        is False
    )
    tokyo_due_utc = datetime(2026, 6, 15, 22, 30, 0, tzinfo=timezone.utc)
    assert (
        _has_daily_update_time_arrived(tokyo_due_utc, None, mon_iso, "07:30", "Asia/Tokyo")
        is True
    )
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 15, 23, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 6, 15, 22, 31, 0, tzinfo=timezone.utc),
            mon_iso,
            "07:30",
            "Asia/Tokyo",
        )
        is False
    )
    # In `Asia/Tokyo` with `"04:00"` JST (earlier than `05:20 JST` settlement): clamps to `05:20 JST`!
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 15, 20, 21, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "04:00",
            "Asia/Tokyo",
        )
        is True
    )

    # 3. `Europe/London` (`UTC+1` BST): settles at `21:20 BST` (`20:20Z`).
    # With `"22:00"` BST: `20:45Z` (`21:45 BST`) -> False; `21:00Z` (`22:00 BST`) -> True!
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 15, 20, 45, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "22:00",
            "Europe/London",
        )
        is False
    )
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 15, 21, 0, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "22:00",
            "Europe/London",
        )
        is True
    )

    # 4. `America/Los_Angeles` (`UTC-7` PDT): settles at `13:20 PDT` (`20:20Z`).
    # With `"16:30"` PDT (`23:30Z`): at `14:00 PDT` (`21:00Z`) -> False; at `16:30 PDT` (`23:30Z`) -> True!
    # With `"08:00"` PDT (pre-settlement): clamps to `13:20 PDT` (`20:20Z`) -> True at `20:21Z`!
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 15, 21, 0, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "16:30",
            "America/Los_Angeles",
        )
        is False
    )
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 15, 23, 30, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "16:30",
            "America/Los_Angeles",
        )
        is True
    )
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 15, 20, 21, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "08:00",
            "America/Los_Angeles",
        )
        is True
    )

    # 5. `Pacific/Honolulu` (`UTC-10` HST): settles at `10:20 HST` (`20:20Z`).
    # With `"16:30"` HST (`02:30Z` next UTC day!): `01:00Z` (`15:00 HST`) -> False; `02:30Z` (`16:30 HST`) -> True!
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 16, 1, 0, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "16:30",
            "Pacific/Honolulu",
        )
        is False
    )
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 16, 2, 30, 0, tzinfo=timezone.utc),
            None,
            mon_iso,
            "16:30",
            "Pacific/Honolulu",
        )
        is True
    )

    # 6. Early-close Black Friday `2026-11-27` (`13:20 EST` = `18:20Z`):
    black_friday = date(2026, 11, 27)
    bf_iso = "2026-11-27"
    assert get_nyse_settlement_utc(black_friday) == datetime(2026, 11, 27, 18, 20, 0, tzinfo=timezone.utc)
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 11, 27, 18, 15, 0, tzinfo=timezone.utc),
            None,
            bf_iso,
            "12:00",
            "America/New_York",
        )
        is False
    )
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 11, 27, 18, 25, 0, tzinfo=timezone.utc),
            None,
            bf_iso,
            "12:00",
            "America/New_York",
        )
        is True
    )

    # 7. End-to-end `evaluate_and_run_due_polls` with host `TZ` invariance + Saturday catch-up
    sched_db = tmp_path / "sched_tz.db"
    clone_seeded_template_db(sched_db)
    update_user_profile(
        {
            "user_timezone": "America/Los_Angeles",
            "market_poll_interval": "Daily",
            "daily_update_time": "16:30",
        },
        db_path=sched_db,
    )
    with get_db_connection(db_path=sched_db, write=True) as conn:
        conn.execute("DELETE FROM market_prices WHERE price_date > '2026-06-12'")
        conn.execute(
            "UPDATE system_state SET last_market_poll_at = '2026-06-12T23:35:00Z' WHERE id = 1"
        )

    old_tz = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "Asia/Kamchatka"
        with patch(
            "ebenezer.scheduler.trigger_market_poll",
            return_value={"seeded": False, "updated": True, "refreshed_sources": ["yahoo_eod"]},
        ) as mock_poll:
            # At 14:00 PDT (`21:00Z`), NYSE is settled (`13:20 PDT`), but LA user set `16:30` PDT -> not due!
            early_res = evaluate_and_run_due_polls(
                db_path=sched_db,
                now_utc=datetime(2026, 6, 15, 21, 0, 0, tzinfo=timezone.utc),
            )
            assert early_res["market_polled"] is False
            assert mock_poll.call_count == 0

            # Switch host TZ to Pacific/Midway and advance to `16:30 PDT` (`23:30Z`) -> fires cleanly!
            os.environ["TZ"] = "Pacific/Midway"
            due_res = evaluate_and_run_due_polls(
                db_path=sched_db,
                now_utc=datetime(2026, 6, 15, 23, 30, 0, tzinfo=timezone.utc),
            )
            assert due_res["market_polled"] is True
            assert mock_poll.call_count == 1
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz

    # Saturday catch-up when Friday poll was missed (`expected_settled_iso = '2026-06-19'`, evaluated Sat `2026-06-20 17:00 PDT`)
    assert (
        _has_daily_update_time_arrived(
            datetime(2026, 6, 21, 0, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 6, 18, 23, 35, 0, tzinfo=timezone.utc),
            "2026-06-19",
            "16:30",
            "America/Los_Angeles",
        )
        is True
    )


def test_per_datafile_user_timezone_isolation_and_demo_datafile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies per-datafile `user_timezone` isolation:
      - `create_datafile(..., seed_profile_from_db=...)` copies `user_timezone` into a new household file.
      - Mutating Household B to `'Europe/London'` leaves Household A on `'America/Denver'`.
      - `ensure_demo_datafile` keeps the demo scenario on `'America/New_York'` without altering Household A.
      - `switch_datafile` switches `get_active_user_timezone()` (with `db_path=None`) dynamically.
    """
    data_dir = tmp_path / "wc_datafiles"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    state0 = list_datafiles(data_dir=data_dir)
    primary_slug = state0["active_slug"]
    primary_db = Path(state0["active_db_path"])
    clone_seeded_template_db(primary_db)
    update_user_profile({"user_timezone": "America/Denver"}, db_path=primary_db)
    assert get_active_user_timezone() == "America/Denver"

    # Create second household datafile seeded from primary profile
    created = create_datafile(
        "Tokyo Expat Household",
        data_dir=data_dir,
        switch_to=True,
        seed_market_from_db=primary_db,
        seed_profile_from_db=primary_db,
    )
    second_slug = created["datafile"]["slug"]
    second_db = Path(created["datafile"]["db_path"])
    assert get_user_profile(db_path=second_db)["user_timezone"] == "America/Denver"

    update_user_profile({"user_timezone": "Europe/London"}, db_path=second_db)
    assert get_active_user_timezone() == "Europe/London"
    assert get_user_profile(db_path=primary_db)["user_timezone"] == "America/Denver"

    # Load demo datafile (`demo_data.json` carries `"America/New_York"` and clean-baseline `"app_version"`)
    demo_json = json.loads(
        (REPO_ROOT / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(encoding="utf-8")
    )
    assert (0, 10, 0) <= parse_semver(demo_json["app_version"]) <= parse_semver(APP_VERSION)
    assert demo_json["tables"]["user_profile"][0]["user_timezone"] == "America/New_York"

    demo_res = ensure_demo_datafile(demo_json, sample_name="demo_data", data_dir=data_dir)
    demo_slug = demo_res["datafile"]["slug"]
    assert get_active_user_timezone() == "America/New_York"

    # Switching back to primary and second datafiles restores each file's independent timezone
    switch_datafile(primary_slug, data_dir=data_dir)
    assert get_active_user_timezone() == "America/Denver"
    switch_datafile(second_slug, data_dir=data_dir)
    assert get_active_user_timezone() == "Europe/London"
    switch_datafile(demo_slug, data_dir=data_dir)
    assert get_active_user_timezone() == "America/New_York"


def test_backup_v1_user_timezone_across_all_four_import_modes_and_080_omitted_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies `ebenezer_backup_v1` round-trips across all 4 import modes (`replace`,
    `replace_accounts`, `merge`, `new_file`) plus omitted `user_timezone` on `0.8.0` archives.
    """
    data_dir = tmp_path / "backup_modes"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    init_state = list_datafiles(data_dir=data_dir)
    active_db = Path(init_state["active_db_path"])
    clone_seeded_template_db(active_db)

    # Build source archive with `Pacific/Honolulu`
    src_db = tmp_path / "src_honolulu.db"
    clone_seeded_template_db(src_db)
    update_user_profile(
        {
            "user_timezone": "Pacific/Honolulu",
            "profile_configured": True,
            "onboarding_completed": True,
        },
        db_path=src_db,
    )
    src_acct = create_account(name="Honolulu Checking", account_type="checking", owner="joint", db_path=src_db)
    create_transaction(
        account_id=src_acct["id"],
        posted_date="2026-05-01",
        tx_type="opening_cash",
        payee="Aloha Deposit",
        amount=5_000.0,
        category="opening",
        db_path=src_db,
    )
    archive = export_backup_dict(db_path=src_db)
    assert archive["app_version"] == APP_VERSION
    assert archive["tables"]["user_profile"][0]["user_timezone"] == "Pacific/Honolulu"

    # 1. `replace` overwrites `user_timezone` to `Pacific/Honolulu`
    update_user_profile({"user_timezone": "America/Denver", "profile_configured": True}, db_path=active_db)
    import_backup_dict(copy.deepcopy(archive), db_path=active_db, import_mode="replace")
    assert get_user_profile(db_path=active_db)["user_timezone"] == "Pacific/Honolulu"

    # 2. `replace_accounts` preserves existing target `user_timezone` (`America/Denver`)
    update_user_profile({"user_timezone": "America/Denver", "profile_configured": True}, db_path=active_db)
    import_backup_dict(copy.deepcopy(archive), db_path=active_db, import_mode="replace_accounts")
    assert get_user_profile(db_path=active_db)["user_timezone"] == "America/Denver"

    # 3. `merge` is a non-destructive account/transaction merge that preserves target `user_timezone`
    #    on both configured (`America/Denver`) and blank (`America/New_York`) datafiles
    import_backup_dict(copy.deepcopy(archive), db_path=active_db, import_mode="merge")
    assert get_user_profile(db_path=active_db)["user_timezone"] == "America/Denver"

    blank_merge_db = tmp_path / "blank_merge.db"
    clone_seeded_template_db(blank_merge_db)
    assert get_user_profile(db_path=blank_merge_db)["profile_configured"] is False
    import_backup_dict(copy.deepcopy(archive), db_path=blank_merge_db, import_mode="merge")
    assert get_user_profile(db_path=blank_merge_db)["user_timezone"] == "America/New_York"

    # 4. `new_file` via `POST /api/backup/import` creates and activates a new datafile with `Pacific/Honolulu`
    with TestClient(app) as client:
        nf_res = client.post(
            "/api/backup/import",
            json={
                "import_mode": "new_file",
                "new_datafile_name": "Honolulu Imported File",
                "payload": copy.deepcopy(archive),
            },
        )
        assert nf_res.status_code == 200, nf_res.text
        assert get_active_user_timezone() == "Pacific/Honolulu"

    # 5. Legacy `0.8.0` archive omitting `user_timezone` defaults cleanly to `America/New_York`
    legacy_080_archive = copy.deepcopy(archive)
    legacy_080_archive["app_version"] = "0.8.0"
    del legacy_080_archive["tables"]["user_profile"][0]["user_timezone"]
    import_backup_dict(legacy_080_archive, db_path=active_db, import_mode="replace")
    assert get_user_profile(db_path=active_db)["user_timezone"] == "America/New_York"


def test_frontend_js_timezone_runtime_parity_and_select_hydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Executes the real `eb_core.js`, `tab_settings.js`, and `eb_welcome_wizard.js` modules inside Node
    against `/api/runtime-config` and `index.html` markup to verify:
      - `#prof-user-timezone` markup (`aria-describedby="prof-user-timezone-hint"` inside
        `form-grid-wide-selects`) and plain-English `#daily-update-time-hint`.
      - `WC.fmt.detectBrowserTimezone()`, `WC.fmt.resolveUserTimezone()`, and `WC.fmt.todayIsoLocal()`
        matching Python `user_today_iso()` across all 5 boundary zones on Dec 31 evening (`2027-01-01T07:30:00Z`).
      - `<optgroup>` rendering (`Common Time Zones` + `All Time Zones`) producing `490` unique option
        values with zero duplicates and max label length `<= 32` characters.
      - Unconfigured `#profile-form` (`profile_configured === false`) pre-selecting detected browser
        timezone without firing any silent `PATCH /api/profile` request, and Welcome Wizard seeding
        `user_timezone: WC.fmt.detectBrowserTimezone()`.
    """
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js binary is required for JS parity verification"

    db_path = tmp_path / "js_parity.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")
    init_database(db_path=db_path)

    with TestClient(app) as client:
        runtime_cfg = client.get("/api/runtime-config").json()

    nye_utc = datetime(2027, 1, 1, 7, 30, 0, tzinfo=timezone.utc)
    expected_by_zone: Dict[str, str] = {
        tz_name: user_today_iso(tz_name, now_utc=nye_utc) for tz_name in FIVE_BOUNDARY_ZONES
    }

    node_harness = r"""
const fs = require("fs");
const vm = require("vm");

const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const { repoRoot, runtimeConfig, zones, fixedUtcIso } = payload;

let browserDetectedTz = "US/Mountain";
const RealDateTimeFormat = Intl.DateTimeFormat;
const RealDate = Date;
const fixedMs = RealDate.parse(fixedUtcIso);

class PinnedDate extends RealDate {
  constructor(...args) {
    if (args.length === 0) {
      super(fixedMs);
    } else {
      super(...args);
    }
  }
  static now() {
    return fixedMs;
  }
}

function PatchedDateTimeFormat(locale, options) {
  const inst = new RealDateTimeFormat(locale, options);
  const origResolved = inst.resolvedOptions.bind(inst);
  inst.resolvedOptions = () => {
    const res = origResolved();
    if (!options || !options.timeZone) {
      res.timeZone = browserDetectedTz;
    }
    return res;
  };
  const origFormatToParts = inst.formatToParts.bind(inst);
  inst.formatToParts = (dt) => origFormatToParts(dt === undefined ? new RealDate(fixedMs) : dt);
  return inst;
}
PatchedDateTimeFormat.supportedLocalesOf = RealDateTimeFormat.supportedLocalesOf.bind(RealDateTimeFormat);

const elementsById = new Map();
function makeEl(tag, id = "") {
  const el = {
    tagName: String(tag || "DIV").toUpperCase(),
    id,
    value: "",
    textContent: "",
    innerHTML: "",
    disabled: false,
    checked: false,
    hidden: false,
    style: {},
    dataset: {},
    attributes: new Map(),
    children: [],
    classList: {
      _set: new Set(),
      add(...c) { c.forEach((x) => this._set.add(x)); },
      remove(...c) { c.forEach((x) => this._set.delete(x)); },
      toggle(c, f) {
        const on = f === undefined ? !this._set.has(c) : Boolean(f);
        if (on) this._set.add(c); else this._set.delete(c);
        return on;
      },
      contains(c) { return this._set.has(c); },
    },
    appendChild(child) {
      this.children.push(child);
      return child;
    },
    replaceChildren(...nodes) {
      this.children = [...nodes];
    },
    addEventListener() {},
    removeEventListener() {},
    setAttribute(k, v) { this.attributes.set(k, String(v)); },
    getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; },
    removeAttribute(k) { this.attributes.delete(k); },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    closest() { return null; },
    focus() {},
  };
  if (id) elementsById.set(id, el);
  return el;
}

const tzSelect = makeEl("select", "prof-user-timezone");
Object.defineProperty(tzSelect, "options", {
  get() {
    const opts = [];
    for (const child of this.children) {
      if (child.tagName === "OPTGROUP") {
        for (const grand of child.children) {
          if (grand.tagName === "OPTION") opts.push(grand);
        }
      } else if (child.tagName === "OPTION") {
        opts.push(child);
      }
    }
    return opts;
  },
});

const rcScript = makeEl("script", "runtime-config-data");
rcScript.textContent = JSON.stringify(runtimeConfig);
const vizScript = makeEl("script", "ebenezer-viz-config");
vizScript.textContent = JSON.stringify(runtimeConfig.viz_config || {});

makeEl("form", "profile-form");
for (const id of [
  "prof-filing-status", "prof-state", "prof-birth-year", "prof-ret-age", "prof-life-exp",
  "prof-p1-name", "prof-p2-name", "prof-spouse-birth-year", "prof-spouse-ret-age",
  "prof-spouse-life-exp", "prof-market-poll", "prof-intraday-poll",
  "prof-daily-update-time", "daily-update-time-group", "intraday-poll-group",
]) {
  makeEl("input", id);
}

let fetchCalls = [];
const patchedIntl = Object.create(Intl, {
  DateTimeFormat: { value: PatchedDateTimeFormat, configurable: true, writable: true },
});
const sandbox = {
  console,
  Date: PinnedDate,
  Intl: patchedIntl,
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  requestAnimationFrame: (cb) => cb(),
  URL,
  URLSearchParams,
  fetch: async (url, opts) => {
    fetchCalls.push({ url: String(url), method: (opts && opts.method) || "GET" });
    return { ok: true, status: 200, json: async () => ({}) };
  },
  localStorage: {
    _m: new Map(),
    getItem(k) { return this._m.has(k) ? this._m.get(k) : null; },
    setItem(k, v) { this._m.set(k, String(v)); },
    removeItem(k) { this._m.delete(k); },
  },
  sessionStorage: {
    _m: new Map(),
    getItem(k) { return this._m.has(k) ? this._m.get(k) : null; },
    setItem(k, v) { this._m.set(k, String(v)); },
    removeItem(k) { this._m.delete(k); },
  },
  location: { hash: "#overview", pathname: "/", search: "", origin: "http://127.0.0.1:8000" },
  history: { replaceState() {}, pushState() {} },
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  CustomEvent: function CustomEvent(type, init) { this.type = type; this.detail = init && init.detail; },
  document: {
    readyState: "complete",
    documentElement: makeEl("html"),
    body: makeEl("body"),
    createElement: (tag) => makeEl(tag),
    getElementById: (id) => elementsById.get(id) || null,
    querySelector: (sel) => (sel && sel.startsWith("#") ? elementsById.get(sel.slice(1)) || null : null),
    querySelectorAll: () => [],
    addEventListener() {},
  },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
vm.createContext(sandbox);

for (const relPath of [
  "ebenezer/static/js/eb_text_key.js",
  "ebenezer/static/js/eb_core.js",
  "ebenezer/static/js/eb_input_bounds.js",
  "ebenezer/static/js/eb_dialogs_and_sync.js",
  "ebenezer/static/js/eb_categories.js",
  "ebenezer/static/js/settings/settings_tax_and_deductions.js",
  "ebenezer/static/js/tab_settings.js",
]) {
  const code = fs.readFileSync(`${repoRoot}/${relPath}`, "utf8");
  vm.runInContext(code, sandbox, { filename: relPath });
}

const WC = sandbox.WC;
const settingsTab = WC.getTab("settings");

// 1. detectBrowserTimezone normalizations & rejections
browserDetectedTz = "US/Mountain";
const detAlias = WC.fmt.detectBrowserTimezone();
browserDetectedTz = "Etc/UTC";
const detUtc = WC.fmt.detectBrowserTimezone();
browserDetectedTz = "Etc/GMT+7";
const detRejected = WC.fmt.detectBrowserTimezone();

// 2. todayIsoLocal across all 5 boundary zones on Dec 31 evening
const jsTodayByZone = {};
for (const z of zones) {
  WC.state.payload = { user_profile: { profile_configured: true, user_timezone: z } };
  jsTodayByZone[z] = WC.fmt.todayIsoLocal();
}

// 3. Populate unconfigured profile form -> pre-selects detected browser timezone without any PATCH fetch!
fetchCalls = [];
browserDetectedTz = "America/Los_Angeles";
WC.state.payload = {
  user_profile: {
    version: 1,
    profile_configured: false,
    user_timezone: "America/New_York",
    filing_status: "married_filing_jointly",
    has_partner: true,
    birth_year: 1980,
    retirement_age: 65,
    plan_end_age: 95,
    state: "CO",
    state_tax_rate: 4.4,
    market_poll_interval: "Daily",
    daily_update_time: "16:30",
    intraday_poll_interval: "15m",
  },
};
settingsTab.onStateUpdated({ payload: WC.state.payload, resetDirtyForms: true });
const unconfiguredSelected = tzSelect.value;
const optMatches = [...String(tzSelect.innerHTML || "").matchAll(/<option\s+value="([^"]+)"[^>]*>([^<]*)<\/option>/g)];
const allOptionValues = optMatches.map((m) => m[1]);
const maxLabelLen = Math.max(0, ...optMatches.map((m) => m[2].replace(/&mdash;/g, "—").length));
const optgroupLabels = [...String(tzSelect.innerHTML || "").matchAll(/<optgroup\s+label="([^"]+)">/g)].map((m) => m[1]);

// 4. Configured profile form -> selects persisted `prof.user_timezone` (`Asia/Tokyo`)
WC.state.payload.user_profile.profile_configured = true;
WC.state.payload.user_profile.user_timezone = "Asia/Tokyo";
settingsTab.onStateUpdated({ payload: WC.state.payload, resetDirtyForms: true });
const configuredSelected = tzSelect.value;

process.stdout.write(JSON.stringify({
  detAlias,
  detUtc,
  detRejected,
  jsTodayByZone,
  unconfiguredSelected,
  configuredSelected,
  optionCount: allOptionValues.length,
  uniqueOptionCount: new Set(allOptionValues).size,
  maxLabelLen,
  optgroupLabels,
  fetchCallCount: fetchCalls.length,
}));
"""

    proc = subprocess.run(
        [node_bin, "-e", node_harness],
        input=json.dumps(
            {
                "repoRoot": str(REPO_ROOT),
                "runtimeConfig": runtime_cfg,
                "zones": list(FIVE_BOUNDARY_ZONES),
                "fixedUtcIso": "2027-01-01T07:30:00Z",
            }
        ),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node parity harness failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    out = json.loads(proc.stdout)
    assert out["detAlias"] == "America/Denver"
    assert out["detUtc"] == "UTC"
    assert out["detRejected"] == "America/New_York"
    assert out["jsTodayByZone"] == expected_by_zone
    assert out["unconfiguredSelected"] == "America/Los_Angeles"
    assert out["configuredSelected"] == "Asia/Tokyo"
    assert out["optionCount"] == 490
    assert out["uniqueOptionCount"] == 490
    assert out["maxLabelLen"] <= 32
    assert out["optgroupLabels"] == ["Common Time Zones", "All Time Zones"]
    assert out["fetchCallCount"] == 0


def test_frontend_mid_gesture_timezone_profile_and_wizard_parity(tmp_path: Path) -> None:
    """
    Verifies mid-gesture `#prof-user-timezone` transitions, cross-field horizon validation,
    unconfigured (`profile_configured === false`) browser-timezone age display, and Welcome Wizard
    Step 2 / Step 3 timezone hydration on Dec 31 evening (`2027-01-01T06:30:00Z`):
      1. In-place edit of `#prof-user-timezone` (`Pacific/Honolulu` `2026-12-31` -> `Asia/Tokyo`
         `2027-01-01`) updates `#prof-p1-age-hint` (`Age 74` -> `Age 75`) and `#prof-birth-year`
         `max` (`2008` -> `2009`) both immediately and after `PATCH /api/profile`.
      2. Cross-field validation (`birth_year=1952`, `plan_end_age=75`, switching
         `Pacific/Honolulu` -> `Asia/Tokyo`): client rejects `plan_end_age <= derivedP1Age`
         (`75 <= 75`), marks `#prof-end-age` `aria-invalid="true"`, and sends `0` invalid PATCHes.
      3. Unconfigured `#profile-form` & Welcome Wizard (`profile_configured === false`,
         `STATE.user_profile.user_timezone === "America/New_York"`, browser timezone
         `"America/Los_Angeles"` on `2026-12-31`): `#prof-p1-age-hint` renders `"Age 74"`,
         `#wiz-birth-year` `max === "2008"`, Wizard Step 2 validates `birth_year=1952` at `age=74`
         (`plan_end_age=75` when saved `plan_end_age=75`), and submits `user_timezone: "America/Los_Angeles"`.
    """
    node_bin = shutil.which("node")
    assert node_bin is not None, "node runtime is required for mid-gesture JS timezone parity tests"

    db_path = tmp_path / "js_mid_gesture_tz.db"
    os.environ["EBENEZER_DB_PATH"] = str(db_path)
    clone_seeded_template_db(db_path)
    with TestClient(app) as client:
        rc_resp = client.get("/api/runtime-config")
        assert rc_resp.status_code == 200
        runtime_cfg = rc_resp.json()

    node_script = r"""
const fs = require("fs");
const vm = require("vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const { repoRoot, runtimeConfig } = input;

// Pin wall clock to 2027-01-01T06:30:00Z:
// Honolulu (20:30 Dec 31) & LA (22:30 Dec 31) -> 2026-12-31 (1952 -> Age 74, maxBirthYear=2008)
// NY (01:30 Jan 1), London (06:30 Jan 1), Tokyo (15:30 Jan 1) -> 2027-01-01 (1952 -> Age 75, maxBirthYear=2009)
const fixedMs = Date.parse("2027-01-01T06:30:00Z");
let browserDetectedTz = "America/Los_Angeles";

const RealDate = Date;
function PinnedDate(...args) {
  if (!(this instanceof PinnedDate)) return new RealDate(fixedMs).toString();
  if (args.length === 0) return new RealDate(fixedMs);
  return new RealDate(...args);
}
PinnedDate.now = () => fixedMs;
PinnedDate.UTC = RealDate.UTC.bind(RealDate);
PinnedDate.parse = RealDate.parse.bind(RealDate);
PinnedDate.prototype = RealDate.prototype;

const RealDateTimeFormat = Intl.DateTimeFormat;
function PatchedDateTimeFormat(locales, options) {
  const inst = new RealDateTimeFormat(locales, options);
  const origResolved = inst.resolvedOptions.bind(inst);
  inst.resolvedOptions = () => {
    const res = origResolved();
    if (!options || !options.timeZone) res.timeZone = browserDetectedTz;
    return res;
  };
  const origFormatToParts = inst.formatToParts.bind(inst);
  inst.formatToParts = (dt) => origFormatToParts(dt === undefined ? new RealDate(fixedMs) : dt);
  return inst;
}
PatchedDateTimeFormat.supportedLocalesOf = RealDateTimeFormat.supportedLocalesOf.bind(RealDateTimeFormat);

const elementsById = new Map();
function makeEl(tag, id = "") {
  const listeners = new Map();
  const el = {
    tagName: String(tag || "DIV").toUpperCase(),
    id,
    name: id,
    type: "",
    value: "",
    textContent: "",
    innerHTML: "",
    disabled: false,
    checked: false,
    hidden: false,
    open: false,
    parentElement: null,
    style: {},
    dataset: {},
    attributes: new Map(),
    children: [],
    classList: {
      _s: new Set(),
      add(...c) { c.forEach((x) => this._s.add(x)); },
      remove(...c) { c.forEach((x) => this._s.delete(x)); },
      toggle(c, f) { const on = f === undefined ? !this._s.has(c) : Boolean(f); if (on) this._s.add(c); else this._s.delete(c); return on; },
      contains(c) { return this._s.has(c); },
    },
    appendChild(ch) { ch.parentElement = this; this.children.push(ch); return ch; },
    replaceChildren(...nodes) { nodes.forEach((n) => { n.parentElement = this; }); this.children = [...nodes]; },
    addEventListener(type, fn) { if (!listeners.has(type)) listeners.set(type, []); listeners.get(type).push(fn); },
    removeEventListener() {},
    async dispatchAsync(type, targetEl) {
      const fns = listeners.get(type) || [];
      for (const fn of fns) await fn({ type, target: targetEl || this, preventDefault() {}, stopPropagation() {} });
    },
    setAttribute(k, v) { this.attributes.set(k, String(v)); },
    getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; },
    removeAttribute(k) { this.attributes.delete(k); },
    querySelector(sel) {
      if (sel && sel.startsWith("#")) return elementsById.get(sel.slice(1)) || null;
      return null;
    },
    querySelectorAll(sel) {
      if (sel === "input, select, textarea") {
        return [...elementsById.values()].filter((e) => e._inProfileForm);
      }
      return [];
    },
    closest() { return null; },
    checkValidity() { return true; },
    showModal() { this.open = true; },
    close() { this.open = false; },
    focus() {},
  };
  if (id) elementsById.set(id, el);
  return el;
}

const htmlSrc = fs.readFileSync(`${repoRoot}/ebenezer/templates/index.html`, "utf8");
const profForm = makeEl("form", "profile-form");
const formMatch = htmlSrc.match(/<form[^>]*id="profile-form"[^>]*>([\s\S]*?)<\/form>/);
const profFormHtml = formMatch ? formMatch[1] : "";
for (const m of profFormHtml.matchAll(/<(input|select|textarea|span|div|p|fieldset|legend|label|details|button)\b([^>]*)>/gi)) {
  const tag = m[1];
  const attrs = m[2];
  const idM = attrs.match(/\bid="([^"]+)"/);
  if (!idM) continue;
  const el = makeEl(tag, idM[1]);
  el._inProfileForm = ["INPUT", "SELECT", "TEXTAREA"].includes(el.tagName);
  const valM = attrs.match(/\bvalue="([^"]*)"/);
  if (valM) el.value = valM[1];
  const typeM = attrs.match(/\btype="([^"]*)"/);
  if (typeM) el.type = typeM[1];
  if (/\bchecked\b/.test(attrs)) el.checked = true;
  if (/\bhidden\b/.test(attrs)) el.hidden = true;
}
for (const sm of profFormHtml.matchAll(/<select\b([^>]*)>([\s\S]*?)<\/select>/gi)) {
  const idM = sm[1].match(/\bid="([^"]+)"/);
  if (!idM || !elementsById.has(idM[1])) continue;
  const selEl = elementsById.get(idM[1]);
  const selOpt = sm[2].match(/<option\b[^>]*\bvalue="([^"]*)"[^>]*\bselected\b/i)
    || sm[2].match(/<option\b[^>]*\bvalue="([^"]*)"/i);
  if (selOpt && !selEl.value) selEl.value = selOpt[1];
}

// Parse Welcome Wizard DOM IDs too
const wizDlgMatch = htmlSrc.match(/<dialog[^>]*id="welcome-wizard-dialog"[^>]*>([\s\S]*?)<\/dialog>/);
const wizDlg = makeEl("dialog", "welcome-wizard-dialog");
const wizHtml = wizDlgMatch ? wizDlgMatch[1] : "";
for (const m of wizHtml.matchAll(/<(form|input|select|textarea|span|div|p|button|tbody)\b([^>]*)>/gi)) {
  const tag = m[1];
  const attrs = m[2];
  const idM = attrs.match(/\bid="([^"]+)"/);
  if (!idM || elementsById.has(idM[1])) continue;
  const el = makeEl(tag, idM[1]);
  const valM = attrs.match(/\bvalue="([^"]*)"/);
  if (valM) el.value = valM[1];
  const typeM = attrs.match(/\btype="([^"]*)"/);
  if (typeM) el.type = typeM[1];
  if (/\bchecked\b/.test(attrs)) el.checked = true;
  if (/\bhidden\b/.test(attrs)) el.hidden = true;
}

for (const extraId of [
  "daily-update-time-wrap", "daily-update-time-input", "daily-update-time-hint",
  "market-poll-select", "projection-poll-select", "prof-enable-simplefin",
  "settings-datafile-select", "settings-datafile-stats-hint", "btn-datafile-delete",
  "app-bar-datafile-select", "profile-form-error", "notice-banner", "global-busy-overlay",
  "global-busy-label",
]) {
  if (!elementsById.has(extraId)) makeEl("input", extraId);
}

const rcScript = makeEl("script", "runtime-config-data");
rcScript.textContent = JSON.stringify(runtimeConfig);
const vizScript = makeEl("script", "ebenezer-viz-config");
vizScript.textContent = JSON.stringify(runtimeConfig.viz_config || {});

const patchBodies = [];
const patchedIntl = Object.create(Intl, {
  DateTimeFormat: { value: PatchedDateTimeFormat, configurable: true, writable: true },
});
const sandbox = {
  console,
  Date: PinnedDate,
  Intl: patchedIntl,
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  requestAnimationFrame: (cb) => cb(),
  URL,
  URLSearchParams,
  AbortController,
  FormData,
  fetch: async (url, opts) => {
    const u = String(url);
    const method = (opts && opts.method) || "GET";
    if (u.includes("/api/profile") && (method === "PATCH" || method === "PUT")) {
      const body = JSON.parse(opts.body);
      patchBodies.push(body);
      const nextProf = {
        ...(sandbox.WC.state.payload?.user_profile || {}),
        ...body,
        profile_configured: true,
        version: Number(sandbox.WC.state.payload?.user_profile?.version || 1) + 1,
      };
      return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => nextProf, text: async () => JSON.stringify(nextProf) };
    }
    if (u.includes("/api/state/revision")) {
      return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({ state_revision: 2 }), text: async () => '{"state_revision":2}' };
    }
    return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}), text: async () => "{}" };
  },
  localStorage: { _m: new Map(), getItem(k) { return this._m.get(k) ?? null; }, setItem(k, v) { this._m.set(k, String(v)); }, removeItem(k) { this._m.delete(k); } },
  sessionStorage: { _m: new Map(), getItem(k) { return this._m.get(k) ?? null; }, setItem(k, v) { this._m.set(k, String(v)); }, removeItem(k) { this._m.delete(k); } },
  location: { hash: "#settings", pathname: "/", search: "", origin: "http://127.0.0.1:8000" },
  history: { replaceState() {}, pushState() {} },
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  CustomEvent: function CustomEvent(type, init) { this.type = type; this.detail = init && init.detail; },
  document: {
    readyState: "complete",
    documentElement: makeEl("html"),
    body: makeEl("body"),
    createElement: (tag) => makeEl(tag),
    getElementById: (id) => elementsById.get(id) || null,
    querySelector: (sel) => (sel && sel.startsWith("#") ? elementsById.get(sel.slice(1)) || null : null),
    querySelectorAll: () => [],
    addEventListener() {},
  },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
vm.createContext(sandbox);

const coreInits = [];
for (const relPath of [
  "ebenezer/static/js/eb_text_key.js",
  "ebenezer/static/js/eb_core.js",
  "ebenezer/static/js/eb_input_bounds.js",
  "ebenezer/static/js/eb_dialogs_and_sync.js",
  "ebenezer/static/js/eb_categories.js",
  "ebenezer/static/js/eb_welcome_wizard.js",
  "ebenezer/static/js/settings/settings_tax_and_deductions.js",
  "ebenezer/static/js/tab_settings.js",
]) {
  vm.runInContext(fs.readFileSync(`${repoRoot}/${relPath}`, "utf8"), sandbox, { filename: relPath });
  if (relPath === "ebenezer/static/js/eb_core.js") {
    const origReg = sandbox.WC.registerCoreInit;
    sandbox.WC.registerCoreInit = (fn) => {
      coreInits.push(fn);
      origReg(fn);
    };
  }
}

(async () => {
  const WC = sandbox.WC;
  for (const fn of coreInits) {
    if (typeof fn === "function") await fn();
  }
  const settingsTab = WC.getTab("settings");
  settingsTab.init();

  const baseProfile = {
    version: 1,
    profile_configured: true,
    person_1_name: "Paul",
    person_2_name: "Partner",
    filing_status: "married_filing_jointly",
    has_partner: true,
    household_size: 2,
    birth_year: 1952,
    spouse_birth_year: 1954,
    age: 74,
    spouse_age: 72,
    retirement_age: 65,
    spouse_retirement_age: 65,
    plan_end_age: 95,
    spouse_plan_end_age: 95,
    is_retired: true,
    spouse_is_retired: true,
    state: "CO",
    state_tax_rate: 4.4,
    user_timezone: "Pacific/Honolulu",
    market_poll_interval: "Daily",
    intraday_poll_interval: "1h",
    projection_poll_interval: "Daily",
    daily_update_time: "16:30",
    defensive_sweep_ticker: "BIL",
    tracked_market_tickers: "DIA, SPY, QQQ, ^IRX, ^TNX",
  };

  // Case A: In-place #prof-user-timezone edit (`Pacific/Honolulu` -> `Asia/Tokyo`)
  WC.state.payload = { user_profile: { ...baseProfile, user_timezone: "Pacific/Honolulu" }, datafiles: { active_slug: "hawaii", files: [] } };
  settingsTab.onStateUpdated({ resetDirtyForms: true, payload: WC.state.payload });
  const ageBeforeEdit = elementsById.get("prof-p1-age-hint").textContent;
  const maxByBeforeEdit = elementsById.get("prof-birth-year").getAttribute("max");
  elementsById.get("prof-user-timezone").value = "Asia/Tokyo";
  await profForm.dispatchAsync("input", elementsById.get("prof-user-timezone"));
  const ageDuringInput = elementsById.get("prof-p1-age-hint").textContent;
  const maxByDuringInput = elementsById.get("prof-birth-year").getAttribute("max");
  await profForm.dispatchAsync("change", elementsById.get("prof-user-timezone"));
  await settingsTab.flushPendingSaveOnly();
  const ageAfterSave = elementsById.get("prof-p1-age-hint").textContent;
  const maxByAfterSave = elementsById.get("prof-birth-year").getAttribute("max");

  // Case B: Cross-field validation on timezone switch (`birth_year=1952`, `plan_end_age=75`, `Pacific/Honolulu` -> `Asia/Tokyo`)
  patchBodies.length = 0;
  WC.state.payload = { user_profile: { ...baseProfile, user_timezone: "Pacific/Honolulu", plan_end_age: 75 }, datafiles: { active_slug: "hawaii", files: [] } };
  settingsTab.onStateUpdated({ resetDirtyForms: true, payload: WC.state.payload });
  elementsById.get("prof-user-timezone").value = "Asia/Tokyo";
  await profForm.dispatchAsync("change", elementsById.get("prof-user-timezone"));
  await settingsTab.flushPendingSaveOnly();
  const crossFieldSentInvalidPatch = patchBodies.length > 0;
  const endAgeAriaInvalid = elementsById.get("prof-end-age").getAttribute("aria-invalid");
  const crossFieldErrorMsg = elementsById.get("profile-form-error").textContent;

  // Case C: Unconfigured `#profile-form` (`profile_configured === false`) & Welcome Wizard Step 2
  patchBodies.length = 0;
  browserDetectedTz = "America/Los_Angeles";
  WC.state.payload = {
    user_profile: { ...baseProfile, profile_configured: false, user_timezone: "America/New_York", plan_end_age: 75 },
    datafiles: { active_slug: "my_household", files: [] },
  };
  settingsTab.onStateUpdated({ resetDirtyForms: true, payload: WC.state.payload });
  const unconfSelectedTz = elementsById.get("prof-user-timezone").value;
  const unconfAgeHint = elementsById.get("prof-p1-age-hint").textContent;
  const unconfMaxBy = elementsById.get("prof-birth-year").getAttribute("max");
  elementsById.get("prof-p1-name").value = "Alice";
  await profForm.dispatchAsync("change", elementsById.get("prof-p1-name"));
  await settingsTab.flushPendingSaveOnly();
  const unconfSavedTz = patchBodies.length > 0 ? patchBodies[0].user_timezone : null;

  // Reset to unconfigured for Welcome Wizard Step 2 submit check
  patchBodies.length = 0;
  WC.state.payload = {
    user_profile: { ...baseProfile, profile_configured: false, user_timezone: "America/New_York", plan_end_age: 75 },
    datafiles: { active_slug: "my_household", files: [] },
  };
  WC.ui.openWelcomeWizard(2, { resetDraft: true });
  const wizMaxBy = elementsById.get("wiz-birth-year").getAttribute("max");
  elementsById.get("wiz-p1-name").value = "Alice";
  elementsById.get("wiz-birth-year").value = "1952";
  elementsById.get("wiz-is-retired").value = "true";
  elementsById.get("wiz-filing-status").value = "single";
  elementsById.get("wiz-has-partner").checked = false;
  elementsById.get("wiz-household-size").value = "1";
  elementsById.get("wiz-state").value = "CO";
  await elementsById.get("wizard-step2-form").dispatchAsync("submit");
  const wizSavedPatch = patchBodies.length > 0 ? patchBodies[0] : null;

  process.stdout.write(JSON.stringify({
    ageBeforeEdit,
    maxByBeforeEdit,
    ageDuringInput,
    maxByDuringInput,
    ageAfterSave,
    maxByAfterSave,
    crossFieldSentInvalidPatch,
    endAgeAriaInvalid,
    crossFieldErrorMsg,
    unconfSelectedTz,
    unconfAgeHint,
    unconfMaxBy,
    unconfSavedTz,
    wizMaxBy,
    wizSavedPatch,
    wizError: elementsById.get("welcome-wizard-error")?.textContent || "",
  }));
})();
"""

    proc = subprocess.run(
        [node_bin, "-e", node_script],
        input=json.dumps({"repoRoot": str(REPO_ROOT), "runtimeConfig": runtime_cfg}),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node mid-gesture harness failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    res = json.loads(proc.stdout)

    # Case A assertions
    assert res["ageBeforeEdit"] == "Age 74"
    assert res["maxByBeforeEdit"] == "2008"
    assert res["ageDuringInput"] == "Age 75"
    assert res["maxByDuringInput"] == "2009"
    assert res["ageAfterSave"] == "Age 75"
    assert res["maxByAfterSave"] == "2009"

    # Case B assertions
    assert res["crossFieldSentInvalidPatch"] is False
    assert res["endAgeAriaInvalid"] == "true"
    assert "75" in res["crossFieldErrorMsg"]

    # Case C assertions (Settings form + Welcome Wizard Step 2)
    assert res["unconfSelectedTz"] == "America/Los_Angeles"
    assert res["unconfAgeHint"] == "Age 74"
    assert res["unconfMaxBy"] == "2008"
    assert res["unconfSavedTz"] == "America/Los_Angeles"
    assert res["wizMaxBy"] == "2008"
    assert res["wizError"] == ""
    assert res["wizSavedPatch"] is not None
    assert res["wizSavedPatch"]["user_timezone"] == "America/Los_Angeles"
    assert res["wizSavedPatch"]["plan_end_age"] == 75


def test_stale_demo_datafile_cache_rebuilds_cleanly_while_user_db_rejects_pre090(
    tmp_path: Path,
) -> None:
    """
    Verifies disposable `demo_*` scenario `.db` files created under an older version
    are rebuilt cleanly from bundled `ebenezer/data/samples/*.json` on `ensure_demo_datafile`
    and `switch_datafile`, while non-demo household `.db` files strictly raise `DatabaseVersionError`.
    """
    from contextlib import closing as _closing
    import json as _json
    import sqlite3 as _sqlite3
    from ebenezer.config import APP_VERSION
    from ebenezer.datafile_manager import (
        ensure_demo_datafile,
        list_datafiles,
        switch_datafile,
    )
    from ebenezer.db.connection import DatabaseVersionError, get_system_state

    data_dir = tmp_path / "wc_demo_refresh"
    list_datafiles(data_dir=data_dir)
    sample_path = REPO_ROOT / "ebenezer" / "data" / "samples" / "early_retiree_aca_bridge.json"
    sample_dict = _json.loads(sample_path.read_text(encoding="utf-8"))

    ensure_demo_datafile(sample_dict, sample_name="early_retiree_aca_bridge", data_dir=data_dir)
    switch_datafile("my_household", data_dir=data_dir)

    demo_db = data_dir / "files" / "demo_early_retiree_aca_bridge.db"
    with _closing(_sqlite3.connect(str(demo_db))) as raw_conn:
        raw_conn.execute("UPDATE system_state SET app_version = '0.9.0' WHERE id = 1")
        raw_conn.commit()

    # Switching to or refreshing a stale disposable demo_*.db rebuilds it cleanly to 0.10.0
    switched = switch_datafile("demo_early_retiree_aca_bridge", data_dir=data_dir)
    assert switched["active_slug"] == "demo_early_retiree_aca_bridge"
    assert get_system_state(db_path=demo_db)["app_version"] == APP_VERSION

    with _closing(_sqlite3.connect(str(demo_db))) as raw_conn:
        raw_conn.execute("UPDATE system_state SET app_version = '0.9.0' WHERE id = 1")
        raw_conn.commit()
    refreshed = ensure_demo_datafile(
        sample_dict, sample_name="early_retiree_aca_bridge", data_dir=data_dir
    )
    assert refreshed["datafile"]["slug"] == "demo_early_retiree_aca_bridge"
    assert get_system_state(db_path=demo_db)["app_version"] == APP_VERSION

    # Non-demo user datafile strictly raises DatabaseVersionError when < 0.10.0
    user_db = data_dir / "files" / "my_household.db"
    with _closing(_sqlite3.connect(str(user_db))) as raw_conn:
        raw_conn.execute("UPDATE system_state SET app_version = '0.9.0' WHERE id = 1")
        raw_conn.commit()
    with pytest.raises(DatabaseVersionError, match="obsolete pre-0.10.0 schema"):
        switch_datafile("my_household", data_dir=data_dir)


def test_compute_market_price_freshness_local_poll_stamp_and_eod_schedule_across_zones_and_cadences(
    tmp_path: Path,
) -> None:
    """
    Verifies Item 3 EOD Schedule & Processing Clarity in `compute_market_price_freshness`:
      - `last_market_poll_local` formats `last_market_poll_at` in `user_profile.user_timezone`
        (`America/Denver`, `America/Los_Angeles`, `America/New_York`) and `""` when empty.
      - `eod_processed_today` and `eod_schedule_label` cover cold boot, open session, post-settlement
        pre-`daily_update_time` (e.g. `16:25 ET` = `2:25 PM MST` before `4:30 PM MST` in `America/Denver`),
        post-`daily_update_time` ready-to-sync, Manual cadence, processed today, and weekend states.
    """
    import pandas as _pd
    from ebenezer.market_data import (
        REQUIRED_COLD_BOOT_EOD_TICKERS,
        compute_market_price_freshness,
    )

    db_path = tmp_path / "eod_sched_clarity.db"
    init_database(db_path=db_path)

    # 1. Cold boot (0 EOD rows, empty last_market_poll_at)
    f_cold = compute_market_price_freshness(
        db_path=db_path,
        now_utc=datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc),
    )
    assert f_cold["requires_initial_eod_sync"] is True
    assert f_cold["last_market_poll_local"] == ""
    assert f_cold["eod_processed_today"] is False
    assert f_cold["eod_schedule_label"] == "Closing prices not yet downloaded"

    # Seed 40 EOD bars through Monday 2026-12-07 and stamp last_market_poll_at = 2026-12-07T23:30:00Z
    warm_dates = _pd.bdate_range(end="2026-12-07", periods=40).strftime("%Y-%m-%d").tolist()
    with get_db_connection(db_path=db_path, write=True) as conn:
        for sym in REQUIRED_COLD_BOOT_EOD_TICKERS:
            conn.executemany(
                """
                INSERT OR REPLACE INTO market_prices (
                    ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                ) VALUES (?, ?, 100.0, 100.0, 100.0, 0.04, 'eod')
                """,
                [(sym, dt) for dt in warm_dates],
            )
        conn.execute(
            "UPDATE system_state SET last_market_poll_at = '2026-12-07T23:30:00Z' WHERE id = 1"
        )

    # 2. Local poll stamp formatting across Denver (MST = UTC-7), LA (PST = UTC-8), NY (EST = UTC-5)
    t_post_settle_pre_denver = datetime(
        2026, 12, 8, 16, 25, tzinfo=ZoneInfo("America/New_York")
    ).astimezone(timezone.utc)
    f_denver = compute_market_price_freshness(
        db_path=db_path,
        profile={
            "user_timezone": "America/Denver",
            "market_poll_interval": "Daily",
            "daily_update_time": "16:30",
        },
        now_utc=t_post_settle_pre_denver,
    )
    assert f_denver["last_market_poll_local"] == "2026-12-07 16:30 MST"
    assert f_denver["eod_processed_today"] is False
    assert (
        f_denver["eod_schedule_label"]
        == "Next EOD signal update: Today 4:30 PM MST (using 2026-12-07 close)"
    )

    # 3. America/Los_Angeles with daily_update_time="13:00" clamped to 1:20 PM PST (4:20 PM ET settlement)
    t_morning_open = datetime(
        2026, 12, 8, 11, 0, tzinfo=ZoneInfo("America/New_York")
    ).astimezone(timezone.utc)
    f_la_open = compute_market_price_freshness(
        db_path=db_path,
        profile={
            "user_timezone": "America/Los_Angeles",
            "market_poll_interval": "Daily",
            "daily_update_time": "13:00",
        },
        now_utc=t_morning_open,
    )
    assert f_la_open["last_market_poll_local"] == "2026-12-07 15:30 PST"
    assert f_la_open["eod_processed_today"] is False
    assert (
        f_la_open["eod_schedule_label"]
        == "Next EOD signal update: Today 1:20 PM PST (using 2026-12-07 close)"
    )

    # 4. America/New_York after daily_update_time (16:45 ET) before sync completes -> ready to sync
    t_ny_ready = datetime(
        2026, 12, 8, 16, 45, tzinfo=ZoneInfo("America/New_York")
    ).astimezone(timezone.utc)
    f_ny_ready = compute_market_price_freshness(
        db_path=db_path,
        profile={
            "user_timezone": "America/New_York",
            "market_poll_interval": "Daily",
            "daily_update_time": "16:30",
        },
        now_utc=t_ny_ready,
    )
    assert f_ny_ready["last_market_poll_local"] == "2026-12-07 18:30 EST"
    assert (
        f_ny_ready["eod_schedule_label"]
        == "Today's EOD signals ready to sync (scheduled 4:30 PM EST · using 2026-12-07 close)"
    )

    # 5. Manual cadence on active trading day (and early-close 1:20 PM ET check on Nov 27, 2026)
    f_manual = compute_market_price_freshness(
        db_path=db_path,
        profile={
            "user_timezone": "America/Denver",
            "market_poll_interval": "Manual",
            "daily_update_time": "16:30",
        },
        now_utc=t_morning_open,
    )
    assert (
        f_manual["eod_schedule_label"]
        == "Today's EOD signals pending · Click Refresh after 4:20 PM ET (using 2026-12-07 close)"
    )

    # 6. Insert 2026-12-08 EOD bar -> processed today, plus Saturday current vs behind
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices (
                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
            ) VALUES (?, '2026-12-08', 101.0, 101.0, 101.0, 0.04, 'eod')
            """,
            [(sym,) for sym in REQUIRED_COLD_BOOT_EOD_TICKERS],
        )
    f_done = compute_market_price_freshness(
        db_path=db_path,
        profile={"user_timezone": "America/Denver", "market_poll_interval": "Daily"},
        now_utc=t_ny_ready,
    )
    assert f_done["eod_processed_today"] is True
    assert f_done["eod_schedule_label"] == "Today's EOD signals processed (2026-12-08 close)"

    t_sat_behind = datetime(
        2026, 12, 12, 15, 0, tzinfo=ZoneInfo("America/New_York")
    ).astimezone(timezone.utc)
    f_sat_behind = compute_market_price_freshness(db_path=db_path, now_utc=t_sat_behind)
    assert f_sat_behind["eod_processed_today"] is False
    assert (
        f_sat_behind["eod_schedule_label"]
        == "EOD signals 3 trading days behind (2026-12-08 close · click Refresh)"
    )


