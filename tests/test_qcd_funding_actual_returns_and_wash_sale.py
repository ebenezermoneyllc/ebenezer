"""
Phase 3 (`v0.4.0`) Verification Suite:
1. SemVer `0.3.0 -> 0.4.0` SQLite migration (`capex_items.funding_source` & `owner`), `.bak.0.3.0`
   snapshot creation, `0.3.0` `ebenezer_backup_v1` backward compatibility, and strict CRUD validation.
2. Statutory IRC §408(d)(8) Qualified Charitable Distributions (`QCD`, `$111,000` per person in 2026
   real dollars at age `70+`): dollar-for-dollar personal RMD offset, `$0` Form 1040 AGI / `$0` IRC §86
   Social Security provisional income / `$0` ACA §36B MAGI / `$0` Medicare IRMAA 2-year lookback MAGI,
   `< 70` and `> $111,000` fallback into living `target_spend`, active/retired workplace `401(k)`
   (`is_employer_plan == 1`) exclusion, Year-0 YTD `QCD` cap non-double-counting, Bellman 3D/4D DP +
   Monte Carlo + `verify_trajectory_invariants` conservation, and nominal `(1 + π)^t` scaling.
3. Unified Per-Owner YTD Tax-Action Progress Tracker (`ytd_tax_action_tracker`) across Stages 1–5:
   hidden when all current-year targets & YTD amounts are `$0`; visible across Stages 1–5 for personal
   RMDs, Beneficiary IRAs, `QCDs` (with age-`70½` birthday-year reminder and ineligible `401(k)` /
   under-age warnings), single-counted paired `Traditional -> Roth` conversions, and Rule 72(t) SEPP.
4. Item 13A — Actual Personal Returns (`calculate_xirr`, `calculate_twr_metrics`,
   `compute_actual_portfolio_returns`): irregular cash-flow math oracles, `< 1Y` / `YTD` unannualized
   period return parity, closed `401(k) -> Rollover IRA` rollover continuity (`$0` external flow on
   paired intra-scope rollovers), and cash-flow-matched `SPY` & `Classic 60/40` accounting identity.
5. Item 13B — Forward-Looking 30-Day Cross-Account Wash-Sale Overlap (`compute_wash_sale_exposure`):
   Case 1 (pending `SELL`/trim on unrealized `Taxable` loss with recent `DRIP` / sheltered holding /
   partial trim), Case 2 (pending `BUY` within 30 days of a realized `Taxable` loss sale), Case 3
   (always-on holding overlap + `active_cooling_off_windows` with `0` remaining shares), and strict
   non-prescriptive, jargon-free copy checks.
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import re
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ebenezer import __version__
from ebenezer.capex_engine import build_lumpy_capex_schedule, calculate_normalized_run_rate
from ebenezer.config import (
    APP_VERSION,
    CANONICAL_SEED_CATEGORY_MAP,
    LIMIT_QCD_PER_PERSON_2026,
    QCD_ELIGIBLE_AGE,
    parse_semver,
)
from ebenezer.database import (
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_capex_item,
    create_transaction,
    export_backup_dict,
    import_backup_dict,
    init_database,
    update_account,
    update_capex_item,
    update_user_profile,
)
from ebenezer.finance.core import calculate_twr_metrics, calculate_xirr
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
from ebenezer.finance.beneficiary_sepp_engine import (
    advance_owner_sepp_schedules,
    compute_personal_qcd_and_rmd_step,
)
from ebenezer.finance.decumulation_step import (
    execute_annual_decumulation_step_once,
)
from ebenezer.finance.naive_decumulation import simulate_naive_bridge_withdrawal
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.dp_stage1_tensor import solve_backward_induction
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry
from ebenezer.finance.portfolio_engine import (
    compute_actual_portfolio_returns,
    compute_wash_sale_exposure,
)
from ebenezer.finance.stochastic_tax_engine import (
    AccountAllocation,
    simulate_single_path_decumulation,
)
from ebenezer.finance.tax_engine import (
    build_owner_sepp_schedule,
    get_rmd_factor,
)
from ebenezer.finance.working_accumulation_step import execute_pre_retirement_working_step
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded


FORBIDDEN_UI_JARGON_RE = re.compile(
    r"\b(telemetry|lumpy|statutory|decumulation|waterfall|capex|regime|arbitrage)\b",
    re.IGNORECASE,
)
PRESCRIPTIVE_ADVICE_RE = re.compile(
    r"\b(sell\s+\d+|do\s+not\s+buy|turn\s+off\s+drip|you\s+should\s+(?:sell|buy|convert))\b",
    re.IGNORECASE,
)


# =============================================================================
# 1. SemVer 0.3.0 -> 0.4.0 Migration, Backup Compatibility & CapEx Validation
# =============================================================================


def test_semver_0_4_0_schema_migration_backup_compat_and_capex_validation(tmp_path: Path):
    assert parse_semver(__version__) >= (0, 10, 0)
    assert APP_VERSION == __version__
    assert CANONICAL_SEED_CATEGORY_MAP["qcd"][1] == "retirement_distribution"

    from ebenezer.database import DatabaseVersionError, get_db_connection
    from ebenezer.finance.date_utils import eastern_today

    cur_year = eastern_today().year
    legacy_db = tmp_path / "legacy_0_3_0.db"
    init_database(db_path=legacy_db)

    # Pre-0.10.0 SQLite files raise DatabaseVersionError cleanly under 0.10.0 baseline
    with closing(sqlite3.connect(str(legacy_db))) as conn:
        conn.execute("UPDATE system_state SET app_version = '0.9.0' WHERE id = 1")
        conn.commit()
    with pytest.raises(DatabaseVersionError, match="obsolete pre-0.10.0 schema"):
        init_database(db_path=legacy_db)

    clean_080_db = tmp_path / "clean_0_8_0.db"
    init_database(db_path=clean_080_db)
    with get_db_connection(db_path=clean_080_db, write=True) as wconn:
        wconn.executemany(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
            "VALUES (?, ?, ?, ?, ?, 0.0361, 'archive_spot')",
            [
                ("VEA", "2026-03-24", 64.0263, 64.0263, 64.0263),
                ("VEA", "2026-04-14", 68.8656, 68.8656, 68.8656),
            ],
        )
    ensure_market_data_seeded(db_path=clean_080_db, extra_tickers=["VEA"])
    with closing(sqlite3.connect(str(clean_080_db))) as check_c2:
        vea_eod_cnt, vea_apr10 = check_c2.execute(
            """
            SELECT SUM(CASE WHEN source = 'eod' THEN 1 ELSE 0 END),
                   MAX(CASE WHEN price_date = '2026-04-10' THEN close_price ELSE NULL END)
            FROM market_prices WHERE ticker = 'VEA'
            """
        ).fetchone()
    assert int(vea_eod_cnt) > 4000
    assert vea_apr10 is not None and 50.0 < float(vea_apr10) < 100.0

    exported = export_backup_dict(db_path=clean_080_db)
    assert exported["app_version"] == APP_VERSION

    # Importing a 0.3.0 backup JSON missing funding_source and owner defaults cleanly
    v030_backup = {
        "schema": "ebenezer_backup_v1",
        "app_version": "0.3.0",
        "tables": {
            "accounts": [
                {"id": 1, "name": "Checking", "account_type": "checking", "owner": "person_1"}
            ],
            "transactions": [],
            "capex_items": [
                {
                    "id": 1,
                    "name": "Legacy Car",
                    "origin_type": "planned_future",
                    "cost": -30000.0,
                    "start_year": cur_year + 1,
                    "recurrence_years": 10,
                }
            ],
        },
    }
    restored_db = tmp_path / "restored_v030.db"
    init_database(db_path=restored_db)
    import_backup_dict(v030_backup, db_path=restored_db)
    restored_capex = export_backup_dict(db_path=restored_db)["tables"]["capex_items"]
    assert restored_capex[0]["funding_source"] == "standard"
    assert restored_capex[0]["owner"] == "person_1"

    # Create & update a QCD item via database CRUD and reject invalid values
    qcd_item = create_capex_item(
        name="Annual Food Bank Gift",
        origin_type="planned_future",
        cost=-15000.0,
        start_year=cur_year,
        recurrence_years=1,
        funding_source="qcd",
        owner="person_2",
        db_path=restored_db,
    )
    assert qcd_item["funding_source"] == "qcd"
    assert qcd_item["owner"] == "person_2"

    updated_qcd = update_capex_item(
        qcd_item["id"],
        {"owner": "person_1", "expected_version": qcd_item["version"]},
        db_path=restored_db,
    )
    assert updated_qcd["owner"] == "person_1"

    with pytest.raises(ValueError, match="funding_source"):
        create_capex_item(
            name="Bad Source",
            origin_type="planned_future",
            cost=-5000.0,
            start_year=cur_year,
            funding_source="daf_magic",
            db_path=restored_db,
        )
    with pytest.raises(ValueError, match="owner"):
        create_capex_item(
            name="Joint QCD Invalid",
            origin_type="planned_future",
            cost=-5000.0,
            start_year=cur_year,
            funding_source="qcd",
            owner="joint",
            db_path=restored_db,
        )

    # Verify FastAPI POST/PATCH /api/capex routes enforce Literal validation (HTTP 422 on invalid)
    with TestClient(app) as client:
        r_ok = client.post(
            "/api/capex",
            json={
                "name": "API Planned QCD",
                "origin_type": "planned_future",
                "funding_source": "qcd",
                "owner": "person_2",
                "cost": -12000.0,
                "start_year": cur_year + 1,
                "recurrence_years": 1,
            },
        )
        assert r_ok.status_code == 200
        created_api = r_ok.json()
        assert created_api["funding_source"] == "qcd"
        assert created_api["owner"] == "person_2"

        r_bad = client.post(
            "/api/capex",
            json={
                "name": "Invalid Joint QCD",
                "origin_type": "planned_future",
                "funding_source": "qcd",
                "owner": "joint",
                "cost": -5000.0,
                "start_year": cur_year + 1,
            },
        )
        assert r_bad.status_code == 422


# =============================================================================
# 2. Statutory IRC §408(d)(8) QCD Math, Fallbacks, 401(k) Exclusion & DP/Cones
# =============================================================================


def test_qcd_statutory_rmd_offset_zero_magi_caps_fallbacks_and_employer_exclusion(tmp_path: Path):
    cur_year = eastern_today().year
    assert LIMIT_QCD_PER_PERSON_2026 == pytest.approx(111_000.0)

    # CapEx schedule partitioning: QCD items stay out of amortized_capex_annual & capex_outflow
    # while applying ongoing_annual_spend_delta (e.g. -$4,000/yr checkbook giving replaced by QCD)
    items = [
        {
            "id": 1,
            "name": "Charity QCD",
            "origin_type": "planned_future",
            "funding_source": "qcd",
            "owner": "person_1",
            "cost": -25000.0,
            "start_year": cur_year,
            "recurrence_years": 1,
            "ongoing_annual_spend_delta": -4000.0,
            "is_retired": 0,
        },
        {
            "id": 2,
            "name": "Roof",
            "origin_type": "planned_future",
            "funding_source": "standard",
            "owner": "person_1",
            "cost": -20000.0,
            "start_year": cur_year + 2,
            "recurrence_years": 20,
            "ongoing_annual_spend_delta": 0.0,
            "is_retired": 0,
        },
    ]
    rr = calculate_normalized_run_rate(50_000.0, 35_000.0, 15_000.0, items, current_year=cur_year)
    assert rr["amortized_capex_annual"] == pytest.approx(1000.0)
    assert rr["active_ongoing_spend_delta"] == pytest.approx(-4000.0)

    sched_list = build_lumpy_capex_schedule(items, start_year=cur_year, horizon_years=3, current_age=75)
    assert sched_list[0]["capex_outflow"] == 0.0
    assert sched_list[0]["qcd_outflow"] == pytest.approx(25000.0)
    assert sched_list[0]["qcd_outflow_p1"] == pytest.approx(25000.0)
    assert sched_list[0]["ongoing_spend_delta"] == pytest.approx(-4000.0)

    # Direct single-step oracle at age 75: $30,000 QCD offsets $40,650.41 RMD ($1M / 24.6) -> $10,650.41 taxable RMD
    prof_75 = TaxPlanningProfile(
        filing_status="single",
        state="PA",
        birth_year=cur_year - 75,
        household_size=1,
        inflation_rate=0.0,
    )
    state_75 = AccountState(
        trad_primary_bal=1_000_000.0,
        trad_younger_bal=0.0,
        roth_bal=100_000.0,
        taxable_bal=300_000.0,
        taxable_basis=300_000.0,
    )
    raw_rmd_75 = 1_000_000.0 / get_rmd_factor(75)
    _, step_no_qcd = execute_annual_decumulation_step_once(
        state=state_75,
        year_inputs=YearCashFlowInputs(
            year=cur_year,
            age=75,
            target_spend=60_000.0,
            ss_income=30_000.0,
            lookback_magi=80_000.0,
        ),
        profile=prof_75,
    )
    _, step_with_qcd = execute_annual_decumulation_step_once(
        state=state_75,
        year_inputs=YearCashFlowInputs(
            year=cur_year,
            age=75,
            target_spend=60_000.0,
            ss_income=30_000.0,
            lookback_magi=80_000.0,
            planned_qcd_primary=30_000.0,
        ),
        profile=prof_75,
    )
    assert step_no_qcd.forced_rmd == pytest.approx(raw_rmd_75, abs=0.05)
    assert step_with_qcd.qcd_distribution == pytest.approx(30_000.0, abs=0.01)
    assert step_with_qcd.forced_rmd == pytest.approx(raw_rmd_75 - 30_000.0, abs=0.05)
    # MAGI is lower by the $30,000 excluded RMD PLUS any reduced §86 Social Security taxation!
    assert step_with_qcd.magi <= step_no_qcd.magi - 30_000.0 + 0.05
    assert step_with_qcd.fed_tax < step_no_qcd.fed_tax
    # Total spending includes both $60,000 living spend AND $30,000 charitable QCD
    assert step_with_qcd.actual_spend == pytest.approx(90_000.0, abs=0.05)

    # Under-70 fallback: scheduled QCD at age 68 executes $0 QCD and rolls $20,000 into living target_spend
    prof_68 = TaxPlanningProfile(
        filing_status="single",
        state="PA",
        birth_year=cur_year - 68,
        household_size=1,
        inflation_rate=0.0,
    )
    _, step_68 = execute_annual_decumulation_step_once(
        state=AccountState(
            trad_primary_bal=500_000.0,
            trad_younger_bal=0.0,
            roth_bal=100_000.0,
            taxable_bal=200_000.0,
            taxable_basis=200_000.0,
        ),
        year_inputs=YearCashFlowInputs(
            year=cur_year,
            age=68,
            target_spend=50_000.0,
            lookback_magi=50_000.0,
            planned_qcd_primary=20_000.0,
        ),
        profile=prof_68,
    )
    assert step_68.qcd_distribution == 0.0
    assert step_68.target_spend == pytest.approx(70_000.0, abs=0.05)
    assert step_68.actual_spend == pytest.approx(70_000.0, abs=0.05)

    # Above-$111,000 cap fallback: $130,000 scheduled at age 75 executes $111,000 QCD + $19,000 living spend
    _, step_cap = execute_annual_decumulation_step_once(
        state=state_75,
        year_inputs=YearCashFlowInputs(
            year=cur_year,
            age=75,
            target_spend=60_000.0,
            ss_income=30_000.0,
            lookback_magi=80_000.0,
            planned_qcd_primary=130_000.0,
        ),
        profile=prof_75,
    )
    assert step_cap.qcd_distribution == pytest.approx(LIMIT_QCD_PER_PERSON_2026, abs=0.01)
    assert step_cap.forced_rmd == 0.0
    assert step_cap.actual_spend == pytest.approx(60_000.0 + 130_000.0, abs=0.05)

    # Retired 401(k) (`is_employer_plan == 1`) exclusion: even when retired, a 401(k) cannot make direct QCDs!
    _, step_401k_only = execute_annual_decumulation_step_once(
        state=AccountState(
            trad_primary_bal=800_000.0,
            trad_younger_bal=0.0,
            roth_bal=100_000.0,
            taxable_bal=300_000.0,
            taxable_basis=300_000.0,
        ),
        year_inputs=YearCashFlowInputs(
            year=cur_year,
            age=75,
            target_spend=60_000.0,
            ss_income=30_000.0,
            lookback_magi=80_000.0,
            planned_qcd_primary=25_000.0,
        ),
        profile=TaxPlanningProfile(
            filing_status="single",
            state="PA",
            birth_year=cur_year - 75,
            household_size=1,
            inflation_rate=0.0,
            primary_qcd_ineligible_share=1.0,
        ),
    )
    assert step_401k_only.qcd_distribution == 0.0
    assert step_401k_only.forced_rmd > 0.0
    assert step_401k_only.actual_spend == pytest.approx(85_000.0, abs=0.05)

    # Full end-to-end DB -> Bellman DP -> Monte Carlo -> Verifier conservation & nominal scaling
    db_file = tmp_path / "qcd_full_sim.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)
    update_user_profile(
        {
            "person_1_name": "Arthur",
            "birth_year": cur_year - 75,
            "is_retired": True,
            "retirement_age": 65,
            "plan_end_age": 85,
            "has_partner": True,
            "person_2_name": "Helen",
            "spouse_birth_year": cur_year - 72,
            "spouse_is_retired": True,
            "spouse_retirement_age": 65,
            "spouse_plan_end_age": 85,
            "filing_status": "married_filing_jointly",
            "household_size": 2,
            "state": "CO",
            "mc_runs": 50,
            "inflation_rate": 0.03,
        },
        db_path=db_file,
    )
    ira_p1 = create_account("Arthur IRA", "traditional", owner="person_1", db_path=db_file)
    ira_p2 = create_account("Helen IRA", "traditional", owner="person_2", db_path=db_file)
    tax_ac = create_account("Joint Brokerage", "taxable", owner="joint", db_path=db_file)
    for aid, amt in ((ira_p1["id"], 900_000.0), (ira_p2["id"], 500_000.0), (tax_ac["id"], 350_000.0)):
        create_transaction(
            aid,
            f"{cur_year - 1}-11-15",
            "Opening Balance",
            amt,
            tx_type="opening_cash",
            category="opening",
            db_path=db_file,
        )
    # Record $8,000 YTD QCD on Arthur's IRA so Year-0 remaining QCD cap & RMD base are tested
    create_transaction(
        ira_p1["id"],
        f"{cur_year}-01-10",
        "Direct Charity QCD",
        -8_000.0,
        tx_type="cash_out",
        category="qcd",
        db_path=db_file,
    )
    capex_qcd = create_capex_item(
        name="Annual Foundation QCD",
        origin_type="planned_future",
        funding_source="qcd",
        owner="person_1",
        cost=-20_000.0,
        start_year=cur_year,
        recurrence_years=1,
        db_path=db_file,
    )
    buckets = compute_portfolio_buckets(db_path=db_file)
    assert buckets["prior_year_end_person_1_trad_bal"] == pytest.approx(900_000.0, abs=1.0)
    assert buckets["person_1_ira_qcd_eligible_bal"] == pytest.approx(892_000.0, abs=1.0)

    cf = compute_register_cash_flow_telemetry(
        db_path=db_file,
        buckets=buckets,
        capex_items=[capex_qcd],
    )
    assert cf["person_1_qcd_ytd"] == pytest.approx(8_000.0, abs=0.01)

    sched = build_lumpy_capex_schedule([capex_qcd], start_year=cur_year, horizon_years=12, current_age=75)
    prof_now = export_backup_dict(db_path=db_file)["tables"]["user_profile"][0]
    prof_now["age"] = 75
    prof_now["spouse_age"] = 72
    dec_res = simulate_retirement_decumulation(
        profile=prof_now,
        buckets=buckets,
        base_annual_spend=75_000.0,
        capex_schedule=sched,
        real_return=0.045,
        volatility=0.11,
        enable_roth_conversions=True,
        mc_runs=50,
        db_path=db_file,
        cash_flow=cf,
    )
    traj_real = dec_res["trajectory"]
    traj_nom = dec_res["nominal_trajectory"]
    # Year 0 remaining planned QCD = $20,000 - $8,000 already distributed YTD = $12,000
    assert traj_real[0]["qcd_distribution"] == pytest.approx(12_000.0, abs=1.0)
    # Year 1 full planned QCD = $20,000 real, scaled by (1 + 0.03)^1 in nominal trajectory
    assert traj_real[1]["qcd_distribution"] == pytest.approx(20_000.0, abs=1.0)
    assert traj_nom[1]["qcd_distribution"] == pytest.approx(20_000.0 * 1.03, abs=2.0)


# =============================================================================
# 3. Unified Per-Owner YTD Tracker Visibility & Attribution Across Stages 1–5
# =============================================================================


def test_ytd_tax_action_tracker_stages_1_to_5_visibility_and_warnings(tmp_path: Path):
    cur_year = eastern_today().year
    db_file = tmp_path / "ytd_tracker.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)

    # Stage 1 accumulator with $0 tax actions -> visible == False
    update_user_profile(
        {
            "person_1_name": "Maya",
            "birth_year": cur_year - 35,
            "is_retired": False,
            "retirement_age": 60,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "mc_runs": 50,
        },
        db_path=db_file,
    )
    chk = create_account("Checking", "checking", owner="person_1", db_path=db_file)
    create_transaction(chk["id"], f"{cur_year}-01-05", "Opening", 25_000.0, tx_type="opening_cash", category="opening", db_path=db_file)
    buckets_s1 = compute_portfolio_buckets(db_path=db_file)
    cf_s1 = compute_register_cash_flow_telemetry(db_path=db_file, buckets=buckets_s1)
    lc_s1_empty = compute_lifecycle_telemetry(
        profile={**export_backup_dict(db_path=db_file)["tables"]["user_profile"][0], "age": 35},
        buckets=buckets_s1,
        cash_flow=cf_s1,
        db_path=db_file,
    )
    assert lc_s1_empty["stage_detection"]["active_stage"] == 1
    assert lc_s1_empty["ytd_tax_action_tracker"]["visible"] is False
    assert lc_s1_empty["ytd_tax_action_tracker"]["items"] == []

    # Add an Inherited 10-Yr Traditional IRA + paired Roth conversion in Stage 1 -> visible == True in Stage 1!
    inh = create_account(
        "Inherited Mom IRA",
        "traditional",
        owner="person_1",
        is_inherited=True,
        inherited_rule="ten_year_annual_rmd",
        inherited_death_year=cur_year - 2,
        inherited_final_year=cur_year + 8,
        db_path=db_file,
    )
    trad_s1 = create_account("Maya Rollover IRA", "traditional", owner="person_1", db_path=db_file)
    roth_s1 = create_account("Maya Roth IRA", "roth", owner="person_1", db_path=db_file)
    create_transaction(inh["id"], f"{cur_year - 1}-11-01", "Opening Inh", 120_000.0, tx_type="opening_cash", category="opening", db_path=db_file)
    create_transaction(trad_s1["id"], f"{cur_year - 1}-11-01", "Opening IRA", 50_000.0, tx_type="opening_cash", category="opening", db_path=db_file)
    # Paired Traditional -> Roth conversion transfer ($10,000) MUST count ONCE (not $20,000!)
    create_transaction(
        trad_s1["id"],
        f"{cur_year}-01-08",
        "Backdoor / Roth Conversion",
        -10_000.0,
        tx_type="transfer",
        category="roth_conversion",
        transfer_account_id=roth_s1["id"],
        db_path=db_file,
    )
    # Also miscategorize an under-70 withdrawal as "qcd" to verify under_age_qcd_ytd warning!
    create_transaction(
        trad_s1["id"],
        f"{cur_year}-01-09",
        "Mistaken Under-70 QCD",
        -1_500.0,
        tx_type="cash_out",
        category="qcd",
        db_path=db_file,
    )
    buckets_s1_active = compute_portfolio_buckets(db_path=db_file)
    cf_s1_active = compute_register_cash_flow_telemetry(db_path=db_file, buckets=buckets_s1_active)
    assert cf_s1_active["person_1_roth_converted_ytd"] == pytest.approx(10_000.0, abs=0.01)
    assert cf_s1_active["roth_converted_ytd"] == pytest.approx(10_000.0, abs=0.01)
    assert cf_s1_active["under_age_qcd_ytd"] == pytest.approx(1_500.0, abs=0.01)
    assert cf_s1_active["person_1_qcd_ytd"] == 0.0

    lc_s1_active = compute_lifecycle_telemetry(
        profile={**export_backup_dict(db_path=db_file)["tables"]["user_profile"][0], "age": 35},
        buckets=buckets_s1_active,
        cash_flow=cf_s1_active,
        db_path=db_file,
    )
    tr_s1 = lc_s1_active["ytd_tax_action_tracker"]
    assert tr_s1["visible"] is True
    types_s1 = {it["action_type"] for it in tr_s1["items"]}
    assert "beneficiary_rmd" in types_s1
    assert "roth_conversion" in types_s1
    assert any("70½" in w for w in tr_s1["warnings"])

    # Age-70 birthday-year reminder + employer 401(k) miscategorized QCD warning
    update_user_profile(
        {
            "birth_year": cur_year - QCD_ELIGIBLE_AGE,
            "is_retired": True,
            "retirement_age": 65,
        },
        db_path=db_file,
    )
    emp_401k = create_account(
        "Former Employer 401k",
        "traditional",
        owner="person_1",
        is_employer_plan=True,
        db_path=db_file,
    )
    create_transaction(emp_401k["id"], f"{cur_year - 1}-11-01", "Opening 401k", 80_000.0, tx_type="opening_cash", category="opening", db_path=db_file)
    create_transaction(emp_401k["id"], f"{cur_year}-01-10", "401k Charity Attempt", -2_500.0, tx_type="cash_out", category="qcd", db_path=db_file)
    qcd_plan = create_capex_item(
        name="Age 70 Planned QCD",
        origin_type="planned_future",
        funding_source="qcd",
        owner="person_1",
        cost=-5_000.0,
        start_year=cur_year,
        recurrence_years=0,
        db_path=db_file,
    )
    buckets_70 = compute_portfolio_buckets(db_path=db_file)
    cf_70 = compute_register_cash_flow_telemetry(db_path=db_file, buckets=buckets_70, capex_items=[qcd_plan])
    assert cf_70["ineligible_employer_plan_qcd_ytd"] == pytest.approx(2_500.0, abs=0.01)
    sched_70 = build_lumpy_capex_schedule([qcd_plan], start_year=cur_year, horizon_years=15, current_age=70)
    lc_70 = compute_lifecycle_telemetry(
        profile={**export_backup_dict(db_path=db_file)["tables"]["user_profile"][0], "age": 70},
        buckets=buckets_70,
        cash_flow=cf_70,
        capex_schedule=sched_70,
        db_path=db_file,
    )
    tr_70 = lc_70["ytd_tax_action_tracker"]
    qcd_row_70 = next(it for it in tr_70["items"] if it["action_type"] == "qcd")
    assert "70½" in qcd_row_70["note"]
    assert any("employer workplace plan" in w for w in tr_70["warnings"])
    for item in tr_70["items"]:
        assert not FORBIDDEN_UI_JARGON_RE.search(item["title"])
        assert not FORBIDDEN_UI_JARGON_RE.search(item["summary_text"])


# =============================================================================
# 4. Item 13A — Independent XIRR & TWR Oracles + Rollover Continuity & Benchmarks
# =============================================================================


def test_xirr_and_twr_oracles_and_closed_rollover_continuity(tmp_path: Path):
    # Exact analytical XIRR check: -$100,000 on day 0, -$50,000 at 0.5 yr, ending value compounded at 12%
    r_true = 0.12
    d0 = date(2024, 1, 1)
    d_mid = d0 + timedelta(days=182)
    d_end = d0 + timedelta(days=730)
    v_end = 100_000.0 * ((1.0 + r_true) ** (730.0 / 365.25)) + 50_000.0 * (
        (1.0 + r_true) ** ((730.0 - 182.0) / 365.25)
    )
    solved_r = calculate_xirr(
        [d0.isoformat(), d_mid.isoformat(), d_end.isoformat()],
        [-100_000.0, -50_000.0, v_end],
    )
    assert solved_r is not None
    assert solved_r == pytest.approx(r_true, abs=1e-6)

    # Exact TWR check (start-of-day positive inflow timing):
    # +10% in subperiod 1 ($100k -> $110k), start-of-day deposit +$90k ($200k), +20% in subperiod 3 ($240k)
    # Cumulative TWR = 1.10 * 1.00 * 1.20 - 1 = +32.0%, completely invariant to the $90k deposit!
    twr_sub = calculate_twr_metrics(
        ["2025-01-02", "2025-02-15", "2025-04-02", "2025-07-02"],
        [100_000.0, 110_000.0, 200_000.0, 240_000.0],
        [0.0, 0.0, 90_000.0, 0.0],
        annualize_when_ge_365=True,
    )
    assert twr_sub["is_annualized"] is False  # < 365 days -> unannualized period return!
    assert twr_sub["cumulative_return_pct"] == pytest.approx(32.0, abs=0.01)
    assert twr_sub["twr_pct"] == pytest.approx(32.0, abs=0.01)

    # Closed 401(k) -> Rollover IRA continuity + Cash-Flow-Matched SPY & Classic 60/40 parity
    db_file = tmp_path / "actual_returns.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)

    # Pick real trading dates from seeded SPY prices so prices are 100% empirical
    conn = sqlite3.connect(str(db_file))
    try:
        spy_rows = conn.execute(
            "SELECT price_date, close_price, adj_close FROM market_prices WHERE ticker = 'SPY' ORDER BY price_date DESC LIMIT 320"
        ).fetchall()
    finally:
        conn.close()
    spy_rows = list(reversed(spy_rows))
    dt_open = str(spy_rows[0][0])
    px_open = float(spy_rows[0][1])
    dt_roll = str(spy_rows[150][0])
    px_roll = float(spy_rows[150][1])
    dt_dep = str(spy_rows[220][0])
    px_dep = float(spy_rows[220][1])
    dt_last = str(spy_rows[-1][0])

    old_401k = create_account("Old Employer 401(k)", "traditional", owner="person_1", is_employer_plan=True, db_path=db_file)
    roll_ira = create_account("Rollover IRA", "traditional", owner="person_1", db_path=db_file)
    checking = create_account("Checking", "checking", owner="person_1", db_path=db_file)
    create_transaction(checking["id"], dt_open, "Bank Open", 200_000.0, tx_type="opening_cash", category="opening", db_path=db_file)

    # Buy 200 shares of SPY in Old 401(k) on dt_open via external contribution
    init_cost = round(200.0 * px_open, 2)
    create_transaction(old_401k["id"], dt_open, "Initial 401k Funding", init_cost, tx_type="cash_in", category="contribution", db_path=db_file)
    create_transaction(
        old_401k["id"],
        dt_open,
        "Buy SPY",
        -init_cost,
        tx_type="buy",
        category="investment",
        ticker="SPY",
        shares_delta=200.0,
        price_per_share=px_open,
        db_path=db_file,
    )

    # On dt_roll: liquidate SPY in Old 401(k), transfer proceeds via paired transfer to Rollover IRA, re-buy 200 SPY, and close Old 401(k)!
    roll_val = round(200.0 * px_roll, 2)
    create_transaction(
        old_401k["id"],
        dt_roll,
        "Liquidate for Direct Rollover",
        roll_val,
        tx_type="sell",
        category="investment",
        ticker="SPY",
        shares_delta=-200.0,
        price_per_share=px_roll,
        db_path=db_file,
    )
    create_transaction(
        old_401k["id"],
        dt_roll,
        "Direct Trustee-to-Trustee Rollover",
        -roll_val,
        tx_type="transfer",
        category="transfer",
        transfer_account_id=roll_ira["id"],
        db_path=db_file,
    )
    create_transaction(
        roll_ira["id"],
        dt_roll,
        "Reinvest Rollover into SPY",
        -roll_val,
        tx_type="buy",
        category="investment",
        ticker="SPY",
        shares_delta=200.0,
        price_per_share=px_roll,
        db_path=db_file,
    )
    update_account(old_401k["id"], {"is_closed": True, "expected_version": old_401k["version"]}, db_path=db_file)

    # External deposit from Checking -> Rollover IRA on dt_dep (+50 shares SPY)
    dep_val = round(50.0 * px_dep, 2)
    create_transaction(
        checking["id"],
        dt_dep,
        "IRA Contribution Transfer",
        -dep_val,
        tx_type="transfer",
        category="contribution",
        transfer_account_id=roll_ira["id"],
        db_path=db_file,
    )
    create_transaction(
        roll_ira["id"],
        dt_dep,
        "Buy Additional SPY",
        -dep_val,
        tx_type="buy",
        category="investment",
        ticker="SPY",
        shares_delta=50.0,
        price_per_share=px_dep,
        db_path=db_file,
    )

    actual_res = compute_actual_portfolio_returns(db_path=db_file, as_of_date=dt_last)
    all_sc = actual_res["all_accounts"]
    assert all_sc["has_history"] is True
    assert all_sc["included_closed_accounts"] == 1
    max_win = all_sc["windows"]["max"]
    comp = {r["name"]: r for r in max_win["comparison"]}
    my_row = comp["My Actual Portfolio"]
    spy_row = comp["Cash-Flow-Matched S&P 500 (SPY)"]
    c60_row = comp["Cash-Flow-Matched Classic 60/40"]

    # Paired Old 401(k) -> Rollover IRA rollover MUST have $0 net contribution impact;
    # only the Checking -> Rollover IRA transfer (`dep_val`) counts as net contribution after inception!
    assert my_row["starting_value"] == pytest.approx(init_cost, abs=1.0)
    assert my_row["net_contributions"] == pytest.approx(dep_val, abs=1.0)

    # Exact accounting identity on all 3 rows: starting_value + net_contributions + dollar_gain == ending_value
    for r_item in (my_row, spy_row, c60_row):
        assert (
            r_item["starting_value"] + r_item["net_contributions"] + r_item["dollar_gain"]
            == pytest.approx(r_item["ending_value"], abs=0.05)
        )

    # Delisted / custom register ticker (`DLST99`) with register trade prices and zero bundled EOD rows
    # must evaluate cleanly in offline mode via step-held register prices without calling Yahoo Finance.
    conn_dl = sqlite3.connect(str(db_file))
    try:
        conn_dl.execute(
            """
            INSERT INTO transactions (
                account_id, posted_date, payee, amount, tx_type, category,
                ticker, shares_delta, price_per_share, fingerprint, updated_at
            ) VALUES (?, ?, 'Delisted Buy', -1000.0, 'buy', 'investment', 'DLST99', 20.0, 50.0, 'fp_dlst99_buy', '2026-01-01T00:00:00Z'),
                     (?, ?, 'Delisted Sell', 1100.0, 'sell', 'investment', 'DLST99', -20.0, 55.0, 'fp_dlst99_sell', '2026-01-01T00:00:00Z')
            """,
            (roll_ira["id"], dt_roll, roll_ira["id"], dt_dep),
        )
        conn_dl.commit()
    finally:
        conn_dl.close()
    dl_res = compute_actual_portfolio_returns(db_path=db_file, as_of_date=dt_last)
    assert dl_res["all_accounts"]["has_history"] is True


# =============================================================================
# 5. Item 13B — All 3 Forward-Looking 30-Day Cross-Account Wash-Sale Cases
# =============================================================================


def test_wash_sale_three_cases_and_non_prescriptive_copy(tmp_path: Path):
    db_file = tmp_path / "wash_sale.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)

    conn = sqlite3.connect(str(db_file))
    try:
        latest_vti = conn.execute(
            "SELECT price_date, close_price FROM market_prices WHERE ticker = 'VTI' ORDER BY price_date DESC LIMIT 1"
        ).fetchone()
        latest_qqq = conn.execute(
            "SELECT price_date, close_price FROM market_prices WHERE ticker = 'QQQ' ORDER BY price_date DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    as_of_iso = str(latest_vti[0])
    vti_px = float(latest_vti[1])
    qqq_px = float(latest_qqq[1])
    as_of_dt = date.fromisoformat(as_of_iso)

    tax_acct = create_account("Joint Taxable", "taxable", owner="joint", db_path=db_file)
    roth_acct = create_account("Spouse Roth IRA", "roth", owner="person_2", db_path=db_file)

    # VTI in Taxable at an unrealized loss (bought above current market price 90 days ago)
    high_vti_px = round(vti_px * 1.25, 2)
    create_transaction(
        tax_acct["id"],
        (as_of_dt - timedelta(days=90)).isoformat(),
        "Opening Cash",
        500_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_file,
    )
    create_transaction(
        tax_acct["id"],
        (as_of_dt - timedelta(days=90)).isoformat(),
        "Buy VTI High",
        -round(100.0 * high_vti_px, 2),
        tx_type="buy",
        category="investment",
        ticker="VTI",
        shares_delta=100.0,
        price_per_share=high_vti_px,
        db_path=db_file,
    )
    # Recent DRIP of VTI in Spouse Roth IRA 10 days ago (triggers Case 1 on SELL/trim AND Case 3 on holding!)
    create_transaction(
        roth_acct["id"],
        (as_of_dt - timedelta(days=10)).isoformat(),
        "VTI Dividend Reinvestment",
        0.0,
        tx_type="reinvest_div",
        category="investment",
        ticker="VTI",
        shares_delta=1.5,
        price_per_share=vti_px,
        db_path=db_file,
    )

    # QQQ in Taxable bought high 60 days ago and SOLD AT A REALIZED LOSS 12 days ago (0 shares left!)
    high_qqq_px = round(qqq_px * 1.30, 2)
    sale_dt_iso = (as_of_dt - timedelta(days=12)).isoformat()
    expected_window_end = (as_of_dt - timedelta(days=12) + timedelta(days=30)).isoformat()
    create_transaction(
        tax_acct["id"],
        (as_of_dt - timedelta(days=60)).isoformat(),
        "Buy QQQ High",
        -round(40.0 * high_qqq_px, 2),
        tx_type="buy",
        category="investment",
        ticker="QQQ",
        shares_delta=40.0,
        price_per_share=high_qqq_px,
        db_path=db_file,
    )
    create_transaction(
        tax_acct["id"],
        sale_dt_iso,
        "Sell QQQ at Loss",
        round(40.0 * qqq_px, 2),
        tx_type="sell",
        category="investment",
        ticker="QQQ",
        shares_delta=-40.0,
        price_per_share=qqq_px,
        db_path=db_file,
    )

    buckets = compute_portfolio_buckets(db_path=db_file, as_of_date=as_of_iso)
    synthetic_highlights = [
        {"ticker": "VTI", "action": "SELL", "signal_changed_today": True},
        {"ticker": "QQQ", "action": "BUY", "signal_changed_today": True},
    ]
    synthetic_drift = {
        "rows": [
            {
                "ticker": "VTI",
                "target_weight_pct": 50.0,
                "signal_adjusted_weight_pct": 16.67,
                "latest_signal": 0.3333,
                "drift_dollars": 15_000.0,
            },
            {
                "ticker": "QQQ",
                "target_weight_pct": 50.0,
                "signal_adjusted_weight_pct": 50.0,
                "latest_signal": 1.0,
                "drift_dollars": -25_000.0,
            },
        ]
    }
    ws = compute_wash_sale_exposure(
        db_path=db_file,
        buckets=buckets,
        allocation_drift=synthetic_drift,
        trade_highlights=synthetic_highlights,
        as_of_date=as_of_iso,
    )
    assert ws["has_any_exposure"] is True

    # Case 1: VTI SELL / partial trim on unrealized loss + Spouse Roth DRIP
    c1 = ws["highlight_flags_by_ticker"]["VTI"]
    assert c1["case"] == "case_1_sell_at_loss"
    assert "Spouse Roth IRA" in c1["description"]

    # Case 2: QQQ BUY within 30 days of realized Taxable loss sale
    c2 = ws["highlight_flags_by_ticker"]["QQQ"]
    assert c2["case"] == "case_2_buy_after_loss_sale"
    assert c2["window_ends_date"] == expected_window_end
    assert expected_window_end in c2["badge_label"]

    # Case 3a: Open Taxable VTI position flagged
    pos_key = f"{tax_acct['id']}:VTI"
    assert pos_key in ws["position_flags_by_key"]
    assert ws["position_flags_by_key"][pos_key]["case"] == "case_3_holding_overlap"

    # Case 3b: Active 30-day cooling-off window for QQQ even though 0 shares remain in Taxable!
    assert len(ws["active_cooling_off_windows"]) == 1
    cool_qqq = ws["active_cooling_off_windows"][0]
    assert cool_qqq["ticker"] == "QQQ"
    assert cool_qqq["window_ends_date"] == expected_window_end

    # Non-prescriptive & jargon-free copy check across all emitted descriptions
    all_texts = [
        c1["description"],
        c2["description"],
        ws["position_flags_by_key"][pos_key]["description"],
        cool_qqq["description"],
    ]
    for txt in all_texts:
        assert not FORBIDDEN_UI_JARGON_RE.search(txt), f"Forbidden jargon in wash-sale copy: {txt!r}"
        assert not PRESCRIPTIVE_ADVICE_RE.search(txt), f"Prescriptive advice in wash-sale copy: {txt!r}"


def test_part_c9_wash_sale_excludes_opening_and_opening_balance(tmp_path: Path):
    """
    Verifies A-14: Day-0 `shares_in` entries with `category="opening_balance"` (as well as
    `"opening"`) are excluded from 30-day IRC §1091 wash-sale replacement acquisition triggers,
    while genuine `buy` / `reinvest_div` / non-opening `shares_in` acquisitions still trigger.
    """
    db_file = tmp_path / "wash_sale_opening_balance.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)

    conn = sqlite3.connect(str(db_file))
    try:
        latest_vti = conn.execute(
            "SELECT price_date, close_price FROM market_prices WHERE ticker = 'VTI' ORDER BY price_date DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    as_of_iso = str(latest_vti[0])
    vti_px = float(latest_vti[1])
    as_of_dt = date.fromisoformat(as_of_iso)

    tax_acct = create_account("Taxable", "taxable", owner="person_1", db_path=db_file)
    tax_acct_2 = create_account("Spouse Taxable", "taxable", owner="person_2", db_path=db_file)

    high_vti_px = round(vti_px * 1.25, 2)
    create_transaction(
        tax_acct["id"],
        (as_of_dt - timedelta(days=90)).isoformat(),
        "Opening Cash",
        100_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_file,
    )
    create_transaction(
        tax_acct["id"],
        (as_of_dt - timedelta(days=90)).isoformat(),
        "Buy VTI High",
        -round(50.0 * high_vti_px, 2),
        tx_type="buy",
        category="investment",
        ticker="VTI",
        shares_delta=50.0,
        price_per_share=high_vti_px,
        db_path=db_file,
    )
    # Day-0 opening shares in Spouse Taxable tagged `opening` within 30 days
    create_transaction(
        tax_acct_2["id"],
        (as_of_dt - timedelta(days=5)).isoformat(),
        "Opening Balance Shares",
        0.0,
        tx_type="shares_in",
        category="opening",
        ticker="VTI",
        shares_delta=100.0,
        price_per_share=vti_px,
        db_path=db_file,
    )
    create_transaction(
        tax_acct_2["id"],
        (as_of_dt - timedelta(days=6)).isoformat(),
        "Opening Shares Legacy",
        0.0,
        tx_type="shares_in",
        category="opening",
        ticker="VTI",
        shares_delta=50.0,
        price_per_share=vti_px,
        db_path=db_file,
    )

    buckets_clean = compute_portfolio_buckets(db_path=db_file, as_of_date=as_of_iso)
    ws_clean = compute_wash_sale_exposure(
        db_path=db_file,
        buckets=buckets_clean,
        trade_highlights=[{"ticker": "VTI", "action": "SELL", "signal_changed_today": True}],
        as_of_date=as_of_iso,
    )
    assert ws_clean["has_any_exposure"] is False
    assert ws_clean["highlight_flags_by_ticker"] == {}
    assert ws_clean["position_flags_by_key"] == {}
    assert ws_clean["active_cooling_off_windows"] == []

    # Adding a genuine DRIP acquisition in Spouse Taxable within 30 days MUST flag Case 1 & Case 3a
    create_transaction(
        tax_acct_2["id"],
        (as_of_dt - timedelta(days=3)).isoformat(),
        "VTI DRIP",
        0.0,
        tx_type="reinvest_div",
        category="investment",
        ticker="VTI",
        shares_delta=1.0,
        price_per_share=vti_px,
        db_path=db_file,
    )
    buckets_flagged = compute_portfolio_buckets(db_path=db_file, as_of_date=as_of_iso)
    ws_flagged = compute_wash_sale_exposure(
        db_path=db_file,
        buckets=buckets_flagged,
        trade_highlights=[{"ticker": "VTI", "action": "SELL", "signal_changed_today": True}],
        as_of_date=as_of_iso,
    )
    assert ws_flagged["has_any_exposure"] is True
    assert ws_flagged["highlight_flags_by_ticker"]["VTI"]["case"] == "case_1_sell_at_loss"
    assert ws_flagged["position_flags_by_key"][f"{tax_acct['id']}:VTI"]["case"] == "case_3_holding_overlap"
    # Verify opening_balance & opening rows were excluded from replacement reasons
    assert len(ws_flagged["highlight_flags_by_ticker"]["VTI"]["reasons"]) == 1
    assert "dividend reinvestment" in ws_flagged["highlight_flags_by_ticker"]["VTI"]["reasons"][0]


# =============================================================================
# 6. Follow-Up Item 1 — `market_prices.source` Precedence, Seeding & New ETF Delta
# =============================================================================


def test_market_prices_source_precedence_migration_and_newly_listed_etf_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from unittest.mock import patch

    import pandas as pd

    from ebenezer.config import (
        MARKET_PRICE_SOURCE_ARCHIVE_SPOT,
    )
    from tests.eod_test_fixture import load_offline_eod_fixture
    from ebenezer.datafile_manager import _copy_market_prices_fast
    from ebenezer.database import compute_net_worth_history, get_db_connection
    from ebenezer.market_data import (
        ensure_market_data_seeded,
        refresh_all_market_data,
    )

    assert CANONICAL_SEED_CATEGORY_MAP["uncategorized"][1] == "essential"

    # 1. Clean 0.8.0 DB has `market_prices.source`, and `_copy_market_prices_fast` copies `'eod'` bars
    legacy_db = tmp_path / "src_0_8_0_mkt.db"
    init_database(db_path=legacy_db)
    with get_db_connection(db_path=legacy_db, write=True) as conn:
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('VEA', '2020-06-15', 40.0, 40.0, 40.0, 0.01, 'archive_spot')"
        )
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('QQQ', '2020-06-15', 238.0, 240.0, 235.0, 0.01, 'eod')"
        )
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('SPY', '2021-03-10', 385.0, 390.0, 375.0, 0.001, 'eod')"
        )
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(market_prices)").fetchall()}
        assert "source" in cols

    # `_copy_market_prices_fast` upgrades `'archive_spot'` -> `'eod'` and never downgrades `'eod'` -> `'archive_spot'`
    dst_copy_db = tmp_path / "dst_copy_upgrade.db"
    init_database(db_path=dst_copy_db)
    with get_db_connection(db_path=dst_copy_db, write=True) as conn:
        conn.execute(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('SPY', '2021-03-10', 999.0, 999.0, 999.0, 0.01, 'archive_spot')"
        )
    _copy_market_prices_fast(legacy_db, dst_copy_db)
    with get_db_connection(db_path=dst_copy_db, write=False) as conn:
        upgraded = conn.execute(
            "SELECT close_price, source FROM market_prices WHERE ticker = 'SPY' AND price_date = '2021-03-10'"
        ).fetchone()
        assert upgraded["source"] == "eod"
        assert upgraded["close_price"] == pytest.approx(390.0)

    # 2. 40 `'archive_spot'` rows on bundled `VEA` (`>= 30`!) MUST NOT block bundled `'eod'` seeding,
    #    and bundled `'eod'` seeding MUST overwrite `'archive_spot'` rows while `spot_prices` NEVER overwrite `'eod'`.
    vea_db = tmp_path / "vea_spot_vs_eod.db"
    init_database(db_path=vea_db)
    vea_bundle = load_offline_eod_fixture()["tickers"]["VEA"]
    sample_40 = vea_bundle[-40:]
    spike_dt = str(sample_40[-10][0])
    real_vea_close = float(sample_40[-10][2])

    with get_db_connection(db_path=vea_db, write=True) as conn:
        conn.executemany(
            """
            INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source)
            VALUES (?, ?, ?, ?, ?, 0.04, ?)
            """,
            [
                ("VEA", str(b[0]), 688.65 if str(b[0]) == spike_dt else float(b[2]), 688.65 if str(b[0]) == spike_dt else float(b[2]), 688.65 if str(b[0]) == spike_dt else float(b[3]), MARKET_PRICE_SOURCE_ARCHIVE_SPOT)
                for b in sample_40
            ],
        )

    acct = create_account("Taxable", "taxable", owner="person_1", db_path=vea_db)
    create_transaction(
        acct["id"],
        str(sample_40[0][0]),
        "Buy VEA",
        -6400.0,
        tx_type="buy",
        category="investment",
        ticker="VEA",
        shares_delta=100.0,
        price_per_share=64.0,
        db_path=vea_db,
    )

    nw_hist = compute_net_worth_history(db_path=vea_db)
    assert len(nw_hist["dates"]) >= 1

    with get_db_connection(db_path=vea_db, write=False) as conn:
        spike_fixed = conn.execute(
            "SELECT close_price, source FROM market_prices WHERE ticker = 'VEA' AND price_date = ?",
            (spike_dt,),
        ).fetchone()
        total_eod_vea = conn.execute(
            "SELECT COUNT(*) AS c FROM market_prices WHERE ticker = 'VEA' AND source = 'eod'"
        ).fetchone()["c"]
    assert spike_fixed["source"] == "eod"
    assert spike_fixed["close_price"] == pytest.approx(real_vea_close, abs=1e-3)
    assert total_eod_vea >= len(vea_bundle)

    # Importing a backup with `spot_prices` (`INSERT OR IGNORE`) must NEVER overwrite `'eod'`!
    bkp = export_backup_dict(db_path=vea_db)
    bkp["spot_prices"] = [["VEA", spike_dt, 777.77], ["CUSTOM_SPOT_ONLY", spike_dt, 42.50]]
    import_backup_dict(bkp, import_mode="merge", db_path=vea_db)
    with get_db_connection(db_path=vea_db, write=False) as conn:
        after_merge_vea = conn.execute(
            "SELECT close_price, source FROM market_prices WHERE ticker = 'VEA' AND price_date = ?",
            (spike_dt,),
        ).fetchone()
        custom_spot_row = conn.execute(
            "SELECT close_price, source FROM market_prices WHERE ticker = 'CUSTOM_SPOT_ONLY' AND price_date = ?",
            (spike_dt,),
        ).fetchone()
    assert after_merge_vea["source"] == "eod"
    assert after_merge_vea["close_price"] == pytest.approx(real_vea_close, abs=1e-3)
    assert custom_spot_row["source"] == MARKET_PRICE_SOURCE_ARCHIVE_SPOT
    assert custom_spot_row["close_price"] == pytest.approx(42.50)

    # 3. Newly listed ETF (`NEWETF`, 8 trading days `< 30`) marked `'backfilled'` uses `14d` delta (`period1 > 0`), NOT endless `period1=0`!
    new_etf_db = tmp_path / "new_etf_delta.db"
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    init_database(db_path=new_etf_db)
    ensure_market_data_seeded(db_path=new_etf_db)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")

    recent_b_dates = pd.bdate_range(end=eastern_today() - timedelta(days=1), periods=8).strftime("%Y-%m-%d").tolist()
    with get_db_connection(db_path=new_etf_db, write=True) as conn:
        conn.executemany(
            "INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) VALUES ('NEWETF', ?, 25.0, 25.5, 25.5, 0.04, 'eod')",
            [(d,) for d in recent_b_dates],
        )
        conn.execute(
            "INSERT INTO market_ticker_backfill_status (ticker, status, earliest_fetched_date, detail, updated_at) VALUES ('NEWETF', 'backfilled', ?, '', '2026-01-01T00:00:00Z')",
            (recent_b_dates[0],),
        )

    seen_newetf_calls = []

    def _mock_dl_bars(ticker, rf_map, min_days=30, period1=0, now_utc=None):
        seen_newetf_calls.append((ticker, min_days, period1))
        if ticker == "NEWETF":
            return [("NEWETF", d, 25.0, 25.5, 25.5, 0.04) for d in recent_b_dates[-4:]]
        b_list = load_offline_eod_fixture()["tickers"].get(ticker, [])
        return [(ticker, str(b[0]), float(b[1]), float(b[2]), float(b[3]), 0.04) for b in b_list[-5:]]

    with (
        patch("ebenezer.market_data.fetch_fred_latest_rf_by_month", side_effect=lambda base, **_kw: dict(base)),
        patch("ebenezer.market_data.download_yahoo_eod_bars", side_effect=_mock_dl_bars),
    ):
        ref_res = refresh_all_market_data(
            db_path=new_etf_db,
            extra_tickers=["NEWETF"],
            full_refresh=False,
        )
    assert "NEWETF" in ref_res["refreshed_tickers"]
    newetf_only = [c for c in seen_newetf_calls if c[0] == "NEWETF"]
    assert len(newetf_only) == 1
    assert newetf_only[0][1] == 1
    assert newetf_only[0][2] > 0  # Incremental 14d window, NOT period1=0!


# =============================================================================
# 7. Follow-Up Item 1B & 2 — Moneydance `csnap` Sanitizer, `"Personal"` & `"uncategorized"`
# =============================================================================


def test_moneydance_csnap_sanitizer_personal_preservation_and_uncategorized_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from ebenezer.database import format_category_display_label, list_transactions
    from ebenezer.ingestion import (
        import_csv_transactions,
        import_ofx_transactions,
        sync_simplefin_transactions,
    )
    from ebenezer.main import app
    from ebenezer.moneydance_import import (
        _map_md_category,
        convert_moneydance_to_backup_dict,
        sanitize_moneydance_csnap_series,
    )
    from ebenezer.quicken_import import convert_quicken_to_backup_dict

    # 1. Direct unit checks on `sanitize_moneydance_csnap_series`
    # 1a. Drops $100.00 (urt == 0.01) creation placeholder when trade/neighbor quotes are $25 (< $33.33) or $450 (> $300)
    sanitized_low = sanitize_moneydance_csnap_series(
        [("2022-01-01", 100.0), ("2022-01-15", 24.50), ("2022-02-15", 25.10)],
        trade_prices=[("2022-01-10", 24.25)],
        split_dates=[],
    )
    assert [d for d, _ in sanitized_low] == ["2022-01-15", "2022-02-15"]

    sanitized_high = sanitize_moneydance_csnap_series(
        [("2024-01-01", 100.0), ("2024-01-10", 460.0), ("2024-02-10", 475.0)],
        trade_prices=[("2024-01-05", 455.0)],
        split_dates=[],
    )
    assert [d for d, _ in sanitized_high] == ["2024-01-10", "2024-02-10"]

    # Keeps legitimate ~$100 ETF (`BIL`/`BND`)!
    sanitized_legit_100 = sanitize_moneydance_csnap_series(
        [("2024-01-01", 100.0), ("2024-01-15", 99.85), ("2024-02-15", 100.12)],
        trade_prices=[("2024-01-05", 99.95)],
        split_dates=[],
    )
    assert len(sanitized_legit_100) == 3

    # 1b. Drops isolated VEA-style 10x decimal-shift spike ($64.03 -> $688.65 -> $68.87) & 0.1x inverse spike
    sanitized_vea = sanitize_moneydance_csnap_series(
        [
            ("2025-09-30", 64.03),
            ("2025-10-15", 688.65),
            ("2025-10-31", 68.87),
            ("2025-11-15", 6.89),
            ("2025-11-30", 69.20),
        ],
        trade_prices=[("2025-09-15", 63.50)],
        split_dates=[],
    )
    assert [p for _, p in sanitized_vea] == [64.03, 68.87, 69.20]

    # Preserves step change when a stock split (`csplit`) occurred inside `[dt_{i-1}, dt_{i+1}]`!
    with_split = sanitize_moneydance_csnap_series(
        [("2024-06-05", 1200.0), ("2024-06-10", 121.0), ("2024-06-15", 125.0)],
        trade_prices=[],
        split_dates=["2024-06-10"],
    )
    assert [p for _, p in with_split] == [1200.0, 121.0, 125.0]

    # 2. `_map_md_category`: standalone `"Personal"` & `"Household"` preserved; `"Expense: Personal: Groceries"` stripped; empty -> `"uncategorized"`
    acct_map = {
        "root": {"id": "root", "type": "r", "name": "Root"},
        "c_pers": {"id": "c_pers", "type": "e", "name": "Personal", "parentid": "root"},
        "c_hh": {"id": "c_hh", "type": "e", "name": "Household", "parentid": "root"},
        "c_exp": {"id": "c_exp", "type": "e", "name": "Expense", "parentid": "root"},
        "c_exp_pers": {"id": "c_exp_pers", "type": "e", "name": "Personal", "parentid": "c_exp"},
        "c_groc": {"id": "c_groc", "type": "e", "name": "Groceries", "parentid": "c_exp_pers"},
    }
    cat_rules_accum = {}
    assert _map_md_category("c_pers", acct_map, False, cat_rules_accum) == "personal"
    assert cat_rules_accum["personal"][1] == "Personal"
    assert _map_md_category("c_hh", acct_map, False, cat_rules_accum) == "household"
    assert cat_rules_accum["household"][1] == "Household"
    assert _map_md_category("c_groc", acct_map, False, cat_rules_accum) == "groceries"
    assert _map_md_category("c_exp", acct_map, False, cat_rules_accum) == "uncategorized"
    assert _map_md_category("", acct_map, False, cat_rules_accum) == "uncategorized"
    assert format_category_display_label("uncategorized") == "Uncategorized"

    # End-to-end Moneydance archive conversion check (VEA csnap spike + standalone Personal + blank expense)
    md_doc = {
        "all_items": [
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root"},
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2"},
            {
                "obj_type": "curr",
                "id": "sec_vea",
                "currid": "VEA",
                "ticker": "VEA",
                "type": "s",
                "dec": "4",
                "rrate": str(1.0 / 688.65),
                "asof_dt": "20251015",
            },
            {"obj_type": "acct", "id": "chk1", "type": "b", "name": "Checking", "parentid": "root", "currid": "USD"},
            {"obj_type": "acct", "id": "inv1", "type": "v", "name": "Brokerage", "parentid": "root", "currid": "USD"},
            {"obj_type": "acct", "id": "sub_vea", "type": "s", "name": "VEA", "parentid": "inv1", "currid": "sec_vea"},
            {"obj_type": "acct", "id": "cat_pers", "type": "e", "name": "Personal", "parentid": "root", "currid": "USD"},
            {"obj_type": "acct", "id": "cat_root_exp", "type": "e", "name": "Expense", "parentid": "root", "currid": "USD"},
            {
                "obj_type": "txn",
                "id": "t_pers",
                "dt": "20251005",
                "desc": "Haircut Studio",
                "acctid": "chk1",
                "0.id": "s1",
                "0.acctid": "cat_pers",
                "0.pamt": "-4500",
                "0.samt": "4500",
            },
            {
                "obj_type": "txn",
                "id": "t_blank",
                "dt": "20251006",
                "desc": "Mystery Vendor XYZ",
                "acctid": "chk1",
                "0.id": "s2",
                "0.acctid": "cat_root_exp",
                "0.pamt": "-3200",
                "0.samt": "3200",
            },
            {
                "obj_type": "txn",
                "id": "t_buy_vea",
                "dt": "20250930",
                "desc": "Buy VEA",
                "acctid": "inv1",
                "0.id": "s3",
                "0.acctid": "sub_vea",
                "0.pamt": "-640300",
                "0.samt": "1000000",
            },
            {"obj_type": "csnap", "id": "cs0", "curr": "sec_vea", "dt": "20250901", "urt": "0.01"},
            {"obj_type": "csnap", "id": "cs1", "curr": "sec_vea", "dt": "20250930", "urt": str(1.0 / 28.50)},
            {"obj_type": "csnap", "id": "cs2", "curr": "sec_vea", "dt": "20251015", "urt": str(1.0 / 285.00)},
            {"obj_type": "csnap", "id": "cs3", "curr": "sec_vea", "dt": "20251031", "urt": str(1.0 / 29.10)},
        ]
    }
    md_doc["all_items"][10]["0.pamt"] = "-285000"  # 100 sh @ $28.50 (< $33.33)
    conv = convert_moneydance_to_backup_dict(md_doc)
    vea_spot_prices = [sp[2] for sp in conv["spot_prices"] if sp[0] == "VEA"]
    assert vea_spot_prices == [pytest.approx(28.50, abs=1e-3), pytest.approx(29.10, abs=1e-3)]
    tx_by_payee = {t["payee"]: t for t in conv["tables"]["transactions"]}
    assert tx_by_payee["Haircut Studio"]["category"] == "personal"
    assert tx_by_payee["Mystery Vendor XYZ"]["category"] == "uncategorized"

    # 3. CSV, OFX, SimpleFIN, and Quicken unmapped outflows -> `"uncategorized"`, while `POST /api/transactions` default stays `"essential"`
    ing_db = tmp_path / "ingestion_uncat.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(ing_db))
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    init_database(db_path=ing_db)
    chk = create_account("Checking", "checking", owner="person_1", db_path=ing_db)

    csv_text = "Date,Description,Amount\n2026-02-10,UNKNOWN CORNER KIOSK 441,-19.75\n"
    import_csv_transactions(chk["id"], csv_text, db_path=ing_db)

    ofx_text = """OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<BANKMSGSRSV1><STMTTRNRS><STMTRS>
<BANKTRANLIST>
<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20260211<TRNAMT>-28.40<FITID>FX901<NAME>UNMAPPED LOCAL SHOP</STMTTRN>
</BANKTRANLIST>
</STMTRS></STMTTRNRS></BANKMSGSRSV1>
</OFX>"""
    import_ofx_transactions(chk["id"], ofx_text, db_path=ing_db)

    sfin_payload = {
        "accounts": [
            {
                "id": "sfin_1",
                "name": "Checking",
                "transactions": [
                    {
                        "id": "sf_tx_1",
                        "posted": int(datetime(2026, 2, 12, tzinfo=timezone.utc).timestamp()),
                        "amount": "-33.15",
                        "description": "RANDOM TERMINAL 8821",
                    }
                ],
            }
        ]
    }
    update_user_profile({"enable_simplefin": True}, db_path=ing_db)
    sync_simplefin_transactions(account_id=chk["id"], mock_payload=sfin_payload, db_path=ing_db)

    q_csv = "Date,Account,Description,Category,Amount\n2026-02-13,Checking,Unmapped Quicken Vendor,,-41.00\n"
    q_conv = convert_quicken_to_backup_dict(q_csv)
    assert q_conv["tables"]["transactions"][0]["category"] == "uncategorized"

    client = TestClient(app)
    manual_resp = client.post(
        "/api/transactions",
        json={
            "account_id": chk["id"],
            "posted_date": "2026-02-14",
            "tx_type": "cash_out",
            "payee": "Manual API Caller Omitting Category",
            "amount": -15.0,
        },
    )
    assert manual_resp.status_code == 200
    assert manual_resp.json()["category"] == "essential"

    txs_by_payee = {t["payee"]: t["category"] for t in list_transactions(account_id=chk["id"], db_path=ing_db)}
    assert txs_by_payee["UNKNOWN CORNER KIOSK 441"] == "uncategorized"
    assert txs_by_payee["UNMAPPED LOCAL SHOP"] == "uncategorized"
    assert txs_by_payee["RANDOM TERMINAL 8821"] == "uncategorized"
    assert txs_by_payee["Manual API Caller Omitting Category"] == "essential"


# =============================================================================
# 8. Follow-Up Item 3 — Scoped `"replace_accounts"` Wipe (`preserve_category_rules`)
# =============================================================================


def test_replace_accounts_preserve_category_rules_flag_db_and_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from ebenezer.database import (
        create_portfolio,
        create_saved_strategy,
        get_user_profile,
        list_accounts,
        list_capex_items,
        list_category_rules,
        list_payee_rules,
        list_portfolios,
        list_saved_strategies,
        replace_portfolio_sleeves,
        upsert_category_rule,
        upsert_payee_rule,
    )
    from ebenezer.main import app

    db_file = tmp_path / "replace_accts_scope.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_file))
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path))
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)

    now_yr = eastern_today().year
    update_user_profile(
        {"person_1_name": "Clara", "birth_year": now_yr - 55, "is_retired": False},
        db_path=db_file,
    )
    sec_port = create_portfolio("Satellite Sleeves", db_path=db_file)
    replace_portfolio_sleeves(
        [{"ticker": "QQQ", "target_weight_pct": 100.0, "trend_rule": "SMA"}],
        portfolio_id=sec_port["id"],
        db_path=db_file,
    )
    create_saved_strategy(
        "My Custom 70/30",
        [
            {"ticker": "VTI", "target_weight_pct": 70.0, "trend_rule": "none"},
            {"ticker": "BND", "target_weight_pct": 30.0, "trend_rule": "none"},
        ],
        db_path=db_file,
    )
    create_capex_item(
        name="Solar Roof Replacement",
        cost=-28_000.0,
        start_year=now_yr + 3,
        recurrence_years=25,
        origin_type="planned_future",
        db_path=db_file,
    )
    upsert_category_rule("pet_vet", "essential", annual_max_dollars=2400.0, db_path=db_file)
    upsert_payee_rule("vet clinic", normalized_payee="Valley Vet Clinic", category="pet_vet", source="manual", db_path=db_file)

    incoming_archive = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [
                {"id": 1, "name": "Imported Checking", "account_type": "checking", "owner": "person_1"}
            ],
            "transactions": [
                {
                    "id": 1,
                    "account_id": 1,
                    "posted_date": f"{now_yr}-02-01",
                    "tx_type": "cash_out",
                    "payee": "Fresh Archive Grocer",
                    "amount": -85.0,
                    "category": "organic_food",
                }
            ],
            "category_rules": [
                {
                    "category_key": "organic_food",
                    "display_name": "Organic Food",
                    "spend_tier": "essential",
                    "annual_max_dollars": None,
                }
            ],
            "payee_rules": [
                {
                    "match_pattern": "fresh archive grocer",
                    "normalized_payee": "Fresh Archive Grocer",
                    "category": "organic_food",
                    "match_mode": "contains",
                    "source": "manual",
                }
            ],
        },
    }

    client = TestClient(app)

    # Reject non-boolean `preserve_category_rules` with HTTP 400
    bad_resp = client.post(
        "/api/backup/import",
        json={
            "payload": incoming_archive,
            "import_mode": "replace_accounts",
            "preserve_category_rules": "invalid_str",
        },
    )
    assert bad_resp.status_code == 400

    # 1. Default (`preserve_category_rules=False`): wipes `pet_vet` & `vet clinic`, loads `organic_food`,
    #    and preserves `Clara`, `Satellite Sleeves`, `My Custom 70/30`, and `Solar Roof Replacement`!
    r_wipe = client.post(
        "/api/backup/import",
        json={"payload": incoming_archive, "import_mode": "replace_accounts"},
    )
    assert r_wipe.status_code == 200
    cat_keys_after_wipe = {c["category_key"] for c in list_category_rules(db_path=db_file)}
    payee_pats_after_wipe = {p["match_pattern"] for p in list_payee_rules(db_path=db_file)}
    assert "pet_vet" not in cat_keys_after_wipe
    assert "organic_food" in cat_keys_after_wipe
    assert "vet clinic" not in payee_pats_after_wipe
    assert "fresh archive grocer" in payee_pats_after_wipe
    assert get_user_profile(db_path=db_file)["person_1_name"] == "Clara"
    assert any(p["name"] == "Satellite Sleeves" for p in list_portfolios(db_path=db_file))
    assert any(s["name"] == "My Custom 70/30" for s in list_saved_strategies(db_path=db_file))
    assert any(c["name"] == "Solar Roof Replacement" for c in list_capex_items(db_path=db_file))
    assert [a["name"] for a in list_accounts(db_path=db_file)] == ["Imported Checking"]

    # 2. `preserve_category_rules=True`: preserves `pet_vet` & `vet clinic` while merging incoming rules!
    upsert_category_rule("pet_vet", "essential", annual_max_dollars=2400.0, db_path=db_file)
    upsert_payee_rule("vet clinic", normalized_payee="Valley Vet Clinic", category="pet_vet", source="manual", db_path=db_file)

    r_keep = client.post(
        "/api/backup/import",
        json={
            "payload": incoming_archive,
            "import_mode": "replace_accounts",
            "preserve_category_rules": True,
        },
    )
    assert r_keep.status_code == 200
    cat_keys_after_keep = {c["category_key"] for c in list_category_rules(db_path=db_file)}
    payee_pats_after_keep = {p["match_pattern"] for p in list_payee_rules(db_path=db_file)}
    assert {"pet_vet", "organic_food"}.issubset(cat_keys_after_keep)
    assert {"vet clinic", "fresh archive grocer"}.issubset(payee_pats_after_keep)


# =============================================================================
# 6. P0-11 — Year-0 YTD QCD RMD Offset & $111k Cap in Bellman DP Candidates
# =============================================================================


def test_p0_11_dp_tube_solve_year0_qcd_ytd_rmd_and_cap_conservation() -> None:
    """
    Verifies P0-11 in `dp_backward_optimizer.py`:
    1. Non-zero Roth conversion candidates receive Year-0 `primary_qcd_ytd`, so
       `opt_rows[0].forced_rmd` is never double-forced above `naive_rows[0].forced_rmd`.
    2. `initial_primary_qcd_ytd + opt_rows[0].qcd_distribution <= $111,000` (and likewise
       for `younger_qcd_ytd` in MFJ households) holds across active conversion,
       pre-60 bridge draw (`_map_magi_to_bridge_trad`), and `cand_inputs` paths.
    """
    cur_yr = eastern_today().year
    common_single = dict(
        trad_bal=500_000.0,
        roth_bal=50_000.0,
        cash_bal=200_000.0,
        target_spend=50_000.0,
        retirement_age=75,
        final_age=85,
        real_return=0.05,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - 75,
        initial_primary_rmd_base=500_000.0,
    )

    # 1. RMD conservation with Year-0 YTD QCD ($20,000 already distributed YTD)
    opt_rmd_rows = run_tube_solve_withdrawal(
        **common_single,
        initial_primary_qcd_ytd=20_000.0,
        do_conversions=True,
        optimization_goal="roth_bequest",
    )
    naive_rmd_rows = simulate_naive_bridge_withdrawal(
        **common_single,
        initial_primary_qcd_ytd=20_000.0,
    )
    expected_yr0_rmd = 500_000.0 / get_rmd_factor(75) - 20_000.0
    assert opt_rmd_rows[0].forced_rmd == pytest.approx(expected_yr0_rmd, abs=0.05)
    assert opt_rmd_rows[0].forced_rmd == pytest.approx(naive_rmd_rows[0].forced_rmd, abs=0.05)

    # 2. $111,000 per-person annual cap with $8,000 YTD + $110,000 scheduled QCD
    opt_cap_rows = run_tube_solve_withdrawal(
        **common_single,
        initial_primary_qcd_ytd=8_000.0,
        age_qcd_schedule={75: (110_000.0, 0.0)},
        do_conversions=True,
        optimization_goal="roth_bequest",
    )
    assert opt_cap_rows[0].qcd_distribution <= (LIMIT_QCD_PER_PERSON_2026 - 8_000.0) + 1e-6
    assert 8_000.0 + opt_cap_rows[0].qcd_distribution <= LIMIT_QCD_PER_PERSON_2026 + 1e-6

    # 3. MFJ two-person cap check with both `initial_primary_qcd_ytd` and `initial_younger_qcd_ytd`
    opt_mfj_rows = run_tube_solve_withdrawal(
        trad_bal=1_000_000.0,
        roth_bal=100_000.0,
        cash_bal=300_000.0,
        target_spend=80_000.0,
        retirement_age=75,
        final_age=85,
        real_return=0.05,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        spouse_ss_benefit=0.0,
        spouse_ss_start_age=67,
        spouse_age_diff=-3,
        younger_spouse_trad_share=0.50,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        market_premium=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - 75,
        spouse_birth_year=cur_yr - 72,
        initial_primary_rmd_base=500_000.0,
        initial_younger_rmd_base=500_000.0,
        initial_primary_qcd_ytd=15_000.0,
        initial_younger_qcd_ytd=25_000.0,
        age_qcd_schedule={75: (110_000.0, 110_000.0)},
        do_conversions=True,
        optimization_goal="roth_bequest",
    )
    max_remaining_mfj_qcd = (LIMIT_QCD_PER_PERSON_2026 - 15_000.0) + (
        LIMIT_QCD_PER_PERSON_2026 - 25_000.0
    )
    assert opt_mfj_rows[0].qcd_distribution <= max_remaining_mfj_qcd + 1e-6
    assert opt_mfj_rows[0].forced_rmd == pytest.approx(0.0, abs=0.05)

    # 4. Pre-60 bridge rationing path (`_map_magi_to_bridge_trad` + `cand_inputs` at idx == 0)
    opt_bridge_rows = run_tube_solve_withdrawal(
        trad_bal=400_000.0,
        roth_bal=50_000.0,
        cash_bal=200_000.0,
        target_spend=60_000.0,
        retirement_age=55,
        final_age=70,
        real_return=0.05,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=12_000.0,
        current_year=cur_yr,
        birth_year=cur_yr - 55,
        initial_primary_qcd_ytd=10_000.0,
        do_conversions=True,
    )
    assert len(opt_bridge_rows) == 15
    assert opt_bridge_rows[0].qcd_distribution == pytest.approx(0.0, abs=1e-6)


def test_part_c8_year0_roth_and_sepp_ytd_rmd_base_and_stage1_dp_parity() -> None:
    """
    Verifies A-13 (Part C #8):
      1. `solve_backward_induction` honors `initial_primary_rmd_base` / `initial_younger_rmd_base`
         at `age == retirement_age` and includes `roth_converted_ytd + sepp_ytd` in fallback
         prior-Dec-31 RMD base reconstruction when override is `None`.
      2. `run_tube_solve_withdrawal` (Stage 1 + Stage 2), `simulate_naive_bridge_withdrawal`,
         `simulate_single_path_decumulation`, `compute_personal_qcd_and_rmd_step`,
         `advance_owner_sepp_schedules`, and `execute_pre_retirement_working_step` agree on
         Year-0 forced RMD whether `initial_primary_rmd_base` is provided or `None`.
    """
    cur_yr = eastern_today().year
    age = 75
    birth_year = cur_yr - age
    rmd_factor_75 = get_rmd_factor(75)

    # Prior Dec-31 balance = $1,220,000 -> YTD $20k RMD + $200k Roth conversion + $30k SEPP -> current $970,000
    prior_dec31 = 1_220_000.0
    rmd_ytd = 20_000.0
    roth_conv_ytd = 200_000.0
    sepp_ytd = 30_000.0
    curr_trad_bal = prior_dec31 - rmd_ytd - roth_conv_ytd - sepp_ytd  # 970,000.0
    expected_yr0_forced_rmd = prior_dec31 / rmd_factor_75 - rmd_ytd

    # 1. Direct Stage-1 tensor comparison: explicit override vs reconstructed fallback
    stage1_common = dict(
        retirement_age=75,
        final_age=80,
        target_spend=50_000.0,
        real_return=0.05,
        ss_benefit=0.0,
        ss_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=0.0,
        spouse_age_diff=0,
        cash_percent_cash=0.0,
        current_year=cur_yr,
        birth_year=birth_year,
        grid_max_trad=1_500_000.0,
        grid_max_roth=500_000.0,
        grid_max_cash=500_000.0,
        grid_step_trad=970_000.0,
        grid_step_roth=250_000.0,
        grid_step_cash=250_000.0,
        initial_primary_rmd_ytd=rmd_ytd,
        initial_primary_roth_converted_ytd=roth_conv_ytd,
        initial_primary_sepp_ytd=sepp_ytd,
    )
    sol_explicit = solve_backward_induction(
        **stage1_common,
        initial_primary_rmd_base=prior_dec31,
    )
    sol_fallback = solve_backward_induction(
        **stage1_common,
        initial_primary_rmd_base=None,
    )
    # At T=970,000 (idx 1), fallback base = 970k + 20k + 200k + 30k = 1,220,000 == explicit override
    assert sol_explicit["value_tables"][75][1, 0, 1] == pytest.approx(
        sol_fallback["value_tables"][75][1, 0, 1], rel=1e-9, abs=1e-6
    )
    assert sol_explicit["policy_tables"][75][1, 0, 1] == pytest.approx(
        sol_fallback["policy_tables"][75][1, 0, 1], rel=1e-9, abs=1e-6
    )

    # 2. Full Stage-1 + Stage-2 DP vs Naive vs Stochastic parity (with and without explicit rmd_base)
    solver_base_kwargs = dict(
        trad_bal=curr_trad_bal,
        roth_bal=100_000.0,
        cash_bal=250_000.0,
        target_spend=60_000.0,
        retirement_age=75,
        final_age=85,
        real_return=0.05,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=0.0,
        current_year=cur_yr,
        birth_year=birth_year,
        initial_primary_rmd_ytd=rmd_ytd,
        initial_primary_roth_converted_ytd=roth_conv_ytd,
        initial_primary_sepp_ytd=sepp_ytd,
    )
    opt_explicit = run_tube_solve_withdrawal(
        **solver_base_kwargs,
        initial_primary_rmd_base=prior_dec31,
        do_conversions=True,
        optimization_goal="roth_bequest",
    )
    opt_fallback = run_tube_solve_withdrawal(
        **solver_base_kwargs,
        initial_primary_rmd_base=None,
        do_conversions=True,
        optimization_goal="roth_bequest",
    )
    naive_explicit = simulate_naive_bridge_withdrawal(
        **solver_base_kwargs,
        initial_primary_rmd_base=prior_dec31,
    )
    naive_fallback = simulate_naive_bridge_withdrawal(
        **solver_base_kwargs,
        initial_primary_rmd_base=None,
    )

    for rows in (opt_explicit, opt_fallback, naive_explicit, naive_fallback):
        assert rows[0].forced_rmd == pytest.approx(expected_yr0_forced_rmd, abs=0.05)

    # Stochastic single-path parity
    stoch_profile = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="TX",
        birth_year=birth_year,
    )
    stoch_state = AccountState.from_balances(
        trad_bal=curr_trad_bal,
        roth_bal=100_000.0,
        taxable_bal=250_000.0,
    )
    alloc_eq = AccountAllocation(stocks=1.0, bonds=0.0, cash=0.0)
    sleeve_rets = np.full((10, 3), 0.05, dtype=float)
    for rmd_ovr in (prior_dec31, None):
        stoch_res = simulate_single_path_decumulation(
            trad_bal_0=curr_trad_bal,
            roth_bal_0=100_000.0,
            taxable_bal_0=250_000.0,
            trad_alloc=alloc_eq,
            roth_alloc=alloc_eq,
            taxable_alloc=alloc_eq,
            sleeve_returns=sleeve_rets,
            planned_conversions={},
            target_spend=60_000.0,
            retirement_age=75,
            final_age=85,
            ss_benefit=0.0,
            ss_start_age=67,
            pension_income=0.0,
            pension_start_age=0,
            pension_end_age=95,
            filing_status="single",
            state="TX",
            state_tax_rate=0.0,
            market_premium=0.0,
            avoid_medicaid=True,
            bond_yield_rate=0.0,
            cash_yield_rate=0.0,
            current_year=cur_yr,
            birth_year=birth_year,
            initial_primary_rmd_base=rmd_ovr,
            initial_primary_rmd_ytd=rmd_ytd,
            initial_primary_roth_converted_ytd=roth_conv_ytd,
            initial_primary_sepp_ytd=sepp_ytd,
        )
        assert float(stoch_res.forced_rmds[0]) == pytest.approx(expected_yr0_forced_rmd, abs=0.05)

    # 3. Direct compute_personal_qcd_and_rmd_step + advance_owner_sepp_schedules fallback check
    _, _, _, f_rmd_p, _, _, _ = compute_personal_qcd_and_rmd_step(
        t_primary_grown=curr_trad_bal * 1.05,
        t_younger_grown=0.0,
        eff_start_prim=curr_trad_bal,
        eff_start_yng=0.0,
        age=75,
        spouse_age=None,
        profile=stoch_profile,
        primary_rmd_ytd=rmd_ytd,
        primary_roth_converted_ytd=roth_conv_ytd,
        primary_sepp_ytd=sepp_ytd,
        primary_rmd_base_override=None,
        apply_ytd_offsets=True,
    )
    assert f_rmd_p == pytest.approx(expected_yr0_forced_rmd, abs=0.05)

    sepp_profile = TaxPlanningProfile(
        filing_status="single",
        household_size=1,
        state="TX",
        birth_year=cur_yr - 56,
        enable_sepp=True,
    )
    sepp_rows = simulate_naive_bridge_withdrawal(
        trad_bal=curr_trad_bal,
        roth_bal=100_000.0,
        cash_bal=250_000.0,
        target_spend=60_000.0,
        retirement_age=56,
        final_age=65,
        real_return=0.05,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="TX",
        filing_status="single",
        market_premium=0.0,
        current_year=cur_yr,
        birth_year=cur_yr - 56,
        enable_sepp=True,
        initial_primary_roth_converted_ytd=roth_conv_ytd,
        initial_primary_sepp_ytd=sepp_ytd,
    )
    sepp_sched = build_owner_sepp_schedule(curr_trad_bal + sepp_ytd, 56, True)
    next_p, _ = advance_owner_sepp_schedules(
        sepp_sched,
        None,
        sepp_rows[0],
        sepp_profile,
        primary_roth_converted_ytd=roth_conv_ytd,
        primary_sepp_ytd=sepp_ytd,
        apply_ytd_offsets=True,
    )
    assert next_p is not None and next_p.busted is False

    # 4. Working accumulation step fallback check (age 75 working, no override)
    _, work_row = execute_pre_retirement_working_step(
        stoch_state,
        year=cur_yr,
        age_1=75,
        age_2=None,
        has_partner=False,
        p1_retired=False,
        p2_retired=True,
        inc_1=40_000.0,
        inc_2=0.0,
        ss_income=0.0,
        pension_income=0.0,
        working_spend=35_000.0,
        capex_outflow=0.0,
        windfall_inflow=0.0,
        real_return=0.05,
        profile=stoch_profile,
        p1_rmd_ytd=rmd_ytd,
        p1_roth_converted_ytd=roth_conv_ytd,
        p1_sepp_ytd=sepp_ytd,
        realized_ordinary_income_ytd=rmd_ytd + roth_conv_ytd + sepp_ytd,
        apply_ytd_offsets=True,
    )
    assert work_row.forced_rmd == pytest.approx(expected_yr0_forced_rmd, abs=0.05)

    # 5. MFJ couple Stage-1 DP `solve_backward_induction` + `run_tube_solve_withdrawal` parity
    # exercising `initial_younger_rmd_base`, `initial_younger_roth_converted_ytd`, and `initial_younger_sepp_ytd`
    mfj_p_age = 76
    mfj_y_age = 74
    mfj_p_by = cur_yr - mfj_p_age
    mfj_y_by = cur_yr - mfj_y_age
    p_rmd_ytd_m = 5_000.0
    p_roth_ytd_m = 40_000.0
    p_sepp_ytd_m = 15_000.0
    y_rmd_ytd_m = 10_000.0
    y_roth_ytd_m = 120_000.0
    y_sepp_ytd_m = 20_000.0
    # Split total Trad = $1,000,000 evenly (50% primary = $500k, 50% younger = $500k)
    mfj_curr_trad = 1_000_000.0
    p_prior_dec31_m = 500_000.0 + p_rmd_ytd_m + p_roth_ytd_m + p_sepp_ytd_m  # 560,000.0
    y_prior_dec31_m = 500_000.0 + y_rmd_ytd_m + y_roth_ytd_m + y_sepp_ytd_m  # 650,000.0
    expected_mfj_yr0_rmd = (
        max(0.0, p_prior_dec31_m / get_rmd_factor(mfj_p_age) - p_rmd_ytd_m)
        + max(0.0, y_prior_dec31_m / get_rmd_factor(mfj_y_age) - y_rmd_ytd_m)
    )

    mfj_stage1_common = dict(
        retirement_age=mfj_p_age,
        final_age=80,
        target_spend=60_000.0,
        real_return=0.05,
        ss_benefit=0.0,
        ss_start_age=67,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        market_premium=0.0,
        spouse_age_diff=mfj_y_age - mfj_p_age,
        cash_percent_cash=0.0,
        younger_spouse_trad_share=0.5,
        current_year=cur_yr,
        birth_year=mfj_p_by,
        spouse_birth_year=mfj_y_by,
        grid_max_trad=1_000_000.0,
        grid_max_roth=500_000.0,
        grid_max_cash=500_000.0,
        grid_step_trad=1_000_000.0,
        grid_step_roth=250_000.0,
        grid_step_cash=250_000.0,
        initial_primary_rmd_ytd=p_rmd_ytd_m,
        initial_younger_rmd_ytd=y_rmd_ytd_m,
        initial_primary_roth_converted_ytd=p_roth_ytd_m,
        initial_younger_roth_converted_ytd=y_roth_ytd_m,
        initial_primary_sepp_ytd=p_sepp_ytd_m,
        initial_younger_sepp_ytd=y_sepp_ytd_m,
    )
    sol_mfj_explicit = solve_backward_induction(
        **mfj_stage1_common,
        initial_primary_rmd_base=p_prior_dec31_m,
        initial_younger_rmd_base=y_prior_dec31_m,
    )
    sol_mfj_fallback = solve_backward_induction(
        **mfj_stage1_common,
        initial_primary_rmd_base=None,
        initial_younger_rmd_base=None,
    )
    assert sol_mfj_explicit["value_tables"][mfj_p_age][1, 0, 1] == pytest.approx(
        sol_mfj_fallback["value_tables"][mfj_p_age][1, 0, 1], rel=1e-9, abs=1e-6
    )
    assert sol_mfj_explicit["policy_tables"][mfj_p_age][1, 0, 1] == pytest.approx(
        sol_mfj_fallback["policy_tables"][mfj_p_age][1, 0, 1], rel=1e-9, abs=1e-6
    )

    mfj_tube_common = dict(
        trad_bal=mfj_curr_trad,
        roth_bal=100_000.0,
        cash_bal=250_000.0,
        target_spend=60_000.0,
        retirement_age=mfj_p_age,
        final_age=84,
        real_return=0.05,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=2,
        state="TX",
        filing_status="married_filing_jointly",
        market_premium=0.0,
        spouse_age_diff=mfj_y_age - mfj_p_age,
        younger_spouse_trad_share=0.5,
        current_year=cur_yr,
        birth_year=mfj_p_by,
        spouse_birth_year=mfj_y_by,
        initial_primary_rmd_ytd=p_rmd_ytd_m,
        initial_younger_rmd_ytd=y_rmd_ytd_m,
        initial_primary_roth_converted_ytd=p_roth_ytd_m,
        initial_younger_roth_converted_ytd=y_roth_ytd_m,
        initial_primary_sepp_ytd=p_sepp_ytd_m,
        initial_younger_sepp_ytd=y_sepp_ytd_m,
        do_conversions=True,
        optimization_goal="roth_bequest",
    )
    mfj_opt_explicit = run_tube_solve_withdrawal(
        **mfj_tube_common,
        initial_primary_rmd_base=p_prior_dec31_m,
        initial_younger_rmd_base=y_prior_dec31_m,
    )
    mfj_opt_fallback = run_tube_solve_withdrawal(
        **mfj_tube_common,
        initial_primary_rmd_base=None,
        initial_younger_rmd_base=None,
    )
    assert mfj_opt_explicit[0].forced_rmd == pytest.approx(expected_mfj_yr0_rmd, abs=0.05)
    assert mfj_opt_fallback[0].forced_rmd == pytest.approx(expected_mfj_yr0_rmd, abs=0.05)



