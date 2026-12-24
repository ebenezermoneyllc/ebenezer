"""
Hermetic backend unit and API tests for Milestone 1:
  - Addition A: Quiet `< 400` `GET /api/state/revision` Uvicorn access log filter (`main.py`).
  - Addition B: Canonical SemVer `0.3.0`, dynamic `pyproject.toml` version, `system_state.app_version`
    SemVer migration runner (`DB_SCHEMA_MIGRATIONS`), `.bak.<ver>` pre-migration snapshot, patch
    rollback tolerance, and `DatabaseVersionError` on major/minor downgrades or pre-`0.3.0` DBs.
  - Domain helpers: `resolve_partner_work_horizon`, `normalize_retirement_spend_mode`,
    `validate_bootstrap_threshold_months` (`decumulation_models.py`), and `resolve_default_aca_benchmark`
    (`tax_engine.py`).
  - Audited defects `P1-01`..`P1-12`, `2A`, `2C`, `3C`: dropped shadow columns, legacy `ebenezer_backup_v1`
    JSON archive migration, `$0` blank-DB defaults, all-or-nothing cash-flow state machine
    (`empty` -> `starting_estimates` -> `register_annualized` -> `register_12m`),
    `missing_retirement_contrib_prompt`, strict working vs. `In Retirement` spending separation,
    per-owner career step-down & sheltered contributions + SSA §403(f) earnings test, unified
    `is_retired == False` with `age >= retirement_age`, `capex_items` `register_linked` orphan
    prevention/healing, `$0` lookback MAGI without `base_spend` substitution, and What-If alignment.
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today

from contextlib import closing
from datetime import timedelta
import json
import logging
from pathlib import Path
import sqlite3
import tomllib

from fastapi.testclient import TestClient
import pytest

import ebenezer
from ebenezer.db import connection as db_conn
from ebenezer.config import (
    APP_VERSION,
    DEFAULT_ACA_BENCHMARK_PREMIUM,
    DEFAULT_ACA_BENCHMARK_SINGLE,
    DEFAULT_SS_ANNUAL_FRA_P1,
    DEFAULT_SS_ANNUAL_FRA_P2,
    InvalidInputError,
    parse_semver,
)
from ebenezer.database import (
    DatabaseVersionError,
    bulk_delete_transactions,
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_capex_item,
    create_transaction,
    delete_transaction,
    export_backup_dict,
    get_db_connection,
    get_system_state,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_capex_items,
    update_capex_item,
    update_user_profile,
)
from ebenezer.finance.decumulation import simulate_retirement_decumulation
from ebenezer.finance.decumulation_models import (
    normalize_retirement_spend_mode,
    resolve_partner_work_horizon,
    validate_bootstrap_threshold_months,
)
from ebenezer.finance.dp_backward_optimizer import run_tube_solve_withdrawal
from ebenezer.finance.lifecycle import compute_lifecycle_telemetry, detect_life_stage
from ebenezer.finance.lifecycle_orchestrator import simulate_lifecycle_trajectories
from ebenezer.finance.stochastic_tax_engine import simulate_stochastic_decumulation_cone
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_SINGLE,
    adjust_ss_benefit_for_claim_age,
    calculate_payable_ss_with_earnings_test,
    resolve_default_aca_benchmark,
)
from ebenezer.main import (
    _QuietRevisionPollAccessFilter,
    app,
    install_uvicorn_access_log_filters,
)
from ebenezer.market_data import ensure_market_data_seeded

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_access_record(
    method: str,
    path: str,
    status: int,
    *,
    as_formatted_msg: bool = False,
) -> logging.LogRecord:
    if as_formatted_msg:
        msg = f'127.0.0.1:54321 - "{method} {path} HTTP/1.1" {status}'
        args = ()
    else:
        msg = '%s - "%s %s HTTP/%s" %d'
        args = ("127.0.0.1:54321", method, path, "1.1", status)
    return logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=args,
        exc_info=None,
    )


def test_uvicorn_revision_poll_access_log_filter_suppresses_200_at_info_and_keeps_debug_and_errors():
    access_logger = logging.getLogger("uvicorn.access")
    orig_level = access_logger.level
    try:
        install_uvicorn_access_log_filters()
        install_uvicorn_access_log_filters()
        matching_filters = [
            f for f in access_logger.filters if isinstance(f, _QuietRevisionPollAccessFilter)
        ]
        assert len(matching_filters) == 1
        flt = matching_filters[0]

        # Default INFO mode: 200 & 304 on GET /api/state/revision and GET /api/progress suppressed
        access_logger.setLevel(logging.INFO)
        for path in (
            "/api/state/revision",
            "/api/state/revision?client=tab1",
            "/api/progress",
            "/api/progress?client=tab1",
        ):
            for status in (200, 304):
                rec_tuple = _make_access_record("GET", path, status, as_formatted_msg=False)
                assert flt.filter(rec_tuple) is False
                assert rec_tuple.levelno == logging.DEBUG
                assert rec_tuple.levelname == "DEBUG"

                rec_str = _make_access_record("GET", path, status, as_formatted_msg=True)
                assert flt.filter(rec_str) is False
                assert rec_str.levelno == logging.DEBUG

        # Errors (>= 400) on /api/state/revision or /api/progress and 200 OK on other routes remain INFO & emitted
        for method, path, status in (
            ("GET", "/api/state/revision", 404),
            ("GET", "/api/state/revision", 500),
            ("GET", "/api/progress", 500),
            ("POST", "/api/state/revision", 200),
            ("POST", "/api/progress", 200),
            ("GET", "/api/dashboard", 200),
        ):
            rec_keep = _make_access_record(method, path, status)
            assert flt.filter(rec_keep) is True
            assert rec_keep.levelno == logging.INFO
            assert rec_keep.levelname == "INFO"

        # DEBUG mode: 200 OK on GET /api/state/revision is emitted at DEBUG level
        access_logger.setLevel(logging.DEBUG)
        rec_dbg = _make_access_record("GET", "/api/state/revision", 200)
        assert flt.filter(rec_dbg) is True
        assert rec_dbg.levelno == logging.DEBUG
        assert rec_dbg.levelname == "DEBUG"
    finally:
        access_logger.setLevel(orig_level)


def test_semver_030_parity_and_db_migration_framework(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Single canonical SemVer (>= 0.10.0) across __init__, config, pyproject.toml, system_state, and backup export
    assert parse_semver(ebenezer.__version__) >= (0, 10, 0)
    assert APP_VERSION == ebenezer.__version__
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in pyproject_data["project"]
    assert "version" in pyproject_data["project"]["dynamic"]
    assert pyproject_data["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "ebenezer.__version__"
    }
    assert parse_semver("0.3.0") == (0, 3, 0)
    assert parse_semver("0.4.0") == (0, 4, 0)
    assert parse_semver("0.5.0") == (0, 5, 0)
    assert parse_semver("0.6.0") == (0, 6, 0)
    assert parse_semver(" 1.12.4 ") == (1, 12, 4)
    for bad_ver in ("", "0.3", "0.3.0.1", "v0.3.0", "0.3.0-beta", "0.-1.0", True, None, 123):
        with pytest.raises(InvalidInputError):
            parse_semver(bad_ver)  # type: ignore[arg-type]

    db_file = tmp_path / "household.db"
    init_database(db_path=db_file)
    sys_st = get_system_state(db_path=db_file)
    assert sys_st["app_version"] == APP_VERSION
    assert export_backup_dict(db_path=db_file)["app_version"] == APP_VERSION

    # Fast-exit when stored_version == APP_VERSION creates zero .bak files
    init_database(db_path=db_file)
    assert list(tmp_path.glob("household.db.bak.*")) == []

    # 2. Multi-step SemVer forward migration (0.10.0 -> 0.11.0 -> 0.12.0) + pre-migration .bak.0.10.0
    with closing(sqlite3.connect(str(db_file))) as sconn:
        sconn.execute("UPDATE system_state SET app_version = '0.10.0', migrated_at = '' WHERE id = 1")
        sconn.commit()
    executed_steps: list[str] = []

    def _mig_0100_to_0110(conn: sqlite3.Connection) -> None:
        executed_steps.append("0.10.0->0.11.0")
        conn.execute("CREATE TABLE mig_probe (step TEXT NOT NULL)")
        conn.execute("INSERT INTO mig_probe (step) VALUES ('0.11.0')")

    def _mig_0110_to_0120(conn: sqlite3.Connection) -> None:
        executed_steps.append("0.11.0->0.12.0")
        conn.execute("INSERT INTO mig_probe (step) VALUES ('0.12.0')")

    # Register out of lexicographic order to verify numeric SemVer sorting (0.11.0 < 0.12.0)
    monkeypatch.setattr(
        db_conn,
        "DB_SCHEMA_MIGRATIONS",
        [
            ("0.12.0", _mig_0110_to_0120),
            ("0.11.0", _mig_0100_to_0110),
        ],
    )
    monkeypatch.setattr(db_conn, "APP_VERSION", "0.12.0")
    init_database(db_path=db_file)

    assert executed_steps == ["0.10.0->0.11.0", "0.11.0->0.12.0"]
    bak_0100 = tmp_path / "household.db.bak.0.10.0"
    assert bak_0100.is_file()
    with closing(sqlite3.connect(str(bak_0100))) as bconn:
        bak_ver = bconn.execute("SELECT app_version FROM system_state WHERE id = 1").fetchone()[0]
        assert bak_ver == "0.10.0"
        bak_tables = {
            r[0]
            for r in bconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "mig_probe" not in bak_tables

    with get_db_connection(db_path=db_file, write=False) as conn:
        st_after = conn.execute(
            "SELECT app_version, migrated_at FROM system_state WHERE id = 1"
        ).fetchone()
        assert st_after["app_version"] == "0.12.0"
        assert str(st_after["migrated_at"]).strip() != ""
        probe_vals = [r[0] for r in conn.execute("SELECT step FROM mig_probe ORDER BY rowid").fetchall()]
        assert probe_vals == ["0.11.0", "0.12.0"]

    # 3. Failed migration step rolls back atomically, preserving prior version & intact .bak
    fail_db = tmp_path / "fail_mig.db"
    monkeypatch.setattr(db_conn, "DB_SCHEMA_MIGRATIONS", [])
    monkeypatch.setattr(db_conn, "APP_VERSION", "0.10.0")
    init_database(db_path=fail_db)

    def _mig_boom(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE transient_table (x INTEGER)")
        raise RuntimeError("Simulated mid-migration failure")

    monkeypatch.setattr(
        db_conn,
        "DB_SCHEMA_MIGRATIONS",
        [("0.11.0", _mig_boom)],
    )
    monkeypatch.setattr(db_conn, "APP_VERSION", "0.11.0")
    with pytest.raises(RuntimeError, match="Simulated mid-migration failure"):
        init_database(db_path=fail_db)

    assert (tmp_path / "fail_mig.db.bak.0.10.0").is_file()
    with closing(sqlite3.connect(str(fail_db))) as fconn:
        assert fconn.execute("SELECT app_version FROM system_state WHERE id = 1").fetchone()[0] == "0.10.0"
        tbls = {r[0] for r in fconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "transient_table" not in tbls

    # 4. Patch-level rollback (0.10.2 -> 0.10.0) succeeds; minor/major downgrade & pre-0.10.0 DBs raise DatabaseVersionError
    monkeypatch.setattr(db_conn, "DB_SCHEMA_MIGRATIONS", [])
    monkeypatch.setattr(db_conn, "APP_VERSION", "0.10.0")
    patch_db = tmp_path / "patch_rollback.db"
    init_database(db_path=patch_db)
    with closing(sqlite3.connect(str(patch_db))) as pconn:
        pconn.execute("UPDATE system_state SET app_version = '0.10.2' WHERE id = 1")
        pconn.commit()
    init_database(db_path=patch_db)
    assert get_system_state(db_path=patch_db)["app_version"] == "0.10.2"
    assert list(tmp_path.glob("patch_rollback.db.bak.*")) == []

    for unsupported_ver in ("0.11.0", "1.0.0", "0.9.0", "0.8.0", "0.7.9", "0.3.0", ""):
        bad_db = tmp_path / f"unsupported_{unsupported_ver or 'blank'}.db"
        init_database(db_path=bad_db)
        with closing(sqlite3.connect(str(bad_db))) as uconn:
            uconn.execute("UPDATE system_state SET app_version = ? WHERE id = 1", (unsupported_ver,))
            uconn.commit()
        with pytest.raises(DatabaseVersionError):
            init_database(db_path=bad_db)


def test_domain_helpers_validation_and_aca_benchmark_scaling(tmp_path: Path):
    # 1. resolve_partner_work_horizon
    h_work = resolve_partner_work_horizon(45, 60, False)
    assert h_work == {
        "effectively_retired": False,
        "working_years_remaining": 15,
        "effective_retirement_age": 60,
        "needs_retirement_age_update": False,
    }
    h_past = resolve_partner_work_horizon(64, 60, False)
    assert h_past == {
        "effectively_retired": False,
        "working_years_remaining": 1,
        "effective_retirement_age": 65,
        "needs_retirement_age_update": True,
    }
    h_ret = resolve_partner_work_horizon(55, 65, True)
    assert h_ret == {
        "effectively_retired": True,
        "working_years_remaining": 0,
        "effective_retirement_age": 55,
        "needs_retirement_age_update": False,
    }
    for bad_args in ((True, 60, False), (45, False, False), (15, 60, False), (45, 130, False), ("45", 60, False)):
        with pytest.raises(InvalidInputError):
            resolve_partner_work_horizon(*bad_args)  # type: ignore[arg-type]

    # 2. normalize_retirement_spend_mode & validate_bootstrap_threshold_months
    assert normalize_retirement_spend_mode("match_current", strict=True) == "match_current"
    assert normalize_retirement_spend_mode(" PLANNED_BUDGET ", strict=True) == "planned_budget"
    assert normalize_retirement_spend_mode("unknown", strict=False) == "match_current"
    for bad_m in ("auto_derived", "", True, None, 123):
        with pytest.raises(InvalidInputError):
            normalize_retirement_spend_mode(bad_m, strict=True)

    for valid_mo in (0, 3, 6, 12):
        assert validate_bootstrap_threshold_months(valid_mo, strict=True) == valid_mo
    assert validate_bootstrap_threshold_months(99, strict=False) == 12
    for bad_mo in (1, 4, -3, True, "12", None, 3.5):
        with pytest.raises(InvalidInputError):
            validate_bootstrap_threshold_months(bad_mo, strict=True)

    # 3. resolve_default_aca_benchmark + unedited scaling in update_user_profile
    assert resolve_default_aca_benchmark(1) == pytest.approx(DEFAULT_ACA_BENCHMARK_SINGLE)
    assert resolve_default_aca_benchmark(2) == pytest.approx(DEFAULT_ACA_BENCHMARK_PREMIUM)
    assert resolve_default_aca_benchmark(4) == pytest.approx(DEFAULT_ACA_BENCHMARK_PREMIUM)
    for bad_hh in (0, -1, True, "2"):
        with pytest.raises(InvalidInputError):
            resolve_default_aca_benchmark(bad_hh)  # type: ignore[arg-type]

    db_aca = tmp_path / "aca_scale.db"
    init_database(db_path=db_aca)
    p0 = get_user_profile(db_path=db_aca)
    assert p0["aca_benchmark_premium"] == pytest.approx(16_800.0)
    assert p0["ss_annual_fra"] == 0.0
    assert p0["spouse_ss_annual_fra"] == 0.0
    assert DEFAULT_SS_ANNUAL_FRA_P1 == 0.0
    assert DEFAULT_SS_ANNUAL_FRA_P2 == 0.0

    p_single = update_user_profile(
        {"filing_status": "single", "has_partner": False, "household_size": 1},
        db_path=db_aca,
    )
    assert p_single["aca_benchmark_premium"] == pytest.approx(8_400.0)

    p_mfj = update_user_profile(
        {"filing_status": "married_filing_jointly", "has_partner": True, "household_size": 2},
        db_path=db_aca,
    )
    assert p_mfj["aca_benchmark_premium"] == pytest.approx(16_800.0)

    # User-customized ACA benchmark is preserved across filing-status changes
    update_user_profile({"aca_benchmark_premium": 11_250.0}, db_path=db_aca)
    p_custom = update_user_profile(
        {"filing_status": "single", "has_partner": False, "household_size": 1},
        db_path=db_aca,
    )
    assert p_custom["aca_benchmark_premium"] == pytest.approx(11_250.0)


def test_dropped_shadow_columns_and_legacy_backup_archive_migration(tmp_path: Path):
    db_file = tmp_path / "clean_030.db"
    init_database(db_path=db_file)

    dropped_cols = {
        "birth_date",
        "spouse_birth_date",
        "employer_plan_bal",
        "spouse_employer_plan_bal",
        "annual_retirement_contrib",
        "annual_income",
        "spouse_annual_income",
        "spend_mode",
        "manual_annual_spend",
    }
    with get_db_connection(db_path=db_file, write=False) as conn:
        sql_cols = {r[1] for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()}
    assert sql_cols.isdisjoint(dropped_cols | {"age", "spouse_age"})

    prof = get_user_profile(db_path=db_file)
    assert dropped_cols.isdisjoint(prof.keys())
    assert isinstance(prof["age"], int)
    assert isinstance(prof["spouse_age"], int)

    # 1. Under clean 0.10.0 baseline, obsolete 0.3.0 keys are ignored (no shadow migration shims)
    base_bk = export_backup_dict(db_path=db_file)
    legacy_day1 = json.loads(json.dumps(base_bk))
    up_d1 = legacy_day1["tables"]["user_profile"][0]
    for new_k in (
        "retirement_spend_mode",
        "planned_retirement_spend",
        "bootstrap_threshold_months",
        "starting_net_pay_annual",
        "starting_trad_contrib_annual",
        "starting_roth_hsa_contrib_annual",
        "starting_spending_annual",
        "joint_paycheck_p1_share_pct",
        "birth_year",
        "spouse_birth_year",
    ):
        up_d1.pop(new_k, None)
    up_d1.update(
        {
            "birth_date": "1981-04-15",
            "spouse_birth_date": "1983-09-20",
            "spend_mode": "manual_override",
            "manual_annual_spend": 64_000.0,
            "annual_income": 90_000.0,
            "spouse_annual_income": 60_000.0,
            "annual_retirement_contrib": 25_000.0,
            "employer_plan_bal": 120_000.0,
            "spouse_employer_plan_bal": 80_000.0,
        }
    )
    day1_db = tmp_path / "ignored_legacy_day1.db"
    import_backup_dict(legacy_day1, db_path=day1_db)
    p_d1 = get_user_profile(db_path=day1_db)
    curr_yr = eastern_today().year
    assert p_d1["birth_year"] == curr_yr - 48
    assert p_d1["spouse_birth_year"] == curr_yr - 46
    assert p_d1["starting_net_pay_annual"] == 0.0
    assert p_d1["starting_trad_contrib_annual"] == 0.0
    assert p_d1["starting_roth_hsa_contrib_annual"] == 0.0
    assert p_d1["starting_spending_annual"] == 0.0
    assert p_d1["planned_retirement_spend"] == 0.0
    assert p_d1["retirement_spend_mode"] == "match_current"

    # 2. Canonical 0.10.0 starting_* and planned_retirement_spend fields round-trip losslessly
    canonical_bk = json.loads(json.dumps(base_bk))
    canonical_bk["tables"]["user_profile"][0].update(
        {
            "birth_year": 1981,
            "spouse_birth_year": 1983,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 72_000.0,
            "starting_net_pay_annual": 150_000.0,
            "starting_trad_contrib_annual": 25_000.0,
            "starting_spending_annual": 64_000.0,
            "joint_paycheck_p1_share_pct": 60.0,
        }
    )
    reg_imp_db = tmp_path / "canonical_0100.db"
    import_backup_dict(canonical_bk, db_path=reg_imp_db)
    p_reg = get_user_profile(db_path=reg_imp_db)
    assert p_reg["birth_year"] == 1981
    assert p_reg["spouse_birth_year"] == 1983
    assert p_reg["retirement_spend_mode"] == "planned_budget"
    assert p_reg["planned_retirement_spend"] == pytest.approx(72_000.0)
    assert p_reg["starting_net_pay_annual"] == pytest.approx(150_000.0)
    assert p_reg["starting_trad_contrib_annual"] == pytest.approx(25_000.0)
    assert p_reg["starting_spending_annual"] == pytest.approx(64_000.0)
    assert p_reg["joint_paycheck_p1_share_pct"] == pytest.approx(60.0)


def test_all_or_nothing_cashflow_state_machine_and_missing_contrib_prompt(tmp_path: Path):
    db_file = tmp_path / "state_machine.db"
    init_database(db_path=db_file)
    today = eastern_today()
    cur_yr = today.year

    # Step 1: Brand-new blank DB -> cash_flow_source == "empty", $0 spend (zero $96k fallback!)
    cf_empty = compute_register_cash_flow_telemetry(db_path=db_file, reference_date=today.isoformat())
    assert cf_empty["cash_flow_source"] == "empty"
    assert cf_empty["core_annual_spend"] == 0.0
    assert cf_empty["effective_annual_income"] == 0.0

    # Step 2: Configure Starting Estimates (bootstrap_threshold_months = 6) + open workplace 401(k)
    update_user_profile(
        {
            "birth_year": cur_yr - 40,
            "retirement_age": 60,
            "is_retired": False,
            "has_partner": False,
            "filing_status": "single",
            "household_size": 1,
            "bootstrap_threshold_months": 6,
            "starting_net_pay_annual": 120_000.0,
            "starting_trad_contrib_annual": 20_000.0,
            "starting_roth_hsa_contrib_annual": 6_000.0,
            "starting_spending_annual": 60_000.0,
        },
        db_path=db_file,
    )
    chk = create_account("Checking", "checking", owner="person_1", db_path=db_file)
    w401k = create_account(
        "Workplace 401(k)",
        "traditional",
        owner="person_1",
        is_employer_plan=True,
        db_path=db_file,
    )
    create_transaction(
        w401k["id"],
        (today - timedelta(days=300)).isoformat(),
        "Opening 401k",
        150_000.0,
        tx_type="opening_cash",
        category="opening",
        db_path=db_file,
    )

    cf_boot = compute_register_cash_flow_telemetry(db_path=db_file, reference_date=today.isoformat())
    assert cf_boot["cash_flow_source"] == "starting_estimates"
    assert cf_boot["bootstrap_eligible"] is True
    assert cf_boot["inflow_breakdown"]["earned_income"] == pytest.approx(120_000.0)
    assert cf_boot["inflow_breakdown"]["external_retirement_contributions_12m"] == pytest.approx(26_000.0)
    assert cf_boot["core_annual_spend"] == pytest.approx(60_000.0)
    assert cf_boot["missing_retirement_contrib_prompt"] is None

    # Retired household under starting_estimates zeroes out starting retirement contributions
    cf_boot_retired = compute_register_cash_flow_telemetry(
        db_path=db_file,
        reference_date=today.isoformat(),
        profile={**get_user_profile(db_path=db_file), "is_retired": True},
    )
    assert cf_boot_retired["cash_flow_source"] == "starting_estimates"
    assert cf_boot_retired["auto_trad_contrib_12m"] == 0.0
    assert cf_boot_retired["auto_roth_hsa_contrib_12m"] == 0.0
    assert cf_boot_retired["inflow_breakdown"]["external_retirement_contributions_12m"] == 0.0

    # Step 3: Add 2 months (60 days < 180 threshold_days) of bank statements -> STILL all-or-nothing starting_estimates!
    create_transaction(
        chk["id"],
        (today - timedelta(days=59)).isoformat(),
        "Payroll 1",
        8_000.0,
        tx_type="cash_in",
        category="salary",
        db_path=db_file,
    )
    create_transaction(
        chk["id"],
        (today - timedelta(days=59)).isoformat(),
        "Rent 1",
        -3_500.0,
        tx_type="cash_out",
        category="housing",
        db_path=db_file,
    )
    cf_still_boot = compute_register_cash_flow_telemetry(db_path=db_file, reference_date=today.isoformat())
    assert cf_still_boot["cash_flow_source"] == "starting_estimates"
    assert cf_still_boot["inflow_breakdown"]["earned_income"] == pytest.approx(120_000.0)
    assert cf_still_boot["core_annual_spend"] == pytest.approx(60_000.0)

    # Step 4: Add a statement at 199 days ago (span_days == 200 >= 180, < 350) -> switches ALL-OR-NOTHING to register_annualized!
    # Also note w401k has $0 12m contributions -> missing_retirement_contrib_prompt MUST fire (zero fallback to starting_trad_contrib!)
    create_transaction(
        chk["id"],
        (today - timedelta(days=199)).isoformat(),
        "Payroll Early",
        8_000.0,
        tx_type="cash_in",
        category="salary",
        db_path=db_file,
    )
    create_transaction(
        chk["id"],
        (today - timedelta(days=199)).isoformat(),
        "Rent Early",
        -3_500.0,
        tx_type="cash_out",
        category="housing",
        db_path=db_file,
    )
    cf_ann = compute_register_cash_flow_telemetry(db_path=db_file, reference_date=today.isoformat())
    expected_scale = 365.25 / 200.0
    assert cf_ann["cash_flow_source"] == "register_annualized"
    assert cf_ann["bootstrap_eligible"] is False
    assert cf_ann["annualization_factor"] == pytest.approx(expected_scale, rel=1e-5)
    assert cf_ann["inflow_breakdown"]["earned_income"] == pytest.approx(16_000.0 * expected_scale, abs=0.05)
    assert cf_ann["core_annual_spend"] == pytest.approx(7_000.0 * expected_scale, abs=0.05)
    assert cf_ann["inflow_breakdown"]["external_retirement_contributions_12m"] == 0.0
    prompt = cf_ann["missing_retirement_contrib_prompt"]
    assert prompt is not None
    assert prompt["prompt_type"] == "missing_workplace_contributions"
    assert prompt["accounts"][0]["account_id"] == w401k["id"]

    # Step 5: Record payroll 401(k) contribution + extend span to 355 days (>= 350) -> register_12m & prompt clears!
    create_transaction(
        w401k["id"],
        (today - timedelta(days=354)).isoformat(),
        "401k Deferral",
        15_000.0,
        tx_type="cash_in",
        category="contribution",
        db_path=db_file,
    )
    cf_12m = compute_register_cash_flow_telemetry(db_path=db_file, reference_date=today.isoformat())
    assert cf_12m["cash_flow_source"] == "register_12m"
    assert cf_12m["annualization_factor"] == 1.0
    assert cf_12m["inflow_breakdown"]["earned_income"] == pytest.approx(16_000.0)
    assert cf_12m["inflow_breakdown"]["external_retirement_contributions_12m"] == pytest.approx(15_000.0)
    assert cf_12m["core_annual_spend"] == pytest.approx(7_000.0)
    assert cf_12m["missing_retirement_contrib_prompt"] is None


def test_working_vs_retirement_spend_separation_staggered_owners_and_work_horizon(tmp_path: Path):
    db_file = tmp_path / "staggered_scope.db"
    init_database(db_path=db_file)
    ensure_market_data_seeded(db_path=db_file)
    today = eastern_today()
    cur_yr = today.year

    # Couple with staggered retirements:
    # - Person 1: age 63, Work status == Working, but stale retirement_age == 60 -> effective_retirement_age == 64 (1 working yr: Year 0!)
    #   Also claims SS at 62 ($36k FRA -> $25.2k gross), earning $33,360 net ($44,480 gross -> $10k SSA §403(f) withholding!)
    # - Person 2: age 58, Work status == Working, retirement_age == 61 (3 working yrs: Years 0, 1, 2!)
    #   Earns $80,000 net in person_2 checking + $15,000 person_2 403(b) + $7,000 person_2 Roth IRA!
    # - Current register spend == $90,000/yr; Planned retirement budget == $55,000/yr!
    update_user_profile(
        {
            "birth_year": cur_yr - 63,
            "retirement_age": 60,  # <= current age 63 while is_retired == False (P1-12!)
            "plan_end_age": 80,
            "is_retired": False,
            "ss_annual_fra": 36_000.0,
            "ss_claim_age": 62,
            "has_partner": True,
            "spouse_birth_year": cur_yr - 58,
            "spouse_retirement_age": 61,
            "spouse_plan_end_age": 80,
            "spouse_is_retired": False,
            "spouse_ss_annual_fra": 24_000.0,
            "spouse_ss_claim_age": 67,
            "filing_status": FILING_STATUS_MARRIED_JOINT,
            "household_size": 2,
            "state": "FL",
            "state_tax_rate": 0.0,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 55_000.0,
            "swr_target_pct": 4.0,
            "inflation_rate": 0.0,
            "mc_runs": 50,
        },
        db_path=db_file,
    )

    chk_p1 = create_account("P1 Checking", "checking", owner="person_1", db_path=db_file)
    chk_p2 = create_account("P2 Checking", "checking", owner="person_2", db_path=db_file)
    trad_p1 = create_account(
        "P1 401k", "traditional", owner="person_1", is_employer_plan=True, db_path=db_file
    )
    trad_p2 = create_account(
        "P2 403b", "traditional", owner="person_2", is_employer_plan=True, db_path=db_file
    )
    roth_p2 = create_account("P2 Roth", "roth", owner="person_2", db_path=db_file)
    tax_j = create_account("Joint Taxable", "taxable", owner="joint", db_path=db_file)

    d_open = (today - timedelta(days=360)).isoformat()
    d_early = (today - timedelta(days=355)).isoformat()
    d_rec = (today - timedelta(days=15)).isoformat()

    create_transaction(trad_p1["id"], d_open, "Open P1 401k", 300_000.0, tx_type="opening_cash", category="opening", db_path=db_file)
    create_transaction(trad_p2["id"], d_open, "Open P2 403b", 200_000.0, tx_type="opening_cash", category="opening", db_path=db_file)
    create_transaction(roth_p2["id"], d_open, "Open P2 Roth", 100_000.0, tx_type="opening_cash", category="opening", db_path=db_file)
    create_transaction(tax_j["id"], d_open, "Open Taxable", 250_000.0, tx_type="opening_cash", category="opening", db_path=db_file)

    # Register cash flows (>= 350 days span -> register_12m)
    create_transaction(chk_p1["id"], d_early, "P1 Salary", 33_360.0, tx_type="cash_in", category="salary", db_path=db_file)
    create_transaction(chk_p2["id"], d_rec, "P2 Salary", 80_000.0, tx_type="cash_in", category="salary", db_path=db_file)
    create_transaction(chk_p1["id"], d_rec, "Living Spend", -90_000.0, tx_type="cash_out", category="housing", db_path=db_file)
    create_transaction(trad_p1["id"], d_rec, "P1 401k Deferral", 20_000.0, tx_type="cash_in", category="contribution", db_path=db_file)
    create_transaction(trad_p2["id"], d_rec, "P2 403b Deferral", 15_000.0, tx_type="cash_in", category="contribution", db_path=db_file)
    create_transaction(roth_p2["id"], d_rec, "P2 Roth Deferral", 7_000.0, tx_type="cash_in", category="contribution", db_path=db_file)

    prof = get_user_profile(db_path=db_file)
    buckets = compute_portfolio_buckets(db_path=db_file)
    cf = compute_register_cash_flow_telemetry(db_path=db_file, reference_date=today.isoformat())

    # Overview reflects current working reality ($90,000 spend, zero phantom savings from $55k retirement budget!)
    assert cf["cash_flow_source"] == "register_12m"
    assert cf["reg_earned_p1_12m"] == pytest.approx(33_360.0)
    assert cf["reg_earned_p2_12m"] == pytest.approx(80_000.0)
    assert cf["auto_trad_contrib_p1_12m"] == pytest.approx(20_000.0)
    assert cf["auto_trad_contrib_p2_12m"] == pytest.approx(15_000.0)
    assert cf["auto_roth_hsa_contrib_p2_12m"] == pytest.approx(7_000.0)
    assert cf["core_annual_spend"] == pytest.approx(90_000.0)
    assert cf["annual_savings"] == pytest.approx(33_360.0 + 80_000.0 + 42_000.0 - 90_000.0, abs=0.05)

    # detect_life_stage & simulate_lifecycle_trajectories agree P1 is working today (effective_retirement_age = 64)
    stage_info = detect_life_stage(
        age=prof["age"],
        retirement_age=prof["retirement_age"],
        is_retired=prof["is_retired"],
        has_partner=prof["has_partner"],
        spouse_age=prof["spouse_age"],
        spouse_retirement_age=prof["spouse_retirement_age"],
        spouse_is_retired=prof["spouse_is_retired"],
        birth_year=prof["birth_year"],
        spouse_birth_year=prof["spouse_birth_year"],
    )
    assert stage_info["is_retired_plan"] is False
    assert stage_info["years_to_retirement"] == 3  # until both retired (P2 retires in 3 yrs at 61)

    lc_res = simulate_lifecycle_trajectories(
        profile={**prof, "cash_percent_cash": 0.0},
        buckets=buckets,
        base_annual_spend=cf["core_annual_spend"],
        capex_schedule=[],
        real_return=0.0,
        volatility=0.10,
        working_real_return=0.0,
        enable_roth_conversions=False,
        mc_runs=25,
        current_year=cur_yr,
        cash_flow=cf,
    )
    r0, r1, r2, r3 = lc_res.trajectory_rows[:4]

    # Year 0 (P1 age 63 working, P2 age 58 working):
    # - Working spend is $90,000 (NOT $55,000 planned_retirement_spend!)
    # - P1 SS earnings test evaluates ONLY P1's $33,360 net ($44,480 gross -> $10k withheld), NOT P2's $80k!
    gross_62 = adjust_ss_benefit_for_claim_age(36_000.0 / 12.0, claim_age=62) * 12.0
    expected_p1_ss_w = calculate_payable_ss_with_earnings_test(
        gross_62, 63, 62, earned_income=(33_360.0 / 0.75)
    )
    assert r0.target_spend == pytest.approx(90_000.0)
    assert r0.ss_income == pytest.approx(expected_p1_ss_w, abs=0.05)
    assert r0.pre_tax_contrib == pytest.approx(35_000.0)
    assert r0.roth_contrib == pytest.approx(7_000.0)
    assert r0.trad_primary_bal - r0.start_trad_primary_bal == pytest.approx(20_000.0, abs=0.05)
    assert r0.trad_younger_bal - r0.start_trad_younger_bal == pytest.approx(15_000.0, abs=0.05)

    # Years 1 & 2 (P1 age 64..65 RETIRED; P2 age 59..60 STILL WORKING):
    # - P1's $33,360 salary and $20,000 401k stop; P1 now receives 100% of gross_62 SS ($0 own wages!)
    # - P2's $80,000 salary, $15,000 403b, and $7,000 Roth continue undisturbed!
    # - Working spend remains $90,000 while P2 is still working!
    for rk in (r1, r2):
        assert rk.target_spend == pytest.approx(90_000.0)
        assert rk.ss_income == pytest.approx(gross_62, abs=0.05)
        assert rk.pre_tax_contrib == pytest.approx(15_000.0)
        assert rk.roth_contrib == pytest.approx(7_000.0)
        assert rk.trad_primary_bal - rk.start_trad_primary_bal == pytest.approx(0.0, abs=0.05)
        assert rk.trad_younger_bal - rk.start_trad_younger_bal == pytest.approx(15_000.0, abs=0.05)

    # Year 3 (P1 age 66, P2 age 61 — BOTH RETIRED):
    # - Planned retirement budget ($55,000/yr) takes effect immediately upon full retirement!
    assert r3.target_spend == pytest.approx(55_000.0, abs=0.05)
    assert r3.pre_tax_contrib == 0.0
    assert r3.roth_contrib == 0.0

    # Lifecycle Target FI nest egg sizes off $55,000 / 4% == $1,375,000, while working savings stays $65,360
    dec_ui = simulate_retirement_decumulation(
        profile=prof,
        buckets=buckets,
        base_annual_spend=cf["core_annual_spend"],
        capex_schedule=[],
        real_return=0.04,
        volatility=0.10,
        mc_runs=25,
        cash_flow=cf,
    )
    tel = compute_lifecycle_telemetry(
        profile=prof,
        buckets=buckets,
        cash_flow=cf,
        real_return=0.04,
        volatility=0.10,
        decumulation=dec_ui,
    )
    assert tel["accumulation_calculators"]["time_to_fi"]["target_fi_number"] == pytest.approx(
        55_000.0 / 0.04, abs=0.05
    )


def test_capex_orphan_prevention_zero_magi_lookback_and_what_if_alignment(
    empty_db_path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    today = eastern_today()
    cur_yr = today.year

    # 1. CapEx register_linked validation & transaction-delete orphan healing
    with pytest.raises(ValueError, match="register_linked"):
        create_capex_item(
            name="Unlinked Orphan Attempt",
            origin_type="register_linked",
            cost=-25_000.0,
            start_year=cur_yr,
            linked_transaction_id=None,
            db_path=empty_db_path,
        )

    planned_item = create_capex_item(
        name="Planned Kitchen",
        origin_type="planned_future",
        cost=-40_000.0,
        start_year=cur_yr + 2,
        db_path=empty_db_path,
    )
    with pytest.raises(ValueError, match="register_linked"):
        update_capex_item(
            planned_item["id"],
            {"origin_type": "register_linked"},
            db_path=empty_db_path,
        )

    chk = create_account("Checking", "checking", owner="person_1", db_path=empty_db_path)
    roof_tx = create_transaction(
        chk["id"],
        (today - timedelta(days=30)).isoformat(),
        "Roof Replacement",
        -30_000.0,
        tx_type="cash_out",
        category="capex",
        recurrence_years=20,
        db_path=empty_db_path,
    )
    linked_items = [c for c in list_capex_items(db_path=empty_db_path) if c["linked_transaction_id"] == roof_tx["id"]]
    assert len(linked_items) == 1
    assert linked_items[0]["origin_type"] == "register_linked"

    delete_transaction(roof_tx["id"], db_path=empty_db_path)
    healed_item = next(c for c in list_capex_items(db_path=empty_db_path) if c["id"] == linked_items[0]["id"])
    assert healed_item["linked_transaction_id"] is None
    assert healed_item["origin_type"] == "pre_existing_asset"

    hvac_tx = create_transaction(
        chk["id"],
        (today - timedelta(days=20)).isoformat(),
        "HVAC System",
        -18_000.0,
        tx_type="cash_out",
        category="capex",
        recurrence_years=15,
        db_path=empty_db_path,
    )
    hvac_item_id = next(
        c["id"] for c in list_capex_items(db_path=empty_db_path) if c["linked_transaction_id"] == hvac_tx["id"]
    )
    bulk_delete_transactions([hvac_tx["id"]], db_path=empty_db_path)
    healed_bulk = next(c for c in list_capex_items(db_path=empty_db_path) if c["id"] == hvac_item_id)
    assert healed_bulk["linked_transaction_id"] is None
    assert healed_bulk["origin_type"] == "pre_existing_asset"

    # 2. Explicit 0.0 prior_2yr_magi & prior_1yr_magi NEVER falls back to $300,000 target_spend!
    dp_zero_lb = run_tube_solve_withdrawal(
        trad_bal=0.0,
        roth_bal=2_000_000.0,
        cash_bal=1_000_000.0,
        taxable_basis_pct=100.0,
        target_spend=300_000.0,
        retirement_age=65,
        final_age=69,
        real_return=0.0,
        ss_benefit=0.0,
        ss_benefit_start_age=67,
        household_size=1,
        state="FL",
        filing_status=FILING_STATUS_SINGLE,
        market_premium=0.0,
        state_tax_rate=0.0,
        current_year=cur_yr,
        do_conversions=False,
        prior_2yr_magi=0.0,
        prior_1yr_magi=0.0,
        cash_percent_cash=0.0,
        birth_year=cur_yr - 65,
    )
    for yr_idx in (0, 1):
        assert dp_zero_lb[yr_idx].irmaa_cost == 0.0

    cone_zero_lb = simulate_stochastic_decumulation_cone(
        trad_bal=0.0,
        roth_bal=2_000_000.0,
        cash_bal=1_000_000.0,
        taxable_basis_pct=100.0,
        base_spend=300_000.0,
        retirement_age=65,
        final_age=69,
        real_return=0.0,
        volatility=0.0,
        ss_benefit=0.0,
        household_size=1,
        state="FL",
        filing_status=FILING_STATUS_SINGLE,
        state_tax_rate=0.0,
        runs=10,
        start_year=cur_yr,
        prior_2yr_magi=0.0,
        prior_1yr_magi=0.0,
        birth_year=cur_yr - 65,
    )
    assert cone_zero_lb.p50[1] == pytest.approx(3_000_000.0 - 300_000.0 - 2_434.80, abs=1.0)

    # 3. What-If partnered plan_end_age + register-backed net_take_home_pay apply safety
    wi_db = tmp_path / "what_if_partner.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(wi_db))
    init_database(db_path=wi_db)
    ensure_market_data_seeded(db_path=wi_db)
    update_user_profile(
        {
            "birth_year": cur_yr - 48,
            "spouse_birth_year": cur_yr - 46,
            "retirement_age": 58,
            "spouse_retirement_age": 58,
            "plan_end_age": 95,
            "spouse_plan_end_age": 95,
            "is_retired": False,
            "spouse_is_retired": False,
            "has_partner": True,
            "filing_status": FILING_STATUS_MARRIED_JOINT,
            "mc_runs": 50,
        },
        db_path=wi_db,
    )
    j_chk = create_account("Joint Checking", "checking", owner="joint", db_path=wi_db)
    create_transaction(
        j_chk["id"],
        (today - timedelta(days=355)).isoformat(),
        "Annual Payroll",
        150_000.0,
        tx_type="cash_in",
        category="salary",
        db_path=wi_db,
    )
    create_transaction(
        j_chk["id"],
        (today - timedelta(days=20)).isoformat(),
        "Annual Spend",
        -80_000.0,
        tx_type="cash_out",
        category="housing",
        db_path=wi_db,
    )

    with TestClient(app) as client:
        wi_eval = client.post(
            "/api/projections/what-if",
            json={"net_take_home_pay": 190_000.0, "plan_end_age": 88},
        )
        assert wi_eval.status_code == 200
        wj = wi_eval.json()
        assert wj["what_if"]["real"]["accumulation"]["annual_savings"] == pytest.approx(110_000.0, abs=1.0)
        assert wj["applied_profile_updates"]["plan_end_age"] == 88
        assert wj["applied_profile_updates"]["spouse_plan_end_age"] == 86
        assert any("register" in n.lower() for n in wj["persistence_notes"])

        apply_res = client.post(
            "/api/projections/what-if/apply",
            json={"net_take_home_pay": 190_000.0, "plan_end_age": 88},
        )
        assert apply_res.status_code == 200
        aj = apply_res.json()
        assert aj["user_profile"]["plan_end_age"] == 88
        assert aj["user_profile"]["spouse_plan_end_age"] == 86
        assert aj["user_profile"]["starting_net_pay_annual"] == 0.0
        assert any("register" in n.lower() for n in aj["persistence_notes"])


def test_sankey_parent_rollups_conservation_caps_and_sql_parent_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies Wave 1 Item 4 backend invariants:
      1. `_build_sankey_period_payload` (via both dashboard `sankey_by_period` and `GET /api/overview/sankey`)
         emits `rollup_categories` and `rollup_views` (`5, 8, 12, 15`) with cent-exact conservation
         (`Σ rollup_categories == Σ categories`, `Σ sources == Σ destinations`).
      2. Mixed direct parent + child categories (`"insurance"` + `"insurance:medical"` + `"insurance:auto"`)
         roll up cleanly into `"insurance"` with `has_subcategories=True`, `filter_category="parent:insurance"`,
         sorted `subcategories`, and child/parent `annual_max_dollars` cap breach propagation.
      3. `query_transactions(category="parent:insurance")` and `GET /api/transactions?category=parent:insurance`
         match exact `"insurance"` and `"insurance:*"` across non-split and split legs while excluding
         `"insurances"` prefix collisions and non-retirement paired split transfers (`ts.transfer_account_id IS NOT NULL`).
    """
    from ebenezer.db.categories_and_payees import upsert_category_rule
    from ebenezer.db.transactions import query_transactions
    from ebenezer.finance.date_utils import user_today

    db = tmp_path / "sankey_rollup.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db))
    init_database(db_path=db)

    today = user_today()
    d_early = (today - timedelta(days=340)).isoformat()
    d_mid = (today - timedelta(days=60)).isoformat()
    d_recent = (today - timedelta(days=15)).isoformat()

    chk = create_account("Operating Checking", "checking", owner="person_1", db_path=db)
    sav = create_account("Emergency Savings", "savings", owner="person_1", db_path=db)
    ira = create_account("Traditional IRA", "traditional", owner="person_1", db_path=db)

    # Income inflow so spans >= 12 months
    create_transaction(
        chk["id"], d_early, "Employer Payroll", 120_000.00, tx_type="cash_in", category="salary", db_path=db
    )
    # Mixed Insurance + Insurance: medical + Insurance: auto + prefix decoy "insurances"
    tx_ins_root = create_transaction(
        chk["id"], d_mid, "Umbrella Policy", -1_200.35, tx_type="cash_out", category="insurance", db_path=db
    )
    tx_ins_med = create_transaction(
        chk["id"], d_mid, "Health Plan Premium", -6_200.40, tx_type="cash_out", category="insurance:medical", db_path=db
    )
    tx_ins_auto = create_transaction(
        chk["id"], d_recent, "Auto Carrier", -2_199.25, tx_type="cash_out", category="insurance:auto", db_path=db
    )
    tx_decoy = create_transaction(
        chk["id"], d_recent, "Prefix Decoy", -333.33, tx_type="cash_out", category="insurances", db_path=db
    )
    tx_groc = create_transaction(
        chk["id"], d_recent, "Local Market", -1_850.10, tx_type="cash_out", category="groceries", db_path=db
    )
    create_transaction(
        chk["id"], d_recent, "IRS Estimated Tax", -4_500.00, tx_type="cash_out", category="taxes", db_path=db
    )

    # Split row with an `insurance:dental` leg -> MUST match `parent:insurance`
    tx_split_ins = create_transaction(
        chk["id"],
        d_recent,
        "Multi Benefit Debit",
        -450.00,
        tx_type="cash_out",
        category="split",
        splits=[
            {"amount": -150.00, "category": "insurance:dental", "memo": "Dental premium"},
            {"amount": -300.00, "category": "dining:restaurants", "memo": "Team dinner"},
        ],
        db_path=db,
    )

    # Split row with a paired transfer leg -> paired non-retirement split transfer MUST NOT match
    tx_split_xfer = create_transaction(
        chk["id"],
        d_recent,
        "Split With Savings Transfer",
        -600.00,
        tx_type="cash_out",
        category="split",
        splits=[
            {"amount": -200.00, "category": "groceries", "memo": "Food"},
            {"amount": -400.00, "category": "transfer", "transfer_account_id": sav["id"], "memo": "Sweep"},
        ],
        db_path=db,
    )

    # Retirement RMD split transfer leg (`transfer_account_id != NULL`, `category='rmd'`) -> `parent:rmd` MUST match
    create_transaction(
        ira["id"], d_early, "Opening IRA Cash", 50_000.00, tx_type="opening_cash", category="opening", db_path=db
    )
    tx_split_rmd = create_transaction(
        ira["id"],
        d_recent,
        "IRA RMD With Tax Split",
        -5_000.00,
        tx_type="cash_out",
        category="split",
        splits=[
            {"amount": -4_000.00, "category": "rmd", "transfer_account_id": chk["id"], "memo": "Net RMD to checking"},
            {"amount": -1_000.00, "category": "taxes", "memo": "Federal withholding"},
        ],
        db_path=db,
    )

    # Subcategory cap breach (`insurance:auto` > $1,500) with no parent cap yet -> propagates to `insurance` rollup!
    upsert_category_rule("insurance:auto", "essential", annual_max_dollars=1_500.00, db_path=db)

    with TestClient(app) as client:
        dash = client.get("/api/dashboard").json()
        sankey_12m = dash["widgets"]["cash_flow_run_rate"]["sankey_by_period"]["last_12m"]
        custom_sankey = client.get(
            f"/api/overview/sankey?start_date={sankey_12m['start_date']}&end_date={sankey_12m['end_date']}"
        ).json()

        for sk in (sankey_12m, custom_sankey):
            cat_sum = round(sum(float(c["amount"]) for c in sk["categories"]), 2)
            rollup_sum = round(sum(float(r["amount"]) for r in sk["rollup_categories"]), 2)
            assert rollup_sum == cat_sum

            for views_key in ("views", "rollup_views"):
                for top_k in ("5", "8", "12", "15"):
                    v = sk[views_key][top_k]
                    src_sum = round(sum(float(s["amount"]) for s in v["sources"]), 2)
                    dst_sum = round(sum(float(d["amount"]) for d in v["destinations"]), 2)
                    assert src_sum == dst_sum == round(float(v["hub_total"]), 2)

            by_parent = {r["category_key"]: r for r in sk["rollup_categories"]}
            ins_rollup = by_parent["insurance"]
            # 1200.35 + 6200.40 + 2199.25 + 150.00 = 9750.00
            assert ins_rollup["amount"] == pytest.approx(9_750.00, abs=0.005)
            assert ins_rollup["has_subcategories"] is True
            assert ins_rollup["filter_category"] == "parent:insurance"
            assert [s["category_key"] for s in ins_rollup["subcategories"]] == [
                "insurance:medical",
                "insurance:auto",
                "insurance",
                "insurance:dental",
            ]
            # Child `insurance:auto` ($2,199.25 vs ~$1,500.00 cap) surfaces on Top-level rollup!
            child_auto = next(c for c in sk["categories"] if c["category_key"] == "insurance:auto")
            assert ins_rollup["is_over_max"] is True
            assert ins_rollup["over_max_dollars"] == child_auto["over_max_dollars"]

            groc_rollup = by_parent["groceries"]
            assert groc_rollup["has_subcategories"] is False
            assert groc_rollup["subcategories"] == []
            assert groc_rollup["filter_category"] == "groceries"

        s12_ins = next(r for r in sankey_12m["rollup_categories"] if r["category_key"] == "insurance")
        assert s12_ins["over_max_dollars"] == pytest.approx(699.25, abs=0.01)

        # Now add a tighter parent cap on `insurance` ($8,000 -> parent own breach > child breach)
        upsert_category_rule("insurance", "essential", annual_max_dollars=8_000.00, db_path=db)
        sk_parent_cap = client.get(
            f"/api/overview/sankey?start_date={sankey_12m['start_date']}&end_date={sankey_12m['end_date']}"
        ).json()
        ins_after = next(r for r in sk_parent_cap["rollup_categories"] if r["category_key"] == "insurance")
        assert ins_after["annual_max_dollars"] == 8_000.00
        assert ins_after["over_max_dollars"] == pytest.approx(
            round(9_750.00 - float(ins_after["period_max_dollars"]), 2), abs=0.01
        )
        assert ins_after["is_over_max"] is True

        # SQL `parent:insurance` filter matches exact + colon-children + split leg, excluding `insurances` & paired xfers
        q_ins = query_transactions(category="parent:insurance", limit=500, db_path=db)
        matched_ids = {int(t["id"]) for t in q_ins["transactions"]}
        assert matched_ids == {
            int(tx_ins_root["id"]),
            int(tx_ins_med["id"]),
            int(tx_ins_auto["id"]),
            int(tx_split_ins["id"]),
        }
        assert int(tx_decoy["id"]) not in matched_ids
        assert int(tx_groc["id"]) not in matched_ids
        assert int(tx_split_xfer["id"]) not in matched_ids

        api_q = client.get("/api/transactions?category=parent:insurance&limit=500").json()
        assert {int(t["id"]) for t in api_q["transactions"]} == matched_ids

        csv_text = client.get("/api/export/transactions.csv?category=parent:insurance").text
        assert "Umbrella Policy" in csv_text
        assert "Health Plan Premium" in csv_text
        assert "Auto Carrier" in csv_text
        assert "Multi Benefit Debit" in csv_text
        assert "Prefix Decoy" not in csv_text

        # `parent:rmd` matches paired retirement distribution split leg
        q_rmd = query_transactions(category="parent:rmd", limit=500, db_path=db)
        assert int(tx_split_rmd["id"]) in {int(t["id"]) for t in q_rmd["transactions"]}


def test_permanent_core_annual_spend_with_ongoing_capex_delta_and_debt_interest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies `cash_flow_run_rate.permanent_core_annual_spend` when `active_ongoing_spend_delta > 0`
    and `temporary_debt_interest_12m > 0`:
      1. With an open negative-balance `loan` account, `permanent_core_annual_spend` excludes
         `amortized_capex_annual`, `active_ongoing_spend_delta`, AND `temporary_debt_interest_12m`.
      2. With `$0` liabilities (after paying off the loan to `$0.00`), `permanent_core_annual_spend`
         equals `core_annual_spend` (still excluding `active_ongoing_spend_delta` and
         `amortized_capex_annual`, without subtracting trailing `temporary_debt_interest_12m`).
    """
    db = tmp_path / "perm_core_spend.db"
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db))
    init_database(db_path=db)
    ensure_market_data_seeded(db_path=db)

    today = eastern_today()
    cur_yr = today.year
    d_open = (today - timedelta(days=370)).isoformat()
    d_early = (today - timedelta(days=355)).isoformat()
    d_recent = (today - timedelta(days=15)).isoformat()

    chk = create_account("Household Checking", "checking", owner="person_1", db_path=db)
    loan = create_account("Auto Loan", "loan", owner="person_1", apy_yield=0.06, db_path=db)

    create_transaction(
        chk["id"], d_open, "Opening Cash", 100_000.0, tx_type="opening_cash", category="opening", db_path=db
    )
    create_transaction(
        loan["id"], d_open, "Opening Loan", -25_000.0, tx_type="opening_cash", category="opening", db_path=db
    )
    create_transaction(
        chk["id"], d_early, "Annual Salary", 120_000.0, tx_type="cash_in", category="salary", db_path=db
    )
    create_transaction(
        chk["id"], d_recent, "Household Living", -50_000.0, tx_type="cash_out", category="housing", db_path=db
    )
    create_transaction(
        loan["id"],
        d_recent,
        "Auto Loan Interest Charge",
        -1_500.0,
        tx_type="cash_out",
        category="interest_expense",
        db_path=db,
    )
    create_capex_item(
        name="Pool & Solar Upgrade",
        origin_type="pre_existing_asset",
        cost=-20_000.0,
        start_year=cur_yr - 1,
        recurrence_years=10,
        ongoing_annual_spend_delta=3_600.0,
        db_path=db,
    )

    # Case 1: Open negative-balance loan account (-$26,500.00)
    cf_open_loan = compute_register_cash_flow_telemetry(db_path=db, reference_date=today.isoformat())
    assert cf_open_loan["cash_flow_source"] == "register_12m"
    assert cf_open_loan["amortized_capex_annual"] == pytest.approx(2_000.0, abs=0.01)
    assert cf_open_loan["active_ongoing_spend_delta"] == pytest.approx(3_600.0, abs=0.01)
    assert cf_open_loan["debt_service_12m"]["temporary_debt_interest_12m"] == pytest.approx(1_500.0, abs=0.01)
    assert cf_open_loan["core_annual_spend"] == pytest.approx(51_500.0, abs=0.01)
    assert cf_open_loan["true_normalized_annual_run_rate"] == pytest.approx(57_100.0, abs=0.01)
    assert cf_open_loan["permanent_core_annual_spend"] == pytest.approx(50_000.0, abs=0.01)

    with TestClient(app) as client:
        dash_open = client.get("/api/dashboard").json()
        assert dash_open["widgets"]["cash_flow_run_rate"]["permanent_core_annual_spend"] == pytest.approx(
            50_000.0, abs=0.01
        )

    # Case 2: $0 liabilities (pay off the -$26,500.00 loan balance completely)
    create_transaction(
        chk["id"],
        today.isoformat(),
        "Loan Payoff Transfer",
        -26_500.0,
        tx_type="transfer",
        transfer_account_id=loan["id"],
        category="transfer",
        db_path=db,
    )
    buckets_zero_liab = compute_portfolio_buckets(db_path=db)
    assert buckets_zero_liab["liability_bal"] == pytest.approx(0.0, abs=0.01)

    cf_zero_liab = compute_register_cash_flow_telemetry(db_path=db, reference_date=today.isoformat())
    assert cf_zero_liab["active_ongoing_spend_delta"] == pytest.approx(3_600.0, abs=0.01)
    assert cf_zero_liab["debt_service_12m"]["temporary_debt_interest_12m"] == pytest.approx(1_500.0, abs=0.01)
    assert cf_zero_liab["core_annual_spend"] == pytest.approx(51_500.0, abs=0.01)
    assert cf_zero_liab["permanent_core_annual_spend"] == pytest.approx(51_500.0, abs=0.01)

    with TestClient(app) as client:
        dash_zero = client.get("/api/dashboard").json()
        assert dash_zero["widgets"]["cash_flow_run_rate"]["permanent_core_annual_spend"] == pytest.approx(
            51_500.0, abs=0.01
        )


