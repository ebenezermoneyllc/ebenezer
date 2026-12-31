"""
Hermetic Verification of `v0.10.0` Reports Schema, Migration Runner, & 4-Mode Backups:
  - SQLite `0.10.0` baseline schema (`report_configs` & `v_cashflow_entries`, `DB_SCHEMA_MIGRATIONS == ()`)
    and WAL pragmas
  - `ebenezer/db/reports_repository.py` CRUD, `DB_WRITE_LOCK` multithreaded concurrency,
    `expected_version` (`ConflictError`), strict finite JSON validation, and `delete_report_config`
  - Post-launch `init_database()` `DB_SCHEMA_MIGRATIONS` runner & automatic `.bak.<stored_version>`
    pre-migration snapshot + atomic rollback on simulated failure
  - 4-mode `ebenezer_backup_v1` round-trip (`replace`, `new_file`, `replace_accounts`, `merge`) +
    omitted-table archive compatibility
  - `import_sqlite_datafile` strict schema parity (rejecting unexpected extra SQLite tables)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import base64
import copy
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

from fastapi.testclient import TestClient
import pytest

import ebenezer
from ebenezer.config import APP_VERSION, parse_semver
from ebenezer.database import (
    BACKUP_EXPORT_TABLES,
    ConflictError,
    DB_SCHEMA_MIGRATIONS,
    DatabaseVersionError,
    create_account,
    create_transaction,
    delete_report_config,
    export_backup_dict,
    get_db_connection,
    get_report_config,
    get_system_state,
    import_backup_dict,
    init_database,
    list_accounts,
    list_report_configs,
    upsert_report_config,
    validate_backup_report_config_row,
)
from ebenezer.datafile_manager import import_sqlite_datafile, set_datafile_created_via_mcp
from ebenezer.db.backup_validators import unwrap_compressed_backup_envelope
import ebenezer.db.connection as db_conn
from ebenezer.main import app


def test_version_010_baseline_schema_wal_pragmas_and_migrations_constant(tmp_path: Path) -> None:
    assert ebenezer.__version__ == APP_VERSION
    assert parse_semver(APP_VERSION) >= (0, 14, 0)
    assert [ver for ver, _ in DB_SCHEMA_MIGRATIONS] == ["0.13.0", "0.14.0"]

    db_path = tmp_path / "wal_schema.db"
    init_database(db_path=db_path)

    sys_state = get_system_state(db_path=db_path)
    assert sys_state["app_version"] == APP_VERSION
    assert int(sys_state["created_via_mcp"]) == 0

    with get_db_connection(db_path=db_path, write=False) as conn:
        jm = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        bt = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        sync = int(conn.execute("PRAGMA synchronous;").fetchone()[0])
        fk = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
        assert jm == "wal"
        assert bt == 10000
        assert sync == 1  # NORMAL
        assert fk == 1

        tables = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        assert "report_configs" in tables
        assert "ss_claiming_sweeps" in tables
        assert "custom_report_configs" not in tables
        assert "custom_report_store" not in tables

        views = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'view'").fetchall()
        }
        assert "v_cashflow_entries" in views

        cfg_cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(report_configs)").fetchall()
        }
        assert cfg_cols == {
            "report_id",
            "is_hidden",
            "default_display_mode",
            "default_chart_type",
            "saved_filters_json",
            "sort_order",
            "version",
            "updated_at",
        }


def test_reports_repository_crud_concurrency_conflicts_and_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "repo_crud.db"
    init_database(db_path=db_path)

    assert list_report_configs(db_path=db_path) == {}
    assert get_report_config("capital_gains", db_path=db_path) is None

    with pytest.raises(ConflictError):
        upsert_report_config(
            "capital_gains",
            is_hidden=True,
            expected_version=1,
            db_path=db_path,
        )

    rev0 = int(get_system_state(db_path=db_path)["state_revision"])

    created_cfg = upsert_report_config(
        "capital_gains",
        is_hidden=False,
        default_display_mode="table",
        default_chart_type="grouped_bar",
        saved_filters={"calendar_year": "2026", "cost_basis_method": "fifo"},
        sort_order=10,
        expected_version=None,
        db_path=db_path,
    )
    assert created_cfg["report_id"] == "capital_gains"
    assert created_cfg["is_hidden"] is False
    assert created_cfg["default_display_mode"] == "table"
    assert created_cfg["default_chart_type"] == "grouped_bar"
    assert created_cfg["saved_filters"] == {"calendar_year": "2026", "cost_basis_method": "fifo"}
    assert created_cfg["sort_order"] == 10
    assert created_cfg["version"] == 1
    assert int(get_system_state(db_path=db_path)["state_revision"]) == rev0 + 1

    updated_cfg = upsert_report_config(
        "capital_gains",
        is_hidden=True,
        default_display_mode="both",
        expected_version=1,
        db_path=db_path,
    )
    assert updated_cfg["version"] == 2
    assert updated_cfg["is_hidden"] is True
    assert updated_cfg["default_display_mode"] == "both"
    assert updated_cfg["saved_filters"] == {"calendar_year": "2026", "cost_basis_method": "fifo"}
    assert int(get_system_state(db_path=db_path)["state_revision"]) == rev0 + 2

    with pytest.raises(ConflictError):
        upsert_report_config(
            "capital_gains",
            is_hidden=False,
            expected_version=1,
            db_path=db_path,
        )
    assert get_report_config("capital_gains", db_path=db_path)["version"] == 2

    for bad_id in ("", "a", "CapitalGains", "bad-id", "1report", "../escape", True):
        with pytest.raises(ValueError):
            upsert_report_config(bad_id, db_path=db_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        upsert_report_config("capital_gains", default_display_mode="grid", db_path=db_path)
    with pytest.raises(ValueError):
        upsert_report_config("capital_gains", default_chart_type="scatter3d", db_path=db_path)
    with pytest.raises(ValueError):
        upsert_report_config(
            "capital_gains",
            saved_filters={"bad": float("nan")},
            db_path=db_path,
        )
    with pytest.raises(ValueError):
        upsert_report_config("capital_gains", sort_order=10001, db_path=db_path)

    with pytest.raises(ConflictError):
        delete_report_config("capital_gains", expected_version=1, db_path=db_path)
    assert delete_report_config("capital_gains", expected_version=2, db_path=db_path) is True
    assert delete_report_config("capital_gains", db_path=db_path) is False

    # Corrupt JSON in DB fails fast on read (zero silent fallback)
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            "INSERT INTO report_configs (report_id, saved_filters_json) VALUES (?, ?)",
            ("corrupt_cfg", '{"bad": NaN}'),
        )
    with pytest.raises(ValueError, match="invalid JSON"):
        get_report_config("corrupt_cfg", db_path=db_path)
    with pytest.raises(ValueError, match="invalid JSON"):
        list_report_configs(db_path=db_path)
    delete_report_config("corrupt_cfg", db_path=db_path)

    def _worker(worker_idx: int) -> None:
        for step in range(5):
            upsert_report_config(
                f"thread_rep_{worker_idx}",
                is_hidden=(step % 2 == 1),
                saved_filters={"worker": worker_idx, "step": step},
                sort_order=50 + worker_idx,
                db_path=db_path,
            )

    rev_before_threads = int(get_system_state(db_path=db_path)["state_revision"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_worker, idx) for idx in range(8)]
        for fut in futures:
            fut.result()

    assert int(get_system_state(db_path=db_path)["state_revision"]) == rev_before_threads + 40
    all_cfgs = list_report_configs(db_path=db_path)
    for idx in range(8):
        assert all_cfgs[f"thread_rep_{idx}"]["version"] == 5


def test_post_launch_migration_runner_creates_bak_and_rolls_back_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies the preserved `DB_SCHEMA_MIGRATIONS` + `.bak.<stored_version>` engine for post-0.10.0 upgrades."""
    db_path = tmp_path / "post_launch_upgrade.db"
    init_database(db_path=db_path)
    acct = create_account(name="Baseline Checking", account_type="checking", db_path=db_path)
    create_transaction(
        account_id=acct["id"],
        posted_date="2026-03-15",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=4200.0,
        category="opening",
        reconciled=True,
        db_path=db_path,
    )
    rev_before = int(get_system_state(db_path=db_path)["state_revision"])
    start_ver = APP_VERSION
    major, minor, patch = parse_semver(start_ver)
    patch_plus_one = f"{major}.{minor}.{patch + 1}"
    minor_plus_one = f"{major}.{minor + 1}.0"
    assert get_system_state(db_path=db_path)["app_version"] == start_ver

    def _migrate_to_next_minor(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE IF NOT EXISTS post_launch_probe (id INTEGER PRIMARY KEY)")

    monkeypatch.setattr(db_conn, "APP_VERSION", minor_plus_one)
    monkeypatch.setattr(db_conn, "DB_SCHEMA_MIGRATIONS", ((minor_plus_one, _migrate_to_next_minor),))
    init_database(db_path=db_path)

    bak_path = tmp_path / f"post_launch_upgrade.db.bak.{start_ver}"
    assert bak_path.is_file()
    with closing(sqlite3.connect(str(bak_path))) as bconn:
        assert bconn.execute("SELECT app_version FROM system_state WHERE id = 1").fetchone()[0] == start_ver
        bak_tables = {
            str(r[0])
            for r in bconn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        assert "post_launch_probe" not in bak_tables

    sys_after = get_system_state(db_path=db_path)
    assert sys_after["app_version"] == minor_plus_one
    assert str(sys_after["migrated_at"]).strip() != ""
    assert int(sys_after["state_revision"]) == rev_before
    bak_path.unlink()
    init_database(db_path=db_path)
    assert not bak_path.exists()

    # Restore running APP_VERSION to test patch rollback vs minor downgrade & pre-0.10.0 rejection
    monkeypatch.setattr(db_conn, "APP_VERSION", start_ver)
    monkeypatch.setattr(db_conn, "DB_SCHEMA_MIGRATIONS", ())

    base_db = tmp_path / "base_010.db"
    init_database(db_path=base_db)

    patch_db = tmp_path / "patch_rollback.db"
    shutil.copy2(base_db, patch_db)
    with closing(sqlite3.connect(str(patch_db))) as pconn:
        pconn.execute("UPDATE system_state SET app_version = ? WHERE id = 1", (patch_plus_one,))
        pconn.commit()
    init_database(db_path=patch_db)
    assert get_system_state(db_path=patch_db)["app_version"] == patch_plus_one

    for bad_ver in (minor_plus_one, "0.9.0", "2.0.0"):
        bad_db = tmp_path / f"bad_{bad_ver}.db"
        shutil.copy2(base_db, bad_db)
        with closing(sqlite3.connect(str(bad_db))) as uconn:
            uconn.execute("UPDATE system_state SET app_version = ? WHERE id = 1", (bad_ver,))
            uconn.commit()
        with pytest.raises(DatabaseVersionError):
            init_database(db_path=bad_db)

    # Atomic rollback on simulated mid-migration failure
    fail_db = tmp_path / "rollback_010.db"
    shutil.copy2(base_db, fail_db)

    def _failing_mig(conn: sqlite3.Connection) -> None:
        conn.execute("CREATE TABLE partial_transient (x INTEGER)")
        raise RuntimeError("Simulated mid-migration crash")

    monkeypatch.setattr(db_conn, "APP_VERSION", minor_plus_one)
    monkeypatch.setattr(db_conn, "DB_SCHEMA_MIGRATIONS", ((minor_plus_one, _failing_mig),))
    with pytest.raises(RuntimeError, match="Simulated mid-migration crash"):
        init_database(db_path=fail_db)

    assert (tmp_path / f"rollback_010.db.bak.{start_ver}").is_file()
    with closing(sqlite3.connect(str(fail_db))) as fconn:
        assert fconn.execute("SELECT app_version FROM system_state WHERE id = 1").fetchone()[0] == start_ver
        tbls = {str(r[0]) for r in fconn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
        assert "partial_transient" not in tbls


def test_backup_v1_four_mode_round_trip_validators_and_legacy_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(BACKUP_EXPORT_TABLES) == 12
    assert BACKUP_EXPORT_TABLES[-1] == "report_configs"

    valid_cfg = validate_backup_report_config_row(
        {
            "report_id": "capital_gains",
            "is_hidden": True,
            "default_display_mode": "both",
            "default_chart_type": "stacked_bar",
            "saved_filters_json": {"calendar_year": "2025"},
            "sort_order": 5,
            "version": 3,
        }
    )
    assert valid_cfg["is_hidden"] == 1
    assert json.loads(valid_cfg["saved_filters_json"]) == {"calendar_year": "2025"}

    with pytest.raises(ValueError):
        validate_backup_report_config_row({"report_id": "capital_gains", "saved_filters_json": '{"x": NaN}'})
    with pytest.raises(ValueError):
        validate_backup_report_config_row({"report_id": "Bad-Id"})
    with pytest.raises(ValueError):
        validate_backup_report_config_row({"report_id": "capital_gains", "is_hidden": 2})

    src_db = tmp_path / "src_reports.db"
    init_database(db_path=src_db)
    src_acct = create_account(name="Source Brokerage", account_type="taxable", db_path=src_db)
    create_transaction(
        account_id=src_acct["id"],
        posted_date="2026-04-10",
        tx_type="opening_cash",
        payee="Opening",
        amount=10000.0,
        category="opening",
        reconciled=True,
        db_path=src_db,
    )
    upsert_report_config(
        "capital_gains",
        is_hidden=True,
        default_display_mode="both",
        default_chart_type="pie",
        saved_filters={"calendar_year": "2026", "cost_basis_method": "specific_id_lifo"},
        sort_order=1,
        db_path=src_db,
    )
    upsert_report_config(
        "spending_by_category",
        is_hidden=False,
        default_display_mode="chart",
        default_chart_type="bar",
        saved_filters={"calendar_year": "last_12m"},
        sort_order=20,
        db_path=src_db,
    )

    backup_doc = export_backup_dict(db_path=src_db)
    assert backup_doc["app_version"] == APP_VERSION
    assert len(backup_doc["tables"]["report_configs"]) == 2

    # Mode 1: replace
    rep_db = tmp_path / "mode_replace.db"
    init_database(db_path=rep_db)
    upsert_report_config("payee_summary", is_hidden=True, db_path=rep_db)

    rep_counts = import_backup_dict(backup_doc, db_path=rep_db, import_mode="replace")
    assert rep_counts["report_configs"] == 2
    assert get_report_config("payee_summary", db_path=rep_db) is None
    assert get_report_config("capital_gains", db_path=rep_db)["is_hidden"] is True

    # Mode 2: new_file via FastAPI POST /api/backup/import
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(tmp_path / "api_nf_data"))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(tmp_path / "api_nf_data" / "unused.db"))
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")
    with TestClient(app) as client:
        nf_res = client.post(
            "/api/backup/import",
            json={
                "import_mode": "new_file",
                "new_datafile_name": "Reports Restored File",
                "payload": backup_doc,
            },
        )
        assert nf_res.status_code == 200, nf_res.text
        nf_body = nf_res.json()
        assert nf_body["row_counts"]["report_configs"] == 2
        nf_db_path = Path(nf_body["datafile"]["db_path"])
        assert get_report_config("spending_by_category", db_path=nf_db_path)["default_chart_type"] == "bar"

    # Mode 3: replace_accounts (preserves non-replaced destination report configs & upserts matching incoming rows)
    ra_db = tmp_path / "mode_replace_accounts.db"
    init_database(db_path=ra_db)
    upsert_report_config("payee_summary", is_hidden=True, sort_order=50, db_path=ra_db)
    upsert_report_config("capital_gains", is_hidden=False, default_display_mode="table", db_path=ra_db)

    ra_counts = import_backup_dict(backup_doc, db_path=ra_db, import_mode="replace_accounts")
    assert ra_counts["report_configs"] == 3
    assert get_report_config("payee_summary", db_path=ra_db)["is_hidden"] is True
    cg_after_ra = get_report_config("capital_gains", db_path=ra_db)
    assert cg_after_ra["is_hidden"] is True
    assert cg_after_ra["default_display_mode"] == "both"
    assert cg_after_ra["version"] == 2

    # Mode 4: merge (inserts missing keys, preserves existing keys without overwriting, idempotent 2nd pass)
    merge_db = tmp_path / "mode_merge.db"
    init_database(db_path=merge_db)
    upsert_report_config(
        "capital_gains",
        is_hidden=False,
        default_display_mode="table",
        saved_filters={"calendar_year": "2024"},
        db_path=merge_db,
    )
    rev_before_merge = int(get_system_state(db_path=merge_db)["state_revision"])

    m1 = import_backup_dict(backup_doc, db_path=merge_db, import_mode="merge")
    assert m1["report_configs"] == 1  # only spending_by_category inserted
    assert int(get_system_state(db_path=merge_db)["state_revision"]) == rev_before_merge + 1
    assert get_report_config("capital_gains", db_path=merge_db)["saved_filters"] == {
        "calendar_year": "2024"
    }
    assert get_report_config("spending_by_category", db_path=merge_db)["default_display_mode"] == "chart"

    m2 = import_backup_dict(backup_doc, db_path=merge_db, import_mode="merge")
    assert m2["report_configs"] == 0

    # Omitted report_configs archive + legacy custom_report_configs alias compatibility
    omitted_doc = copy.deepcopy(backup_doc)
    del omitted_doc["tables"]["report_configs"]
    ra_leg = import_backup_dict(omitted_doc, db_path=ra_db, import_mode="replace_accounts")
    assert ra_leg["report_configs"] == 3

    rep_leg = import_backup_dict(omitted_doc, db_path=rep_db, import_mode="replace")
    assert rep_leg["report_configs"] == 0
    assert list_report_configs(db_path=rep_db) == {}

    alias_doc = copy.deepcopy(omitted_doc)
    alias_doc["tables"]["custom_report_configs"] = backup_doc["tables"]["report_configs"]
    rep_alias = import_backup_dict(alias_doc, db_path=rep_db, import_mode="replace")
    assert rep_alias["report_configs"] == 2
    assert get_report_config("capital_gains", db_path=rep_db)["is_hidden"] is True


def test_import_sqlite_datafile_preserves_report_configs_and_rejects_extra_tables(
    tmp_path: Path,
) -> None:
    src_db = tmp_path / "valid_household.db"
    init_database(db_path=src_db)
    acct = create_account(name="Checking", account_type="checking", db_path=src_db)
    create_transaction(
        account_id=acct["id"],
        posted_date="2026-04-01",
        tx_type="opening_cash",
        payee="Opening",
        amount=3300.0,
        category="opening",
        reconciled=True,
        db_path=src_db,
    )
    upsert_report_config("capital_gains", is_hidden=True, db_path=src_db)

    target_data_dir = tmp_path / "imported_data_dir"
    imported = import_sqlite_datafile(
        src_db.read_bytes(),
        filename="valid_household.db",
        data_dir=target_data_dir,
    )
    assert imported["imported"] is True
    dest_db = Path(imported["datafile"]["db_path"])
    assert get_report_config("capital_gains", db_path=dest_db)["is_hidden"] is True

    for bad_tbl in ("evil_extra_table", "custom_report_tax_helper_cache"):
        bad_db = tmp_path / f"bad_{bad_tbl}.db"
        shutil.copy2(src_db, bad_db)
        with closing(sqlite3.connect(str(bad_db))) as bconn:
            bconn.execute(f'CREATE TABLE "{bad_tbl}" (id INTEGER PRIMARY KEY)')
            bconn.commit()
        with pytest.raises(ValueError, match="unexpected tables"):
            import_sqlite_datafile(
                bad_db.read_bytes(),
                filename=f"bad_{bad_tbl}.db",
                data_dir=target_data_dir,
            )


def _make_gzip_backup_envelope(
    backup_doc: dict,
    *,
    sha256_override: str | None = None,
) -> dict:
    raw_bytes = json.dumps(backup_doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    gz_b64 = base64.b64encode(gz_bytes).decode("ascii")
    sha_hex = sha256_override or hashlib.sha256(gz_bytes).hexdigest()
    return {
        "format": "ebenezer_backup_v1_gzip_b64",
        "sha256": sha_hex,
        "gzip_b64": gz_b64,
    }


def test_v0134_to_v0140_migration_creates_bak_adds_created_via_mcp_and_sets_app_version(
    tmp_path: Path,
) -> None:
    """
    Verifies atomic `0.13.4 -> 0.14.0` migration creates `.bak.0.13.4` (without `created_via_mcp`),
    adds `system_state.created_via_mcp = 0`, preserves register data, and sets `app_version == APP_VERSION`.
    """
    db_path = tmp_path / "legacy_0134.db"
    init_database(db_path=db_path)
    acct = create_account(name="Legacy Checking", account_type="checking", db_path=db_path)
    create_transaction(
        account_id=acct["id"],
        posted_date="2026-04-02",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=7500.0,
        category="opening",
        reconciled=True,
        db_path=db_path,
    )

    with closing(sqlite3.connect(str(db_path))) as raw_conn:
        raw_conn.execute(
            """
            CREATE TABLE system_state_0134 (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                state_revision INTEGER NOT NULL DEFAULT 1,
                last_mutation_type TEXT NOT NULL DEFAULT 'init',
                last_mutation_at TEXT NOT NULL,
                last_market_poll_at TEXT NOT NULL,
                last_projection_poll_at TEXT NOT NULL,
                app_version TEXT NOT NULL DEFAULT '0.13.4',
                migrated_at TEXT NOT NULL DEFAULT ''
            )
            """
        )
        raw_conn.execute(
            """
            INSERT INTO system_state_0134 (
                id, state_revision, last_mutation_type, last_mutation_at,
                last_market_poll_at, last_projection_poll_at, app_version, migrated_at
            )
            SELECT id, state_revision, last_mutation_type, last_mutation_at,
                   last_market_poll_at, last_projection_poll_at, '0.13.4', ''
            FROM system_state WHERE id = 1
            """
        )
        raw_conn.execute("DROP TABLE system_state")
        raw_conn.execute("ALTER TABLE system_state_0134 RENAME TO system_state")
        raw_conn.commit()

    init_database(db_path=db_path)

    bak_path = tmp_path / "legacy_0134.db.bak.0.13.4"
    assert bak_path.is_file()
    with closing(sqlite3.connect(str(bak_path))) as bconn:
        assert bconn.execute("SELECT app_version FROM system_state WHERE id = 1").fetchone()[0] == "0.13.4"
        bak_cols = {str(r[1]) for r in bconn.execute("PRAGMA table_info(system_state)").fetchall()}
        assert "created_via_mcp" not in bak_cols

    sys_after = get_system_state(db_path=db_path)
    assert sys_after["app_version"] == APP_VERSION
    assert int(sys_after["created_via_mcp"]) == 0
    assert str(sys_after["migrated_at"]).strip() != ""
    assert len(list_accounts(db_path=db_path)) == 1


def test_backup_v1_four_mode_omits_created_via_mcp_and_rejects_smuggled_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies 4-mode `ebenezer_backup_v1` round-trips (`replace`, `new_file`, `merge`, `replace_accounts`)
    omit `created_via_mcp` on export, ignore smuggled `"created_via_mcp": 1` on import onto a
    `created_via_mcp = 0` database, and preserve `1` on a `created_via_mcp = 1` database.
    """
    src_db = tmp_path / "src_mcp_flag.db"
    init_database(db_path=src_db)
    set_datafile_created_via_mcp(src_db, True)
    src_acct = create_account(name="Primary Checking", account_type="checking", db_path=src_db)
    create_transaction(
        account_id=src_acct["id"],
        posted_date="2026-04-05",
        tx_type="opening_cash",
        payee="Opening Balance",
        amount=5500.0,
        category="opening",
        reconciled=True,
        db_path=src_db,
    )

    exported = export_backup_dict(db_path=src_db)
    assert "created_via_mcp" not in exported["tables"]["system_state"][0]

    smuggled = copy.deepcopy(exported)
    smuggled["tables"]["system_state"][0]["created_via_mcp"] = 1

    # Mode 1, 3, 4 on created_via_mcp=0 target DBs -> created_via_mcp remains 0
    for mode in ("replace", "merge", "replace_accounts"):
        dst_zero = tmp_path / f"dst_zero_{mode}.db"
        init_database(db_path=dst_zero)
        assert int(get_system_state(db_path=dst_zero)["created_via_mcp"]) == 0
        import_backup_dict(smuggled, db_path=dst_zero, import_mode=mode)
        assert int(get_system_state(db_path=dst_zero)["created_via_mcp"]) == 0
        assert len(list_accounts(db_path=dst_zero)) == 1

    # Preserves created_via_mcp=1 when importing directly into a created_via_mcp=1 DB
    for mode in ("replace", "merge", "replace_accounts"):
        dst_one = tmp_path / f"dst_one_{mode}.db"
        init_database(db_path=dst_one)
        set_datafile_created_via_mcp(dst_one, True)
        import_backup_dict(exported, db_path=dst_one, import_mode=mode)
        assert int(get_system_state(db_path=dst_one)["created_via_mcp"]) == 1

    # Mode 2: new_file via Web POST /api/backup/import strips smuggled created_via_mcp=1 -> 0
    data_dir = tmp_path / "web_nf_smuggle"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(data_dir / "unused.db"))
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")
    with TestClient(app) as client:
        res = client.post(
            "/api/backup/import",
            json={
                "import_mode": "new_file",
                "new_datafile_name": "Smuggled Flag Test",
                "payload": smuggled,
            },
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["datafile"]["mcp_writable"] is False
        assert int(get_system_state(db_path=Path(body["datafile"]["db_path"]))["created_via_mcp"]) == 0


def test_compressed_backup_envelope_unwrap_and_web_import_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies `unwrap_compressed_backup_envelope` and Web `POST /api/backup/import` with:
      - valid `ebenezer_backup_v1_gzip_b64` envelope (direct helper + HTTP 200 import)
      - SHA-256 mismatch rejection (`ValueError` + HTTP 400)
      - `ebenezer_backup_v1_gzip_b64_part` rejection (`ValueError` + HTTP 400)
      - `max_decompressed_bytes` decompression-bomb limit rejection (`ValueError` + HTTP 400)
    """
    src_db = tmp_path / "src_gz_backup.db"
    init_database(db_path=src_db)
    acct = create_account(name="Compressed Test Checking", account_type="checking", db_path=src_db)
    create_transaction(
        account_id=acct["id"],
        posted_date="2026-04-12",
        tx_type="opening_cash",
        payee="Opening Deposit",
        amount=12345.67,
        category="opening",
        reconciled=True,
        db_path=src_db,
    )
    backup_doc = export_backup_dict(db_path=src_db)
    valid_env = _make_gzip_backup_envelope(backup_doc)

    # 1. Helper validation
    unwrapped = unwrap_compressed_backup_envelope(valid_env)
    assert unwrapped["schema"] == "ebenezer_backup_v1"
    assert unwrapped["tables"]["accounts"][0]["name"] == "Compressed Test Checking"

    bad_sha_env = _make_gzip_backup_envelope(backup_doc, sha256_override="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        unwrap_compressed_backup_envelope(bad_sha_env)

    part_env = {
        "format": "ebenezer_backup_v1_gzip_b64_part",
        "part_index": 0,
        "total_parts": 2,
        "sha256": valid_env["sha256"],
        "gzip_b64_chunk": valid_env["gzip_b64"][:100],
    }
    with pytest.raises(ValueError, match="ebenezer_backup_v1_gzip_b64_part"):
        unwrap_compressed_backup_envelope(part_env)

    bomb_doc = copy.deepcopy(backup_doc)
    bomb_doc["tables"]["accounts"][0]["notes"] = "A" * 50_000
    bomb_env = _make_gzip_backup_envelope(bomb_doc)
    with pytest.raises(ValueError, match="safety limit"):
        unwrap_compressed_backup_envelope(bomb_env, max_decompressed_bytes=1024)

    # 2. Web UI POST /api/backup/import validation & decompression-bomb rejection
    data_dir = tmp_path / "web_gz_data"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(data_dir / "unused.db"))
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")
    with TestClient(app) as client:
        r_ok = client.post(
            "/api/backup/import",
            json={
                "import_mode": "new_file",
                "new_datafile_name": "Compressed Envelope Import",
                "payload": valid_env,
            },
        )
        assert r_ok.status_code == 200, r_ok.text
        ok_body = r_ok.json()
        assert ok_body["row_counts"]["accounts"] == 1
        assert list_accounts(db_path=Path(ok_body["datafile"]["db_path"]))[0]["name"] == "Compressed Test Checking"

        r_bad_sha = client.post(
            "/api/backup/import",
            json={"import_mode": "replace", "payload": bad_sha_env},
        )
        assert r_bad_sha.status_code == 400
        assert "sha-256" in r_bad_sha.json()["detail"].lower()

        r_part = client.post(
            "/api/backup/import",
            json={"import_mode": "replace", "payload": part_env},
        )
        assert r_part.status_code == 400
        assert "ebenezer_backup_v1_gzip_b64_part" in r_part.json()["detail"]

        # Bomb payload: compressed HTTP body ~4 KB (< 10,485 bytes at 0.01 MiB), decompressed > 50 KB -> HTTP 400
        monkeypatch.setenv("EBENEZER_MAX_UPLOAD_MB", "0.01")
        r_bomb = client.post(
            "/api/backup/import",
            json={"import_mode": "replace", "payload": bomb_env},
        )
        assert r_bomb.status_code == 400
        assert "safety limit" in r_bomb.json()["detail"].lower()
