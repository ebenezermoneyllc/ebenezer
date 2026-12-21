"""
Hermetic unit and concurrency tests for `ebenezer.datafile_manager`.
"""
from ebenezer.finance.date_utils import eastern_today

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
import json
from pathlib import Path
import sqlite3
import time

import pytest

from sample_fixtures import DEMO_DATA_FILE, shift_sample_dates
from ebenezer.database import (
    create_account,
    create_transaction,
    get_db_connection,
    init_database,
    list_accounts,
    list_transactions,
)
from ebenezer.datafile_manager import (
    ACTIVE_DATAFILE_METADATA_FILENAME,
    DATAFILES_SUBDIR,
    DEFAULT_DATAFILE_DISPLAY_NAME,
    DEFAULT_DATAFILE_SLUG,
    DEMO_DATAFILE_DISPLAY_NAME,
    DEMO_DATAFILE_SLUG,
    create_datafile,
    delete_datafile,
    duplicate_datafile,
    ensure_demo_datafile,
    list_datafiles,
    rename_datafile,
    resolve_active_db_path,
    slugify_datafile_name,
    switch_datafile,
    validate_datafile_display_name,
    validate_datafile_slug,
)
from ebenezer.secrets_store import get_simplefin_access_url, set_simplefin_access_url


class TestSlugAndDisplayNameValidation:
    @pytest.mark.parametrize(
        "valid_slug",
        [
            "a",
            "0",
            "my_household",
            "demo_household",
            "plan-2026_b",
            "a" * 64,
        ],
    )
    def test_valid_slugs_accepted(self, valid_slug: str, tmp_path: Path) -> None:
        assert validate_datafile_slug(valid_slug, data_dir=tmp_path) == valid_slug

    @pytest.mark.parametrize(
        "bad_slug",
        [
            "",
            " ",
            " my_household",
            "my_household ",
            "my_household\n",
            "-leading_dash",
            "_leading_underscore",
            "UpperCase",
            "has space",
            "has.dot",
            "..",
            "../escape",
            "sub/dir",
            "sub\\dir",
            "null\x00byte",
            "unicode_é",
            "unicode_²",
            "a" * 65,
            None,
            True,
            False,
            42,
            ["my_household"],
        ],
    )
    def test_invalid_slugs_rejected(self, bad_slug, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            validate_datafile_slug(bad_slug, data_dir=tmp_path)

    def test_symlink_db_and_sidecars_rejected(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "wc_data"
        files_dir = data_dir / DATAFILES_SUBDIR
        files_dir.mkdir(parents=True)

        outside_file = tmp_path / "outside_secret.db"
        outside_file.write_text("secret", encoding="utf-8")

        # 1. Symlinked .db file
        (files_dir / "evil_db.db").symlink_to(outside_file)
        with pytest.raises(ValueError, match="symbolic link"):
            validate_datafile_slug("evil_db", data_dir=data_dir)

        # 2. Symlinked -wal sidecar
        (files_dir / "evil_wal.db-wal").symlink_to(outside_file)
        with pytest.raises(ValueError, match="symbolic link"):
            validate_datafile_slug("evil_wal", data_dir=data_dir)

        # 3. Symlinked -shm sidecar
        (files_dir / "evil_shm.db-shm").symlink_to(outside_file)
        with pytest.raises(ValueError, match="symbolic link"):
            validate_datafile_slug("evil_shm", data_dir=data_dir)

        # 4. Symlinked files/ directory itself
        sym_data_dir = tmp_path / "wc_sym_files"
        sym_data_dir.mkdir()
        (sym_data_dir / DATAFILES_SUBDIR).symlink_to(tmp_path)
        with pytest.raises(ValueError, match="symbolic link"):
            validate_datafile_slug("my_household", data_dir=sym_data_dir)

        # 5. Symlinked data_dir itself
        top_sym = tmp_path / "wc_top_sym"
        top_sym.symlink_to(data_dir)
        with pytest.raises(ValueError, match="symbolic link"):
            validate_datafile_slug("my_household", data_dir=top_sym)

    def test_slugify_and_display_name_bounds(self) -> None:
        assert slugify_datafile_name("My Household", set()) == "my_household"
        assert slugify_datafile_name("My Household", {"my_household"}) == "my_household_2"
        assert (
            slugify_datafile_name("My Household", {"my_household", "my_household_2"})
            == "my_household_3"
        )
        assert slugify_datafile_name("  2026 Roth & Tax Plan!  ", set()) == "2026_roth_tax_plan"
        assert slugify_datafile_name("$$$ --- !!!", set()) == "datafile"
        assert slugify_datafile_name("$$$ --- !!!", {"datafile"}) == "datafile_2"

        # 80-char display name with collision still truncates cleanly to <= 64 chars
        long_name = "a" * 80
        first_long = slugify_datafile_name(long_name, set())
        assert len(first_long) == 64
        second_long = slugify_datafile_name(long_name, {first_long})
        assert len(second_long) <= 64
        assert second_long.endswith("_2")

        with pytest.raises(ValueError, match="empty"):
            validate_datafile_display_name("   ")
        with pytest.raises(ValueError, match="80 characters"):
            validate_datafile_display_name("x" * 81)
        with pytest.raises(ValueError):
            validate_datafile_display_name(True)  # type: ignore[arg-type]


class TestResolveActiveDbPathAndLegacyMigration:
    def test_explicit_and_env_db_path_compatibility(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        explicit = tmp_path / "custom_explicit.db"
        env_db = tmp_path / "env_single.db"
        multi_dir = tmp_path / "multi_store"

        monkeypatch.setenv("EBENEZER_DATA_DIR", str(multi_dir))
        monkeypatch.setenv("EBENEZER_DB_PATH", str(env_db))
        monkeypatch.delenv("EBENEZER_MULTI_FILE_ENABLED", raising=False)

        # 1. Explicit path always takes top priority
        assert resolve_active_db_path(explicit_db_path=explicit) == explicit

        # 2. EBENEZER_DB_PATH wins when EBENEZER_MULTI_FILE_ENABLED != "1"
        assert resolve_active_db_path() == env_db
        assert not (multi_dir / ACTIVE_DATAFILE_METADATA_FILENAME).exists()

        # 3. EBENEZER_MULTI_FILE_ENABLED == "1" activates multi-file resolution
        monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
        resolved_multi = resolve_active_db_path()
        assert resolved_multi == multi_dir / DATAFILES_SUBDIR / f"{DEFAULT_DATAFILE_SLUG}.db"
        assert resolved_multi.is_file()
        assert (multi_dir / ACTIVE_DATAFILE_METADATA_FILENAME).is_file()

        # 4. Unsetting EBENEZER_DB_PATH also resolves to multi-file active DB
        monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
        monkeypatch.delenv("EBENEZER_MULTI_FILE_ENABLED", raising=False)
        assert resolve_active_db_path() == resolved_multi

    def test_root_ebenezer_db_ignored_while_explicit_env_db_seeds_my_household(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 1. Under 0.10.0+, an unreferenced `<data_dir>/ebenezer.db` root file is NOT auto-migrated
        orphan_dir = tmp_path / "orphan_root_dir"
        orphan_dir.mkdir(parents=True)
        orphan_root_db = orphan_dir / "ebenezer.db"
        init_database(db_path=orphan_root_db)
        create_account(
            name="Unreferenced Root Account",
            account_type="checking",
            owner="joint",
            db_path=orphan_root_db,
        )
        orphan_listing = list_datafiles(data_dir=orphan_dir)
        assert orphan_listing["active_slug"] == DEFAULT_DATAFILE_SLUG
        assert orphan_listing["files"][0]["account_count"] == 0
        assert orphan_listing["files"][0]["transaction_count"] == 0

        # 2. Explicit `EBENEZER_DB_PATH` seeding into `files/my_household.db` works unchanged
        data_dir = tmp_path / "env_seed_dir"
        data_dir.mkdir(parents=True)
        env_seed_db = tmp_path / "external_seed.db"

        init_database(db_path=env_seed_db)
        acct = create_account(
            name="Primary Checking",
            account_type="checking",
            owner="joint",
            db_path=env_seed_db,
        )
        today = eastern_today()
        tx_dt = (today - timedelta(days=10)).isoformat()
        create_transaction(
            account_id=acct["id"],
            posted_date=tx_dt,
            tx_type="opening_cash",
            payee="Opening Statement",
            amount=14250.75,
            category="opening",
            db_path=env_seed_db,
        )

        monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
        monkeypatch.setenv("EBENEZER_DB_PATH", str(env_seed_db))
        monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
        listing = list_datafiles()
        assert listing["active_slug"] == DEFAULT_DATAFILE_SLUG
        assert listing["active_display_name"] == DEFAULT_DATAFILE_DISPLAY_NAME
        assert len(listing["files"]) == 1

        active_info = listing["files"][0]
        seeded_path = Path(active_info["db_path"])
        assert seeded_path == data_dir / DATAFILES_SUBDIR / "my_household.db"
        assert active_info["account_count"] == 1
        assert active_info["transaction_count"] == 1
        assert active_info["size_bytes"] > 0

        accts = list_accounts(db_path=seeded_path)
        assert len(accts) == 1
        assert accts[0]["name"] == "Primary Checking"
        assert accts[0]["cash_balance"] == pytest.approx(14250.75)
        assert env_seed_db.is_file()


class TestDatafileLifecycleAndFastMarketSeed:
    def test_create_seed_market_prices_fast_and_switch(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "store"
        initial = list_datafiles(data_dir=data_dir)
        base_db = Path(initial["active_db_path"])

        # Seed 600 synthetic market_prices rows into my_household.db
        bars = [
            ("SPY", f"2024-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}", 500.0 + i * 0.1)
            for i in range(300)
        ] + [
            ("BND", f"2024-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}", 72.0 + i * 0.01)
            for i in range(300)
        ]
        with get_db_connection(db_path=base_db, write=True) as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO market_prices (
                    ticker, price_date, open_price, close_price, adj_close, rf_rate
                ) VALUES (?, ?, ?, ?, ?, 0.045)
                """,
                [(sym, dt, px, px, px) for sym, dt, px in bars],
            )

        t0 = time.perf_counter()
        created = create_datafile(
            "Early Retirement Test",
            data_dir=data_dir,
            switch_to=True,
            seed_market_from_db=base_db,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 250.0
        assert created["active_slug"] == "early_retirement_test"
        assert created["datafile"]["slug"] == "early_retirement_test"
        assert created["datafile"]["account_count"] == 0

        new_db = Path(created["active_db_path"])
        with get_db_connection(db_path=new_db, write=False) as conn:
            copied_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM market_prices").fetchone()["c"])
        assert copied_cnt == len(bars)

        # Create another file with switch_to=False and collision name
        bg = create_datafile("Early Retirement Test", data_dir=data_dir, switch_to=False)
        assert bg["datafile"]["slug"] == "early_retirement_test_2"
        assert bg["active_slug"] == "early_retirement_test"

        switched = switch_datafile("early_retirement_test_2", data_dir=data_dir)
        assert switched["active_slug"] == "early_retirement_test_2"

    def test_duplicate_rename_and_delete_guards(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "crud_store"
        init_state = list_datafiles(data_dir=data_dir)
        my_db = Path(init_state["active_db_path"])

        today = eastern_today()
        open_dt = (today - timedelta(days=20)).isoformat()
        tax_dt = (today - timedelta(days=5)).isoformat()

        # Populate the sole default datafile (`my_household`) + SimpleFIN secret, then delete it:
        # verifies in-place reset to a fresh empty `My Household` file with bumped `state_revision`.
        seed_acct = create_account(name="Temp Checking", account_type="checking", owner="person_1", db_path=my_db)
        create_transaction(
            account_id=seed_acct["id"],
            posted_date=open_dt,
            tx_type="opening_cash",
            payee="Seed Cash",
            amount=5000.0,
            category="opening",
            db_path=my_db,
        )
        with get_db_connection(db_path=my_db, write=True) as conn:
            conn.execute(
                "UPDATE user_profile SET person_1_name = 'Alex', profile_configured = 1, onboarding_completed = 1 WHERE id = 1"
            )
            prev_rev = int(
                conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()["state_revision"]
            )
        set_simplefin_access_url(
            DEFAULT_DATAFILE_SLUG,
            "https://user:pass@beta-bridge.simplefin.org/simplefin",
            data_dir=data_dir,
        )
        assert get_simplefin_access_url(DEFAULT_DATAFILE_SLUG, data_dir=data_dir) != ""

        sole_default_reset = delete_datafile(DEFAULT_DATAFILE_SLUG, data_dir=data_dir)
        assert sole_default_reset["deleted_slug"] == DEFAULT_DATAFILE_SLUG
        assert sole_default_reset["reset_to_default"] is True
        assert sole_default_reset["active_slug"] == DEFAULT_DATAFILE_SLUG
        assert sole_default_reset["active_display_name"] == DEFAULT_DATAFILE_DISPLAY_NAME
        assert len(sole_default_reset["files"]) == 1
        assert sole_default_reset["files"][0]["account_count"] == 0
        assert sole_default_reset["files"][0]["transaction_count"] == 0
        assert get_simplefin_access_url(DEFAULT_DATAFILE_SLUG, data_dir=data_dir) == ""
        with get_db_connection(db_path=my_db, write=False) as conn:
            prof_row = conn.execute(
                "SELECT person_1_name, profile_configured, onboarding_completed FROM user_profile WHERE id = 1"
            ).fetchone()
            new_rev = int(
                conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()["state_revision"]
            )
        assert prof_row["person_1_name"] == "Person 1"
        assert int(prof_row["profile_configured"]) == 0
        assert int(prof_row["onboarding_completed"]) == 0
        assert new_rev > prev_rev

        # Also test deleting a non-default sole remaining datafile (plus -wal/-shm sidecars & secret)
        non_def = create_datafile("Unwanted Test Import", data_dir=data_dir, switch_to=True)
        non_def_slug = non_def["datafile"]["slug"]
        non_def_db = Path(non_def["active_db_path"])
        create_account(name="Disposable Brokerage", account_type="taxable", owner="person_1", db_path=non_def_db)
        set_simplefin_access_url(
            non_def_slug,
            "https://user2:pass2@beta-bridge.simplefin.org/simplefin",
            data_dir=data_dir,
        )
        del_my = delete_datafile(DEFAULT_DATAFILE_SLUG, data_dir=data_dir)
        assert del_my["reset_to_default"] is False
        assert del_my["active_slug"] == non_def_slug
        assert len(del_my["files"]) == 1

        # Ensure synthetic -wal/-shm sidecar cleanup is verified even if SQLite already checkpointed
        Path(f"{non_def_db}-wal").write_bytes(b"wal")
        Path(f"{non_def_db}-shm").write_bytes(b"shm")

        sole_non_def_reset = delete_datafile(non_def_slug, data_dir=data_dir)
        assert sole_non_def_reset["deleted_slug"] == non_def_slug
        assert sole_non_def_reset["reset_to_default"] is True
        assert sole_non_def_reset["active_slug"] == DEFAULT_DATAFILE_SLUG
        assert sole_non_def_reset["active_display_name"] == DEFAULT_DATAFILE_DISPLAY_NAME
        assert len(sole_non_def_reset["files"]) == 1
        assert sole_non_def_reset["files"][0]["account_count"] == 0
        assert not non_def_db.exists()
        assert not Path(f"{non_def_db}-wal").exists()
        assert not Path(f"{non_def_db}-shm").exists()
        assert get_simplefin_access_url(non_def_slug, data_dir=data_dir) == ""
        assert my_db.is_file()

        acct = create_account(name="Savings Vault", account_type="savings", owner="person_1", db_path=my_db)
        create_transaction(
            account_id=acct["id"],
            posted_date=open_dt,
            tx_type="opening_cash",
            payee="Initial Deposit",
            amount=25000.0,
            category="opening",
            db_path=my_db,
        )

        dup = duplicate_datafile(
            DEFAULT_DATAFILE_SLUG,
            "Tax Scenario Copy",
            data_dir=data_dir,
            switch_to=True,
        )
        assert dup["active_slug"] == "tax_scenario_copy"
        assert dup["datafile"]["account_count"] == 1
        assert dup["datafile"]["transaction_count"] == 1

        dup_db = Path(dup["active_db_path"])
        create_transaction(
            account_id=acct["id"],
            posted_date=tax_dt,
            tx_type="cash_out",
            payee="Property Tax",
            amount=-4000.0,
            category="property_tax",
            db_path=dup_db,
        )
        # Verify complete isolation from source my_household.db
        assert list_accounts(db_path=dup_db)[0]["cash_balance"] == pytest.approx(21000.0)
        assert list_accounts(db_path=my_db)[0]["cash_balance"] == pytest.approx(25000.0)
        assert len(list_transactions(db_path=my_db)) == 1

        # Rename keeps slug stable and rejects duplicate display_name collisions
        renamed = rename_datafile("tax_scenario_copy", "Roth Conversion 2026", data_dir=data_dir)
        assert renamed["datafile"]["slug"] == "tax_scenario_copy"
        assert renamed["datafile"]["display_name"] == "Roth Conversion 2026"

        with pytest.raises(ValueError, match="already exists"):
            rename_datafile("tax_scenario_copy", "My Household", data_dir=data_dir)

        # Delete active file -> switches back to my_household and cleans up .db/.db-wal/.db-shm
        deleted = delete_datafile("tax_scenario_copy", data_dir=data_dir)
        assert deleted["deleted_slug"] == "tax_scenario_copy"
        assert deleted["reset_to_default"] is False
        assert deleted["active_slug"] == DEFAULT_DATAFILE_SLUG
        assert not dup_db.exists()
        assert not Path(f"{dup_db}-wal").exists()
        assert not Path(f"{dup_db}-shm").exists()

    def test_ensure_demo_datafile_preserves_my_household_and_refreshes_cleanly(
        self,
        tmp_path: Path,
    ) -> None:
        data_dir = tmp_path / "demo_isolation"
        base_state = list_datafiles(data_dir=data_dir)
        my_db = Path(base_state["active_db_path"])

        # Seed market prices on my_household so demo import runs 100% from fast ATTACH copy
        from ebenezer.market_data import ensure_market_data_seeded

        ensure_market_data_seeded(db_path=my_db)
        user_acct = create_account(
            name="Personal Checking",
            account_type="checking",
            owner="person_1",
            db_path=my_db,
        )
        today = eastern_today()
        create_transaction(
            account_id=user_acct["id"],
            posted_date=(today - timedelta(days=15)).isoformat(),
            tx_type="opening_cash",
            payee="Starting Cash",
            amount=8888.88,
            category="opening",
            db_path=my_db,
        )

        demo_dict = shift_sample_dates(json.loads(DEMO_DATA_FILE.read_text(encoding="utf-8")), today=today)
        demo_res = ensure_demo_datafile(demo_dict, data_dir=data_dir)
        assert demo_res["active_slug"] == DEMO_DATAFILE_SLUG
        assert demo_res["active_display_name"] == DEMO_DATAFILE_DISPLAY_NAME
        assert demo_res["datafile"]["is_demo"] is True
        assert demo_res["datafile"]["account_count"] == len(demo_dict["tables"]["accounts"])

        # Mutate demo_household, then refresh via ensure_demo_datafile again
        demo_db = Path(demo_res["active_db_path"])
        create_account(name="Extra Scratch Account", account_type="cash", owner="person_1", db_path=demo_db)
        assert len(list_accounts(db_path=demo_db)) == len(demo_dict["tables"]["accounts"]) + 1

        refreshed = ensure_demo_datafile(demo_dict, data_dir=data_dir)
        assert len(refreshed["files"]) == 2
        assert refreshed["datafile"]["account_count"] == len(demo_dict["tables"]["accounts"])

        # Verify my_household was never touched
        back = switch_datafile(DEFAULT_DATAFILE_SLUG, data_dir=data_dir)
        assert back["active_slug"] == DEFAULT_DATAFILE_SLUG
        user_accts = list_accounts(db_path=my_db)
        assert len(user_accts) == 1
        assert user_accts[0]["name"] == "Personal Checking"
        assert user_accts[0]["cash_balance"] == pytest.approx(8888.88)

        # Load two additional named sample scenarios (`demo_starter_debt_paydown` & `demo_rmd_and_inherited_ira`),
        # verify `is_demo` is True on all demo_* slugs, switch across them, and delete one cleanly.
        from sample_fixtures import SAMPLES_DIR
        from ebenezer.datafile_manager import delete_datafile, is_demo_datafile_slug

        assert is_demo_datafile_slug(DEMO_DATAFILE_SLUG) is True
        assert is_demo_datafile_slug("demo_starter_debt_paydown") is True
        assert is_demo_datafile_slug(DEFAULT_DATAFILE_SLUG) is False

        starter_dict = shift_sample_dates(
            json.loads((SAMPLES_DIR / "starter_debt_paydown.json").read_text(encoding="utf-8")),
            today=today,
        )
        starter_res = ensure_demo_datafile(
            starter_dict,
            sample_name="starter_debt_paydown",
            data_dir=data_dir,
        )
        assert starter_res["active_slug"] == "demo_starter_debt_paydown"
        assert starter_res["active_display_name"] == "Demo: Starter & Debt"
        assert starter_res["datafile"]["is_demo"] is True

        rmd_dict = shift_sample_dates(
            json.loads((SAMPLES_DIR / "rmd_and_inherited_ira.json").read_text(encoding="utf-8")),
            today=today,
        )
        rmd_res = ensure_demo_datafile(
            rmd_dict,
            sample_name="rmd_and_inherited_ira",
            data_dir=data_dir,
        )
        assert rmd_res["active_slug"] == "demo_rmd_and_inherited_ira"
        assert rmd_res["active_display_name"] == "Demo: RMDs & Inherited IRA"
        assert rmd_res["datafile"]["is_demo"] is True
        assert len(rmd_res["files"]) == 4

        del_starter = delete_datafile("demo_starter_debt_paydown", data_dir=data_dir)
        assert "demo_starter_debt_paydown" not in {f["slug"] for f in del_starter["files"]}

        with pytest.raises(ValueError, match="Invalid sample_name"):
            ensure_demo_datafile(demo_dict, sample_name="../evil", data_dir=data_dir)
        with pytest.raises(ValueError, match="Invalid sample_name"):
            ensure_demo_datafile(demo_dict, sample_name=True, data_dir=data_dir)  # type: ignore[arg-type]

    def test_corrupt_metadata_fails_fast_and_multithreaded_operations_are_safe(
        self,
        tmp_path: Path,
    ) -> None:
        bad_dir = tmp_path / "corrupt_meta"
        bad_dir.mkdir()
        (bad_dir / ACTIVE_DATAFILE_METADATA_FILENAME).write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError, match="Corrupt"):
            list_datafiles(data_dir=bad_dir)

        tampered_dir = tmp_path / "tampered_meta"
        tampered_dir.mkdir()
        (tampered_dir / ACTIVE_DATAFILE_METADATA_FILENAME).write_text(
            json.dumps(
                {
                    "active_slug": "../outside",
                    "files": [{"slug": "../outside", "display_name": "Evil"}],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            list_datafiles(data_dir=tampered_dir)

        # Concurrent multi-threaded creation & listing
        conc_dir = tmp_path / "concurrent_store"
        list_datafiles(data_dir=conc_dir)

        def _worker(idx: int) -> str:
            res = create_datafile(f"Concurrent Plan {idx}", data_dir=conc_dir, switch_to=(idx % 2 == 0))
            return str(res["datafile"]["slug"])

        with ThreadPoolExecutor(max_workers=6) as pool:
            slugs = list(pool.map(_worker, range(1, 9)))

        assert len(set(slugs)) == 8
        final_state = list_datafiles(data_dir=conc_dir)
        # my_household + 8 created files = 9 files
        assert len(final_state["files"]) == 9
        for f_entry in final_state["files"]:
            with closing(sqlite3.connect(f_entry["db_path"])) as check_conn:
                assert check_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    def test_create_datafile_seeds_user_profile_from_source_db_at_version_1(
        self,
        tmp_path: Path,
    ) -> None:
        from ebenezer.database import get_user_profile, update_user_profile

        data_dir = tmp_path / "profile_seed_store"
        initial = list_datafiles(data_dir=data_dir)
        base_db = Path(initial["active_db_path"])
        now_yr = eastern_today().year

        update_user_profile(
            {
                "person_1_name": "Jordan",
                "birth_year": now_yr - 61,
                "retirement_age": 62,
                "has_partner": True,
                "person_2_name": "Taylor",
                "spouse_birth_year": now_yr - 59,
                "spouse_retirement_age": 60,
                "state": "WA",
                "state_tax_rate": 0.0,
                "filing_status": "married_filing_jointly",
                "market_poll_interval": "Manual",
            },
            db_path=base_db,
        )

        created = create_datafile(
            "Household Scenario B",
            data_dir=data_dir,
            switch_to=True,
            seed_profile_from_db=base_db,
        )
        seeded_db = Path(created["active_db_path"])
        seeded_prof = get_user_profile(db_path=seeded_db)
        assert seeded_prof["person_1_name"] == "Jordan"
        assert int(seeded_prof["birth_year"]) == now_yr - 61
        assert int(seeded_prof["age"]) == 61
        assert seeded_prof["person_2_name"] == "Taylor"
        assert int(seeded_prof["spouse_birth_year"]) == now_yr - 59
        assert int(seeded_prof["spouse_age"]) == 59
        assert seeded_prof["state"] == "WA"
        assert float(seeded_prof["state_tax_rate"]) == pytest.approx(0.0)
        assert seeded_prof["market_poll_interval"] == "Manual"
        assert int(seeded_prof["version"]) == 1

    def test_resolve_datafile_slug_for_db_path_matches_active_datafile_under_env_db_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from ebenezer.secrets_store import resolve_datafile_slug_for_db_path

        single_dir = tmp_path / "single_env_dir"
        single_dir.mkdir(parents=True, exist_ok=True)
        single_db = single_dir / "custom_test.db"
        monkeypatch.setenv("EBENEZER_DATA_DIR", str(single_dir))
        monkeypatch.setenv("EBENEZER_DB_PATH", str(single_db))
        monkeypatch.delenv("EBENEZER_MULTI_FILE_ENABLED", raising=False)

        # Single-file EBENEZER_DB_PATH without active_datafile.json maps to my_household
        assert resolve_datafile_slug_for_db_path(db_path=None) == DEFAULT_DATAFILE_SLUG

        # Unset EBENEZER_DB_PATH with no active_datafile.json defaults to my_household
        monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
        assert resolve_datafile_slug_for_db_path(db_path=None) == DEFAULT_DATAFILE_SLUG

        # Multi-file active_datafile.json takes precedence even when EBENEZER_DB_PATH is set
        multi_dir = tmp_path / "multi_env_dir"
        list_datafiles(data_dir=multi_dir)
        create_datafile("Parents Trust", data_dir=multi_dir, switch_to=True)
        monkeypatch.setenv("EBENEZER_DATA_DIR", str(multi_dir))
        monkeypatch.setenv("EBENEZER_DB_PATH", str(multi_dir / "ebenezer.db"))
        assert resolve_datafile_slug_for_db_path(db_path=None) == "parents_trust"
        assert resolve_datafile_slug_for_db_path(db_path=None, data_dir=multi_dir) == "parents_trust"

        # Standalone arbitrary .db paths receive deterministic collision-free db_<sha256[:16]> slugs
        other_a = tmp_path / "scratch_a.db"
        other_b = tmp_path / "scratch_b.db"
        slug_a = resolve_datafile_slug_for_db_path(db_path=other_a)
        slug_b = resolve_datafile_slug_for_db_path(db_path=other_b)
        assert slug_a.startswith("db_") and slug_b.startswith("db_") and slug_a != slug_b

        # Symlinked active_datafile.json is rejected
        bad_dir = tmp_path / "bad_meta_dir"
        bad_dir.mkdir(parents=True, exist_ok=True)
        real_meta = tmp_path / "real_meta.json"
        real_meta.write_text('{"active_slug": "my_household"}', encoding="utf-8")
        (bad_dir / ACTIVE_DATAFILE_METADATA_FILENAME).symlink_to(real_meta)
        with pytest.raises(ValueError, match="symbolic link"):
            resolve_datafile_slug_for_db_path(db_path=None, data_dir=bad_dir)

    def test_unlinked_non_active_datafile_is_auto_pruned_from_manifest(
        self,
        tmp_path: Path,
    ) -> None:
        from ebenezer.datafile_manager import get_datafiles_status_readonly

        data_dir = tmp_path / "prune_store"
        initial = list_datafiles(data_dir=data_dir)
        my_db = Path(initial["active_db_path"])
        acct = create_account(
            name="Primary Checking",
            account_type="checking",
            owner="person_1",
            db_path=my_db,
        )
        assert acct["id"] > 0

        ghost = create_datafile("Demo Household", data_dir=data_dir, switch_to=False)
        ghost_slug = ghost["datafile"]["slug"]
        ghost_db = Path(ghost["datafile"]["db_path"])
        assert ghost_db.is_file()
        assert len(list_datafiles(data_dir=data_dir)["files"]) == 2

        # Simulate manual Finder/Terminal deletion of the non-active .db file and sidecars
        for p in (ghost_db, Path(f"{ghost_db}-wal"), Path(f"{ghost_db}-shm")):
            if p.exists():
                p.unlink()

        refreshed = get_datafiles_status_readonly(data_dir=data_dir)
        assert refreshed["active_slug"] == DEFAULT_DATAFILE_SLUG
        assert [f["slug"] for f in refreshed["files"]] == [DEFAULT_DATAFILE_SLUG]

        disk_meta = json.loads((data_dir / ACTIVE_DATAFILE_METADATA_FILENAME).read_text(encoding="utf-8"))
        assert [f["slug"] for f in disk_meta["files"]] == [DEFAULT_DATAFILE_SLUG]
        assert len(list_accounts(db_path=my_db)) == 1
        with pytest.raises(ValueError, match="does not exist"):
            switch_datafile(ghost_slug, data_dir=data_dir)

    def test_import_sqlite_datafile_validation_dedup_blank_starter_and_api_route(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import base64
        from contextlib import closing
        import os
        import sqlite3
        from fastapi.testclient import TestClient

        from ebenezer.datafile_manager import import_sqlite_datafile, is_demo_datafile_slug
        from ebenezer.db.connection import get_db_connection, init_database
        from ebenezer.db.profile_and_quotes import get_user_profile
        from ebenezer.db.transactions import create_transaction
        from ebenezer.main import app

        # Build a populated source Ebenezer Money .db file outside the target data_dir
        ext_src_db = tmp_path / "external_source" / "my_household.db"
        ext_src_db.parent.mkdir(parents=True, exist_ok=True)
        init_database(db_path=ext_src_db)
        src_acct = create_account(
            name="Imported Checking",
            account_type="checking",
            owner="person_1",
            db_path=ext_src_db,
        )
        create_transaction(
            account_id=src_acct["id"],
            posted_date="2026-02-15",
            amount=4250.50,
            payee="Direct Deposit",
            category="salary",
            tx_type="cash_in",
            db_path=ext_src_db,
        )
        with get_db_connection(db_path=ext_src_db, write=True) as sconn:
            sconn.execute(
                "UPDATE user_profile SET person_1_name = 'Imported Alice', profile_configured = 1, "
                "onboarding_completed = 0, enable_simplefin = 1, "
                "gdrive_sync_path = '/tmp/foreign_machine_sync' WHERE id = 1"
            )
        with closing(sqlite3.connect(str(ext_src_db), isolation_level=None)) as ck_conn:
            ck_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        valid_db_bytes = ext_src_db.read_bytes()

        target_dir = tmp_path / "target_store"

        # 1. Invalid or untrusted schema inputs rejected cleanly without corrupting target_dir
        with pytest.raises(ValueError, match="empty"):
            import_sqlite_datafile(b"", filename="empty.db", data_dir=target_dir)
        with pytest.raises(ValueError, match="not a valid Ebenezer Money SQLite"):
            import_sqlite_datafile(b"not a sqlite file at all" * 10, filename="bad.db", data_dir=target_dir)

        non_wc_db = tmp_path / "chrome_cookies.sqlite"
        with closing(sqlite3.connect(str(non_wc_db))) as cconn:
            cconn.execute("CREATE TABLE cookies (host TEXT, value TEXT)")
            cconn.commit()
        with pytest.raises(ValueError, match="missing core tables"):
            import_sqlite_datafile(non_wc_db.read_bytes(), filename="chrome_cookies.sqlite", data_dir=target_dir)

        stale_ver_db = tmp_path / "old_080.db"
        stale_ver_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(stale_ver_db))) as vconn:
            vconn.execute("UPDATE system_state SET app_version = '0.8.0' WHERE id = 1")
            vconn.commit()
        with pytest.raises(ValueError, match="0.8.0"):
            import_sqlite_datafile(stale_ver_db.read_bytes(), filename="old_080.db", data_dir=target_dir)

        trigger_db = tmp_path / "untrusted_trigger.db"
        trigger_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(trigger_db))) as tconn:
            tconn.execute(
                "CREATE TRIGGER evil_profile_trg AFTER UPDATE ON user_profile "
                "BEGIN DELETE FROM transactions; END;"
            )
            tconn.commit()
        with pytest.raises(ValueError, match="unsupported trigger object 'evil_profile_trg'"):
            import_sqlite_datafile(
                trigger_db.read_bytes(), filename="untrusted_trigger.db", data_dir=target_dir
            )

        view_db = tmp_path / "untrusted_view.db"
        view_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(view_db))) as vw_conn:
            vw_conn.execute("CREATE VIEW suspicious_view AS SELECT 1 AS x")
            vw_conn.commit()
        with pytest.raises(ValueError, match="unsupported view object 'suspicious_view'"):
            import_sqlite_datafile(
                view_db.read_bytes(), filename="untrusted_view.db", data_dir=target_dir
            )

        vtab_db = tmp_path / "untrusted_vtab.db"
        vtab_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(vtab_db))) as vt_conn:
            vt_conn.execute("CREATE VIRTUAL TABLE evil_fts USING fts5(body)")
            vt_conn.commit()
        with pytest.raises(ValueError, match="unsupported .* object 'evil_fts'"):
            import_sqlite_datafile(
                vtab_db.read_bytes(), filename="untrusted_vtab.db", data_dir=target_dir
            )

        fk_broken_db = tmp_path / "fk_broken.db"
        fk_broken_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(fk_broken_db))) as fk_conn:
            fk_conn.execute("PRAGMA foreign_keys=OFF;")
            fk_conn.execute("UPDATE transactions SET account_id = 999999")
            fk_conn.commit()
        with pytest.raises(ValueError, match="foreign-key integrity"):
            import_sqlite_datafile(
                fk_broken_db.read_bytes(), filename="fk_broken.db", data_dir=target_dir
            )

        bad_tz_db = tmp_path / "bad_tz.db"
        bad_tz_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(bad_tz_db))) as tz_conn:
            tz_conn.execute(
                "UPDATE user_profile SET user_timezone = 'Mars/Olympus_Mons' WHERE id = 1"
            )
            tz_conn.commit()
        with pytest.raises(ValueError, match="timezone|Mars/Olympus_Mons"):
            import_sqlite_datafile(
                bad_tz_db.read_bytes(), filename="bad_tz.db", data_dir=target_dir
            )

        no_mp_db = tmp_path / "no_market_prices.db"
        no_mp_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(no_mp_db))) as nmp_conn:
            nmp_conn.execute("DROP TABLE market_prices")
            nmp_conn.commit()
        with pytest.raises(ValueError, match="missing required Ebenezer Money tables: market_prices"):
            import_sqlite_datafile(
                no_mp_db.read_bytes(), filename="no_market_prices.db", data_dir=target_dir
            )

        no_capex_db = tmp_path / "no_capex.db"
        no_capex_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(no_capex_db))) as ncx_conn:
            ncx_conn.execute("DROP TABLE capex_items")
            ncx_conn.commit()
        with pytest.raises(ValueError, match="missing required Ebenezer Money tables: capex_items"):
            import_sqlite_datafile(
                no_capex_db.read_bytes(), filename="no_capex.db", data_dir=target_dir
            )

        trunc_cols_db = tmp_path / "trunc_accounts.db"
        trunc_cols_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(trunc_cols_db))) as tc_conn:
            tc_conn.execute("PRAGMA foreign_keys=OFF;")
            tc_conn.execute("DELETE FROM transactions")
            tc_conn.execute("DROP TABLE accounts")
            tc_conn.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, name TEXT)")
            tc_conn.commit()
        with pytest.raises(ValueError, match="missing required columns on 'accounts'"):
            import_sqlite_datafile(
                trunc_cols_db.read_bytes(), filename="trunc_accounts.db", data_dir=target_dir
            )

        no_primary_port_db = tmp_path / "no_primary_port.db"
        no_primary_port_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(no_primary_port_db))) as npp_conn:
            npp_conn.execute("PRAGMA foreign_keys=OFF;")
            npp_conn.execute("DELETE FROM portfolios")
            npp_conn.commit()
        with pytest.raises(ValueError, match="primary portfolio"):
            import_sqlite_datafile(
                no_primary_port_db.read_bytes(), filename="no_primary_port.db", data_dir=target_dir
            )

        inf_amt_db = tmp_path / "inf_amount.db"
        inf_amt_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(inf_amt_db))) as inf_conn:
            inf_conn.execute("UPDATE transactions SET amount = 9e999")
            inf_conn.commit()
        with pytest.raises(ValueError, match="non-finite|invalid"):
            import_sqlite_datafile(
                inf_amt_db.read_bytes(), filename="inf_amount.db", data_dir=target_dir
            )

        bad_ss_db = tmp_path / "bad_saved_strategy.db"
        bad_ss_db.write_bytes(valid_db_bytes)
        with closing(sqlite3.connect(str(bad_ss_db))) as bss_conn:
            bss_conn.execute(
                "INSERT INTO saved_strategies (id, name, sleeves_json, created_at, updated_at) "
                "VALUES ('bad1', 'Corrupt Strategy', '{not_json', '2026-02-01', '2026-02-01')"
            )
            bss_conn.commit()
        with pytest.raises(ValueError):
            import_sqlite_datafile(
                bad_ss_db.read_bytes(), filename="bad_saved_strategy.db", data_dir=target_dir
            )

        # Protect renamed starter datafile & switch_to=False from in-place overwrite
        renamed_dir = tmp_path / "renamed_starter_store"
        list_datafiles(data_dir=renamed_dir)
        rename_datafile(DEFAULT_DATAFILE_SLUG, "Paul Custom Plan", data_dir=renamed_dir)
        res_keep_renamed = import_sqlite_datafile(
            valid_db_bytes,
            filename="my_household.db",
            data_dir=renamed_dir,
        )
        assert len(res_keep_renamed["files"]) == 2
        assert {f["display_name"] for f in res_keep_renamed["files"]} == {
            "Paul Custom Plan",
            "My Household",
        }

        noswitch_dir = tmp_path / "noswitch_starter_store"
        list_datafiles(data_dir=noswitch_dir)
        res_noswitch = import_sqlite_datafile(
            valid_db_bytes,
            filename="my_household.db",
            data_dir=noswitch_dir,
            switch_to=False,
        )
        assert res_noswitch["active_slug"] == DEFAULT_DATAFILE_SLUG
        assert len(res_noswitch["files"]) == 2
        assert res_noswitch["datafile"]["display_name"] == "My Household (2)"

        # Live runtime mode (`EBENEZER_OFFLINE_MARKET_DATA="0"`) must make 0 outbound Yahoo calls
        # during `import_sqlite_datafile` even on a 0-EOD database
        from ebenezer import market_data as md_mod

        yahoo_calls = 0

        def _forbid_yahoo_session(*_a: object, **_kw: object) -> object:
            nonlocal yahoo_calls
            yahoo_calls += 1
            raise AssertionError("import_sqlite_datafile must not make outbound Yahoo calls")

        monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
        monkeypatch.setattr(md_mod, "_get_yahoo_session", _forbid_yahoo_session)
        zero_net_dir = tmp_path / "zero_net_store"
        res_zero_net = import_sqlite_datafile(
            valid_db_bytes,
            filename="offline_safe_household.db",
            data_dir=zero_net_dir,
        )
        assert res_zero_net["imported"] is True
        assert yahoo_calls == 0
        monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")

        # Bump untouched starter's state_revision to 42 first and verify replace_blank_starter floors above 42
        starter_info = list_datafiles(data_dir=target_dir)
        starter_db_path = Path(starter_info["active_db_path"])
        with get_db_connection(db_path=starter_db_path, write=True) as st_conn:
            st_conn.execute("UPDATE system_state SET state_revision = 42 WHERE id = 1")

        # 2. Importing `my_household.db` onto an untouched blank starter replaces `my_household` in place
        res1 = import_sqlite_datafile(
            valid_db_bytes,
            filename="my_household.db",
            data_dir=target_dir,
        )
        assert res1["imported"] is True
        assert res1["active_slug"] == DEFAULT_DATAFILE_SLUG
        assert len(res1["files"]) == 1
        assert res1["row_counts"] == {"accounts": 1, "transactions": 1}
        imp_db_path = Path(res1["active_db_path"])
        if os.name != "nt":
            assert (imp_db_path.stat().st_mode & 0o777) == 0o600
        with get_db_connection(db_path=imp_db_path, write=False) as rev_conn:
            imp_rev = int(
                rev_conn.execute(
                    "SELECT state_revision FROM system_state WHERE id = 1"
                ).fetchone()["state_revision"]
            )
        assert imp_rev >= 43
        prof1 = get_user_profile(db_path=imp_db_path)
        assert prof1["person_1_name"] == "Imported Alice"
        assert prof1["gdrive_sync_path"] == ""
        assert bool(prof1["enable_simplefin"]) is False
        assert bool(prof1["onboarding_completed"]) is True

        # 3. Importing `my_household.db` again deduplicates to `"My Household (2)"` without overwriting
        res2 = import_sqlite_datafile(
            valid_db_bytes,
            filename="my_household.db",
            data_dir=target_dir,
        )
        assert res2["active_slug"] == "my_household_2"
        assert res2["datafile"]["display_name"] == "My Household (2)"
        assert len(res2["files"]) == 2

        # Filename starting with `demo_` is never classified as a disposable built-in demo file
        res_demo_named = import_sqlite_datafile(
            valid_db_bytes,
            filename="demo_family_plan.db",
            data_dir=target_dir,
        )
        assert is_demo_datafile_slug(res_demo_named["datafile"]["slug"]) is False

        # 4. FastAPI `POST /api/datafiles/import-db` multipart + JSON + HTTP 413 cap
        api_dir = tmp_path / "api_store"
        monkeypatch.setenv("EBENEZER_DATA_DIR", str(api_dir))
        monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)

        with TestClient(app) as client:
            mp_resp = client.post(
                "/api/datafiles/import-db",
                files={"file": ("family_archive.db", valid_db_bytes, "application/vnd.sqlite3")},
            )
            assert mp_resp.status_code == 200
            mp_json = mp_resp.json()
            assert mp_json["datafile"]["display_name"] == "Family Archive"
            assert mp_json["row_counts"] == {"accounts": 1, "transactions": 1}

            b64_resp = client.post(
                "/api/datafiles/import-db",
                json={
                    "filename": "family_archive.db",
                    "raw_bytes_b64": base64.b64encode(valid_db_bytes).decode("ascii"),
                },
            )
            assert b64_resp.status_code == 200
            assert b64_resp.json()["datafile"]["display_name"] == "Family Archive (2)"

            bad_resp = client.post(
                "/api/datafiles/import-db",
                files={"file": ("not_db.db", b"plain text bytes", "application/octet-stream")},
            )
            assert bad_resp.status_code == 400

            monkeypatch.setenv("EBENEZER_MAX_UPLOAD_MB", "0.001")
            too_big = client.post(
                "/api/datafiles/import-db",
                files={"file": ("huge.db", valid_db_bytes, "application/vnd.sqlite3")},
            )
            assert too_big.status_code == 413




