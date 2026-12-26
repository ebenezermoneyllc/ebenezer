"""
Unit tests for Ebenezer Money's standalone AST + git-diff affected-test selector (`scripts/run_affected_tests.py`).
"""

from datetime import date
import json
import os
from pathlib import Path
import subprocess

import pytest

from scripts.run_affected_tests import (
    DEFERRED_GUI_MODULES,
    DEFERRED_GUI_SUITE_TESTS,
    DEFERRED_RELEASE_MODULES,
    DEFERRED_RELEASE_SUITE_TESTS,
    EXCLUDED_SCAN_DIRS,
    FAST_GUI_E2E_ORACLE_TEST,
    FAST_SPINE_CONTRACT_TESTS,
    HEAVY_SINGLE_TEST_FILENAMES,
    PATCH_VERSION_CONTRACT_TESTS,
    build_pytest_command,
    build_reverse_dependency_graph,
    compute_modified_top_level_symbols,
    detect_patch_only_version_bump,
    extract_ast_imported_modules,
    list_all_repo_tests,
    main,
    path_to_module_name,
    resolve_default_worker_count,
    resolve_tab_scoped_gui_suites,
    select_affected_tests,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_path_to_module_and_ast_extraction():
    assert path_to_module_name("ebenezer/finance/tax_engine.py") == "ebenezer.finance.tax_engine"
    assert path_to_module_name("ebenezer/finance/__init__.py") == "ebenezer.finance"
    assert path_to_module_name("README.md") is None

    src = """
import ebenezer.database
from ebenezer.finance import tax_engine
from .core import calculate_cagr
import sample_fixtures
"""
    mods = extract_ast_imported_modules(src, "ebenezer.finance.portfolio_engine", is_package_init=False)
    assert "ebenezer.database" in mods
    assert "ebenezer.finance.tax_engine" in mods
    assert "ebenezer.finance.core" in mods
    assert "sample_fixtures" in mods
    # Exact module recording must not pull parent package `__init__.py` hubs
    assert "ebenezer" not in mods

    known = {
        "ebenezer",
        "ebenezer.db",
        "ebenezer.db.connection",
        "ebenezer.db.reconcile_and_capex",
        "ebenezer.finance",
        "ebenezer.finance.tax_engine",
    }
    facade_map = {
        "get_db_connection": "ebenezer.db.connection",
        "reconcile_account": "ebenezer.db.reconcile_and_capex",
    }
    src_known = """
from ebenezer.db import connection
from ebenezer.finance.tax_engine import calculate_federal_tax
from ebenezer.database import reconcile_account
"""
    mods_known = extract_ast_imported_modules(
        src_known,
        "tests.synthetic",
        is_package_init=False,
        known_modules=known,
        database_facade_map=facade_map,
    )
    assert "ebenezer" not in mods_known
    assert "ebenezer.db" not in mods_known
    assert "ebenezer.finance" not in mods_known
    assert mods_known == {
        "ebenezer.db.connection",
        "ebenezer.finance.tax_engine",
        "ebenezer.db.reconcile_and_capex",
    }


def test_iterative_runs_defer_heavy_gui_suites_until_gui_or_full_flag():
    for edited_file in (
        "ebenezer/finance/tax_engine.py",
        "ebenezer/main.py",
        "ebenezer/models.py",
        "ebenezer/static/js/eb_core.js",
        "ebenezer/static/js/tab_portfolios.js",
        "ebenezer/static/js/tab_reports.js",
        "ebenezer/static/css/styles.css",
        "ebenezer/templates/index.html",
    ):
        sel = select_affected_tests(
            REPO_ROOT,
            files=[edited_file],
            gui=False,
        )
        assert not sel.full_suite
        assert "tests/test_gui_inventory_and_copy.py" not in sel.selected_tests
        assert "tests/test_gui_overview_and_guides.py" not in sel.selected_tests
        assert "tests/test_gui_accounts_and_reconcile.py" not in sel.selected_tests
        assert "tests/test_gui_profile_and_settings.py" not in sel.selected_tests
        assert "tests/test_gui_portfolios.py" not in sel.selected_tests
        assert "tests/test_gui_projections.py" not in sel.selected_tests
        assert "tests/test_gui_reports.py" not in sel.selected_tests
        assert "tests/test_guardrails_settings_ui.py" not in sel.selected_tests
        assert "tests/test_mobile_viewport_and_responsive_layout.py" not in sel.selected_tests
        assert not any(t.startswith("tests/e2e/") for t in sel.selected_tests)

    sel_tax = select_affected_tests(
        REPO_ROOT,
        files=["ebenezer/finance/tax_engine.py"],
        gui=False,
    )
    assert "tests/test_tax_engine_regression.py" in sel_tax.selected_tests
    assert "tests/test_statutory_bracket_inflation_and_deflation.py" in sel_tax.selected_tests
    assert "tests/test_api_and_snapshot.py" in sel_tax.selected_tests
    assert "tests/test_sample_files.py" in sel_tax.selected_tests
    assert "tests/test_standalone_boundary.py" in sel_tax.selected_tests
    assert "tests/test_antagonistic_tax_engine_convergence.py" in DEFERRED_RELEASE_SUITE_TESTS
    assert not (DEFERRED_RELEASE_SUITE_TESTS & set(sel_tax.selected_tests))

    existing_gui_suites = {
        t for t in DEFERRED_GUI_SUITE_TESTS if (REPO_ROOT / t).is_file()
    }

    # Explicit `--gui` flag includes fast GUI/viewport/oracle suites while deferring slow release E2E tiers
    sel_gui = select_affected_tests(
        REPO_ROOT,
        files=["ebenezer/finance/tax_engine.py"],
        gui=True,
    )
    assert existing_gui_suites.issubset(set(sel_gui.selected_tests))
    assert not any(
        t.startswith("tests/e2e/") and t != FAST_GUI_E2E_ORACLE_TEST
        for t in sel_gui.selected_tests
    )
    cmd_gui_default = build_pytest_command(sel_gui)
    assert cmd_gui_default[cmd_gui_default.index("-n") + 1] == resolve_default_worker_count()

    # `--gui` with zero changed files runs existing deferred GUI suites (and zero release E2E tiers)
    sel_gui_only = select_affected_tests(
        REPO_ROOT,
        files=[],
        gui=True,
    )
    assert existing_gui_suites.issubset(set(sel_gui_only.selected_tests))
    assert not any(
        t.startswith("tests/e2e/") and t != FAST_GUI_E2E_ORACLE_TEST
        for t in sel_gui_only.selected_tests
    )

    # `--e2e` alone enables all tests/e2e/* without pulling in non-E2E DEFERRED_GUI_SUITE_TESTS
    sel_e2e_only = select_affected_tests(
        REPO_ROOT,
        files=[],
        e2e=True,
    )
    assert any(t.startswith("tests/e2e/test_e2e_tier") for t in sel_e2e_only.selected_tests)
    assert "tests/test_gui_inventory_and_copy.py" not in sel_e2e_only.selected_tests
    assert "tests/test_gui_accounts_and_reconcile.py" not in sel_e2e_only.selected_tests
    assert "tests/test_mobile_viewport_and_responsive_layout.py" not in sel_e2e_only.selected_tests

    # `--release` runs the complete pre-release verification suite (unit, fuzz, GUI, and E2E tiers)
    sel_release = select_affected_tests(REPO_ROOT, release=True)
    assert sel_release.full_suite is True
    assert sel_release.mode == "release"
    assert existing_gui_suites.issubset(set(sel_release.selected_tests))
    assert DEFERRED_RELEASE_SUITE_TESTS.issubset(set(sel_release.selected_tests))
    assert any(t.startswith("tests/e2e/test_e2e_tier") for t in sel_release.selected_tests)

    cmd = build_pytest_command(sel_gui, workers="4")
    assert "-n" in cmd and "4" in cmd
    assert "--dist" in cmd and "worksteal" in cmd


def test_direct_gui_test_file_modification_stays_deferred_until_gui_flag(capsys):
    sel_wiring = select_affected_tests(
        REPO_ROOT,
        files=["tests/test_gui_inventory_and_copy.py"],
        gui=False,
    )
    assert "tests/test_gui_inventory_and_copy.py" not in sel_wiring.selected_tests
    assert sel_wiring.selected_tests == ["tests/test_standalone_boundary.py"]

    sel_guardrails_deferred = select_affected_tests(
        REPO_ROOT,
        files=["tests/test_guardrails_settings_ui.py"],
        gui=False,
    )
    assert sel_guardrails_deferred.selected_tests == ["tests/test_standalone_boundary.py"]

    sel_guardrails_gui = select_affected_tests(
        REPO_ROOT,
        files=["tests/test_guardrails_settings_ui.py"],
        gui=True,
    )
    assert "tests/test_guardrails_settings_ui.py" in sel_guardrails_gui.selected_tests

    sel_mobile = select_affected_tests(
        REPO_ROOT,
        files=[
            "ebenezer/templates/index.html",
            "tests/test_gui_inventory_and_copy.py",
            "tests/test_gui_accounts_and_reconcile.py",
            "tests/test_guardrails_settings_ui.py",
            "tests/test_mobile_viewport_and_responsive_layout.py",
        ],
        gui=False,
    )
    assert not (DEFERRED_GUI_SUITE_TESTS & set(sel_mobile.selected_tests))

    # Passing ONLY an E2E test file still runs that targeted E2E file directly (`-n 4`)
    sel_e2e_direct = select_affected_tests(
        REPO_ROOT,
        files=["tests/e2e/test_e2e_tier3_cross_feature.py"],
        gui=False,
    )
    assert sel_e2e_direct.selected_tests == ["tests/e2e/test_e2e_tier3_cross_feature.py"]

    assert "test_e2e_scenario_gui_oracle.py" in HEAVY_SINGLE_TEST_FILENAMES
    sel_oracle_gui = select_affected_tests(
        REPO_ROOT,
        files=["tests/e2e/test_e2e_scenario_gui_oracle.py"],
        gui=True,
    )
    cmd_oracle_gui = build_pytest_command(sel_oracle_gui)
    assert "-n" in cmd_oracle_gui and "--dist" in cmd_oracle_gui

    # Mixing an E2E test edit into an app-code diff defers E2E until `--e2e` or `--gui`
    sel_e2e_mixed = select_affected_tests(
        REPO_ROOT,
        files=["ebenezer/main.py", "tests/e2e/test_e2e_tier3_cross_feature.py"],
        gui=False,
        e2e=False,
    )
    assert not any(t.startswith("tests/e2e/") for t in sel_e2e_mixed.selected_tests)

    # Routine `database.py` / `market_data.py` edits skip heavy `test_guides_shard_*` suites
    sel_db = select_affected_tests(REPO_ROOT, files=["ebenezer/database.py"], gui=False)
    assert not any(t.startswith("tests/test_guides_shard_") for t in sel_db.selected_tests)

    # Direct guide loader or guide content edits select `test_guides_shard_*`
    sel_guide = select_affected_tests(REPO_ROOT, files=["ebenezer/guides_loader.py"], gui=False)
    assert any(t.startswith("tests/test_guides_shard_") for t in sel_guide.selected_tests)

    rc = main(
        ["--files", "ebenezer/main.py", "--gui", "--list", "--json"],
        default_repo_root=REPO_ROOT,
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    existing_gui_suites = {
        t for t in DEFERRED_GUI_SUITE_TESTS if (REPO_ROOT / t).is_file()
    }
    assert existing_gui_suites.issubset(set(parsed["selected_tests"]))
    assert not any(
        t.startswith("tests/e2e/") and t != FAST_GUI_E2E_ORACLE_TEST
        for t in parsed["selected_tests"]
    )

    rc_rel = main(["--release", "--list", "--json"], default_repo_root=REPO_ROOT)
    assert rc_rel == 0
    parsed_rel = json.loads(capsys.readouterr().out)
    assert parsed_rel["mode"] == "release"
    assert parsed_rel["full_suite"] is True
    assert any(t.startswith("tests/e2e/test_e2e_tier") for t in parsed_rel["selected_tests"])
    cmd_rel = parsed_rel["pytest_command"]
    assert cmd_rel[cmd_rel.index("-n") + 1] == resolve_default_worker_count()
    assert "--dist" in cmd_rel and cmd_rel[cmd_rel.index("--dist") + 1] == "worksteal"


def test_foundational_files_defer_gui_and_require_explicit_full_flag():
    for foundational in (
        "ebenezer/config.py",
        "tests/sample_fixtures.py",
        "tests/conftest.py",
        "pyproject.toml",
        "pytest.ini",
    ):
        sel = select_affected_tests(REPO_ROOT, files=[foundational])
        assert sel.full_suite is False
        assert not (DEFERRED_GUI_SUITE_TESTS & set(sel.selected_tests))
        assert not any(t.startswith("tests/e2e/") for t in sel.selected_tests)
        assert len(sel.selected_tests) >= 1

    sel_cfg = select_affected_tests(REPO_ROOT, files=["ebenezer/config.py"])
    expected_cfg_tests = {
        "tests/test_standalone_boundary.py",
        "tests/test_api_and_snapshot.py",
    }
    if (
        compute_modified_top_level_symbols(
            REPO_ROOT, "ebenezer/config.py", mode="explicit_files"
        )
        is None
    ):
        expected_cfg_tests.add("tests/test_viz_config.py")
    assert expected_cfg_tests.issubset(set(sel_cfg.selected_tests))

    sel_fix = select_affected_tests(REPO_ROOT, files=["tests/sample_fixtures.py"])
    assert {
        "tests/test_sample_files.py",
        "tests/test_api_and_snapshot.py",
    }.issubset(set(sel_fix.selected_tests))

    for cfg_file in ("tests/conftest.py", "pyproject.toml", "pytest.ini", "requirements.lock"):
        sel_smoke = select_affected_tests(REPO_ROOT, files=[cfg_file])
        assert {
            "tests/test_run_affected_tests.py",
            "tests/test_standalone_boundary.py",
            "tests/test_viz_config.py",
        }.issubset(set(sel_smoke.selected_tests))

    for license_trigger in (
        "pyproject.toml",
        "requirements.lock",
        "docs/THIRD_PARTY_LICENSES.md",
        "Dockerfile",
        "LICENSE",
        "ebenezer/static/vendor/plotly.min.js",
        "tests/fixtures/ofx/THIRD_PARTY_LICENSES.md",
        "ebenezer/market_data.py",
    ):
        sel_lic = select_affected_tests(REPO_ROOT, files=[license_trigger], gui=False)
        assert "tests/test_license_compliance.py" in sel_lic.selected_tests, (
            f"Expected tests/test_license_compliance.py for {license_trigger}"
        )

    sel_conftest = select_affected_tests(REPO_ROOT, files=["tests/conftest.py"])
    assert {
        "tests/test_sample_files.py",
        "tests/test_api_and_snapshot.py",
    }.issubset(set(sel_conftest.selected_tests))

    sel_full = select_affected_tests(REPO_ROOT, full=True)
    assert sel_full.full_suite is True
    existing_gui_suites = {
        t for t in DEFERRED_GUI_SUITE_TESTS if (REPO_ROOT / t).is_file()
    }
    assert existing_gui_suites.issubset(set(sel_full.selected_tests))
    assert any(t.startswith("tests/e2e/test_e2e_tier") for t in sel_full.selected_tests)


def test_parallel_worker_defaults_all_but_two_cores():
    assert resolve_default_worker_count(8) == "6"
    assert resolve_default_worker_count(12) == "10"
    assert resolve_default_worker_count(2) == "1"
    assert resolve_default_worker_count(1) == "1"
    expected_workers = resolve_default_worker_count()

    sel_e2e_single = select_affected_tests(
        REPO_ROOT,
        files=["tests/e2e/test_e2e_tier3_cross_feature.py"],
    )
    cmd_e2e_single = build_pytest_command(sel_e2e_single)
    assert "-n" in cmd_e2e_single
    assert cmd_e2e_single[cmd_e2e_single.index("-n") + 1] == expected_workers
    assert "--dist" in cmd_e2e_single and "worksteal" in cmd_e2e_single

    sel_e2e_flag = select_affected_tests(REPO_ROOT, files=[], e2e=True)
    cmd_e2e_flag = build_pytest_command(sel_e2e_flag)
    assert cmd_e2e_flag[cmd_e2e_flag.index("-n") + 1] == expected_workers

    sel_unit_multi = select_affected_tests(REPO_ROOT, files=["ebenezer/config.py"])
    cmd_unit_multi = build_pytest_command(sel_unit_multi)
    assert cmd_unit_multi[cmd_unit_multi.index("-n") + 1] == expected_workers
    assert "--dist" in cmd_unit_multi and "worksteal" in cmd_unit_multi

    sel_full = select_affected_tests(REPO_ROOT, full=True)
    cmd_full = build_pytest_command(sel_full)
    assert cmd_full[cmd_full.index("-n") + 1] == expected_workers

    cmd_auto_normalized = build_pytest_command(sel_unit_multi, workers="auto")
    assert cmd_auto_normalized[cmd_auto_normalized.index("-n") + 1] == expected_workers

    cmd_noparallel = build_pytest_command(sel_unit_multi, no_parallel=True)
    assert "-n" not in cmd_noparallel

    cmd_override = build_pytest_command(sel_unit_multi, workers="2")
    assert cmd_override[cmd_override.index("-n") + 1] == "2"


def test_viz_config_and_modular_js_asset_selection():
    sel_viz = select_affected_tests(REPO_ROOT, files=["ebenezer/viz_config.py"], gui=False)
    assert not sel_viz.full_suite
    assert {
        "tests/test_viz_config.py",
        "tests/test_api_and_snapshot.py",
        "tests/test_sample_files.py",
        "tests/test_standalone_boundary.py",
    }.issubset(set(sel_viz.selected_tests))
    assert not (DEFERRED_GUI_SUITE_TESTS & set(sel_viz.selected_tests))
    assert not any(t.startswith("tests/e2e/") for t in sel_viz.selected_tests)

    for asset in (
        "ebenezer/static/js/tab_portfolios.js",
        "ebenezer/static/css/styles.css",
        "ebenezer/templates/index.html",
    ):
        sel_asset = select_affected_tests(REPO_ROOT, files=[asset], gui=False)
        assert not sel_asset.full_suite
        assert {
            "tests/test_viz_config.py",
            "tests/test_sample_files.py",
            "tests/test_csv_tsv_and_json_spec.py",
            "tests/test_standalone_boundary.py",
            "tests/test_origin_headers_polling_and_onboarding_ui.py",
            "tests/test_inflation_rate_and_tax_schedule_indexing.py",
        }.issubset(set(sel_asset.selected_tests))
        if asset != "ebenezer/static/css/styles.css":
            assert {
                "tests/test_return_haircut_cushions_and_calculators.py",
                "tests/test_lifecycle_stage_stepper_and_transitions.py",
                "tests/test_unselected_transfers_and_netting.py",
                "tests/test_no_hardcoded_assumptions.py",
                "tests/test_api_and_snapshot.py",
            }.issubset(set(sel_asset.selected_tests))
            sel_asset_gui = select_affected_tests(REPO_ROOT, files=[asset], gui=True)
            if asset == "ebenezer/static/js/tab_portfolios.js":
                assert DEFERRED_GUI_SUITE_TESTS & set(sel_asset_gui.selected_tests) == {
                    "tests/test_gui_portfolios.py"
                }
            else:
                assert "tests/test_guardrails_settings_ui.py" in sel_asset_gui.selected_tests
        assert not (DEFERRED_GUI_SUITE_TESTS & set(sel_asset.selected_tests))
        assert not any(t.startswith("tests/e2e/") for t in sel_asset.selected_tests)

    sel_agents = select_affected_tests(REPO_ROOT, files=[".agents/AGENTS.md"], gui=False)
    assert "tests/test_viz_config.py" in sel_agents.selected_tests
    assert "tests/test_module_cohesion_and_dag.py" in sel_agents.selected_tests

    for doc_rel in (
        "DESIGN.md",
        "docs/DEPLOYMENT_OPERATIONS.md",
        "docs/CUSTOM_REPORTS_SPEC.md",
        ".agents/skills/architecture_overview/SKILL.md",
    ):
        sel_doc = select_affected_tests(REPO_ROOT, files=[doc_rel], gui=False)
        assert "tests/test_module_cohesion_and_dag.py" in sel_doc.selected_tests

    for gov_rel in ("TRADEMARKS.md", "SECURITY.md", "CONTRIBUTING.md", ".github/workflows/ci.yml"):
        sel_gov = select_affected_tests(REPO_ROOT, files=[gov_rel], gui=False)
        assert "tests/test_license_compliance.py" in sel_gov.selected_tests
        assert "tests/test_standalone_boundary.py" in sel_gov.selected_tests

    sel_e2e = select_affected_tests(REPO_ROOT, files=[], e2e=True)
    assert any(t.startswith("tests/e2e/") for t in sel_e2e.selected_tests)


def test_zero_orphaned_tests_and_valid_runner_allowlists():
    all_repo_tests = list_all_repo_tests(REPO_ROOT)
    all_test_names = {Path(t).name for t in all_repo_tests}
    graph = build_reverse_dependency_graph(REPO_ROOT)

    for suite_rel in (
        DEFERRED_GUI_SUITE_TESTS | DEFERRED_RELEASE_SUITE_TESTS | {FAST_GUI_E2E_ORACLE_TEST}
    ):
        assert (REPO_ROOT / suite_rel).is_file(), f"Missing deferred suite on disk: {suite_rel}"

    for heavy_name in HEAVY_SINGLE_TEST_FILENAMES:
        assert heavy_name in all_test_names, f"Stale HEAVY_SINGLE_TEST_FILENAMES entry: {heavy_name}"

    for mod_name in DEFERRED_GUI_MODULES | DEFERRED_RELEASE_MODULES:
        mod_rel = graph.module_to_path.get(mod_name)
        assert mod_rel and (REPO_ROOT / mod_rel).is_file(), (
            f"Stale deferred module entry: {mod_name}"
        )

    prune_dirs = (EXCLUDED_SCAN_DIRS - {"data", "templates"}) | {".agents"}
    non_test_files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in prune_dirs)
        for fname in sorted(filenames):
            rel = (Path(dirpath) / fname).relative_to(REPO_ROOT).as_posix()
            if rel.startswith("tests/") and fname.startswith("test_") and fname.endswith(".py"):
                continue
            non_test_files.append(rel)
    if (REPO_ROOT / ".agents" / "AGENTS.md").is_file():
        non_test_files.append(".agents/AGENTS.md")

    sel_dev = select_affected_tests(REPO_ROOT, files=non_test_files, gui=False, e2e=False)
    sel_gui = select_affected_tests(REPO_ROOT, files=[], gui=True)
    sel_e2e = select_affected_tests(REPO_ROOT, files=[], e2e=True)
    sel_release = select_affected_tests(REPO_ROOT, release=True)

    reachable = (
        set(sel_dev.selected_tests)
        | set(sel_gui.selected_tests)
        | set(sel_e2e.selected_tests)
        | DEFERRED_RELEASE_SUITE_TESTS
    )
    orphaned_dev_gui_e2e = sorted(set(all_repo_tests) - reachable)
    assert orphaned_dev_gui_e2e == [], f"Orphaned test files: {orphaned_dev_gui_e2e}"
    assert "tests/test_module_cohesion_and_dag.py" in sel_dev.selected_tests
    assert set(sel_release.selected_tests) == set(all_repo_tests)

    for rel_suite in sorted(DEFERRED_RELEASE_SUITE_TESTS):
        direct_sel = select_affected_tests(REPO_ROOT, files=[rel_suite], gui=False)
        assert direct_sel.selected_tests == [rel_suite]


def test_new_data_brand_legal_ui_and_fixture_routing_rules():
    for hist_file in (
        "ebenezer/data/sp500_historical_top10_constituents.json",
        "ebenezer/data/pre2000_tb3ms_yields.json",
    ):
        sel_hist = select_affected_tests(REPO_ROOT, files=[hist_file], gui=False)
        assert {
            "tests/test_historical_data.py",
            "tests/test_historical_swr.py",
            "tests/test_yahoo_polling_safeguards.py",
            "tests/test_standalone_boundary.py",
        }.issubset(set(sel_hist.selected_tests))
        assert not any(t.startswith("tests/test_guides_shard_") for t in sel_hist.selected_tests)

    sel_brand = select_affected_tests(
        REPO_ROOT,
        files=["ebenezer/static/brand/favicon.svg"],
        gui=False,
    )
    assert "tests/test_brand_assets.py" in sel_brand.selected_tests

    sel_legal = select_affected_tests(
        REPO_ROOT,
        files=["ebenezer/data/legal/about.md"],
        gui=False,
    )
    assert {
        "tests/test_csv_tsv_and_json_spec.py",
        "tests/test_standalone_boundary.py",
    }.issubset(set(sel_legal.selected_tests))

    for ui_file in ("ebenezer/templates/index.html", "ebenezer/static/js/tab_settings.js"):
        sel_ui_dev = select_affected_tests(REPO_ROOT, files=[ui_file], gui=False)
        assert {
            "tests/test_unselected_transfers_and_netting.py",
            "tests/test_no_hardcoded_assumptions.py",
            "tests/test_api_and_snapshot.py",
        }.issubset(set(sel_ui_dev.selected_tests))
        assert "tests/test_guardrails_settings_ui.py" not in sel_ui_dev.selected_tests

        sel_ui_gui = select_affected_tests(REPO_ROOT, files=[ui_file], gui=True)
        assert "tests/test_guardrails_settings_ui.py" in sel_ui_gui.selected_tests

    for static_demo_file in (
        "scripts/build_static_demo.py",
        "ebenezer/static/js/eb_static_demo.js",
    ):
        sel_sd_dev = select_affected_tests(REPO_ROOT, files=[static_demo_file], gui=False)
        assert "tests/test_static_demo_build.py" in sel_sd_dev.selected_tests
        assert "tests/e2e/test_e2e_static_demo.py" not in sel_sd_dev.selected_tests

        sel_sd_gui = select_affected_tests(REPO_ROOT, files=[static_demo_file], gui=True)
        assert "tests/test_static_demo_build.py" in sel_sd_gui.selected_tests
        assert "tests/e2e/test_e2e_static_demo.py" in sel_sd_gui.selected_tests

    sel_builder = select_affected_tests(
        REPO_ROOT,
        files=["scripts/build_sample_fixtures.py"],
        gui=False,
    )
    assert {
        "tests/test_sample_files.py",
        "tests/test_run_affected_tests.py",
    }.issubset(set(sel_builder.selected_tests))

    for golden_rel in (
        "tests/fixtures/institutions/fidelity_brokerage.csv",
        "tests/fixtures/burndown/scenarios.json",
        "tests/fixtures/golden/fidelity_brokerage_csv.register.json",
        "scripts/build_golden_register_snapshots.py",
    ):
        sel_gold = select_affected_tests(REPO_ROOT, files=[golden_rel], gui=False)
        assert {
            "tests/test_register_reconcile_importers_and_golden.py",
            "tests/test_strict_json_upload_caps_and_cache_keys.py",
        }.issubset(set(sel_gold.selected_tests)), (
            f"Expected golden consumer tests for {golden_rel}: {sel_gold.selected_tests}"
        )

    sel_char = select_affected_tests(
        REPO_ROOT,
        files=["tests/fixtures/characterization/pair1_tx_type_inference.json"],
        gui=False,
    )
    assert "tests/test_single_filer_folding_splits_and_characterization.py" in sel_char.selected_tests

    sel_char_p5_dev = select_affected_tests(
        REPO_ROOT,
        files=["tests/fixtures/characterization/pair5_dialog_account_selects.json"],
        gui=False,
    )
    assert "tests/test_mobile_viewport_and_responsive_layout.py" not in sel_char_p5_dev.selected_tests
    assert "tests/test_standalone_boundary.py" in sel_char_p5_dev.selected_tests

    sel_char_p5_gui = select_affected_tests(
        REPO_ROOT,
        files=["tests/fixtures/characterization/pair5_dialog_account_selects.json"],
        gui=True,
    )
    assert "tests/test_mobile_viewport_and_responsive_layout.py" in sel_char_p5_gui.selected_tests

    sel_ofx = select_affected_tests(
        REPO_ROOT,
        files=["tests/fixtures/backups/v0100_clean_household.json"],
        gui=False,
    )
    assert {
        "tests/test_backup_schema_migrators_and_compatibility.py",
        "tests/test_module_cohesion_and_dag.py",
        "tests/test_standalone_boundary.py",
    }.issubset(set(sel_ofx.selected_tests))

    sel_dockerfile = select_affected_tests(REPO_ROOT, files=["Dockerfile"], gui=False)
    assert "tests/test_module_cohesion_and_dag.py" in sel_dockerfile.selected_tests
    assert "tests/test_csv_tsv_and_json_spec.py" in sel_dockerfile.selected_tests

    sel_docker_rel = select_affected_tests(REPO_ROOT, files=[".dockerignore"], e2e=True)
    assert "tests/e2e/test_e2e_tier2_boundaries.py" in sel_docker_rel.selected_tests


def test_build_sample_file_restores_os_environ_on_success_and_exception(monkeypatch, tmp_path):
    import ebenezer.db.connection as wc_db_connection
    from scripts.build_sample_fixtures import FIXTURE_SPECS, _build_sample_file

    env_keys = (
        "EBENEZER_DATA_DIR",
        "EBENEZER_DB_PATH",
        "EBENEZER_OFFLINE_MARKET_DATA",
    )

    # 1. Pre-set values (including empty string) restored on normal return
    preset = {
        "EBENEZER_DATA_DIR": str(tmp_path / "sentinel_data_dir"),
        "EBENEZER_DB_PATH": str(tmp_path / "sentinel_db.sqlite"),
        "EBENEZER_OFFLINE_MARKET_DATA": "",
    }
    for key, val in preset.items():
        monkeypatch.setenv(key, val)
    built = _build_sample_file(FIXTURE_SPECS["empty"], date.today())
    assert built["schema"] == "ebenezer_backup_v1"
    for key, val in preset.items():
        assert os.environ.get(key) == val

    # 2. Initially-unset keys stay unset (while pre-set keys keep their values) on normal return
    monkeypatch.delenv("EBENEZER_DATA_DIR", raising=False)
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    built_unset = _build_sample_file(FIXTURE_SPECS["empty"], date.today())
    assert built_unset["schema"] == "ebenezer_backup_v1"
    assert "EBENEZER_DATA_DIR" not in os.environ
    assert "EBENEZER_DB_PATH" not in os.environ
    assert os.environ.get("EBENEZER_OFFLINE_MARKET_DATA") == "0"

    # 3. Exception raised inside _build_sample_file restores both pre-set and unset keys
    def _boom(*args, **kwargs):
        raise RuntimeError("injected init_database failure")

    monkeypatch.setattr(wc_db_connection, "init_database", _boom)

    for key, val in preset.items():
        monkeypatch.setenv(key, val)
    with pytest.raises(RuntimeError, match="injected init_database failure"):
        _build_sample_file(FIXTURE_SPECS["empty"], date.today())
    for key, val in preset.items():
        assert os.environ.get(key) == val

    for key in env_keys:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="injected init_database failure"):
        _build_sample_file(FIXTURE_SPECS["empty"], date.today())
    for key in env_keys:
        assert key not in os.environ


def test_gui_only_and_explicit_workers_worksteal(capsys):
    sel_gui_only = select_affected_tests(REPO_ROOT, gui_only=True)
    assert sel_gui_only.mode == "gui-only"
    assert sel_gui_only.full_suite is False
    expected_gui = sorted(
        [
            "tests/e2e/test_e2e_scenario_gui_oracle.py",
            "tests/test_guardrails_settings_ui.py",
            "tests/test_gui_accounts_and_reconcile.py",
            "tests/test_gui_dialogs_and_twin_path_parity.py",
            "tests/test_gui_inventory_and_copy.py",
            "tests/test_gui_overview_and_guides.py",
            "tests/test_gui_portfolios.py",
            "tests/test_gui_profile_and_settings.py",
            "tests/test_gui_projections.py",
            "tests/test_gui_reports.py",
            "tests/test_mobile_viewport_and_responsive_layout.py",
        ]
    )
    assert len(expected_gui) == 11
    assert sel_gui_only.selected_tests == expected_gui

    rc = main(["--gui-only", "--workers", "auto", "--json"], default_repo_root=REPO_ROOT)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "gui-only"
    assert payload["selected_tests"] == expected_gui
    cmd_cli = payload["pytest_command"]
    assert "-n" in cmd_cli and cmd_cli[cmd_cli.index("-n") + 1] == resolve_default_worker_count()
    assert "--dist" in cmd_cli and cmd_cli[cmd_cli.index("--dist") + 1] == "worksteal"

    # Explicit `-n 4` passed via extra_pytest_args must still emit `--dist worksteal`
    cmd_extra_n = build_pytest_command(sel_gui_only, extra_pytest_args=["-n", "4"])
    assert "--dist" in cmd_extra_n and cmd_extra_n[cmd_extra_n.index("--dist") + 1] == "worksteal"

    # Explicit `-n 0` disables parallelism so `--dist worksteal` must not be emitted
    cmd_extra_n0 = build_pytest_command(sel_gui_only, extra_pytest_args=["-n", "0"])
    assert "--dist" not in cmd_extra_n0

    # Explicit `--dist` in extra_pytest_args is respected (never duplicated)
    cmd_custom_dist = build_pytest_command(
        sel_gui_only, extra_pytest_args=["-n", "4", "--dist=loadscope"]
    )
    assert cmd_custom_dist.count("--dist") == 0
    assert "--dist=loadscope" in cmd_custom_dist

    # Incompatible `--gui-only` combinations exit cleanly with parser error
    with pytest.raises(SystemExit) as exc_info:
        main(["--gui-only", "--release"], default_repo_root=REPO_ROOT)
    assert exc_info.value.code == 2


def test_leaf_domain_modules_maintain_compact_blast_radius():
    for leaf_rel in (
        "ebenezer/db/reconcile_and_capex.py",
        "ebenezer/datafile_manager.py",
        "ebenezer/snapshot_sync.py",
        "ebenezer/finance/portfolio_engine.py",
        "ebenezer/scheduler.py",
    ):
        sel_leaf = select_affected_tests(REPO_ROOT, files=[leaf_rel], gui=False)
        assert not sel_leaf.full_suite
        assert len(sel_leaf.selected_tests) <= 30, (
            f"Expected compact <=30 dev blast radius for {leaf_rel}, got {len(sel_leaf.selected_tests)}: "
            f"{sel_leaf.selected_tests}"
        )

    sel_reconcile = select_affected_tests(
        REPO_ROOT, files=["ebenezer/db/reconcile_and_capex.py"], gui=False
    )
    assert "tests/test_easy_reconcile.py" in sel_reconcile.selected_tests
    assert "tests/test_capex_and_registers.py" in sel_reconcile.selected_tests
    assert "tests/test_module_cohesion_and_dag.py" in sel_reconcile.selected_tests

    sel_capex_repo = select_affected_tests(
        REPO_ROOT, files=["ebenezer/db/capex_repository.py"], gui=False
    )
    assert len(sel_capex_repo.selected_tests) <= 30
    assert "tests/test_capex_and_registers.py" in sel_capex_repo.selected_tests
    assert "tests/test_module_cohesion_and_dag.py" in sel_capex_repo.selected_tests

    for export_import_trigger in (
        "ebenezer/api_exports_and_imports.py",
        "ebenezer/api_profile_and_rules.py",
        "ebenezer/moneydance_import.py",
        "ebenezer/quicken_import.py",
        "ebenezer/simplefin_sync.py",
    ):
        sel_exp_imp = select_affected_tests(REPO_ROOT, files=[export_import_trigger], gui=False)
        assert {
            "tests/test_api_and_snapshot.py",
            "tests/test_sample_files.py",
        }.issubset(set(sel_exp_imp.selected_tests)), (
            f"Expected API + sample tests for {export_import_trigger}: {sel_exp_imp.selected_tests}"
        )

    for ws3_mod in ("ebenezer/canonical_import.py", "ebenezer/csv_profiles.py"):
        sel_ws3 = select_affected_tests(REPO_ROOT, files=[ws3_mod], gui=False)
        assert not sel_ws3.full_suite
        assert {
            "tests/test_canonical_import_and_csv_profiles.py",
            "tests/test_module_cohesion_and_dag.py",
        }.issubset(set(sel_ws3.selected_tests)), (
            f"Expected canonical import + DAG tests for {ws3_mod}: {sel_ws3.selected_tests}"
        )

    # Package `__init__.py` hubs must have low direct fan-out (no false submodule propagation)
    sel_db_init = select_affected_tests(REPO_ROOT, files=["ebenezer/db/__init__.py"], gui=False)
    assert len(sel_db_init.selected_tests) <= 10
    sel_fin_init = select_affected_tests(REPO_ROOT, files=["ebenezer/finance/__init__.py"], gui=False)
    assert len(sel_fin_init.selected_tests) <= 10


def test_tab_scoped_gui_routing_across_five_tabs_and_shared_spine():
    tab_cases = [
        (
            "ebenezer/static/js/tab_accounts.js",
            {
                "tests/test_gui_accounts_and_reconcile.py",
                "tests/test_gui_dialogs_and_twin_path_parity.py",
            },
        ),
        (
            "ebenezer/static/js/accounts/reconcile_dialog.js",
            {
                "tests/test_gui_accounts_and_reconcile.py",
                "tests/test_gui_dialogs_and_twin_path_parity.py",
            },
        ),
        (
            "ebenezer/static/js/tab_portfolios.js",
            {"tests/test_gui_portfolios.py"},
        ),
        (
            "ebenezer/static/js/portfolios/port_charts_and_trades.js",
            {"tests/test_gui_portfolios.py"},
        ),
        (
            "ebenezer/static/js/tab_projections.js",
            {"tests/test_gui_projections.py"},
        ),
        (
            "ebenezer/static/js/projections/proj_charts.js",
            {"tests/test_gui_projections.py"},
        ),
        (
            "ebenezer/static/js/tab_reports.js",
            {"tests/test_gui_reports.py"},
        ),
        (
            "ebenezer/static/js/tab_overview.js",
            {"tests/test_gui_overview_and_guides.py"},
        ),
        (
            "ebenezer/static/js/eb_guides_legal.js",
            {"tests/test_gui_overview_and_guides.py"},
        ),
        (
            "ebenezer/static/js/tab_settings.js",
            {
                "tests/test_gui_profile_and_settings.py",
                "tests/test_guardrails_settings_ui.py",
            },
        ),
        (
            "ebenezer/static/js/eb_settings_network.js",
            {
                "tests/test_gui_profile_and_settings.py",
                "tests/test_guardrails_settings_ui.py",
            },
        ),
    ]
    for rel_js, expected_gui_set in tab_cases:
        assert set(resolve_tab_scoped_gui_suites(rel_js) or ()) == expected_gui_set
        sel_dev = select_affected_tests(REPO_ROOT, files=[rel_js], gui=False)
        assert (DEFERRED_GUI_SUITE_TESTS & set(sel_dev.selected_tests)) == set()
        sel_gui = select_affected_tests(REPO_ROOT, files=[rel_js], gui=True)
        assert (DEFERRED_GUI_SUITE_TESTS & set(sel_gui.selected_tests)) == expected_gui_set, (
            f"Unexpected GUI fan-out for {rel_js}: {DEFERRED_GUI_SUITE_TESTS & set(sel_gui.selected_tests)}"
        )

    sel_multi_tab = select_affected_tests(
        REPO_ROOT,
        files=[
            "ebenezer/static/js/tab_portfolios.js",
            "ebenezer/static/js/tab_projections.js",
        ],
        gui=True,
    )
    assert (DEFERRED_GUI_SUITE_TESTS & set(sel_multi_tab.selected_tests)) == {
        "tests/test_gui_portfolios.py",
        "tests/test_gui_projections.py",
    }

    for rep_rel in (
        "ebenezer/reports/contract.py",
        "ebenezer/reports/registry.py",
        "ebenezer/reports/builtin/cashflow_query.py",
        "ebenezer/reports/builtin/spending_by_category.py",
        "ebenezer/reports/builtin/capital_gains.py",
    ):
        sel_rep_dev = select_affected_tests(REPO_ROOT, files=[rep_rel], gui=False)
        assert {
            "tests/test_reports_framework.py",
            "tests/test_builtin_cashflow_and_tax_reports.py",
            "tests/test_capital_gains_report.py",
            "tests/test_api_reports.py",
        }.issubset(set(sel_rep_dev.selected_tests))
        assert "tests/test_gui_reports.py" not in sel_rep_dev.selected_tests
        sel_rep_gui = select_affected_tests(REPO_ROOT, files=[rep_rel], gui=True)
        assert (DEFERRED_GUI_SUITE_TESTS & set(sel_rep_gui.selected_tests)) == {
            "tests/test_gui_reports.py"
        }

    sel_api_rep_dev = select_affected_tests(REPO_ROOT, files=["ebenezer/api_reports.py"], gui=False)
    assert "tests/test_api_reports.py" in sel_api_rep_dev.selected_tests
    assert "tests/test_gui_reports.py" not in sel_api_rep_dev.selected_tests
    sel_api_rep_gui = select_affected_tests(REPO_ROOT, files=["ebenezer/api_reports.py"], gui=True)
    assert (DEFERRED_GUI_SUITE_TESTS & set(sel_api_rep_gui.selected_tests)) == {
        "tests/test_gui_reports.py"
    }

    sel_rep_db = select_affected_tests(REPO_ROOT, files=["ebenezer/db/reports_repository.py"], gui=False)
    assert {
        "tests/test_reports_db_and_backups.py",
        "tests/test_module_cohesion_and_dag.py",
    }.issubset(set(sel_rep_db.selected_tests))

    existing_gui_suites = {t for t in DEFERRED_GUI_SUITE_TESTS if (REPO_ROOT / t).is_file()}
    for spine_rel in (
        "ebenezer/templates/index.html",
        "ebenezer/static/css/styles.css",
        "ebenezer/static/js/eb_core.js",
        "ebenezer/static/js/eb_dialogs_and_sync.js",
        "ebenezer/static/js/eb_charts_shared.js",
        "ebenezer/static/js/eb_categories.js",
        "ebenezer/static/js/eb_welcome_wizard.js",
        "ebenezer/static/js/eb_input_bounds.js",
        "ebenezer/static/js/eb_text_key.js",
        "ebenezer/static/js/eb_auth_unlock.js",
        "ebenezer/viz_config.py",
        "tests/_gui_dom_harness.py",
        "tests/conftest.py",
        "ebenezer/main.py",
        "ebenezer/snapshot_sync.py",
        "ebenezer/api_profile_and_rules.py",
    ):
        sel_spine_gui = select_affected_tests(REPO_ROOT, files=[spine_rel], gui=True)
        assert existing_gui_suites.issubset(set(sel_spine_gui.selected_tests)), (
            f"Expected all 11 GUI suites for shared spine {spine_rel}, got: "
            f"{DEFERRED_GUI_SUITE_TESTS & set(sel_spine_gui.selected_tests)}"
        )


def test_symbol_level_spine_diffing_config_and_models_in_temp_git_repo(tmp_path: Path):
    repo = tmp_path / "mini_wc"
    (repo / "ebenezer").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "ebenezer" / "__init__.py").write_text('__version__ = "0.10.0"\n', encoding="utf-8")
    base_config = (
        '"""Declarative config."""\n'
        "LEAF_A: int = 10\n"
        "ALIAS_B: str = 'alpha'\n"
        "BASE_C: int = 5\n"
        "DERIVED_C: int = BASE_C + 1\n"
        "REEXPORTED_CONST: str = 'v1'\n"
        "API_CONST: int = 42\n"
    )
    (repo / "ebenezer" / "config.py").write_text(base_config, encoding="utf-8")
    base_models = (
        '"""Schemas."""\n'
        "class BaseLeafModel:\n"
        "    x: int = 1\n\n"
        "class DerivedLeafModel(BaseLeafModel):\n"
        "    y: int = 2\n\n"
        "class UnrelatedModel:\n"
        "    z: str = 'ok'\n"
    )
    (repo / "ebenezer" / "models.py").write_text(base_models, encoding="utf-8")
    (repo / "ebenezer" / "database.py").write_text(
        "from ebenezer.config import REEXPORTED_CONST\n",
        encoding="utf-8",
    )
    (repo / "ebenezer" / "leaf_a_mod.py").write_text(
        "from ebenezer.config import LEAF_A\nVAL = LEAF_A\n",
        encoding="utf-8",
    )
    (repo / "ebenezer" / "alias_b_mod.py").write_text(
        "import ebenezer.config as cfg\nVAL = cfg.ALIAS_B\n",
        encoding="utf-8",
    )
    (repo / "ebenezer" / "derived_c_mod.py").write_text(
        "from ebenezer.config import DERIVED_C\nVAL = DERIVED_C\n",
        encoding="utf-8",
    )
    (repo / "ebenezer" / "main.py").write_text(
        "from ebenezer.config import API_CONST\n",
        encoding="utf-8",
    )

    for contract_rel in FAST_SPINE_CONTRACT_TESTS:
        (repo / contract_rel).write_text("def test_contract(): assert True\n", encoding="utf-8")
    (repo / "tests" / "test_api_and_snapshot.py").write_text(
        "from ebenezer import main\ndef test_api(): assert main\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_sample_files.py").write_text(
        "def test_samples(): assert True\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_leaf_a.py").write_text(
        "from ebenezer.leaf_a_mod import VAL\ndef test_a(): assert VAL\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_alias_b.py").write_text(
        "from ebenezer.alias_b_mod import VAL\ndef test_b(): assert VAL\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_derived_c.py").write_text(
        "from ebenezer.derived_c_mod import VAL\ndef test_c(): assert VAL\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_reexport.py").write_text(
        "from ebenezer.database import REEXPORTED_CONST\ndef test_r(): assert REEXPORTED_CONST\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_model_derived.py").write_text(
        "from ebenezer.models import DerivedLeafModel\ndef test_m(): assert DerivedLeafModel\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_model_unrelated.py").write_text(
        "from ebenezer.models import UnrelatedModel\ndef test_u(): assert UnrelatedModel\n",
        encoding="utf-8",
    )

    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, env=git_env)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, env=git_env)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=git_env,
    )

    # Clean working tree with explicit `--files` returns None -> full-file reverse dependency propagation
    assert (
        compute_modified_top_level_symbols(
            repo, "ebenezer/config.py", mode="explicit_files"
        )
        is None
    )
    sel_clean_explicit = select_affected_tests(repo, files=["ebenezer/config.py"])
    assert {
        "tests/test_leaf_a.py",
        "tests/test_alias_b.py",
        "tests/test_derived_c.py",
        "tests/test_api_and_snapshot.py",
        "tests/test_sample_files.py",
    }.issubset(set(sel_clean_explicit.selected_tests))

    # 1. Editing `LEAF_A` isolates to `test_leaf_a.py` + 4 fast contract suites (skipping API/sample/other consumers)
    (repo / "ebenezer" / "config.py").write_text(
        base_config.replace("LEAF_A: int = 10", "LEAF_A: int = 99"),
        encoding="utf-8",
    )
    assert compute_modified_top_level_symbols(repo, "ebenezer/config.py") == {"LEAF_A"}
    sel_leaf_a = select_affected_tests(repo)
    assert set(sel_leaf_a.selected_tests) == set(FAST_SPINE_CONTRACT_TESTS) | {
        "tests/test_leaf_a.py"
    }

    # 2. Editing `BASE_C` transitively marks `DERIVED_C` within `config.py`
    (repo / "ebenezer" / "config.py").write_text(
        base_config.replace("BASE_C: int = 5", "BASE_C: int = 20"),
        encoding="utf-8",
    )
    assert compute_modified_top_level_symbols(repo, "ebenezer/config.py") == {
        "BASE_C",
        "DERIVED_C",
    }
    sel_derived_c = select_affected_tests(repo)
    assert set(sel_derived_c.selected_tests) == set(FAST_SPINE_CONTRACT_TESTS) | {
        "tests/test_derived_c.py"
    }

    # 3. Editing `ALIAS_B` detects `import ebenezer.config as cfg; cfg.ALIAS_B`
    (repo / "ebenezer" / "config.py").write_text(
        base_config.replace("ALIAS_B: str = 'alpha'", "ALIAS_B: str = 'beta'"),
        encoding="utf-8",
    )
    sel_alias_b = select_affected_tests(repo)
    assert set(sel_alias_b.selected_tests) == set(FAST_SPINE_CONTRACT_TESTS) | {
        "tests/test_alias_b.py"
    }

    # 4. Editing `REEXPORTED_CONST` detects `from ebenezer.database import REEXPORTED_CONST`
    (repo / "ebenezer" / "config.py").write_text(
        base_config.replace("REEXPORTED_CONST: str = 'v1'", "REEXPORTED_CONST: str = 'v2'"),
        encoding="utf-8",
    )
    sel_reexp = select_affected_tests(repo)
    assert set(sel_reexp.selected_tests) == set(FAST_SPINE_CONTRACT_TESTS) | {
        "tests/test_reexport.py"
    }
    (repo / "ebenezer" / "config.py").write_text(base_config, encoding="utf-8")

    # 5. Editing `BaseLeafModel` in `models.py` transitively marks `DerivedLeafModel` without hitting `UnrelatedModel` or `test_api_and_snapshot.py`
    (repo / "ebenezer" / "models.py").write_text(
        base_models.replace("x: int = 1", "x: int = 2"),
        encoding="utf-8",
    )
    assert compute_modified_top_level_symbols(repo, "ebenezer/models.py") == {
        "BaseLeafModel",
        "DerivedLeafModel",
    }
    sel_model = select_affected_tests(repo)
    assert set(sel_model.selected_tests) == set(FAST_SPINE_CONTRACT_TESTS) | {
        "tests/test_model_derived.py"
    }
    (repo / "ebenezer" / "models.py").write_text(base_models, encoding="utf-8")

    # 6. Unstructured top-level statements fall back safely to None (full-file propagation)
    (repo / "ebenezer" / "config.py").write_text(
        base_config + "\nif LEAF_A > 0:\n    pass\n",
        encoding="utf-8",
    )
    assert compute_modified_top_level_symbols(repo, "ebenezer/config.py") is None
    sel_unstructured = select_affected_tests(repo)
    assert "tests/test_api_and_snapshot.py" in sel_unstructured.selected_tests
    assert "tests/test_leaf_a.py" in sel_unstructured.selected_tests
    (repo / "ebenezer" / "config.py").write_text(base_config, encoding="utf-8")

    # 7. PATCH-only `__version__` bump in `ebenezer/__init__.py` isolates to `PATCH_VERSION_CONTRACT_TESTS`
    #    (skipping unrelated `ebenezer.config` consumers), while MINOR/MAJOR or non-version edits propagate fully.
    (repo / "ebenezer" / "config.py").write_text(
        "from ebenezer import __version__\nAPP_VERSION = __version__\n" + base_config,
        encoding="utf-8",
    )
    for patch_contract_rel in PATCH_VERSION_CONTRACT_TESTS:
        if not (repo / patch_contract_rel).is_file():
            (repo / patch_contract_rel).write_text("def test_patch_c(): assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, env=git_env)
    subprocess.run(
        ["git", "commit", "-m", "wire __version__ into config"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=git_env,
    )

    assert detect_patch_only_version_bump(repo, mode="explicit_files") is None

    (repo / "ebenezer" / "__init__.py").write_text('__version__ = "0.10.1"\n', encoding="utf-8")
    assert detect_patch_only_version_bump(repo) == ("0.10.0", "0.10.1")
    sel_patch_bump = select_affected_tests(repo)
    assert set(sel_patch_bump.selected_tests) == set(PATCH_VERSION_CONTRACT_TESTS)
    assert "tests/test_leaf_a.py" not in sel_patch_bump.selected_tests
    assert "tests/test_api_and_snapshot.py" not in sel_patch_bump.selected_tests

    # MINOR bump (`0.10.0 -> 0.11.0`) must fall back to full reverse-dependency propagation
    (repo / "ebenezer" / "__init__.py").write_text('__version__ = "0.11.0"\n', encoding="utf-8")
    assert detect_patch_only_version_bump(repo) is None
    sel_minor_bump = select_affected_tests(repo)
    assert "tests/test_leaf_a.py" in sel_minor_bump.selected_tests
    assert "tests/test_api_and_snapshot.py" in sel_minor_bump.selected_tests

    # Non-`__version__` symbol addition alongside a PATCH bump must also propagate fully
    (repo / "ebenezer" / "__init__.py").write_text(
        '__version__ = "0.10.1"\nEXTRA_FLAG = True\n',
        encoding="utf-8",
    )
    assert detect_patch_only_version_bump(repo) is None
    sel_extra_sym = select_affected_tests(repo)
    assert "tests/test_leaf_a.py" in sel_extra_sym.selected_tests
