"""
Standalone Repository Boundary, Zero Cross-Module Private Import Guard,
Zero-Upstream-Coupling, and Zero-Key `^IRX` Yield Producer Tests.
"""

import ast
from pathlib import Path
import re
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import pytest

from tests._ast_repo_cache import get_cached_python_ast_and_source, get_cached_python_source
import ebenezer.database as database
from ebenezer.finance.decumulation_models import (
    AccountState,
    TaxPlanningProfile,
    YearCashFlowInputs,
)
import ebenezer.finance.decumulation_step as decumulation_step
import ebenezer.finance.portfolio_engine as portfolio_engine
import ebenezer.ingestion as ingestion
import ebenezer.market_data as market_data
from ebenezer.config import ColumnNames
from tests.test_module_cohesion_and_dag import scan_source_for_cross_module_private_access

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_CODE_PATTERNS = (
    re.compile(r"^\s*(?:from|import)\s+v2(?:\.|\b)", re.MULTILINE),
    re.compile(r"\bensure_algorithmicfire_on_path\b"),
    re.compile(r"\bEBENEZER_ALGORITHMICFIRE_ROOT\b"),
)

BRANDING_SCAN_ROOT_FILES = (
    "README.md",
    "DESIGN.md",
    "LICENSE",
    "scripts/build_static_demo.py",
)


def test_zero_v2_imports_or_upstream_path_hooks_across_repo():
    """Fails immediately if any v2.* import or upstream sys.path hook reappears."""
    this_file = Path(__file__).resolve()
    scan_targets = []
    for folder in ("ebenezer", "scripts", "tests"):
        base = REPO_ROOT / folder
        for p in base.rglob("*.py"):
            if "__pycache__" not in p.parts and p.resolve() != this_file:
                scan_targets.append(p)
    for extra in ("Dockerfile", "pyproject.toml"):
        ep = REPO_ROOT / extra
        if ep.is_file():
            scan_targets.append(ep)

    violations = []
    for path in sorted(scan_targets):
        if path.suffix == ".py":
            text = get_cached_python_source(path)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for pat in FORBIDDEN_CODE_PATTERNS:
            match = pat.search(text)
            if match:
                violations.append(f"{rel}: matched forbidden pattern `{match.group(0).strip()}`")

    assert violations == [], "Standalone boundary violated:\n" + "\n".join(violations)


def test_zero_stray_v2_directory_and_zero_upstream_branding():
    """Verifies no stray `v2/` directory exists and zero upstream branding appears in code or official docs."""
    assert not (REPO_ROOT / "v2").exists(), "Stray `v2/` directory found under Ebenezer Money root!"

    brand_re = re.compile(r"algorithmic\s*fire", re.IGNORECASE)
    violations = []

    for ext in ("*.py", "*.html", "*.js", "*.css", "*.json", "*.md"):
        for path in (REPO_ROOT / "ebenezer").rglob(ext):
            if "__pycache__" in path.parts or "vendor" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if brand_re.search(text):
                violations.append(path.relative_to(REPO_ROOT).as_posix())

    for doc_rel in BRANDING_SCAN_ROOT_FILES:
        doc_path = REPO_ROOT / doc_rel
        if doc_path.is_file():
            text = doc_path.read_text(encoding="utf-8", errors="replace")
            if brand_re.search(text):
                violations.append(doc_rel)

    for md_dir in (REPO_ROOT / "docs", REPO_ROOT / ".agents"):
        if md_dir.is_dir():
            for md_path in sorted(md_dir.rglob("*.md")):
                text = md_path.read_text(encoding="utf-8", errors="replace")
                if brand_re.search(text):
                    violations.append(md_path.relative_to(REPO_ROOT).as_posix())

    assert violations == [], f"Upstream branding found in standalone files: {violations}"


def test_yahoo_irx_zero_key_yield_producer_and_zero_runtime_fred_coupling(monkeypatch: pytest.MonkeyPatch):
    """
    Verifies the risk-free rate (`rf_rate`) producer lifecycle:
      1. Uses zero-key Yahoo Finance `^IRX` over `1934-1999` built-in `pre2000_tb3ms_yields.json`
         with zero `stlouisfed.org` runtime calls and zero `FRED_API_KEY` coupling.
      2. Converts annualized percent (`4.35` -> `0.0435`) cleanly into `YYYY-MM` map and caches for 24h.
      3. Makes zero network calls when `disabled=True` or `EBENEZER_OFFLINE_MARKET_DATA=1`.
    """
    monkeypatch.setattr(market_data, "_FRED_CACHE", None)
    monkeypatch.setattr(market_data, "_FRED_LAST_FETCH_TIME", 0.0)
    base_rf: Dict[str, float] = {"2025-09": 0.041}

    calls = {"irx": 0}

    def fake_download_ticker(ticker: str, min_days: int = 0, period1: int = 0) -> pd.DataFrame:
        assert ticker == "^IRX"
        calls["irx"] += 1
        return pd.DataFrame(
            {
                ColumnNames.DATE: pd.to_datetime(["2025-10-15", "2025-11-10"]),
                ColumnNames.CLOSE: [4.25, 4.35],
                ColumnNames.ADJ_CLOSE: [4.25, 4.35],
            }
        )

    monkeypatch.setattr(market_data, "download_ticker_data", fake_download_ticker)

    # 1. Disabled / Offline mode makes zero external calls
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    res_offline = market_data.fetch_fred_latest_rf_by_month(base_rf, force=True)
    assert res_offline == base_rf
    assert calls["irx"] == 0

    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
    res_disabled = market_data.fetch_fred_latest_rf_by_month(base_rf, force=True, disabled=True)
    assert res_disabled == base_rf
    assert calls["irx"] == 0

    # 2. Zero-API-key `^IRX` refresh caches for 24h and ignores any stray `FRED_API_KEY` env var
    import httpx

    def forbid_httpx(*_args, **_kwargs):
        raise AssertionError("Runtime yield refresh must make zero httpx / stlouisfed.org requests")

    monkeypatch.setenv("FRED_API_KEY", "ignored-legacy-env-key")
    monkeypatch.setattr(httpx.Client, "get", forbid_httpx)
    res_irx = market_data.fetch_fred_latest_rf_by_month(base_rf, force=True)
    assert calls["irx"] == 1
    assert res_irx["2025-09"] == pytest.approx(0.041)
    assert res_irx["2025-10"] == pytest.approx(0.0425)
    assert res_irx["2025-11"] == pytest.approx(0.0435)

    # Second call within 24h hits in-memory cache without re-downloading
    res_cached = market_data.fetch_fred_latest_rf_by_month(base_rf, force=False)
    assert calls["irx"] == 1
    assert res_cached["2025-11"] == pytest.approx(0.0435)


def test_zero_cross_module_private_underscore_imports():
    """
    Enforces that zero files under `ebenezer/` or `scripts/` import `_`-prefixed private
    symbols from another Ebenezer Money module or access `mod._private` attributes across modules.
    """
    violations: List[str] = []
    for folder in ("ebenezer", "scripts"):
        for py_path in sorted((REPO_ROOT / folder).rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            src, tree = get_cached_python_ast_and_source(py_path)
            violations.extend(scan_source_for_cross_module_private_access(src, rel, parsed_tree=tree))

    assert violations == [], (
        "Cross-module `_`-prefixed private imports or attribute accesses detected "
        "(promote shared helpers to public names instead):\n" + "\n".join(violations)
    )

    # Positive self-check verifying the AST guard catches all forbidden forms while allowing valid code
    bad_snippet = "\n".join(
        [
            "import ebenezer.database",
            "import ebenezer.market_data as md",
            "from ebenezer.ingestion import _secret_helper",
            "from .core import _local_private",
            "def ok_local(_arg):",
            "    return md.__name__",
            "def bad_calls():",
            "    md._hidden_fn()",
            "    return ebenezer.database._LOCK",
        ]
    )
    detected = scan_source_for_cross_module_private_access(bad_snippet, "synthetic.py")
    assert len(detected) == 4
    assert any("from ebenezer.ingestion import _secret_helper" in v for v in detected)
    assert any("from .core import _local_private" in v for v in detected)
    assert any("md._hidden_fn" in v for v in detected)
    assert any("ebenezer.database._LOCK" in v for v in detected)


def test_promoted_public_module_apis_and_validation_guards(tmp_path: Path):
    """
    Verifies promoted public cross-module APIs (`DB_WRITE_LOCK`, `bump_state_revision`,
    `lookup_rf_rate`, `is_synthetic_or_non_yahoo_symbol`, `normalize_imported_account_type`,
    `execute_annual_decumulation_step_once`, `resolve_investing_category_and_params`,
    and `simulate_sleeve_via_trade_engine`) have zero legacy `_` alias shims and validate inputs.
    """
    # Zero legacy `_` alias shims on promoted symbols
    assert not hasattr(database, "_WRITE_LOCK")
    assert not hasattr(market_data, "_lookup_rf_rate")
    assert not hasattr(market_data, "_is_synthetic_or_non_yahoo_symbol")
    assert not hasattr(market_data, "_download_yahoo_eod_bars")
    assert not hasattr(market_data, "_fetch_fred_latest_rf_by_month")
    assert not hasattr(ingestion, "_normalize_imported_account_type")
    assert not hasattr(decumulation_step, "_execute_annual_decumulation_step_once")
    assert not hasattr(portfolio_engine, "_resolve_investing_category_and_params")
    assert not hasattr(portfolio_engine, "_simulate_sleeve_via_trade_engine")

    # 1. `DB_WRITE_LOCK` and `bump_state_revision(..., conn=conn)`
    db_file = tmp_path / "public_api_check.db"
    database.init_database(db_path=db_file)
    with database.DB_WRITE_LOCK:
        rev_a = database.bump_state_revision("standalone_bump", db_path=db_file)
    with database.get_db_connection(db_path=db_file, write=True) as conn:
        rev_b = database.bump_state_revision("in_tx_bump", conn=conn)
    assert rev_b == rev_a + 1
    with pytest.raises(ValueError, match="mutation_type"):
        database.bump_state_revision("   ", db_path=db_file)

    # 2. `lookup_rf_rate` & `normalize_imported_account_type`
    assert market_data.lookup_rf_rate("2026-06-15", {"2026-05": 0.042}, 0.03) == pytest.approx(0.042)
    with pytest.raises(ValueError, match="price_date"):
        market_data.lookup_rf_rate("2026", {"2026-05": 0.042}, 0.03)

    assert ingestion.normalize_imported_account_type("Roth IRA") == "roth"
    with pytest.raises(ValueError, match="Unrecognized account type"):
        ingestion.normalize_imported_account_type("mars_colony_vault")

    # 3. `resolve_investing_category_and_params` & `simulate_sleeve_via_trade_engine`
    cat, params_obj, members = portfolio_engine.resolve_investing_category_and_params("SPY", "MMA")
    assert cat == "stock-etfs"
    assert isinstance(params_obj, list) and len(params_obj) == 3
    assert len(members) == 3
    with pytest.raises(ValueError, match="Ticker symbol cannot be empty"):
        portfolio_engine.resolve_investing_category_and_params("   ", "none")
    with pytest.raises(ValueError, match="slippage_rate"):
        portfolio_engine.resolve_investing_category_and_params("SPY", "SMA", slippage_rate=-0.01)

    dates = ["2026-01-02", "2026-01-05", "2026-01-06"]
    arr = np.array([100.0, 101.0, 102.0], dtype=float)
    rf = np.array([0.04, 0.04, 0.04], dtype=float)
    rets, sigs, latest_sig, prev_sig, _ = portfolio_engine.simulate_sleeve_via_trade_engine(
        "CASH", dates, arr, arr, rf, "none", 0
    )
    assert len(rets) == 3 and len(sigs) == 3
    assert latest_sig == pytest.approx(1.0) and prev_sig == pytest.approx(1.0)
    with pytest.raises(ValueError, match="dates_list cannot be empty"):
        portfolio_engine.simulate_sleeve_via_trade_engine("CASH", [], np.array([]), np.array([]), np.array([]), "none", 0)
    with pytest.raises(ValueError, match="must match len"):
        portfolio_engine.simulate_sleeve_via_trade_engine("CASH", dates, arr[:2], arr, rf, "none", 0)

    # 4. `execute_annual_decumulation_step_once`
    prof = TaxPlanningProfile(
        filing_status="Single",
        birth_year=1961,
        inflation_rate=0.025,
    )
    st = AccountState(
        trad_primary_bal=500_000.0,
        trad_younger_bal=0.0,
        roth_bal=200_000.0,
        taxable_bal=100_000.0,
        taxable_basis=80_000.0,
    )
    y_in = YearCashFlowInputs(
        year=2026,
        age=65,
        r_trad=0.05,
        r_roth=0.05,
        r_taxable=0.04,
        target_spend=40_000.0,
        planned_conversion=10_000.0,
    )
    next_st, row = decumulation_step.execute_annual_decumulation_step_once(st, y_in, prof)
    assert next_st.total_bal > 0.0
    assert 0.0 <= next_st.taxable_basis <= next_st.taxable_bal + 1e-6
    assert row.actual_conversion == pytest.approx(10_000.0)
    with pytest.raises(ValueError, match="negative"):
        YearCashFlowInputs(year=2026, age=-1)


def _scan_source_for_bare_sqlite_connect_context_managers(
    source: str,
    rel_label: str,
    *,
    parsed_tree: Optional[ast.Module] = None,
) -> List[str]:
    """
    AST scanner banning bare `with sqlite3.connect(...)` context managers across the repo.
    Python's `sqlite3.Connection.__exit__` only commits/rolls back and NEVER closes the handle,
    so context-managed `sqlite3.connect(...)` calls MUST be wrapped in `contextlib.closing(...)`.
    """
    tree = parsed_tree if parsed_tree is not None else ast.parse(source, filename=rel_label)
    sqlite_mod_aliases: set[str] = {"sqlite3"}
    connect_fn_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sqlite3":
                    sqlite_mod_aliases.add(alias.asname or "sqlite3")
        elif isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
            for alias in node.names:
                if alias.name == "connect":
                    connect_fn_aliases.add(alias.asname or "connect")

    def _is_sqlite_connect_call(expr: ast.AST) -> bool:
        if not isinstance(expr, ast.Call):
            return False
        fn = expr.func
        if isinstance(fn, ast.Attribute) and fn.attr == "connect":
            if isinstance(fn.value, ast.Name) and fn.value.id in sqlite_mod_aliases:
                return True
        if isinstance(fn, ast.Name) and fn.id in connect_fn_aliases:
            return True
        return False

    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if _is_sqlite_connect_call(item.context_expr):
                    violations.append(
                        f"{rel_label}:{node.lineno}: bare `with sqlite3.connect(...)` without `contextlib.closing(...)`"
                    )
    return sorted(violations)


def test_zero_bare_sqlite_connect_context_managers():
    """
    P1-33 Guard: Verifies zero bare `with sqlite3.connect(...)` context managers exist in
    `ebenezer/`, `scripts/`, or `tests/`, and verifies the AST detector catches synthetic violations.
    """
    violations: List[str] = []
    for folder in ("ebenezer", "scripts", "tests"):
        for py_path in sorted((REPO_ROOT / folder).rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            src, tree = get_cached_python_ast_and_source(py_path)
            violations.extend(
                _scan_source_for_bare_sqlite_connect_context_managers(src, rel, parsed_tree=tree)
            )

    assert violations == [], (
        "Bare `with sqlite3.connect(...)` leaks SQLite handles; wrap with `contextlib.closing(...)`:\n"
        + "\n".join(violations)
    )

    synthetic = "\n".join(
        [
            "import sqlite3",
            "from sqlite3 import connect",
            "import contextlib",
            "from contextlib import closing",
            "def bad_1(p):",
            "    with sqlite3.connect(p) as c:",
            "        return c.execute('SELECT 1').fetchall()",
            "def bad_2(p):",
            "    with connect(p) as c:",
            "        return c.execute('SELECT 1').fetchall()",
            "def ok_1(p):",
            "    with closing(sqlite3.connect(p)) as c:",
            "        return c.execute('SELECT 1').fetchall()",
            "def ok_2(p):",
            "    with contextlib.closing(sqlite3.connect(p)) as c:",
            "        return c.execute('SELECT 1').fetchall()",
        ]
    )
    detected = _scan_source_for_bare_sqlite_connect_context_managers(synthetic, "synthetic_sqlite.py")
    assert len(detected) == 2
    assert any(":6:" in v for v in detected)
    assert any(":9:" in v for v in detected)

