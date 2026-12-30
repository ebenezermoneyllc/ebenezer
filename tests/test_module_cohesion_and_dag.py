"""
Module Cohesion, Acyclic Import DAG, Sourceless Bytecode & JS Syntax Boundary Oracles.

Enforces:
  1. Soft/hard file-size cohesion limits across tracked Python, JS, and HTML files (`<= 3,500` lines)
     plus explicit coordinator/split ceilings (`database.py <= 250`, `decumulation_step.py <= 1,800`,
     `eb_core.js <= 1,900`, `tab_accounts.js <= 550`, `tab_projections.js <= 800`,
     `buckets_and_history.py < 2,500`, `cashflow_telemetry.py < 2,500`).
  2. Cycle-free import DAG (`0` Tarjan SCCs `> 1`) across `ebenezer/db/*`, the 5 split
     decumulation modules, and module-level imports across all `ebenezer/` Python modules,
     with zero deferred inside-function imports across `ebenezer/db/*` and the 5 split
     decumulation modules, docstring-only `ebenezer/db/__init__.py`, and zero cross-module
     `_private` accesses across `ebenezer/` and `scripts/`.
  3. Sourceless bytecode packaging (`python -OO -m compileall -b`) covering all `ebenezer/db/*`,
     `ebenezer/finance/*`, and nested `ebenezer/static/js/**/*.js` assets.
  4. `node --check` passing on 100% of `ebenezer/static/js/**/*.js` (excluding `vendor`).
  5. Single-owner helper AST gates, canonical import & CSV profiles, architecture-level
     documentation links/selectors, and user-local calendar dates.
"""

import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Set

from tests._ast_repo_cache import (
    clear_python_ast_cache,
    get_cached_python_ast_and_source,
    get_cached_python_source,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def scan_source_for_cross_module_private_access(
    source: str,
    rel_label: str,
    *,
    parsed_tree: Optional[ast.Module] = None,
) -> List[str]:
    """
    AST scanner enforcing PEP 8 module encapsulation across internal Ebenezer Money modules:
      1. Forbids `from ebenezer... import _priv` and relative `from .mod import _priv`.
      2. Forbids `mod_alias._priv` attribute access on any imported internal `ebenezer` module.
      3. Allows dunder names (`__all__`, `__version__`, `__file__`) and same-module `_helper` calls.
    """
    tree = parsed_tree if parsed_tree is not None else ast.parse(source, filename=rel_label)
    violations: List[str] = []
    internal_mod_aliases: Dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "ebenezer" or alias.name.startswith("ebenezer."):
                    local_name = alias.asname or alias.name.split(".")[0]
                    internal_mod_aliases[local_name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            is_internal = node.level > 0 or mod == "ebenezer" or mod.startswith("ebenezer.")
            if not is_internal:
                continue
            target_mod = f"{'.' * node.level}{mod}"
            for alias in node.names:
                if alias.name.startswith("_") and not alias.name.startswith("__"):
                    violations.append(
                        f"{rel_label}:{node.lineno}: cross-module private import "
                        f"`from {target_mod} import {alias.name}`"
                    )
                else:
                    local_name = alias.asname or alias.name
                    internal_mod_aliases[local_name] = (
                        f"{target_mod}.{alias.name}" if target_mod else alias.name
                    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if not (node.attr.startswith("_") and not node.attr.startswith("__")):
                continue
            cur = node.value
            chain = [node.attr]
            while isinstance(cur, ast.Attribute):
                chain.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name) and cur.id in internal_mod_aliases:
                dotted = ".".join([cur.id] + list(reversed(chain)))
                violations.append(
                    f"{rel_label}:{node.lineno}: cross-module private attribute access `{dotted}` "
                    f"(from `{internal_mod_aliases[cur.id]}`)"
                )

    return sorted(violations)

SPLIT_DECUMULATION_MODULES: tuple[str, ...] = (
    "ebenezer.finance.beneficiary_sepp_engine",
    "ebenezer.finance.decumulation_step",
    "ebenezer.finance.naive_decumulation",
    "ebenezer.finance.working_accumulation_step",
    "ebenezer.finance.working_beneficiary_opt",
    "ebenezer.finance.decumulation_cache",
    "ebenezer.finance.lifecycle_orchestrator",
)

EXPECTED_DB_SUBMODULES: tuple[str, ...] = (
    "connection",
    "profile_and_quotes",
    "categories_and_payees",
    "accounts_and_portfolios",
    "transactions",
    "statement_import_matching",
    "transactions_bulk_and_onboarding",
    "reconcile_and_capex",
    "opening_and_restore",
    "capex_repository",
    "buckets_and_history",
    "cashflow_telemetry",
    "backup_validators",
    "backup_io",
    "reports_repository",
    "ss_sweep_repository",
)


def _iter_module_level_ast_nodes(node: ast.AST) -> Iterable[ast.AST]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            yield child
        elif not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield from _iter_module_level_ast_nodes(child)


def _resolve_import_edges(
    py_path: Path,
    current_mod: str,
    known_modules: Set[str],
    *,
    top_level_only: bool,
) -> Set[str]:
    _, tree = get_cached_python_ast_and_source(py_path)
    is_pkg_init = py_path.name == "__init__.py"
    pkg_parts = current_mod.split(".") if is_pkg_init else current_mod.split(".")[:-1]
    edges: Set[str] = set()

    nodes = _iter_module_level_ast_nodes(tree) if top_level_only else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in known_modules:
                    edges.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base_mod = ""
            if node.level == 0:
                base_mod = node.module or ""
            else:
                up = node.level - 1
                if up <= len(pkg_parts):
                    prefix = pkg_parts[: len(pkg_parts) - up]
                    if node.module:
                        prefix = prefix + node.module.split(".")
                    base_mod = ".".join(prefix)
            if not base_mod:
                continue
            has_non_submod = False
            for alias in node.names:
                if alias.name == "*":
                    has_non_submod = True
                    continue
                cand = f"{base_mod}.{alias.name}"
                if cand in known_modules:
                    edges.add(cand)
                else:
                    has_non_submod = True
            if has_non_submod and base_mod in known_modules:
                edges.add(base_mod)

    edges.discard(current_mod)
    return edges


def _tarjan_sccs_gt_one(adjacency: Dict[str, Set[str]]) -> List[List[str]]:
    index_counter = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    cycles: List[List[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)

        for nxt in sorted(adjacency.get(node, ())):
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])

        if lowlink[node] == indices[node]:
            scc: List[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                scc.append(member)
                if member == node:
                    break
            if len(scc) > 1:
                cycles.append(sorted(scc))

    for vertex in sorted(adjacency):
        if vertex not in indices:
            strongconnect(vertex)
    return cycles


def test_module_cohesion_line_caps_and_coordinator_ceilings() -> None:
    """
    Verifies zero code files (`.py`, `.js`, `.html`) under `ebenezer/` or `tests/` exceed
    3,500 lines (excluding vendored `ebenezer/static/vendor/` and `ebenezer/static/js/vendor/`),
    and verifies all split facades/coordinators meet their explicit line ceilings.
    """
    oversized: List[str] = []
    for folder in ("ebenezer", "tests"):
        for path in sorted((REPO_ROOT / folder).rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or "vendor" in path.parts:
                continue
            if path.suffix not in (".py", ".js", ".html"):
                continue
            line_count = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
            if line_count > 3500:
                oversized.append(f"{path.relative_to(REPO_ROOT).as_posix()}: {line_count} lines (> 3500)")

    assert oversized == [], "Files exceeding 3,500-line ceiling:\n" + "\n".join(oversized)

    explicit_caps = [
        ("ebenezer/database.py", 200, True),
        ("ebenezer/finance/decumulation_step.py", 1800, True),
        ("ebenezer/finance/naive_decumulation.py", 450, False),
        ("ebenezer/finance/lifecycle_orchestrator.py", 2900, False),
        ("ebenezer/finance/working_beneficiary_opt.py", 1300, False),
        ("ebenezer/finance/stochastic_tax_engine.py", 1375, False),
        ("ebenezer/finance/tax_engine.py", 3300, False),
        ("ebenezer/finance/decumulation_models.py", 3100, False),
        ("ebenezer/finance/decumulation_cache.py", 3050, False),
        ("ebenezer/finance/dp_stage1_tensor.py", 2850, False),
        ("ebenezer/finance/working_accumulation_step.py", 2700, False),
        ("ebenezer/finance/lifecycle.py", 2600, False),
        ("ebenezer/finance/dp_backward_optimizer.py", 2400, False),
        ("ebenezer/finance/decumulation_cone_engine.py", 2275, False),
        ("ebenezer/finance/decumulation.py", 2275, False),
        ("ebenezer/static/js/eb_core.js", 1750, True),
        ("ebenezer/static/js/eb_dialogs_and_sync.js", 1200, False),
        ("ebenezer/static/js/tab_accounts.js", 400, True),
        ("ebenezer/static/js/tab_portfolios.js", 500, True),
        ("ebenezer/static/js/portfolios/port_state_and_helpers.js", 550, False),
        ("ebenezer/static/js/portfolios/port_market_and_positions.js", 950, False),
        ("ebenezer/static/js/portfolios/port_charts_and_trades.js", 1100, False),
        ("ebenezer/static/js/portfolios/port_strategy_and_dialogs.js", 1150, False),
        ("ebenezer/static/js/tab_projections.js", 800, True),
        ("ebenezer/static/js/tab_settings.js", 3050, False),
        ("ebenezer/static/js/tab_overview.js", 2650, False),
        ("ebenezer/static/js/projections/proj_decumulation_and_capex.js", 2650, False),
        ("ebenezer/static/js/eb_categories.js", 2225, False),
        ("ebenezer/static/js/projections/proj_charts.js", 2000, False),
        ("ebenezer/static/js/accounts/tx_and_split_dialogs.js", 1950, False),
        ("ebenezer/templates/index.html", 3050, False),
        ("ebenezer/db/backup_io.py", 2250, False),
        ("ebenezer/db/backup_validators.py", 1950, False),
        ("ebenezer/db/buckets_and_history.py", 2500, False),
        ("ebenezer/db/cashflow_telemetry.py", 2500, False),
        ("ebenezer/db/reconcile_and_capex.py", 2500, False),
        ("ebenezer/db/opening_and_restore.py", 1050, False),
        ("ebenezer/db/capex_repository.py", 700, False),
        ("ebenezer/db/transactions.py", 2550, False),
        ("ebenezer/db/statement_import_matching.py", 700, False),
        ("ebenezer/db/transactions_bulk_and_onboarding.py", 700, False),
        ("ebenezer/db/categories_and_payees.py", 2475, False),
        ("ebenezer/db/accounts_and_portfolios.py", 2400, False),
        ("ebenezer/db/connection.py", 2325, False),
        ("ebenezer/db/profile_and_quotes.py", 2025, False),
        ("ebenezer/canonical_import.py", 600, False),
        ("ebenezer/csv_profiles.py", 800, False),
        ("ebenezer/ingestion.py", 1750, False),
        ("ebenezer/ofx_parser.py", 1300, False),
        ("ebenezer/simplefin_sync.py", 950, False),
        ("ebenezer/moneydance_import.py", 2250, False),
        ("ebenezer/quicken_import.py", 2200, False),
        ("ebenezer/market_data.py", 3400, False),
        ("ebenezer/models.py", 2600, False),
        ("ebenezer/snapshot_sync.py", 2425, False),
        ("ebenezer/main.py", 2400, False),
        ("ebenezer/api_exports_and_imports.py", 1700, False),
        ("ebenezer/api_profile_and_rules.py", 800, False),
        ("ebenezer/logging_setup.py", 500, False),
        ("ebenezer/desktop.py", 800, False),
        ("ebenezer/network_access.py", 1200, False),
        ("ebenezer/__main__.py", 60, False),
        ("ebenezer/static/js/eb_settings_network.js", 450, False),
        ("ebenezer/static/js/eb_auth_unlock.js", 150, False),
        ("ebenezer/static/js/eb_static_demo.js", 700, False),
        ("ebenezer/markdown_renderer.py", 300, False),
        ("ebenezer/finance/portfolio_engine.py", 2500, False),
        ("ebenezer/finance/portfolio_comparison.py", 950, False),
        ("ebenezer/finance/allocation_drift.py", 600, False),
        ("ebenezer/finance/corporate_action_guard.py", 800, False),
        ("tests/test_gui_portfolios.py", 1600, False),
        ("tests/test_gui_projections.py", 2500, False),
        ("tests/test_gui_dialogs_and_twin_path_parity.py", 1000, False),
        ("tests/test_statutory_five_engine_parity_and_seams.py", 1600, False),
        ("tests/test_register_reconcile_importers_and_golden.py", 1250, False),
    ]
    for rel, limit, inclusive in explicit_caps:
        target = REPO_ROOT / rel
        assert target.is_file(), f"Missing expected split module: {rel}"
        n_lines = len(target.read_text(encoding="utf-8").splitlines())
        if inclusive:
            assert n_lines <= limit, f"{rel} has {n_lines} lines (expected <= {limit})"
        else:
            assert n_lines < limit, f"{rel} has {n_lines} lines (expected < {limit})"


def test_acyclic_import_dag_zero_deferred_circular_imports_and_zero_private_access() -> None:
    """
    Verifies:
      1. `ebenezer/db/__init__.py` is docstring-only (zero imports).
      2. All 11 `ebenezer/db/*.py` submodules and all 5 split decumulation modules form a
         strict cycle-free DAG (`0` Tarjan SCCs `> 1`) with zero deferred inside-function
         imports of other `ebenezer` modules.
      3. Module-level (top-level) imports across all `ebenezer/**/*.py` form a cycle-free DAG
         (`0` Tarjan SCCs `> 1`).
    """
    db_init = REPO_ROOT / "ebenezer" / "db" / "__init__.py"
    assert db_init.is_file()
    _, db_init_tree = get_cached_python_ast_and_source(db_init)
    db_init_imports = [
        ast.unparse(n)
        for n in ast.walk(db_init_tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    assert db_init_imports == [], f"ebenezer/db/__init__.py must stay docstring-only: {db_init_imports}"

    for submod in EXPECTED_DB_SUBMODULES:
        assert (REPO_ROOT / "ebenezer" / "db" / f"{submod}.py").is_file(), (
            f"Missing expected ebenezer/db/{submod}.py"
        )

    mod_to_path: Dict[str, Path] = {}
    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel_parts = list(py_path.relative_to(REPO_ROOT).parts)
        if rel_parts[-1] == "__init__.py":
            rel_parts = rel_parts[:-1]
        else:
            rel_parts[-1] = rel_parts[-1][:-3]
        mod_to_path[".".join(rel_parts)] = py_path

    known_modules = set(mod_to_path.keys())

    # 1. Top-level imports across all `ebenezer/` modules must be 100% acyclic
    top_level_adj = {
        mod: _resolve_import_edges(path, mod, known_modules, top_level_only=True)
        for mod, path in mod_to_path.items()
    }
    top_sccs = _tarjan_sccs_gt_one(top_level_adj)
    assert top_sccs == [], f"Top-level import cycle(s) detected in ebenezer/: {top_sccs}"

    # 2. All imports (including inside functions) across `ebenezer/db/*` must be acyclic
    db_mods = {m for m in known_modules if m.startswith("ebenezer.db.")}
    db_adj = {
        mod: _resolve_import_edges(mod_to_path[mod], mod, db_mods, top_level_only=False)
        for mod in sorted(db_mods)
    }
    db_sccs = _tarjan_sccs_gt_one(db_adj)
    assert db_sccs == [], f"Import cycle(s) detected in ebenezer/db/*: {db_sccs}"

    # 3. All imports across the 5 split decumulation modules (and immediate finance neighbors) must be acyclic
    fin_mods = {m for m in known_modules if m.startswith("ebenezer.finance.")}
    fin_adj = {
        mod: _resolve_import_edges(mod_to_path[mod], mod, fin_mods, top_level_only=False)
        for mod in sorted(fin_mods)
    }
    fin_sccs = _tarjan_sccs_gt_one(fin_adj)
    assert fin_sccs == [], f"Import cycle(s) detected in ebenezer/finance/*: {fin_sccs}"

    # 4. Zero deferred inside-function internal imports in `ebenezer/db/*`, the 5 decumulation
    # modules, or the extracted portfolio sub-engines.
    strict_no_deferred = sorted(db_mods) + list(SPLIT_DECUMULATION_MODULES) + [
        "ebenezer.finance.actual_returns_engine",
        "ebenezer.finance.wash_sale_engine",
        "ebenezer.finance.portfolio_comparison",
        "ebenezer.finance.allocation_drift",
        "ebenezer.finance.corporate_action_guard",
        "ebenezer.finance.strategy_config",
        "ebenezer.canonical_import",
        "ebenezer.csv_profiles",
        "ebenezer.ofx_parser",
        "ebenezer.api_profile_and_rules",
        "ebenezer.logging_setup",
        "ebenezer.desktop",
        "ebenezer.network_access",
        "ebenezer.__main__",
        "ebenezer.markdown_renderer",
        "ebenezer.scheduler",
        "ebenezer.api_reports",
        "ebenezer.reports.contract",
        "ebenezer.reports.registry",
        "ebenezer.reports.builtin.cashflow_query",
        "ebenezer.reports.builtin.spending_by_category",
        "ebenezer.reports.builtin.cash_flow_by_period",
        "ebenezer.reports.builtin.payee_summary",
        "ebenezer.reports.builtin.tax_deductions_and_contributions",
        "ebenezer.reports.builtin.capital_gains",
        "ebenezer.mcp.protocol",
        "ebenezer.mcp.schemas",
        "ebenezer.mcp.resources_and_prompts",
        "ebenezer.mcp.tools_read",
        "ebenezer.mcp.tools_simulate_and_clone",
        "ebenezer.mcp.tools_import_assist",
        "ebenezer.mcp.server",
    ]
    deferred_violations: List[str] = []
    for mod in strict_no_deferred:
        py_path = mod_to_path[mod]
        _, tree = get_cached_python_ast_and_source(py_path)
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Import):
                        for alias in sub.names:
                            if alias.name == "ebenezer" or alias.name.startswith("ebenezer."):
                                deferred_violations.append(
                                    f"{rel}:{sub.lineno} in {node.name}(): import {alias.name}"
                                )
                    elif isinstance(sub, ast.ImportFrom):
                        mod_name = sub.module or ""
                        if sub.level > 0 or mod_name == "ebenezer" or mod_name.startswith("ebenezer."):
                            deferred_violations.append(
                                f"{rel}:{sub.lineno} in {node.name}(): {ast.unparse(sub)}"
                            )
    assert deferred_violations == [], (
        "Deferred inside-function internal imports detected:\n" + "\n".join(deferred_violations)
    )


def test_sourceless_bytecode_packaging_includes_db_finance_and_nested_js_syntax(tmp_path: Path) -> None:
    """
    Verifies:
      1. `python -OO -m compileall -b` produces sourceless `.pyc` files for every module in
         `ebenezer/db/*`, `ebenezer/finance/*`, and copies all nested `ebenezer/static/js/**/*.js`,
         and boots `ebenezer.main` cleanly with zero `.py` files left.
      2. `node --check` passes on 100% of `ebenezer/static/js/**/*.js` (excluding `vendor`).
    """
    pkg_stage = tmp_path / "bytecode_stage"
    pkg_copy = pkg_stage / "ebenezer"
    shutil.copytree(
        REPO_ROOT / "ebenezer",
        pkg_copy,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    comp = subprocess.run(
        [sys.executable, "-OO", "-m", "compileall", "-b", "-f", "-q", str(pkg_copy)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"compileall failed: {comp.stderr}"
    for py_file in list(pkg_copy.rglob("*.py")):
        py_file.unlink()
    for cache_dir in list(pkg_copy.rglob("__pycache__")):
        shutil.rmtree(cache_dir)
    assert list(pkg_copy.rglob("*.py")) == []

    for submod in EXPECTED_DB_SUBMODULES:
        assert (pkg_copy / "db" / f"{submod}.pyc").is_file(), f"Missing db/{submod}.pyc"
    assert (pkg_copy / "db" / "__init__.pyc").is_file()
    assert (pkg_copy / "simplefin_sync.pyc").is_file(), "Missing simplefin_sync.pyc"
    assert (pkg_copy / "ofx_parser.pyc").is_file(), "Missing ofx_parser.pyc"
    assert (pkg_copy / "canonical_import.pyc").is_file(), "Missing canonical_import.pyc"
    assert (pkg_copy / "csv_profiles.pyc").is_file(), "Missing csv_profiles.pyc"
    assert (pkg_copy / "text_keys.pyc").is_file(), "Missing text_keys.pyc"
    assert (pkg_copy / "tx_type_inference.pyc").is_file(), "Missing tx_type_inference.pyc"
    assert (pkg_copy / "api_exports_and_imports.pyc").is_file(), "Missing api_exports_and_imports.pyc"
    assert (pkg_copy / "api_profile_and_rules.pyc").is_file(), "Missing api_profile_and_rules.pyc"
    assert (pkg_copy / "api_reports.pyc").is_file(), "Missing api_reports.pyc"
    for rep_pyc in (
        "__init__.pyc",
        "contract.pyc",
        "registry.pyc",
        "builtin/__init__.pyc",
        "builtin/cashflow_query.pyc",
        "builtin/spending_by_category.pyc",
        "builtin/cash_flow_by_period.pyc",
        "builtin/payee_summary.pyc",
        "builtin/tax_deductions_and_contributions.pyc",
        "builtin/capital_gains.pyc",
    ):
        assert (pkg_copy / "reports" / rep_pyc).is_file(), f"Missing reports/{rep_pyc}"
    assert (pkg_copy / "logging_setup.pyc").is_file(), "Missing logging_setup.pyc"
    assert (pkg_copy / "desktop.pyc").is_file(), "Missing desktop.pyc"
    assert (pkg_copy / "network_access.pyc").is_file(), "Missing network_access.pyc"
    assert (pkg_copy / "__main__.pyc").is_file(), "Missing __main__.pyc"
    assert (pkg_copy / "markdown_renderer.pyc").is_file(), "Missing markdown_renderer.pyc"
    for mcp_mod in ("__init__", "protocol", "schemas", "resources_and_prompts", "tools_read", "tools_simulate_and_clone", "tools_import_assist", "server"):
        assert (pkg_copy / "mcp" / f"{mcp_mod}.pyc").is_file(), f"Missing mcp/{mcp_mod}.pyc"
    for fin_mod in (
        "beneficiary_sepp_engine",
        "decumulation_step",
        "naive_decumulation",
        "working_accumulation_step",
        "working_beneficiary_opt",
        "decumulation_cache",
        "lifecycle_orchestrator",
        "actual_returns_engine",
        "wash_sale_engine",
        "portfolio_comparison",
        "allocation_drift",
        "corporate_action_guard",
    ):
        assert (pkg_copy / "finance" / f"{fin_mod}.pyc").is_file(), f"Missing finance/{fin_mod}.pyc"

    staged_js_rels = {
        p.relative_to(pkg_copy / "static" / "js").as_posix()
        for p in (pkg_copy / "static" / "js").rglob("*.js")
        if "vendor" not in p.parts
    }
    expected_js_rels = {
        "eb_text_key.js",
        "eb_core.js",
        "eb_input_bounds.js",
        "eb_dialogs_and_sync.js",
        "eb_static_demo.js",
        "eb_categories.js",
        "eb_charts_shared.js",
        "eb_guides_legal.js",
        "eb_welcome_wizard.js",
        "eb_settings_network.js",
        "eb_auth_unlock.js",
        "tab_overview.js",
        "tab_accounts.js",
        "tab_portfolios.js",
        "tab_projections.js",
        "tab_reports.js",
        "settings/settings_tax_and_deductions.js",
        "settings/settings_mcp_connect.js",
        "tab_settings.js",
        "accounts/register_filter_sort.js",
        "accounts/accounts_and_register_render.js",
        "accounts/tx_and_split_dialogs.js",
        "accounts/reconcile_dialog.js",
        "accounts/import_dialogs.js",
        "accounts/register_inline_edit.js",
        "portfolios/port_state_and_helpers.js",
        "portfolios/port_market_and_positions.js",
        "portfolios/port_charts_and_trades.js",
        "portfolios/port_strategy_and_dialogs.js",
        "projections/proj_state_and_whatif.js",
        "projections/proj_lifecycle_stages.js",
        "projections/proj_ss_sweep.js",
        "projections/proj_decumulation_and_capex.js",
        "projections/proj_charts.js",
    }
    assert expected_js_rels.issubset(staged_js_rels), (
        f"Missing nested JS assets in bytecode stage: {sorted(expected_js_rels - staged_js_rels)}"
    )

    bc_data_dir = tmp_path / "bytecode_data"
    bc_data_dir.mkdir(parents=True, exist_ok=True)
    bc_env = dict(os.environ)
    bc_env["PYTHONPATH"] = str(pkg_stage)
    bc_env["EBENEZER_DATA_DIR"] = str(bc_data_dir)
    bc_env["EBENEZER_DB_PATH"] = str(bc_data_dir / "bc.db")
    bc_env["EBENEZER_SNAPSHOT_PATH"] = str(bc_data_dir / "bc_snap.json")
    bc_env["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
    bc_env["EBENEZER_OFFLINE_EOD_PATH"] = ""
    smoke = subprocess.run(
        [
            sys.executable,
            "-OO",
            "-c",
            (
                "import ebenezer.main as m; "
                "assert m.__file__.endswith('.pyc'), m.__file__; "
                "import ebenezer.desktop as dsk; "
                "assert dsk.__file__.endswith('.pyc'), dsk.__file__; "
                "import ebenezer.__main__ as dmain; "
                "assert dmain.__file__.endswith('.pyc'), dmain.__file__; "
                "from ebenezer import database; "
                "assert database.__file__.endswith('.pyc'), database.__file__; "
                "from fastapi.testclient import TestClient; "
                "c = TestClient(m.app); "
                "r = c.get('/api/runtime-config'); "
                "assert r.status_code == 200; "
                "d = c.get('/api/dashboard'); "
                "assert d.status_code == 200 and d.json()['market_price_freshness']['requires_initial_eod_sync'] is True"
            ),
        ],
        cwd=str(pkg_stage),
        env=bc_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert smoke.returncode == 0, f"Sourceless bytecode boot failed: {smoke.stderr}"

    node_bin = shutil.which("node")
    assert node_bin is not None
    js_files = sorted(
        p for p in (REPO_ROOT / "ebenezer" / "static" / "js").rglob("*.js") if "vendor" not in p.parts
    )
    assert len(js_files) >= 25
    for js_file in js_files:
        chk = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert chk.returncode == 0, (
            f"JS syntax error in {js_file.relative_to(REPO_ROOT)}: {chk.stderr}"
        )


def test_js_wc_state_setter_symmetry_and_split_valuation_row_contract() -> None:
    """
    Static + contract gates preventing `"use strict"` getter-only `WC.state.*` assignments across
    all 24 JS files and missing SQL columns (`amount`, `price_per_share`, etc.) on
    `build_split_valuation_context` callers even when `has_split == False`.
    """
    import sqlite3

    from ebenezer.ticker_metadata import (
        SPLIT_VALUATION_REQUIRED_KEYS,
        SPLIT_VALUATION_SQL_COLS,
        build_split_valuation_context,
    )

    eb_core_src = (REPO_ROOT / "ebenezer" / "static" / "js" / "eb_core.js").read_text(
        encoding="utf-8"
    )
    m_state = re.search(r"window\.WC\s*=\s*\{\s*state:\s*\{(.*?)\n\s*\},", eb_core_src, re.S)
    assert m_state is not None, "Could not locate window.WC.state block in eb_core.js"
    state_block = m_state.group(1)
    defined_setters = set(re.findall(r"\bset\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", state_block))
    assert "accountsDirtyForFullPayload" in defined_setters

    setter_violations: List[str] = []
    assign_re = re.compile(r"(?:window\.)?\bWC\.state\.([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")
    for js_file in sorted((REPO_ROOT / "ebenezer" / "static" / "js").rglob("*.js")):
        if "vendor" in js_file.parts:
            continue
        rel = js_file.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(js_file.read_text(encoding="utf-8").splitlines(), 1):
            for prop in assign_re.findall(line):
                if prop not in defined_setters:
                    setter_violations.append(
                        f"{rel}:{lineno}: assigns WC.state.{prop} without `set {prop}(...)` in eb_core.js"
                    )
    assert setter_violations == [], "Getter-only/unknown WC.state assignments:\n" + "\n".join(
        setter_violations
    )

    col_tokens = {c.strip() for c in SPLIT_VALUATION_SQL_COLS.split(",") if c.strip()}
    assert SPLIT_VALUATION_REQUIRED_KEYS.issubset(col_tokens)

    mem = sqlite3.connect(":memory:")
    mem.row_factory = sqlite3.Row
    bad_row = mem.execute(
        "SELECT 1 AS account_id, '2026-01-15' AS posted_date, 'shares_in' AS tx_type, "
        "'VTI' AS ticker, 10.0 AS shares_delta, 0.0 AS price_per_share"
    ).fetchall()
    try:
        build_split_valuation_context(mem, bad_row, ["VTI"])
    except ValueError as exc:
        assert "amount" in str(exc)
    else:
        raise AssertionError("Expected build_split_valuation_context to reject row missing `amount`")
    finally:
        mem.close()


def test_v080_rc_ast_css_and_simplification_invariants() -> None:
    """
    Fast (< 0.5s) permanent static & contract gates:
      1. `TaxPlanningProfile.has_partner` `MFJ`-only contract (`DRY-02`).
      2. Zero raw SQL `LOWER(` across `ebenezer/**/*.py` (`SUB-03`; only `EB_LOWER(`).
      3. Zero raw `#hex` color literals across `scripts/guides/*/generate_charts.py` (`DRY-28`).
      4. `100%` `/api/runtime-config` monetary & CapEx bounds export (`DRY-12`).
    """
    import time

    from ebenezer.config import (
        CAPEX_MAX_RECURRENCE_YEARS,
        CAPEX_MAX_YEAR,
        CAPEX_MIN_YEAR,
        PROFILE_MAX_ACA_BENCHMARK_PREMIUM,
        PROFILE_MAX_CONTRIB_ANNUAL,
        PROFILE_MAX_MONETARY_ANNUAL,
        PROFILE_MAX_PRIOR_MAGI,
        build_frontend_defaults_payload,
    )
    from ebenezer.finance.decumulation_models import TaxPlanningProfile

    t0 = time.perf_counter()
    cpu_t0 = time.process_time()

    # Single-pass cache of `ebenezer/**/*.py` sources
    wc_py_sources: Dict[str, str] = {}
    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        wc_py_sources[py_path.relative_to(REPO_ROOT).as_posix()] = get_cached_python_source(py_path)

    # 2. `TaxPlanningProfile.has_partner` MFJ-only contract (`DRY-02`)
    _, dm_tree = get_cached_python_ast_and_source(
        REPO_ROOT / "ebenezer" / "finance" / "decumulation_models.py"
    )
    has_partner_returns: List[str] = []
    for node in dm_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TaxPlanningProfile":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "has_partner":
                    has_partner_returns = [
                        ast.unparse(stmt)
                        for stmt in item.body
                        if not (
                            isinstance(stmt, ast.Expr)
                            and isinstance(stmt.value, ast.Constant)
                            and isinstance(stmt.value.value, str)
                        )
                    ]
    assert has_partner_returns == ["return self.is_mfj"], (
        f"TaxPlanningProfile.has_partner must return self.is_mfj (`DRY-02`), got {has_partner_returns}"
    )
    assert (
        TaxPlanningProfile(
            filing_status="married_filing_jointly", spouse_end_age=92
        ).has_partner
        is True
    )
    for non_mfj in ("single", "married_filing_separately", "head_of_household"):
        assert TaxPlanningProfile(filing_status=non_mfj, spouse_end_age=92).has_partner is False

    # 3. Zero raw SQL `LOWER(` across `ebenezer/**/*.py` (`SUB-03`)
    raw_sql_lower_re = re.compile(r"(?<![A-Za-z0-9_])LOWER\s*\(")
    raw_lower_hits: List[str] = []
    for rel, src in wc_py_sources.items():
        if "LOWER" not in src:
            continue
        for lineno, line in enumerate(src.splitlines(), 1):
            if raw_sql_lower_re.search(line):
                raw_lower_hits.append(f"{rel}:{lineno}: {line.strip()}")
    assert raw_lower_hits == [], (
        "Raw SQL `LOWER(` detected (use `EB_LOWER(` for Unicode case-folding):\n"
        + "\n".join(raw_lower_hits)
    )

    # 4. Zero raw `#hex` color literals across `scripts/guides/*/generate_charts.py` (`DRY-28`)
    guide_scripts = sorted((REPO_ROOT / "scripts/guides").glob("*/generate_charts.py"))
    assert len(guide_scripts) >= 10
    hex_color_re = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    guide_hex_hits: List[str] = []
    for gs in guide_scripts:
        rel = gs.relative_to(REPO_ROOT).as_posix()
        gs_src = get_cached_python_source(gs)
        assert "_chart_helpers" in gs_src, f"{rel} must import shared helpers from _chart_helpers"
        if not (hex_color_re.search(gs_src) or "\\x23" in gs_src or "\\u0023" in gs_src):
            continue
        _, gs_tree = get_cached_python_ast_and_source(gs)
        for node in ast.walk(gs_tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for m in hex_color_re.finditer(node.value):
                    guide_hex_hits.append(f"{rel}:{node.lineno}: {m.group(0)}")
    assert guide_hex_hits == [], (
        "Raw #hex color literals detected in guide chart generators:\n" + "\n".join(guide_hex_hits)
    )

    # 6. `100%` `/api/runtime-config` monetary & CapEx bounds export (`DRY-12`)
    bounds = build_frontend_defaults_payload()["bounds"]
    expected_bounds = {
        "planned_retirement_spend_max": PROFILE_MAX_MONETARY_ANNUAL,
        "starting_net_pay_annual_max": PROFILE_MAX_MONETARY_ANNUAL,
        "starting_spending_annual_max": PROFILE_MAX_MONETARY_ANNUAL,
        "starting_trad_contrib_annual_max": PROFILE_MAX_CONTRIB_ANNUAL,
        "starting_roth_hsa_contrib_annual_max": PROFILE_MAX_CONTRIB_ANNUAL,
        "ss_annual_fra_max": PROFILE_MAX_MONETARY_ANNUAL,
        "spouse_ss_annual_fra_max": PROFILE_MAX_MONETARY_ANNUAL,
        "pension_annual_max": PROFILE_MAX_MONETARY_ANNUAL,
        "spouse_pension_annual_max": PROFILE_MAX_MONETARY_ANNUAL,
        "aca_benchmark_premium_max": PROFILE_MAX_ACA_BENCHMARK_PREMIUM,
        "prior_2yr_magi_max": PROFILE_MAX_PRIOR_MAGI,
        "prior_1yr_magi_max": PROFILE_MAX_PRIOR_MAGI,
        "capex_year": [CAPEX_MIN_YEAR, CAPEX_MAX_YEAR],
        "capex_recurrence_years": [0, CAPEX_MAX_RECURRENCE_YEARS],
    }
    for b_key, b_expected in expected_bounds.items():
        assert bounds.get(b_key) == b_expected, (
            f"Runtime-config bounds[{b_key!r}] == {bounds.get(b_key)!r}, expected {b_expected!r}"
        )

    cpu_elapsed = time.process_time() - cpu_t0
    wall_elapsed = time.perf_counter() - t0
    assert cpu_elapsed < 0.5 and wall_elapsed < 2.0, (
        f"Static AST/CSS invariant gate took cpu={cpu_elapsed:.3f}s (< 0.5s), wall={wall_elapsed:.3f}s (< 2.0s)"
    )


def _called_name(node: ast.AST) -> str:
    """Returns the bare function name of a `Call` node (`f()` or `mod.f()`), else ``""``."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        node = node.operand
    if not isinstance(node, ast.Call):
        return ""
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def test_single_yahoo_live_request_gate() -> None:
    """
    AST gate: `yahoo_live_requests_allowed()` in `ebenezer/market_data.py` is the
    only place that combines the HTTP 429 cooldown and the network-unreachable breaker.
      1. Exactly one `yahoo_live_requests_allowed` definition across `ebenezer/`.
      2. Zero `and` / `or` expressions outside that function combining `is_yahoo_rate_limited()`
         and `is_yahoo_unreachable()` (a second copy of the gate rule).
      3. Every function that reads `is_yahoo_unreachable()` also consults the gate (status-only reads
         such as `network_unreachable` flags stay allowed inside gated functions).
      4. Every function that opens a live Yahoo session (`_get_yahoo_session`) checks the gate first.
    """
    gate_name = "yahoo_live_requests_allowed"
    gate_checks = {gate_name, "_raise_if_yahoo_gate_closed"}
    gate_defs: List[str] = []
    duplicate_rules: List[str] = []
    ungated_unreachable_reads: List[str] = []
    ungated_session_openers: List[str] = []

    for path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(path)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if fn.name == gate_name:
                gate_defs.append(rel)
                continue
            called = {_called_name(n) for n in ast.walk(fn) if isinstance(n, ast.Call)}
            for node in ast.walk(fn):
                if isinstance(node, ast.BoolOp):
                    operand_names = {_called_name(v) for v in node.values}
                    if {"is_yahoo_rate_limited", "is_yahoo_unreachable"} <= operand_names:
                        duplicate_rules.append(f"{rel}:{node.lineno} ({fn.name})")
            if "is_yahoo_unreachable" in called and not (called & gate_checks):
                ungated_unreachable_reads.append(f"{rel}:{fn.lineno} ({fn.name})")
            if (
                "_get_yahoo_session" in called
                and fn.name != "_get_yahoo_session"
                and not (called & gate_checks)
            ):
                ungated_session_openers.append(f"{rel}:{fn.lineno} ({fn.name})")

    assert gate_defs == ["ebenezer/market_data.py"], (
        f"Expected exactly one `{gate_name}` in ebenezer/market_data.py, found: {gate_defs}"
    )
    assert duplicate_rules == [], (
        "Second copy of the Yahoo live-request gate rule; call `yahoo_live_requests_allowed()` "
        f"instead: {duplicate_rules}"
    )
    assert ungated_unreachable_reads == [], (
        f"Functions read `is_yahoo_unreachable()` without consulting the gate: {ungated_unreachable_reads}"
    )
    assert ungated_session_openers == [], (
        f"Functions open a live Yahoo session without checking the gate: {ungated_session_openers}"
    )


def test_single_text_key_normalizer() -> None:
    """
    AST gate: `ebenezer/text_keys.py` owns the only Python text key and
    `ebenezer/static/js/eb_text_key.js` owns the only JS text key.
      1. Exactly one `normalize_text_key` and one `normalize_display_text` definition across
         `ebenezer/`, both in `ebenezer/text_keys.py`.
      2. Zero `unicodedata.normalize("NFC", ...)` / `normalize("NFC", ...)` calls in
         `ebenezer/**/*.py` outside `text_keys.py` (a second NFC text-key copy).
      3. The SQLite `EB_LOWER` scalar is registered with `normalize_text_key` itself.
      4. Zero `.normalize("NFC")` calls in `ebenezer/static/js/**/*.js` outside `eb_text_key.js`.
    """
    owner_rel = "ebenezer/text_keys.py"
    key_defs: List[str] = []
    display_defs: List[str] = []
    stray_nfc_calls: List[str] = []
    wc_lower_registrations: List[str] = []

    for path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(path)
        norm_fn_aliases: Set[str] = {"normalize"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "unicodedata":
                for alias in node.names:
                    if alias.name == "normalize":
                        norm_fn_aliases.add(alias.asname or alias.name)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == "normalize_text_key":
                    key_defs.append(rel)
                elif node.name == "normalize_display_text":
                    display_defs.append(rel)
                continue
            if not isinstance(node, ast.Call):
                continue
            called = _called_name(node)
            is_nfc_pos = (
                bool(node.args)
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "NFC"
            )
            is_nfc_kw = any(
                kw.arg == "form"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value == "NFC"
                for kw in node.keywords
            )
            if (
                called in norm_fn_aliases
                and (is_nfc_pos or is_nfc_kw)
                and rel != owner_rel
            ):
                stray_nfc_calls.append(f"{rel}:{node.lineno}")
            if (
                called == "create_function"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "EB_LOWER"
            ):
                fn_arg = node.args[2] if len(node.args) >= 3 else None
                fn_name = fn_arg.id if isinstance(fn_arg, ast.Name) else ast.dump(fn_arg) if fn_arg else ""
                wc_lower_registrations.append(f"{rel}:{node.lineno}:{fn_name}")

    assert key_defs == [owner_rel], f"Expected exactly one `normalize_text_key` in {owner_rel}, found: {key_defs}"
    assert display_defs == [owner_rel], (
        f"Expected exactly one `normalize_display_text` in {owner_rel}, found: {display_defs}"
    )
    assert stray_nfc_calls == [], (
        "Second copy of the NFC text key; call `normalize_text_key` / `normalize_display_text` "
        f"from ebenezer/text_keys.py instead: {stray_nfc_calls}"
    )
    assert len(wc_lower_registrations) == 1 and wc_lower_registrations[0].endswith(":normalize_text_key"), (
        f"`EB_LOWER` must be registered exactly once with `normalize_text_key`: {wc_lower_registrations}"
    )

    js_root = REPO_ROOT / "ebenezer" / "static" / "js"
    js_owner = js_root / "eb_text_key.js"
    assert js_owner.is_file(), "Missing ebenezer/static/js/eb_text_key.js"
    # Zero-argument `.normalize()` in ECMAScript also defaults to `"NFC"`.
    js_nfc_re = re.compile(r"""\.normalize\(\s*(?:["'`]NFC["'`]\s*)?\)""")
    stray_js: List[str] = []
    for js_file in sorted(js_root.rglob("*.js")):
        if "vendor" in js_file.parts or js_file == js_owner:
            continue
        for lineno, line in enumerate(js_file.read_text(encoding="utf-8").splitlines(), 1):
            if js_nfc_re.search(line):
                stray_js.append(f"{js_file.relative_to(REPO_ROOT).as_posix()}:{lineno}")
    assert stray_js == [], f"Second JS NFC text key; use `WC.text.key` / `WC.text.display` instead: {stray_js}"
    assert js_nfc_re.search(js_owner.read_text(encoding="utf-8")), "eb_text_key.js lost its NFC step"


def test_single_dialog_account_select_policy() -> None:
    """
    AST/structural gate: `ebenezer/static/js/eb_dialogs_and_sync.js` is the sole
    owner of `<dialog>` account `<select>` policies (`active_only`, `respect_show_hidden`,
    `preserve_historical_edit`), account filtering, and `<option>` rendering across all `<dialog>`
    modals in `ebenezer/templates/index.html`.
    """
    js_root = REPO_ROOT / "ebenezer" / "static" / "js"
    js_owner = js_root / "eb_dialogs_and_sync.js"
    assert js_owner.is_file(), "Missing ebenezer/static/js/eb_dialogs_and_sync.js"
    owner_src = js_owner.read_text(encoding="utf-8")

    # 1. Every `<dialog>` account `<select>` in `index.html` must be registered in `DIALOG_ACCOUNT_SELECT_POLICIES`.
    html_src = (REPO_ROOT / "ebenezer" / "templates" / "index.html").read_text(encoding="utf-8")
    dialogs = re.findall(r'<dialog\b[^>]*id="([^"]+)"[^>]*>(.*?)</dialog>', html_src, flags=re.S)
    assert len(dialogs) >= 18, f"Expected >= 18 <dialog> elements in index.html, found {len(dialogs)}"

    account_select_names = {
        "account_id",
        "transfer_account_id",
        "funding_account_id",
        "capex_funding_account_id",
    }
    html_dialog_account_selects: Dict[str, str] = {}
    for dlg_id, dlg_body in dialogs:
        for sel_tag in re.findall(r"<select\b[^>]*>", dlg_body):
            id_m = re.search(r'\bid="([^"]+)"', sel_tag)
            name_m = re.search(r'\bname="([^"]+)"', sel_tag)
            sel_id = id_m.group(1) if id_m else ""
            sel_name = name_m.group(1) if name_m else ""
            if sel_name in account_select_names or sel_id.endswith("-account"):
                assert sel_id, f"<dialog id={dlg_id}> has an un-ID'd account <select>: {sel_tag}"
                html_dialog_account_selects[sel_id] = dlg_id

    policy_entries = {
        m.group(1): (m.group(2), m.group(3), m.group(4))
        for m in re.finditer(
            r'"([a-z0-9-]+)"\s*:\s*defSelPolicy\(\s*"([a-z0-9-]+)"\s*,\s*(null|"[a-z0-9-]+")\s*,\s*"([a-z_]+)"',
            owner_src,
        )
    }
    valid_policies = {"active_only", "respect_show_hidden", "preserve_historical_edit"}
    assert policy_entries, "Could not locate defSelPolicy entries in DIALOG_ACCOUNT_SELECT_POLICIES"
    for key, (_dlg_id, _sel_lit, pol) in policy_entries.items():
        assert pol in valid_policies, f"Invalid policy {pol!r} for {key!r} in eb_dialogs_and_sync.js"
    # Confirm all 3 canonical policy families are actively represented.
    assert {pol for (_d, _s, pol) in policy_entries.values()} == valid_policies

    unregistered: List[str] = []
    mismatched_dialog: List[str] = []
    for sel_id, dlg_id in sorted(html_dialog_account_selects.items()):
        if sel_id not in policy_entries:
            unregistered.append(f"{dlg_id}#{sel_id}")
            continue
        reg_dlg, reg_sel_lit, _pol = policy_entries[sel_id]
        if reg_dlg != dlg_id or reg_sel_lit != f'"{sel_id}"':
            mismatched_dialog.append(f"{sel_id}: expected ({dlg_id}, \"{sel_id}\"), got ({reg_dlg}, {reg_sel_lit})")
    assert unregistered == [], (
        f"Unregistered <dialog> account <select> controls in index.html: {unregistered}"
    )
    assert mismatched_dialog == [], f"Mismatched dialog/select IDs in policy table: {mismatched_dialog}"
    for dyn_key in ("tx-split-transfer-target", "simplefin-preview-map"):
        assert dyn_key in policy_entries, f"Missing dynamic dialog select policy {dyn_key!r}"

    # 2. Zero second copies of the policy helper or imperative dialog account `<option>` / `is_closed` builders.
    owner_only_defs_re = re.compile(
        r"\b(?:function\s+(?:filterDialogAccounts|resolveDialogAccountSelect|applyDialogAccountSelect|syncDialogAccountSelects|resolveDialogDefaultAccountIds)"
        r"|(?:const|let|var)\s+DIALOG_ACCOUNT_SELECT_POLICIES)\b"
    )
    assert len(owner_only_defs_re.findall(owner_src)) >= 6

    dialog_select_ids_alt = "|".join(re.escape(sid) for sid in sorted(html_dialog_account_selects))
    select_names_alt = "|".join(re.escape(nm) for nm in sorted(account_select_names))
    aliased_select_var_re = re.compile(
        rf'\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*[^;\n]*'
        rf'(?:getElementById\(\s*["\'](?:{dialog_select_ids_alt})["\']\s*\)'
        rf'|querySelector(?:All)?\(\s*["\'][^"\']*(?:#(?:{dialog_select_ids_alt})\b|select\[name=["\']?(?:{select_names_alt})["\']?\])[^"\']*["\']\s*\))'
    )
    forbidden_other_js_patterns = [
        ("duplicate policy helper definition", owner_only_defs_re),
        (
            "direct DOM mutation on dialog account <select>",
            re.compile(
                rf'(?:getElementById\(\s*["\'](?:{dialog_select_ids_alt})["\']\s*\)'
                rf'|querySelector(?:All)?\(\s*["\'][^"\']*(?:#(?:{dialog_select_ids_alt})\b|select\[name=["\']?(?:{select_names_alt})["\']?\])[^"\']*["\']\s*\))'
                r'[^;]*\.\s*(?:innerHTML|insertAdjacentHTML|appendChild|replaceChildren)\b'
            ),
        ),
        (
            "second split-transfer <optgroup> / xfer:<option> builder",
            re.compile(r'Transfer to / from account \(A–Z\)|<option\s+value="\$\{escapeHtml\(val\)\}"[^>]*>Transfer:'),
        ),
        (
            "imperative SimpleFIN mapping <option> builder",
            re.compile(r"Skip — do not import</option>"),
        ),
        (
            "imperative Multi-account <option> builder",
            re.compile(r"Multiple accounts \(Account column\)</option>"),
        ),
        (
            "imperative No-active-accounts <option> builder",
            re.compile(r"No active accounts — add or unhide an account first</option>"),
        ),
        (
            "imperative General-portfolio <option> builder",
            re.compile(r"General portfolio \(no account\)</option>"),
        ),
        (
            "imperative External-transfer <option> builder",
            re.compile(r"Outside bank / external account</option>"),
        ),
    ]
    dialog_modules_forbidding_is_closed_filter = {
        "ebenezer/static/js/accounts/tx_and_split_dialogs.js",
        "ebenezer/static/js/accounts/reconcile_dialog.js",
        "ebenezer/static/js/accounts/import_dialogs.js",
        "ebenezer/static/js/projections/proj_decumulation_and_capex.js",
        "ebenezer/static/js/portfolios/port_strategy_and_dialogs.js",
    }
    is_closed_filter_re = re.compile(r"\.filter\([^;]*\bis_closed\b", flags=re.S)

    violations: List[str] = []
    for js_file in sorted(js_root.rglob("*.js")):
        if "vendor" in js_file.parts or js_file == js_owner:
            continue
        rel = js_file.relative_to(REPO_ROOT).as_posix()
        src = js_file.read_text(encoding="utf-8")
        for label, pat in forbidden_other_js_patterns:
            m = pat.search(src)
            if m:
                lineno = src[: m.start()].count("\n") + 1
                violations.append(f"{rel}:{lineno} ({label})")
        for alias_m in aliased_select_var_re.finditer(src):
            ident = alias_m.group(1)
            mut_re = re.compile(
                rf"\b{re.escape(ident)}\s*\.\s*(?:innerHTML|insertAdjacentHTML|appendChild|replaceChildren)\b"
            )
            mut_m = mut_re.search(src, alias_m.end())
            if mut_m:
                lineno = src[: mut_m.start()].count("\n") + 1
                violations.append(f"{rel}:{lineno} (aliased dialog account <select> `{ident}` DOM mutation)")
        if rel in dialog_modules_forbidding_is_closed_filter:
            m_filt = is_closed_filter_re.search(src)
            if m_filt:
                lineno = src[: m_filt.start()].count("\n") + 1
                violations.append(f"{rel}:{lineno} (imperative .filter(... is_closed ...) in dialog module)")

    assert violations == [], (
        "Second copy of dialog account <select> filtering or option rendering; route through "
        f"`WC.ui` in ebenezer/static/js/eb_dialogs_and_sync.js: {violations}"
    )


def test_single_user_input_bounds_owner() -> None:
    """
    AST/HTML/JS gate:
      1. `build_user_input_bounds_payload` is defined solely in `ebenezer/models.py`, and
         `ebenezer/config.py`'s `build_frontend_defaults_payload` delegates `"bounds"` to
         `build_user_input_bounds_payload()` with zero numeric literals in `build_frontend_defaults_payload`.
      2. `build_user_input_bounds_payload` AST contains zero numeric constants other than unit
         scale `100` / `100.0` or index `0` / `1`.
      3. Zero `<input>` or `<textarea>` tags in `ebenezer/templates/index.html` carry static
         `min=`, `max=`, `minlength=`, or `maxlength=` attributes, and every `data-bound="..."`
         token is registered in `bounds["controls"]`.
      4. Zero dynamic `<input>` or `<textarea>` template tags in `ebenezer/static/js/**/*.js`
         (outside `eb_input_bounds.js` and `vendor/`) carry literal `min=`, `max=`, `minlength=`,
         or `maxlength=` attributes, and zero fallback bound literals exist outside `eb_input_bounds.js`.
    """
    from html.parser import HTMLParser
    from ebenezer.models import build_user_input_bounds_payload

    # 1. Single Python owner (`ebenezer/models.py`) + delegation in `ebenezer/config.py`
    owner_defs: List[str] = []
    models_fn_node: ast.FunctionDef | None = None
    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(py_path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.name == "build_user_input_bounds_payload"
            ):
                owner_defs.append(rel)
                if rel == "ebenezer/models.py" and isinstance(node, ast.FunctionDef):
                    models_fn_node = node

    assert owner_defs == ["ebenezer/models.py"], (
        f"Expected `build_user_input_bounds_payload` solely in ebenezer/models.py, found: {owner_defs}"
    )
    assert models_fn_node is not None

    cfg_path = REPO_ROOT / "ebenezer" / "config.py"
    _, cfg_tree = get_cached_python_ast_and_source(cfg_path)
    cfg_fn_node: ast.FunctionDef | None = None
    for node in cfg_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "build_frontend_defaults_payload":
            cfg_fn_node = node
            break
    assert cfg_fn_node is not None

    bounds_delegated = False
    cfg_numeric_literals: List[str] = []
    for node in ast.walk(cfg_fn_node):
        if isinstance(node, ast.Dict):
            for k_node, v_node in zip(node.keys, node.values):
                if (
                    isinstance(k_node, ast.Constant)
                    and k_node.value == "bounds"
                    and isinstance(v_node, ast.Call)
                    and _called_name(v_node) == "build_user_input_bounds_payload"
                ):
                    bounds_delegated = True
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
            and node.value != 0
        ):
            cfg_numeric_literals.append(f"line {node.lineno}: {node.value!r}")
    assert bounds_delegated, (
        "build_frontend_defaults_payload() in ebenezer/config.py must delegate "
        "`\"bounds\": build_user_input_bounds_payload()`"
    )
    assert cfg_numeric_literals == [], (
        f"Unexpected numeric literals in config.build_frontend_defaults_payload: {cfg_numeric_literals}"
    )

    # 2. Zero numeric bound constants inside `build_user_input_bounds_payload` other than 0, 1, 100, 100.0
    allowed_numbers = {0, 1, 100, 100.0}
    disallowed_numbers: List[str] = []
    for node in ast.walk(models_fn_node):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
            and node.value not in allowed_numbers
        ):
            disallowed_numbers.append(f"line {node.lineno}: {node.value!r}")
    assert disallowed_numbers == [], (
        "build_user_input_bounds_payload must introspect Pydantic model_fields metadata "
        f"without hardcoded numeric bound constants: {disallowed_numbers}"
    )

    # 3. `ebenezer/templates/index.html`: zero static min/max/minlength/maxlength on <input>/<textarea>
    bounds_payload = build_user_input_bounds_payload()
    controls_map = bounds_payload.get("controls")
    assert isinstance(controls_map, dict) and len(controls_map) >= 40

    html_src = (REPO_ROOT / "ebenezer" / "templates" / "index.html").read_text(encoding="utf-8")
    html_bound_violations: List[str] = []
    unknown_html_tokens: List[str] = []
    data_bound_count = 0

    class _IndexBoundsScanner(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            nonlocal data_bound_count
            if tag not in ("input", "textarea"):
                return
            attr_map = dict(attrs)
            lineno = self.getpos()[0]
            el_ident = attr_map.get("id") or attr_map.get("name") or tag
            for forbidden_attr in ("min", "max", "minlength", "maxlength"):
                if forbidden_attr in attr_map:
                    html_bound_violations.append(
                        f"index.html:{lineno} <{tag} {el_ident}> has static {forbidden_attr}={attr_map[forbidden_attr]!r}"
                    )
            tok = attr_map.get("data-bound")
            if tok is not None:
                data_bound_count += 1
                if tok not in controls_map:
                    unknown_html_tokens.append(f"index.html:{lineno} unknown data-bound={tok!r}")

    _IndexBoundsScanner().feed(html_src)
    assert data_bound_count >= 100, f"Expected >= 100 [data-bound] inputs in index.html, found {data_bound_count}"
    assert html_bound_violations == [], (
        "Static bound attributes found in index.html (use `data-bound=\"...\"`):\n"
        + "\n".join(html_bound_violations)
    )
    assert unknown_html_tokens == [], (
        "Unregistered `data-bound` tokens in index.html:\n" + "\n".join(unknown_html_tokens)
    )

    # 4. `ebenezer/static/js/**/*.js` (excluding `eb_input_bounds.js` and `vendor/`):
    #    zero literal bound attributes on dynamic <input>/<textarea> tags and zero fallback bound literals.
    js_root = REPO_ROOT / "ebenezer" / "static" / "js"
    js_owner = js_root / "eb_input_bounds.js"
    assert js_owner.is_file(), "Missing ebenezer/static/js/eb_input_bounds.js"

    dyn_tag_re = re.compile(r"<(?:input|textarea)\b[^>]*>", flags=re.S)
    dyn_bound_attr_re = re.compile(r"\b(?:min|max|minlength|maxlength)\s*=")
    fallback_bound_re = re.compile(
        r"(?:\bbounds\b|\braw\b)\s*(?:\?\.|\.)\s*[A-Za-z0-9_]+\s*(?:\?\?|\|\|)\s*(?:\[|-?\d)"
    )
    direct_defaults_bounds_re = re.compile(r"\bdefaults(?:\s*(?:\?\.)?\s*\(\s*\))?\s*(?:\?\.|\.)\s*bounds\b")
    attrs_call_re = re.compile(r"""WC\.bounds\.attrs\(\s*["']([^"']+)["']\s*\)""")

    js_violations: List[str] = []
    for js_file in sorted(js_root.rglob("*.js")):
        if "vendor" in js_file.parts or js_file == js_owner:
            continue
        rel = js_file.relative_to(REPO_ROOT).as_posix()
        src = js_file.read_text(encoding="utf-8")
        for m_tag in dyn_tag_re.finditer(src):
            snippet = m_tag.group(0)
            if dyn_bound_attr_re.search(snippet):
                lineno = src[: m_tag.start()].count("\n") + 1
                compact = " ".join(snippet.split())
                js_violations.append(f"{rel}:{lineno}: literal bound attribute in `{compact}`")
        for m_fb in fallback_bound_re.finditer(src):
            lineno = src[: m_fb.start()].count("\n") + 1
            js_violations.append(f"{rel}:{lineno}: fallback bound literal `{m_fb.group(0)}`")
        for m_db in direct_defaults_bounds_re.finditer(src):
            lineno = src[: m_db.start()].count("\n") + 1
            js_violations.append(
                f"{rel}:{lineno}: direct `{m_db.group(0)}` access outside eb_input_bounds.js (use `WC.bounds`)"
            )
        for m_tok in attrs_call_re.finditer(src):
            tok = m_tok.group(1)
            if tok not in controls_map:
                lineno = src[: m_tok.start()].count("\n") + 1
                js_violations.append(f"{rel}:{lineno}: unknown WC.bounds.attrs({tok!r}) token")

    assert js_violations == [], (
        "Restated JS input bounds or fallback bound literals outside eb_input_bounds.js:\n"
        + "\n".join(js_violations)
    )


def test_single_tx_type_inference() -> None:
    """
    AST gate: `ebenezer/tx_type_inference.py` is the sole owner of transaction-type
    inference and cash-direction sign resolution across all 7 register entry paths.
      1. `infer_tx_type`, `infer_cash_tx_type`, `normalize_security_ticker`, and
         `is_security_action_keyword` are defined solely in `ebenezer/tx_type_inference.py`.
      2. `_infer_csv_tx_type` and legacy duplicate action-set tables (`_BUY_ACTIONS`,
         `_SELL_ACTIONS`, `_REINVEST_ACTIONS`, `_CASH_DIV_ACTIONS`, `_INTEREST_ACTIONS`,
         `_SHARES_IN_ACTIONS`, `_SHARES_OUT_ACTIONS`, `_STOCK_SPLIT_ACTIONS`) do not exist
         anywhere in `ebenezer/`.
      3. `ebenezer/tx_type_inference.py` sits at the leaf tier (imports only stdlib,
         `ebenezer.config`, and `ebenezer.text_keys`).
      4. All 7 entry-path modules (`ebenezer/db/transactions.py`,
         `ebenezer/db/categories_and_payees.py`, `ebenezer/db/backup_validators.py`,
         `ebenezer/ingestion.py`, `ebenezer/ofx_parser.py`,
         `ebenezer/moneydance_import.py`, `ebenezer/quicken_import.py`, and
         `ebenezer/simplefin_sync.py`) import and invoke `infer_tx_type`.
      5. Zero inline `tx_type` sign/security `IfExp` ternaries (`TX_TYPE_CASH_IN`, `TX_TYPE_CASH_OUT`,
         `TX_TYPE_BUY`, `TX_TYPE_SELL`, `TX_TYPE_REINVEST_DIV`, `TX_TYPE_SHARES_IN`,
         `TX_TYPE_SHARES_OUT`, `TX_TYPE_STOCK_SPLIT`, or literal `'cash_in'`, `'cash_out'`,
         `'buy'`, `'sell'`, `'reinvest_div'`, `'shares_in'`, `'shares_out'`, `'stock_split'`)
         exist in `ebenezer/**/*.py` outside `ebenezer/tx_type_inference.py`.
    """
    from ebenezer.config import VALID_TX_TYPES

    owner_rel = "ebenezer/tx_type_inference.py"
    owner_path = REPO_ROOT / owner_rel
    assert owner_path.is_file(), f"Missing {owner_rel}"

    _, owner_tree = get_cached_python_ast_and_source(owner_path)
    allowed_wc_imports = {"ebenezer.config", "ebenezer.text_keys"}
    disallowed_owner_imports: List[str] = []
    for node in ast.walk(owner_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ebenezer") and alias.name not in allowed_wc_imports:
                    disallowed_owner_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("ebenezer") and node.module not in allowed_wc_imports:
                disallowed_owner_imports.append(node.module)
    assert disallowed_owner_imports == [], (
        f"{owner_rel} must remain leaf-tier (`config` + `text_keys` only), found: {disallowed_owner_imports}"
    )

    owner_fn_names = {
        "infer_tx_type",
        "infer_cash_tx_type",
        "normalize_security_ticker",
        "is_security_action_keyword",
    }
    forbidden_legacy_names = {
        "_infer_csv_tx_type",
        "_BUY_ACTIONS",
        "_SELL_ACTIONS",
        "_REINVEST_ACTIONS",
        "_CASH_DIV_ACTIONS",
        "_INTEREST_ACTIONS",
        "_SHARES_IN_ACTIONS",
        "_SHARES_OUT_ACTIONS",
        "_STOCK_SPLIT_ACTIONS",
    }
    tx_ternary_consts = {
        "TX_TYPE_CASH_IN",
        "TX_TYPE_CASH_OUT",
        "TX_TYPE_BUY",
        "TX_TYPE_SELL",
        "TX_TYPE_REINVEST_DIV",
        "TX_TYPE_SHARES_IN",
        "TX_TYPE_SHARES_OUT",
        "TX_TYPE_STOCK_SPLIT",
    }
    tx_ternary_literals = set(VALID_TX_TYPES) - {"transfer", "opening_cash", "balance_adjustment"}

    def _is_tx_ternary_branch(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name) and expr.id in tx_ternary_consts:
            return True
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str) and expr.value in tx_ternary_literals:
            return True
        return False

    fn_defs_by_name: Dict[str, List[str]] = {fn: [] for fn in owner_fn_names}
    legacy_hits: List[str] = []
    stray_tx_ternaries: List[str] = []
    infer_tx_type_callers: Set[str] = set()

    for path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(path)
        imports_owner = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "ebenezer.tx_type_inference":
                imports_owner = True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ebenezer.tx_type_inference":
                        imports_owner = True
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in owner_fn_names:
                    fn_defs_by_name[node.name].append(rel)
                if node.name in forbidden_legacy_names:
                    legacy_hits.append(f"{rel}:{node.lineno}:def {node.name}")
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in forbidden_legacy_names:
                        legacy_hits.append(f"{rel}:{node.lineno}:{tgt.id}")
            elif isinstance(node, ast.Call):
                called = _called_name(node)
                if called in forbidden_legacy_names:
                    legacy_hits.append(f"{rel}:{node.lineno}:call {called}")
                if called == "infer_tx_type" and imports_owner:
                    infer_tx_type_callers.add(rel)
            elif (
                rel != owner_rel
                and isinstance(node, ast.IfExp)
                and (_is_tx_ternary_branch(node.body) or _is_tx_ternary_branch(node.orelse))
            ):
                stray_tx_ternaries.append(f"{rel}:{node.lineno}: {ast.unparse(node)}")

    for fn, locs in fn_defs_by_name.items():
        assert locs == [owner_rel], f"Expected `{fn}` solely in {owner_rel}, found: {locs}"
    assert legacy_hits == [], (
        f"Legacy duplicate transaction-type classifiers/action tables must be removed: {legacy_hits}"
    )
    assert stray_tx_ternaries == [], (
        "Inline `tx_type` ternary found outside ebenezer/tx_type_inference.py "
        "(use `infer_tx_type` / `infer_cash_tx_type`):\n  " + "\n  ".join(stray_tx_ternaries)
    )

    required_entry_callers = {
        "ebenezer/canonical_import.py",
        "ebenezer/db/transactions.py",
        "ebenezer/db/categories_and_payees.py",
        "ebenezer/db/backup_validators.py",
        "ebenezer/ingestion.py",
        "ebenezer/ofx_parser.py",
        "ebenezer/moneydance_import.py",
        "ebenezer/quicken_import.py",
        "ebenezer/simplefin_sync.py",
    }
    missing_callers = sorted(required_entry_callers - infer_tx_type_callers)
    assert missing_callers == [], (
        f"All register entry paths must import and invoke `infer_tx_type`, missing: {missing_callers}"
    )


def test_canonical_import_and_csv_profiles_contract() -> None:
    """
    Canonical Import Record & Per-Institution Profiles AST & Registry Gate:
      1. `CanonicalStatementBatch`, `CanonicalRegisterDraft`, and `CanonicalSplitDraft` are frozen
         dataclasses defined solely in leaf-tier `ebenezer/canonical_import.py` (importing only
         stdlib, `ebenezer.config`, `ebenezer.text_keys`, and `ebenezer.tx_type_inference`).
      2. All 6 external import adapters (`ebenezer/ingestion.py`, `ebenezer/ofx_parser.py`,
         `ebenezer/moneydance_import.py`, `ebenezer/quicken_import.py`,
         `ebenezer/simplefin_sync.py`, and `ebenezer/db/backup_validators.py` +
         `ebenezer/db/backup_io.py`) import and construct/consume `CanonicalStatementBatch`.
      3. `ebenezer/csv_profiles.py` owns `fidelity_csv`, `schwab_csv`, `vanguard_csv`,
         `citi_csv`, `bofa_csv`, and `generic_csv`, while `ebenezer/ingestion.py` and
         `GENERIC_CSV_PROFILE` contain zero institution-specific sweep/footer quirks.
    """
    from dataclasses import is_dataclass

    from ebenezer.canonical_import import (
        CanonicalRegisterDraft,
        CanonicalSplitDraft,
        CanonicalStatementBatch,
    )
    from ebenezer.csv_profiles import (
        GENERIC_CSV_PROFILE,
        get_csv_institution_profiles,
    )

    for cls in (CanonicalStatementBatch, CanonicalRegisterDraft, CanonicalSplitDraft):
        assert is_dataclass(cls) and cls.__dataclass_params__.frozen is True, (
            f"{cls.__name__} must be a `@dataclass(frozen=True)`"
        )

    contract_rel = "ebenezer/canonical_import.py"
    contract_path = REPO_ROOT / contract_rel
    assert contract_path.is_file()
    _, contract_tree = get_cached_python_ast_and_source(contract_path)
    allowed_contract_wc_imports = {
        "ebenezer.config",
        "ebenezer.text_keys",
        "ebenezer.tx_type_inference",
    }
    disallowed_contract_imports: List[str] = []
    for node in ast.walk(contract_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ebenezer") and alias.name not in allowed_contract_wc_imports:
                    disallowed_contract_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("ebenezer") and node.module not in allowed_contract_wc_imports:
                disallowed_contract_imports.append(node.module)
    assert disallowed_contract_imports == [], (
        f"{contract_rel} must stay leaf-tier ({sorted(allowed_contract_wc_imports)}), found: {disallowed_contract_imports}"
    )

    canonical_cls_names = {
        "CanonicalStatementBatch",
        "CanonicalRegisterDraft",
        "CanonicalSplitDraft",
    }
    cls_defs_by_name: Dict[str, List[str]] = {c: [] for c in canonical_cls_names}
    batch_constructors: Set[str] = set()
    batch_importers: Set[str] = set()

    for path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name in canonical_cls_names:
                cls_defs_by_name[node.name].append(rel)
            elif isinstance(node, ast.ImportFrom) and node.module == "ebenezer.canonical_import":
                if any(alias.name == "CanonicalStatementBatch" for alias in node.names):
                    batch_importers.add(rel)
            elif isinstance(node, ast.Call):
                called = _called_name(node)
                if called == "CanonicalStatementBatch":
                    batch_constructors.add(rel)

    for cls_name, locs in cls_defs_by_name.items():
        assert locs == [contract_rel], f"Expected `{cls_name}` solely in {contract_rel}, found: {locs}"

    required_batch_emitters = {
        "ebenezer/ingestion.py",
        "ebenezer/ofx_parser.py",
        "ebenezer/moneydance_import.py",
        "ebenezer/quicken_import.py",
        "ebenezer/simplefin_sync.py",
        "ebenezer/db/backup_validators.py",
    }
    missing_emitters = sorted(required_batch_emitters - batch_constructors)
    assert missing_emitters == [], (
        f"All 6 external adapters must construct `CanonicalStatementBatch`, missing: {missing_emitters}"
    )
    assert "ebenezer/db/backup_io.py" in batch_importers, (
        "ebenezer/db/backup_io.py must import and consume CanonicalStatementBatch"
    )

    registered_ids = {p.profile_id for p in get_csv_institution_profiles()}
    assert {"fidelity_csv", "schwab_csv", "vanguard_csv", "citi_csv", "bofa_csv"}.issubset(
        registered_ids
    )
    assert GENERIC_CSV_PROFILE.profile_id == "generic_csv"
    assert GENERIC_CSV_PROFILE.allow_mixed_sign_debit_inflow is False
    assert GENERIC_CSV_PROFILE.core_sweep_tickers == frozenset()
    assert GENERIC_CSV_PROFILE.zero_share_cash_dividend_actions == frozenset()
    assert GENERIC_CSV_PROFILE.skip_balance_summary_prefixes == ()
    assert GENERIC_CSV_PROFILE.skip_footer_date_prefixes == ()
    assert GENERIC_CSV_PROFILE.skip_unparseable_trailing_disclaimer_rows is False


def scan_markdown_doc_selectors_and_links(
    doc_path: Path,
    text: str,
    repo_root: Path,
    *,
    check_selectors: bool,
) -> tuple[List[str], List[str]]:
    """
    Scans Markdown text for:
      1. Backticked hyphenated DOM element IDs (`` `#[a-z][a-z0-9]*-[a-z0-9-]+` ``) and
         `[data-...]` CSS attribute selectors when `check_selectors=True`.
      2. Broken relative or `file://` Markdown links (`[label](target)`).
    """
    dom_id_re = re.compile(r"`#[a-z][a-z0-9]*-[a-z0-9-]+`")
    data_attr_re = re.compile(r"\[data-[a-zA-Z0-9_-]+(?:\s*[~|^$*]?=\s*[^\]]+)?\](?!\()")
    md_link_re = re.compile(r"\]\(([^)]+)\)")

    rel_label = doc_path.relative_to(repo_root).as_posix()
    selector_hits: List[str] = []
    broken_links: List[str] = []

    for lineno, line in enumerate(text.splitlines(), 1):
        if check_selectors:
            for m_id in dom_id_re.finditer(line):
                selector_hits.append(f"{rel_label}:{lineno}: DOM ID {m_id.group(0)}")
            for m_data in data_attr_re.finditer(line):
                selector_hits.append(f"{rel_label}:{lineno}: data-attr selector `{m_data.group(0)}`")

        for m_link in md_link_re.finditer(line):
            raw_target = m_link.group(1).strip()
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = raw_target.split("#", 1)[0].strip()
            if not path_part:
                continue
            if path_part.startswith("file://"):
                fs_part = path_part[len("file://") :]
                if fs_part.startswith(repo_root.as_posix() + "/"):
                    cand = Path(fs_part)
                elif fs_part.startswith("/") and "/Ebenezer Money/" in fs_part:
                    cand = repo_root / fs_part.split("/Ebenezer Money/", 1)[1]
                elif fs_part.startswith("/"):
                    cand = Path(fs_part)
                else:
                    cand = repo_root / fs_part
            else:
                cand = (doc_path.parent / path_part).resolve()
                if not cand.is_relative_to(repo_root):
                    broken_links.append(f"{rel_label}:{lineno}: link escapes repo root `{raw_target}`")
                    continue
            if not cand.exists():
                broken_links.append(f"{rel_label}:{lineno}: broken link `{raw_target}` -> {cand}")

    return selector_hits, broken_links


def test_architecture_doc_links_and_zero_selector_inventories() -> None:
    """
    Architecture-Level Documentation Mechanical Gate:
      1. Zero backticked hyphenated DOM element IDs (`` `#[a-z][a-z0-9]*-[a-z0-9-]+` ``) and zero
         `[data-...]` attribute selectors in `DESIGN.md` and `.agents/skills/*/SKILL.md`
         (satisfied directly without allowlists; URL tab hashes like `#portfolios` stay valid).
      2. `DESIGN.md` UTF-8 size `<= 55,000` bytes and `.agents/AGENTS.md` UTF-8 size `<= 15,000` bytes.
      3. Zero broken relative or `file://` links across `DESIGN.md`, `docs/*.md`,
         `.agents/AGENTS.md`, and `.agents/skills/*/SKILL.md`.
    """
    design_path = REPO_ROOT / "DESIGN.md"
    agents_path = REPO_ROOT / ".agents" / "AGENTS.md"
    skill_paths = sorted((REPO_ROOT / ".agents" / "skills").glob("*/SKILL.md"))

    assert design_path.is_file(), "Missing DESIGN.md"
    assert agents_path.is_file(), "Missing .agents/AGENTS.md"
    assert len(skill_paths) >= 10, f"Expected >= 10 SKILL.md files, found {len(skill_paths)}"

    design_bytes = design_path.read_bytes()
    agents_bytes = agents_path.read_bytes()
    assert len(design_bytes) <= 55_000, (
        f"DESIGN.md is {len(design_bytes)} UTF-8 bytes (must stay <= 55,000 bytes)"
    )
    assert len(agents_bytes) <= 15_000, (
        f".agents/AGENTS.md is {len(agents_bytes)} UTF-8 bytes (must stay <= 15,000 bytes)"
    )

    selector_check_docs = {design_path, *skill_paths}
    docs_md_paths = sorted((REPO_ROOT / "docs").glob("*.md"))
    all_checked_docs = [design_path, agents_path, *docs_md_paths, *skill_paths]

    all_selector_hits: List[str] = []
    all_broken_links: List[str] = []
    for doc in all_checked_docs:
        s_hits, b_links = scan_markdown_doc_selectors_and_links(
            doc,
            doc.read_text(encoding="utf-8"),
            REPO_ROOT,
            check_selectors=(doc in selector_check_docs),
        )
        all_selector_hits.extend(s_hits)
        all_broken_links.extend(b_links)

    assert all_selector_hits == [], (
        "DOM element-ID or [data-*] selector inventories found in architecture/skill docs "
        "(move UI selector checks into `tests/` instead):\n  " + "\n  ".join(all_selector_hits)
    )
    assert all_broken_links == [], (
        "Broken Markdown links detected across architecture, roadmap, or skill docs:\n  "
        + "\n  ".join(all_broken_links)
    )

    # Positive self-check verifying the scanner catches DOM IDs, [data-*] selectors, and dead links
    # while permitting URL tab hashes (`#portfolios`, `#projections`) and normal Markdown links.
    synthetic_md = "\n".join(
        [
            "Valid tab hashes `#portfolios` and `#projections` and [Design](DESIGN.md).",
            "Valid [data-driven note](https://ebenezermoney.com) link.",
            "Forbidden `#btn-add-register-entry` and `[data-portfolio-range]` and `button[data-bound=\"x\"]`.",
            "Broken [missing](docs/DOES_NOT_EXIST_XYZ.md) and [bad file](file://ebenezer/nope_xyz.py).",
        ]
    )
    syn_s_hits, syn_b_links = scan_markdown_doc_selectors_and_links(
        design_path, synthetic_md, REPO_ROOT, check_selectors=True
    )
    assert len(syn_s_hits) == 3, f"Expected 3 synthetic selector hits, got: {syn_s_hits}"
    assert len(syn_b_links) == 2, f"Expected 2 synthetic broken links, got: {syn_b_links}"


def test_user_timezone_and_clock_boundary_ast_contract() -> None:
    """
    User Timezone & NYSE Clock Boundary AST/structural gate:
      1. Zero `ALTER TABLE` runtime migration statements anywhere in `ebenezer/**/*.py`.
      2. `validate_user_timezone`, `user_today`, and `user_today_iso` are defined strictly once
         in `ebenezer/finance/date_utils.py`.
      3. `eastern_today` is called strictly inside the approved NYSE
         market-context allowlist (`date_utils.py`, `market_data.py`, `intraday_session.py`,
         `historical_data.py`, `profile_and_quotes.py:get_market_strip_quotes`,
         `moneydance_import.py`, `quicken_import.py`,
         `snapshot_sync.py:_dashboard_session_temporal_key`).
      4. Zero `.astimezone()` calls without an explicit timezone argument across `ebenezer/**/*.py`.
    """
    owner_rel = "ebenezer/finance/date_utils.py"
    approved_eastern_files = {
        "ebenezer/finance/date_utils.py",
        "ebenezer/market_data.py",
        "ebenezer/intraday_session.py",
        "ebenezer/finance/historical_data.py",
        "ebenezer/moneydance_import.py",
        "ebenezer/quicken_import.py",
    }
    approved_eastern_functions = {
        "ebenezer/db/profile_and_quotes.py": {"get_market_strip_quotes"},
        "ebenezer/snapshot_sync.py": {"_dashboard_session_temporal_key"},
    }

    alter_table_hits: List[str] = []
    canonical_defs: Dict[str, List[str]] = {
        "validate_user_timezone": [],
        "user_today": [],
        "user_today_iso": [],
    }
    unauthorized_eastern_calls: List[str] = []
    bare_astimezone_calls: List[str] = []

    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(py_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.search(r"\bALTER\s+TABLE\b", node.value, flags=re.IGNORECASE):
                    alter_table_hits.append(f"{rel}:{node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in canonical_defs:
                    canonical_defs[node.name].append(f"{rel}:{node.lineno}")

        def _walk_calls(scope_node: ast.AST, enclosing_fn: str) -> None:
            for child in ast.iter_child_nodes(scope_node):
                next_fn = (
                    child.name
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else enclosing_fn
                )
                if isinstance(child, ast.Call):
                    called_name = ""
                    if isinstance(child.func, ast.Name):
                        called_name = child.func.id
                    elif isinstance(child.func, ast.Attribute):
                        called_name = child.func.attr
                        if (
                            child.func.attr == "astimezone"
                            and not child.args
                            and not child.keywords
                        ):
                            bare_astimezone_calls.append(f"{rel}:{child.lineno}")
                    if called_name == "eastern_today":
                        allowed_fns = approved_eastern_functions.get(rel)
                        if rel not in approved_eastern_files and (
                            allowed_fns is None or next_fn not in allowed_fns
                        ):
                            unauthorized_eastern_calls.append(
                                f"{rel}:{child.lineno} (in `{next_fn or '<module>'}`)"
                            )
                _walk_calls(child, next_fn)

        _walk_calls(tree, "")

    assert alter_table_hits == [], (
        "Clean 0.10.0 schema baseline forbids runtime `ALTER TABLE` shims in `ebenezer/`:\n  "
        + "\n  ".join(alter_table_hits)
    )
    for fn_name, locs in canonical_defs.items():
        assert len(locs) == 1 and locs[0].startswith(f"{owner_rel}:"), (
            f"Expected `{fn_name}` defined strictly once in `{owner_rel}`, found: {locs}"
        )
    assert unauthorized_eastern_calls == [], (
        "`eastern_today` leaked outside the approved NYSE market-context allowlist "
        "(use `user_today` / `user_today_iso` for user-facing calendar dates):\n  "
        + "\n  ".join(unauthorized_eastern_calls)
    )
    assert bare_astimezone_calls == [], (
        "Host-OS-dependent no-arg `.astimezone()` calls are forbidden; pass an explicit `ZoneInfo` or `timezone.utc`:\n  "
        + "\n  ".join(bare_astimezone_calls)
    )


def test_corporate_action_lag_guard_ast_contract() -> None:
    """
    Ex-Dividend & Corporate-Action Adjustment Lag Guard AST & Structural Gate:
      1. `classify_corporate_action_fund_eligibility`, `detect_suspect_corporate_actions`, and
         `list_due_corporate_action_repoll_tickers` are defined strictly once in
         `ebenezer/finance/corporate_action_guard.py`, and `resolve_investing_category_block`
         + `resolve_tightest_stop_distance` are defined strictly once in
         `ebenezer/finance/strategy_config.py` and shared across `portfolio_engine.py` and
         `corporate_action_guard.py`.
      2. `corporate_action_guard.py` imports strictly stdlib + `ebenezer.config`,
         `ebenezer.db.connection`, `ebenezer.finance.date_utils`,
         `ebenezer.finance.strategy_config`, and `ebenezer.ticker_metadata` (`0` cycles).
      3. Both `ebenezer/scheduler.py` (`evaluate_and_run_due_polls`) and
         `ebenezer/market_data.py` (`refresh_all_market_data` targeted `only_tickers` path)
         gate live requests on `yahoo_live_requests_allowed()` and `is_offline_market_mode()`.
      4. Twin-path attachment: `detect_suspect_corporate_actions` is invoked in both
         `ebenezer/finance/portfolio_engine.py` and `ebenezer/finance/portfolio_comparison.py`.
      5. `app:button[data-corporate-action-popover]` is registered in `REGISTERED_APP_CONTROLS`,
         with zero raw `#hex` literals in `ebenezer/static/js/portfolios/*.js`.
    """
    from tests._gui_dom_harness import REGISTERED_APP_CONTROLS

    guard_rel = "ebenezer/finance/corporate_action_guard.py"
    strat_rel = "ebenezer/finance/strategy_config.py"
    guard_path = REPO_ROOT / guard_rel
    assert guard_path.is_file(), f"Missing {guard_rel}"

    _, guard_tree = get_cached_python_ast_and_source(guard_path)
    allowed_guard_imports = {
        "ebenezer.config",
        "ebenezer.db.connection",
        "ebenezer.finance.date_utils",
        "ebenezer.finance.strategy_config",
        "ebenezer.ticker_metadata",
    }
    disallowed_guard_imports: List[str] = []
    for node in ast.walk(guard_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ebenezer") and alias.name not in allowed_guard_imports:
                    disallowed_guard_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("ebenezer") and node.module not in allowed_guard_imports:
                disallowed_guard_imports.append(node.module)
    assert disallowed_guard_imports == [], (
        f"{guard_rel} imported disallowed internal modules: {disallowed_guard_imports}"
    )

    single_owner_targets: Dict[str, tuple[str, List[str]]] = {
        "classify_corporate_action_fund_eligibility": (guard_rel, []),
        "detect_suspect_corporate_actions": (guard_rel, []),
        "list_due_corporate_action_repoll_tickers": (guard_rel, []),
        "resolve_investing_category_block": (strat_rel, []),
        "resolve_tightest_stop_distance": (strat_rel, []),
    }
    detector_callers: Set[str] = set()
    category_block_callers: Set[str] = set()

    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(py_path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in single_owner_targets:
                    single_owner_targets[node.name][1].append(rel)
            elif isinstance(node, ast.Call):
                cname = _called_name(node)
                if cname == "detect_suspect_corporate_actions":
                    detector_callers.add(rel)
                elif cname == "resolve_investing_category_block":
                    category_block_callers.add(rel)

    for fn_name, (expected_owner, locs) in single_owner_targets.items():
        assert locs == [expected_owner], (
            f"Expected `{fn_name}` defined strictly once in `{expected_owner}`, found: {locs}"
        )

    assert {
        "ebenezer/finance/portfolio_engine.py",
        "ebenezer/finance/portfolio_comparison.py",
        "ebenezer/finance/corporate_action_guard.py",
    }.issubset(detector_callers), (
        f"Missing twin-path `detect_suspect_corporate_actions` callers: {detector_callers}"
    )
    assert {
        "ebenezer/finance/portfolio_engine.py",
        "ebenezer/finance/strategy_config.py",
    }.issubset(category_block_callers), (
        f"Missing shared `resolve_investing_category_block` callers: {category_block_callers}"
    )

    _, sched_tree = get_cached_python_ast_and_source(REPO_ROOT / "ebenezer/scheduler.py")
    eval_polls_fn = next(
        (
            n
            for n in sched_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "evaluate_and_run_due_polls"
        ),
        None,
    )
    assert eval_polls_fn is not None
    eval_calls = {_called_name(n) for n in ast.walk(eval_polls_fn) if isinstance(n, ast.Call)}
    assert {
        "list_due_corporate_action_repoll_tickers",
        "refresh_all_market_data",
        "yahoo_live_requests_allowed",
        "is_offline_market_mode",
    }.issubset(eval_calls)

    _, md_tree = get_cached_python_ast_and_source(REPO_ROOT / "ebenezer/market_data.py")
    refresh_fn = next(
        (
            n
            for n in md_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "refresh_all_market_data"
        ),
        None,
    )
    assert refresh_fn is not None
    kwonly_names = {arg.arg for arg in refresh_fn.args.kwonlyargs}
    assert "only_tickers" in kwonly_names
    refresh_calls = {_called_name(n) for n in ast.walk(refresh_fn) if isinstance(n, ast.Call)}
    assert "yahoo_live_requests_allowed" in refresh_calls
    assert "_is_offline_market_mode" in refresh_calls or "is_offline_market_mode" in refresh_calls

    assert "app:button[data-corporate-action-popover]" in REGISTERED_APP_CONTROLS

    hex_re = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    for js_path in sorted((REPO_ROOT / "ebenezer/static/js/portfolios").glob("*.js")):
        rel_js = js_path.relative_to(REPO_ROOT).as_posix()
        hits = hex_re.findall(js_path.read_text(encoding="utf-8"))
        assert hits == [], f"Raw hex color literal(s) found in {rel_js}: {hits}"


def test_bundle_package_dir_single_owner_and_logging_leaf_dag() -> None:
    """
    Bundle vs. User-Data Path Separation, Windowless Logging & Global Error Safety AST Gate:
      1. `get_bundle_package_dir` is defined strictly once across `ebenezer/`, in `ebenezer/config.py`.
      2. Zero `__file__` AST references or `_MEIPASS` lookups exist anywhere in `ebenezer/**/*.py`
         outside `get_bundle_package_dir` in `ebenezer/config.py`.
      3. All 9 read-only bundled asset readers (`ebenezer/config.py`, `ebenezer/main.py`,
         `ebenezer/guides_loader.py`, `ebenezer/legal_pages.py`,
         `ebenezer/api_exports_and_imports.py`, `ebenezer/datafile_manager.py`,
         `ebenezer/market_data.py`, `ebenezer/ticker_metadata.py`, and
         `ebenezer/finance/historical_data.py`) invoke `get_bundle_package_dir()`, and the 8
         modules outside `ebenezer/config.py` import it directly from `ebenezer.config`.
      4. Zero `.gz` stock/ETF price files exist under `ebenezer/data/`.
      5. `ebenezer/logging_setup.py` stays leaf-tier (importing only stdlib, `ebenezer.config`,
         and `ebenezer.secrets_store`), and `scrub_url_credentials` is defined strictly once
         across `ebenezer/` (in `ebenezer/secrets_store.py`).
    """
    owner_rel = "ebenezer/config.py"
    required_bundle_readers = {
        "ebenezer/config.py",
        "ebenezer/main.py",
        "ebenezer/guides_loader.py",
        "ebenezer/legal_pages.py",
        "ebenezer/api_exports_and_imports.py",
        "ebenezer/datafile_manager.py",
        "ebenezer/market_data.py",
        "ebenezer/ticker_metadata.py",
        "ebenezer/finance/historical_data.py",
        "ebenezer/mcp/resources_and_prompts.py",
    }

    bundle_fn_defs: List[str] = []
    scrub_fn_defs: List[str] = []
    bundle_callers: Set[str] = set()
    bundle_importers: Set[str] = set()
    stray_dunder_file_refs: List[str] = []
    stray_meipass_refs: List[str] = []

    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(py_path)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == "get_bundle_package_dir":
                    bundle_fn_defs.append(rel)
                elif node.name == "scrub_url_credentials":
                    scrub_fn_defs.append(rel)
            elif isinstance(node, ast.ImportFrom) and node.module == "ebenezer.config":
                if any(alias.name == "get_bundle_package_dir" for alias in node.names):
                    bundle_importers.add(rel)
            elif isinstance(node, ast.Call) and _called_name(node) == "get_bundle_package_dir":
                bundle_callers.add(rel)

        def _walk_scope(scope_node: ast.AST, enclosing_fn: str) -> None:
            for child in ast.iter_child_nodes(scope_node):
                next_fn = (
                    child.name
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else enclosing_fn
                )
                in_allowed_owner = rel == owner_rel and next_fn == "get_bundle_package_dir"
                if isinstance(child, ast.Name) and child.id == "__file__" and not in_allowed_owner:
                    stray_dunder_file_refs.append(f"{rel}:{child.lineno} (in `{next_fn or '<module>'}`)")
                elif (
                    isinstance(child, ast.Attribute)
                    and child.attr == "_MEIPASS"
                    and not in_allowed_owner
                ):
                    stray_meipass_refs.append(f"{rel}:{child.lineno} (in `{next_fn or '<module>'}`)")
                elif (
                    isinstance(child, ast.Constant)
                    and child.value == "_MEIPASS"
                    and not in_allowed_owner
                ):
                    stray_meipass_refs.append(f"{rel}:{child.lineno} (in `{next_fn or '<module>'}`)")
                _walk_scope(child, next_fn)

        _walk_scope(tree, "")

    assert bundle_fn_defs == [owner_rel], (
        f"Expected `get_bundle_package_dir` defined strictly once in {owner_rel}, found: {bundle_fn_defs}"
    )
    assert scrub_fn_defs == ["ebenezer/secrets_store.py"], (
        f"Expected `scrub_url_credentials` defined strictly once in ebenezer/secrets_store.py, found: {scrub_fn_defs}"
    )
    assert stray_dunder_file_refs == [], (
        "Direct `__file__` path resolution found in `ebenezer/` outside `get_bundle_package_dir()`:\n  "
        + "\n  ".join(stray_dunder_file_refs)
    )
    assert stray_meipass_refs == [], (
        "Second `_MEIPASS` lookup found outside `get_bundle_package_dir()`:\n  "
        + "\n  ".join(stray_meipass_refs)
    )
    assert bundle_callers == required_bundle_readers, (
        f"Expected exactly the 10 read-only bundled asset readers to call `get_bundle_package_dir()`, "
        f"missing={sorted(required_bundle_readers - bundle_callers)}, "
        f"unexpected={sorted(bundle_callers - required_bundle_readers)}"
    )
    expected_importers = required_bundle_readers - {owner_rel}
    assert expected_importers.issubset(bundle_importers), (
        f"Readers missing `from ebenezer.config import get_bundle_package_dir`: "
        f"{sorted(expected_importers - bundle_importers)}"
    )

    gz_files = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in sorted((REPO_ROOT / "ebenezer" / "data").rglob("*.gz"))
    ]
    assert gz_files == [], f"Zero `.gz` stock/ETF price files may ship in ebenezer/data/: {gz_files}"

    log_rel = "ebenezer/logging_setup.py"
    _, log_tree = get_cached_python_ast_and_source(REPO_ROOT / log_rel)
    allowed_log_wc_imports = {"ebenezer.config", "ebenezer.secrets_store"}
    disallowed_log_imports: List[str] = []
    for node in ast.walk(log_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ebenezer") and alias.name not in allowed_log_wc_imports:
                    disallowed_log_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("ebenezer") and node.module not in allowed_log_wc_imports:
                disallowed_log_imports.append(node.module)
    assert disallowed_log_imports == [], (
        f"{log_rel} must stay leaf-tier ({sorted(allowed_log_wc_imports)}), found: {disallowed_log_imports}"
    )


def test_desktop_launcher_single_owner_and_dag_contract() -> None:
    """
    Native Desktop Launcher, Single-Instance Lock & Free-Port Fallback AST Gate:
      1. `SingleInstanceLock`, `bind_listener_socket`, `probe_ebenezer_revision`,
         `write_runtime_instance_file`, and `run_desktop` are defined strictly once across
         `ebenezer/` (in `ebenezer/desktop.py`).
      2. `trust_proxy_headers_enabled` is defined strictly once in `ebenezer/main.py`
         with zero legacy `_trust_proxy_headers_enabled` private definition.
      3. `ebenezer/__main__.py` delegates solely to `ebenezer.desktop.main`.
      4. `ebenezer/desktop.py` reuses `build_uvicorn_log_config`, `configure_diagnostic_logging`,
         `ensure_private_directory`, `atomic_write_private_text`, `harden_private_file_permissions`,
         `trust_proxy_headers_enabled`, and `utc_now_iso` with zero duplicate permission/env helpers.
    """
    desktop_rel = "ebenezer/desktop.py"
    main_entry_rel = "ebenezer/__main__.py"
    owned_symbols: Dict[str, List[str]] = {
        "SingleInstanceLock": [],
        "bind_listener_socket": [],
        "probe_ebenezer_revision": [],
        "write_runtime_instance_file": [],
        "run_desktop": [],
    }
    proxy_fn_defs: List[str] = []
    legacy_private_proxy_defs: List[str] = []

    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(py_path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in owned_symbols:
                    owned_symbols[node.name].append(rel)
                elif node.name == "trust_proxy_headers_enabled":
                    proxy_fn_defs.append(rel)
                elif node.name == "_trust_proxy_headers_enabled":
                    legacy_private_proxy_defs.append(rel)

    for sym, defs in owned_symbols.items():
        assert defs == [desktop_rel], f"Expected `{sym}` defined strictly once in {desktop_rel}, found: {defs}"
    assert proxy_fn_defs == ["ebenezer/main.py"], (
        f"Expected `trust_proxy_headers_enabled` defined strictly once in ebenezer/main.py, found: {proxy_fn_defs}"
    )
    assert legacy_private_proxy_defs == [], (
        f"Obsolete `_trust_proxy_headers_enabled` private helper must be removed, found: {legacy_private_proxy_defs}"
    )

    _, entry_tree = get_cached_python_ast_and_source(REPO_ROOT / main_entry_rel)
    entry_imports = [
        (node.module, [a.name for a in node.names])
        for node in ast.walk(entry_tree)
        if isinstance(node, ast.ImportFrom)
    ]
    assert entry_imports == [("ebenezer.desktop", ["main"])], (
        f"{main_entry_rel} must delegate solely via `from ebenezer.desktop import main`, found: {entry_imports}"
    )
    entry_defs = [
        node.name
        for node in ast.walk(entry_tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    assert entry_defs == [], f"{main_entry_rel} must not define duplicate functions/classes: {entry_defs}"

    _, desktop_tree = get_cached_python_ast_and_source(REPO_ROOT / desktop_rel)
    desktop_calls = {_called_name(n) for n in ast.walk(desktop_tree) if isinstance(n, ast.Call)}
    required_reused_helpers = {
        "build_uvicorn_log_config",
        "configure_diagnostic_logging",
        "ensure_private_directory",
        "atomic_write_private_text",
        "harden_private_file_permissions",
        "trust_proxy_headers_enabled",
        "utc_now_iso",
    }
    missing_reused = sorted(required_reused_helpers - desktop_calls)
    assert missing_reused == [], (
        f"{desktop_rel} must reuse canonical single-owner helpers, missing calls: {missing_reused}"
    )
    desktop_local_defs = {
        node.name
        for node in ast.walk(desktop_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert (desktop_local_defs & required_reused_helpers) == set(), (
        f"{desktop_rel} must import rather than redefine canonical helpers: {desktop_local_defs & required_reused_helpers}"
    )


def test_network_access_passcode_and_strict_csp_ast_contract() -> None:
    """
    Opt-In Tailscale / LAN Binding, Non-Loopback Access Passcode & Strict CSP Hardening AST Gate:
      1. `NonLoopbackAuthMiddleware`, `SlidingWindowRateLimiter`, `resolve_desktop_bind_host`,
         `detect_local_network_addresses`, `verify_access_passcode`, `issue_session_cookie_token`,
         `verify_session_cookie_token`, and `render_passcode_unlock_html` are defined strictly once
         in `ebenezer/network_access.py`.
      2. `get_network_access_credentials_record`, `regenerate_network_access_passcode`, and
         `generate_formatted_access_passcode` are defined strictly once in `ebenezer/secrets_store.py`.
      3. `STRICT_CONTENT_SECURITY_POLICY` matches the locked CSP header and is wired in `ebenezer/main.py`.
      4. `ebenezer/templates/index.html` and `render_passcode_unlock_html()` contain zero inline
         executable `<script>` blocks (strictly `type="application/json"` data islands or `<script src="...">`).
    """
    from ebenezer.network_access import (
        STRICT_CONTENT_SECURITY_POLICY,
        render_passcode_unlock_html,
    )

    assert STRICT_CONTENT_SECURITY_POLICY == (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "font-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )

    net_rel = "ebenezer/network_access.py"
    sec_rel = "ebenezer/secrets_store.py"
    net_owned = {
        "NonLoopbackAuthMiddleware": [],
        "SlidingWindowRateLimiter": [],
        "resolve_desktop_bind_host": [],
        "detect_local_network_addresses": [],
        "verify_access_passcode": [],
        "issue_session_cookie_token": [],
        "verify_session_cookie_token": [],
        "render_passcode_unlock_html": [],
    }
    sec_owned = {
        "get_network_access_credentials_record": [],
        "regenerate_network_access_passcode": [],
        "set_custom_network_access_passcode": [],
        "generate_formatted_access_passcode": [],
    }

    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(py_path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in net_owned:
                    net_owned[node.name].append(rel)
                elif node.name in sec_owned:
                    sec_owned[node.name].append(rel)

    for sym, defs in net_owned.items():
        assert defs == [net_rel], f"Expected `{sym}` defined strictly once in {net_rel}, found: {defs}"
    for sym, defs in sec_owned.items():
        assert defs == [sec_rel], f"Expected `{sym}` defined strictly once in {sec_rel}, found: {defs}"

    script_tag_re = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
    for label, html_text in (
        ("ebenezer/templates/index.html", (REPO_ROOT / "ebenezer" / "templates" / "index.html").read_text(encoding="utf-8")),
        ("render_passcode_unlock_html()", render_passcode_unlock_html()),
    ):
        matches = list(script_tag_re.finditer(html_text))
        assert matches, f"Expected script tags in {label}"
        for match in matches:
            attrs = match.group(1)
            body = match.group(2).strip()
            has_src = bool(re.search(r'\bsrc\s*=\s*["\']/static/', attrs))
            is_json_data = bool(re.search(r'\btype\s*=\s*["\']application/(?:ld\+)?json["\']', attrs))
            assert (has_src and body == "") or is_json_data, (
                f"Forbidden inline executable <script> in {label}: <script{attrs}>{body[:80]}</script>"
            )


def test_tax_vintage_and_yahoo_status_ast_contract() -> None:
    """
    Tax-Year Vintage Indicator & Single-Owner `STATUTORY_TAX_MODEL_YEAR` AST Gate:
      1. `STATUTORY_TAX_MODEL_YEAR` is defined strictly once across `ebenezer/`, in `ebenezer/config.py`.
    """
    from ebenezer.config import STATUTORY_TAX_MODEL_YEAR

    assert isinstance(STATUTORY_TAX_MODEL_YEAR, int) and not isinstance(STATUTORY_TAX_MODEL_YEAR, bool)
    assert STATUTORY_TAX_MODEL_YEAR >= 2026

    tax_yr_assigns: List[str] = []
    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(py_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "STATUTORY_TAX_MODEL_YEAR":
                        tax_yr_assigns.append(rel)
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.target.id == "STATUTORY_TAX_MODEL_YEAR":
                    tax_yr_assigns.append(rel)

    assert tax_yr_assigns == ["ebenezer/config.py"], (
        f"Expected `STATUTORY_TAX_MODEL_YEAR` defined strictly once in ebenezer/config.py, found: {tax_yr_assigns}"
    )


def test_backup_schema_migrators_single_owner_and_twin_path_contract() -> None:
    """
    Sequential `ebenezer_backup_v1` Forward Schema Migrators & Golden Compatibility AST Gate:
      1. `BACKUP_SCHEMA_VERSION`, `CURRENT_BACKUP_SCHEMA_REVISION`, `BACKUP_SCHEMA_MIGRATORS`,
         and `migrate_backup_dict` are defined strictly once across `ebenezer/`, in
         `ebenezer/db/backup_validators.py`.
      2. Zero `rev 0` pre-`0.10.0` backup migrators exist.
      3. Twin-path consolidation: both `ebenezer/db/backup_io.py` and
         `ebenezer/moneydance_import.py` (`preview_backup_import_dict`) invoke `migrate_backup_dict()`.
      4. `tests/fixtures/backups/v0100_clean_household.json` exists with zero pre-`0.10.0`
         legacy backup fixtures alongside it.
    """
    from ebenezer.db.backup_validators import (
        BACKUP_SCHEMA_MIGRATORS,
        BACKUP_SCHEMA_VERSION,
        CURRENT_BACKUP_SCHEMA_REVISION,
    )

    assert BACKUP_SCHEMA_VERSION == "ebenezer_backup_v1"
    assert isinstance(CURRENT_BACKUP_SCHEMA_REVISION, int) and not isinstance(
        CURRENT_BACKUP_SCHEMA_REVISION, bool
    )
    assert CURRENT_BACKUP_SCHEMA_REVISION >= 1
    for step_idx, entry in enumerate(BACKUP_SCHEMA_MIGRATORS, start=1):
        assert len(entry) == 3
        from_rev, to_rev, fn = entry
        assert from_rev == step_idx and to_rev == step_idx + 1 and callable(fn)
    assert len(BACKUP_SCHEMA_MIGRATORS) == CURRENT_BACKUP_SCHEMA_REVISION - 1

    owner_rel = "ebenezer/db/backup_validators.py"
    owned_consts: Dict[str, List[str]] = {
        "BACKUP_SCHEMA_VERSION": [],
        "CURRENT_BACKUP_SCHEMA_REVISION": [],
        "BACKUP_SCHEMA_MIGRATORS": [],
    }
    migrate_defs: List[str] = []
    migrate_callers: Set[str] = set()

    for py_path in sorted((REPO_ROOT / "ebenezer").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        _, tree = get_cached_python_ast_and_source(py_path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == "migrate_backup_dict":
                    migrate_defs.append(rel)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in owned_consts:
                        owned_consts[tgt.id].append(rel)
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.target.id in owned_consts:
                    owned_consts[node.target.id].append(rel)
            elif isinstance(node, ast.Call) and _called_name(node) == "migrate_backup_dict":
                migrate_callers.add(rel)

    assert migrate_defs == [owner_rel], (
        f"Expected `migrate_backup_dict` defined strictly once in {owner_rel}, found: {migrate_defs}"
    )
    for const_name, locs in owned_consts.items():
        assert locs == [owner_rel], (
            f"Expected `{const_name}` defined strictly once in {owner_rel}, found: {locs}"
        )
    assert {
        "ebenezer/db/backup_io.py",
        "ebenezer/moneydance_import.py",
    }.issubset(migrate_callers), (
        f"Both backup import and preview paths must call `migrate_backup_dict`: {migrate_callers}"
    )

    backups_dir = REPO_ROOT / "tests" / "fixtures" / "backups"
    assert [p.name for p in sorted(backups_dir.glob("*.json"))] == ["v0100_clean_household.json"]


def test_shared_python_ast_cache_memoization_and_mtime_invalidation(tmp_path: Path) -> None:
    sample_py = tmp_path / "sample_ast_target.py"
    sample_py.write_text("ALPHA = 1\n", encoding="utf-8")

    src1, tree1 = get_cached_python_ast_and_source(sample_py)
    src2, tree2 = get_cached_python_ast_and_source(sample_py)
    assert src1 == "ALPHA = 1\n"
    assert src2 == src1
    assert tree1 is tree2

    # Updating contents/size invalidates the cached AST automatically
    sample_py.write_text("ALPHA = 200\nBETA = 300\n", encoding="utf-8")
    src3, tree3 = get_cached_python_ast_and_source(sample_py)
    assert src3 == "ALPHA = 200\nBETA = 300\n"
    assert tree3 is not tree1

    clear_python_ast_cache()
    _, tree4 = get_cached_python_ast_and_source(sample_py)
    assert tree4 is not tree3


def test_single_sqlite_category_attribution_and_zero_duplicate_tagging_gate() -> None:
    """
    Milestone 2b Single SQLite Attribution & Zero Duplicate Tagging AST Gate:
      1. Zero removed parallel hardcoded Python category classifier sets exist in `ebenezer/` or `scripts/`.
      2. Zero removed parallel hardcoded JS category classifier sets/helpers exist in `ebenezer/static/js/`.
      3. `CANONICAL_SEED_CATEGORIES` in `ebenezer/config.py` has unique keys, valid `flow_group` and
         `tax_group` values, and zero overlap with boundary-only `LEGACY_IMPORT_CATEGORY_ALIASES`.
      4. `LEGACY_IMPORT_CATEGORY_ALIASES` is imported strictly at external import/backup/DDL upgrade
         boundaries and never inside `cashflow_telemetry.py` or `ebenezer/reports/builtin/*.py`.
    """
    from ebenezer.config import (
        CANONICAL_SEED_CATEGORIES,
        CANONICAL_SEED_CATEGORY_MAP,
        LEGACY_IMPORT_CATEGORY_ALIASES,
        VALID_CATEGORY_FLOW_GROUPS,
        VALID_CATEGORY_TAX_GROUPS,
    )

    seen_seed_keys: Set[str] = set()
    for ck, disp, fg, tg, is_sys in CANONICAL_SEED_CATEGORIES:
        assert ck and ck == ck.strip().lower()
        assert ck not in seen_seed_keys, f"Duplicate seed category_key: {ck}"
        seen_seed_keys.add(ck)
        assert disp.strip(), f"Empty display_name on seed category: {ck}"
        assert fg in VALID_CATEGORY_FLOW_GROUPS, f"Invalid flow_group {fg!r} on {ck}"
        assert tg in VALID_CATEGORY_TAX_GROUPS, f"Invalid tax_group {tg!r} on {ck}"
        assert isinstance(is_sys, bool)

    overlap = set(CANONICAL_SEED_CATEGORY_MAP).intersection(LEGACY_IMPORT_CATEGORY_ALIASES)
    assert overlap == set(), f"Seed categories overlap legacy alias keys: {sorted(overlap)}"
    for alias_k, target_k in LEGACY_IMPORT_CATEGORY_ALIASES.items():
        assert target_k in CANONICAL_SEED_CATEGORY_MAP, (
            f"Legacy alias {alias_k!r} maps to non-canonical target {target_k!r}"
        )

    banned_py_symbols = {
        "EARNED_INCOME_CATEGORIES",
        "NON_SPEND_CATEGORIES",
        "RETIREMENT_CONTRIBUTION_CATEGORY_KEYS",
        "EXTERNAL_RETIREMENT_CONTRIBUTION_CATEGORIES",
        "SCHEDULE_A_PROPERTY_TAX_CATEGORIES",
        "SCHEDULE_A_CHARITABLE_CATEGORIES",
        "SCHEDULE_A_MEDICAL_CATEGORIES",
        "YIELD_INFLOW_CATEGORIES",
        "SS_PENSION_CATEGORIES",
        "ONE_OFF_INFLOW_CATEGORIES",
        "ESSENTIAL_CATEGORIES",
        "DISCRETIONARY_CATEGORIES",
        "DEFAULT_CATEGORY_SPEND_TIERS",
    }
    allowed_alias_importers = {
        "ebenezer/config.py",
        "ebenezer/canonical_import.py",
        "ebenezer/moneydance_import.py",
        "ebenezer/quicken_import.py",
        "ebenezer/db/connection.py",
        "ebenezer/db/categories_and_payees.py",
        "ebenezer/db/backup_validators.py",
        "ebenezer/db/backup_io.py",
    }

    py_violations: List[str] = []
    alias_importers: Set[str] = set()
    for folder in ("ebenezer", "scripts"):
        for py_path in sorted((REPO_ROOT / folder).rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            _, tree = get_cached_python_ast_and_source(py_path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in banned_py_symbols:
                    py_violations.append(f"{rel}:{node.lineno}: banned symbol `{node.id}`")
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name in banned_py_symbols:
                            py_violations.append(
                                f"{rel}:{node.lineno}: banned import `{alias.name}`"
                            )
                        if alias.name == "LEGACY_IMPORT_CATEGORY_ALIASES":
                            alias_importers.add(rel)
                elif isinstance(node, ast.Name) and node.id == "LEGACY_IMPORT_CATEGORY_ALIASES":
                    alias_importers.add(rel)

    assert py_violations == [], (
        "Parallel hardcoded Python category sets reintroduced:\n" + "\n".join(py_violations)
    )
    unexpected_alias_users = alias_importers - allowed_alias_importers
    assert unexpected_alias_users == set(), (
        f"LEGACY_IMPORT_CATEGORY_ALIASES leaked outside import/restore boundaries: {sorted(unexpected_alias_users)}"
    )

    banned_js_re = re.compile(
        r"\b(INCOME_AND_DIST_CATEGORY_KEYS|DEFAULT_SPENDING_CATEGORY_KEYS|DEFAULT_INCOME_DIST_CATEGORY_KEYS|getCategoryClassifierSets)\b"
    )
    js_violations: List[str] = []
    for js_path in sorted((REPO_ROOT / "ebenezer" / "static" / "js").rglob("*.js")):
        if "vendor" in js_path.parts:
            continue
        rel = js_path.relative_to(REPO_ROOT).as_posix()
        txt = js_path.read_text(encoding="utf-8")
        for m in banned_js_re.finditer(txt):
            ln = txt[: m.start()].count("\n") + 1
            js_violations.append(f"{rel}:{ln}: banned JS classifier `{m.group(1)}`")

    assert js_violations == [], (
        "Parallel hardcoded JS category sets reintroduced:\n" + "\n".join(js_violations)
    )






