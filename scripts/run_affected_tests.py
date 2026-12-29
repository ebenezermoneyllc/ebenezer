#!/usr/bin/env python3
"""
Standalone AST + Git-Diff Affected-Test Selector & Parallel Runner for Ebenezer Money.
Traces forward/reverse Python AST imports and static/template/data dependencies across
`ebenezer/`, `scripts/`, and `tests/`, running `pytest-xdist` across all-but-2 CPU cores (`max(1, cores - 2)`).
"""

from __future__ import annotations

import argparse
import ast
from collections import deque
from dataclasses import dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

EBENEZER_ROOT = Path(__file__).resolve().parent.parent
_STATIC_DEMO_SCRIPT_MOD = "scripts." + "build_static" + "_demo"
_STATIC_DEMO_SCRIPT_REL = "scripts/" + "build_static" + "_demo.py"

FAST_GUI_E2E_ORACLE_TEST: str = "tests/e2e/test_e2e_scenario_gui_oracle.py"

DEFERRED_GUI_SUITE_TESTS: Set[str] = {
    "tests/test_gui_inventory_and_copy.py",
    "tests/test_gui_overview_and_guides.py",
    "tests/test_gui_accounts_and_reconcile.py",
    "tests/test_gui_profile_and_settings.py",
    "tests/test_gui_portfolios.py",
    "tests/test_gui_projections.py",
    "tests/test_gui_reports.py",
    "tests/test_gui_dialogs_and_twin_path_parity.py",
    "tests/test_guardrails_settings_ui.py",
    "tests/test_mobile_viewport_and_responsive_layout.py",
    FAST_GUI_E2E_ORACLE_TEST,
}

DEFERRED_GUI_MODULES: Set[str] = {
    "tests.test_gui_inventory_and_copy",
    "tests.test_gui_overview_and_guides",
    "tests.test_gui_accounts_and_reconcile",
    "tests.test_gui_profile_and_settings",
    "tests.test_gui_portfolios",
    "tests.test_gui_projections",
    "tests.test_gui_reports",
    "tests.test_gui_dialogs_and_twin_path_parity",
    "tests.test_guardrails_settings_ui",
    "tests.test_mobile_viewport_and_responsive_layout",
    "tests.e2e.test_e2e_scenario_gui_oracle",
}

DEFERRED_RELEASE_SUITE_TESTS: Set[str] = {
    "tests/test_antagonistic_tax_engine_convergence.py",
    "tests/test_antagonistic_tax_engine_fuzzing.py",
    "tests/test_antagonistic_decumulation.py",
}

DEFERRED_RELEASE_MODULES: Set[str] = {
    "tests.test_antagonistic_tax_engine_convergence",
    "tests.test_antagonistic_tax_engine_fuzzing",
    "tests.test_antagonistic_decumulation",
}

DEFERRED_E2E_PREFIX: str = "tests/e2e/"
DEFERRED_GUIDE_SHARD_PREFIX: str = "tests/test_guides_shard_"

SYMBOL_DIFFABLE_SPINE_PATHS: Tuple[str, ...] = (
    "ebenezer/config.py",
    "ebenezer/models.py",
)

FAST_SPINE_CONTRACT_TESTS: Tuple[str, ...] = (
    "tests/test_module_cohesion_and_dag.py",
    "tests/test_user_input_bounds.py",
    "tests/test_license_compliance.py",
    "tests/test_standalone_boundary.py",
)

PATCH_VERSION_CONTRACT_TESTS: Tuple[str, ...] = (
    "tests/test_module_cohesion_and_dag.py",
    "tests/test_standalone_boundary.py",
    "tests/test_license_compliance.py",
    "tests/test_sample_files.py",
    "tests/test_cashflow_scope_and_bootstrap_transparency.py",
    "tests/test_desktop_packaging_and_container_release.py",
    "tests/test_reports_docs_and_prompts.py",
    "tests/test_static_demo_build.py",
)

_STRICT_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")

SHARED_UI_SPINE_JS_PATHS: Set[str] = {
    "ebenezer/static/js/eb_core.js",
    "ebenezer/static/js/eb_dialogs_and_sync.js",
    "ebenezer/static/js/eb_charts_shared.js",
    "ebenezer/static/js/eb_categories.js",
    "ebenezer/static/js/eb_welcome_wizard.js",
    "ebenezer/static/js/eb_input_bounds.js",
    "ebenezer/static/js/eb_text_key.js",
    "ebenezer/static/js/eb_auth_unlock.js",
}

BACKEND_UI_SPINE_MODULES: Set[str] = {
    "ebenezer.main",
    "ebenezer.snapshot_sync",
    "ebenezer.api_exports_and_imports",
    "ebenezer.api_profile_and_rules",
    "ebenezer.api_ss_sweep",
}


def resolve_tab_scoped_gui_suites(rel_posix: str) -> Optional[Tuple[str, ...]]:
    """Maps a tab-specific frontend JS asset to its dedicated GUI suite(s), or `None` if not tab-scoped."""
    if rel_posix.startswith("ebenezer/static/js/accounts/") or rel_posix == "ebenezer/static/js/tab_accounts.js":
        return (
            "tests/test_gui_accounts_and_reconcile.py",
            "tests/test_gui_dialogs_and_twin_path_parity.py",
        )
    if rel_posix.startswith("ebenezer/static/js/portfolios/") or rel_posix == "ebenezer/static/js/tab_portfolios.js":
        return ("tests/test_gui_portfolios.py",)
    if rel_posix.startswith("ebenezer/static/js/projections/") or rel_posix == "ebenezer/static/js/tab_projections.js":
        return ("tests/test_gui_projections.py",)
    if rel_posix == "ebenezer/static/js/tab_reports.js":
        return ("tests/test_gui_reports.py",)
    if rel_posix in {
        "ebenezer/static/js/tab_overview.js",
        "ebenezer/static/js/eb_guides_legal.js",
    }:
        return ("tests/test_gui_overview_and_guides.py",)
    if rel_posix.startswith("ebenezer/static/js/settings/") or rel_posix in {
        "ebenezer/static/js/tab_settings.js",
        "ebenezer/static/js/eb_settings_network.js",
    }:
        return (
            "tests/test_gui_profile_and_settings.py",
            "tests/test_guardrails_settings_ui.py",
        )
    return None


def _is_shared_ui_spine_file(rel_posix: str) -> bool:
    if rel_posix.startswith("ebenezer/templates/") or rel_posix.startswith("ebenezer/static/css/"):
        return True
    if rel_posix.startswith("ebenezer/static/vendor/"):
        return True
    if rel_posix in SHARED_UI_SPINE_JS_PATHS:
        return True
    if (
        rel_posix.startswith("ebenezer/static/js/")
        and resolve_tab_scoped_gui_suites(rel_posix) is None
        and rel_posix
        not in {
            "ebenezer/static/js/eb_static_demo.js",
            "ebenezer/static/js/eb_static_guide_charts.js",
        }
    ):
        return True
    if rel_posix in {
        "ebenezer/viz_config.py",
        "tests/_gui_dom_harness.py",
        "tests/sample_fixtures.py",
    } or Path(rel_posix).name == "conftest.py":
        return True
    if rel_posix.startswith("ebenezer/data/samples/"):
        return True
    return False


def _is_deferred_e2e_test(rel_posix: str) -> bool:
    return rel_posix.startswith(DEFERRED_E2E_PREFIX)


def _is_release_e2e_test(rel_posix: str) -> bool:
    return rel_posix.startswith(DEFERRED_E2E_PREFIX) and rel_posix != FAST_GUI_E2E_ORACLE_TEST


def _is_deferred_guide_shard_test(rel_posix: str) -> bool:
    return rel_posix.startswith(DEFERRED_GUIDE_SHARD_PREFIX) and rel_posix.endswith(".py")


HEAVY_SINGLE_TEST_FILENAMES: Set[str] = {
    "test_antagonistic_decumulation.py",
    "test_antagonistic_tax_engine_convergence.py",
    "test_antagonistic_tax_engine_fuzzing.py",
    "test_api_and_snapshot.py",
    "test_capex_and_registers.py",
    "test_decumulation_parity_and_invariants.py",
    "test_dp_age_schedules.py",
    "test_dp_backward_optimizer.py",
    "test_dp_precision_and_caching.py",
    "test_e2e_scenario_gui_oracle.py",
    "test_gui_accounts_and_reconcile.py",
    "test_gui_dialogs_and_twin_path_parity.py",
    "test_gui_inventory_and_copy.py",
    "test_gui_overview_and_guides.py",
    "test_gui_portfolios.py",
    "test_gui_profile_and_settings.py",
    "test_gui_projections.py",
    "test_gui_reports.py",
    "test_lifecycle_and_portfolio.py",
    "test_mobile_viewport_and_responsive_layout.py",
    "test_multi_portfolio_and_backtest.py",
    "test_retirement_tax_scenarios.py",
    "test_sample_files.py",
    "test_statutory_bracket_inflation_and_deflation.py",
    "test_tax_engine_regression.py",
    "test_two_account_bridge_tracking.py",
}

EXCLUDED_SCAN_DIRS: Set[str] = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "scratch",
    "data",
    "templates",
    "dist",
    "build",
}


@dataclass
class GitChangeDetection:
    changed_files: List[str]
    unborn_head: bool = False
    not_git_repo: bool = False


@dataclass
class SelectionResult:
    repo_root: Path
    mode: str
    full_suite: bool
    full_suite_reason: Optional[str]
    changed_files: List[str]
    selected_tests: List[str]
    reasons: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class RepoDependencyGraph:
    module_to_path: Dict[str, str]
    path_to_module: Dict[str, str]
    forward_imports: Dict[str, Set[str]]
    reverse_deps: Dict[str, Set[str]]


def validate_repo_root(repo_root: Path) -> Path:
    resolved = repo_root.resolve()
    if not ((resolved / "ebenezer").is_dir() and (resolved / "tests").is_dir()):
        raise ValueError(
            f"Unsupported repository layout at {resolved}: expected 'ebenezer/' and 'tests/'."
        )
    return resolved


def path_to_module_name(rel_posix: str) -> Optional[str]:
    if not rel_posix.endswith(".py"):
        return None
    parts = list(Path(rel_posix).parts)
    if not parts:
        return None
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    if not parts:
        return None
    return ".".join(parts)


def _iter_repo_python_files(repo_root: Path) -> Iterable[Tuple[str, Path]]:
    for base in (repo_root / "ebenezer", repo_root / "scripts", repo_root / "tests"):
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDED_SCAN_DIRS]
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                abs_path = Path(dirpath) / fname
                if abs_path.is_file():
                    yield abs_path.relative_to(repo_root).as_posix(), abs_path


def list_all_repo_tests(repo_root: Path) -> List[str]:
    tests_dir = repo_root / "tests"
    results: List[str] = []
    if not tests_dir.is_dir():
        return results
    for dirpath, dirnames, filenames in os.walk(tests_dir):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDED_SCAN_DIRS]
        for fname in sorted(filenames):
            if fname.startswith("test_") and fname.endswith(".py"):
                results.append((Path(dirpath) / fname).relative_to(repo_root).as_posix())
    return sorted(results)


def extract_ast_imported_modules(
    source_text: str,
    current_module: str,
    is_package_init: bool,
    tracked_prefixes: Tuple[str, ...] = ("ebenezer", "scripts", "tests", "sample_fixtures"),
    known_modules: Optional[Set[str]] = None,
    database_facade_map: Optional[Dict[str, str]] = None,
) -> Set[str]:
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return set()

    pkg_parts = current_module.split(".") if is_package_init else current_module.split(".")[:-1]
    imported: Set[str] = set()

    def _record_dotted(dotted: str) -> None:
        if not dotted:
            return
        root_pkg = dotted.split(".", 1)[0]
        if root_pkg not in tracked_prefixes:
            return
        imported.add(dotted)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _record_dotted(alias.name)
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
                for alias in node.names:
                    if alias.name != "*":
                        _record_dotted(alias.name)
                continue
            if (
                base_mod == "ebenezer.database"
                and current_module != "ebenezer.database"
                and database_facade_map
            ):
                has_unresolved = False
                for alias in node.names:
                    if alias.name == "*":
                        has_unresolved = True
                        continue
                    target_submod = database_facade_map.get(alias.name)
                    if target_submod:
                        _record_dotted(target_submod)
                    else:
                        has_unresolved = True
                if has_unresolved:
                    _record_dotted(base_mod)
                continue
            if known_modules is not None:
                has_non_submod = False
                for alias in node.names:
                    if alias.name == "*":
                        has_non_submod = True
                        continue
                    cand = f"{base_mod}.{alias.name}"
                    if cand in known_modules:
                        _record_dotted(cand)
                    else:
                        has_non_submod = True
                if has_non_submod:
                    _record_dotted(base_mod)
            else:
                _record_dotted(base_mod)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    _record_dotted(f"{base_mod}.{alias.name}")

    imported.discard(current_module)
    return imported


def _extract_database_facade_symbol_map(repo_root: Path) -> Dict[str, str]:
    facade_path = repo_root / "ebenezer" / "database.py"
    if not facade_path.is_file():
        return {}
    try:
        tree = ast.parse(facade_path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return {}
    symbol_map: Dict[str, str] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module.startswith("ebenezer.db.") or node.module == "ebenezer.config")
        ):
            for alias in node.names:
                if alias.name != "*":
                    symbol_map[alias.asname or alias.name] = node.module
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            target_mod = symbol_map.get(node.value.id)
            if target_mod:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        symbol_map[tgt.id] = target_mod
    return symbol_map


def _collect_assign_target_names(target: ast.AST) -> Optional[List[str]]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: List[str] = []
        for elt in target.elts:
            actual = elt.value if isinstance(elt, ast.Starred) else elt
            sub = _collect_assign_target_names(actual)
            if sub is None:
                return None
            names.extend(sub)
        return names
    return None


def _collect_referenced_load_names(node: Optional[ast.AST]) -> Set[str]:
    if node is None:
        return set()
    refs: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            refs.add(sub.id)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if sub.value.isidentifier():
                refs.add(sub.value)
    return refs


def _extract_top_level_symbol_defs(
    tree: ast.Module,
) -> Optional[Tuple[Dict[str, List[str]], Dict[str, Set[str]], List[str]]]:
    defs: Dict[str, List[str]] = {}
    refs: Dict[str, Set[str]] = {}
    unstructured: List[str] = []
    type_alias_cls = getattr(ast, "TypeAlias", None)

    for idx, node in enumerate(tree.body):
        if (
            idx == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue

        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "*":
                    return None
                sym = alias.asname or alias.name.split(".", 1)[0]
                defs.setdefault(sym, []).append(f"Import:{alias.name}:{alias.asname or ''}")
                refs.setdefault(sym, set())
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    return None
                sym = alias.asname or alias.name
                defs.setdefault(sym, []).append(
                    f"ImportFrom:{node.level}:{node.module or ''}:{alias.name}:{alias.asname or ''}"
                )
                refs.setdefault(sym, set())
        elif isinstance(node, ast.Assign):
            bound: List[str] = []
            valid_targets = True
            for tgt in node.targets:
                names = _collect_assign_target_names(tgt)
                if names is None:
                    valid_targets = False
                    break
                bound.extend(names)
            if not valid_targets or not bound:
                unstructured.append(ast.dump(node, include_attributes=False))
                continue
            dumped = ast.dump(node, include_attributes=False)
            val_refs = _collect_referenced_load_names(node.value)
            for sym in bound:
                defs.setdefault(sym, []).append(dumped)
                refs.setdefault(sym, set()).update(val_refs - {sym})
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            sym = node.target.id
            defs.setdefault(sym, []).append(ast.dump(node, include_attributes=False))
            ann_refs = _collect_referenced_load_names(node.annotation) | _collect_referenced_load_names(node.value)
            refs.setdefault(sym, set()).update(ann_refs - {sym})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            sym = node.name
            defs.setdefault(sym, []).append(ast.dump(node, include_attributes=False))
            refs.setdefault(sym, set()).update(_collect_referenced_load_names(node) - {sym})
        elif type_alias_cls is not None and isinstance(node, type_alias_cls) and isinstance(node.name, ast.Name):
            sym = node.name.id
            defs.setdefault(sym, []).append(ast.dump(node, include_attributes=False))
            refs.setdefault(sym, set()).update(_collect_referenced_load_names(node.value) - {sym})
        else:
            unstructured.append(ast.dump(node, include_attributes=False))

    return defs, refs, unstructured


def compute_modified_top_level_symbols(
    repo_root: Path,
    rel_posix: str,
    base_ref: Optional[str] = None,
    *,
    mode: str = "git_diff",
) -> Optional[Set[str]]:
    """
    Compares working-tree `rel_posix` (`ebenezer/config.py` or `ebenezer/models.py`) against
    `<base_ref or HEAD>:<rel_posix>` and returns the intra-module transitive closure of modified
    top-level symbol names, or `None` when full-file dependency propagation is required.
    """
    if rel_posix not in SYMBOL_DIFFABLE_SPINE_PATHS:
        return None
    target_file = repo_root / rel_posix
    if not target_file.is_file():
        return None
    ref = base_ref or "HEAD"
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{ref}:{rel_posix}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    old_source = proc.stdout.decode("utf-8", errors="replace")
    new_source = target_file.read_text(encoding="utf-8", errors="replace")
    if mode == "explicit_files" and old_source == new_source:
        return None

    try:
        old_tree = ast.parse(old_source)
        new_tree = ast.parse(new_source)
    except SyntaxError:
        return None

    old_ext = _extract_top_level_symbol_defs(old_tree)
    new_ext = _extract_top_level_symbol_defs(new_tree)
    if old_ext is None or new_ext is None:
        return None
    old_defs, old_refs, old_unstructured = old_ext
    new_defs, new_refs, new_unstructured = new_ext
    if old_unstructured != new_unstructured:
        return None

    all_syms = set(old_defs) | set(new_defs)
    changed: Set[str] = {
        sym for sym in all_syms if old_defs.get(sym) != new_defs.get(sym)
    }
    if not changed:
        return set()

    intra_rev_deps: Dict[str, Set[str]] = {}
    for sym in all_syms:
        combined_refs = old_refs.get(sym, set()) | new_refs.get(sym, set())
        for ref_sym in combined_refs:
            if ref_sym in all_syms and ref_sym != sym:
                intra_rev_deps.setdefault(ref_sym, set()).add(sym)

    closure = set(changed)
    q: deque[str] = deque(changed)
    while q:
        cur = q.popleft()
        for dependent in intra_rev_deps.get(cur, ()):
            if dependent not in closure:
                closure.add(dependent)
                q.append(dependent)
    return closure


def _extract_literal_dunder_version(
    tree: ast.Module,
) -> Optional[Tuple[int, int, int, str]]:
    matches: List[str] = []
    for node in tree.body:
        val_node: Optional[ast.AST] = None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__version__"
        ):
            val_node = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__version__"
        ):
            val_node = node.value
        else:
            continue
        if not (isinstance(val_node, ast.Constant) and type(val_node.value) is str):
            return None
        matches.append(val_node.value)
    if len(matches) != 1:
        return None
    raw_ver = matches[0].strip()
    m = _STRICT_SEMVER_RE.fullmatch(raw_ver)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), raw_ver


def detect_patch_only_version_bump(
    repo_root: Path,
    base_ref: Optional[str] = None,
    *,
    mode: str = "git_diff",
) -> Optional[Tuple[str, str]]:
    """
    Returns `(old_version, new_version)` when `ebenezer/__init__.py` differs from
    `<base_ref or HEAD>:ebenezer/__init__.py` strictly by a `PATCH` SemVer literal
    (`(old_major, old_minor) == (new_major, new_minor)`) or docstring/comment whitespace,
    with zero other top-level symbol or import edits. Returns `None` on `MAJOR`/`MINOR`
    bumps, malformed version literals, non-`__version__` code edits, or clean `--files` runs.
    """
    rel_posix = "ebenezer/__init__.py"
    target_file = repo_root / rel_posix
    if not target_file.is_file():
        return None
    ref = base_ref or "HEAD"
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{ref}:{rel_posix}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    old_source = proc.stdout.decode("utf-8", errors="replace")
    new_source = target_file.read_text(encoding="utf-8", errors="replace")
    if mode == "explicit_files" and old_source == new_source:
        return None
    try:
        old_tree = ast.parse(old_source)
        new_tree = ast.parse(new_source)
    except SyntaxError:
        return None

    old_ext = _extract_top_level_symbol_defs(old_tree)
    new_ext = _extract_top_level_symbol_defs(new_tree)
    if old_ext is None or new_ext is None:
        return None
    old_defs, _, old_unstructured = old_ext
    new_defs, _, new_unstructured = new_ext
    if old_unstructured != new_unstructured:
        return None

    all_syms = set(old_defs) | set(new_defs)
    changed = {sym for sym in all_syms if old_defs.get(sym) != new_defs.get(sym)}
    if not changed.issubset({"__version__"}):
        return None

    old_sem = _extract_literal_dunder_version(old_tree)
    new_sem = _extract_literal_dunder_version(new_tree)
    if old_sem is None or new_sem is None:
        return None
    if (old_sem[0], old_sem[1]) != (new_sem[0], new_sem[1]):
        return None
    return old_sem[3], new_sem[3]


def _resolve_import_from_base(node: ast.ImportFrom, pkg_parts: Sequence[str]) -> str:
    if node.level == 0:
        return node.module or ""
    up = node.level - 1
    if up <= len(pkg_parts):
        prefix = list(pkg_parts[: len(pkg_parts) - up])
        if node.module:
            prefix.extend(node.module.split("."))
        return ".".join(prefix)
    return ""


def _source_consumes_spine_symbols(
    source_text: str,
    current_module: str,
    is_package_init: bool,
    spine_mod: str,
    changed_symbols: Set[str],
    db_reexports: Set[str],
) -> bool:
    if not changed_symbols:
        return False
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return spine_mod in source_text

    spine_short = spine_mod.rsplit(".", 1)[-1]
    pkg_parts = current_module.split(".") if is_package_init else current_module.split(".")[:-1]
    spine_mod_aliases: Set[str] = set()
    db_mod_aliases: Set[str] = set()
    root_pkg_aliases: Set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == spine_mod:
                    if alias.asname:
                        spine_mod_aliases.add(alias.asname)
                    else:
                        root_pkg_aliases.add("ebenezer")
                elif alias.name == "ebenezer":
                    root_pkg_aliases.add(alias.asname or "ebenezer")
                elif db_reexports and alias.name == "ebenezer.database":
                    if alias.asname:
                        db_mod_aliases.add(alias.asname)
                    else:
                        root_pkg_aliases.add("ebenezer")
        elif isinstance(node, ast.ImportFrom):
            base_mod = _resolve_import_from_base(node, pkg_parts)
            if base_mod == spine_mod:
                for alias in node.names:
                    if alias.name == "*" or alias.name in changed_symbols:
                        return True
            elif base_mod == "ebenezer":
                for alias in node.names:
                    if alias.name == "*":
                        spine_mod_aliases.add(spine_short)
                        if db_reexports:
                            db_mod_aliases.add("database")
                    elif alias.name == spine_short:
                        spine_mod_aliases.add(alias.asname or spine_short)
                    elif db_reexports and alias.name == "database":
                        db_mod_aliases.add(alias.asname or "database")
            elif db_reexports and base_mod == "ebenezer.database" and current_module != "ebenezer.database":
                for alias in node.names:
                    if alias.name == "*" or alias.name in db_reexports:
                        return True

    if not spine_mod_aliases and not db_mod_aliases and not root_pkg_aliases:
        return False

    parent_attr_by_value_id: Dict[int, ast.Attribute] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            parent_attr_by_value_id[id(node.value)] = node

    accounted_name_ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base_id = node.value.id
            if base_id in spine_mod_aliases:
                if node.attr in changed_symbols:
                    return True
                accounted_name_ids.add(id(node.value))
            if base_id in db_mod_aliases:
                if node.attr in db_reexports:
                    return True
                accounted_name_ids.add(id(node.value))
            if base_id in root_pkg_aliases:
                accounted_name_ids.add(id(node.value))
                if node.attr == spine_short:
                    outer = parent_attr_by_value_id.get(id(node))
                    if outer is None or outer.attr in changed_symbols:
                        return True
                elif db_reexports and node.attr == "database":
                    outer = parent_attr_by_value_id.get(id(node))
                    if outer is None or outer.attr in db_reexports:
                        return True

    all_tracked_aliases = spine_mod_aliases | db_mod_aliases | root_pkg_aliases
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in all_tracked_aliases
            and id(node) not in accounted_name_ids
        ):
            return True

    return False


def _find_direct_spine_symbol_consumers(
    repo_root: Path,
    spine_rel_posix: str,
    changed_symbols: Set[str],
) -> List[Tuple[str, str]]:
    """Returns `(rel_posix, module_name)` pairs for files directly consuming any symbol in `changed_symbols`."""
    if not changed_symbols:
        return []
    spine_mod = path_to_module_name(spine_rel_posix)
    if not spine_mod:
        return []
    facade_map = _extract_database_facade_symbol_map(repo_root) if spine_mod == "ebenezer.config" else {}
    db_reexports = {
        sym for sym, target in facade_map.items() if target == spine_mod and sym in changed_symbols
    }
    consumers: List[Tuple[str, str]] = []
    for cand_rel, cand_abs in _iter_repo_python_files(repo_root):
        if cand_rel == spine_rel_posix or cand_rel == "ebenezer/database.py":
            continue
        cand_mod = path_to_module_name(cand_rel)
        if not cand_mod:
            continue
        source_text = cand_abs.read_text(encoding="utf-8", errors="replace")
        if _source_consumes_spine_symbols(
            source_text,
            cand_mod,
            cand_abs.name == "__init__.py",
            spine_mod,
            changed_symbols,
            db_reexports,
        ):
            consumers.append((cand_rel, cand_mod))
    if db_reexports and (repo_root / "ebenezer" / "database.py").is_file():
        # Any caller using bare `import ebenezer.database` without specific `from ... import` is covered above;
        # avoid seeding the whole `ebenezer.database` facade unless imported directly.
        pass
    return consumers


def build_reverse_dependency_graph(repo_root: Path) -> RepoDependencyGraph:
    module_to_path: Dict[str, str] = {}
    path_to_module: Dict[str, str] = {}
    forward_imports: Dict[str, Set[str]] = {}
    reverse_deps: Dict[str, Set[str]] = {}
    entries: List[Tuple[str, Path]] = []

    for rel_posix, abs_path in _iter_repo_python_files(repo_root):
        mod = path_to_module_name(rel_posix)
        if not mod:
            continue
        module_to_path[mod] = rel_posix
        path_to_module[rel_posix] = mod
        entries.append((mod, abs_path))

    known_modules = set(module_to_path.keys())
    database_facade_map = _extract_database_facade_symbol_map(repo_root)

    for mod, abs_path in entries:
        text = abs_path.read_text(encoding="utf-8", errors="replace")
        imps = extract_ast_imported_modules(
            text,
            mod,
            abs_path.name == "__init__.py",
            known_modules=known_modules,
            database_facade_map=database_facade_map,
        )
        forward_imports[mod] = imps
        for target in imps:
            reverse_deps.setdefault(target, set()).add(mod)

    return RepoDependencyGraph(
        module_to_path=module_to_path,
        path_to_module=path_to_module,
        forward_imports=forward_imports,
        reverse_deps=reverse_deps,
    )


def _run_git_null_lines(repo_root: Path, args: Sequence[str]) -> Tuple[int, List[str], str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return proc.returncode, [], proc.stderr.decode("utf-8", errors="replace").strip()
    raw = proc.stdout.decode("utf-8", errors="replace")
    items = [entry.replace("\\", "/") for entry in raw.split("\0") if entry]
    return 0, items, ""


def detect_git_changes(repo_root: Path, base_ref: Optional[str] = None) -> GitChangeDetection:
    rc_wt, _, _ = _run_git_null_lines(repo_root, ["rev-parse", "--is-inside-work-tree"])
    if rc_wt != 0:
        return GitChangeDetection(changed_files=[], not_git_repo=True)

    collected: Set[str] = set()
    if base_ref:
        rc_ref, _, err_ref = _run_git_null_lines(
            repo_root, ["rev-parse", "--verify", f"{base_ref}^{{commit}}"]
        )
        if rc_ref != 0:
            raise ValueError(f"Git base ref '{base_ref}' could not be resolved in {repo_root}: {err_ref}")
        _, diff_wt, _ = _run_git_null_lines(repo_root, ["diff", "--no-renames", "--name-only", "-z", base_ref])
        _, diff_idx, _ = _run_git_null_lines(
            repo_root, ["diff", "--cached", "--no-renames", "--name-only", "-z", base_ref]
        )
        collected.update(diff_wt)
        collected.update(diff_idx)
    else:
        rc_head, _, _ = _run_git_null_lines(repo_root, ["rev-parse", "--verify", "HEAD"])
        if rc_head != 0:
            return GitChangeDetection(changed_files=[], unborn_head=True)
        _, diff_wt, _ = _run_git_null_lines(repo_root, ["diff", "--no-renames", "--name-only", "-z"])
        _, diff_idx, _ = _run_git_null_lines(
            repo_root, ["diff", "--cached", "--no-renames", "--name-only", "-z", "HEAD"]
        )
        collected.update(diff_wt)
        collected.update(diff_idx)

    _, untracked_items, _ = _run_git_null_lines(
        repo_root, ["ls-files", "--others", "--exclude-standard", "-z"]
    )
    collected.update(untracked_items)
    return GitChangeDetection(changed_files=sorted(collected))


def _normalize_explicit_files(files: Sequence[str], repo_root: Path) -> List[str]:
    dest: Set[str] = set()
    for raw in files:
        cand = Path(raw)
        resolved = cand.resolve() if cand.is_absolute() else (repo_root / cand).resolve()
        if not resolved.is_relative_to(repo_root):
            raise ValueError(f"File '{raw}' lies outside repository root {repo_root}.")
        if resolved.is_dir():
            for dirpath, dirnames, filenames in os.walk(resolved):
                dirnames[:] = [d for d in dirnames if d not in EXCLUDED_SCAN_DIRS]
                for fname in sorted(filenames):
                    child = (Path(dirpath) / fname).resolve()
                    if child.is_file() and child.is_relative_to(repo_root):
                        dest.add(child.relative_to(repo_root).as_posix())
        else:
            dest.add(resolved.relative_to(repo_root).as_posix())
    return sorted(dest)


def select_affected_tests(
    repo_root: Path,
    files: Optional[Sequence[str]] = None,
    base_ref: Optional[str] = None,
    full: bool = False,
    release: bool = False,
    gui: bool = False,
    include_gui: bool = False,
    gui_only: bool = False,
    e2e: bool = False,
    include_e2e: bool = False,
) -> SelectionResult:
    resolved_root = validate_repo_root(repo_root)
    eff_gui = bool(gui or include_gui)
    eff_e2e = bool(e2e or include_e2e)
    eff_release = bool(release or full)

    if gui_only:
        if eff_release or eff_e2e:
            raise ValueError("--gui-only cannot be combined with --full, --release, or --e2e.")
        gui_tests = sorted(t for t in DEFERRED_GUI_SUITE_TESTS if (resolved_root / t).is_file())
        return SelectionResult(
            repo_root=resolved_root,
            mode="gui-only",
            full_suite=False,
            full_suite_reason=None,
            changed_files=[],
            selected_tests=gui_tests,
            reasons={t: ["--gui-only requested"] for t in gui_tests},
        )

    if eff_release:
        all_tests = list_all_repo_tests(resolved_root)
        mode_name = "release" if release and not full else "full"
        reason = "--release requested" if release and not full else "--full requested"
        return SelectionResult(
            repo_root=resolved_root,
            mode=mode_name,
            full_suite=True,
            full_suite_reason=reason,
            changed_files=[],
            selected_tests=all_tests,
            reasons={t: [reason] for t in all_tests},
        )

    if files is not None:
        changed_files = _normalize_explicit_files(files, resolved_root)
        mode = "explicit_files"
    else:
        mode = "git_base" if base_ref else "git_diff"
        git_det = detect_git_changes(resolved_root, base_ref=base_ref)
        if git_det.unborn_head or git_det.not_git_repo:
            reason = (
                "Unborn HEAD (repository has no commits yet); falling back to --full suite."
                if git_det.unborn_head
                else "Not inside a git worktree; falling back to --full suite."
            )
            all_tests = list_all_repo_tests(resolved_root)
            return SelectionResult(
                repo_root=resolved_root,
                mode=mode,
                full_suite=True,
                full_suite_reason=reason,
                changed_files=[],
                selected_tests=all_tests,
                reasons={t: [reason] for t in all_tests},
            )
        changed_files = git_det.changed_files

    if not changed_files and not eff_gui and not eff_e2e:
        return SelectionResult(
            repo_root=resolved_root,
            mode=mode,
            full_suite=False,
            full_suite_reason=None,
            changed_files=[],
            selected_tests=[],
            reasons={},
        )

    graph = build_reverse_dependency_graph(resolved_root)
    selected_reasons: Dict[str, List[str]] = {}

    def _add_test(
        test_rel: str,
        reason: str,
        allow_gui: bool = False,
        allow_e2e: bool = False,
        allow_release: bool = False,
    ) -> None:
        if test_rel in DEFERRED_GUI_SUITE_TESTS and not (
            eff_gui or allow_gui or (test_rel == FAST_GUI_E2E_ORACLE_TEST and (eff_e2e or allow_e2e))
        ):
            return
        if _is_release_e2e_test(test_rel) and not (eff_e2e or allow_e2e):
            return
        if test_rel in DEFERRED_RELEASE_SUITE_TESTS and not allow_release:
            return
        if not (resolved_root / test_rel).is_file():
            return
        bucket = selected_reasons.setdefault(test_rel, [])
        if reason not in bucket:
            bucket.append(reason)

    if eff_gui and not changed_files:
        for gui_test in sorted(DEFERRED_GUI_SUITE_TESTS):
            _add_test(gui_test, "--gui requested", allow_gui=True)

    if eff_e2e:
        for repo_test in list_all_repo_tests(resolved_root):
            if _is_deferred_e2e_test(repo_test):
                _add_test(repo_test, "--e2e requested", allow_gui=True, allow_e2e=True)

    seed_modules: Dict[str, str] = {}
    main_or_models_changed_directly = False
    mcp_entry_changed_directly = any(
        rel in {"ebenezer/mcp/server.py", "ebenezer/desktop.py"} for rel in changed_files
    )
    ui_spine_all_gui = False
    backend_ui_spine_reached = False
    only_e2e_files_changed = bool(changed_files) and all(
        _is_deferred_e2e_test(f) for f in changed_files
    )
    only_release_files_changed = bool(changed_files) and all(
        f in DEFERRED_RELEASE_SUITE_TESTS for f in changed_files
    )
    guide_inputs_changed = any(
        f in {
            "ebenezer/guides_loader.py",
            "ebenezer/data/strategies.json",
            "ebenezer/finance/trade_engine.py",
            "ebenezer/finance/strategy_config.py",
        }
        or f.startswith("ebenezer/data/guides/")
        or f.startswith("scripts/guides/")
        or _is_deferred_guide_shard_test(f)
        for f in changed_files
    )

    for rel in changed_files:
        if _is_shared_ui_spine_file(rel):
            ui_spine_all_gui = True
        tab_gui_suites = resolve_tab_scoped_gui_suites(rel)
        if eff_gui and tab_gui_suites is not None:
            for gui_suite in tab_gui_suites:
                _add_test(gui_suite, f"tab-scoped --gui suite for {rel}", allow_gui=True)

        if (
            rel.startswith("ebenezer/mcp/")
            or rel
            in {
                "server.json",
                "glama.json",
                "docs/MCP_SERVER_SPEC.md",
                "CLAUDE.md",
                "AGENTS.md",
                "ebenezer/server_control.py",
                "ebenezer/desktop.py",
                "ebenezer/db/connection.py",
                "ebenezer/snapshot_sync.py",
                "ebenezer/templates/index.html",
                "ebenezer/static/js/eb_settings_network.js",
                "ebenezer/static/js/settings/settings_mcp_connect.js",
                "Dockerfile",
                "README.md",
                "DESIGN.md",
                "docs/DEPLOYMENT_OPERATIONS.md",
            }
        ):
            _add_test("tests/test_mcp_server.py", f"MCP server / contract check: {rel}")

        if rel in {"server.json", "glama.json"}:
            _add_test(
                "tests/test_desktop_packaging_and_container_release.py",
                f"MCP registry metadata check: {rel}",
            )
            _add_test("tests/test_standalone_boundary.py", f"MCP metadata boundary check: {rel}")
            _add_test("tests/test_reports_docs_and_prompts.py", f"MCP metadata sync check: {rel}")
            continue

        if rel in {"pyproject.toml", "pytest.ini", "requirements.lock"}:
            reason = (
                f"config/build file changed ({rel}); deferring GUI/E2E suites until --gui or --full"
            )
            _add_test("tests/test_run_affected_tests.py", reason)
            _add_test("tests/test_standalone_boundary.py", reason)
            _add_test("tests/test_viz_config.py", reason)
            if rel in {"pyproject.toml", "requirements.lock"}:
                _add_test("tests/test_license_compliance.py", reason)
            continue

        if Path(rel).name == "conftest.py":
            reason = f"conftest changed ({rel}); deferring GUI/E2E suites until --gui or --full"
            _add_test("tests/test_run_affected_tests.py", reason)
            _add_test("tests/test_standalone_boundary.py", reason)
            _add_test("tests/test_viz_config.py", reason)
            if rel == "tests/conftest.py":
                _add_test("tests/test_sample_files.py", reason)
                _add_test("tests/test_api_and_snapshot.py", reason)
            continue

        if rel == "tests/sample_fixtures.py":
            reason = (
                f"sample fixtures helper changed ({rel}); deferring GUI/E2E suites until --gui or --full"
            )
            seed_modules["tests.sample_fixtures"] = reason
            seed_modules["sample_fixtures"] = reason
            _add_test("tests/test_sample_files.py", reason)
            continue

        if rel in DEFERRED_GUI_SUITE_TESTS:
            if eff_gui or (rel == FAST_GUI_E2E_ORACLE_TEST and (eff_e2e or only_e2e_files_changed)):
                _add_test(rel, f"GUI test modified directly: {rel}", allow_gui=True, allow_e2e=True)
            else:
                _add_test(
                    "tests/test_standalone_boundary.py",
                    f"deferred GUI test modified ({rel}); pass --gui at batch completion",
                )
            continue

        if _is_release_e2e_test(rel) and Path(rel).name.startswith("test_") and rel.endswith(".py"):
            if eff_e2e or only_e2e_files_changed or (
                rel == "tests/e2e/test_e2e_static_demo.py" and eff_gui
            ):
                _add_test(rel, f"E2E test modified directly: {rel}", allow_e2e=True)
            else:
                _add_test(
                    "tests/test_standalone_boundary.py",
                    f"deferred release E2E test modified ({rel}); pass --e2e or --release",
                )
            continue

        if rel in DEFERRED_RELEASE_SUITE_TESTS:
            if only_release_files_changed:
                _add_test(rel, f"release stress/fuzz test modified directly: {rel}", allow_release=True)
            else:
                _add_test(
                    "tests/test_standalone_boundary.py",
                    f"deferred release stress/fuzz test modified ({rel}); pass --release",
                )
            continue

        if rel.startswith("tests/") and Path(rel).name.startswith("test_") and rel.endswith(".py"):
            _add_test(rel, f"test file modified directly: {rel}")
            continue

        if rel == "scripts/run_affected_tests.py":
            _add_test("tests/test_run_affected_tests.py", f"runner modified: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"boundary guard check: {rel}")
            continue

        if rel.startswith("ebenezer/templates/") or rel.startswith("ebenezer/static/"):
            _add_test("tests/test_sample_files.py", f"demo-input guard scan for UI asset: {rel}")
            _add_test("tests/test_csv_tsv_and_json_spec.py", f"HTML/JS syntax & license check: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"branding guard scan: {rel}")
            _add_test("tests/test_viz_config.py", f"visual token / CSS / raw-hex JS check: {rel}")
            _add_test("tests/test_origin_headers_polling_and_onboarding_ui.py", f"UI control / CSS contract check: {rel}")
            _add_test("tests/test_inflation_rate_and_tax_schedule_indexing.py", f"Projections/Settings HTML & JS label check: {rel}")
            _add_test("tests/test_license_compliance.py", f"vendored asset / external URL license check: {rel}")
            if rel.startswith("ebenezer/static/brand/"):
                _add_test("tests/test_brand_assets.py", f"brand asset pipeline check: {rel}")
            if rel.startswith("ebenezer/templates/") or rel.startswith("ebenezer/static/js/"):
                if rel == "ebenezer/static/js/eb_text_key.js":
                    _add_test(
                        "tests/test_text_key_parity.py",
                        f"Python <-> JS text-key parity check: {rel}",
                    )
                if rel == "ebenezer/static/js/eb_input_bounds.js":
                    _add_test(
                        "tests/test_user_input_bounds.py",
                        f"Single-source user-input bounds parity check: {rel}",
                    )
                if rel == "ebenezer/static/js/eb_dialogs_and_sync.js":
                    _add_test(
                        "tests/test_dialog_account_select_policy.py",
                        f"Declarative dialog account <select> policy check: {rel}",
                    )
                if rel == "ebenezer/static/js/tab_reports.js":
                    _add_test(
                        "tests/test_reports_docs_and_prompts.py",
                        f"Reports tab AI prompt test-mandate check: {rel}",
                    )
                if rel == "ebenezer/static/js/eb_static_demo.js":
                    _add_test(
                        "tests/test_static_demo_build.py",
                        f"Static web demo bundle check: {rel}",
                    )
                    if eff_gui or eff_e2e:
                        _add_test(
                            "tests/e2e/test_e2e_static_demo.py",
                            f"Static web demo headless Chrome E2E check: {rel}",
                            allow_e2e=True,
                        )
                _add_test(
                    "tests/test_return_haircut_cushions_and_calculators.py",
                    f"Node DOM visualizer/calculator check: {rel}",
                )
                _add_test(
                    "tests/test_lifecycle_stage_stepper_and_transitions.py",
                    f"Node DOM stage stepper/settings check: {rel}",
                )
                _add_test(
                    "tests/test_unselected_transfers_and_netting.py",
                    f"UI modal/template copy check: {rel}",
                )
                _add_test(
                    "tests/test_no_hardcoded_assumptions.py",
                    f"UI/assumption parity check: {rel}",
                )
                _add_test(
                    "tests/test_api_and_snapshot.py",
                    f"HTML/JS asset serving & snapshot check: {rel}",
                )
                _add_test(
                    "tests/test_module_cohesion_and_dag.py",
                    f"cohesion/bytecode/JS syntax check: {rel}",
                )
            continue

        if rel == _STATIC_DEMO_SCRIPT_REL or rel.startswith("scripts/static_assets/"):
            _add_test("tests/test_static_demo_build.py", f"static demo builder/asset changed: {rel}")
            _add_test("tests/test_module_cohesion_and_dag.py", f"cohesion & DAG check: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"standalone boundary check: {rel}")
            _add_test("tests/test_license_compliance.py", f"AST import license check: {rel}")
            if eff_gui or eff_e2e:
                _add_test(
                    "tests/e2e/test_e2e_static_demo.py",
                    f"static demo builder headless Chrome E2E check: {rel}",
                    allow_e2e=True,
                )
            continue

        if (
            rel.startswith("ebenezer/data/samples/")
            or rel.startswith("tests/fixtures/samples/")
            or rel == "scripts/build_sample_fixtures.py"
        ):
            _add_test("tests/test_sample_files.py", f"sample fixture changed: {rel}")
            if rel == "scripts/build_sample_fixtures.py":
                _add_test(
                    "tests/test_run_affected_tests.py",
                    f"fixture builder env-safety check: {rel}",
                )
            continue

        if rel in (
            "ebenezer/data/sp500_historical_top10_constituents.json",
            "ebenezer/data/pre2000_tb3ms_yields.json",
        ) or rel.startswith("ebenezer/data/historical/"):
            _add_test("tests/test_historical_data.py", f"historical reference dataset changed: {rel}")
            _add_test("tests/test_historical_swr.py", f"historical SWR dataset changed: {rel}")
            _add_test(
                "tests/test_yahoo_polling_safeguards.py",
                f"pre-2000 TB3MS / market dataset changed: {rel}",
            )
            _add_test("tests/test_standalone_boundary.py", f"historical branding check: {rel}")
            if rel == "ebenezer/data/pre2000_tb3ms_yields.json":
                seed_modules["ebenezer.market_data"] = f"pre-2000 TB3MS yields changed: {rel}"
            else:
                seed_modules["ebenezer.finance.historical_data"] = f"historical reference dataset changed: {rel}"
            continue

        if rel in {
            "ebenezer/data/real_eod_prices.json.gz",
            "tests/fixtures/real_eod_prices.json.gz",
            "tests/eod_test_fixture.py",
        }:
            seed_modules["ebenezer.market_data"] = f"offline EOD dataset changed: {rel}"
            seed_modules["tests.eod_test_fixture"] = f"offline EOD fixture changed: {rel}"
            _add_test("tests/test_sample_files.py", f"offline EOD dataset changed: {rel}")
            continue

        if rel == "ebenezer/data/strategies.json":
            seed_modules["ebenezer.finance.strategy_config"] = f"strategy config JSON changed: {rel}"
            continue

        if rel == "ebenezer/data/ticker_metadata.json":
            seed_modules["ebenezer.ticker_metadata"] = f"ticker metadata JSON changed: {rel}"
            continue

        if rel == "LICENSE":
            _add_test("tests/test_csv_tsv_and_json_spec.py", "LICENSE text verification")
            _add_test("tests/test_license_compliance.py", "LICENSE text verification")
            continue

        if rel.startswith("tests/fixtures/ofx/"):
            _add_test("tests/test_ofx_qfx_corpus.py", f"OFX fixture corpus check: {rel}")
            _add_test("tests/test_license_compliance.py", f"OFX fixture license check: {rel}")
            continue

        if rel.startswith("tests/fixtures/backups/"):
            _add_test("tests/test_backup_schema_migrators_and_compatibility.py", f"backup compatibility fixture check: {rel}")
            _add_test("tests/test_module_cohesion_and_dag.py", f"WS-7 golden backup fixture contract check: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"backup fixture boundary check: {rel}")
            continue

        if (
            rel.startswith("tests/fixtures/institutions/")
            or rel.startswith("tests/fixtures/burndown/")
            or rel.startswith("tests/fixtures/golden/")
            or rel == "scripts/build_golden_register_snapshots.py"
        ):
            _add_test(
                "tests/test_register_reconcile_importers_and_golden.py",
                f"golden register/institution/burndown fixture changed: {rel}",
            )
            _add_test(
                "tests/test_strict_json_upload_caps_and_cache_keys.py",
                f"golden T3 network/proxy outcome fixture changed: {rel}",
            )
            if rel == "scripts/build_golden_register_snapshots.py":
                _add_test(
                    "tests/test_single_filer_folding_splits_and_characterization.py",
                    f"characterization/golden builder changed: {rel}",
                )
                if eff_gui:
                    _add_test(
                        "tests/test_mobile_viewport_and_responsive_layout.py",
                        f"Pair 5 Chrome characterization builder changed: {rel}",
                        allow_gui=True,
                    )
                _add_test("tests/test_run_affected_tests.py", f"golden builder routing check: {rel}")
                _add_test("tests/test_standalone_boundary.py", f"standalone boundary check: {rel}")
                _add_test("tests/test_license_compliance.py", f"AST import license check: {rel}")
            continue

        if rel.startswith("tests/fixtures/characterization/"):
            if Path(rel).name == "pair5_dialog_account_selects.json":
                if eff_gui:
                    _add_test(
                        "tests/test_mobile_viewport_and_responsive_layout.py",
                        f"Pair 5 Chrome characterization fixture changed: {rel}",
                        allow_gui=True,
                    )
                else:
                    _add_test(
                        "tests/test_standalone_boundary.py",
                        f"deferred GUI characterization fixture modified ({rel}); pass --gui",
                    )
            else:
                _add_test(
                    "tests/test_single_filer_folding_splits_and_characterization.py",
                    f"characterization pair fixture changed: {rel}",
                )
            continue

        if (
            rel.startswith("ebenezer/data/guides/")
        ):
            seed_modules["ebenezer.guides_loader"] = f"guide content/chart changed: {rel}"
            for repo_test in list_all_repo_tests(resolved_root):
                if _is_deferred_guide_shard_test(repo_test):
                    _add_test(repo_test, f"guide content/chart changed: {rel}")
            continue

        if rel.startswith("ebenezer/data/legal/"):
            seed_modules["ebenezer.legal_pages"] = f"legal markdown changed: {rel}"
            _add_test("tests/test_legal_pages.py", f"legal pages & copy parity check: {rel}")
            _add_test("tests/test_csv_tsv_and_json_spec.py", f"legal markdown & endpoint check: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"legal markdown boundary check: {rel}")
            continue

        if rel.startswith("scripts/guides/"):
            _add_test("tests/test_guides_loader.py", f"guide builder script changed: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"guide builder boundary check: {rel}")
            for repo_test in list_all_repo_tests(resolved_root):
                if _is_deferred_guide_shard_test(repo_test):
                    _add_test(repo_test, f"guide builder script changed: {rel}")
            if rel.endswith(".py"):
                _add_test("tests/test_license_compliance.py", f"AST import license check: {rel}")
            continue

        if rel.startswith("scripts/brand/fonts/"):
            _add_test("tests/test_license_compliance.py", f"vendored font script/asset changed: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"font asset boundary check: {rel}")
            continue

        if rel == "docker-compose.yml":
            _add_test("tests/test_desktop_packaging_and_container_release.py", f"container config changed: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"standalone boundary check: {rel}")
            continue

        if rel.startswith(".github/"):
            if rel == ".github/workflows/docker-publish.yml":
                _add_test(
                    "tests/test_desktop_packaging_and_container_release.py",
                    f"GHCR container workflow check: {rel}",
                )
            _add_test("tests/test_license_compliance.py", f"GitHub governance/CI workflow check: {rel}")
            _add_test("tests/test_standalone_boundary.py", f"GitHub config boundary check: {rel}")
            continue

        if (
            rel.startswith("docs/")
            or rel
            in {
                "DESIGN.md",
                "README.md",
                "CHANGELOG.md",
                "TRADEMARKS.md",
                "SECURITY.md",
                "CONTRIBUTING.md",
                "Dockerfile",
                ".dockerignore",
            }
            or rel.endswith(".md")
        ):
            if rel == ".agents/AGENTS.md":
                _add_test("tests/test_viz_config.py", "AGENTS.md byte budget check")
                _add_test("tests/test_module_cohesion_and_dag.py", "Workstream 4 doc & link contract check")
                _add_test("tests/test_reports_docs_and_prompts.py", "AGENTS.md prompt/doc sync check")
            elif rel.startswith(".agents/skills/") and rel.endswith("/SKILL.md"):
                _add_test("tests/test_module_cohesion_and_dag.py", f"Workstream 4 skill doc & link check: {rel}")
                _add_test("tests/test_reports_docs_and_prompts.py", f"skill doc sync check: {rel}")
            elif not rel.startswith(".agents/"):
                _add_test("tests/test_standalone_boundary.py", f"doc/deployment boundary check: {rel}")
                if rel == "DESIGN.md" or (rel.startswith("docs/") and rel.endswith(".md")):
                    _add_test("tests/test_module_cohesion_and_dag.py", f"Workstream 4 architecture doc check: {rel}")
                    _add_test("tests/test_reports_docs_and_prompts.py", f"reports docs/prompt sync check: {rel}")
                elif rel == "CHANGELOG.md":
                    _add_test("tests/test_reports_docs_and_prompts.py", f"CHANGELOG release sync check: {rel}")
                if rel in {
                    "docs/THIRD_PARTY_LICENSES.md",
                    "TRADEMARKS.md",
                    "SECURITY.md",
                    "CONTRIBUTING.md",
                    "Dockerfile",
                }:
                    _add_test("tests/test_license_compliance.py", f"license/governance compliance check: {rel}")
                if rel in {"Dockerfile", ".dockerignore"}:
                    _add_test("tests/test_desktop_packaging_and_container_release.py", f"WS-6 container/packaging contract check: {rel}")
                if rel == "Dockerfile":
                    _add_test("tests/test_module_cohesion_and_dag.py", f"single-worker deployment check: {rel}")
                    _add_test("tests/test_csv_tsv_and_json_spec.py", f"Dockerfile CMD boot check: {rel}")
                if rel in {"Dockerfile", ".dockerignore"} and eff_e2e:
                    _add_test(
                        "tests/e2e/test_e2e_tier2_boundaries.py",
                        f"release container/dockerignore build check: {rel}",
                        allow_e2e=True,
                    )
            continue

        if rel == "ebenezer/__init__.py":
            patch_bump = detect_patch_only_version_bump(
                resolved_root,
                base_ref=base_ref,
                mode=mode,
            )
            if patch_bump is not None:
                old_v, new_v = patch_bump
                reason = f"PATCH-only __version__ edit in {rel} ({old_v} -> {new_v})"
                for contract_test in PATCH_VERSION_CONTRACT_TESTS:
                    _add_test(contract_test, reason)
                continue

        if rel in SYMBOL_DIFFABLE_SPINE_PATHS:
            changed_symbols = compute_modified_top_level_symbols(
                resolved_root,
                rel,
                base_ref=base_ref,
                mode=mode,
            )
            if changed_symbols is not None:
                sym_preview = ", ".join(sorted(changed_symbols)[:5]) or "no symbol body changes"
                for contract_test in FAST_SPINE_CONTRACT_TESTS:
                    _add_test(
                        contract_test,
                        f"symbol-level spine contract check ({rel}: {sym_preview})",
                    )
                for cons_rel, cons_mod in _find_direct_spine_symbol_consumers(
                    resolved_root, rel, changed_symbols
                ):
                    if cons_mod in {"tests.conftest", _STATIC_DEMO_SCRIPT_MOD}:
                        continue
                    if _is_release_e2e_test(cons_rel) and not eff_e2e:
                        continue
                    if cons_rel in DEFERRED_RELEASE_SUITE_TESTS:
                        continue
                    if _is_deferred_guide_shard_test(cons_rel) and not guide_inputs_changed:
                        continue
                    reason = f"symbol change in {rel} ({sym_preview}) -> {cons_mod}"
                    if cons_rel.startswith("tests/") and Path(cons_rel).name.startswith("test_"):
                        _add_test(
                            cons_rel,
                            reason,
                            allow_gui=(cons_rel in DEFERRED_GUI_SUITE_TESTS and eff_gui),
                        )
                    else:
                        seed_modules.setdefault(cons_mod, reason)
                continue

        if rel == "scripts/static_site_pages.py":
            _add_test("tests/test_reports_docs_and_prompts.py", f"static site 7-tab copy check: {rel}")
            _add_test("tests/test_static_demo_build.py", f"static site page builder changed: {rel}")
            if eff_gui or eff_e2e:
                _add_test(
                    "tests/e2e/test_e2e_static_demo.py",
                    f"static site page builder E2E check: {rel}",
                    allow_e2e=True,
                )

        if rel.startswith("ebenezer/reports/"):
            _add_test("tests/test_reports_framework.py", f"reports framework/builtin changed: {rel}")
            _add_test("tests/test_builtin_cashflow_and_tax_reports.py", f"reports framework/builtin changed: {rel}")
            _add_test("tests/test_capital_gains_report.py", f"reports framework/builtin changed: {rel}")
            _add_test("tests/test_api_reports.py", f"reports API contract check: {rel}")
            if eff_gui:
                _add_test("tests/test_gui_reports.py", f"tab-scoped --gui suite for {rel}", allow_gui=True)
        elif rel == "ebenezer/api_reports.py":
            _add_test("tests/test_api_reports.py", f"reports FastAPI router changed: {rel}")
            if eff_gui:
                _add_test("tests/test_gui_reports.py", f"tab-scoped --gui suite for {rel}", allow_gui=True)
        elif rel == "ebenezer/db/reports_repository.py":
            _add_test("tests/test_reports_db_and_backups.py", f"reports repository changed: {rel}")
        elif rel == "ebenezer/api_ss_sweep.py":
            _add_test("tests/test_ss_claiming_sweep.py", f"SS claiming sweep router changed: {rel}")
            if eff_gui:
                _add_test("tests/test_gui_projections.py", f"tab-scoped --gui suite for {rel}", allow_gui=True)
        elif rel == "ebenezer/db/ss_sweep_repository.py":
            _add_test("tests/test_ss_claiming_sweep.py", f"SS sweep repository changed: {rel}")

        if rel in {
            "ebenezer/main.py",
            "ebenezer/api_exports_and_imports.py",
            "ebenezer/api_profile_and_rules.py",
            "ebenezer/models.py",
        }:
            main_or_models_changed_directly = True
            backend_ui_spine_reached = True
            _add_test("tests/test_api_and_snapshot.py", f"FastAPI route/schema changed: {rel}")
            _add_test("tests/test_sample_files.py", f"demo-input guard scan: {rel}")

        if rel.endswith(".py"):
            mod = path_to_module_name(rel)
            if mod:
                seed_modules[mod] = f"direct change: {rel}"
            if rel.startswith("ebenezer/") or rel.startswith("scripts/"):
                _add_test("tests/test_license_compliance.py", f"AST import license check: {rel}")
                _add_test("tests/test_standalone_boundary.py", f"standalone boundary check: {rel}")
            if rel.startswith("ebenezer/"):
                _add_test("tests/test_sample_files.py", f"demo-input guard scan: {rel}")
                _add_test("tests/test_module_cohesion_and_dag.py", f"cohesion & DAG check: {rel}")
            elif rel.startswith("tests/") and Path(rel).name.startswith("_"):
                _add_test("tests/test_module_cohesion_and_dag.py", f"test helper cohesion check: {rel}")
                _add_test("tests/test_standalone_boundary.py", f"test helper boundary check: {rel}")

    visited_reason: Dict[str, str] = dict(seed_modules)
    queue: deque[str] = deque(seed_modules.keys())

    while queue:
        curr = queue.popleft()
        curr_reason = visited_reason[curr]
        curr_path = graph.module_to_path.get(curr)

        if curr in BACKEND_UI_SPINE_MODULES:
            backend_ui_spine_reached = True

        if curr_path and curr_path.startswith("tests/") and Path(curr_path).name.startswith("test_"):
            _add_test(
                curr_path,
                curr_reason,
                allow_gui=(curr_path in DEFERRED_GUI_SUITE_TESTS and eff_gui),
            )

        if curr in {
            "ebenezer.main",
            "ebenezer.api_exports_and_imports",
            "ebenezer.api_profile_and_rules",
            "ebenezer.api_reports",
            "ebenezer.api_ss_sweep",
        } and not main_or_models_changed_directly:
            _add_test("tests/test_api_and_snapshot.py", f"{curr_reason} (API route coverage)")
            _add_test("tests/test_sample_files.py", f"{curr_reason} (sample/export route coverage)")
            continue

        if curr == "ebenezer.mcp.server" and not mcp_entry_changed_directly:
            _add_test("tests/test_mcp_server.py", f"{curr_reason} (MCP entrypoint coverage)")
            continue

        for dep in sorted(graph.reverse_deps.get(curr, ())):
            if dep in BACKEND_UI_SPINE_MODULES:
                backend_ui_spine_reached = True
            if dep in {"tests.conftest", _STATIC_DEMO_SCRIPT_MOD, "scripts.build_sample_fixtures"}:
                continue
            if dep in DEFERRED_GUI_MODULES and not eff_gui:
                continue
            if dep in DEFERRED_RELEASE_MODULES:
                continue
            dep_path = graph.module_to_path.get(dep, "")
            if _is_release_e2e_test(dep_path) and not eff_e2e:
                continue
            if _is_deferred_guide_shard_test(dep_path) and not guide_inputs_changed:
                continue
            if dep in {
                "ebenezer.main",
                "ebenezer.api_exports_and_imports",
                "ebenezer.api_profile_and_rules",
                "ebenezer.api_reports",
                "ebenezer.api_ss_sweep",
            } and not main_or_models_changed_directly:
                _add_test("tests/test_api_and_snapshot.py", f"{curr_reason} -> {dep} (API route coverage)")
                _add_test("tests/test_sample_files.py", f"{curr_reason} -> {dep} (sample/export route coverage)")
                continue
            if dep == "ebenezer.mcp.server" and not mcp_entry_changed_directly:
                _add_test("tests/test_mcp_server.py", f"{curr_reason} -> {dep} (MCP entrypoint coverage)")
                continue
            if dep not in visited_reason:
                visited_reason[dep] = f"{curr_reason} -> {dep}"
                queue.append(dep)

    if eff_gui and (ui_spine_all_gui or backend_ui_spine_reached):
        for gui_test in sorted(DEFERRED_GUI_SUITE_TESTS):
            _add_test(gui_test, "--gui requested (shared UI/backend spine)", allow_gui=True)

    selected_sorted = sorted(selected_reasons.keys())
    return SelectionResult(
        repo_root=resolved_root,
        mode=mode,
        full_suite=False,
        full_suite_reason=None,
        changed_files=changed_files,
        selected_tests=selected_sorted,
        reasons={k: selected_reasons[k] for k in selected_sorted},
    )


def _resolve_repo_python(repo_root: Path) -> Path:
    venv_posix = repo_root / ".venv" / "bin" / "python"
    if venv_posix.is_file():
        return venv_posix
    venv_win = repo_root / ".venv" / "Scripts" / "python.exe"
    if venv_win.is_file():
        return venv_win
    return Path(sys.executable)


def _repo_has_xdist(repo_root: Path, python_bin: Path) -> bool:
    if python_bin.resolve() == Path(sys.executable).resolve():
        return importlib.util.find_spec("xdist") is not None
    if list((repo_root / ".venv").glob("lib/python*/site-packages/xdist")):
        return True
    proc = subprocess.run(
        [str(python_bin), "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('xdist') else 1)"],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def resolve_default_worker_count(cpu_count: Optional[int] = None) -> str:
    """Use all but 2 logical CPU cores (`max(1, cores - 2)`), e.g. `6` on an 8-core host."""
    cores = int(cpu_count) if cpu_count is not None else int(os.cpu_count() or 4)
    return str(max(1, cores - 2))


def _normalize_workers_arg(workers: str) -> str:
    cleaned = str(workers).strip()
    if cleaned.lower() == "auto":
        return resolve_default_worker_count()
    return cleaned


def _default_workers_for_selection(selection: SelectionResult) -> Optional[str]:
    if any(_is_release_e2e_test(t) for t in selection.selected_tests):
        return resolve_default_worker_count()
    if selection.full_suite or len(selection.selected_tests) > 1:
        return resolve_default_worker_count()
    if len(selection.selected_tests) == 1:
        if Path(selection.selected_tests[0]).name in HEAVY_SINGLE_TEST_FILENAMES:
            return resolve_default_worker_count()
    return None


def _explicit_n_is_disabled(extra_args: Sequence[str]) -> bool:
    for idx, arg in enumerate(extra_args):
        if arg in ("-n", "--numprocesses"):
            if idx + 1 < len(extra_args) and str(extra_args[idx + 1]).strip() == "0":
                return True
        elif arg.startswith("-n") and arg[2:].strip() == "0":
            return True
        elif arg.startswith("--numprocesses=") and arg.split("=", 1)[1].strip() == "0":
            return True
    return False


def build_pytest_command(
    selection: SelectionResult,
    no_parallel: bool = False,
    workers: Optional[str] = None,
    extra_pytest_args: Optional[Sequence[str]] = None,
) -> List[str]:
    python_bin = _resolve_repo_python(selection.repo_root)
    cmd: List[str] = [str(python_bin), "-m", "pytest"]
    extra = list(extra_pytest_args or [])

    has_explicit_n = any(
        arg == "-n" or arg.startswith("-n") or arg.startswith("--numprocesses")
        for arg in extra
    )
    has_explicit_dist = any(arg == "--dist" or arg.startswith("--dist=") for arg in extra)
    parallel_active = False
    if not no_parallel:
        if has_explicit_n:
            parallel_active = not _explicit_n_is_disabled(extra)
        elif workers is not None:
            resolved_w = _normalize_workers_arg(workers)
            if resolved_w != "0":
                cmd.extend(["-n", resolved_w])
                parallel_active = True
        elif _repo_has_xdist(selection.repo_root, python_bin):
            default_workers = _default_workers_for_selection(selection)
            if default_workers is not None:
                cmd.extend(["-n", default_workers])
                parallel_active = True
    if parallel_active and not has_explicit_dist:
        cmd.extend(["--dist", "worksteal"])

    if not selection.full_suite:
        cmd.extend(selection.selected_tests)

    cmd.extend(extra)
    return cmd


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone AST + Git-diff affected-test selector and parallel runner for Ebenezer Money."
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Target Ebenezer Money repository root.")
    parser.add_argument("--files", nargs="+", default=None, help="Explicit changed file paths.")
    parser.add_argument("--base", type=str, default=None, help="Git base ref to diff against.")
    parser.add_argument("--full", action="store_true", help="Run the full repository test suite.")
    parser.add_argument(
        "--release",
        action="store_true",
        help="Run the pre-release verification gate (all unit, fuzz, guide, GUI, and E2E suites).",
    )
    parser.add_argument(
        "--gui",
        "--include-gui",
        dest="gui",
        action="store_true",
        help="Include fast GUI control wiring, responsive viewport, and Chromium scenario oracle suites.",
    )
    parser.add_argument(
        "--gui-only",
        dest="gui_only",
        action="store_true",
        help="Run strictly the 8 fast GUI suites without Tier 1 AST propagation.",
    )
    parser.add_argument(
        "--e2e",
        "--include-e2e",
        dest="e2e",
        action="store_true",
        help="Include all opaque-box end-to-end browser suites under tests/e2e/.",
    )
    parser.add_argument("--list", "--dry-run", dest="dry_run", action="store_true", help="Print selected test files without running pytest.")
    parser.add_argument("--json", dest="json_output", action="store_true", help="Format --dry-run output as JSON.")
    parser.add_argument("--no-parallel", action="store_true", help="Disable automatic pytest-xdist (all-but-2 CPU cores).")
    parser.add_argument("-n", "--numprocesses", "--workers", dest="workers", type=str, default=None, help="Explicit pytest-xdist worker count (defaults to max(1, CPU_CORES - 2)).")
    return parser


def main(argv: Optional[Sequence[str]] = None, default_repo_root: Optional[Path] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_args:
        sep_idx = raw_args.index("--")
        own_args = raw_args[:sep_idx]
        extra_pytest_args = raw_args[sep_idx + 1 :]
    else:
        own_args = raw_args
        extra_pytest_args = []

    parser = _build_arg_parser()
    ns = parser.parse_args(own_args)
    if ns.files is not None and ns.base is not None:
        parser.error("argument --files: not allowed with argument --base")
    if ns.gui_only and (ns.full or ns.release or ns.e2e):
        parser.error("argument --gui-only: not allowed with --full, --release, or --e2e")

    target_root = (ns.repo_root or default_repo_root or EBENEZER_ROOT).resolve()
    try:
        selection = select_affected_tests(
            repo_root=target_root,
            files=ns.files,
            base_ref=ns.base,
            full=ns.full,
            release=ns.release,
            gui=ns.gui,
            gui_only=ns.gui_only,
            e2e=ns.e2e,
        )
    except ValueError as exc:
        print(f"[run_affected_tests] error: {exc}", file=sys.stderr)
        return 2

    pytest_cmd = (
        build_pytest_command(
            selection,
            no_parallel=ns.no_parallel,
            workers=ns.workers,
            extra_pytest_args=extra_pytest_args,
        )
        if (selection.full_suite or selection.selected_tests)
        else []
    )

    if ns.dry_run or ns.json_output:
        if ns.json_output:
            print(
                json.dumps(
                    {
                        "repo_root": str(selection.repo_root),
                        "mode": selection.mode,
                        "full_suite": selection.full_suite,
                        "full_suite_reason": selection.full_suite_reason,
                        "changed_files": selection.changed_files,
                        "selected_tests": selection.selected_tests,
                        "reasons": selection.reasons,
                        "pytest_command": pytest_cmd,
                    },
                    indent=2,
                )
            )
        else:
            print(
                f"[run_affected_tests] mode={selection.mode} "
                f"full_suite={selection.full_suite} selected={len(selection.selected_tests)}"
            )
            if selection.full_suite_reason:
                print(f"[run_affected_tests] reason: {selection.full_suite_reason}")
            if not selection.selected_tests:
                print("[run_affected_tests] No affected code tests selected.")
            elif selection.full_suite:
                print(f"[run_affected_tests] Full suite ({len(selection.selected_tests)} test files).")
            else:
                for test_rel in selection.selected_tests:
                    why = "; ".join(selection.reasons.get(test_rel, ()))
                    print(f"  {test_rel}  [{why}]")
            if pytest_cmd:
                print(f"[run_affected_tests] command: {' '.join(pytest_cmd)}")
        return 0

    if selection.full_suite_reason and selection.mode != "full":
        print(f"[run_affected_tests] {selection.full_suite_reason}")

    if not selection.full_suite and not selection.selected_tests:
        if not selection.changed_files:
            print("[run_affected_tests] Zero changed files detected in git; nothing to run.")
        else:
            print(f"[run_affected_tests] No affected code tests selected for {len(selection.changed_files)} changed file(s).")
        return 0

    scope_desc = (
        f"full suite ({len(selection.selected_tests)} files)"
        if selection.full_suite
        else f"{len(selection.selected_tests)} affected test file(s)"
    )
    print(f"[run_affected_tests] Running {scope_desc} in {selection.repo_root.name}...")
    proc = subprocess.run(pytest_cmd, cwd=str(selection.repo_root), check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
