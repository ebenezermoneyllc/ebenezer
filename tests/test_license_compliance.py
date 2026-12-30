"""
Automated Import, Lockfile, Vendored Asset & Third-Party SPDX License Compliance Gate.

Enforces mechanically across Ebenezer Money (`LICENSE` — `FSL-1.1-ALv2`, Ebenezer Money LLC):
  1. 100% AST import coverage across `ebenezer/`, `scripts/`, and `tests/` against
     `docs/THIRD_PARTY_LICENSES.md`, `pyproject.toml`, and `requirements.lock`.
  2. 100% `pyproject.toml` and `requirements.lock` deterministic runtime
     dependency closure and version-specifier alignment.
  3. 100% vendored frontend (`ebenezer/static/vendor/*`) and OFX fixture
     (`tests/fixtures/ofx/*`) license attribution with zero external CDN script/style leaks.
  4. 100% `.venv` distribution SPDX allowlist compliance (`importlib.metadata.distributions()`),
     strictly rejecting `GPL`, `AGPL`, `LGPL`, `SSPL`, `EUPL`, `CC-BY-SA`, `CC-BY-NC`,
     `Commons Clause`, `BUSL`, `PolyForm`, and unknown licenses while restricting `MPL-2.0`
     solely to unmodified `certifi` (`MPL-2.0` §3.3 CA certificate bundle).
"""

from __future__ import annotations

import ast
import importlib.metadata as importlib_metadata
from pathlib import Path
import re
import sys
import tomllib
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit

import pytest

from tests._ast_repo_cache import get_cached_python_ast_and_source

REPO_ROOT = Path(__file__).resolve().parent.parent
LICENSE_DOC_PATH = REPO_ROOT / "docs" / "THIRD_PARTY_LICENSES.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
REQUIREMENTS_LOCK_PATH = REPO_ROOT / "requirements.lock"

LOCAL_TOP_LEVEL_MODULES: Set[str] = {
    "ebenezer",
    "scripts",
    "tests",
    "sample_fixtures",
    "historical_mock_fixtures",
    "conftest",
}

STDLIB_MODULE_NAMES: Set[str] = set(sys.stdlib_module_names) | {"__future__"}

APPROVED_PERMISSIVE_SPDX: Set[str] = {
    "MIT",
    "MIT-0",
    "MIT-CMU",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
    "ISC",
    "PSF-2.0",
    "0BSD",
    "Zlib",
    "CC0-1.0",
}

AUDITED_PACKAGE_SPDX_EXCEPTIONS: Dict[str, Set[str]] = {
    "certifi": {"MPL-2.0"},
}

FORBIDDEN_LICENSE_SUBSTRINGS: Tuple[str, ...] = (
    "AGPL",
    "LGPL",
    "GPL",
    "SSPL",
    "EUPL",
    "SLEEPYCAT",
    "CPAL",
    "OSL",
    "EPL-",
    "CDDL",
    "CC-BY-SA",
    "CC-BY-NC",
    "CC-BY-ND",
    "COMMONS CLAUSE",
    "COMMONS-CLAUSE",
    "BUSL",
    "POLYFORM",
    "ELASTIC",
)

PRUNED_UNUSED_PACKAGES: Set[str] = {
    "matplotlib",
    "pillow",
    "requests",
    "contourpy",
    "cycler",
    "fonttools",
    "kiwisolver",
    "pyparsing",
    "charset-normalizer",
    "urllib3",
}

# Explicit transitive runtime packages allowed as direct imports in `tests/` only
DOCUMENTED_TEST_SUBDEPENDENCY_IMPORTS: Dict[str, str] = {
    "starlette": "fastapi",
}


def canonicalize_pkg_name(name: str) -> str:
    """Normalizes a PyPI distribution name per PEP 503 (`[-_.]+` -> `-`, lowercase)."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Package name cannot be empty.")
    return re.sub(r"[-_.]+", "-", cleaned).lower()


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    """Parses numeric release segments from a PEP 440 version string for comparison."""
    m = re.match(r"^\s*(?:\d+!)?(\d+(?:\.\d+)*)", version_str)
    if not m:
        raise ValueError(f"Unsupported version format: {version_str!r}")
    return tuple(int(part) for part in m.group(1).split("."))


def _cmp_version_tuples(lhs: Tuple[int, ...], rhs: Tuple[int, ...]) -> int:
    max_len = max(len(lhs), len(rhs))
    a = lhs + (0,) * (max_len - len(lhs))
    b = rhs + (0,) * (max_len - len(rhs))
    if a < b:
        return -1
    if a > b:
        return 1
    return 0


def version_satisfies_specifier(version_str: str, specifier_str: str) -> bool:
    """Evaluates comma-separated PEP 440 version specifiers (including `==X.*` wildcards)."""
    spec_clean = specifier_str.strip()
    if not spec_clean:
        return True
    ver_tuple = _parse_version_tuple(version_str)

    for clause in spec_clean.split(","):
        clause = clause.strip()
        if not clause:
            continue
        m = re.match(r"^(===|==|~=|!=|<=|>=|<|>)\s*(.+)$", clause)
        if not m:
            raise ValueError(f"Invalid PEP 440 specifier clause: {clause!r}")
        op, target_raw = m.group(1), m.group(2).strip()

        if target_raw.endswith(".*") and op in ("==", "!="):
            prefix_tuple = _parse_version_tuple(target_raw[:-2])
            padded_ver = ver_tuple + (0,) * max(0, len(prefix_tuple) - len(ver_tuple))
            matched = padded_ver[: len(prefix_tuple)] == prefix_tuple
            if op == "==" and not matched:
                return False
            if op == "!=" and matched:
                return False
            continue

        target_tuple = _parse_version_tuple(target_raw)
        cmp_val = _cmp_version_tuples(ver_tuple, target_tuple)
        if op in ("==", "===") and cmp_val != 0:
            return False
        if op == "!=" and cmp_val == 0:
            return False
        if op == ">=" and cmp_val < 0:
            return False
        if op == "<=" and cmp_val > 0:
            return False
        if op == ">" and cmp_val <= 0:
            return False
        if op == "<" and cmp_val >= 0:
            return False
        if op == "~=":
            if cmp_val < 0:
                return False
            upper_prefix = target_tuple[:-1]
            upper_bound = upper_prefix[:-1] + (upper_prefix[-1] + 1,) if upper_prefix else (target_tuple[0] + 1,)
            if _cmp_version_tuples(ver_tuple, upper_bound) >= 0:
                return False

    return True


def parse_pep508_requirement(raw_req: str) -> Tuple[str, str, Optional[str]]:
    """Splits a PEP 508 requirement string into `(canonical_pkg_name, specifier_str, marker_str)`."""
    marker_part: Optional[str] = None
    req_head = raw_req
    if ";" in raw_req:
        req_head, marker_raw = raw_req.split(";", 1)
        marker_part = marker_raw.strip()
    req_head = req_head.strip()
    # Strip optional extras `pkg[extra1,extra2]`
    req_head_no_extras = re.sub(r"\[[^\]]*\]", "", req_head)
    m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$", req_head_no_extras)
    if not m:
        raise ValueError(f"Cannot parse PEP 508 requirement: {raw_req!r}")
    return canonicalize_pkg_name(m.group(1)), m.group(2).strip(), marker_part


def _marker_applies_to_runtime_env(marker_str: Optional[str], env: Dict[str, str]) -> bool:
    """Evaluates standard PEP 508 markers safely without `eval`."""
    if not marker_str:
        return True
    # Any requirement gated on an optional `extra == ...` is inactive for base installs
    if re.search(r"""\bextra\s*==\s*['"][^'"]+['"]""", marker_str):
        return False

    def _eval_or(expr: str) -> bool:
        parts = re.split(r"\bor\b", expr)
        return any(_eval_and(p) for p in parts)

    def _eval_and(expr: str) -> bool:
        parts = re.split(r"\band\b", expr)
        return all(_eval_atom(p) for p in parts)

    def _eval_atom(expr: str) -> bool:
        s = expr.strip()
        while s.startswith("(") and s.endswith(")"):
            s = s[1:-1].strip()
        m = re.match(
            r"""^([a-z_]+)\s*(==|!=|<=|>=|<|>)\s*['"]([^'"]*)['"]$""",
            s,
        )
        if not m:
            # Conservative fallback: treat unrecognized non-extra markers as active
            return True
        var_name, op, rhs = m.group(1), m.group(2), m.group(3)
        lhs = env.get(var_name, "")
        if var_name in ("python_version", "python_full_version"):
            cmp_val = _cmp_version_tuples(_parse_version_tuple(lhs), _parse_version_tuple(rhs))
            return {
                "==": cmp_val == 0,
                "!=": cmp_val != 0,
                "<=": cmp_val <= 0,
                ">=": cmp_val >= 0,
                "<": cmp_val < 0,
                ">": cmp_val > 0,
            }[op]
        if op == "==":
            return lhs == rhs
        if op == "!=":
            return lhs != rhs
        return True

    return _eval_or(marker_str)


def extract_non_local_imports_from_source(
    source_text: str,
    rel_label: str = "<memory>",
    *,
    parsed_tree: Optional[ast.Module] = None,
) -> Tuple[Set[str], Set[str]]:
    """
    Parses Python source via `ast` and returns `(third_party_top_modules, stdlib_top_modules)`,
    ignoring relative imports (`level > 0`) and Ebenezer Money repository-local modules.
    """
    tree = parsed_tree if parsed_tree is not None else ast.parse(source_text, filename=rel_label)
    third_party: Set[str] = set()
    stdlib: Set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in LOCAL_TOP_LEVEL_MODULES:
                    continue
                if top in STDLIB_MODULE_NAMES:
                    stdlib.add(top)
                else:
                    third_party.add(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue
            if not node.module:
                continue
            top = node.module.split(".", 1)[0]
            if top in LOCAL_TOP_LEVEL_MODULES:
                continue
            if top in STDLIB_MODULE_NAMES:
                stdlib.add(top)
            else:
                third_party.add(top)

    return third_party, stdlib


def _split_markdown_row(line: str) -> List[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _first_code_span(cell: str) -> str:
    m = re.search(r"`([^`]+)`", cell)
    return m.group(1).strip() if m else cell.strip()


def parse_third_party_licenses_doc(doc_text: str) -> Dict[str, object]:
    """Parses Tables 1–5 of `docs/THIRD_PARTY_LICENSES.md` into structured dictionaries."""
    sections = re.split(r"^##\s+", doc_text, flags=re.MULTILINE)
    direct_runtime: Dict[str, Dict[str, str]] = {}
    dev_and_build: Dict[str, Dict[str, str]] = {}
    transitive: Dict[str, Dict[str, str]] = {}
    stdlib_documented: Set[str] = set()
    vendored_entries: List[Dict[str, str]] = []

    for sec in sections[1:]:
        lines = sec.splitlines()
        heading = lines[0].strip()
        table_rows: List[List[str]] = []
        for line in lines[1:]:
            s = line.strip()
            if not s.startswith("|"):
                continue
            cells = _split_markdown_row(s)
            if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                continue
            table_rows.append(cells)

        if not table_rows:
            continue
        data_rows = table_rows[1:]  # skip header row

        if heading.startswith("2. Table 1"):
            for cells in data_rows:
                imp_name = _first_code_span(cells[0])
                pkg_raw = _first_code_span(cells[1])
                pkg_norm = canonicalize_pkg_name(pkg_raw)
                direct_runtime[pkg_norm] = {
                    "import_name": imp_name,
                    "pypi_package": pkg_raw,
                    "spec": _first_code_span(cells[2]),
                    "version": _first_code_span(cells[3]),
                    "spdx": _first_code_span(cells[4]),
                }
        elif heading.startswith("3. Table 2"):
            for cells in data_rows:
                imp_name = _first_code_span(cells[0])
                pkg_raw = _first_code_span(cells[1])
                pkg_norm = canonicalize_pkg_name(pkg_raw)
                dev_and_build[pkg_norm] = {
                    "import_name": imp_name,
                    "pypi_package": pkg_raw,
                    "spec": _first_code_span(cells[2]),
                    "version": _first_code_span(cells[3]),
                    "spdx": _first_code_span(cells[4]),
                }
        elif heading.startswith("4. Table 3"):
            for cells in data_rows:
                pkg_raw = _first_code_span(cells[0])
                pkg_norm = canonicalize_pkg_name(pkg_raw)
                transitive[pkg_norm] = {
                    "pypi_package": pkg_raw,
                    "import_name": _first_code_span(cells[1]),
                    "scope": _first_code_span(cells[2]),
                    "version": _first_code_span(cells[3]),
                    "spdx": _first_code_span(cells[4]),
                    "parent": cells[5],
                }
        elif heading.startswith("5. Table 4"):
            for cells in data_rows:
                for mod_name in re.findall(r"`([^`]+)`", cells[1]):
                    stdlib_documented.add(mod_name.strip())
        elif heading.startswith("6. Table 5"):
            for cells in data_rows:
                vendored_entries.append(
                    {
                        "path_cell": cells[0],
                        "component": cells[1],
                        "spdx": _first_code_span(cells[2]),
                        "attribution": cells[3],
                    }
                )

    all_python_pkgs: Dict[str, Dict[str, str]] = {}
    all_python_pkgs.update(transitive)
    all_python_pkgs.update(dev_and_build)
    all_python_pkgs.update(direct_runtime)

    return {
        "direct_runtime": direct_runtime,
        "dev_and_build": dev_and_build,
        "transitive": transitive,
        "all_python_pkgs": all_python_pkgs,
        "stdlib_documented": stdlib_documented,
        "vendored_entries": vendored_entries,
    }


def evaluate_spdx_expression(spdx_expr: str, canonical_pkg: str) -> Tuple[bool, str]:
    """
    Boolean evaluator for SPDX license expressions (`AND`, `OR`, parentheses):
      - `A OR B` passes iff AT LEAST ONE branch is approved (licensee elects permissive branch).
      - `A AND B` passes iff ALL branches are approved (no copyleft taint allowed in conjunction).
      - Empty, unknown, or forbidden copyleft/non-commercial tokens fail closed.
    """
    cleaned = spdx_expr.strip()
    if not cleaned:
        return False, "empty/missing SPDX license identifier"

    allowed_tokens = APPROVED_PERMISSIVE_SPDX | AUDITED_PACKAGE_SPDX_EXCEPTIONS.get(canonical_pkg, set())

    tokens = re.findall(r"\(|\)|\bAND\b|\bOR\b|[A-Za-z0-9.\-+]+", cleaned)
    if not tokens:
        return False, f"unparseable SPDX expression {spdx_expr!r}"

    pos = 0

    def _parse_or() -> Tuple[bool, List[str]]:
        nonlocal pos
        ok, reasons = _parse_and()
        branch_results = [(ok, reasons)]
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            rhs_ok, rhs_reasons = _parse_and()
            branch_results.append((rhs_ok, rhs_reasons))
        if any(b_ok for b_ok, _ in branch_results):
            return True, []
        merged: List[str] = []
        for _, r_list in branch_results:
            merged.extend(r_list)
        return False, merged

    def _parse_and() -> Tuple[bool, List[str]]:
        nonlocal pos
        ok, reasons = _parse_atom()
        all_ok = ok
        all_reasons = list(reasons)
        while pos < len(tokens) and tokens[pos] == "AND":
            pos += 1
            rhs_ok, rhs_reasons = _parse_atom()
            if not rhs_ok:
                all_ok = False
                all_reasons.extend(rhs_reasons)
        return all_ok, ([] if all_ok else all_reasons)

    def _parse_atom() -> Tuple[bool, List[str]]:
        nonlocal pos
        if pos >= len(tokens):
            return False, ["unexpected end of SPDX expression"]
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            inner_ok, inner_reasons = _parse_or()
            if pos >= len(tokens) or tokens[pos] != ")":
                return False, ["unbalanced '(' in SPDX expression"]
            pos += 1
            return inner_ok, inner_reasons
        if tok in (")", "AND", "OR"):
            return False, [f"unexpected operator token {tok!r}"]
        pos += 1
        upper_tok = tok.upper()
        for bad in FORBIDDEN_LICENSE_SUBSTRINGS:
            if bad in upper_tok:
                return False, [f"forbidden copyleft/restricted license token {tok!r}"]
        if tok in allowed_tokens:
            return True, []
        return False, [f"unapproved license token {tok!r} for package {canonical_pkg!r}"]

    is_ok, fail_reasons = _parse_or()
    if pos != len(tokens):
        return False, f"trailing unparsed tokens in {spdx_expr!r}: {tokens[pos:]}"
    return is_ok, "; ".join(fail_reasons)


def resolve_distribution_spdx(dist: importlib_metadata.Distribution) -> str:
    """
    Extracts a normalized SPDX expression from an installed `.venv` distribution's
    `.dist-info` metadata (`License-Expression`, `License`, `Classifier`, and license files).
    """
    meta = dist.metadata
    lic_expr = (meta.get("License-Expression") or "").strip()
    if lic_expr:
        return lic_expr

    lic_field = (meta.get("License") or "").strip()
    if lic_field and "\n" not in lic_field and len(lic_field) <= 64:
        # Direct SPDX short identifier in `License:` metadata header
        if re.match(r"^[A-Za-z0-9.\-+ ()]+$", lic_field) and "COPYRIGHT" not in lic_field.upper():
            return lic_field

    classifiers = [c.strip() for c in (meta.get_all("Classifier") or []) if "License" in c]
    for cls in classifiers:
        if "MIT License" in cls:
            return "MIT"
        if "Apache Software License" in cls:
            return "Apache-2.0"
        if "Python Software Foundation License" in cls:
            return "PSF-2.0"
        if "ISC License" in cls:
            return "ISC"
        if "Mozilla Public License 2.0" in cls:
            return "MPL-2.0"
        if "BSD License" in cls:
            # Verify `.dist-info` license text does not contain the old 4-clause BSD advertising clause
            bsd_texts: List[str] = [lic_field]
            for f in (dist.files or []):
                if ".dist-info" in str(f) and any(
                    k in f.name.upper() for k in ("LICENSE", "COPYING")
                ):
                    try:
                        bsd_texts.append(
                            dist.locate_file(f).read_text(encoding="utf-8", errors="replace")
                        )
                    except OSError:
                        pass
            joined_bsd = "\n".join(bsd_texts).lower()
            if "all advertising materials mentioning features" in joined_bsd:
                return "BSD-4-Clause"
            if "neither the name" in joined_bsd or "3." in joined_bsd or "three" in joined_bsd:
                return "BSD-3-Clause"
            return "BSD-2-Clause"

    return ""


def parse_requirements_lock(lock_path: Path) -> List[Tuple[str, str, str]]:
    """Parses `requirements.lock` into `[(raw_name, canonical_name, exact_version), ...]`."""
    entries: List[Tuple[str, str, str]] = []
    for lineno, raw_line in enumerate(lock_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)$", stripped)
        if not m:
            raise AssertionError(
                f"requirements.lock:{lineno}: every non-comment line must pin exact `pkg==version`, got {raw_line!r}"
            )
        raw_name, exact_ver = m.group(1), m.group(2)
        entries.append((raw_name, canonicalize_pkg_name(raw_name), exact_ver))
    return entries


def _build_fast_import_to_dists_map(all_doc_pkgs: Dict[str, Dict[str, str]]) -> Dict[str, Set[str]]:
    """
    Builds a fast `import_name -> {canonical_dist_name}` mapping from `.dist-info/top_level.txt`,
    distribution names, and `docs/THIRD_PARTY_LICENSES.md` without walking every `RECORD` file,
    falling back to `importlib.metadata.packages_distributions()` only on cache miss.
    """
    mapping: Dict[str, Set[str]] = {}
    for dist in importlib_metadata.distributions():
        raw_name = dist.metadata["Name"]
        if not raw_name:
            continue
        pkg_norm = canonicalize_pkg_name(raw_name)
        if pkg_norm == "ebenezer":
            continue
        mapping.setdefault(raw_name.replace("-", "_"), set()).add(pkg_norm)
        mapping.setdefault(pkg_norm.replace("-", "_"), set()).add(pkg_norm)
        top_txt = dist.read_text("top_level.txt")
        if top_txt:
            for line in top_txt.splitlines():
                top_mod = line.strip().split("/", 1)[0]
                if top_mod and not top_mod.startswith("_"):
                    mapping.setdefault(top_mod, set()).add(pkg_norm)

    for pkg_norm, row in all_doc_pkgs.items():
        imp_col = row.get("import_name", "")
        if imp_col:
            mapping.setdefault(imp_col, set()).add(pkg_norm)

    return mapping


@pytest.mark.parametrize("folder", ["ebenezer", "scripts", "tests"])
def test_ast_imports_100_percent_documented_and_declared(folder: str) -> None:
    """
    Scans every `.py` file in `ebenezer/`, `scripts/`, and `tests/` via Python `ast` and verifies:
      1. Every third-party import maps to a documented PyPI package in `docs/THIRD_PARTY_LICENSES.md`.
      2. Every third-party import in `ebenezer/` and `scripts/` is declared directly in
         `[project.dependencies]` of `pyproject.toml` and pinned in `requirements.lock`.
      3. Every third-party import in `tests/` is declared in `pyproject.toml` (`dependencies` or
         `optional-dependencies.dev`) or `DOCUMENTED_TEST_SUBDEPENDENCY_IMPORTS` (`starlette` -> `fastapi`).
      4. Every Python Standard Library module imported across the repo appears in Table 4.
      5. Zero pruned packages (`matplotlib`, `Pillow`, `requests`, etc.) are imported anywhere.
    """
    parsed_doc = parse_third_party_licenses_doc(LICENSE_DOC_PATH.read_text(encoding="utf-8"))
    all_doc_pkgs: Dict[str, Dict[str, str]] = parsed_doc["all_python_pkgs"]  # type: ignore[assignment]
    direct_runtime_doc: Dict[str, Dict[str, str]] = parsed_doc["direct_runtime"]  # type: ignore[assignment]
    stdlib_documented: Set[str] = parsed_doc["stdlib_documented"]  # type: ignore[assignment]

    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    runtime_declared = {
        parse_pep508_requirement(req)[0]
        for req in pyproject["project"]["dependencies"]
    }
    dev_declared = {
        parse_pep508_requirement(req)[0]
        for group_reqs in pyproject["project"].get("optional-dependencies", {}).values()
        for req in group_reqs
    }
    lock_map = {cn: ver for _, cn, ver in parse_requirements_lock(REQUIREMENTS_LOCK_PATH)}

    import_to_dists = _build_fast_import_to_dists_map(all_doc_pkgs)
    slow_fallback_map: Optional[Dict[str, List[str]]] = None

    observed_stdlib: Set[str] = set()
    violations: List[str] = []

    base_dir = REPO_ROOT / folder
    for py_path in sorted(base_dir.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        py_src, py_tree = get_cached_python_ast_and_source(py_path)
        third_party_mods, stdlib_mods = extract_non_local_imports_from_source(
            py_src,
            rel_label=rel,
            parsed_tree=py_tree,
        )
        observed_stdlib.update(stdlib_mods)

        for mod_name in sorted(third_party_mods):
            mapped_pkgs = import_to_dists.get(mod_name, set())
            if not mapped_pkgs:
                if slow_fallback_map is None:
                    slow_fallback_map = importlib_metadata.packages_distributions()
                mapped_pkgs = {
                    canonicalize_pkg_name(d)
                    for d in slow_fallback_map.get(mod_name, [])
                    if canonicalize_pkg_name(d) != "ebenezer"
                }
            if not mapped_pkgs:
                violations.append(
                    f"{rel}: imports `{mod_name}`, which does not map to any installed or documented PyPI package"
                )
                continue

            if mapped_pkgs & PRUNED_UNUSED_PACKAGES:
                violations.append(
                    f"{rel}: imports pruned unused package `{mod_name}` ({sorted(mapped_pkgs)})"
                )

            documented_matches = mapped_pkgs & set(all_doc_pkgs.keys())
            if not documented_matches:
                violations.append(
                    f"{rel}: imports `{mod_name}` ({sorted(mapped_pkgs)}), missing from docs/THIRD_PARTY_LICENSES.md"
                )

            if folder in ("ebenezer", "scripts"):
                if not (mapped_pkgs & runtime_declared):
                    violations.append(
                        f"{rel}: runtime/script import `{mod_name}` ({sorted(mapped_pkgs)}) must be declared in pyproject.toml [project.dependencies]"
                    )
                if not (mapped_pkgs & set(direct_runtime_doc.keys())):
                    violations.append(
                        f"{rel}: runtime/script import `{mod_name}` ({sorted(mapped_pkgs)}) must appear in Table 1 of docs/THIRD_PARTY_LICENSES.md"
                    )
                if not (mapped_pkgs & set(lock_map.keys())):
                    violations.append(
                        f"{rel}: runtime/script import `{mod_name}` ({sorted(mapped_pkgs)}) must be pinned in requirements.lock"
                    )
            else:
                allowed_test_pkgs = runtime_declared | dev_declared
                subdep_parent = DOCUMENTED_TEST_SUBDEPENDENCY_IMPORTS.get(mod_name)
                is_documented_subdep = (
                    subdep_parent is not None
                    and subdep_parent in runtime_declared
                    and bool(mapped_pkgs & set(lock_map.keys()))
                )
                if not ((mapped_pkgs & allowed_test_pkgs) or is_documented_subdep):
                    violations.append(
                        f"{rel}: test import `{mod_name}` ({sorted(mapped_pkgs)}) is not declared in pyproject.toml dependencies/dev"
                    )

    assert violations == [], "Untracked or undeclared third-party AST imports detected:\n" + "\n".join(violations)

    missing_stdlib = sorted(observed_stdlib - stdlib_documented)
    assert missing_stdlib == [], (
        f"Stdlib modules imported in {folder}/ but missing from Table 4 of docs/THIRD_PARTY_LICENSES.md: {missing_stdlib}"
    )

    if folder == "ebenezer":
        # Positive AST scanner self-check
        sample_tp, sample_std = extract_non_local_imports_from_source(
            "\n".join(
                [
                    "from __future__ import annotations",
                    "import json, sqlite3",
                    "import ebenezer.database",
                    "from .helpers import local_fn",
                    "import sample_fixtures",
                    "def inner():",
                    "    import some_untracked_lib as sul",
                    "    from another_pkg.submod import Thing",
                ]
            ),
            rel_label="synthetic_check.py",
        )
        assert sample_tp == {"some_untracked_lib", "another_pkg"}
        assert sample_std == {"__future__", "json", "sqlite3"}


def test_pyproject_and_requirements_lock_sync_and_specifier_closure() -> None:
    """
    Verifies:
      1. Every package in `pyproject.toml` (`[project.dependencies]`, `[project.optional-dependencies]`,
         `[build-system].requires`) is documented in `docs/THIRD_PARTY_LICENSES.md`.
      2. Zero pruned unused dependencies (`matplotlib`, `Pillow`, `requests`) remain in `pyproject.toml`
         or `requirements.lock`.
      3. Every package in `requirements.lock` is documented in `docs/THIRD_PARTY_LICENSES.md` with exact
         matching version, sorted deterministically with zero duplicates, and matches `.venv` versions.
      4. `requirements.lock` satisfies all `pyproject.toml` `[project.dependencies]` specifiers AND forms a
         100% closed transitive runtime set across macOS, Linux (`python:3.12-slim`), and Windows markers.
    """
    parsed_doc = parse_third_party_licenses_doc(LICENSE_DOC_PATH.read_text(encoding="utf-8"))
    direct_runtime_doc: Dict[str, Dict[str, str]] = parsed_doc["direct_runtime"]  # type: ignore[assignment]
    dev_and_build_doc: Dict[str, Dict[str, str]] = parsed_doc["dev_and_build"]  # type: ignore[assignment]
    transitive_doc: Dict[str, Dict[str, str]] = parsed_doc["transitive"]  # type: ignore[assignment]

    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    raw_runtime_deps: List[str] = pyproject["project"]["dependencies"]
    raw_dev_deps: List[str] = [
        req
        for group_reqs in pyproject["project"].get("optional-dependencies", {}).values()
        for req in group_reqs
    ]
    raw_build_deps: List[str] = pyproject.get("build-system", {}).get("requires", [])

    runtime_specs: Dict[str, str] = {}
    for req in raw_runtime_deps:
        pkg_norm, spec_str, _ = parse_pep508_requirement(req)
        assert pkg_norm not in PRUNED_UNUSED_PACKAGES, f"Pruned unused dependency {pkg_norm!r} reappeared in pyproject.toml"
        runtime_specs[pkg_norm] = spec_str
        assert pkg_norm in direct_runtime_doc, f"{pkg_norm!r} missing from Table 1 of docs/THIRD_PARTY_LICENSES.md"

    assert set(runtime_specs.keys()) == set(direct_runtime_doc.keys()), (
        f"Table 1 mismatch vs pyproject.toml [project.dependencies]: "
        f"pyproject={sorted(runtime_specs)} vs doc={sorted(direct_runtime_doc)}"
    )

    expected_dev_and_build: Set[str] = set()
    for req in raw_dev_deps + raw_build_deps:
        pkg_norm, _, _ = parse_pep508_requirement(req)
        expected_dev_and_build.add(pkg_norm)
        assert pkg_norm in dev_and_build_doc, f"{pkg_norm!r} missing from Table 2 of docs/THIRD_PARTY_LICENSES.md"
    assert expected_dev_and_build == set(dev_and_build_doc.keys())

    # Validate `requirements.lock`
    lock_entries = parse_requirements_lock(REQUIREMENTS_LOCK_PATH)
    raw_lock_names = [raw for raw, _, _ in lock_entries]
    assert raw_lock_names == sorted(raw_lock_names), (
        "requirements.lock entries must stay sorted in ASCII order for deterministic diffs."
    )
    lock_norms = [cn for _, cn, _ in lock_entries]
    assert len(lock_norms) == len(set(lock_norms)), "Duplicate package entries found in requirements.lock!"

    lock_map: Dict[str, str] = {cn: ver for _, cn, ver in lock_entries}
    assert not (set(lock_map.keys()) & PRUNED_UNUSED_PACKAGES), (
        f"Pruned unused packages found in requirements.lock: {set(lock_map.keys()) & PRUNED_UNUSED_PACKAGES}"
    )

    # Every `pyproject.toml` runtime dependency must be in `requirements.lock` and satisfy its specifier
    for pkg_norm, spec_str in runtime_specs.items():
        assert pkg_norm in lock_map, f"Direct dependency {pkg_norm!r} missing from requirements.lock"
        pinned_ver = lock_map[pkg_norm]
        assert version_satisfies_specifier(pinned_ver, spec_str), (
            f"Pinned {pkg_norm}=={pinned_ver} in requirements.lock violates pyproject.toml spec {spec_str!r}"
        )
        assert direct_runtime_doc[pkg_norm]["version"] == pinned_ver, (
            f"Table 1 version drift for {pkg_norm}: doc={direct_runtime_doc[pkg_norm]['version']} vs lock={pinned_ver}"
        )

    # Every transitive runtime entry in `requirements.lock` must appear in Table 3 with matching version
    runtime_transitive_doc = {
        k: v for k, v in transitive_doc.items() if "requirements.lock" in v["scope"]
    }
    expected_transitive_lock = set(lock_map.keys()) - set(runtime_specs.keys())
    assert expected_transitive_lock == set(runtime_transitive_doc.keys()), (
        f"Table 3 runtime transitive set mismatch vs requirements.lock: "
        f"lock_transitive={sorted(expected_transitive_lock)} vs doc={sorted(runtime_transitive_doc)}"
    )
    for pkg_norm in expected_transitive_lock:
        assert runtime_transitive_doc[pkg_norm]["version"] == lock_map[pkg_norm], (
            f"Table 3 version drift for {pkg_norm}: "
            f"doc={runtime_transitive_doc[pkg_norm]['version']} vs lock={lock_map[pkg_norm]}"
        )

    # Verify transitive closure across macOS, Linux (Docker python:3.12-slim), and Windows
    installed_by_norm = {
        canonicalize_pkg_name(d.metadata["Name"]): d
        for d in importlib_metadata.distributions()
        if d.metadata["Name"]
    }
    target_envs = [
        {"sys_platform": "darwin", "platform_system": "Darwin", "python_version": "3.12", "python_full_version": "3.12.0", "implementation_name": "cpython", "platform_python_implementation": "CPython"},
        {"sys_platform": "linux", "platform_system": "Linux", "python_version": "3.12", "python_full_version": "3.12.0", "implementation_name": "cpython", "platform_python_implementation": "CPython"},
        {"sys_platform": "win32", "platform_system": "Windows", "python_version": "3.12", "python_full_version": "3.12.0", "implementation_name": "cpython", "platform_python_implementation": "CPython"},
    ]
    for pkg_norm, pinned_ver in lock_map.items():
        assert pkg_norm in installed_by_norm, f"Locked package {pkg_norm!r} is not installed in .venv"
        dist = installed_by_norm[pkg_norm]
        assert dist.metadata["Version"] == pinned_ver, (
            f".venv version {dist.metadata['Version']} for {pkg_norm} differs from requirements.lock {pinned_ver}"
        )
        for raw_req in (dist.metadata.get_all("Requires-Dist") or []):
            child_norm, child_spec, marker_str = parse_pep508_requirement(raw_req)
            for env in target_envs:
                if not _marker_applies_to_runtime_env(marker_str, env):
                    continue
                assert child_norm in lock_map, (
                    f"Incomplete requirements.lock closure on {env['sys_platform']}: "
                    f"{pkg_norm} requires `{raw_req}`, but {child_norm!r} is missing from requirements.lock"
                )
                assert version_satisfies_specifier(lock_map[child_norm], child_spec), (
                    f"{pkg_norm} requires `{raw_req}`, violated by {child_norm}=={lock_map[child_norm]}"
                )

    # Unit self-checks on PEP 440 specifier matcher & input validation
    assert version_satisfies_specifier("1.0.9", "==1.*")
    assert not version_satisfies_specifier("2.0.0", "==1.*")
    assert version_satisfies_specifier("4.16.0", "<5,>=4.0.0")
    assert not version_satisfies_specifier("5.0.0", "<5,>=4.0.0")
    assert version_satisfies_specifier("2.6.3", "~=2.6.0")
    assert not version_satisfies_specifier("2.7.0", "~=2.6.0")
    with pytest.raises(ValueError, match="cannot be empty"):
        canonicalize_pkg_name("   ")
    with pytest.raises(ValueError, match="Unsupported version format"):
        version_satisfies_specifier("not-a-version", ">=1.0")
    with pytest.raises(ValueError, match="Invalid PEP 440 specifier"):
        version_satisfies_specifier("1.0.0", "??1.0")
    with pytest.raises(ValueError, match="Cannot parse PEP 508"):
        parse_pep508_requirement("===invalid===")


def test_vendored_frontend_and_fixture_assets_documented() -> None:
    """
    Verifies 100% of vendored files in `ebenezer/static/vendor/` and OFX fixtures in
    `tests/fixtures/ofx/` are documented with approved permissive licenses, and confirms
    zero undeclared external CDN `<script>` or stylesheet URLs exist in templates/static files.
    """
    doc_text = LICENSE_DOC_PATH.read_text(encoding="utf-8")
    parsed_doc = parse_third_party_licenses_doc(doc_text)
    vendored_entries: List[Dict[str, str]] = parsed_doc["vendored_entries"]  # type: ignore[assignment]

    vendor_dir = REPO_ROOT / "ebenezer" / "static" / "vendor"
    vendor_files = sorted(p for p in vendor_dir.rglob("*") if p.is_file())
    assert len(vendor_files) >= 1, "Expected at least plotly.min.js in ebenezer/static/vendor/"

    for vf in vendor_files:
        rel_posix = vf.relative_to(REPO_ROOT).as_posix()
        matching = [e for e in vendored_entries if rel_posix in e["path_cell"]]
        assert matching, f"Vendored asset `{rel_posix}` is missing from Table 5 of docs/THIRD_PARTY_LICENSES.md"
        for entry in matching:
            ok, reason = evaluate_spdx_expression(entry["spdx"], rel_posix)
            assert ok, f"Vendored asset `{rel_posix}` has unapproved license {entry['spdx']!r}: {reason}"

    # Verify plotly.min.js embedded header matches documented version and MIT license
    plotly_head = (vendor_dir / "plotly.min.js").read_text(encoding="utf-8", errors="replace")[:512]
    assert "plotly.js v2.27.0" in plotly_head
    assert "Licensed under the MIT license" in plotly_head
    assert "2.27.0" in doc_text

    # Verify build-time brand fonts (`scripts/brand/fonts/*`) are documented, Apache-2.0, and version-pinned
    font_dir = REPO_ROOT / "scripts" / "brand" / "fonts"
    font_files = sorted(p for p in font_dir.rglob("*") if p.is_file())
    assert {p.name for p in font_files} == {"LICENSE", "Roboto-Bold.ttf", "Roboto-Medium.ttf"}, (
        f"Unexpected files in scripts/brand/fonts/: {[p.name for p in font_files]}"
    )
    for ff in font_files:
        rel_posix = ff.relative_to(REPO_ROOT).as_posix()
        matching = [e for e in vendored_entries if rel_posix in e["path_cell"]]
        assert matching, f"Vendored font asset `{rel_posix}` is missing from Table 5 of docs/THIRD_PARTY_LICENSES.md"
        for entry in matching:
            assert entry["spdx"] == "Apache-2.0", f"{rel_posix} must be recorded as Apache-2.0"
            assert "2.138" in entry["component"]
        if ff.suffix == ".ttf":
            # `name` table strings are UTF-16BE; the license URL and version must match the ledger.
            raw = ff.read_bytes()
            assert "Version 2.138".encode("utf-16-be") in raw
            assert "Licensed under the Apache License, Version 2.0".encode("utf-16-be") in raw
    license_head = (font_dir / "LICENSE").read_text(encoding="utf-8")[:200]
    assert "Apache License" in license_head and "Version 2.0, January 2004" in license_head

    # Verify OFX fixture license ledger linkage and completeness
    ofx_dir = REPO_ROOT / "tests" / "fixtures" / "ofx"
    ofx_license_path = ofx_dir / "THIRD_PARTY_LICENSES.md"
    assert ofx_license_path.is_file()
    assert "tests/fixtures/ofx/THIRD_PARTY_LICENSES.md" in doc_text
    ofx_license_text = ofx_license_path.read_text(encoding="utf-8")
    for fixture_file in sorted(ofx_dir.iterdir()):
        if fixture_file.is_file() and fixture_file.name != "THIRD_PARTY_LICENSES.md":
            assert fixture_file.name in ofx_license_text, (
                f"OFX fixture {fixture_file.name!r} missing from tests/fixtures/ofx/THIRD_PARTY_LICENSES.md"
            )

    # Confirm zero external CDN scripts, fonts, or stylesheets in templates/CSS/JS
    external_url_re = re.compile(r"https?://[^\s\"')>]+", re.IGNORECASE)
    for asset_folder in ("ebenezer/templates", "ebenezer/static/css", "ebenezer/static/js"):
        for asset_path in sorted((REPO_ROOT / asset_folder).rglob("*")):
            if not asset_path.is_file():
                continue
            txt = asset_path.read_text(encoding="utf-8", errors="replace")
            for url in external_url_re.findall(txt):
                parsed_url = urlsplit(url)
                assert (
                    (parsed_url.scheme == "https" and parsed_url.hostname == "ebenezermoney.com")
                    or (
                        parsed_url.scheme == "https"
                        and parsed_url.hostname == "github.com"
                        and (
                            parsed_url.path == "/ebenezermoneyllc/ebenezer"
                            or parsed_url.path.startswith("/ebenezermoneyllc/ebenezer/")
                        )
                    )
                    or (parsed_url.scheme == "http" and parsed_url.hostname == "www.w3.org")
                ), (
                    f"Undeclared external URL {url!r} in {asset_path.relative_to(REPO_ROOT)}"
                )


def test_venv_distributions_enforce_permissive_spdx_allowlist_zero_copyleft() -> None:
    """
    Inspects every installed distribution in `.venv` (`importlib.metadata.distributions()`,
    skipping editable `ebenezer` itself and `pip`), working both pre-prune and post-prune:
      1. Resolves each package's SPDX expression from `.dist-info` metadata and verifies it
         passes Ebenezer Money LLC's permissive allowlist with zero `GPL`/`AGPL`/`LGPL`/`SSPL` taint.
      2. Verifies every active runtime (`requirements.lock`) and dev (`pyproject.toml` + dev closure)
         package installed in `.venv` is documented in `docs/THIRD_PARTY_LICENSES.md` with matching
         approved SPDX license.
    """
    parsed_doc = parse_third_party_licenses_doc(LICENSE_DOC_PATH.read_text(encoding="utf-8"))
    all_doc_pkgs: Dict[str, Dict[str, str]] = parsed_doc["all_python_pkgs"]  # type: ignore[assignment]

    seen_norms: Set[str] = set()
    violations: List[str] = []

    for dist in importlib_metadata.distributions():
        raw_name = dist.metadata["Name"]
        if not raw_name:
            continue
        pkg_norm = canonicalize_pkg_name(raw_name)
        if pkg_norm in seen_norms or pkg_norm in {"ebenezer", "pip"}:
            continue
        seen_norms.add(pkg_norm)

        resolved_spdx = resolve_distribution_spdx(dist)
        ok, reason = evaluate_spdx_expression(resolved_spdx, pkg_norm)
        if not ok:
            violations.append(
                f"{raw_name}=={dist.metadata['Version']}: resolved SPDX={resolved_spdx!r} failed allowlist ({reason})"
            )
            continue

        # Every non-pruned active package in `.venv` must appear in `docs/THIRD_PARTY_LICENSES.md`
        if pkg_norm not in PRUNED_UNUSED_PACKAGES:
            if pkg_norm not in all_doc_pkgs:
                violations.append(
                    f"{raw_name}=={dist.metadata['Version']} is installed in .venv as an active dependency "
                    f"but missing from docs/THIRD_PARTY_LICENSES.md"
                )
            else:
                doc_spdx = all_doc_pkgs[pkg_norm]["spdx"]
                doc_ok, doc_reason = evaluate_spdx_expression(doc_spdx, pkg_norm)
                if not doc_ok:
                    violations.append(
                        f"{raw_name}: documented SPDX {doc_spdx!r} in docs/THIRD_PARTY_LICENSES.md failed ({doc_reason})"
                    )
                if doc_spdx != resolved_spdx:
                    violations.append(
                        f"{raw_name}: SPDX mismatch between docs/THIRD_PARTY_LICENSES.md ({doc_spdx!r}) "
                        f"and .dist-info ({resolved_spdx!r})"
                    )

    assert violations == [], "Third-party .venv license compliance violations:\n" + "\n".join(violations)

    # Adversarial unit self-checks on boolean SPDX expression evaluation
    assert evaluate_spdx_expression("MIT", "example-pkg")[0] is True
    assert evaluate_spdx_expression("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "numpy")[0] is True
    assert evaluate_spdx_expression("Apache-2.0 OR BSD-2-Clause", "packaging")[0] is True
    assert evaluate_spdx_expression("MIT OR GPL-3.0-only", "dual-licensed-pkg")[0] is True
    assert evaluate_spdx_expression("GPL-3.0-only OR MIT", "dual-licensed-pkg")[0] is True
    assert evaluate_spdx_expression("MPL-2.0", "certifi")[0] is True

    for forbidden_expr, pkg in (
        ("", "unknown-pkg"),
        ("Proprietary", "unknown-pkg"),
        ("MPL-2.0", "unapproved-mpl-pkg"),
        ("GPL-2.0-only", "bad-pkg"),
        ("GPL-3.0-or-later", "bad-pkg"),
        ("AGPL-3.0-only", "bad-pkg"),
        ("LGPL-2.1-or-later", "bad-pkg"),
        ("SSPL-1.0", "bad-pkg"),
        ("EUPL-1.2", "bad-pkg"),
        ("CC-BY-SA-4.0", "bad-pkg"),
        ("CC-BY-NC-4.0", "bad-pkg"),
        ("BUSL-1.1", "bad-pkg"),
        ("PolyForm-Noncommercial-1.0.0", "bad-pkg"),
        ("MIT AND GPL-3.0-only", "conjunction-tainted-pkg"),
        ("BSD-3-Clause AND LGPL-3.0-only", "conjunction-tainted-pkg"),
        ("GPL-3.0-only OR AGPL-3.0-only", "both-branches-copyleft"),
    ):
        is_allowed, err_msg = evaluate_spdx_expression(forbidden_expr, pkg)
        assert is_allowed is False, f"Expected {forbidden_expr!r} for {pkg!r} to be rejected!"
        assert err_msg != ""


def test_pyproject_requires_python_matches_requirements_lock_packages() -> None:
    """
    Verifies `pyproject.toml` `[project].requires-python` lower bound satisfies every locked
    runtime package's `Requires-Python` metadata in `.venv` so users on the advertised
    minimum Python version never hit a `pip install --no-deps -r requirements.lock` crash.
    """
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    raw_req_py = str(pyproject["project"]["requires-python"]).strip()
    m = re.search(r">=\s*(\d+(?:\.\d+)+)", raw_req_py)
    assert m, f"Expected a `>=X.Y` lower bound in pyproject.toml requires-python; got {raw_req_py!r}"
    advertised_min_py = m.group(1)

    lock_entries = parse_requirements_lock(REQUIREMENTS_LOCK_PATH)
    installed_dists = {
        canonicalize_pkg_name(dist.metadata["Name"]): dist
        for dist in importlib_metadata.distributions()
        if dist.metadata.get("Name")
    }

    incompatibilities: List[str] = []
    for _raw_name, pkg_norm, lock_ver in sorted(lock_entries, key=lambda item: item[1]):
        dist = installed_dists.get(pkg_norm)
        if dist is None:
            incompatibilities.append(f"{pkg_norm}=={lock_ver}: missing from active .venv")
            continue
        pkg_req_py = str(dist.metadata.get("Requires-Python") or "").strip()
        if pkg_req_py and not version_satisfies_specifier(advertised_min_py, pkg_req_py):
            incompatibilities.append(
                f"{pkg_norm}=={lock_ver} requires Python {pkg_req_py!r}, incompatible with "
                f"pyproject.toml requires-python={raw_req_py!r} (minimum {advertised_min_py})"
            )

    assert incompatibilities == [], (
        "pyproject.toml requires-python is lower than requirements.lock package floors:\n"
        + "\n".join(incompatibilities)
    )


def test_third_party_licenses_doc_hygiene_and_links() -> None:
    """
    Verifies `docs/THIRD_PARTY_LICENSES.md` maintains clean internal file links,
    zero upstream branding, zero LaTeX math delimiters, and proprietary Ebenezer Money LLC attribution.
    """
    assert LICENSE_DOC_PATH.is_file()
    text = LICENSE_DOC_PATH.read_text(encoding="utf-8")

    assert "Ebenezer Money LLC" in text
    assert "FSL-1.1-ALv2" in text
    assert not re.search(r"\bv2\b", text, re.IGNORECASE)
    for latex_delim in ("$$", r"\(", r"\)", r"\[", r"\]"):
        assert latex_delim not in text, f"Forbidden LaTeX delimiter {latex_delim!r} in docs/THIRD_PARTY_LICENSES.md"

    # Verify all relative Markdown links `[label](target)` resolve to existing repository files
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel_target = target.split("#", 1)[0]
        resolved = (LICENSE_DOC_PATH.parent / rel_target).resolve()
        assert resolved.exists(), (
            f"Broken relative link `{target}` in docs/THIRD_PARTY_LICENSES.md (resolved to {resolved})"
        )
