#!/usr/bin/env python3
"""
Zero-Backend Static Web Demo Bundle Builder (`scripts/build_static_demo.py`).

Generates a deterministic, zero-backend static web bundle (`dist/static_demo/` by default)
for `ebenezermoney.com` from `ebenezer/data/samples/demo_data.json` and the test-only settled
EOD archive (`tests/fixtures/real_eod_prices.json.gz`), executing inside an isolated
`tempfile.TemporaryDirectory` and guaranteeing zero `.db*`, `.sqlite*`, `.gz`, `.py`, `.pyc`,
or secret files in the output directory.

Local Build, Static Preview & Test Commands:

1. Full production bundle build (`dist/static_demo/` with all 15 single-axis Projections
   override levers):
       .venv/bin/python scripts/build_static_demo.py

2. Fast minimal bundle build (`--preset-mode minimal`, 5 representative levers for quick
   local UI iteration) and optional `--output-dir` / `--no-clean` flags:
       .venv/bin/python scripts/build_static_demo.py --preset-mode minimal
       .venv/bin/python scripts/build_static_demo.py --preset-mode minimal --output-dir /tmp/wc_demo --no-clean

3. Serve `dist/static_demo/` locally with zero backend via Python's stdlib static HTTP
   server and browse `/`, `/demo/`, `/self-hosted/`, `/guides/`, `/architecture/`, and `/demo/#about`:
       .venv/bin/python -m http.server 8090 --bind 127.0.0.1 --directory dist/static_demo
   Then open http://127.0.0.1:8090/ in your browser.

4. Run the automated hermetic unit and headless Chrome static-server E2E test suites locally
   across `N - 2` CPU cores:
       .venv/bin/pytest -n 6 --dist worksteal tests/test_static_demo_build.py tests/e2e/test_e2e_static_demo.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import date, datetime, timezone
from functools import lru_cache
import html
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.static_site_pages import (
    AUTHOR_LINKEDIN_URL,
    AUTHOR_NAME,
    CONTENT_PUBLISHED_DATE,
    DEFAULT_PUBLIC_SITE_ORIGIN,
    GITHUB_REPO_URL,
    GLAMA_MCP_SERVER_URL,
    OG_IMAGE_HEIGHT,
    OG_IMAGE_WIDTH,
    PRIMARY_SCENARIO_SLUG,
    TDM_POLICY_PATH,
    build_404_sections_html,
    build_architecture_sections_html,
    build_breadcrumb_node,
    build_compare_sections_html,
    build_concise_meta_description,
    build_concise_seo_title,
    build_fair_source_sections_html,
    build_guide_article_sections_html,
    build_guides_index_sections_html,
    build_guides_rss_xml,
    build_home_sections_html,
    build_legal_page_sections_html,
    build_mcp_sections_html,
    build_org_and_author_nodes,
    build_retirement_tax_sections_html,
    build_self_hosted_sections_html,
    build_static_demo_llms_txt,
    build_static_demo_redirects_txt,
    build_static_demo_robots_txt,
    build_static_demo_tdmrep_json,
    render_static_doc_page_html,
    sanitize_static_showcase_legal_doc,
    serialize_json_ld,
)

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Using `httpx` with `starlette\.testclient` is deprecated.*",
        category=Warning,
    )
    from fastapi.testclient import TestClient

from ebenezer.config import (
    APP_NAME,
    APP_VERSION,
    STATUTORY_TAX_MODEL_YEAR,
    get_bundle_package_dir,
)
from ebenezer.datafile_manager import get_datafiles_status_readonly, shift_sample_dates
from ebenezer.db.backup_io import import_backup_dict
from ebenezer.db.backup_validators import parse_strict_json_str
from ebenezer.db.buckets_and_history import compute_net_worth_history
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.db.profile_and_quotes import update_user_profile
from ebenezer.finance.decumulation_cache import BEN4D_HIGH_CACHE, STAGE1_HIGH_CACHE
from ebenezer.finance.historical_data import clear_historical_memory_cache
from ebenezer.guides_loader import list_guides
from ebenezer.legal_pages import LEGAL_PAGE_SLUGS
from ebenezer.main import app, build_runtime_config_payload, templates
from ebenezer.market_data import compute_market_price_freshness, ensure_market_data_seeded
from ebenezer.network_access import MASKED_PASSCODE_DISPLAY, STRICT_CONTENT_SECURITY_POLICY
from ebenezer.snapshot_sync import (
    build_complete_dashboard_payload,
    clear_dashboard_payload_cache,
)
from ebenezer.viz_config import (
    CONE_TOKENS,
    build_viz_config_payload,
    render_viz_css_vars,
)

DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "dist" / "static_demo"
VALID_PRESET_MODES: Tuple[str, ...] = ("full", "minimal")
PRE_RENDERED_SS_SWEEP_SLUGS: Tuple[str, ...] = (
    "medicare_conversion_window",
    "early_retiree_aca_bridge",
)

# Durable integer floor statement-coverage tiers verified via
# `pytest --cov=ebenezer` across non-E2E test suites.
VERIFIED_COVERAGE_TIERS: Dict[str, str] = {
    "overall": "90%+",
    "finance": "93%+",
    "dp_and_tax": "95%+",
    "api_and_db": "~90%",
    "importers": "87%+",
}


def _count_file_lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def _collect_pytest_count(resolved_root: Path) -> int:
    """Runs `pytest --collect-only -q` across `tests/` for an exact live repository test count."""
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
        "-W",
        "ignore::DeprecationWarning",
    ]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTEST_XDIST_WORKER", None)
    for k in (
        "EBENEZER_DATA_DIR",
        "EBENEZER_DB_PATH",
        "EBENEZER_SNAPSHOT_PATH",
    ):
        env.pop(k, None)
    proc = subprocess.run(
        cmd,
        cwd=str(resolved_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Repository test collection failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}"
        )
    match = re.search(r"(\d+)\s+tests?\s+collected", proc.stdout)
    if not match:
        raise RuntimeError(f"Could not parse test count from pytest output:\n{proc.stdout[-800:]}")
    return int(match.group(1))


@lru_cache(maxsize=4)
def _collect_release_metrics_cached(resolved_root_str: str) -> Tuple[Tuple[str, Any], ...]:
    root = Path(resolved_root_str)
    app_py = sorted(
        p for p in (root / "ebenezer").rglob("*.py") if "__pycache__" not in p.parts
    )
    finance_py = sorted(
        p for p in (root / "ebenezer" / "finance").glob("*.py") if "__pycache__" not in p.parts
    )
    db_py = sorted(
        p for p in (root / "ebenezer" / "db").glob("*.py") if "__pycache__" not in p.parts
    )
    js_files = sorted(
        p
        for p in (root / "ebenezer" / "static" / "js").rglob("*.js")
        if "vendor" not in p.parts
    )
    test_files = sorted(
        p for p in (root / "tests").rglob("test_*.py") if "__pycache__" not in p.parts
    )
    e2e_files = [p for p in test_files if "e2e" in p.parts]
    skill_files = sorted(
        p
        for p in (root / ".agents" / "skills").glob("*/SKILL.md")
        if not p.is_symlink() and not p.parent.is_symlink()
    )
    doc_files = sorted(
        p
        for p in (root / "docs").glob("*.md")
        if not p.name.endswith("_plan.md") and p.name != "issues.md"
    )
    sample_files = sorted((root / "ebenezer" / "data" / "samples").glob("*.json"))
    req_lock_path = root / "requirements.lock"
    if not req_lock_path.is_file():
        raise FileNotFoundError(f"Missing requirements.lock at {req_lock_path}")
    pinned_packages = [
        line.strip()
        for line in req_lock_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    test_count = _collect_pytest_count(root)
    metrics: Dict[str, Any] = {
        "app_py_files": len(app_py),
        "app_py_lines": sum(_count_file_lines(p) for p in app_py),
        "finance_py_files": len(finance_py),
        "finance_py_lines": sum(_count_file_lines(p) for p in finance_py),
        "db_py_files": len(db_py),
        "db_py_lines": sum(_count_file_lines(p) for p in db_py),
        "js_files": len(js_files),
        "js_lines": sum(_count_file_lines(p) for p in js_files),
        "test_files": len(test_files),
        "test_lines": sum(_count_file_lines(p) for p in test_files),
        "e2e_files": len(e2e_files),
        "test_count": test_count,
        "skill_count": len(skill_files),
        "docs_count": len(doc_files),
        "guide_count": len(list_guides()),
        "scenario_count": len(sample_files),
        "pinned_package_count": len(pinned_packages),
    }
    return tuple(metrics.items())


def collect_release_metrics(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Computes live public repository codebase, test, skill, and guide counts from `repo_root`."""
    resolved_root = Path(repo_root).resolve()
    result = dict(_collect_release_metrics_cached(str(resolved_root)))
    result["coverage_tiers"] = dict(VERIFIED_COVERAGE_TIERS)
    return result


_ISOLATED_ENV_KEYS: Tuple[str, ...] = (
    "EBENEZER_DATA_DIR",
    "EBENEZER_DB_PATH",
    "EBENEZER_SNAPSHOT_PATH",
    "EBENEZER_OFFLINE_MARKET_DATA",
    "EBENEZER_OFFLINE_EOD_PATH",
    "EBENEZER_DISABLE_BACKGROUND_POLLING",
    "EBENEZER_MULTI_FILE_ENABLED",
)

_FORBIDDEN_BUNDLE_SUFFIXES = frozenset(
    {".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".gz", ".py", ".pyc", ".pyo", ".zip"}
)
_FORBIDDEN_BUNDLE_FILENAMES = frozenset(
    {
        "secrets.json",
        "license.json",
        "ebenezer.lock",
        "runtime_instance.json",
        "network_config.json",
        "active_datafile.json",
    }
)

FULL_PROJECTION_OVERRIDES: Tuple[Dict[str, str], ...] = (
    {"optimization_goal": "self"},
    {"optimization_goal": "roth_bequest"},
    {"retirement_return_basis": "target_strategy"},
    {"retirement_return_basis": "sp500_buy_hold"},
    {"retirement_return_basis": "classic_60_40"},
    {"retirement_return_basis": "boglehead_3_fund"},
    {"retirement_return_basis": "permanent_portfolio"},
    {"return_haircut": "-1%"},
    {"return_haircut": "-2%"},
    {"return_haircut": "-10% rel"},
    {"return_haircut": "-20% rel"},
    {"return_haircut": "-30% rel"},
    {"retirement_planning_mode": "solve_age"},
    {"retirement_planning_mode": "solve_spend"},
    {"dp_precision": "high"},
)

MINIMAL_PROJECTION_OVERRIDES: Tuple[Dict[str, str], ...] = (
    {"optimization_goal": "self"},
    {"retirement_return_basis": "classic_60_40"},
    {"return_haircut": "-1%"},
    {"retirement_planning_mode": "solve_age"},
    {"retirement_planning_mode": "solve_spend"},
)

SECONDARY_MINIMAL_PROJECTION_OVERRIDES: Tuple[Dict[str, str], ...] = (
    {"optimization_goal": "self"},
    {"return_haircut": "-1%"},
)


CLOUDFLARE_INSIGHTS_SCRIPT_ORIGIN: str = "https://static.cloudflareinsights.com"
CLOUDFLARE_INSIGHTS_CONNECT_ORIGIN: str = "https://cloudflareinsights.com"


def build_static_demo_csp_header() -> str:
    """
    Returns the public `ebenezermoney.com` `_headers` Content-Security-Policy derived from
    `STRICT_CONTENT_SECURITY_POLICY`, permitting Cloudflare Web Analytics (`auto_install`)
    strictly on the public showcase site while leaving the local app CSP `'self'`-only.
    """
    directives: List[str] = []
    for raw_part in STRICT_CONTENT_SECURITY_POLICY.split(";"):
        part = raw_part.strip()
        if not part:
            continue
        lower = part.lower()
        if lower.startswith("script-src "):
            part = f"{part} {CLOUDFLARE_INSIGHTS_SCRIPT_ORIGIN}"
        elif lower.startswith("connect-src "):
            part = f"{part} {CLOUDFLARE_INSIGHTS_CONNECT_ORIGIN}"
        directives.append(part)
    return "; ".join(directives)


def build_static_demo_csp_meta() -> str:
    """
    Returns a W3C-valid `<meta http-equiv="Content-Security-Policy">` string derived from
    `build_static_demo_csp_header()` by omitting `frame-ancestors` (ignored with a browser
    console warning inside `<meta>` tags, while preserved in `_headers`).
    """
    directives = [
        part.strip()
        for part in build_static_demo_csp_header().split(";")
        if part.strip() and not part.strip().lower().startswith("frame-ancestors")
    ]
    return "; ".join(directives)


def _clear_all_in_memory_caches() -> None:
    clear_dashboard_payload_cache()
    clear_historical_memory_cache()
    STAGE1_HIGH_CACHE.cache_clear()
    BEN4D_HIGH_CACHE.cache_clear()


def _compute_range_window_dates_iso(range_key: str, end_iso_raw: str) -> Tuple[Optional[str], Optional[str]]:
    """Exact Python twin of `WC.portfolios.computeRangeWindowDates` in `port_state_and_helpers.js`."""
    end_iso = str(end_iso_raw or "")[:10]
    if not range_key or range_key == "max":
        return None, None
    match = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", end_iso)
    if not match:
        return None, None
    yr = int(match.group(1))
    mo = int(match.group(2))
    dy = int(match.group(3))
    yrs_back = {"1y": 1, "3y": 3, "5y": 5, "10y": 10}.get(range_key, 0)
    if yrs_back <= 0:
        return None, None
    target_yr = yr - yrs_back
    is_leap = target_yr % 4 == 0 and (target_yr % 100 != 0 or target_yr % 400 == 0)
    clamped_day = 28 if (mo == 2 and dy == 29 and not is_leap) else dy
    start_iso = f"{target_yr:04d}-{mo:02d}-{clamped_day:02d}"
    return start_iso, end_iso


def _canonical_override_query_key(override_dict: Dict[str, str]) -> str:
    return "&".join(f"{k}={override_dict[k]}" for k in sorted(override_dict))


def _override_slug_filename(override_dict: Dict[str, str]) -> str:
    raw = "__".join(f"{k}_{override_dict[k]}" for k in sorted(override_dict))
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.replace("%", "pct").replace("-", "neg")).strip("_").lower()
    return f"{slug}.json"


def _extract_projection_override_delta(payload: Dict[str, Any]) -> Dict[str, Any]:
    widgets = payload.get("widgets") or {}
    delta: Dict[str, Any] = {
        "solved_retirement_plan": payload.get("solved_retirement_plan"),
        "active_profile_overrides": payload.get("active_profile_overrides"),
        "retirement_basis": payload.get("retirement_basis"),
        "plan_assumptions": payload.get("plan_assumptions"),
        "widgets": {
            "lifecycle_telemetry": widgets.get("lifecycle_telemetry"),
            "monte_carlo_cones": widgets.get("monte_carlo_cones"),
            "decumulation_tax_projection": widgets.get("decumulation_tax_projection"),
        },
    }
    if "saved_ss_sweep" in payload:
        delta["saved_ss_sweep"] = payload.get("saved_ss_sweep")
    return delta


def _evaluate_projection_override_worker(
    args: Tuple[str, str, str, str, Dict[str, str]],
) -> Tuple[str, str, Dict[str, Any]]:
    temp_dir_str, db_path_str, offline_eod_str, anchor_now_iso, override_dict = args
    os.environ["EBENEZER_DATA_DIR"] = temp_dir_str
    os.environ["EBENEZER_DB_PATH"] = db_path_str
    os.environ["EBENEZER_SNAPSHOT_PATH"] = str(Path(temp_dir_str) / "dashboard_snapshot.json")
    os.environ["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
    os.environ["EBENEZER_OFFLINE_EOD_PATH"] = offline_eod_str
    os.environ["EBENEZER_DISABLE_BACKGROUND_POLLING"] = "1"

    anchor_dt = datetime.fromisoformat(anchor_now_iso)
    full_payload = build_complete_dashboard_payload(
        db_path=Path(db_path_str),
        profile_overrides=dict(override_dict),
        now_utc=anchor_dt,
    )
    qkey = _canonical_override_query_key(override_dict)
    fname = _override_slug_filename(override_dict)
    return qkey, fname, _extract_projection_override_delta(full_payload)


def _write_json_strict(target_path: Path, payload: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    parse_strict_json_str(serialized)
    target_path.write_text(serialized, encoding="utf-8")


def _write_text_file(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(content, encoding="utf-8")


def _copy_static_assets(src_static_dir: Path, dst_static_dir: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(src_static_dir):
        dirnames[:] = sorted(
            d for d in dirnames if d != "__pycache__" and not d.startswith(".")
        )
        rel_dir = Path(dirpath).relative_to(src_static_dir)
        out_dir = dst_static_dir / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            src_file = Path(dirpath) / fname
            suffix_l = src_file.suffix.lower()
            if suffix_l in _FORBIDDEN_BUNDLE_SUFFIXES:
                continue
            shutil.copy2(src_file, out_dir / fname)


def audit_static_demo_bundle(output_dir: Path) -> Dict[str, int]:
    """
    Walks `output_dir` after temporary SQLite teardown and fails fast with `RuntimeError`
    if any forbidden `.db*`, `.sqlite*`, `.gz`, `.py`, `.pyc`, or secret file exists, or if
    any `.json` file contains non-finite `NaN`/`Infinity` constants or malformed JSON.
    """
    if not output_dir.is_dir():
        raise RuntimeError(f"Static demo output directory does not exist: {output_dir}")

    total_files = 0
    json_files = 0
    csv_files = 0
    html_files = 0
    forbidden_hits: List[str] = []

    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        total_files += 1
        rel = path.relative_to(output_dir).as_posix()
        fname_lower = path.name.lower()
        suffix_lower = path.suffix.lower()

        if (
            fname_lower in _FORBIDDEN_BUNDLE_FILENAMES
            or (fname_lower.startswith("license") and suffix_lower == ".json")
            or suffix_lower in _FORBIDDEN_BUNDLE_SUFFIXES
            or ".db-" in fname_lower
            or ".sqlite" in fname_lower
        ):
            forbidden_hits.append(rel)
            continue

        if suffix_lower == ".json":
            json_files += 1
            try:
                parse_strict_json_str(path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"Invalid or non-finite JSON in static demo bundle ({rel}): {exc}") from exc
        elif suffix_lower == ".csv":
            csv_files += 1
            txt = path.read_text(encoding="utf-8")
            if not txt.strip():
                raise RuntimeError(f"Empty CSV export in static demo bundle: {rel}")
        elif suffix_lower == ".html":
            html_files += 1

    if forbidden_hits:
        raise RuntimeError(
            f"Forbidden database/source/secret artifacts found in static demo bundle: {forbidden_hits}"
        )
    return {
        "total_files": total_files,
        "json_files": json_files,
        "csv_files": csv_files,
        "html_files": html_files,
    }


class _RepoLastmodResolver:
    """
    Resolves truthful per-URL `YYYY-MM-DD` modification dates from Git commit history
    (or UTC file mtime for locally modified/untracked files). Returns `None` when `.git`
    is unavailable so sitemap generation never fabricates uniform dates.
    """

    def __init__(self, repo_root: Path) -> None:
        self._repo_root = repo_root.resolve()
        self._has_git = (self._repo_root / ".git").exists()
        self._dirty_rel_paths: set[str] = set()
        self._cache: Dict[str, Optional[str]] = {}
        if self._has_git:
            proc = subprocess.run(
                ["git", "status", "--porcelain", "-uall"],
                cwd=str(self._repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if len(line) < 4:
                        continue
                    raw_path = line[3:].strip()
                    if " -> " in raw_path:
                        raw_path = raw_path.split(" -> ", 1)[1].strip()
                    raw_path = raw_path.strip('"')
                    if raw_path:
                        self._dirty_rel_paths.add(raw_path)

    def _git_log_date(self, rel: str) -> Optional[str]:
        proc = subprocess.run(
            ["git", "log", "-1", "--format=%cs", "--", rel],
            cwd=str(self._repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        val = proc.stdout.strip() if proc.returncode == 0 else ""
        return val if re.fullmatch(r"\d{4}-\d{2}-\d{2}", val) else None

    def _path_date(self, path: Path) -> Optional[str]:
        if not self._has_git or not path.exists():
            return None
        try:
            rel = path.resolve().relative_to(self._repo_root).as_posix()
        except ValueError:
            return None
        if rel in self._cache:
            return self._cache[rel]
        dates: List[str] = []
        if path.is_dir():
            git_d = self._git_log_date(rel)
            if git_d:
                dates.append(git_d)
            prefix = f"{rel}/"
            for dirty_rel in self._dirty_rel_paths:
                if dirty_rel.startswith(prefix):
                    dirty_path = self._repo_root / dirty_rel
                    if dirty_path.is_file():
                        dates.append(
                            datetime.fromtimestamp(dirty_path.stat().st_mtime, tz=timezone.utc)
                            .date()
                            .isoformat()
                        )
        elif path.is_file():
            if rel in self._dirty_rel_paths:
                dates.append(
                    datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).date().isoformat()
                )
            else:
                git_d = self._git_log_date(rel)
                if git_d:
                    dates.append(git_d)
        resolved = max(dates) if dates else None
        self._cache[rel] = resolved
        return resolved

    def resolve(self, paths: Sequence[Path]) -> Optional[str]:
        if not self._has_git:
            return None
        dates: List[str] = []
        for p in paths:
            d = self._path_date(p)
            if d:
                dates.append(d)
        return max(dates) if dates else None


def _fetch_checked_json(client: TestClient, path: str) -> Any:
    resp = client.get(path)
    if resp.status_code != 200:
        raise RuntimeError(f"Static demo pre-render GET {path} failed with HTTP {resp.status_code}: {resp.text}")
    return parse_strict_json_str(resp.text)


def _fetch_checked_text(client: TestClient, path: str) -> str:
    resp = client.get(path)
    if resp.status_code != 200:
        raise RuntimeError(f"Static demo pre-render GET {path} failed with HTTP {resp.status_code}: {resp.text}")
    if not resp.text.strip():
        raise RuntimeError(f"Static demo pre-render GET {path} returned an empty body.")
    return resp.text


def _load_canonical_scenarios_meta(samples_dir: Path) -> List[Dict[str, Any]]:
    """Loads and sorts all bundled Stage 1–5 household sample scenarios by `meta.sort_order`."""
    entries: List[Dict[str, Any]] = []
    for path in sorted(samples_dir.glob("*.json")):
        raw = parse_strict_json_str(path.read_text(encoding="utf-8"))
        meta = raw.get("meta") if isinstance(raw, dict) else None
        meta_dict = meta if isinstance(meta, dict) else {}
        slug = str(meta_dict.get("name") or path.stem).strip()
        if not slug:
            continue
        entries.append(
            {
                "slug": slug,
                "path": path,
                "sort_order": int(meta_dict.get("sort_order") or 99),
                "title": str(meta_dict.get("title") or slug),
                "display_name": str(meta_dict.get("display_name") or f"Demo: {slug}"),
                "stage_badge": str(meta_dict.get("stage_badge") or ""),
                "household_summary": str(meta_dict.get("household_summary") or ""),
                "net_worth_summary": str(meta_dict.get("net_worth_summary") or ""),
                "description": str(meta_dict.get("description") or ""),
                "highlights": [str(h) for h in (meta_dict.get("highlights") or [])],
                "reference_date": str(meta_dict.get("reference_date") or "")[:10],
            }
        )
    entries.sort(key=lambda item: (int(item["sort_order"]), str(item["slug"])))
    if not any(e["slug"] == PRIMARY_SCENARIO_SLUG for e in entries):
        raise FileNotFoundError(f"Missing primary sample scenario {PRIMARY_SCENARIO_SLUG!r} in {samples_dir}")
    return entries


def _export_scenario_api_files(
    *,
    client: TestClient,
    db_path: Path,
    scenario_out_dir: Path,
    demo_snapshot: Dict[str, Any],
    shifted_demo: Dict[str, Any],
    anchor_iso: str,
    anchor_now_utc: datetime,
) -> List[str]:
    """Writes all per-scenario JSON and CSV endpoints for a single loaded scenario database."""
    sankey_by_period = (
        (demo_snapshot.get("widgets") or {})
        .get("cash_flow_run_rate", {})
        .get("sankey_by_period")
        or {}
    )
    for period_key in ("last_12m", "last_calendar_year", "ytd"):
        period_payload = sankey_by_period.get(period_key)
        if not isinstance(period_payload, dict):
            raise RuntimeError(f"Missing sankey_by_period[{period_key!r}] in demo_snapshot.")
        _write_json_strict(
            scenario_out_dir / "api" / "overview" / "sankey" / f"{period_key}.json",
            period_payload,
        )

    accounts_json = _fetch_checked_json(client, "/api/accounts")
    _write_json_strict(scenario_out_dir / "api" / "accounts.json", accounts_json)

    reg_state_json = _fetch_checked_json(client, "/api/accounts/register-state")
    _write_json_strict(
        scenario_out_dir / "api" / "accounts" / "register-state.json",
        reg_state_json,
    )

    portfolios_json = _fetch_checked_json(client, "/api/portfolios")
    _write_json_strict(scenario_out_dir / "api" / "portfolios.json", portfolios_json)

    expected_tx_count = len((shifted_demo.get("tables") or {}).get("transactions") or [])
    tx_json = _fetch_checked_json(
        client,
        "/api/transactions?include_superseded=true&include_closed=true&limit=5000&offset=0",
    )
    tx_rows = tx_json.get("transactions") or []
    if (
        expected_tx_count <= 0
        or tx_json.get("truncated") is not False
        or len(tx_rows) != expected_tx_count
    ):
        raise RuntimeError(
            f"Expected {expected_tx_count} untruncated demo transactions, got count={len(tx_rows)}, "
            f"truncated={tx_json.get('truncated')!r}."
        )
    tx_json["superseded_transaction_count"] = sum(
        1
        for r in tx_rows
        if str(r.get("reconcile_status") or "active") == "superseded"
    )
    tx_json["as_of_date"] = anchor_iso
    _write_json_strict(scenario_out_dir / "api" / "transactions.json", tx_json)

    backup_export = _fetch_checked_json(client, "/api/backup/export")
    _write_json_strict(scenario_out_dir / "api" / "backup" / "export.json", backup_export)

    nw_history = compute_net_worth_history(db_path=db_path, now_utc=anchor_now_utc)
    _write_json_strict(scenario_out_dir / "api" / "overview" / "net-worth-history.json", nw_history)

    portfolio_list = (
        portfolios_json.get("portfolios")
        if isinstance(portfolios_json, dict)
        else portfolios_json
    ) or []
    portfolio_ids = [str(p["id"]) for p in portfolio_list if p.get("id")]
    if "primary" not in portfolio_ids:
        portfolio_ids.insert(0, "primary")

    portfolios_data_map = demo_snapshot.get("portfolios_data") or {}
    for pid in portfolio_ids:
        trades_payload = _fetch_checked_json(client, f"/api/portfolio/trades?portfolio_id={pid}")
        _write_json_strict(
            scenario_out_dir / "api" / "portfolio" / "trades" / f"{pid}.json",
            trades_payload,
        )
        if pid == "primary":
            _write_json_strict(
                scenario_out_dir / "api" / "portfolio" / "trades.json",
                trades_payload,
            )

        bt_max = _fetch_checked_json(client, f"/api/portfolio/backtest?portfolio_id={pid}")
        _write_json_strict(
            scenario_out_dir / "api" / "portfolio" / "backtest" / pid / "max.json",
            bt_max,
        )
        end_iso = str(
            ((portfolios_data_map.get(pid) or {}).get("sample_basis_badge") or {}).get("end_date")
            or bt_max.get("end_date")
            or anchor_iso
        )[:10]
        for rk in ("1y", "3y", "5y", "10y"):
            win_start, win_end = _compute_range_window_dates_iso(rk, end_iso)
            if not win_start or not win_end:
                raise RuntimeError(
                    f"Failed to compute {rk} backtest window for portfolio {pid} (end={end_iso})."
                )
            bt_rk = _fetch_checked_json(
                client,
                f"/api/portfolio/backtest?portfolio_id={pid}&start={win_start}&end={win_end}",
            )
            _write_json_strict(
                scenario_out_dir / "api" / "portfolio" / "backtest" / pid / f"{rk}.json",
                bt_rk,
            )

        pos_csv = _fetch_checked_text(client, f"/api/export/positions.csv?portfolio_id={pid}")
        _write_text_file(scenario_out_dir / "api" / "export" / f"positions_{pid}.csv", pos_csv)

    all_pos_csv = _fetch_checked_text(client, "/api/export/positions.csv")
    _write_text_file(scenario_out_dir / "api" / "export" / "positions.csv", all_pos_csv)

    tx_csv = _fetch_checked_text(
        client,
        "/api/export/transactions.csv?include_superseded=false&include_closed=true",
    )
    _write_text_file(scenario_out_dir / "api" / "export" / "transactions.csv", tx_csv)

    for tax_mode in ("optimal", "no_conversions"):
        for dollars_mode in ("real", "nominal"):
            proj_csv = _fetch_checked_text(
                client,
                f"/api/export/projections-schedule.csv?tax_mode={tax_mode}&dollars_mode={dollars_mode}",
            )
            _write_text_file(
                scenario_out_dir
                / "api"
                / "export"
                / f"projections-schedule_{tax_mode}_{dollars_mode}.csv",
                proj_csv,
            )

    for wi_mode in ("fixed_both", "solve_age", "solve_spend"):
        wi_resp = client.post(
            "/api/projections/what-if",
            json={"retirement_planning_mode": wi_mode},
            headers={"Origin": "http://testserver"},
        )
        if wi_resp.status_code != 200:
            raise RuntimeError(
                f"What-If pre-render ({wi_mode}) failed with HTTP {wi_resp.status_code}: {wi_resp.text}"
            )
        wi_json = parse_strict_json_str(wi_resp.text)
        _write_json_strict(
            scenario_out_dir / "api" / "projections" / "what_if" / f"{wi_mode}.json",
            wi_json,
        )

    if any(getattr(route, "path", "") == "/api/projections/ss-sweep" for route in app.routes):
        ss_sweep_json = _fetch_checked_json(client, "/api/projections/ss-sweep")
        _write_json_strict(
            scenario_out_dir / "api" / "projections" / "ss-sweep.json",
            ss_sweep_json,
        )

    return portfolio_ids


def _run_prerendered_ss_sweep_for_db(
    *,
    db_path: Path,
    anchor_now_utc: datetime,
    ss_sweep_workers: int,
) -> None:
    """Pre-computes and persists the 9 × 9 Social Security claiming sweep on full demo builds."""
    from ebenezer.finance.ss_claiming_sweep import run_ss_claiming_sweep_sync

    sweep_sig = inspect.signature(run_ss_claiming_sweep_sync)
    sweep_params = sweep_sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sweep_params.values()
    )
    sweep_kwargs: Dict[str, Any] = {"db_path": db_path}
    if "persist" in sweep_params or accepts_var_kw:
        sweep_kwargs["persist"] = True
    if "max_workers" in sweep_params or accepts_var_kw:
        sweep_kwargs["max_workers"] = (
            1
            if multiprocessing.current_process().daemon
            else max(1, int(ss_sweep_workers))
        )
    if "now_utc" in sweep_params:
        sweep_kwargs["now_utc"] = anchor_now_utc
    run_ss_claiming_sweep_sync(**sweep_kwargs)


def _build_secondary_scenario_worker(
    args: Tuple[
        str,
        str,
        str,
        str,
        str,
        str,
        List[Dict[str, str]],
        List[Dict[str, str]],
        str,
        int,
    ],
) -> Dict[str, Any]:
    (
        slug,
        display_name,
        sample_path_str,
        offline_eod_str,
        scenario_out_str,
        anchor_iso,
        all_df_files,
        override_specs,
        preset_mode,
        ss_sweep_workers,
    ) = args
    scenario_out_dir = Path(scenario_out_str)
    scenario_out_dir.mkdir(parents=True, exist_ok=True)
    anchor_now_utc = datetime.fromisoformat(f"{anchor_iso}T23:00:00+00:00").astimezone(timezone.utc)
    anchor_now_iso = anchor_now_utc.isoformat()

    with tempfile.TemporaryDirectory(prefix=f"wc_static_scen_{slug}_") as tmp_str:
        temp_dir = Path(tmp_str).resolve()
        files_dir = temp_dir / "files"
        files_dir.mkdir(parents=True, exist_ok=True)
        db_path = files_dir / f"{slug}.db"

        os.environ["EBENEZER_DATA_DIR"] = str(temp_dir)
        os.environ["EBENEZER_DB_PATH"] = str(db_path)
        os.environ["EBENEZER_SNAPSHOT_PATH"] = str(temp_dir / "dashboard_snapshot.json")
        os.environ["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
        os.environ["EBENEZER_OFFLINE_EOD_PATH"] = offline_eod_str
        os.environ["EBENEZER_DISABLE_BACKGROUND_POLLING"] = "1"
        os.environ.pop("EBENEZER_MULTI_FILE_ENABLED", None)

        _clear_all_in_memory_caches()
        raw_sample = parse_strict_json_str(Path(sample_path_str).read_text(encoding="utf-8"))
        init_database(db_path=db_path)
        ensure_market_data_seeded(db_path=db_path)
        shifted = shift_sample_dates(copy.deepcopy(raw_sample), today=date.fromisoformat(anchor_iso))
        import_backup_dict(shifted, db_path=db_path, import_mode="replace")
        ensure_market_data_seeded(db_path=db_path)
        update_user_profile(
            {
                "intraday_poll_interval": "Manual",
                "onboarding_completed": True,
                "profile_configured": True,
                "gdrive_sync_path": "",
            },
            db_path=db_path,
        )
        with get_db_connection(db_path=db_path, write=True) as wconn:
            wconn.execute(
                """
                UPDATE system_state
                SET last_market_poll_at = ?, last_projection_poll_at = ?
                WHERE id = 1
                """,
                (anchor_now_iso, anchor_now_iso),
            )
        (temp_dir / "active_datafile.json").write_text(
            json.dumps({"active_slug": slug, "files": all_df_files}, indent=2),
            encoding="utf-8",
        )
        if preset_mode == "full" and slug in PRE_RENDERED_SS_SWEEP_SLUGS:
            _clear_all_in_memory_caches()
            _run_prerendered_ss_sweep_for_db(
                db_path=db_path,
                anchor_now_utc=anchor_now_utc,
                ss_sweep_workers=ss_sweep_workers,
            )
        _clear_all_in_memory_caches()
        snapshot = build_complete_dashboard_payload(db_path=db_path, now_utc=anchor_now_utc)
        snapshot["datafiles"] = {
            "multi_file_enabled": True,
            "active_slug": slug,
            "active_display_name": display_name,
            "files": all_df_files,
        }
        if isinstance(snapshot.get("app"), dict):
            snapshot["app"]["generated_at"] = anchor_now_iso
            snapshot["app"]["domain"] = ""
        _write_json_strict(scenario_out_dir / "demo_snapshot.json", snapshot)

        with TestClient(app) as client:
            portfolio_ids = _export_scenario_api_files(
                client=client,
                db_path=db_path,
                scenario_out_dir=scenario_out_dir,
                demo_snapshot=snapshot,
                shifted_demo=shifted,
                anchor_iso=anchor_iso,
                anchor_now_utc=anchor_now_utc,
            )

        manifest_overrides: Dict[str, str] = {}
        for ovr in override_specs:
            full_ovr = build_complete_dashboard_payload(
                db_path=db_path,
                profile_overrides=dict(ovr),
                now_utc=anchor_now_utc,
            )
            qkey = _canonical_override_query_key(ovr)
            fname = _override_slug_filename(ovr)
            _write_json_strict(
                scenario_out_dir / "api" / "projections" / "overrides" / fname,
                _extract_projection_override_delta(full_ovr),
            )
            manifest_overrides[qkey] = fname

        _write_json_strict(
            scenario_out_dir / "api" / "projections" / "manifest.json",
            {
                "preset_mode": preset_mode,
                "anchor_date": anchor_iso,
                "overrides": manifest_overrides,
            },
        )
        return {"slug": slug, "portfolio_ids": portfolio_ids, "override_count": len(manifest_overrides)}


def build_static_demo(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    preset_mode: str = "full",
    clean: bool = True,
    site_url: str = "",
) -> Dict[str, Any]:
    """
    Builds the complete zero-backend 6-scenario static web showcase bundle at `output_dir`.
    """
    if preset_mode not in VALID_PRESET_MODES:
        raise ValueError(f"preset_mode must be one of {VALID_PRESET_MODES}, got {preset_mode!r}.")

    resolved_output = Path(output_dir).resolve()
    bundle_pkg_dir = get_bundle_package_dir()
    samples_dir = bundle_pkg_dir / "data" / "samples"
    scenarios_meta = _load_canonical_scenarios_meta(samples_dir)
    primary_meta = next(s for s in scenarios_meta if s["slug"] == PRIMARY_SCENARIO_SLUG)
    demo_sample_path = Path(primary_meta["path"])
    offline_eod_path = REPO_ROOT / "tests" / "fixtures" / "real_eod_prices.json.gz"
    if not offline_eod_path.is_file():
        raise FileNotFoundError(f"Missing offline EOD fixture archive: {offline_eod_path}")

    saved_env: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in _ISOLATED_ENV_KEYS}
    _clear_all_in_memory_caches()

    try:
        if clean and resolved_output.exists():
            shutil.rmtree(resolved_output)
        resolved_output.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="eb_static_demo_") as tmp_str:
            temp_dir = Path(tmp_str).resolve()
            files_dir = temp_dir / "files"
            files_dir.mkdir(parents=True, exist_ok=True)
            db_path = files_dir / f"{PRIMARY_SCENARIO_SLUG}.db"
            snapshot_path = temp_dir / "dashboard_snapshot.json"

            os.environ["EBENEZER_DATA_DIR"] = str(temp_dir)
            os.environ["EBENEZER_DB_PATH"] = str(db_path)
            os.environ["EBENEZER_SNAPSHOT_PATH"] = str(snapshot_path)
            os.environ["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
            os.environ["EBENEZER_OFFLINE_EOD_PATH"] = str(offline_eod_path)
            os.environ["EBENEZER_DISABLE_BACKGROUND_POLLING"] = "1"
            os.environ.pop("EBENEZER_MULTI_FILE_ENABLED", None)

            raw_demo_dict = parse_strict_json_str(demo_sample_path.read_text(encoding="utf-8"))
            init_database(db_path=db_path)
            ensure_market_data_seeded(db_path=db_path)

            freshness_probe = compute_market_price_freshness(db_path=db_path)
            max_eod_iso = str(freshness_probe.get("latest_eod_date") or "")[:10]
            if not max_eod_iso:
                raise RuntimeError("Offline EOD seed produced an empty latest_eod_date.")

            ref_date_iso = str((raw_demo_dict.get("meta") or {}).get("reference_date") or "")[:10]
            anchor_candidates = [d for d in (ref_date_iso, max_eod_iso) if d]
            anchor_iso = min(anchor_candidates)
            anchor_now_utc = datetime.fromisoformat(f"{anchor_iso}T23:00:00+00:00").astimezone(
                timezone.utc
            )
            anchor_now_iso = anchor_now_utc.isoformat()

            all_df_files: List[Dict[str, str]] = [
                {
                    "slug": str(s["slug"]),
                    "display_name": str(s["display_name"]),
                    "created_at": anchor_now_iso,
                    "updated_at": anchor_now_iso,
                }
                for s in scenarios_meta
            ]

            shifted_demo = shift_sample_dates(
                copy.deepcopy(raw_demo_dict),
                today=date.fromisoformat(anchor_iso),
            )
            import_backup_dict(shifted_demo, db_path=db_path, import_mode="replace")
            ensure_market_data_seeded(db_path=db_path)
            update_user_profile(
                {
                    "intraday_poll_interval": "Manual",
                    "onboarding_completed": True,
                    "profile_configured": True,
                    "gdrive_sync_path": "",
                },
                db_path=db_path,
            )

            with get_db_connection(db_path=db_path, write=True) as wconn:
                wconn.execute(
                    """
                    UPDATE system_state
                    SET last_market_poll_at = ?, last_projection_poll_at = ?
                    WHERE id = 1
                    """,
                    (anchor_now_iso, anchor_now_iso),
                )

            (temp_dir / "active_datafile.json").write_text(
                json.dumps({"active_slug": PRIMARY_SCENARIO_SLUG, "files": all_df_files}, indent=2),
                encoding="utf-8",
            )

            _clear_all_in_memory_caches()
            df_status = get_datafiles_status_readonly()
            if df_status.get("active_slug") != PRIMARY_SCENARIO_SLUG:
                raise RuntimeError(f"Expected active_slug=={PRIMARY_SCENARIO_SLUG!r}, got {df_status!r}")
            df_status["multi_file_enabled"] = True
            df_status["files"] = all_df_files
            df_status["active_display_name"] = str(primary_meta["display_name"])

            demo_snapshot = build_complete_dashboard_payload(
                db_path=db_path,
                now_utc=anchor_now_utc,
            )
            demo_snapshot["datafiles"] = df_status
            if isinstance(demo_snapshot.get("app"), dict):
                demo_snapshot["app"]["generated_at"] = anchor_now_iso
                demo_snapshot["app"]["domain"] = ""

            _write_json_strict(resolved_output / "demo_snapshot.json", demo_snapshot)
            sys.stderr.write(f"[static-demo] Built primary scenario '{PRIMARY_SCENARIO_SLUG}'\n")
            sys.stderr.flush()

            runtime_cfg = build_runtime_config_payload(mode="static_demo")
            runtime_cfg["static_demo_scenarios"] = [str(s["slug"]) for s in scenarios_meta]
            if isinstance(runtime_cfg.get("legal_pages"), dict):
                runtime_cfg["legal_pages"] = {
                    slug: sanitize_static_showcase_legal_doc(doc)
                    if isinstance(doc, dict)
                    else doc
                    for slug, doc in runtime_cfg["legal_pages"].items()
                }
            viz_cfg = build_viz_config_payload()
            viz_css = render_viz_css_vars()
            csp_meta = build_static_demo_csp_meta()

            _write_json_strict(resolved_output / "api" / "runtime-config.json", runtime_cfg)
            _write_json_strict(resolved_output / "api" / "viz-config.json", viz_cfg)
            _write_json_strict(
                resolved_output / "api" / "network-access.json",
                {
                    "bind_mode": "loopback",
                    "active_bind_mode": "loopback",
                    "active_bind_host": "127.0.0.1",
                    "active_port": 8080,
                    "restart_required": False,
                    "passcode_masked": MASKED_PASSCODE_DISPLAY,
                    "tailscale_ip": None,
                    "tailscale_url": None,
                    "lan_ip": None,
                    "lan_url": None,
                    "server_control": {
                        "managed_by_desktop": False,
                        "is_local_request": False,
                        "can_restart": False,
                        "can_stop": False,
                        "can_view_logs": False,
                        "diagnostic_log_path": "~/.ebenezer/logs/ebenezer.log",
                        "server_boot_id": "static-demo",
                        "mcp_setup": None,
                    },
                },
            )
            _write_json_strict(
                resolved_output / "api" / "scenarios.json",
                {
                    "default_slug": PRIMARY_SCENARIO_SLUG,
                    "scenarios": [
                        {
                            "slug": str(s["slug"]),
                            "title": str(s["title"]),
                            "display_name": str(s["display_name"]),
                            "stage_badge": str(s["stage_badge"]),
                            "household_summary": str(s["household_summary"]),
                            "net_worth_summary": str(s["net_worth_summary"]),
                            "description": str(s["description"]),
                            "highlights": list(s["highlights"]),
                            "snapshot_path": (
                                "demo_snapshot.json"
                                if s["slug"] == PRIMARY_SCENARIO_SLUG
                                else f"scenarios/{s['slug']}/demo_snapshot.json"
                            ),
                        }
                        for s in scenarios_meta
                    ],
                },
            )

            with TestClient(app) as client:
                portfolio_ids = _export_scenario_api_files(
                    client=client,
                    db_path=db_path,
                    scenario_out_dir=resolved_output,
                    demo_snapshot=demo_snapshot,
                    shifted_demo=shifted_demo,
                    anchor_iso=anchor_iso,
                    anchor_now_utc=anchor_now_utc,
                )

                guides_catalog = _fetch_checked_json(client, "/api/guides")
                _write_json_strict(resolved_output / "api" / "guides.json", guides_catalog)
                expected_guide_slugs = [str(g["slug"]) for g in list_guides()]
                guide_details_by_slug: Dict[str, Dict[str, Any]] = {}
                for g_slug in expected_guide_slugs:
                    guide_detail = _fetch_checked_json(client, f"/api/guides/{g_slug}")
                    guide_details_by_slug[g_slug] = guide_detail
                    _write_json_strict(
                        resolved_output / "api" / "guides" / f"{g_slug}.json",
                        guide_detail,
                    )

                legal_catalog = _fetch_checked_json(client, "/api/legal")
                _write_json_strict(resolved_output / "api" / "legal.json", legal_catalog)
                for l_slug in LEGAL_PAGE_SLUGS:
                    legal_detail = sanitize_static_showcase_legal_doc(
                        _fetch_checked_json(client, f"/api/legal/{l_slug}")
                    )
                    _write_json_strict(
                        resolved_output / "api" / "legal" / f"{l_slug}.json",
                        legal_detail,
                    )

                samples_catalog = _fetch_checked_json(client, "/api/samples")
                _write_json_strict(resolved_output / "api" / "samples.json", samples_catalog)
                sample_items = (
                    samples_catalog.get("samples")
                    if isinstance(samples_catalog, dict)
                    else samples_catalog
                ) or []
                for s_item in sample_items:
                    s_name = str(s_item.get("name") or s_item.get("slug") or "").strip()
                    if not s_name:
                        continue
                    sample_payload = _fetch_checked_json(client, f"/api/samples/{s_name}")
                    _write_json_strict(
                        resolved_output / "api" / "samples" / f"{s_name}.json",
                        sample_payload,
                    )

            override_specs: Sequence[Dict[str, str]] = (
                FULL_PROJECTION_OVERRIDES
                if preset_mode == "full"
                else MINIMAL_PROJECTION_OVERRIDES
            )
            worker_tasks: List[Tuple[str, str, str, str, Dict[str, str]]] = [
                (
                    str(temp_dir),
                    str(db_path),
                    str(offline_eod_path),
                    anchor_now_iso,
                    dict(ovr),
                )
                for ovr in override_specs
            ]
            core_budget = (
                2
                if os.environ.get("PYTEST_XDIST_WORKER")
                else (
                    max(1, os.cpu_count() or 2)
                    if os.environ.get("CI")
                    else max(1, (os.cpu_count() or 4) - 2)
                )
            )
            max_workers = min(len(worker_tasks), core_budget)
            sys.stderr.write(
                f"[static-demo] Evaluating {len(worker_tasks)} primary overrides (workers={max_workers})\n"
            )
            sys.stderr.flush()
            manifest_overrides: Dict[str, str] = {}
            if max_workers <= 1:
                results = [_evaluate_projection_override_worker(t) for t in worker_tasks]
            else:
                with ProcessPoolExecutor(max_workers=max_workers) as pool:
                    results = list(pool.map(_evaluate_projection_override_worker, worker_tasks))

            for qkey, fname, delta_payload in results:
                _write_json_strict(
                    resolved_output / "api" / "projections" / "overrides" / fname,
                    delta_payload,
                )
                manifest_overrides[qkey] = fname

            _write_json_strict(
                resolved_output / "api" / "projections" / "manifest.json",
                {
                    "preset_mode": preset_mode,
                    "anchor_date": anchor_iso,
                    "overrides": manifest_overrides,
                },
            )
            sys.stderr.write(
                f"[static-demo] Built {len(manifest_overrides)} primary overrides; building secondary scenarios\n"
            )
            sys.stderr.flush()

            secondary_override_specs = [
                dict(o)
                for o in (
                    MINIMAL_PROJECTION_OVERRIDES
                    if preset_mode == "full"
                    else SECONDARY_MINIMAL_PROJECTION_OVERRIDES
                )
            ]
            secondary_tasks = [
                (
                    str(s["slug"]),
                    str(s["display_name"]),
                    str(s["path"]),
                    str(offline_eod_path),
                    str(resolved_output / "scenarios" / str(s["slug"])),
                    anchor_iso,
                    all_df_files,
                    secondary_override_specs,
                    preset_mode,
                    core_budget,
                )
                for s in scenarios_meta
                if s["slug"] != PRIMARY_SCENARIO_SLUG
            ]
            if preset_mode == "full":
                parent_sweep_tasks = [
                    st for st in secondary_tasks if st[0] in PRE_RENDERED_SS_SWEEP_SLUGS
                ]
                pooled_secondary_tasks = [
                    st for st in secondary_tasks if st[0] not in PRE_RENDERED_SS_SWEEP_SLUGS
                ]
                for st in parent_sweep_tasks:
                    _build_secondary_scenario_worker(st)
                    # Restore primary scenario env vars before next step
                    os.environ["EBENEZER_DATA_DIR"] = str(temp_dir)
                    os.environ["EBENEZER_DB_PATH"] = str(db_path)
                    os.environ["EBENEZER_SNAPSHOT_PATH"] = str(snapshot_path)
            else:
                pooled_secondary_tasks = secondary_tasks

            sec_workers = min(len(pooled_secondary_tasks), core_budget)
            if sec_workers <= 1:
                for st in pooled_secondary_tasks:
                    _build_secondary_scenario_worker(st)
                    os.environ["EBENEZER_DATA_DIR"] = str(temp_dir)
                    os.environ["EBENEZER_DB_PATH"] = str(db_path)
                    os.environ["EBENEZER_SNAPSHOT_PATH"] = str(snapshot_path)
            elif pooled_secondary_tasks:
                with ProcessPoolExecutor(max_workers=sec_workers) as pool:
                    list(pool.map(_build_secondary_scenario_worker, pooled_secondary_tasks))

            src_static_dir = bundle_pkg_dir / "static"
            _copy_static_assets(src_static_dir, resolved_output / "static")
            screenshots_src_dir = REPO_ROOT / "scripts" / "static_assets" / "screenshots"
            if not screenshots_src_dir.is_dir():
                raise FileNotFoundError(f"Missing static showcase screenshots directory: {screenshots_src_dir}")
            for req_shot in (
                "projections-cone.webp",
                "projections-cone.png",
                "portfolios-backtest.webp",
                "portfolios-backtest.png",
                "accounts-register.webp",
                "accounts-register.png",
            ):
                if not (screenshots_src_dir / req_shot).is_file():
                    raise FileNotFoundError(
                        f"Missing required static showcase screenshot: {screenshots_src_dir / req_shot}"
                    )
            _copy_static_assets(screenshots_src_dir, resolved_output / "static" / "screenshots")
            favicon_src = src_static_dir / "brand" / "favicon.ico"
            if not favicon_src.is_file():
                raise FileNotFoundError(f"Missing generated brand favicon: {favicon_src}")
            shutil.copy2(favicon_src, resolved_output / "favicon.ico")

            clean_site_url = str(site_url or "").strip().rstrip("/")
            effective_origin = clean_site_url or DEFAULT_PUBLIC_SITE_ORIGIN
            tdm_policy_full_url = f"{effective_origin}{TDM_POLICY_PATH}"

            headers_content = (
                "/*\n"
                f"  Content-Security-Policy: {build_static_demo_csp_header()}\n"
                "  X-Content-Type-Options: nosniff\n"
                "  X-Frame-Options: DENY\n"
                "  Referrer-Policy: strict-origin-when-cross-origin\n"
                "\n"
                "https://ebenezermoney.pages.dev/*\n"
                "  X-Robots-Tag: noindex, nofollow\n"
                "\n"
                "https://*.ebenezermoney.pages.dev/*\n"
                "  X-Robots-Tag: noindex, nofollow\n"
                "\n"
                "/static/vendor/*\n"
                "  Cache-Control: public, max-age=2592000, stale-while-revalidate=86400\n"
                "\n"
                "/static/brand/*\n"
                "  Cache-Control: public, max-age=604800, stale-while-revalidate=86400\n"
                "\n"
                "/static/screenshots/*\n"
                "  Cache-Control: public, max-age=604800, stale-while-revalidate=86400\n"
                "\n"
                "/guides/*\n"
                "  TDM-Reservation: 1\n"
                f"  TDM-Policy: {tdm_policy_full_url}\n"
                "\n"
                "/.well-known/tdmrep.json\n"
                "  X-Robots-Tag: noindex\n"
                "  Cache-Control: public, max-age=86400\n"
                "\n"
                "/api/*\n"
                "  X-Robots-Tag: noindex\n"
                "\n"
                "/scenarios/*\n"
                "  X-Robots-Tag: noindex\n"
                "\n"
                "/demo_snapshot.json\n"
                "  X-Robots-Tag: noindex\n"
            )
            _write_text_file(resolved_output / "_headers", headers_content)
            _write_text_file(resolved_output / "_redirects", build_static_demo_redirects_txt())

            release_metrics = collect_release_metrics(repo_root=REPO_ROOT)

            theme_color = CONE_TOKENS["p50_median"]
            runtime_json = json.dumps(
                runtime_cfg, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("</", "<\\/")
            viz_json = json.dumps(
                viz_cfg, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("</", "<\\/")

            org_author_nodes = build_org_and_author_nodes(effective_origin)
            og_image_object = {
                "@type": "ImageObject",
                "url": f"{effective_origin}/static/brand/og-image.png",
                "width": OG_IMAGE_WIDTH,
                "height": OG_IMAGE_HEIGHT,
            }
            modified_iso = max(CONTENT_PUBLISHED_DATE, anchor_iso)
            lastmod_resolver = _RepoLastmodResolver(REPO_ROOT)
            route_lastmod_iso: Dict[str, Optional[str]] = {}
            showcase_builder_sources: Tuple[Path, ...] = (
                REPO_ROOT / "scripts" / "static_site_pages.py",
                REPO_ROOT / "scripts" / "build_static_demo.py",
            )
            demo_sources: Tuple[Path, ...] = (
                REPO_ROOT / "ebenezer" / "templates" / "index.html",
                REPO_ROOT / "ebenezer" / "static" / "js" / "eb_static_demo.js",
                REPO_ROOT / "ebenezer" / "data" / "samples",
            )
            legal_data_dir = REPO_ROOT / "ebenezer" / "data" / "legal"
            guides_data_dir = REPO_ROOT / "ebenezer" / "data" / "guides"

            def _page_dates(route: str, source_paths: Sequence[Path]) -> Tuple[Optional[str], str, str]:
                lm_iso = lastmod_resolver.resolve(source_paths)
                route_lastmod_iso[route] = lm_iso
                eff_mod = lm_iso or modified_iso
                eff_pub = min(CONTENT_PUBLISHED_DATE, eff_mod)
                return lm_iso, f"{eff_pub}T00:00:00Z", f"{eff_mod}T00:00:00Z"

            _page_dates("/demo/", demo_sources)
            _, marketing_pub_dt_iso, marketing_mod_dt_iso = _page_dates("/", showcase_builder_sources)
            for _m_route in (
                "/self-hosted/",
                "/compare/",
                "/retirement-tax-planner/",
                "/guides/",
                "/architecture/",
            ):
                route_lastmod_iso[_m_route] = route_lastmod_iso["/"]

            demo_json_ld = serialize_json_ld(
                {
                    "@context": "https://schema.org",
                    "@graph": [
                        *org_author_nodes,
                        {
                            "@type": "WebApplication",
                            "@id": f"{effective_origin}/demo/#webapp",
                            "name": f"{APP_NAME} — Live Interactive Demo",
                            "url": f"{effective_origin}/demo/",
                            "description": (
                                "Zero-signup browser demo of Ebenezer Money: offline-capable, local-first Python & SQLite "
                                "personal finance register, portfolio backtester, and US retirement tax simulator."
                            ),
                            "applicationCategory": "FinanceApplication",
                            "operatingSystem": "Any (Web Browser)",
                            "browserRequirements": "Requires a modern JavaScript-enabled browser",
                            "isAccessibleForFree": True,
                            "inLanguage": "en-US",
                            "image": og_image_object,
                            "isBasedOn": {"@id": f"{effective_origin}/#software"},
                            "softwareVersion": APP_VERSION,
                            "author": {"@id": f"{effective_origin}/#author"},
                            "publisher": {"@id": f"{effective_origin}/#organization"},
                            "offers": {
                                "@type": "Offer",
                                "price": "0",
                                "priceCurrency": "USD",
                            },
                        },
                        build_breadcrumb_node(
                            effective_origin,
                            [("Home", "/"), ("Live Demo", "/demo/")],
                        ),
                    ],
                }
            )
            # Keep `/demo/index.html` well under Googlebot's 2 MB HTML crawl cutoff by hydrating
            # `/demo_snapshot.json` (or `?scenario=<slug>`) asynchronously instead of inlining 2.9 MB.
            demo_index_html = templates.env.get_template("index.html").render(
                initial_payload_json="{}",
                runtime_config_json=runtime_json,
                viz_css_vars=viz_css,
                viz_config_json=viz_json,
                theme_color=theme_color,
                tax_model_year=STATUTORY_TAX_MODEL_YEAR,
                app_version=APP_VERSION,
                static_demo_csp_meta=csp_meta,
                static_canonical_url=f"{effective_origin}/demo/",
                static_og_image_url=f"{effective_origin}/static/brand/og-image.png",
                static_json_ld_json=demo_json_ld,
            )
            _write_text_file(resolved_output / "demo" / "index.html", demo_index_html)

            home_desc = (
                "Free, local-first Python & SQLite personal finance, portfolio backtester & "
                "US retirement tax app — verified by 2,400+ automated tests, no subscription."
            )
            home_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "WebSite",
                        "@id": f"{effective_origin}/#website",
                        "name": APP_NAME,
                        "url": f"{effective_origin}/",
                        "description": home_desc,
                        "inLanguage": "en-US",
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    {
                        "@type": "SoftwareApplication",
                        "@id": f"{effective_origin}/#software",
                        "name": APP_NAME,
                        "applicationCategory": "FinanceApplication",
                        "applicationSubCategory": "Local-First Personal Finance, Self-Hosted Accounting, Retirement Tax Planning",
                        "operatingSystem": "macOS, Windows, Linux, Docker",
                        "softwareRequirements": "Python 3.12+ or Docker",
                        "softwareVersion": APP_VERSION,
                        "isAccessibleForFree": True,
                        "inLanguage": "en-US",
                        "license": f"{effective_origin}/terms/",
                        "codeRepository": GITHUB_REPO_URL,
                        "downloadUrl": GITHUB_REPO_URL,
                        "sameAs": [GITHUB_REPO_URL, GLAMA_MCP_SERVER_URL],
                        "softwareHelp": f"{effective_origin}/self-hosted/",
                        "url": f"{effective_origin}/",
                        "image": og_image_object,
                        "description": home_desc,
                        "keywords": (
                            "local-first personal finance, self-hosted personal finance, offline personal finance software, "
                            "mcp-server, model-context-protocol, local read-only MCP server, "
                            "roth-conversion, portfolio-backtesting, tax-calculator, monte-carlo-simulation, "
                            "fire, ofx, simplefin, "
                            "social security claiming calculator, joint social security and roth conversion optimizer, "
                            "spousal and survivor social security tax, "
                            "source-available fair source personal finance, extensible python sqlite register, no subscription retirement planner, "
                            "docker tailscale finance app, OBBBA Roth conversion calculator, "
                            "Quicken alternative, Moneydance alternative, Boldin alternative, ProjectionLab alternative, Actual Budget alternative"
                        ),
                        "featureList": [
                            "Local-first, offline-capable SQLite household register with zero cloud accounts",
                            "Local read-only stdio MCP server (model-context-protocol, mcp-server) with 21 tools, 31 resources, 7 prompts, isolated sandboxes, and privacy redaction",
                            "Self-hosted Docker Compose and Tailscale private-network support",
                            "Read-only CSV/TSV, OFX/QFX, Quicken, Moneydance, and SimpleFIN Bridge imports",
                            "Portfolio tracking and empirical Next-Day Open trend rule backtesting (Buy & Hold, MA, SMA, MMA)",
                            "US retirement tax and Two-Stage Bellman DP Roth conversion simulator (OBBBA, ACA, IRMAA, RMDs, Rule 72(t))",
                            "Joint 9 × 9 Social Security claiming age sweep (Ages 62–70, all 81 couple pairs) coupled with Bellman DP Roth conversions, pre-65 ACA health credits, 2-year Medicare IRMAA lookbacks, SSA 50% spousal top-ups, and Single survivor tax brackets",
                            "Free Fair Source (FSL-1.1-ALv2 -> Apache 2.0 after 2 years) Python codebase on GitHub with automated test suite",
                        ],
                        "author": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                        "offers": {
                            "@type": "Offer",
                            "price": "0",
                            "priceCurrency": "USD",
                            "availability": "https://schema.org/InStock",
                            "url": GITHUB_REPO_URL,
                        },
                    },
                ],
            }
            home_html = render_static_doc_page_html(
                page_title="Local-First, Self-Hosted Personal Finance",
                page_description=home_desc,
                current_page="home",
                body_sections_html=build_home_sections_html(
                    scenarios_meta,
                    release_metrics=release_metrics,
                ),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/",
                json_ld_payload=home_json_ld,
                include_top_banner=False,
            )
            _write_text_file(resolved_output / "index.html", home_html)

            about_desc = (
                f"About {APP_NAME} and founder {AUTHOR_NAME}: local-first, self-hosted personal finance "
                "engineering, 64-bit Python verification standards, and methodology."
            )
            about_crumbs = [("Home", "/"), ("About", "/about/")]
            _, about_pub_dt_iso, about_mod_dt_iso = _page_dates("/about/", (legal_data_dir / "about.md",))
            about_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "AboutPage",
                        "@id": f"{effective_origin}/about/#webpage",
                        "name": f"About {APP_NAME}",
                        "url": f"{effective_origin}/about/",
                        "description": about_desc,
                        "inLanguage": "en-US",
                        "datePublished": about_pub_dt_iso,
                        "dateModified": about_mod_dt_iso,
                        "mainEntity": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    build_breadcrumb_node(effective_origin, about_crumbs),
                ],
            }
            about_html = render_static_doc_page_html(
                page_title=f"About {AUTHOR_NAME} & Methodology",
                page_description=about_desc,
                current_page="about",
                body_sections_html=build_legal_page_sections_html("about"),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/about/",
                json_ld_payload=about_json_ld,
                breadcrumbs=about_crumbs,
            )
            _write_text_file(resolved_output / "about" / "index.html", about_html)

            legal_static_specs: Tuple[Tuple[str, str, str, str], ...] = (
                (
                    "privacy",
                    "Privacy Policy",
                    "Privacy Policy: 100% Local SQLite Storage",
                    "Ebenezer Money privacy policy: 100% local SQLite storage, zero cloud account databases, zero tracking cookies, and read-only statement imports.",
                ),
                (
                    "terms",
                    "Terms & License",
                    "Terms & Fair Source FSL-1.1-ALv2 License",
                    "Ebenezer Money Terms & Fair Source FSL-1.1-ALv2 License: free personal, household & educational use, Git customization, and Apache 2.0 conversion in 2 yrs.",
                ),
                (
                    "disclaimer",
                    "Disclaimer",
                    "Educational Software Disclaimer",
                    "Educational disclaimer for Ebenezer Money: local household organization and mathematical simulation software only, not financial, legal, or tax advice.",
                ),
            )
            for l_slug, l_crumb, l_title, l_desc in legal_static_specs:
                l_path = f"/{l_slug}/"
                _, l_pub_dt_iso, l_mod_dt_iso = _page_dates(l_path, (legal_data_dir / f"{l_slug}.md",))
                l_crumbs = [("Home", "/"), (l_crumb, l_path)]
                l_json_ld: Dict[str, Any] = {
                    "@context": "https://schema.org",
                    "@graph": [
                        *org_author_nodes,
                        {
                            "@type": "WebPage",
                            "@id": f"{effective_origin}{l_path}#webpage",
                            "name": f"{l_title} — {APP_NAME}",
                            "url": f"{effective_origin}{l_path}",
                            "description": l_desc,
                            "inLanguage": "en-US",
                            "datePublished": l_pub_dt_iso,
                            "dateModified": l_mod_dt_iso,
                            "about": {"@id": f"{effective_origin}/#software"},
                            "publisher": {"@id": f"{effective_origin}/#organization"},
                        },
                        build_breadcrumb_node(effective_origin, l_crumbs),
                    ],
                }
                l_html = render_static_doc_page_html(
                    page_title=l_title,
                    page_description=l_desc,
                    current_page=l_slug,
                    body_sections_html=build_legal_page_sections_html(l_slug),
                    viz_css_vars=viz_css,
                    theme_color=theme_color,
                    csp_meta=csp_meta,
                    site_url=clean_site_url,
                    canonical_path=l_path,
                    json_ld_payload=l_json_ld,
                    breadcrumbs=l_crumbs,
                )
                _write_text_file(resolved_output / l_slug / "index.html", l_html)

            self_hosted_desc = (
                "Run local-first, offline personal finance on macOS, Windows, Linux, Docker, or a home NAS "
                "over Tailscale. Read-only OFX, CSV & SimpleFIN into SQLite."
            )
            self_hosted_crumbs = [("Home", "/"), ("Self-Hosted", "/self-hosted/")]
            self_hosted_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "WebPage",
                        "@id": f"{effective_origin}/self-hosted/#webpage",
                        "name": f"Self-Hosted Docker & Offline SQLite Finance — {APP_NAME}",
                        "url": f"{effective_origin}/self-hosted/",
                        "description": self_hosted_desc,
                        "inLanguage": "en-US",
                        "datePublished": marketing_pub_dt_iso,
                        "dateModified": marketing_mod_dt_iso,
                        "about": {"@id": f"{effective_origin}/#software"},
                        "author": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    build_breadcrumb_node(effective_origin, self_hosted_crumbs),
                ],
            }
            self_hosted_html = render_static_doc_page_html(
                page_title="Self-Hosted Docker & Offline SQLite Finance",
                page_description=self_hosted_desc,
                current_page="self_hosted",
                body_sections_html=build_self_hosted_sections_html(
                    release_metrics=release_metrics,
                ),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/self-hosted/",
                json_ld_payload=self_hosted_json_ld,
                breadcrumbs=self_hosted_crumbs,
            )
            _write_text_file(resolved_output / "self-hosted" / "index.html", self_hosted_html)

            compare_desc = (
                "Dated comparison of Ebenezer Money against Quicken, Moneydance, Boldin, ProjectionLab, "
                "Actual Budget, Firefly III, GnuCash & Beancount — no subscription."
            )
            compare_crumbs = [("Home", "/"), ("Compare Alternatives", "/compare/")]
            compare_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "WebPage",
                        "@id": f"{effective_origin}/compare/#webpage",
                        "name": f"Compare vs. Quicken, Boldin & Actual Budget — {APP_NAME}",
                        "url": f"{effective_origin}/compare/",
                        "description": compare_desc,
                        "inLanguage": "en-US",
                        "datePublished": marketing_pub_dt_iso,
                        "dateModified": marketing_mod_dt_iso,
                        "about": {"@id": f"{effective_origin}/#software"},
                        "author": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    build_breadcrumb_node(effective_origin, compare_crumbs),
                ],
            }
            compare_html = render_static_doc_page_html(
                page_title="Compare vs. Quicken, Boldin & Actual Budget",
                page_description=compare_desc,
                current_page="compare",
                body_sections_html=build_compare_sections_html(
                    release_metrics=release_metrics,
                ),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/compare/",
                json_ld_payload=compare_json_ld,
                breadcrumbs=compare_crumbs,
            )
            _write_text_file(resolved_output / "compare" / "index.html", compare_html)

            retirement_tax_desc = (
                f"Local US retirement tax simulator ({VERIFIED_COVERAGE_TIERS['dp_and_tax']} test coverage): "
                "Roth conversions, Social Security claiming, OBBBA brackets, ACA cliffs, Medicare IRMAA & RMDs."
            )
            retirement_tax_crumbs = [("Home", "/"), ("Retirement Tax & Backtester", "/retirement-tax-planner/")]
            retirement_tax_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "WebPage",
                        "@id": f"{effective_origin}/retirement-tax-planner/#webpage",
                        "name": f"US Roth Conversion & Retirement Tax App — {APP_NAME}",
                        "url": f"{effective_origin}/retirement-tax-planner/",
                        "description": retirement_tax_desc,
                        "inLanguage": "en-US",
                        "datePublished": marketing_pub_dt_iso,
                        "dateModified": marketing_mod_dt_iso,
                        "about": {"@id": f"{effective_origin}/#software"},
                        "author": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    build_breadcrumb_node(effective_origin, retirement_tax_crumbs),
                ],
            }
            retirement_tax_html = render_static_doc_page_html(
                page_title="US Roth Conversion & Retirement Tax App",
                page_description=retirement_tax_desc,
                current_page="retirement_tax",
                body_sections_html=build_retirement_tax_sections_html(
                    scenarios_meta,
                    release_metrics=release_metrics,
                ),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/retirement-tax-planner/",
                json_ld_payload=retirement_tax_json_ld,
                breadcrumbs=retirement_tax_crumbs,
            )
            _write_text_file(
                resolved_output / "retirement-tax-planner" / "index.html",
                retirement_tax_html,
            )

            tracks_list = (
                guides_catalog.get("tracks") if isinstance(guides_catalog, dict) else []
            ) or []
            guides_list = (
                guides_catalog.get("guides") if isinstance(guides_catalog, dict) else []
            ) or []
            guide_count = len(guides_list)
            guides_index_desc = (
                f"{guide_count} plain-English personal finance and retirement guides with interactive historical charts "
                "covering saving, SWR, Roth conversions, ACA, IRMAA, and bonds."
            )
            guides_crumbs = [("Home", "/"), ("Financial Guides", "/guides/")]
            guides_index_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "CollectionPage",
                        "@id": f"{effective_origin}/guides/#collection",
                        "name": f"{APP_NAME} Financial Guides",
                        "url": f"{effective_origin}/guides/",
                        "description": guides_index_desc,
                        "inLanguage": "en-US",
                        "author": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    build_breadcrumb_node(effective_origin, guides_crumbs),
                ],
            }
            guides_index_html = render_static_doc_page_html(
                page_title=f"{guide_count} Personal Finance & Retirement Guides",
                page_description=guides_index_desc,
                current_page="guides",
                body_sections_html=build_guides_index_sections_html(tracks_list, guides_list),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/guides/",
                json_ld_payload=guides_index_json_ld,
                breadcrumbs=guides_crumbs,
            )
            _write_text_file(resolved_output / "guides" / "index.html", guides_index_html)

            track_order_map = {str(t.get("track_id") or ""): int(t.get("track_order") or 99) for t in tracks_list}
            ordered_guides = sorted(
                guides_list,
                key=lambda g: (
                    track_order_map.get(str(g.get("track_id") or ""), 99),
                    int(g.get("order") or 0),
                    str(g.get("slug") or ""),
                ),
            )
            guide_lastmod_by_slug: Dict[str, str] = {}
            guide_dates_by_slug: Dict[str, Tuple[str, str]] = {}
            for g_meta in ordered_guides:
                g_slug_key = str(g_meta.get("slug") or "")
                if not g_slug_key:
                    continue
                g_lm_iso, g_pub_dt, g_mod_dt = _page_dates(
                    f"/guides/{g_slug_key}/",
                    (guides_data_dir / g_slug_key,),
                )
                if g_lm_iso:
                    guide_lastmod_by_slug[g_slug_key] = g_lm_iso
                guide_dates_by_slug[g_slug_key] = (g_pub_dt, g_mod_dt)
            _write_text_file(
                resolved_output / "guides" / "feed.xml",
                build_guides_rss_xml(
                    effective_origin,
                    ordered_guides,
                    modified_iso,
                    guide_lastmod_by_slug=guide_lastmod_by_slug,
                ),
            )
            for idx_g, g_meta in enumerate(ordered_guides):
                g_slug = str(g_meta.get("slug") or "")
                g_detail = guide_details_by_slug.get(g_slug)
                if not isinstance(g_detail, dict):
                    continue
                g_pub_dt_iso, g_mod_dt_iso = guide_dates_by_slug.get(
                    g_slug,
                    (marketing_pub_dt_iso, marketing_mod_dt_iso),
                )
                prev_g = ordered_guides[idx_g - 1] if idx_g > 0 else None
                next_g = ordered_guides[idx_g + 1] if idx_g + 1 < len(ordered_guides) else None
                g_title = str(g_detail.get("title") or g_slug)
                g_raw_desc = str(g_detail.get("summary") or f"Ebenezer Money financial guide: {g_slug}")
                g_seo_full_title = build_concise_seo_title(g_title, slug=g_slug)
                g_seo_desc = build_concise_meta_description(g_raw_desc, slug=g_slug)
                g_track_title = str(g_detail.get("track_title") or "Financial Guides")
                g_mins = max(1, int(g_detail.get("reading_minutes") or 5))
                g_keywords = [
                    str(kw).strip()
                    for kw in (g_detail.get("keywords") or [])
                    if str(kw).strip()
                ]
                g_word_count = len(str(g_detail.get("body_markdown") or "").split())
                g_path = f"/guides/{g_slug}/"
                g_url = f"{effective_origin}{g_path}"
                g_crumbs = [
                    ("Home", "/"),
                    ("Financial Guides", "/guides/"),
                    (g_title, g_path),
                ]
                article_node: Dict[str, Any] = {
                    "@type": "Article",
                    "@id": f"{g_url}#article",
                    "headline": g_title,
                    "description": g_seo_desc,
                    "url": g_url,
                    "mainEntityOfPage": {"@type": "WebPage", "@id": g_url},
                    "image": og_image_object,
                    "articleSection": g_track_title,
                    "wordCount": g_word_count,
                    "timeRequired": f"PT{g_mins}M",
                    "isAccessibleForFree": True,
                    "datePublished": g_pub_dt_iso,
                    "dateModified": g_mod_dt_iso,
                    "inLanguage": "en-US",
                    "about": {"@id": f"{effective_origin}/#software"},
                    "author": {"@id": f"{effective_origin}/#author"},
                    "publisher": {"@id": f"{effective_origin}/#organization"},
                }
                if g_keywords:
                    article_node["keywords"] = ", ".join(g_keywords)
                guide_json_ld: Dict[str, Any] = {
                    "@context": "https://schema.org",
                    "@graph": [
                        *org_author_nodes,
                        article_node,
                        build_breadcrumb_node(effective_origin, g_crumbs),
                    ],
                }
                charts_json_str = json.dumps(
                    g_detail.get("charts") or {},
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ).replace("</", "<\\/")
                guide_scripts_tail = (
                    f'\n  <script id="viz-config-data" type="application/json">{viz_json}</script>'
                    f'\n  <script id="static-guide-charts-data" type="application/json">{charts_json_str}</script>'
                    '\n  <script src="/static/vendor/plotly.min.js" defer fetchpriority="low"></script>'
                    '\n  <script src="/static/js/eb_static_guide_charts.js" defer></script>'
                )
                guide_page_html = render_static_doc_page_html(
                    page_title=g_title,
                    full_title_override=g_seo_full_title,
                    page_description=g_seo_desc,
                    current_page="guides",
                    body_sections_html=build_guide_article_sections_html(g_detail, prev_g, next_g),
                    viz_css_vars=viz_css,
                    theme_color=theme_color,
                    csp_meta=csp_meta,
                    site_url=clean_site_url,
                    canonical_path=g_path,
                    og_type="article",
                    article_meta={
                        "author_url": AUTHOR_LINKEDIN_URL,
                        "section": g_track_title,
                        "published_time": g_pub_dt_iso,
                        "modified_time": g_mod_dt_iso,
                    },
                    json_ld_payload=guide_json_ld,
                    extra_body_tail_html=guide_scripts_tail,
                    breadcrumbs=g_crumbs,
                )
                _write_text_file(resolved_output / "guides" / g_slug / "index.html", guide_page_html)

            arch_desc = (
                "Local-first Python & SQLite architecture, Fair Source FSL-1.1-ALv2 code, Two-Stage "
                f"Bellman DP tax solver & {release_metrics['test_count']:,} automated tests."
            )
            arch_crumbs = [("Home", "/"), ("Architecture", "/architecture/")]
            arch_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "TechArticle",
                        "@id": f"{effective_origin}/architecture/#article",
                        "headline": f"{APP_NAME} — Self-Hosted Architecture, Bellman DP & Code Test Coverage",
                        "description": arch_desc,
                        "url": f"{effective_origin}/architecture/",
                        "mainEntityOfPage": {"@type": "WebPage", "@id": f"{effective_origin}/architecture/"},
                        "image": og_image_object,
                        "inLanguage": "en-US",
                        "datePublished": marketing_pub_dt_iso,
                        "dateModified": marketing_mod_dt_iso,
                        "about": {"@id": f"{effective_origin}/#software"},
                        "author": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    build_breadcrumb_node(effective_origin, arch_crumbs),
                ],
            }
            arch_html = render_static_doc_page_html(
                page_title=f"Python & SQLite Architecture & {release_metrics['test_count']:,} Tests",
                page_description=arch_desc,
                current_page="architecture",
                body_sections_html=build_architecture_sections_html(
                    scenarios_meta,
                    release_metrics=release_metrics,
                ),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/architecture/",
                json_ld_payload=arch_json_ld,
                breadcrumbs=arch_crumbs,
            )
            _write_text_file(resolved_output / "architecture" / "index.html", arch_html)

            fair_desc = (
                "Why Ebenezer Money LLC publishes its local Python and SQLite personal finance and "
                "U.S. retirement tax software under Fair Source (FSL-1.1-ALv2)."
            )
            fair_crumbs = [("Home", "/"), ("Fair Source", "/fair-source/")]
            _, fair_pub_dt_iso, fair_mod_dt_iso = _page_dates(
                "/fair-source/",
                (REPO_ROOT / "LICENSE", REPO_ROOT / "scripts" / "static_site_pages.py"),
            )
            fair_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "Article",
                        "@id": f"{effective_origin}/fair-source/#article",
                        "headline": "Why Ebenezer Money Is Fair Source (FSL-1.1-ALv2)",
                        "description": fair_desc,
                        "url": f"{effective_origin}/fair-source/",
                        "mainEntityOfPage": {"@type": "WebPage", "@id": f"{effective_origin}/fair-source/"},
                        "image": og_image_object,
                        "inLanguage": "en-US",
                        "isAccessibleForFree": True,
                        "datePublished": fair_pub_dt_iso,
                        "dateModified": fair_mod_dt_iso,
                        "about": {"@id": f"{effective_origin}/#software"},
                        "author": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    build_breadcrumb_node(effective_origin, fair_crumbs),
                ],
            }
            fair_html = render_static_doc_page_html(
                page_title="Why Ebenezer Money Is Fair Source (FSL-1.1)",
                page_description=fair_desc,
                current_page="fair_source",
                body_sections_html=build_fair_source_sections_html(release_metrics),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/fair-source/",
                og_type="article",
                article_meta={
                    "author_url": AUTHOR_LINKEDIN_URL,
                    "section": "Fair Source Licensing",
                    "published_time": fair_pub_dt_iso,
                    "modified_time": fair_mod_dt_iso,
                },
                json_ld_payload=fair_json_ld,
                breadcrumbs=fair_crumbs,
            )
            _write_text_file(resolved_output / "fair-source" / "index.html", fair_html)

            mcp_desc = (
                "Local personal finance & US retirement tax MCP server (21 tools, SQLite, zero cloud "
                "uploads) for Claude, Gemini, Codex, Cursor & Ollama. Try on Glama."
            )
            mcp_crumbs = [("Home", "/"), ("MCP Server", "/mcp/")]
            _, mcp_pub_dt_iso, mcp_mod_dt_iso = _page_dates(
                "/mcp/",
                (
                    REPO_ROOT / "docs" / "MCP_SERVER_SPEC.md",
                    REPO_ROOT / "server.json",
                    REPO_ROOT / "scripts" / "static_site_pages.py",
                ),
            )
            mcp_json_ld: Dict[str, Any] = {
                "@context": "https://schema.org",
                "@graph": [
                    *org_author_nodes,
                    {
                        "@type": "TechArticle",
                        "@id": f"{effective_origin}/mcp/#article",
                        "headline": f"{APP_NAME} — Personal Finance & US Retirement Tax MCP Server",
                        "description": mcp_desc,
                        "url": f"{effective_origin}/mcp/",
                        "mainEntityOfPage": {"@type": "WebPage", "@id": f"{effective_origin}/mcp/"},
                        "image": og_image_object,
                        "inLanguage": "en-US",
                        "isAccessibleForFree": True,
                        "datePublished": mcp_pub_dt_iso,
                        "dateModified": mcp_mod_dt_iso,
                        "about": {"@id": f"{effective_origin}/#software"},
                        "author": {"@id": f"{effective_origin}/#author"},
                        "publisher": {"@id": f"{effective_origin}/#organization"},
                    },
                    build_breadcrumb_node(effective_origin, mcp_crumbs),
                ],
            }
            mcp_html = render_static_doc_page_html(
                page_title="Personal Finance & Retirement Tax MCP",
                page_description=mcp_desc,
                current_page="mcp",
                body_sections_html=build_mcp_sections_html(release_metrics),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/mcp/",
                og_type="article",
                article_meta={
                    "author_url": AUTHOR_LINKEDIN_URL,
                    "section": "Model Context Protocol",
                    "published_time": mcp_pub_dt_iso,
                    "modified_time": mcp_mod_dt_iso,
                },
                json_ld_payload=mcp_json_ld,
                breadcrumbs=mcp_crumbs,
            )
            _write_text_file(resolved_output / "mcp" / "index.html", mcp_html)

            # Emit real 404.html so Cloudflare Pages returns HTTP 404 (not SPA-fallback Soft 404 HTTP 200).
            not_found_html = render_static_doc_page_html(
                page_title="Page Not Found",
                page_description="The requested page could not be found on Ebenezer Money.",
                current_page="not_found",
                body_sections_html=build_404_sections_html(),
                viz_css_vars=viz_css,
                theme_color=theme_color,
                csp_meta=csp_meta,
                site_url=clean_site_url,
                canonical_path="/404.html",
                include_top_banner=False,
                robots_meta="noindex, follow",
                include_canonical=False,
            )
            _write_text_file(resolved_output / "404.html", not_found_html)

            _write_text_file(
                resolved_output / "llms.txt",
                build_static_demo_llms_txt(effective_origin, release_metrics, tracks_list, ordered_guides),
            )

            if clean_site_url:
                sitemap_routes = [
                    "/",
                    "/demo/",
                    "/self-hosted/",
                    "/compare/",
                    "/retirement-tax-planner/",
                    "/architecture/",
                    "/mcp/",
                    "/fair-source/",
                    "/about/",
                    "/guides/",
                    *[f"/guides/{str(g.get('slug') or '')}/" for g in ordered_guides if g.get("slug")],
                    "/privacy/",
                    "/terms/",
                    "/disclaimer/",
                ]
                sitemap_url_lines: List[str] = []
                for route in sitemap_routes:
                    loc_esc = html.escape(clean_site_url + route, quote=True)
                    lm_iso = route_lastmod_iso.get(route)
                    if lm_iso:
                        sitemap_url_lines.append(
                            f"  <url><loc>{loc_esc}</loc><lastmod>{lm_iso}</lastmod></url>"
                        )
                    else:
                        sitemap_url_lines.append(f"  <url><loc>{loc_esc}</loc></url>")
                sitemap_urls = "\n".join(sitemap_url_lines)
                sitemap_xml = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                    f"{sitemap_urls}\n"
                    "</urlset>\n"
                )
                _write_text_file(resolved_output / "sitemap.xml", sitemap_xml)
            _write_text_file(resolved_output / "robots.txt", build_static_demo_robots_txt(clean_site_url))
            _write_text_file(
                resolved_output / ".well-known" / "tdmrep.json",
                build_static_demo_tdmrep_json(clean_site_url),
            )

        audit_stats = audit_static_demo_bundle(resolved_output)
        return {
            "output_dir": str(resolved_output),
            "preset_mode": preset_mode,
            "anchor_date": anchor_iso,
            "scenario_slugs": [str(s["slug"]) for s in scenarios_meta],
            "override_count": len(manifest_overrides),
            "portfolio_ids": portfolio_ids,
            "guide_count": len(expected_guide_slugs),
            "test_count": release_metrics["test_count"],
            **audit_stats,
        }
    finally:
        for key, prev_val in saved_env.items():
            if prev_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev_val
        _clear_all_in_memory_caches()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the zero-backend static web demo bundle for ebenezermoney.com."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for the static demo bundle (default: dist/static_demo).",
    )
    parser.add_argument(
        "--preset-mode",
        choices=VALID_PRESET_MODES,
        default="full",
        help="Projection override preset coverage ('full' = all 15 single-axis levers; 'minimal' = 5 fast levers).",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not wipe output-dir before writing static assets.",
    )
    parser.add_argument(
        "--site-url",
        default=DEFAULT_PUBLIC_SITE_ORIGIN,
        help=(
            f"Canonical public origin (defaults to {DEFAULT_PUBLIC_SITE_ORIGIN}; pass '' to omit sitemap.xml "
            "and Sitemap directive in robots.txt)."
        ),
    )
    parsed = parser.parse_args(argv)
    summary = build_static_demo(
        output_dir=parsed.output_dir,
        preset_mode=parsed.preset_mode,
        clean=not bool(parsed.no_clean),
        site_url=str(parsed.site_url or ""),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
