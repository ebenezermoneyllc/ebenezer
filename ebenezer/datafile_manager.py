"""
Multi-datafile SQLite manager for Ebenezer Money.

Manages named SQLite WAL data files under `<data_dir>/files/<slug>.db` with atomic
metadata persistence in `<data_dir>/active_datafile.json`, hot WAL duplication via
`sqlite3.Connection.backup()`, and fast market price seeding via SQLite `ATTACH DATABASE`.
"""

from contextlib import closing, nullcontext
import copy
from datetime import date, timedelta
import json
import math
import numbers
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

from ebenezer.config import (
    DEFAULT_USER_TIMEZONE,
    PRIMARY_PORTFOLIO_ID,
    PRIMARY_PORTFOLIO_NAME,
    get_bundle_package_dir,
    get_default_data_dir,
)
from ebenezer.db.backup_io import export_backup_dict, import_backup_dict
from ebenezer.db.categories_and_payees import has_customized_category_rules_in_conn
from ebenezer.db.ss_sweep_repository import get_saved_ss_sweeps, upsert_ss_sweep_record
from ebenezer.db.connection import (
    DB_WRITE_LOCK,
    DatabaseVersionError,
    bump_state_revision,
    compute_raw_statement_fingerprint,
    compute_transaction_fingerprint,
    get_db_connection,
    init_database,
    is_mcp_readonly_mode,
    mcp_demo_write_scope,
    utc_now_iso,
)
from ebenezer.finance.date_utils import (
    add_years_clamped,
    user_today,
    validate_user_timezone,
)
from ebenezer.secrets_store import (
    SECRETS_FILENAME,
    atomic_write_private_bytes,
    atomic_write_private_text,
    clear_simplefin_access_url,
    ensure_parent_directory_for_private_file,
    ensure_private_directory,
    harden_private_file_permissions,
    harden_sqlite_file_permissions,
)

DATAFILES_SUBDIR: str = "files"
ACTIVE_DATAFILE_METADATA_FILENAME: str = "active_datafile.json"

DEFAULT_DATAFILE_SLUG: str = "my_household"
DEFAULT_DATAFILE_DISPLAY_NAME: str = "My Household"
DEMO_DATAFILE_SLUG: str = "demo_household"
DEMO_DATAFILE_DISPLAY_NAME: str = "Demo: Mid-Career Family"

MAX_DATAFILE_NAME_LENGTH: int = 80
MAX_DATAFILE_SLUG_LENGTH: int = 64

_SLUG_RE = re.compile(r"\A[a-z0-9][a-z0-9_-]{0,63}\Z", re.ASCII)
_SAMPLE_NAME_RE = re.compile(r"\A[a-z0-9_]{1,64}\Z", re.ASCII)

BUNDLED_SAMPLE_NAMES: Tuple[str, ...] = (
    "demo_data",
    "starter_debt_paydown",
    "pre_retirement_catchup",
    "early_retiree_aca_bridge",
    "medicare_conversion_window",
    "rmd_and_inherited_ira",
)


def is_demo_datafile_slug(slug: str) -> bool:
    """Returns `True` for `'demo_household'` and any `'demo_<sample>'` scenario datafile."""
    return isinstance(slug, str) and (slug == DEMO_DATAFILE_SLUG or slug.startswith("demo_"))


def demo_datafile_slug_for_sample(sample_name: str) -> str:
    """Maps a bundled sample name (`'demo'`, `'demo_data'`, or `<sample>`) to its isolated `'demo_*'` slug."""
    if isinstance(sample_name, bool) or not isinstance(sample_name, str):
        raise ValueError("Sample name must be a non-empty string.")
    clean = sample_name.strip()
    if clean in ("demo", "demo_data"):
        return DEMO_DATAFILE_SLUG
    if not _SAMPLE_NAME_RE.match(clean):
        raise ValueError(
            f"Invalid sample_name {sample_name!r}. Expected 1-64 lowercase alphanumeric or underscore characters."
        )
    slug = f"demo_{clean}"
    if not _SLUG_RE.match(slug):
        raise ValueError(f"Derived demo datafile slug '{slug}' exceeds {MAX_DATAFILE_SLUG_LENGTH} characters.")
    return slug


def list_bundled_samples(samples_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Lists bundled `ebenezer_backup_v1` sample datasets from `ebenezer/data/samples/*.json`
    (or `samples_dir` override), sorted by `(sort_order, name)`.
    """
    eff_dir = Path(samples_dir) if samples_dir is not None else (get_bundle_package_dir() / "data" / "samples")
    samples: List[Dict[str, Any]] = []
    for path in sorted(eff_dir.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        parsed = json.loads(path.read_text(encoding="utf-8"))
        raw_meta = parsed.get("meta") if isinstance(parsed, dict) else {}
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        raw_hl = meta.get("highlights")
        highlights = (
            [str(h).strip() for h in raw_hl if str(h).strip()]
            if isinstance(raw_hl, list)
            else ([str(raw_hl).strip()] if raw_hl and str(raw_hl).strip() else [])
        )
        samples.append(
            {
                "name": path.stem,
                "datafile_slug": demo_datafile_slug_for_sample(path.stem),
                "display_name": str(meta.get("display_name") or path.stem),
                "title": str(meta.get("title") or meta.get("display_name") or path.stem),
                "stage_badge": str(meta.get("stage_badge") or ""),
                "household_summary": str(meta.get("household_summary") or ""),
                "net_worth_summary": str(meta.get("net_worth_summary") or ""),
                "highlights": highlights,
                "description": str(meta.get("description") or ""),
                "sort_order": int(meta.get("sort_order", 999)),
                "reference_date": meta.get("reference_date"),
            }
        )
    samples.sort(key=lambda s: (int(s["sort_order"]), str(s["name"])))
    return samples


def load_bundled_sample_dict(
    sample_or_slug: str,
    samples_dir: Optional[Path] = None,
    *,
    allow_demo_aliases: bool = True,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Resolves and loads a bundled sample JSON by `<sample_name>` (plus `'demo'`,
    `'demo_household'`, and `'demo_<sample_name>'` when `allow_demo_aliases=True`),
    enforcing strict directory containment and returning `(clean_sample_name, target_demo_slug, parsed_dict)`.
    """
    if isinstance(sample_or_slug, bool) or not isinstance(sample_or_slug, str):
        raise ValueError("Sample name must be a non-empty string.")
    raw = sample_or_slug.strip()
    if not raw:
        raise ValueError("Sample name cannot be empty.")

    eff_dir = Path(samples_dir) if samples_dir is not None else (get_bundle_package_dir() / "data" / "samples")
    samples_dir_norm = os.path.normpath(str(eff_dir.resolve()))

    if allow_demo_aliases and raw in ("demo", "demo_data", DEMO_DATAFILE_SLUG):
        clean_sample = "demo_data"
    elif allow_demo_aliases and raw.startswith("demo_") and _SAMPLE_NAME_RE.match(raw[len("demo_") :]):
        direct_cand = os.path.normpath(str((Path(samples_dir_norm) / f"{raw}.json").resolve()))
        if (
            direct_cand.startswith(samples_dir_norm + os.sep)
            and os.path.dirname(direct_cand) == samples_dir_norm
            and Path(direct_cand).is_file()
        ):
            clean_sample = raw
        else:
            clean_sample = raw[len("demo_") :]
    else:
        if not _SAMPLE_NAME_RE.match(raw):
            raise ValueError(
                f"Invalid sample_name {sample_or_slug!r}. Expected 1-64 lowercase alphanumeric or underscore characters."
            )
        clean_sample = raw

    target_slug = demo_datafile_slug_for_sample(clean_sample)
    cand_norm = os.path.normpath(str((Path(samples_dir_norm) / f"{clean_sample}.json").resolve()))
    if (
        not cand_norm.startswith(samples_dir_norm + os.sep)
        or os.path.dirname(cand_norm) != samples_dir_norm
    ):
        raise ValueError(f"Sample '{clean_sample}' escapes bundled samples directory.")
    sample_path = Path(cand_norm)
    if sample_path.is_symlink() or not sample_path.is_file():
        raise FileNotFoundError(f"Unknown sample dataset '{clean_sample}'.")
    parsed = json.loads(sample_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Sample dataset '{clean_sample}' root must be a JSON object.")
    return clean_sample, target_slug, parsed


def _resolve_base_data_dir(data_dir: Optional[Union[str, Path]] = None) -> Path:
    resolved = Path(data_dir) if data_dir is not None else get_default_data_dir()
    if resolved.is_symlink():
        raise ValueError("Data directory cannot be a symbolic link.")
    return resolved


def validate_datafile_slug(
    slug: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> str:
    """
    Validates a datafile slug against `^[a-z0-9][a-z0-9_-]{0,63}$` and verifies
    that `<data_dir>/files/<slug>.db` neither escapes `<data_dir>/files` nor
    points through a symbolic link.
    """
    if isinstance(slug, bool) or not isinstance(slug, str):
        raise ValueError("Data file slug must be a non-empty string.")
    if not slug or not _SLUG_RE.match(slug):
        raise ValueError(
            f"Invalid data file slug {slug!r}. Expected 1-64 lowercase alphanumeric, "
            "underscore, or hyphen characters starting with a letter or digit."
        )

    base_dir = Path(data_dir) if data_dir is not None else get_default_data_dir()
    if base_dir.is_symlink():
        raise ValueError("Data directory cannot be a symbolic link.")

    files_dir = base_dir / DATAFILES_SUBDIR
    if files_dir.is_symlink():
        raise ValueError("Data files directory cannot be a symbolic link.")

    candidate = files_dir / f"{slug}.db"
    for check_path in (
        candidate,
        Path(f"{candidate}-wal"),
        Path(f"{candidate}-shm"),
    ):
        if check_path.is_symlink():
            raise ValueError(f"Data file '{slug}' cannot be a symbolic link.")

    resolved_files_str = os.path.normpath(str(files_dir.resolve()))
    resolved_cand_str = os.path.normpath(str(candidate.resolve()))
    if (
        not resolved_cand_str.startswith(resolved_files_str + os.sep)
        or os.path.dirname(resolved_cand_str) != resolved_files_str
    ):
        raise ValueError(f"Data file slug '{slug}' escapes the data files directory.")

    return slug


def validate_datafile_display_name(display_name: str) -> str:
    """Validates and normalizes a human-readable datafile display name (`1..80` chars)."""
    if isinstance(display_name, bool) or not isinstance(display_name, str):
        raise ValueError("Data file display name must be a non-empty string.")
    cleaned = " ".join(display_name.strip().split())
    if not cleaned:
        raise ValueError("Data file display name cannot be empty.")
    if len(cleaned) > MAX_DATAFILE_NAME_LENGTH:
        raise ValueError(
            f"Data file display name must be {MAX_DATAFILE_NAME_LENGTH} characters or fewer."
        )
    return cleaned


def slugify_datafile_name(
    display_name: str,
    existing_slugs: Optional[Iterable[str]] = None,
    *,
    files_dir: Optional[Path] = None,
) -> str:
    """
    Converts a human-readable display name such as `'My Household'` into a safe
    lowercase slug (`'my_household'`), deduplicating collisions (`'my_household_2'`, etc.)
    against both registered slugs and any orphaned `<slug>.db` files in `files_dir`.
    """
    cleaned = validate_datafile_display_name(display_name)
    taken: Set[str] = {
        str(s).strip().lower()
        for s in (existing_slugs or ())
        if isinstance(s, str) and s.strip()
    }

    def _is_taken(cand: str) -> bool:
        if cand in taken:
            return True
        if files_dir is not None and (files_dir / f"{cand}.db").exists():
            return True
        return False

    raw_stem = re.sub(r"[^a-z0-9]+", "_", cleaned.lower()).strip("_-")
    base = raw_stem[:MAX_DATAFILE_SLUG_LENGTH].rstrip("_-") or "datafile"
    if not _is_taken(base):
        return validate_datafile_slug(base)

    counter = 2
    while True:
        suffix = f"_{counter}"
        max_stem_len = MAX_DATAFILE_SLUG_LENGTH - len(suffix)
        stem = base[:max_stem_len].rstrip("_-") or "datafile"
        candidate = f"{stem}{suffix}"
        if not _is_taken(candidate):
            return validate_datafile_slug(candidate)
        counter += 1


def _resolve_datafile_path(slug: str, base_dir: Path) -> Path:
    clean_slug = validate_datafile_slug(slug, data_dir=base_dir)
    ensure_private_directory(
        base_dir,
        symlink_message="Data directory cannot be a symbolic link.",
    )
    files_dir = ensure_private_directory(
        base_dir / DATAFILES_SUBDIR,
        symlink_message="Data files directory cannot be a symbolic link.",
    )
    files_norm_str = os.path.normpath(str(files_dir))
    cand_norm_str = os.path.normpath(str(files_dir / f"{clean_slug}.db"))
    if (
        not cand_norm_str.startswith(files_norm_str + os.sep)
        or os.path.dirname(cand_norm_str) != files_norm_str
    ):
        raise ValueError(f"Data file slug '{clean_slug}' escapes the data files directory.")
    db_path = Path(cand_norm_str)
    validate_datafile_slug(clean_slug, data_dir=base_dir)
    return db_path


def _metadata_file_path(base_dir: Path) -> Path:
    meta_path = base_dir / ACTIVE_DATAFILE_METADATA_FILENAME
    if meta_path.is_symlink():
        raise ValueError("Active datafile metadata file cannot be a symbolic link.")
    return meta_path


def _write_metadata_atomic(base_dir: Path, metadata: Dict[str, Any]) -> None:
    ensure_private_directory(
        base_dir,
        symlink_message="Data directory cannot be a symbolic link.",
    )
    meta_path = _metadata_file_path(base_dir)
    serialized = json.dumps(metadata, indent=2, sort_keys=False) + "\n"
    atomic_write_private_text(
        meta_path,
        serialized,
        symlink_error_cls=ValueError,
        symlink_message="Active datafile metadata file cannot be a symbolic link.",
    )


def _read_and_validate_metadata(base_dir: Path) -> Dict[str, Any]:
    meta_path = _metadata_file_path(base_dir)
    try:
        raw_text = meta_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt or unreadable {ACTIVE_DATAFILE_METADATA_FILENAME}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"{ACTIVE_DATAFILE_METADATA_FILENAME} root must be a JSON object.")

    raw_files = parsed.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError(f"{ACTIVE_DATAFILE_METADATA_FILENAME} must contain a non-empty 'files' list.")

    seen_slugs: Set[str] = set()
    normalized_files: List[Dict[str, str]] = []
    now = utc_now_iso()
    for idx, item in enumerate(raw_files):
        if not isinstance(item, dict):
            raise ValueError(f"Entry {idx + 1} in {ACTIVE_DATAFILE_METADATA_FILENAME} must be an object.")
        slug = validate_datafile_slug(item.get("slug"), data_dir=base_dir)  # type: ignore[arg-type]
        if slug in seen_slugs:
            raise ValueError(f"Duplicate slug '{slug}' in {ACTIVE_DATAFILE_METADATA_FILENAME}.")
        seen_slugs.add(slug)
        disp = validate_datafile_display_name(item.get("display_name") or slug)  # type: ignore[arg-type]
        created_at = str(item.get("created_at") or now)
        updated_at = str(item.get("updated_at") or created_at)
        normalized_files.append(
            {
                "slug": slug,
                "display_name": disp,
                "created_at": created_at,
                "updated_at": updated_at,
            }
        )

    active_slug_raw = parsed.get("active_slug")
    active_slug = validate_datafile_slug(active_slug_raw, data_dir=base_dir)  # type: ignore[arg-type]
    if active_slug not in seen_slugs:
        raise ValueError(
            f"Active slug '{active_slug}' is not registered in {ACTIVE_DATAFILE_METADATA_FILENAME}."
        )

    return {
        "active_slug": active_slug,
        "files": normalized_files,
    }


def _backup_sqlite_database(source_path: Path, target_path: Path) -> None:
    """Creates a consistent hot SQLite snapshot copy (including WAL frames) via `Connection.backup()`."""
    ensure_parent_directory_for_private_file(target_path)
    with closing(sqlite3.connect(str(source_path), timeout=15.0)) as src_conn:
        src_conn.execute("PRAGMA busy_timeout=10000;")
        try:
            src_conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
        except sqlite3.Error:
            pass
        with closing(sqlite3.connect(str(target_path), timeout=15.0)) as dst_conn:
            harden_sqlite_file_permissions(target_path)
            dst_conn.execute("PRAGMA busy_timeout=10000;")
            src_conn.backup(dst_conn)
            harden_sqlite_file_permissions(target_path)
    harden_sqlite_file_permissions(target_path)


def _copy_market_prices_fast(source_db_path: Path, target_db_path: Path) -> int:
    """
    Copies `market_prices` rows from `source_db_path` into `target_db_path` using SQLite
    `ATTACH DATABASE` in single-statement C-speed without network calls.
    """
    if (
        not source_db_path.is_file()
        or source_db_path.is_symlink()
        or source_db_path.stat().st_size == 0
        or source_db_path.resolve() == target_db_path.resolve()
    ):
        return 0

    try:
        with closing(sqlite3.connect(str(source_db_path), timeout=15.0)) as check_conn:
            check_conn.execute("PRAGMA busy_timeout=10000;")
            has_mkt = check_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_prices'"
            ).fetchone()
            if not has_mkt:
                return 0
    except sqlite3.Error:
        return 0

    with DB_WRITE_LOCK:
        ensure_parent_directory_for_private_file(target_db_path)
        with closing(
            sqlite3.connect(str(target_db_path), timeout=15.0, isolation_level=None)
        ) as conn:
            harden_sqlite_file_permissions(target_db_path)
            conn.execute("PRAGMA busy_timeout=10000;")
            conn.execute("PRAGMA journal_mode=WAL;")
            harden_sqlite_file_permissions(target_db_path)
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("ATTACH DATABASE ? AS src_mkt", (str(source_db_path),))
            try:
                src_cols = {
                    str(r[1])
                    for r in conn.execute("PRAGMA src_mkt.table_info(market_prices)").fetchall()
                }
                dst_cols = {
                    str(r[1])
                    for r in conn.execute("PRAGMA main.table_info(market_prices)").fetchall()
                }
                if "source" not in dst_cols or "source" not in src_cols:
                    return 0
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    """
                    INSERT INTO main.market_prices (
                        ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                    )
                    SELECT
                        ticker, price_date, open_price, close_price, adj_close, rf_rate, 'eod'
                    FROM src_mkt.market_prices
                    WHERE COALESCE(source, 'eod') = 'eod'
                    ON CONFLICT(ticker, price_date) DO UPDATE SET
                        open_price = excluded.open_price,
                        close_price = excluded.close_price,
                        adj_close = excluded.adj_close,
                        rf_rate = excluded.rf_rate,
                        source = 'eod'
                    WHERE main.market_prices.source != 'eod'
                    """
                )
                copied = max(0, int(cursor.rowcount or 0))
                conn.execute("COMMIT")
                return copied
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.execute("DETACH DATABASE src_mkt")


def _ensure_initialized(
    base_dir: Path,
    *,
    allow_external_env_seed: bool = False,
) -> Dict[str, Any]:
    """
    Ensures `<base_dir>/files` and `<base_dir>/active_datafile.json` exist.
    Seeds `files/my_household.db` from an explicit `EBENEZER_DB_PATH` on first run
    when present and permitted; otherwise creates a clean `my_household.db`.
    """
    with DB_WRITE_LOCK:
        ensure_private_directory(
            base_dir,
            symlink_message="Data directory cannot be a symbolic link.",
        )
        ensure_private_directory(
            base_dir / DATAFILES_SUBDIR,
            symlink_message="Data files directory cannot be a symbolic link.",
        )
        for top_filename in (
            SECRETS_FILENAME,
            "dashboard_snapshot.json",
            "ticker_metadata.json",
        ):
            harden_private_file_permissions(base_dir / top_filename)

        meta_path = _metadata_file_path(base_dir)
        if meta_path.exists():
            harden_private_file_permissions(meta_path)
            meta = _read_and_validate_metadata(base_dir)
            kept_files: List[Dict[str, str]] = []
            pruned_slugs: List[str] = []
            for entry in meta["files"]:
                entry_slug = entry["slug"]
                entry_path = _resolve_datafile_path(entry_slug, base_dir)
                if entry_slug == meta["active_slug"]:
                    harden_sqlite_file_permissions(entry_path)
                    kept_files.append(entry)
                elif entry_path.is_file() and not entry_path.is_symlink():
                    harden_sqlite_file_permissions(entry_path)
                    kept_files.append(entry)
                else:
                    pruned_slugs.append(entry_slug)
            if pruned_slugs:
                meta["files"] = kept_files
                _write_metadata_atomic(base_dir, meta)
                for pruned_slug in pruned_slugs:
                    clear_simplefin_access_url(pruned_slug, data_dir=base_dir)
            active_path = _resolve_datafile_path(meta["active_slug"], base_dir)
            if not active_path.exists() or active_path.stat().st_size == 0:
                clear_simplefin_access_url(meta["active_slug"], data_dir=base_dir)
                init_database(db_path=active_path)
            elif is_demo_datafile_slug(meta["active_slug"]):
                _rebuild_stale_demo_db_if_needed(
                    meta["active_slug"], active_path, base_dir, meta
                )
            return meta

        now = utc_now_iso()
        default_db_path = _resolve_datafile_path(DEFAULT_DATAFILE_SLUG, base_dir)
        env_db_raw = os.environ.get("EBENEZER_DB_PATH", "").strip()
        env_db_candidate = Path(env_db_raw) if env_db_raw else None

        source_seed_db: Optional[Path] = None
        if (
            env_db_candidate is not None
            and env_db_candidate.is_file()
            and not env_db_candidate.is_symlink()
            and env_db_candidate.stat().st_size > 0
            and (allow_external_env_seed or env_db_candidate.parent.resolve() == base_dir.resolve())
        ):
            source_seed_db = env_db_candidate

        if source_seed_db is not None:
            _backup_sqlite_database(source_seed_db, default_db_path)
            init_database(db_path=default_db_path)
        else:
            init_database(db_path=default_db_path)

        meta = {
            "active_slug": DEFAULT_DATAFILE_SLUG,
            "files": [
                {
                    "slug": DEFAULT_DATAFILE_SLUG,
                    "display_name": DEFAULT_DATAFILE_DISPLAY_NAME,
                    "created_at": now,
                    "updated_at": now,
                }
            ],
        }
        _write_metadata_atomic(base_dir, meta)
        return meta


def resolve_active_db_path(
    explicit_db_path: Optional[Union[str, Path]] = None,
    data_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Resolves the active SQLite database path while preserving full `EBENEZER_DB_PATH`
    compatibility for single-file callers and hermetic test fixtures:
      1. If `explicit_db_path` is provided, returns `Path(explicit_db_path)`.
      2. Else if `data_dir` is omitted, `EBENEZER_DB_PATH` is set, and
         `EBENEZER_MULTI_FILE_ENABLED != "1"`, returns `Path(EBENEZER_DB_PATH)`.
      3. Otherwise initializes multi-file storage under `data_dir / "files"` and returns
         the active `<slug>.db` path.
    """
    if explicit_db_path is not None:
        return Path(explicit_db_path)

    base_dir = _resolve_base_data_dir(data_dir)
    env_db_path = os.environ.get("EBENEZER_DB_PATH", "").strip()
    multi_enabled = os.environ.get("EBENEZER_MULTI_FILE_ENABLED", "").strip() == "1"
    if (
        data_dir is None
        and env_db_path
        and not multi_enabled
        and not _metadata_file_path(base_dir).exists()
    ):
        return Path(env_db_path)

    meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
    return _resolve_datafile_path(meta["active_slug"], base_dir)


def set_datafile_created_via_mcp(
    db_path: Union[str, Path],
    enabled: bool,
    *,
    conn: Optional[sqlite3.Connection] = None,
) -> None:
    """Stamps `system_state.created_via_mcp` (`1` or `0`) for provenance-based MCP write gating."""
    val = 1 if enabled else 0
    if conn is not None:
        conn.execute("UPDATE system_state SET created_via_mcp = ? WHERE id = 1", (val,))
        return
    with get_db_connection(db_path=db_path, write=True) as wconn:
        wconn.execute("UPDATE system_state SET created_via_mcp = ? WHERE id = 1", (val,))


def get_datafiles_status_readonly(data_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Returns datafile manifest without mutating `EBENEZER_DB_PATH` single-file sandboxes
    until multi-file mode is initialized.
    """
    base_dir = _resolve_base_data_dir(data_dir)
    env_db_path = os.environ.get("EBENEZER_DB_PATH", "").strip()
    multi_enabled = os.environ.get("EBENEZER_MULTI_FILE_ENABLED", "").strip() == "1"
    if (
        data_dir is None
        and env_db_path
        and not multi_enabled
        and not _metadata_file_path(base_dir).exists()
    ):
        p = Path(env_db_path)
        sz, a_cnt, t_cnt, mcp_w = _inspect_datafile_stats(p)
        now = utc_now_iso()
        entry = {
            "slug": DEFAULT_DATAFILE_SLUG,
            "display_name": DEFAULT_DATAFILE_DISPLAY_NAME,
            "db_path": str(p),
            "is_active": True,
            "is_demo": False,
            "mcp_writable": bool(mcp_w),
            "size_bytes": sz,
            "account_count": a_cnt,
            "transaction_count": t_cnt,
            "created_at": now,
            "updated_at": now,
        }
        return {
            "active_slug": DEFAULT_DATAFILE_SLUG,
            "active_display_name": DEFAULT_DATAFILE_DISPLAY_NAME,
            "active_db_path": str(p),
            "files": [entry],
        }
    return list_datafiles(data_dir=data_dir)


def _inspect_datafile_stats(db_path: Path) -> Tuple[int, int, int, bool]:
    """Returns `(size_bytes, account_count, transaction_count, mcp_writable)` for a datafile."""
    if not db_path.is_file() or db_path.is_symlink():
        return 0, 0, 0, False

    size_bytes = db_path.stat().st_size
    wal_path = Path(f"{db_path}-wal")
    if wal_path.is_file() and not wal_path.is_symlink():
        size_bytes += wal_path.stat().st_size

    if size_bytes == 0:
        return 0, 0, 0, False

    acct_count = 0
    tx_count = 0
    mcp_writable = False
    try:
        with get_db_connection(db_path=db_path, write=False) as conn:
            tables = {
                str(r["name"])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('accounts', 'transactions', 'system_state')"
                ).fetchall()
            }
            if "accounts" in tables:
                row_a = conn.execute("SELECT COUNT(*) AS c FROM accounts").fetchone()
                acct_count = int(row_a["c"]) if row_a else 0
            if "transactions" in tables:
                tx_cols = {
                    str(r["name"]) for r in conn.execute("PRAGMA table_info(transactions)").fetchall()
                }
                if "reconcile_status" in tx_cols:
                    row_t = conn.execute(
                        "SELECT COUNT(*) AS c FROM transactions WHERE COALESCE(reconcile_status, 'active') != 'superseded'"
                    ).fetchone()
                else:
                    row_t = conn.execute("SELECT COUNT(*) AS c FROM transactions").fetchone()
                tx_count = int(row_t["c"]) if row_t else 0
            if "system_state" in tables:
                sys_cols = {
                    str(r["name"]) for r in conn.execute("PRAGMA table_info(system_state)").fetchall()
                }
                if "created_via_mcp" in sys_cols:
                    row_m = conn.execute(
                        "SELECT COALESCE(created_via_mcp, 0) AS m FROM system_state WHERE id = 1"
                    ).fetchone()
                    mcp_writable = bool(row_m and int(row_m["m"] or 0) == 1)
    except sqlite3.Error:
        pass

    return size_bytes, acct_count, tx_count, mcp_writable


def list_datafiles(data_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Lists all registered data files along with active selection, byte sizes,
    account counts, and active transaction counts.
    """
    with DB_WRITE_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
        active_slug = meta["active_slug"]

        files_out: List[Dict[str, Any]] = []
        active_display_name = ""
        active_db_path_str = ""

        for entry in meta["files"]:
            slug = entry["slug"]
            db_path = _resolve_datafile_path(slug, base_dir)
            size_bytes, acct_cnt, tx_cnt, mcp_w = _inspect_datafile_stats(db_path)
            is_active = slug == active_slug
            if is_active:
                active_display_name = entry["display_name"]
                active_db_path_str = str(db_path)
            files_out.append(
                {
                    "slug": slug,
                    "display_name": entry["display_name"],
                    "db_path": str(db_path),
                    "is_active": is_active,
                    "is_demo": is_demo_datafile_slug(slug),
                    "mcp_writable": bool(mcp_w),
                    "size_bytes": size_bytes,
                    "account_count": acct_cnt,
                    "transaction_count": tx_cnt,
                    "created_at": entry["created_at"],
                    "updated_at": entry["updated_at"],
                }
            )

        return {
            "active_slug": active_slug,
            "active_display_name": active_display_name,
            "active_db_path": active_db_path_str,
            "files": files_out,
        }


def switch_datafile(
    slug: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Switches the active datafile to `slug`, initializing its schema if needed."""
    with DB_WRITE_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
        clean_slug = validate_datafile_slug(slug, data_dir=base_dir)

        target_entry = next((f for f in meta["files"] if f["slug"] == clean_slug), None)
        if target_entry is None:
            raise ValueError(f"Data file '{clean_slug}' does not exist.")

        target_path = _resolve_datafile_path(clean_slug, base_dir)
        if not target_path.exists():
            raise ValueError(f"Database file for '{clean_slug}' is missing on disk.")

        _rebuild_stale_demo_db_if_needed(clean_slug, target_path, base_dir, meta)
        init_database(db_path=target_path)
        meta["active_slug"] = clean_slug
        target_entry["updated_at"] = utc_now_iso()
        _write_metadata_atomic(base_dir, meta)

        state = list_datafiles(data_dir=base_dir)
        selected = next(f for f in state["files"] if f["slug"] == clean_slug)
        return {**state, "datafile": selected}


def _copy_user_profile_fast(source_db_path: Path, target_db_path: Path) -> bool:
    """
    Copies the household `user_profile` row (birth years, names, filing status, state,
    retirement ages, polling preferences) from `source_db_path` into `target_db_path`
    at `version = 1` so new household files preserve the user's profile settings.
    """
    if (
        not source_db_path.is_file()
        or source_db_path.is_symlink()
        or source_db_path.stat().st_size == 0
        or source_db_path.resolve() == target_db_path.resolve()
    ):
        return False

    init_database(db_path=source_db_path)
    with get_db_connection(db_path=source_db_path, write=False) as src_conn:
        has_prof = src_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_profile'"
        ).fetchone()
        if not has_prof:
            return False
        src_row = src_conn.execute("SELECT * FROM user_profile WHERE id = 1").fetchone()
        if not src_row:
            return False
        src_dict = dict(src_row)

    now = utc_now_iso()
    with get_db_connection(db_path=target_db_path, write=True) as dst_conn:
        dst_cols = {
            str(r["name"]) for r in dst_conn.execute("PRAGMA table_info(user_profile)").fetchall()
        }
        copy_cols = [
            col
            for col in src_dict.keys()
            if col in dst_cols
            and col not in ("id", "version", "updated_at", "simplefin_access_url", "gdrive_sync_path")
        ]
        if not copy_cols:
            return False
        if "retirement_return_basis" in src_dict:
            raw_rrb = str(src_dict.get("retirement_return_basis") or "").strip()
            if raw_rrb.lower().startswith("saved:"):
                saved_id = raw_rrb.split(":", 1)[1].strip()
                has_saved = dst_conn.execute(
                    "SELECT 1 FROM saved_strategies WHERE id = ?",
                    (saved_id,),
                ).fetchone()
                if has_saved is None:
                    src_dict["retirement_return_basis"] = "auto"
        extra_clauses = ["gdrive_sync_path = ''"] if "gdrive_sync_path" in dst_cols else []
        set_clauses = [f"{col} = ?" for col in copy_cols] + extra_clauses + ["version = 1", "updated_at = ?"]
        params = [src_dict[col] for col in copy_cols] + [now]
        dst_conn.execute(
            f"UPDATE user_profile SET {', '.join(set_clauses)} WHERE id = 1",
            params,
        )
    return True


def _unlink_db_and_sidecars(db_path: Path) -> None:
    for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        try:
            if p.exists() and not p.is_symlink():
                p.unlink()
        except OSError:
            pass


def create_datafile(
    display_name: str,
    data_dir: Optional[Union[str, Path]] = None,
    switch_to: bool = True,
    seed_market_from_db: Optional[Union[str, Path]] = None,
    seed_profile_from_db: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Creates a new empty SQLite datafile, optionally seeding `market_prices` from
    `seed_market_from_db` and `user_profile` from `seed_profile_from_db`.
    """
    with DB_WRITE_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
        clean_name = validate_datafile_display_name(display_name)
        existing_slugs = {f["slug"] for f in meta["files"]}
        files_dir = base_dir / DATAFILES_SUBDIR
        new_slug = slugify_datafile_name(clean_name, existing_slugs, files_dir=files_dir)

        target_path = _resolve_datafile_path(new_slug, base_dir)
        try:
            init_database(db_path=target_path)
            if seed_market_from_db is not None:
                _copy_market_prices_fast(Path(seed_market_from_db), target_path)
            if seed_profile_from_db is not None:
                _copy_user_profile_fast(Path(seed_profile_from_db), target_path)
            if not is_mcp_readonly_mode():
                set_datafile_created_via_mcp(target_path, False)
        except BaseException:
            _unlink_db_and_sidecars(target_path)
            raise

        now = utc_now_iso()
        meta["files"].append(
            {
                "slug": new_slug,
                "display_name": clean_name,
                "created_at": now,
                "updated_at": now,
            }
        )
        if switch_to:
            meta["active_slug"] = new_slug
        _write_metadata_atomic(base_dir, meta)

        state = list_datafiles(data_dir=base_dir)
        created = next(f for f in state["files"] if f["slug"] == new_slug)
        return {**state, "datafile": created}


def duplicate_datafile(
    source_slug: str,
    new_display_name: str,
    data_dir: Optional[Union[str, Path]] = None,
    switch_to: bool = True,
) -> Dict[str, Any]:
    """Duplicates `source_slug` into a new datafile using `sqlite3.Connection.backup()`."""
    with DB_WRITE_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
        clean_src = validate_datafile_slug(source_slug, data_dir=base_dir)
        if not any(f["slug"] == clean_src for f in meta["files"]):
            raise ValueError(f"Source data file '{clean_src}' does not exist.")

        source_path = _resolve_datafile_path(clean_src, base_dir)
        if not source_path.is_file():
            raise ValueError(f"Source database file for '{clean_src}' is missing on disk.")

        clean_name = validate_datafile_display_name(new_display_name)
        existing_slugs = {f["slug"] for f in meta["files"]}
        files_dir = base_dir / DATAFILES_SUBDIR
        new_slug = slugify_datafile_name(clean_name, existing_slugs, files_dir=files_dir)
        dest_path = _resolve_datafile_path(new_slug, base_dir)

        try:
            _backup_sqlite_database(source_path, dest_path)
            init_database(db_path=dest_path)
            with get_db_connection(db_path=dest_path, write=True) as dconn:
                dconn.execute("UPDATE user_profile SET gdrive_sync_path = '' WHERE id = 1")
                if not is_mcp_readonly_mode():
                    set_datafile_created_via_mcp(dest_path, False, conn=dconn)
        except BaseException:
            _unlink_db_and_sidecars(dest_path)
            raise

        now = utc_now_iso()
        meta["files"].append(
            {
                "slug": new_slug,
                "display_name": clean_name,
                "created_at": now,
                "updated_at": now,
            }
        )
        if switch_to:
            meta["active_slug"] = new_slug
        _write_metadata_atomic(base_dir, meta)

        state = list_datafiles(data_dir=base_dir)
        duplicated = next(f for f in state["files"] if f["slug"] == new_slug)
        return {**state, "datafile": duplicated}


SQLITE_HEADER_MAGIC: bytes = b"SQLite format 3\x00"
_REQUIRED_EBENEZER_DB_TABLES = frozenset(
    {
        "system_state",
        "user_profile",
        "accounts",
        "transactions",
        "portfolios",
        "portfolio_sleeves",
    }
)


def _derive_display_name_from_db_filename(filename: str) -> str:
    raw_name = Path(str(filename or "").strip()).name
    lower_name = raw_name.lower()
    for ext in (".sqlite3", ".sqlite", ".db"):
        if lower_name.endswith(ext) and len(raw_name) > len(ext):
            raw_name = raw_name[: -len(ext)]
            break
    spaced = re.sub(r"[_\-]+", " ", raw_name).strip()
    collapsed = " ".join(spaced.split())
    if not collapsed:
        return "Imported Household"
    if collapsed == collapsed.lower():
        collapsed = collapsed.title()
    return collapsed[:MAX_DATAFILE_NAME_LENGTH].strip() or "Imported Household"


def _deduplicate_display_name(
    desired_name: str,
    existing_names_lower: Set[str],
) -> str:
    clean = validate_datafile_display_name(desired_name)
    if clean.lower() not in existing_names_lower:
        return clean
    counter = 2
    while True:
        suffix = f" ({counter})"
        stem = clean[: MAX_DATAFILE_NAME_LENGTH - len(suffix)].rstrip() or "Imported Household"
        cand = validate_datafile_display_name(f"{stem}{suffix}")
        if cand.lower() not in existing_names_lower:
            return cand
        counter += 1


def _is_untouched_blank_starter_datafile(meta: Dict[str, Any], base_dir: Path) -> bool:
    files = meta.get("files") or []
    if (
        len(files) != 1
        or files[0].get("slug") != DEFAULT_DATAFILE_SLUG
        or str(files[0].get("display_name") or "") != DEFAULT_DATAFILE_DISPLAY_NAME
    ):
        return False
    db_path = _resolve_datafile_path(DEFAULT_DATAFILE_SLUG, base_dir)
    if not db_path.is_file() or db_path.is_symlink():
        return True
    try:
        with get_db_connection(db_path=db_path, write=False) as conn:
            prof = conn.execute(
                "SELECT profile_configured FROM user_profile WHERE id = 1"
            ).fetchone()
            if prof is not None and int(prof["profile_configured"] or 0) != 0:
                return False
            for tbl in (
                "accounts",
                "transactions",
                "transaction_splits",
                "capex_items",
                "saved_strategies",
                "portfolio_sleeves",
                "payee_rules",
                "report_configs",
                "ss_claiming_sweeps",
            ):
                cnt_row = conn.execute(f'SELECT COUNT(*) AS c FROM "{tbl}"').fetchone()
                if cnt_row is not None and int(cnt_row["c"] or 0) > 0:
                    return False
            if has_customized_category_rules_in_conn(conn):
                return False
            port_rows = conn.execute("SELECT id, name FROM portfolios").fetchall()
            if len(port_rows) > 1:
                return False
            if len(port_rows) == 1 and (
                str(port_rows[0]["id"]) != PRIMARY_PORTFOLIO_ID
                or str(port_rows[0]["name"]) != PRIMARY_PORTFOLIO_NAME
            ):
                return False
        return True
    except sqlite3.Error:
        return False


def _read_sqlite_table_columns(conn: sqlite3.Connection) -> Dict[str, Set[str]]:
    tables = [
        str(r[0])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    out: Dict[str, Set[str]] = {}
    for tbl in tables:
        safe_tbl = tbl.replace('"', '""')
        cols = {
            str(c[1]) for c in conn.execute(f'PRAGMA table_info("{safe_tbl}")').fetchall()
        }
        out[tbl] = cols
    return out


def import_sqlite_datafile(
    raw_bytes: bytes,
    *,
    filename: str = "",
    display_name: Optional[str] = None,
    data_dir: Optional[Union[str, Path]] = None,
    switch_to: bool = True,
) -> Dict[str, Any]:
    """
    Validates an uploaded Ebenezer Money SQLite `.db` payload in an isolated `0o700` staging
    directory (header magic, `trusted_schema=OFF`, zero triggers/views/virtual tables,
    `PRAGMA quick_check(1)`, full `0.10.0+` table+column schema parity, foreign-key integrity,
    and canonical `export_backup_dict` -> `import_backup_dict` row reconstruction into a clean
    SQLite database), copies it into `<data_dir>/files/<slug>.db` (`0o600`, clearing external
    `gdrive_sync_path` and `enable_simplefin`), registers it in `active_datafile.json`, and
    switches it active when `switch_to=True`.
    """
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise ValueError("Selected SQLite data file is empty.")
    payload_bytes = bytes(raw_bytes)
    if len(payload_bytes) < 100 or payload_bytes[:16] != SQLITE_HEADER_MAGIC:
        raise ValueError("Selected file is not a valid Ebenezer Money SQLite data file (.db).")

    raw_disp = str(display_name or "").strip()
    base_display = (
        validate_datafile_display_name(raw_disp)
        if raw_disp
        else validate_datafile_display_name(_derive_display_name_from_db_filename(filename))
    )

    with DB_WRITE_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
        files_dir = base_dir / DATAFILES_SUBDIR

        with tempfile.TemporaryDirectory(prefix=".wc_db_import_", dir=str(base_dir)) as tmp_dir_str:
            tmp_dir = ensure_private_directory(Path(tmp_dir_str))
            staged_db = tmp_dir / "staged.db"
            clean_db = tmp_dir / "clean.db"
            atomic_write_private_bytes(staged_db, payload_bytes)
            init_database(db_path=clean_db)
            with closing(sqlite3.connect(str(clean_db), timeout=15.0)) as ref_conn:
                canonical_schema = _read_sqlite_table_columns(ref_conn)

            staged_market_rows: List[Tuple[str, str, float, float, float, float, str]] = []
            staged_state_rev = 0
            try:
                with closing(sqlite3.connect(str(staged_db), timeout=15.0)) as ro_conn:
                    if hasattr(ro_conn, "setconfig") and hasattr(
                        sqlite3, "SQLITE_DBCONFIG_TRUSTED_SCHEMA"
                    ):
                        ro_conn.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)
                    ro_conn.execute("PRAGMA trusted_schema = OFF;")
                    ro_conn.execute("PRAGMA busy_timeout=10000;")
                    ro_conn.execute("PRAGMA foreign_keys=ON;")
                    schema_rows = ro_conn.execute(
                        "SELECT type, name, COALESCE(sql, '') FROM sqlite_master"
                    ).fetchall()
                    has_staged_cashflow_view = False
                    for obj_type, obj_name, obj_sql in schema_rows:
                        t_low = str(obj_type or "").strip().lower()
                        has_vtable = bool(
                            re.search(r"\bvirtual\s+table\b", str(obj_sql or ""), re.IGNORECASE)
                        )
                        if (
                            t_low == "view"
                            and str(obj_name or "") == "v_cashflow_entries"
                            and not has_vtable
                        ):
                            has_staged_cashflow_view = True
                            continue
                        if t_low in {"trigger", "view"} or has_vtable:
                            raise ValueError(
                                f"Selected SQLite file contains unsupported {t_low or 'schema'} object '{obj_name}'."
                            )
                    qc_row = ro_conn.execute("PRAGMA quick_check(1)").fetchone()
                    if not qc_row or str(qc_row[0] or "").strip().lower() != "ok":
                        raise ValueError("Selected SQLite data file failed integrity check.")
                    found_tables = {
                        str(r[1])
                        for r in schema_rows
                        if str(r[0] or "").strip().lower() == "table"
                        and not str(r[1]).startswith("sqlite_")
                    }
                    if not _REQUIRED_EBENEZER_DB_TABLES.issubset(found_tables):
                        raise ValueError(
                            "Selected SQLite file is not an Ebenezer Money household database (missing core tables)."
                        )
                    sys_cols = {
                        str(c[1]) for c in ro_conn.execute("PRAGMA table_info(system_state)").fetchall()
                    }
                    if "app_version" not in sys_cols:
                        raise ValueError(
                            "Selected SQLite file is missing Ebenezer Money version metadata."
                        )
                    sys_row = ro_conn.execute(
                        "SELECT app_version FROM system_state WHERE id = 1"
                    ).fetchone()
                    if sys_row is None or not str(sys_row[0] or "").strip():
                        raise ValueError(
                            "Selected SQLite file is missing Ebenezer Money version metadata."
                        )
            except sqlite3.Error as exc:
                raise ValueError(f"Selected SQLite data file is corrupt or unreadable: {exc}") from exc

            try:
                if has_staged_cashflow_view:
                    with get_db_connection(db_path=staged_db, write=True) as drop_conn:
                        drop_conn.execute("DROP VIEW IF EXISTS v_cashflow_entries")
                init_database(db_path=staged_db)
            except DatabaseVersionError as exc:
                raise ValueError(str(exc)) from exc
            except sqlite3.Error as exc:
                raise ValueError(f"Selected SQLite data file failed schema validation: {exc}") from exc

            try:
                with closing(sqlite3.connect(str(staged_db), timeout=15.0)) as ro_conn:
                    if hasattr(ro_conn, "setconfig") and hasattr(
                        sqlite3, "SQLITE_DBCONFIG_TRUSTED_SCHEMA"
                    ):
                        ro_conn.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)
                    ro_conn.execute("PRAGMA trusted_schema = OFF;")
                    ro_conn.execute("PRAGMA busy_timeout=10000;")
                    ro_conn.execute("PRAGMA foreign_keys=ON;")
                    staged_schema = _read_sqlite_table_columns(ro_conn)
                    missing_tables = sorted(set(canonical_schema) - set(staged_schema))
                    if missing_tables:
                        raise ValueError(
                            f"Selected SQLite file is missing required Ebenezer Money tables: {', '.join(missing_tables)}."
                        )
                    extra_tables = sorted(set(staged_schema) - set(canonical_schema))
                    if extra_tables:
                        raise ValueError(
                            f"Selected SQLite file contains unexpected tables: {', '.join(extra_tables)}."
                        )
                    for tbl_name, req_cols in canonical_schema.items():
                        missing_cols = sorted(req_cols - staged_schema.get(tbl_name, set()))
                        if missing_cols:
                            raise ValueError(
                                f"Selected SQLite file is missing required columns on '{tbl_name}': {', '.join(missing_cols)}."
                            )
                    fk_violations = ro_conn.execute("PRAGMA foreign_key_check").fetchall()
                    if fk_violations:
                        raise ValueError(
                            "Selected SQLite data file failed foreign-key integrity check."
                        )
                    if (
                        ro_conn.execute("SELECT 1 FROM user_profile WHERE id = 1").fetchone()
                        is None
                    ):
                        raise ValueError("Selected SQLite data file is missing its user_profile row.")
                    if (
                        ro_conn.execute(
                            "SELECT 1 FROM portfolios WHERE id = ?", (PRIMARY_PORTFOLIO_ID,)
                        ).fetchone()
                        is None
                    ):
                        raise ValueError(
                            "Selected SQLite data file is missing its primary portfolio row."
                        )
                    rev_r = ro_conn.execute(
                        "SELECT state_revision FROM system_state WHERE id = 1"
                    ).fetchone()
                    if rev_r is not None and rev_r[0] is not None:
                        if isinstance(rev_r[0], bool) or not isinstance(rev_r[0], numbers.Integral):
                            raise ValueError("Selected SQLite data file carries an invalid state_revision.")
                        staged_state_rev = max(0, int(rev_r[0]))
                    for mp_r in ro_conn.execute(
                        """
                        SELECT ticker, price_date, open_price, close_price, adj_close, rf_rate,
                               COALESCE(source, 'eod')
                        FROM market_prices
                        """
                    ).fetchall():
                        sym = str(mp_r[0] or "").strip().upper()
                        p_dt = str(mp_r[1] or "").strip()[:10]
                        src_val = str(mp_r[6] or "eod").strip().lower() or "eod"
                        if not sym or len(p_dt) != 10:
                            raise ValueError(
                                "Selected SQLite data file contains malformed market_prices keys."
                            )
                        nums: List[float] = []
                        for idx_n, raw_n in enumerate(mp_r[2:6]):
                            if isinstance(raw_n, bool) or not isinstance(raw_n, numbers.Real):
                                raise ValueError(
                                    "Selected SQLite data file contains non-numeric market_prices values."
                                )
                            fv = float(raw_n)
                            if not math.isfinite(fv) or (idx_n < 3 and fv <= 0.0):
                                raise ValueError(
                                    "Selected SQLite data file contains non-finite or non-positive market_prices values."
                                )
                            nums.append(fv)
                        staged_market_rows.append(
                            (sym, p_dt, nums[0], nums[1], nums[2], nums[3], src_val)
                        )

                if staged_market_rows:
                    with get_db_connection(db_path=clean_db, write=True) as mp_conn:
                        mp_conn.executemany(
                            """
                            INSERT OR REPLACE INTO market_prices (
                                ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            staged_market_rows,
                        )
                if not any(r[6] == "eod" for r in staged_market_rows):
                    for other_file in meta["files"]:
                        other_path = _resolve_datafile_path(other_file["slug"], base_dir)
                        if other_path.is_file():
                            if _copy_market_prices_fast(other_path, clean_db) > 0:
                                break

                exported_dict = export_backup_dict(db_path=staged_db)
                try:
                    json.dumps(exported_dict, allow_nan=False)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Selected SQLite data file contains non-finite or invalid values: {exc}"
                    ) from exc
                prev_off_mkt = os.environ.get("EBENEZER_OFFLINE_MARKET_DATA")
                prev_off_eod = os.environ.get("EBENEZER_OFFLINE_EOD_PATH")
                os.environ["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
                os.environ["EBENEZER_OFFLINE_EOD_PATH"] = ""
                try:
                    import_backup_dict(exported_dict, db_path=clean_db, import_mode="replace")
                finally:
                    if prev_off_mkt is None:
                        os.environ.pop("EBENEZER_OFFLINE_MARKET_DATA", None)
                    else:
                        os.environ["EBENEZER_OFFLINE_MARKET_DATA"] = prev_off_mkt
                    if prev_off_eod is None:
                        os.environ.pop("EBENEZER_OFFLINE_EOD_PATH", None)
                    else:
                        os.environ["EBENEZER_OFFLINE_EOD_PATH"] = prev_off_eod

                staged_sweeps = get_saved_ss_sweeps(db_path=staged_db)
                for goal_slots in staged_sweeps.values():
                    for slot_status in ("complete", "partial"):
                        rec = goal_slots.get(slot_status)
                        if rec is not None:
                            upsert_ss_sweep_record(
                                optimization_goal=rec["optimization_goal"],
                                status=rec["status"],
                                anchor_c1=rec["anchor_c1"],
                                anchor_c2=rec["anchor_c2"],
                                has_partner=rec["has_partner"],
                                include_corner_scouts=rec["include_corner_scouts"],
                                dp_precision=rec["dp_precision"],
                                eligible_count=rec["eligible_count"],
                                completed_count=rec["completed_count"],
                                as_of_local_date=rec["as_of_local_date"],
                                computed_at=rec["computed_at"],
                                source_state_revision=rec["source_state_revision"],
                                inputs_snapshot=rec["inputs_snapshot"],
                                cells=rec["cells"],
                                bump_revision=False,
                                db_path=clean_db,
                            )

                with get_db_connection(db_path=clean_db, write=True) as sconn:
                    acct_cnt = int(
                        (sconn.execute("SELECT COUNT(*) AS c FROM accounts").fetchone() or {"c": 0})[
                            "c"
                        ]
                    )
                    tx_cnt = int(
                        (
                            sconn.execute(
                                "SELECT COUNT(*) AS c FROM transactions WHERE COALESCE(reconcile_status, 'active') != 'superseded'"
                            ).fetchone()
                            or {"c": 0}
                        )["c"]
                    )
                    prof_row = sconn.execute(
                        "SELECT profile_configured, onboarding_completed, user_timezone FROM user_profile WHERE id = 1"
                    ).fetchone()
                    if prof_row is None:
                        raise ValueError("Selected SQLite data file is missing its user_profile row.")
                    validate_user_timezone(str(prof_row["user_timezone"] or DEFAULT_USER_TIMEZONE))
                    prof_cfg = int(prof_row["profile_configured"] or 0)
                    if acct_cnt > 0 or tx_cnt > 0 or prof_cfg == 1:
                        sconn.execute(
                            "UPDATE user_profile SET gdrive_sync_path = '', enable_simplefin = 0, onboarding_completed = 1 WHERE id = 1"
                        )
                    else:
                        sconn.execute(
                            "UPDATE user_profile SET gdrive_sync_path = '', enable_simplefin = 0 WHERE id = 1"
                        )
                    if staged_state_rev > 0:
                        sconn.execute(
                            "UPDATE system_state SET state_revision = CASE "
                            "WHEN COALESCE(state_revision, 0) < ? THEN ? ELSE state_revision END "
                            "WHERE id = 1",
                            (staged_state_rev, staged_state_rev),
                        )
                    set_datafile_created_via_mcp(clean_db, False, conn=sconn)
                    bump_state_revision("import_sqlite_datafile", db_path=clean_db, conn=sconn)
            except DatabaseVersionError as exc:
                raise ValueError(str(exc)) from exc
            except sqlite3.Error as exc:
                raise ValueError(
                    f"Selected SQLite data file failed validation: {exc}"
                ) from exc

            replace_blank_starter = (
                bool(switch_to)
                and base_display.lower() == DEFAULT_DATAFILE_DISPLAY_NAME.lower()
                and _is_untouched_blank_starter_datafile(meta, base_dir)
            )
            now = utc_now_iso()

            if replace_blank_starter:
                target_slug = DEFAULT_DATAFILE_SLUG
                final_display = DEFAULT_DATAFILE_DISPLAY_NAME
                dest_path = _resolve_datafile_path(target_slug, base_dir)
                prev_starter_rev = 0
                if dest_path.is_file() and not dest_path.is_symlink():
                    try:
                        with get_db_connection(db_path=dest_path, write=False) as rconn:
                            rev_row = rconn.execute(
                                "SELECT state_revision FROM system_state WHERE id = 1"
                            ).fetchone()
                            if rev_row is not None:
                                prev_starter_rev = int(rev_row["state_revision"] or 0)
                    except sqlite3.Error:
                        prev_starter_rev = 0
                _backup_sqlite_database(clean_db, dest_path)
                init_database(db_path=dest_path)
                if prev_starter_rev > 0:
                    with get_db_connection(db_path=dest_path, write=True) as wconn:
                        wconn.execute(
                            "UPDATE system_state SET state_revision = CASE "
                            "WHEN COALESCE(state_revision, 0) <= ? THEN ? ELSE state_revision END "
                            "WHERE id = 1",
                            (prev_starter_rev, prev_starter_rev + 1),
                        )
                clear_simplefin_access_url(target_slug, data_dir=base_dir)
                meta["files"][0]["display_name"] = final_display
                meta["files"][0]["updated_at"] = now
                if switch_to:
                    meta["active_slug"] = target_slug
                _write_metadata_atomic(base_dir, meta)
            else:
                existing_names_lower = {str(f["display_name"]).lower() for f in meta["files"]}
                final_display = _deduplicate_display_name(base_display, existing_names_lower)
                existing_slugs = {f["slug"] for f in meta["files"]}
                slug_seed = (
                    f"imported_{final_display}"
                    if final_display.lower() == "demo household"
                    or final_display.lower().startswith(("demo ", "demo_", "demo-"))
                    else final_display
                )
                target_slug = slugify_datafile_name(slug_seed, existing_slugs, files_dir=files_dir)
                if is_demo_datafile_slug(target_slug):
                    target_slug = slugify_datafile_name(
                        f"imported_{target_slug}", existing_slugs, files_dir=files_dir
                    )
                dest_path = _resolve_datafile_path(target_slug, base_dir)
                try:
                    _backup_sqlite_database(clean_db, dest_path)
                    init_database(db_path=dest_path)
                except BaseException:
                    _unlink_db_and_sidecars(dest_path)
                    raise
                clear_simplefin_access_url(target_slug, data_dir=base_dir)

                meta["files"].append(
                    {
                        "slug": target_slug,
                        "display_name": final_display,
                        "created_at": now,
                        "updated_at": now,
                    }
                )
                if switch_to:
                    meta["active_slug"] = target_slug
                _write_metadata_atomic(base_dir, meta)

        state = list_datafiles(data_dir=base_dir)
        imported_entry = next(f for f in state["files"] if f["slug"] == target_slug)
        return {
            **state,
            "imported": True,
            "datafile": imported_entry,
            "row_counts": {
                "accounts": acct_cnt,
                "transactions": tx_cnt,
            },
        }


def rename_datafile(
    slug: str,
    new_display_name: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Updates `display_name` for `slug` while keeping its on-disk `slug` stable."""
    with DB_WRITE_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
        clean_slug = validate_datafile_slug(slug, data_dir=base_dir)
        clean_name = validate_datafile_display_name(new_display_name)

        target_entry = next((f for f in meta["files"] if f["slug"] == clean_slug), None)
        if target_entry is None:
            raise ValueError(f"Data file '{clean_slug}' does not exist.")

        for other in meta["files"]:
            if other["slug"] != clean_slug and other["display_name"].lower() == clean_name.lower():
                raise ValueError(f"A data file named '{clean_name}' already exists.")

        target_entry["display_name"] = clean_name
        target_entry["updated_at"] = utc_now_iso()
        _write_metadata_atomic(base_dir, meta)

        target_path = _resolve_datafile_path(clean_slug, base_dir)
        if target_path.is_file():
            init_database(db_path=target_path)
            bump_state_revision("rename_datafile", db_path=target_path)

        state = list_datafiles(data_dir=base_dir)
        renamed = next(f for f in state["files"] if f["slug"] == clean_slug)
        return {**state, "datafile": renamed}


def delete_datafile(
    slug: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Deletes `<slug>.db` (and `-wal` / `-shm` sidecars) and clears its SimpleFIN secret.
    Switches to the first remaining file when other files exist; when deleting the sole
    remaining file (`len(meta["files"]) == 1`), atomically initializes a fresh empty
    `'my_household'` (`"My Household"`) SQLite file (`profile_configured = 0`,
    `onboarding_completed = 0`) and sets it active in `active_datafile.json`.
    """
    with DB_WRITE_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
        clean_slug = validate_datafile_slug(slug, data_dir=base_dir)

        if not any(f["slug"] == clean_slug for f in meta["files"]):
            raise ValueError(f"Data file '{clean_slug}' does not exist.")

        target_path = _resolve_datafile_path(clean_slug, base_dir)
        remaining = [f for f in meta["files"] if f["slug"] != clean_slug]

        if not remaining:
            prev_rev = 0
            default_path = _resolve_datafile_path(DEFAULT_DATAFILE_SLUG, base_dir)
            for cand_path in (target_path, default_path):
                if cand_path.is_file() and not cand_path.is_symlink():
                    try:
                        with get_db_connection(db_path=cand_path, write=False) as rconn:
                            rev_row = rconn.execute(
                                "SELECT state_revision FROM system_state WHERE id = 1"
                            ).fetchone()
                            if rev_row is not None:
                                prev_rev = max(prev_rev, int(rev_row["state_revision"] or 0))
                    except sqlite3.Error:
                        pass

            paths_to_remove = [
                target_path,
                Path(f"{target_path}-wal"),
                Path(f"{target_path}-shm"),
            ]
            if default_path != target_path:
                paths_to_remove.extend(
                    [
                        default_path,
                        Path(f"{default_path}-wal"),
                        Path(f"{default_path}-shm"),
                    ]
                )
            for sidecar in paths_to_remove:
                if sidecar.exists() or sidecar.is_symlink():
                    try:
                        sidecar.unlink()
                    except FileNotFoundError:
                        pass

            clear_simplefin_access_url(clean_slug, data_dir=base_dir)
            if clean_slug != DEFAULT_DATAFILE_SLUG:
                clear_simplefin_access_url(DEFAULT_DATAFILE_SLUG, data_dir=base_dir)

            init_database(db_path=default_path)
            with get_db_connection(db_path=default_path, write=True) as wconn:
                wconn.execute(
                    "UPDATE system_state SET state_revision = ?, last_mutation_type = 'reset_default_datafile', last_mutation_at = ? WHERE id = 1",
                    (max(1, prev_rev + 1), utc_now_iso()),
                )

            now_iso = utc_now_iso()
            meta["active_slug"] = DEFAULT_DATAFILE_SLUG
            meta["files"] = [
                {
                    "slug": DEFAULT_DATAFILE_SLUG,
                    "display_name": DEFAULT_DATAFILE_DISPLAY_NAME,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                }
            ]
            _write_metadata_atomic(base_dir, meta)

            state = list_datafiles(data_dir=base_dir)
            return {**state, "deleted_slug": clean_slug, "reset_to_default": True}

        meta["files"] = remaining
        if meta["active_slug"] == clean_slug:
            next_slug = remaining[0]["slug"]
            next_path = _resolve_datafile_path(next_slug, base_dir)
            init_database(db_path=next_path)
            meta["active_slug"] = next_slug

        _write_metadata_atomic(base_dir, meta)

        for sidecar in (
            target_path,
            Path(f"{target_path}-wal"),
            Path(f"{target_path}-shm"),
        ):
            if sidecar.exists() or sidecar.is_symlink():
                try:
                    sidecar.unlink()
                except FileNotFoundError:
                    pass

        clear_simplefin_access_url(clean_slug, data_dir=base_dir)

        state = list_datafiles(data_dir=base_dir)
        return {**state, "deleted_slug": clean_slug, "reset_to_default": False}


_YTD_PRESERVED_SAMPLE_CATEGORIES = frozenset(
    {"rmd", "qcd", "roth_conversion", "sepp_distribution"}
)


def shift_sample_dates(state: Dict[str, Any], today: Optional[date] = None) -> Dict[str, Any]:
    """
    Returns `state` with all sample dates shifted so `meta.reference_date` becomes `today`
    (`user_today(user_timezone)` by default, `DRY-33` / `MF-50`), recomputing SHA-256 fingerprints and
    keeping current-year RMD/QCD/conversion/SEPP rows inside `today.year` across Jan rollovers.
    """
    meta = state.get("meta")
    tables = state.get("tables")
    if today is None:
        sample_tz = DEFAULT_USER_TIMEZONE
        if isinstance(tables, dict):
            prof_rows = tables.get("user_profile")
            if isinstance(prof_rows, list) and prof_rows and isinstance(prof_rows[0], dict):
                raw_stz = prof_rows[0].get("user_timezone")
                if raw_stz is not None:
                    try:
                        sample_tz = validate_user_timezone(raw_stz)
                    except ValueError:
                        sample_tz = DEFAULT_USER_TIMEZONE
        resolved_today = user_today(sample_tz)
    else:
        resolved_today = today
    if not isinstance(meta, dict) or not meta.get("reference_date") or not isinstance(tables, dict):
        return state

    ref = date.fromisoformat(str(meta["reference_date"])[:10])
    day_delta = (resolved_today - ref).days
    year_delta = resolved_today.year - ref.year
    if day_delta == 0 and year_delta == 0:
        return state

    jan1_today = date(resolved_today.year, 1, 1)
    # Intentional simplification (<1% impact): uniform calendar-day delta shifting can land synthetic
    # sample brokerage trades on calendar weekends ($0.00 cash/share drift, <0.1% timing shift).
    for tx in tables.get("transactions", []):
        orig_dt = date.fromisoformat(str(tx["posted_date"])[:10])
        shifted_dt = orig_dt + timedelta(days=day_delta)
        cat_clean = str(tx.get("category") or "").strip().lower()
        if (
            orig_dt.year == ref.year
            and cat_clean in _YTD_PRESERVED_SAMPLE_CATEGORIES
            and shifted_dt < jan1_today
        ):
            shifted_dt = min(resolved_today, jan1_today)
        shifted = shifted_dt.isoformat()
        tx["posted_date"] = shifted
        tx["fingerprint"] = compute_transaction_fingerprint(
            tx["account_id"],
            shifted,
            tx["amount"],
            tx["payee"],
            tx.get("external_id"),
            tx_type=tx.get("tx_type", ""),
            ticker=tx.get("ticker", ""),
            shares_delta=tx.get("shares_delta", 0.0),
        )
        if tx.get("raw_statement_fingerprint"):
            raw_amt = (
                tx["raw_statement_amount"]
                if tx.get("raw_statement_amount") is not None
                else tx["amount"]
            )
            tx["raw_statement_fingerprint"] = compute_raw_statement_fingerprint(
                0,
                shifted,
                tx.get("tx_type", ""),
                raw_amt,
                tx["payee"],
                tx.get("external_id"),
                ticker=tx.get("ticker", ""),
                shares_delta=tx.get("shares_delta", 0.0),
            )
    for prof in tables.get("user_profile", []):
        if prof.get("birth_year") is not None:
            prof["birth_year"] = int(prof["birth_year"]) + year_delta
            if "age" in prof:
                prof["age"] = max(18, min(120, resolved_today.year - int(prof["birth_year"])))
        if prof.get("spouse_birth_year") is not None:
            prof["spouse_birth_year"] = int(prof["spouse_birth_year"]) + year_delta
            if "spouse_age" in prof:
                prof["spouse_age"] = max(
                    18, min(120, resolved_today.year - int(prof["spouse_birth_year"]))
                )
    for acct in tables.get("accounts", []):
        if acct.get("inherited_final_year") is not None:
            acct["inherited_final_year"] = int(acct["inherited_final_year"]) + year_delta
        if acct.get("inherited_death_year") is not None:
            acct["inherited_death_year"] = int(acct["inherited_death_year"]) + year_delta
    tx_date_by_id = {
        int(tx["id"]): tx["posted_date"]
        for tx in tables.get("transactions", [])
        if "id" in tx
    }
    for item in tables.get("capex_items", []):
        linked_tx_id = item.get("linked_transaction_id")
        if linked_tx_id is not None and int(linked_tx_id) in tx_date_by_id:
            linked_iso = tx_date_by_id[int(linked_tx_id)]
            item["target_date"] = linked_iso
            item["created_date"] = linked_iso
            item["start_year"] = int(linked_iso[:4])
            if item.get("end_year") is not None:
                item["end_year"] = int(item["end_year"]) + year_delta
            continue
        item["start_year"] = int(item["start_year"]) + year_delta
        if item.get("end_year") is not None:
            item["end_year"] = int(item["end_year"]) + year_delta
        if item.get("target_date"):
            td = date.fromisoformat(str(item["target_date"])[:10])
            item["target_date"] = add_years_clamped(td, year_delta).isoformat()
        if item.get("created_date"):
            cd = date.fromisoformat(str(item["created_date"])[:10])
            if str(item.get("origin_type") or "") == "pre_existing_asset":
                item["created_date"] = add_years_clamped(cd, year_delta).isoformat()
            else:
                item["created_date"] = (cd + timedelta(days=day_delta)).isoformat()
    meta["reference_date"] = resolved_today.isoformat()
    return state


def _rebuild_stale_demo_db_if_needed(
    slug: str,
    db_path: Path,
    base_dir: Path,
    meta: Dict[str, Any],
) -> bool:
    """
    Rebuilds a disposable `'demo_household'` / `'demo_<sample>'` cache file from its bundled
    `ebenezer/data/samples/<sample>.json` archive if `init_database` raises `DatabaseVersionError`
    (for example, when a cached demo `.db` file was generated by an older build). Never modifies
    non-demo household files.
    """
    if not is_demo_datafile_slug(slug) or not db_path.is_file():
        return False
    try:
        init_database(db_path=db_path)
        return False
    except DatabaseVersionError:
        pass

    sample_name = "demo_data" if slug == DEMO_DATAFILE_SLUG else slug[len("demo_") :]
    samples_dir_str = os.path.normpath(str((get_bundle_package_dir() / "data" / "samples").resolve()))
    sample_cand_str = os.path.normpath(str((Path(samples_dir_str) / f"{sample_name}.json").resolve()))
    if (
        not sample_cand_str.startswith(samples_dir_str + os.sep)
        or os.path.dirname(sample_cand_str) != samples_dir_str
    ):
        raise ValueError(f"Demo sample slug '{slug}' escapes bundled samples directory.")
    sample_json_path = Path(sample_cand_str)
    mcp_ro = is_mcp_readonly_mode()
    scope = mcp_demo_write_scope(db_path) if mcp_ro else nullcontext()
    with scope:
        _unlink_db_and_sidecars(db_path)
        init_database(db_path=db_path)
        if not sample_json_path.is_file():
            if mcp_ro:
                set_datafile_created_via_mcp(db_path, True)
            return True

        raw_demo = json.loads(sample_json_path.read_text(encoding="utf-8"))
        raw_meta = raw_demo.get("meta") if isinstance(raw_demo.get("meta"), dict) else {}
        shifted_demo = (
            shift_sample_dates(copy.deepcopy(raw_demo))
            if isinstance(raw_meta, dict)
            and raw_meta.get("reference_date")
            and isinstance(raw_demo.get("tables"), dict)
            else raw_demo
        )
        for other_file in meta.get("files", []):
            other_path = _resolve_datafile_path(other_file["slug"], base_dir)
            if other_path.is_file() and other_path.resolve() != db_path.resolve():
                try:
                    if _copy_market_prices_fast(other_path, db_path) > 0:
                        break
                except Exception:
                    continue
        import_backup_dict(shifted_demo, db_path=db_path)
        with get_db_connection(db_path=db_path, write=True) as dconn:
            dconn.execute(
                "UPDATE user_profile SET profile_configured = 1, onboarding_completed = 1, gdrive_sync_path = '' WHERE id = 1"
            )
            set_datafile_created_via_mcp(db_path, mcp_ro, conn=dconn)
    return True


def ensure_demo_datafile(
    demo_backup_dict: Dict[str, Any],
    sample_name: str = "demo_data",
    display_name: Optional[str] = None,
    data_dir: Optional[Union[str, Path]] = None,
    switch_to: bool = True,
    created_via_mcp: bool = False,
) -> Dict[str, Any]:
    """
    Creates or refreshes an isolated demo scenario datafile (`'demo_household'` for
    `'demo_data'`/`'demo'`, or `'demo_<sample_name>'` for other bundled scenarios), shifts
    sample dates & birth years to `user_today(user_timezone)`, seeds `market_prices` via fast SQLite
    `ATTACH DATABASE` copy when available, imports `demo_backup_dict`, and optionally switches the
    active datafile (`switch_to=True` by default) without modifying `'my_household'`.
    """
    if not isinstance(demo_backup_dict, dict):
        raise ValueError("demo_backup_dict must be a dictionary matching 'ebenezer_backup_v1'.")
    if not isinstance(switch_to, bool):
        raise ValueError("switch_to must be a boolean.")
    if not isinstance(created_via_mcp, bool):
        raise ValueError("created_via_mcp must be a boolean.")
    if isinstance(sample_name, bool) or not isinstance(sample_name, str) or not _SAMPLE_NAME_RE.match(sample_name):
        raise ValueError(
            f"Invalid sample_name {sample_name!r}. Expected 1-64 lowercase alphanumeric or underscore characters."
        )

    clean_sample = "demo_data" if sample_name == "demo" else sample_name

    with DB_WRITE_LOCK:
        base_dir = _resolve_base_data_dir(data_dir)
        meta = _ensure_initialized(base_dir, allow_external_env_seed=(data_dir is None))
        target_slug = validate_datafile_slug(
            demo_datafile_slug_for_sample(clean_sample), data_dir=base_dir
        )
        raw_meta = demo_backup_dict.get("meta") if isinstance(demo_backup_dict.get("meta"), dict) else {}
        fallback_disp = (
            DEMO_DATAFILE_DISPLAY_NAME
            if target_slug == DEMO_DATAFILE_SLUG
            else f"Demo: {clean_sample.replace('_', ' ').title()}"
        )
        resolved_display = validate_datafile_display_name(
            str(display_name or raw_meta.get("display_name") or fallback_disp)
        )

        shifted_demo = (
            shift_sample_dates(copy.deepcopy(demo_backup_dict))
            if isinstance(raw_meta, dict)
            and raw_meta.get("reference_date")
            and isinstance(demo_backup_dict.get("tables"), dict)
            else demo_backup_dict
        )

        prev_active_path = _resolve_datafile_path(meta["active_slug"], base_dir)
        demo_path = _resolve_datafile_path(target_slug, base_dir)
        existed_before = demo_path.is_file()

        try:
            if existed_before:
                try:
                    init_database(db_path=demo_path)
                except DatabaseVersionError:
                    _unlink_db_and_sidecars(demo_path)
                    init_database(db_path=demo_path)
            else:
                init_database(db_path=demo_path)
            copied_prices = 0
            if prev_active_path.is_file() and prev_active_path.resolve() != demo_path.resolve():
                copied_prices = _copy_market_prices_fast(prev_active_path, demo_path)
            if copied_prices == 0:
                for other_file in meta["files"]:
                    other_path = _resolve_datafile_path(other_file["slug"], base_dir)
                    if other_path.is_file() and other_path.resolve() != demo_path.resolve():
                        if _copy_market_prices_fast(other_path, demo_path) > 0:
                            break

            row_counts = import_backup_dict(shifted_demo, db_path=demo_path)
            with get_db_connection(db_path=demo_path, write=True) as dconn:
                dconn.execute(
                    "UPDATE user_profile SET profile_configured = 1, onboarding_completed = 1, gdrive_sync_path = '' WHERE id = 1"
                )
                set_datafile_created_via_mcp(demo_path, created_via_mcp, conn=dconn)
        except BaseException:
            if not existed_before:
                _unlink_db_and_sidecars(demo_path)
            raise

        now = utc_now_iso()
        demo_entry = next((f for f in meta["files"] if f["slug"] == target_slug), None)
        if demo_entry is None:
            meta["files"].append(
                {
                    "slug": target_slug,
                    "display_name": resolved_display,
                    "created_at": now,
                    "updated_at": now,
                }
            )
        else:
            demo_entry["display_name"] = resolved_display
            demo_entry["updated_at"] = now

        if switch_to:
            meta["active_slug"] = target_slug
        _write_metadata_atomic(base_dir, meta)

        state = list_datafiles(data_dir=base_dir)
        demo_info = next(f for f in state["files"] if f["slug"] == target_slug)
        return {
            **state,
            "datafile": demo_info,
            "row_counts": row_counts,
            "sample_name": clean_sample,
        }
